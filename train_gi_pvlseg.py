"""Auditable GI-PVLSeg training entry.

Stage 6 synthetic task-checkpoint audits remain available, while every formal
weak-supervision invocation must select ``foundation_only`` initialization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import traceback
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from datasets.gi_eval_dataset import GIEvalDataset
from datasets.gi_weak_dataset import GIWeakDataset

from tools.audit_real_model import (
    OFFICIAL_BACKBONE_REMOTE_PATH,
    OFFICIAL_BACKBONE_SHA256,
    OFFICIAL_BACKBONE_SIZE,
    OFFICIAL_TASK_REMOTE_PATH,
    OFFICIAL_TASK_SHA256,
    OFFICIAL_TASK_SIZE,
    audit_weight_file,
    enforce_foundation_only,
    load_task_checkpoint,
    strict_load,
    synchronize_model_runtime_device,
)
from trainers.dopc_criterion import DOPCCriterion
from trainers.gi_attention_criterion import GIAttentionCriterion
from trainers.gi_joint_criterion import GIJointCriterion
from trainers.ulsg_criterion import ULSGCriterion
from utils.gi_checkpoint import (
    SYNTHETIC_MANIFEST_SHA256,
    build_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from utils.gi_loss_logging import ScalarJSONLLogger
from utils.gi_training_state import (
    GITrainingState,
    create_optimizer_and_scheduler,
    make_synthetic_batch,
    run_training_micro_step,
    set_reproducible_seed,
)
from utils.main_utils import CfgNode
from utils.instance_responsibility import SampleAnnotationStatus, parse_annotation_status


ROOT = Path(__file__).resolve().parent


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resume", default=None, metavar="CHECKPOINT")
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--synthetic-steps", type=int, default=0)
    parser.add_argument("--posterior-samples", type=int, default=None)
    parser.add_argument("--actual-batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--backbone-weight", required=True)
    parser.add_argument(
        "--initialization",
        choices=("foundation_only", "task_checkpoint_audit"),
        default="task_checkpoint_audit",
    )
    parser.add_argument("--task-checkpoint")
    parser.add_argument("--train-manifest")
    parser.add_argument("--validation-manifest")
    parser.add_argument("--validation-ground-truth-dir")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument(
        "--memory-gate-only",
        action="store_true",
        help="Run exactly one real BUSI B=2/K=2 optimizer step and stop.",
    )
    args = parser.parse_args()
    if args.initialization == "foundation_only" and args.task_checkpoint is not None:
        parser.error("foundation_only forbids --task-checkpoint")
    if args.initialization == "task_checkpoint_audit" and args.task_checkpoint is None:
        parser.error("task_checkpoint_audit requires --task-checkpoint")
    real_mode = args.train_manifest is not None
    if args.preflight_only and args.memory_gate_only:
        parser.error("--preflight-only and --memory-gate-only are mutually exclusive")
    if real_mode:
        if args.initialization != "foundation_only":
            parser.error("real weak-supervision mode requires foundation_only")
        if args.dry_run or args.synthetic_steps:
            parser.error("real and synthetic modes are mutually exclusive")
        if args.validation_manifest is None or args.validation_ground_truth_dir is None:
            parser.error("real pilot requires validation manifest and ground-truth directory")
        required_batch_size = 2 if args.memory_gate_only else 1
        if args.actual_batch_size != required_batch_size:
            parser.error(
                f"this real-data mode requires actual batch size {required_batch_size}"
            )
        if not 1 <= args.epochs <= 3:
            parser.error("Stage 7 pilot epochs must be in [1, 3]")
    elif not args.dry_run and args.synthetic_steps <= 0:
        parser.error(
            "select --train-manifest, --dry-run, or --synthetic-steps"
        )
    elif args.preflight_only or args.memory_gate_only:
        parser.error("real-data gates are restricted to real pilot mode")
    if args.synthetic_steps < 0:
        parser.error("--synthetic-steps cannot be negative")
    return args


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def eligible_training_indices(dataset: GIWeakDataset) -> list[int]:
    eligible = {
        SampleAnnotationStatus.POSITIVE_WITH_OBB,
        SampleAnnotationStatus.CONFIRMED_NORMAL,
    }
    return [
        index
        for index, record in enumerate(dataset.records)
        if parse_annotation_status(record["annotation_provenance"]) in eligible
    ]


def positive_training_indices(dataset: GIWeakDataset) -> list[int]:
    """Return deterministic positive samples suitable for the B=2 SoftCon gate."""
    return [
        index
        for index, record in enumerate(dataset.records)
        if parse_annotation_status(record["annotation_provenance"])
        is SampleAnnotationStatus.POSITIVE_WITH_OBB
    ]


def softcon_gate_training_indices(dataset: GIWeakDataset) -> list[int]:
    """Choose two deterministic positives with the broadest normalized OBB support."""

    def normalized_area(index: int) -> float:
        record = dataset.records[index]
        image_area = float(record["original_width"] * record["original_height"])
        instance_areas = []
        for corners in record["obb_corners"]:
            twice_area = sum(
                float(corners[point][0]) * float(corners[(point + 1) % 4][1])
                - float(corners[(point + 1) % 4][0]) * float(corners[point][1])
                for point in range(4)
            )
            instance_areas.append(abs(twice_area) / 2.0)
        return max(instance_areas, default=0.0) / image_area

    positives = positive_training_indices(dataset)
    return sorted(positives, key=lambda index: (-normalized_area(index), index))[:2]


def _move_training_batch(batch: dict[str, object], device: str) -> dict[str, object]:
    result = dict(batch)
    for key in ("image", "obb_corners", "obb_valid", "sample_status"):
        result[key] = batch[key].to(device)
    return result


def _binary_metrics(prediction: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    if not target.any() and not prediction.any():
        return 1.0, 1.0
    if not target.any() or not prediction.any():
        return 0.0, 0.0
    from utils.SurfaceDice import (
        compute_dice_coefficient,
        compute_surface_dice_at_tolerance,
        compute_surface_distances,
    )

    dsc = float(compute_dice_coefficient(target, prediction))
    distances = compute_surface_distances(
        target[..., None], prediction[..., None], [1, 1, 1]
    )
    nsd = float(compute_surface_dice_at_tolerance(distances, 2))
    return dsc, nsd


def evaluate_pilot(model, loader: DataLoader, *, device: str, posterior_samples: int) -> dict[str, float]:
    model.eval()
    dsc_values: list[float] = []
    nsd_values: list[float] = []
    foreground_ratios: list[float] = []
    uncertainty_values: list[float] = []
    empty_count = 0
    full_count = 0
    with torch.no_grad():
        for batch in loader:
            samples = model(
                image=batch["image"].to(device),
                text=batch["text"],
                num_samples=posterior_samples,
            )
            probabilities = torch.sigmoid(samples.float()).mean(dim=1)
            uncertainty = -(
                probabilities * torch.log(probabilities.clamp_min(1e-8))
                + (1.0 - probabilities)
                * torch.log((1.0 - probabilities).clamp_min(1e-8))
            )
            predictions = probabilities > 0.5
            targets = batch["ground_truth_mask"].bool()
            for prediction, target, entropy in zip(predictions.cpu(), targets, uncertainty.cpu()):
                dsc, nsd = _binary_metrics(prediction.numpy(), target.numpy())
                dsc_values.append(dsc)
                nsd_values.append(nsd)
                ratio = float(prediction.float().mean().item())
                foreground_ratios.append(ratio)
                uncertainty_values.append(float(entropy.mean().item()))
                empty_count += int(not bool(prediction.any()))
                full_count += int(bool(prediction.all()))
    count = len(dsc_values)
    if count == 0:
        raise RuntimeError("Validation loader is empty")
    return {
        "dsc": float(np.mean(dsc_values)),
        "nsd": float(np.mean(nsd_values)),
        "predicted_foreground_ratio": float(np.mean(foreground_ratios)),
        "empty_prediction_ratio": empty_count / count,
        "full_prediction_ratio": full_count / count,
        "posterior_uncertainty": float(np.mean(uncertainty_values)),
        "sample_count": count,
    }


def _deep_merge(destination: dict, source: dict) -> None:
    for key, value in source.items():
        if isinstance(value, dict) and isinstance(destination.get(key), dict):
            _deep_merge(destination[key], value)
        else:
            destination[key] = value


def load_layered_config(path: str | Path, device: str) -> CfgNode:
    with (ROOT / "configs/BUSI.yaml").open("r", encoding="utf-8") as handle:
        merged = yaml.safe_load(handle)
    with Path(path).open("r", encoding="utf-8") as handle:
        independent = yaml.safe_load(handle)
    _deep_merge(merged, independent)
    merged["MODEL"]["DEVICE"] = device
    return CfgNode(merged)


def build_joint_criterion(cfg: CfgNode) -> GIJointCriterion:
    gi_cfg = cfg.LOSS.GI_ATTENTION
    dopc_cfg = cfg.LOSS.DOPC
    ulsg_cfg = cfg.LOSS.ULSG
    joint_cfg = cfg.LOSS.JOINT
    return GIJointCriterion(
        gi_criterion=GIAttentionCriterion(
            far_weight=gi_cfg.FAR_WEIGHT,
            inside_weight=gi_cfg.INSIDE_WEIGHT,
            conflict_weight=gi_cfg.CONFLICT_WEIGHT,
            std_guard_weight=gi_cfg.STD_GUARD_WEIGHT,
            min_inside_mass=gi_cfg.MIN_INSIDE_MASS,
            std_floor=gi_cfg.STD_FLOOR,
            max_mean_std=gi_cfg.MAX_MEAN_STD,
            soft_margin_pixels=gi_cfg.SOFT_MARGIN_PIXELS,
        ),
        dopc_criterion=DOPCCriterion(
            center_weight=dopc_cfg.CENTER_WEIGHT,
            extent_weight=dopc_cfg.EXTENT_WEIGHT,
            orientation_weight=dopc_cfg.ORIENTATION_WEIGHT,
            variance_weight=dopc_cfg.VARIANCE_WEIGHT,
            presence_weight=dopc_cfg.PRESENCE_WEIGHT,
            far_background_weight=dopc_cfg.FAR_BACKGROUND_WEIGHT,
            center_tol_major=dopc_cfg.CENTER_TOL_MAJOR,
            center_tol_minor=dopc_cfg.CENTER_TOL_MINOR,
            major_ratio_min=dopc_cfg.MAJOR_RATIO_MIN,
            major_ratio_max=dopc_cfg.MAJOR_RATIO_MAX,
            minor_ratio_min=dopc_cfg.MINOR_RATIO_MIN,
            minor_ratio_max=dopc_cfg.MINOR_RATIO_MAX,
            anisotropy_threshold=dopc_cfg.ANISOTROPY_THRESHOLD,
            presence_topk_ratio=dopc_cfg.PRESENCE_TOPK_RATIO,
            presence_min_topk=dopc_cfg.PRESENCE_MIN_TOPK,
            presence_max_topk=dopc_cfg.PRESENCE_MAX_TOPK,
            presence_floor=dopc_cfg.PRESENCE_FLOOR,
            instance_support_margin_pixels=dopc_cfg.INSTANCE_SUPPORT_MARGIN_PIXELS,
            far_background_margin_pixels=dopc_cfg.FAR_BACKGROUND_MARGIN_PIXELS,
            geometry_mass_floor=dopc_cfg.GEOMETRY_MASS_FLOOR,
        ),
        ulsg_criterion=ULSGCriterion(
            local_weight=ulsg_cfg.LOCAL_WEIGHT,
            background_weight=ulsg_cfg.BACKGROUND_WEIGHT,
            temperature=ulsg_cfg.TEMPERATURE,
            background_margin=ulsg_cfg.BACKGROUND_MARGIN,
            fg_topk_ratio=ulsg_cfg.FG_TOPK_RATIO,
            fg_topk_min=ulsg_cfg.FG_TOPK_MIN,
            fg_topk_max=ulsg_cfg.FG_TOPK_MAX,
            bg_topk_ratio=ulsg_cfg.BG_TOPK_RATIO,
            bg_topk_min=ulsg_cfg.BG_TOPK_MIN,
            bg_topk_max=ulsg_cfg.BG_TOPK_MAX,
            min_reliability_mass=ulsg_cfg.MIN_RELIABILITY_MASS,
            min_inside_patches=ulsg_cfg.MIN_INSIDE_PATCHES,
            far_weight_threshold=ulsg_cfg.FAR_WEIGHT_THRESHOLD,
            inside_support_threshold=ulsg_cfg.INSIDE_SUPPORT_THRESHOLD,
            detach_reliability_weights=ulsg_cfg.DETACH_RELIABILITY_WEIGHTS,
            soft_margin_pixels=ulsg_cfg.SOFT_MARGIN_PIXELS,
        ),
        gi_weight=joint_cfg.GI_WEIGHT,
        dopc_weight=joint_cfg.DOPC_WEIGHT,
        ulsg_weight=joint_cfg.ULSG_WEIGHT,
        global_softcon_weight=joint_cfg.GLOBAL_SOFTCON_WEIGHT,
    )


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except subprocess.CalledProcessError:
        pointer = (ROOT / ".git").read_text(encoding="utf-8").strip()
        if not pointer.startswith("gitdir: "):
            raise
        git_dir_text = pointer.removeprefix("gitdir: ").replace("\\", "/")
        match = re.match(r"^([A-Za-z]):/(.*)$", git_dir_text)
        if match and Path("/proc/version").exists():
            git_dir_text = f"/mnt/{match.group(1).lower()}/{match.group(2)}"
        return subprocess.check_output(
            ["git", f"--git-dir={git_dir_text}", f"--work-tree={ROOT}", "rev-parse", "HEAD"],
            text=True,
        ).strip()


def run_real_pilot(
    *,
    args: argparse.Namespace,
    config: CfgNode,
    model: torch.nn.Module,
    criterion: GIJointCriterion,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    output_dir: Path,
    posterior_samples: int,
    amp: bool,
    initialization_path: str,
    initialization_sha256: str,
) -> dict[str, object]:
    if posterior_samples != 2:
        raise RuntimeError("Stage 7 real pilot requires K=2")
    if not amp or args.device != "cuda":
        raise RuntimeError("Stage 7 real pilot requires CUDA AMP")

    train_dataset = GIWeakDataset(args.train_manifest, output_size=(224, 224))
    eligible_indices = eligible_training_indices(train_dataset)
    if not eligible_indices:
        raise RuntimeError("No eligible weak-training samples")
    excluded_ids = [
        record["sample_id"]
        for index, record in enumerate(train_dataset.records)
        if index not in set(eligible_indices)
    ]
    gate_mode = bool(args.memory_gate_only)
    loader_indices = (
        softcon_gate_training_indices(train_dataset) if gate_mode else eligible_indices
    )
    if gate_mode and len(loader_indices) != 2:
        raise RuntimeError("B=2 memory gate requires two positive_with_obb samples")
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        Subset(train_dataset, loader_indices),
        batch_size=args.actual_batch_size,
        shuffle=not gate_mode,
        num_workers=0,
        collate_fn=GIWeakDataset.collate_fn,
        generator=generator,
        drop_last=gate_mode,
    )
    validation_dataset = GIEvalDataset(
        args.validation_manifest,
        args.validation_ground_truth_dir,
        phase="validation",
        output_size=(224, 224),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=GIEvalDataset.collate_fn,
    )
    manifest_sha256 = sha256_file(args.train_manifest)
    logger = ScalarJSONLLogger(output_dir / "pilot_steps.jsonl")
    state = GITrainingState()
    optimizer.zero_grad(set_to_none=True)
    best_dsc: float | None = None
    epoch_reports: list[dict[str, object]] = []
    preflight_passed = False
    collapse_reason: str | None = None
    previous_allocated = torch.cuda.memory_allocated() / 2**20

    for epoch in range(1, args.epochs + 1):
        sums: defaultdict[str, float] = defaultdict(float)
        batch_count = 0
        local_active = False
        global_active = False
        for batch_index, batch in enumerate(train_loader, start=1):
            moved = _move_training_batch(batch, args.device)
            result = run_training_micro_step(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                state=state,
                batch=moved,
                posterior_samples=posterior_samples,
                gradient_accumulation_steps=1,
                amp=True,
                gradient_clip_norm=(
                    config.TRAIN.GRADIENT_CLIP_NORM
                    if config.TRAIN.GRADIENT_CLIP_ENABLED
                    else None
                ),
            )
            step_log = dict(result.log)
            step_log.update(epoch=epoch, batch_index=batch_index, preflight=(not preflight_passed))
            logger.write(step_log)
            preflight_passed = True
            if args.preflight_only or gate_mode:
                if gate_mode and not (
                    bool(result.log["local_softcon_active"])
                    and bool(result.log["global_softcon_active"])
                ):
                    raise RuntimeError(
                        "B=2/K=2 gate did not activate both Local and Global SoftCon"
                    )
                preflight_report = {
                    "status": "passed",
                    "mode": (
                        "real_b2_k2_memory_gate"
                        if gate_mode
                        else "one_batch_forward_backward"
                    ),
                    "initialization": "foundation_only",
                    "actual_batch_size": args.actual_batch_size,
                    "posterior_samples": posterior_samples,
                    "amp": True,
                    "sample_ids": list(batch["sample_id"]),
                    "loss_total": float(result.log["loss_total"]),
                    "loss_gi_total": float(result.log["loss_gi_total"]),
                    "loss_dopc_total": float(result.log["loss_dopc_total"]),
                    "loss_ulsg_total": float(result.log["loss_ulsg_total"]),
                    "loss_global_softcon": float(result.log["loss_global_softcon"]),
                    "local_softcon_active": bool(result.log["local_softcon_active"]),
                    "global_softcon_active": bool(result.log["global_softcon_active"]),
                    "gradient_norm": float(result.log["gradient_norm"]),
                    "peak_memory_mib": float(result.log["peak_memory"]),
                }
                report_name = (
                    "memory_gate_report.json" if gate_mode else "preflight_report.json"
                )
                (output_dir / report_name).write_text(
                    json.dumps(preflight_report, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                return preflight_report
            batch_count += 1
            for key in (
                "loss_total",
                "loss_gi_total",
                "loss_dopc_total",
                "loss_ulsg_total",
                "loss_global_softcon",
                "loss_ulsg_local_softcon",
                "loss_ulsg_background_rank",
            ):
                value = float(result.log[key])
                if not math.isfinite(value):
                    raise FloatingPointError(f"non-finite pilot loss: {key}")
                sums[key] += value
            local_active = local_active or bool(result.log["local_softcon_active"])
            global_active = global_active or bool(result.log["global_softcon_active"])
        if local_active or global_active:
            raise RuntimeError("B=1 pilot must keep Local/Global SoftCon inactive")

        metrics = evaluate_pilot(
            model,
            validation_loader,
            device=args.device,
            posterior_samples=posterior_samples,
        )
        state.epoch = epoch
        current_allocated = torch.cuda.memory_allocated() / 2**20
        epoch_report: dict[str, object] = {
            "epoch": epoch,
            "train_batch_count": batch_count,
            **{key: value / batch_count for key, value in sums.items()},
            **metrics,
            "local_softcon_active": False,
            "global_softcon_active": False,
            "allocated_memory_mib": current_allocated,
            "allocated_growth_mib": current_allocated - previous_allocated,
            "reserved_memory_mib": torch.cuda.memory_reserved() / 2**20,
            "peak_memory_mib": torch.cuda.max_memory_allocated() / 2**20,
        }
        previous_allocated = current_allocated
        improved = best_dsc is None or float(metrics["dsc"]) > best_dsc
        if improved:
            best_dsc = float(metrics["dsc"])
        checkpoint = build_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            grad_scaler=scaler,
            epoch=state.epoch,
            global_step=state.global_step,
            micro_step=state.micro_step,
            best_metric=best_dsc,
            config_snapshot=dict(config),
            official_initialization_checkpoint=initialization_path,
            official_initialization_sha256=initialization_sha256,
            git_commit=_git_commit(),
            training_data_manifest_sha256=manifest_sha256,
        )
        save_checkpoint(output_dir / "latest.pth", checkpoint)
        if improved:
            save_checkpoint(output_dir / "best.pth", checkpoint)
        if metrics["empty_prediction_ratio"] == 1.0:
            collapse_reason = "all_validation_predictions_empty"
        elif metrics["full_prediction_ratio"] == 1.0:
            collapse_reason = "all_validation_predictions_foreground"
        epoch_report["collapse_reason"] = collapse_reason
        epoch_reports.append(epoch_report)
        (output_dir / "pilot_report.json").write_text(
            json.dumps(
                {
                    "status": "stopped_on_collapse" if collapse_reason else "running",
                    "preflight_batch_forward_backward_passed": preflight_passed,
                    "preflight_is_epoch1_batch1": True,
                    "initialization": "foundation_only",
                    "training_manifest_sha256": manifest_sha256,
                    "train_manifest_count": len(train_dataset),
                    "train_eligible_count": len(eligible_indices),
                    "excluded_sample_ids": excluded_ids,
                    "validation_count": len(validation_dataset),
                    "actual_batch_size": 1,
                    "posterior_samples": posterior_samples,
                    "amp": True,
                    "epochs_requested": args.epochs,
                    "epochs_completed": epoch,
                    "epoch_reports": epoch_reports,
                    "collapse_reason": collapse_reason,
                    "best_checkpoint": str((output_dir / "best.pth").resolve()),
                    "latest_checkpoint": str((output_dir / "latest.pth").resolve()),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        if collapse_reason:
            break

    final_report_path = output_dir / "pilot_report.json"
    final_report = json.loads(final_report_path.read_text(encoding="utf-8"))
    if collapse_reason is None:
        final_report["status"] = "completed"
        final_report_path.write_text(
            json.dumps(final_report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return final_report


def main() -> None:
    args = parse_arguments()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = load_layered_config(args.config_file, args.device)
    steps = args.synthetic_steps if args.synthetic_steps > 0 else 1
    posterior_samples = args.posterior_samples or config.TRAIN.POSTERIOR_SAMPLES
    accumulation = (
        args.gradient_accumulation_steps
        or config.TRAIN.GRADIENT_ACCUMULATION_STEPS
    )
    amp = config.TRAIN.AMP if args.amp is None else args.amp
    real_mode = args.train_manifest is not None
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    set_reproducible_seed(args.seed)

    backbone_audit = audit_weight_file(
        args.backbone_weight,
        expected_size=OFFICIAL_BACKBONE_SIZE,
        expected_sha256=OFFICIAL_BACKBONE_SHA256,
        remote_path=OFFICIAL_BACKBONE_REMOTE_PATH,
    )
    from trainers import gi_pvlseg_unimedclip as model_module

    with patch.object(
        model_module, "download_gi_checkpoint", return_value=args.backbone_weight
    ):
        model = model_module.build_gi_pvlseg_unimedclip(config)
    if args.initialization == "foundation_only":
        enforce_foundation_only(args.task_checkpoint)
        task_audit = None
        strict_report = {
            "strict": False,
            "load_performed": False,
            "reason": "foundation_only",
        }
        initialization_path = str(Path(args.backbone_weight).resolve())
        initialization_sha256 = OFFICIAL_BACKBONE_SHA256
    else:
        task_audit = audit_weight_file(
            args.task_checkpoint,
            expected_size=OFFICIAL_TASK_SIZE,
            expected_sha256=OFFICIAL_TASK_SHA256,
            remote_path=OFFICIAL_TASK_REMOTE_PATH,
        )
        _, official_state = load_task_checkpoint(args.task_checkpoint)
        strict_report = strict_load(model, official_state)
        del official_state
        initialization_path = str(Path(args.task_checkpoint).resolve())
        initialization_sha256 = OFFICIAL_TASK_SHA256
    model.to(args.device)
    synchronize_model_runtime_device(model, args.device)
    criterion = build_joint_criterion(config).to(args.device)
    optimizer, scheduler, optimizer_audit = create_optimizer_and_scheduler(
        model,
        learning_rate=config.TRAIN.LEARNING_RATE,
        scheduler_t_max=config.TRAIN.SCHEDULER_T_MAX,
        scheduler_eta_min=config.TRAIN.SCHEDULER_ETA_MIN,
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=bool(amp and args.device == "cuda")
    )
    state = GITrainingState()
    if args.resume:
        restored = load_checkpoint(
            args.resume,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            grad_scaler=scaler,
            restore_rng=True,
        )
        if restored["official_initialization_sha256"] != initialization_sha256:
            raise RuntimeError("Resume checkpoint official initialization mismatch")
        state = GITrainingState(
            epoch=int(restored["epoch"]),
            global_step=int(restored["global_step"]),
            micro_step=int(restored["micro_step"]),
        )

    metadata = {
        "mode": "REAL_BUSI_PILOT" if real_mode else "SYNTHETIC_AUDIT_ONLY",
        "initialization": args.initialization,
        "dry_run": args.dry_run,
        "official_backbone": backbone_audit,
        "official_task_checkpoint": task_audit,
        "strict_load": strict_report,
        "ignored_official_optimizer": True,
        "ignored_official_scheduler": True,
        "ignored_official_best_loss": True,
        "trainable_parameter_names": optimizer_audit.trainable_parameter_names,
        "trainable_parameter_count": optimizer_audit.trainable_parameter_count,
        "optimizer_param_group_count": optimizer_audit.optimizer_param_group_count,
        "optimizer_parameter_count_per_group": optimizer_audit.optimizer_parameter_count_per_group,
        "frozen_parameters_in_optimizer": optimizer_audit.frozen_parameters_in_optimizer,
        "trainable_parameters_missing_from_optimizer": optimizer_audit.trainable_parameters_missing_from_optimizer,
        "actual_batch_size": args.actual_batch_size,
        "gradient_accumulation_steps": accumulation,
        "effective_batch_size": args.actual_batch_size * accumulation,
        "contrastive_batch_size": args.actual_batch_size,
        "posterior_samples": posterior_samples,
        "amp": bool(amp),
        "git_commit": _git_commit(),
    }
    (output_dir / "initialization.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    if real_mode:
        try:
            report = run_real_pilot(
                args=args,
                config=config,
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                output_dir=output_dir,
                posterior_samples=posterior_samples,
                amp=bool(amp),
                initialization_path=initialization_path,
                initialization_sha256=initialization_sha256,
            )
        except torch.cuda.OutOfMemoryError as error:
            if not args.memory_gate_only:
                raise
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            report = {
                "status": "failed_oom",
                "mode": "real_b2_k2_memory_gate",
                "initialization": "foundation_only",
                "actual_batch_size": args.actual_batch_size,
                "posterior_samples": posterior_samples,
                "amp": bool(amp),
                "device_name": torch.cuda.get_device_name(),
                "device_total_memory_mib": total_bytes / 2**20,
                "device_free_memory_after_oom_mib": free_bytes / 2**20,
                "peak_memory_mib": torch.cuda.max_memory_allocated() / 2**20,
                "error": str(error),
            }
            (output_dir / "memory_gate_report.json").write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        print("GI_REAL_PILOT=" + json.dumps(report, sort_keys=True))
        if report.get("status") == "failed_oom":
            raise SystemExit(2)
        return
    logger = ScalarJSONLLogger(output_dir / "steps.jsonl")
    optimizer.zero_grad(set_to_none=True)
    try:
        target_global_step = state.global_step + steps
        while state.global_step < target_global_step:
            batch = make_synthetic_batch(
                args.actual_batch_size, device=args.device, image_size=224
            )
            result = run_training_micro_step(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                state=state,
                batch=batch,
                posterior_samples=posterior_samples,
                gradient_accumulation_steps=accumulation,
                amp=bool(amp),
                gradient_clip_norm=(
                    config.TRAIN.GRADIENT_CLIP_NORM
                    if config.TRAIN.GRADIENT_CLIP_ENABLED
                    else None
                ),
            )
            logger.write(result.log)
        checkpoint = build_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            grad_scaler=scaler,
            epoch=state.epoch,
            global_step=state.global_step,
            micro_step=state.micro_step,
            best_metric=None,
            config_snapshot=dict(config),
            official_initialization_checkpoint=initialization_path,
            official_initialization_sha256=initialization_sha256,
            git_commit=_git_commit(),
            training_data_manifest_sha256=SYNTHETIC_MANIFEST_SHA256,
        )
        checkpoint_path = save_checkpoint(output_dir / "synthetic_latest.pth", checkpoint)
    except Exception as error:
        report = {
            "status": "failed",
            "error_type": type(error).__name__,
            "error": str(error),
            "global_step": state.global_step,
            "micro_step": state.micro_step,
            "traceback": traceback.format_exc(),
        }
        (output_dir / "error_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        raise
    print(
        "GI_SYNTHETIC_TRAINING="
        + json.dumps(
            {
                "status": "pass",
                "global_step": state.global_step,
                "checkpoint": str(checkpoint_path),
                "training_data_manifest_sha256": SYNTHETIC_MANIFEST_SHA256,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
