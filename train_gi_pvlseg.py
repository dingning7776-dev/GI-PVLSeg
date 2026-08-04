"""Auditable GI-PVLSeg training entry.

Stage 6 synthetic task-checkpoint audits remain available, while every formal
weak-supervision invocation must select ``foundation_only`` initialization.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import traceback
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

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
    args = parser.parse_args()
    if args.initialization == "foundation_only" and args.task_checkpoint is not None:
        parser.error("foundation_only forbids --task-checkpoint")
    if args.initialization == "task_checkpoint_audit" and args.task_checkpoint is None:
        parser.error("task_checkpoint_audit requires --task-checkpoint")
    if not args.dry_run and args.synthetic_steps <= 0:
        parser.error(
            "real-data mode is unavailable: use --dry-run or --synthetic-steps"
        )
    if args.synthetic_steps < 0:
        parser.error("--synthetic-steps cannot be negative")
    return args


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
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()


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
        "mode": "SYNTHETIC_AUDIT_ONLY",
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
