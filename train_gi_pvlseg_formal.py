"""Formal, supervision-isolated GI-PVLSeg BUSI training entry."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
import traceback
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from datasets.gi_eval_dataset import GIEvalDataset
from datasets.gi_weak_dataset import GIWeakDataset
from tools.audit_real_model import (
    OFFICIAL_BACKBONE_REMOTE_PATH,
    OFFICIAL_BACKBONE_SHA256,
    OFFICIAL_BACKBONE_SIZE,
    audit_weight_file,
    enforce_foundation_only,
    synchronize_model_runtime_device,
)
from train_gi_pvlseg import (
    _git_commit,
    _move_training_batch,
    build_joint_criterion,
    eligible_training_indices,
    load_layered_config,
    sha256_file,
)
from utils.gi_checkpoint import capture_random_state, restore_random_state
from utils.gi_formal_metrics import evaluate_formal
from utils.gi_loss_logging import ScalarJSONLLogger
from utils.gi_training_state import (
    GITrainingState,
    create_optimizer_and_scheduler,
    run_training_micro_step,
    set_reproducible_seed,
)


EXPERIMENT_LABELS = ("2.5pct", "5pct", "10pct", "20pct")
VARIANTS = (
    "foundation_only_baseline",
    "gi_only",
    "dopc_only",
    "gi_dopc",
    "full",
    "no_geometry_variance",
    "no_presence",
    "no_far_background",
)
SLIM_CHECKPOINT_FORMAT = "gi_formal_foundation_delta_v1"
FORMAL_AMP_INIT_SCALE = 4096.0


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--experiment-label", choices=EXPERIMENT_LABELS, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="full")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--validation-manifest", required=True)
    parser.add_argument("--test-manifest", required=True)
    parser.add_argument("--validation-ground-truth-dir", required=True)
    parser.add_argument("--test-ground-truth-dir", required=True)
    parser.add_argument("--weak-access-audit", required=True)
    parser.add_argument("--backbone-weight", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--train-batch-size", type=int, default=2)
    parser.add_argument("--train-posterior-samples", type=int, default=2)
    parser.add_argument("--eval-posterior-samples", type=int, default=30)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--resume")
    args = parser.parse_args()
    if args.epochs != 100:
        parser.error("formal BUSI protocol requires exactly 100 epochs")
    if args.train_batch_size != 2:
        parser.error("formal full comparison uses actual batch size 2")
    if args.train_posterior_samples != 2:
        parser.error("formal training requires K=2")
    if args.eval_posterior_samples != 30:
        parser.error("formal evaluation requires the official K=30")
    return args


def configure_variant(config, variant: str) -> None:
    joint = config.LOSS.JOINT
    joint.GI_WEIGHT = 1.0
    joint.DOPC_WEIGHT = 1.0
    joint.ULSG_WEIGHT = 1.0
    joint.GLOBAL_SOFTCON_WEIGHT = 0.1
    if variant == "foundation_only_baseline":
        joint.GI_WEIGHT = 0.0
        joint.DOPC_WEIGHT = 0.0
        joint.ULSG_WEIGHT = 0.0
    elif variant == "gi_only":
        joint.DOPC_WEIGHT = 0.0
        joint.ULSG_WEIGHT = 0.0
    elif variant == "dopc_only":
        joint.GI_WEIGHT = 0.0
        joint.ULSG_WEIGHT = 0.0
    elif variant == "gi_dopc":
        joint.ULSG_WEIGHT = 0.0
    elif variant == "no_geometry_variance":
        config.LOSS.DOPC.VARIANCE_WEIGHT = 0.0
    elif variant == "no_presence":
        config.LOSS.DOPC.PRESENCE_WEIGHT = 0.0
    elif variant == "no_far_background":
        config.LOSS.DOPC.FAR_BACKGROUND_WEIGHT = 0.0
    elif variant != "full":
        raise ValueError(f"Unknown formal variant: {variant}")


def _manifest_alias(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        first = json.loads(next(line for line in handle if line.strip()))
    provenance = first["annotation_provenance"]
    return {
        key: provenance[key]
        for key in (
            "source_split_label",
            "experiment_label",
            "train_count",
            "val_count",
            "test_count",
            "source_manifest_sha256",
        )
    }


def validate_data_contract(args: argparse.Namespace) -> dict[str, object]:
    paths = {
        "train": Path(args.train_manifest),
        "validation": Path(args.validation_manifest),
        "test": Path(args.test_manifest),
    }
    aliases = {split: _manifest_alias(path) for split, path in paths.items()}
    if len({json.dumps(alias, sort_keys=True) for alias in aliases.values()}) != 1:
        raise RuntimeError("Train/Validation/Test percentage provenance mismatch")
    alias = aliases["train"]
    if alias["experiment_label"] != args.experiment_label:
        raise RuntimeError("CLI experiment label does not match manifest provenance")
    expected_counts = {
        "train": int(alias["train_count"]),
        "validation": int(alias["val_count"]),
        "test": int(alias["test_count"]),
    }
    actual_counts = {
        split: sum(1 for line in path.open("r", encoding="utf-8") if line.strip())
        for split, path in paths.items()
    }
    if actual_counts != expected_counts:
        raise RuntimeError("Formal manifest counts differ from provenance")
    access = json.loads(Path(args.weak_access_audit).read_text(encoding="utf-8"))
    experiment_access = access["experiments"][args.experiment_label]
    train_sha256 = sha256_file(paths["train"])
    if (
        access["status"] != "passed"
        or experiment_access["status"] != "passed"
        or experiment_access["forbidden_access_count"] != 0
        or experiment_access["manifest_sha256"] != train_sha256
    ):
        raise RuntimeError("Weak-access audit does not authorize formal training")
    return {
        "alias": alias,
        "counts": actual_counts,
        "manifest_sha256": {split: sha256_file(path) for split, path in paths.items()},
        "weak_access_audit_sha256": sha256_file(Path(args.weak_access_audit)),
    }


def _trainable_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def _load_trainable_state(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    expected = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    if set(expected) != set(state):
        raise RuntimeError("Formal trainable-delta checkpoint key mismatch")
    for name, parameter in expected.items():
        if tuple(parameter.shape) != tuple(state[name].shape):
            raise RuntimeError(f"Formal checkpoint shape mismatch: {name}")
    model.load_state_dict(state, strict=False)


def _atomic_torch_save(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def build_formal_checkpoint(
    *,
    model,
    optimizer,
    scheduler,
    scaler,
    state: GITrainingState,
    best_dsc: float,
    args: argparse.Namespace,
    data_contract: dict[str, object],
    config_snapshot: dict[str, object],
    loader_generator: torch.Generator,
    include_optimizer: bool,
) -> dict[str, object]:
    checkpoint: dict[str, object] = {
        "format": SLIM_CHECKPOINT_FORMAT,
        "trainable_model": _trainable_state(model),
        "epoch": state.epoch,
        "global_step": state.global_step,
        "best_validation_dsc": best_dsc,
        "experiment_label": args.experiment_label,
        "variant": args.variant,
        "seed": args.seed,
        "foundation_sha256": OFFICIAL_BACKBONE_SHA256,
        "train_manifest_sha256": data_contract["manifest_sha256"]["train"],
        "config_snapshot": config_snapshot,
        "git_commit": _git_commit(),
        "loader_generator_state": loader_generator.get_state(),
        "optimizer": optimizer.state_dict() if include_optimizer else None,
        "scheduler": scheduler.state_dict() if include_optimizer else None,
        "grad_scaler": scaler.state_dict() if include_optimizer else None,
    }
    checkpoint.update(capture_random_state())
    return checkpoint


def _restore_latest(
    path: Path,
    *,
    model,
    optimizer,
    scheduler,
    scaler,
    args: argparse.Namespace,
    data_contract: dict[str, object],
    loader_generator: torch.Generator,
) -> tuple[GITrainingState, float]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    expected = (
        checkpoint.get("format") == SLIM_CHECKPOINT_FORMAT
        and checkpoint.get("experiment_label") == args.experiment_label
        and checkpoint.get("variant") == args.variant
        and checkpoint.get("seed") == args.seed
        and checkpoint.get("foundation_sha256") == OFFICIAL_BACKBONE_SHA256
        and checkpoint.get("train_manifest_sha256")
        == data_contract["manifest_sha256"]["train"]
    )
    if not expected:
        raise RuntimeError("Resume checkpoint formal protocol mismatch")
    _load_trainable_state(model, checkpoint["trainable_model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    scaler.load_state_dict(checkpoint["grad_scaler"])
    restore_random_state(checkpoint)
    loader_generator.set_state(checkpoint["loader_generator_state"])
    return (
        GITrainingState(
            epoch=int(checkpoint["epoch"]),
            global_step=int(checkpoint["global_step"]),
            micro_step=0,
        ),
        float(checkpoint["best_validation_dsc"]),
    )


def run(args: argparse.Namespace) -> dict[str, object]:
    started = time.time()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data_contract = validate_data_contract(args)
    set_reproducible_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("Formal training requires CUDA")

    backbone_audit = audit_weight_file(
        args.backbone_weight,
        expected_size=OFFICIAL_BACKBONE_SIZE,
        expected_sha256=OFFICIAL_BACKBONE_SHA256,
        remote_path=OFFICIAL_BACKBONE_REMOTE_PATH,
    )
    enforce_foundation_only(None)
    config = load_layered_config(args.config_file, args.device)
    configure_variant(config, args.variant)
    from trainers import gi_pvlseg_unimedclip as model_module

    with patch.object(model_module, "download_gi_checkpoint", return_value=args.backbone_weight):
        model = model_module.build_gi_pvlseg_unimedclip(config)
    model.to(args.device)
    synchronize_model_runtime_device(model, args.device)
    criterion = build_joint_criterion(config).to(args.device)
    optimizer, scheduler, optimizer_audit = create_optimizer_and_scheduler(
        model,
        learning_rate=config.TRAIN.LEARNING_RATE,
        scheduler_t_max=config.TRAIN.SCHEDULER_T_MAX,
        scheduler_eta_min=config.TRAIN.SCHEDULER_ETA_MIN,
    )
    # The full unweighted B=2 SoftCon diagnostic overflows FP16 activation
    # gradients at PyTorch's default 65536 scale.  A conservative fixed initial
    # scale avoids a mandatory skipped first step; GradScaler remains dynamic.
    scaler = torch.amp.GradScaler(
        "cuda", enabled=True, init_scale=FORMAL_AMP_INIT_SCALE
    )

    train_dataset = GIWeakDataset(args.train_manifest, output_size=(224, 224))
    eligible_indices = eligible_training_indices(train_dataset)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        Subset(train_dataset, eligible_indices),
        batch_size=args.train_batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=GIWeakDataset.collate_fn,
        generator=generator,
        drop_last=True,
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
    test_dataset = GIEvalDataset(
        args.test_manifest,
        args.test_ground_truth_dir,
        phase="test",
        output_size=(224, 224),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=GIEvalDataset.collate_fn,
    )

    state = GITrainingState()
    best_dsc = -math.inf
    if args.resume:
        state, best_dsc = _restore_latest(
            Path(args.resume),
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            args=args,
            data_contract=data_contract,
            loader_generator=generator,
        )

    config_snapshot = json.loads(json.dumps(dict(config)))
    run_config = {
        "status": "running",
        "protocol": "GI_PVLSEG_FORMAL_V1",
        "experiment_label": args.experiment_label,
        "variant": args.variant,
        "seed": args.seed,
        "foundation_only": True,
        "task_checkpoint": None,
        "foundation": backbone_audit,
        "epochs": args.epochs,
        "train_batch_size": args.train_batch_size,
        "train_posterior_samples": args.train_posterior_samples,
        "eval_posterior_samples": args.eval_posterior_samples,
        "amp": True,
        "amp_initial_scale": FORMAL_AMP_INIT_SCALE,
        "gradient_accumulation_steps": 1,
        "train_eligible_count": len(eligible_indices),
        "train_excluded_count": len(train_dataset) - len(eligible_indices),
        "train_batches_per_epoch": len(train_loader),
        "drop_last": True,
        "model_forward_inputs": ["image", "text", "num_samples"],
        "criterion_only_obb": True,
        "selection_metric": "validation_dsc",
        "test_used_for_selection": False,
        "data_contract": data_contract,
        "optimizer_audit": {
            "trainable_parameter_count": optimizer_audit.trainable_parameter_count,
            "frozen_parameters_in_optimizer": optimizer_audit.frozen_parameters_in_optimizer,
            "trainable_parameters_missing_from_optimizer": optimizer_audit.trainable_parameters_missing_from_optimizer,
        },
        "config_snapshot": config_snapshot,
        "git_commit": _git_commit(),
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    step_logger = ScalarJSONLLogger(output_dir / "steps.jsonl")
    epoch_logger = ScalarJSONLLogger(output_dir / "epochs.jsonl")
    total_local_active_steps = 0
    total_global_active_steps = 0
    collapse_reason = None
    memory_growth_streak = 0
    previous_allocated = None
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()

    for epoch in range(state.epoch + 1, args.epochs + 1):
        sums: defaultdict[str, float] = defaultdict(float)
        local_active_steps = 0
        global_active_steps = 0
        epoch_started = time.time()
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
                posterior_samples=args.train_posterior_samples,
                gradient_accumulation_steps=1,
                amp=True,
                gradient_clip_norm=(
                    config.TRAIN.GRADIENT_CLIP_NORM
                    if config.TRAIN.GRADIENT_CLIP_ENABLED
                    else None
                ),
            )
            if not result.log["global_softcon_active"]:
                raise RuntimeError("B=2 formal batch failed to activate Global SoftCon")
            local_active_steps += int(bool(result.log["local_softcon_active"]))
            global_active_steps += int(bool(result.log["global_softcon_active"]))
            step_log = dict(result.log)
            step_log.update(epoch=epoch, batch_index=batch_index)
            step_logger.write(step_log)
            for key in (
                "loss_total",
                "loss_gi_total",
                "loss_dopc_total",
                "loss_ulsg_total",
                "loss_global_softcon",
                "loss_ulsg_local_softcon",
                "loss_ulsg_background_rank",
                "gradient_norm",
                "step_seconds",
            ):
                value = float(result.log[key])
                if not math.isfinite(value):
                    raise FloatingPointError(f"non-finite formal value: {key}")
                sums[key] += value

        validation_metrics = evaluate_formal(
            model,
            validation_loader,
            device=args.device,
            posterior_samples=args.eval_posterior_samples,
        )
        state.epoch = epoch
        total_local_active_steps += local_active_steps
        total_global_active_steps += global_active_steps
        allocated = torch.cuda.memory_allocated() / 2**20
        growth = 0.0 if previous_allocated is None else allocated - previous_allocated
        if previous_allocated is not None and growth > 64.0:
            memory_growth_streak += 1
        else:
            memory_growth_streak = 0
        previous_allocated = allocated
        if memory_growth_streak >= 3:
            collapse_reason = "sustained_cuda_memory_growth"
        elif validation_metrics["empty_prediction_ratio"] == 1.0:
            collapse_reason = "all_validation_predictions_empty"
        elif validation_metrics["full_prediction_ratio"] == 1.0:
            collapse_reason = "all_validation_predictions_foreground"

        improved = validation_metrics["dsc"] > best_dsc
        if improved:
            best_dsc = validation_metrics["dsc"]
        epoch_report = {
            "epoch": epoch,
            "train_batch_count": len(train_loader),
            **{key: value / len(train_loader) for key, value in sums.items()},
            **{f"validation_{key}": value for key, value in validation_metrics.items()},
            "local_softcon_active_steps": local_active_steps,
            "global_softcon_active_steps": global_active_steps,
            "local_softcon_active": local_active_steps > 0,
            "global_softcon_active": global_active_steps == len(train_loader),
            "allocated_memory_mib": allocated,
            "allocated_growth_mib": growth,
            "reserved_memory_mib": torch.cuda.memory_reserved() / 2**20,
            "peak_memory_mib": torch.cuda.max_memory_allocated() / 2**20,
            "epoch_seconds": time.time() - epoch_started,
            "best_validation_dsc": best_dsc,
            "improved": improved,
            "collapse_reason": collapse_reason,
        }
        epoch_logger.write(epoch_report)
        latest = build_formal_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            state=state,
            best_dsc=best_dsc,
            args=args,
            data_contract=data_contract,
            config_snapshot=config_snapshot,
            loader_generator=generator,
            include_optimizer=True,
        )
        _atomic_torch_save(output_dir / "latest.pth", latest)
        if improved:
            best = build_formal_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                state=state,
                best_dsc=best_dsc,
                args=args,
                data_contract=data_contract,
                config_snapshot=config_snapshot,
                loader_generator=generator,
                include_optimizer=False,
            )
            _atomic_torch_save(output_dir / "best.pth", best)
        progress = {
            **run_config,
            "status": "stopped_on_collapse" if collapse_reason else "running",
            "epochs_completed": epoch,
            "best_validation_dsc": best_dsc,
            "local_softcon_active_steps": total_local_active_steps,
            "global_softcon_active_steps": total_global_active_steps,
            "last_epoch": epoch_report,
            "collapse_reason": collapse_reason,
        }
        (output_dir / "run_report.json").write_text(
            json.dumps(progress, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if collapse_reason:
            return progress

    if args.variant in {"full", "no_geometry_variance", "no_presence", "no_far_background"}:
        if total_local_active_steps == 0:
            raise RuntimeError("Formal ULSG run never activated Local SoftCon")
    best_checkpoint = torch.load(output_dir / "best.pth", map_location="cpu", weights_only=False)
    _load_trainable_state(model, best_checkpoint["trainable_model"])
    test_metrics = evaluate_formal(
        model,
        test_loader,
        device=args.device,
        posterior_samples=args.eval_posterior_samples,
    )
    final = {
        **run_config,
        "status": "completed",
        "epochs_completed": args.epochs,
        "best_epoch": int(best_checkpoint["epoch"]),
        "best_validation_dsc": best_dsc,
        "test_metrics": test_metrics,
        "local_softcon_active_steps": total_local_active_steps,
        "global_softcon_active_steps": total_global_active_steps,
        "local_softcon_ever_active": total_local_active_steps > 0,
        "global_softcon_all_steps_active": total_global_active_steps
        == args.epochs * len(train_loader),
        "peak_memory_mib": torch.cuda.max_memory_allocated() / 2**20,
        "elapsed_seconds": time.time() - started,
        "best_checkpoint": str((output_dir / "best.pth").resolve()),
        "latest_checkpoint": str((output_dir / "latest.pth").resolve()),
    }
    (output_dir / "run_report.json").write_text(
        json.dumps(final, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return final


def main() -> int:
    args = parse_arguments()
    try:
        report = run(args)
        print("GI_FORMAL_RUN=" + json.dumps(report, sort_keys=True))
        return 0 if report["status"] == "completed" else 2
    except Exception as error:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        failure = {
            "status": "failed",
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
        (output_dir / "failure.json").write_text(
            json.dumps(failure, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print("GI_FORMAL_FAILURE=" + json.dumps(failure, sort_keys=True))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
