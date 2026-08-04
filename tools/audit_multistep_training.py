"""Real-model multi-step synthetic optimization and memory audit."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.audit_optimizer_memory import optimizer_memory_report
from tools.audit_real_model import (
    OFFICIAL_BACKBONE_REMOTE_PATH,
    OFFICIAL_BACKBONE_SHA256,
    OFFICIAL_BACKBONE_SIZE,
    OFFICIAL_TASK_REMOTE_PATH,
    OFFICIAL_TASK_SHA256,
    OFFICIAL_TASK_SIZE,
    audit_weight_file,
    build_gi_model,
    load_task_checkpoint,
    strict_load,
    synchronize_model_runtime_device,
)
from train_gi_pvlseg import build_joint_criterion, load_layered_config
from utils.gi_training_state import (
    GITrainingState,
    create_optimizer_and_scheduler,
    make_synthetic_batch,
    run_training_micro_step,
    set_reproducible_seed,
)


AUDITS = {
    "A": {"batch": 1, "steps": 10, "accumulation": 1},
    "B": {"batch": 2, "steps": 3, "accumulation": 1},
    "C": {"batch": 1, "steps": 1, "accumulation": 2},
}


def _cuda_snapshot() -> dict[str, float]:
    free, total = torch.cuda.mem_get_info()
    return {
        "allocated_mib": torch.cuda.memory_allocated() / 2**20,
        "reserved_mib": torch.cuda.memory_reserved() / 2**20,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "driver_free_mib": free / 2**20,
        "driver_total_mib": total / 2**20,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", choices=tuple(AUDITS), required=True)
    parser.add_argument("--config-file", default="configs/GI_PVLSEG_BUSI.yaml")
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--task-checkpoint", required=True)
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument(
        "--synthetic-ulsg-min-reliability",
        type=float,
        default=None,
        help="Explicit synthetic-only stress-test override; never a formal-training value.",
    )
    args = parser.parse_args()
    specification = AUDITS[args.audit]
    report: dict[str, object] = {
        "audit": args.audit,
        "specification": specification,
        "status": "initializing",
        "synthetic_only": True,
        "optimizer_step_allowed": True,
        "formal_training": False,
        "offline_flags": {
            "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
            "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
        },
    }
    try:
        audit_weight_file(
            args.backbone,
            expected_size=OFFICIAL_BACKBONE_SIZE,
            expected_sha256=OFFICIAL_BACKBONE_SHA256,
            remote_path=OFFICIAL_BACKBONE_REMOTE_PATH,
        )
        audit_weight_file(
            args.task_checkpoint,
            expected_size=OFFICIAL_TASK_SIZE,
            expected_sha256=OFFICIAL_TASK_SHA256,
            remote_path=OFFICIAL_TASK_REMOTE_PATH,
        )
        set_reproducible_seed(args.seed)
        config = load_layered_config(args.config_file, "cuda")
        model = build_gi_model(args.backbone, device="cpu")
        _, state_dict = load_task_checkpoint(args.task_checkpoint)
        report["strict_load"] = strict_load(model, state_dict)
        del state_dict
        model.to("cuda")
        synchronize_model_runtime_device(model, "cuda")
        criterion = build_joint_criterion(config).to("cuda")
        original_reliability = criterion.ulsg.min_reliability_mass
        if args.synthetic_ulsg_min_reliability is not None:
            if args.synthetic_ulsg_min_reliability <= 0:
                raise ValueError("synthetic ULSG reliability must be positive")
            criterion.ulsg.min_reliability_mass = args.synthetic_ulsg_min_reliability
        report["ulsg_reliability"] = {
            "configured": original_reliability,
            "audit_value": criterion.ulsg.min_reliability_mass,
            "synthetic_only_override": args.synthetic_ulsg_min_reliability is not None,
        }
        optimizer, scheduler, optimizer_audit = create_optimizer_and_scheduler(
            model,
            learning_rate=config.TRAIN.LEARNING_RATE,
            scheduler_t_max=config.TRAIN.SCHEDULER_T_MAX,
            scheduler_eta_min=config.TRAIN.SCHEDULER_ETA_MIN,
        )
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        state = GITrainingState()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        report["before_steps"] = _cuda_snapshot()
        logs = []
        target = specification["steps"]
        while state.global_step < target:
            batch = make_synthetic_batch(
                specification["batch"], device="cuda", image_size=224
            )
            result = run_training_micro_step(
                model=model,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                state=state,
                batch=batch,
                posterior_samples=2,
                gradient_accumulation_steps=specification["accumulation"],
                amp=True,
                gradient_clip_norm=config.TRAIN.GRADIENT_CLIP_NORM,
            )
            logs.append(result.log)
        report["logs"] = logs
        report["after_steps"] = _cuda_snapshot()
        report["optimizer_audit"] = {
            "trainable_parameter_count": optimizer_audit.trainable_parameter_count,
            "param_group_count": optimizer_audit.optimizer_param_group_count,
            "parameter_count_per_group": optimizer_audit.optimizer_parameter_count_per_group,
            "frozen_in_optimizer": optimizer_audit.frozen_parameters_in_optimizer,
            "trainable_missing": optimizer_audit.trainable_parameters_missing_from_optimizer,
        }
        report["byte_accounting"] = optimizer_memory_report(model, optimizer)
        if args.audit in {"A", "C"}:
            contrastive_contract = all(
                not row["local_softcon_active"]
                and not row["global_softcon_active"]
                and row["contrastive_batch_size"] == 0
                for row in logs
            )
        else:
            contrastive_contract = all(
                row["local_softcon_active"]
                and row["global_softcon_active"]
                and row["loss_ulsg_local_softcon"] > 0
                and row["loss_global_softcon"] > 0
                for row in logs
            )
        report["contrastive_contract_passed"] = contrastive_contract
        report["status"] = "pass" if contrastive_contract else "contract_failed"
    except torch.cuda.OutOfMemoryError as error:
        report.update(
            status="oom",
            error_type=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc(),
            oom_memory=_cuda_snapshot(),
        )
        torch.cuda.empty_cache()
    except Exception as error:
        report.update(
            status="failed",
            error_type=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc(),
        )
        if torch.cuda.is_available():
            report["failure_memory"] = _cuda_snapshot()
    print("GI_MULTISTEP_AUDIT=" + json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
