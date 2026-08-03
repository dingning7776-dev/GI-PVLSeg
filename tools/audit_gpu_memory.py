"""One-process-per-level RTX 3050 memory feasibility audit."""

from __future__ import annotations

import argparse
import gc
import json
import time
import traceback
from typing import Any

import torch

try:
    from tools.audit_real_model import (
        OFFICIAL_BACKBONE_REMOTE_PATH,
        OFFICIAL_BACKBONE_SHA256,
        OFFICIAL_BACKBONE_SIZE,
        OFFICIAL_TASK_REMOTE_PATH,
        OFFICIAL_TASK_SHA256,
        OFFICIAL_TASK_SIZE,
        audit_weight_file,
        build_gi_model,
        cuda_memory_snapshot,
        load_task_checkpoint,
        synchronize_model_runtime_device,
        strict_load,
    )
except ImportError:  # direct ``python tools/...py`` execution
    from audit_real_model import (
        OFFICIAL_BACKBONE_REMOTE_PATH,
        OFFICIAL_BACKBONE_SHA256,
        OFFICIAL_BACKBONE_SIZE,
        OFFICIAL_TASK_REMOTE_PATH,
        OFFICIAL_TASK_SHA256,
        OFFICIAL_TASK_SIZE,
        audit_weight_file,
        build_gi_model,
        cuda_memory_snapshot,
        load_task_checkpoint,
        synchronize_model_runtime_device,
        strict_load,
    )


def _synthetic_annotation(device: torch.device):
    corners = torch.tensor(
        [[[56.0, 72.0], [168.0, 72.0], [168.0, 152.0], [56.0, 152.0]]],
        dtype=torch.float32,
        device=device,
    )[:, None]
    valid = torch.ones(1, 1, dtype=torch.bool, device=device)
    status = torch.zeros(1, dtype=torch.long, device=device)
    return corners, valid, status


def _run_level(model, level: int) -> tuple[dict[str, Any], Any]:
    device = torch.device("cuda")
    if level == 0:
        return {}, None
    image = torch.randn(1, 3, 224, 224, device=device)
    text = ["breast lesion"]
    details: dict[str, Any] = {}
    if level in (1, 2, 3):
        model.eval()
        samples = 2 if level == 3 else 1
        use_amp = level >= 2
        with torch.no_grad(), torch.autocast(
            device_type="cuda", dtype=torch.float16, enabled=use_amp
        ):
            output = model(image, text, num_samples=samples)
        details.update(
            output_shape=list(output.shape),
            output_dtype=str(output.dtype),
            output_finite=bool(torch.isfinite(output).all().item()),
            autocast_fp16=use_amp,
        )
        return details, output

    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        output = model(image, text, num_samples=1 if level == 4 else 2)
        if level == 4:
            total_loss = output.seg_logit_samples.mean()
            details["loss_components"] = {"segmentation_mean": float(total_loss.detach())}
        else:
            from trainers.dopc_criterion import DOPCCriterion
            from trainers.gi_attention_criterion import GIAttentionCriterion
            from trainers.gi_outputs import GIPVLAux
            from trainers.ulsg_criterion import ULSGCriterion

            corners, valid, status = _synthetic_annotation(device)
            # CUDA eigh is intentionally kept in fp32. The casts retain the
            # real aux graph; only the numerically unsupported half operation
            # is excluded from autocast.
            gi_aux_fp32 = GIPVLAux(
                spatial_attention=output.gi_aux.spatial_attention.float(),
                spatial_mean_score=output.gi_aux.spatial_mean_score.float(),
                spatial_score_std=output.gi_aux.spatial_score_std.float(),
                gate_values=output.gi_aux.gate_values.float(),
                layer_indices=output.gi_aux.layer_indices,
            )
            with torch.autocast(device_type="cuda", enabled=False):
                gi_loss = GIAttentionCriterion()(
                    gi_aux_fp32,
                    corners,
                    valid,
                    (224, 224),
                    (14, 14),
                    annotation_known=torch.ones(1, dtype=torch.bool, device=device),
                )["loss_gi_total"]
                dopc_loss = DOPCCriterion()(
                    output.seg_logit_samples.float(),
                    corners,
                    valid,
                    status,
                    (224, 224),
                ).loss_dopc_total
                ulsg_loss = ULSGCriterion()(
                    output.semantic_aux,
                    output.seg_logit_samples.float(),
                    corners,
                    valid,
                    status,
                    (224, 224),
                ).loss_ulsg_total
            total_loss = gi_loss + dopc_loss + ulsg_loss
            details["loss_components"] = {
                "gi": float(gi_loss.detach()),
                "dopc": float(dopc_loss.detach()),
                "ulsg": float(ulsg_loss.detach()),
                "total": float(total_loss.detach()),
            }
    scaler.scale(total_loss).backward()
    details.update(
        output_shape=list(output.seg_logit_samples.shape),
        output_dtype=str(output.seg_logit_samples.dtype),
        output_finite=bool(torch.isfinite(output.seg_logit_samples).all().item()),
        backward_completed=True,
        autocast_fp16=True,
    )
    return details, output


def audit_level(level: int, backbone: str, task_checkpoint: str) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    audit_weight_file(
        backbone,
        expected_size=OFFICIAL_BACKBONE_SIZE,
        expected_sha256=OFFICIAL_BACKBONE_SHA256,
        remote_path=OFFICIAL_BACKBONE_REMOTE_PATH,
    )
    audit_weight_file(
        task_checkpoint,
        expected_size=OFFICIAL_TASK_SIZE,
        expected_sha256=OFFICIAL_TASK_SHA256,
        remote_path=OFFICIAL_TASK_REMOTE_PATH,
    )
    model = build_gi_model(backbone, device="cpu")
    checkpoint, state = load_task_checkpoint(task_checkpoint)
    strict_load(model, state)
    del checkpoint, state
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    before = cuda_memory_snapshot()
    report: dict[str, Any] = {
        "level": level,
        "status": "pending",
        "before": before,
        "gpu": torch.cuda.get_device_name(0),
        "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
    }
    output = None
    started = time.perf_counter()
    try:
        model = model.to("cuda")
        synchronize_model_runtime_device(model, "cuda")
        torch.cuda.synchronize()
        report["model_resident"] = cuda_memory_snapshot()
        details, output = _run_level(model, level)
        torch.cuda.synchronize()
        report.update(details)
        report["status"] = "pass"
    except torch.OutOfMemoryError as error:
        report["status"] = "oom"
        report["exception_type"] = type(error).__name__
        report["exception"] = str(error)
        report["traceback"] = traceback.format_exc()
        try:
            report["oom_memory"] = cuda_memory_snapshot()
        except Exception as memory_error:
            report["oom_memory_error"] = repr(memory_error)
    finally:
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        report["elapsed_seconds"] = time.perf_counter() - started
        try:
            report["final_memory"] = cuda_memory_snapshot()
        except Exception as memory_error:
            report["final_memory_error"] = repr(memory_error)
        del output, model
        gc.collect()
        torch.cuda.empty_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", type=int, choices=range(0, 6), required=True)
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--task-checkpoint", required=True)
    args = parser.parse_args()
    report = audit_level(args.level, args.backbone, args.task_checkpoint)
    print("GPU_MEMORY_AUDIT=" + json.dumps(report, sort_keys=True))
    if report["status"] == "oom":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
