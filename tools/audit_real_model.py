"""Offline real-model construction and synthetic forward audit for Stage 5.

This module never downloads weights at import time. Callers must provide the
two already-audited official files explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping
from unittest.mock import patch

import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.main_utils import CfgNode, load_cfg_from_cfg_file  # noqa: E402


OFFICIAL_REPO_ID = "TahaKoleilat/MedCLIPSeg"
OFFICIAL_BACKBONE_REMOTE_PATH = "checkpoints/unimed_clip_vit_b16.pt"
OFFICIAL_TASK_REMOTE_PATH = (
    "BUSI_10/trained_models/seed666/"
    "MedCLIPSeg_unimedclip_ViT-B-16_latest.pth"
)
OFFICIAL_BACKBONE_SHA256 = (
    "bfdce18ca2473c56717d114f838d9fbd1601f3a4ca398d0e40d92f662a2f2842"
)
OFFICIAL_TASK_SHA256 = (
    "c77ff3fc11f77b09a1fa5ac61fab9489642eca6f380b2cfda2271328685ba873"
)
OFFICIAL_BACKBONE_SIZE = 2_351_297_307
OFFICIAL_TASK_SIZE = 1_008_268_370


def enforce_foundation_only(task_checkpoint: str | Path | None) -> None:
    """Reject every task-level checkpoint in the formal weak-supervision path."""

    if task_checkpoint is not None:
        raise RuntimeError(
            "foundation_only forbids task checkpoints, including official BUSI "
            "MedCLIPSeg checkpoints trained with pixel masks"
        )


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit_weight_file(
    path: str | Path,
    *,
    expected_size: int,
    expected_sha256: str,
    remote_path: str,
) -> dict[str, Any]:
    resolved = Path(path).resolve(strict=True)
    size = resolved.stat().st_size
    digest = sha256_file(resolved)
    if size != expected_size or digest != expected_sha256:
        raise RuntimeError(
            f"Official-weight identity mismatch for {resolved}: "
            f"size={size}, sha256={digest}"
        )
    return {
        "path": str(resolved),
        "filename": resolved.name,
        "repo_id": OFFICIAL_REPO_ID,
        "remote_path": remote_path,
        "size_bytes": size,
        "sha256": digest,
        "mtime": resolved.stat().st_mtime,
        "already_local": True,
        "downloaded_by_stage5": False,
    }


def _deep_merge(destination: dict[str, Any], source: Mapping[str, Any]) -> None:
    for key, value in source.items():
        if isinstance(value, Mapping) and isinstance(destination.get(key), dict):
            _deep_merge(destination[key], value)
        else:
            destination[key] = value


def load_gi_config(device: str) -> CfgNode:
    """Layer the independent GI schema over the unchanged official BUSI config."""

    with (ROOT / "configs/BUSI.yaml").open("r", encoding="utf-8") as handle:
        merged = yaml.safe_load(handle)
    with (ROOT / "configs/GI_PVLSEG_BUSI.yaml").open(
        "r", encoding="utf-8"
    ) as handle:
        independent = yaml.safe_load(handle)
    _deep_merge(merged, independent)
    merged["MODEL"]["DEVICE"] = device
    return CfgNode(merged)


def load_original_config(device: str) -> CfgNode:
    config = load_cfg_from_cfg_file(str(ROOT / "configs/BUSI.yaml"))
    config.MODEL.DEVICE = device
    return config


def build_original_model(backbone_path: str | Path, *, device: str = "cpu"):
    from trainers import medclipseg_unimedclip as original_module

    config = load_original_config(device)
    with patch.object(
        original_module, "download_checkpoint", return_value=str(backbone_path)
    ):
        return original_module.build_medclipseg_unimedclip(config)


def build_gi_model(backbone_path: str | Path, *, device: str = "cpu"):
    from trainers import gi_pvlseg_unimedclip as gi_module

    config = load_gi_config(device)
    with patch.object(
        gi_module, "download_gi_checkpoint", return_value=str(backbone_path)
    ):
        return gi_module.build_gi_pvlseg_unimedclip(config)


def load_task_checkpoint(path: str | Path) -> tuple[dict[str, Any], Mapping[str, torch.Tensor]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise TypeError("Official task checkpoint must be a dict containing 'model'")
    state_dict = checkpoint["model"]
    if not isinstance(state_dict, Mapping):
        raise TypeError("checkpoint['model'] must be a state dict mapping")
    return checkpoint, state_dict


def strict_load(model, state_dict: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    model_state = model.state_dict()
    missing = sorted(set(model_state) - set(state_dict))
    unexpected = sorted(set(state_dict) - set(model_state))
    shape_mismatch = sorted(
        key
        for key in set(model_state) & set(state_dict)
        if tuple(model_state[key].shape) != tuple(state_dict[key].shape)
    )
    if missing or unexpected or shape_mismatch:
        raise RuntimeError(
            "Strict checkpoint audit failed before load: "
            f"missing={len(missing)}, unexpected={len(unexpected)}, "
            f"shape_mismatch={len(shape_mismatch)}"
        )
    result = model.load_state_dict(state_dict, strict=True)
    return {
        "missing_keys": list(result.missing_keys),
        "unexpected_keys": list(result.unexpected_keys),
        "shape_mismatch_keys": shape_mismatch,
        "strict": True,
    }


def parameter_audit(model) -> dict[str, Any]:
    trainable_names = [name for name, value in model.named_parameters() if value.requires_grad]
    frozen_names = [name for name, value in model.named_parameters() if not value.requires_grad]
    allowed_trainable = ("pvl_adapters", "mask_head", "upscale")
    unexpected_trainable = [
        name for name in trainable_names if not any(part in name for part in allowed_trainable)
    ]
    missing_trainable_groups = [
        group for group in allowed_trainable if not any(group in name for name in trainable_names)
    ]
    return {
        "total_parameters": sum(value.numel() for value in model.parameters()),
        "trainable_parameters": sum(
            value.numel() for value in model.parameters() if value.requires_grad
        ),
        "parameter_tensor_count": len(list(model.parameters())),
        "state_dict_entries": len(model.state_dict()),
        "trainable_tensor_count": len(trainable_names),
        "frozen_tensor_count": len(frozen_names),
        "unexpected_trainable": unexpected_trainable,
        "missing_trainable_groups": missing_trainable_groups,
        "vision_encoder_frozen": not any(
            value.requires_grad
            for name, value in model.named_parameters()
            if name.startswith("vision_model.")
        ),
        "text_encoder_frozen": not any(
            value.requires_grad
            for name, value in model.named_parameters()
            if name.startswith("text_model.")
        ),
    }


def tensor_audit(tensor: torch.Tensor) -> dict[str, Any]:
    detached = tensor.detach().float()
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "device": str(tensor.device),
        "finite": bool(torch.isfinite(detached).all().item()),
        "minimum": float(detached.min().item()),
        "maximum": float(detached.max().item()),
        "mean": float(detached.mean().item()),
    }


def cuda_memory_snapshot() -> dict[str, float] | None:
    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info()
    return {
        "allocated_mib": torch.cuda.memory_allocated() / 2**20,
        "reserved_mib": torch.cuda.memory_reserved() / 2**20,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "driver_free_mib": free / 2**20,
        "driver_total_mib": total / 2**20,
    }


def synthetic_forward(model, *, model_kind: str, num_samples: int) -> dict[str, Any]:
    device = next(model.parameters()).device
    image = torch.randn(1, 3, 224, 224, device=device)
    text = ["breast lesion"]
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.no_grad():
        output = model(image, text, num_samples=num_samples)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    expected = (
        [num_samples, 1, 224, 224]
        if model_kind == "original"
        else [1, num_samples, 224, 224]
    )
    if list(output.shape) != expected:
        raise AssertionError(f"Unexpected {model_kind} posterior shape: {list(output.shape)}")
    return {
        "output": tensor_audit(output),
        "elapsed_seconds": elapsed,
        "memory": cuda_memory_snapshot(),
    }


def synchronize_model_runtime_device(model, device: str | torch.device) -> None:
    """Keep the official model's cached device metadata aligned after ``to``."""

    resolved = torch.device(device)
    model.device = resolved
    if hasattr(model, "cfg") and hasattr(model.cfg, "MODEL"):
        model.cfg.MODEL.DEVICE = str(resolved)


def checkpoint_schema(checkpoint: Mapping[str, Any], state_dict: Mapping[str, torch.Tensor]):
    return {
        "top_level_type": type(checkpoint).__name__,
        "top_level_keys": list(checkpoint),
        "state_dict_type": type(state_dict).__name__,
        "state_dict_entries": len(state_dict),
        "state_tensor_numel": sum(value.numel() for value in state_dict.values()),
        "contains_optimizer": checkpoint.get("optimizer") is not None,
        "contains_scheduler": checkpoint.get("scheduler") is not None,
        "epoch": checkpoint.get("epoch"),
        "best_loss": checkpoint.get("best_loss"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("original", "gi"), required=True)
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--task-checkpoint", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--forward", action="store_true")
    args = parser.parse_args()

    weights = {
        "backbone": audit_weight_file(
            args.backbone,
            expected_size=OFFICIAL_BACKBONE_SIZE,
            expected_sha256=OFFICIAL_BACKBONE_SHA256,
            remote_path=OFFICIAL_BACKBONE_REMOTE_PATH,
        ),
        "task_checkpoint": audit_weight_file(
            args.task_checkpoint,
            expected_size=OFFICIAL_TASK_SIZE,
            expected_sha256=OFFICIAL_TASK_SHA256,
            remote_path=OFFICIAL_TASK_REMOTE_PATH,
        ),
    }
    builder = build_original_model if args.model == "original" else build_gi_model
    model = builder(args.backbone, device="cpu")
    checkpoint, state_dict = load_task_checkpoint(args.task_checkpoint)
    load_report = strict_load(model, state_dict)
    schema = checkpoint_schema(checkpoint, state_dict)
    del checkpoint, state_dict
    if args.device == "cuda":
        model = model.to("cuda")
        synchronize_model_runtime_device(model, "cuda")
    report = {
        "model_kind": args.model,
        "weights": weights,
        "checkpoint": schema,
        "strict_load": load_report,
        "parameters": parameter_audit(model),
        "forward": synthetic_forward(
            model, model_kind=args.model, num_samples=args.num_samples
        )
        if args.forward
        else None,
        "offline_flags": {
            "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
            "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
        },
    }
    print("REAL_MODEL_AUDIT=" + json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
