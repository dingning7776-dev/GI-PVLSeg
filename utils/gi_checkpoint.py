"""Strict, versioned checkpointing for the independent GI training path."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch


FORMAT_VERSION = 1
SYNTHETIC_MANIFEST_SHA256 = "SYNTHETIC_AUDIT_ONLY"
REQUIRED_KEYS = {
    "format_version",
    "model",
    "optimizer",
    "scheduler",
    "grad_scaler",
    "epoch",
    "global_step",
    "micro_step",
    "best_metric",
    "config_snapshot",
    "random_state_python",
    "random_state_numpy",
    "random_state_torch_cpu",
    "random_state_torch_cuda",
    "official_initialization_checkpoint",
    "official_initialization_sha256",
    "git_commit",
    "training_data_manifest_sha256",
}


def capture_random_state() -> dict[str, object]:
    return {
        "random_state_python": random.getstate(),
        "random_state_numpy": np.random.get_state(),
        "random_state_torch_cpu": torch.get_rng_state(),
        "random_state_torch_cuda": torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else None,
    }


def restore_random_state(checkpoint: Mapping[str, object]) -> None:
    random.setstate(checkpoint["random_state_python"])
    np.random.set_state(checkpoint["random_state_numpy"])
    torch.set_rng_state(checkpoint["random_state_torch_cpu"])
    cuda_state = checkpoint["random_state_torch_cuda"]
    if cuda_state is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("Checkpoint contains CUDA RNG state but CUDA is unavailable")
        torch.cuda.set_rng_state_all(cuda_state)


def build_checkpoint(
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    grad_scaler: torch.amp.GradScaler,
    epoch: int,
    global_step: int,
    micro_step: int,
    best_metric: float | None,
    config_snapshot: Mapping[str, Any],
    official_initialization_checkpoint: str,
    official_initialization_sha256: str,
    git_commit: str,
    training_data_manifest_sha256: str = SYNTHETIC_MANIFEST_SHA256,
) -> dict[str, object]:
    if micro_step != 0:
        raise RuntimeError(
            "Checkpoint saving is allowed only at an accumulation boundary"
        )
    checkpoint: dict[str, object] = {
        "format_version": FORMAT_VERSION,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "grad_scaler": grad_scaler.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "micro_step": int(micro_step),
        "best_metric": best_metric,
        "config_snapshot": dict(config_snapshot),
        "official_initialization_checkpoint": official_initialization_checkpoint,
        "official_initialization_sha256": official_initialization_sha256,
        "git_commit": git_commit,
        "training_data_manifest_sha256": training_data_manifest_sha256,
    }
    checkpoint.update(capture_random_state())
    if set(checkpoint) != REQUIRED_KEYS:
        raise AssertionError("Internal checkpoint schema mismatch")
    return checkpoint


def save_checkpoint(path: str | Path, checkpoint: Mapping[str, object]) -> Path:
    missing = REQUIRED_KEYS - set(checkpoint)
    if missing:
        raise KeyError(f"Checkpoint missing required keys: {sorted(missing)}")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(dict(checkpoint), temporary)
    os.replace(temporary, destination)
    return destination


def _strict_model_load(model: torch.nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    shape_mismatch = sorted(
        key
        for key in set(expected) & set(state)
        if tuple(expected[key].shape) != tuple(state[key].shape)
    )
    if missing or unexpected or shape_mismatch:
        raise RuntimeError(
            "Strict GI checkpoint mismatch: "
            f"missing={missing}, unexpected={unexpected}, "
            f"shape_mismatch={shape_mismatch}"
        )
    model.load_state_dict(state, strict=True)


def load_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    grad_scaler: torch.amp.GradScaler,
    restore_rng: bool = True,
) -> dict[str, object]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError("GI checkpoint must be a mapping")
    missing = REQUIRED_KEYS - set(checkpoint)
    if missing:
        raise KeyError(f"Checkpoint missing required keys: {sorted(missing)}")
    if checkpoint["format_version"] != FORMAT_VERSION:
        raise RuntimeError("Unsupported GI checkpoint format_version")
    _strict_model_load(model, checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    grad_scaler.load_state_dict(checkpoint["grad_scaler"])
    if restore_rng:
        restore_random_state(checkpoint)
    return checkpoint
