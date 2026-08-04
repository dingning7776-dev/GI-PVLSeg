"""Tensor-byte accounting for a Stage 6 model, gradients, and Adam state."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence

import torch


def nested_tensor_bytes(value: object) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, Mapping):
        return sum(nested_tensor_bytes(child) for child in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return sum(nested_tensor_bytes(child) for child in value)
    return 0


def optimizer_memory_report(model, optimizer) -> dict[str, int | float]:
    model_bytes = sum(value.numel() * value.element_size() for value in model.parameters())
    trainable_bytes = sum(
        value.numel() * value.element_size()
        for value in model.parameters()
        if value.requires_grad
    )
    gradient_bytes = sum(
        value.grad.numel() * value.grad.element_size()
        for value in model.parameters()
        if value.grad is not None
    )
    optimizer_bytes = nested_tensor_bytes(optimizer.state)
    return {
        "model_parameter_bytes": model_bytes,
        "trainable_parameter_bytes": trainable_bytes,
        "gradient_bytes": gradient_bytes,
        "optimizer_state_bytes": optimizer_bytes,
        "model_parameter_mib": model_bytes / 2**20,
        "trainable_parameter_mib": trainable_bytes / 2**20,
        "gradient_mib": gradient_bytes / 2**20,
        "optimizer_state_mib": optimizer_bytes / 2**20,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage6-checkpoint", required=True)
    args = parser.parse_args()
    checkpoint = torch.load(args.stage6_checkpoint, map_location="cpu", weights_only=False)
    required = {"format_version", "model", "optimizer"}
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise RuntimeError("Not a valid Stage 6 checkpoint")
    report = {
        "model_state_bytes": nested_tensor_bytes(checkpoint["model"]),
        "optimizer_state_bytes": nested_tensor_bytes(checkpoint["optimizer"]["state"]),
    }
    report.update({f"{key}_mib": value / 2**20 for key, value in list(report.items())})
    print("GI_OPTIMIZER_MEMORY=" + json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
