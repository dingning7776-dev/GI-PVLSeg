"""Scalar-only JSONL logging for synthetic GI training audits."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import torch


FORBIDDEN_LOG_KEYS = ("image", "obb", "text", "mask", "label", "ground_truth", "gt_path")


def scalar_value(value: object) -> float | int | bool | str | None:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError("Logs may contain scalar tensors only")
        return float(value.detach().cpu().item())
    if isinstance(value, (float, int, bool, str)) or value is None:
        return value
    raise TypeError(f"Unsupported log value type: {type(value).__name__}")


def sanitize_step_log(values: Mapping[str, object]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in values.items():
        lowered = key.lower()
        if any(token in lowered for token in FORBIDDEN_LOG_KEYS):
            raise ValueError(f"Forbidden training-log key: {key}")
        result[key] = scalar_value(value)
    return result


class ScalarJSONLLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, values: Mapping[str, object]) -> dict[str, object]:
        record = sanitize_step_log(values)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        return record
