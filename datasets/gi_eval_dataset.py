"""Pixel-target loader restricted to GI-PVLSeg validation and test phases."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from datasets.gi_weak_dataset import GIWeakDataset
from utils.obb_geometry import warp_image_cv2


class GIEvalDataset(Dataset):
    def __init__(
        self,
        manifest: str | Path,
        ground_truth_dir: str | Path,
        phase: str,
        output_size: tuple[int, int] = (224, 224),
    ) -> None:
        normalized_phase = phase.lower()
        if normalized_phase not in {"validation", "val", "test"}:
            raise ValueError("GIEvalDataset is restricted to validation/test")
        self.phase = normalized_phase
        self.ground_truth_dir = Path(ground_truth_dir).resolve()
        self.weak_view = GIWeakDataset(manifest, output_size=output_size)
        self.output_size = output_size

    def __len__(self) -> int:
        return len(self.weak_view)

    def _target_path(self, sample_id: str) -> Path:
        candidates = [
            self.ground_truth_dir / f"{sample_id}{extension}"
            for extension in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
        ]
        existing = [path for path in candidates if path.is_file()]
        if len(existing) != 1:
            raise FileNotFoundError(
                f"Expected exactly one validation/test target for {sample_id}, found {len(existing)}"
            )
        return existing[0]

    def __getitem__(self, index: int) -> dict[str, Any]:
        weak_item = self.weak_view[index]
        target_path = self._target_path(weak_item["sample_id"])
        with Image.open(target_path) as source:
            target = np.asarray(source.convert("L"))
        transformed_target = warp_image_cv2(
            target,
            weak_item["transform_matrix"].numpy(),
            self.output_size,
            interpolation=cv2.INTER_NEAREST,
        )
        return {
            "image": weak_item["image"],
            "text": weak_item["text"],
            "ground_truth_mask": torch.from_numpy(
                np.ascontiguousarray(transformed_target > 127)
            ).to(torch.uint8),
            "sample_id": weak_item["sample_id"],
            "phase": self.phase,
            "original_size": weak_item["original_size"],
        }

    @staticmethod
    def collate_fn(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return {
            "image": torch.stack([item["image"] for item in items]),
            "text": [item["text"] for item in items],
            "ground_truth_mask": torch.stack(
                [item["ground_truth_mask"] for item in items]
            ),
            "sample_id": [item["sample_id"] for item in items],
            "phase": [item["phase"] for item in items],
            "original_size": torch.stack([item["original_size"] for item in items]),
        }
