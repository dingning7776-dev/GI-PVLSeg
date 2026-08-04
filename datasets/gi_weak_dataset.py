"""Strict Image + Text + OBB dataset for GI-PVLSeg weak training."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from tools.audit_gi_manifest import validate_manifest
from utils.obb_geometry import (
    SpatialTransformSpec,
    build_transform_matrix,
    transform_obbs,
    warp_image_cv2,
)
from utils.instance_responsibility import status_tensor_from_provenance


class GIWeakDataset(Dataset):
    """Weak-training dataset whose constructor has no pixel-target argument."""

    def __init__(
        self,
        manifest: str | Path,
        output_size: tuple[int, int] = (224, 224),
        transform_spec: SpatialTransformSpec | None = None,
        image_postprocess: Callable[[np.ndarray], torch.Tensor] | None = None,
    ) -> None:
        self.manifest_path = Path(manifest).resolve()
        self.records = validate_manifest(self.manifest_path)
        self.transform_spec = transform_spec or SpatialTransformSpec(output_size=output_size)
        if self.transform_spec.output_size != output_size:
            raise ValueError("output_size and transform_spec.output_size disagree")
        self.output_size = output_size
        self.image_postprocess = image_postprocess or self._default_image_postprocess

    @staticmethod
    def _default_image_postprocess(image: np.ndarray) -> torch.Tensor:
        image_float = np.ascontiguousarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(image_float).permute(2, 0, 1)
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=tensor.dtype)[:, None, None]
        standard_deviation = torch.tensor([0.229, 0.224, 0.225], dtype=tensor.dtype)[
            :, None, None
        ]
        return (tensor - mean) / standard_deviation

    def _resolve_image_path(self, value: str) -> Path:
        path = Path(value)
        if not path.is_absolute():
            path = self.manifest_path.parent / path
        return path.resolve()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        image_path = self._resolve_image_path(record["image_path"])
        with Image.open(image_path) as source:
            image = np.asarray(source.convert("RGB"))
        source_size = (int(image.shape[0]), int(image.shape[1]))
        expected_size = (record["original_height"], record["original_width"])
        if source_size != expected_size:
            raise ValueError(
                f"Image size mismatch for {record['sample_id']}: {source_size} != {expected_size}"
            )

        transform_matrix = build_transform_matrix(source_size, self.transform_spec)
        transformed_image = warp_image_cv2(
            image, transform_matrix, self.output_size
        )
        transformed_obbs = transform_obbs(record["obb_corners"], transform_matrix)

        return {
            "image": self.image_postprocess(transformed_image),
            "text": record["text"],
            "obb_corners": torch.as_tensor(transformed_obbs, dtype=torch.float32),
            "obb_valid": torch.ones((len(transformed_obbs),), dtype=torch.bool),
            "sample_id": record["sample_id"],
            "split": record["split"],
            "annotation_provenance": record["annotation_provenance"],
            "sample_status": status_tensor_from_provenance(
                [record["annotation_provenance"]]
            )[0],
            "transform_matrix": torch.as_tensor(transform_matrix, dtype=torch.float64),
            "original_size": torch.tensor(source_size, dtype=torch.int64),
        }

    @staticmethod
    def collate_fn(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        if not items:
            raise ValueError("Cannot collate an empty batch")
        batch_size = len(items)
        maximum_instances = max(item["obb_corners"].shape[0] for item in items)
        corners = torch.zeros((batch_size, maximum_instances, 4, 2), dtype=torch.float32)
        valid = torch.zeros((batch_size, maximum_instances), dtype=torch.bool)
        for item_index, item in enumerate(items):
            count = item["obb_corners"].shape[0]
            if count:
                corners[item_index, :count] = item["obb_corners"]
                valid[item_index, :count] = item["obb_valid"]
        return {
            "image": torch.stack([item["image"] for item in items]),
            "text": [item["text"] for item in items],
            "obb_corners": corners,
            "obb_valid": valid,
            "sample_id": [item["sample_id"] for item in items],
            "split": [item["split"] for item in items],
            "annotation_provenance": [item["annotation_provenance"] for item in items],
            "sample_status": torch.stack([item["sample_status"] for item in items]),
            "transform_matrix": torch.stack([item["transform_matrix"] for item in items]),
            "original_size": torch.stack([item["original_size"] for item in items]),
        }
