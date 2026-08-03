"""Soft OBB instance supports and explicit annotation-status handling."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Mapping, Sequence

import torch

from utils.obb_geometry import patch_center_grid_torch


class SampleAnnotationStatus(IntEnum):
    POSITIVE_WITH_OBB = 0
    CONFIRMED_NORMAL = 1
    MISSING_OR_UNKNOWN = 2
    INVALID_ANNOTATION = 3


STATUS_NAMES = {
    "positive_with_obb": SampleAnnotationStatus.POSITIVE_WITH_OBB,
    "confirmed_normal": SampleAnnotationStatus.CONFIRMED_NORMAL,
    "missing_or_unknown": SampleAnnotationStatus.MISSING_OR_UNKNOWN,
    "invalid_annotation": SampleAnnotationStatus.INVALID_ANNOTATION,
}


def parse_annotation_status(annotation_provenance: Mapping) -> SampleAnnotationStatus:
    """Resolve status without treating an empty OBB list as normal by default."""

    explicit = annotation_provenance.get("sample_status")
    if explicit in STATUS_NAMES:
        return STATUS_NAMES[explicit]
    obb_provenance = annotation_provenance.get("obb", {})
    generator_status = obb_provenance.get("status", "unknown")
    if generator_status in {"ok", "partial"}:
        return SampleAnnotationStatus.POSITIVE_WITH_OBB
    if generator_status in {"failed", "degenerate", "invalid"}:
        return SampleAnnotationStatus.INVALID_ANNOTATION
    # Empty, missing, and unknown are never promoted to confirmed normal.
    return SampleAnnotationStatus.MISSING_OR_UNKNOWN


def status_tensor_from_provenance(
    provenance_batch: Sequence[Mapping], *, device: torch.device | str | None = None
) -> torch.Tensor:
    return torch.tensor(
        [int(parse_annotation_status(item)) for item in provenance_batch],
        dtype=torch.long,
        device=device,
    )


@dataclass
class InstanceResponsibility:
    support: torch.Tensor
    responsibility: torch.Tensor
    far_weight: torch.Tensor
    valid_instance: torch.Tensor

    def validate(self) -> None:
        if self.support.ndim != 4:
            raise ValueError("support must have shape [B, M, H, W]")
        if self.responsibility.shape != self.support.shape:
            raise ValueError("responsibility must match support")
        if self.far_weight.shape != (
            self.support.shape[0],
            self.support.shape[2],
            self.support.shape[3],
        ):
            raise ValueError("far_weight must have shape [B, H, W]")
        if self.valid_instance.shape != self.support.shape[:2]:
            raise ValueError("valid_instance must have shape [B, M]")


def _smoothstep(unit_interval: torch.Tensor) -> torch.Tensor:
    return unit_interval.square() * (3.0 - 2.0 * unit_interval)


def build_instance_responsibility(
    obb_corners: torch.Tensor,
    obb_valid: torch.Tensor,
    image_spatial_size: Sequence[int],
    *,
    support_margin_pixels: float,
    far_margin_pixels: float,
    eps: float = 1e-6,
    minimum_half_extent: float = 1e-3,
) -> InstanceResponsibility:
    """Build bounded soft supports, normalized responsibilities, and far weights."""

    if obb_corners.ndim != 4 or obb_corners.shape[-2:] != (4, 2):
        raise ValueError("obb_corners must have shape [B, M, 4, 2]")
    if obb_valid.shape != obb_corners.shape[:2]:
        raise ValueError("obb_valid must have shape [B, M]")
    if support_margin_pixels <= 0 or far_margin_pixels <= 0 or eps <= 0:
        raise ValueError("margins and eps must be positive")
    height, width = int(image_spatial_size[0]), int(image_spatial_size[1])
    if height <= 0 or width <= 0:
        raise ValueError("image_spatial_size must be positive")

    corners_all = obb_corners.float()
    batch, instance_count = obb_valid.shape
    device = corners_all.device
    points = patch_center_grid_torch(
        (height, width), (height, width), dtype=torch.float32, device=device
    ).reshape(-1, 2)
    support = torch.zeros(
        (batch, instance_count, height * width), dtype=torch.float32, device=device
    )
    distance = torch.full_like(support, float("inf"))
    valid_instance = torch.zeros(
        (batch, instance_count), dtype=torch.bool, device=device
    )

    if instance_count == 0:
        output = InstanceResponsibility(
            support=support.reshape(batch, 0, height, width),
            responsibility=support.reshape(batch, 0, height, width),
            far_weight=torch.zeros((batch, height, width), dtype=torch.float32, device=device),
            valid_instance=valid_instance,
        )
        output.validate()
        return output

    for batch_index in range(batch):
        for instance_index in range(instance_count):
            if not bool(obb_valid[batch_index, instance_index].item()):
                continue
            corners = corners_all[batch_index, instance_index]
            if not bool(torch.isfinite(corners).all().item()):
                continue
            center = corners.mean(dim=0)
            offsets = corners - center
            covariance = offsets.transpose(0, 1) @ offsets / 4.0
            eigenvalues, axes = torch.linalg.eigh(covariance)
            half_extents = ((offsets @ axes).abs()).amax(dim=0)
            if not bool(torch.isfinite(eigenvalues).all().item()):
                continue
            if not bool((half_extents > minimum_half_extent).all().item()):
                continue

            point_local = (points - center) @ axes
            signed_inside = (half_extents - point_local.abs()).amin(dim=-1)
            support_unit = torch.clamp(
                (signed_inside + support_margin_pixels) / support_margin_pixels,
                min=0.0,
                max=1.0,
            )
            support[batch_index, instance_index] = _smoothstep(support_unit)
            outside_components = torch.relu(point_local.abs() - half_extents)
            distance[batch_index, instance_index] = torch.linalg.vector_norm(
                outside_components, dim=-1
            )
            valid_instance[batch_index, instance_index] = True

    support_sum = support.sum(dim=1, keepdim=True)
    responsibility = support / (support_sum + eps)
    nearest_distance = distance.amin(dim=1)
    nearest_distance = torch.where(
        torch.isfinite(nearest_distance), nearest_distance, torch.zeros_like(nearest_distance)
    )
    far_unit = torch.clamp(nearest_distance / far_margin_pixels, min=0.0, max=1.0)
    far_weight = _smoothstep(far_unit)
    far_weight = torch.where(
        valid_instance.any(dim=1, keepdim=False)[:, None],
        far_weight,
        torch.zeros_like(far_weight),
    )

    output = InstanceResponsibility(
        support=support.reshape(batch, instance_count, height, width),
        responsibility=responsibility.reshape(batch, instance_count, height, width),
        far_weight=far_weight.reshape(batch, height, width),
        valid_instance=valid_instance,
    )
    output.validate()
    return output
