"""Geometry-identifiability attention calibration without pixel targets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.obb_geometry import patch_center_grid_torch

from .gi_outputs import GIPVLAux


@dataclass(frozen=True)
class GIPatchGeometry:
    inside_soft: torch.Tensor
    far_weight: torch.Tensor
    valid_sample: torch.Tensor
    positive_sample: torch.Tensor


def _size_pair(size: Sequence[int], name: str) -> tuple[int, int]:
    if len(size) != 2:
        raise ValueError(f"{name} must be (height, width)")
    height, width = int(size[0]), int(size[1])
    if height <= 0 or width <= 0:
        raise ValueError(f"{name} values must be positive")
    return height, width


def _smooth_far_weight(distance: torch.Tensor, margin: float) -> torch.Tensor:
    scaled = torch.clamp(distance / margin, min=0.0, max=1.0)
    return scaled.square() * (3.0 - 2.0 * scaled)


def build_gi_patch_geometry(
    obb_corners: torch.Tensor,
    obb_valid: torch.Tensor,
    image_spatial_size: Sequence[int],
    patch_grid_size: Sequence[int],
    *,
    soft_margin_pixels: float,
    confirmed_normal: torch.Tensor | None = None,
    annotation_known: torch.Tensor | None = None,
    minimum_half_extent: float = 1e-3,
) -> GIPatchGeometry:
    """Rasterize soft OBB union and distance-to-union on patch centers.

    OBB corners are training metadata. This function does not consume, infer, or
    synthesize a pixel-level segmentation target.
    """

    if obb_corners.ndim != 4 or obb_corners.shape[-2:] != (4, 2):
        raise ValueError("obb_corners must have shape [B, M, 4, 2]")
    if obb_valid.shape != obb_corners.shape[:2]:
        raise ValueError("obb_valid must have shape [B, M]")
    if not torch.is_floating_point(obb_corners):
        raise TypeError("obb_corners must be floating point")
    if soft_margin_pixels <= 0:
        raise ValueError("soft_margin_pixels must be positive")

    image_height, image_width = _size_pair(image_spatial_size, "image_spatial_size")
    grid_height, grid_width = _size_pair(patch_grid_size, "patch_grid_size")
    batch, instance_count = obb_valid.shape
    device, dtype = obb_corners.device, obb_corners.dtype

    points = patch_center_grid_torch(
        (image_height, image_width),
        (grid_height, grid_width),
        dtype=dtype,
        device=device,
    ).reshape(-1, 2)
    patch_count = points.shape[0]

    if confirmed_normal is None:
        confirmed_normal = torch.zeros(batch, dtype=torch.bool, device=device)
    else:
        confirmed_normal = confirmed_normal.to(device=device, dtype=torch.bool)
    if confirmed_normal.shape != (batch,):
        raise ValueError("confirmed_normal must have shape [B]")

    inside_soft = torch.zeros((batch, patch_count), dtype=dtype, device=device)
    far_weight = torch.zeros_like(inside_soft)
    positive_sample = torch.zeros(batch, dtype=torch.bool, device=device)
    inside_softness = max(float(soft_margin_pixels) / 4.0, 1e-6)

    for batch_index in range(batch):
        instance_inside = []
        instance_distance = []
        for instance_index in range(instance_count):
            if not bool(obb_valid[batch_index, instance_index].item()):
                continue
            corners = obb_corners[batch_index, instance_index]
            if not bool(torch.isfinite(corners).all().item()):
                continue
            center = corners.mean(dim=0)
            offsets = corners - center
            covariance = offsets.transpose(0, 1) @ offsets / 4.0
            eigenvalues, axes = torch.linalg.eigh(covariance)
            if not bool(torch.isfinite(eigenvalues).all().item()):
                continue
            corner_local = offsets @ axes
            half_extents = corner_local.abs().amax(dim=0)
            if not bool((half_extents > minimum_half_extent).all().item()):
                continue

            point_local = (points - center) @ axes
            signed_inside = (half_extents - point_local.abs()).amin(dim=-1)
            instance_inside.append(torch.sigmoid(signed_inside / inside_softness))
            outside_components = F.relu(point_local.abs() - half_extents)
            instance_distance.append(torch.linalg.vector_norm(outside_components, dim=-1))

        if instance_inside:
            positive_sample[batch_index] = True
            stacked_inside = torch.stack(instance_inside, dim=0)
            inside_soft[batch_index] = 1.0 - torch.prod(1.0 - stacked_inside, dim=0)
            nearest_distance = torch.stack(instance_distance, dim=0).amin(dim=0)
            far_weight[batch_index] = _smooth_far_weight(
                nearest_distance, float(soft_margin_pixels)
            )
        elif bool(confirmed_normal[batch_index].item()):
            far_weight[batch_index].fill_(1.0)

    structural_valid = positive_sample | confirmed_normal
    if annotation_known is None:
        valid_sample = structural_valid
    else:
        annotation_known = annotation_known.to(device=device, dtype=torch.bool)
        if annotation_known.shape != (batch,):
            raise ValueError("annotation_known must have shape [B]")
        valid_sample = structural_valid & annotation_known

    return GIPatchGeometry(
        inside_soft=inside_soft,
        far_weight=far_weight,
        valid_sample=valid_sample,
        positive_sample=positive_sample & valid_sample,
    )


def _masked_mean(values: torch.Tensor, sample_mask: torch.Tensor) -> torch.Tensor:
    if bool(sample_mask.any().item()):
        return values[sample_mask].mean()
    return values.sum() * 0.0


class GIAttentionCriterion(nn.Module):
    """Calibrate lesion-text attention against identifiable OBB geometry."""

    def __init__(
        self,
        *,
        far_weight: float = 1.0,
        inside_weight: float = 0.5,
        conflict_weight: float = 0.1,
        std_guard_weight: float = 0.01,
        min_inside_mass: float = 0.35,
        std_floor: float = 0.25,
        max_mean_std: float = 0.8,
        soft_margin_pixels: float = 32.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        if min(far_weight, inside_weight, conflict_weight, std_guard_weight) < 0:
            raise ValueError("Loss weights must be non-negative")
        if not 0 <= min_inside_mass <= 1:
            raise ValueError("min_inside_mass must be in [0, 1]")
        if min(std_floor, max_mean_std, soft_margin_pixels, eps) <= 0:
            raise ValueError("Std thresholds, margin, and eps must be positive")
        self.lambda_far = float(far_weight)
        self.lambda_inside = float(inside_weight)
        self.lambda_conflict = float(conflict_weight)
        self.lambda_guard = float(std_guard_weight)
        self.min_inside_mass = float(min_inside_mass)
        self.std_floor = float(std_floor)
        self.max_mean_std = float(max_mean_std)
        self.soft_margin_pixels = float(soft_margin_pixels)
        self.eps = float(eps)

    def forward(
        self,
        gi_aux: GIPVLAux,
        obb_corners: torch.Tensor,
        obb_valid: torch.Tensor,
        image_spatial_size: Sequence[int],
        patch_grid_size: Sequence[int],
        *,
        confirmed_normal: torch.Tensor | None = None,
        annotation_known: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        gi_aux.validate()
        attention = gi_aux.spatial_attention
        score_std = gi_aux.spatial_score_std
        if attention.shape != score_std.shape:
            raise ValueError("Attention and score std shapes must match")
        if not torch.isfinite(attention).all() or not torch.isfinite(score_std).all():
            raise FloatingPointError("GI auxiliary statistics contain NaN or Inf")
        if bool((attention < 0).any().item()) or bool((score_std < 0).any().item()):
            raise ValueError("Attention and score std must be non-negative")

        grid_height, grid_width = _size_pair(patch_grid_size, "patch_grid_size")
        if attention.shape[-1] != grid_height * grid_width:
            raise ValueError("P must equal patch_grid_height * patch_grid_width")
        geometry = build_gi_patch_geometry(
            obb_corners.to(device=attention.device, dtype=attention.dtype),
            obb_valid.to(device=attention.device, dtype=torch.bool),
            image_spatial_size,
            patch_grid_size,
            soft_margin_pixels=self.soft_margin_pixels,
            confirmed_normal=confirmed_normal,
            annotation_known=annotation_known,
        )

        patch_attention = attention / (attention.sum(dim=-1, keepdim=True) + self.eps)
        inside_mass = (
            patch_attention * geometry.inside_soft[:, None, :]
        ).sum(dim=-1)
        far_mass = (
            patch_attention * geometry.far_weight[:, None, :]
        ).sum(dim=-1)

        loss_far_attention = _masked_mean(far_mass, geometry.valid_sample)
        inside_band = F.relu(self.min_inside_mass - inside_mass)
        loss_inside_band = _masked_mean(inside_band, geometry.positive_sample)

        conflict_map = (
            patch_attention.detach()
            * geometry.far_weight[:, None, :]
            * F.relu(self.std_floor - score_std)
        )
        loss_low_uncertainty_conflict = _masked_mean(
            conflict_map, geometry.valid_sample
        )

        sample_layer_mean_std = score_std.mean(dim=-1)
        guard = F.relu(sample_layer_mean_std - self.max_mean_std).square()
        loss_std_guard = _masked_mean(guard, geometry.valid_sample)

        loss_total = (
            self.lambda_far * loss_far_attention
            + self.lambda_inside * loss_inside_band
            + self.lambda_conflict * loss_low_uncertainty_conflict
            + self.lambda_guard * loss_std_guard
        )
        scalar_outputs = (
            loss_total,
            loss_far_attention,
            loss_inside_band,
            loss_low_uncertainty_conflict,
            loss_std_guard,
        )
        if not all(bool(torch.isfinite(value).item()) for value in scalar_outputs):
            raise FloatingPointError("GI attention loss contains NaN or Inf")

        return {
            "loss_gi_total": loss_total,
            "loss_gi_far_attention": loss_far_attention,
            "loss_gi_inside_band": loss_inside_band,
            "loss_gi_low_uncertainty_conflict": loss_low_uncertainty_conflict,
            "loss_gi_std_guard": loss_std_guard,
            "mean_inside_attention_mass": _masked_mean(
                inside_mass, geometry.positive_sample
            ),
            "mean_far_attention_mass": _masked_mean(
                far_mass, geometry.valid_sample
            ),
            "mean_score_std": _masked_mean(
                sample_layer_mean_std, geometry.valid_sample
            ),
            "valid_sample": geometry.valid_sample,
        }
