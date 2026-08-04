"""Differentiable fp32 geometry moments for soft segmentation posteriors."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from utils.obb_geometry import patch_center_grid_torch


@dataclass
class PosteriorGeometryStats:
    mass: torch.Tensor
    center_xy: torch.Tensor
    covariance: torch.Tensor
    major_scale: torch.Tensor
    minor_scale: torch.Tensor
    orientation_vec: torch.Tensor
    anisotropy: torch.Tensor
    valid: torch.Tensor

    def validate(self) -> None:
        base = self.mass.shape
        if len(base) != 3:
            raise ValueError("mass must have shape [B, K, M]")
        if self.center_xy.shape != (*base, 2):
            raise ValueError("center_xy must have shape [B, K, M, 2]")
        if self.covariance.shape != (*base, 2, 2):
            raise ValueError("covariance must have shape [B, K, M, 2, 2]")
        for tensor in (self.major_scale, self.minor_scale, self.anisotropy, self.valid):
            if tensor.shape != base:
                raise ValueError("scalar geometry fields must have shape [B, K, M]")
        if self.orientation_vec.shape != (*base, 2):
            raise ValueError("orientation_vec must have shape [B, K, M, 2]")


@dataclass
class OBBGeometryTargets:
    center_xy: torch.Tensor
    half_major: torch.Tensor
    half_minor: torch.Tensor
    orientation_vec: torch.Tensor
    anisotropy: torch.Tensor
    valid: torch.Tensor

    def validate(self) -> None:
        base = self.half_major.shape
        if len(base) != 2:
            raise ValueError("OBB scalar geometry must have shape [B, M]")
        if self.center_xy.shape != (*base, 2):
            raise ValueError("OBB center must have shape [B, M, 2]")
        if self.half_minor.shape != base or self.anisotropy.shape != base:
            raise ValueError("OBB scalar fields must share [B, M]")
        if self.orientation_vec.shape != (*base, 2):
            raise ValueError("OBB orientation must have shape [B, M, 2]")
        if self.valid.shape != base:
            raise ValueError("OBB valid must have shape [B, M]")


@dataclass
class NormalizedPosteriorGeometry:
    center_offset_norm: torch.Tensor
    major_ratio: torch.Tensor
    minor_ratio: torch.Tensor
    valid: torch.Tensor


def _symmetric_2d_geometry(covariance: torch.Tensor, eps: float):
    xx = covariance[..., 0, 0]
    xy = 0.5 * (covariance[..., 0, 1] + covariance[..., 1, 0])
    yy = covariance[..., 1, 1]
    difference = xx - yy
    double_cross = 2.0 * xy
    # Analytic 2x2 geometry avoids eigenvector backward through ``eigh``.  A
    # strictly positive FP32 radicand is still required: masked/isotropic
    # instances otherwise evaluate sqrt(0), where a zero upstream derivative
    # becomes 0 * inf in SqrtBackward0.
    squared_gap = difference.square() + double_cross.square()
    discriminant = torch.sqrt(squared_gap + eps)
    trace = xx + yy
    major_eigenvalue = torch.clamp(0.5 * (trace + discriminant), min=0.0)
    minor_eigenvalue = torch.clamp(0.5 * (trace - discriminant), min=0.0)
    major_scale = torch.sqrt(major_eigenvalue.clamp_min(eps))
    minor_scale = torch.sqrt(minor_eigenvalue.clamp_min(eps))
    orientation_norm = torch.sqrt(squared_gap + eps)
    orientation_vec = torch.stack(
        (
            difference / orientation_norm,
            double_cross / orientation_norm,
        ),
        dim=-1,
    )
    anisotropy = (major_scale - minor_scale) / (
        major_scale + minor_scale + eps
    )
    return major_scale, minor_scale, orientation_vec, anisotropy


def compute_posterior_geometry(
    instance_probability_weights: torch.Tensor,
    *,
    eps: float = 1e-6,
    mass_floor: float = 1e-2,
) -> PosteriorGeometryStats:
    """Compute soft mass moments for [B, K, M, H, W] weights."""

    if instance_probability_weights.ndim != 5:
        raise ValueError("instance_probability_weights must have shape [B, K, M, H, W]")
    if eps <= 0 or mass_floor <= 0:
        raise ValueError("eps and mass_floor must be positive")
    weights = instance_probability_weights.float()
    if not torch.isfinite(weights).all():
        raise FloatingPointError("instance probability weights contain NaN or Inf")
    if bool((weights < 0).any().item()):
        raise ValueError("instance probability weights must be non-negative")

    batch, sample_count, instance_count, height, width = weights.shape
    coordinates = patch_center_grid_torch(
        (height, width), (height, width), dtype=torch.float32, device=weights.device
    )
    x_coordinate = coordinates[..., 0]
    y_coordinate = coordinates[..., 1]
    mass = weights.sum(dim=(-2, -1))
    denominator = mass + eps
    center_x = (weights * x_coordinate).sum(dim=(-2, -1)) / denominator
    center_y = (weights * y_coordinate).sum(dim=(-2, -1)) / denominator
    center = torch.stack((center_x, center_y), dim=-1)

    delta_x = x_coordinate - center_x[..., None, None]
    delta_y = y_coordinate - center_y[..., None, None]
    covariance_xx = (weights * delta_x.square()).sum(dim=(-2, -1)) / denominator
    covariance_xy = (weights * delta_x * delta_y).sum(dim=(-2, -1)) / denominator
    covariance_yy = (weights * delta_y.square()).sum(dim=(-2, -1)) / denominator
    covariance = torch.stack(
        (
            torch.stack((covariance_xx, covariance_xy), dim=-1),
            torch.stack((covariance_xy, covariance_yy), dim=-1),
        ),
        dim=-2,
    )
    major, minor, orientation, anisotropy = _symmetric_2d_geometry(covariance, eps)
    finite = (
        torch.isfinite(center).all(dim=-1)
        & torch.isfinite(covariance).all(dim=(-2, -1))
        & torch.isfinite(major)
        & torch.isfinite(minor)
    )
    valid = (mass >= mass_floor) & finite

    center = torch.where(valid[..., None], center, torch.zeros_like(center))
    covariance = torch.where(
        valid[..., None, None], covariance, torch.zeros_like(covariance)
    )
    major = torch.where(valid, major, torch.zeros_like(major))
    minor = torch.where(valid, minor, torch.zeros_like(minor))
    orientation = torch.where(
        valid[..., None], orientation, torch.zeros_like(orientation)
    )
    anisotropy = torch.where(valid, anisotropy, torch.zeros_like(anisotropy))
    output = PosteriorGeometryStats(
        mass=mass,
        center_xy=center,
        covariance=covariance,
        major_scale=major,
        minor_scale=minor,
        orientation_vec=orientation,
        anisotropy=anisotropy,
        valid=valid,
    )
    output.validate()
    return output


def compute_obb_geometry_targets(
    obb_corners: torch.Tensor,
    obb_valid: torch.Tensor,
    *,
    eps: float = 1e-6,
    minimum_half_extent: float = 1e-3,
) -> OBBGeometryTargets:
    """Compute order-invariant float OBB center, half-extents, and direction."""

    if obb_corners.ndim != 4 or obb_corners.shape[-2:] != (4, 2):
        raise ValueError("obb_corners must have shape [B, M, 4, 2]")
    if obb_valid.shape != obb_corners.shape[:2]:
        raise ValueError("obb_valid must have shape [B, M]")
    corners = obb_corners.float()
    finite = torch.isfinite(corners).all(dim=(-2, -1))
    safe_corners = torch.where(finite[..., None, None], corners, torch.zeros_like(corners))
    center = safe_corners.mean(dim=-2)
    offsets = safe_corners - center[..., None, :]
    covariance = torch.einsum("bmni,bmnj->bmij", offsets, offsets) / 4.0
    half_major, half_minor, orientation, anisotropy = _symmetric_2d_geometry(
        covariance, eps
    )
    valid = (
        obb_valid.to(dtype=torch.bool, device=corners.device)
        & finite
        & (half_minor > minimum_half_extent)
        & torch.isfinite(half_major)
    )
    center = torch.where(valid[..., None], center, torch.zeros_like(center))
    half_major = torch.where(valid, half_major, torch.zeros_like(half_major))
    half_minor = torch.where(valid, half_minor, torch.zeros_like(half_minor))
    orientation = torch.where(
        valid[..., None], orientation, torch.zeros_like(orientation)
    )
    anisotropy = torch.where(valid, anisotropy, torch.zeros_like(anisotropy))
    output = OBBGeometryTargets(
        center_xy=center,
        half_major=half_major,
        half_minor=half_minor,
        orientation_vec=orientation,
        anisotropy=anisotropy,
        valid=valid,
    )
    output.validate()
    return output


def normalize_posterior_geometry(
    posterior: PosteriorGeometryStats,
    target: OBBGeometryTargets,
    *,
    eps: float = 1e-6,
) -> NormalizedPosteriorGeometry:
    posterior.validate()
    target.validate()
    if posterior.mass.shape[0] != target.valid.shape[0] or posterior.mass.shape[2] != target.valid.shape[1]:
        raise ValueError("Posterior and OBB batch/instance axes must match")
    delta = posterior.center_xy - target.center_xy[:, None, :, :]
    target_orientation = target.orientation_vec
    theta = 0.5 * torch.atan2(target_orientation[..., 1], target_orientation[..., 0])
    cosine = torch.cos(theta)[:, None, :]
    sine = torch.sin(theta)[:, None, :]
    local_major = cosine * delta[..., 0] + sine * delta[..., 1]
    local_minor = -sine * delta[..., 0] + cosine * delta[..., 1]
    center_offset = torch.stack(
        (
            local_major / (target.half_major[:, None, :] + eps),
            local_minor / (target.half_minor[:, None, :] + eps),
        ),
        dim=-1,
    )
    major_ratio = posterior.major_scale / (target.half_major[:, None, :] + eps)
    minor_ratio = posterior.minor_scale / (target.half_minor[:, None, :] + eps)
    valid = posterior.valid & target.valid[:, None, :]
    return NormalizedPosteriorGeometry(
        center_offset_norm=center_offset,
        major_ratio=major_ratio,
        minor_ratio=minor_ratio,
        valid=valid,
    )


def band_penalty(value: torch.Tensor, lower: float, upper: float) -> torch.Tensor:
    if lower > upper:
        raise ValueError("band lower bound cannot exceed upper bound")
    return torch.relu(torch.as_tensor(lower, dtype=value.dtype, device=value.device) - value) + torch.relu(
        value - torch.as_tensor(upper, dtype=value.dtype, device=value.device)
    )
