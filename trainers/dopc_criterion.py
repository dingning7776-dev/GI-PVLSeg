"""Distribution-level OBB posterior constraint on soft coarse geometry."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn

from trainers.posterior_outputs import DOPCLossOutput, posterior_probability_stats
from utils.instance_responsibility import (
    SampleAnnotationStatus,
    build_instance_responsibility,
)
from utils.posterior_geometry import (
    band_penalty,
    compute_obb_geometry_targets,
    compute_posterior_geometry,
    normalize_posterior_geometry,
)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if bool(mask.any().item()):
        return values[mask].mean()
    return values.sum() * 0.0


def _sample_axis_mean(values: torch.Tensor, mask: torch.Tensor, eps: float):
    trailing_dims = values.ndim - mask.ndim
    expanded_mask = mask
    for _ in range(trailing_dims):
        expanded_mask = expanded_mask.unsqueeze(-1)
    denominator = mask.sum(dim=1).clamp_min(1).to(values.dtype)
    expanded_denominator = denominator
    for _ in range(trailing_dims):
        expanded_denominator = expanded_denominator.unsqueeze(-1)
    mean = (values * expanded_mask.to(values.dtype)).sum(dim=1) / (
        expanded_denominator + eps
    )
    return mean, mask.any(dim=1)


def _sample_axis_variance(
    values: torch.Tensor,
    mask: torch.Tensor,
    mean: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    trailing_dims = values.ndim - mask.ndim
    expanded_mask = mask
    expanded_mean = mean.unsqueeze(1)
    for _ in range(trailing_dims):
        expanded_mask = expanded_mask.unsqueeze(-1)
    denominator = mask.sum(dim=1).clamp_min(1).to(values.dtype)
    for _ in range(trailing_dims):
        denominator = denominator.unsqueeze(-1)
    return (
        (values - expanded_mean).square() * expanded_mask.to(values.dtype)
    ).sum(dim=1) / (denominator + eps)


def _anisotropy_gate(anisotropy: torch.Tensor, threshold: float) -> torch.Tensor:
    return torch.clamp(
        (anisotropy - threshold) / max(1.0 - threshold, 1e-6), min=0.0, max=1.0
    )


class DOPCCriterion(nn.Module):
    """Constrain posterior geometry moments without pixel-level OBB supervision."""

    def __init__(
        self,
        *,
        center_weight: float = 1.0,
        extent_weight: float = 1.0,
        orientation_weight: float = 0.5,
        variance_weight: float = 0.25,
        presence_weight: float = 0.5,
        far_background_weight: float = 0.5,
        center_tol_major: float = 0.25,
        center_tol_minor: float = 0.25,
        major_ratio_min: float = 0.25,
        major_ratio_max: float = 1.25,
        minor_ratio_min: float = 0.25,
        minor_ratio_max: float = 1.25,
        anisotropy_threshold: float = 0.15,
        presence_topk_ratio: float = 0.1,
        presence_min_topk: int = 4,
        presence_max_topk: int = 64,
        presence_floor: float = 0.6,
        instance_support_margin_pixels: float = 8.0,
        far_background_margin_pixels: float = 16.0,
        geometry_mass_floor: float = 1e-2,
        eps: float = 1e-6,
    ):
        super().__init__()
        loss_weights = (
            center_weight,
            extent_weight,
            orientation_weight,
            variance_weight,
            presence_weight,
            far_background_weight,
        )
        if min(loss_weights) < 0:
            raise ValueError("DOPC loss weights must be non-negative")
        if min(center_tol_major, center_tol_minor) < 0:
            raise ValueError("Center tolerances must be non-negative")
        if not (0 < major_ratio_min <= major_ratio_max):
            raise ValueError("Invalid major ratio band")
        if not (0 < minor_ratio_min <= minor_ratio_max):
            raise ValueError("Invalid minor ratio band")
        if not 0 <= anisotropy_threshold < 1:
            raise ValueError("anisotropy_threshold must be in [0, 1)")
        if not 0 < presence_topk_ratio <= 1:
            raise ValueError("presence_topk_ratio must be in (0, 1]")
        if not 1 <= presence_min_topk <= presence_max_topk:
            raise ValueError("Invalid presence top-k limits")
        if not 0 < presence_floor < 1:
            raise ValueError("presence_floor must be in (0, 1)")

        self.lambda_center = float(center_weight)
        self.lambda_extent = float(extent_weight)
        self.lambda_orientation = float(orientation_weight)
        self.lambda_variance = float(variance_weight)
        self.lambda_presence = float(presence_weight)
        self.lambda_far_background = float(far_background_weight)
        self.center_tol_major = float(center_tol_major)
        self.center_tol_minor = float(center_tol_minor)
        self.major_ratio_min = float(major_ratio_min)
        self.major_ratio_max = float(major_ratio_max)
        self.minor_ratio_min = float(minor_ratio_min)
        self.minor_ratio_max = float(minor_ratio_max)
        self.anisotropy_threshold = float(anisotropy_threshold)
        self.presence_topk_ratio = float(presence_topk_ratio)
        self.presence_min_topk = int(presence_min_topk)
        self.presence_max_topk = int(presence_max_topk)
        self.presence_floor = float(presence_floor)
        self.instance_support_margin_pixels = float(instance_support_margin_pixels)
        self.far_background_margin_pixels = float(far_background_margin_pixels)
        self.geometry_mass_floor = float(geometry_mass_floor)
        self.eps = float(eps)

    def forward(
        self,
        seg_logit_samples: torch.Tensor,
        obb_corners: torch.Tensor,
        obb_valid: torch.Tensor,
        sample_status: torch.Tensor,
        image_spatial_size: Sequence[int],
    ) -> DOPCLossOutput:
        if seg_logit_samples.ndim != 4:
            raise ValueError("seg_logit_samples must have shape [B, K, H, W]")
        batch, sample_count, height, width = seg_logit_samples.shape
        if tuple(image_spatial_size) != (height, width):
            raise ValueError("image_spatial_size must match posterior logits")
        if obb_corners.shape[0] != batch or obb_valid.shape[0] != batch:
            raise ValueError("Posterior and OBB batch axes must match")
        if sample_status.shape != (batch,):
            raise ValueError("sample_status must have shape [B]")
        status = sample_status.to(device=seg_logit_samples.device, dtype=torch.long)
        if bool(((status < 0) | (status > 3)).any().item()):
            raise ValueError("sample_status contains an unsupported value")

        probability_output = posterior_probability_stats(
            seg_logit_samples, eps=self.eps
        )
        probabilities = probability_output.probabilities
        posterior_mean = probability_output.posterior_mean
        responsibility = build_instance_responsibility(
            obb_corners.to(device=seg_logit_samples.device),
            obb_valid.to(device=seg_logit_samples.device),
            (height, width),
            support_margin_pixels=self.instance_support_margin_pixels,
            far_margin_pixels=self.far_background_margin_pixels,
            eps=self.eps,
        )
        target = compute_obb_geometry_targets(
            obb_corners.to(device=seg_logit_samples.device),
            obb_valid.to(device=seg_logit_samples.device),
            eps=self.eps,
        )
        instance_weights = (
            probabilities[:, :, None, :, :]
            * responsibility.responsibility[:, None, :, :, :]
        )
        geometry = compute_posterior_geometry(
            instance_weights, eps=self.eps, mass_floor=self.geometry_mass_floor
        )
        normalized = normalize_posterior_geometry(geometry, target, eps=self.eps)

        positive_sample = status == int(SampleAnnotationStatus.POSITIVE_WITH_OBB)
        confirmed_normal = status == int(SampleAnnotationStatus.CONFIRMED_NORMAL)
        unknown_sample = status == int(SampleAnnotationStatus.MISSING_OR_UNKNOWN)
        invalid_annotation = status == int(SampleAnnotationStatus.INVALID_ANNOTATION)
        applicable_instance = (
            positive_sample[:, None]
            & responsibility.valid_instance
            & target.valid
        )
        valid_geometry = normalized.valid & applicable_instance[:, None, :]

        mean_center, geometry_instance_valid = _sample_axis_mean(
            normalized.center_offset_norm, valid_geometry, self.eps
        )
        mean_major_ratio, _ = _sample_axis_mean(
            normalized.major_ratio, valid_geometry, self.eps
        )
        mean_minor_ratio, _ = _sample_axis_mean(
            normalized.minor_ratio, valid_geometry, self.eps
        )
        mean_orientation_raw, _ = _sample_axis_mean(
            geometry.orientation_vec, valid_geometry, self.eps
        )
        mean_anisotropy, _ = _sample_axis_mean(
            geometry.anisotropy, valid_geometry, self.eps
        )

        center_tolerance = torch.tensor(
            [self.center_tol_major, self.center_tol_minor],
            dtype=mean_center.dtype,
            device=mean_center.device,
        )
        center_instance_loss = torch.relu(mean_center.abs() - center_tolerance).mean(
            dim=-1
        )
        loss_center = _masked_mean(center_instance_loss, geometry_instance_valid)

        extent_instance_loss = 0.5 * (
            band_penalty(
                mean_major_ratio, self.major_ratio_min, self.major_ratio_max
            )
            + band_penalty(
                mean_minor_ratio, self.minor_ratio_min, self.minor_ratio_max
            )
        )
        loss_extent = _masked_mean(extent_instance_loss, geometry_instance_valid)

        mean_orientation_norm = torch.linalg.vector_norm(
            mean_orientation_raw, dim=-1
        )
        mean_orientation_unit = mean_orientation_raw / mean_orientation_norm.clamp_min(
            self.eps
        )[..., None]
        orientation_distance = 1.0 - (
            mean_orientation_unit * target.orientation_vec
        ).sum(dim=-1)
        orientation_gate = _anisotropy_gate(
            target.anisotropy, self.anisotropy_threshold
        ) * _anisotropy_gate(mean_anisotropy, self.anisotropy_threshold)
        orientation_instance_loss = orientation_distance * orientation_gate
        loss_orientation = _masked_mean(
            orientation_instance_loss, geometry_instance_valid
        )

        center_variance = _sample_axis_variance(
            normalized.center_offset_norm,
            valid_geometry,
            mean_center,
            self.eps,
        ).mean(dim=-1)
        major_variance = _sample_axis_variance(
            normalized.major_ratio,
            valid_geometry,
            mean_major_ratio,
            self.eps,
        )
        minor_variance = _sample_axis_variance(
            normalized.minor_ratio,
            valid_geometry,
            mean_minor_ratio,
            self.eps,
        )
        circular_orientation_variance = (
            1.0 - mean_orientation_norm.clamp(max=1.0)
        ) * orientation_gate
        geometry_variance = (
            center_variance
            + major_variance
            + minor_variance
            + circular_orientation_variance
        )
        if sample_count == 1:
            geometry_variance = geometry_variance * 0.0
        loss_geometry_variance = _masked_mean(
            geometry_variance, geometry_instance_valid
        )

        presence_scores = []
        for batch_index in range(batch):
            for instance_index in range(obb_valid.shape[1]):
                if not bool(applicable_instance[batch_index, instance_index].item()):
                    continue
                support = responsibility.support[batch_index, instance_index]
                candidate_count = int((support > 0).sum().item())
                if candidate_count == 0:
                    continue
                requested = int(math.ceil(candidate_count * self.presence_topk_ratio))
                topk_count = min(
                    candidate_count,
                    self.presence_max_topk,
                    max(self.presence_min_topk, requested),
                )
                supported_probability = (
                    posterior_mean[batch_index] * support
                ).reshape(-1)
                presence_scores.append(
                    torch.topk(supported_probability, k=topk_count).values.mean()
                )
        if presence_scores:
            presence_score_tensor = torch.stack(presence_scores)
            loss_presence = torch.relu(
                self.presence_floor - presence_score_tensor
            ).mean()
            mean_presence_score = presence_score_tensor.mean()
        else:
            loss_presence = posterior_mean.sum() * 0.0
            mean_presence_score = posterior_mean.sum() * 0.0

        far_weight = responsibility.far_weight.clone()
        far_weight[confirmed_normal] = 1.0
        valid_sample = (
            positive_sample & applicable_instance.any(dim=1)
        ) | confirmed_normal
        far_probability_per_sample = (
            posterior_mean * far_weight
        ).sum(dim=(-2, -1)) / (far_weight.sum(dim=(-2, -1)) + self.eps)
        loss_far_background = _masked_mean(
            far_probability_per_sample, valid_sample
        )

        loss_total = (
            self.lambda_center * loss_center
            + self.lambda_extent * loss_extent
            + self.lambda_orientation * loss_orientation
            + self.lambda_variance * loss_geometry_variance
            + self.lambda_presence * loss_presence
            + self.lambda_far_background * loss_far_background
        )
        losses = (
            loss_total,
            loss_center,
            loss_extent,
            loss_orientation,
            loss_geometry_variance,
            loss_presence,
            loss_far_background,
        )
        if not all(bool(torch.isfinite(loss).item()) for loss in losses):
            raise FloatingPointError("DOPC produced NaN or Inf")

        return DOPCLossOutput(
            loss_dopc_total=loss_total,
            loss_center_band=loss_center,
            loss_extent_band=loss_extent,
            loss_orientation=loss_orientation,
            loss_geometry_variance=loss_geometry_variance,
            loss_presence=loss_presence,
            loss_far_background=loss_far_background,
            diagnostics={
                "valid_sample_count": valid_sample.sum(),
                "valid_instance_count": applicable_instance.sum(),
                "valid_geometry_count": valid_geometry.sum(),
                "invalid_sample_count": (unknown_sample | invalid_annotation).sum(),
                "posterior_variance_available": probability_output.posterior_variance_available,
                "mean_predictive_variance": probability_output.predictive_variance.mean(),
                "mean_mass": _masked_mean(geometry.mass, valid_geometry),
                "mean_center_offset": _masked_mean(
                    torch.linalg.vector_norm(mean_center, dim=-1),
                    geometry_instance_valid,
                ),
                "mean_major_ratio": _masked_mean(
                    mean_major_ratio, geometry_instance_valid
                ),
                "mean_minor_ratio": _masked_mean(
                    mean_minor_ratio, geometry_instance_valid
                ),
                "mean_anisotropy": _masked_mean(
                    mean_anisotropy, geometry_instance_valid
                ),
                "mean_orientation_gate": _masked_mean(
                    orientation_gate, geometry_instance_valid
                ),
                "mean_geometry_variance": loss_geometry_variance,
                "mean_far_probability": _masked_mean(
                    far_probability_per_sample, valid_sample
                ),
                "mean_presence_score": mean_presence_score,
                "valid_sample": valid_sample,
            },
        )
