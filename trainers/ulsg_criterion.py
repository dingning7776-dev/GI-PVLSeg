"""Uncertainty-aware local semantic grounding on sparse reliable patches."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from trainers.gi_attention_criterion import build_gi_patch_geometry
from trainers.posterior_outputs import posterior_probability_stats
from trainers.semantic_outputs import (
    SemanticFeatureAux,
    ULSGLossOutput,
    ULSGSelectionOutput,
)
from utils.instance_responsibility import SampleAnnotationStatus


def _safe_zero(*tensors: torch.Tensor) -> torch.Tensor:
    return sum((tensor.sum() * 0.0 for tensor in tensors), start=torch.tensor(0.0, device=tensors[0].device))


def _bounded_topk_count(valid_count: int, ratio: float, minimum: int, maximum: int) -> int:
    requested = int(math.ceil(valid_count * ratio))
    return min(valid_count, maximum, max(minimum, requested))


def local_soft_contrastive_loss(
    foreground_features: torch.Tensor,
    text_features: torch.Tensor,
    *,
    temperature: float,
    eps: float,
    return_soft_targets: bool = False,
):
    if foreground_features.ndim != 2 or text_features.shape != foreground_features.shape:
        raise ValueError("foreground_features and text_features must share [N, D]")
    if foreground_features.shape[0] < 2:
        zero = _safe_zero(foreground_features, text_features)
        if return_soft_targets:
            return zero, torch.empty(
                foreground_features.shape[0],
                foreground_features.shape[0],
                dtype=foreground_features.dtype,
                device=foreground_features.device,
            )
        return zero
    foreground = F.normalize(foreground_features, dim=-1, eps=eps)
    text = F.normalize(text_features, dim=-1, eps=eps)
    logits_image_to_text = foreground @ text.transpose(0, 1) / temperature
    logits_text_to_image = text @ foreground.transpose(0, 1) / temperature
    with torch.no_grad():
        text_similarity = text @ text.transpose(0, 1) / temperature
        soft_targets = F.softmax(text_similarity, dim=-1)

    def soft_cross_entropy(logits, targets):
        return -(targets * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()

    loss = 0.5 * (
        soft_cross_entropy(logits_image_to_text, soft_targets)
        + soft_cross_entropy(logits_text_to_image, soft_targets.transpose(0, 1))
    )
    return (loss, soft_targets) if return_soft_targets else loss


def build_ulsg_selection(
    semantic_aux: SemanticFeatureAux,
    seg_logit_samples: torch.Tensor,
    obb_corners: torch.Tensor,
    obb_valid: torch.Tensor,
    sample_status: torch.Tensor,
    image_spatial_size: Sequence[int],
    *,
    fg_topk_ratio: float,
    fg_topk_min: int,
    fg_topk_max: int,
    bg_topk_ratio: float,
    bg_topk_min: int,
    bg_topk_max: int,
    min_reliability_mass: float,
    min_inside_patches: int,
    far_weight_threshold: float,
    inside_support_threshold: float,
    detach_reliability_weights: bool,
    soft_margin_pixels: float,
    eps: float,
) -> ULSGSelectionOutput:
    semantic_aux.validate()
    if seg_logit_samples.ndim != 4:
        raise ValueError("seg_logit_samples must have shape [B, K, H, W]")
    batch, _, height, width = seg_logit_samples.shape
    if tuple(image_spatial_size) != (height, width):
        raise ValueError("image_spatial_size must match posterior logits")
    patch_features = semantic_aux.patch_features
    text_features = semantic_aux.text_features
    if patch_features.shape[0] != batch or sample_status.shape != (batch,):
        raise ValueError("Semantic, posterior, and status batch axes must match")
    grid_height, grid_width = semantic_aux.patch_grid_hw
    patch_count = grid_height * grid_width

    posterior = posterior_probability_stats(seg_logit_samples, eps=eps)
    probabilities = posterior.posterior_mean[:, None]
    probability_clamped = probabilities.clamp(eps, 1.0 - eps)
    entropy = -probability_clamped * torch.log(probability_clamped) - (
        1.0 - probability_clamped
    ) * torch.log(1.0 - probability_clamped)
    confidence = (1.0 - entropy / math.log(2.0)).clamp(0.0, 1.0)
    posterior_patch = F.adaptive_avg_pool2d(
        probabilities, (grid_height, grid_width)
    ).reshape(batch, patch_count)
    confidence_patch = F.adaptive_avg_pool2d(
        confidence, (grid_height, grid_width)
    ).reshape(batch, patch_count)

    status = sample_status.to(device=patch_features.device, dtype=torch.long)
    positive = status == int(SampleAnnotationStatus.POSITIVE_WITH_OBB)
    confirmed_normal = status == int(SampleAnnotationStatus.CONFIRMED_NORMAL)
    known = positive | confirmed_normal
    geometry = build_gi_patch_geometry(
        obb_corners.to(device=patch_features.device, dtype=torch.float32),
        obb_valid.to(device=patch_features.device, dtype=torch.bool),
        image_spatial_size,
        semantic_aux.patch_grid_hw,
        soft_margin_pixels=soft_margin_pixels,
        confirmed_normal=confirmed_normal,
        annotation_known=known,
    )
    inside_soft = geometry.inside_soft
    far_weight = geometry.far_weight
    reliability = inside_soft * posterior_patch * confidence_patch

    foreground_prototypes = []
    background_prototypes = []
    valid_local_values = []
    valid_background_values = []
    selected_foreground_mask = torch.zeros(
        batch, patch_count, dtype=torch.bool, device=patch_features.device
    )
    selected_background_mask = torch.zeros_like(selected_foreground_mask)
    selected_foreground_count = torch.zeros(
        batch, dtype=torch.long, device=patch_features.device
    )
    selected_background_count = torch.zeros_like(selected_foreground_count)
    skip_reasons = []

    normalized_patch = F.normalize(patch_features, dim=-1, eps=eps)
    normalized_text = F.normalize(text_features, dim=-1, eps=eps)
    for batch_index in range(batch):
        zero_feature = patch_features[batch_index].sum(dim=0) * 0.0
        if not bool(positive[batch_index].item()):
            foreground_prototypes.append(zero_feature)
            background_prototypes.append(zero_feature)
            valid_local_values.append(False)
            valid_background_values.append(False)
            skip_reasons.append("not_positive")
            continue
        if not bool(geometry.valid_sample[batch_index].item()):
            foreground_prototypes.append(zero_feature)
            background_prototypes.append(zero_feature)
            valid_local_values.append(False)
            valid_background_values.append(False)
            skip_reasons.append("no_valid_obb")
            continue

        candidate_mask = inside_soft[batch_index] >= inside_support_threshold
        candidate_count = int(candidate_mask.sum().item())
        if candidate_count < min_inside_patches:
            foreground_prototypes.append(zero_feature)
            background_prototypes.append(zero_feature)
            valid_local_values.append(False)
            valid_background_values.append(False)
            skip_reasons.append("insufficient_inside")
            continue
        if not bool(torch.isfinite(reliability[batch_index, candidate_mask]).all().item()):
            foreground_prototypes.append(zero_feature)
            background_prototypes.append(zero_feature)
            valid_local_values.append(False)
            valid_background_values.append(False)
            skip_reasons.append("nonfinite_reliability")
            continue
        foreground_count = _bounded_topk_count(
            candidate_count, fg_topk_ratio, fg_topk_min, fg_topk_max
        )
        ranking = reliability[batch_index].detach().masked_fill(
            ~candidate_mask, float("-inf")
        )
        foreground_indices = torch.topk(ranking, foreground_count).indices.detach()
        selected_foreground_mask[batch_index, foreground_indices] = True
        selected_foreground_count[batch_index] = foreground_count
        selected_reliability = reliability[batch_index, foreground_indices]
        reliability_mass = selected_reliability.sum()
        if not bool(torch.isfinite(reliability_mass).item()) or reliability_mass.item() < min_reliability_mass:
            foreground_prototypes.append(zero_feature)
            background_prototypes.append(zero_feature)
            valid_local_values.append(False)
            valid_background_values.append(False)
            skip_reasons.append("low_reliability")
            continue
        prototype_weights = (
            selected_reliability.detach()
            if detach_reliability_weights
            else selected_reliability
        )
        alpha = prototype_weights / (prototype_weights.sum() + eps)
        foreground = (
            alpha[:, None] * patch_features[batch_index, foreground_indices]
        ).sum(dim=0)
        foreground = F.normalize(foreground, dim=0, eps=eps)
        if not bool(torch.isfinite(foreground).all().item()):
            foreground_prototypes.append(zero_feature)
            background_prototypes.append(zero_feature)
            valid_local_values.append(False)
            valid_background_values.append(False)
            skip_reasons.append("nonfinite_foreground")
            continue

        foreground_prototypes.append(foreground)
        valid_local_values.append(True)
        skip_reasons.append("valid")

        background_candidate = far_weight[batch_index] > far_weight_threshold
        background_candidate_count = int(background_candidate.sum().item())
        if background_candidate_count < bg_topk_min:
            background_prototypes.append(zero_feature)
            valid_background_values.append(False)
            continue
        background_count = _bounded_topk_count(
            background_candidate_count,
            bg_topk_ratio,
            bg_topk_min,
            bg_topk_max,
        )
        similarities = (
            normalized_patch[batch_index] * normalized_text[batch_index]
        ).sum(dim=-1)
        background_indices = torch.topk(
            similarities.detach().masked_fill(
                ~background_candidate, float("-inf")
            ),
            background_count,
        ).indices.detach()
        selected_background_mask[batch_index, background_indices] = True
        selected_background_count[batch_index] = background_count
        background_weights = far_weight[batch_index, background_indices]
        background_weights = background_weights / (background_weights.sum() + eps)
        background = (
            background_weights[:, None]
            * patch_features[batch_index, background_indices]
        ).sum(dim=0)
        background = F.normalize(background, dim=0, eps=eps)
        background_prototypes.append(background)
        valid_background_values.append(bool(torch.isfinite(background).all().item()))

    return ULSGSelectionOutput(
        foreground_prototypes=torch.stack(foreground_prototypes),
        background_prototypes=torch.stack(background_prototypes),
        valid_local_sample=torch.tensor(
            valid_local_values, dtype=torch.bool, device=patch_features.device
        ),
        valid_background_sample=torch.tensor(
            valid_background_values, dtype=torch.bool, device=patch_features.device
        ),
        selected_foreground_mask=selected_foreground_mask.detach(),
        selected_background_mask=selected_background_mask.detach(),
        reliability_fg=reliability,
        posterior_patch=posterior_patch,
        confidence_patch=confidence_patch,
        inside_soft=inside_soft,
        far_weight=far_weight,
        selected_foreground_count=selected_foreground_count,
        selected_background_count=selected_background_count,
        skip_reasons=tuple(skip_reasons),
    )


class ULSGCriterion(nn.Module):
    def __init__(
        self,
        *,
        local_weight: float = 1.0,
        background_weight: float = 0.5,
        temperature: float = 0.07,
        background_margin: float = 0.2,
        fg_topk_ratio: float = 0.2,
        fg_topk_min: int = 2,
        fg_topk_max: int = 16,
        bg_topk_ratio: float = 0.1,
        bg_topk_min: int = 2,
        bg_topk_max: int = 16,
        min_reliability_mass: float = 0.05,
        min_inside_patches: int = 2,
        far_weight_threshold: float = 0.8,
        inside_support_threshold: float = 0.5,
        detach_reliability_weights: bool = True,
        soft_margin_pixels: float = 16.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        if min(local_weight, background_weight) < 0:
            raise ValueError("ULSG weights must be non-negative")
        if min(temperature, eps, soft_margin_pixels, min_reliability_mass) <= 0:
            raise ValueError("Temperature, eps, margin, and reliability mass must be positive")
        if not 0 < fg_topk_ratio <= 1 or not 0 < bg_topk_ratio <= 1:
            raise ValueError("Top-k ratios must be in (0, 1]")
        if not 1 <= fg_topk_min <= fg_topk_max or not 1 <= bg_topk_min <= bg_topk_max:
            raise ValueError("Invalid top-k limits")
        self.lambda_local = float(local_weight)
        self.lambda_background = float(background_weight)
        self.temperature = float(temperature)
        self.background_margin = float(background_margin)
        self.fg_topk_ratio = float(fg_topk_ratio)
        self.fg_topk_min = int(fg_topk_min)
        self.fg_topk_max = int(fg_topk_max)
        self.bg_topk_ratio = float(bg_topk_ratio)
        self.bg_topk_min = int(bg_topk_min)
        self.bg_topk_max = int(bg_topk_max)
        self.min_reliability_mass = float(min_reliability_mass)
        self.min_inside_patches = int(min_inside_patches)
        self.far_weight_threshold = float(far_weight_threshold)
        self.inside_support_threshold = float(inside_support_threshold)
        self.detach_reliability_weights = bool(detach_reliability_weights)
        self.soft_margin_pixels = float(soft_margin_pixels)
        self.eps = float(eps)

    def forward(
        self,
        semantic_aux: SemanticFeatureAux,
        seg_logit_samples: torch.Tensor,
        obb_corners: torch.Tensor,
        obb_valid: torch.Tensor,
        sample_status: torch.Tensor,
        image_spatial_size: Sequence[int],
    ) -> ULSGLossOutput:
        selection = build_ulsg_selection(
            semantic_aux,
            seg_logit_samples,
            obb_corners,
            obb_valid,
            sample_status,
            image_spatial_size,
            fg_topk_ratio=self.fg_topk_ratio,
            fg_topk_min=self.fg_topk_min,
            fg_topk_max=self.fg_topk_max,
            bg_topk_ratio=self.bg_topk_ratio,
            bg_topk_min=self.bg_topk_min,
            bg_topk_max=self.bg_topk_max,
            min_reliability_mass=self.min_reliability_mass,
            min_inside_patches=self.min_inside_patches,
            far_weight_threshold=self.far_weight_threshold,
            inside_support_threshold=self.inside_support_threshold,
            detach_reliability_weights=self.detach_reliability_weights,
            soft_margin_pixels=self.soft_margin_pixels,
            eps=self.eps,
        )
        valid_local = selection.valid_local_sample
        valid_background = selection.valid_background_sample & valid_local
        if int(valid_local.sum().item()) >= 2:
            loss_local = local_soft_contrastive_loss(
                selection.foreground_prototypes[valid_local],
                semantic_aux.text_features[valid_local],
                temperature=self.temperature,
                eps=self.eps,
            )
        else:
            loss_local = _safe_zero(
                selection.foreground_prototypes,
                semantic_aux.text_features,
            )

        foreground_similarity = F.cosine_similarity(
            selection.foreground_prototypes,
            semantic_aux.text_features,
            dim=-1,
            eps=self.eps,
        )
        background_similarity = F.cosine_similarity(
            selection.background_prototypes,
            semantic_aux.text_features,
            dim=-1,
            eps=self.eps,
        )
        rank_per_sample = F.relu(
            self.background_margin + background_similarity - foreground_similarity
        )
        loss_background = (
            rank_per_sample[valid_background].mean()
            if bool(valid_background.any().item())
            else _safe_zero(selection.background_prototypes, semantic_aux.text_features)
        )
        loss_total = self.lambda_local * loss_local + self.lambda_background * loss_background
        if not all(
            bool(torch.isfinite(value).item())
            for value in (loss_total, loss_local, loss_background)
        ):
            raise FloatingPointError("ULSG produced NaN or Inf")

        reliability_values = selection.reliability_fg[
            selection.selected_foreground_mask & valid_local[:, None]
        ]
        confidence_values = selection.confidence_patch[
            selection.selected_foreground_mask & valid_local[:, None]
        ]
        posterior_values = selection.posterior_patch[
            selection.selected_foreground_mask & valid_local[:, None]
        ]
        similarity_margin = foreground_similarity - background_similarity
        return ULSGLossOutput(
            loss_ulsg_total=loss_total,
            loss_ulsg_local_softcon=loss_local,
            loss_ulsg_background_rank=loss_background,
            diagnostics={
                "valid_local_sample_count": valid_local.sum(),
                "skipped_sample_count": (~valid_local).sum(),
                "insufficient_candidate_count": sum(
                    reason == "insufficient_inside" for reason in selection.skip_reasons
                ),
                "insufficient_reliability_count": sum(
                    reason in {"low_reliability", "nonfinite_reliability"}
                    for reason in selection.skip_reasons
                ),
                "insufficient_background_count": (valid_local & ~valid_background).sum(),
                "mean_selected_fg_patches": selection.selected_foreground_count[
                    valid_local
                ].float().mean() if bool(valid_local.any().item()) else loss_total * 0.0,
                "mean_selected_bg_patches": selection.selected_background_count[
                    valid_background
                ].float().mean() if bool(valid_background.any().item()) else loss_total * 0.0,
                "mean_fg_reliability": reliability_values.mean() if reliability_values.numel() else loss_total * 0.0,
                "mean_fg_confidence": confidence_values.mean() if confidence_values.numel() else loss_total * 0.0,
                "mean_fg_posterior_probability": posterior_values.mean() if posterior_values.numel() else loss_total * 0.0,
                "mean_fg_text_similarity": foreground_similarity[valid_local].mean() if bool(valid_local.any().item()) else loss_total * 0.0,
                "mean_bg_text_similarity": background_similarity[valid_background].mean() if bool(valid_background.any().item()) else loss_total * 0.0,
                "mean_similarity_margin": similarity_margin[valid_background].mean() if bool(valid_background.any().item()) else loss_total * 0.0,
                "selection_fallback_count": 0,
                "valid_local_sample": valid_local,
                "valid_background_sample": valid_background,
                "skip_reasons": selection.skip_reasons,
                "selection": selection,
            },
        )
