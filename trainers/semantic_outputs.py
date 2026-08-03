"""Structured semantic-feature and ULSG outputs."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SemanticFeatureAux:
    patch_features: torch.Tensor
    text_features: torch.Tensor
    patch_grid_hw: tuple[int, int]
    feature_dtype: torch.dtype
    feature_normalized: bool = False

    def validate(self) -> None:
        if self.patch_features.ndim != 3:
            raise ValueError("patch_features must have shape [B, P, D]")
        if self.text_features.ndim != 2:
            raise ValueError("text_features must have shape [B, D]")
        if self.patch_features.shape[0] != self.text_features.shape[0]:
            raise ValueError("Patch and text batch axes must match")
        if self.patch_features.shape[-1] != self.text_features.shape[-1]:
            raise ValueError("Patch and text feature dimensions must match")
        if self.patch_features.shape[1] != self.patch_grid_hw[0] * self.patch_grid_hw[1]:
            raise ValueError("P must equal patch_grid_height * patch_grid_width")
        if self.patch_features.dtype != self.feature_dtype:
            raise ValueError("feature_dtype must describe patch_features")


@dataclass
class ULSGLossOutput:
    loss_ulsg_total: torch.Tensor
    loss_ulsg_local_softcon: torch.Tensor
    loss_ulsg_background_rank: torch.Tensor
    diagnostics: dict[str, object]

    def as_dict(self) -> dict[str, object]:
        output = {
            "loss_ulsg_total": self.loss_ulsg_total,
            "loss_ulsg_local_softcon": self.loss_ulsg_local_softcon,
            "loss_ulsg_background_rank": self.loss_ulsg_background_rank,
        }
        output.update(self.diagnostics)
        return output


@dataclass
class ULSGSelectionOutput:
    foreground_prototypes: torch.Tensor
    background_prototypes: torch.Tensor
    valid_local_sample: torch.Tensor
    valid_background_sample: torch.Tensor
    selected_foreground_mask: torch.Tensor
    selected_background_mask: torch.Tensor
    reliability_fg: torch.Tensor
    posterior_patch: torch.Tensor
    confidence_patch: torch.Tensor
    inside_soft: torch.Tensor
    far_weight: torch.Tensor
    selected_foreground_count: torch.Tensor
    selected_background_count: torch.Tensor
    skip_reasons: tuple[str, ...]
