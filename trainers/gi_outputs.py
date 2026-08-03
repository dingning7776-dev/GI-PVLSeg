"""Structured outputs for the GI-PVL research path.

These containers deliberately contain no OBB or posterior-geometry fields. OBB
metadata belongs to the independent GI criterion, never to model.forward.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch

from .semantic_outputs import SemanticFeatureAux


@dataclass
class ProbAttentionSpatialAux:
    """Compressed statistics for one text-query to visual-context layer."""

    spatial_attention: torch.Tensor
    spatial_mean_score: torch.Tensor
    spatial_score_std: torch.Tensor
    gate_value: torch.Tensor
    layer_index: int
    direction: str
    full_attention: Optional[torch.Tensor] = None
    full_mean_score: Optional[torch.Tensor] = None
    full_score_std: Optional[torch.Tensor] = None

    def validate(self) -> None:
        expected = self.spatial_attention.shape
        if len(expected) != 2:
            raise ValueError("spatial_attention must have shape [B, P]")
        if self.spatial_mean_score.shape != expected:
            raise ValueError("spatial_mean_score must match spatial_attention")
        if self.spatial_score_std.shape != expected:
            raise ValueError("spatial_score_std must match spatial_attention")
        if self.direction != "text_to_visual":
            raise ValueError("GI spatial statistics must use text_to_visual direction")


@dataclass
class GIPVLAux:
    """Compressed probabilistic attention statistics across enabled PVL layers."""

    spatial_attention: torch.Tensor
    spatial_mean_score: torch.Tensor
    spatial_score_std: torch.Tensor
    gate_values: torch.Tensor
    layer_indices: tuple[int, ...]

    @classmethod
    def from_layers(cls, layers: Sequence[ProbAttentionSpatialAux]) -> "GIPVLAux":
        if not layers:
            raise ValueError("At least one GI-PVL layer is required")
        for layer in layers:
            layer.validate()
        batch_patch_shape = layers[0].spatial_attention.shape
        if any(layer.spatial_attention.shape != batch_patch_shape for layer in layers):
            raise ValueError("All GI-PVL layers must share [B, P]")
        return cls(
            spatial_attention=torch.stack([layer.spatial_attention for layer in layers], dim=1),
            spatial_mean_score=torch.stack([layer.spatial_mean_score for layer in layers], dim=1),
            spatial_score_std=torch.stack([layer.spatial_score_std for layer in layers], dim=1),
            gate_values=torch.stack([layer.gate_value for layer in layers], dim=0),
            layer_indices=tuple(layer.layer_index for layer in layers),
        )

    def validate(self) -> None:
        expected = self.spatial_attention.shape
        if len(expected) != 3:
            raise ValueError("spatial_attention must have shape [B, L, P]")
        if self.spatial_mean_score.shape != expected:
            raise ValueError("spatial_mean_score must match spatial_attention")
        if self.spatial_score_std.shape != expected:
            raise ValueError("spatial_score_std must match spatial_attention")
        if len(self.layer_indices) != expected[1]:
            raise ValueError("layer_indices length must equal L")
        if self.gate_values.shape not in ((expected[1],), (expected[0], expected[1])):
            raise ValueError("gate_values must have shape [L] or [B, L]")


@dataclass
class GIPVLModelOutput:
    """Training output with optional canonical [B, K, H, W] posterior logits."""

    seg_logits: torch.Tensor
    softcon_loss: torch.Tensor
    gi_aux: GIPVLAux
    seg_logit_samples: Optional[torch.Tensor] = None
    semantic_aux: Optional[SemanticFeatureAux] = None
