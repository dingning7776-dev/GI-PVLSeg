"""Baseline-equivalent probabilistic attention with compressed GI statistics."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gi_outputs import ProbAttentionSpatialAux


class GIProbCrossAttention(nn.Module):
    """ProbCrossAttention with an opt-in, gradient-preserving spatial summary.

    The default path intentionally mirrors ``trainers.layers.ProbCrossAttention``
    operation-for-operation, including its single value-sampling RNG call.
    """

    def __init__(self, dim: int, beta: float = 2.35, gate_init: float = 0.0):
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim * 2)
        self.v_proj = nn.Linear(dim, dim * 2)
        self.out_proj = nn.Linear(dim, dim)
        self.norm_k = nn.LayerNorm(dim)
        self.norm_v = nn.LayerNorm(dim)
        self.eps = 1e-6
        self.gate = nn.Parameter(torch.tensor(gate_init))
        self.beta = beta

    def forward(
        self,
        query: torch.Tensor,
        context: torch.Tensor,
        *,
        return_aux: bool = False,
        spatial_context: bool = False,
        global_query_index: int = 0,
        context_has_cls: bool = False,
        layer_index: int = -1,
        direction: str = "unspecified",
        debug_full_aux: bool = False,
    ):
        _, text_query_count, channels = query.shape

        query_projected = self.q_proj(query)

        key_output = self.k_proj(context)
        key_mean, key_log_variance = (
            key_output[..., :channels],
            key_output[..., channels:],
        )
        key_mean = self.norm_k(key_mean)
        key_variance = F.softplus(key_log_variance) + self.eps

        value_output = self.v_proj(context)
        value_mean, value_log_variance = (
            value_output[..., :channels],
            value_output[..., channels:],
        )
        value_mean = self.norm_v(value_mean)
        value_variance = F.softplus(value_log_variance) + self.eps

        scale = math.sqrt(channels)
        mean_scores = torch.matmul(query_projected, key_mean.transpose(1, 2)) / scale
        score_variance = (
            torch.matmul(query_projected.pow(2), key_variance.transpose(1, 2)) / channels
        )
        score_std = torch.sqrt(score_variance)
        scores = mean_scores - self.beta * score_std
        attention = F.softmax(scores, dim=-1)

        # Exactly one RNG call, in the same position as the fixed baseline.
        epsilon = torch.randn_like(value_variance)
        sampled_value = value_mean + torch.sqrt(value_variance) * epsilon
        output = torch.matmul(attention, sampled_value)

        gate_value = torch.sigmoid(self.gate)
        projected_output = self.out_proj(output)
        fused = gate_value * projected_output + (1 - gate_value) * query

        if not return_aux:
            return fused

        if not spatial_context or not context_has_cls or direction != "text_to_visual":
            raise ValueError(
                "Compressed GI auxiliary output is only defined for "
                "text_to_visual attention with a spatial context containing CLS"
            )
        if not 0 <= global_query_index < text_query_count:
            raise IndexError("global_query_index is outside the query-token dimension")
        if context.shape[1] < 2:
            raise ValueError("Visual context must contain CLS and at least one spatial patch")

        auxiliary = ProbAttentionSpatialAux(
            # clone() keeps autograd while giving each [B, P] statistic compact
            # storage instead of retaining a view over [B, T_text, 1 + P].
            spatial_attention=attention[:, global_query_index, 1:].clone(),
            spatial_mean_score=mean_scores[:, global_query_index, 1:].clone(),
            spatial_score_std=score_std[:, global_query_index, 1:].clone(),
            gate_value=gate_value,
            layer_index=int(layer_index),
            direction=direction,
            full_attention=attention if debug_full_aux else None,
            full_mean_score=mean_scores if debug_full_aux else None,
            full_score_std=score_std if debug_full_aux else None,
        )
        auxiliary.validate()
        return fused, auxiliary
