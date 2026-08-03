"""Structured stochastic segmentation posterior utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch


@dataclass
class PosteriorProbabilityStats:
    """Probability-level posterior diagnostics in canonical [B, K, H, W]."""

    probabilities: torch.Tensor
    posterior_mean: torch.Tensor
    predictive_variance: torch.Tensor
    posterior_variance_available: bool

    def validate(self) -> None:
        if self.probabilities.ndim != 4:
            raise ValueError("probabilities must have shape [B, K, H, W]")
        expected_map_shape = (
            self.probabilities.shape[0],
            self.probabilities.shape[2],
            self.probabilities.shape[3],
        )
        if self.posterior_mean.shape != expected_map_shape:
            raise ValueError("posterior_mean must have shape [B, H, W]")
        if self.predictive_variance.shape != expected_map_shape:
            raise ValueError("predictive_variance must have shape [B, H, W]")


@dataclass
class DOPCLossOutput:
    loss_dopc_total: torch.Tensor
    loss_center_band: torch.Tensor
    loss_extent_band: torch.Tensor
    loss_orientation: torch.Tensor
    loss_geometry_variance: torch.Tensor
    loss_presence: torch.Tensor
    loss_far_background: torch.Tensor
    diagnostics: dict[str, torch.Tensor | bool]

    def as_dict(self) -> dict[str, torch.Tensor | bool]:
        output = {
            "loss_dopc_total": self.loss_dopc_total,
            "loss_center_band": self.loss_center_band,
            "loss_extent_band": self.loss_extent_band,
            "loss_orientation": self.loss_orientation,
            "loss_geometry_variance": self.loss_geometry_variance,
            "loss_presence": self.loss_presence,
            "loss_far_background": self.loss_far_background,
        }
        output.update(self.diagnostics)
        return output


def validate_num_samples(num_samples: int) -> int:
    if isinstance(num_samples, bool) or not isinstance(num_samples, int):
        raise TypeError("num_samples must be a positive integer")
    if num_samples < 1:
        raise ValueError("num_samples must be at least 1")
    return num_samples


def collect_stochastic_logits(
    sample_once: Callable[[], torch.Tensor],
    num_samples: int,
    *,
    first_sample: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Collect genuine stochastic forwards without copying or detaching samples."""

    sample_count = validate_num_samples(num_samples)
    samples = [] if first_sample is None else [first_sample]
    if len(samples) > sample_count:
        raise ValueError("first_sample cannot exceed requested sample count")
    while len(samples) < sample_count:
        samples.append(sample_once())
    reference_shape = samples[0].shape
    if len(reference_shape) != 3:
        raise ValueError("Every segmentation logit sample must have shape [B, H, W]")
    if any(sample.shape != reference_shape for sample in samples):
        raise ValueError("All stochastic samples must share [B, H, W]")
    return torch.stack(samples, dim=1)


def posterior_probability_stats(
    seg_logit_samples: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> PosteriorProbabilityStats:
    """Convert logits to fp32 posterior diagnostics without pixel consistency loss."""

    if seg_logit_samples.ndim != 4:
        raise ValueError("seg_logit_samples must have shape [B, K, H, W]")
    if seg_logit_samples.shape[1] < 1:
        raise ValueError("K must be at least 1")
    if not 0.0 < eps < 0.5:
        raise ValueError("eps must be in (0, 0.5)")
    probabilities = torch.sigmoid(seg_logit_samples.float()).clamp(eps, 1.0 - eps)
    posterior_mean = probabilities.mean(dim=1)
    predictive_variance = probabilities.var(dim=1, unbiased=False)
    output = PosteriorProbabilityStats(
        probabilities=probabilities,
        posterior_mean=posterior_mean,
        predictive_variance=predictive_variance,
        posterior_variance_available=seg_logit_samples.shape[1] > 1,
    )
    output.validate()
    return output
