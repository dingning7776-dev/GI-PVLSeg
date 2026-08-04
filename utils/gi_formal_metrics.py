"""Formal GI-PVLSeg segmentation and uncertainty metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from utils.SurfaceDice import (
    compute_dice_coefficient,
    compute_robust_hausdorff,
    compute_surface_dice_at_tolerance,
    compute_surface_distances,
)


def _safe_pearson_from_sums(
    count: int,
    sum_x: float,
    sum_y: float,
    sum_x2: float,
    sum_y2: float,
    sum_xy: float,
) -> float:
    if count < 2:
        return 0.0
    covariance = count * sum_xy - sum_x * sum_y
    variance_x = count * sum_x2 - sum_x * sum_x
    variance_y = count * sum_y2 - sum_y * sum_y
    denominator = math.sqrt(max(variance_x, 0.0) * max(variance_y, 0.0))
    return covariance / denominator if denominator > 0 else 0.0


def binary_spatial_metrics(
    prediction: np.ndarray, target: np.ndarray
) -> dict[str, float]:
    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)
    intersection = int(np.logical_and(prediction, target).sum())
    union = int(np.logical_or(prediction, target).sum())
    if not target.any() and not prediction.any():
        return {"dsc": 1.0, "nsd": 1.0, "iou": 1.0, "hd95": 0.0}
    if not target.any() or not prediction.any():
        diagonal = math.sqrt(sum(float(size) ** 2 for size in target.shape))
        return {"dsc": 0.0, "nsd": 0.0, "iou": 0.0, "hd95": diagonal}
    distances = compute_surface_distances(
        target[..., None], prediction[..., None], [1, 1, 1]
    )
    return {
        "dsc": float(compute_dice_coefficient(target, prediction)),
        "nsd": float(compute_surface_dice_at_tolerance(distances, 2)),
        "iou": intersection / union,
        "hd95": float(compute_robust_hausdorff(distances, 95)),
    }


@dataclass
class FormalMetricAccumulator:
    ece_bins: int = 15
    spatial: dict[str, list[float]] = field(
        default_factory=lambda: {key: [] for key in ("dsc", "nsd", "iou", "hd95")}
    )
    foreground_ratios: list[float] = field(default_factory=list)
    uncertainty_means: list[float] = field(default_factory=list)
    empty_count: int = 0
    full_count: int = 0
    brier_sum: float = 0.0
    pixel_count: int = 0
    bin_count: np.ndarray = field(init=False)
    bin_probability_sum: np.ndarray = field(init=False)
    bin_target_sum: np.ndarray = field(init=False)
    corr_sum_uncertainty: float = 0.0
    corr_sum_error: float = 0.0
    corr_sum_uncertainty2: float = 0.0
    corr_sum_error2: float = 0.0
    corr_sum_product: float = 0.0

    def __post_init__(self) -> None:
        self.bin_count = np.zeros(self.ece_bins, dtype=np.int64)
        self.bin_probability_sum = np.zeros(self.ece_bins, dtype=np.float64)
        self.bin_target_sum = np.zeros(self.ece_bins, dtype=np.float64)

    def update(self, probability: np.ndarray, target: np.ndarray) -> None:
        probability = np.asarray(probability, dtype=np.float64)
        target = np.asarray(target, dtype=bool)
        prediction = probability > 0.5
        metrics = binary_spatial_metrics(prediction, target)
        for key, value in metrics.items():
            self.spatial[key].append(value)
        foreground_ratio = float(prediction.mean())
        self.foreground_ratios.append(foreground_ratio)
        self.empty_count += int(not prediction.any())
        self.full_count += int(prediction.all())

        target_float = target.astype(np.float64)
        error = np.abs(probability - target_float)
        uncertainty = -(
            probability * np.log(np.clip(probability, 1e-8, 1.0))
            + (1.0 - probability)
            * np.log(np.clip(1.0 - probability, 1e-8, 1.0))
        )
        self.uncertainty_means.append(float(uncertainty.mean()))
        self.brier_sum += float(np.square(probability - target_float).sum())
        self.pixel_count += int(probability.size)

        flat_probability = probability.ravel()
        flat_target = target_float.ravel()
        bin_indices = np.minimum(
            (flat_probability * self.ece_bins).astype(np.int64), self.ece_bins - 1
        )
        self.bin_count += np.bincount(bin_indices, minlength=self.ece_bins)
        self.bin_probability_sum += np.bincount(
            bin_indices, weights=flat_probability, minlength=self.ece_bins
        )
        self.bin_target_sum += np.bincount(
            bin_indices, weights=flat_target, minlength=self.ece_bins
        )

        flat_uncertainty = uncertainty.ravel()
        flat_error = error.ravel()
        self.corr_sum_uncertainty += float(flat_uncertainty.sum())
        self.corr_sum_error += float(flat_error.sum())
        self.corr_sum_uncertainty2 += float(np.square(flat_uncertainty).sum())
        self.corr_sum_error2 += float(np.square(flat_error).sum())
        self.corr_sum_product += float((flat_uncertainty * flat_error).sum())

    def compute(self) -> dict[str, float]:
        sample_count = len(self.spatial["dsc"])
        if sample_count == 0 or self.pixel_count == 0:
            raise RuntimeError("Formal metric accumulator is empty")
        nonempty = self.bin_count > 0
        average_probability = np.divide(
            self.bin_probability_sum,
            self.bin_count,
            out=np.zeros_like(self.bin_probability_sum),
            where=nonempty,
        )
        average_target = np.divide(
            self.bin_target_sum,
            self.bin_count,
            out=np.zeros_like(self.bin_target_sum),
            where=nonempty,
        )
        ece = float(
            (
                np.abs(average_probability - average_target)
                * self.bin_count
                / self.pixel_count
            ).sum()
        )
        result = {key: float(np.mean(values)) for key, values in self.spatial.items()}
        result.update(
            brier_score=self.brier_sum / self.pixel_count,
            ece=ece,
            uncertainty_error_correlation=_safe_pearson_from_sums(
                self.pixel_count,
                self.corr_sum_uncertainty,
                self.corr_sum_error,
                self.corr_sum_uncertainty2,
                self.corr_sum_error2,
                self.corr_sum_product,
            ),
            predicted_foreground_ratio=float(np.mean(self.foreground_ratios)),
            empty_prediction_ratio=self.empty_count / sample_count,
            full_prediction_ratio=self.full_count / sample_count,
            posterior_uncertainty=float(np.mean(self.uncertainty_means)),
            sample_count=sample_count,
            pixel_count=self.pixel_count,
        )
        if not all(math.isfinite(float(value)) for value in result.values()):
            raise FloatingPointError("Formal evaluation produced non-finite metrics")
        return result


def evaluate_formal(
    model,
    loader,
    *,
    device: str,
    posterior_samples: int,
    ece_bins: int = 15,
) -> dict[str, float]:
    model.eval()
    accumulator = FormalMetricAccumulator(ece_bins=ece_bins)
    with torch.no_grad():
        for batch in loader:
            samples = model(
                image=batch["image"].to(device),
                text=batch["text"],
                num_samples=posterior_samples,
            )
            probabilities = torch.sigmoid(samples.float()).mean(dim=1).cpu().numpy()
            targets = batch["ground_truth_mask"].bool().cpu().numpy()
            for probability, target in zip(probabilities, targets):
                accumulator.update(probability, target)
    return accumulator.compute()
