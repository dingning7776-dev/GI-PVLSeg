"""Small deterministic tensors shared by ULSG CPU-only tests."""

from __future__ import annotations

import torch

from trainers.semantic_outputs import SemanticFeatureAux
from utils.instance_responsibility import SampleAnnotationStatus


POSITIVE = int(SampleAnnotationStatus.POSITIVE_WITH_OBB)
NORMAL = int(SampleAnnotationStatus.CONFIRMED_NORMAL)
UNKNOWN = int(SampleAnnotationStatus.MISSING_OR_UNKNOWN)
INVALID = int(SampleAnnotationStatus.INVALID_ANNOTATION)


def axis_box(x0: float, y0: float, x1: float, y1: float) -> torch.Tensor:
    return torch.tensor([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=torch.float32)


def synthetic_batch(batch: int = 1, *, dim: int = 4, samples: int = 2):
    patch = torch.zeros(batch, 16, dim, dtype=torch.float32)
    text = torch.zeros(batch, dim, dtype=torch.float32)
    for index in range(batch):
        text[index, index % dim] = 1.0
        patch[index, :, (index + 2) % dim] = 1.0
        patch[index, [5, 6, 9, 10], index % dim] = torch.tensor([1.0, 0.8, 0.6, 0.4])
    semantic = SemanticFeatureAux(
        patch_features=patch,
        text_features=text,
        patch_grid_hw=(4, 4),
        feature_dtype=patch.dtype,
    )
    probability = torch.full((batch, samples, 64, 64), 0.05, dtype=torch.float32)
    probability[:, :, 16:48, 16:48] = 0.9
    logits = torch.logit(probability.clamp(1e-4, 1 - 1e-4))
    boxes = axis_box(16, 16, 48, 48)[None, None].repeat(batch, 1, 1, 1)
    valid = torch.ones(batch, 1, dtype=torch.bool)
    status = torch.full((batch,), POSITIVE, dtype=torch.long)
    return semantic, logits, boxes, valid, status


def selection_kwargs(**overrides):
    values = {
        "fg_topk_ratio": 0.5,
        "fg_topk_min": 1,
        "fg_topk_max": 4,
        "bg_topk_ratio": 0.25,
        "bg_topk_min": 1,
        "bg_topk_max": 4,
        "min_reliability_mass": 1e-4,
        "min_inside_patches": 1,
        "far_weight_threshold": 0.5,
        "inside_support_threshold": 0.5,
        "detach_reliability_weights": True,
        "soft_margin_pixels": 4.0,
        "eps": 1e-6,
    }
    values.update(overrides)
    return values
