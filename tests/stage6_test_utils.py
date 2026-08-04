"""Deterministic CPU fixtures for Stage 6 training-pipeline tests."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from tests.ulsg_test_utils import POSITIVE, axis_box
from trainers.gi_joint_criterion import GIJointCriterion
from trainers.gi_outputs import GIPVLAux, GIPVLModelOutput
from trainers.semantic_outputs import SemanticFeatureAux
from trainers.ulsg_criterion import ULSGCriterion
from utils.gi_training_state import (
    GITrainingState,
    create_optimizer_and_scheduler,
    set_reproducible_seed,
)


class TinyGITrainingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_model = nn.Linear(1, 1, bias=False)
        self.text_model = nn.Linear(1, 1, bias=False)
        self.vision_model.requires_grad_(False)
        self.text_model.requires_grad_(False)
        self.pvl_adapters = nn.Parameter(torch.tensor(0.15))
        self.mask_head = nn.Parameter(torch.tensor(0.05))
        self.upscale = nn.Parameter(torch.tensor(0.02))
        self.last_samples = None

    @staticmethod
    def _soft_cross_entropy(logits, targets):
        return -(targets * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()

    def forward(self, image, text, num_samples=2):
        del text
        batch, _, height, width = image.shape
        y, x = torch.meshgrid(
            torch.arange(height, device=image.device, dtype=torch.float32),
            torch.arange(width, device=image.device, dtype=torch.float32),
            indexing="ij",
        )
        blob = torch.exp(-(((x - width / 2) / 12) ** 2 + ((y - height / 2) / 9) ** 2))
        probability = 0.03 + 0.9 * blob
        base = torch.logit(probability.clamp(1e-4, 1 - 1e-4))[None].repeat(batch, 1, 1)
        image_signal = image.mean(dim=(1, 2, 3))[:, None, None] * 0.01
        samples = torch.stack(
            [
                base + image_signal + self.pvl_adapters + self.mask_head
                + sample_index * self.upscale
                for sample_index in range(num_samples)
            ],
            dim=1,
        )
        samples.retain_grad()
        self.last_samples = samples

        patch = torch.zeros(batch, 16, 4, device=image.device)
        text_features = torch.zeros(batch, 4, device=image.device)
        for index in range(batch):
            text_features[index, index % 4] = 1.0
            patch[index, :, (index + 2) % 4] = 1.0
            patch[index, [5, 6, 9, 10], index % 4] = torch.tensor(
                [1.0, 0.8, 0.6, 0.4], device=image.device
            )
        patch = F.normalize(patch + self.mask_head * 0.01, dim=-1)
        text_features = F.normalize(text_features + self.pvl_adapters * 0.01, dim=-1)
        semantic = SemanticFeatureAux(
            patch_features=patch,
            text_features=text_features,
            patch_grid_hw=(4, 4),
            feature_dtype=patch.dtype,
            feature_normalized=True,
        )
        patch_mean = patch.mean(dim=1)
        temperature = 0.2
        logits_i = (patch_mean @ text_features.T) / temperature
        logits_t = (text_features @ patch_mean.T) / temperature
        with torch.no_grad():
            similarity = (text_features @ text_features.T) / temperature
            similarity = similarity / similarity.norm(dim=-1, keepdim=True)
            targets = F.softmax(similarity, dim=-1)
        softcon = 0.5 * (
            self._soft_cross_entropy(logits_i, targets)
            + self._soft_cross_entropy(logits_t, targets.T)
        )
        spatial_attention = torch.softmax(
            torch.linspace(-1, 1, 16, device=image.device) * self.pvl_adapters,
            dim=0,
        )[None, None].repeat(batch, 2, 1)
        score_std = F.softplus(self.upscale).expand(batch, 2, 16)
        gi_aux = GIPVLAux(
            spatial_attention=spatial_attention,
            spatial_mean_score=torch.zeros_like(spatial_attention),
            spatial_score_std=score_std,
            gate_values=torch.zeros(2, device=image.device),
            layer_indices=(1, 2),
        )
        return GIPVLModelOutput(
            seg_logits=samples[:, 0],
            softcon_loss=softcon,
            gi_aux=gi_aux,
            seg_logit_samples=samples,
            semantic_aux=semantic,
        )


def tiny_batch(batch: int, *, status: int = POSITIVE):
    return {
        "image": torch.randn(batch, 3, 64, 64),
        "text": [f"synthetic template {index}" for index in range(batch)],
        "obb_corners": axis_box(16, 16, 48, 48)[None, None].repeat(batch, 1, 1, 1),
        "obb_valid": torch.ones(batch, 1, dtype=torch.bool),
        "sample_status": torch.full((batch,), status, dtype=torch.long),
    }


def tiny_joint_criterion():
    return GIJointCriterion(
        ulsg_criterion=ULSGCriterion(
            temperature=0.5,
            fg_topk_ratio=0.5,
            fg_topk_min=1,
            fg_topk_max=4,
            bg_topk_ratio=0.25,
            bg_topk_min=1,
            bg_topk_max=4,
            min_reliability_mass=1e-4,
            min_inside_patches=1,
            far_weight_threshold=0.5,
            inside_support_threshold=0.5,
            soft_margin_pixels=4.0,
        )
    )


def tiny_training_stack(seed: int = 31):
    set_reproducible_seed(seed)
    model = TinyGITrainingModel()
    criterion = tiny_joint_criterion()
    optimizer, scheduler, audit = create_optimizer_and_scheduler(
        model, learning_rate=3e-4, scheduler_t_max=20, scheduler_eta_min=1e-4
    )
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    optimizer.zero_grad(set_to_none=True)
    return model, criterion, optimizer, scheduler, scaler, GITrainingState(), audit
