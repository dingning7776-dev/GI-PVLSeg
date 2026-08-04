"""Parameter-free joint weak-supervision criterion for GI-PVLSeg."""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Sequence

import torch
import torch.nn as nn

from trainers.dopc_criterion import DOPCCriterion
from trainers.gi_attention_criterion import GIAttentionCriterion
from trainers.gi_outputs import GIPVLAux, GIPVLModelOutput
from trainers.semantic_outputs import SemanticFeatureAux
from trainers.ulsg_criterion import ULSGCriterion
from utils.instance_responsibility import SampleAnnotationStatus


@dataclass
class GIJointLossOutput:
    loss_total: torch.Tensor
    loss_gi_total: torch.Tensor
    loss_dopc_total: torch.Tensor
    loss_ulsg_total: torch.Tensor
    loss_global_softcon: torch.Tensor
    loss_gi_far_attention: torch.Tensor
    loss_gi_inside_band: torch.Tensor
    loss_gi_low_uncertainty_conflict: torch.Tensor
    loss_gi_std_guard: torch.Tensor
    loss_center_band: torch.Tensor
    loss_extent_band: torch.Tensor
    loss_orientation: torch.Tensor
    loss_geometry_variance: torch.Tensor
    loss_presence: torch.Tensor
    loss_far_background: torch.Tensor
    loss_ulsg_local_softcon: torch.Tensor
    loss_ulsg_background_rank: torch.Tensor
    diagnostics: dict[str, object]

    def loss_dict(self) -> dict[str, torch.Tensor]:
        return {
            item.name: getattr(self, item.name)
            for item in fields(self)
            if item.name.startswith("loss_")
        }

    def as_dict(self) -> dict[str, object]:
        result: dict[str, object] = self.loss_dict()
        result.update(self.diagnostics)
        return result


def _fp32_gi_aux(aux: GIPVLAux) -> GIPVLAux:
    return GIPVLAux(
        spatial_attention=aux.spatial_attention.float(),
        spatial_mean_score=aux.spatial_mean_score.float(),
        spatial_score_std=aux.spatial_score_std.float(),
        gate_values=aux.gate_values.float(),
        layer_indices=aux.layer_indices,
    )


def _fp32_semantic_aux(aux: SemanticFeatureAux) -> SemanticFeatureAux:
    return SemanticFeatureAux(
        patch_features=aux.patch_features.float(),
        text_features=aux.text_features.float(),
        patch_grid_hw=aux.patch_grid_hw,
        feature_dtype=torch.float32,
        feature_normalized=aux.feature_normalized,
    )


def _positive_count(value: object) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.detach().sum().item())
    return int(value)


class GIJointCriterion(nn.Module):
    """Combine GI, DOPC, ULSG, and global SoftCon without pixel targets.

    Geometry-bearing operations are evaluated in an explicit FP32 region. The
    casts are differentiable and therefore preserve gradients to autocast model
    outputs.
    """

    def __init__(
        self,
        *,
        gi_criterion: GIAttentionCriterion | None = None,
        dopc_criterion: DOPCCriterion | None = None,
        ulsg_criterion: ULSGCriterion | None = None,
        gi_weight: float = 1.0,
        dopc_weight: float = 1.0,
        ulsg_weight: float = 1.0,
        global_softcon_weight: float = 0.1,
    ) -> None:
        super().__init__()
        if min(gi_weight, dopc_weight, ulsg_weight, global_softcon_weight) < 0:
            raise ValueError("Joint loss weights must be non-negative")
        self.gi = gi_criterion or GIAttentionCriterion()
        self.dopc = dopc_criterion or DOPCCriterion()
        self.ulsg = ulsg_criterion or ULSGCriterion()
        self.lambda_gi = float(gi_weight)
        self.lambda_dopc = float(dopc_weight)
        self.lambda_ulsg = float(ulsg_weight)
        self.lambda_global_softcon = float(global_softcon_weight)
        if any(True for _ in self.parameters()):
            raise RuntimeError("GI joint criterion must remain parameter-free")

    def forward(
        self,
        model_outputs: GIPVLModelOutput,
        obb_corners: torch.Tensor,
        obb_valid: torch.Tensor,
        sample_status: torch.Tensor,
        image_size: Sequence[int],
    ) -> GIJointLossOutput:
        if model_outputs.seg_logit_samples is None:
            raise ValueError("Training outputs require seg_logit_samples")
        if model_outputs.semantic_aux is None:
            raise ValueError("Training outputs require semantic_aux for ULSG")
        logits = model_outputs.seg_logit_samples
        if logits.ndim != 4:
            raise ValueError("posterior shape must be [B, K, H, W]")
        batch, posterior_samples, height, width = logits.shape
        if tuple(int(v) for v in image_size) != (height, width):
            raise ValueError("image_size must match posterior spatial dimensions")
        if posterior_samples < 1:
            raise ValueError("posterior sample axis K must be non-empty")
        if sample_status.shape != (batch,):
            raise ValueError("sample_status must have shape [B]")

        status = sample_status.to(device=logits.device, dtype=torch.long)
        positive = status == int(SampleAnnotationStatus.POSITIVE_WITH_OBB)
        normal = status == int(SampleAnnotationStatus.CONFIRMED_NORMAL)
        annotation_known = positive | normal
        semantic_aux = model_outputs.semantic_aux
        patch_grid_size = semantic_aux.patch_grid_hw
        device_type = logits.device.type

        with torch.autocast(device_type=device_type, enabled=False):
            gi_result = self.gi(
                _fp32_gi_aux(model_outputs.gi_aux),
                obb_corners.float(),
                obb_valid,
                image_size,
                patch_grid_size,
                confirmed_normal=normal,
                annotation_known=annotation_known,
            )
            dopc_result = self.dopc(
                logits.float(),
                obb_corners.float(),
                obb_valid,
                status,
                image_size,
            )
            ulsg_result = self.ulsg(
                _fp32_semantic_aux(semantic_aux),
                logits.float(),
                obb_corners.float(),
                obb_valid,
                status,
                image_size,
            )

        valid_gi_samples = _positive_count(gi_result["valid_sample"])
        valid_dopc_samples = _positive_count(
            dopc_result.diagnostics["valid_sample_count"]
        )
        valid_dopc_instances = _positive_count(
            dopc_result.diagnostics["valid_instance_count"]
        )
        valid_ulsg_samples = _positive_count(
            ulsg_result.diagnostics["valid_local_sample_count"]
        )
        valid_ulsg_background = _positive_count(
            ulsg_result.diagnostics["valid_background_sample"]
        )

        gi_active = self.lambda_gi > 0 and valid_gi_samples > 0
        dopc_active = self.lambda_dopc > 0 and valid_dopc_samples > 0
        local_softcon_active = (
            self.lambda_ulsg > 0
            and self.ulsg.lambda_local > 0
            and valid_ulsg_samples >= 2
        )
        ulsg_background_active = (
            self.lambda_ulsg > 0
            and self.ulsg.lambda_background > 0
            and valid_ulsg_background > 0
        )
        ulsg_active = local_softcon_active or ulsg_background_active
        global_softcon_active = self.lambda_global_softcon > 0 and batch >= 2

        global_softcon = (
            model_outputs.softcon_loss
            if global_softcon_active
            else model_outputs.softcon_loss.sum() * 0.0
        )
        active = gi_active or dopc_active or ulsg_active or global_softcon_active
        if not active:
            raise RuntimeError("no active supervision in batch")

        loss_total = (
            self.lambda_gi * gi_result["loss_gi_total"]
            + self.lambda_dopc * dopc_result.loss_dopc_total
            + self.lambda_ulsg * ulsg_result.loss_ulsg_total
            + self.lambda_global_softcon * global_softcon
        )
        component_losses = (
            loss_total,
            gi_result["loss_gi_total"],
            dopc_result.loss_dopc_total,
            ulsg_result.loss_ulsg_total,
            global_softcon,
        )
        if not all(bool(torch.isfinite(value.detach()).item()) for value in component_losses):
            raise FloatingPointError("GI joint loss contains NaN or Inf")

        diagnostics: dict[str, object] = {
            "active": True,
            "gi_active": gi_active,
            "dopc_active": dopc_active,
            "ulsg_active": ulsg_active,
            "local_softcon_active": local_softcon_active,
            "global_softcon_active": global_softcon_active,
            "ulsg_background_active": ulsg_background_active,
            "valid_gi_samples": valid_gi_samples,
            "valid_dopc_samples": valid_dopc_samples,
            "valid_dopc_instances": valid_dopc_instances,
            "valid_ulsg_samples": valid_ulsg_samples,
            "valid_ulsg_background_samples": valid_ulsg_background,
            "global_softcon_valid_batch_size": batch if global_softcon_active else 0,
            "actual_batch_size": batch,
            "contrastive_batch_size": batch if global_softcon_active else 0,
            "posterior_samples": posterior_samples,
            "gi_geometry_dtype": str(gi_result["loss_gi_total"].dtype),
            "dopc_geometry_dtype": str(dopc_result.loss_dopc_total.dtype),
            "ulsg_geometry_dtype": str(ulsg_result.loss_ulsg_total.dtype),
            "posterior_variance_available": posterior_samples >= 2,
        }
        diagnostics.update(
            {f"gi.{key}": value for key, value in gi_result.items() if key != "loss_gi_total"}
        )
        diagnostics.update(
            {f"dopc.{key}": value for key, value in dopc_result.diagnostics.items()}
        )
        diagnostics.update(
            {f"ulsg.{key}": value for key, value in ulsg_result.diagnostics.items()}
        )
        return GIJointLossOutput(
            loss_total=loss_total,
            loss_gi_total=gi_result["loss_gi_total"],
            loss_dopc_total=dopc_result.loss_dopc_total,
            loss_ulsg_total=ulsg_result.loss_ulsg_total,
            loss_global_softcon=global_softcon,
            loss_gi_far_attention=gi_result["loss_gi_far_attention"],
            loss_gi_inside_band=gi_result["loss_gi_inside_band"],
            loss_gi_low_uncertainty_conflict=gi_result[
                "loss_gi_low_uncertainty_conflict"
            ],
            loss_gi_std_guard=gi_result["loss_gi_std_guard"],
            loss_center_band=dopc_result.loss_center_band,
            loss_extent_band=dopc_result.loss_extent_band,
            loss_orientation=dopc_result.loss_orientation,
            loss_geometry_variance=dopc_result.loss_geometry_variance,
            loss_presence=dopc_result.loss_presence,
            loss_far_background=dopc_result.loss_far_background,
            loss_ulsg_local_softcon=ulsg_result.loss_ulsg_local_softcon,
            loss_ulsg_background_rank=ulsg_result.loss_ulsg_background_rank,
            diagnostics=diagnostics,
        )
