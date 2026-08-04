"""Auditable synthetic-only optimization state for GI-PVLSeg Stage 6."""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

from trainers.gi_joint_criterion import GIJointCriterion, GIJointLossOutput
from utils.instance_responsibility import SampleAnnotationStatus


@dataclass
class GITrainingState:
    epoch: int = 0
    global_step: int = 0
    micro_step: int = 0


@dataclass(frozen=True)
class OptimizerAudit:
    trainable_parameter_names: tuple[str, ...]
    trainable_parameter_count: int
    optimizer_param_group_count: int
    optimizer_parameter_count_per_group: tuple[int, ...]
    frozen_parameters_in_optimizer: tuple[str, ...]
    trainable_parameters_missing_from_optimizer: tuple[str, ...]


@dataclass
class GITrainStepResult:
    log: dict[str, object]
    optimizer_stepped: bool
    joint_output: GIJointLossOutput | None = None


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_synthetic_batch(
    actual_batch_size: int,
    *,
    device: str | torch.device,
    image_size: int = 224,
) -> dict[str, object]:
    if actual_batch_size < 1:
        raise ValueError("actual_batch_size must be positive")
    if image_size != 224:
        raise ValueError("Stage 6 synthetic audit requires 224x224 images")
    resolved = torch.device(device)
    images = torch.randn(actual_batch_size, 3, image_size, image_size, device=resolved)
    texts = [f"synthetic lesion template {index}" for index in range(actual_batch_size)]
    corners = []
    for index in range(actual_batch_size):
        offset = float(index % 3) * 4.0
        corners.append(
            [[56.0 + offset, 64.0], [168.0, 64.0 + offset],
             [168.0 - offset, 160.0], [56.0, 160.0 - offset]]
        )
    obb_corners = torch.tensor(corners, dtype=torch.float32, device=resolved)[:, None]
    return {
        "image": images,
        "text": texts,
        "obb_corners": obb_corners,
        "obb_valid": torch.ones(actual_batch_size, 1, dtype=torch.bool, device=resolved),
        "sample_status": torch.full(
            (actual_batch_size,),
            int(SampleAnnotationStatus.POSITIVE_WITH_OBB),
            dtype=torch.long,
            device=resolved,
        ),
    }


def create_optimizer_and_scheduler(
    model: torch.nn.Module,
    *,
    learning_rate: float,
    scheduler_t_max: int,
    scheduler_eta_min: float,
) -> tuple[torch.optim.Adam, torch.optim.lr_scheduler.CosineAnnealingLR, OptimizerAudit]:
    trainable = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
    if not trainable:
        raise RuntimeError("Model has no trainable parameters")
    optimizer = torch.optim.Adam([value for _, value in trainable], lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=scheduler_t_max, eta_min=scheduler_eta_min
    )
    audit = audit_optimizer(model, optimizer)
    if audit.frozen_parameters_in_optimizer or audit.trainable_parameters_missing_from_optimizer:
        raise RuntimeError("Optimizer parameter audit failed")
    return optimizer, scheduler, audit


def audit_optimizer(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer
) -> OptimizerAudit:
    named = dict(model.named_parameters())
    optimizer_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    frozen_in = tuple(
        name for name, value in named.items() if not value.requires_grad and id(value) in optimizer_ids
    )
    missing = tuple(
        name for name, value in named.items() if value.requires_grad and id(value) not in optimizer_ids
    )
    trainable_names = tuple(name for name, value in named.items() if value.requires_grad)
    return OptimizerAudit(
        trainable_parameter_names=trainable_names,
        trainable_parameter_count=sum(named[name].numel() for name in trainable_names),
        optimizer_param_group_count=len(optimizer.param_groups),
        optimizer_parameter_count_per_group=tuple(
            sum(parameter.numel() for parameter in group["params"])
            for group in optimizer.param_groups
        ),
        frozen_parameters_in_optimizer=frozen_in,
        trainable_parameters_missing_from_optimizer=missing,
    )


def _tensor_bytes(value: object) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(_tensor_bytes(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(_tensor_bytes(item) for item in value)
    return 0


def optimizer_state_bytes(optimizer: torch.optim.Optimizer) -> int:
    return _tensor_bytes(optimizer.state)


def model_parameter_bytes(model: torch.nn.Module) -> int:
    return sum(value.numel() * value.element_size() for value in model.parameters())


def gradient_bytes(model: torch.nn.Module) -> int:
    return sum(
        value.grad.numel() * value.grad.element_size()
        for value in model.parameters()
        if value.grad is not None
    )


def _gradient_norm(model: torch.nn.Module) -> torch.Tensor:
    gradients = [
        value.grad.detach().float().norm(2)
        for value in model.parameters()
        if value.requires_grad and value.grad is not None
    ]
    if not gradients:
        return torch.tensor(0.0, device=next(model.parameters()).device)
    return torch.stack(gradients).norm(2)


def _assert_finite_gradients(model: torch.nn.Module) -> None:
    for name, value in model.named_parameters():
        if value.grad is not None and not bool(torch.isfinite(value.grad).all().item()):
            raise FloatingPointError(f"non-finite gradient: {name}")


def _assert_backbone_has_no_gradient(model: torch.nn.Module) -> None:
    for name, value in model.named_parameters():
        if name.startswith(("vision_model.", "text_model.")) and value.grad is not None:
            raise RuntimeError(f"frozen backbone parameter received gradient: {name}")


def _memory_values(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {
            "allocated_memory": 0.0,
            "reserved_memory": 0.0,
            "peak_memory": 0.0,
            "peak_reserved_memory": 0.0,
        }
    return {
        "allocated_memory": torch.cuda.memory_allocated(device) / 2**20,
        "reserved_memory": torch.cuda.memory_reserved(device) / 2**20,
        "peak_memory": torch.cuda.max_memory_allocated(device) / 2**20,
        "peak_reserved_memory": torch.cuda.max_memory_reserved(device) / 2**20,
    }


def run_training_micro_step(
    *,
    model: torch.nn.Module,
    criterion: GIJointCriterion,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    state: GITrainingState,
    batch: dict[str, object],
    posterior_samples: int,
    gradient_accumulation_steps: int,
    amp: bool,
    gradient_clip_norm: float | None,
    retain_joint_output_for_test: bool = False,
) -> GITrainStepResult:
    if posterior_samples < 2:
        raise ValueError("Stage 6 DOPC training audit requires posterior_samples >= 2")
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be positive")
    image = batch["image"]
    if not isinstance(image, torch.Tensor):
        raise TypeError("Synthetic batch image must be a tensor")
    device = image.device
    model.train()
    started = time.perf_counter()
    learning_rate = float(optimizer.param_groups[0]["lr"])
    try:
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp and device.type == "cuda",
        ):
            outputs = model(
                image=image,
                text=batch["text"],
                num_samples=posterior_samples,
            )
        if outputs.seg_logit_samples is None or tuple(outputs.seg_logit_samples.shape[:2]) != (
            image.shape[0], posterior_samples
        ):
            raise RuntimeError("posterior shape is not [B,K,H,W]")
        joint = criterion(
            model_outputs=outputs,
            obb_corners=batch["obb_corners"],
            obb_valid=batch["obb_valid"],
            sample_status=batch["sample_status"],
            image_size=tuple(image.shape[-2:]),
        )
        if not bool(torch.isfinite(joint.loss_total.detach()).item()):
            raise FloatingPointError("non-finite loss_total")
        scaled_loss = joint.loss_total / gradient_accumulation_steps
        scaler.scale(scaled_loss).backward()
        state.micro_step += 1
        accumulation_index = state.micro_step
        optimizer_stepped = state.micro_step == gradient_accumulation_steps
        grad_norm = _gradient_norm(model)
        current_gradient_bytes = gradient_bytes(model)
        if optimizer_stepped:
            scaler.unscale_(optimizer)
            _assert_finite_gradients(model)
            _assert_backbone_has_no_gradient(model)
            grad_norm = _gradient_norm(model)
            if not bool(torch.isfinite(grad_norm).item()):
                raise FloatingPointError("non-finite gradient norm")
            if gradient_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    [value for value in model.parameters() if value.requires_grad],
                    max_norm=gradient_clip_norm,
                    error_if_nonfinite=True,
                )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            state.global_step += 1
            state.micro_step = 0
    except Exception:
        optimizer.zero_grad(set_to_none=True)
        state.micro_step = 0
        raise

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    values: dict[str, object] = {
        "global_step": state.global_step,
        "micro_step": accumulation_index,
        "actual_batch_size": image.shape[0],
        "contrastive_batch_size": joint.diagnostics["contrastive_batch_size"],
        "posterior_samples": posterior_samples,
        "loss_total": joint.loss_total,
        "loss_gi_total": joint.loss_gi_total,
        "loss_dopc_total": joint.loss_dopc_total,
        "loss_ulsg_total": joint.loss_ulsg_total,
        "loss_global_softcon": joint.loss_global_softcon,
        "loss_ulsg_local_softcon": joint.loss_ulsg_local_softcon,
        "loss_ulsg_background_rank": joint.loss_ulsg_background_rank,
        "local_softcon_active": joint.diagnostics["local_softcon_active"],
        "global_softcon_active": joint.diagnostics["global_softcon_active"],
        "ulsg_background_active": joint.diagnostics["ulsg_background_active"],
        "valid_gi_samples": joint.diagnostics["valid_gi_samples"],
        "valid_dopc_instances": joint.diagnostics["valid_dopc_instances"],
        "valid_ulsg_samples": joint.diagnostics["valid_ulsg_samples"],
        "gradient_norm": grad_norm,
        "gradient_norm_is_scaled": bool(
            amp and device.type == "cuda" and not optimizer_stepped
        ),
        "learning_rate": learning_rate,
        "scaler_scale": scaler.get_scale(),
        "optimizer_stepped": optimizer_stepped,
        "optimizer_state_bytes": optimizer_state_bytes(optimizer),
        "gradient_bytes": current_gradient_bytes,
        "model_parameter_bytes": model_parameter_bytes(model),
        "step_seconds": elapsed,
    }
    values.update(_memory_values(device))
    detached_log = {
        key: (float(value.detach().cpu()) if isinstance(value, torch.Tensor) else value)
        for key, value in values.items()
    }
    return GITrainStepResult(
        log=detached_log,
        optimizer_stepped=optimizer_stepped,
        joint_output=joint if retain_joint_output_for_test else None,
    )
