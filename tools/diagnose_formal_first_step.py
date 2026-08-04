"""Reproduce and diagnose the supervision-isolated formal first step.

This utility deliberately consumes the audited weak manifest only.  Its
reproduction artifact contains sample identifiers and transformed OBB metadata,
never image paths, text, or pixel ground truth.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import fields, is_dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.gi_weak_dataset import GIWeakDataset
from tools.audit_real_model import synchronize_model_runtime_device
from train_gi_pvlseg import (
    _move_training_batch,
    build_joint_criterion,
    eligible_training_indices,
    load_layered_config,
)
from train_gi_pvlseg_formal import FORMAL_AMP_INIT_SCALE, configure_variant
from utils.gi_training_state import (
    GITrainingState,
    create_optimizer_and_scheduler,
    run_training_micro_step,
    set_reproducible_seed,
)


COMPONENTS = (
    "loss_gi_total",
    "loss_dopc_total",
    "loss_ulsg_total",
    "loss_global_softcon",
    "loss_total",
)
DOPC_SUBLOSSES = (
    "loss_center_band",
    "loss_extent_band",
    "loss_orientation",
    "loss_geometry_variance",
    "loss_presence",
    "loss_far_background",
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--train-manifest", required=True)
    parser.add_argument("--backbone-weight", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def _finite(value: torch.Tensor | None) -> bool:
    return value is not None and bool(torch.isfinite(value.detach()).all().item())


def _tensor_summary(value: torch.Tensor) -> dict[str, object]:
    detached = value.detach().float()
    finite = torch.isfinite(detached)
    summary: dict[str, object] = {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "finite": bool(finite.all().item()),
    }
    if bool(finite.any().item()):
        selected = detached[finite]
        summary.update(
            min=float(selected.min().cpu()),
            max=float(selected.max().cpu()),
            norm=float(torch.linalg.vector_norm(selected).cpu()),
        )
    return summary


def _all_output_tensors(value: object, prefix: str = "output"):
    if isinstance(value, torch.Tensor):
        yield prefix, value
    elif is_dataclass(value):
        for field in fields(value):
            yield from _all_output_tensors(
                getattr(value, field.name), f"{prefix}.{field.name}"
            )
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _all_output_tensors(item, f"{prefix}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from _all_output_tensors(item, f"{prefix}.{index}")


def _capture_random_state() -> dict[str, object]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
    }


def _restore_random_state(state: dict[str, object]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def _gradient_report(model: torch.nn.Module) -> dict[str, object]:
    first_nonfinite = None
    for name, parameter in model.named_parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            first_nonfinite = name
            break
    parameter = dict(model.named_parameters())["mask_head.0.weight"]
    gradient = parameter.grad
    return {
        "first_nonfinite_parameter": first_nonfinite,
        "mask_head.0.weight": None if gradient is None else _tensor_summary(gradient),
    }


def _loss_values(joint) -> dict[str, float]:
    return {
        key: float(value.detach().float().cpu())
        for key, value in joint.loss_dict().items()
    }


def diagnose_loss(
    *,
    model,
    criterion,
    optimizer,
    batch,
    rng_state,
    loss_name: str,
    amp: bool,
) -> dict[str, object]:
    optimizer.zero_grad(set_to_none=True)
    _restore_random_state(rng_state)
    model.train()
    scaler = torch.amp.GradScaler(
        "cuda", enabled=amp, init_scale=FORMAL_AMP_INIT_SCALE
    )
    scale_before = float(scaler.get_scale())
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        outputs = model(image=batch["image"], text=batch["text"], num_samples=2)
    forward_tensors = {
        name: _tensor_summary(value)
        for name, value in _all_output_tensors(outputs)
    }
    joint = criterion(
        model_outputs=outputs,
        obb_corners=batch["obb_corners"],
        obb_valid=batch["obb_valid"],
        sample_status=batch["sample_status"],
        image_size=tuple(batch["image"].shape[-2:]),
    )
    selected = getattr(joint, loss_name)
    scaler.scale(selected).backward()
    scaler.unscale_(optimizer)
    report = {
        "loss_name": loss_name,
        "amp": amp,
        "forward_finite": all(item["finite"] for item in forward_tensors.values()),
        "forward_tensors": forward_tensors,
        "losses": _loss_values(joint),
        "selected_loss_finite": _finite(selected),
        "grad_scaler_scale_before": scale_before,
        "grad_scaler_scale_after_unscale": float(scaler.get_scale()),
        "gradients": _gradient_report(model),
    }
    optimizer.zero_grad(set_to_none=True)
    return report


def diagnose_anomaly(*, model, criterion, optimizer, batch, rng_state):
    """Trace the first non-finite FP32 DOPC extent backward operation."""

    from trainers import dopc_criterion as dopc_module

    events: dict[str, object] = {}

    def tensor_hook(name: str, tensor: torch.Tensor) -> None:
        events[f"{name}.forward"] = _tensor_summary(tensor)
        if tensor.requires_grad:
            tensor.register_hook(
                lambda gradient, key=name: events.__setitem__(
                    f"{key}.backward", _tensor_summary(gradient)
                )
            )

    original_probability = dopc_module.posterior_probability_stats
    original_geometry = dopc_module.compute_posterior_geometry

    def probability_wrapper(*args, **kwargs):
        result = original_probability(*args, **kwargs)
        tensor_hook("posterior_probability", result.probabilities)
        tensor_hook("posterior_mean", result.posterior_mean)
        return result

    def geometry_wrapper(*args, **kwargs):
        result = original_geometry(*args, **kwargs)
        tensor_hook("covariance", result.covariance)
        tensor_hook("major_scale", result.major_scale)
        tensor_hook("minor_scale", result.minor_scale)
        tensor_hook("orientation", result.orientation_vec)
        tensor_hook("anisotropy", result.anisotropy)
        return result

    def mask_head_hook(_module, _inputs, output):
        tensor_hook("mask_head_output", output)

    handle = model.mask_head.register_forward_hook(mask_head_hook)
    optimizer.zero_grad(set_to_none=True)
    _restore_random_state(rng_state)
    exception = None
    try:
        with patch.object(
            dopc_module, "posterior_probability_stats", probability_wrapper
        ), patch.object(dopc_module, "compute_posterior_geometry", geometry_wrapper):
            with torch.autograd.detect_anomaly(check_nan=True):
                outputs = model(
                    image=batch["image"], text=batch["text"], num_samples=2
                )
                tensor_hook("segmentation_logits", outputs.seg_logit_samples)
                joint = criterion(
                    model_outputs=outputs,
                    obb_corners=batch["obb_corners"],
                    obb_valid=batch["obb_valid"],
                    sample_status=batch["sample_status"],
                    image_size=tuple(batch["image"].shape[-2:]),
                )
                tensor_hook("loss_extent_band", joint.loss_extent_band)
                joint.loss_extent_band.backward()
    except Exception as error:  # anomaly mode intentionally raises at first bad op
        exception = {"type": type(error).__name__, "message": str(error)}
    finally:
        handle.remove()
        events["parameter_gradients"] = _gradient_report(model)
        optimizer.zero_grad(set_to_none=True)
    return {"loss_name": "loss_extent_band", "amp": False, "exception": exception, "events": events}


def run_ten_steps(*, model, criterion, optimizer, scheduler, batch, rng_state):
    optimizer.zero_grad(set_to_none=True)
    _restore_random_state(rng_state)
    state = GITrainingState()
    scaler = torch.amp.GradScaler(
        "cuda", enabled=True, init_scale=FORMAL_AMP_INIT_SCALE
    )
    logs = []
    for step in range(1, 11):
        before = model.mask_head[0].weight.detach().clone()
        scale_before = float(scaler.get_scale())
        result = run_training_micro_step(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            state=state,
            batch=batch,
            posterior_samples=2,
            gradient_accumulation_steps=1,
            amp=True,
            gradient_clip_norm=1.0,
        )
        delta = torch.linalg.vector_norm(
            model.mask_head[0].weight.detach() - before
        ).float()
        logs.append(
            {
                "step": step,
                "loss_total": result.log["loss_total"],
                "loss_gi_total": result.log["loss_gi_total"],
                "loss_dopc_total": result.log["loss_dopc_total"],
                "loss_ulsg_total": result.log["loss_ulsg_total"],
                "loss_global_softcon": result.log["loss_global_softcon"],
                "gradient_norm": result.log["gradient_norm"],
                "scale_before": scale_before,
                "scale_after": float(scaler.get_scale()),
                "optimizer_stepped": result.optimizer_stepped,
                "mask_head_parameter_delta_norm": float(delta.cpu()),
                "finite": all(
                    np.isfinite(float(result.log[key]))
                    for key in (
                        "loss_total",
                        "loss_gi_total",
                        "loss_dopc_total",
                        "loss_ulsg_total",
                        "loss_global_softcon",
                        "gradient_norm",
                    )
                ),
            }
        )
    return logs


def main() -> int:
    args = parse_arguments()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    set_reproducible_seed(args.seed)
    config = load_layered_config(args.config_file, args.device)
    configure_variant(config, "full")
    from trainers import gi_pvlseg_unimedclip as model_module

    with patch.object(
        model_module, "download_gi_checkpoint", return_value=args.backbone_weight
    ):
        model = model_module.build_gi_pvlseg_unimedclip(config)
    model.to(args.device)
    synchronize_model_runtime_device(model, args.device)
    criterion = build_joint_criterion(config).to(args.device)
    optimizer, scheduler, _ = create_optimizer_and_scheduler(
        model,
        learning_rate=config.TRAIN.LEARNING_RATE,
        scheduler_t_max=config.TRAIN.SCHEDULER_T_MAX,
        scheduler_eta_min=config.TRAIN.SCHEDULER_ETA_MIN,
    )

    dataset = GIWeakDataset(args.train_manifest, output_size=(224, 224))
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        Subset(dataset, eligible_training_indices(dataset)),
        batch_size=2,
        shuffle=True,
        num_workers=0,
        collate_fn=GIWeakDataset.collate_fn,
        generator=generator,
        drop_last=True,
    )
    host_batch = next(iter(loader))
    batch = _move_training_batch(host_batch, args.device)
    reproduction = {
        "protocol": "GI_FORMAL_FIRST_STEP_REPRODUCTION_V1",
        "seed": args.seed,
        "batch_size": 2,
        "posterior_samples": 2,
        "samples": [
            {
                "sample_id": host_batch["sample_id"][index],
                "obb_corners": host_batch["obb_corners"][index].tolist(),
                "obb_valid": host_batch["obb_valid"][index].tolist(),
            }
            for index in range(2)
        ],
    }
    (output_dir / "reproduction_manifest.json").write_text(
        json.dumps(reproduction, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    rng_state = _capture_random_state()
    reports = []
    for amp in (True, False):
        for loss_name in (*COMPONENTS, *DOPC_SUBLOSSES):
            reports.append(
                diagnose_loss(
                    model=model,
                    criterion=criterion,
                    optimizer=optimizer,
                    batch=batch,
                    rng_state=rng_state,
                    loss_name=loss_name,
                    amp=amp,
                )
            )
    anomaly = diagnose_anomaly(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        batch=batch,
        rng_state=rng_state,
    )
    ten_steps = run_ten_steps(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        batch=batch,
        rng_state=rng_state,
    )
    payload = {
        "reproduction": reproduction,
        "reports": reports,
        "anomaly": anomaly,
        "ten_optimizer_steps": ten_steps,
    }
    (output_dir / "isolation_report.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    concise = [
        {
            "loss_name": item["loss_name"],
            "amp": item["amp"],
            "loss": item["losses"][item["loss_name"]],
            "first_nonfinite_parameter": item["gradients"]["first_nonfinite_parameter"],
            "mask_head_gradient": item["gradients"]["mask_head.0.weight"],
        }
        for item in reports
    ]
    print(json.dumps({"samples": reproduction["samples"], "reports": concise}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
