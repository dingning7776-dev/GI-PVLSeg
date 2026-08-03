"""Strict, fully classified MedCLIPSeg-to-GI checkpoint mapping audit."""

from __future__ import annotations

import argparse
import json
from typing import Mapping

import torch

try:
    from tools.audit_real_model import (
        audit_weight_file,
        build_gi_model,
        build_original_model,
        load_task_checkpoint,
        strict_load,
        OFFICIAL_BACKBONE_REMOTE_PATH,
        OFFICIAL_BACKBONE_SHA256,
        OFFICIAL_BACKBONE_SIZE,
        OFFICIAL_TASK_REMOTE_PATH,
        OFFICIAL_TASK_SHA256,
        OFFICIAL_TASK_SIZE,
    )
except ImportError:  # direct ``python tools/...py`` execution
    from audit_real_model import (
        audit_weight_file,
        build_gi_model,
        build_original_model,
        load_task_checkpoint,
        strict_load,
        OFFICIAL_BACKBONE_REMOTE_PATH,
        OFFICIAL_BACKBONE_SHA256,
        OFFICIAL_BACKBONE_SIZE,
        OFFICIAL_TASK_REMOTE_PATH,
        OFFICIAL_TASK_SHA256,
        OFFICIAL_TASK_SIZE,
    )


INHERITED_COMPONENTS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "norm_k",
    "norm_v",
    "out_proj",
    "gate",
    "proj_vis_down",
    "proj_vis_up",
    "proj_txt_down",
    "proj_txt_up",
    "mask_head",
    "upscale",
)


def classify_state_dict_mapping(
    source: Mapping[str, torch.Tensor], target: Mapping[str, torch.Tensor]
) -> dict[str, object]:
    source_keys, target_keys = set(source), set(target)
    common = source_keys & target_keys
    shape_mismatch = sorted(
        key for key in common if tuple(source[key].shape) != tuple(target[key].shape)
    )
    exact = sorted(key for key in common if key not in shape_mismatch)
    return {
        "exact_match_keys": exact,
        "renamed_equivalent_keys": [],
        "gi_new_keys": sorted(target_keys - source_keys),
        "missing_source_keys": sorted(source_keys - target_keys),
        "unexpected_checkpoint_keys": sorted(source_keys - target_keys),
        "shape_mismatch_keys": shape_mismatch,
        "ignored_keys": [],
    }


def max_abs_differences(
    first: Mapping[str, torch.Tensor], second: Mapping[str, torch.Tensor]
) -> tuple[float, dict[str, float]]:
    common = sorted(set(first) & set(second))
    differences = {
        key: float((first[key].detach().float() - second[key].detach().float()).abs().max())
        for key in common
    }
    component_differences = {}
    for component in INHERITED_COMPONENTS:
        values = [value for key, value in differences.items() if component in key]
        if not values:
            raise AssertionError(f"No inherited keys found for {component}")
        component_differences[component] = max(values)
    return max(differences.values(), default=0.0), component_differences


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--task-checkpoint", required=True)
    args = parser.parse_args()

    audit_weight_file(
        args.backbone,
        expected_size=OFFICIAL_BACKBONE_SIZE,
        expected_sha256=OFFICIAL_BACKBONE_SHA256,
        remote_path=OFFICIAL_BACKBONE_REMOTE_PATH,
    )
    audit_weight_file(
        args.task_checkpoint,
        expected_size=OFFICIAL_TASK_SIZE,
        expected_sha256=OFFICIAL_TASK_SHA256,
        remote_path=OFFICIAL_TASK_REMOTE_PATH,
    )
    original = build_original_model(args.backbone, device="cpu")
    gi_model = build_gi_model(args.backbone, device="cpu")
    checkpoint, checkpoint_state = load_task_checkpoint(args.task_checkpoint)
    original_load = strict_load(original, checkpoint_state)
    gi_load = strict_load(gi_model, checkpoint_state)
    mapping = classify_state_dict_mapping(original.state_dict(), gi_model.state_dict())
    maximum, components = max_abs_differences(
        original.state_dict(), gi_model.state_dict()
    )
    report = {
        "checkpoint_top_level_keys": list(checkpoint),
        "checkpoint_state_entries": len(checkpoint_state),
        "mapping_counts": {
            key: len(value) for key, value in mapping.items() if isinstance(value, list)
        },
        "mapping": mapping,
        "original_strict_load": original_load,
        "gi_strict_load": gi_load,
        "common_parameter_max_abs_difference": maximum,
        "component_max_abs_difference": components,
    }
    print("CHECKPOINT_COMPATIBILITY=" + json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
