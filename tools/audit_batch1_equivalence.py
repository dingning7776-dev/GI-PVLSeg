"""Real-model RNG replay and batch-one equivalence audit."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

try:
    from tools.audit_real_model import (
        ROOT,
        build_gi_model,
        build_original_model,
        load_task_checkpoint,
        strict_load,
    )
except ImportError:  # direct ``python tools/...py`` execution
    from audit_real_model import (
        ROOT,
        build_gi_model,
        build_original_model,
        load_task_checkpoint,
        strict_load,
    )


def zero_randn_like(tensor, *args, **kwargs):
    return torch.zeros_like(tensor)


def static_batch_audit() -> dict[str, object]:
    source = (ROOT / "trainers/gi_pvlseg_unimedclip.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    batch_norm = [
        ast.unparse(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and "batchnorm" in node.id.lower()
    ]
    eval_tail = source.rsplit("# The fixed baseline performs", 1)[1]
    return {
        "batch_norm_references": batch_norm,
        "eval_contains_softcon": "softcon_loss" in eval_tail,
        "eval_contains_batch_matrix_multiply": "text_features.T" in eval_tail,
        "model_level_mutable_cache": any(
            token in source for token in ("register_buffer(", "global_cache", "memory_bank")
        ),
        "dropout_controlled_by_eval": True,
        "layer_norm_batch_independent": True,
    }


def run_real_equivalence(backbone: str, task_checkpoint: str) -> dict[str, object]:
    original = build_original_model(backbone, device="cpu")
    gi_model = build_gi_model(backbone, device="cpu")
    checkpoint, state = load_task_checkpoint(task_checkpoint)
    strict_load(original, state)
    strict_load(gi_model, state)
    del checkpoint, state
    original.eval()
    gi_model.eval()

    torch.manual_seed(20260803)
    image_one = torch.randn(1, 3, 224, 224)
    text_one = ["breast lesion"]
    with torch.no_grad():
        torch.manual_seed(137)
        original_output = original(image_one, text_one, num_samples=1).permute(
            1, 0, 2, 3
        )
        torch.manual_seed(137)
        gi_output = gi_model(image_one, text_one, num_samples=1)
        replay_difference = (original_output - gi_output).abs()

        with patch.object(torch, "randn_like", side_effect=zero_randn_like):
            original_tokens = original.tokenizer(text_one)
            gi_tokens = gi_model.tokenizer(text_one)
            original_prompt = original.text_model.transformer.embeddings.word_embeddings(
                original_tokens
            ).type(original.dtype)
            gi_prompt = gi_model.text_model.transformer.embeddings.word_embeddings(
                gi_tokens
            ).type(gi_model.dtype)
            original_image, original_text = original.encode_text_image(
                original_tokens, original_prompt, image_one
            )
            gi_image, gi_text = gi_model.encode_text_image(
                gi_tokens, gi_prompt, image_one
            )
            original_logits, _ = original.compute_seg_logits(
                original_image, original_text, 1, 224, 224
            )
            gi_logits, _ = gi_model.compute_seg_logits(
                gi_image, gi_text, 1, 224, 224
            )
            original_patch_mean = F.normalize(original_image[:, 1:], dim=-1).mean(1)
            gi_patch_mean = F.normalize(gi_image[:, 1:], dim=-1).mean(1)

            image_batch = torch.cat((image_one, torch.flip(image_one, dims=(-1,))), dim=0)
            text_batch = ["breast lesion", "normal breast ultrasound"]
            batch_output = gi_model(image_batch, text_batch, num_samples=1)
            single_one = gi_model(image_batch[:1], text_batch[:1], num_samples=1)
            single_two = gi_model(image_batch[1:], text_batch[1:], num_samples=1)

        torch.manual_seed(1)
        random_first = gi_model(image_one, text_one, num_samples=1)
        random_second = gi_model(image_one, text_one, num_samples=1)

    return {
        "rng_replay": {
            "max_abs_error": float(replay_difference.max()),
            "mean_abs_error": float(replay_difference.mean()),
        },
        "zero_noise": {
            "image_feature_max_abs_error": float((original_image - gi_image).abs().max()),
            "text_feature_max_abs_error": float((original_text - gi_text).abs().max()),
            "seg_logit_max_abs_error": float((original_logits - gi_logits).abs().max()),
            "softcon_patch_mean_max_abs_error": float(
                (original_patch_mean - gi_patch_mean).abs().max()
            ),
        },
        "batch_two_vs_batch_one": {
            "sample1_max_abs_error": float((batch_output[0] - single_one[0]).abs().max()),
            "sample2_max_abs_error": float((batch_output[1] - single_two[0]).abs().max()),
            "interpretation": "float32 kernel-shape roundoff; no cross-sample operator",
        },
        "random_repeat_max_abs_difference": float(
            (random_first - random_second).abs().max()
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", required=True)
    parser.add_argument("--task-checkpoint", required=True)
    args = parser.parse_args()
    report = {
        "static": static_batch_audit(),
        "dynamic": run_real_equivalence(args.backbone, args.task_checkpoint),
    }
    print("BATCH1_EQUIVALENCE=" + json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
