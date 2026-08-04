from __future__ import annotations

import inspect
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import train_gi_pvlseg


def provenance(status: str) -> dict:
    return {
        "sample_status": status,
        "status": {"source": "test", "verified_image_level": True},
        "obb": {"status": "ok" if status == "positive_with_obb" else "not_applicable"},
    }


class TestRealPilotContract(unittest.TestCase):
    def test_git_commit_resolves_in_windows_linked_wsl_worktree(self):
        value = train_gi_pvlseg._git_commit()
        self.assertRegex(value, r"^[0-9a-f]{40}$")

    def test_real_cli_accepts_only_foundation_mode(self):
        arguments = [
            "train_gi_pvlseg.py",
            "--config-file", "configs/GI_PVLSEG_BUSI.yaml",
            "--output-dir", "unused",
            "--backbone-weight", "unimed_clip_vit_b16.pt",
            "--initialization", "foundation_only",
            "--train-manifest", "train.jsonl",
            "--validation-manifest", "validation.jsonl",
            "--validation-ground-truth-dir", "validation_targets",
            "--epochs", "3",
        ]
        with mock.patch.object(sys, "argv", arguments):
            parsed = train_gi_pvlseg.parse_arguments()
        self.assertEqual(parsed.initialization, "foundation_only")
        self.assertIsNone(parsed.task_checkpoint)

    def test_preflight_only_is_rejected_outside_real_mode(self):
        arguments = [
            "train_gi_pvlseg.py",
            "--config-file", "configs/GI_PVLSEG_BUSI.yaml",
            "--output-dir", "unused",
            "--backbone-weight", "unimed_clip_vit_b16.pt",
            "--task-checkpoint", "task.pth",
            "--dry-run",
            "--preflight-only",
        ]
        with mock.patch.object(sys, "argv", arguments), self.assertRaises(SystemExit):
            train_gi_pvlseg.parse_arguments()

    def test_memory_gate_requires_real_b2(self):
        arguments = [
            "train_gi_pvlseg.py",
            "--config-file", "configs/GI_PVLSEG_BUSI.yaml",
            "--output-dir", "unused",
            "--backbone-weight", "unimed_clip_vit_b16.pt",
            "--initialization", "foundation_only",
            "--train-manifest", "train.jsonl",
            "--validation-manifest", "validation.jsonl",
            "--validation-ground-truth-dir", "validation_targets",
            "--memory-gate-only",
            "--actual-batch-size", "2",
            "--posterior-samples", "2",
        ]
        with mock.patch.object(sys, "argv", arguments):
            parsed = train_gi_pvlseg.parse_arguments()
        self.assertTrue(parsed.memory_gate_only)
        self.assertEqual(parsed.actual_batch_size, 2)

    def test_memory_gate_rejects_batch_one(self):
        arguments = [
            "train_gi_pvlseg.py",
            "--config-file", "configs/GI_PVLSEG_BUSI.yaml",
            "--output-dir", "unused",
            "--backbone-weight", "unimed_clip_vit_b16.pt",
            "--initialization", "foundation_only",
            "--train-manifest", "train.jsonl",
            "--validation-manifest", "validation.jsonl",
            "--validation-ground-truth-dir", "validation_targets",
            "--memory-gate-only",
            "--actual-batch-size", "1",
        ]
        with mock.patch.object(sys, "argv", arguments), self.assertRaises(SystemExit):
            train_gi_pvlseg.parse_arguments()

    def test_real_cli_rejects_task_initialization(self):
        arguments = [
            "train_gi_pvlseg.py",
            "--config-file", "configs/GI_PVLSEG_BUSI.yaml",
            "--output-dir", "unused",
            "--backbone-weight", "unimed_clip_vit_b16.pt",
            "--task-checkpoint", "BUSI_task.pth",
            "--train-manifest", "train.jsonl",
            "--validation-manifest", "validation.jsonl",
            "--validation-ground-truth-dir", "validation_targets",
        ]
        with mock.patch.object(sys, "argv", arguments), self.assertRaises(SystemExit):
            train_gi_pvlseg.parse_arguments()

    def test_invalid_and_unknown_annotations_are_excluded(self):
        dataset = SimpleNamespace(
            records=[
                {"annotation_provenance": provenance("positive_with_obb")},
                {"annotation_provenance": provenance("confirmed_normal")},
                {"annotation_provenance": provenance("missing_or_unknown")},
                {"annotation_provenance": provenance("invalid_annotation")},
            ]
        )
        self.assertEqual(train_gi_pvlseg.eligible_training_indices(dataset), [0, 1])
        self.assertEqual(train_gi_pvlseg.positive_training_indices(dataset), [0])

    def test_softcon_gate_prefers_broad_normalized_obb_support(self):
        records = []
        for sample_id, width, height, side in (
            ("small", 100, 100, 20),
            ("large", 100, 100, 60),
            ("medium", 200, 100, 60),
        ):
            records.append(
                {
                    "sample_id": sample_id,
                    "original_width": width,
                    "original_height": height,
                    "obb_corners": [[[0, 0], [side, 0], [side, side], [0, side]]],
                    "annotation_provenance": provenance("positive_with_obb"),
                }
            )
        dataset = SimpleNamespace(records=records)
        self.assertEqual(
            train_gi_pvlseg.softcon_gate_training_indices(dataset), [1, 2]
        )

    def test_metric_empty_convention_matches_official_evaluation(self):
        empty = np.zeros((8, 8), dtype=bool)
        full = np.ones((8, 8), dtype=bool)
        self.assertEqual(train_gi_pvlseg._binary_metrics(empty, empty), (1.0, 1.0))
        self.assertEqual(train_gi_pvlseg._binary_metrics(full, empty), (0.0, 0.0))

    def test_validation_target_never_enters_model_or_training_micro_step(self):
        evaluation_source = inspect.getsource(train_gi_pvlseg.evaluate_pilot)
        training_source = inspect.getsource(train_gi_pvlseg.run_real_pilot)
        self.assertNotIn("ground_truth_mask", training_source)
        self.assertIn('batch["ground_truth_mask"]', evaluation_source)
        self.assertNotIn("criterion(", evaluation_source)
        self.assertIn("torch.no_grad()", evaluation_source)


if __name__ == "__main__":
    unittest.main()
