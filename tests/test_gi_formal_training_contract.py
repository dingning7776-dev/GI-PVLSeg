from __future__ import annotations

import inspect
import sys
import unittest
from unittest import mock

import train_gi_pvlseg_formal as formal


class TestGIFormalTrainingContract(unittest.TestCase):
    def _arguments(self) -> list[str]:
        return [
            "train_gi_pvlseg_formal.py",
            "--config-file", "configs/GI_PVLSEG_BUSI.yaml",
            "--experiment-label", "2.5pct",
            "--variant", "full",
            "--seed", "666",
            "--train-manifest", "train.jsonl",
            "--validation-manifest", "validation.jsonl",
            "--test-manifest", "test.jsonl",
            "--validation-ground-truth-dir", "val_targets",
            "--test-ground-truth-dir", "test_targets",
            "--weak-access-audit", "access.json",
            "--backbone-weight", "unimed_clip_vit_b16.pt",
            "--output-dir", "output",
        ]

    def test_fixed_formal_batch_sampling_and_epoch_contract(self):
        with mock.patch.object(sys, "argv", self._arguments()):
            args = formal.parse_arguments()
        self.assertEqual(args.train_batch_size, 2)
        self.assertEqual(args.train_posterior_samples, 2)
        self.assertEqual(args.eval_posterior_samples, 30)
        self.assertEqual(args.epochs, 100)
        self.assertEqual(formal.FORMAL_AMP_INIT_SCALE, 4096.0)
        self.assertLess(formal.FORMAL_AMP_INIT_SCALE, 65536.0)

    def test_task_checkpoint_is_not_an_argument(self):
        with mock.patch.object(sys, "argv", self._arguments() + ["--task-checkpoint", "task.pth"]), self.assertRaises(SystemExit):
            formal.parse_arguments()

    def test_test_evaluation_occurs_after_best_checkpoint_load(self):
        source = inspect.getsource(formal.run)
        load_position = source.index('torch.load(output_dir / "best.pth"')
        test_position = source.index("test_metrics = evaluate_formal")
        self.assertLess(load_position, test_position)
        self.assertNotIn("test_metrics[", source[:load_position])

    def test_variant_weights_do_not_add_method_modules(self):
        expected = {
            "foundation_only_baseline": (0.0, 0.0, 0.0),
            "gi_only": (1.0, 0.0, 0.0),
            "dopc_only": (0.0, 1.0, 0.0),
            "gi_dopc": (1.0, 1.0, 0.0),
            "full": (1.0, 1.0, 1.0),
        }
        from train_gi_pvlseg import load_layered_config

        for variant, weights in expected.items():
            config = load_layered_config("configs/GI_PVLSEG_BUSI.yaml", "cpu")
            formal.configure_variant(config, variant)
            self.assertEqual(
                (
                    config.LOSS.JOINT.GI_WEIGHT,
                    config.LOSS.JOINT.DOPC_WEIGHT,
                    config.LOSS.JOINT.ULSG_WEIGHT,
                ),
                weights,
            )


if __name__ == "__main__":
    unittest.main()
