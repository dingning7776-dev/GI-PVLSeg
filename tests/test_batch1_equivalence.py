import inspect
import os
import unittest
from pathlib import Path

import torch

from tools.audit_batch1_equivalence import run_real_equivalence, static_batch_audit
from trainers.gi_pvlseg_unimedclip import GICustomCLIP


ROOT = Path(__file__).resolve().parents[1]
BACKBONE = os.environ.get("GI_STAGE5_BACKBONE")
TASK_CHECKPOINT = os.environ.get("GI_STAGE5_TASK_CHECKPOINT")
RUN_INTEGRATION = os.environ.get("GI_STAGE5_BATCH_INTEGRATION") == "1"


class TestBatchOneEquivalence(unittest.TestCase):
    def test_static_eval_path_has_no_training_softcon(self):
        report = static_batch_audit()
        self.assertEqual(report["batch_norm_references"], [])
        self.assertFalse(report["eval_contains_softcon"])
        self.assertFalse(report["eval_contains_batch_matrix_multiply"])
        self.assertFalse(report["model_level_mutable_cache"])

    def test_layer_norm_is_per_sample_not_batch_statistic(self):
        layer = torch.nn.LayerNorm(8).eval()
        first = torch.randn(1, 4, 8)
        second = torch.randn(1, 4, 8)
        batch = layer(torch.cat((first, second), dim=0))
        torch.testing.assert_close(batch[0], layer(first)[0])
        torch.testing.assert_close(batch[1], layer(second)[0])

    def test_forward_interface_contains_no_obb(self):
        parameters = set(inspect.signature(GICustomCLIP.forward).parameters)
        self.assertEqual(parameters, {"self", "image", "text", "num_samples"})

    def test_metric_aggregation_is_not_inside_model_forward(self):
        source = inspect.getsource(GICustomCLIP.forward).lower()
        for metric in ("dice", "surface", "nsd", "metric"):
            self.assertNotIn(metric, source)


@unittest.skipUnless(
    RUN_INTEGRATION and BACKBONE and TASK_CHECKPOINT,
    "Set GI_STAGE5_BATCH_INTEGRATION=1 and audited official weight paths",
)
class TestBatchOneRealIntegration(unittest.TestCase):
    def test_real_rng_replay_and_batch_equivalence(self):
        report = run_real_equivalence(BACKBONE, TASK_CHECKPOINT)
        self.assertEqual(report["rng_replay"]["max_abs_error"], 0.0)
        self.assertEqual(report["zero_noise"]["seg_logit_max_abs_error"], 0.0)
        self.assertLess(
            report["batch_two_vs_batch_one"]["sample1_max_abs_error"], 2e-5
        )
        self.assertLess(
            report["batch_two_vs_batch_one"]["sample2_max_abs_error"], 2e-5
        )
        self.assertGreater(report["random_repeat_max_abs_difference"], 0.0)


if __name__ == "__main__":
    unittest.main()
