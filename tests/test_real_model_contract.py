import inspect
import os
import unittest
from pathlib import Path

import torch

from tools.audit_real_model import (
    build_gi_model,
    build_original_model,
    load_gi_config,
    load_task_checkpoint,
    parameter_audit,
    strict_load,
)
from trainers.gi_pvlseg_unimedclip import GICustomCLIP


ROOT = Path(__file__).resolve().parents[1]
BACKBONE = os.environ.get("GI_STAGE5_BACKBONE")
TASK_CHECKPOINT = os.environ.get("GI_STAGE5_TASK_CHECKPOINT")
RUN_INTEGRATION = os.environ.get("GI_STAGE5_INTEGRATION") == "1"


class TestRealModelContract(unittest.TestCase):
    def test_gi_forward_signature_is_exact(self):
        self.assertEqual(
            str(inspect.signature(GICustomCLIP.forward)),
            "(self, image, text, num_samples=30)",
        )

    def test_gi_config_layers_over_unchanged_official_busi_values(self):
        config = load_gi_config("cpu")
        self.assertEqual(config.DATASET.SIZE, 224)
        self.assertEqual(config.MODEL.BACKBONE, "ViT-B/16")
        self.assertEqual(config.MODEL.ADAPTER_DIM, 256)
        self.assertEqual(config.MODEL.LAYERS, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        self.assertEqual(config.MODEL.DEVICE, "cpu")

    def test_inference_semantic_aux_is_disabled(self):
        source = (ROOT / "trainers/gi_pvlseg_unimedclip.py").read_text(encoding="utf-8")
        eval_tail = source.rsplit("# The fixed baseline performs", 1)[1]
        self.assertNotIn("SemanticFeatureAux", eval_tail)
        self.assertIn("return collect_stochastic_logits", eval_tail)

    def test_no_obb_encoder_or_criterion_parameter_dependency(self):
        stateful_source = "\n".join(
            (ROOT / relative).read_text(encoding="utf-8")
            for relative in (
                "trainers/gi_pvlseg_unimedclip.py",
                "trainers/gi_outputs.py",
            )
        ).lower()
        self.assertNotIn("obb_encoder", stateful_source)
        self.assertNotIn("dopc_criterion", stateful_source)
        self.assertNotIn("ulsg_criterion", stateful_source)

    def test_original_files_retain_fixed_hash_regression_elsewhere(self):
        source = (ROOT / "tests/test_ulsg_baseline_regression.py").read_text(encoding="utf-8")
        self.assertIn("test_original_medclipseg_files_are_byte_identical", source)


@unittest.skipUnless(
    RUN_INTEGRATION and BACKBONE and TASK_CHECKPOINT,
    "Set GI_STAGE5_INTEGRATION=1 and audited official weight paths",
)
class TestRealModelIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = build_original_model(BACKBONE, device="cpu")
        cls.gi = build_gi_model(BACKBONE, device="cpu")
        checkpoint, state = load_task_checkpoint(TASK_CHECKPOINT)
        cls.checkpoint_keys = list(checkpoint)
        cls.original_load = strict_load(cls.original, state)
        cls.gi_load = strict_load(cls.gi, state)
        cls.original.eval()
        cls.gi.eval()

    @classmethod
    def tearDownClass(cls):
        del cls.original, cls.gi

    def test_real_strict_checkpoint_load_has_no_difference(self):
        self.assertEqual(self.original_load["missing_keys"], [])
        self.assertEqual(self.gi_load["missing_keys"], [])
        self.assertEqual(self.original_load["unexpected_keys"], [])
        self.assertEqual(self.gi_load["unexpected_keys"], [])

    def test_real_parameter_counts_and_freeze_policy_match(self):
        original = parameter_audit(self.original)
        gi = parameter_audit(self.gi)
        self.assertEqual(original["total_parameters"], 214_580_757)
        self.assertEqual(original["trainable_parameters"], 18_677_268)
        self.assertEqual(original["total_parameters"], gi["total_parameters"])
        self.assertEqual(original["trainable_parameters"], gi["trainable_parameters"])
        self.assertTrue(gi["vision_encoder_frozen"])
        self.assertTrue(gi["text_encoder_frozen"])
        self.assertEqual(gi["unexpected_trainable"], [])

    def test_real_state_dict_common_parameters_are_identical(self):
        original = self.original.state_dict()
        gi = self.gi.state_dict()
        self.assertEqual(set(original), set(gi))
        maximum = max(
            float((original[key].float() - gi[key].float()).abs().max())
            for key in original
        )
        self.assertEqual(maximum, 0.0)

    def test_real_output_axes_and_finiteness(self):
        torch.manual_seed(20260803)
        image = torch.randn(1, 3, 224, 224)
        text = ["breast lesion"]
        with torch.no_grad():
            original = self.original(image, text, num_samples=1)
            gi_k1 = self.gi(image, text, num_samples=1)
            gi_k2 = self.gi(image, text, num_samples=2)
        self.assertEqual(tuple(original.shape), (1, 1, 224, 224))
        self.assertEqual(tuple(gi_k1.shape), (1, 1, 224, 224))
        self.assertEqual(tuple(gi_k2.shape), (1, 2, 224, 224))
        self.assertTrue(torch.isfinite(original).all())
        self.assertTrue(torch.isfinite(gi_k1).all())
        self.assertTrue(torch.isfinite(gi_k2).all())

    def test_real_models_have_no_batch_norm(self):
        for model in (self.original, self.gi):
            batch_norms = [
                module
                for module in model.modules()
                if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
            ]
            self.assertEqual(batch_norms, [])


if __name__ == "__main__":
    unittest.main()
