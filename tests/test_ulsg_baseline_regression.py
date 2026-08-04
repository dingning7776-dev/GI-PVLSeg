import hashlib
import inspect
import unittest
from pathlib import Path

import torch

from trainers.gi_outputs import GIPVLAux, GIPVLModelOutput
from trainers.gi_pvlseg_unimedclip import GICustomCLIP


ROOT = Path(__file__).resolve().parents[1]


class TestULSGBaselineRegression(unittest.TestCase):
    def test_all_104_pre_stage4_tests_remain_discoverable(self):
        modules = [
            "tests.test_dopc_baseline_regression",
            "tests.test_dopc_criterion",
            "tests.test_dopc_inference_contract",
            "tests.test_gi_attention_criterion",
            "tests.test_gi_baseline_regression",
            "tests.test_gi_inference_contract",
            "tests.test_gi_prob_attention",
            "tests.test_no_gt_access",
            "tests.test_obb_transforms",
            "tests.test_posterior_geometry",
            "tests.test_posterior_sampling_contract",
        ]
        suite = unittest.defaultTestLoader.loadTestsFromNames(modules)
        self.assertEqual(suite.countTestCases(), 104)

    def test_stage3_criterion_and_geometry_files_are_byte_identical(self):
        expected = {
            "trainers/gi_attention_criterion.py": "590451d31e28f59794669e2701f4e69284574e1a151f1fb14766f4365b13ad45",
            "trainers/dopc_criterion.py": "47946bb3df948af02b6f9f66cadca7e8d72c0950cd1fb48c79ddb16c5b1b682f",
            "trainers/posterior_outputs.py": "48f05c06c89869b016c27f7cb559d4b01040a3f01da1ee58bb436d4f42812d7e",
            "utils/posterior_geometry.py": "b6e12878ccf0a9b60069f5bf41917f22fc73e4cee1a1fbf729e750ec41bbe023",
            "utils/instance_responsibility.py": "57c6d3e9e73439eba307e44d04a4adf8f615ca56e43a261e4df08e01a66cc3e0",
        }
        for relative, digest in expected.items():
            with self.subTest(relative=relative):
                self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), digest)

    def test_original_medclipseg_files_are_byte_identical(self):
        expected = {
            "trainers/layers.py": "998cf374af07bd33bea9bcb1fcae7572c067f21df3ecbe7995d6c4fb187c2776",
            "trainers/medclipseg_unimedclip.py": "3ba05d6bca6dbba71eb54bf801f7731215e6bc67df7a49bb95b8c4ecb9d0cb44",
            "trainers/scale_block.py": "8f5da6c27a5793ccdf6b2892b5cabae2408ebe6cf846f04526d28d7a79efd5e9",
            "train.py": "4ef0eb071461cbcbc2a5e645a543bc9c92b5c18419430ca1c1a764573613ecc8",
            "test.py": "9809d63af937bae9e29926274ca720d8ca31ec0b2a675eaf3c43fed8b3756dbc",
            "datasets/dataloader.py": "4435869f6a75ea5910a1206345a07593297f97405ec7efce24778a6dbc9da353",
            "configs/BUSI.yaml": "3230ec1a020a0d6d4ad3638ff4865dec01bf6517d43ebf23ae3579f89046793d",
            "trainers/__init__.py": "e02d821b3a4cb33168e5cbb73275b5ae0eefafe65be04e117463207d9d79f58b",
            "utils/eval.py": "49d88ec52ebd7712b21628aeee64bd2c7197c99dc80ad79dc04554d8a78d572e",
        }
        for relative, digest in expected.items():
            with self.subTest(relative=relative):
                self.assertEqual(hashlib.sha256((ROOT / relative).read_bytes()).hexdigest(), digest)

    def test_stage3_output_constructs_without_semantic_aux(self):
        gi_aux = GIPVLAux(
            spatial_attention=torch.ones(1, 1, 4),
            spatial_mean_score=torch.ones(1, 1, 4),
            spatial_score_std=torch.ones(1, 1, 4),
            gate_values=torch.ones(1),
            layer_indices=(0,),
        )
        output = GIPVLModelOutput(
            seg_logits=torch.ones(1, 8, 8),
            softcon_loss=torch.tensor(0.0),
            gi_aux=gi_aux,
            seg_logit_samples=torch.ones(1, 1, 8, 8),
        )
        self.assertIsNone(output.semantic_aux)

    def test_ulsg_connects_only_through_independent_joint_criterion(self):
        train_source = (ROOT / "train.py").read_text(encoding="utf-8")
        self.assertNotIn("ULSG", train_source)
        original_registry = (ROOT / "trainers/__init__.py").read_text(encoding="utf-8")
        self.assertNotIn("ULSG", original_registry)
        joint_source = (ROOT / "trainers/gi_joint_criterion.py").read_text(
            encoding="utf-8"
        )
        self.assertIn("ULSGCriterion", joint_source)
        config = (ROOT / "configs/GI_PVLSEG_BUSI.yaml").read_text(encoding="utf-8")
        self.assertIn("CONNECTED_TO_TRAIN_LOOP: true", config)

    def test_model_signature_and_k1_contract_remain_stable(self):
        self.assertEqual(
            str(inspect.signature(GICustomCLIP.forward)),
            "(self, image, text, num_samples=30)",
        )


if __name__ == "__main__":
    unittest.main()
