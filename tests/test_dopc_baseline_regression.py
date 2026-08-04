import ast
import hashlib
import importlib
import inspect
import unittest
from pathlib import Path

import torch

from trainers.posterior_outputs import collect_stochastic_logits


ROOT = Path(__file__).resolve().parents[1]
BASELINE_SHA256 = {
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


class TestDOPCBaselineRegression(unittest.TestCase):
    def test_stage1_and_stage2_test_inventory_remains_54(self):
        files = (
            "tests/test_no_gt_access.py",
            "tests/test_obb_transforms.py",
            "tests/test_gi_prob_attention.py",
            "tests/test_gi_baseline_regression.py",
            "tests/test_gi_attention_criterion.py",
            "tests/test_gi_inference_contract.py",
        )
        test_count = 0
        for relative in files:
            tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
            test_count += sum(
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name.startswith("test_")
                for node in ast.walk(tree)
            )
        self.assertEqual(test_count, 54)

    def test_k1_reuses_stage2_first_sample_without_extra_rng_call(self):
        first_sample = torch.randn(2, 8, 8, requires_grad=True)
        call_count = 0

        def must_not_run():
            nonlocal call_count
            call_count += 1
            return torch.empty_like(first_sample)

        result = collect_stochastic_logits(
            must_not_run, 1, first_sample=first_sample
        )
        self.assertEqual(call_count, 0)
        self.assertEqual(tuple(result.shape), (2, 1, 8, 8))
        torch.testing.assert_close(result[:, 0], first_sample, rtol=0, atol=0)

    def test_original_medclipseg_files_keep_fixed_hashes(self):
        for relative, expected in BASELINE_SHA256.items():
            actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
            self.assertEqual(actual, expected, relative)

    def test_model_signature_and_criterion_separation(self):
        module = importlib.import_module("trainers.gi_pvlseg_unimedclip")
        signature = inspect.signature(module.GICustomCLIP.forward)
        self.assertEqual(list(signature.parameters), ["self", "image", "text", "num_samples"])
        model_source = (ROOT / "trainers/gi_pvlseg_unimedclip.py").read_text(encoding="utf-8")
        self.assertNotIn("DOPCCriterion", model_source)
        self.assertNotIn("dopc_criterion", model_source)

    def test_later_training_entry_remains_independent_of_original_entrypoints(self):
        status = (ROOT / "trainers/__init__.py").read_text(encoding="utf-8")
        self.assertNotIn("DOPC", status)
        self.assertNotIn("GIJointCriterion", status)
        gi_entry = ROOT / "train_gi_pvlseg.py"
        self.assertTrue(gi_entry.is_file())
        entry_source = gi_entry.read_text(encoding="utf-8")
        self.assertIn("GIJointCriterion", entry_source)
        self.assertNotIn("DatasetSegmentation", entry_source)


if __name__ == "__main__":
    unittest.main()
