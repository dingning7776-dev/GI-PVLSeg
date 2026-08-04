import hashlib
import inspect
import unittest
from pathlib import Path

from trainers.gi_pvlseg_unimedclip import GICustomCLIP


ROOT = Path(__file__).resolve().parents[1]
STAGE6_MODULES = {
    "test_gi_amp_boundaries",
    "test_gi_checkpoint_resume",
    "test_gi_contrastive_batch_contract",
    "test_gi_joint_criterion",
    "test_gi_training_access",
    "test_gi_training_step",
    "test_stage6_regression",
}
LATER_STAGE_MODULES = {
    "test_busi_percentage_aliases",
    "test_busi_percentage_manifests",
    "test_gi_formal_metrics",
    "test_gi_formal_training_contract",
    "test_gi_numerics_regression",
    "test_gi_foundation_only",
    "test_gi_stage7_data",
    "test_gi_pilot",
}
ORIGINAL_HASHES = {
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


def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item


class TestStage6Regression(unittest.TestCase):
    def test_all_177_stage1_to_stage5_tests_remain_discoverable(self):
        suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern="test_*.py")
        prior = [
            test
            for test in flatten(suite)
            if test.__class__.__module__.split(".")[-1]
            not in STAGE6_MODULES | LATER_STAGE_MODULES
        ]
        self.assertEqual(len(prior), 177)

    def test_original_files_keep_stage5_hashes(self):
        for relative, expected in ORIGINAL_HASHES.items():
            with self.subTest(path=relative):
                digest = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
                self.assertEqual(digest, expected)

    def test_forward_and_inference_contracts_remain_annotation_free(self):
        signature = inspect.signature(GICustomCLIP.forward)
        self.assertEqual(tuple(signature.parameters), ("self", "image", "text", "num_samples"))
        source = inspect.getsource(GICustomCLIP.forward)
        self.assertIn("return collect_stochastic_logits", source)
        self.assertNotIn("obb_corners", source)

    def test_stage6_does_not_modify_original_entrypoints(self):
        changed = {
            "train_gi_pvlseg.py",
            "trainers/gi_joint_criterion.py",
            "utils/gi_training_state.py",
        }
        self.assertTrue(all((ROOT / path).is_file() for path in changed))
        self.assertEqual(
            hashlib.sha256((ROOT / "train.py").read_bytes()).hexdigest(),
            ORIGINAL_HASHES["train.py"],
        )


if __name__ == "__main__":
    unittest.main()
