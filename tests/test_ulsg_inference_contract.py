import ast
import builtins
import hashlib
import importlib
import inspect
import socket
import unittest
from pathlib import Path
from unittest import mock

from trainers.gi_pvlseg_unimedclip import GICustomCLIP
from trainers.ulsg_criterion import ULSGCriterion


ROOT = Path(__file__).resolve().parents[1]


class TestULSGInferenceContract(unittest.TestCase):
    def test_model_forward_signature_is_exact_and_annotation_free(self):
        signature = inspect.signature(GICustomCLIP.forward)
        self.assertEqual(str(signature), "(self, image, text, num_samples=30)")
        forbidden = {"obb", "annotation", "mask", "ground_truth", "label"}
        self.assertTrue(set(signature.parameters).isdisjoint(forbidden))

    def test_criterion_is_separate_from_model_and_no_obb_encoder_exists(self):
        model_source = (ROOT / "trainers/gi_pvlseg_unimedclip.py").read_text(encoding="utf-8")
        tree = ast.parse(model_source)
        self.assertNotIn("ULSGCriterion", model_source)
        names = {node.id.lower() for node in ast.walk(tree) if isinstance(node, ast.Name)}
        self.assertFalse(any("obb" in name for name in names))
        criterion_parameters = set(inspect.signature(ULSGCriterion.forward).parameters)
        self.assertIn("obb_corners", criterion_parameters)

    def test_inference_returns_posterior_only_and_semantic_aux_is_disabled(self):
        source = (ROOT / "trainers/gi_pvlseg_unimedclip.py").read_text(encoding="utf-8")
        tail = source.rsplit("# The fixed baseline performs", 1)[1]
        self.assertIn("return collect_stochastic_logits", tail)
        self.assertNotIn("SemanticFeatureAux", tail)
        config = (ROOT / "configs/GI_PVLSEG_BUSI.yaml").read_text(encoding="utf-8")
        self.assertIn("RETURN_DURING_INFERENCE: false", config)

    def test_no_teacher_distillation_memory_or_forbidden_feature_path(self):
        sources = "\n".join(
            (ROOT / relative).read_text(encoding="utf-8").lower()
            for relative in (
                "trainers/semantic_outputs.py",
                "trainers/ulsg_criterion.py",
                "trainers/gi_pvlseg_unimedclip.py",
            )
        )
        for forbidden in (
            "teacher_model",
            "ema_model",
            "distillation",
            "pseudo_label",
            "memory_bank",
            "pafe",
            "dbfe",
            "sam2",
        ):
            self.assertNotIn(forbidden, sources)
        criterion_source = (ROOT / "trainers/ulsg_criterion.py").read_text(encoding="utf-8")
        self.assertNotIn("encode_image(", criterion_source)
        self.assertNotIn("encode_text(", criterion_source)

    def test_import_has_zero_network_activity(self):
        attempted = []

        def blocked(*args, **kwargs):
            attempted.append((args, kwargs))
            raise AssertionError("Network access attempted during import")

        with mock.patch.object(socket, "socket", side_effect=blocked), mock.patch.object(
            builtins, "open", wraps=builtins.open
        ):
            importlib.reload(importlib.import_module("trainers.ulsg_criterion"))
        self.assertEqual(attempted, [])

    def test_original_test_entry_is_byte_identical(self):
        digest = hashlib.sha256((ROOT / "test.py").read_bytes()).hexdigest()
        self.assertEqual(
            digest,
            "9809d63af937bae9e29926274ca720d8ca31ec0b2a675eaf3c43fed8b3756dbc",
        )


if __name__ == "__main__":
    unittest.main()
