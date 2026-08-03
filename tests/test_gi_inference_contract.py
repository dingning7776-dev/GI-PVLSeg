import ast
import hashlib
import importlib
import inspect
import socket
import sys
import unittest
import urllib.request
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "trainers" / "gi_pvlseg_unimedclip.py"


def parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


class TestGIInferenceContract(unittest.TestCase):
    def test_model_forward_signature_is_image_text_num_samples_only(self):
        module = importlib.import_module("trainers.gi_pvlseg_unimedclip")
        signature = inspect.signature(module.GICustomCLIP.forward)
        self.assertEqual(
            list(signature.parameters), ["self", "image", "text", "num_samples"]
        )
        print(f"GI_MODEL_FORWARD_SIGNATURE={signature}")

    def test_all_new_forward_signatures_exclude_geometry_inputs(self):
        forbidden = {
            "obb",
            "obb_mask",
            "obb_corners",
            "geometry_prompt",
            "box_prompt",
        }
        for relative in (
            "trainers/gi_prob_attention.py",
            "trainers/gi_pvl_adapter.py",
            "trainers/gi_pvlseg_unimedclip.py",
        ):
            tree = parse(ROOT / relative)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "forward":
                    names = {
                        argument.arg
                        for argument in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
                    }
                    self.assertTrue(names.isdisjoint(forbidden), (relative, names & forbidden))

    def test_model_source_has_no_geometry_reader_or_criterion_dependency(self):
        source = MODEL_PATH.read_text(encoding="utf-8").lower()
        self.assertNotIn("obb", source)
        self.assertNotIn("gi_attention_criterion", source)
        tree = parse(MODEL_PATH)
        disallowed_calls = {"open", "imread", "imreadmulti", "image.open", "loadtxt"}
        observed = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    observed.add(node.func.id.lower())
                elif isinstance(node.func, ast.Attribute):
                    observed.add(node.func.attr.lower())
        self.assertTrue(observed.isdisjoint(disallowed_calls), observed & disallowed_calls)

    def test_import_does_not_download_or_attempt_network(self):
        attempts = []

        def blocked_network(*args, **kwargs):
            attempts.append((args, kwargs))
            raise AssertionError("network access attempted during model import")

        sys.modules.pop("trainers.gi_pvlseg_unimedclip", None)
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=blocked_network) as download:
            with mock.patch.object(socket.socket, "connect", side_effect=blocked_network):
                with mock.patch.object(urllib.request, "urlopen", side_effect=blocked_network):
                    importlib.import_module("trainers.gi_pvlseg_unimedclip")
        download.assert_not_called()
        self.assertEqual(attempts, [])
        print("GI_IMPORT_NETWORK_ATTEMPTS=0")

    def test_download_and_build_calls_are_not_module_level_expressions(self):
        tree = parse(MODEL_PATH)
        forbidden_names = {
            "download_gi_checkpoint",
            "load_gi_unimedclip_to_device",
            "build_gi_pvlseg_unimedclip",
            "hf_hub_download",
        }
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                function = node.value.func
                name = function.id if isinstance(function, ast.Name) else ""
                self.assertNotIn(name, forbidden_names)

    def test_original_entrypoints_are_unchanged(self):
        expected = {
            "train.py": "4ef0eb071461cbcbc2a5e645a543bc9c92b5c18419430ca1c1a764573613ecc8",
            "test.py": "9809d63af937bae9e29926274ca720d8ca31ec0b2a675eaf3c43fed8b3756dbc",
            "trainers/__init__.py": "e02d821b3a4cb33168e5cbb73275b5ae0eefafe65be04e117463207d9d79f58b",
        }
        for relative, digest in expected.items():
            actual = hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
            self.assertEqual(actual, digest, relative)


if __name__ == "__main__":
    unittest.main()
