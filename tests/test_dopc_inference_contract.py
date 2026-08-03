import ast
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
CRITERION_PATH = ROOT / "trainers" / "dopc_criterion.py"
STAGE3_MODULES = (
    ROOT / "trainers" / "posterior_outputs.py",
    CRITERION_PATH,
    ROOT / "utils" / "posterior_geometry.py",
    ROOT / "utils" / "instance_responsibility.py",
)


def parse(path):
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


class TestDOPCInferenceContract(unittest.TestCase):
    def test_model_forward_remains_image_text_num_samples_only(self):
        module = importlib.import_module("trainers.gi_pvlseg_unimedclip")
        signature = inspect.signature(module.GICustomCLIP.forward)
        self.assertEqual(list(signature.parameters), ["self", "image", "text", "num_samples"])

    def test_model_and_criterion_are_ast_separated(self):
        model_source = MODEL_PATH.read_text(encoding="utf-8").lower()
        criterion_source = CRITERION_PATH.read_text(encoding="utf-8").lower()
        self.assertNotIn("dopc_criterion", model_source)
        self.assertNotIn("gi_pvlseg_unimedclip", criterion_source)
        forbidden_model_arguments = {
            "obb",
            "obb_mask",
            "obb_corners",
            "geometry_prompt",
            "box_prompt",
        }
        for node in ast.walk(parse(MODEL_PATH)):
            if isinstance(node, ast.FunctionDef) and node.name == "forward":
                arguments = {
                    item.arg
                    for item in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
                }
                self.assertTrue(arguments.isdisjoint(forbidden_model_arguments))

    def test_stage3_modules_have_no_pixel_target_or_file_reader_api(self):
        forbidden_names = {
            "ground_truth_mask",
            "label_root",
            "mask_root",
            "minimum_fusion",
        }
        forbidden_calls = {
            "open",
            "imread",
            "urlopen",
            "argmax",
            "threshold",
            "max_projection",
            "inverse_affine_projection",
        }
        prohibited_algorithm = "M" + "2O"
        for path in STAGE3_MODULES:
            tree = parse(path)
            observed_names = set()
            observed_calls = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    observed_names.add(node.id)
                elif isinstance(node, ast.Attribute):
                    observed_names.add(node.attr)
                elif isinstance(node, ast.FunctionDef):
                    observed_names.add(node.name)
                    observed_names.update(item.arg for item in node.args.args)
                    observed_names.update(item.arg for item in node.args.kwonlyargs)
                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        observed_calls.add(node.func.id)
                    elif isinstance(node.func, ast.Attribute):
                        observed_calls.add(node.func.attr)
            self.assertTrue(observed_names.isdisjoint(forbidden_names), path)
            self.assertNotIn(prohibited_algorithm, observed_names)
            self.assertTrue(observed_calls.isdisjoint(forbidden_calls), (path, observed_calls & forbidden_calls))

    def test_predictive_pixel_variance_is_diagnostic_not_a_loss(self):
        tree = parse(CRITERION_PATH)
        assignments = {
            target.id: ast.unparse(node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Name) and target.id.startswith("loss_")
        }
        for expression in assignments.values():
            self.assertNotIn("predictive_variance", expression)

    def test_import_smoke_has_zero_network_attempts(self):
        attempts = []

        def blocked(*args, **kwargs):
            attempts.append((args, kwargs))
            raise AssertionError("network access attempted during Stage 3 import")

        for module_name in (
            "trainers.posterior_outputs",
            "utils.posterior_geometry",
            "utils.instance_responsibility",
            "trainers.dopc_criterion",
        ):
            sys.modules.pop(module_name, None)
        with mock.patch("huggingface_hub.hf_hub_download", side_effect=blocked) as download:
            with mock.patch.object(socket.socket, "connect", side_effect=blocked):
                with mock.patch.object(urllib.request, "urlopen", side_effect=blocked):
                    importlib.import_module("trainers.posterior_outputs")
                    importlib.import_module("utils.posterior_geometry")
                    importlib.import_module("utils.instance_responsibility")
                    importlib.import_module("trainers.dopc_criterion")
        download.assert_not_called()
        self.assertEqual(attempts, [])
        print("DOPC_IMPORT_NETWORK_ATTEMPTS=0")


if __name__ == "__main__":
    unittest.main()
