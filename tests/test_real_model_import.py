import ast
import importlib
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class TestRealModelImport(unittest.TestCase):
    def test_required_environment_modules_import(self):
        expected = {
            "torch": "2.9.0",
            "torchvision": "0.24.0",
            "monai": "1.6.0",
            "transformers": "4.56.0",
            "huggingface_hub": "0.36.2",
        }
        for module_name, prefix in expected.items():
            with self.subTest(module=module_name):
                module = importlib.import_module(module_name)
                self.assertTrue(module.__version__.startswith(prefix))

    def test_original_and_gi_modules_import(self):
        original = importlib.import_module("trainers.medclipseg_unimedclip")
        gi = importlib.import_module("trainers.gi_pvlseg_unimedclip")
        self.assertTrue(callable(original.build_medclipseg_unimedclip))
        self.assertTrue(callable(gi.build_gi_pvlseg_unimedclip))

    def test_local_open_clip_library_version_is_recorded(self):
        namespace = {}
        exec((ROOT / "open_clip_lib/version.py").read_text(encoding="utf-8"), namespace)
        self.assertEqual(namespace["__version__"], "1.3.0")

    def test_import_contains_no_module_level_download_call(self):
        for relative in (
            "trainers/medclipseg_unimedclip.py",
            "trainers/gi_pvlseg_unimedclip.py",
        ):
            tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
            calls = [node for node in tree.body if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)]
            self.assertEqual(calls, [])

    def test_builder_is_the_explicit_download_boundary(self):
        for relative, function_name in (
            ("trainers/medclipseg_unimedclip.py", "download_checkpoint"),
            ("trainers/gi_pvlseg_unimedclip.py", "download_gi_checkpoint"),
        ):
            source = (ROOT / relative).read_text(encoding="utf-8")
            tree = ast.parse(source)
            functions = {
                node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
            }
            self.assertIn(function_name, functions)
            self.assertIn("hf_hub_download", ast.unparse(functions[function_name]))


if __name__ == "__main__":
    unittest.main()
