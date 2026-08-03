import ast
import importlib
import inspect
import unittest
from pathlib import Path

import torch

from trainers.gi_outputs import GIPVLAux, GIPVLModelOutput
from trainers.semantic_outputs import SemanticFeatureAux


ROOT = Path(__file__).resolve().parents[1]


class TestSemanticFeatureContract(unittest.TestCase):
    def test_shapes_and_vit_b16_formal_contract(self):
        auxiliary = SemanticFeatureAux(
            patch_features=torch.randn(2, 196, 512, requires_grad=True),
            text_features=torch.randn(2, 512, requires_grad=True),
            patch_grid_hw=(14, 14),
            feature_dtype=torch.float32,
            feature_normalized=False,
        )
        auxiliary.validate()
        self.assertEqual(tuple(auxiliary.patch_features.shape), (2, 196, 512))
        self.assertEqual(tuple(auxiliary.text_features.shape), (2, 512))

    def test_semantic_aux_preserves_autograd(self):
        patch = torch.randn(2, 16, 8, requires_grad=True)
        text = torch.randn(2, 8, requires_grad=True)
        auxiliary = SemanticFeatureAux(
            patch_features=patch,
            text_features=text,
            patch_grid_hw=(4, 4),
            feature_dtype=patch.dtype,
        )
        (auxiliary.patch_features.mean() + auxiliary.text_features.mean()).backward()
        self.assertTrue(torch.isfinite(patch.grad).all())
        self.assertTrue(torch.isfinite(text.grad).all())

    def test_contract_contains_no_hidden_states_or_text_token_tensor(self):
        fields = set(SemanticFeatureAux.__dataclass_fields__)
        self.assertNotIn("hidden_states", fields)
        self.assertNotIn("text_tokens", fields)
        self.assertNotIn("attention", fields)

    def test_model_constructs_aux_from_existing_final_features(self):
        source = (ROOT / "trainers/gi_pvlseg_unimedclip.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        semantic_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "SemanticFeatureAux"
        ]
        self.assertEqual(len(semantic_calls), 1)
        keywords = {item.arg: ast.unparse(item.value) for item in semantic_calls[0].keywords}
        self.assertEqual(keywords["patch_features"], "patch_features")
        self.assertEqual(keywords["text_features"], "semantic_text_features")
        self.assertEqual(keywords["feature_normalized"], "True")

    def test_inference_path_does_not_return_semantic_aux(self):
        config = (ROOT / "configs/GI_PVLSEG_BUSI.yaml").read_text(encoding="utf-8")
        self.assertIn("RETURN_DURING_INFERENCE: false", config)
        model_source = (ROOT / "trainers/gi_pvlseg_unimedclip.py").read_text(encoding="utf-8")
        inference_return = model_source.rsplit("return collect_stochastic_logits", 1)
        self.assertEqual(len(inference_return), 2)
        self.assertNotIn("semantic_aux", inference_return[1])

    def test_model_forward_signature_has_no_annotation_input(self):
        module = importlib.import_module("trainers.gi_pvlseg_unimedclip")
        signature = inspect.signature(module.GICustomCLIP.forward)
        self.assertEqual(list(signature.parameters), ["self", "image", "text", "num_samples"])

    def test_k1_stage3_output_fields_remain_unchanged(self):
        samples = torch.randn(2, 1, 8, 8)
        gi_aux = GIPVLAux(
            spatial_attention=torch.ones(2, 1, 4),
            spatial_mean_score=torch.ones(2, 1, 4),
            spatial_score_std=torch.ones(2, 1, 4),
            gate_values=torch.ones(1),
            layer_indices=(0,),
        )
        semantic = SemanticFeatureAux(
            patch_features=torch.randn(2, 4, 8),
            text_features=torch.randn(2, 8),
            patch_grid_hw=(2, 2),
            feature_dtype=torch.float32,
        )
        output = GIPVLModelOutput(
            seg_logits=samples[:, 0],
            softcon_loss=torch.tensor(0.2),
            gi_aux=gi_aux,
            seg_logit_samples=samples,
            semantic_aux=semantic,
        )
        torch.testing.assert_close(output.seg_logits, samples[:, 0])
        self.assertEqual(tuple(output.seg_logit_samples.shape), (2, 1, 8, 8))

    def test_import_does_not_invoke_builder(self):
        source = (ROOT / "trainers/gi_pvlseg_unimedclip.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        module_level_calls = [
            node
            for node in tree.body
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        ]
        self.assertEqual(module_level_calls, [])


if __name__ == "__main__":
    unittest.main()
