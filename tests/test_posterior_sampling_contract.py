import ast
import importlib
import inspect
import unittest
from pathlib import Path

import torch
import torch.nn as nn

from trainers.gi_outputs import GIPVLAux, GIPVLModelOutput
from trainers.posterior_outputs import (
    collect_stochastic_logits,
    posterior_probability_stats,
    validate_num_samples,
)


ROOT = Path(__file__).resolve().parents[1]


class TinyPosteriorSampler(nn.Module):
    """CPU-only stochastic stub; no encoder or checkpoint dependency."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, image, text, num_samples=2):
        del text

        def sample_once():
            return image[:, 0] * self.scale + torch.randn_like(image[:, 0]) * 0.1

        return collect_stochastic_logits(sample_once, num_samples)


class TestPosteriorSamplingContract(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.image = torch.ones(2, 1, 8, 8)
        self.model = TinyPosteriorSampler()

    def test_k1_and_k2_use_batch_sample_spatial_order(self):
        self.assertEqual(tuple(self.model(self.image, ["a", "b"], 1).shape), (2, 1, 8, 8))
        self.assertEqual(tuple(self.model(self.image, ["a", "b"], 2).shape), (2, 2, 8, 8))

    def test_seg_logits_is_first_sample(self):
        samples = self.model(self.image, ["a", "b"], 2)
        auxiliary = GIPVLAux(
            spatial_attention=torch.ones(2, 1, 4),
            spatial_mean_score=torch.ones(2, 1, 4),
            spatial_score_std=torch.ones(2, 1, 4),
            gate_values=torch.ones(1),
            layer_indices=(0,),
        )
        output = GIPVLModelOutput(
            seg_logits=samples[:, 0],
            softcon_loss=torch.tensor(0.0),
            gi_aux=auxiliary,
            seg_logit_samples=samples,
        )
        torch.testing.assert_close(output.seg_logits, output.seg_logit_samples[:, 0])

    def test_samples_are_stochastic_not_copied_and_seed_reproducible(self):
        torch.manual_seed(419)
        first = self.model(self.image, ["a", "b"], 2)
        self.assertGreater((first[:, 0] - first[:, 1]).abs().max().item(), 0.0)
        torch.manual_seed(419)
        second = self.model(self.image, ["a", "b"], 2)
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_all_samples_keep_gradient(self):
        torch.manual_seed(9)
        samples = self.model(self.image, ["a", "b"], 3)
        samples.retain_grad()
        weights = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 3, 1, 1)
        (samples * weights).sum().backward()
        for sample_index in range(3):
            gradient = samples.grad[:, sample_index]
            self.assertTrue(torch.isfinite(gradient).all())
            self.assertGreater(gradient.abs().sum().item(), 0.0)
        self.assertTrue(torch.isfinite(self.model.scale.grad))

    def test_probability_diagnostics_are_fp32_and_k1_variance_is_zero(self):
        logits = torch.ones(2, 1, 4, 4, dtype=torch.float64)
        output = posterior_probability_stats(logits)
        self.assertEqual(output.probabilities.dtype, torch.float32)
        self.assertEqual(tuple(output.posterior_mean.shape), (2, 4, 4))
        self.assertEqual(tuple(output.predictive_variance.shape), (2, 4, 4))
        self.assertFalse(output.posterior_variance_available)
        self.assertEqual(output.predictive_variance.abs().max().item(), 0.0)

    def test_gi_aux_is_single_copy_not_sample_axis(self):
        source = (ROOT / "trainers" / "gi_pvlseg_unimedclip.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        calls_with_aux = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for keyword in node.keywords:
                    if keyword.arg == "return_gi_aux" and isinstance(keyword.value, ast.Constant):
                        calls_with_aux.append(keyword.value.value)
        self.assertEqual(calls_with_aux.count(True), 1)
        self.assertNotIn("stack([gi_aux", source)

    def test_invalid_num_samples_fail_clearly(self):
        for value in (0, -1):
            with self.assertRaises(ValueError):
                validate_num_samples(value)
        for value in (1.5, True, "2"):
            with self.assertRaises(TypeError):
                validate_num_samples(value)

    def test_production_forward_signature_has_no_geometry_parameter(self):
        module = importlib.import_module("trainers.gi_pvlseg_unimedclip")
        signature = inspect.signature(module.GICustomCLIP.forward)
        self.assertEqual(list(signature.parameters), ["self", "image", "text", "num_samples"])

    def test_test_module_never_calls_real_builder(self):
        tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
        prohibited_name = "build_gi_" + "pvlseg_unimedclip"
        called_names = {
            node.func.id
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        }
        self.assertNotIn(prohibited_name, called_names)


if __name__ == "__main__":
    unittest.main()
