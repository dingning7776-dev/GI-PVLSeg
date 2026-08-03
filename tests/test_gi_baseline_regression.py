import hashlib
import math
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn.functional as F

from trainers.gi_prob_attention import GIProbCrossAttention
from trainers.gi_pvl_adapter import GIPVLAdapter
from trainers.layers import PVL_Adapter, ProbCrossAttention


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


class TestGIBaselineRegression(unittest.TestCase):
    attention_max_abs_error = None
    adapter_visual_max_abs_error = None
    adapter_text_max_abs_error = None

    @classmethod
    def tearDownClass(cls):
        print(
            "GI_BASELINE_EQUIVALENCE="
            + str(
                {
                    "attention_max_abs_error": cls.attention_max_abs_error,
                    "adapter_visual_max_abs_error": cls.adapter_visual_max_abs_error,
                    "adapter_text_max_abs_error": cls.adapter_text_max_abs_error,
                }
            )
        )

    def test_prob_attention_default_path_is_bitwise_equivalent(self):
        torch.manual_seed(101)
        baseline = ProbCrossAttention(dim=12, beta=2.35, gate_init=-0.4)
        candidate = GIProbCrossAttention(dim=12, beta=2.35, gate_init=-0.4)
        candidate.load_state_dict(baseline.state_dict(), strict=True)
        query = torch.randn(2, 4, 12)
        context = torch.randn(2, 7, 12)

        torch.manual_seed(2027)
        baseline_output = baseline(query, context)
        baseline_rng = torch.random.get_rng_state().clone()
        torch.manual_seed(2027)
        candidate_output = candidate(query, context)
        candidate_rng = torch.random.get_rng_state().clone()

        error = (baseline_output - candidate_output).abs().max().item()
        type(self).attention_max_abs_error = error
        self.assertEqual(error, 0.0)
        self.assertTrue(torch.equal(baseline_rng, candidate_rng))

    def test_attention_formula_matches_baseline_definition(self):
        torch.manual_seed(19)
        module = GIProbCrossAttention(dim=6, beta=1.7, gate_init=0.25)
        query = torch.randn(1, 2, 6)
        context = torch.randn(1, 5, 6)
        torch.manual_seed(29)
        _, aux = module(
            query,
            context,
            return_aux=True,
            spatial_context=True,
            context_has_cls=True,
            direction="text_to_visual",
            debug_full_aux=True,
        )
        channels = query.shape[-1]
        projected_query = module.q_proj(query)
        key_output = module.k_proj(context)
        key_mean = module.norm_k(key_output[..., :channels])
        key_variance = F.softplus(key_output[..., channels:]) + module.eps
        mean_scores = projected_query @ key_mean.transpose(1, 2) / math.sqrt(channels)
        variance = projected_query.square() @ key_variance.transpose(1, 2) / channels
        expected = F.softmax(mean_scores - module.beta * torch.sqrt(variance), dim=-1)
        torch.testing.assert_close(aux.full_attention, expected, rtol=0, atol=0)

    def test_exactly_one_value_sampling_call_and_same_rng_order(self):
        baseline = ProbCrossAttention(8)
        candidate = GIProbCrossAttention(8)
        candidate.load_state_dict(baseline.state_dict())
        query = torch.randn(1, 2, 8)
        context = torch.randn(1, 4, 8)
        real_randn_like = torch.randn_like

        baseline_calls = []
        with mock.patch("torch.randn_like", side_effect=lambda value: (baseline_calls.append(value.shape), real_randn_like(value))[1]):
            torch.manual_seed(77)
            baseline(query, context)
        candidate_calls = []
        with mock.patch("torch.randn_like", side_effect=lambda value: (candidate_calls.append(value.shape), real_randn_like(value))[1]):
            torch.manual_seed(77)
            candidate(query, context)
        self.assertEqual(baseline_calls, [context.shape])
        self.assertEqual(candidate_calls, baseline_calls)

    def test_gate_behavior_is_equivalent(self):
        baseline = ProbCrossAttention(8)
        candidate = GIProbCrossAttention(8)
        candidate.load_state_dict(baseline.state_dict())
        query = torch.randn(1, 2, 8)
        context = torch.randn(1, 4, 8)
        for gate_value in (-12.0, 0.0, 12.0):
            baseline.gate.data.fill_(gate_value)
            candidate.gate.data.fill_(gate_value)
            torch.manual_seed(88)
            expected = baseline(query, context)
            torch.manual_seed(88)
            actual = candidate(query, context)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_pvl_adapter_default_path_is_bitwise_equivalent(self):
        torch.manual_seed(313)
        baseline = PVL_Adapter(16, 16, 8, 2.35, 0.0)
        candidate = GIPVLAdapter(16, 16, 8, 2.35, 0.0, layer_index=5)
        candidate.load_state_dict(baseline.state_dict(), strict=True)
        visual = torch.randn(2, 6, 16)
        text = torch.randn(2, 4, 16)

        torch.manual_seed(314)
        expected_visual, expected_text = baseline(visual, text)
        baseline_rng = torch.random.get_rng_state().clone()
        torch.manual_seed(314)
        actual_visual, actual_text = candidate(visual, text)
        candidate_rng = torch.random.get_rng_state().clone()

        visual_error = (expected_visual - actual_visual).abs().max().item()
        text_error = (expected_text - actual_text).abs().max().item()
        type(self).adapter_visual_max_abs_error = visual_error
        type(self).adapter_text_max_abs_error = text_error
        self.assertEqual(visual_error, 0.0)
        self.assertEqual(text_error, 0.0)
        self.assertTrue(torch.equal(baseline_rng, candidate_rng))

    def test_original_medclipseg_files_keep_protocol_hashes(self):
        for relative_path, expected in BASELINE_SHA256.items():
            actual = hashlib.sha256((ROOT / relative_path).read_bytes()).hexdigest()
            self.assertEqual(actual, expected, relative_path)


if __name__ == "__main__":
    unittest.main()
