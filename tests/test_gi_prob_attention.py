import unittest

import torch

from trainers.gi_outputs import GIPVLAux
from trainers.gi_prob_attention import GIProbCrossAttention
from trainers.gi_pvl_adapter import GIPVLAdapter


class TestGIProbAttention(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        self.module = GIProbCrossAttention(dim=8, beta=2.35, gate_init=0.0)
        self.query = torch.randn(2, 3, 8, requires_grad=True)
        self.context = torch.randn(2, 6, 8, requires_grad=True)

    def test_default_returns_only_fused_tensor_with_expected_shape(self):
        output = self.module(self.query, self.context)
        self.assertIsInstance(output, torch.Tensor)
        self.assertEqual(tuple(output.shape), (2, 3, 8))
        self.assertTrue(torch.isfinite(output).all())

    def test_compressed_aux_shape_cls_exclusion_and_global_query_slice(self):
        torch.manual_seed(73)
        fused, aux = self.module(
            self.query,
            self.context,
            return_aux=True,
            spatial_context=True,
            context_has_cls=True,
            global_query_index=0,
            layer_index=4,
            direction="text_to_visual",
            debug_full_aux=True,
        )
        self.assertEqual(tuple(fused.shape), (2, 3, 8))
        self.assertEqual(tuple(aux.spatial_attention.shape), (2, 5))
        self.assertEqual(tuple(aux.spatial_mean_score.shape), (2, 5))
        self.assertEqual(tuple(aux.spatial_score_std.shape), (2, 5))
        self.assertIsNone(aux.spatial_attention._base)
        self.assertIsNone(aux.spatial_mean_score._base)
        self.assertIsNone(aux.spatial_score_std._base)
        torch.testing.assert_close(
            aux.spatial_attention, aux.full_attention[:, 0, 1:], rtol=0, atol=0
        )
        torch.testing.assert_close(
            aux.spatial_mean_score, aux.full_mean_score[:, 0, 1:], rtol=0, atol=0
        )
        torch.testing.assert_close(
            aux.spatial_score_std, aux.full_score_std[:, 0, 1:], rtol=0, atol=0
        )
        self.assertEqual(aux.layer_index, 4)

    def test_debug_full_aux_is_closed_by_default(self):
        _, aux = self.module(
            self.query,
            self.context,
            return_aux=True,
            spatial_context=True,
            context_has_cls=True,
            direction="text_to_visual",
        )
        self.assertIsNone(aux.full_attention)
        self.assertIsNone(aux.full_mean_score)
        self.assertIsNone(aux.full_score_std)

    def test_auxiliary_tensors_preserve_autograd_and_all_parameters_receive_gradients(self):
        fused, aux = self.module(
            self.query,
            self.context,
            return_aux=True,
            spatial_context=True,
            context_has_cls=True,
            direction="text_to_visual",
        )
        for tensor in (
            aux.spatial_attention,
            aux.spatial_mean_score,
            aux.spatial_score_std,
            aux.gate_value,
        ):
            self.assertTrue(tensor.requires_grad)
        loss = (
            fused.square().mean()
            + aux.spatial_attention.mean()
            + aux.spatial_mean_score.square().mean()
            + aux.spatial_score_std.mean()
        )
        loss.backward()
        for name, parameter in self.module.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
        self.assertTrue(torch.isfinite(self.query.grad).all())
        self.assertTrue(torch.isfinite(self.context.grad).all())

    def test_fixed_seed_is_reproducible_and_finite(self):
        torch.manual_seed(991)
        first = self.module(self.query, self.context)
        torch.manual_seed(991)
        second = self.module(self.query, self.context)
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        self.assertTrue(torch.isfinite(first).all())

    def test_layer_aggregation_shape(self):
        layers = []
        for layer_index in (1, 3):
            _, aux = self.module(
                self.query,
                self.context,
                return_aux=True,
                spatial_context=True,
                context_has_cls=True,
                direction="text_to_visual",
                layer_index=layer_index,
            )
            layers.append(aux)
        aggregate = GIPVLAux.from_layers(layers)
        aggregate.validate()
        self.assertEqual(tuple(aggregate.spatial_attention.shape), (2, 2, 5))
        self.assertEqual(tuple(aggregate.spatial_mean_score.shape), (2, 2, 5))
        self.assertEqual(tuple(aggregate.spatial_score_std.shape), (2, 2, 5))
        self.assertEqual(tuple(aggregate.gate_values.shape), (2,))
        self.assertEqual(aggregate.layer_indices, (1, 3))

    def test_adapter_returns_only_second_direction_compressed_aux(self):
        adapter = GIPVLAdapter(
            in_channels_vis=16,
            in_channels_txt=16,
            adapter_channels=8,
            beta=2.35,
            gate_init=0.0,
            layer_index=7,
            global_query_index=0,
        )
        visual = torch.randn(2, 6, 16)
        text = torch.randn(2, 4, 16)
        visual_output, text_output, aux = adapter(
            visual, text, return_aux=True
        )
        self.assertEqual(tuple(visual_output.shape), (2, 6, 16))
        self.assertEqual(tuple(text_output.shape), (2, 4, 16))
        self.assertEqual(tuple(aux.spatial_attention.shape), (2, 5))
        self.assertEqual(aux.direction, "text_to_visual")
        self.assertEqual(aux.layer_index, 7)
        self.assertIsNone(aux.full_attention)


if __name__ == "__main__":
    unittest.main()
