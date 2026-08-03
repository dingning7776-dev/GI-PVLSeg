import inspect
import unittest

import torch

from trainers.gi_attention_criterion import (
    GIAttentionCriterion,
    build_gi_patch_geometry,
)
from trainers.gi_outputs import GIPVLAux


def make_aux(attention: torch.Tensor, score_std: torch.Tensor) -> GIPVLAux:
    return GIPVLAux(
        spatial_attention=attention,
        spatial_mean_score=torch.zeros_like(attention),
        spatial_score_std=score_std,
        gate_values=torch.zeros(attention.shape[1]),
        layer_indices=tuple(range(attention.shape[1])),
    )


class TestGIAttentionCriterion(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.box = torch.tensor(
            [[[[16.0, 16.0], [48.0, 16.0], [48.0, 48.0], [16.0, 48.0]]]]
        )
        self.valid = torch.tensor([[True]])
        self.criterion = GIAttentionCriterion(
            min_inside_mass=0.35,
            std_floor=0.5,
            max_mean_std=0.8,
            soft_margin_pixels=8.0,
        )

    def evaluate(self, attention, score_std=None, **kwargs):
        attention = torch.as_tensor(attention, dtype=torch.float32).reshape(1, 1, 16)
        if score_std is None:
            score_std = torch.full_like(attention, 0.6)
        else:
            score_std = torch.as_tensor(score_std, dtype=torch.float32).reshape(1, 1, 16)
        return self.criterion(
            make_aux(attention, score_std),
            self.box,
            self.valid,
            (64, 64),
            (4, 4),
            **kwargs,
        )

    def test_far_attention_increases_on_reliable_distant_background(self):
        central = torch.full((16,), 0.001)
        central[[5, 6, 9, 10]] = 1.0
        corners = torch.full((16,), 0.001)
        corners[[0, 3, 12, 15]] = 1.0
        inside_result = self.evaluate(central)
        far_result = self.evaluate(corners)
        self.assertGreater(
            far_result["loss_gi_far_attention"].item(),
            inside_result["loss_gi_far_attention"].item(),
        )

    def test_inside_band_decreases_when_mass_enters_reasonable_range(self):
        inside = torch.full((16,), 0.001)
        inside[[5, 6, 9, 10]] = 1.0
        outside = torch.full((16,), 0.001)
        outside[[0, 3, 12, 15]] = 1.0
        self.assertLess(
            self.evaluate(inside)["loss_gi_inside_band"].item(),
            self.evaluate(outside)["loss_gi_inside_band"].item(),
        )

    def test_inside_is_only_an_aggregate_minimum_mass_not_dense_foreground(self):
        concentrated = torch.zeros(16)
        concentrated[5] = 1.0
        spread = torch.zeros(16)
        spread[[5, 6, 9, 10]] = 0.25
        concentrated_loss = self.evaluate(concentrated)["loss_gi_inside_band"]
        spread_loss = self.evaluate(spread)["loss_gi_inside_band"]
        self.assertEqual(concentrated_loss.item(), 0.0)
        self.assertEqual(spread_loss.item(), 0.0)

    def test_low_uncertainty_conflict_is_larger_for_low_std(self):
        outside = torch.zeros(16)
        outside[0] = 1.0
        low_std = torch.full((16,), 0.05)
        high_std = torch.full((16,), 1.0)
        low = self.evaluate(outside, low_std)["loss_gi_low_uncertainty_conflict"]
        high = self.evaluate(outside, high_std)["loss_gi_low_uncertainty_conflict"]
        self.assertGreater(low.item(), high.item())
        self.assertEqual(high.item(), 0.0)

    def test_global_std_inflation_increases_guard(self):
        attention = torch.ones(16)
        moderate = self.evaluate(attention, torch.full((16,), 0.9))[
            "loss_gi_std_guard"
        ]
        inflated = self.evaluate(attention, torch.full((16,), 10.0))[
            "loss_gi_std_guard"
        ]
        self.assertGreater(inflated.item(), moderate.item())

    def test_conflict_has_std_gradient_and_far_loss_has_attention_gradient(self):
        attention = torch.ones(1, 1, 16, requires_grad=True)
        score_std = torch.full((1, 1, 16), 0.1, requires_grad=True)
        losses = self.criterion(
            make_aux(attention, score_std), self.box, self.valid, (64, 64), (4, 4)
        )
        losses["loss_gi_far_attention"].backward(retain_graph=True)
        self.assertIsNotNone(attention.grad)
        self.assertTrue(torch.isfinite(attention.grad).all())
        self.assertGreater(attention.grad.abs().sum().item(), 0.0)
        losses["loss_gi_low_uncertainty_conflict"].backward()
        self.assertIsNotNone(score_std.grad)
        self.assertTrue(torch.isfinite(score_std.grad).all())
        self.assertGreater(score_std.grad.abs().sum().item(), 0.0)
        print(
            "GI_GRADIENT_CHECK="
            + str(
                {
                    "attention_grad_abs_sum": attention.grad.abs().sum().item(),
                    "score_std_grad_abs_sum": score_std.grad.abs().sum().item(),
                }
            )
        )

    def test_patch_attention_is_renormalized_after_cls_removal(self):
        attention = torch.arange(1, 17, dtype=torch.float32)
        base = self.evaluate(attention)
        scaled = self.evaluate(attention * 13.0)
        torch.testing.assert_close(
            base["loss_gi_far_attention"],
            scaled["loss_gi_far_attention"],
            rtol=1e-5,
            atol=1e-7,
        )
        torch.testing.assert_close(
            base["mean_inside_attention_mass"],
            scaled["mean_inside_attention_mass"],
            rtol=1e-5,
            atol=1e-7,
        )

    def test_multi_instance_union_does_not_fill_space_between_instances(self):
        boxes = torch.tensor(
            [[
                [[5.0, 5.0], [25.0, 5.0], [25.0, 25.0], [5.0, 25.0]],
                [[55.0, 55.0], [75.0, 55.0], [75.0, 75.0], [55.0, 75.0]],
            ]]
        )
        geometry = build_gi_patch_geometry(
            boxes,
            torch.tensor([[True, True]]),
            (80, 80),
            (8, 8),
            soft_margin_pixels=10.0,
        )
        inside = geometry.inside_soft.reshape(8, 8)
        far = geometry.far_weight.reshape(8, 8)
        self.assertGreater(inside[1, 1].item(), 0.9)
        self.assertGreater(inside[6, 6].item(), 0.9)
        self.assertLess(inside[3, 4].item(), 0.1)
        self.assertGreater(far[3, 4].item(), 0.9)

    def test_confirmed_normal_uses_full_background_and_skips_inside(self):
        no_boxes = torch.zeros((1, 1, 4, 2))
        result = self.criterion(
            make_aux(torch.ones(1, 1, 16), torch.ones(1, 1, 16)),
            no_boxes,
            torch.tensor([[False]]),
            (64, 64),
            (4, 4),
            confirmed_normal=torch.tensor([True]),
            annotation_known=torch.tensor([True]),
        )
        self.assertTrue(result["valid_sample"].item())
        self.assertGreater(result["loss_gi_far_attention"].item(), 0.99)
        self.assertEqual(result["loss_gi_inside_band"].item(), 0.0)

    def test_unknown_missing_annotation_is_skipped(self):
        result = self.criterion(
            make_aux(torch.ones(1, 1, 16), torch.ones(1, 1, 16)),
            torch.zeros((1, 1, 4, 2)),
            torch.tensor([[False]]),
            (64, 64),
            (4, 4),
            confirmed_normal=torch.tensor([False]),
            annotation_known=torch.tensor([False]),
        )
        self.assertFalse(result["valid_sample"].item())
        for key in (
            "loss_gi_total",
            "loss_gi_far_attention",
            "loss_gi_inside_band",
            "loss_gi_low_uncertainty_conflict",
            "loss_gi_std_guard",
        ):
            self.assertEqual(result[key].item(), 0.0, key)

    def test_degenerate_or_nonfinite_boxes_are_excluded(self):
        boxes = torch.tensor(
            [[
                [[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
                [[float("nan"), 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
            ]]
        )
        geometry = build_gi_patch_geometry(
            boxes,
            torch.tensor([[True, True]]),
            (64, 64),
            (4, 4),
            soft_margin_pixels=8.0,
        )
        self.assertFalse(geometry.valid_sample.item())

    def test_criterion_signature_has_no_pixel_target_input(self):
        parameters = set(inspect.signature(GIAttentionCriterion.forward).parameters)
        forbidden = {"mask", "mask_path", "ground_truth", "segmentation_gt", "label"}
        self.assertTrue(parameters.isdisjoint(forbidden))

    def test_nonfinite_auxiliary_statistics_fail_closed(self):
        attention = torch.ones(1, 1, 16)
        attention[..., 0] = float("nan")
        with self.assertRaises(FloatingPointError):
            self.criterion(
                make_aux(attention, torch.ones_like(attention)),
                self.box,
                self.valid,
                (64, 64),
                (4, 4),
            )

    def test_all_returned_scalar_metrics_are_finite(self):
        result = self.evaluate(torch.ones(16), torch.full((16,), 0.4))
        for key, value in result.items():
            if key != "valid_sample":
                self.assertTrue(torch.isfinite(value).all(), key)


if __name__ == "__main__":
    unittest.main()
