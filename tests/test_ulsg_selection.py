import inspect
import unittest

import torch

from trainers.ulsg_criterion import build_ulsg_selection
from tests.ulsg_test_utils import (
    INVALID,
    NORMAL,
    UNKNOWN,
    axis_box,
    selection_kwargs,
    synthetic_batch,
)


class TestULSGSelection(unittest.TestCase):
    def _select(self, semantic=None, logits=None, boxes=None, valid=None, status=None, **kwargs):
        defaults = synthetic_batch()
        return build_ulsg_selection(
            semantic if semantic is not None else defaults[0],
            logits if logits is not None else defaults[1],
            boxes if boxes is not None else defaults[2],
            valid if valid is not None else defaults[3],
            status if status is not None else defaults[4],
            (64, 64),
            **selection_kwargs(**kwargs),
        )

    def test_outside_reliability_is_near_zero_and_never_foreground(self):
        output = self._select()
        outside = output.inside_soft[0] < 0.1
        self.assertLess(float(output.reliability_fg[0, outside].max()), 1e-3)
        self.assertFalse(bool((output.selected_foreground_mask[0] & outside).any()))

    def test_high_probability_low_entropy_has_higher_reliability(self):
        semantic, logits, boxes, valid, status = synthetic_batch()
        probability = torch.full_like(logits, 0.05)
        probability[:, :, 16:32, 16:32] = 0.95
        probability[:, :, 16:32, 32:48] = 0.55
        logits = torch.logit(probability.clamp(1e-4, 1 - 1e-4))
        output = self._select(semantic, logits, boxes, valid, status)
        self.assertGreater(float(output.reliability_fg[0, 5]), float(output.reliability_fg[0, 6]))
        self.assertGreater(float(output.confidence_patch[0, 5]), float(output.confidence_patch[0, 6]))

    def test_topk_count_obeys_ratio_minimum_and_maximum(self):
        output = self._select(fg_topk_ratio=0.5, fg_topk_min=1, fg_topk_max=2)
        self.assertEqual(int(output.selected_foreground_count[0]), 2)
        capped = self._select(fg_topk_ratio=1.0, fg_topk_min=1, fg_topk_max=3)
        self.assertEqual(int(capped.selected_foreground_count[0]), 3)

    def test_selection_mask_and_indices_are_detached(self):
        output = self._select()
        self.assertFalse(output.selected_foreground_mask.requires_grad)
        self.assertFalse(output.selected_background_mask.requires_grad)

    def test_selected_patch_features_keep_gradient(self):
        semantic, logits, boxes, valid, status = synthetic_batch()
        semantic.patch_features.requires_grad_(True)
        output = self._select(semantic, logits, boxes, valid, status)
        output.foreground_prototypes.sum().backward()
        self.assertIsNotNone(semantic.patch_features.grad)
        selected_grad = semantic.patch_features.grad[output.selected_foreground_mask]
        self.assertGreater(float(selected_grad.abs().sum()), 0.0)

    def test_zero_reliability_skips_without_fallback(self):
        semantic, logits, boxes, valid, status = synthetic_batch()
        logits = torch.zeros_like(logits)
        output = self._select(semantic, logits, boxes, valid, status)
        self.assertFalse(bool(output.valid_local_sample[0]))
        self.assertEqual(output.skip_reasons[0], "low_reliability")
        self.assertEqual(int(output.selected_foreground_count[0]), 2)

    def test_posterior_near_one_stays_sparse_due_to_topk_cap(self):
        semantic, logits, boxes, valid, status = synthetic_batch()
        logits = torch.full_like(logits, 12.0)
        output = self._select(
            semantic, logits, boxes, valid, status,
            fg_topk_ratio=1.0, fg_topk_max=2,
        )
        self.assertTrue(bool(output.valid_local_sample[0]))
        self.assertEqual(int(output.selected_foreground_count[0]), 2)
        self.assertLess(int(output.selected_foreground_count[0]), int((output.inside_soft[0] >= 0.5).sum()))

    def test_posterior_near_zero_skips_on_reliability_mass(self):
        semantic, logits, boxes, valid, status = synthetic_batch()
        logits = torch.full_like(logits, -12.0)
        output = self._select(
            semantic, logits, boxes, valid, status,
            min_reliability_mass=0.05,
        )
        self.assertFalse(bool(output.valid_local_sample[0]))
        self.assertEqual(output.skip_reasons[0], "low_reliability")

    def test_maximum_entropy_skips_without_pseudo_positive(self):
        semantic, logits, boxes, valid, status = synthetic_batch()
        output = self._select(semantic, torch.zeros_like(logits), boxes, valid, status)
        self.assertFalse(bool(output.valid_local_sample[0]))
        self.assertEqual(output.skip_reasons[0], "low_reliability")

    def test_nonfinite_reliability_skips(self):
        semantic, logits, boxes, valid, status = synthetic_batch()
        logits[:, :, 16:32, 16:32] = float("nan")
        output = self._select(semantic, logits, boxes, valid, status)
        self.assertFalse(bool(output.valid_local_sample[0]))
        self.assertEqual(output.skip_reasons[0], "nonfinite_reliability")

    def test_insufficient_candidates_skip(self):
        output = self._select(min_inside_patches=5)
        self.assertFalse(bool(output.valid_local_sample[0]))
        self.assertEqual(output.skip_reasons[0], "insufficient_inside")

    def test_multi_instance_support_is_union(self):
        semantic, logits, boxes, valid, status = synthetic_batch()
        boxes = torch.stack((axis_box(0, 0, 16, 16), axis_box(48, 48, 64, 64)))[None]
        valid = torch.ones(1, 2, dtype=torch.bool)
        output = self._select(semantic, logits, boxes, valid, status, inside_support_threshold=0.45)
        self.assertGreater(float(output.inside_soft[0, 0]), 0.45)
        self.assertGreater(float(output.inside_soft[0, 15]), 0.45)

    def test_confirmed_normal_unknown_and_invalid_skip(self):
        for code in (NORMAL, UNKNOWN, INVALID):
            with self.subTest(code=code):
                output = self._select(status=torch.tensor([code]))
                self.assertFalse(bool(output.valid_local_sample[0]))
                self.assertEqual(output.skip_reasons[0], "not_positive")

    def test_missing_valid_obb_skips(self):
        output = self._select(valid=torch.zeros(1, 1, dtype=torch.bool))
        self.assertFalse(bool(output.valid_local_sample[0]))
        self.assertEqual(output.skip_reasons[0], "no_valid_obb")

    def test_degenerate_obb_skips(self):
        semantic, logits, boxes, valid, status = synthetic_batch()
        boxes.zero_()
        output = self._select(semantic, logits, boxes, valid, status)
        self.assertFalse(bool(output.valid_local_sample[0]))
        self.assertEqual(output.skip_reasons[0], "no_valid_obb")

    def test_no_pixel_gt_argument(self):
        parameters = set(inspect.signature(build_ulsg_selection).parameters)
        forbidden = {"mask", "mask_path", "ground_truth", "ground_truth_mask", "label"}
        self.assertTrue(parameters.isdisjoint(forbidden))


if __name__ == "__main__":
    unittest.main()
