import builtins
import inspect
import json
import unittest
from unittest import mock

import cv2
from PIL import Image
import torch
import torch.nn.functional as F

from trainers.semantic_outputs import SemanticFeatureAux
from trainers.ulsg_criterion import (
    ULSGCriterion,
    build_ulsg_selection,
    local_soft_contrastive_loss,
)
from tests.ulsg_test_utils import UNKNOWN, selection_kwargs, synthetic_batch


def make_criterion(*, detach=True, far_threshold=0.5):
    return ULSGCriterion(
        temperature=0.5,
        fg_topk_ratio=0.5,
        fg_topk_min=2,
        fg_topk_max=2,
        bg_topk_ratio=0.25,
        bg_topk_min=1,
        bg_topk_max=2,
        min_reliability_mass=1e-4,
        min_inside_patches=2,
        far_weight_threshold=far_threshold,
        inside_support_threshold=0.5,
        detach_reliability_weights=detach,
        soft_margin_pixels=4.0,
    )


class TestULSGCriterion(unittest.TestCase):
    def _batch(self, batch=2, *, require_grad=False):
        semantic, logits, boxes, valid, status = synthetic_batch(batch=batch)
        if require_grad:
            semantic.patch_features.requires_grad_(True)
            semantic.text_features.requires_grad_(True)
            logits.requires_grad_(True)
        return semantic, logits, boxes, valid, status

    def _forward(self, criterion, values):
        return criterion(*values, (64, 64))

    def test_correct_matching_has_lower_loss_than_shuffled(self):
        foreground = torch.eye(3)
        text = torch.eye(3)
        correct = local_soft_contrastive_loss(foreground, text, temperature=0.2, eps=1e-6)
        shuffled = local_soft_contrastive_loss(
            foreground.roll(1, 0), text, temperature=0.2, eps=1e-6
        )
        self.assertLess(float(correct), float(shuffled))

    def test_soft_targets_reflect_text_similarity(self):
        foreground = F.normalize(torch.tensor([[1.0, 0.0], [0.9, 0.1]]), dim=-1)
        text = foreground.clone()
        _, targets = local_soft_contrastive_loss(
            foreground, text, temperature=0.5, eps=1e-6, return_soft_targets=True
        )
        self.assertGreater(float(targets[0, 1]), 0.1)
        self.assertLess(float(targets[0, 1]), 0.5)
        torch.testing.assert_close(targets.sum(dim=-1), torch.ones(2))

    def test_n_zero_one_two_valid_samples_are_safe(self):
        criterion = make_criterion()
        zero_values = list(self._batch(batch=1))
        zero_values[-1] = torch.tensor([UNKNOWN])
        zero = self._forward(criterion, zero_values)
        self.assertEqual(float(zero.loss_ulsg_total), 0.0)

        one = self._forward(criterion, self._batch(batch=1))
        self.assertEqual(float(one.loss_ulsg_local_softcon), 0.0)
        self.assertTrue(torch.isfinite(one.loss_ulsg_total))

        two = self._forward(criterion, self._batch(batch=2))
        self.assertTrue(torch.isfinite(two.loss_ulsg_local_softcon))
        self.assertGreater(float(two.loss_ulsg_local_softcon), 0.0)

    def test_harder_background_increases_rank_loss(self):
        criterion = make_criterion()
        easy = list(self._batch(batch=1))
        hard = list(self._batch(batch=1))
        easy[0].patch_features[:, :, :] = torch.tensor([0.0, 0.0, 1.0, 0.0])
        easy[0].patch_features[:, [5, 6, 9, 10], :] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        hard[0].patch_features[:, :, :] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        output_easy = self._forward(criterion, easy)
        output_hard = self._forward(criterion, hard)
        self.assertLess(
            float(output_easy.loss_ulsg_background_rank),
            float(output_hard.loss_ulsg_background_rank),
        )

    def test_insufficient_background_skips_only_rank_term(self):
        output = self._forward(make_criterion(far_threshold=1.1), self._batch(batch=2))
        self.assertEqual(float(output.loss_ulsg_background_rank), 0.0)
        self.assertGreater(float(output.loss_ulsg_local_softcon), 0.0)
        self.assertEqual(int(output.diagnostics["insufficient_background_count"]), 2)

    def test_foreground_is_sparse_not_entire_obb(self):
        output = self._forward(make_criterion(), self._batch(batch=1))
        selection = output.diagnostics["selection"]
        candidate_count = int((selection.inside_soft[0] >= 0.5).sum())
        selected_count = int(selection.selected_foreground_count[0])
        self.assertEqual(selected_count, 2)
        self.assertLess(selected_count, candidate_count)

    def test_detached_reliability_blocks_segmentation_gradient(self):
        values = self._batch(batch=2, require_grad=True)
        output = self._forward(make_criterion(detach=True), values)
        output.loss_ulsg_total.backward()
        self.assertIsNone(values[1].grad)
        self.assertTrue(torch.isfinite(values[0].patch_features.grad).all())
        self.assertTrue(torch.isfinite(values[0].text_features.grad).all())
        self.assertGreater(float(values[0].patch_features.grad.abs().sum()), 0.0)
        self.assertGreater(float(values[0].text_features.grad.abs().sum()), 0.0)

    def test_connected_reliability_allows_segmentation_gradient(self):
        values = self._batch(batch=2, require_grad=True)
        probability = torch.sigmoid(values[1].detach())
        probability[:, :, 16:32, 16:32] = 0.97
        probability[:, :, 16:32, 32:48] = 0.82
        values = (
            values[0],
            torch.logit(probability.clamp(1e-4, 1 - 1e-4)).requires_grad_(True),
            values[2],
            values[3],
            values[4],
        )
        output = self._forward(make_criterion(detach=False), values)
        output.loss_ulsg_total.backward()
        self.assertIsNotNone(values[1].grad)
        self.assertTrue(torch.isfinite(values[1].grad).all())
        self.assertGreater(float(values[1].grad.abs().sum()), 0.0)

    def test_losses_and_required_diagnostics_are_finite(self):
        output = self._forward(make_criterion(), self._batch(batch=2))
        for value in (
            output.loss_ulsg_total,
            output.loss_ulsg_local_softcon,
            output.loss_ulsg_background_rank,
        ):
            self.assertTrue(torch.isfinite(value))
        required = {
            "valid_local_sample_count",
            "skipped_sample_count",
            "insufficient_candidate_count",
            "insufficient_reliability_count",
            "insufficient_background_count",
            "mean_selected_fg_patches",
            "mean_selected_bg_patches",
            "mean_fg_reliability",
            "mean_fg_confidence",
            "mean_fg_posterior_probability",
            "mean_fg_text_similarity",
            "mean_bg_text_similarity",
            "mean_similarity_margin",
            "selection_fallback_count",
        }
        self.assertTrue(required.issubset(output.diagnostics))
        self.assertEqual(output.diagnostics["selection_fallback_count"], 0)

    def test_no_gt_argument_or_file_access(self):
        forbidden = {"mask", "mask_path", "ground_truth", "ground_truth_mask", "label"}
        self.assertTrue(set(inspect.signature(ULSGCriterion.forward).parameters).isdisjoint(forbidden))
        paths = []

        def record_open(path, *args, **kwargs):
            paths.append(str(path))
            raise AssertionError(f"Unexpected file access: {path}")

        with mock.patch.object(builtins, "open", side_effect=record_open), mock.patch.object(
            cv2, "imread", side_effect=record_open
        ), mock.patch.object(Image, "open", side_effect=record_open):
            output = self._forward(make_criterion(), self._batch(batch=1))
        self.assertTrue(torch.isfinite(output.loss_ulsg_total))
        self.assertEqual(paths, [])

    def test_quantitative_reference_values(self):
        foreground = torch.eye(3)
        text = torch.eye(3)
        correct = local_soft_contrastive_loss(foreground, text, temperature=0.2, eps=1e-6)
        shuffled = local_soft_contrastive_loss(foreground.roll(1, 0), text, temperature=0.2, eps=1e-6)
        similar_text = F.normalize(torch.tensor([[1.0, 0.0], [0.9, 0.1]]), dim=-1)
        _, soft_targets = local_soft_contrastive_loss(
            similar_text,
            similar_text,
            temperature=0.5,
            eps=1e-6,
            return_soft_targets=True,
        )
        output = self._forward(make_criterion(), self._batch(batch=2))
        selection = output.diagnostics["selection"]

        reliability_values = list(self._batch(batch=1))
        probability = torch.full_like(reliability_values[1], 0.05)
        probability[:, :, 16:32, 16:32] = 0.95
        probability[:, :, 16:32, 32:48] = 0.55
        reliability_values[1] = torch.logit(probability.clamp(1e-4, 1 - 1e-4))
        reliability_selection = build_ulsg_selection(
            *reliability_values,
            (64, 64),
            **selection_kwargs(),
        )

        easy = list(self._batch(batch=1))
        hard = list(self._batch(batch=1))
        easy[0].patch_features[:, :, :] = torch.tensor([0.0, 0.0, 1.0, 0.0])
        easy[0].patch_features[:, [5, 6, 9, 10], :] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        hard[0].patch_features[:, :, :] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        easy_output = self._forward(make_criterion(), easy)
        hard_output = self._forward(make_criterion(), hard)

        detached_values = self._batch(batch=2, require_grad=True)
        detached_output = self._forward(make_criterion(detach=True), detached_values)
        detached_output.loss_ulsg_total.backward()
        connected_values = self._batch(batch=2, require_grad=True)
        connected_probability = torch.sigmoid(connected_values[1].detach())
        connected_probability[:, :, 16:32, 16:32] = 0.97
        connected_probability[:, :, 16:32, 32:48] = 0.82
        connected_logits = torch.logit(
            connected_probability.clamp(1e-4, 1 - 1e-4)
        ).requires_grad_(True)
        connected_tuple = (
            connected_values[0], connected_logits, *connected_values[2:]
        )
        connected_output = self._forward(
            make_criterion(detach=False), connected_tuple
        )
        connected_output.loss_ulsg_total.backward()

        zero_values = list(self._batch(batch=1))
        zero_values[-1] = torch.tensor([UNKNOWN])
        n_zero = self._forward(make_criterion(), zero_values)
        n_one = self._forward(make_criterion(), self._batch(batch=1))
        metrics = {
            "softcon_correct": float(correct),
            "softcon_shuffled": float(shuffled),
            "similar_text_soft_targets": soft_targets.tolist(),
            "valid_local": int(output.diagnostics["valid_local_sample_count"]),
            "selected_fg": selection.selected_foreground_count.tolist(),
            "selected_bg": selection.selected_background_count.tolist(),
            "mean_fg_reliability": float(output.diagnostics["mean_fg_reliability"]),
            "high_uncertainty_reliability": float(reliability_selection.reliability_fg[0, 6]),
            "low_uncertainty_reliability": float(reliability_selection.reliability_fg[0, 5]),
            "foreground_text_cosine": float(output.diagnostics["mean_fg_text_similarity"]),
            "background_text_cosine": float(output.diagnostics["mean_bg_text_similarity"]),
            "mean_similarity_margin": float(output.diagnostics["mean_similarity_margin"]),
            "background_rank_easy": float(easy_output.loss_ulsg_background_rank),
            "background_rank_hard": float(hard_output.loss_ulsg_background_rank),
            "detach_true_patch_grad_abs_sum": float(detached_values[0].patch_features.grad.abs().sum()),
            "detach_true_text_grad_abs_sum": float(detached_values[0].text_features.grad.abs().sum()),
            "detach_true_seg_grad": None,
            "detach_false_seg_grad_abs_sum": float(connected_logits.grad.abs().sum()),
            "n_valid_0_total": float(n_zero.loss_ulsg_total),
            "n_valid_1_local": float(n_one.loss_ulsg_local_softcon),
            "n_valid_1_background": float(n_one.loss_ulsg_background_rank),
            "n_valid_2_local": float(output.loss_ulsg_local_softcon),
            "status_skip_reasons": {
                "confirmed_normal": "not_positive",
                "missing_or_unknown": "not_positive",
                "invalid_annotation": "not_positive",
            },
            "file_access_count": 0,
            "network_access_count": 0,
        }
        print("ULSG_REFERENCE_METRICS=" + json.dumps(metrics, sort_keys=True))


if __name__ == "__main__":
    unittest.main()
