import ast
import math
import unittest
from pathlib import Path
from unittest import mock

import cv2
import torch
from PIL import Image

from trainers.dopc_criterion import DOPCCriterion
from utils.instance_responsibility import (
    SampleAnnotationStatus,
    build_instance_responsibility,
    parse_annotation_status,
)


ROOT = Path(__file__).resolve().parents[1]


def rotated_box(center=(31.5, 31.5), half_major=14.0, half_minor=8.0, angle=0.0):
    radians = math.radians(angle)
    major = torch.tensor([math.cos(radians), math.sin(radians)]) * half_major
    minor = torch.tensor([-math.sin(radians), math.cos(radians)]) * half_minor
    center_tensor = torch.tensor(center, dtype=torch.float32)
    return torch.stack(
        (
            center_tensor - major - minor,
            center_tensor + major - minor,
            center_tensor + major + minor,
            center_tensor - major + minor,
        )
    )


def probability_blob(
    *,
    center=(31.5, 31.5),
    scales=(7.0, 3.0),
    angle=0.0,
    foreground=0.95,
    background=0.005,
    size=64,
):
    y, x = torch.meshgrid(
        torch.arange(size, dtype=torch.float32),
        torch.arange(size, dtype=torch.float32),
        indexing="ij",
    )
    radians = math.radians(angle)
    cosine, sine = math.cos(radians), math.sin(radians)
    delta_x, delta_y = x - center[0], y - center[1]
    local_major = cosine * delta_x + sine * delta_y
    local_minor = -sine * delta_x + cosine * delta_y
    gaussian = torch.exp(
        -0.5
        * (
            (local_major / scales[0]).square()
            + (local_minor / scales[1]).square()
        )
    )
    return background + (foreground - background) * gaussian


def logits_from_probabilities(probabilities):
    probabilities = torch.as_tensor(probabilities).clamp(1e-5, 1 - 1e-5)
    return torch.logit(probabilities)


class TestDOPCCriterion(unittest.TestCase):
    metrics = {}

    @classmethod
    def tearDownClass(cls):
        print("DOPC_PROPERTY_VALUES=" + str(cls.metrics))

    def setUp(self):
        torch.set_num_threads(1)
        self.criterion = DOPCCriterion()
        self.boxes = rotated_box()[None, None]
        self.valid = torch.tensor([[True]])
        self.positive = torch.tensor(
            [int(SampleAnnotationStatus.POSITIVE_WITH_OBB)]
        )

    def evaluate(self, probabilities, *, criterion=None, boxes=None, valid=None, status=None):
        probabilities = torch.as_tensor(probabilities, dtype=torch.float32)
        if probabilities.ndim == 2:
            probabilities = probabilities[None, None]
        elif probabilities.ndim == 3:
            probabilities = probabilities[None]
        return (criterion or self.criterion)(
            logits_from_probabilities(probabilities),
            self.boxes if boxes is None else boxes,
            self.valid if valid is None else valid,
            self.positive if status is None else status,
            probabilities.shape[-2:],
        )

    def test_sample_axis_permutation_is_invariant(self):
        samples = torch.stack(
            (
                probability_blob(center=(30.5, 31.5)),
                probability_blob(center=(32.5, 31.5), scales=(7.5, 3.0)),
                probability_blob(center=(31.5, 32.5), angle=3.0),
            )
        )
        first = self.evaluate(samples).as_dict()
        second = self.evaluate(samples[[2, 0, 1]]).as_dict()
        loss_keys = [key for key in first if key.startswith("loss_")]
        maximum_error = max(
            (first[key] - second[key]).abs().max().item() for key in loss_keys
        )
        type(self).metrics["sample_axis_permutation_max_error"] = maximum_error
        self.assertLessEqual(maximum_error, 1e-7)

    def test_batch_axis_permutation_preserves_global_losses(self):
        sample_a = probability_blob(center=(31.5, 31.5))
        sample_b = probability_blob(center=(35.5, 31.5))
        probabilities = torch.stack((sample_a, sample_b))[:, None]
        boxes = torch.stack((rotated_box(), rotated_box()))[:, None]
        valid = torch.tensor([[True], [True]])
        status = self.positive.repeat(2)
        first = self.evaluate(probabilities, boxes=boxes, valid=valid, status=status)
        second = self.evaluate(
            probabilities[[1, 0]],
            boxes=boxes[[1, 0]],
            valid=valid[[1, 0]],
            status=status[[1, 0]],
        )
        self.assertLess((first.loss_dopc_total - second.loss_dopc_total).abs().item(), 1e-7)

    def test_identical_samples_have_near_zero_geometry_variance(self):
        sample = probability_blob()
        output = self.evaluate(torch.stack((sample, sample, sample)))
        value = output.loss_geometry_variance.item()
        type(self).metrics["identical_sample_geometry_variance"] = value
        self.assertLess(value, 1e-7)

    def test_center_band_inside_and_shifted(self):
        in_band = self.evaluate(probability_blob(center=(32.5, 31.5)))
        shifted = self.evaluate(probability_blob(center=(42.0, 31.5)))
        type(self).metrics["in_band_center_loss"] = in_band.loss_center_band.item()
        type(self).metrics["shifted_center_loss"] = shifted.loss_center_band.item()
        self.assertLess(in_band.loss_center_band.item(), 1e-6)
        self.assertGreater(shifted.loss_center_band.item(), in_band.loss_center_band.item())

    def test_extent_band_accepts_medium_and_rejects_small_and_large(self):
        criterion = DOPCCriterion(
            major_ratio_min=0.42,
            major_ratio_max=0.68,
            minor_ratio_min=0.32,
            minor_ratio_max=0.62,
        )
        medium = self.evaluate(probability_blob(scales=(7.0, 3.5)), criterion=criterion)
        small = self.evaluate(probability_blob(scales=(2.0, 1.0)), criterion=criterion)
        large = self.evaluate(probability_blob(scales=(30.0, 20.0)), criterion=criterion)
        self.assertLess(medium.loss_extent_band.item(), 1e-4)
        self.assertGreater(small.loss_extent_band.item(), medium.loss_extent_band.item())
        self.assertGreater(large.loss_extent_band.item(), medium.loss_extent_band.item())

    def test_orientation_correct_wrong_90_and_equivalent_180(self):
        correct = self.evaluate(probability_blob(angle=0.0))
        wrong = self.evaluate(probability_blob(angle=90.0))
        equivalent = self.evaluate(probability_blob(angle=180.0))
        type(self).metrics["correct_orientation_loss"] = correct.loss_orientation.item()
        type(self).metrics["wrong_orientation_loss"] = wrong.loss_orientation.item()
        self.assertLess(correct.loss_orientation.item(), wrong.loss_orientation.item())
        self.assertLess(
            abs(correct.loss_orientation.item() - equivalent.loss_orientation.item()),
            1e-6,
        )

    def test_circular_prediction_closes_orientation_gate(self):
        circular = self.evaluate(probability_blob(scales=(5.0, 5.0), angle=90.0))
        gate = circular.diagnostics["mean_orientation_gate"].item()
        type(self).metrics["circular_orientation_loss"] = circular.loss_orientation.item()
        type(self).metrics["circular_orientation_gate"] = gate
        self.assertLess(gate, 1e-4)
        self.assertLess(circular.loss_orientation.item(), 1e-4)

    def test_fine_boundary_change_has_less_variance_than_coarse_shift(self):
        base = probability_blob()
        y, x = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
        symmetric_ripple = 0.03 * torch.cos((x - 31.5) * math.pi / 4) * torch.cos(
            (y - 31.5) * math.pi / 4
        )
        local_variant = (base + symmetric_ripple * (base > 0.05)).clamp(0.005, 0.99)
        fine = self.evaluate(torch.stack((base, local_variant)))
        coarse = self.evaluate(
            torch.stack(
                (
                    probability_blob(center=(25.5, 31.5)),
                    probability_blob(center=(37.5, 31.5)),
                )
            )
        )
        self.assertLess(
            fine.loss_geometry_variance.item(), coarse.loss_geometry_variance.item()
        )

    def test_empty_prediction_presence_is_high_and_sparse_response_lowers_it(self):
        empty = torch.full((64, 64), 1e-5)
        sparse = torch.full((64, 64), 1e-5)
        sparse[28:36, 28:36] = 0.95
        empty_output = self.evaluate(empty)
        sparse_output = self.evaluate(sparse)
        type(self).metrics["empty_prediction_presence_loss"] = empty_output.loss_presence.item()
        type(self).metrics["nonempty_presence_loss"] = sparse_output.loss_presence.item()
        self.assertGreater(empty_output.loss_presence.item(), sparse_output.loss_presence.item())
        self.assertLess(sparse_output.loss_presence.item(), 0.05)
        self.assertLess((sparse > 0.5).sum().item(), (self.boxes.numel() * 64))

    def test_probability_scale_down_cannot_escape_presence(self):
        base = probability_blob()
        high = self.evaluate(base)
        low = self.evaluate(base * 0.05)
        self.assertGreater(low.loss_presence.item(), high.loss_presence.item())

    def test_far_background_probability_increases_loss(self):
        low = probability_blob(background=0.001)
        high = low.clone()
        high[:10, :10] = 0.9
        low_output = self.evaluate(low)
        high_output = self.evaluate(high)
        type(self).metrics["low_far_background_loss"] = low_output.loss_far_background.item()
        type(self).metrics["high_far_background_loss"] = high_output.loss_far_background.item()
        self.assertGreater(
            high_output.loss_far_background.item(), low_output.loss_far_background.item()
        )

    def test_multiple_instances_remain_separate_and_overlap_is_stable(self):
        boxes = torch.stack(
            (
                rotated_box(center=(16.0, 32.0), half_major=8.0, half_minor=6.0),
                rotated_box(center=(48.0, 32.0), half_major=8.0, half_minor=6.0),
            )
        )[None]
        responsibility = build_instance_responsibility(
            boxes,
            torch.tensor([[True, True]]),
            (64, 64),
            support_margin_pixels=4.0,
            far_margin_pixels=8.0,
        )
        self.assertEqual(responsibility.responsibility[0, :, 32, 32].sum().item(), 0.0)
        self.assertGreater(responsibility.far_weight[0, 32, 32].item(), 0.9)

        overlapping = boxes.clone()
        overlapping[0, 1] = rotated_box(center=(20.0, 32.0), half_major=8.0, half_minor=6.0)
        overlap_result = build_instance_responsibility(
            overlapping,
            torch.tensor([[True, True]]),
            (64, 64),
            support_margin_pixels=4.0,
            far_margin_pixels=8.0,
        )
        responsibility_sum = overlap_result.responsibility.sum(dim=1)
        self.assertTrue(torch.isfinite(responsibility_sum).all())
        self.assertLessEqual(responsibility_sum.max().item(), 1.0)

    def test_zero_instances_out_of_bounds_and_small_boxes_are_supported(self):
        zero = build_instance_responsibility(
            torch.empty(1, 0, 4, 2),
            torch.empty(1, 0, dtype=torch.bool),
            (32, 32),
            support_margin_pixels=4.0,
            far_margin_pixels=8.0,
        )
        self.assertEqual(tuple(zero.support.shape), (1, 0, 32, 32))
        self.assertEqual(zero.far_weight.sum().item(), 0.0)

        unusual_boxes = torch.stack(
            (
                rotated_box(center=(-2.0, 10.0), half_major=8.0, half_minor=3.0),
                rotated_box(center=(20.0, 20.0), half_major=0.6, half_minor=0.4),
            )
        )[None]
        result = build_instance_responsibility(
            unusual_boxes,
            torch.tensor([[True, True]]),
            (32, 32),
            support_margin_pixels=2.0,
            far_margin_pixels=4.0,
        )
        self.assertTrue(torch.isfinite(result.support).all())
        self.assertTrue(result.valid_instance.all())

    def test_provenance_status_parser_never_promotes_empty_to_normal(self):
        self.assertEqual(
            parse_annotation_status({"obb": {"status": "empty"}}),
            SampleAnnotationStatus.MISSING_OR_UNKNOWN,
        )
        self.assertEqual(
            parse_annotation_status({"sample_status": "confirmed_normal"}),
            SampleAnnotationStatus.CONFIRMED_NORMAL,
        )

    def test_confirmed_normal_only_uses_full_image_background(self):
        probabilities = torch.full((64, 64), 0.2)
        output = self.evaluate(
            probabilities,
            boxes=torch.zeros(1, 1, 4, 2),
            valid=torch.tensor([[False]]),
            status=torch.tensor([int(SampleAnnotationStatus.CONFIRMED_NORMAL)]),
        )
        for loss in (
            output.loss_center_band,
            output.loss_extent_band,
            output.loss_orientation,
            output.loss_geometry_variance,
            output.loss_presence,
        ):
            self.assertEqual(loss.item(), 0.0)
        self.assertAlmostEqual(output.loss_far_background.item(), 0.2, places=5)
        self.assertTrue(output.diagnostics["valid_sample"].item())
        type(self).metrics["confirmed_normal"] = {
            "far_background": output.loss_far_background.item(),
            "geometry_and_presence_sum": sum(
                loss.item()
                for loss in (
                    output.loss_center_band,
                    output.loss_extent_band,
                    output.loss_orientation,
                    output.loss_geometry_variance,
                    output.loss_presence,
                )
            ),
        }

    def test_unknown_and_invalid_annotations_are_skipped_and_recorded(self):
        for status_value in (
            SampleAnnotationStatus.MISSING_OR_UNKNOWN,
            SampleAnnotationStatus.INVALID_ANNOTATION,
        ):
            output = self.evaluate(
                probability_blob(),
                status=torch.tensor([int(status_value)]),
            )
            self.assertFalse(output.diagnostics["valid_sample"].item())
            self.assertEqual(output.diagnostics["invalid_sample_count"].item(), 1)
            for key, value in output.as_dict().items():
                if key.startswith("loss_"):
                    self.assertEqual(value.item(), 0.0, key)
        type(self).metrics["unknown_annotation"] = {
            "valid_sample": False,
            "loss_total": 0.0,
        }

    def test_k1_variance_is_zero_and_mean_terms_remain_available(self):
        output = self.evaluate(probability_blob())
        self.assertEqual(output.loss_geometry_variance.item(), 0.0)
        self.assertFalse(output.diagnostics["posterior_variance_available"])
        self.assertGreater(output.diagnostics["valid_geometry_count"].item(), 0)

    def test_all_losses_are_finite_and_all_samples_receive_gradients(self):
        probabilities = torch.stack(
            (
                probability_blob(center=(30.5, 31.5), background=0.02),
                probability_blob(center=(32.5, 31.5), background=0.02),
            )
        )[None]
        logits = logits_from_probabilities(probabilities).requires_grad_()
        output = self.criterion(
            logits, self.boxes, self.valid, self.positive, (64, 64)
        )
        type(self).metrics["canonical_loss_components"] = {
            key: value.item()
            for key, value in output.as_dict().items()
            if key.startswith("loss_")
        }
        for key, value in output.as_dict().items():
            if key.startswith("loss_"):
                self.assertTrue(torch.isfinite(value), key)
        output.loss_dopc_total.backward()
        gradient_sums = []
        for sample_index in range(2):
            gradient = logits.grad[:, sample_index]
            self.assertTrue(torch.isfinite(gradient).all())
            gradient_sum = gradient.abs().sum().item()
            self.assertGreater(gradient_sum, 0.0)
            gradient_sums.append(gradient_sum)
        type(self).metrics["gradient_abs_sum_per_sample"] = gradient_sums

    def test_criterion_runtime_performs_zero_file_access(self):
        with mock.patch("builtins.open", side_effect=AssertionError("unexpected file access")) as builtin_open:
            with mock.patch.object(cv2, "imread", side_effect=AssertionError("unexpected image access")) as cv_read:
                with mock.patch.object(Image, "open", side_effect=AssertionError("unexpected image access")) as pil_open:
                    output = self.evaluate(probability_blob())
        self.assertTrue(torch.isfinite(output.loss_dopc_total))
        builtin_open.assert_not_called()
        cv_read.assert_not_called()
        pil_open.assert_not_called()
        type(self).metrics["runtime_file_access_count"] = 0

    def test_no_pixel_target_api_or_prohibited_algorithm_calls(self):
        stage3_files = (
            ROOT / "trainers" / "dopc_criterion.py",
            ROOT / "trainers" / "posterior_outputs.py",
            ROOT / "utils" / "posterior_geometry.py",
            ROOT / "utils" / "instance_responsibility.py",
        )
        forbidden_api_names = {
            "ground_truth_mask",
            "label_root",
            "mask_root",
            "M2O",
            "minimum_fusion",
        }
        for path in stage3_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            observed = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    observed.add(node.id)
                elif isinstance(node, ast.Attribute):
                    observed.add(node.attr)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    observed.add(node.name)
                    observed.update(argument.arg for argument in node.args.args)
                    observed.update(argument.arg for argument in node.args.kwonlyargs)
            self.assertTrue(observed.isdisjoint(forbidden_api_names), (path, observed & forbidden_api_names))


if __name__ == "__main__":
    unittest.main()
