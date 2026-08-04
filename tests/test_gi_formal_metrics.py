from __future__ import annotations

import math
import unittest

import numpy as np

from utils.gi_formal_metrics import FormalMetricAccumulator, binary_spatial_metrics


class TestGIFormalMetrics(unittest.TestCase):
    def test_perfect_prediction_metrics(self):
        target = np.zeros((16, 16), dtype=bool)
        target[4:12, 5:11] = True
        metrics = binary_spatial_metrics(target, target)
        self.assertAlmostEqual(metrics["dsc"], 1.0)
        self.assertAlmostEqual(metrics["nsd"], 1.0)
        self.assertEqual(metrics["iou"], 1.0)
        self.assertEqual(metrics["hd95"], 0.0)

    def test_empty_mismatch_uses_finite_image_diagonal_hd95(self):
        target = np.zeros((3, 4), dtype=bool)
        prediction = np.ones((3, 4), dtype=bool)
        metrics = binary_spatial_metrics(prediction, target)
        self.assertEqual(metrics["hd95"], 5.0)
        self.assertEqual(metrics["dsc"], 0.0)

    def test_brier_ece_and_uncertainty_correlation_are_finite(self):
        accumulator = FormalMetricAccumulator(ece_bins=5)
        accumulator.update(
            np.array([[0.1, 0.9], [0.8, 0.2]]),
            np.array([[0, 1], [1, 0]], dtype=bool),
        )
        result = accumulator.compute()
        self.assertAlmostEqual(result["brier_score"], 0.025)
        self.assertTrue(0.0 <= result["ece"] <= 1.0)
        self.assertTrue(math.isfinite(result["uncertainty_error_correlation"]))


if __name__ == "__main__":
    unittest.main()
