import itertools
import math
import unittest

import torch

from utils.posterior_geometry import (
    compute_obb_geometry_targets,
    compute_posterior_geometry,
)


def soft_ellipse(
    height=64,
    width=64,
    *,
    center=(31.5, 31.5),
    scales=(8.0, 3.0),
    angle_degrees=0.0,
):
    y, x = torch.meshgrid(
        torch.arange(height, dtype=torch.float32),
        torch.arange(width, dtype=torch.float32),
        indexing="ij",
    )
    angle = math.radians(angle_degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    delta_x, delta_y = x - center[0], y - center[1]
    major_coordinate = cosine * delta_x + sine * delta_y
    minor_coordinate = -sine * delta_x + cosine * delta_y
    return torch.exp(
        -0.5
        * (
            (major_coordinate / scales[0]).square()
            + (minor_coordinate / scales[1]).square()
        )
    )


def rotated_box(center, half_major, half_minor, angle_degrees):
    angle = math.radians(angle_degrees)
    major = torch.tensor([math.cos(angle), math.sin(angle)]) * half_major
    minor = torch.tensor([-math.sin(angle), math.cos(angle)]) * half_minor
    center_tensor = torch.tensor(center, dtype=torch.float32)
    return torch.stack(
        (
            center_tensor - major - minor,
            center_tensor + major - minor,
            center_tensor + major + minor,
            center_tensor - major + minor,
        )
    )


class TestPosteriorGeometry(unittest.TestCase):
    def test_symmetric_ellipse_center_and_shape(self):
        weights = soft_ellipse(center=(30.0, 34.0), scales=(7.0, 3.0))[None, None, None]
        stats = compute_posterior_geometry(weights)
        torch.testing.assert_close(
            stats.center_xy[0, 0, 0], torch.tensor([30.0, 34.0]), atol=1e-3, rtol=0
        )
        self.assertGreater(stats.major_scale.item(), stats.minor_scale.item())

    def test_translation_moves_center_by_same_offset(self):
        first = compute_posterior_geometry(
            soft_ellipse(height=128, width=128, center=(50.0, 52.0))[None, None, None]
        )
        second = compute_posterior_geometry(
            soft_ellipse(height=128, width=128, center=(55.0, 59.0))[None, None, None]
        )
        torch.testing.assert_close(
            second.center_xy - first.center_xy,
            torch.tensor([5.0, 7.0]).reshape(1, 1, 1, 2),
            atol=2e-3,
            rtol=0,
        )

    def test_scaling_changes_major_and_minor_scale(self):
        small = compute_posterior_geometry(
            soft_ellipse(height=128, width=128, center=(63.5, 63.5), scales=(5.0, 2.0))[None, None, None]
        )
        large = compute_posterior_geometry(
            soft_ellipse(height=128, width=128, center=(63.5, 63.5), scales=(10.0, 4.0))[None, None, None]
        )
        self.assertAlmostEqual(
            (large.major_scale / small.major_scale).item(), 2.0, places=2
        )
        self.assertAlmostEqual(
            (large.minor_scale / small.minor_scale).item(), 2.0, places=2
        )

    def test_rotated_elongated_ellipse_has_double_angle_direction(self):
        angle = 37.0
        stats = compute_posterior_geometry(
            soft_ellipse(scales=(9.0, 2.0), angle_degrees=angle)[None, None, None]
        )
        expected = torch.tensor(
            [math.cos(math.radians(2 * angle)), math.sin(math.radians(2 * angle))]
        )
        torch.testing.assert_close(
            stats.orientation_vec[0, 0, 0], expected, atol=2e-3, rtol=0
        )

    def test_theta_and_theta_plus_180_are_equivalent(self):
        first = compute_posterior_geometry(
            soft_ellipse(angle_degrees=22.0)[None, None, None]
        )
        second = compute_posterior_geometry(
            soft_ellipse(angle_degrees=202.0)[None, None, None]
        )
        torch.testing.assert_close(
            first.orientation_vec, second.orientation_vec, atol=2e-5, rtol=0
        )

    def test_obb_corner_permutation_is_geometry_invariant(self):
        corners = rotated_box((30.25, 35.75), 12.0, 4.0, 28.0)
        reference = compute_obb_geometry_targets(
            corners[None, None], torch.tensor([[True]])
        )
        for permutation in itertools.permutations(range(4)):
            candidate = compute_obb_geometry_targets(
                corners[list(permutation)][None, None], torch.tensor([[True]])
            )
            torch.testing.assert_close(candidate.center_xy, reference.center_xy)
            torch.testing.assert_close(candidate.half_major, reference.half_major)
            torch.testing.assert_close(candidate.half_minor, reference.half_minor)
            torch.testing.assert_close(
                candidate.orientation_vec, reference.orientation_vec, atol=1e-6, rtol=0
            )

    def test_near_circle_has_near_zero_anisotropy(self):
        stats = compute_posterior_geometry(
            soft_ellipse(scales=(5.0, 5.0))[None, None, None]
        )
        self.assertLess(stats.anisotropy.abs().max().item(), 1e-4)

    def test_near_zero_mass_is_finite_and_invalid(self):
        stats = compute_posterior_geometry(torch.zeros(2, 3, 2, 8, 8))
        self.assertFalse(stats.valid.any())
        for value in (
            stats.mass,
            stats.center_xy,
            stats.covariance,
            stats.major_scale,
            stats.minor_scale,
            stats.orientation_vec,
            stats.anisotropy,
        ):
            self.assertTrue(torch.isfinite(value).all())

    def test_major_is_never_less_than_minor(self):
        weights = torch.rand(2, 3, 2, 12, 9)
        stats = compute_posterior_geometry(weights)
        self.assertTrue((stats.major_scale >= stats.minor_scale).all())

    def test_gradient_reaches_soft_probability(self):
        weights = soft_ellipse(scales=(7.0, 3.0))[None, None, None].requires_grad_()
        stats = compute_posterior_geometry(weights)
        loss = stats.center_xy.square().mean() + stats.major_scale.mean() + stats.anisotropy.mean()
        loss.backward()
        self.assertIsNotNone(weights.grad)
        self.assertTrue(torch.isfinite(weights.grad).all())
        self.assertGreater(weights.grad.abs().sum().item(), 0.0)

    def test_geometry_forces_fp32_and_preserves_batch_sample_instance_shape(self):
        weights = torch.rand(2, 3, 4, 9, 7, dtype=torch.float64)
        stats = compute_posterior_geometry(weights)
        self.assertEqual(stats.mass.dtype, torch.float32)
        self.assertEqual(tuple(stats.mass.shape), (2, 3, 4))
        self.assertEqual(tuple(stats.center_xy.shape), (2, 3, 4, 2))
        self.assertEqual(tuple(stats.covariance.shape), (2, 3, 4, 2, 2))
        self.assertEqual(tuple(stats.orientation_vec.shape), (2, 3, 4, 2))
        self.assertEqual(tuple(stats.valid.shape), (2, 3, 4))


if __name__ == "__main__":
    unittest.main()
