from __future__ import annotations

import inspect
import unittest

import torch

import train_gi_pvlseg_formal as formal
from trainers.gi_pvlseg_unimedclip import GICustomCLIP
from utils.gi_training_state import run_training_micro_step
from utils.posterior_geometry import compute_posterior_geometry


class TestGINumericsRegression(unittest.TestCase):
    def test_masked_zero_mass_geometry_has_finite_backward(self):
        positive = torch.rand(1, 2, 1, 12, 12)
        masked = torch.zeros(1, 2, 1, 12, 12)
        weights = torch.cat((positive, masked), dim=0).requires_grad_()
        stats = compute_posterior_geometry(weights)
        loss = (
            stats.major_scale.sum()
            + stats.minor_scale.sum()
            + stats.orientation_vec.sum()
            + stats.anisotropy.sum()
        )
        loss.backward()
        self.assertTrue(torch.isfinite(weights.grad).all())

    def test_exactly_isotropic_geometry_has_finite_backward(self):
        weights = torch.ones(1, 2, 1, 9, 9, requires_grad=True)
        stats = compute_posterior_geometry(weights)
        self.assertLess(stats.anisotropy.abs().max().item(), 1e-4)
        loss = (
            stats.major_scale.mean()
            + stats.minor_scale.mean()
            + stats.orientation_vec.square().mean()
            + stats.anisotropy.mean()
        )
        loss.backward()
        self.assertTrue(torch.isfinite(weights.grad).all())

    def test_geometry_uses_analytic_double_angle_without_eigh(self):
        source = inspect.getsource(compute_posterior_geometry)
        helper_source = inspect.getsource(
            __import__("utils.posterior_geometry", fromlist=["_symmetric_2d_geometry"])
            ._symmetric_2d_geometry
        )
        self.assertNotIn("torch.linalg.eigh", source + helper_source)
        self.assertIn("squared_gap + eps", helper_source)
        self.assertIn("minor_eigenvalue.clamp_min(eps)", helper_source)

    def test_formal_amp_scale_and_softcon_fp32_boundary_are_explicit(self):
        self.assertEqual(formal.FORMAL_AMP_INIT_SCALE, 4096.0)
        source = inspect.getsource(GICustomCLIP.forward)
        self.assertIn("softcon_patch_features", source)
        self.assertIn("torch.autocast", source)
        self.assertIn("enabled=False", source)

    def test_gradient_finite_check_occurs_after_unscale_and_before_clip(self):
        source = inspect.getsource(run_training_micro_step)
        positions = [
            source.index("scaler.scale(scaled_loss).backward()"),
            source.index("scaler.unscale_(optimizer)"),
            source.index("_assert_finite_gradients(model)"),
            source.index("torch.nn.utils.clip_grad_norm_("),
            source.index("scaler.step(optimizer)"),
            source.index("scaler.update()"),
        ]
        self.assertEqual(positions, sorted(positions))


if __name__ == "__main__":
    unittest.main()
