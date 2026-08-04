import inspect
import unittest

import torch

from tests.ulsg_test_utils import POSITIVE, UNKNOWN, synthetic_batch
from trainers.gi_joint_criterion import GIJointCriterion
from trainers.gi_outputs import GIPVLAux, GIPVLModelOutput
from trainers.ulsg_criterion import ULSGCriterion


def model_output(batch: int, *, requires_grad: bool = False):
    semantic, logits, boxes, valid, status = synthetic_batch(batch=batch)
    if requires_grad:
        logits.requires_grad_(True)
        semantic.patch_features.requires_grad_(True)
        semantic.text_features.requires_grad_(True)
    attention = torch.full((batch, 2, 16), 1.0 / 16.0, requires_grad=requires_grad)
    score_std = torch.full((batch, 2, 16), 0.2, requires_grad=requires_grad)
    aux = GIPVLAux(
        spatial_attention=attention,
        spatial_mean_score=torch.zeros_like(attention),
        spatial_score_std=score_std,
        gate_values=torch.zeros(2),
        layer_indices=(1, 2),
    )
    softcon = (semantic.patch_features.mean(dim=1) - semantic.text_features).square().mean()
    outputs = GIPVLModelOutput(
        seg_logits=logits[:, 0],
        softcon_loss=softcon,
        gi_aux=aux,
        seg_logit_samples=logits,
        semantic_aux=semantic,
    )
    return outputs, boxes, valid, status


def criterion(**kwargs):
    return GIJointCriterion(
        ulsg_criterion=ULSGCriterion(
            temperature=0.5,
            fg_topk_ratio=0.5,
            fg_topk_min=1,
            fg_topk_max=4,
            bg_topk_ratio=0.25,
            bg_topk_min=1,
            bg_topk_max=4,
            min_reliability_mass=1e-4,
            min_inside_patches=1,
            far_weight_threshold=0.5,
            inside_support_threshold=0.5,
            soft_margin_pixels=4.0,
        ),
        **kwargs,
    )


class TestGIJointCriterion(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_total_is_exact_weighted_sum(self):
        values = model_output(2)
        result = criterion(
            gi_weight=0.7,
            dopc_weight=0.8,
            ulsg_weight=0.9,
            global_softcon_weight=0.2,
        )(*values, (64, 64))
        expected = (
            0.7 * result.loss_gi_total
            + 0.8 * result.loss_dopc_total
            + 0.9 * result.loss_ulsg_total
            + 0.2 * result.loss_global_softcon
        )
        torch.testing.assert_close(result.loss_total, expected, rtol=0, atol=0)

    def test_component_counts_are_independent_and_not_batch_diluted(self):
        one = model_output(1)
        two = model_output(2)
        two[3][1] = UNKNOWN
        joint = criterion(global_softcon_weight=0.0)
        result_one = joint(*one, (64, 64))
        result_two = joint(*two, (64, 64))
        torch.testing.assert_close(result_one.loss_gi_total, result_two.loss_gi_total)
        torch.testing.assert_close(result_one.loss_dopc_total, result_two.loss_dopc_total)
        self.assertEqual(result_two.diagnostics["valid_gi_samples"], 1)
        self.assertEqual(result_two.diagnostics["valid_dopc_instances"], 1)

    def test_inactive_component_does_not_disable_other_supervision(self):
        values = model_output(1)
        result = criterion()(*values, (64, 64))
        self.assertTrue(result.diagnostics["gi_active"])
        self.assertTrue(result.diagnostics["dopc_active"])
        self.assertFalse(result.diagnostics["local_softcon_active"])
        self.assertFalse(result.diagnostics["global_softcon_active"])
        self.assertTrue(torch.isfinite(result.loss_total))

    def test_all_inactive_fails_closed(self):
        outputs, boxes, valid, status = model_output(1)
        status.fill_(UNKNOWN)
        with self.assertRaisesRegex(RuntimeError, "no active supervision in batch"):
            criterion()(outputs, boxes, valid, status, (64, 64))

    def test_batch_one_and_two_contrastive_contract(self):
        one = criterion()(*model_output(1), (64, 64))
        two = criterion()(*model_output(2), (64, 64))
        self.assertFalse(one.diagnostics["local_softcon_active"])
        self.assertFalse(one.diagnostics["global_softcon_active"])
        self.assertEqual(float(one.loss_ulsg_local_softcon), 0.0)
        self.assertEqual(float(one.loss_global_softcon), 0.0)
        self.assertTrue(two.diagnostics["local_softcon_active"])
        self.assertTrue(two.diagnostics["global_softcon_active"])
        self.assertGreater(float(two.loss_ulsg_local_softcon), 0.0)
        self.assertGreater(float(two.loss_global_softcon), 0.0)

    def test_fp32_boundary_retains_all_gradients(self):
        outputs, boxes, valid, status = model_output(2, requires_grad=True)
        result = criterion()(outputs, boxes, valid, status, (64, 64))
        self.assertEqual(result.diagnostics["gi_geometry_dtype"], "torch.float32")
        self.assertEqual(result.diagnostics["dopc_geometry_dtype"], "torch.float32")
        self.assertEqual(result.diagnostics["ulsg_geometry_dtype"], "torch.float32")
        result.loss_total.backward()
        self.assertGreater(outputs.seg_logit_samples.grad.abs().sum().item(), 0.0)
        self.assertGreater(outputs.gi_aux.spatial_attention.grad.abs().sum().item(), 0.0)
        self.assertGreater(outputs.semantic_aux.patch_features.grad.abs().sum().item(), 0.0)

    def test_parameter_free_and_no_pixel_target_api(self):
        joint = criterion()
        self.assertEqual(list(joint.parameters()), [])
        signature = inspect.signature(GIJointCriterion.forward)
        forbidden = {"mask", "gt", "label", "ground_truth", "target_mask"}
        self.assertTrue(forbidden.isdisjoint(signature.parameters))
        source = inspect.getsource(GIJointCriterion).lower()
        self.assertNotIn("bce", source)
        self.assertNotIn("dice", source)


if __name__ == "__main__":
    unittest.main()
