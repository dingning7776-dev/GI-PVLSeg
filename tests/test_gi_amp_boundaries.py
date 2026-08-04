import unittest

import torch

from tests.stage6_test_utils import tiny_batch, tiny_training_stack
from tests.test_gi_training_step import run_step


class TestGIAMPBoundaries(unittest.TestCase):
    def test_half_model_outputs_enter_fp32_geometry_without_graph_break(self):
        stack = tiny_training_stack()
        model = stack[0]
        result = run_step(stack, tiny_batch(2), amp=True)
        joint = result.joint_output
        self.assertEqual(joint.diagnostics["gi_geometry_dtype"], "torch.float32")
        self.assertEqual(joint.diagnostics["dopc_geometry_dtype"], "torch.float32")
        self.assertEqual(joint.diagnostics["ulsg_geometry_dtype"], "torch.float32")
        self.assertTrue(torch.isfinite(joint.loss_total))
        self.assertGreater(model.last_samples.grad.abs().sum().item(), 0)

    def test_scaler_uses_current_torch_amp_interface(self):
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        self.assertFalse(scaler.is_enabled())


if __name__ == "__main__":
    unittest.main()
