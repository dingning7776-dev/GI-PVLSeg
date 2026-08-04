import copy
import unittest

import torch

from tests.stage6_test_utils import tiny_batch, tiny_training_stack
from tests.ulsg_test_utils import UNKNOWN
from utils.gi_training_state import run_training_micro_step


def run_step(stack, batch, *, accumulation=1, amp=False):
    model, criterion, optimizer, scheduler, scaler, state, _ = stack
    return run_training_micro_step(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        state=state,
        batch=batch,
        posterior_samples=2,
        gradient_accumulation_steps=accumulation,
        amp=amp,
        gradient_clip_norm=1.0,
        retain_joint_output_for_test=True,
    )


class TestGITrainingStep(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_optimizer_contains_all_and_only_trainable_parameters(self):
        *_, audit = tiny_training_stack()
        self.assertEqual(audit.frozen_parameters_in_optimizer, ())
        self.assertEqual(audit.trainable_parameters_missing_from_optimizer, ())
        self.assertEqual(audit.optimizer_param_group_count, 1)
        self.assertEqual(audit.trainable_parameter_count, 3)

    def test_step_changes_trainable_parameters_and_not_backbone(self):
        stack = tiny_training_stack()
        model = stack[0]
        trainable_before = {
            name: value.detach().clone()
            for name, value in model.named_parameters()
            if value.requires_grad
        }
        frozen_before = {
            name: value.detach().clone()
            for name, value in model.named_parameters()
            if not value.requires_grad
        }
        result = run_step(stack, tiny_batch(2))
        self.assertTrue(result.optimizer_stepped)
        self.assertTrue(
            any(
                not torch.equal(trainable_before[name], value)
                for name, value in model.named_parameters()
                if value.requires_grad
            )
        )
        for name, value in model.named_parameters():
            if not value.requires_grad:
                torch.testing.assert_close(value, frozen_before[name], rtol=0, atol=0)
                self.assertIsNone(value.grad)

    def test_k2_samples_receive_gradient_and_geometry_is_fp32(self):
        stack = tiny_training_stack()
        model = stack[0]
        result = run_step(stack, tiny_batch(2), amp=True)
        self.assertEqual(tuple(model.last_samples.grad.shape[:2]), (2, 2))
        for sample_index in range(2):
            self.assertGreater(model.last_samples.grad[:, sample_index].abs().sum().item(), 0)
        self.assertEqual(
            result.joint_output.diagnostics["dopc_geometry_dtype"], "torch.float32"
        )

    def test_each_joint_component_reaches_trainable_parameters(self):
        stack = tiny_training_stack()
        model, criterion = stack[:2]
        batch = tiny_batch(2)
        outputs = model(batch["image"], batch["text"], num_samples=2)
        joint = criterion(
            outputs,
            batch["obb_corners"],
            batch["obb_valid"],
            batch["sample_status"],
            (64, 64),
        )
        parameters = [value for value in model.parameters() if value.requires_grad]
        gradient_sums = {}
        for name, loss in (
            ("gi", joint.loss_gi_total),
            ("dopc", joint.loss_dopc_total),
            ("ulsg", joint.loss_ulsg_total),
            ("global_softcon", joint.loss_global_softcon),
        ):
            gradients = torch.autograd.grad(
                loss, parameters, retain_graph=True, allow_unused=True
            )
            gradient_sums[name] = sum(
                float(gradient.detach().abs().sum())
                for gradient in gradients
                if gradient is not None
            )
            self.assertGreater(gradient_sums[name], 0.0, name)
        print("GI_COMPONENT_GRADIENT_SUMS=" + repr(gradient_sums))

    def test_scheduler_steps_only_at_accumulation_boundary(self):
        stack = tiny_training_stack()
        scheduler = stack[3]
        initial = copy.deepcopy(scheduler.state_dict())
        first = run_step(stack, tiny_batch(1), accumulation=2)
        self.assertFalse(first.optimizer_stepped)
        self.assertEqual(scheduler.state_dict(), initial)
        second = run_step(stack, tiny_batch(1), accumulation=2)
        self.assertTrue(second.optimizer_stepped)
        self.assertNotEqual(scheduler.state_dict(), initial)
        self.assertEqual(stack[5].global_step, 1)

    def test_accumulation_preserves_gradient_before_boundary(self):
        stack = tiny_training_stack()
        model = stack[0]
        before = model.pvl_adapters.detach().clone()
        run_step(stack, tiny_batch(1), accumulation=2)
        torch.testing.assert_close(model.pvl_adapters, before, rtol=0, atol=0)
        first_gradient = model.pvl_adapters.grad.detach().clone()
        self.assertGreater(first_gradient.abs().item(), 0)
        run_step(stack, tiny_batch(1), accumulation=2)
        self.assertFalse(torch.equal(model.pvl_adapters.detach(), before))

    def test_nonfinite_loss_does_not_update(self):
        stack = tiny_training_stack()
        model = stack[0]
        before = {name: value.detach().clone() for name, value in model.named_parameters()}
        batch = tiny_batch(1)
        batch["image"].fill_(float("nan"))
        with self.assertRaises(FloatingPointError):
            run_step(stack, batch)
        for name, value in model.named_parameters():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        self.assertEqual(stack[5].global_step, 0)

    def test_no_active_supervision_does_not_update(self):
        stack = tiny_training_stack()
        model = stack[0]
        before = {name: value.detach().clone() for name, value in model.named_parameters()}
        with self.assertRaisesRegex(RuntimeError, "no active supervision in batch"):
            run_step(stack, tiny_batch(1, status=UNKNOWN))
        for name, value in model.named_parameters():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        self.assertEqual(stack[5].global_step, 0)


if __name__ == "__main__":
    unittest.main()
