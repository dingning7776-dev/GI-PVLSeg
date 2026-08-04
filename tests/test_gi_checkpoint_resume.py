import tempfile
import unittest
from pathlib import Path

import torch

from tests.stage6_test_utils import tiny_batch, tiny_training_stack
from tests.test_gi_training_step import run_step
from utils.gi_checkpoint import (
    REQUIRED_KEYS,
    SYNTHETIC_MANIFEST_SHA256,
    build_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from utils.gi_training_state import GITrainingState


OFFICIAL_SHA = "c77ff3fc11f77b09a1fa5ac61fab9489642eca6f380b2cfda2271328685ba873"


def train_steps(stack, count):
    losses = []
    for _ in range(count):
        result = run_step(stack, tiny_batch(2))
        losses.append(result.log["loss_total"])
    return losses


def state_tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for child in value.values():
            yield from state_tensors(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            yield from state_tensors(child)


class TestGICheckpointResume(unittest.TestCase):
    def _checkpoint(self, stack):
        model, _, optimizer, scheduler, scaler, state, _ = stack
        return build_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            grad_scaler=scaler,
            epoch=state.epoch,
            global_step=state.global_step,
            micro_step=state.micro_step,
            best_metric=None,
            config_snapshot={"audit": "synthetic"},
            official_initialization_checkpoint="official_task.pth",
            official_initialization_sha256=OFFICIAL_SHA,
            git_commit="f3a585a",
        )

    def test_schema_records_provenance_and_all_states(self):
        stack = tiny_training_stack()
        train_steps(stack, 1)
        checkpoint = self._checkpoint(stack)
        self.assertEqual(set(checkpoint), REQUIRED_KEYS)
        self.assertEqual(checkpoint["official_initialization_sha256"], OFFICIAL_SHA)
        self.assertEqual(checkpoint["git_commit"], "f3a585a")
        self.assertEqual(
            checkpoint["training_data_manifest_sha256"], SYNTHETIC_MANIFEST_SHA256
        )
        self.assertTrue(checkpoint["optimizer"]["state"])
        self.assertTrue(checkpoint["scheduler"])
        self.assertEqual(checkpoint["grad_scaler"], {})

    def test_checkpoint_rejects_unstored_accumulated_gradients(self):
        stack = tiny_training_stack()
        stack[5].micro_step = 1
        with self.assertRaisesRegex(RuntimeError, "accumulation boundary"):
            self._checkpoint(stack)

    def test_three_plus_three_replays_continuous_six(self):
        reference = tiny_training_stack(seed=123)
        reference_losses = train_steps(reference, 6)

        split = tiny_training_stack(seed=123)
        split_losses = train_steps(split, 3)
        checkpoint = self._checkpoint(split)
        with tempfile.TemporaryDirectory() as directory:
            path = save_checkpoint(Path(directory) / "resume.pth", checkpoint)
            resumed = tiny_training_stack(seed=999)
            loaded = load_checkpoint(
                path,
                model=resumed[0],
                optimizer=resumed[2],
                scheduler=resumed[3],
                grad_scaler=resumed[4],
                restore_rng=True,
            )
            resumed[5].epoch = int(loaded["epoch"])
            resumed[5].global_step = int(loaded["global_step"])
            resumed[5].micro_step = int(loaded["micro_step"])
            resumed_losses = train_steps(resumed, 3)

        self.assertEqual(split_losses, reference_losses[:3])
        self.assertEqual(resumed_losses, reference_losses[3:])
        parameter_max_error = 0.0
        for key, tensor in reference[0].state_dict().items():
            torch.testing.assert_close(tensor, resumed[0].state_dict()[key], rtol=0, atol=0)
            parameter_max_error = max(
                parameter_max_error,
                float((tensor - resumed[0].state_dict()[key]).abs().max()),
            )
        reference_optimizer = reference[2].state_dict()
        resumed_optimizer = resumed[2].state_dict()
        self.assertEqual(reference_optimizer["param_groups"], resumed_optimizer["param_groups"])
        optimizer_max_error = 0.0
        for first, second in zip(
            state_tensors(reference_optimizer["state"]),
            state_tensors(resumed_optimizer["state"]),
        ):
            torch.testing.assert_close(first, second, rtol=0, atol=0)
            optimizer_max_error = max(
                optimizer_max_error, float((first - second).abs().max())
            )
        self.assertEqual(reference[3].state_dict(), resumed[3].state_dict())
        self.assertEqual(reference[4].state_dict(), resumed[4].state_dict())
        self.assertEqual(resumed[5].global_step, 6)
        print(
            "GI_CHECKPOINT_REPLAY="
            + repr(
                {
                    "parameter_max_error": parameter_max_error,
                    "optimizer_max_error": optimizer_max_error,
                    "loss_sequence_max_error": max(
                        abs(first - second)
                        for first, second in zip(resumed_losses, reference_losses[3:])
                    ),
                }
            )
        )

    def test_strict_model_mismatch_is_rejected(self):
        stack = tiny_training_stack()
        checkpoint = self._checkpoint(stack)
        checkpoint["model"] = dict(checkpoint["model"])
        checkpoint["model"].pop("pvl_adapters")
        with tempfile.TemporaryDirectory() as directory:
            path = save_checkpoint(Path(directory) / "bad.pth", checkpoint)
            target = tiny_training_stack(seed=9)
            with self.assertRaisesRegex(RuntimeError, "Strict GI checkpoint mismatch"):
                load_checkpoint(
                    path,
                    model=target[0],
                    optimizer=target[2],
                    scheduler=target[3],
                    grad_scaler=target[4],
                )


if __name__ == "__main__":
    unittest.main()
