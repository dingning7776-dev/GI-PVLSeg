import builtins
import importlib
import inspect
import socket
import sys
import unittest
from unittest import mock

import cv2
from PIL import Image

from tests.stage6_test_utils import TinyGITrainingModel, tiny_batch, tiny_joint_criterion
from utils.gi_loss_logging import sanitize_step_log
from utils.gi_training_state import make_synthetic_batch


class TestGITrainingAccess(unittest.TestCase):
    def test_synthetic_provider_performs_no_file_access(self):
        with mock.patch.object(builtins, "open", wraps=builtins.open) as opened, mock.patch.object(
            cv2, "imread", wraps=cv2.imread
        ) as cv_read, mock.patch.object(Image, "open", wraps=Image.open) as pil_read:
            batch = make_synthetic_batch(2, device="cpu")
        self.assertEqual(opened.call_count, 0)
        self.assertEqual(cv_read.call_count, 0)
        self.assertEqual(pil_read.call_count, 0)
        self.assertEqual(tuple(batch["image"].shape), (2, 3, 224, 224))

    def test_joint_criterion_performs_no_file_access(self):
        model = TinyGITrainingModel().train()
        batch = tiny_batch(2)
        outputs = model(batch["image"], batch["text"], num_samples=2)
        with mock.patch.object(builtins, "open", wraps=builtins.open) as opened, mock.patch.object(
            cv2, "imread", wraps=cv2.imread
        ) as cv_read, mock.patch.object(Image, "open", wraps=Image.open) as pil_read:
            result = tiny_joint_criterion()(
                outputs,
                batch["obb_corners"],
                batch["obb_valid"],
                batch["sample_status"],
                (64, 64),
            )
        self.assertTrue(result.diagnostics["active"])
        self.assertEqual(opened.call_count + cv_read.call_count + pil_read.call_count, 0)

    def test_model_forward_has_no_obb(self):
        from trainers.gi_pvlseg_unimedclip import GICustomCLIP

        self.assertEqual(
            tuple(inspect.signature(GICustomCLIP.forward).parameters),
            ("self", "image", "text", "num_samples"),
        )

    def test_import_does_not_attempt_network(self):
        sys.modules.pop("train_gi_pvlseg", None)
        attempts = []

        def blocked(*args, **kwargs):
            attempts.append((args, kwargs))
            raise AssertionError("network access during import")

        with mock.patch.object(socket, "create_connection", side_effect=blocked), mock.patch(
            "huggingface_hub.hf_hub_download", side_effect=blocked
        ):
            importlib.import_module("train_gi_pvlseg")
        self.assertEqual(attempts, [])

    def test_real_data_mode_without_manifest_is_rejected(self):
        module = importlib.import_module("train_gi_pvlseg")
        arguments = [
            "train_gi_pvlseg.py",
            "--config-file", "configs/GI_PVLSEG_BUSI.yaml",
            "--output-dir", "unused",
            "--backbone-weight", "backbone.pth",
            "--task-checkpoint", "task.pth",
        ]
        with mock.patch.object(sys, "argv", arguments), self.assertRaises(SystemExit):
            module.parse_arguments()

    def test_logs_reject_payloads_and_forbidden_keys(self):
        self.assertEqual(sanitize_step_log({"loss_total": 1.0}), {"loss_total": 1.0})
        for key in ("image", "obb_corners", "clinical_text", "mask_path", "label"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                sanitize_step_log({key: 1.0})


if __name__ == "__main__":
    unittest.main()
