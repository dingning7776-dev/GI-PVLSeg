from __future__ import annotations

import sys
import unittest
from unittest import mock

from tools.audit_real_model import enforce_foundation_only


class TestFoundationOnlyIsolation(unittest.TestCase):
    def test_foundation_only_accepts_no_task_checkpoint(self):
        self.assertIsNone(enforce_foundation_only(None))

    def test_foundation_only_rejects_any_task_checkpoint(self):
        for value in ("BUSI_task.pth", "official_latest.pth"):
            with self.subTest(value=value), self.assertRaisesRegex(
                RuntimeError, "foundation_only forbids task checkpoints"
            ):
                enforce_foundation_only(value)

    def test_cli_rejects_task_checkpoint_in_foundation_only(self):
        import train_gi_pvlseg

        arguments = [
            "train_gi_pvlseg.py",
            "--config-file", "configs/GI_PVLSEG_BUSI.yaml",
            "--output-dir", "unused",
            "--backbone-weight", "unimed_clip_vit_b16.pt",
            "--initialization", "foundation_only",
            "--task-checkpoint", "BUSI_task.pth",
            "--dry-run",
        ]
        with mock.patch.object(sys, "argv", arguments), self.assertRaises(SystemExit):
            train_gi_pvlseg.parse_arguments()

    def test_cli_requires_task_checkpoint_only_for_legacy_audit(self):
        import train_gi_pvlseg

        arguments = [
            "train_gi_pvlseg.py",
            "--config-file", "configs/GI_PVLSEG_BUSI.yaml",
            "--output-dir", "unused",
            "--backbone-weight", "unimed_clip_vit_b16.pt",
            "--initialization", "task_checkpoint_audit",
            "--dry-run",
        ]
        with mock.patch.object(sys, "argv", arguments), self.assertRaises(SystemExit):
            train_gi_pvlseg.parse_arguments()


if __name__ == "__main__":
    unittest.main()
