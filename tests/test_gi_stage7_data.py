from __future__ import annotations

import json
import os
import unittest
from pathlib import Path

from tools.audit_gi_manifest import ALLOWED_FIELDS, load_manifest
from tools.audit_real_weak_access import audit_epoch


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = ROOT / "data" / "gi_busi_stage7"


class TestStage7CommittedManifests(unittest.TestCase):
    def test_train_manifest_has_strict_schema_and_approved_text(self):
        records = load_manifest(ARTIFACT_ROOT / "train" / "weak_train.jsonl")
        self.assertEqual(len(records), 62)
        self.assertTrue(all(set(record) == ALLOWED_FIELDS for record in records))
        self.assertEqual(
            {record["text"] for record in records},
            {"breast ultrasound lesion", "normal breast ultrasound"},
        )
        forbidden = {"mask", "mask_path", "label", "ground_truth", "gt"}
        self.assertTrue(all(forbidden.isdisjoint(record) for record in records))

    def test_eval_manifests_are_physically_separate(self):
        train = ARTIFACT_ROOT / "train" / "weak_train.jsonl"
        validation = ARTIFACT_ROOT / "eval" / "validation.jsonl"
        test = ARTIFACT_ROOT / "eval" / "test.jsonl"
        self.assertEqual([len(load_manifest(path)) for path in (train, validation, test)], [62, 7, 78])
        self.assertNotEqual(train.parent, validation.parent)
        self.assertEqual(validation.parent, test.parent)

    def test_audit_records_two_explicit_invalid_annotations(self):
        report = json.loads(
            (ARTIFACT_ROOT / "audit" / "stage7_data_audit.json").read_text(encoding="utf-8")
        )
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["train_status_counts"]["invalid_annotation"], 2)
        self.assertEqual(report["train_eligible_count"], 60)
        self.assertEqual(report["duplicate_image_sha256_groups"], [])
        self.assertTrue(all(not value for value in report["filename_overlaps"].values()))


@unittest.skipUnless(os.environ.get("GI_STAGE7_REAL_DATA") == "1", "real BUSI opt-in")
class TestStage7RealDataIntegration(unittest.TestCase):
    def test_complete_epoch_has_zero_target_access(self):
        report = audit_epoch(ARTIFACT_ROOT / "train" / "weak_train.jsonl")
        self.assertEqual(report["sample_count"], 62)
        self.assertEqual(report["unique_sample_count"], 62)
        self.assertEqual(report["forbidden_access_count"], 0)
        self.assertNotIn("ground_truth_mask", report["batch_keys"])


if __name__ == "__main__":
    unittest.main()
