from __future__ import annotations

import json
import unittest
from pathlib import Path

from tools.audit_gi_manifest import ALLOWED_FIELDS, load_manifest


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_ROOT = ROOT / "data" / "gi_busi_percentages"
EXPECTED = {
    "2.5pct": ("10pct", 62, 7, 78),
    "5pct": ("25pct", 156, 19, 78),
    "10pct": ("50pct", 312, 39, 78),
    "20pct": ("100pct", 624, 78, 78),
}


class TestCommittedBUSIPercentageManifests(unittest.TestCase):
    def test_counts_alias_provenance_and_strict_schema(self):
        for experiment_label, (
            source_label,
            train_count,
            val_count,
            test_count,
        ) in EXPECTED.items():
            paths = {
                "train": ARTIFACT_ROOT / experiment_label / "train" / "weak_train.jsonl",
                "validation": ARTIFACT_ROOT / experiment_label / "eval" / "validation.jsonl",
                "test": ARTIFACT_ROOT / experiment_label / "eval" / "test.jsonl",
            }
            expected_counts = {
                "train": train_count,
                "validation": val_count,
                "test": test_count,
            }
            source_hashes = set()
            for split, path in paths.items():
                records = load_manifest(path)
                self.assertEqual(len(records), expected_counts[split])
                self.assertTrue(all(set(record) == ALLOWED_FIELDS for record in records))
                for record in records:
                    provenance = record["annotation_provenance"]
                    self.assertEqual(provenance["source_split_label"], source_label)
                    self.assertEqual(provenance["experiment_label"], experiment_label)
                    self.assertEqual(provenance["train_count"], train_count)
                    self.assertEqual(provenance["val_count"], val_count)
                    self.assertEqual(provenance["test_count"], test_count)
                    source_hashes.add(provenance["source_manifest_sha256"])
            self.assertEqual(len(source_hashes), 1)

    def test_audits_have_no_leakage_missing_files_or_member_reordering(self):
        for experiment_label in EXPECTED:
            report = json.loads(
                (ARTIFACT_ROOT / experiment_label / "audit" / "percentage_audit.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["issues"], [])
            self.assertEqual(report["duplicate_image_sha256_groups"], [])
            self.assertTrue(all(not overlap for overlap in report["filename_overlaps"].values()))
            self.assertTrue(
                all(
                    not files
                    for split in report["missing_files"].values()
                    for files in split.values()
                )
            )
            snapshot = json.loads(
                (ARTIFACT_ROOT / experiment_label / "audit" / "source_split_manifest.json").read_text(
                    encoding="utf-8"
                )
            )
            for split, relative_path in (
                ("train", Path("train/weak_train.jsonl")),
                ("validation", Path("eval/validation.jsonl")),
                ("test", Path("eval/test.jsonl")),
            ):
                records = load_manifest(ARTIFACT_ROOT / experiment_label / relative_path)
                self.assertEqual(
                    [record["sample_id"] for record in records],
                    [Path(name).stem for name in snapshot["workbooks"][split]["ordered_members"]],
                )

    def test_stage7_62_member_set_is_now_canonical_2_5pct(self):
        old_records = load_manifest(
            ROOT / "data" / "gi_busi_stage7" / "train" / "weak_train.jsonl"
        )
        new_records = load_manifest(
            ARTIFACT_ROOT / "2.5pct" / "train" / "weak_train.jsonl"
        )
        self.assertEqual(
            {record["sample_id"] for record in old_records},
            {record["sample_id"] for record in new_records},
        )

    def test_all_weak_access_audits_pass_without_gt(self):
        combined = json.loads(
            (ARTIFACT_ROOT / "weak_access_audit.json").read_text(encoding="utf-8")
        )
        self.assertEqual(combined["status"], "passed")
        for experiment_label, (_, train_count, _, _) in EXPECTED.items():
            report = combined["experiments"][experiment_label]
            self.assertEqual(report["sample_count"], train_count)
            self.assertEqual(report["unique_sample_count"], train_count)
            self.assertEqual(report["forbidden_access_count"], 0)
            self.assertNotIn("ground_truth_mask", report["batch_keys"])


if __name__ == "__main__":
    unittest.main()
