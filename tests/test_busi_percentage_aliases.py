from __future__ import annotations

import json
import inspect
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from openpyxl import Workbook
from PIL import Image

from tools.audit_gi_manifest import audit_manifest_records
from tools.generate_simulated_obb import generate_manifest
from tools.prepare_busi_percentage_manifests import (
    alias_provenance,
    load_alias_config,
    load_workbook_members,
)


ROOT = Path(__file__).resolve().parents[1]


class TestBUSIPercentageAliases(unittest.TestCase):
    def test_percentage_alias_labels_are_non_pixel_metadata(self) -> None:
        record = {
            "sample_id": "case_a",
            "image_path": "images/case_a.png",
            "text": "breast ultrasound lesion",
            "obb_corners": [[[1.0, 1.0], [8.0, 1.0], [8.0, 8.0], [1.0, 8.0]]],
            "original_width": 16,
            "original_height": 16,
            "split": "train",
            "annotation_provenance": {
                "sample_status": "positive_with_obb",
                "status": {"source": "synthetic", "verified_image_level": True},
                "obb": {
                    "source": "simulated_from_pixel_annotation",
                    "generator": "tools/generate_simulated_obb.py",
                    "version": 1,
                    "seed": 137,
                    "split_frozen": True,
                    "source_sha256": "synthetic",
                    "status": "ok",
                    "contours_found": 1,
                    "instances_emitted": 1,
                    "issues": [],
                },
                "text": {
                    "source": "template",
                    "reference": "alias-test",
                    "verified_pixel_annotation_independent": True,
                    "derived_attributes": ["class"],
                },
                "source_split_label": "10pct",
                "experiment_label": "2.5pct",
                "train_count": 62,
                "val_count": 7,
                "test_count": 78,
                "source_manifest_sha256": "a" * 64,
            },
        }
        self.assertEqual(audit_manifest_records([record])["status"], "passed")
        record["annotation_provenance"]["label_root"] = "forbidden"
        self.assertEqual(audit_manifest_records([record])["status"], "blocked")

    def test_generator_can_preserve_frozen_source_member_order(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gi_generator_order_") as temporary:
            root = Path(temporary)
            images = root / "images"
            annotations = root / "pixel_annotations"
            images.mkdir()
            annotations.mkdir()
            source_records = []
            for sample_id in ("z_case", "a_case"):
                Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(
                    images / f"{sample_id}.png"
                )
                target = np.zeros((16, 16), dtype=np.uint8)
                target[4:12, 5:11] = 255
                cv2.imwrite(str(annotations / f"{sample_id}.png"), target)
                source_records.append(
                    {
                        "sample_id": sample_id,
                        "text": "breast ultrasound lesion",
                        "provenance": {
                            "source": "template",
                            "reference": "order-test",
                            "verified_pixel_annotation_independent": True,
                            "derived_attributes": ["class"],
                        },
                        "sample_status": "positive_with_obb",
                        "status_provenance": {
                            "source": "synthetic",
                            "verified_image_level": True,
                        },
                    }
                )
            source_path = root / "source.json"
            source_path.write_text(json.dumps(source_records), encoding="utf-8")
            records = generate_manifest(
                images,
                annotations,
                root / "ordered.jsonl",
                "train",
                split_frozen=True,
                text_records_path=source_path,
                restrict_to_text_records=True,
                preserve_text_record_order=True,
            )
            self.assertEqual(
                [record["sample_id"] for record in records], ["z_case", "a_case"]
            )

    def test_committed_mapping_is_exact(self):
        config = load_alias_config(ROOT / "configs" / "busi_percentage_aliases.yaml")
        observed = [
            (
                alias["source_split_label"],
                alias["experiment_label"],
                dict(alias["expected_counts"]),
            )
            for alias in config["aliases"]
        ]
        self.assertEqual(
            observed,
            [
                ("10pct", "2.5pct", {"train": 62, "validation": 7, "test": 78}),
                ("25pct", "5pct", {"train": 156, "validation": 19, "test": 78}),
                ("50pct", "10pct", {"train": 312, "validation": 39, "test": 78}),
                ("100pct", "20pct", {"train": 624, "validation": 78, "test": 78}),
            ],
        )

    def test_workbook_loader_preserves_row_order(self):
        with tempfile.TemporaryDirectory(prefix="gi_alias_workbook_") as temporary:
            path = Path(temporary) / "split.xlsx"
            workbook = Workbook()
            sheet = workbook.active
            sheet.append(["Image", "Description", "Ground Truth"])
            sheet.append(["9_benign.png", "ignored", "9_benign.png"])
            sheet.append(["1_normal.png", "ignored", "1_normal.png"])
            workbook.save(path)
            workbook.close()
            self.assertEqual(
                load_workbook_members(path), ["9_benign.png", "1_normal.png"]
            )

    def test_alias_provenance_has_required_fields(self):
        alias = {
            "source_split_label": "10pct",
            "experiment_label": "2.5pct",
            "expected_counts": {"train": 62, "validation": 7, "test": 78},
        }
        provenance = alias_provenance(alias, "a" * 64)
        self.assertEqual(
            set(provenance),
            {
                "source_split_label",
                "experiment_label",
                "train_count",
                "val_count",
                "test_count",
                "source_manifest_sha256",
            },
        )
        self.assertEqual(json.loads(json.dumps(provenance)), provenance)

    def test_all_four_aliases_are_preaudited_before_generation(self):
        from tools import prepare_busi_percentage_manifests as module

        source = inspect.getsource(module.prepare_all)
        self.assertLess(source.index("generate_manifests=False"), source.index("reports = []"))


if __name__ == "__main__":
    unittest.main()
