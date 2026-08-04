from __future__ import annotations

import builtins
import inspect
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
from torch.utils.data import DataLoader

from datasets.gi_eval_dataset import GIEvalDataset
from datasets.gi_weak_dataset import GIWeakDataset
from tools.audit_gi_manifest import (
    ALLOWED_FIELDS,
    ManifestValidationError,
    audit_manifest_records,
)
from tools.generate_simulated_obb import generate_manifest


def valid_provenance(status: str = "ok") -> dict:
    return {
        "sample_status": (
            "positive_with_obb" if status == "ok" else "missing_or_unknown"
        ),
        "status": {
            "source": "synthetic_test_image_level_status",
            "verified_image_level": True,
        },
        "obb": {
            "source": "simulated_from_pixel_annotation",
            "generator": "tools/generate_simulated_obb.py",
            "version": 1,
            "seed": 137,
            "split_frozen": True,
            "source_sha256": "synthetic",
            "status": status,
            "contours_found": 1,
            "instances_emitted": 1,
            "issues": [],
        },
        "text": {
            "source": "template",
            "reference": "synthetic-test-template-v1",
            "verified_pixel_annotation_independent": True,
            "derived_attributes": ["class"],
        },
    }


def valid_record(image_path: str = "images/case_a.png", sample_id: str = "case_a") -> dict:
    return {
        "sample_id": sample_id,
        "image_path": image_path,
        "text": "An ultrasound image for synthetic loader testing.",
        "obb_corners": [[[10.25, 8.5], [30.25, 8.5], [30.25, 20.5], [10.25, 20.5]]],
        "original_width": 64,
        "original_height": 48,
        "split": "train",
        "annotation_provenance": valid_provenance(),
    }


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


class TestNoGroundTruthAccess(unittest.TestCase):
    def test_full_weak_epoch_without_target_directories_and_with_access_audit(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gi_access_") as temporary:
            root = Path(temporary)
            image_directory = root / "images"
            image_directory.mkdir()
            for sample_id, value in (("case_a", 40), ("case_b", 180)):
                image = np.full((48, 64, 3), value, dtype=np.uint8)
                Image.fromarray(image).save(image_directory / f"{sample_id}.png")

            records = [valid_record(sample_id="case_a")]
            second = valid_record(image_path="images/case_b.png", sample_id="case_b")
            second["obb_corners"] = []
            second["annotation_provenance"] = valid_provenance(status="empty")
            second["annotation_provenance"]["obb"].update(
                contours_found=0, instances_emitted=0
            )
            records.append(second)
            manifest_path = root / "weak.jsonl"
            write_jsonl(manifest_path, records)

            self.assertFalse((root / "label").exists())
            self.assertFalse((root / "GT").exists())

            access_log: list[dict[str, str]] = []
            original_open = builtins.open
            original_cv2_imread = cv2.imread
            original_pil_open = Image.open

            def audit_path(path_like: object, api: str) -> None:
                if isinstance(path_like, int):
                    return
                path_text = str(path_like)
                components = [
                    part.lower() for part in path_text.replace("\\", "/").split("/") if part
                ]
                forbidden = {"label", "labels", "mask", "masks", "ground_truth", "gt"}
                if any(
                    component in forbidden
                    or "label" in component
                    or "mask" in component
                    or "ground_truth" in component
                    or "groundtruth" in component
                    for component in components
                ):
                    raise AssertionError(f"forbidden training path via {api}: {path_text}")
                access_log.append({"api": api, "path": str(Path(path_text).resolve())})

            def audited_open(file, *args, **kwargs):
                audit_path(file, "open")
                return original_open(file, *args, **kwargs)

            def audited_cv2_imread(filename, *args, **kwargs):
                audit_path(filename, "cv2.imread")
                return original_cv2_imread(filename, *args, **kwargs)

            def audited_pil_open(fp, *args, **kwargs):
                audit_path(fp, "PIL.Image.open")
                return original_pil_open(fp, *args, **kwargs)

            with (
                patch("builtins.open", side_effect=audited_open),
                patch("cv2.imread", side_effect=audited_cv2_imread),
                patch("PIL.Image.open", side_effect=audited_pil_open),
            ):
                dataset = GIWeakDataset(manifest_path)
                loader = DataLoader(
                    dataset,
                    batch_size=2,
                    shuffle=False,
                    num_workers=0,
                    collate_fn=GIWeakDataset.collate_fn,
                )
                batches = list(loader)

            self.assertEqual(len(batches), 1)
            batch = batches[0]
            expected_keys = {
                "image",
                "text",
                "obb_corners",
                "obb_valid",
                "sample_id",
                "split",
                "annotation_provenance",
                "sample_status",
                "transform_matrix",
                "original_size",
            }
            self.assertEqual(set(batch), expected_keys)
            self.assertNotIn("ground_truth_mask", batch)
            self.assertEqual(tuple(batch["image"].shape), (2, 3, 224, 224))
            self.assertEqual(tuple(batch["obb_corners"].shape), (2, 1, 4, 2))
            self.assertEqual(tuple(batch["obb_valid"].shape), (2, 1))
            self.assertEqual(tuple(batch["sample_status"].shape), (2,))
            self.assertGreaterEqual(len(access_log), 5)
            print("FILE_ACCESS_AUDIT=" + json.dumps(access_log, sort_keys=True))
            print(
                "WEAK_BATCH_SCHEMA="
                + json.dumps(
                    {
                        "keys": sorted(batch),
                        "image": list(batch["image"].shape),
                        "obb_corners": list(batch["obb_corners"].shape),
                        "obb_valid": list(batch["obb_valid"].shape),
                    },
                    sort_keys=True,
                )
            )

    def test_manifest_forbidden_fields_are_rejected(self) -> None:
        forbidden_fields = [
            "mask",
            "mask_path",
            "label",
            "label_root",
            "gt",
            "ground_truth",
            "segmentation",
        ]
        with tempfile.TemporaryDirectory(prefix="gi_schema_") as temporary:
            for field in forbidden_fields:
                record = valid_record()
                record[field] = "forbidden"
                report = audit_manifest_records([record])
                self.assertEqual(report["status"], "blocked", field)
                path = Path(temporary) / f"{field}.jsonl"
                write_jsonl(path, [record])
                with self.assertRaises(ManifestValidationError, msg=field):
                    GIWeakDataset(path)

    def test_nested_forbidden_field_is_rejected(self) -> None:
        record = valid_record()
        record["annotation_provenance"]["text"]["mask_path"] = "hidden"
        report = audit_manifest_records([record])
        self.assertEqual(report["status"], "blocked")
        self.assertTrue(
            any("forbidden field" in issue for issue in report["samples"][0]["issues"])
        )

    def test_forbidden_image_path_component_is_rejected(self) -> None:
        for image_path in (
            "masks/case_a.png",
            "images/case_mask.png",
            "unlabelled_images/case_a.png",
            "GT/case_a.png",
            "ground_truth/case_a.png",
        ):
            record = valid_record(image_path=image_path)
            report = audit_manifest_records([record])
            self.assertEqual(report["status"], "blocked", image_path)

    def test_weak_constructor_has_no_pixel_target_parameters(self) -> None:
        parameters = set(inspect.signature(GIWeakDataset.__init__).parameters)
        forbidden = {"mask_root", "label_root", "ground_truth_path"}
        self.assertTrue(parameters.isdisjoint(forbidden))

    def test_eval_dataset_rejects_training_phase(self) -> None:
        with self.assertRaises(ValueError):
            GIEvalDataset("unused.jsonl", "unused", phase="train")

    def test_unknown_busi_style_text_provenance_is_blocked(self) -> None:
        record = valid_record()
        record["text"] = "A BUSI-style description whose source has not been audited."
        record["annotation_provenance"]["text"] = {
            "source": "unknown",
            "reference": "current-BUSI-workbook-unverified",
            "verified_pixel_annotation_independent": False,
            "derived_attributes": [],
        }
        report = audit_manifest_records([record])
        self.assertEqual(report["status"], "blocked")
        print("TEXT_PROVENANCE_AUDIT=" + json.dumps(report, sort_keys=True))


class TestOfflineOBBGenerator(unittest.TestCase):
    def test_multi_instance_generation_is_reproducible_and_obb_only(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gi_generator_") as temporary:
            root = Path(temporary)
            images = root / "images"
            pixel_annotations = root / "pixel_annotations"
            outputs = root / "outputs"
            images.mkdir()
            pixel_annotations.mkdir()

            canvas = np.zeros((80, 120, 3), dtype=np.uint8)
            canvas[..., 1] = 120
            Image.fromarray(canvas).save(images / "multi.png")
            annotation = np.zeros((80, 120), dtype=np.uint8)
            for rectangle in (
                ((30.0, 30.0), (24.0, 10.0), 25.0),
                ((85.0, 52.0), (18.0, 8.0), -35.0),
            ):
                points = cv2.boxPoints(rectangle).astype(np.int32)
                cv2.fillConvexPoly(annotation, points, 255)
            cv2.imwrite(str(pixel_annotations / "multi.png"), annotation)

            provenance = {
                "source": "template",
                "reference": "synthetic-generator-test-v1",
                "verified_pixel_annotation_independent": True,
                "derived_attributes": ["class"],
            }
            first_path = outputs / "first.jsonl"
            second_path = outputs / "second.jsonl"
            first = generate_manifest(
                images,
                pixel_annotations,
                first_path,
                "train",
                split_frozen=True,
                path_root=root,
                text_template="Synthetic lesion sample {sample_id}",
                fallback_text_provenance=provenance,
                seed=137,
            )
            second = generate_manifest(
                images,
                pixel_annotations,
                second_path,
                "train",
                split_frozen=True,
                path_root=root,
                text_template="Synthetic lesion sample {sample_id}",
                fallback_text_provenance=provenance,
                seed=137,
            )

            self.assertEqual(first, second)
            self.assertEqual(first_path.read_bytes(), second_path.read_bytes())
            self.assertEqual(set(first[0]), ALLOWED_FIELDS)
            self.assertEqual(len(first[0]["obb_corners"]), 2)
            self.assertEqual(first[0]["original_width"], 120)
            self.assertEqual(first[0]["original_height"], 80)
            self.assertEqual(first[0]["annotation_provenance"]["obb"]["status"], "ok")
            self.assertEqual(
                sorted(path.name for path in outputs.iterdir()),
                ["first.jsonl", "second.jsonl"],
            )

    def test_generator_records_empty_and_missing_sources(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gi_generator_status_") as temporary:
            root = Path(temporary)
            images = root / "images"
            pixel_annotations = root / "pixel_annotations"
            images.mkdir()
            pixel_annotations.mkdir()
            blank = np.zeros((32, 40, 3), dtype=np.uint8)
            Image.fromarray(blank).save(images / "empty.png")
            Image.fromarray(blank).save(images / "missing.png")
            cv2.imwrite(str(pixel_annotations / "empty.png"), np.zeros((32, 40), np.uint8))
            records = generate_manifest(
                images,
                pixel_annotations,
                root / "status.json",
                "train",
                split_frozen=True,
                path_root=root,
                text_template="Synthetic {sample_id}",
                fallback_text_provenance={
                    "source": "template",
                    "reference": "synthetic-status-test-v1",
                    "verified_pixel_annotation_independent": True,
                    "derived_attributes": ["class"],
                },
            )
            by_id = {record["sample_id"]: record for record in records}
            self.assertEqual(by_id["empty"]["annotation_provenance"]["obb"]["status"], "empty")
            self.assertEqual(by_id["empty"]["obb_corners"], [])
            self.assertEqual(by_id["missing"]["annotation_provenance"]["obb"]["status"], "failed")
            self.assertIn(
                "source_annotation_missing",
                by_id["missing"]["annotation_provenance"]["obb"]["issues"],
            )


if __name__ == "__main__":
    unittest.main()
