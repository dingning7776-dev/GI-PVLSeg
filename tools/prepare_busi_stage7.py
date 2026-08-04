"""Prepare frozen BUSI Stage-7 manifests with a fail-closed audit.

This tool reads image files and split metadata. Training pixel arrays are read
only inside ``tools.generate_simulated_obb.generate_manifest``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.audit_gi_manifest import ALLOWED_FIELDS, audit_manifest_records
from tools.generate_simulated_obb import generate_manifest


WORKBOOK_SPLITS = {
    "Train_text_10.xlsx": ("train", "Train_Folder"),
    "Val_text_10.xlsx": ("validation", "Val_Folder"),
    "Test_text_original.xlsx": ("test", "Test_Folder"),
}
TEXT_TEMPLATES = {
    "positive": "breast ultrasound lesion",
    "normal": "normal breast ultrasound",
}
CLASSES = {"benign", "malignant", "normal"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_names(names: list[str]) -> str:
    payload = "".join(f"{name}\n" for name in sorted(names)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def load_fixed_splits(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    result: dict[str, dict[str, Any]] = {}
    for workbook in payload.get("workbooks", []):
        name = workbook.get("workbook")
        if name not in WORKBOOK_SPLITS:
            continue
        split, folder = WORKBOOK_SPLITS[name]
        rows = workbook.get("values", [])
        if not rows or rows[0] != ["Image", "Description", "Ground Truth"]:
            raise RuntimeError(f"Unexpected fixed split schema: {name}")
        filenames = [str(row[0]) for row in rows[1:]]
        if len(filenames) != len(set(filenames)):
            raise RuntimeError(f"Duplicate filename in {name}")
        result[split] = {"folder": folder, "filenames": filenames, "workbook": name}
    if set(result) != {"train", "validation", "test"}:
        raise RuntimeError("Fixed Train/Val/Test lists are missing")
    return result


def category_for(filename: str) -> str:
    category = Path(filename).stem.rsplit("_", 1)[-1]
    if category not in CLASSES:
        raise RuntimeError(f"Unknown BUSI image-level category: {filename}")
    return category


def source_record(filename: str) -> dict[str, Any]:
    category = category_for(filename)
    normal = category == "normal"
    return {
        "sample_id": Path(filename).stem,
        "text": TEXT_TEMPLATES["normal" if normal else "positive"],
        "provenance": {
            "source": "template",
            "reference": "GI-PVLSeg Stage-7 approved image-level template v1",
            "verified_pixel_annotation_independent": True,
            "derived_attributes": ["class"],
        },
        "sample_status": "confirmed_normal" if normal else "positive_with_obb",
        "status_provenance": {
            "source": "official_busi_fixed_split_filename_category",
            "reference": filename,
            "verified_image_level": True,
            "not_inferred_from_empty_pixel_annotation": True,
        },
    }


def eval_record(image_path: Path, split: str) -> dict[str, Any]:
    source = source_record(image_path.name)
    with Image.open(image_path) as image:
        width, height = image.size
    record = {
        "sample_id": source["sample_id"],
        "image_path": image_path.resolve().as_posix(),
        "text": source["text"],
        "obb_corners": [],
        "original_width": int(width),
        "original_height": int(height),
        "split": split,
        "annotation_provenance": {
            "sample_status": source["sample_status"],
            "status": source["status_provenance"],
            "obb": {
                "source": "not_used_for_evaluation",
                "generator": None,
                "version": 1,
                "seed": 137,
                "split_frozen": True,
                "source_sha256": None,
                "status": "not_applicable",
                "contours_found": 0,
                "instances_emitted": 0,
                "issues": [],
            },
            "text": source["provenance"],
        },
    }
    if set(record) != ALLOWED_FIELDS:
        raise AssertionError("Eval manifest violated the eight-field schema")
    return record


def prepare(data_root: Path, split_json: Path, output_root: Path) -> dict[str, Any]:
    splits = load_fixed_splits(split_json)
    issues: list[str] = []
    name_sets = {key: set(value["filenames"]) for key, value in splits.items()}
    overlaps = {
        f"{left}_vs_{right}": sorted(name_sets[left] & name_sets[right])
        for index, left in enumerate(name_sets)
        for right in list(name_sets)[index + 1 :]
    }
    if any(overlaps.values()):
        issues.append("cross_split_filename_leakage")

    selected: dict[str, list[dict[str, Any]]] = {}
    image_digests: dict[str, list[tuple[str, str]]] = {}
    pairing: dict[str, Any] = {}
    for split, entry in splits.items():
        folder = data_root / entry["folder"]
        image_dir, target_dir = folder / "img", folder / "label"
        image_names = {path.name for path in image_dir.iterdir() if path.is_file()}
        target_names = {path.name for path in target_dir.iterdir() if path.is_file()}
        missing_images = sorted(name_sets[split] - image_names)
        missing_targets = sorted(name_sets[split] - target_names)
        if missing_images or missing_targets:
            issues.append(f"{split}_pairing_failure")
        pairing[split] = {
            "full_image_count": len(image_names),
            "full_target_count": len(target_names),
            "full_filename_sets_equal": image_names == target_names,
            "selected_missing_images": missing_images,
            "selected_missing_targets": missing_targets,
            "raw_multimask_suffix_count": sum(
                bool(re.search(r"_mask(?:_\d+)?\.[^.]+$", name, re.IGNORECASE))
                for name in target_names
            ),
            "preprocessed_one_target_per_image": image_names == target_names,
        }
        if image_names != target_names:
            issues.append(f"{split}_full_pairing_failure")
        selected[split] = [source_record(name) for name in entry["filenames"]]
        for name in entry["filenames"]:
            image_path = image_dir / name
            if image_path.is_file():
                image_digests.setdefault(sha256_file(image_path), []).append((split, name))

    duplicate_images = [values for values in image_digests.values() if len(values) > 1]
    if duplicate_images:
        issues.append("cross_split_image_sha256_leakage")
    preliminary = {
        "status": "blocked" if issues else "passed",
        "issues": issues,
        "source_split_json": split_json.resolve().as_posix(),
        "source_split_json_sha256": sha256_file(split_json),
        "split_counts": {key: len(value["filenames"]) for key, value in splits.items()},
        "split_filename_sha256": {
            key: sha256_names(value["filenames"]) for key, value in splits.items()
        },
        "class_counts": {
            key: dict(Counter(category_for(name) for name in value["filenames"]))
            for key, value in splits.items()
        },
        "filename_overlaps": overlaps,
        "duplicate_image_sha256_groups": duplicate_images,
        "pairing": pairing,
        "multimask_conclusion": (
            "The supplied official preprocessed archive contains one consolidated "
            "label filename per image and no raw _mask/_mask_N files."
        ),
    }
    write_json(output_root / "audit" / "pre_generation_audit.json", preliminary)
    if issues:
        raise RuntimeError(json.dumps(preliminary, indent=2))

    train_sources = output_root / "audit" / "train_source_records.json"
    write_json(train_sources, selected["train"])
    train_manifest = output_root / "train" / "weak_train.jsonl"
    train_records = generate_manifest(
        data_root / splits["train"]["folder"] / "img",
        data_root / splits["train"]["folder"] / "label",
        train_manifest,
        "train",
        split_frozen=True,
        text_records_path=train_sources,
        seed=137,
        restrict_to_text_records=True,
    )
    train_audit = audit_manifest_records(train_records)
    invalid = [
        record["sample_id"]
        for record in train_records
        if record["annotation_provenance"]["sample_status"]
        in {"missing_or_unknown", "invalid_annotation"}
    ]
    if train_audit["status"] != "passed":
        raise RuntimeError("Train manifest contains blocked annotations")

    manifest_paths = {"train": train_manifest}
    for split in ("validation", "test"):
        image_dir = data_root / splits[split]["folder"] / "img"
        records = [eval_record(image_dir / name, split) for name in splits[split]["filenames"]]
        report = audit_manifest_records(records)
        if report["status"] != "passed":
            raise RuntimeError(f"{split} eval manifest failed schema audit")
        path = output_root / "eval" / f"{split}.jsonl"
        write_jsonl(path, records)
        manifest_paths[split] = path

    status_counts = Counter(
        record["annotation_provenance"]["sample_status"] for record in train_records
    )
    obb_instances = sum(len(record["obb_corners"]) for record in train_records)
    final = dict(preliminary)
    final.update(
        status="passed",
        train_manifest_audit=train_audit,
        train_status_counts=dict(status_counts),
        train_ineligible_sample_ids=invalid,
        train_eligible_count=len(train_records) - len(invalid),
        train_obb_instance_count=obb_instances,
        manifests={
            key: {"path": path.resolve().as_posix(), "sha256": sha256_file(path)}
            for key, path in manifest_paths.items()
        },
        text_protocol=TEXT_TEMPLATES,
    )
    write_json(output_root / "audit" / "stage7_data_audit.json", final)
    return final


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-json", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    report = prepare(args.data_root, args.split_json, args.output_root)
    print("GI_BUSI_STAGE7_AUDIT=" + json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
