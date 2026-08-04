"""Audit frozen BUSI percentage aliases and prepare canonical GI manifests.

The source workbooks define membership and order. This tool never samples,
sorts, or reconstructs their members. Training pixel annotations are opened
only by ``tools.generate_simulated_obb.generate_manifest`` after every split
has passed the fail-closed audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import yaml
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.audit_gi_manifest import audit_manifest_records
from tools.generate_simulated_obb import generate_manifest
from tools.prepare_busi_stage7 import (
    category_for,
    eval_record,
    sha256_file,
    source_record,
    write_json,
    write_jsonl,
)


SPLIT_FOLDERS = {
    "train": "Train_Folder",
    "validation": "Val_Folder",
    "test": "Test_Folder",
}
EXPECTED_EXPERIMENT_LABELS = ("2.5pct", "5pct", "10pct", "20pct")
REQUIRED_ALIAS_KEYS = {
    "source_split_label",
    "experiment_label",
    "train_workbook",
    "val_workbook",
    "expected_counts",
}


def ordered_names_sha256(names: list[str]) -> str:
    payload = "".join(f"{name}\n" for name in names).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_alias_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping) or payload.get("dataset") != "BUSI":
        raise RuntimeError("Percentage alias config must declare dataset: BUSI")
    aliases = payload.get("aliases")
    if not isinstance(aliases, list) or len(aliases) != 4:
        raise RuntimeError("Exactly four BUSI percentage aliases are required")
    labels = []
    sources = []
    for alias in aliases:
        if not isinstance(alias, Mapping) or set(alias) != REQUIRED_ALIAS_KEYS:
            raise RuntimeError("Unexpected percentage alias schema")
        labels.append(str(alias["experiment_label"]))
        sources.append(str(alias["source_split_label"]))
        counts = alias["expected_counts"]
        if not isinstance(counts, Mapping) or set(counts) != {
            "train",
            "validation",
            "test",
        }:
            raise RuntimeError("Each alias requires Train/Validation/Test counts")
        if not all(isinstance(value, int) and value > 0 for value in counts.values()):
            raise RuntimeError("Expected split counts must be positive integers")
    if tuple(labels) != EXPECTED_EXPERIMENT_LABELS:
        raise RuntimeError("Experiment aliases must be 2.5pct/5pct/10pct/20pct")
    if len(set(sources)) != 4:
        raise RuntimeError("Source split labels must be unique")
    return dict(payload)


def load_workbook_members(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Fixed split workbook is missing: {path}")
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        if len(workbook.worksheets) != 1:
            raise RuntimeError(f"Expected one worksheet in {path.name}")
        worksheet = workbook.worksheets[0]
        rows = list(worksheet.iter_rows(values_only=True))
    finally:
        workbook.close()
    if not rows or list(rows[0][:3]) != ["Image", "Description", "Ground Truth"]:
        raise RuntimeError(f"Unexpected fixed split schema: {path.name}")
    filenames: list[str] = []
    for row_index, row in enumerate(rows[1:], start=2):
        filename = row[0] if row else None
        if not isinstance(filename, str) or not filename.strip():
            raise RuntimeError(f"Missing image member at {path.name}:{row_index}")
        filenames.append(filename.strip())
    if len(filenames) != len(set(filenames)):
        raise RuntimeError(f"Duplicate filename in {path.name}")
    for filename in filenames:
        category_for(filename)
    return filenames


def alias_provenance(
    alias: Mapping[str, Any], source_manifest_sha256: str
) -> dict[str, Any]:
    counts = alias["expected_counts"]
    return {
        "source_split_label": str(alias["source_split_label"]),
        "experiment_label": str(alias["experiment_label"]),
        "train_count": int(counts["train"]),
        "val_count": int(counts["validation"]),
        "test_count": int(counts["test"]),
        "source_manifest_sha256": source_manifest_sha256,
    }


def attach_alias_provenance(
    records: list[dict[str, Any]],
    alias: Mapping[str, Any],
    source_manifest_sha256: str,
) -> None:
    metadata = alias_provenance(alias, source_manifest_sha256)
    for record in records:
        record["annotation_provenance"].update(metadata)


def audit_alias(
    *,
    alias: Mapping[str, Any],
    test_workbook: str,
    data_root: Path,
    workbook_dir: Path,
    output_root: Path,
    generate_manifests: bool = True,
) -> dict[str, Any]:
    experiment_label = str(alias["experiment_label"])
    experiment_root = output_root / experiment_label
    workbook_names = {
        "train": str(alias["train_workbook"]),
        "validation": str(alias["val_workbook"]),
        "test": test_workbook,
    }
    members = {
        split: load_workbook_members(workbook_dir / workbook_name)
        for split, workbook_name in workbook_names.items()
    }
    expected_counts = dict(alias["expected_counts"])
    actual_counts = {split: len(names) for split, names in members.items()}
    issues: list[str] = []
    if actual_counts != expected_counts:
        issues.append("split_count_mismatch")

    name_sets = {split: set(names) for split, names in members.items()}
    filename_overlaps = {
        f"{left}_vs_{right}": sorted(name_sets[left] & name_sets[right])
        for index, left in enumerate(SPLIT_FOLDERS)
        for right in list(SPLIT_FOLDERS)[index + 1 :]
    }
    if any(filename_overlaps.values()):
        issues.append("cross_split_filename_leakage")

    missing_files: dict[str, dict[str, list[str]]] = {}
    image_digests: dict[str, list[tuple[str, str]]] = {}
    for split, folder_name in SPLIT_FOLDERS.items():
        folder = data_root / folder_name
        image_dir = folder / "img"
        target_dir = folder / "label"
        missing_images = [name for name in members[split] if not (image_dir / name).is_file()]
        missing_targets = [name for name in members[split] if not (target_dir / name).is_file()]
        missing_files[split] = {
            "images": missing_images,
            "consolidated_targets": missing_targets,
        }
        if missing_images or missing_targets:
            issues.append(f"{split}_missing_files")
        for name in members[split]:
            image_path = image_dir / name
            if image_path.is_file():
                digest = sha256_file(image_path)
                image_digests.setdefault(digest, []).append((split, name))

    duplicate_image_sha256_groups = [
        occurrences
        for occurrences in image_digests.values()
        if len({split for split, _ in occurrences}) > 1
    ]
    if duplicate_image_sha256_groups:
        issues.append("cross_split_image_sha256_leakage")

    workbook_sha256 = {
        split: sha256_file(workbook_dir / workbook_names[split])
        for split in SPLIT_FOLDERS
    }
    source_snapshot = {
        "dataset": "BUSI",
        "source_split_label": str(alias["source_split_label"]),
        "experiment_label": experiment_label,
        "counts": actual_counts,
        "workbooks": {
            split: {
                "filename": workbook_names[split],
                "sha256": workbook_sha256[split],
                "ordered_member_sha256": ordered_names_sha256(members[split]),
                "ordered_members": members[split],
            }
            for split in SPLIT_FOLDERS
        },
    }
    source_snapshot_path = experiment_root / "audit" / "source_split_manifest.json"
    write_json(source_snapshot_path, source_snapshot)
    source_manifest_sha256 = sha256_file(source_snapshot_path)

    pre_generation = {
        "status": "blocked" if issues else "passed",
        "issues": sorted(set(issues)),
        "source_split_label": str(alias["source_split_label"]),
        "experiment_label": experiment_label,
        "expected_counts": expected_counts,
        "actual_counts": actual_counts,
        "source_manifest": {
            "path": source_snapshot_path.resolve().as_posix(),
            "sha256": source_manifest_sha256,
        },
        "workbook_sha256": workbook_sha256,
        "ordered_member_sha256": {
            split: ordered_names_sha256(names) for split, names in members.items()
        },
        "filename_overlaps": filename_overlaps,
        "duplicate_image_sha256_groups": duplicate_image_sha256_groups,
        "missing_files": missing_files,
    }
    write_json(experiment_root / "audit" / "pre_generation_audit.json", pre_generation)
    if issues:
        raise RuntimeError(json.dumps(pre_generation, indent=2))
    if not generate_manifests:
        return pre_generation

    train_sources = [source_record(name) for name in members["train"]]
    train_source_path = experiment_root / "audit" / "train_source_records.json"
    write_json(train_source_path, train_sources)
    train_manifest = experiment_root / "train" / "weak_train.jsonl"
    train_records = generate_manifest(
        data_root / SPLIT_FOLDERS["train"] / "img",
        data_root / SPLIT_FOLDERS["train"] / "label",
        train_manifest,
        "train",
        split_frozen=True,
        text_records_path=train_source_path,
        seed=137,
        restrict_to_text_records=True,
        preserve_text_record_order=True,
    )
    if [record["sample_id"] for record in train_records] != [
        Path(name).stem for name in members["train"]
    ]:
        raise RuntimeError("Train manifest order differs from frozen workbook order")
    attach_alias_provenance(train_records, alias, source_manifest_sha256)
    write_jsonl(train_manifest, train_records)

    manifests = {"train": train_manifest}
    manifest_records = {"train": train_records}
    for split in ("validation", "test"):
        image_dir = data_root / SPLIT_FOLDERS[split] / "img"
        records = [eval_record(image_dir / name, split) for name in members[split]]
        attach_alias_provenance(records, alias, source_manifest_sha256)
        if [record["sample_id"] for record in records] != [
            Path(name).stem for name in members[split]
        ]:
            raise RuntimeError(f"{split} manifest order differs from workbook order")
        manifest_path = experiment_root / "eval" / f"{split}.jsonl"
        write_jsonl(manifest_path, records)
        manifests[split] = manifest_path
        manifest_records[split] = records

    manifest_audits = {
        split: audit_manifest_records(records)
        for split, records in manifest_records.items()
    }
    if any(report["status"] != "passed" for report in manifest_audits.values()):
        raise RuntimeError("Generated percentage manifest failed strict schema audit")

    status_counts = Counter(
        record["annotation_provenance"]["sample_status"] for record in train_records
    )
    report = dict(pre_generation)
    report.update(
        status="passed",
        manifest_audits=manifest_audits,
        train_status_counts=dict(status_counts),
        train_eligible_count=sum(
            record["annotation_provenance"]["sample_status"]
            in {"positive_with_obb", "confirmed_normal"}
            for record in train_records
        ),
        train_obb_instance_count=sum(len(record["obb_corners"]) for record in train_records),
        manifests={
            split: {
                "path": path.resolve().as_posix(),
                "sha256": sha256_file(path),
                "count": len(manifest_records[split]),
            }
            for split, path in manifests.items()
        },
        text_protocol={
            "positive": "breast ultrasound lesion",
            "normal": "normal breast ultrasound",
        },
    )
    write_json(experiment_root / "audit" / "percentage_audit.json", report)
    return report


def prepare_all(
    *,
    config_path: Path,
    data_root: Path,
    workbook_dir: Path,
    output_root: Path,
) -> dict[str, Any]:
    config = load_alias_config(config_path)
    # Fail closed before the OBB generator opens any training pixel annotation.
    for alias in config["aliases"]:
        audit_alias(
            alias=alias,
            test_workbook=str(config["test_workbook"]),
            data_root=data_root,
            workbook_dir=workbook_dir,
            output_root=output_root,
            generate_manifests=False,
        )
    reports = []
    for alias in config["aliases"]:
        reports.append(
            audit_alias(
                alias=alias,
                test_workbook=str(config["test_workbook"]),
                data_root=data_root,
                workbook_dir=workbook_dir,
                output_root=output_root,
            )
        )
    combined = {
        "status": "passed",
        "alias_config": {
            "path": config_path.resolve().as_posix(),
            "sha256": sha256_file(config_path),
        },
        "experiments": reports,
    }
    write_json(output_root / "percentage_alias_audit.json", combined)
    return combined


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--workbook-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    report = prepare_all(
        config_path=args.config,
        data_root=args.data_root,
        workbook_dir=args.workbook_dir,
        output_root=args.output_root,
    )
    summary = {
        experiment["experiment_label"]: {
            "source_split_label": experiment["source_split_label"],
            "counts": experiment["actual_counts"],
            "source_manifest_sha256": experiment["source_manifest"]["sha256"],
            "manifests": experiment["manifests"],
        }
        for experiment in report["experiments"]
    }
    print("GI_BUSI_PERCENTAGE_AUDIT=" + json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
