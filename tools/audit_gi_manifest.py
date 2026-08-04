"""Audit GI-PVLSeg weak manifests without accessing pixel annotations."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


ALLOWED_FIELDS = frozenset(
    {
        "sample_id",
        "image_path",
        "text",
        "obb_corners",
        "original_width",
        "original_height",
        "split",
        "annotation_provenance",
    }
)
ALLOWED_TEXT_SOURCES = frozenset({"clinical", "image-only", "obb", "template"})
ALLOWED_SAMPLE_STATUSES = frozenset(
    {"positive_with_obb", "confirmed_normal", "missing_or_unknown", "invalid_annotation"}
)
ALLOWED_SPLITS = frozenset({"train", "validation", "val", "test"})
OBB_TEXT_ATTRIBUTES = frozenset({"class", "location", "extent", "orientation"})
TEMPLATE_TEXT_ATTRIBUTES = frozenset({"class"})
PROHIBITED_PIXEL_DERIVED_ATTRIBUTES = frozenset(
    {"shape", "boundary", "area", "count", "number", "quantity", "instance_count"}
)
FORBIDDEN_COLLAPSED_KEYS = frozenset(
    {
        "mask",
        "maskpath",
        "maskroot",
        "label",
        "labelpath",
        "labelroot",
        "gt",
        "gtpath",
        "gtroot",
        "groundtruth",
        "groundtruthpath",
        "groundtruthroot",
        "segmentation",
        "segmentationpath",
    }
)
FORBIDDEN_PATH_COMPONENTS = frozenset(
    {"label", "labels", "mask", "masks", "gt", "ground_truth", "ground-truth"}
)
ALLOWED_NON_PIXEL_LABEL_KEYS = frozenset(
    {"source_split_label", "experiment_label"}
)


class ManifestValidationError(ValueError):
    """Raised when a weak manifest violates the strict schema."""


def _collapsed(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def _is_forbidden_key(key: str) -> bool:
    if key in ALLOWED_NON_PIXEL_LABEL_KEYS:
        return False
    value = _collapsed(key)
    if value in FORBIDDEN_COLLAPSED_KEYS:
        return True
    if any(token in value for token in ("mask", "label", "groundtruth", "segmentation")):
        return True
    return value == "gt" or value.startswith(("gtpath", "gtroot", "gtfile"))


def _walk_keys(value: Any, prefix: str = "") -> Iterable[tuple[str, str]]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_text = str(key)
            location = f"{prefix}.{key_text}" if prefix else key_text
            yield location, key_text
            yield from _walk_keys(child, location)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, child in enumerate(value):
            yield from _walk_keys(child, f"{prefix}[{index}]")


def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    manifest_path = Path(path)
    with open(manifest_path, "r", encoding="utf-8") as handle:
        if manifest_path.suffix.lower() == ".jsonl":
            records = [json.loads(line) for line in handle if line.strip()]
        elif manifest_path.suffix.lower() == ".json":
            payload = json.load(handle)
            records = payload if isinstance(payload, list) else [payload]
        else:
            raise ManifestValidationError("Manifest must use .json or .jsonl")
    if not all(isinstance(record, dict) for record in records):
        raise ManifestValidationError("Every manifest record must be a JSON object")
    return records


def _path_has_forbidden_component(path_value: str) -> bool:
    components = [part.lower() for part in re.split(r"[\\/]", path_value) if part]
    return any(
        component in FORBIDDEN_PATH_COMPONENTS
        or "mask" in component
        or "label" in component
        or "ground_truth" in component
        or "groundtruth" in component
        for component in components
    )


def _validate_obbs(value: Any) -> list[str]:
    issues: list[str] = []
    if not isinstance(value, list):
        return ["obb_corners must be a list"]
    for instance_index, instance in enumerate(value):
        if not isinstance(instance, list) or len(instance) != 4:
            issues.append(f"obb_corners[{instance_index}] must contain exactly four points")
            continue
        for point_index, point in enumerate(instance):
            if not isinstance(point, list) or len(point) != 2:
                issues.append(
                    f"obb_corners[{instance_index}][{point_index}] must be [x, y]"
                )
                continue
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in point):
                issues.append(
                    f"obb_corners[{instance_index}][{point_index}] must be finite numeric"
                )
    return issues


def _audit_text_provenance(record: Mapping[str, Any]) -> list[str]:
    issues: list[str] = []
    text = record.get("text")
    if not isinstance(text, str) or not text.strip():
        issues.append("text is empty")

    provenance = record.get("annotation_provenance")
    if not isinstance(provenance, Mapping):
        return issues + ["annotation_provenance is missing"]
    text_provenance = provenance.get("text")
    if not isinstance(text_provenance, Mapping):
        return issues + ["text provenance is missing"]

    source = text_provenance.get("source")
    if source not in ALLOWED_TEXT_SOURCES:
        issues.append(f"text provenance source is blocked: {source!r}")
    reference = text_provenance.get("reference")
    if not isinstance(reference, str) or not reference.strip():
        issues.append("text provenance reference is missing")
    if text_provenance.get("verified_pixel_annotation_independent") is not True:
        issues.append("text is not verified independent of pixel annotations")

    attributes = text_provenance.get("derived_attributes", [])
    if not isinstance(attributes, list) or not all(isinstance(item, str) for item in attributes):
        issues.append("text derived_attributes must be a list of strings")
        return issues
    normalized_attributes = {_collapsed(item) for item in attributes}
    prohibited = {
        item for item in PROHIBITED_PIXEL_DERIVED_ATTRIBUTES if _collapsed(item) in normalized_attributes
    }
    if prohibited and source in {"obb", "template"}:
        issues.append(
            "text provenance declares prohibited fine-grained attributes: "
            + ", ".join(sorted(prohibited))
        )
    if source == "obb" and not set(attributes).issubset(OBB_TEXT_ATTRIBUTES):
        issues.append("OBB-derived text may use only class/location/extent/orientation")
    if source == "template" and not set(attributes).issubset(TEMPLATE_TEXT_ATTRIBUTES):
        issues.append("template text may declare only class as a derived attribute")
    return issues


def audit_manifest_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    sample_reports: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for index, record in enumerate(records):
        sample_id = record.get("sample_id", f"<record-{index}>")
        issues: list[str] = []
        keys = set(record)
        missing = ALLOWED_FIELDS - keys
        extra = keys - ALLOWED_FIELDS
        if missing:
            issues.append("missing fields: " + ", ".join(sorted(missing)))
        if extra:
            issues.append("unexpected fields: " + ", ".join(sorted(extra)))
        for location, key in _walk_keys(record):
            if _is_forbidden_key(key):
                issues.append(f"forbidden field at {location}")

        if not isinstance(sample_id, str) or not sample_id.strip():
            issues.append("sample_id is empty")
        elif sample_id in seen_ids:
            issues.append("duplicate sample_id")
        else:
            seen_ids.add(sample_id)

        image_path = record.get("image_path")
        if not isinstance(image_path, str) or not image_path.strip():
            issues.append("image_path is empty")
        elif _path_has_forbidden_component(image_path):
            issues.append("image_path contains a forbidden training-path component")

        for dimension_name in ("original_width", "original_height"):
            dimension = record.get(dimension_name)
            if not isinstance(dimension, int) or dimension <= 0:
                issues.append(f"{dimension_name} must be a positive integer")
        if record.get("split") not in ALLOWED_SPLITS:
            issues.append(f"invalid split: {record.get('split')!r}")
        issues.extend(_validate_obbs(record.get("obb_corners")))
        issues.extend(_audit_text_provenance(record))

        provenance = record.get("annotation_provenance")
        if isinstance(provenance, Mapping):
            sample_status = provenance.get("sample_status")
            if sample_status not in ALLOWED_SAMPLE_STATUSES:
                issues.append(f"invalid sample_status: {sample_status!r}")
            if (
                sample_status == "positive_with_obb"
                and record.get("split") == "train"
                and not record.get("obb_corners")
            ):
                issues.append("positive_with_obb requires at least one OBB")
            if sample_status == "confirmed_normal" and record.get("obb_corners"):
                issues.append("confirmed_normal must not contain an OBB")
            status_provenance = provenance.get("status")
            if not isinstance(status_provenance, Mapping):
                issues.append("sample status provenance is missing")
            elif status_provenance.get("verified_image_level") is not True:
                issues.append("sample status is not verified at image level")
            obb_provenance = provenance.get("obb")
            if not isinstance(obb_provenance, Mapping):
                issues.append("OBB provenance is missing")
            else:
                if obb_provenance.get("split_frozen") is not True:
                    issues.append("OBB provenance does not confirm a frozen split")
                if (
                    obb_provenance.get("status") in {"failed", "partial"}
                    and sample_status != "invalid_annotation"
                ):
                    issues.append(f"OBB generation status is {obb_provenance.get('status')}")

        sample_reports.append(
            {
                "sample_id": sample_id,
                "status": "blocked" if issues else "passed",
                "issues": sorted(set(issues)),
            }
        )

    blocked = [item for item in sample_reports if item["status"] == "blocked"]
    return {
        "status": "blocked" if blocked else "passed",
        "sample_count": len(records),
        "passed_count": len(records) - len(blocked),
        "blocked_count": len(blocked),
        "allowed_text_sources": sorted(ALLOWED_TEXT_SOURCES),
        "samples": sample_reports,
    }


def validate_manifest(path: str | Path) -> list[dict[str, Any]]:
    records = load_manifest(path)
    report = audit_manifest_records(records)
    if report["status"] != "passed":
        raise ManifestValidationError(json.dumps(report, indent=2, ensure_ascii=False))
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    records = load_manifest(args.manifest)
    report = audit_manifest_records(records)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    print(rendered)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
