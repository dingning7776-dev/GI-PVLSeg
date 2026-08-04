"""Generate split-specific OBB-only weak manifests from pixel annotations.

This is the only GI-PVLSeg training-data module allowed to open pixel-level
annotations. It does not copy them or create any other prompt type.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

try:
    from .audit_gi_manifest import ALLOWED_FIELDS
except ImportError:  # direct script execution
    from audit_gi_manifest import ALLOWED_FIELDS


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        if path.suffix.lower() == ".jsonl":
            return [json.loads(line) for line in handle if line.strip()]
        payload = json.load(handle)
        return payload if isinstance(payload, list) else [payload]


def load_text_records(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    records = _load_json_records(path)
    result: dict[str, dict[str, Any]] = {}
    for record in records:
        sample_id = record.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError("Every text record requires sample_id")
        if sample_id in result:
            raise ValueError(f"Duplicate text record: {sample_id}")
        result[sample_id] = record
    return result


def _find_source_annotation(directory: Path, sample_id: str) -> Path | None:
    for extension in IMAGE_EXTENSIONS:
        candidate = directory / f"{sample_id}{extension}"
        if candidate.is_file():
            return candidate
    return None


def _manifest_image_path(image_path: Path, path_root: Path | None) -> str:
    resolved = image_path.resolve()
    if path_root is None:
        return resolved.as_posix()
    try:
        return resolved.relative_to(path_root.resolve()).as_posix()
    except ValueError as error:
        raise ValueError(f"Image {resolved} is outside path root {path_root}") from error


def _text_and_provenance(
    sample_id: str,
    text_records: Mapping[str, Mapping[str, Any]],
    text_template: str | None,
    fallback_provenance: Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    record = text_records.get(sample_id)
    if record is None:
        text = text_template.format(sample_id=sample_id) if text_template is not None else ""
        return text, dict(fallback_provenance)
    text = record.get("text", "")
    provenance = record.get("provenance", {})
    if not isinstance(provenance, Mapping):
        raise ValueError(f"Text provenance must be an object for {sample_id}")
    return str(text), dict(provenance)


def _extract_obbs(
    binary_annotation: np.ndarray,
    minimum_contour_area: float,
    minimum_side: float,
) -> tuple[list[list[list[float]]], int, list[str]]:
    contours = cv2.findContours(
        binary_annotation, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    contours = sorted(contours, key=lambda contour: cv2.boundingRect(contour)[:2])
    instances: list[list[list[float]]] = []
    issues: list[str] = []
    for contour_index, contour in enumerate(contours):
        area = float(cv2.contourArea(contour))
        if area < minimum_contour_area:
            issues.append(f"contour_{contour_index}:area_below_threshold")
            continue
        (_, _), (width, height), _ = cv2.minAreaRect(contour)
        if width <= minimum_side or height <= minimum_side:
            issues.append(f"contour_{contour_index}:degenerate_instance")
            continue
        corners = cv2.boxPoints(cv2.minAreaRect(contour)).astype(np.float64)
        instances.append(corners.tolist())
    return instances, len(contours), issues


def generate_manifest(
    images_dir: Path,
    pixel_annotations_dir: Path,
    output_manifest: Path,
    split: str,
    *,
    split_frozen: bool,
    path_root: Path | None = None,
    text_records_path: Path | None = None,
    text_template: str | None = None,
    fallback_text_provenance: Mapping[str, Any] | None = None,
    seed: int = 137,
    minimum_contour_area: float = 1.0,
    minimum_side: float = 1e-3,
    restrict_to_text_records: bool = False,
    preserve_text_record_order: bool = False,
) -> list[dict[str, Any]]:
    if not split_frozen:
        raise ValueError("Refusing generation before the data split is confirmed frozen")
    random.seed(seed)
    np.random.default_rng(seed)  # fixes future perturbation extensions without changing v1 output
    fallback_text_provenance = dict(
        fallback_text_provenance
        or {
            "source": "unknown",
            "reference": "not-provided",
            "verified_pixel_annotation_independent": False,
            "derived_attributes": [],
        }
    )
    text_records = load_text_records(text_records_path)
    if restrict_to_text_records and not text_records:
        raise ValueError("restrict_to_text_records requires non-empty text records")
    available_image_paths = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        and (not restrict_to_text_records or path.stem in text_records)
    )
    if preserve_text_record_order:
        if not restrict_to_text_records:
            raise ValueError(
                "preserve_text_record_order requires restrict_to_text_records"
            )
        paths_by_stem: dict[str, Path] = {}
        for path in available_image_paths:
            if path.stem in paths_by_stem:
                raise ValueError(f"Multiple image files for sample_id {path.stem}")
            paths_by_stem[path.stem] = path
        image_paths = [
            paths_by_stem[sample_id]
            for sample_id in text_records
            if sample_id in paths_by_stem
        ]
    else:
        image_paths = available_image_paths
    if restrict_to_text_records:
        found = {path.stem for path in image_paths}
        missing = sorted(set(text_records) - found)
        if missing:
            raise FileNotFoundError(f"Fixed split images are missing: {missing}")
    records: list[dict[str, Any]] = []

    for image_path in image_paths:
        sample_id = image_path.stem
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        text, text_provenance = _text_and_provenance(
            sample_id, text_records, text_template, fallback_text_provenance
        )
        text_record = text_records.get(sample_id, {})
        declared_status = text_record.get("sample_status")
        status_provenance = text_record.get("status_provenance")
        if declared_status is not None and declared_status not in {
            "positive_with_obb",
            "confirmed_normal",
            "missing_or_unknown",
            "invalid_annotation",
        }:
            raise ValueError(f"Invalid sample_status for {sample_id}: {declared_status!r}")
        source_path = (
            None
            if declared_status == "confirmed_normal"
            else _find_source_annotation(pixel_annotations_dir, sample_id)
        )
        issues: list[str] = []
        instances: list[list[list[float]]] = []
        contours_found = 0
        source_digest: str | None = None
        status = "failed"

        if image is None:
            original_height, original_width = 0, 0
            issues.append("image_read_failed")
        else:
            original_height, original_width = image.shape[:2]
            if declared_status == "confirmed_normal":
                status = "not_applicable"
            elif source_path is None:
                issues.append("source_annotation_missing")
            else:
                source_digest = sha256_file(source_path)
                annotation = cv2.imread(str(source_path), cv2.IMREAD_GRAYSCALE)
                if annotation is None:
                    issues.append("source_annotation_read_failed")
                else:
                    if annotation.shape != (original_height, original_width):
                        issues.append("source_annotation_size_mismatch")
                        annotation = cv2.resize(
                            annotation,
                            (original_width, original_height),
                            interpolation=cv2.INTER_NEAREST,
                        )
                    binary = np.asarray(annotation > 0, dtype=np.uint8)
                    instances, contours_found, contour_issues = _extract_obbs(
                        binary, minimum_contour_area, minimum_side
                    )
                    issues.extend(contour_issues)
                    if contours_found == 0:
                        status = "empty"
                    elif instances and not issues:
                        status = "ok"
                    elif instances:
                        status = "partial"
                    else:
                        status = "failed"

        if declared_status == "positive_with_obb" and status != "ok":
            sample_status = "invalid_annotation"
        elif declared_status is not None:
            sample_status = declared_status
        elif status in {"ok", "partial"}:
            sample_status = "positive_with_obb"
        elif status in {"failed", "degenerate", "invalid"}:
            sample_status = "invalid_annotation"
        else:
            sample_status = "missing_or_unknown"

        record = {
            "sample_id": sample_id,
            "image_path": _manifest_image_path(image_path, path_root),
            "text": text,
            "obb_corners": instances,
            "original_width": int(original_width),
            "original_height": int(original_height),
            "split": split,
            "annotation_provenance": {
                "sample_status": sample_status,
                "status": status_provenance,
                "obb": {
                    "source": "simulated_from_pixel_annotation",
                    "generator": "tools/generate_simulated_obb.py",
                    "version": 1,
                    "seed": int(seed),
                    "split_frozen": True,
                    "source_sha256": source_digest,
                    "status": status,
                    "contours_found": int(contours_found),
                    "instances_emitted": len(instances),
                    "issues": issues,
                },
                "text": text_provenance,
            },
        }
        if set(record) != ALLOWED_FIELDS:
            raise AssertionError("Generator emitted fields outside the strict manifest schema")
        records.append(record)

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with output_manifest.open("w", encoding="utf-8") as handle:
        if output_manifest.suffix.lower() == ".jsonl":
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        elif output_manifest.suffix.lower() == ".json":
            json.dump(records, handle, indent=2, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
        else:
            raise ValueError("Output manifest must use .json or .jsonl")
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--pixel-annotations-dir", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), required=True)
    parser.add_argument("--confirm-split-frozen", action="store_true")
    parser.add_argument("--path-root", type=Path)
    parser.add_argument("--text-records", type=Path)
    parser.add_argument("--text-template")
    parser.add_argument(
        "--text-source", choices=("clinical", "image-only", "obb", "template", "unknown"), default="unknown"
    )
    parser.add_argument("--text-reference", default="not-provided")
    parser.add_argument("--verify-text-pixel-annotation-independent", action="store_true")
    parser.add_argument("--derived-attribute", action="append", default=[])
    parser.add_argument("--seed", type=int, default=137)
    parser.add_argument("--minimum-contour-area", type=float, default=1.0)
    parser.add_argument("--minimum-side", type=float, default=1e-3)
    parser.add_argument("--restrict-to-text-records", action="store_true")
    parser.add_argument("--preserve-text-record-order", action="store_true")
    args = parser.parse_args()

    fallback_provenance = {
        "source": args.text_source,
        "reference": args.text_reference,
        "verified_pixel_annotation_independent": args.verify_text_pixel_annotation_independent,
        "derived_attributes": args.derived_attribute,
    }
    generate_manifest(
        args.images_dir,
        args.pixel_annotations_dir,
        args.output_manifest,
        args.split,
        split_frozen=args.confirm_split_frozen,
        path_root=args.path_root,
        text_records_path=args.text_records,
        text_template=args.text_template,
        fallback_text_provenance=fallback_provenance,
        seed=args.seed,
        minimum_contour_area=args.minimum_contour_area,
        minimum_side=args.minimum_side,
        restrict_to_text_records=args.restrict_to_text_records,
        preserve_text_record_order=args.preserve_text_record_order,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
