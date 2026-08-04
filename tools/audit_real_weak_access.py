"""Traverse a real weak-training epoch and fail on every pixel-target access."""

from __future__ import annotations

import argparse
import builtins
import json
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import cv2
from PIL import Image
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.gi_weak_dataset import GIWeakDataset  # noqa: E402


FORBIDDEN_COMPONENTS = {"label", "labels", "mask", "masks", "ground_truth", "gt"}


def _audit_path(path_like: object, api: str, access_log: list[dict[str, str]]) -> None:
    if isinstance(path_like, int):
        return
    text = str(path_like)
    components = [part.lower() for part in text.replace("\\", "/").split("/") if part]
    if any(
        component in FORBIDDEN_COMPONENTS
        or "label" in component
        or "mask" in component
        or "ground_truth" in component
        or "groundtruth" in component
        for component in components
    ):
        raise AssertionError(f"forbidden training path via {api}: {text}")
    access_log.append({"api": api, "path": str(Path(text).resolve())})


def audit_epoch(manifest: str | Path) -> dict[str, object]:
    access_log: list[dict[str, str]] = []
    original_open = builtins.open
    original_cv2_imread = cv2.imread
    original_pil_open = Image.open

    def audited_open(file, *args, **kwargs):
        _audit_path(file, "open", access_log)
        return original_open(file, *args, **kwargs)

    def audited_cv2_imread(filename, *args, **kwargs):
        _audit_path(filename, "cv2.imread", access_log)
        return original_cv2_imread(filename, *args, **kwargs)

    def audited_pil_open(fp, *args, **kwargs):
        _audit_path(fp, "PIL.Image.open", access_log)
        return original_pil_open(fp, *args, **kwargs)

    sample_ids: list[str] = []
    status_counts: Counter[int] = Counter()
    first_shapes: dict[str, list[int]] | None = None
    with (
        patch("builtins.open", side_effect=audited_open),
        patch("cv2.imread", side_effect=audited_cv2_imread),
        patch("PIL.Image.open", side_effect=audited_pil_open),
    ):
        dataset = GIWeakDataset(manifest)
        loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            collate_fn=GIWeakDataset.collate_fn,
        )
        for batch in loader:
            forbidden_keys = {"ground_truth_mask", "mask", "label", "gt"} & set(batch)
            if forbidden_keys:
                raise AssertionError(f"weak batch contains forbidden keys: {forbidden_keys}")
            sample_ids.extend(batch["sample_id"])
            status_counts.update(int(value) for value in batch["sample_status"].tolist())
            if first_shapes is None:
                first_shapes = {
                    "image": list(batch["image"].shape),
                    "obb_corners": list(batch["obb_corners"].shape),
                    "obb_valid": list(batch["obb_valid"].shape),
                    "sample_status": list(batch["sample_status"].shape),
                }
    return {
        "status": "passed",
        "sample_count": len(sample_ids),
        "unique_sample_count": len(set(sample_ids)),
        "status_enum_counts": {str(key): value for key, value in sorted(status_counts.items())},
        "batch_keys": sorted(batch),
        "first_batch_shapes": first_shapes,
        "access_count": len(access_log),
        "access_log": access_log,
        "forbidden_access_count": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = audit_epoch(args.manifest)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("GI_REAL_WEAK_ACCESS=" + json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
