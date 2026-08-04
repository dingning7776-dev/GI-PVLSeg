"""Run the zero-pixel-target access audit for all BUSI percentage manifests."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.audit_real_weak_access import audit_epoch
from tools.prepare_busi_stage7 import sha256_file, write_json


EXPERIMENT_LABELS = ("2.5pct", "5pct", "10pct", "20pct")


def audit_all(root: Path) -> dict[str, object]:
    experiments: dict[str, object] = {}
    for experiment_label in EXPERIMENT_LABELS:
        manifest = root / experiment_label / "train" / "weak_train.jsonl"
        report = audit_epoch(manifest)
        report_path = root / experiment_label / "audit" / "weak_access_audit.json"
        write_json(report_path, report)
        experiments[experiment_label] = {
            "status": report["status"],
            "manifest_sha256": sha256_file(manifest),
            "sample_count": report["sample_count"],
            "unique_sample_count": report["unique_sample_count"],
            "access_count": report["access_count"],
            "forbidden_access_count": report["forbidden_access_count"],
            "batch_keys": report["batch_keys"],
            "report_path": report_path.resolve().as_posix(),
            "report_sha256": sha256_file(report_path),
        }
    combined = {"status": "passed", "experiments": experiments}
    if any(
        report["status"] != "passed" or report["forbidden_access_count"] != 0
        for report in experiments.values()
    ):
        combined["status"] = "blocked"
    write_json(root / "weak_access_audit.json", combined)
    return combined


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    report = audit_all(args.root)
    print("GI_BUSI_PERCENTAGE_WEAK_ACCESS=" + json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
