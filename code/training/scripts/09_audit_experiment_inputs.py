"""Audit existing experiment inputs without regenerating data or running inference."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


TRAINING_ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(root: Path) -> dict:
    splits = {}
    groups = {}
    samples = {}
    issues = []
    for split in ("train", "validation", "test"):
        manifest = root / "manifests" / f"{split}.csv"
        with manifest.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        ids = [row["sample_id"] for row in rows]
        groups[split] = {row["recording_id"] for row in rows}
        samples[split] = set(ids)
        if not rows or len(samples[split]) != len(rows):
            issues.append(f"{split}: empty manifest or duplicate sample IDs")
        invalid = [row["sample_id"] for row in rows
                   if not 1 <= int(row["class_id"]) <= 51
                   or int(row["class_index"]) != int(row["class_id"]) - 1]
        missing = [row["sample_id"] for row in rows
                   if not (root / "generated" / "skeleton_images" / split
                           / row["camera"] / f"{row['sample_id']}.png").is_file()]
        if invalid:
            issues.append(f"{split}: {len(invalid)} inconsistent labels")
        if missing:
            issues.append(f"{split}: {len(missing)} missing generated images")
        splits[split] = {
            "samples": len(rows), "recordings": len(groups[split]),
            "class_ids": sorted({int(row["class_id"]) for row in rows}),
            "cameras": sorted({row["camera"] for row in rows}),
            "manifest_sha256": sha256(manifest),
            "missing_images": missing, "invalid_labels": invalid,
        }
    for left, right in (("train", "validation"), ("train", "test"),
                        ("validation", "test")):
        if groups[left] & groups[right]:
            issues.append(f"Recording overlap: {left}/{right}")
        if samples[left] & samples[right]:
            issues.append(f"Sample overlap: {left}/{right}")
    history_path = root / "reports" / "training_history.csv"
    history = None
    if history_path.is_file():
        with history_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        if rows:
            best = max(rows, key=lambda row: float(row["validation_macro_f1"]))
            history = {"epochs_logged": len(rows), "best_validation_row": best,
                       "sha256": sha256(history_path),
                       "note": "Historical validation results, not test results."}
    normalization = root / "manifests" / "normalization.json"
    if not normalization.is_file():
        issues.append("Missing normalization.json")
    return {
        "schema_version": 1,
        "scope": "Existing manifests, image existence, normalization and historical logs; no test predictions.",
        "splits": splits, "issues": issues,
        "normalization_sha256": sha256(normalization) if normalization.is_file() else None,
        "historical_training": history,
        "limitations": ["Does not establish official subject/view protocols.",
                        "Does not decode images or audit raw CSV content.",
                        "Does not validate checkpoint provenance or accuracy."],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", type=Path, default=TRAINING_ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.training_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps({"issues": report["issues"], "output": str(args.output)},
                     ensure_ascii=False))
    if report["issues"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
