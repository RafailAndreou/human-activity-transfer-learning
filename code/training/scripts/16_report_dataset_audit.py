"""Export a concise, portable summary of the local dataset audit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(audit: dict, split_summary: dict) -> dict:
    classes = {int(key): int(value) for key, value in audit["class_counts"].items()}
    minimum = min(classes, key=classes.get)
    maximum = max(classes, key=classes.get)
    cameras = {
        name: {
            key: int(info[key])
            for key in ("files", "frames", "one_person", "two_people")
        }
        for name, info in audit["cameras"].items()
    }
    one_person = sum(info["one_person"] for info in cameras.values())
    two_people = sum(info["two_people"] for info in cameras.values())
    return {
        "scope": "Local converted PKU skeleton CSV collection and recording-disjoint manifests.",
        "raw_collection": {
            "files": int(audit["total_files"]),
            "frames": int(audit["total_frames"]),
            "mean_frames_per_clip": audit["total_frames"] / audit["total_files"],
            "recordings": int(audit["recording_count"]),
            "classes": len(classes),
            "structural_or_numeric_errors": len(audit["errors"]),
            "one_person_clips": one_person,
            "two_person_clips": two_people,
            "least_frequent_class": {"class_id": minimum, "samples": classes[minimum]},
            "most_frequent_class": {"class_id": maximum, "samples": classes[maximum]},
            "cameras": cameras,
        },
        "splits": {
            name: {
                "samples": int(info["samples"]),
                "recordings": int(info["recordings"]),
                "camera_counts": {key: int(value) for key, value in info["cameras"].items()},
                "represented_classes": len(info["classes"]),
            }
            for name, info in split_summary.items()
        },
        "verified_in_separate_input_audit": [
            "unique sample IDs within each split",
            "no sample or recording overlap between splits",
            "class IDs 1-51 and consistent zero-based indices",
            "all expected XYZ images present",
        ],
        "limitations": [
            "Counts describe the local converted collection, not a fresh extraction from original videos.",
            "Recording-disjoint does not prove subject-disjoint or official cross-view evaluation.",
            "Structural validation does not measure pose-estimation noise or label correctness.",
            "Camera filename equality is not used as a synchronization check because segment IDs differ by view.",
        ],
    }


def markdown(summary: dict) -> str:
    raw = summary["raw_collection"]
    fmt = lambda value: f"{value:,}".replace(",", ".")
    lines = [
        "# Συνοπτικός έλεγχος τοπικού συνόλου",
        "",
        "| Μέγεθος | Τιμή |",
        "|---|---:|",
        f"| Αποσπάσματα | {fmt(raw['files'])} |",
        f"| Χρονικά βήματα | {fmt(raw['frames'])} |",
        f"| Αρχικές καταγραφές | {raw['recordings']} |",
        f"| Κατηγορίες | {raw['classes']} |",
        f"| Αποσπάσματα ενός ατόμου | {fmt(raw['one_person_clips'])} |",
        f"| Αποσπάσματα δύο ατόμων | {fmt(raw['two_person_clips'])} |",
        f"| Δομικά/αριθμητικά σφάλματα | {raw['structural_or_numeric_errors']} |",
        "",
        "| Split | Δείγματα | Καταγραφές | Κατηγορίες |",
        "|---|---:|---:|---:|",
    ]
    for name, info in summary["splits"].items():
        lines.append(
            f"| {name} | {fmt(info['samples'])} | {info['recordings']} | "
            f"{info['represented_classes']} |")
    lines.extend([
        "",
        "Οι αριθμοί αφορούν την τοπική μετατροπή. Ο διαχωρισμός είναι "
        "recording-disjoint και δεν παρουσιάζεται ως official cross-subject ή cross-view.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=ROOT / "reports" / "audit.json")
    parser.add_argument("--splits", type=Path,
                        default=ROOT / "reports" / "split_summary.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    summary = summarize(audit, splits)
    summary["source_sha256"] = {
        "audit.json": sha256(args.audit),
        "split_summary.json": sha256(args.splits),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "dataset_audit_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "DATASET_AUDIT_SUMMARY.md").write_text(
        markdown(summary), encoding="utf-8")
    print(json.dumps({
        "files": summary["raw_collection"]["files"],
        "errors": summary["raw_collection"]["structural_or_numeric_errors"],
        "splits": {name: info["samples"] for name, info in summary["splits"].items()},
    }, indent=2))


if __name__ == "__main__":
    main()
