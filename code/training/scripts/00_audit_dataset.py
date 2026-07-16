from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ensure_output_dirs, load_config, resolve_path
from src.naming import parse_pku_name
from src.skeleton_io import load_skeleton, people_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit raw PKU skeleton CSV files")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--limit", type=int, help="Audit only N files per camera")
    args = parser.parse_args()
    config = load_config(args.config)
    ensure_output_dirs(config)
    csv_root = resolve_path(config, "pku_csv_root")
    report_dir = resolve_path(config, "report_dir")

    summary = {"cameras": {}, "errors": [], "class_counts": Counter(),
               "recording_ids": set(), "total_files": 0, "total_frames": 0}
    camera_names: dict[str, set[str]] = {}
    for camera in "LMR":
        folder = csv_root / f"actions{camera}"
        files = sorted(folder.glob("*.csv"))
        camera_names[camera] = {path.name for path in files}
        selected = files[:args.limit] if args.limit else files
        camera_info = {"files": len(files), "audited": len(selected), "frames": 0,
                       "one_person": 0, "two_people": 0}
        for number, path in enumerate(selected, 1):
            try:
                parsed = parse_pku_name(path)
                sequence = load_skeleton(path)
                count = people_count(sequence)
                camera_info["frames"] += len(sequence)
                camera_info["one_person" if count == 1 else "two_people"] += 1
                summary["class_counts"][str(parsed["class_id"])] += 1
                summary["recording_ids"].add(parsed["recording_id"])
                summary["total_frames"] += len(sequence)
            except Exception as error:
                summary["errors"].append({"path": str(path), "error": str(error)})
            if number % 1000 == 0:
                print(f"{camera}: audited {number}/{len(selected)}")
        summary["cameras"][camera] = camera_info
        summary["total_files"] += len(files)

    all_names = set.union(*camera_names.values())
    summary["missing_camera_files"] = {
        camera: sorted(all_names - names) for camera, names in camera_names.items()
    }
    summary["class_counts"] = dict(sorted(summary["class_counts"].items(), key=lambda x: int(x[0])))
    summary["recording_count"] = len(summary.pop("recording_ids"))
    output = report_dir / "audit.json"
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {output}; errors: {len(summary['errors'])}")
    if summary["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

