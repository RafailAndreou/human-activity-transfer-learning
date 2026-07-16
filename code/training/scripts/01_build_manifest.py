from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ensure_output_dirs, load_config, resolve_path
from src.manifest import write_manifest
from src.naming import parse_pku_name, sample_id
from src.skeleton_io import load_skeleton, people_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the PKU master manifest")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--limit", type=int, help="Use N files per camera for testing")
    args = parser.parse_args()
    config = load_config(args.config)
    ensure_output_dirs(config)
    csv_root = resolve_path(config, "pku_csv_root")
    rows, seen = [], set()
    for camera in "LMR":
        files = sorted((csv_root / f"actions{camera}").glob("*.csv"))
        if args.limit:
            files = files[:args.limit]
        for number, path in enumerate(files, 1):
            parsed = parse_pku_name(path)
            sequence = load_skeleton(path)
            identifier = sample_id(path)
            if identifier in seen:
                raise ValueError(f"Duplicate sample ID: {identifier}")
            seen.add(identifier)
            rows.append({
                "sample_id": identifier, "path": str(path.resolve()),
                "filename": path.name, "recording_id": parsed["recording_id"],
                "segment_id": parsed["segment_id"], "camera": camera,
                "class_id": parsed["class_id"], "class_index": parsed["class_id"] - 1,
                "frame_count": len(sequence), "people_count": people_count(sequence),
            })
            if number % 1000 == 0:
                print(f"{camera}: {number}/{len(files)}")
    rows.sort(key=lambda row: (row["recording_id"], int(row["segment_id"]), row["camera"]))
    output = resolve_path(config, "manifest_dir") / "all.csv"
    write_manifest(output, rows)
    print(f"Wrote {len(rows)} samples to {output}")


if __name__ == "__main__":
    main()

