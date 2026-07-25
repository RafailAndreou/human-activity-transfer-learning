from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ensure_output_dirs, load_config, resolve_path
from src.manifest import read_manifest, write_manifest


def grouped_split(rows: list[dict[str, str]], proportions: list[float], seed: int):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["recording_id"]].append(row)
    rng = random.Random(seed)
    groups = list(grouped.items())
    rng.shuffle(groups)
    groups.sort(key=lambda item: len(item[1]), reverse=True)
    target_size = np.asarray(proportions) * len(rows)
    split_rows = [[], [], []]
    sizes = np.zeros(3)
    for _, group_rows in groups:
        # Assign to the partition that will be least full relative to its target.
        # Recording groups contain many action classes, so this proportional
        # allocation also preserves class balance without breaking groups apart.
        projected_fill = (sizes + len(group_rows)) / target_size
        chosen = int(np.argmin(projected_fill))
        split_rows[chosen].extend(group_rows)
        sizes[chosen] += len(group_rows)
    return split_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Create recording-disjoint PKU splits")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    ensure_output_dirs(config)
    manifest_dir = resolve_path(config, "manifest_dir")
    rows = read_manifest(manifest_dir / "all.csv")
    split_config = config["split"]
    proportions = [split_config["train"], split_config["validation"], split_config["test"]]
    if not np.isclose(sum(proportions), 1.0):
        raise ValueError("Split proportions must sum to one")
    partitions = grouped_split(rows, proportions, int(config["seed"]))
    names = ["train", "validation", "test"]
    group_sets = []
    summary = {}
    for name, partition in zip(names, partitions):
        write_manifest(manifest_dir / f"{name}.csv", partition)
        groups = {row["recording_id"] for row in partition}
        group_sets.append(groups)
        summary[name] = {
            "samples": len(partition), "recordings": len(groups),
            "classes": dict(Counter(row["class_id"] for row in partition)),
            "cameras": dict(Counter(row["camera"] for row in partition)),
        }
    if any(group_sets[a] & group_sets[b] for a in range(3) for b in range(a + 1, 3)):
        raise AssertionError("Recording leakage detected")
    output = resolve_path(config, "report_dir") / "split_summary.json"
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({name: info["samples"] for name, info in summary.items()}, indent=2))


if __name__ == "__main__":
    main()
