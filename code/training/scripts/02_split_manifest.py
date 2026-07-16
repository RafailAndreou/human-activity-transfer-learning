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
    total_class = np.bincount([int(r["class_index"]) for r in rows], minlength=51)
    target_size = np.asarray(proportions) * len(rows)
    target_class = np.outer(np.asarray(proportions), total_class)
    split_rows = [[], [], []]
    sizes = np.zeros(3)
    class_counts = np.zeros((3, 51))
    for _, group_rows in groups:
        group_class = np.bincount([int(r["class_index"]) for r in group_rows], minlength=51)
        scores = []
        for split in range(3):
            new_size = sizes[split] + len(group_rows)
            size_error = ((new_size - target_size[split]) / max(target_size[split], 1)) ** 2
            new_class = class_counts[split] + group_class
            class_error = np.mean(((new_class - target_class[split]) /
                                   np.maximum(target_class[split], 1)) ** 2)
            overflow = max(0, new_size - target_size[split] * 1.08) / target_size[split]
            scores.append(class_error + size_error + 4 * overflow)
        chosen = int(np.argmin(scores))
        split_rows[chosen].extend(group_rows)
        sizes[chosen] += len(group_rows)
        class_counts[chosen] += group_class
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
