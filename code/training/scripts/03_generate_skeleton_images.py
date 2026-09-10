from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ensure_output_dirs, load_config, resolve_path
from src.manifest import read_manifest
from src.skeleton_io import load_skeleton
from src.transforms import (load_normalization, save_normalization,
                            normalization_path, representation_directory,
                            REPRESENTATIONS, sequence_values, skeleton_image)


def fit_bounds(rows, low_percentile: float, high_percentile: float,
               representation: str = "xyz", time_steps: int = 224,
               values_per_axis: int = 250) -> tuple[np.ndarray, np.ndarray]:
    samples = [[], [], []]
    for number, row in enumerate(rows, 1):
        values = sequence_values(load_skeleton(row["path"]), representation, time_steps)
        for axis, axis_values in enumerate(values):
            if len(axis_values):
                indexes = np.linspace(0, len(axis_values) - 1,
                                      min(values_per_axis, len(axis_values)), dtype=int)
                samples[axis].append(axis_values[indexes])
        if number % 1000 == 0:
            print(f"Normalization scan: {number}/{len(rows)}")
    if any(not axis_samples for axis_samples in samples):
        raise ValueError("Unable to fit normalization: an axis has no valid values")
    low = np.asarray([np.percentile(np.concatenate(values), low_percentile)
                      for values in samples], dtype=np.float32)
    high = np.asarray([np.percentile(np.concatenate(values), high_percentile)
                       for values in samples], dtype=np.float32)
    return low, high


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PKU skeleton representations")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--split", choices=("train", "validation", "test", "all"),
                        default="all")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--refit-normalization", action="store_true")
    parser.add_argument("--representation", choices=REPRESENTATIONS, default="xyz")
    args = parser.parse_args()
    config = load_config(args.config)
    ensure_output_dirs(config)
    manifest_dir = resolve_path(config, "manifest_dir")
    generated_dir = representation_directory(
        resolve_path(config, "generated_dir"), args.representation)
    bounds_path = normalization_path(manifest_dir, args.representation)
    image_config = config["image"]

    if args.refit_normalization or not bounds_path.exists():
        train_rows = read_manifest(manifest_dir / "train.csv")
        if args.limit:
            train_rows = train_rows[:args.limit]
        low, high = fit_bounds(train_rows, image_config["clip_percentile_low"],
                               image_config["clip_percentile_high"],
                               args.representation, int(image_config["time_steps"]))
        save_normalization(bounds_path, low, high)
        print(f"Saved training-only normalization to {bounds_path}")
    low, high = load_normalization(bounds_path)

    splits = ("train", "validation", "test") if args.split == "all" else (args.split,)
    for split in splits:
        rows = read_manifest(manifest_dir / f"{split}.csv")
        if args.limit:
            rows = rows[:args.limit]
        for number, row in enumerate(rows, 1):
            output = generated_dir / split / row["camera"] / f"{row['sample_id']}.png"
            if output.exists() and not args.overwrite:
                continue
            output.parent.mkdir(parents=True, exist_ok=True)
            image = skeleton_image(load_skeleton(row["path"]), low, high,
                                   int(image_config["time_steps"]),
                                   int(image_config["output_size"]),
                                   args.representation)
            image.save(output)
            if number % 500 == 0:
                print(f"{split}: {number}/{len(rows)}")
        print(f"Completed {split}: {len(rows)} manifest rows")


if __name__ == "__main__":
    main()

