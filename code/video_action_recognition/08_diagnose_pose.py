"""Inspect a saved MediaPipe sequence without recording or training.

Axis variants are hypotheses, not automatically selected corrections.
Use development clips, never the held-out test set, to investigate them.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.constants import ACTION_NAMES
from src.mapping import mediapipe_to_pku
from src.paths import DEFAULT_CHECKPOINT, DEFAULT_NORMALIZATION
from src.predictor import ActionPredictor
from src.representation import create_training_image
from training.src.skeleton_io import normalize_sequence
from training.src.transforms import load_normalization


def pose_statistics(world, visibility, detected):
    return {
        "frames": len(world),
        "finite_coordinates": bool(np.isfinite(world).all()),
        "detected_fraction": float(np.mean(detected)),
        "mean_visibility": float(np.mean(visibility)),
        "median_shoulder_minus_hip": np.median(
            (world[:, 11] + world[:, 12] - world[:, 23] - world[:, 24]) / 2,
            axis=0).tolist(),
        "median_left_minus_right_shoulder": np.median(
            world[:, 11] - world[:, 12], axis=0).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pose", type=Path, help="Saved .npz landmarks, not a video")
    parser.add_argument("--class-id", type=int, required=True, choices=range(1, 52))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with np.load(args.pose, allow_pickle=False) as saved:
        world = saved["world"]
        visibility = saved["visibility"]
        detected = saved["detected"]
    if world.ndim != 3 or world.shape[1:] != (33, 3) or len(world) < 2:
        raise ValueError("Expected at least two frames of 33 world landmarks")
    if not np.isfinite(world).all() or not np.any(detected):
        raise ValueError("No usable finite pose sequence")
    predictor = ActionPredictor(args.checkpoint, device="cpu")
    low, high = load_normalization(DEFAULT_NORMALIZATION)
    mapped = mediapipe_to_pku(world)
    report = {
        "note": "Diagnostic hypotheses only; not an accuracy evaluation or automatic correction",
        "expected_class": args.class_id,
        "expected_action": ACTION_NAMES[args.class_id - 1],
        "checkpoint": str(args.checkpoint),
        "pose": pose_statistics(world, visibility, detected),
        "variants": {},
    }
    for name, signs in {
        "current_mapping": (1, 1, 1),
        "invert_x_relative_to_current": (-1, 1, 1),
        "invert_z_relative_to_current": (1, 1, -1),
        "invert_x_and_z_relative_to_current": (-1, 1, -1),
    }.items():
        coordinates = mapped * np.asarray(signs, dtype=np.float32)
        normalized = normalize_sequence(coordinates)
        present = np.any(normalized != 0, axis=-1)
        values = normalized[present]
        predictions = predictor.predict(create_training_image(coordinates), top_k=51)
        expected = next(p for p in predictions if p.class_id == args.class_id)
        report["variants"][name] = {
            "out_of_bounds_fraction_xyz": np.mean((values < low) | (values > high), axis=0).tolist(),
            "expected_rank": next(i for i, p in enumerate(predictions, 1) if p.class_id == args.class_id),
            "expected_score": expected.confidence,
            "top5": [vars(p) for p in predictions[:5]],
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
