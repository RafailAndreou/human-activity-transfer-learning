from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.extraction import load_pose_sequence
from src.mapping import mediapipe_to_pku
from src.representation import save_training_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert MediaPipe coordinates to model image")
    parser.add_argument("pose", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--save-mapped", type=Path)
    args = parser.parse_args()
    output = args.output or args.pose.with_suffix(".model.png")
    mapped = mediapipe_to_pku(load_pose_sequence(args.pose))
    save_training_image(mapped, output)
    if args.save_mapped:
        args.save_mapped.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_mapped, mapped)
    print(f"Saved model input image to {output.resolve()}")


if __name__ == "__main__":
    main()
