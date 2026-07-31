from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.extraction import load_pose_sequence
from src.mapping import mediapipe_to_pku
from src.visualization import animate_skeleton


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize a saved pose as a PKU skeleton")
    parser.add_argument("pose", type=Path)
    parser.add_argument("--no-numbers", action="store_true")
    args = parser.parse_args()
    sequence = load_pose_sequence(args.pose)
    _, animation = animate_skeleton(mediapipe_to_pku(sequence), sequence.fps,
                                    show_numbers=not args.no_numbers)
    main.animation = animation
    plt.show()


if __name__ == "__main__":
    main()
