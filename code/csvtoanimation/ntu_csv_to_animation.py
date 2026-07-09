"""Interactive Matplotlib animator for the converted NTU RGB+D CSV files."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter

from code.csvtoanimation.csv_to_animation import build_animation, find_csvs


DEFAULT_NTU = (
    Path(__file__).resolve().parents[1]
    / "vernikos" / "Dataset" / "Dataset" / "NTUCsv" / "NTU" / "L"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Animate NTU RGB+D skeleton CSV files (one row per frame)."
    )
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=DEFAULT_NTU,
        help="NTU CSV file or L/M/R folder (default: NTU/L)",
    )
    parser.add_argument(
        "--index", type=int, default=0,
        help="Starting CSV index after sorting by filename",
    )
    parser.add_argument("--fps", type=float, default=30.0, help="Playback/export FPS")
    parser.add_argument(
        "--output", type=Path,
        help="Save the selected file to .gif or .mp4 instead of opening a window",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.fps <= 0:
        raise ValueError("--fps must be greater than zero")

    csv_files = find_csvs(args.input.expanduser().resolve())
    if not -len(csv_files) <= args.index < len(csv_files):
        raise IndexError(
            f"--index {args.index} is invalid; folder contains {len(csv_files)} CSVs"
        )
    start_index = args.index % len(csv_files)
    fig, animation = build_animation(
        csv_files, start_index, args.fps, navigable=args.output is None
    )

    if args.output:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.suffix.lower() == ".gif":
            animation.save(output, writer=PillowWriter(fps=args.fps))
        elif output.suffix.lower() == ".mp4":
            animation.save(output, writer="ffmpeg", fps=args.fps)
        else:
            raise ValueError("--output must end in .gif or .mp4")
        plt.close(fig)
        print(f"Saved animation to {output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
