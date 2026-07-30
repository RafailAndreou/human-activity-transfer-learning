from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.extraction import extract_video, save_pose_sequence
from src.paths import DEFAULT_MODEL_ASSET


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract MediaPipe Pose landmarks from a video")
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_ASSET)
    args = parser.parse_args()
    output = args.output or args.video.with_suffix(".pose.npz")
    sequence = extract_video(args.video, args.model)
    save_pose_sequence(sequence, output)
    print(f"Saved {sequence.frame_count} frames to {output.resolve()}")
    print(f"Pose detected in {100 * sequence.detected.mean():.1f}% of frames")


if __name__ == "__main__":
    main()
