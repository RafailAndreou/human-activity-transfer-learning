from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.demo import run_demo
from src.paths import DEFAULT_CHECKPOINT, DEFAULT_MODEL_ASSET


def select_video() -> Path | None:
    """Open a native file picker and return the selected video path."""
    from tkinter import Tk, filedialog

    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        selected = filedialog.askopenfilename(
            parent=root,
            title="Select a video to analyze",
            filetypes=(
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.m4v *.wmv"),
                ("All files", "*.*"),
            ),
        )
    finally:
        root.destroy()
    return Path(selected) if selected else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Video + skeleton + action demo")
    parser.add_argument(
        "video",
        type=Path,
        nargs="?",
        help="video to analyze; omit to choose one in File Explorer",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_ASSET)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    video = args.video or select_video()
    if video is None:
        parser.exit(0, "No video selected.\n")
    predictions = run_demo(video, args.output, not args.no_window, args.model,
                           args.checkpoint, args.device)
    print("Predictions:")
    for prediction in predictions:
        print(f"  A{prediction.class_id:02d} {prediction.name}: "
              f"{prediction.confidence:.2%}")


if __name__ == "__main__":
    main()
