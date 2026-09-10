from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.demo import run_demo, run_live_demo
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


def choose_input_mode() -> str | None:
    """Ask whether to analyze a file or capture from the default camera."""
    from tkinter import Button, Label, Tk

    root = Tk()
    root.title("Action Recognition")
    root.resizable(False, False)
    root.attributes("-topmost", True)
    choice: list[str | None] = [None]

    def choose(value: str) -> None:
        choice[0] = value
        root.destroy()

    Label(root, text="Choose an input source", font=("Segoe UI", 13, "bold"),
          padx=32, pady=20).pack()
    Button(root, text="Select video file", width=24, pady=7,
           command=lambda: choose("file")).pack(padx=28, pady=5)
    Button(root, text="Use live camera", width=24, pady=7,
           command=lambda: choose("camera")).pack(padx=28, pady=5)
    Button(root, text="Cancel", width=24, pady=5,
           command=root.destroy).pack(padx=28, pady=(5, 20))
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()
    return choice[0]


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
    parser.add_argument(
        "--camera",
        type=int,
        nargs="?",
        const=0,
        metavar="INDEX",
        help="use a live camera (default index: 0)",
    )
    args = parser.parse_args()
    print(f"Checkpoint: {args.checkpoint.resolve()}", flush=True)
    if args.video is not None and args.camera is not None:
        parser.error("choose either a video path or --camera, not both")

    if args.camera is not None:
        run_live_demo(args.camera, args.model, args.checkpoint, args.device)
        return

    video = args.video
    if video is None:
        mode = choose_input_mode()
        if mode == "camera":
            run_live_demo(0, args.model, args.checkpoint, args.device)
            return
        if mode == "file":
            video = select_video()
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
