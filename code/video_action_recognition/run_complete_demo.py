from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.demo import run_demo
from src.paths import DEFAULT_CHECKPOINT, DEFAULT_MODEL_ASSET


def main() -> None:
    parser = argparse.ArgumentParser(description="Video + skeleton + action demo")
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_ASSET)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    predictions = run_demo(args.video, args.output, not args.no_window, args.model,
                           args.checkpoint, args.device)
    print("Predictions:")
    for prediction in predictions:
        print(f"  A{prediction.class_id:02d} {prediction.name}: "
              f"{prediction.confidence:.2%}")


if __name__ == "__main__":
    main()
