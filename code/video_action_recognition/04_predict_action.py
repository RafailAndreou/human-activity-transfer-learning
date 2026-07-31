from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.demo import analyze_video
from src.extraction import load_pose_sequence
from src.mapping import mediapipe_to_pku
from src.paths import DEFAULT_CHECKPOINT, DEFAULT_MODEL_ASSET
from src.predictor import ActionPredictor
from src.representation import create_training_image


def main() -> None:
    parser = argparse.ArgumentParser(description="Recognize an action from MP4, pose NPZ, or PNG")
    parser.add_argument("input", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_ASSET)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    suffixes = "".join(args.input.suffixes).lower()
    if suffixes.endswith(".pose.npz") or args.input.suffix.lower() == ".npz":
        image = create_training_image(mediapipe_to_pku(load_pose_sequence(args.input)))
        predictions = ActionPredictor(args.checkpoint, args.device).predict(image, args.top_k)
    elif args.input.suffix.lower() in {".png", ".jpg", ".jpeg"}:
        predictions = ActionPredictor(args.checkpoint, args.device).predict(
            Image.open(args.input), args.top_k)
    else:
        _, _, _, predictions = analyze_video(args.input, args.model, args.checkpoint, args.device)
        predictions = predictions[:args.top_k]
    for rank, prediction in enumerate(predictions, 1):
        print(f"{rank}. A{prediction.class_id:02d} {prediction.name}: "
              f"{prediction.confidence:.2%}")


if __name__ == "__main__":
    main()
