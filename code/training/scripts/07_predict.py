from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config, resolve_path
from src.dataset import image_transform
from src.model import create_model
from src.skeleton_io import load_skeleton
from src.transforms import (REPRESENTATIONS, load_normalization,
                            normalization_path, skeleton_image)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict a PKU action from CSV or generated image")
    parser.add_argument("input", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save-image", type=Path)
    parser.add_argument("--representation", choices=REPRESENTATIONS,
                        help="Defaults to the representation recorded in the checkpoint")
    args = parser.parse_args()
    config = load_config(args.config)
    device = torch.device(args.device)
    checkpoint_path = args.checkpoint or resolve_path(config, "checkpoint_dir") / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    recorded = checkpoint.get("provenance", {}).get("arguments", {}).get(
        "representation", "xyz")
    representation = args.representation or recorded
    if representation != recorded:
        raise ValueError(
            f"Checkpoint uses {recorded!r}, not requested {representation!r}")
    input_path = args.input.resolve()
    if input_path.suffix.lower() == ".csv":
        low, high = load_normalization(normalization_path(
            resolve_path(config, "manifest_dir"), representation))
        image = skeleton_image(load_skeleton(input_path), low, high,
                               int(config["image"]["time_steps"]),
                               int(config["image"]["output_size"]), representation)
    else:
        image = Image.open(input_path).convert("RGB")
    if args.save_image:
        args.save_image.parent.mkdir(parents=True, exist_ok=True); image.save(args.save_image)
    model = create_model(pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"]); model.eval()
    tensor = image_transform(int(config["image"]["output_size"]))(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
    values, indexes = probabilities.topk(min(args.top_k, 51))
    for rank, (index, value) in enumerate(zip(indexes.tolist(), values.tolist()), 1):
        print(f"{rank}. action {index + 1}: {value:.4%}")


if __name__ == "__main__":
    main()

