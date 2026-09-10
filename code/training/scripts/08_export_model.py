from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ensure_output_dirs, load_config, resolve_path
from src.dataset import IMAGENET_MEAN, IMAGENET_STD
from src.model import create_model


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the trained PKU classifier")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--onnx", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    ensure_output_dirs(config)
    checkpoint_path = args.checkpoint or resolve_path(config, "checkpoint_dir") / "best.pt"
    model = create_model(pretrained=False)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    representation = checkpoint.get("provenance", {}).get("arguments", {}).get(
        "representation", "xyz")
    model.load_state_dict(checkpoint["model"]); model.eval()
    size = int(config["image"]["output_size"])
    example = torch.zeros(1, 3, size, size)
    export_dir = resolve_path(config, "export_dir")
    traced = torch.jit.trace(model, example)
    torchscript_path = export_dir / "pku_resnet18.pt"
    traced.save(str(torchscript_path))
    with torch.no_grad():
        if not torch.allclose(model(example), traced(example), atol=1e-5):
            raise AssertionError("TorchScript output does not match PyTorch")
    if args.onnx:
        torch.onnx.export(model, example, export_dir / "pku_resnet18.onnx",
                          input_names=["image"], output_names=["logits"],
                          dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                          opset_version=18)
    metadata = {"classes": 51, "input_size": [3, size, size],
                "imagenet_mean": IMAGENET_MEAN, "imagenet_std": IMAGENET_STD,
                "representation": representation,
                "checkpoint": str(checkpoint_path.resolve())}
    (export_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Exported {torchscript_path}")


if __name__ == "__main__":
    main()
