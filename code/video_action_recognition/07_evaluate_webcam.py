from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from src.constants import ACTION_NAMES
from src.paths import ADAPTED_CHECKPOINT
from src.webcam_dataset import WebcamImageDataset
from training.src.metrics import classification_summary, topk_correct
from training.src.model import create_model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate an adapted checkpoint on the untouched webcam test split"
    )
    parser.add_argument("--dataset", type=Path, default=PACKAGE_ROOT / "webcam_dataset")
    parser.add_argument("--checkpoint", type=Path, default=ADAPTED_CHECKPOINT)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    dataset = WebcamImageDataset(args.dataset, "test")
    if not dataset:
        raise ValueError("No webcam test samples found. Collect a separate test session first.")
    device = torch.device(args.device)
    model = create_model(pretrained=False).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    truth, predictions, logits_all = [], [], []
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    with torch.no_grad():
        for images, labels, _, _ in loader:
            logits = model(images.to(device)).cpu().numpy()
            truth.extend(labels.tolist())
            predictions.extend(logits.argmax(1).tolist())
            logits_all.append(logits)
    logits_array = np.concatenate(logits_all)
    metrics = classification_summary(truth, predictions)
    metrics["top5_accuracy"] = topk_correct(logits_array, truth, 5) / len(truth)
    metrics["samples"] = len(truth)
    metrics["checkpoint"] = str(args.checkpoint.resolve())
    metrics["classification_report"] = classification_report(
        truth, predictions, labels=list(range(len(ACTION_NAMES))),
        target_names=ACTION_NAMES, output_dict=True, zero_division=0,
    )
    metrics["confusion_matrix"] = confusion_matrix(
        truth, predictions, labels=list(range(len(ACTION_NAMES)))
    ).tolist()
    output = args.output or args.checkpoint.with_suffix(".test_metrics.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in metrics.items()
                      if key not in ("classification_report", "confusion_matrix")}, indent=2))
    print(f"Full test report: {output.resolve()}")


if __name__ == "__main__":
    main()

