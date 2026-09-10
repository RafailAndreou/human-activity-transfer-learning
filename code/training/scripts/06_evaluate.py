from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ensure_output_dirs, load_config, resolve_path
from src.dataset import SkeletonImageDataset
from src.metrics import classification_summary, topk_correct
from src.model import create_model
from src.reproducibility import set_seed
from src.transforms import REPRESENTATIONS, representation_directory


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the selected model on PKU test data")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--representation", choices=REPRESENTATIONS,
                        help="Defaults to the representation recorded in the checkpoint")
    args = parser.parse_args()
    config = load_config(args.config)
    ensure_output_dirs(config)
    set_seed(int(config["seed"]))
    device = torch.device(args.device)
    manifest_dir = resolve_path(config, "manifest_dir")
    report_dir = resolve_path(config, "report_dir")
    checkpoint_path = args.checkpoint or resolve_path(config, "checkpoint_dir") / "best.pt"
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    recorded = checkpoint.get("provenance", {}).get("arguments", {}).get(
        "representation", "xyz")
    representation = args.representation or recorded
    if representation != recorded:
        raise ValueError(
            f"Checkpoint uses {recorded!r}, not requested {representation!r}")
    dataset = SkeletonImageDataset(manifest_dir / "test.csv",
                                   representation_directory(
                                       resolve_path(config, "generated_dir"), representation),
                                   "test",
                                   int(config["image"]["output_size"]))
    loader = DataLoader(dataset, batch_size=int(config["training"]["batch_size"]),
                        shuffle=False, num_workers=int(config["training"]["workers"]))
    model = create_model(pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"]); model.eval()
    truth, predictions, logits_all, identifiers, cameras = [], [], [], [], []
    with torch.no_grad():
        for images, labels, sample_ids, camera_names in loader:
            logits = model(images.to(device)).cpu().numpy()
            truth.extend(labels.tolist()); predictions.extend(logits.argmax(1).tolist())
            logits_all.append(logits); identifiers.extend(sample_ids); cameras.extend(camera_names)
    logits_array = np.concatenate(logits_all)
    metrics = classification_summary(truth, predictions)
    metrics["top5_accuracy"] = topk_correct(logits_array, truth, 5) / len(truth)
    metrics["checkpoint"] = str(checkpoint_path.resolve())
    metrics["representation"] = representation
    metrics["per_camera"] = {}
    for camera in "LMR":
        indexes = [i for i, value in enumerate(cameras) if value == camera]
        metrics["per_camera"][camera] = classification_summary(
            [truth[i] for i in indexes], [predictions[i] for i in indexes])
    metrics["classification_report"] = classification_report(
        truth, predictions, labels=list(range(51)), output_dict=True, zero_division=0)
    (report_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    probability = torch.softmax(torch.from_numpy(logits_array), dim=1).numpy()
    prediction_path = report_dir / "predictions" / "test_predictions.csv"
    with prediction_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "camera", "truth", "prediction", "confidence"])
        for values in zip(identifiers, cameras, truth, predictions,
                          probability[np.arange(len(predictions)), predictions]):
            writer.writerow(values)

    matrix = confusion_matrix(truth, predictions, labels=list(range(51)), normalize="true")
    fig, ax = plt.subplots(figsize=(14, 12))
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set(xlabel="Predicted class", ylabel="True class", title="Normalized test confusion matrix")
    fig.colorbar(image, ax=ax); fig.tight_layout()
    fig.savefig(report_dir / "figures" / "test_confusion_matrix.png", dpi=180)
    plt.close(fig)
    print(json.dumps({k: v for k, v in metrics.items()
                      if k != "classification_report"}, indent=2))


if __name__ == "__main__":
    main()

