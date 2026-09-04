from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import ConcatDataset, DataLoader, Subset

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "code"))

from src.constants import ACTION_NAMES
from src.paths import BASE_CHECKPOINT, TRAINING_ROOT
from src.webcam_dataset import WebcamImageDataset
from training.src.dataset import SkeletonImageDataset
from training.src.metrics import classification_summary
from training.src.model import configure_trainable, create_model
from training.src.reproducibility import set_seed


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, truth, predictions = 0.0, [], []
    for images, labels, _, _ in loader:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * len(labels)
        truth.extend(labels.cpu().tolist())
        predictions.extend(logits.argmax(1).cpu().tolist())
    metrics = classification_summary(truth, predictions)
    metrics["loss"] = total_loss / max(len(truth), 1)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Adapt the PKU model using labeled MediaPipe webcam samples"
    )
    parser.add_argument("--dataset", type=Path, default=PACKAGE_ROOT / "webcam_dataset")
    parser.add_argument("--base-checkpoint", type=Path, default=BASE_CHECKPOINT)
    parser.add_argument("--output", type=Path,
                        default=TRAINING_ROOT / "checkpoints" / "webcam_best.pt")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--pku-replay", type=int, default=1000,
                        help="PKU training images mixed in to reduce forgetting; 0 disables")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.pku_replay < 0:
        parser.error("epochs and batch size must be positive; replay cannot be negative")

    set_seed(args.seed)
    device = torch.device(args.device)
    train_webcam = WebcamImageDataset(args.dataset, "train")
    validation = WebcamImageDataset(args.dataset, "validation")
    if not train_webcam:
        raise ValueError("No webcam training samples found")
    if not validation:
        raise ValueError(
            "No webcam validation samples found. Collect a separate validation session first."
        )
    train_sessions = {(row["participant"], row["session"]) for row in train_webcam.rows}
    validation_sessions = {
        (row["participant"], row["session"]) for row in validation.rows
    }
    overlap = train_sessions & validation_sessions
    if overlap:
        raise ValueError(
            "Training and validation share recording sessions: "
            + ", ".join(f"{participant}/{session}" for participant, session in sorted(overlap))
        )

    training_data = train_webcam
    replay_count = 0
    if args.pku_replay:
        manifest_dir = TRAINING_ROOT / "manifests"
        generated_dir = TRAINING_ROOT / "generated" / "skeleton_images"
        pku = SkeletonImageDataset(
            manifest_dir / "train.csv", generated_dir, "train", 224
        )
        replay_count = min(args.pku_replay, len(pku))
        indexes = random.Random(args.seed).sample(range(len(pku)), replay_count)
        training_data = ConcatDataset([train_webcam, Subset(pku, indexes)])

    train_loader = DataLoader(training_data, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=device.type == "cuda")
    validation_loader = DataLoader(validation, batch_size=args.batch_size, shuffle=False,
                                   num_workers=0, pin_memory=device.type == "cuda")
    model = create_model(pretrained=False).to(device)
    base = torch.load(args.base_checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(base["model"])
    configure_trainable(model, "finetune")
    optimizer = AdamW((p for p in model.parameters() if p.requires_grad),
                      lr=args.learning_rate, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    best_f1 = -1.0
    history = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        validation_metrics = run_epoch(model, validation_loader, criterion, device)
        record = {
            "epoch": epoch,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"validation_{key}": value for key, value in validation_metrics.items()},
        }
        history.append(record)
        print(json.dumps(record, indent=2))
        if validation_metrics["macro_f1"] > best_f1:
            best_f1 = validation_metrics["macro_f1"]
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "best_macro_f1": best_f1,
                "history": history,
                "classes": len(ACTION_NAMES),
                "class_names": ACTION_NAMES,
                "domain": "mediapipe_webcam",
                "base_checkpoint": str(args.base_checkpoint.resolve()),
                "webcam_dataset": str(args.dataset.resolve()),
                "webcam_train_samples": len(train_webcam),
                "webcam_validation_samples": len(validation),
                "pku_replay_samples": replay_count,
            }, args.output)

    report = args.output.with_suffix(".history.csv")
    with report.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    print(f"Best adapted checkpoint: {args.output.resolve()}")


if __name__ == "__main__":
    main()
