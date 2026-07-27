
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ensure_output_dirs, load_config, resolve_path
from src.dataset import SkeletonImageDataset
from src.metrics import classification_summary
from src.model import configure_trainable, create_model
from src.reproducibility import set_seed


def run_epoch(model, loader, criterion, device, optimizer=None,
              phase: str = "train", epoch: int = 0, total_epochs: int = 0):
    training = optimizer is not None
    model.train(training)
    total_loss, truth, predictions = 0.0, [], []
    print(f"Epoch {epoch + 1}/{total_epochs} - {phase} ({len(loader)} batches)")
    for batch_number, (images, labels, _, _) in enumerate(loader, 1):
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
        if batch_number == 1 or batch_number % 100 == 0 or batch_number == len(loader):
            running_loss = total_loss / max(len(truth), 1)
            percent = 100 * batch_number / max(len(loader), 1)
            print(
                f"  {phase}: batch {batch_number}/{len(loader)} "
                f"({percent:5.1f}%) - loss {running_loss:.4f}",
                flush=True,
            )
    metrics = classification_summary(truth, predictions)
    metrics["loss"] = total_loss / max(len(truth), 1)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune ResNet-18 on PKU skeleton images")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    ensure_output_dirs(config)
    set_seed(int(config["seed"]))
    device = torch.device(args.device)
    manifest_dir = resolve_path(config, "manifest_dir")
    generated_dir = resolve_path(config, "generated_dir")
    checkpoint_dir = resolve_path(config, "checkpoint_dir")
    report_dir = resolve_path(config, "report_dir")
    settings = config["training"]
    checkpoint_prefix = "smoke_" if args.smoke_test else ""
    size = int(config["image"]["output_size"])
    train_data = SkeletonImageDataset(manifest_dir / "train.csv", generated_dir, "train", size)
    val_data = SkeletonImageDataset(manifest_dir / "validation.csv", generated_dir, "validation", size)
    if args.smoke_test:
        train_data = Subset(train_data, range(min(8, len(train_data))))
        val_data = Subset(val_data, range(min(8, len(val_data))))
    loader_args = {"batch_size": 4 if args.smoke_test else int(settings["batch_size"]),
                   "num_workers": 0 if args.smoke_test else int(settings["workers"]),
                   "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_data, shuffle=True, **loader_args)
    val_loader = DataLoader(val_data, shuffle=False, **loader_args)
    model = create_model(pretrained=not args.no_pretrained).to(device)
    start_epoch, best_f1, history = 0, -1.0, []
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        start_epoch = checkpoint["epoch"] + 1
        best_f1 = checkpoint.get("best_macro_f1", -1.0)
        history = checkpoint.get("history", [])

    head_epochs = 1 if args.smoke_test else int(settings["head_epochs"])
    finetune_epochs = 0 if args.smoke_test else int(settings["finetune_epochs"])
    total_epochs = head_epochs + finetune_epochs
    criterion = nn.CrossEntropyLoss()
    optimizer, current_stage = None, None
    stale = 0
    for epoch in range(start_epoch, total_epochs):
        stage = "head" if epoch < head_epochs else "finetune"
        if stage != current_stage:
            configure_trainable(model, stage)
            lr = float(settings["head_learning_rate"] if stage == "head"
                       else settings["backbone_learning_rate"])
            optimizer = AdamW((p for p in model.parameters() if p.requires_grad),
                              lr=lr, weight_decay=float(settings["weight_decay"]))
            current_stage = stage
        train_metrics = run_epoch(
            model, train_loader, criterion, device, optimizer,
            phase="train", epoch=epoch, total_epochs=total_epochs,
        )
        validation_metrics = run_epoch(
            model, val_loader, criterion, device,
            phase="validation", epoch=epoch, total_epochs=total_epochs,
        )
        record = {"epoch": epoch, "stage": stage,
                  **{f"train_{k}": v for k, v in train_metrics.items()},
                  **{f"validation_{k}": v for k, v in validation_metrics.items()}}
        history.append(record)
        state = {"model": model.state_dict(), "epoch": epoch,
                 "best_macro_f1": max(best_f1, validation_metrics["macro_f1"]),
                 "history": history, "config": config, "classes": 51}
        torch.save(state, checkpoint_dir / f"{checkpoint_prefix}last.pt")
        if validation_metrics["macro_f1"] > best_f1:
            best_f1 = validation_metrics["macro_f1"]
            stale = 0
            torch.save(state, checkpoint_dir / f"{checkpoint_prefix}best.pt")
        else:
            stale += 1
        print(json.dumps(record, indent=2))
        if stale >= int(settings["patience"]):
            print("Early stopping")
            break
    if history:
        history_name = "smoke_training_history.csv" if args.smoke_test else "training_history.csv"
        with (report_dir / history_name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=history[0].keys())
            writer.writeheader(); writer.writerows(history)


if __name__ == "__main__":
    main()
