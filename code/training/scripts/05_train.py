
import argparse
import csv
import json
import sys
import time
import hashlib
import subprocess
import shutil
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ensure_output_dirs, load_config, resolve_path
from src.dataset import SkeletonImageDataset
from src.metrics import classification_summary
from src.model import configure_trainable, create_model, set_training_mode, training_stage
from src.reproducibility import set_seed
from src.pacing import LaptopPacing
from src.transforms import (REPRESENTATIONS, normalization_path,
                            representation_directory)


def save_checkpoint(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def run_epoch(model, loader, criterion, device, optimizer=None,
              phase: str = "train", epoch: int = 0, total_epochs: int = 0,
              pacing=None):
    training = optimizer is not None
    set_training_mode(model, training)
    total_loss, truth, predictions = 0.0, [], []
    print(f"Epoch {epoch + 1}/{total_epochs} - {phase} ({len(loader)} batches)")
    for batch_number, (images, labels, _, _) in enumerate(loader, 1):
        if pacing is not None:
            pacing.wait()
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
    parser.add_argument("--strategy", choices=("staged", "all", "head", "finetune"),
                        default="staged")
    parser.add_argument("--run-name", required=True,
                        help="New experiment directory name; existing runs are never overwritten")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch-delay", type=float, default=0.0)
    parser.add_argument("--temperature-limit", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--cpu-threads", type=int)
    parser.add_argument("--representation", choices=REPRESENTATIONS, default="xyz")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    if not args.run_name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in args.run_name):
        parser.error("--run-name must contain only letters, digits, underscores or hyphens")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.batch_delay < 0 or (args.workers is not None and args.workers < 0):
        parser.error("Batch delay and worker count cannot be negative")
    if args.cpu_threads is not None:
        if args.cpu_threads < 1:
            parser.error("CPU thread count must be positive")
        torch.set_num_threads(args.cpu_threads)
    ensure_output_dirs(config)
    set_seed(int(config["seed"]))
    device = torch.device(args.device)
    pacing = LaptopPacing(device, args.batch_delay, args.temperature_limit)
    if args.temperature_limit is not None:
        if device.type != "cuda" or not 50 <= args.temperature_limit <= 85:
            parser.error("Temperature limit requires CUDA and a value between 50 and 85 C")
        print(f"GPU temperature: {pacing.temperature()} C", flush=True)
    manifest_dir = resolve_path(config, "manifest_dir")
    generated_dir = representation_directory(
        resolve_path(config, "generated_dir"), args.representation)
    checkpoint_dir = resolve_path(config, "checkpoint_dir")
    report_dir = resolve_path(config, "report_dir")
    checkpoint_dir = checkpoint_dir / args.run_name
    report_dir = report_dir / args.run_name
    if checkpoint_dir.exists() or report_dir.exists():
        parser.error("Run already exists; choose a new --run-name")
    checkpoint_dir.mkdir()
    report_dir.mkdir()
    settings = config["training"]
    bounds_path = normalization_path(manifest_dir, args.representation)
    provenance = {
        "arguments": {key: str(value) if isinstance(value, Path) else value
                      for key, value in vars(args).items()},
        "config": json.loads(json.dumps(config, default=str)),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "input_sha256": {
            "train.csv": hashlib.sha256((manifest_dir / "train.csv").read_bytes()).hexdigest(),
            "validation.csv": hashlib.sha256(
                (manifest_dir / "validation.csv").read_bytes()).hexdigest(),
            bounds_path.name: hashlib.sha256(bounds_path.read_bytes()).hexdigest(),
        },
        "torch_version": torch.__version__,
        "device": str(device),
    }
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        previous = checkpoint["provenance"]
        for key in ("input_sha256", "config"):
            if previous[key] != provenance[key]:
                raise ValueError(f"Resume settings differ: {key}")
        previous_representation = previous["arguments"].get("representation", "xyz")
        if previous_representation != args.representation:
            raise ValueError("Resume settings differ: representation")
        for key in ("strategy", "no_pretrained", "seed", "smoke_test", "epochs"):
            if previous["arguments"][key] != provenance["arguments"][key]:
                raise ValueError(f"Resume argument differs: {key}")
        if "optimizer" not in checkpoint:
            raise ValueError("Checkpoint has no optimizer state")
        provenance["resume_note"] = (
            "Model and optimizer restored at epoch boundary. Data order is reseeded; "
            "not a bitwise continuation. Timing after resume includes laptop pacing.")
        provenance["parent_checkpoint_sha256"] = hashlib.sha256(args.resume.read_bytes()).hexdigest()
        print(provenance["resume_note"], flush=True)
    (report_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8")
    checkpoint_prefix = "smoke_" if args.smoke_test else ""
    size = int(config["image"]["output_size"])
    train_data = SkeletonImageDataset(manifest_dir / "train.csv", generated_dir, "train", size)
    val_data = SkeletonImageDataset(manifest_dir / "validation.csv", generated_dir, "validation", size)
    if args.smoke_test:
        train_data = Subset(train_data, range(min(8, len(train_data))))
        val_data = Subset(val_data, range(min(8, len(val_data))))
    loader_args = {"batch_size": 4 if args.smoke_test else int(settings["batch_size"]),
                   "num_workers": 0 if args.smoke_test else (
                       args.workers if args.workers is not None else int(settings["workers"])),
                   "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(train_data, shuffle=True, **loader_args)
    val_loader = DataLoader(val_data, shuffle=False, **loader_args)
    model = create_model(pretrained=checkpoint is None and not args.no_pretrained).to(device)
    start_epoch, best_f1, history = 0, -1.0, []
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        start_epoch = checkpoint["epoch"] + 1
        history = list(checkpoint["history"])
        best_f1 = checkpoint["best_macro_f1"]
        previous_best = args.resume.parent / "best.pt"
        shutil.copy2(previous_best, checkpoint_dir / "best.pt")
        print(f"Continuing at epoch {start_epoch + 1}", flush=True)

    head_epochs = 1 if args.smoke_test else int(settings["head_epochs"])
    finetune_epochs = 0 if args.smoke_test else int(settings["finetune_epochs"])
    total_epochs = head_epochs + finetune_epochs
    if args.epochs is not None and not args.smoke_test:
        total_epochs = args.epochs
    criterion = nn.CrossEntropyLoss()
    optimizer, current_stage = None, None
    stale = 0
    if history:
        best_index = max(range(len(history)),
                         key=lambda index: history[index]["validation_macro_f1"])
        stale = len(history) - best_index - 1
    for epoch in range(start_epoch, total_epochs):
        epoch_started = time.perf_counter()
        stage = training_stage(epoch, head_epochs, not args.no_pretrained, args.strategy)
        if stage != current_stage:
            configure_trainable(model, stage)
            lr = float(settings["head_learning_rate"] if stage == "head"
                       else settings["backbone_learning_rate"])
            optimizer = AdamW((p for p in model.parameters() if p.requires_grad),
                              lr=lr, weight_decay=float(settings["weight_decay"]))
            current_stage = stage
            if checkpoint is not None and checkpoint["stage"] == stage:
                optimizer.load_state_dict(checkpoint["optimizer"])
            checkpoint = None
        train_metrics = run_epoch(
            model, train_loader, criterion, device, optimizer,
            phase="train", epoch=epoch, total_epochs=total_epochs, pacing=pacing,
        )
        validation_metrics = run_epoch(
            model, val_loader, criterion, device,
            phase="validation", epoch=epoch, total_epochs=total_epochs, pacing=pacing,
        )
        record = {"epoch": epoch, "stage": stage,
                  "seconds": time.perf_counter() - epoch_started,
                  **{f"train_{k}": v for k, v in train_metrics.items()},
                  **{f"validation_{k}": v for k, v in validation_metrics.items()}}
        history.append(record)
        state = {"model": model.state_dict(), "epoch": epoch,
                 "best_macro_f1": max(best_f1, validation_metrics["macro_f1"]),
                 "history": history, "config": config, "classes": 51,
                 "optimizer": optimizer.state_dict(), "stage": stage,
                 "provenance": provenance}
        save_checkpoint(state, checkpoint_dir / f"{checkpoint_prefix}last.pt")
        if validation_metrics["macro_f1"] > best_f1:
            best_f1 = validation_metrics["macro_f1"]
            stale = 0
            save_checkpoint(state, checkpoint_dir / f"{checkpoint_prefix}best.pt")
        else:
            stale += 1
        print(json.dumps(record, indent=2))
        with (report_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)
        if stale >= int(settings["patience"]):
            print("Early stopping")
            break


if __name__ == "__main__":
    main()
