"""Fail-closed execution of the frozen four-run evaluation protocol."""
import contextlib
import csv
import hashlib
import json
import platform
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score, recall_score
from torch.utils.data import DataLoader

from .config import load_config, resolve_path
from .dataset import SkeletonImageDataset
from .model import create_model
from .pacing import LaptopPacing
from .reproducibility import set_seed
from .transforms import representation_directory

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
PROTOCOL = "docs/experiments/FINAL_EVALUATION_PROTOCOL.md"
PROTOCOL_COMMIT = "82b4cbf6d60351a4e15cf5f7f6b3395a33aa586d"
RUNS = ("xyz_imagenet_full_seed42", "xyz_scratch_seed42", "motion_imagenet_full_seed42", "fft_imagenet_full_seed42")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO).decode("utf-8").strip()


def outputs(run):
    return ROOT / "reports/final_test" / run, REPO / "docs/experiments/final_test" / run


def frozen_spec():
    text = git("show", f"{PROTOCOL_COMMIT}:{PROTOCOL}")
    require((REPO / PROTOCOL).read_text(encoding="utf-8").strip() == text, "Protocol changed")
    hashes = dict(re.findall(r"(\w+/best\.pt)\s*\n([0-9a-f]{64})", text))
    inputs = dict(re.findall(r"([\w.]+): ([0-9a-f]{64})", text))
    config_hash = re.search(r"config.yaml` SHA-256:\s*`([0-9a-f]{64})", text).group(1)
    epochs = {name: int(epoch) for name, epoch in re.findall(r"\| \d+ \| (\w+) \| (\d+) \|", text)}
    return hashes, inputs, config_hash, epochs


def preflight(run):
    """No access to test manifests or images, including hashing/enumeration."""
    require(run in RUNS, "Run is not frozen")
    torch.set_num_threads(1)
    hashes, inputs, config_hash, epochs = frozen_spec()
    require(digest(ROOT / "config.yaml") == config_hash, "Config hash mismatch")
    config = load_config()
    for name, expected in inputs.items():
        if name != "test.csv":
            require(digest(ROOT / "manifests" / name) == expected, f"Input changed: {name}")
    for path in outputs(run):
        require(not path.exists(), f"Output already exists: {path}")
    path = ROOT / "checkpoints" / run / "best.pt"
    require(digest(path) == hashes[f"{run}/best.pt"], "Checkpoint hash mismatch")
    state = torch.load(path, map_location="cpu", weights_only=False)
    recorded = state["provenance"]
    args = recorded["arguments"]
    representation = run.split("_")[0]
    require(args["run_name"] == run and args["seed"] == 42 and args["strategy"] == "all"
            and not args["smoke_test"] and args["resume"] is None
            and args["no_pretrained"] == (run == "xyz_scratch_seed42")
            and args.get("representation", "xyz") == representation, "Checkpoint arguments mismatch")
    require(state["epoch"] + 1 == epochs[run] and state["classes"] == 51, "Epoch/classes mismatch")
    require(recorded == json.loads((ROOT / "reports" / run / "provenance.json").read_text(encoding="utf-8")), "Provenance mismatch")
    for name, expected in recorded["input_sha256"].items():
        require(inputs.get(name) == expected, f"Checkpoint input mismatch: {name}")
    require(all(torch.isfinite(v).all().item() for v in state["model"].values()), "Nonfinite weights")
    for name in ("dataset.py", "model.py", "transforms.py", "reproducibility.py"):
        relative = f"code/training/src/{name}"
        require((REPO / relative).read_text(encoding="utf-8").strip() == git("show", f"{PROTOCOL_COMMIT}:{relative}"), f"Frozen source changed: {name}")
    provenance = {"run": run, "representation": representation, "protocol_commit": PROTOCOL_COMMIT,
                  "protocol_sha256": digest(REPO / PROTOCOL), "evaluation_code_commit": git("rev-parse", "HEAD"),
                  "checkpoint_sha256": hashes[f"{run}/best.pt"], "checkpoint_epoch": epochs[run],
                  "expected_input_sha256": inputs, "config_sha256": config_hash, "checkpoint_provenance": recorded,
                  "versions": {"python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__, "sklearn": sklearn.__version__},
                  "execution": {"device": "cuda", "batch_size": 8, "workers": 0, "cpu_threads": 1, "batch_delay": 0.15, "temperature_limit": 75}}
    return config, state, provenance


def reserve(run):
    local, portable = outputs(run)
    for path in (local, portable):
        if path.exists():
            raise FileExistsError(path)
    local.mkdir(parents=True, exist_ok=False)
    portable.mkdir(parents=True, exist_ok=False)
    return local, portable


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


class Tee:
    def __init__(self, console, log):
        self.console, self.log = console, log

    def write(self, value):
        self.console.write(value)
        self.log.write(value)
        self.flush()

    def flush(self):
        self.console.flush()
        self.log.flush()


def summarize(truth, predictions, labels):
    supported = np.unique(truth).tolist()
    return {"count": len(truth), "supported_classes": supported,
            "accuracy": float(np.mean(truth == predictions)),
            "macro_f1": float(f1_score(truth, predictions, labels=labels, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(truth, predictions, labels=list(range(51)), average="weighted", zero_division=0)),
            "balanced_accuracy": float(recall_score(truth, predictions, labels=supported, average="macro", zero_division=0))}


def save_results(destination, truth, logits, identifiers, cameras):
    """Pure reporting: accepts synthetic arrays, never opens any dataset."""
    truth, logits, cameras = np.asarray(truth), np.asarray(logits), np.asarray(cameras)
    require(len(truth) > 0 and logits.shape == (len(truth), 51) and np.isfinite(logits).all(), "Invalid logits")
    require(len(identifiers) == len(truth) == len(cameras) and len(set(identifiers)) == len(truth), "Invalid identifiers")
    require(np.isin(truth, np.arange(51)).all() and np.isin(cameras, list("LMR")).all(), "Invalid labels/cameras")
    predictions = logits.argmax(1)
    metrics = summarize(truth, predictions, list(range(51)))
    top5 = np.argpartition(logits, -5, axis=1)[:, -5:]
    metrics["top5_accuracy"] = float(np.mean(np.any(top5 == truth[:, None], axis=1)))
    per_camera = {}
    for camera in "LMR":
        mask = cameras == camera
        per_camera[camera] = summarize(truth[mask], predictions[mask], np.unique(truth[mask]).tolist()) if mask.any() else {"count": 0, "supported_classes": [], "metrics": None}
    counts = confusion_matrix(truth, predictions, labels=list(range(51)))
    normalized = np.divide(counts, counts.sum(1, keepdims=True), out=np.zeros((51, 51)), where=counts.sum(1, keepdims=True) != 0)
    write_json(destination / "metrics.json", metrics)
    write_json(destination / "per_class.json", classification_report(truth, predictions, labels=list(range(51)), output_dict=True, zero_division=0))
    write_json(destination / "per_camera.json", per_camera)
    write_json(destination / "confusion_matrix.json", {"classes": list(range(51)), "counts": counts.tolist(), "row_normalized": normalized.tolist()})
    errors = sorted([(int(counts[i, j]), i, j) for i in range(51) for j in range(51) if i != j and counts[i, j]], key=lambda row: (-row[0], row[1], row[2]))[:5]
    write_json(destination / "top_confusions.json", [{"count": n, "truth": i, "prediction": j} for n, i, j in errors])
    probabilities = torch.softmax(torch.from_numpy(logits), dim=1).numpy()
    with (destination / "predictions.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "camera", "truth", "prediction", "confidence"])
        writer.writerows(zip(identifiers, cameras, truth, predictions, probabilities[np.arange(len(truth)), predictions]))
    with (destination / "logits.npz").open("xb") as handle:
        np.savez_compressed(handle, logits=logits, truth=truth, sample_id=np.asarray(identifiers), camera=cameras)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(14, 12))
    picture = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    ax.set(xlabel="Predicted class (0–50)", ylabel="True class (0–50)", title="Normalized test confusion matrix")
    fig.colorbar(picture, ax=ax)
    fig.tight_layout()
    with (destination / "confusion_matrix.png").open("xb") as handle:
        fig.savefig(handle, format="png", dpi=180)
    plt.close(fig)
    return metrics


def evaluate(run, config, state, provenance):
    # Test access is confined to this explicitly opted-in execution path.
    require(not git("status", "--porcelain", "--", "code/training", PROTOCOL), "Commit evaluation code first")
    require(torch.cuda.is_available(), "Frozen execution requires CUDA")
    provenance["hardware"] = {"gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda}
    torch.set_num_threads(1)
    set_seed(42)
    device = torch.device("cuda")
    pacing = LaptopPacing(device, 0.15, 75)
    pacing.temperature()
    parent = ROOT / "reports/final_test"
    parent.mkdir(parents=True, exist_ok=True)
    lock = parent / ".evaluation.lock"
    lock.mkdir()
    try:
        local, portable = reserve(run)
        with (local / "evaluation.log").open("x", encoding="utf-8") as log:
            with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
                started = time.perf_counter()
                provenance["started_utc"] = datetime.now(timezone.utc).isoformat()
                write_json(local / "provenance.json", provenance)
                try:
                    manifest = resolve_path(config, "manifest_dir") / "test.csv"
                    require(digest(manifest) == provenance["expected_input_sha256"]["test.csv"], "Test hash mismatch")
                    dataset = SkeletonImageDataset(manifest, representation_directory(resolve_path(config, "generated_dir"), provenance["representation"]), "test", 224)
                    require(len(dataset) == 3219 and len({r["recording_id"] for r in dataset.rows}) == 54, "Test count mismatch")
                    require(len({r["sample_id"] for r in dataset.rows}) == 3219, "Duplicate test IDs")
                    model = create_model(pretrained=False)
                    model.load_state_dict(state["model"], strict=True)
                    model.to(device).eval()
                    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=0)
                    truth, logits, identifiers, cameras = [], [], [], []
                    with torch.no_grad():
                        for batch, (images, labels, sample_ids, camera_names) in enumerate(loader, 1):
                            pacing.wait()
                            logits.append(model(images.to(device)).cpu().numpy())
                            truth.extend(labels.tolist()); identifiers.extend(sample_ids); cameras.extend(camera_names)
                            if batch == 1 or batch % 25 == 0 or batch == len(loader):
                                print(f"{run}: {batch}/{len(loader)} batches", flush=True)
                    metrics = save_results(local, truth, np.concatenate(logits), identifiers, cameras)
                    print(json.dumps(metrics), flush=True)
                    completion = {"status": "complete", "count": len(truth), "seconds": time.perf_counter() - started,
                                  "verified_input_sha256": provenance["expected_input_sha256"],
                                  "completed_utc": datetime.now(timezone.utc).isoformat(),
                                  "artifact_sha256": {p.name: digest(p) for p in local.iterdir() if p.name != "evaluation.log"}}
                    for path in local.iterdir():
                        with (portable / path.name).open("xb") as handle:
                            handle.write(path.read_bytes())
                    write_json(portable / "completion.json", completion)
                    write_json(local / "completion.json", completion)
                except BaseException:
                    traceback.print_exc()
                    write_json(local / "failure.json", {"status": "failed", "seconds": time.perf_counter() - started})
                    raise
    finally:
        lock.rmdir()  # Only our own empty lock; never delete output artifacts.


def aggregate():
    """Build the frozen comparison from saved, complete artifacts only."""
    hashes, inputs, _, _ = frozen_spec()
    rows = []
    for run in RUNS:
        source = outputs(run)[1]
        completion = json.loads((source / "completion.json").read_text(encoding="utf-8"))
        require(completion["status"] == "complete" and completion["count"] == 3219, "Incomplete evaluation")
        for name, expected in completion["artifact_sha256"].items():
            require(digest(source / name) == expected, f"Saved artifact changed: {run}/{name}")
        provenance = json.loads((source / "provenance.json").read_text(encoding="utf-8"))
        require(provenance["checkpoint_sha256"] == hashes[f"{run}/best.pt"]
                and provenance["protocol_commit"] == PROTOCOL_COMMIT
                and provenance["expected_input_sha256"] == inputs, "Saved provenance mismatch")
        metrics = json.loads((source / "metrics.json").read_text(encoding="utf-8"))
        require(metrics["count"] == 3219, "Metric count mismatch")
        rows.append({"run": run, **metrics})
    destination = REPO / "docs/experiments/final_test/comparison"
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / "summary.json", {"split": "test", "protocol_commit": PROTOCOL_COMMIT, "runs": rows})
    keys = ("macro_f1", "accuracy", "top5_accuracy", "weighted_f1", "balanced_accuracy")
    with (destination / "RESULTS.md").open("x", encoding="utf-8") as handle:
        handle.write("# Frozen final test results\n\nSingle seed 42; no error bars or significance claims.\n\n")
        handle.write("| Run | Macro-F1 | Accuracy | Top-5 | Weighted-F1 | Balanced accuracy |\n|---|---:|---:|---:|---:|---:|\n")
        for row in rows:
            handle.write("| " + row["run"] + " | " + " | ".join(f"{100 * row[key]:.2f}%" for key in keys) + " |\n")
        handle.write("\nXYZ ImageNet minus comparator (percentage points):\n\n")
        for row in rows[1:]:
            handle.write(f"- {row['run']}: macro-F1 {100*(rows[0]['macro_f1']-row['macro_f1']):+.2f}; accuracy {100*(rows[0]['accuracy']-row['accuracy']):+.2f}.\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    positions = np.arange(4)
    ax.bar(positions - 0.18, [100*r["macro_f1"] for r in rows], 0.36, label="Macro-F1")
    ax.bar(positions + 0.18, [100*r["accuracy"] for r in rows], 0.36, label="Top-1 accuracy")
    ax.set(xticks=positions, xticklabels=["XYZ ImageNet", "XYZ scratch", "Motion ImageNet", "FFT ImageNet"], ylabel="Test (%)", ylim=(0, 100))
    ax.legend()
    with (destination / "comparison.png").open("xb") as handle:
        fig.savefig(handle, format="png", dpi=180)
    plt.close(fig)
