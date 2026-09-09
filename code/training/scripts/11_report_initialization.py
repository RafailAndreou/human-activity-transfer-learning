"""Export audited validation histories and figures for one completed comparison."""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_run(name):
    directory = ROOT / "reports" / name
    history_path = directory / "training_history.csv"
    with history_path.open(encoding="utf-8", newline="") as handle:
        history = list(csv.DictReader(handle))
    provenance = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
    log = (ROOT / "reports" / f"{name}.log").read_text(encoding="utf-8", errors="replace")
    epochs = int(provenance["arguments"]["epochs"])
    if not history or (len(history) < epochs and "Early stopping" not in log):
        raise ValueError(f"Run may still be incomplete: {name}")
    if [int(row["epoch"]) for row in history] != list(range(len(history))):
        raise ValueError(f"Non-contiguous epochs: {name}")
    best = max(history, key=lambda row: float(row["validation_macro_f1"]))
    checkpoint = ROOT / "checkpoints" / name / "best.pt"
    return history, provenance, {
        "run": name,
        "epochs_completed": len(history),
        "best_epoch": int(best["epoch"]) + 1,
        "validation_accuracy": float(best["validation_accuracy"]),
        "validation_macro_f1": float(best["validation_macro_f1"]),
        "train_accuracy_at_selected_epoch": float(best["train_accuracy"]),
        "recorded_epoch_minutes": sum(float(row["seconds"]) for row in history) / 60,
        "history_sha256": digest(history_path),
        "checkpoint_sha256": digest(checkpoint),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    names = [f"xyz_{method}_seed{args.seed}" for method in ("scratch", "imagenet_full")]
    runs = [read_run(name) for name in names]
    first, second = [run[1] for run in runs]
    for field in ("input_sha256", "config", "torch_version", "device"):
        if first[field] != second[field]:
            raise ValueError(f"Incompatible comparison: {field}")
    for field in ("strategy", "epochs", "seed", "smoke_test"):
        if first["arguments"][field] != second["arguments"][field]:
            raise ValueError(f"Incompatible comparison: {field}")
    if first["arguments"]["smoke_test"] or second["arguments"]["smoke_test"]:
        raise ValueError("Smoke tests cannot be reported as experiments")
    if not first["arguments"]["no_pretrained"] or second["arguments"]["no_pretrained"]:
        raise ValueError("Expected scratch then ImageNet initialization")
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    summaries = [run[2] for run in runs]
    gain = 100 * (summaries[1]["validation_macro_f1"] - summaries[0]["validation_macro_f1"])
    result = {"seed": args.seed, "split": "validation", "selection": "maximum validation macro-F1",
              "runs": summaries, "macro_f1_gain_percentage_points": gain,
              "limitations": ["One seed; no statistical significance claim.",
                              "Epoch time excludes startup and checkpoint writes.",
                              "Validation selection is not final test evaluation."]}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name in names:
        shutil.copyfile(ROOT / "reports" / name / "training_history.csv",
                        output / f"{name}.csv")
        # Omit local absolute paths from the portable provenance snapshot.
    (output / "input_provenance.json").write_text(json.dumps({
        "input_sha256": first["input_sha256"],
        "run_commits": {name: run[1]["git_commit"] for name, run in zip(names, runs)},
        "torch_version": first["torch_version"],
    }, indent=2) + "\n", encoding="utf-8")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.7), constrained_layout=True)
    for (history, _, summary), label, color in zip(
            runs, ("Τυχαία αρχικοποίηση", "Προεκπαίδευση ImageNet"), ("#3975a6", "#bd542f")):
        epochs = [int(row["epoch"]) + 1 for row in history]
        axes[0].plot(epochs, [100 * float(row["validation_macro_f1"]) for row in history],
                     color=color, label=label)
        axes[0].scatter(summary["best_epoch"], 100 * summary["validation_macro_f1"], color=color)
        for split, style in (("train", "--"), ("validation", "-")):
            axes[1].plot(epochs, [100 * float(row[f"{split}_accuracy"]) for row in history],
                         style, color=color, label=f"{label} — {split}")
            axes[2].plot(epochs, [float(row[f"{split}_loss"]) for row in history],
                         style, color=color)
    for ax, title, ylabel in zip(axes,
            ("Επιλογή checkpoint", "Ακρίβεια ταξινόμησης", "Απώλεια cross-entropy"),
            ("Validation macro-F1 (%)", "Accuracy (%)", "Loss")):
        ax.set(title=title, xlabel="Εποχή", ylabel=ylabel)
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=7)
    fig.suptitle(f"XYZ / ResNet-18 — seed {args.seed} — αποτελέσματα validation")
    fig.savefig(output / "learning_curves.png", dpi=180)
    fig.savefig(output / "learning_curves.svg")
    plt.close(fig)
    lines = [
        f"# Σύγκριση αρχικοποίησης — seed {args.seed}",
        "", "Checkpoint επιλεγμένο με μέγιστη validation macro-F1.",
        "", "| Αρχικοποίηση | Accuracy (%) | Macro-F1 (%) | Εποχή | Χρόνος epochs (λεπτά) |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, row in zip(("Τυχαία", "ImageNet"), summaries):
        lines.append(f"| {label} | {100*row['validation_accuracy']:.2f} | "
                     f"{100*row['validation_macro_f1']:.2f} | {row['best_epoch']} | "
                     f"{row['recorded_epoch_minutes']:.2f} |")
    lines += ["", f"Διαφορά macro-F1: {gain:.2f} ποσοστιαίες μονάδες υπέρ ImageNet.",
              "", "Μία εκτέλεση ανά μέθοδο. Δεν τεκμηριώνεται στατιστική σημαντικότητα.",
              "Οι χρόνοι εξαιρούν αρχικοποίηση και εγγραφή checkpoints.",
              "Τα αποτελέσματα δεν αφορούν το test set.",
              "", "![Καμπύλες μάθησης](learning_curves.png)", ""]
    (output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
