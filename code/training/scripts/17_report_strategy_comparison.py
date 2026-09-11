"""Summarize the three ImageNet fine-tuning strategies across seeds."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "full": {seed: f"xyz_imagenet_full_seed{seed}" for seed in (42, 43, 44)},
    "partial": {seed: f"xyz_imagenet_partial_seed{seed}" for seed in (42, 43, 44)},
    "head": {
        42: "xyz_imagenet_head_seed42",
        43: "xyz_imagenet_head_seed43_continued",
        44: "xyz_imagenet_head_seed44",
    },
}
LABELS = {
    "full": "Πλήρης προσαρμογή",
    "partial": "Τελευταίο block και κεφαλή",
    "head": "Μόνο κεφαλή",
}


def read_best(report_root: Path, run_name: str) -> tuple[dict, dict]:
    directory = report_root / run_name
    with (directory / "training_history.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No completed epochs found for {run_name}")
    best = max(rows, key=lambda row: float(row["validation_macro_f1"]))
    provenance = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
    result = {
        "run": run_name,
        "epoch": int(best["epoch"]) + 1,
        "validation_macro_f1": float(best["validation_macro_f1"]),
        "validation_accuracy": float(best["validation_accuracy"]),
    }
    return result, provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-root", type=Path, default=ROOT / "reports")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    result = {
        "split": "validation",
        "seeds": [42, 43, 44],
        "standard_deviation": "sample standard deviation (n-1)",
        "strategies": {},
    }
    fingerprints = []
    for strategy, runs in RUNS.items():
        rows = []
        for seed, run_name in runs.items():
            row, provenance = read_best(args.report_root, run_name)
            row["seed"] = seed
            rows.append(row)
            fingerprints.append(provenance["input_sha256"])
        values = [row["validation_macro_f1"] for row in rows]
        result["strategies"][strategy] = {
            "runs": rows,
            "validation_macro_f1": {
                "mean": statistics.mean(values),
                "sd": statistics.stdev(values),
            },
        }
    if any(value != fingerprints[0] for value in fingerprints):
        raise ValueError("Strategy runs used different input files")

    full_mean = result["strategies"]["full"]["validation_macro_f1"]["mean"]
    result["full_gain_over_partial_pp"] = 100 * (
        full_mean - result["strategies"]["partial"]["validation_macro_f1"]["mean"])
    result["full_gain_over_head_pp"] = 100 * (
        full_mean - result["strategies"]["head"]["validation_macro_f1"]["mean"])
    result["limitations"] = [
        "Three optimization seeds on one fixed validation split.",
        "Head-only uses a different learning rate from partial and full fine-tuning.",
        "No test-set results are included.",
    ]
    (args.output / "summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    x_values = range(len(RUNS))
    for seed in result["seeds"]:
        values = [
            100 * next(row["validation_macro_f1"] for row in result["strategies"][strategy]["runs"]
                       if row["seed"] == seed)
            for strategy in RUNS
        ]
        ax.plot(x_values, values, marker="o", linewidth=1.5, label=f"seed {seed}")
    ax.set(
        xticks=list(x_values),
        xticklabels=[LABELS[strategy] for strategy in RUNS],
        ylabel="Validation macro-F1 (%)",
        title="Στρατηγικές προσαρμογής — τρεις επαναλήψεις",
    )
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.savefig(args.output / "strategy_comparison.png", dpi=180)
    fig.savefig(args.output / "strategy_comparison.svg")
    plt.close(fig)

    lines = [
        "# Σύγκριση στρατηγικών προσαρμογής",
        "",
        "| Στρατηγική | Seed 42 (%) | Seed 43 (%) | Seed 44 (%) | Μέσος όρος ± τ.α. (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for strategy, details in result["strategies"].items():
        values = [100 * row["validation_macro_f1"] for row in details["runs"]]
        metric = details["validation_macro_f1"]
        lines.append(
            f"| {LABELS[strategy]} | {values[0]:.2f} | {values[1]:.2f} | {values[2]:.2f} | "
            f"{100 * metric['mean']:.2f} ± {100 * metric['sd']:.2f} |")
    lines.extend([
        "",
        "Μέσος όρος ± δειγματική τυπική απόκλιση (n−1).",
        f"Πλήρης έναντι μερικής προσαρμογής: {result['full_gain_over_partial_pp']:.2f} π.μ.",
        f"Πλήρης προσαρμογή έναντι μόνο κεφαλής: {result['full_gain_over_head_pp']:.2f} π.μ.",
        "Οι τιμές προέρχονται από checkpoints επιλεγμένα στο validation· δεν είναι test αποτελέσματα.",
        "",
        "![Σύγκριση στρατηγικών](strategy_comparison.png)",
        "",
    ])
    (args.output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({
        "full_gain_over_partial_pp": result["full_gain_over_partial_pp"],
        "full_gain_over_head_pp": result["full_gain_over_head_pp"],
    }, indent=2))


if __name__ == "__main__":
    main()
