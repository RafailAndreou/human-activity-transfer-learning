"""Build a portable three-seed validation report from completed experiment logs."""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(args.seeds) < 2:
        parser.error("Provide at least two distinct seeds")
    args.output.mkdir(parents=True, exist_ok=True)
    summaries = []
    fingerprints = []
    for seed in args.seeds:
        destination = args.output / f"seed{seed}"
        subprocess.run([
            sys.executable, "-B", str(Path(__file__).with_name("11_report_initialization.py")),
            "--seed", str(seed), "--output", str(destination),
        ], check=True, stdout=subprocess.DEVNULL)
        summaries.append(json.loads((destination / "summary.json").read_text()))
        fingerprints.append(json.loads((destination / "input_provenance.json").read_text())["input_sha256"])
    if any(value != fingerprints[0] for value in fingerprints):
        raise ValueError("Seeds used different input files")
    result = {"split": "validation", "seeds": args.seeds,
              "standard_deviation": "sample standard deviation (n-1)",
              "methods": {}, "paired_macro_f1_gains_pp": []}
    labels = ("Τυχαία αρχικοποίηση", "ImageNet")
    for index, method in enumerate(("scratch", "imagenet")):
        method_rows = [summary["runs"][index] for summary in summaries]
        result["methods"][method] = {"runs": method_rows}
        for metric in ("validation_accuracy", "validation_macro_f1", "recorded_epoch_minutes"):
            values = [row[metric] for row in method_rows]
            result["methods"][method][metric] = {
                "mean": statistics.mean(values), "sd": statistics.stdev(values)}
    gains = [summary["macro_f1_gain_percentage_points"] for summary in summaries]
    result["paired_macro_f1_gains_pp"] = gains
    result["mean_gain_pp"] = statistics.mean(gains)
    result["gain_sd_pp"] = statistics.stdev(gains)
    result["limitations"] = [
        "Only three optimization seeds on one fixed data split.",
        "Checkpoints selected using validation; no test results.",
        "No statistical-significance or population-generalization claim.",
    ]
    (args.output / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    for seed, summary in zip(args.seeds, summaries):
        values = [100 * row["validation_macro_f1"] for row in summary["runs"]]
        ax.plot([0, 1], values, marker="o", label=f"seed {seed}")
    ax.set(xticks=[0, 1], xticklabels=labels, ylabel="Validation macro-F1 (%)",
           title="Επίδραση αρχικοποίησης — τρεις επαναλήψεις", xlim=(-0.2, 1.2))
    ax.grid(axis="y", alpha=0.2)
    ax.legend()
    fig.savefig(args.output / "paired_seeds.png", dpi=180)
    fig.savefig(args.output / "paired_seeds.svg")
    plt.close(fig)
    lines = ["# Αποτελέσματα τριών seeds", "",
             "| Seed | Τυχαία macro-F1 (%) | ImageNet macro-F1 (%) | Διαφορά (π.μ.) |",
             "|---|---:|---:|---:|"]
    for seed, summary, gain in zip(args.seeds, summaries, gains):
        values = [100 * row["validation_macro_f1"] for row in summary["runs"]]
        lines.append(f"| {seed} | {values[0]:.2f} | {values[1]:.2f} | {gain:.2f} |")
    lines.extend(["", "| Μέθοδος | Accuracy (%) | Macro-F1 (%) |",
                  "|---|---:|---:|"])
    for method, label in zip(("scratch", "imagenet"), labels):
        metrics = result["methods"][method]
        cells = [f"{100*metrics[key]['mean']:.2f} ± {100*metrics[key]['sd']:.2f}"
                 for key in ("validation_accuracy", "validation_macro_f1")]
        lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
    lines.extend(["", "Μέσος όρος ± δειγματική τυπική απόκλιση (n−1).",
                  f"Μέση διαφορά macro-F1: {result['mean_gain_pp']:.2f} ποσοστιαίες μονάδες.",
                  "Οι τρεις επαναλήψεις χρησιμοποιούν τον ίδιο διαχωρισμό δεδομένων.",
                  "Δεν αποτελούν τρεις ανεξάρτητους διαχωρισμούς ή τελική αξιολόγηση test.",
                  "", "![Σύγκριση seeds](paired_seeds.png)", ""])
    (args.output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "methods"}, indent=2))


if __name__ == "__main__":
    main()
