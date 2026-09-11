"""Summarize which planned experiments have authoritative local results."""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class PlannedRun:
    experiment: str
    description: str
    seed: int | None
    candidates: tuple[str, ...] = ()


PLANNED_RUNS = [
    *[
        PlannedRun("E1", "XYZ, τυχαία αρχικοποίηση, όλα τα βάρη", seed,
                   (f"xyz_scratch_seed{seed}",))
        for seed in (42, 43, 44)
    ],
    *[
        PlannedRun("E2", "XYZ, ImageNet, όλα τα βάρη", seed,
                   (f"xyz_imagenet_full_seed{seed}",))
        for seed in (42, 43, 44)
    ],
    PlannedRun("E3", "XYZ, ImageNet, μόνο κεφαλή", 42,
               ("xyz_imagenet_head_seed42",)),
    PlannedRun("E3", "XYZ, ImageNet, μόνο κεφαλή", 43,
               ("xyz_imagenet_head_seed43_continued", "xyz_imagenet_head_seed43")),
    PlannedRun("E3", "XYZ, ImageNet, μόνο κεφαλή", 44,
               ("xyz_imagenet_head_seed44",)),
    *[
        PlannedRun("E4", "XYZ, ImageNet, τελευταίο block και κεφαλή", seed,
                   (f"xyz_imagenet_partial_seed{seed}",))
        for seed in (42, 43, 44)
    ],
    PlannedRun("E5", "Κίνηση, τυχαία αρχικοποίηση", 42, ("motion_scratch_seed42",)),
    PlannedRun("E6", "Κίνηση, ImageNet", 42, ("motion_imagenet_full_seed42",)),
    PlannedRun("E7", "FFT magnitude, τυχαία αρχικοποίηση", 42, ("fft_scratch_seed42",)),
    PlannedRun("E8", "FFT magnitude, ImageNet", 42, ("fft_imagenet_full_seed42",)),
]


def read_run(report_root: Path, run: PlannedRun) -> dict:
    """Return status for the first usable candidate, preferring continuations."""
    for name in run.candidates:
        directory = report_root / name
        history_path = directory / "training_history.csv"
        provenance_path = directory / "provenance.json"
        if not history_path.exists() or not provenance_path.exists():
            continue
        with history_path.open(encoding="utf-8", newline="") as handle:
            history = list(csv.DictReader(handle))
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        requested = provenance.get("arguments", {}).get("epochs")
        requested = int(requested) if requested not in (None, "None", "") else None
        log_path = report_root / f"{name}.log"
        log = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
        completed = bool(history) and (
            requested is not None and len(history) >= requested
            or "Early stopping" in log
        )
        best = max(history, key=lambda row: float(row["validation_macro_f1"])) if history else None
        result = {
            "experiment": run.experiment,
            "description": run.description,
            "seed": run.seed,
            "status": "complete" if completed else "interrupted",
            "run": name,
            "epochs_completed": len(history),
            "epochs_requested": requested,
        }
        if best:
            result.update({
                "best_epoch": int(best["epoch"]) + 1,
                "validation_macro_f1": float(best["validation_macro_f1"]),
            })
        if provenance.get("resume_note"):
            result["continuation"] = "epoch-boundary; not bitwise identical"
        return result
    return {
        "experiment": run.experiment,
        "description": run.description,
        "seed": run.seed,
        "status": "not_started",
        "run": None,
    }


def build_status(report_root: Path) -> dict:
    runs = [read_run(report_root, planned) for planned in PLANNED_RUNS]
    counted = [run for run in runs if run["seed"] is not None]
    completed = sum(run["status"] == "complete" for run in counted)
    prepared = []
    for representation in ("motion", "fft"):
        verification = report_root / f"generated_verification_{representation}.json"
        if verification.exists():
            data = json.loads(verification.read_text(encoding="utf-8"))
            if data.get("problem_count") == 0 and all(
                data.get("verified", {}).get(split, 0) > 0
                for split in ("train", "validation", "test")
            ):
                prepared.append(representation)
    return {
        "scope": "Validation experiments only; smoke tests and historical baselines excluded.",
        "runs": runs,
        "summary": {
            "completed_seed_runs": completed,
            "planned_seed_runs": len(counted),
            "interrupted_seed_runs": sum(run["status"] == "interrupted" for run in counted),
            "not_started_seed_runs": sum(run["status"] == "not_started" for run in counted),
            "representation_groups_not_started": [
                run["experiment"] for run in runs
                if run["experiment"] in ("E5", "E6", "E7", "E8")
                and run["status"] == "not_started"
            ],
            "prepared_representations": prepared,
            "representation_implementation": "available; see preparation and run status",
            "final_test_evaluation": "not_run",
        },
    }


def markdown_report(status: dict) -> str:
    labels = {"complete": "ολοκληρώθηκε", "interrupted": "μη ολοκληρωμένη",
              "not_started": "δεν ξεκίνησε"}
    lines = [
        "# Κατάσταση πειραμάτων",
        "",
        "Το αρχείο παράγεται από τα τοπικά histories, provenance και logs. "
        "Δεν θεωρεί φάκελο ή checkpoint από μόνο του απόδειξη ολοκλήρωσης.",
        "",
        "| Πείραμα | Ρύθμιση | Seed | Κατάσταση | Εκτέλεση | Καλύτερο validation macro-F1 |",
        "|---|---|---:|---|---|---:|",
    ]
    for run in status["runs"]:
        seed = "—" if run["seed"] is None else str(run["seed"])
        name = run["run"] or "—"
        score = (f"{100 * run['validation_macro_f1']:.2f}% (εποχή {run['best_epoch']})"
                 if "validation_macro_f1" in run else "—")
        lines.append(
            f"| {run['experiment']} | {run['description']} | {seed} | "
            f"{labels[run['status']]} | `{name}` | {score} |"
        )
    summary = status["summary"]
    lines.extend([
        "",
        "## Σύνοψη",
        "",
        f"- Ολοκληρωμένες προγραμματισμένες εκτελέσεις με seed: "
        f"{summary['completed_seed_runs']}/{summary['planned_seed_runs']}.",
        f"- Μη ολοκληρωμένες (ενεργές ή διακομμένες): {summary['interrupted_seed_runs']}. "
        f"Δεν έχουν ξεκινήσει: {summary['not_started_seed_runs']}.",
        "- Αναπαραστάσεις με ολοκληρωμένη επαλήθευση εικόνων: "
        + (", ".join(summary["prepared_representations"]) or "καμία") + ".",
        "- Η τελική αξιολόγηση στο test set δεν έχει εκτελεστεί. Το test παραμένει "
        "κλειστό μέχρι να παγώσει η επιλογή μοντέλου.",
        "- Η συνέχεια του E3/seed 43 έγινε σε όριο εποχής και καταγράφεται ως "
        "συνέχεια, όχι ως bitwise ίδια αδιάλειπτη εκτέλεση.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-root", type=Path, default=ROOT / "reports")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    status = build_status(args.report_root)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "experiment_status.json").write_text(
        json.dumps(status, indent=2) + "\n", encoding="utf-8")
    (args.output / "EXPERIMENT_STATUS.md").write_text(
        markdown_report(status), encoding="utf-8")
    print(json.dumps(status["summary"], indent=2))


if __name__ == "__main__":
    main()
