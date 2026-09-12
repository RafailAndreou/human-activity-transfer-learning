"""Audit saved seed-42 comparisons without inference or training, then report."""

import csv
import hashlib
import json
import math
import re
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT.parents[1] / "docs/experiments/representations"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(name, representation, scratch):
    directory = ROOT / "reports" / name
    history_path = directory / "training_history.csv"
    with history_path.open(newline="", encoding="utf-8") as handle:
        rows = [{key: value if key == "stage" else float(value)
                 for key, value in row.items()} for row in csv.DictReader(handle)]
    provenance = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
    args = provenance["arguments"]
    assert args["seed"] == 42 and args["strategy"] == "all"
    assert args["no_pretrained"] == scratch and not args["smoke_test"]
    assert args.get("representation", "xyz") == representation
    assert args["run_name"] == name and args["resume"] is None
    assert rows and [row["epoch"] for row in rows] == list(range(len(rows)))
    assert all(math.isfinite(value) for row in rows for key, value in row.items() if key != "stage")
    best = max(rows, key=lambda row: row["validation_macro_f1"])
    log_path = ROOT / "reports" / f"{name}.log"
    log = log_path.read_text(encoding="utf-8", errors="replace")
    assert "Traceback (most recent call last)" not in log
    logged_rows = [json.loads(block) for block in re.findall(r'^\{\s*"epoch".*?^\}', log, re.M | re.S)]
    assert logged_rows == rows, f"Log/history mismatch: {name}"
    early = log.rstrip().endswith("Early stopping")
    assert len(rows) == args["epochs"] or early
    if early:
        assert len(rows) - 1 - best["epoch"] == provenance["config"]["training"]["patience"]
    for filename, expected in provenance["input_sha256"].items():
        assert digest(ROOT / "manifests" / filename) == expected, filename
    checkpoints = {}
    for kind, epoch in (("best", int(best["epoch"])), ("last", len(rows) - 1)):
        path = ROOT / "checkpoints" / name / f"{kind}.pt"
        state = torch.load(path, map_location="cpu", weights_only=False)
        assert state["epoch"] == epoch and state["classes"] == 51
        assert state["provenance"] == provenance and state["stage"] == "all"
        assert state["history"] == rows[:epoch + 1]
        assert state["best_macro_f1"] == best["validation_macro_f1"]
        assert state["optimizer"]["state"]
        assert all(torch.isfinite(value).all().item() for value in state["model"].values())
        checkpoints[kind] = {"sha256": digest(path), "epoch": epoch + 1}
        del state
    return {
        "run": name, "representation": representation, "initialization": "scratch" if scratch else "ImageNet",
        "epochs_completed": len(rows), "stop_reason": "early_stopping" if early else "budget_completed",
        "best_epoch": int(best["epoch"]) + 1,
        "best": best, "last": rows[-1],
        "minimum_validation_loss": min(row["validation_loss"] for row in rows),
        "minimum_validation_loss_epoch": int(min(rows, key=lambda row: row["validation_loss"])["epoch"]) + 1,
        "recorded_epoch_minutes": sum(row["seconds"] for row in rows) / 60,
        "cooling_pauses": log.count("Cooling pause:"),
        "checkpoints": checkpoints, "history_sha256": digest(history_path), "log_sha256": digest(log_path),
        "input_sha256": provenance["input_sha256"], "git_commit": provenance["git_commit"],
        "arguments": args, "training_config": provenance["config"]["training"],
        "torch_version": provenance["torch_version"],
    }, rows


def main():
    torch.set_num_threads(1)
    results, histories = [], {}
    for representation in ("xyz", "motion", "fft"):
        for method in ("scratch", "imagenet_full"):
            name = f"{representation}_{method}_seed42"
            result, rows = audit(name, representation, method == "scratch")
            results.append(result)
            histories[name] = rows
    for result in results:
        for filename in ("train.csv", "validation.csv"):
            assert result["input_sha256"][filename] == results[0]["input_sha256"][filename]
        assert result["training_config"] == results[0]["training_config"]
        assert result["torch_version"] == results[0]["torch_version"]
    for index in (0, 2, 4):
        assert results[index]["input_sha256"] == results[index + 1]["input_sha256"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summary = {"split": "validation", "seed": 42, "selection": "maximum validation macro-F1",
               "audit": "Logs, contiguous finite histories, current input hashes, best/last checkpoint histories, provenance and finite model tensors verified.",
               "runs": results,
               "limitations": ["One seed for motion/FFT; no significance claim.",
                               "Training metrics are accumulated during optimization, not a separate frozen-model evaluation.",
                               "Recorded epoch times include pacing/cooling; not a fair computational-speed comparison.",
                               "XYZ used an older code commit and worker/thread settings; core model and optimization logic are unchanged, but runs are not bitwise matched.",
                               "Provenance hashes manifests and normalization, not every generated image; historical image contents cannot be independently proven from these hashes.",
                               "Validation-selected checkpoints; locked test not evaluated."]}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    for name, rows in histories.items():
        with (OUTPUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    lines = ["# Σύγκριση αναπαραστάσεων — seed 42", "",
             "Μόνο validation. Accuracy στην εποχή μέγιστης macro-F1. Εποχές από 1.", "",
             "| Αναπαράσταση | Αρχικοποίηση | Macro-F1 (%) | Accuracy (%) | Καλύτερη εποχή | Ολοκληρωμένες εποχές |",
             "|---|---|---:|---:|---:|---:|"]
    for result in results:
        best = result["best"]
        lines.append(f"| {result['representation']} | {result['initialization']} | {100*best['validation_macro_f1']:.2f} | {100*best['validation_accuracy']:.2f} | {result['best_epoch']} | {result['epochs_completed']} |")
    lines += ["", "## Έλεγχος και όρια", "", summary["audit"], "", *[f"- {item}" for item in summary["limitations"]], "",
              "## Συμπεριφορά εκπαίδευσης", "",
              "| Εκτέλεση | Train accuracy στην επιλογή (%) | Τελική val F1 (%) | Val loss στην επιλογή / τελική | Λεπτά epochs |",
              "|---|---:|---:|---:|---:|"]
    for result in results:
        best, last = result["best"], result["last"]
        lines.append(f"| {result['run']} | {100*best['train_accuracy']:.2f} | {100*last['validation_macro_f1']:.2f} | {best['validation_loss']:.3f} / {last['validation_loss']:.3f} | {result['recorded_epoch_minutes']:.1f} |")
    lines += ["", "## Ερμηνεία", "",
              "Όλες οι E5–E8 ολοκληρώθηκαν με το προκαθορισμένο early stopping: επτά εποχές χωρίς νέα μέγιστη macro-F1. Δεν απαιτούνταν συμπλήρωση 25 εποχών.", ""]
    for index in (0, 2, 4):
        scratch, pretrained = results[index:index + 2]
        gain = 100 * (pretrained["best"]["validation_macro_f1"] - scratch["best"]["validation_macro_f1"])
        lines.append(f"- {scratch['representation']}: όφελος ImageNet {gain:.2f} ποσοστιαίες μονάδες macro-F1.")
    lines += ["", "Στον ίδιο διαχωρισμό και seed η κατάταξη είναι XYZ > κίνηση > FFT και για τις δύο αρχικοποιήσεις. Η προεκπαίδευση βοηθά όλες τις αναπαραστάσεις, χωρίς να ανατρέπει αυτήν την κατάταξη.",
              "Η υψηλή train accuracy και η αύξηση validation loss μετά την καλύτερη επιλογή είναι ενδείξεις υπερπροσαρμογής, εντονότερες στο FFT. Η χαμηλότερη validation loss δεν συμπίπτει αναγκαστικά με τη μέγιστη macro-F1: η επιλογή παραμένει βάσει του προκαθορισμένου κριτηρίου macro-F1.",
              "Το FFT magnitude χάνει τη φάση, αλλά τα αποτελέσματα δεν απομονώνουν την αιτία της υστέρησής του. Δεν αποδεικνύουν ότι το FFT γενικά είναι κατώτερο ούτε αξιοπιστία σε webcam.",
              "Η σύγκριση χρόνων δεν είναι ισότιμη λόγω διαφορετικού pacing και περιβάλλοντος εκτέλεσης. Δεν καταγράφηκαν cooling pauses στις τέσσερις νέες εκτελέσεις.", "",
              "## Επόμενο βήμα", "",
              "Πάγωμα γραπτού σχεδίου τελικής αξιολόγησης: XYZ/ImageNet πλήρους προσαρμογής ως κύρια ρύθμιση, με προκαθορισμένα checkpoints, συγκρίσεις και μετρικές πριν από οποιαδήποτε πρόσβαση στο κλειδωμένο test. Δεν ξεκίνησε νέα εκπαίδευση ή test evaluation."]
    (OUTPUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print((OUTPUT / "RESULTS.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
