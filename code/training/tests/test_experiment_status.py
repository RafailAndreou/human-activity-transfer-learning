from __future__ import annotations

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "14_report_experiment_status.py"
SPEC = importlib.util.spec_from_file_location("experiment_status", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def write_run(root: Path, name: str, rows: int, epochs: int, early_stop: bool = False):
    directory = root / name
    directory.mkdir(parents=True)
    with (directory / "training_history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "validation_macro_f1"])
        writer.writeheader()
        for epoch in range(rows):
            writer.writerow({"epoch": epoch, "validation_macro_f1": 0.5 + epoch / 100})
    (directory / "provenance.json").write_text(json.dumps({
        "arguments": {"epochs": epochs},
    }), encoding="utf-8")
    if early_stop:
        (root / f"{name}.log").write_text("Early stopping\n", encoding="utf-8")


class ExperimentStatusTests(unittest.TestCase):
    def test_full_budget_is_complete(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_run(root, "run", rows=3, epochs=3)
            planned = MODULE.PlannedRun("E", "test", 42, ("run",))
            result = MODULE.read_run(root, planned)
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["best_epoch"], 3)

    def test_early_stopping_is_complete(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_run(root, "run", rows=2, epochs=5, early_stop=True)
            planned = MODULE.PlannedRun("E", "test", 42, ("run",))
            self.assertEqual(MODULE.read_run(root, planned)["status"], "complete")

    def test_partial_history_is_interrupted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_run(root, "run", rows=2, epochs=5)
            planned = MODULE.PlannedRun("E", "test", 42, ("run",))
            self.assertEqual(MODULE.read_run(root, planned)["status"], "interrupted")

    def test_first_existing_candidate_is_used(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write_run(root, "continued", rows=5, epochs=5)
            write_run(root, "original", rows=2, epochs=5)
            planned = MODULE.PlannedRun("E", "test", 43, ("continued", "original"))
            self.assertEqual(MODULE.read_run(root, planned)["run"], "continued")


if __name__ == "__main__":
    unittest.main()
