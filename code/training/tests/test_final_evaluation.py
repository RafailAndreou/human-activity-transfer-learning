"""Synthetic reporting and guarded dry-run tests; never open test data."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import final_evaluation as final


class FinalEvaluationTests(unittest.TestCase):
    def test_synthetic_metrics_and_artifacts(self):
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder)
            logits = np.full((3, 51), -10.0, dtype=np.float32)
            logits[0, 0] = logits[1, 0] = logits[2, 2] = 10
            logits[1, 1] = 5
            result = final.save_results(destination, [0, 1, 2], logits, ["a", "b", "c"], ["L", "M", "R"])
            self.assertAlmostEqual(result["accuracy"], 2 / 3)
            self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 1) / 51)
            self.assertAlmostEqual(result["balanced_accuracy"], 2 / 3)
            self.assertEqual(result["top5_accuracy"], 1)
            cameras = json.loads((destination / "per_camera.json").read_text())
            self.assertEqual(cameras["L"]["macro_f1"], 1)
            self.assertEqual(cameras["M"]["macro_f1"], 0)
            matrix = json.loads((destination / "confusion_matrix.json").read_text())
            self.assertEqual(np.asarray(matrix["counts"]).sum(), 3)
            self.assertEqual(matrix["counts"][1][0], 1)
            with np.load(destination / "logits.npz", allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["logits"], logits)
                self.assertEqual(saved["sample_id"].tolist(), ["a", "b", "c"])
            before = final.digest(destination / "metrics.json")
            with self.assertRaises(FileExistsError):
                final.save_results(destination, [0, 1, 2], logits, ["a", "b", "c"], ["L", "M", "R"])
            self.assertEqual(before, final.digest(destination / "metrics.json"))

    def test_reservation_never_reuses_either_destination(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = Path(folder) / "local", Path(folder) / "portable"
            with patch.object(final, "outputs", return_value=paths):
                final.reserve("synthetic")
                with self.assertRaises(FileExistsError):
                    final.reserve("synthetic")

    def test_bad_logits_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                final.save_results(Path(folder), [0], np.full((1, 51), np.nan), ["a"], ["L"])
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_all_real_preflights_cannot_open_locked_test(self):
        original_open = Path.open
        def guarded_open(path, *args, **kwargs):
            if path.name == "test.csv" or "test" in path.parts:
                raise AssertionError(f"Dry run attempted test access: {path}")
            return original_open(path, *args, **kwargs)
        with patch.object(Path, "open", guarded_open), patch.object(final, "SkeletonImageDataset", side_effect=AssertionError("Dataset access")):
            for run in final.RUNS:
                final.preflight(run)

    def test_checkpoint_mismatch_rejected_before_deserialization(self):
        original_digest = final.digest
        def changed_hash(path):
            return "0" * 64 if Path(path).suffix == ".pt" else original_digest(path)
        with patch.object(final, "digest", side_effect=changed_hash), patch.object(final.torch, "load") as load:
            with self.assertRaisesRegex(ValueError, "Checkpoint hash"):
                final.preflight(final.RUNS[0])
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
