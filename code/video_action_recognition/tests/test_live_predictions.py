"""Prediction stability checks without opening the camera."""

import sys
import unittest
from collections import deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.demo import _smooth_prediction
from src.predictor import ActionPrediction


class LivePredictionTests(unittest.TestCase):
    def history(self, classes):
        return deque([[ActionPrediction(label, str(label), 0.9)] for label in classes])

    def test_waits_for_three_updates(self):
        self.assertIsNone(_smooth_prediction(self.history([1, 1])))

    def test_conflicting_actions_are_uncertain(self):
        self.assertIsNone(_smooth_prediction(self.history([1, 2, 3, 1, 2])))

    def test_agreement_preserves_score(self):
        result = _smooth_prediction(self.history([1, 1, 1]))
        self.assertEqual(result.class_id, 1)
        self.assertAlmostEqual(result.confidence, 0.9)

    def test_disagreement_reduces_score(self):
        result = _smooth_prediction(self.history([1, 2, 1, 2, 1]))
        self.assertEqual(result.class_id, 1)
        self.assertAlmostEqual(result.confidence, 0.54)


if __name__ == "__main__":
    unittest.main()
