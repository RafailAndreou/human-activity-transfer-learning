import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.timed_recording import build_timed_pose_sequence


class TimedRecordingTests(unittest.TestCase):
    def make_sequence(self, fps):
        times = np.arange(0, 3 + 1 / fps, 1 / fps)
        world = np.zeros((len(times), 33, 3), dtype=np.float32)
        world[:, :, 0] = times[:, None]
        image = world.copy()
        visibility = np.ones((len(times), 33), dtype=np.float32)
        detected = np.ones(len(times), dtype=bool)
        return build_timed_pose_sequence(
            times, world, image, visibility, detected, 3, 640, 480, "test"
        )

    def test_duration_uses_timestamps_at_different_frame_rates(self):
        for fps in (10, 30):
            sequence, elapsed = self.make_sequence(fps)
            self.assertAlmostEqual(elapsed[-1], 3)
            self.assertAlmostEqual(sequence.fps, fps, places=5)
            np.testing.assert_allclose(sequence.world[:, 0, 0], elapsed, atol=1e-6)

    def test_missing_frame_is_interpolated_before_resampling(self):
        times = np.linspace(0, 3, 31)
        world = np.ones((31, 33, 3), dtype=np.float32)
        image = world.copy()
        visibility = np.ones((31, 33), dtype=np.float32)
        detected = np.ones(31, dtype=bool)
        detected[15] = False
        world[15] = 0
        image[15] = 0
        sequence, _ = build_timed_pose_sequence(
            times, world, image, visibility, detected, 3, 640, 480, "test"
        )
        np.testing.assert_allclose(sequence.world, 1)

    def test_short_recording_is_rejected(self):
        times = np.linspace(0, 2, 21)
        values = np.ones((21, 33, 3), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "shorter"):
            build_timed_pose_sequence(
                times, values, values, np.ones((21, 33)), np.ones(21, bool),
                3, 640, 480, "test",
            )
