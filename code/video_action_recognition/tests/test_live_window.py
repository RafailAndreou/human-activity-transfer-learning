import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.live_window import LivePoseWindow


class LiveWindowTests(unittest.TestCase):
    def add(self, window, timestamp):
        points = np.full((33, 3), timestamp, dtype=np.float32)
        return window.append(timestamp, points, points.copy(), np.ones(33))

    def test_fast_and_slow_streams_use_three_seconds(self):
        for fps in (10, 30, 60):
            window = LivePoseWindow()
            for index in range(3 * fps):
                self.add(window, index / fps)
            self.assertFalse(window.ready)
            self.add(window, 3.0)
            self.assertTrue(window.ready)
            self.assertEqual(window.duration, 3.0)

    def test_irregular_samples_are_interpolated_by_time(self):
        window = LivePoseWindow()
        for timestamp in np.r_[np.arange(0, 3.0, 0.17), 3.1]:
            self.add(window, float(timestamp))
        world, image, visibility, fps = window.arrays()
        np.testing.assert_allclose(world[:, 0, 0], np.linspace(0.1, 3.1, len(world)), atol=1e-6)
        np.testing.assert_array_equal(world, image)
        self.assertEqual(visibility.shape, (len(world), 33))
        self.assertAlmostEqual(fps, (len(world) - 1) / 3.0)

    def test_stall_and_tracking_loss_require_new_window(self):
        window = LivePoseWindow()
        for timestamp in np.linspace(0, 3, 31):
            self.add(window, timestamp)
        self.assertTrue(self.add(window, 4.0))
        self.assertFalse(window.ready)
        self.assertEqual(window.duration, 0)
        window.clear()
        self.assertEqual(len(window.frames), 0)

    def test_long_stream_discards_old_frames(self):
        window = LivePoseWindow()
        for timestamp in np.linspace(0, 60, 601):
            self.add(window, timestamp)
        self.assertLessEqual(len(window.frames), 32)
        self.assertEqual(window.duration, 3)


if __name__ == "__main__":
    unittest.main()
