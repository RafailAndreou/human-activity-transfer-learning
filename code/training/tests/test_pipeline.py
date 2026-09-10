from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.naming import parse_pku_name
from src.skeleton_io import normalize_sequence, temporal_resample
from src.transforms import representation_array, skeleton_image


class PipelineTests(unittest.TestCase):
    def test_filename_parsing(self):
        parsed = parse_pku_name("0002_5755_action_32.csv")
        self.assertEqual(parsed, {"recording_id": "0002", "segment_id": "5755",
                                  "class_id": 32})

    def test_resampling_shape_and_endpoints(self):
        sequence = np.zeros((2, 2, 25, 3), dtype=np.float32)
        sequence[:, 0, :, 0] = np.asarray([1, 3])[:, None]
        result = temporal_resample(sequence, 5)
        self.assertEqual(result.shape, (5, 2, 25, 3))
        self.assertAlmostEqual(float(result[0, 0, 4, 0]), 1)
        self.assertAlmostEqual(float(result[-1, 0, 4, 0]), 3)

    def test_normalization_keeps_absent_person_zero(self):
        sequence = np.zeros((3, 2, 25, 3), dtype=np.float32)
        sequence[:, 0, :, :] = 2
        sequence[:, 0, 0, :] = 1
        sequence[:, 0, 20, :] = (1, 2, 1)
        result = normalize_sequence(sequence)
        self.assertTrue(np.all(result[:, 1] == 0))
        self.assertTrue(np.allclose(result[:, 0, 0], 0))

    def test_image_shape(self):
        sequence = np.zeros((3, 2, 25, 3), dtype=np.float32)
        sequence[:, 0] = np.random.default_rng(2).normal(size=(3, 25, 3))
        image = skeleton_image(sequence, np.array([-3, -3, -3]),
                               np.array([3, 3, 3]), time_steps=16, output_size=32)
        self.assertEqual(image.size, (32, 32))
        self.assertEqual(image.mode, "RGB")

    def test_motion_ignores_missing_joint_transitions(self):
        sequence = np.zeros((3, 2, 25, 3), dtype=np.float32)
        sequence[:2, 0, :, 0] = np.asarray([1, 2])[:, None]
        sequence[:2, 0, 20, 1] = 1
        motion = representation_array(sequence, "motion", 3)
        self.assertTrue(np.all(motion[0] == 0))
        self.assertTrue(np.all(motion[2, 0] == 0))

    def test_fft_shape_and_nonnegative_values(self):
        sequence = np.zeros((8, 2, 25, 3), dtype=np.float32)
        sequence[:, 0, :, 0] = np.sin(np.linspace(0, 2 * np.pi, 8))[:, None]
        sequence[:, 0, 20, 1] = 1
        spectrum = representation_array(sequence, "fft", 8)
        self.assertEqual(spectrum.shape, (5, 2, 25, 3))
        self.assertTrue(np.all(spectrum >= 0))

    def test_alternative_representations_create_rgb_images(self):
        sequence = np.zeros((8, 2, 25, 3), dtype=np.float32)
        sequence[:, 0] = np.random.default_rng(3).normal(size=(8, 25, 3))
        for representation in ("motion", "fft"):
            image = skeleton_image(sequence, np.full(3, -1), np.full(3, 2),
                                   time_steps=8, output_size=32,
                                   representation=representation)
            self.assertEqual((image.size, image.mode), ((32, 32), "RGB"))


if __name__ == "__main__":
    unittest.main()
