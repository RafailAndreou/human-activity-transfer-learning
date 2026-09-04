from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT))

from src.constants import ACTION_NAMES
from src.extraction import PoseSequence
from src.mapping import mediapipe_to_pku
from src.representation import create_training_image
from src.visualization import SkeletonRenderer
from src.webcam_dataset import WebcamImageDataset, append_webcam_row, read_webcam_rows


def pose_fixture(frames: int = 12) -> PoseSequence:
    world = np.zeros((frames, 33, 3), dtype=np.float32)
    world[:, :, 0] = np.linspace(-0.3, 0.3, 33)
    world[:, :, 1] = np.linspace(-0.8, 0.8, 33)
    world[:, :, 2] = np.linspace(-0.1, 0.1, 33)
    return PoseSequence(world, world.copy(), np.ones((frames, 33), np.float32),
                        np.ones(frames, bool), 30.0, 640, 480, "fixture")


class VideoPipelineTests(unittest.TestCase):
    def test_action_names_cover_model_classes(self):
        self.assertEqual(len(ACTION_NAMES), 51)
        self.assertEqual(ACTION_NAMES[0], "bow")

    def test_mapping_shape_and_absent_second_person(self):
        mapped = mediapipe_to_pku(pose_fixture())
        self.assertEqual(mapped.shape, (12, 2, 25, 3))
        self.assertTrue(np.all(mapped[:, 1] == 0))

    def test_constructed_hip_center(self):
        pose = pose_fixture()
        mapped = mediapipe_to_pku(pose)
        expected = (pose.world[:, 23] + pose.world[:, 24]) / 2
        expected[:, 1:] *= -1
        np.testing.assert_allclose(mapped[:, 0, 0], expected)

    def test_training_image_and_renderer(self):
        mapped = mediapipe_to_pku(pose_fixture())
        image = create_training_image(mapped)
        canvas = SkeletonRenderer(mapped).render(0, numbers=True)
        self.assertEqual(image.size, (224, 224))
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(canvas.shape, (480, 640, 3))

    def test_webcam_manifest_and_dataset(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_path = root / "images" / "train" / "A01" / "sample.png"
            image_path.parent.mkdir(parents=True)
            create_training_image(mediapipe_to_pku(pose_fixture())).save(image_path)
            append_webcam_row(root, {
                "sample_id": "sample",
                "path": "images/train/A01/sample.png",
                "raw_path": "raw/train/sample.npz",
                "class_id": 1,
                "class_index": 0,
                "action": ACTION_NAMES[0],
                "split": "train",
                "participant": "test",
                "session": "session1",
                "frame_count": 12,
                "detected_frames": 12,
            })
            self.assertEqual(len(read_webcam_rows(root, "train")), 1)
            image, label, sample_id, camera = WebcamImageDataset(root, "train")[0]
            self.assertEqual(tuple(image.shape), (3, 224, 224))
            self.assertEqual((label, sample_id, camera), (0, "sample", "webcam"))


if __name__ == "__main__":
    unittest.main()
