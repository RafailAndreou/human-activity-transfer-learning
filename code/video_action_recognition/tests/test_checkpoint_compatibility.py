import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.predictor import validate_representation


class CheckpointCompatibilityTests(unittest.TestCase):
    def test_matching_and_changed_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "normalization.json"
            path.write_bytes(b"normalization fixture")
            state = {"provenance": {"input_sha256": {
                "normalization.json": hashlib.sha256(path.read_bytes()).hexdigest()}}}
            validate_representation(state, path)
            path.write_bytes(b"different normalization")
            with self.assertRaisesRegex(ValueError, "Normalization"):
                validate_representation(state, path)

    def test_legacy_checkpoint_warns(self):
        with self.assertWarns(RuntimeWarning):
            validate_representation({})

    def test_wrong_image_size_rejected(self):
        with self.assertWarns(RuntimeWarning):
            with self.assertRaisesRegex(ValueError, "224"):
                validate_representation({"config": {"image": {"output_size": 128}}})

    def test_wrong_class_order_rejected(self):
        with self.assertWarns(RuntimeWarning):
            with self.assertRaisesRegex(ValueError, "class names"):
                validate_representation({"class_names": ["wrong"]})
