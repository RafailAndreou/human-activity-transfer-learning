import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pacing import LaptopPacing


class PacingTests(unittest.TestCase):
    @patch("src.pacing.torch.cuda.synchronize")
    @patch("src.pacing.time.sleep")
    def test_hot_gpu_waits_until_cool(self, sleep, synchronize):
        pacing = LaptopPacing(SimpleNamespace(type="cuda"), 0.15, 75)
        with patch.object(pacing, "temperature", side_effect=[77, 70, 65]):
            pacing.wait()
        self.assertEqual(sleep.call_args_list[0].args, (0.15,))
        self.assertEqual(sleep.call_count, 3)
        synchronize.assert_called_once()

    @patch("src.pacing.time.sleep")
    def test_disabled_pacing_does_not_wait_or_query(self, sleep):
        pacing = LaptopPacing(SimpleNamespace(type="cpu"))
        with patch.object(pacing, "temperature") as temperature:
            pacing.wait()
        temperature.assert_not_called()
        sleep.assert_not_called()
