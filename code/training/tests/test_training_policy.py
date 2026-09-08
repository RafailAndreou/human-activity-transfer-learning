import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.model import create_model, configure_trainable, set_training_mode, training_stage


class TrainingPolicyTests(unittest.TestCase):
    def test_scratch_trains_every_layer_from_first_epoch(self):
        model = create_model(pretrained=False)
        configure_trainable(model, training_stage(0, 5, False))
        self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_partial_training_preserves_frozen_statistics(self):
        model = create_model(pretrained=False)
        configure_trainable(model, "finetune")
        set_training_mode(model, True)
        before = model.bn1.running_mean.clone()
        active_before = model.layer4[0].bn1.num_batches_tracked.clone()
        with torch.no_grad():
            model(torch.randn(2, 3, 64, 64))
        self.assertTrue(torch.equal(before, model.bn1.running_mean))
        self.assertEqual(model.layer4[0].bn1.num_batches_tracked, active_before + 1)
        set_training_mode(model, False)
        self.assertFalse(any(m.training for m in model.modules()))

    def test_pretrained_schedule_and_full_training(self):
        self.assertEqual(training_stage(0, 5, True), "head")
        self.assertEqual(training_stage(5, 5, True), "finetune")
        self.assertEqual(training_stage(0, 5, True, "all"), "all")
