"""Verify zero penalty preserves policy gradients and the matched recipes."""
import argparse
import importlib.util
from pathlib import Path
import sys
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
import model_checks as models
import torch

spec = importlib.util.spec_from_file_location('countzero_launcher', ROOT / 'scripts/run_1gpu.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class CountZeroChecks(unittest.TestCase):
    def test_zero_penalty_preserves_trainable_count_policy(self):
        torch.manual_seed(44)
        model = models.tiny_model().train()
        images = torch.rand(2, 3, 24, 16)
        aux = model(images, forced_counts=torch.tensor([3, 5]), return_aux=True)
        args = types.SimpleNamespace(count_cost=0., reference_budget=512.)
        objective, details = models.trainer.count_objective(aux, args, dict(value=.2))
        self.assertEqual(details['cardinality_penalty'].item(), 0.)
        torch.testing.assert_close(objective, details['reconstruction_loss'] + details['policy_loss'])
        self.assertNotEqual(details['policy_loss'].item(), 0.)
        objective.backward()
        self.assertGreater(models.trainer.parameter_gradient_norm(model, 'intensity_head.'), 0.)
        self.assertGreater(models.trainer.parameter_gradient_norm(model, 'gaussian_tokens'), 0.)

    def test_zero_cost_and_no_early_stopping_recipe(self):
        args = argparse.Namespace(outdir=Path('/tmp/countzero-test'), image_dir=Path('/tmp/images'),
                                  partition_file=Path('/tmp/partition.txt'))
        for capacity in (512, 1024):
            command = launcher.training_command(args, f'count_only_max{capacity}', capacity, 'training')
            parsed = models.trainer.arguments(command[3:])
            for key, expected in dict(model_stage='count_only', count_cost=0., batch_size=32,
                    gradient_accumulation=1, precision='bf16', lr=1e-4, min_lr=1e-4,
                    warmup_epochs=0., seed=44, val_seed=1044, val_every=0, val_samples=256,
                    initial_expected_count=512., max_gaussians=capacity, reference_budget=512.,
                    epochs=200, early_stop_patience=0, weight_decay=.05).items():
                self.assertEqual(getattr(parsed, key), expected, key)
            for flag in ('--resume', '--continue-from', '--continue-best-from', '--init-from', '--transfer-from'):
                self.assertNotIn(flag, command)
            self.assertEqual(parsed.memory_fraction, .40)

    def test_disabled_patience_never_stops_on_plateau(self):
        from training.early_stopping import EpochEarlyStopping
        tracker = EpochEarlyStopping(0)
        for epoch in range(1, 201):
            tracker.observe(1. + epoch, epoch)
            self.assertFalse(tracker.should_stop)


if __name__ == '__main__':
    unittest.main(verbosity=2)
