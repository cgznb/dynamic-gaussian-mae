#!/usr/bin/env python3
"""CPU checks of the three actual, immutable best-checkpoint inputs.

This validates the production branch contract against real checkpoints. It does
not construct a full model, render images, allocate CUDA memory, or update any
parent. Tiny-model behavioral restoration is covered by epoch_validation_checks.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from training import train_dynamic as trainer
from training.checkpoint_loading import read_checkpoint

TASK = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_legacy_b_batch32_halflr_20261120')
CHAIN_COUNTS = {'b_countcost0': None, 'b_fixed512': 512, 'b_fixed1024': 1024}
REPORT = {}


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, prefix=f'.{path.name}.', delete=False) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write('\n')
        temporary = Path(handle.name)
    os.replace(temporary, path)


class FrozenParentChecks(unittest.TestCase):
    def check_parent(self, chain):
        self.assertFalse(torch.cuda.is_initialized(), 'This check must remain CPU-only')
        path = TASK / f'parents/{chain}_best.pt'
        captured = json.loads((TASK / 'parents/capture.json').read_text())['chains'][chain]
        metadata = json.loads((TASK / f'parents/{chain}_metadata.json').read_text())
        before = path.stat()
        checkpoint, fingerprint = read_checkpoint(path)
        self.assertEqual(fingerprint, captured['sha256'])
        self.assertEqual(checkpoint['best_val'], metadata['best_val'])
        self.assertEqual(checkpoint['step'], metadata['step'])
        self.assertEqual(checkpoint['last_validation']['samples'], 256)
        self.assertEqual(checkpoint['config']['fixed_gaussians'], CHAIN_COUNTS[chain])
        self.assertEqual(checkpoint['config']['batch_size'], 32)
        self.assertEqual(checkpoint['config']['gradient_accumulation'], 1)

        target = dict(checkpoint['config'])
        target.update(lr=5e-5, min_lr=5e-5, val_every=0,
            validation_cadence='epoch_end_only',
            source_sha256={name: trainer.sha256(ROOT / name) for name in trainer.SOURCE_FILES})
        trainer.validate_best_lr_branch(checkpoint, target, checkpoint['manifest'])
        self.assertEqual(checkpoint['config']['model'], trainer.MODEL_CONFIG)
        self.assertEqual(target['epochs'], 200)
        self.assertEqual(target['steps_per_epoch'], 5087)
        self.assertEqual(target['microbatches_per_epoch'], 5087)
        self.assertEqual(checkpoint['step'], checkpoint['epoch'] * 5087 + checkpoint['next_batch'])
        self.assertEqual(checkpoint['sampler_state'], dict(seed=44, epoch=checkpoint['epoch'],
            next_batch=checkpoint['next_batch'], batch_size=32, gradient_accumulation=1,
            effective_batch_size=32, train_names_sha256=checkpoint['manifest']['train_names_sha256']))
        self.assertEqual(checkpoint['count_baseline_state']['updates'], checkpoint['step'])
        self.assertTrue(math.isfinite(checkpoint['count_baseline_state']['value']))
        self.assertEqual(set(checkpoint['rng']), {'python', 'numpy', 'torch', 'cuda'})
        self.assertTrue(checkpoint['rng']['cuda'])
        self.assertEqual(checkpoint['rng']['torch'].device.type, 'cpu')
        self.assertIn('scaler', checkpoint)

        # Real tensors and saved optimizer moments must be finite and recoverable.
        self.assertTrue(checkpoint['model'])
        for name, value in checkpoint['model'].items():
            self.assertEqual(value.device.type, 'cpu', name)
            self.assertTrue(torch.isfinite(value).all().item(), name)
        optimizer = checkpoint['optimizer']
        parameter_ids = {index for group in optimizer['param_groups'] for index in group['params']}
        self.assertEqual(parameter_ids, set(optimizer['state']))
        for index, state in optimizer['state'].items():
            self.assertEqual(state['exp_avg'].shape, state['exp_avg_sq'].shape)
            self.assertTrue(torch.isfinite(state['exp_avg']).all().item(), index)
            self.assertTrue(torch.isfinite(state['exp_avg_sq']).all().item(), index)
            self.assertTrue((state['exp_avg_sq'] >= 0).all().item(), index)
            self.assertTrue(0 < state['step'].item() <= checkpoint['step'], index)

        # Guard against accidentally permitting unrelated recipe/data changes.
        rejected = {}
        for key, changed in [('lr', 1e-4), ('batch_size', 16), ('val_every', 200),
                ('fixed_gaussians', 1024 if CHAIN_COUNTS[chain] != 1024 else 512),
                ('epochs', 201), ('val_seed', 99)]:
            altered = dict(target, **{key: changed})
            with self.assertRaises(ValueError) as raised:
                trainer.validate_best_lr_branch(checkpoint, altered, checkpoint['manifest'])
            rejected[key] = str(raised.exception)
        with self.assertRaises(ValueError):
            trainer.validate_best_lr_branch(checkpoint, target,
                dict(checkpoint['manifest'], val_count=255))
        altered = dict(target, source_sha256=dict(target['source_sha256']))
        altered['source_sha256']['src/spatial_gmae.py'] = 'unapproved-model-change'
        with self.assertRaisesRegex(ValueError, 'source hashes'):
            trainer.validate_best_lr_branch(checkpoint, altered, checkpoint['manifest'])

        # Reading and validation did not alter the immutable input.
        after = path.stat()
        self.assertEqual((before.st_ino, before.st_size, before.st_mtime_ns),
            (after.st_ino, after.st_size, after.st_mtime_ns))
        self.assertEqual(trainer.sha256(path), fingerprint)
        self.assertFalse(torch.cuda.is_initialized())
        REPORT[chain] = dict(status='passed', parent=str(path), checkpoint_sha256=fingerprint,
            starting_step=checkpoint['step'], starting_epoch=checkpoint['epoch'],
            starting_epoch_fraction=checkpoint['step'] / 5087,
            starting_next_batch=checkpoint['next_batch'], best_val=checkpoint['best_val'],
            parent_lr=1e-4, new_lr=5e-5, physical_batch_size=32, gradient_accumulation=1,
            parent_val_every=checkpoint['config']['val_every'], new_val_every=0,
            validation_frequency='once_per_completed_epoch', cumulative_epochs=200,
            remaining_optimizer_updates=200 * 5087 - checkpoint['step'],
            finite_model_tensors=len(checkpoint['model']), finite_adamw_slots=len(optimizer['state']),
            sampler_state=checkpoint['sampler_state'], parent_early_stopping=checkpoint['early_stopping'],
            new_early_stopping_policy=dict(patience=10, min_delta=0.0,
                initial_best=checkpoint['best_val'], reset_bad_epochs=True),
            rejected_config_changes=rejected, protected_parent_unchanged=True,
            production_branch_validator_passed=True,
            cuda_initialized=False, full_model_forward_executed=False)

    def test_dynamic_parent(self):
        self.check_parent('b_countcost0')

    def test_fixed512_parent(self):
        self.check_parent('b_fixed512')

    def test_fixed1024_parent(self):
        self.check_parent('b_fixed1024')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        parser.error("Set CUDA_VISIBLE_DEVICES='' for the CPU parent check")
    torch.set_num_threads(1)
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(FrozenParentChecks))
    report = dict(status='passed' if result.wasSuccessful() else 'failed',
        checked_at=datetime.now(timezone.utc).isoformat(),
        gpu_training_started=False, gpu_capacity_profiled=False, tests_run=result.testsRun,
        failures=len(result.failures), errors=len(result.errors), chains=REPORT,
        source_sha256={name: trainer.sha256(ROOT / name) for name in trainer.SOURCE_FILES},
        boundary='Real frozen tensors and production branch contract, CPU only; no model forward or CUDA allocation.')
    if args.output:
        atomic_json(args.output, report)
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
