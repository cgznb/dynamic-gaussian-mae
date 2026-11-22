#!/usr/bin/env python3
"""CPU oracles for branching a selected best model at half the constant LR.

Synthetic old-parent metadata models the pinned original trainer. Model updates,
AdamW moments, RNG, sampler offsets and branch/resume are exercised by the real
training loop with a tiny stochastic model; CUDA and gsplat are never invoked.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests'), str(ROOT / 'scripts')]
from training import train_dynamic as runner
from runner_checks import MockSpatial, assert_equal


def checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def validation_value(value):
    return dict(full_image_mse=float(value), expected_count=1., visible_mse=float(value),
        masked_mse=float(value), generated_count_mean=1., generated_count_min=1,
        generated_count_max=1, count_mode='deterministic_largest_remainder', samples=2)


class BestLrBranchChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        temporary = tempfile.TemporaryDirectory(prefix='gmae_best_lr_branch_cpu_')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.images = self.root / 'images'
        self.images.mkdir()
        self.names = [f'{index:06d}.jpg' for index in range(14)]
        for index, name in enumerate(self.names):
            rgb = np.array([25 + index * 6, 45 + index * 5, 60 + index * 4], dtype=np.uint8)
            Image.fromarray(np.broadcast_to(rgb, (218, 178, 3)).copy()).save(self.images / name)
        self.partition = self.root / 'partition.txt'
        self.partition.write_text('Synthetic partition; official parser replaced for CPU fixture.\n')
        self.base = ['--image-dir', str(self.images), '--partition-file', str(self.partition),
            '--device', 'cpu', '--precision', 'fp32', '--workers', '0', '--threads', '1',
            '--model-stage', 'dual_ca', '--joint-s12-from-scratch', '--epochs', '20',
            '--warmup-epochs', '0', '--lr', '.0001', '--min-lr', '.0001',
            '--batch-size', '2', '--gradient-accumulation', '2', '--val-samples', '2',
            '--vis-samples', '1', '--val-every', '1', '--save-every', '1', '--log-every', '1',
            '--initial-expected-count', '1', '--max-gaussians', '2', '--count-cost', '0',
            '--early-stop-patience', '10', '--early-stop-min-delta', '0']
        for target, attribute, replacement in (
                (runner, 'build_model', lambda _: MockSpatial()),
                (runner, 'parse_partitions', lambda _: {0: self.names[:12], 1: self.names[12:], 2: []}),
                (runner, 'validate', lambda model, data, args, outdir, step: validation_value(1. / (step + 1)))):
            item = patch.object(target, attribute, replacement)
            item.start()
            self.addCleanup(item.stop)
        # Hold source input fixed while independent development edits may occur.
        original_sha = runner.sha256
        hashes = {str((ROOT / name).resolve()): original_sha(ROOT / name) for name in runner.SOURCE_FILES}
        item = patch.object(runner, 'sha256', side_effect=lambda path: hashes.get(str(Path(path).resolve())) or original_sha(path))
        item.start()
        self.addCleanup(item.stop)
        self.parent_path = self.make_parent('parent_mid', 4)
        self.parent = checkpoint(self.parent_path)
        self.parent_hash = runner.sha256(self.parent_path)
        runner.validate = lambda *args: validation_value(.9)

    def run_fit(self, name, maximum_steps, *, branch=None, resume=None, extra=(), hooks=None):
        out = self.root / name
        out.mkdir(exist_ok=True)
        (out / 'visualizations').mkdir(exist_ok=True)
        args = runner.arguments(self.base + ['--outdir', str(out), '--max-steps', str(maximum_steps)]
            + (['--branch-from-best', str(branch), '--lr', '.00005', '--min-lr', '.00005'] if branch else [])
            + (['--resume', str(resume), '--lr', '.00005', '--min-lr', '.00005'] if resume else [])
            + list(extra))
        events = []
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            runner.train(args, out, lambda kind, **fields: events.append(dict(event=kind, **fields)))
        return checkpoint(out / 'last.pt'), events, args

    def make_parent(self, name, step):
        self.run_fit(name, step)
        path = self.root / name / 'best.pt'
        state = checkpoint(path)
        # The fixture was bounded for speed. Represent the same checkpoint from
        # an ongoing, unbounded original-trainer run without touching tensors.
        state['config']['max_steps'] = None
        state['config']['source_sha256']['training/train_dynamic.py'] = runner.BRANCH_PARENT_TRAINER_SHA256
        torch.save(state, path)
        return path

    def capture_initial(self, name, parent=None):
        captured = []
        original = runner.save_checkpoint
        def save(path, payload):
            if Path(path).parent == self.root / name and not captured:
                captured.append(copy.deepcopy(payload))
            return original(path, payload)
        with patch.object(runner, 'save_checkpoint', side_effect=save):
            state, events, args = self.run_fit(name, checkpoint(parent or self.parent_path)['step'],
                branch=parent or self.parent_path)
        self.assertTrue(captured, 'Branch must write a resumable initial checkpoint before any update')
        return captured[0], state, events, args

    def test_mid_epoch_initial_snapshot_preserves_all_training_state_except_lr_and_patience(self):
        self.assertEqual((self.parent['epoch'], self.parent['next_batch'], self.parent['step']), (1, 2, 4))
        self.assertTrue(self.parent['optimizer']['state'])
        initial, _, _, _ = self.capture_initial('initial')
        for key in ('model', 'scaler', 'rng', 'sampler_state', 'count_baseline_state',
                    'epoch', 'next_batch', 'step', 'best_val'):
            assert_equal(initial[key], self.parent[key])
        expected_optimizer = copy.deepcopy(self.parent['optimizer'])
        for group in expected_optimizer['param_groups']:
            group['lr'] = .00005
        assert_equal(initial['optimizer'], expected_optimizer)
        self.assertEqual(initial['config']['lr'], .00005)
        self.assertEqual(initial['config']['min_lr'], .00005)
        self.assertEqual(initial['lr_schedule']['next_lr'], .00005)
        self.assertEqual(initial['lr_schedule']['completed_steps'], 4)
        self.assertEqual(initial['early_stopping']['bad_epochs'], 0)
        self.assertEqual(initial['early_stopping']['best'], self.parent['best_val'])
        self.assertIsNone(initial['epoch_best_metric'])
        self.assertEqual(initial['lineage']['starting_step'], 4)
        self.assertEqual(initial['lineage']['starting_epoch'], 1)
        self.assertTrue(initial['lineage']['inherited_optimizer'])
        self.assertTrue(initial['lineage']['inherited_rng'])
        self.assertEqual(initial['lineage']['parent_checkpoint_sha256'], self.parent_hash)
        self.assertEqual(runner.sha256(self.parent_path), self.parent_hash)

    def test_first_update_matches_adamw_oracle_with_inherited_moments_and_half_lr(self):
        original_step = torch.optim.AdamW.step
        observed = []
        parent_optimizer = self.parent['optimizer']
        def checked_step(optimizer, *args, **kwargs):
            if not observed:
                self.assertTrue(all(group['lr'] == .00005 for group in optimizer.param_groups))
                current = optimizer.state_dict()
                assert_equal(current['state'], parent_optimizer['state'])
                actual_parameters = [p for group in optimizer.param_groups for p in group['params']]
                mirrors = [torch.nn.Parameter(p.detach().clone()) for p in actual_parameters]
                expected = torch.optim.AdamW(mirrors, lr=.00005, betas=(.9, .95), weight_decay=.05)
                expected.load_state_dict(copy.deepcopy(parent_optimizer))
                for group in expected.param_groups:
                    group['lr'] = .00005
                for mirror, actual in zip(mirrors, actual_parameters):
                    mirror.grad = actual.grad.detach().clone() if actual.grad is not None else None
                original_step(expected)
                result = original_step(optimizer, *args, **kwargs)
                for actual, mirror in zip(actual_parameters, mirrors):
                    self.assertTrue(torch.equal(actual, mirror))
                assert_equal(optimizer.state_dict(), expected.state_dict())
                observed.append(True)
                return result
            return original_step(optimizer, *args, **kwargs)
        with patch.object(torch.optim.AdamW, 'step', checked_step):
            state, _, _ = self.run_fit('one_update', 5, branch=self.parent_path)
        self.assertEqual(observed, [True])
        self.assertEqual(state['step'], 5)
        self.assertEqual(state['count_baseline_state']['updates'], 5)
        self.assertTrue(any(not torch.equal(state['model'][key], self.parent['model'][key])
                            for key in state['model']))

    def test_branch_resume_is_identical_to_uninterrupted_continuation(self):
        direct, _, _ = self.run_fit('direct', 11, branch=self.parent_path)
        self.run_fit('split', 7, branch=self.parent_path)
        resumed, _, _ = self.run_fit('split', 11, resume=self.root / 'split/last.pt')
        for key in ('model', 'optimizer', 'scaler', 'rng', 'sampler_state', 'count_baseline_state',
                    'lr_schedule', 'early_stopping', 'epoch_best_metric', 'step', 'next_batch', 'epoch', 'best_val'):
            assert_equal(direct[key], resumed[key])
        best = checkpoint(self.root / 'split/best.pt')
        assert_equal(best['model'], self.parent['model'])
        self.assertEqual(best['best_val'], self.parent['best_val'])
        self.assertEqual(best['config']['lr'], .00005)
        self.assertEqual(runner.sha256(self.parent_path), self.parent_hash)

    def test_epoch_boundary_selected_checkpoint_can_initialize_and_resume(self):
        runner.validate = lambda model, data, args, outdir, step: validation_value(1. / (step + 1))
        parent = self.make_parent('parent_boundary', 3)
        state = checkpoint(parent)
        self.assertEqual((state['epoch'], state['next_batch']), (1, 0))
        # best.pt is written by validation before the epoch's patience observe.
        self.assertIsNone(state['early_stopping']['last_epoch'])
        runner.validate = lambda *args: validation_value(.9)
        self.capture_initial('boundary', parent)
        resumed, _, _ = self.run_fit('boundary', 4, resume=self.root / 'boundary/last.pt')
        direct, _, _ = self.run_fit('boundary_direct', 4, branch=parent)
        for key in ('model', 'optimizer', 'rng', 'sampler_state', 'count_baseline_state', 'early_stopping'):
            assert_equal(resumed[key], direct[key])

    def test_no_improvement_preserves_parent_best_and_consumes_new_patience(self):
        stopped, _, _ = self.run_fit('stopped', 60, branch=self.parent_path)
        receipt = json.loads((self.root / 'stopped/completion.json').read_text())
        self.assertEqual(stopped['epoch'], 11)
        self.assertEqual(stopped['early_stopping']['bad_epochs'], 10)
        self.assertTrue(receipt['early_stopped'])
        best = checkpoint(self.root / 'stopped/best.pt')
        assert_equal(best['model'], self.parent['model'])
        self.assertEqual(best['best_val'], self.parent['best_val'])

    def test_every_improved_branch_epoch_boundary_checkpoint_is_resumable(self):
        # A crash can happen after any atomic save, including the best update
        # produced by epoch-end validation. Every emitted checkpoint must have
        # already observed that completed epoch in its patience state.
        runner.validate = lambda model, data, args, outdir, step: validation_value(.1 if step >= 6 else .9)
        captured = []
        original_save = runner.save_checkpoint
        def save(path, payload):
            if Path(path).parent == self.root / 'boundary_full' and payload['step'] == 6:
                captured.append(copy.deepcopy(payload))
            return original_save(path, payload)
        with patch.object(runner, 'save_checkpoint', side_effect=save):
            direct, _, _ = self.run_fit('boundary_full', 9, branch=self.parent_path)
        self.assertTrue(captured)
        for index, state in enumerate(captured):
            with self.subTest(atomic_save=index):
                self.assertEqual((state['epoch'], state['next_batch']), (2, 0))
                self.assertEqual(state['early_stopping']['last_epoch'], 2)
                restored_path = self.root / f'boundary_crash_{index}.pt'
                torch.save(state, restored_path)
                resumed, _, _ = self.run_fit(f'boundary_recovered_{index}', 9, resume=restored_path)
                for key in ('model', 'optimizer', 'rng', 'sampler_state', 'count_baseline_state',
                            'lr_schedule', 'early_stopping', 'epoch_best_metric', 'best_val'):
                    assert_equal(resumed[key], direct[key])

    def test_rejects_non_best_checkpoint_and_unapproved_scientific_changes(self):
        cases = []
        broken = copy.deepcopy(self.parent)
        broken['last_validation']['full_image_mse'] += .1
        cases.append(('not_best', broken, []))
        broken = copy.deepcopy(self.parent)
        broken['config']['source_sha256']['src/spatial_gmae.py'] = 'wrong'
        cases.append(('source', broken, []))
        cases.extend((name, copy.deepcopy(self.parent), extra) for name, extra in (
            ('batch', ['--batch-size', '1']), ('cost', ['--count-cost', '.001']),
            ('not_half', ['--lr', '.00004', '--min-lr', '.00004']),
            ('cosine', ['--min-lr', '0']), ('horizon', ['--epochs', '21'])))
        for name, state, extra in cases:
            with self.subTest(case=name):
                parent = self.root / f'bad_{name}.pt'
                torch.save(state, parent)
                with self.assertRaises(ValueError):
                    self.run_fit(f'rejected_{name}', 5, branch=parent, extra=extra)
                self.assertFalse((self.root / f'rejected_{name}/last.pt').exists())
        with self.assertRaises(ValueError):
            self.run_fit('parent_mid', 5, branch=self.parent_path)

    def test_consumed_horizon_is_rejected(self):
        state = copy.deepcopy(self.parent)
        state.update(epoch=20, next_batch=0, step=60)
        state['sampler_state'].update(epoch=20, next_batch=0)
        state['last_validation']['step'] = 60
        from repro.paper_schedule import WarmupCosineSchedule
        state['lr_schedule'] = WarmupCosineSchedule(.0001, .0001, 0, 20, 3).state_dict(60)
        parent = self.root / 'finished_best.pt'
        torch.save(state, parent)
        with self.assertRaises(ValueError):
            self.run_fit('finished_rejected', 61, branch=parent)


if __name__ == '__main__':
    unittest.main(verbosity=2)
