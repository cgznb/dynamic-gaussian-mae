#!/usr/bin/env python3
"""End-to-end CPU trainer resume and two-GPU phase barriers with fixtures."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tests'))
sys.path.insert(0, str(ROOT / 'scripts'))
from model_checks import BASE, trainer
import run_2gpu as launcher


def equal_nested(test, left, right):
    if torch.is_tensor(left):
        test.assertTrue(torch.equal(left, right))
    elif isinstance(left, np.ndarray):
        test.assertTrue(np.array_equal(left, right))
    elif isinstance(left, dict):
        test.assertEqual(left.keys(), right.keys())
        for key in left:
            equal_nested(test, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        test.assertEqual(len(left), len(right))
        for a, b in zip(left, right):
            equal_nested(test, a, b)
    else:
        test.assertEqual(left, right)


class TinyCelebA(trainer.CelebA):
    def __getitem__(self, index):
        return super().__getitem__(index)[:, :24, :16]


class RunnerChecks(unittest.TestCase):
    def test_real_trainer_resume_and_capacity_rejection(self):
        with tempfile.TemporaryDirectory(prefix='count_only_runner_') as temporary:
            root = Path(temporary)
            images = root / 'images'
            images.mkdir()
            names = [f'{i:06d}.jpg' for i in range(9)]
            for i, name in enumerate(names):
                rng = np.random.default_rng(i)
                Image.fromarray(rng.integers(0, 256, (218, 178, 3), dtype=np.uint8)).save(images/name)
            partition = root / 'partition.txt'
            partition.write_text('CPU fixture; no real dataset training\n')
            events = []
            def execute(name, maximum_steps, resume=None, capacity=12, val_every=0):
                outdir = root/name
                outdir.mkdir(exist_ok=True)
                (outdir/'visualizations').mkdir(exist_ok=True)
                argv = ['--image-dir', str(images), '--partition-file', str(partition), '--outdir', str(outdir),
                    '--device', 'cpu', '--precision', 'fp32', '--epochs', '2', '--warmup-epochs', '0',
                    '--min-lr', '1e-4', '--batch-size', '2', '--gradient-accumulation', '2',
                    '--threads', '1', '--workers', '0', '--val-samples', '2', '--vis-samples', '1',
                    '--val-every', str(val_every), '--save-every', '1', '--log-every', '1', '--max-steps', str(maximum_steps),
                    '--intensity-grid', '2', '2', '--reader-heads', '2', '--fourier-bands', '2',
                    '--initial-expected-count', '5', '--max-gaussians', str(capacity), '--early-stop-patience', '10']
                if resume:
                    argv += ['--resume', str(resume)]
                args = trainer.arguments(argv)
                trainer.train(args, outdir, lambda kind, **fields: events.append(dict(run=name, event=kind, **fields)))
                return torch.load(outdir/'last.pt', map_location='cpu', weights_only=False)
            with patch.object(trainer, 'MODEL_CONFIG', dict(BASE, num_gaussians=12, channels=3, add_gauss_pos=False)), \
                 patch.object(trainer, 'CelebA', TinyCelebA), \
                 patch.object(trainer, 'parse_partitions', lambda path: {0:names[:7], 1:names[7:], 2:[]}):
                complete = execute('complete', 4)
                self.assertEqual([(e['epoch'], e['step']) for e in events
                                  if e['run'] == 'complete' and e['event'] == 'validation'], [(1, 2), (2, 4)])
                partial = execute('resumed', 1)
                self.assertEqual(partial['step'], 1)
                self.assertEqual(partial['next_batch'], 2)
                self.assertIsNone(partial['last_validation'])
                self.assertIsNone(partial['early_stopping']['best'])
                self.assertFalse((root/'resumed/best.pt').exists())
                self.assertIsNone(json.loads((root/'resumed/completion.json').read_text())['best_val_mse'])
                self.assertFalse(any(e['run'] == 'resumed' and e['event'] == 'validation' for e in events))
                with self.assertRaisesRegex(ValueError, 'manifest'):
                    execute('resumed', 4, root/'resumed/last.pt', capacity=6)
                middle = execute('resumed', 3, root/'resumed/last.pt')
                self.assertEqual(middle['last_validation']['step'], 2)
                self.assertEqual(middle['early_stopping']['last_epoch'], 1)
                restored = execute('resumed', 4, root/'resumed/last.pt')
                # Resuming an already completed run preserves the last metric without revalidation.
                finished = execute('resumed', 4, root/'resumed/last.pt')
                equal_nested(self, restored['last_validation'], finished['last_validation'])
                self.assertEqual([(e['epoch'], e['step']) for e in events
                                  if e['run'] == 'resumed' and e['event'] == 'validation'], [(1, 2), (2, 4)])
                execute('step_mode', 4, val_every=1)
                self.assertEqual([e['step'] for e in events
                                  if e['run'] == 'step_mode' and e['event'] == 'validation'], [0, 1, 2, 3, 4])
            for key in ('model', 'optimizer', 'rng', 'count_baseline_state', 'sampler_state',
                        'lr_schedule', 'early_stopping', 'epoch_best_metric', 'last_validation', 'best_val'):
                equal_nested(self, complete[key], restored[key])
            self.assertEqual(restored['step'], 4)
            self.assertEqual(restored['epoch'], 2)
            self.assertTrue(restored['lineage']['fixed_query_bank'])
            self.assertFalse(restored['manifest']['spatial_allocation'])
            self.assertEqual(restored['config']['model']['num_gaussians'], 12)
            self.assertEqual(restored['last_validation']['count_mode'], 'rounded_bounded_expected_total_then_query_prefix')
            self.assertEqual(restored['variant'], launcher.VARIANT)
            self.assertTrue(any(event['event'] == 'resumed' for event in events))

    def test_launch_recipes_and_forbidden_transfer(self):
        args = types.SimpleNamespace(outdir=Path('/tmp/count_only'), image_dir=Path('/tmp/images'),
                                     partition_file=Path('/tmp/partition'))
        parsed = []
        for name, maximum in launcher.EXPERIMENTS:
            command = launcher.training_command(args, name, maximum, 'training')
            settings = trainer.arguments(command[3:])
            self.assertEqual(settings.max_gaussians, maximum)
            self.assertEqual(settings.model_stage, 'count_only')
            self.assertEqual(settings.batch_size, 32)
            self.assertEqual(settings.gradient_accumulation, 1)
            self.assertEqual(settings.val_every, 0)
            defaults = command[3:]
            for flag in ('--batch-size', '--gradient-accumulation', '--val-every'):
                index = defaults.index(flag)
                del defaults[index:index+2]
            settings_default = trainer.arguments(defaults)
            self.assertEqual((settings_default.batch_size, settings_default.gradient_accumulation,
                              settings_default.val_every), (32, 1, 0))
            probe = trainer.arguments(launcher.training_command(args, name, maximum, 'probe')[3:])
            self.assertEqual((probe.batch_size, probe.gradient_accumulation, probe.val_every), (32, 1, 0))
            self.assertEqual(probe.train_limit, probe.max_steps * probe.batch_size)
            self.assertEqual(settings.count_cost, .001)
            self.assertEqual(settings.warmup_epochs, 0)
            self.assertEqual(settings.lr, settings.min_lr)
            self.assertFalse(settings.joint_s12_from_scratch)
            self.assertIsNone(settings.fixed_gaussians)
            parsed.append(vars(settings))
            for extra in (['--transfer-from', '/tmp/old.pt'], ['--init-from', '/tmp/old.pt'],
                          ['--fixed-gaussians', '512'], ['--val-every', '-1']):
                with self.assertRaises(SystemExit), patch('sys.stderr'):
                    trainer.arguments(command[3:]+extra)
        differing = {key for key in parsed[0] if parsed[0][key] != parsed[1][key]}
        self.assertEqual(differing, {'max_gaussians', 'outdir'})

    def test_cuda_receipt_rejects_wrong_cap_or_precision(self):
        with tempfile.TemporaryDirectory(prefix='count_only_receipts_') as temporary:
            root = Path(temporary)
            row = dict(name='count_only_max512', maximum=512, gpu=dict(uuid='GPU-fixture'),
                       training_source_sha256={'src/count_only_gmae.py':'abc'})
            base = root/row['name']
            base.mkdir()
            receipt = dict(status='passed_real_cuda_checks', gpu_uuid='GPU-fixture', source_root=str(ROOT),
                source_sha256=row['training_source_sha256'], query_bank_capacity=512,
                checks=[dict(precision='fp32', kind='three_update_smoke'),
                        dict(precision='bf16', kind='three_update_smoke'),
                        dict(precision='bf16', kind='forced_maximum_K_capacity', batch=32, maximum=512, gradient_accumulation=1)])
            launcher.atomic_json(base/'cuda_checks.json', receipt)
            self.assertTrue(launcher.phase_verified(root, row, 'cuda'))
            for changed in ({'query_bank_capacity':1024}, {'gpu_uuid':'GPU-wrong'},
                            {'source_sha256':{}}, {'checks':receipt['checks'][:2]}):
                launcher.atomic_json(base/'cuda_checks.json', dict(receipt, **changed))
                self.assertFalse(launcher.phase_verified(root, row, 'cuda'))
            for batch, accumulation in ((16, 2), (32, 2), (16, 1)):
                stale = copy.deepcopy(receipt)
                stale['checks'][-1].update(batch=batch, gradient_accumulation=accumulation)
                launcher.atomic_json(base/'cuda_checks.json', stale)
                self.assertFalse(launcher.phase_verified(root, row, 'cuda'))

    def test_missing_cuda_receipts_block_training(self):
        with tempfile.TemporaryDirectory(prefix='count_only_barrier_') as temporary:
            root = Path(temporary)
            launched = []
            class Child:
                def __init__(self, command, **kwargs):
                    launched.append(command)
                    self.pid, self.returncode = len(launched), 0
                def poll(self):
                    return self.returncode
                def wait(self, **kwargs):
                    return self.returncode
            rows = [dict(name=name, maximum=maximum, gpu=dict(uuid=f'GPU-{i}',index=i),
                         cuda_command=['fixture_cuda', name], probe_command=['fixture_probe'],
                         training_command=['fixture_training'])
                    for i, (name, maximum) in enumerate(launcher.EXPERIMENTS)]
            args = types.SimpleNamespace(outdir=root)
            plan = dict(runs=rows, source_sha256={})
            devices = [dict(uuid=row['gpu']['uuid'],idle=True) for row in rows]
            with patch.object(launcher,'STORE',root/'locks'), patch.object(launcher,'inventory',return_value=devices), \
                 patch.object(launcher,'verify_source_seal',return_value={}), patch.object(launcher,'phase_verified',return_value=False), \
                 patch.object(launcher.subprocess,'Popen',Child), patch.object(launcher.signal,'signal'):
                with self.assertRaisesRegex(RuntimeError,'completion receipts'):
                    launcher.execute(args,plan)
            self.assertEqual(len(launched),2)
            self.assertTrue(all(command[0]=='fixture_cuda' for command in launched))
            state=json.loads((root/'suite_status.json').read_text())
            self.assertEqual(state['status'],'failed')
            self.assertFalse(state['formal_training_started'])
            self.assertFalse((root/'completion.json').exists())

    def test_owned_child_exit_race_is_harmless(self):
        child = types.SimpleNamespace(pid=12345, poll=lambda:None, wait=lambda **kwargs:0)
        with patch.object(launcher.os, 'killpg', side_effect=ProcessLookupError):
            launcher.stop_children([child])


if __name__ == '__main__':
    unittest.main(verbosity=2)
