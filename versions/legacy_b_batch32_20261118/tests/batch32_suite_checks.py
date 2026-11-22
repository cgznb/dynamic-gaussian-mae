#!/usr/bin/env python3
"""CPU checks for batch32 plans, isolation, GPU admission and suite totals."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'tests')]
import legacy_b_batch32_suite as suite
import profile_spatial_training as profile
from training import train_dynamic as train
from spatial_model_checks import tiny_model


class Batch32SuiteChecks(unittest.TestCase):
    def test_three_actual_batch32_plans_parse_in_real_trainer_and_profiler(self):
        outputs, devices, caches, names = [], [], [], []
        with tempfile.TemporaryDirectory() as temporary:
            for group, expected in [('fixed', (512, 1024)), ('dynamic', (None,))]:
                args = suite.arguments(['--group', group, '--outdir', str(Path(temporary) / group)])
                spec = dict(train_images=162770, image_dir='/images', partition_file='/partition')
                for i, (name, count) in enumerate(zip(args.chains, expected)):
                    plan = suite.build_plan(args, spec, dict(source_sha256={'source': 'sha'}),
                        dict(index=i, uuid=f'GPU-{group}-{i}'), name)
                    stage, = plan['stages']
                    training = train.arguments(stage['command'][2:])
                    capacity = profile.arguments(stage['profile_command'][2:])
                    self.assertEqual(plan['expected_gpu_count'], len(expected))
                    self.assertEqual(plan['parent'], dict(kind='random', seed=44))
                    self.assertTrue(plan['require_idle_gpu'] and plan['strict_capacity_receipt'])
                    self.assertEqual((stage['expected_epochs'], stage['expected_steps']), (200, 1017400))
                    for parsed in (training, capacity):
                        self.assertEqual((parsed.batch_size, parsed.gradient_accumulation), (32, 1))
                        self.assertEqual(parsed.fixed_gaussians, count)
                        self.assertEqual(parsed.count_cost, 0.)
                        self.assertEqual((parsed.max_gaussians, parsed.seed), (1024, 44))
                    self.assertEqual((training.model_stage, capacity.stage), ('dual_ca', 'dual_ca'))
                    self.assertTrue(training.joint_s12_from_scratch and capacity.from_scratch)
                    self.assertGreaterEqual(capacity.steps, 2)
                    self.assertEqual((training.lr, training.min_lr, training.warmup_epochs), (1e-4, 1e-4, 0.))
                    self.assertEqual((training.early_stop_patience, training.early_stop_min_delta), (10, 0.))
                    self.assertEqual((training.val_samples, training.val_seed, training.precision), (256, 1044, 'bf16'))
                    self.assertIsNone(capacity.checkpoint)
                    for field in ('resume', 'continue_from', 'transfer_from', 'init_from', 'max_steps', 'train_limit'):
                        self.assertIsNone(getattr(training, field))
                    outputs.append(stage['outdir'])
                    devices.append(plan['gpu']['uuid'])
                    caches.append(plan['environment']['TORCH_EXTENSIONS_DIR'])
                    names.append(name)
        self.assertEqual(set(names), {'b_fixed512', 'b_fixed1024', 'b_countcost0'})
        for values in (outputs, devices, caches):
            self.assertEqual(len(set(values)), 3)

    def test_same_initial_parameters_in_dynamic_and_fixed_models(self):
        torch.set_num_threads(1)
        reference = None
        for count in (None, 512, 1024):
            torch.manual_seed(44)
            state = tiny_model(model_stage='dual_ca', max_gaussians=1024, fixed_gaussians=count).state_dict()
            if reference is None:
                reference = state
            else:
                self.assertEqual(set(reference), set(state))
                self.assertTrue(all(torch.equal(reference[key], state[key]) for key in reference))

    def test_device_count_duplicates_and_missing_telemetry_are_rejected(self):
        devices = [dict(index=i, uuid=f'GPU-{i}', compute_processes=[]) for i in (0, 1)]
        for group, count in [('fixed', 2), ('dynamic', 1)]:
            args = suite.arguments(['--group', group])
            with patch.object(suite, 'gpu_inventory', return_value=devices[:count]):
                self.assertEqual(suite.inventory_for_group(args), devices[:count])
            for invalid in (devices[:count - 1], [*devices, dict(index=2, uuid='GPU-2')],
                    [dict(devices[i], compute_processes=None) for i in range(count)]):
                with patch.object(suite, 'gpu_inventory', return_value=invalid), self.assertRaises(ValueError):
                    suite.inventory_for_group(args)
        with patch.object(suite, 'gpu_inventory', return_value=[devices[0], dict(devices[1], uuid='GPU-0')]), \
                self.assertRaises(ValueError):
            suite.inventory_for_group(suite.arguments(['--group', 'fixed']))

    def test_terminal_total_requires_all_members_of_the_selected_group(self):
        # Synthetic CPU states test supervisor accounting; no worker is executed.
        for group in ('fixed', 'dynamic'):
            for fail in (False, True):
                with self.subTest(group=group, fail=fail), tempfile.TemporaryDirectory() as temporary:
                    base = Path(temporary)
                    source = base / 'source'
                    source.mkdir()
                    (source / 'dummy.py').write_text('# CPU fixture\n')
                    args = suite.arguments(['--group', group, '--outdir', str(base / 'run')])
                    spec = dict(train_images=162770, image_dir='/images', partition_file='/partition',
                        experiment_names=list(args.chains))
                    seal = dict(source_sha256={'dummy.py': suite.digest_file(source / 'dummy.py')})
                    devices = [dict(index=i, uuid=f'GPU-CPU-{i}') for i in range(args.gpu_count)]
                    with patch.object(suite, 'ROOT', source), patch.object(suite, 'STORE', base / 'store'):
                        plans = suite.prepare(args, spec, seal, devices)
                        for name, plan in zip(args.chains, plans):
                            session = args.outdir / name
                            failed = fail and name == args.chains[-1]
                            suite.write_json(session / 'status.json', dict(status='failed' if failed else 'completed',
                                plan_sha256=suite.digest_file(session / 'plan.json')))
                            suite.write_json(Path(plan['stages'][0]['outdir']) / 'completion.json', {'cpu_fixture': True})
                        with patch.object(suite, 'same_process', return_value=False), \
                                patch.object(suite, 'process_identity', return_value={'pid': 1, 'start_ticks': 1}), \
                                patch.object(suite.subprocess, 'Popen') as popen, \
                                patch.object(suite.StageController, 'completed_receipt', return_value={'cpu_fixture': True}), \
                                contextlib.redirect_stdout(io.StringIO()):
                            popen.return_value.pid = 1
                            popen.return_value.poll.return_value = 0
                            code = suite.supervise(args, spec, seal, devices)
                        self.assertEqual(code, int(fail))
                        receipt = suite.read_json(args.outdir / ('failure.json' if fail else 'completion.json'))
                        self.assertEqual(receipt['jobs_total'], args.gpu_count)
                        self.assertEqual(receipt['jobs_completed'], args.gpu_count - int(fail))
                        self.assertEqual(set(receipt['chains']), set(args.chains))
                        if fail:
                            self.assertFalse((args.outdir / 'completion.json').exists())
                        else:
                            self.assertEqual(len(receipt['receipts']), args.gpu_count)


if __name__ == '__main__':
    unittest.main(verbosity=2)
