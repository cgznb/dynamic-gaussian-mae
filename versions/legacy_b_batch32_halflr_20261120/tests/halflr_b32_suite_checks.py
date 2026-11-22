#!/usr/bin/env python3
"""CPU launcher contracts for the frozen-best, half-LR batch32 continuation suite."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import legacy_b_batch32_halflr_suite as suite
import profile_spatial_training as profiler
import run_spatial_stages as controller
from training import train_dynamic as trainer

TASK = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_legacy_b_batch32_halflr_20261120')


class LaunchIntercepted(RuntimeError):
    pass


class HalfLRBatch32SuiteChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        capture = suite.read_json(TASK / 'parents/capture.json')
        metadata = {chain: suite.read_json(TASK / f'parents/{chain}_metadata.json')
            for chain in ('b_fixed512', 'b_fixed1024', 'b_countcost0')}
        cls.capture, cls.metadata = capture, metadata

    def fixture(self, group):
        temporary = tempfile.TemporaryDirectory(prefix='gmae_halflr_b32_cpu_')
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        source = base / 'source'
        source.mkdir()
        (source / 'dummy.py').write_text('# Sealed CPU fixture; never executed.\n')
        for key, value in (('ROOT', source), ('STORE', base / 'store')):
            replacement = patch.object(suite, key, value)
            replacement.start()
            self.addCleanup(replacement.stop)
        args = suite.arguments(['--group', group, '--outdir', str(base / 'run'), '--check-only'])
        parent_shas = {}
        for name in args.chains:
            parent_file = base / f'{name}_parent.pt'
            parent_file.write_text(f'immutable synthetic CPU parent {name}\n')
            parent_shas[name] = suite.digest_file(parent_file)
        spec = dict(train_images=162770, image_dir='/images', partition_file='/partition',
            experiment_names=list(args.chains),
            parent_checkpoints={name: str(base / f'{name}_parent.pt') for name in args.chains},
            parent_sha256=parent_shas,
            parent_steps={name: 515000 for name in args.chains},
            parent_epochs={name: 101 for name in args.chains},
            parent_next_batches={name: 1213 for name in args.chains})
        seal = dict(source_sha256={'dummy.py': suite.digest_file(source / 'dummy.py')})
        devices = [dict(index=i, uuid=f'GPU-CPU-PREPARE-{i}') for i in range(args.gpu_count)]
        return base, args, spec, seal, devices

    @staticmethod
    def files(root):
        return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}

    def test_groups_metadata_default_output_and_cumulative_budget(self):
        for group, chains in [('fixed', ('b_fixed512', 'b_fixed1024')), ('dynamic', ('b_countcost0',))]:
            args = suite.arguments(['--check-only', '--group', group])
            self.assertEqual(args.chains, chains)
            self.assertEqual(args.gpu_count, len(chains))
            self.assertEqual(args.outdir.name, f'spatial_legacy_b_{group}_batch32_halflr_20261120')
            self.assertFalse(args.outdir.is_relative_to(TASK))
        for chain in ('b_fixed512', 'b_fixed1024', 'b_countcost0'):
            metadata = self.metadata[chain]
            self.assertEqual(metadata['best_val'], self.capture['chains'][chain]['live_receipt_best'])
            self.assertEqual(metadata['last_validation']['step'], metadata['step'])
            self.assertEqual(metadata['last_validation']['full_image_mse'], metadata['best_val'])
            self.assertEqual(metadata['config']['lr'], 1e-4)
            self.assertEqual(metadata['config']['min_lr'], 1e-4)
            self.assertEqual(metadata['config']['warmup_epochs'], 0.)
            self.assertEqual(metadata['config']['epochs'], 200)
            self.assertEqual(metadata['config']['batch_size'], 32)
            self.assertEqual(metadata['config']['gradient_accumulation'], 1)
            self.assertEqual(metadata['config']['count_cost'], 0.)
            self.assertTrue(metadata['config']['joint_s12_from_scratch'])
            self.assertEqual(metadata['config']['fixed_gaussians'],
                {'b_fixed512': 512, 'b_fixed1024': 1024, 'b_countcost0': None}[chain])

    def test_plans_parse_in_real_trainer_and_profiler(self):
        for group, expected in [('fixed', (512, 1024)), ('dynamic', (None,))]:
            args = suite.arguments(['--group', group, '--check-only'])
            spec = dict(train_images=162770, image_dir='/images', partition_file='/partition',
                parent_checkpoints={name: f'/parents/{name}.pt' for name in args.chains},
                parent_sha256={name: 'sha' for name in args.chains},
                parent_steps={name: 515000 for name in args.chains},
                parent_epochs={name: 101 for name in args.chains},
                parent_next_batches={name: 1213 for name in args.chains})
            seal = dict(source_sha256={'source': 'sha'})
            for i, (name, count) in enumerate(zip(args.chains, expected)):
                plan = suite.build_plan(args, spec, seal, dict(index=i, uuid=f'GPU-{group}-{i}'), name)
                stage, = plan['stages']
                training = trainer.arguments(stage['command'][2:])
                capacity = profiler.arguments(stage['profile_command'][2:])
                self.assertEqual(plan['expected_gpu_count'], len(expected))
                self.assertEqual(plan['parent'], dict(kind='checkpoint',
                    checkpoint=spec['parent_checkpoints'][name], sha256='sha'))
                self.assertEqual(plan['protected_artifacts'], {spec['parent_checkpoints'][name]: 'sha'})
                self.assertTrue(plan['require_idle_gpu'] and plan['strict_capacity_receipt'])
                self.assertEqual((stage['expected_epochs'], stage['expected_steps']), (200, 1017400))
                self.assertEqual(stage['starting_epoch'], 101)
                self.assertEqual(stage['starting_step'], 515000)
                for parsed in (training, capacity):
                    self.assertEqual((parsed.batch_size, parsed.gradient_accumulation), (32, 1))
                    self.assertEqual(parsed.fixed_gaussians, count)
                    self.assertEqual(parsed.count_cost, 0.)
                    self.assertEqual((parsed.max_gaussians, parsed.seed), (1024, 44))
                self.assertEqual((training.model_stage, capacity.stage), ('dual_ca', 'dual_ca'))
                self.assertTrue(training.joint_s12_from_scratch)
                self.assertEqual(training.branch_from_best, Path('{parent_checkpoint}'))
                self.assertEqual(capacity.checkpoint, Path('{parent_checkpoint}'))
                self.assertFalse(capacity.from_scratch)
                self.assertGreaterEqual(capacity.steps, 2)
                self.assertEqual((training.lr, training.min_lr, training.warmup_epochs), (5e-5, 5e-5, 0.))
                self.assertEqual((training.early_stop_patience, training.early_stop_min_delta), (10, 0.))
                self.assertEqual((training.val_samples, training.val_seed, training.precision), (256, 1044, 'bf16'))
                self.assertEqual(training.val_every, 0)
                for field in ('resume', 'continue_from', 'transfer_from', 'init_from', 'max_steps', 'train_limit'):
                    self.assertIsNone(getattr(training, field))

    def test_frozen_parent_metadata_keeps_batch32_recipe(self):
        # Metadata check only; real_parent_checks.py loads each frozen parent
        # and calls the actual trainer's branch validation contract.
        for chain in ('b_fixed512', 'b_fixed1024', 'b_countcost0'):
            metadata = self.metadata[chain]
            old = metadata['config']
            config = {key: old.get(key) for key in trainer.RESUME_KEYS}
            config.update(lr=5e-5, min_lr=5e-5, warmup_epochs=0.,
                steps_per_epoch=5087, microbatches_per_epoch=5087, lr_schedule_kind='linear_warmup_cosine',
                epochs=200, source_sha256=dict(metadata['source_sha256']))
            self.assertEqual(config['lr'], old['lr'] / 2)
            self.assertEqual(config['min_lr'], config['lr'])
            self.assertEqual(old['lr'], old['min_lr'])
            self.assertEqual(old['warmup_epochs'], 0)
            self.assertEqual(old['count_cost'], 0)
            self.assertTrue(old['joint_s12_from_scratch'])
            self.assertEqual(old['source_sha256'] if 'source_sha256' in old else
                metadata['source_sha256'],
                dict(config['source_sha256']))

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

    def test_first_execution_rebinds_only_gpu_fields_and_preserves_plans(self):
        for group in ('fixed', 'dynamic'):
            base, args, spec, seal, devices = self.fixture(group)
            original = suite.prepare(args, spec, seal, devices)
            before = self.files(args.outdir)
            execution = [dict(index=i, uuid=f'GPU-CPU-EXECUTE-{i}') for i in range(args.gpu_count)]
            proposed, changes = suite.inspect_preparation(args, spec, seal, execution)
            self.assertEqual(set(changes), set(args.chains))
            self.assertEqual(self.files(args.outdir), before)
            suite.prepare(args, spec, seal, execution)
            self.assertEqual(self.files(args.outdir), before)
            self.assertFalse((args.outdir / 'execution_binding.json').exists())
            rebound = suite.prepare(args, spec, seal, execution, start_run=True)
            self.assertEqual([p['gpu'] for p in rebound], execution)
            histories = list((args.outdir / 'gpu_binding_history').iterdir())
            self.assertEqual(len(histories), 1)
            for chain, before_plan in zip(args.chains, original):
                self.assertEqual(suite.read_json(histories[0] / f'{chain}.before.json'), before_plan)
            binding = suite.read_json(args.outdir / 'execution_binding.json')
            self.assertEqual(binding['gpu_bindings'], {name: device for name, device in zip(args.chains, execution)})

    def test_output_collision_and_checkpoint_block_rebinding(self):
        for group in ('fixed', 'dynamic'):
            base, args, spec, seal, devices = self.fixture(group)
            args.outdir.mkdir()
            collision = args.outdir / 'existing_checkpoint.pt'
            collision.write_text('must preserve\n')
            before = self.files(args.outdir)
            with self.assertRaisesRegex(ValueError, 'nonempty output directory'):
                suite.prepare(args, spec, seal, devices)
            self.assertEqual(self.files(args.outdir), before)
            collision.unlink()
            suite.prepare(args, spec, seal, devices)
            (args.outdir / f'{args.chains[0]}/joint_s12/last.pt').write_text('execution artifact\n')
            with self.assertRaisesRegex(ValueError, 'execution artifacts exist'):
                suite.prepare(args, spec, seal,
                    [dict(index=i, uuid=f'GPU-CPU-OTHER-{i}') for i in range(args.gpu_count)], start_run=True)

    def test_controller_retry_replaces_branch_flag_with_resume(self):
        for group in ('fixed', 'dynamic'):
            base, args, spec, seal, devices = self.fixture(group)
            plan = suite.prepare(args, spec, seal, devices)
            chain = args.chains[0]
            session = args.outdir / chain
            stage, = plan[0]['stages']
            last = Path(stage['outdir']) / 'last.pt'
            last.write_text('existing branch checkpoint; never loaded by fixture\n')
            suite.write_json(session / 'status.json', dict(status='failed', stage='joint_s12',
                plan_sha256=suite.digest_file(session / 'plan.json'), child=None))
            instance = controller.StageController(session, retry_failed=True)
            captured = []
            def intercept(command, **kwargs):
                captured.append(command)
                raise LaunchIntercepted('CPU intercepted worker launch')
            with patch.object(instance, 'completed_receipt', return_value=None), \
                    patch.object(instance, 'profile', return_value=None) as profile, \
                    patch.object(controller.subprocess, 'Popen', side_effect=intercept), \
                    contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(LaunchIntercepted):
                    instance.run()
            self.assertEqual(len(captured), 1)
            command = captured[0]
            self.assertNotIn('--branch-from-best', command)
            self.assertIn('--resume', command)
            self.assertEqual(command[command.index('--resume') + 1], str(last))
            self.assertEqual(command[command.index('--lr') + 1], '0.00005')
            parsed = trainer.arguments(command[2:])
            self.assertIsNone(parsed.branch_from_best)
            self.assertEqual(parsed.resume, last)

    def test_terminal_total_requires_all_members_of_the_selected_group(self):
        for group in ('fixed', 'dynamic'):
            for fail in (False, True):
                with self.subTest(group=group, fail=fail), tempfile.TemporaryDirectory() as temporary:
                    base = Path(temporary)
                    source = base / 'source'
                    source.mkdir()
                    (source / 'dummy.py').write_text('# CPU fixture\n')
                    args = suite.arguments(['--group', group, '--outdir', str(base / 'run')])
                    parent_shas = {}
                    for name in args.chains:
                        parent_file = base / f'{name}.pt'
                        parent_file.write_text(f'immutable synthetic CPU parent {name}\n')
                        parent_shas[name] = suite.digest_file(parent_file)
                    spec = dict(train_images=162770, image_dir='/images', partition_file='/partition',
                        experiment_names=list(args.chains),
                        parent_checkpoints={name: str(base / f'{name}.pt') for name in args.chains},
                        parent_sha256=parent_shas,
                        parent_steps={name: 0 for name in args.chains},
                        parent_epochs={name: 0 for name in args.chains})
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


if __name__ == '__main__':
    unittest.main(verbosity=2)
