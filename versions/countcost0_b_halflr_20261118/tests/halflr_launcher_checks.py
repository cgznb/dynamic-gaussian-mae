#!/usr/bin/env python3
"""CPU launcher contracts for the frozen-best, half-LR single-GPU branch."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import halflr_suite as suite
import profile_spatial_training as profiler
import run_spatial_stages as controller
from training import train_dynamic as trainer

TASK = Path('/projects/xts0030/public/cxx/planned_tasks/gmae_countcost0_b_halflr_1gpu_20261118')


class LaunchIntercepted(RuntimeError):
    pass


class HalfLRLauncherChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metadata = suite.read_json(TASK / 'parent_metadata.json')
        cls.capture = suite.read_json(TASK / 'parent_capture.json')
        cls.seal = dict(source_sha256={'scripts/halflr_suite.py': suite.digest_file(ROOT / 'scripts/halflr_suite.py')},
            parent_sha256={'parents/parent_best.pt': cls.capture['sha256']},
            partition_sha256=suite.digest_file(suite.STORE / 'celeba/list_eval_partition.txt'))
        with patch.object(suite, 'TASK', TASK), patch.object(suite, 'runtime_versions', return_value={'CPU_fixture': True}):
            cls.protocol = suite.protocol(suite.arguments(['--check-only']), cls.seal)

    def fixture(self):
        temporary = tempfile.TemporaryDirectory(prefix='gmae_halflr_launcher_cpu_')
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        source = base / 'source'
        source.mkdir()
        (source / 'dummy.py').write_text('# Sealed CPU fixture; never executed.\n')
        parent = base / 'frozen_parent.pt'
        parent.write_text('immutable synthetic CPU parent\n')
        for key, value in (('ROOT', source), ('STORE', base / 'store')):
            replacement = patch.object(suite, key, value)
            replacement.start()
            self.addCleanup(replacement.stop)
        args = suite.arguments(['--outdir', str(base / 'run'), '--check-only'])
        spec = dict(self.protocol, parent_checkpoint=str(parent), parent_checkpoint_sha256=suite.digest_file(parent))
        seal = dict(source_sha256={'dummy.py': suite.digest_file(source / 'dummy.py')})
        devices = [dict(index=0, uuid='GPU-CPU-PREPARE')]
        return base, args, spec, seal, devices

    @staticmethod
    def files(root):
        return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob('*') if p.is_file()}

    def test_metadata_default_output_and_cumulative_budget(self):
        args = suite.arguments(['--check-only'])
        self.assertEqual(args.chains, ('b_halflr',))
        self.assertEqual(args.gpu_count, 1)
        self.assertEqual(args.outdir.name, 'spatial_countcost0_b_halflr_1gpu_20261118')
        self.assertFalse(args.outdir.is_relative_to(TASK))
        self.assertNotEqual(args.outdir, Path(self.capture['parent_run']))
        self.assertEqual(self.protocol['parent_step'], self.metadata['step'])
        self.assertEqual(self.protocol['parent_epoch'], self.metadata['epoch'])
        self.assertEqual(self.protocol['parent_best_validation_mse'], self.metadata['best_val'])
        self.assertEqual(self.protocol['parent_checkpoint_sha256'], self.capture['sha256'])
        self.assertEqual(self.protocol['maximum_epochs'], 200)
        self.assertEqual(self.protocol['epoch_budget_semantics'], 'cumulative including inherited parent training')
        self.assertEqual((self.protocol['parent_learning_rate'], self.protocol['starting_lr']), (1e-4, 5e-5))
        self.assertEqual((self.protocol['physical_microbatch_size'], self.protocol['gradient_accumulation']), (4, 8))
        self.assertTrue(self.protocol['early_stop_reset'])

    def test_plan_parses_in_actual_trainer_and_profiler(self):
        args = suite.arguments(['--check-only'])
        plan = suite.build_plan(args, self.protocol, self.seal, dict(index=0, uuid='GPU-CPU'), 'b_halflr')
        stage, = plan['stages']
        training = trainer.arguments(stage['command'][2:])
        profile = profiler.arguments(stage['profile_command'][2:])
        self.assertEqual(stage['expected_epochs'], 200)
        self.assertEqual(stage['expected_steps'], 1017400)
        self.assertEqual(stage['starting_epoch'], self.metadata['epoch'])
        self.assertEqual(stage['starting_step'], self.metadata['step'])
        self.assertEqual(plan['parent'], dict(kind='checkpoint', checkpoint=self.protocol['parent_checkpoint'],
            sha256=self.capture['sha256']))
        self.assertEqual(plan['protected_artifacts'], {self.protocol['parent_checkpoint']: self.capture['sha256']})
        self.assertTrue(plan['require_idle_gpu'] and plan['strict_capacity_receipt'])
        for parsed in (training, profile):
            self.assertEqual((parsed.batch_size, parsed.gradient_accumulation), (4, 8))
            self.assertEqual((parsed.count_cost, parsed.max_gaussians, parsed.seed), (0., 1024, 44))
        self.assertEqual((training.lr, training.min_lr, training.warmup_epochs), (5e-5, 5e-5, 0.))
        self.assertEqual((training.model_stage, profile.stage), ('dual_ca', 'dual_ca'))
        self.assertEqual(training.branch_from_best, Path('{parent_checkpoint}'))
        self.assertEqual(profile.checkpoint, Path('{parent_checkpoint}'))
        self.assertFalse(profile.from_scratch)
        self.assertEqual((training.early_stop_patience, training.early_stop_min_delta), (10, 0.))
        self.assertEqual((training.val_samples, training.val_seed, training.precision), (256, 1044, 'bf16'))
        self.assertGreaterEqual(profile.steps, 2)
        for key in ('resume', 'init_from', 'continue_from', 'transfer_from', 'max_steps', 'train_limit'):
            self.assertIsNone(getattr(training, key))

    def test_first_execution_rebinds_only_gpu_and_archives_prepared_plan(self):
        base, args, spec, seal, devices = self.fixture()
        original, = suite.prepare(args, spec, seal, devices)
        before = self.files(args.outdir)
        execution = [dict(index=0, uuid='GPU-CPU-EXECUTE')]
        proposed, changes = suite.inspect_preparation(args, spec, seal, execution)
        self.assertEqual(set(changes), {'b_halflr'})
        self.assertEqual({row['field'] for row in changes['b_halflr']}, {'gpu.uuid', 'gpu_lock_path'})
        self.assertEqual(self.files(args.outdir), before)
        suite.prepare(args, spec, seal, execution)
        self.assertEqual(self.files(args.outdir), before)
        self.assertFalse((args.outdir / 'execution_binding.json').exists())
        rebound, = suite.prepare(args, spec, seal, execution, start_run=True)
        self.assertEqual(rebound['gpu'], execution[0])
        histories = list((args.outdir / 'gpu_binding_history').iterdir())
        self.assertEqual(len(histories), 1)
        self.assertEqual(suite.read_json(histories[0] / 'b_halflr.before.json'), original)
        binding = suite.read_json(args.outdir / 'execution_binding.json')
        self.assertEqual(binding['gpu_bindings'], {'b_halflr': execution[0]})
        stable = self.files(args.outdir)
        with self.assertRaisesRegex(ValueError, 'already bound'):
            suite.prepare(args, spec, seal, devices, start_run=True)
        self.assertEqual(self.files(args.outdir), stable)

    def test_output_collision_and_protocol_change_preserve_existing_files(self):
        base, args, spec, seal, devices = self.fixture()
        args.outdir.mkdir()
        collision = args.outdir / 'existing_checkpoint.pt'
        collision.write_text('must preserve\n')
        before = self.files(args.outdir)
        with self.assertRaisesRegex(ValueError, 'nonempty output directory'):
            suite.prepare(args, spec, seal, devices)
        self.assertEqual(self.files(args.outdir), before)
        collision.unlink()
        suite.prepare(args, spec, seal, devices)
        before = self.files(args.outdir)
        with self.assertRaisesRegex(ValueError, 'Existing suite protocol differs'):
            suite.prepare(args, dict(spec, starting_lr=1e-4), seal, devices)
        self.assertEqual(self.files(args.outdir), before)

    def test_checkpoint_blocks_automatic_rebinding(self):
        base, args, spec, seal, devices = self.fixture()
        suite.prepare(args, spec, seal, devices)
        (args.outdir / 'b_halflr/joint_s12/last.pt').write_text('execution artifact\n')
        before = self.files(args.outdir)
        with self.assertRaisesRegex(ValueError, 'execution artifacts exist'):
            suite.prepare(args, spec, seal, [dict(index=0, uuid='GPU-CPU-OTHER')], start_run=True)
        self.assertEqual(self.files(args.outdir), before)

    def test_requires_exactly_one_index_zero_gpu_with_process_telemetry(self):
        args = suite.arguments(['--check-only'])
        valid = dict(index=0, uuid='GPU-CPU', compute_processes=[])
        with patch.object(suite, 'gpu_inventory', return_value=[valid]):
            self.assertEqual(suite.inventory_one(args), [valid])
        for invalid in ([], [valid, dict(valid, index=1, uuid='GPU-CPU-2')],
                [dict(valid, index=1)], [dict(valid, compute_processes=None)]):
            with self.subTest(invalid=invalid), patch.object(suite, 'gpu_inventory', return_value=invalid):
                with self.assertRaises(ValueError):
                    suite.inventory_one(args)

    def test_controller_retry_replaces_branch_flag_with_resume_before_popen(self):
        base, args, spec, seal, devices = self.fixture()
        plan, = suite.prepare(args, spec, seal, devices)
        session = args.outdir / 'b_halflr'
        stage, = plan['stages']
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
        self.assertEqual(command[command.index('--min-lr') + 1], '0.00005')
        parsed = trainer.arguments(command[2:])
        self.assertIsNone(parsed.branch_from_best)
        self.assertEqual(parsed.resume, last)
        self.assertEqual(profile.call_args.args[2], command)


if __name__ == '__main__':
    unittest.main(verbosity=2)
