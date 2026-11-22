#!/usr/bin/env python3
"""CPU fixtures for scientifically unchanged two-arm resume and handoff guards.

All checkpoints below are synthetic metadata/tensor fixtures. No GPU contexts,
training processes, or live experiment files are opened for mutation.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
import run_4gpu as original
import resume_2gpu as resume
from training import train_dynamic as trainer
from training.reparam_runtime import SamplingGenerators, sampling_metadata
from repro.paper_schedule import WarmupCosineSchedule


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def files(root):
    return {str(path.relative_to(root)): hash_file(path) for path in root.rglob('*') if path.is_file()}


class ResumeTwoGpuChecks(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='gmae_resume_2gpu_cpu_')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / 'original_suite'
        self.output.mkdir()
        self.images = self.root / 'images'
        self.images.mkdir()
        self.partition = self.root / 'partition.txt'
        self.partition.write_text('000001.jpg 0\n000002.jpg 1\n000003.jpg 2\n')
        # Preserve production epoch geometry without manufacturing 163k files.
        # Only partition parsing is mocked; production names/hash/file-coverage
        # and geometry comparisons still execute against this synthetic split.
        self.splits = {0: ['000001.jpg'] * 162770, 1: ['000002.jpg'] * 256,
                       2: ['000003.jpg']}
        for filename in ('000001.jpg', '000002.jpg', '000003.jpg'):
            (self.images / filename).touch()
        partitions = patch.object(trainer, 'parse_partitions', return_value=self.splits)
        partitions.start()
        self.addCleanup(partitions.stop)
        self.devices = [dict(index=i, uuid=f'GPU-NEW-{i}', idle=True,
            total_mib=81920, free_mib=81900, utilization=0, has_compute_process=False) for i in range(2)]
        original_devices = [dict(index=i, uuid=f'GPU-OLD-{i}', idle=True) for i in range(4)]
        args = argparse.Namespace(outdir=self.output, image_dir=self.images,
            partition_file=self.partition, gpus=['0', '1', '2', '3'])
        with patch.object(original, 'inventory', return_value=original_devices), \
                patch.object(original, 'import_receipt', return_value=dict(source_files=trainer.SOURCE_FILES)):
            self.plan, _ = original.build_plan(args)
        write_json(self.output / 'plan.json', self.plan)
        self.rows = {row['name']: row for row in self.plan['runs']}
        self.checkpoints = {}
        self.configs = {}
        self.manifests = {}
        for row in self.plan['runs']:
            name = row['name']
            parsed = trainer.arguments(row['training_command'][3:])
            config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(parsed).items()}
            intensity = dict(intensity_grid=[8, 8], initial_expected_count=512., max_gaussians=1024, fourier_bands=4)
            if row['fixed_gaussians'] is not None:
                intensity['fixed_gaussians'] = row['fixed_gaussians']
            config.update(source_sha256=row['training_source_sha256'], model_format_version=2,
                model=copy.deepcopy(trainer.MODEL_CONFIG), intensity_model=intensity,
                reader_config=trainer.reader_configuration(parsed), optimizer_name='AdamW',
                optimizer_betas=[.9, .95], steps_per_epoch=5087, microbatches_per_epoch=10174,
                physical_microbatch_size=16, effective_batch_size=32,
                lr_schedule_kind='linear_warmup_cosine', sampling=sampling_metadata(parsed))
            manifest = dict(partition_file=str(self.partition), partition_sha256=hash_file(self.partition),
                image_dir=str(self.images), train_names_sha256=trainer.names_hash(self.splits[0]),
                val_names_sha256=trainer.names_hash(self.splits[1]), train_count=162770, val_count=256,
                official_counts={'0': 162770, '1': 19867, '2': 19962}, test_used=False,
                physical_microbatch_size=16, gradient_accumulation=2, effective_batch_size=32,
                model_stage='dual_ca', model_format_version=2, model_variant=original.variant(row),
                reader_config=trainer.reader_configuration(parsed), sampling=sampling_metadata(parsed))
            completed = name in resume.COMPLETED_NAMES
            epoch = {'transport_cost0': 33, 'density_score_fixed512': 98}.get(name, 17)
            next_batch = 0 if completed else 4
            step = epoch * 5087 + next_batch // 2
            state = dict(format_version=2, model_format_version=2, model_stage='dual_ca',
                variant=original.variant(row), model={'fixture.weight': torch.tensor([.5])},
                optimizer=dict(state={0: dict(step=torch.tensor(float(step)), exp_avg=torch.tensor([.01]),
                    exp_avg_sq=torch.tensor([.001]))}, param_groups=[dict(params=[0], lr=1e-4,
                    betas=(.9, .95), eps=1e-8, weight_decay=.05, amsgrad=False)]), scaler={},
                epoch=epoch, next_batch=next_batch, step=step, best_val=.01,
                config=config, manifest=manifest, lineage=dict(starting_epoch=0, starting_step=0,
                    initialization='random_joint_s12'), count_baseline_state=dict(value=.012, updates=step),
                lr_schedule=WarmupCosineSchedule(1e-4, 1e-4, 0, 200, 5087).state_dict(step),
                rng=dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                    cuda=[torch.tensor([1, 2, 3, 4], dtype=torch.uint8)]),
                sampling_rng=SamplingGenerators('cpu', 44).state_dict(),
                sampler_state=dict(seed=44, epoch=epoch, next_batch=next_batch, batch_size=16,
                    gradient_accumulation=2, effective_batch_size=32, train_names_sha256=manifest['train_names_sha256']),
                early_stopping=dict(format_version=1, patience=10, min_delta=0., best=.01,
                    bad_epochs=10 if completed else 2, best_epoch=epoch-10 if completed else epoch-2,
                    last_epoch=epoch), epoch_best_metric=None if completed else .011,
                last_validation=dict(step=step, full_image_mse=.011, samples=256))
            directory = self.output / name / 'joint_s12'
            directory.mkdir(parents=True)
            write_json(directory / 'config.json', config)
            write_json(directory / 'manifest.json', manifest)
            torch.save(state, directory / 'last.pt')
            torch.save(state, directory / 'best.pt')
            write_json(directory / 'progress.json', dict(status='completed' if completed else 'running',
                step=step, epoch=epoch, next_batch=next_batch))
            (directory / 'events.jsonl').write_text(json.dumps(dict(event='train', step=step)) + '\n')
            (directory / '.run.lock').write_text('stale CPU fixture\n')
            if completed:
                write_json(directory / 'completion.json', dict(status='completed',
                    execution_kind='full_selected_training', variant=original.variant(row),
                    source_sha256=row['training_source_sha256'], checkpoint=str(directory / 'last.pt'),
                    checkpoint_sha256=hash_file(directory / 'last.pt'), step=step,
                    full_epochs_completed=epoch, next_batch=0, requested_epochs=200,
                    early_stopped=True, termination_reason='early_stopping',
                    early_stopping=state['early_stopping'], max_steps=None, train_limit=None))
            self.checkpoints[name] = state
            self.configs[name] = config
            self.manifests[name] = manifest
        (self.output / '.suite.lock').write_text('stale original CPU fixture\n')
        write_json(self.output / 'suite_status.json', dict(status='running', updated_at='2000-01-01T00:00:00+00:00'))
        self.age_files()

    def age_files(self):
        old = time.time() - 3600
        for path in self.root.rglob('*'):
            if path.is_file():
                os.utime(path, (old, old))

    def test_only_two_authorized_arms_and_exact_last_checkpoint_commands(self):
        self.assertEqual(resume.SELECTED_NAMES, ('transport_cost001', 'transport_fixed512'))
        self.assertEqual(resume.COMPLETED_NAMES, ('transport_cost0', 'density_score_fixed512'))
        for name in resume.SELECTED_NAMES:
            row = self.rows[name]
            command = resume.resume_command(row, self.output)
            self.assertEqual(command[:-2], row['training_command'])
            self.assertEqual(command[-2:], ['--resume', str(self.output / name / 'joint_s12/last.pt')])
            parsed = trainer.arguments(command[3:])
            self.assertEqual((parsed.batch_size, parsed.gradient_accumulation, parsed.precision), (16, 2, 'bf16'))
            self.assertEqual((parsed.lr, parsed.min_lr, parsed.epochs, parsed.early_stop_patience), (1e-4, 1e-4, 200, 10))
            self.assertEqual(parsed.poisson_mode, row['poisson_mode'])
            self.assertEqual(parsed.fixed_gaussians, row['fixed_gaussians'])
            self.assertEqual(parsed.count_cost, row['count_cost'])
            self.assertIsNone(parsed.max_steps)
            self.assertIsNone(parsed.train_limit)

    def test_completed_arms_and_absent_last_checkpoint_cannot_relaunch(self):
        before = files(self.output)
        for name in resume.COMPLETED_NAMES:
            with self.subTest(name=name), self.assertRaises(ValueError):
                resume.resume_command(self.rows[name], self.output)
        self.assertEqual(files(self.output), before)
        name = resume.SELECTED_NAMES[0]
        checkpoint = self.output / name / 'joint_s12/last.pt'
        checkpoint.unlink()
        # best.pt exists, but is never an automatic fallback for last.pt.
        self.assertTrue(checkpoint.with_name('best.pt').is_file())
        with self.assertRaises(ValueError):
            resume.resume_command(self.rows[name], self.output)
        torch.save(self.checkpoints[name], checkpoint)
        write_json(checkpoint.with_name('completion.json'), dict(status='completed'))
        with self.assertRaises(ValueError):
            resume.resume_command(self.rows[name], self.output)

    def test_migration_capacity_and_probe_outputs_are_isolated(self):
        before = files(self.output)
        migration = self.output / 'resume_migrations/fixture_not_created'
        hashes = {name: hash_file(self.output / name / 'joint_s12/last.pt')
                  for name in resume.SELECTED_NAMES}
        commands = resume.phase_commands(self.plan, self.output, migration, hashes)
        self.assertEqual(set(commands), {'cuda', 'resumed_capacity', 'probe', 'training'})
        for phase, selected in commands.items():
            self.assertEqual(set(selected), set(resume.SELECTED_NAMES))
            for name, command in selected.items():
                self.assertEqual(command[0], self.plan['python'])
                if phase == 'training':
                    self.assertEqual(command, self.rows[name]['training_command'] +
                        ['--resume', str(self.output / name / 'joint_s12/last.pt')])
                else:
                    option = {'cuda': '--output', 'probe': '--outdir',
                              'resumed_capacity': '--worker-output'}[phase]
                    target = Path(command[command.index(option)+1])
                    self.assertTrue(target.is_relative_to(migration / name), target)
                    if phase == 'resumed_capacity':
                        self.assertEqual(command[command.index('--expected-checkpoint-sha256')+1], hashes[name])
        self.assertFalse(migration.exists())
        self.assertEqual(files(self.output), before)

    def test_checkpoint_audit_accepts_populated_mid_epoch_training_state(self):
        for name in resume.SELECTED_NAMES:
            result = resume.checkpoint_audit(self.checkpoints[name], self.configs[name], self.manifests[name], self.rows[name])
            self.assertIsInstance(result, dict)

    def test_checkpoint_audit_rejects_missing_rng_moments_or_changed_recipe(self):
        name = resume.SELECTED_NAMES[0]
        reference = self.checkpoints[name]
        for label, corrupt in (
                ('sampling_rng', lambda c: c.pop('sampling_rng')),
                ('optimizer', lambda c: c['optimizer'].__setitem__('state', {})),
                ('lr', lambda c: c['config'].__setitem__('lr', 5e-5)),
                ('source', lambda c: c['config']['source_sha256'].__setitem__('src/spatial_gmae.py', 'wrong')),
                ('manifest', lambda c: c['manifest'].__setitem__('train_names_sha256', 'wrong')),
                ('sampler', lambda c: c['sampler_state'].__setitem__('next_batch', 6))):
            with self.subTest(case=label):
                state = copy.deepcopy(reference)
                corrupt(state)
                with self.assertRaises(ValueError):
                    resume.checkpoint_audit(state, self.configs[name], self.manifests[name], self.rows[name])

    def test_epoch_boundary_pre_patience_checkpoint_is_rejected(self):
        name = resume.SELECTED_NAMES[0]
        state = copy.deepcopy(self.checkpoints[name])
        state.update(next_batch=0, step=state['epoch']*5087)
        state['sampler_state']['next_batch'] = 0
        state['lr_schedule'] = WarmupCosineSchedule(1e-4, 1e-4, 0, 200, 5087).state_dict(state['step'])
        state['early_stopping']['last_epoch'] = state['epoch'] - 1
        with self.assertRaises(ValueError):
            resume.checkpoint_audit(state, self.configs[name], self.manifests[name], self.rows[name])

    def test_other_two_arms_require_formal_completion_and_checkpoint_hash(self):
        for name in resume.COMPLETED_NAMES:
            row = self.rows[name]
            resume.verify_completion(self.output, row, checkpoint=self.checkpoints[name])
            path = self.output / name / 'joint_s12/completion.json'
            saved = json.loads(path.read_text())
            for field, value in (('execution_kind', 'bounded_training_probe'), ('checkpoint_sha256', 'wrong'),
                                  ('next_batch', 2), ('termination_reason', 'bounded_probe')):
                with self.subTest(name=name, field=field):
                    write_json(path, dict(saved, **{field: value}))
                    with self.assertRaises(ValueError):
                        resume.verify_completion(self.output, row, checkpoint=self.checkpoints[name])
            write_json(path, saved)

    def test_fresh_artifacts_block_handoff_and_mutation_invalidates_stability(self):
        observed = resume.observe_artifacts(self.output)
        self.assertTrue(observed)
        now = time.time()
        stale = {path: dict(stat, mtime_ns=int((now-3600)*1e9), ctime_ns=int((now-3600)*1e9))
                 for path, stat in observed.items()}
        self.assertEqual(resume.handoff_blockers(stale, now), [])
        for suffix in ('last.pt', 'progress.json', 'events.jsonl'):
            matching = next(path for path in stale if path.endswith(suffix))
            fresh = copy.deepcopy(stale)
            fresh[matching]['mtime_ns'] = int((now-1)*1e9)
            self.assertTrue(resume.handoff_blockers(fresh, now), suffix)
        self.assertIsNone(resume.require_stable(observed, copy.deepcopy(observed)))
        path = self.output / resume.SELECTED_NAMES[0] / 'joint_s12/events.jsonl'
        with path.open('a') as handle:
            handle.write(json.dumps(dict(event='train', step=900000)) + '\n')
        changed = resume.observe_artifacts(self.output)
        with self.assertRaises(ValueError):
            resume.require_stable(observed, changed)

    def test_declaration_and_quiet_artifacts_are_both_required_despite_free_locks(self):
        before = files(self.output)
        for declared, now in ((False, time.time()+7200), (True, time.time())):
            with self.subTest(declared=declared), patch.object(resume.subprocess, 'Popen') as child:
                report = resume.inspect_suite(self.output, ['0', '1'],
                    previous_task_stopped=declared, inventory_fn=lambda: self.devices, now_seconds=now)
                self.assertFalse(report['launch_ready'])
                self.assertTrue(report['blockers'])
                child.assert_not_called()
        self.assertEqual(files(self.output), before)

    def test_valid_declared_quiet_handoff_is_ready_without_writes(self):
        before = files(self.root)
        with patch.object(resume.subprocess, 'Popen') as child:
            report = resume.inspect_suite(self.output, ['0', '1'], previous_task_stopped=True,
                inventory_fn=lambda: self.devices, now_seconds=time.time()+7200)
            self.assertTrue(report['launch_ready'], report['blockers'])
            child.assert_not_called()
        self.assertEqual(files(self.root), before)

    def test_busy_or_duplicate_selected_gpus_cannot_be_launch_ready(self):
        for devices, selectors in (([dict(row, idle=False) for row in self.devices], ['0', '1']),
                                   (self.devices, ['0', '0']), (self.devices[:1], ['0', '1'])):
            with self.subTest(selectors=selectors, devices=len(devices)), \
                    patch.object(resume.subprocess, 'Popen') as child:
                try:
                    report = resume.inspect_suite(self.output, selectors, previous_task_stopped=True,
                        inventory_fn=lambda: devices, now_seconds=time.time()+7200)
                except ValueError:
                    pass
                else:
                    self.assertFalse(report['launch_ready'])
                child.assert_not_called()

    def test_load_suite_preserves_original_plan_and_rejects_recipe_or_data_drift(self):
        before = files(self.output)
        loaded = resume.load_suite(self.output)
        self.assertEqual(loaded, self.plan)
        self.assertEqual(files(self.output), before)
        path = self.output / resume.SELECTED_NAMES[0] / 'joint_s12/config.json'
        saved = json.loads(path.read_text())
        write_json(path, dict(saved, batch_size=32, gradient_accumulation=1))
        with self.assertRaises(ValueError):
            resume.load_suite(self.output)
        write_json(path, saved)
        self.partition.write_text('changed partition identity\n')
        with self.assertRaises(ValueError):
            resume.load_suite(self.output)

    def test_existing_suite_or_trainer_lock_blocks_without_launch(self):
        for path in (self.output / '.suite.lock',
                     self.output / resume.SELECTED_NAMES[0] / 'joint_s12/.run.lock'):
            with self.subTest(lock=path.name), path.open('r') as handle, \
                    patch.object(resume.subprocess, 'Popen') as child:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                report = resume.inspect_suite(self.output, ['0', '1'], previous_task_stopped=True,
                    inventory_fn=lambda: self.devices, now_seconds=time.time()+7200)
                self.assertFalse(report['launch_ready'])
                self.assertTrue(report['blockers'])
                child.assert_not_called()

    def test_existing_gpu_lock_blocks_inspection_and_execution(self):
        future = time.time()+7200
        args = argparse.Namespace(outdir=self.output, previous_task_stopped=True)
        with patch.object(resume, 'STORE', self.root), \
                patch.object(resume, 'inventory', return_value=self.devices), \
                patch.object(resume.time, 'time', return_value=future), \
                patch.object(resume.subprocess, 'Popen') as child:
            report = resume.inspect_suite(self.output, ['0', '1'], previous_task_stopped=True,
                inventory_fn=lambda: self.devices, now_seconds=future)
            self.assertTrue(report['launch_ready'], report['blockers'])
            for prefix in resume.LOCK_PREFIXES:
                lock = self.root / f'{prefix}{self.devices[0]["uuid"]}.lock'
                with self.subTest(prefix=prefix), lock.open('a+') as handle:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    blocked = resume.inspect_suite(self.output, ['0', '1'], previous_task_stopped=True,
                        inventory_fn=lambda: self.devices, now_seconds=future)
                    self.assertFalse(blocked['launch_ready'])
                    with self.assertRaises(BlockingIOError):
                        resume.execute(args, self.plan, report)
            child.assert_not_called()
        self.assertFalse((self.output / 'resume_migrations').exists())

    def test_execution_rejects_artifacts_changed_during_observation(self):
        future = time.time()+7200
        report = resume.inspect_suite(self.output, ['0', '1'], previous_task_stopped=True,
            inventory_fn=lambda: self.devices, now_seconds=future)
        self.assertTrue(report['launch_ready'], report['blockers'])
        args = argparse.Namespace(outdir=self.output, previous_task_stopped=True)
        def worker_write(seconds):
            self.assertEqual(seconds, resume.STABILITY_SECONDS)
            path = self.output / resume.SELECTED_NAMES[0] / 'joint_s12/events.jsonl'
            with path.open('a') as handle:
                handle.write('{"event": "remote_worker_still_active"}\n')
        with patch.object(resume, 'STORE', self.root), \
                patch.object(resume, 'inventory', return_value=self.devices), \
                patch.object(resume.time, 'time', return_value=future), \
                patch.object(resume.time, 'sleep', side_effect=worker_write) as observation, \
                patch.object(resume.subprocess, 'Popen') as child, \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, 'changed during handoff'):
                resume.execute(args, self.plan, report)
            observation.assert_called_once_with(resume.STABILITY_SECONDS)
            child.assert_not_called()
        self.assertFalse((self.output / 'resume_migrations').exists())

    def test_check_only_entrypoint_never_writes_or_launches(self):
        before = files(self.root)
        inspect = resume.inspect_suite
        def fixture_inspect(*args, **kwargs):
            kwargs['inventory_fn'] = lambda: self.devices
            kwargs['now_seconds'] = time.time()+7200
            return inspect(*args, **kwargs)
        with patch.object(resume, 'inspect_suite', side_effect=fixture_inspect), \
                patch.object(resume.subprocess, 'Popen') as child, contextlib.redirect_stdout(io.StringIO()):
            resume.main(['--check-only', '--outdir', str(self.output), '--gpus', '0', '1'])
            child.assert_not_called()
        self.assertEqual(files(self.root), before)


if __name__ == '__main__':
    unittest.main(verbosity=2)
