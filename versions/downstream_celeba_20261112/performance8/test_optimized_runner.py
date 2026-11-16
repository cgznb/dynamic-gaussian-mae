"""CPU-only controller contracts. All artifacts and child processes are disposable."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock


HERE = Path(__file__).resolve().parent


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


overlay = load_module('performance8_controller_contract_tests', HERE / 'optimized_runner.py')
source = HERE.parent if (HERE.parent / 'runner.py').exists() else HERE.parent / 'source'
original = load_module('performance8_original_runner_tests', source / 'runner.py')


class ControllerContracts(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / 'run'
        self.output.mkdir()
        self.contract = {'suite_sha256': 'suite', 'data_root': 'data', 'jobs_sha256': 'jobs'}
        overlay.r = original

    def job(self, index=0, script='train_probe.py'):
        folder = self.output / f'job{index}'
        command = [sys.executable, str(self.root / script)]
        if script == 'train_probe.py':
            command += ['train']
        command += ['--outdir', str(folder), '--batch-size', '16' if script == 'extract.py' else '1024']
        return {'id': f'job{index}', 'command': command, 'receipt': str(folder / 'completion.json')}

    def receipt(self, job):
        original.write(job['receipt'], {'status': 'completed', 'completed': True})

    def queue(self, gpus=None):
        return overlay.MeasuredQueue(self.output, gpus or [{'uuid': 'GPU-test0', 'index': 0}],
                                     self.contract, 123, 'overlay-seal')

    def test_actual_command_allows_only_positive_extraction_batch(self):
        canonical = self.job(script='extract.py')['command']
        changed = overlay.actual_command(canonical, 64)
        self.assertEqual(overlay.value(canonical, '--batch-size'), '16')
        self.assertEqual(overlay.value(changed, '--batch-size'), '64')
        for invalid in (changed + ['--limit', '10'], changed[:1] + ['/other/extract.py'] + changed[2:],
                        changed[:2] + ['--outdir', '/other'] + changed[4:]):
            with self.assertRaises(ValueError):
                overlay.validate_actual(canonical, invalid)
        with self.assertRaises(ValueError):
            overlay.actual_command(canonical, 0)
        fit = self.job()['command']
        self.assertEqual(overlay.actual_command(fit, 64), fit)
        altered_fit = list(fit); altered_fit[-1] = '2048'
        with self.assertRaises(ValueError):
            overlay.validate_actual(fit, altered_fit)

    def test_completed_job_skips_spawn_and_rejects_changed_artifact(self):
        job = self.job()
        artifact = Path(job['receipt']).parent / 'artifact.txt'
        artifact.parent.mkdir(); artifact.write_text('original')
        original.write(job['receipt'], {'completed': True, 'status': 'completed',
                                       'artifacts_sha256': {'artifact.txt': original.digest(artifact)}})
        queue = self.queue()
        queue.matrix['jobs'][job['id']] = dict(status='completed', command_sha256=original.identity(job['command']),
                                              receipt_sha256=original.digest(job['receipt']))
        with mock.patch.object(overlay.subprocess, 'Popen', side_effect=AssertionError('must not spawn')):
            queue.run('fit', [job])
        artifact.write_text('corrupted')
        with self.assertRaisesRegex(ValueError, 'artifact changed'):
            queue.remaining([job])

    def test_crash_window_receipt_uses_persisted_actual_command(self):
        job = self.job(script='extract.py'); self.receipt(job)
        queue = self.queue()
        actual = overlay.actual_command(job['command'], 64)
        row = dict(status='pending', command=job['command'], command_sha256=original.identity(job['command']),
                   actual_command=actual, actual_command_sha256=original.identity(actual))
        queue.matrix['jobs'][job['id']] = row
        with mock.patch.object(overlay, 'validate_recovered', return_value={'completed': True}) as recovery:
            self.assertEqual(queue.remaining([job]), [])
        recovery.assert_called_once_with(job, row)
        self.assertEqual(overlay.value(row['actual_command'], '--batch-size'), '64')
        self.assertEqual(row['status'], 'completed')

    def test_recovery_rejects_actual_command_hash_mismatch(self):
        job = self.job(script='extract.py'); self.receipt(job)
        row = dict(actual_command=overlay.actual_command(job['command'], 64), actual_command_sha256='wrong')
        with self.assertRaisesRegex(ValueError, 'actual command hash'):
            overlay.validate_recovered(job, row)

    def test_same_gpu_lanes_are_distinct_and_intent_is_durable_before_spawn(self):
        gpus = [{'uuid': 'GPU-test0', 'index': 0}, {'uuid': 'GPU-test1', 'index': 1}]
        queue = self.queue(gpus)
        queue.probe_profiles = {gpu['uuid']: {'probe_slots_per_gpu': 2} for gpu in gpus}
        jobs = [self.job(index) for index in range(4)]
        spawned = []

        class Child:
            def __init__(self, pid): self.pid = pid
            def poll(self): return 0
            def wait(self, timeout=None): return 0

        def spawn(command, **kwargs):
            job = next(job for job in jobs if job['command'] == command)
            row = original.read(queue.path)['jobs'][job['id']]
            self.assertEqual(row['actual_command'], command)
            self.assertEqual(row['actual_command_sha256'], original.identity(command))
            self.assertEqual(kwargs['pass_fds'], (123,))
            self.assertTrue(kwargs['start_new_session'])
            spawned.append((kwargs['env']['CUDA_VISIBLE_DEVICES'], row['lane']))
            self.receipt(job)
            return Child(10000 + len(spawned))

        with mock.patch.object(overlay.subprocess, 'Popen', side_effect=spawn), mock.patch.object(overlay.time, 'sleep'):
            queue.run('fit', jobs)
        self.assertEqual(spawned, [('GPU-test0', 0), ('GPU-test1', 0), ('GPU-test0', 1), ('GPU-test1', 1)])
        self.assertEqual(len(set(spawned)), 4)
        self.assertTrue(all(row['status'] == 'completed' for row in queue.matrix['jobs'].values()))

    def test_worker_inherits_run_lock_after_controller_fd_closes(self):
        path = self.output / '.controller.lock'
        owner = path.open('a')
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        child = subprocess.Popen([sys.executable, '-B', '-c',
                                  'import sys; print("ready", flush=True); sys.stdin.buffer.read(1)'],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, pass_fds=(owner.fileno(),))
        try:
            self.assertEqual(child.stdout.readline(), b'ready\n')
            owner.close()
            with path.open('a') as contender:
                with self.assertRaisesRegex(RuntimeError, 'still own'):
                    overlay.acquire_lock(contender, wait=False)
            child.communicate(b'x', timeout=5)
            with path.open('a') as contender:
                overlay.acquire_lock(contender, wait=False)
        finally:
            owner.close()
            if child.poll() is None:
                child.kill(); child.wait(timeout=5)
            if child.stdout: child.stdout.close()
            if child.stdin: child.stdin.close()

    def main_fixture(self, phases):
        suite = self.root / 'suite'; suite.mkdir()
        original.write(suite / 'suite.json', {'data_root': str(self.root / 'data'),
                                             'models': [{'id': 'model', 'checkpoint': 'model.pt'}]})
        output = suite / 'run'; output.mkdir()
        contract = dict(suite_sha256=original.digest(suite / 'suite.json'),
                        data_root=str((self.root / 'data').resolve()), jobs_sha256=original.identity(phases))
        return suite, output, contract

    def test_completed_suite_uses_no_cuda_or_benchmark(self):
        phases = {key: [] for key in ('features_train_val', 'fit', 'features_test', 'evaluate')}
        suite, output, contract = self.main_fixture(phases)
        (output / 'results_summary.json').write_text('{}')
        original.write(output / 'matrix.json', {'contract': contract, 'jobs': {}})
        original.write(output / 'completion.json', {'status': 'completed', 'completed': True,
            'contract': contract, 'results_sha256': {'results_summary.json': original.digest(output / 'results_summary.json')}})
        with mock.patch.object(sys, 'argv', ['optimized_runner.py', '--suite-root', str(suite)]), \
             mock.patch.object(overlay.importlib, 'import_module', return_value=original), \
             mock.patch.object(overlay, 'verify_overlay', return_value='seal'), \
             mock.patch.object(original, 'task_specs', return_value=phases), \
             mock.patch.object(original, 'preflight'), \
             mock.patch.object(original, 'select_gpus', side_effect=AssertionError('no GPU access')), \
             mock.patch.object(overlay, 'benchmark', side_effect=AssertionError('no profiling')), \
             mock.patch.object(overlay.subprocess, 'run', side_effect=AssertionError('no CUDA subprocess')):
            overlay.main()

    def check_gate(self, mode):
        fit = self.job(10)
        phases = {'features_train_val': [], 'fit': [fit], 'features_test': [self.job(11, 'extract.py')], 'evaluate': []}
        suite, output, _ = self.main_fixture(phases)
        gate = output / 'validation_selection_complete.json'
        if mode == 'changed':
            original.write(gate, {'selected_heads': {fit['id']: 'different-checkpoint'}})
        calls = []
        owner = self

        class Queue:
            def __init__(self, *_):
                self.matrix = {'jobs': {}}
                self.extract_profiles = {}; self.probe_profiles = {}
            def remaining(self, jobs): return list(jobs)
            def run(self, phase, jobs):
                calls.append(phase)
                if phase == 'fit' and mode == 'failed': raise RuntimeError('synthetic fit failure')
                if phase == 'features_test':
                    owner.assertEqual(original.read(gate)['selected_heads'], {fit['id']: 'selected-checkpoint'})
                    raise RuntimeError('test phase reached after gate')

        expected = 'synthetic fit failure' if mode == 'failed' else ('Selected heads changed' if mode == 'changed' else 'test phase reached')
        with mock.patch.object(sys, 'argv', ['optimized_runner.py', '--suite-root', str(suite)]), \
             mock.patch.object(overlay.importlib, 'import_module', return_value=original), \
             mock.patch.object(overlay, 'verify_overlay', return_value='seal'), \
             mock.patch.object(original, 'task_specs', return_value=phases), \
             mock.patch.object(original, 'preflight'), \
             mock.patch.object(original, 'select_gpus', return_value=[{'uuid': 'GPU-fake', 'index': 0}]), \
             mock.patch.object(original, 'verify_job', return_value={'best_checkpoint_sha256': 'selected-checkpoint'}), \
             mock.patch.object(overlay, 'MeasuredQueue', Queue), \
             mock.patch.object(overlay, 'benchmark', return_value={}), \
             mock.patch.object(overlay.subprocess, 'run'), \
             self.assertRaisesRegex((RuntimeError, ValueError), expected):
            overlay.main()
        self.assertEqual('features_test' in calls, mode == 'passed')
        if mode == 'failed': self.assertFalse(gate.exists())

    def test_failed_fit_never_opens_test_gate(self): self.check_gate('failed')
    def test_changed_selected_head_prevents_test_access(self): self.check_gate('changed')
    def test_test_phase_requires_written_selection_gate(self): self.check_gate('passed')


if __name__ == '__main__':
    unittest.main()
