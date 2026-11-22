#!/usr/bin/env python3
"""Measured scheduling overlay; the sealed scientific workers remain unchanged."""
import argparse
import fcntl
import importlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
r = None


def value(command, key):
    return command[command.index(key) + 1]


def actual_command(command, batch):
    result = list(command)
    if Path(result[1]).name in ('extract.py', 'extract_fixed.py'):
        result[result.index('--batch-size') + 1] = str(batch)
    validate_actual(command, result)
    return result


def validate_actual(canonical, actual):
    expected = list(canonical)
    if Path(expected[1]).name in ('extract.py', 'extract_fixed.py'):
        index = expected.index('--batch-size') + 1
        if len(actual) != len(expected) or int(actual[index]) <= 0:
            raise ValueError('Invalid extraction batch override')
        expected[index] = actual[index]
    if expected != actual:
        raise ValueError('Performance overlay may only change extraction batch size')


def verify_overlay(suite):
    seal = r.read(HERE / 'seal.json')
    if seal['parent_suite_sha256'] != r.digest(suite / 'suite.json'):
        raise ValueError('Performance overlay belongs to another sealed suite')
    for relative, expected in seal['files_sha256'].items():
        if r.digest(HERE / relative) != expected:
            raise ValueError(f'Performance overlay source changed: {relative}')
    launcher = suite / 'launch_8gpu_optimized.sh'
    if r.digest(launcher) != seal['launcher_sha256']:
        raise ValueError('Performance launcher changed')
    return r.digest(HERE / 'seal.json')


def acquire_lock(lock, wait=True):
    last_message = 0
    while True:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            if not wait:
                raise RuntimeError('The existing controller or its workers still own this run')
            if time.monotonic() - last_message >= 30:
                print('Waiting for the existing run to release its lock; no active work is stopped.', flush=True)
                last_message = time.monotonic()
            time.sleep(2)


def cleanup(children):
    # Never discover or kill external processes. Descendants inherit the run lock.
    for process, handle, _ in children.values():
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for process, handle, _ in children.values():
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=10)
        finally:
            handle.close()


def validate_recovered(job, row):
    """Check both content integrity and job identity after a controller crash."""
    command = row.get('actual_command', job['command'])
    validate_actual(job['command'], command)
    if 'actual_command_sha256' in row and row['actual_command_sha256'] != r.identity(command):
        raise ValueError('Recorded actual command hash differs')
    receipt = r.verify_job(job)
    script = Path(command[1]).name
    if script == 'extract.py':
        import extract
        import numpy as np
        import torch
        from data import load_metadata
        metadata = r.read(Path(job['receipt']).parent / 'metadata.json')
        annotations = load_metadata(value(command, '--data-root'))
        split = value(command, '--split')
        split_id = {'train': 0, 'val': 1, 'test': 2}[split]
        names = [name for name, part in zip(annotations['names'], annotations['splits']) if part == split_id]
        expected = dict(model_id=value(command, '--model-id'), split=split,
                        condition=value(command, '--condition'), execution_kind='full_split',
                        checkpoint_sha256=r.digest(value(command, '--checkpoint')),
                        count=len(names), names_sha256=extract.names_sha256(names),
                        batch_size=int(value(command, '--batch-size')),
                        data_root=str(Path(value(command, '--data-root')).resolve()))
        if any(metadata.get(key) != val for key, val in expected.items()):
            raise ValueError(f'Recovered cache identity does not match its job: {job["id"]}')
        if metadata['source_sha256'] != {name: r.digest(Path(command[1]).parent / name)
                                         for name in ('data.py', 'encoder.py', 'extract.py')}:
            raise ValueError('Recovered cache used different source')
        model = extract.FrozenEncoder.load(value(command, '--checkpoint'))
        common = dict(checkpoint_sha256=expected['checkpoint_sha256'], model_config=model.model_config,
            feature_protocol=extract.FEATURE_PROTOCOL, mask_protocol=extract.MASK_PROTOCOL,
            mask_seed=1044, data_root=expected['data_root'],
            partition_sha256=annotations['hashes']['list_eval_partition.txt']['sha256'],
            source_sha256=metadata['source_sha256'], inference_dtype='float32', storage_dtype='float16',
            torch_version=str(torch.__version__), numpy_version=np.__version__,
            image_input='aligned RGB [0,1], center crop H208 W176, no resize or augmentation',
            spatial_order='row-major 4x4 cells; D channels contiguous; adaptive bins; visible denominator')
        identity = dict(**common, model_id=expected['model_id'],
            extraction_signature=extract.canonical_hash(common), split=split, condition=expected['condition'],
            names_sha256=expected['names_sha256'], count=len(names), execution_kind='full_split',
            requested_limit=None, batch_size=expected['batch_size'], device=value(command, '--device'), torch_threads=2)
        identity = json.loads(json.dumps(identity))  # Checkpoint tuples serialize as JSON lists.
        if any(metadata.get(key) != val for key, val in identity.items()):
            raise ValueError('Recovered cache protocol or numeric identity differs')
        if metadata.get('annotation_hashes') != annotations['hashes']:
            raise ValueError('Recovered annotation hashes differ')
        extract._verify_existing(Path(job['receipt']).parent, identity)
    else:
        # Both original completed-receipt paths validate the full scientific
        # contract and return before creating a CUDA head or writing results.
        import train_probe
        train_probe.main(command[2:])
    return receipt


class MeasuredQueue:
    def __init__(self, output, gpus, contract, lock_fd, seal):
        self.output, self.gpus, self.contract = output, gpus, contract
        self.lock_fd, self.seal = lock_fd, seal
        self.lock_fds = (lock_fd,)
        self.path = output / 'matrix.json'
        self.matrix = r.read(self.path) if self.path.exists() else dict(contract=contract, jobs={})
        if self.matrix['contract'] != contract:
            raise ValueError('Existing run configuration differs; use a new --outdir')
        (output / 'logs').mkdir(exist_ok=True)
        self.children = {}
        self.extract_profiles = {}
        self.probe_profiles = {}

    def save(self, phase):
        self.matrix.update(phase=phase, heartbeat_at=r.now(), controller_pid=os.getpid(),
                           performance_overlay_sha256=self.seal)
        r.write(self.path, self.matrix)

    def remaining(self, jobs):
        pending = []
        for job in jobs:
            row = self.matrix['jobs'].get(job['id'])
            if row:
                if row['command_sha256'] != r.identity(job['command']):
                    raise ValueError(f'Canonical job command changed: {job["id"]}')
                if row['status'] == 'completed':
                    r.verify_job(job, row.get('receipt_sha256'))
                    continue
                if Path(job['receipt']).exists():
                    validate_recovered(job, row)
                    row.update(status='completed', receipt_sha256=r.digest(job['receipt']),
                               recovered_at=r.now())
                    continue
            pending.append(job)
        return pending

    def run(self, phase, jobs):
        pending = self.remaining(jobs)
        for job in pending:
            self.matrix['jobs'][job['id']] = dict(status='pending', phase=phase,
                command=job['command'], command_sha256=r.identity(job['command']), receipt=job['receipt'])
        profiles = self.extract_profiles if phase.startswith('features') else self.probe_profiles
        lanes = []
        # Round-robin GPUs before adding second/third/fourth lanes.
        for lane in range(4):
            for index, gpu in enumerate(self.gpus):
                profile = profiles.get(gpu['uuid'], {})
                slots = 1 if phase.startswith('features') else profile.get('probe_slots_per_gpu', 1)
                if phase == 'evaluate':
                    # CPU metrics were not benchmarked; cap evaluation concurrency conservatively.
                    slots = min(slots, 2)
                if lane < slots:
                    lanes.append((index, lane))
        self.save(phase)
        try:
            while pending or self.children:
                for slot in lanes:
                    if slot in self.children or not pending:
                        continue
                    gpu = self.gpus[slot[0]]
                    profile = profiles.get(gpu['uuid'], {})
                    job = pending.pop(0)
                    command = actual_command(job['command'], profile.get('extract_batch_size', 16))
                    log = self.output / 'logs' / f'{job["id"]}.log'
                    handle = log.open('ab')
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu['uuid'], OMP_NUM_THREADS='2',
                               MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
                    # Persist intent before spawning: an inherited-lock worker can
                    # finish even if the controller crashes before recording PID.
                    self.matrix['jobs'][job['id']].update(actual_command=command,
                        actual_command_sha256=r.identity(command), performance_profile=profile,
                        gpu_uuid=gpu['uuid'], lane=slot[1], log=str(log))
                    self.save(phase)
                    try:
                        process = subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT,
                            start_new_session=True, pass_fds=self.lock_fds)
                    except BaseException:
                        handle.close()
                        raise
                    self.children[slot] = (process, handle, job)
                    self.matrix['jobs'][job['id']].update(status='running', started_at=r.now(), pid=process.pid,
                        gpu_uuid=gpu['uuid'], lane=slot[1], log=str(log), actual_command=command,
                        actual_command_sha256=r.identity(command), performance_profile=profile)
                    self.save(phase)
                    print(f'[{phase}] GPU{gpu["index"]} lane{slot[1]}: {job["id"]}', flush=True)
                self.save(phase)
                time.sleep(.5)
                for slot, (process, handle, job) in list(self.children.items()):
                    code = process.poll()
                    if code is None:
                        continue
                    handle.close()
                    del self.children[slot]
                    row = self.matrix['jobs'][job['id']]
                    row.update(exit_code=code, finished_at=r.now())
                    if code != 0:
                        row['status'] = 'failed'
                        raise RuntimeError(f'Job failed: {job["id"]}; see {row["log"]}')
                    r.verify_job(job)
                    row.update(status='completed', receipt_sha256=r.digest(job['receipt']))
        finally:
            cleanup(self.children)
            for _, _, job in self.children.values():
                self.matrix['jobs'][job['id']]['status'] = 'interrupted'
            self.children.clear()
            self.save(phase)


def benchmark(queue, mode, suite, data_root, checkpoint, train_cache=None, probe_head='linear'):
    label = mode if mode == 'extract' else f'probe_{probe_head}'
    destination = queue.output / 'performance8' / time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) / label
    children = {}
    try:
        for index, gpu in enumerate(queue.gpus):
            output = destination / f'gpu{index}'
            output.mkdir(parents=True, exist_ok=True)
            script = 'benchmark.py' if mode == 'extract' else 'probe_benchmark.py'
            command = [sys.executable, str(HERE / script), '--source', str(suite / 'source'),
                       '--outdir', str(output), '--lock-fd', str(queue.lock_fd)]
            if mode == 'extract':
                command += ['--mode', 'extract', '--checkpoint', str(checkpoint), '--data-root', str(data_root),
                            '--workers', '4']
            else:
                command += ['--train-cache', str(train_cache), '--sharing-gpus', str(len(queue.gpus)),
                            '--head', probe_head]
            handle = (output / 'benchmark.log').open('ab')
            try:
                process = subprocess.Popen(command, env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu['uuid'],
                    OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2'),
                    stdout=handle, stderr=subprocess.STDOUT, start_new_session=True, pass_fds=queue.lock_fds)
            except BaseException:
                handle.close()
                raise
            children[index] = (process, handle, output)
        profiles = {}
        while children:
            for index, (process, handle, output) in list(children.items()):
                code = process.poll()
                if code is None:
                    continue
                handle.close()
                del children[index]
                if code != 0:
                    raise RuntimeError(f'Performance benchmark failed; see {output / "benchmark.log"}')
                profile = r.read(output / 'profile.json')
                profile.update(profile_path=str(output / 'profile.json'), profile_sha256=r.digest(output / 'profile.json'))
                profiles[queue.gpus[index]['uuid']] = profile
                print(f'[performance] GPU{queue.gpus[index]["index"]}: '
                      f'{mode}={profile.get("extract_batch_size", profile.get("probe_slots_per_gpu"))}', flush=True)
            time.sleep(.5)
        return profiles
    finally:
        cleanup(children)


def verify_terminal(output, contract, phases):
    receipt = r.read(output / 'completion.json')
    if not r.completed(receipt) or receipt.get('contract') != contract:
        raise ValueError('Completed suite configuration differs')
    matrix = r.read(output / 'matrix.json')
    if matrix['contract'] != contract:
        raise ValueError('Completed matrix configuration differs')
    for jobs in phases.values():
        for job in jobs:
            row = matrix['jobs'][job['id']]
            if row['status'] != 'completed':
                raise ValueError('Terminal suite contains an incomplete job')
            if row['command_sha256'] != r.identity(job['command']):
                raise ValueError('Terminal command differs')
            if 'actual_command' in row:
                validate_actual(job['command'], row['actual_command'])
            r.verify_job(job, row['receipt_sha256'])
    for filename, expected in receipt['results_sha256'].items():
        if r.digest(output / filename) != expected:
            raise ValueError(f'Final results changed: {filename}')


def main():
    global r
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite-root', type=Path, default=HERE.parent)
    parser.add_argument('--outdir', type=Path)
    parser.add_argument('--gpus')
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--no-wait', action='store_true')
    args = parser.parse_args()
    suite = args.suite_root.resolve()
    sys.path.insert(0, str(suite / 'source'))
    r = importlib.import_module('runner')
    seal = verify_overlay(suite)
    manifest = r.read(suite / 'suite.json')
    data_root = Path(manifest['data_root']).resolve()
    output = (args.outdir or suite / 'run').resolve()
    canonical_args = argparse.Namespace(extract_batch_size=16, probe_batch_size=1024,
                                        workers=4, epochs=50, patience=10)
    phases = r.task_specs(manifest, suite, data_root, output, canonical_args)
    contract = dict(suite_sha256=r.digest(suite / 'suite.json'), data_root=str(data_root),
                    jobs_sha256=r.identity(phases))
    def stop(signum, frame):
        raise KeyboardInterrupt(f'Controller received signal {signum}')
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    if args.check_only:
        # Do not overwrite the active run's receipts during a read-only preparation check.
        checkdir = HERE / 'checks' / time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
        r.preflight(suite, manifest, data_root, checkdir)
        r.write(checkdir / 'performance_preflight.json', dict(overlay_sha256=seal, completed=True,
            GPU_training_started=False, jobs={key: len(jobs) for key, jobs in phases.items()},
            parent_matrix_contract_matches=(r.read(output / 'matrix.json')['contract'] == contract)
            if (output / 'matrix.json').exists() else None))
        print(f'CPU/source check passed. No GPU job started. Receipt: {checkdir}', flush=True)
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.controller.lock').open('a') as lock:
        acquire_lock(lock, wait=not args.no_wait)
        r.preflight(suite, manifest, data_root, output / 'performance8' / 'preflight')
        if (output / 'completion.json').exists():
            verify_terminal(output, contract, phases)
            print(f'Already completed and verified; no rerun: {output / "results_summary.json"}', flush=True)
            return
        if (output / 'matrix.json').exists() and r.read(output / 'matrix.json')['contract'] != contract:
            raise ValueError('Existing run uses a different command/protocol; use --outdir for a new run')
        gpus = r.select_gpus(args.gpus, expected_count=8)
        subprocess.run([sys.executable, '-c', 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==8'],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(gpu['uuid'] for gpu in gpus)), check=True)
        queue = MeasuredQueue(output, gpus, contract, lock.fileno(), seal)
        checkpoint = suite / manifest['models'][0]['checkpoint']
        # Only inspect/repair pre-test jobs before the selection gate exists.
        need_extract = bool(queue.remaining(phases['features_train_val'])) or any(
            queue.matrix['jobs'].get(job['id'], {}).get('status') != 'completed' for job in phases['features_test'])
        try:
            if need_extract:
                queue.extract_profiles = benchmark(queue, 'extract', suite, data_root, checkpoint)
            queue.run('features_train_val', phases['features_train_val'])
            need_probes = bool(queue.remaining(phases['fit'])) or any(
                queue.matrix['jobs'].get(job['id'], {}).get('status') != 'completed' for job in phases['evaluate'])
            if need_probes:
                cache = output / 'features' / manifest['models'][0]['id'] / 'train_clean'
                queue.probe_profiles = benchmark(queue, 'probe', suite, data_root, checkpoint, cache)
            r.write(output / 'performance8' / 'launch_verification.json', dict(verified_at=r.now(), gpus=gpus,
                target_gpu_capacity_verified=True, extract_profiles=queue.extract_profiles,
                probe_profiles=queue.probe_profiles, overlay_sha256=seal,
                training_protocol='original fixed batch1024, lr.001, max50 epochs, patience10',
                scheduling='one extraction per GPU; measured 1/2/4 fit lanes; evaluate capped at 2 lanes'))
            queue.run('fit', phases['fit'])
            selected = {job['id']: r.verify_job(job)['best_checkpoint_sha256'] for job in phases['fit']}
            gate = output / 'validation_selection_complete.json'
            if gate.exists():
                if r.read(gate)['selected_heads'] != selected:
                    raise ValueError('Selected heads changed after test gate was opened')
            else:
                r.write(gate, dict(completed=True, selected_at=r.now(), selected_heads=selected,
                    selection='clean official validation only', test_used_for_selection=False))
            queue.run('features_test', phases['features_test'])
            queue.run('evaluate', phases['evaluate'])
            r.summarize(manifest, output, phases['evaluate'])
            r.write(output / 'completion.json', dict(status='completed', completed=True, finished_at=r.now(),
                contract=contract, trained_heads=len(phases['fit']), evaluations=len(phases['evaluate']),
                results=str(output / 'results_summary.json'), test_used_for_selection=False,
                performance_overlay_sha256=seal,
                results_sha256={name: r.digest(output / name) for name in ('results_summary.json', 'results_per_seed.csv')}))
            print(f'Completed: {output / "results_summary.json"}', flush=True)
        except BaseException as exc:
            r.write(output / 'performance8' / 'failure.json', dict(failed_at=r.now(), error=repr(exc)))
            raise


if __name__ == '__main__':
    main()
