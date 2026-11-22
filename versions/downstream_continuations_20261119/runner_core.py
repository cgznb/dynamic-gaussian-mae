#!/usr/bin/env python3
"""Multi-GPU queue for frozen GMAE probes, with validation-before-test gating."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    value = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def completed(receipt):
    return receipt.get('completed') is True and receipt.get('status', 'completed') in ('complete', 'completed')


def verify_job(job, expected_receipt_hash=None):
    path = Path(job['receipt'])
    receipt = read(path)
    if not completed(receipt):
        raise ValueError(f'Job has no consistent completion receipt: {job["id"]}')
    if expected_receipt_hash is not None and digest(path) != expected_receipt_hash:
        raise ValueError(f'Completed job receipt changed: {job["id"]}')
    for name, info in receipt.get('files', {}).items():
        if digest(path.parent / name) != info['sha256']:
            raise ValueError(f'Completed artifact changed: {path.parent / name}')
    for name, expected in receipt.get('artifacts_sha256', {}).items():
        if digest(path.parent / name) != expected:
            raise ValueError(f'Completed artifact changed: {path.parent / name}')
    if 'metadata_sha256' in receipt and digest(path.parent / 'metadata.json') != receipt['metadata_sha256']:
        raise ValueError(f'Cache metadata changed: {job["id"]}')
    for key in ('best_checkpoint', 'last_checkpoint'):
        if key in receipt and digest(Path(receipt[key])) != receipt[key + '_sha256']:
            raise ValueError(f'Completed checkpoint changed: {job["id"]}/{key}')
    for key in ('metrics_sha256', 'predictions_sha256'):
        if key in receipt:
            filename = 'metrics.json' if key.startswith('metrics') else 'predictions.npz'
            if digest(path.parent / filename) != receipt[key]:
                raise ValueError(f'Completed evaluation changed: {job["id"]}/{filename}')
    return receipt


def task_specs(manifest, suite, data_root, output, args):
    """Describe deterministic jobs; every test job belongs to a post-fit phase."""
    phases = {key: [] for key in ('features_train_val', 'fit', 'features_test', 'evaluate')}
    py = sys.executable
    source = suite / 'source'
    for model in manifest['models']:
        key = model['id']
        cache = output / 'features' / key
        checkpoint = suite / model['checkpoint']
        for split, conditions in [('train', ['clean']), ('val', ['clean']), ('test', manifest['conditions'])]:
            for condition in conditions:
                destination = cache / f'{split}_{condition}'
                command = [py, str(source / 'extract.py'), '--checkpoint', str(checkpoint),
                    '--data-root', str(data_root), '--split', split, '--condition', condition,
                    '--outdir', str(destination), '--model-id', key, '--batch-size', str(args.extract_batch_size),
                    '--workers', str(args.workers), '--device', 'cuda:0']
                phase = 'features_test' if split == 'test' else 'features_train_val'
                phases[phase].append(dict(id=f'extract_{key}_{split}_{condition}', command=command,
                    receipt=str(destination / 'completion.json')))
        for task in manifest['tasks']:
            for fraction in manifest['fractions']:
                for seed in manifest['seeds']:
                    probe_id = f'{key}_{task}_labels{int(fraction * 100)}_seed{seed}'
                    destination = output / 'probes' / probe_id
                    command = [py, str(source / 'train_probe.py'), 'train', '--task', task,
                        '--train-cache', str(cache / 'train_clean'), '--val-cache', str(cache / 'val_clean'),
                        '--data-root', str(data_root), '--outdir', str(destination), '--fraction', str(fraction),
                        '--seed', str(seed), '--device', 'cuda:0', '--epochs', str(args.epochs),
                        '--patience', str(args.patience), '--batch-size', str(args.probe_batch_size)]
                    phases['fit'].append(dict(id=probe_id, command=command,
                        receipt=str(destination / 'completion.json')))
                    for condition in manifest['conditions']:
                        evaluation = output / 'evaluations' / probe_id / condition
                        command = [py, str(source / 'train_probe.py'), 'evaluate', '--checkpoint',
                            str(destination / 'best.pt'), '--cache', str(cache / f'test_{condition}'),
                            '--data-root', str(data_root), '--outdir', str(evaluation), '--device', 'cuda:0',
                            '--batch-size', str(args.probe_batch_size)]
                        phases['evaluate'].append(dict(id=f'eval_{probe_id}_{condition}', command=command,
                            receipt=str(evaluation / 'completion.json'), model=key, task=task,
                            fraction=fraction, seed=seed, condition=condition, metrics=str(evaluation / 'metrics.json')))
    return phases


def preflight(suite, manifest, data_root, output):
    from data import load_metadata, CelebADataset
    from encoder import FrozenEncoder
    import torch
    torch.set_num_threads(2)
    for relative, expected in manifest['source_sha256'].items():
        if digest(suite / 'source' / relative) != expected:
            raise ValueError(f'Prepared source differs from seal: {relative}')
    for relative, expected in manifest['entrypoint_sha256'].items():
        if digest(suite / relative) != expected:
            raise ValueError(f'Prepared entrypoint differs from seal: {relative}')
    labels = load_metadata(data_root)
    if labels['hashes'] != manifest['data_hashes']:
        raise ValueError('Annotation/partition hashes differ from prepared suite')
    image_root = data_root / 'img_align_celeba'
    actual = {entry.name for entry in os.scandir(image_root) if entry.is_file()}
    if actual != set(labels['names']):
        raise ValueError('Image filename set differs from official CelebA manifest')
    image, _ = CelebADataset(data_root, labels['names'][:1])[0]
    checks = []
    for entry in manifest['models']:
        path = suite / entry['checkpoint']
        if digest(path) != entry['checkpoint_sha256']:
            raise ValueError(f'Exported checkpoint hash differs: {entry["id"]}')
        encoder = FrozenEncoder.load(path)
        with torch.inference_mode():
            result = encoder(image.unsqueeze(0))
        expected = {'global': 384, 'cls': 384, 'mean_cls': 768, 'spatial': 6144}
        if any(result[key].shape != (1, width) for key, width in expected.items()):
            raise ValueError('Unexpected encoder readout shape')
        if not all(torch.isfinite(result[key]).all() for key in expected):
            raise ValueError('Nonfinite CPU preflight features')
        if not torch.equal(result['mean_cls'], torch.cat((result['global'], result['cls']), dim=1)):
            raise ValueError('Concatenated readout order must be patch mean followed by CLS')
        checks.append(dict(model=entry['id'], strict_encoder_load=True, finite_forward=True,
                           readout_widths=expected, exact_mean_cls_order=True))
        del encoder, result
    output.mkdir(parents=True, exist_ok=True)
    probe = output / f'.write_probe_{os.getpid()}'
    with probe.open('xb') as stream:
        stream.write(b'GMAE downstream preflight\n'); stream.flush(); os.fsync(stream.fileno())
    probe.unlink()
    receipt = dict(status='completed', completed=True, execution_kind='cpu_preflight', checked_at=now(), data_root=str(data_root),
        image_count=len(actual), models=checks, write_fsync_passed=True,
        filesystem_free_bytes=shutil.disk_usage(output).free,
        gpu_training_started=False, target_gpu_capacity_verified=False)
    write(output / 'cpu_preflight.json', receipt)
    return receipt


def select_gpus(argument, expected_count=4):
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.total,memory.free',
                                   '--format=csv,noheader,nounits'], text=True)
    inventory = []
    for line in raw.strip().splitlines():
        index, uuid, total, free = [v.strip() for v in line.split(',')]
        inventory.append(dict(index=index, uuid=uuid, total_mib=float(total), free_mib=float(free)))
    selected = argument or os.environ.get('CUDA_VISIBLE_DEVICES')
    tokens = selected.split(',') if selected else [row['index'] for row in inventory]
    if len(tokens) != expected_count or len(set(tokens)) != expected_count:
        example = ','.join(str(index) for index in range(expected_count))
        raise ValueError(f'Exactly {expected_count} selected GPUs are required; found {tokens}. Use --gpus {example}.')
    rows = []
    for token in tokens:
        matches = [row for row in inventory if token.strip() in (row['index'], row['uuid'])]
        if len(matches) != 1:
            raise ValueError(f'GPU selector is not an unambiguous physical index or UUID: {token}')
        rows.append(matches[0])
    if len({row['uuid'] for row in rows}) != expected_count:
        raise ValueError('GPU selectors refer to duplicate physical devices')
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                         '--format=csv,noheader,nounits'], text=True)
    for line in processes.strip().splitlines():
        parts = [v.strip() for v in line.split(',')]
        if len(parts) == 2 and parts[0] in {row['uuid'] for row in rows}:
            raise RuntimeError(f'Selected GPU already hosts a compute process; preserve it: {line}')
    for row in rows:
        if row['free_mib'] < 4096:
            raise RuntimeError(f'Insufficient free memory before real capacity probe: {row}')
    return rows


class Queue:
    def __init__(self, output, gpus, contract, lock_fd=None):
        self.output, self.gpus, self.contract = output, gpus, contract
        self.lock_fd = lock_fd
        self.path = output / 'matrix.json'
        self.matrix = read(self.path) if self.path.exists() else dict(contract=contract, jobs={})
        if self.matrix['contract'] != contract:
            raise ValueError('Existing output belongs to another protocol; choose --outdir for a new run')
        (output / 'logs').mkdir(exist_ok=True)
        self.children = {}

    def save(self, phase):
        self.matrix.update(phase=phase, heartbeat_at=now(), controller_pid=os.getpid())
        write(self.path, self.matrix)

    def run(self, phase, jobs):
        pending = []
        for job in jobs:
            fingerprint = identity(job['command'])
            prior = self.matrix['jobs'].get(job['id'])
            if prior and prior['command_sha256'] != fingerprint:
                raise ValueError(f'Job configuration changed: {job["id"]}')
            if prior and prior['status'] == 'completed':
                verify_job(job, prior.get('receipt_sha256'))
                continue
            self.matrix['jobs'][job['id']] = dict(status='pending', phase=phase, command=job['command'],
                command_sha256=fingerprint, receipt=job['receipt'])
            pending.append(job)
        self.save(phase)
        try:
            while pending or self.children:
                used = set(self.children)
                for slot in range(len(self.gpus)):
                    if slot in used or not pending:
                        continue
                    job = pending.pop(0)
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=self.gpus[slot]['uuid'],
                               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
                    log_path = self.output / 'logs' / f'{job["id"]}.log'
                    handle = log_path.open('ab')
                    try:
                        process = subprocess.Popen(job['command'], env=env, stdout=handle, stderr=subprocess.STDOUT,
                                                   start_new_session=True,
                                                   pass_fds=(() if self.lock_fd is None else (self.lock_fd,)))
                    except BaseException:
                        handle.close()
                        raise
                    self.children[slot] = (process, handle, job)
                    self.matrix['jobs'][job['id']].update(status='running', started_at=now(), pid=process.pid,
                        gpu_uuid=self.gpus[slot]['uuid'], log=str(log_path))
                    print(f'[{phase}] GPU{self.gpus[slot]["index"]}: {job["id"]}', flush=True)
                self.save(phase)
                time.sleep(2)
                for slot, (process, handle, job) in list(self.children.items()):
                    code = process.poll()
                    if code is None:
                        continue
                    handle.close(); del self.children[slot]
                    record = self.matrix['jobs'][job['id']]
                    record.update(exit_code=code, finished_at=now())
                    if code != 0 or not Path(job['receipt']).exists() or not completed(read(job['receipt'])):
                        record['status'] = 'failed'; self.save(phase)
                        raise RuntimeError(f'Job failed: {job["id"]}; see {record["log"]}')
                    verify_job(job)
                    record.update(status='completed', receipt_sha256=digest(job['receipt']))
            self.save(phase)
        finally:
            # Only processes created by this controller are signalled.
            for process, handle, job in self.children.values():
                try:
                    if process.poll() is None:
                        try:
                            os.killpg(process.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        try:
                            process.wait(timeout=10)
                        except subprocess.TimeoutExpired:
                            try:
                                os.killpg(process.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            process.wait(timeout=5)
                except Exception as exc:
                    self.matrix['jobs'][job['id']]['cleanup_error'] = repr(exc)
                finally:
                    handle.close()
                    self.matrix['jobs'][job['id']]['status'] = 'interrupted'
            self.children.clear()
            self.save(phase)


def summarize(manifest, output, jobs):
    import numpy as np
    rows = []
    for job in jobs:
        metrics = read(job['metrics'])
        row = {key: job[key] for key in ('model', 'task', 'fraction', 'seed', 'condition')}
        for key, value in metrics.items():
            if isinstance(value, (float, int)) or value is None:
                row[key] = value
        row['metrics_file'] = job['metrics']
        rows.append(row)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / 'results_per_seed.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader(); writer.writerows(rows)
    group_columns = ('model', 'task', 'fraction', 'condition')
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in group_columns), []).append(row)
    summaries = []
    for group, records in groups.items():
        entry = dict(zip(group_columns, group)); entry['seeds'] = [row['seed'] for row in records]
        entry['metrics'] = {}
        for key in columns:
            if key in group_columns or key in ('seed', 'metrics_file'):
                continue
            values = [row.get(key) for row in records]
            if all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in values):
                entry['metrics'][key] = dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)))
        summaries.append(entry)
    write(output / 'results_summary.json', dict(groups=summaries,
        sd_interpretation='Variation across downstream head seeds/subsamples; pretraining seed is fixed at 44',
        comparison_groups={m['id']: m['comparison_group'] for m in manifest['models']},
        scope=manifest['scope'], test_checkpoint_selection=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite-root', type=Path, required=True)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--outdir', type=Path)
    parser.add_argument('--num-gpus', type=int, choices=(4, 8), default=4)
    parser.add_argument('--gpus', help='Physical GPU indices or UUIDs; count must match --num-gpus')
    parser.add_argument('--check-only', action='store_true', help='CPU/data/source checks only; no CUDA launch')
    parser.add_argument('--extract-batch-size', type=int, default=16)
    parser.add_argument('--probe-batch-size', type=int, default=1024)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=10)
    args = parser.parse_args()
    if min(args.extract_batch_size, args.probe_batch_size, args.epochs, args.patience) <= 0 or args.workers < 0:
        parser.error('Batch sizes, epochs and patience must be positive; workers must be nonnegative')
    def stop_handler(signum, _frame):
        raise KeyboardInterrupt(f'Controller received signal {signum}')
    signal.signal(signal.SIGTERM, stop_handler)
    signal.signal(signal.SIGINT, stop_handler)
    suite = args.suite_root.resolve(); manifest = read(suite / 'suite.json')
    data_root = (args.data_root or Path(manifest['data_root'])).resolve()
    output = (args.outdir or suite / 'run').resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.controller.lock').open('a') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'A controller already owns {output}') from exc
        preflight(suite, manifest, data_root, output)
        phases = task_specs(manifest, suite, data_root, output, args)
        print(json.dumps(dict(cpu_preflight='passed', requested_gpus=args.num_gpus, jobs={k: len(v) for k, v in phases.items()},
                              GPU_training_started=False), ensure_ascii=False), flush=True)
        if args.check_only:
            return
        contract = dict(suite_sha256=digest(suite / 'suite.json'), data_root=str(data_root),
                        jobs_sha256=identity(phases))
        if (output / 'completion.json').exists():
            receipt = read(output / 'completion.json')
            if not completed(receipt) or receipt.get('contract') != contract:
                raise ValueError('Completed suite configuration differs')
            matrix = read(output / 'matrix.json')
            for jobs in phases.values():
                for job in jobs:
                    row = matrix['jobs'][job['id']]
                    if row['status'] != 'completed':
                        raise ValueError('Terminal suite contains an incomplete job')
                    verify_job(job, row['receipt_sha256'])
            for filename, expected in receipt['results_sha256'].items():
                if digest(output / filename) != expected:
                    raise ValueError(f'Final results changed: {filename}')
            print(f'Already completed: {output / "results_summary.json"}', flush=True)
            return
        gpus = select_gpus(args.gpus, expected_count=args.num_gpus)
        cuda_env = dict(os.environ, CUDA_VISIBLE_DEVICES=','.join(row['uuid'] for row in gpus))
        subprocess.run([sys.executable, '-c', f'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()=={args.num_gpus}, "{args.num_gpus} CUDA devices are not accessible in this Python environment"'],
                       env=cuda_env, check=True)
        queue = Queue(output, gpus, contract, lock.fileno())
        # Each selected GPU is probed with the actual encoder/image shape.
        model = manifest['models'][0]
        capacity = []
        run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        for slot in range(len(gpus)):
            destination = output / 'capacity' / run_id / f'gpu{slot}'
            capacity.append(dict(id=f'capacity_{run_id}_{slot}', receipt=str(destination / 'completion.json'),
                command=[sys.executable, str(suite / 'source' / 'extract.py'), '--checkpoint',
                    str(suite / model['checkpoint']), '--data-root', str(data_root), '--split', 'val',
                    '--condition', 'clean', '--outdir', str(destination), '--batch-size',
                    str(args.extract_batch_size), '--workers', str(args.workers), '--device', 'cuda:0',
                    '--limit', str(max(32, args.extract_batch_size * 2)), '--model-id', model['id']]))
        try:
            queue.run('capacity', capacity)
            profiles = [read(job['receipt']) for job in capacity]
            for profile, gpu in zip(profiles, gpus):
                if profile['peak_cuda_reserved_bytes'] > gpu['free_mib'] * 1024**2 * .8:
                    raise RuntimeError('Capacity probe leaves less than 20% of initial free memory')
            write(output / 'launch_verification.json', dict(gpus=gpus, capacity=profiles, verified_at=now(),
                target_gpu_capacity_verified=True, requested_gpus=args.num_gpus,
                execution=f'{len(gpus)} independent GPU workers; encoder remains frozen'))
            for phase in ('features_train_val', 'fit'):
                queue.run(phase, phases[phase])
            # This gate must precede every test image read and all test label metrics.
            selected_heads = {job['id']: verify_job(job)['best_checkpoint_sha256'] for job in phases['fit']}
            gate = output / 'validation_selection_complete.json'
            if gate.exists():
                if read(gate)['selected_heads'] != selected_heads:
                    raise ValueError('Selected heads changed after test gate was opened')
            else:
                write(gate, dict(completed=True, selected_at=now(), selected_heads=selected_heads,
                    selection='clean official validation only', test_used_for_selection=False))
            queue.run('features_test', phases['features_test'])
            queue.run('evaluate', phases['evaluate'])
            summarize(manifest, output, phases['evaluate'])
            write(output / 'completion.json', dict(status='completed', completed=True, finished_at=now(),
                contract=contract, trained_heads=len(phases['fit']), evaluations=len(phases['evaluate']),
                results=str(output / 'results_summary.json'), test_used_for_selection=False,
                results_sha256={name: digest(output / name) for name in ('results_summary.json', 'results_per_seed.csv')}))
            print(f'Completed: {output / "results_summary.json"}', flush=True)
        except BaseException as exc:
            write(output / 'failure.json', dict(failed_at=now(), error=repr(exc), controller_pid=os.getpid()))
            raise


if __name__ == '__main__':
    main()
