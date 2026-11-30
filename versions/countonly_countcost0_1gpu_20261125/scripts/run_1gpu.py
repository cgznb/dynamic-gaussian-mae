#!/usr/bin/env python3
"""Two independent count-cost-zero runs sharing one GPU: query capacities 1024 and 512.

Foreground execution; both arms must pass concurrent CUDA and real-data probes before
formal training. --check-only never creates a CUDA context or a run directory.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STORE = Path('/projects/xts0030/public/cxx/gaussian_mae/experiments')
DEFAULT_OUTDIR = Path('/projects/xts0030/public/cxx/gaussian_mae/experiments/countonly_countcost0_1gpu_zenith_20261125')
DATA = STORE.parent / 'celeba'
EXPERIMENTS = (('count_only_max1024', 1024), ('count_only_max512', 512))
VARIANT = 's1_count_only_learned_prefix_original_centers_v1'


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temporary.open('w') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def inventory():
    output = subprocess.check_output(['nvidia-smi',
        '--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True)
    rows = []
    for line in output.splitlines():
        index, uuid, name, total, free, utilization = [part.strip() for part in line.split(',')]
        rows.append(dict(index=int(index), uuid=uuid, name=name, total_mib=float(total),
                         free_mib=float(free), utilization=float(utilization)))
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                         '--format=csv,noheader,nounits'], text=True)
    busy = {line.split(',')[0].strip() for line in processes.splitlines() if line.strip()}
    for row in rows:
        row['has_compute_process'] = row['uuid'] in busy
        row['idle'] = (not row['has_compute_process'] and row['utilization'] <= 5
                       and row['free_mib'] >= .90 * row['total_mib'])
    return rows


def training_command(args, name, maximum, phase):
    run_dir = args.outdir / name / ('probe' if phase == 'probe' else 'training')
    command = [sys.executable, '-u', str(ROOT / 'training/train_dynamic.py'),
        '--image-dir', str(args.image_dir), '--partition-file', str(args.partition_file),
        '--outdir', str(run_dir), '--model-stage', 'count_only', '--device', 'cuda:0',
        '--epochs', '200', '--batch-size', '32', '--gradient-accumulation', '1',
        '--precision', 'bf16', '--memory-fraction', '0.40', '--workers', '4', '--threads', '4',
        '--warmup-epochs', '0', '--lr', '1e-4', '--min-lr', '1e-4',
        '--optimizer-betas', '0.9', '0.95', '--weight-decay', '0.05',
        '--early-stop-patience', '0', '--early-stop-min-delta', '0',
        '--intensity-grid', '8', '8', '--initial-expected-count', '512',
        '--max-gaussians', str(maximum), '--count-cost', '0', '--reference-budget', '512',
        '--baseline-decay', '0.95', '--seed', '44', '--val-seed', '1044',
        '--val-samples', '8' if phase == 'probe' else '256', '--vis-samples', '4',
        '--val-every', '0', '--save-every', '500', '--log-every', '20']
    if phase == 'probe':
        command += ['--train-limit', '64', '--max-steps', '2']
    return command


def import_receipt(commands):
    code = '''import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import src.count_only_gmae as model
import training.train_dynamic as trainer
root = Path(sys.argv[1]).resolve()
assert Path(model.__file__).resolve() == root / "src/count_only_gmae.py"
assert Path(trainer.__file__).resolve() == root / "training/train_dynamic.py"
for command in json.load(sys.stdin):
    settings = trainer.arguments(command[3:])
partitions = trainer.parse_partitions(settings.partition_file)
selected = partitions[0][:64] + partitions[0][-1:] + partitions[1][:256]
for name in selected:
    if not (settings.image_dir / name).is_file():
        raise FileNotFoundError(f"Missing selected CelebA image: {name}")
print(json.dumps(dict(model_file=model.__file__, trainer_file=trainer.__file__,
                     source_files=trainer.SOURCE_FILES, model_format_version=trainer.MODEL_FORMAT_VERSION,
                     official_counts={str(k):len(v) for k,v in partitions.items()},
                     validation_names_sha256=trainer.names_hash(partitions[1][:256]))))
'''
    return json.loads(subprocess.check_output([sys.executable, '-c', code, str(ROOT)],
        input=json.dumps(commands), text=True, cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')))


def verify_source_seal():
    seal = json.loads((ROOT / 'source_seal.json').read_text())
    for name, expected in seal['sha256'].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'Sealed source changed: {name}')
    return seal['sha256']


def build_plan(args):
    sealed_hashes = verify_source_seal()
    if not args.image_dir.is_dir() or not args.partition_file.is_file():
        raise ValueError('CelebA image directory or official partition file is missing')
    commands = [training_command(args, name, maximum, phase)
                for name, maximum in EXPERIMENTS for phase in ('probe', 'training')]
    imports = import_receipt(commands)
    training_hashes = {name: digest(ROOT / name) for name in imports.pop('source_files')}
    if args.check_only:
        # CPU preparation is independent of whichever GPU Zenith later assigns.
        devices = []
        selected = [dict(index=0, uuid='BIND_AT_JOB_START', idle=False)]
    else:
        devices = inventory()
        if len(devices) != 1:
            raise ValueError('This task requires exactly one GPU exposed by the job allocation')
        selected = devices
    runs = []
    for name, maximum in EXPERIMENTS:
        gpu = selected[0]
        runs.append(dict(name=name, maximum=maximum, count_cost=0.,
            gpu=dict(index=gpu['index'], uuid=gpu['uuid']), training_source_sha256=training_hashes,
            cuda_command=[sys.executable, '-u', str(ROOT / 'scripts/check_cuda.py'),
                '--output', str(args.outdir / name / 'cuda_checks.json'),
                '--max-gaussians', str(maximum), '--capacity-batch-size', '32', '--gradient-accumulation', '1'],
            probe_command=training_command(args, name, maximum, 'probe'),
            training_command=training_command(args, name, maximum, 'training')))
    plan = dict(format_version=1, source_root=str(ROOT), python=sys.executable,
        imports=imports, source_sha256=sealed_hashes, output_root=str(args.outdir),
        image_dir=str(args.image_dir), partition_file=str(args.partition_file),
        partition_sha256=digest(args.partition_file), runs=runs,
        protocol=dict(independent_runs=True, ddp=False, gpu_count=1, parallel_on_one_gpu=True, epochs=200, early_stop_patience=0,
            physical_batch_per_gpu=32, gradient_accumulation=1, effective_batch_per_run=32,
            val_every=0, validation_cadence='epoch_end_only', validation_at_start=False,
            precision='bf16', lr=1e-4, seed=44, initialization='random_shared_weights_and_query_prefix',
            raw_initial_poisson_rate=512, count_cost=0., policy_loss_enabled=True, query_selection='learned_bank_prefix',
            center_prediction='original_gmae_direct_tanh_means_no_anchors', spatial_allocation=False,
            required_phases=['cuda', 'probe', 'training']))
    return plan, selected


def phase_verified(outdir, row, phase):
    base = outdir / row['name']
    path = base / 'cuda_checks.json' if phase == 'cuda' else base / phase / 'completion.json'
    if not path.exists():
        return False
    receipt = json.loads(path.read_text())
    if phase == 'cuda':
        checks = receipt.get('checks', [])
        expected = {('fp32', 'three_update_smoke'), ('bf16', 'three_update_smoke'),
                    ('bf16', 'forced_maximum_K_capacity')}
        return (receipt.get('status') == 'passed_real_cuda_checks'
            and receipt.get('count_cost') == 0.
            and receipt.get('policy_loss_enabled') is True
            and receipt.get('memory_fraction') == .40
            and receipt.get('gpu_uuid') == row['gpu']['uuid']
            and receipt.get('source_root') == str(ROOT)
            and receipt.get('source_sha256') == row['training_source_sha256']
            and receipt.get('query_bank_capacity') == row['maximum']
            and len(checks) == 3 and {(x['precision'], x['kind']) for x in checks} == expected
            and all(x['batch'] == 32 and x['maximum'] == row['maximum'] and x['gradient_accumulation'] == 1
                    and len(x['gradients']) == 2
                    for x in checks if x['kind'] == 'forced_maximum_K_capacity'))
    kind = 'bounded_training_probe' if phase == 'probe' else 'full_selected_training'
    if (receipt.get('status') != 'completed' or receipt.get('execution_kind') != kind or
            receipt.get('variant') != VARIANT or receipt.get('query_bank_capacity') != row['maximum'] or
            receipt.get('spatial_allocation') is not False):
        return False
    if phase == 'probe' and receipt.get('step') != 2:
        return False
    if phase == 'training' and (receipt.get('termination_reason') != 'max_epochs'
            or receipt.get('full_epochs_completed') != 200 or receipt.get('early_stopped') is not False):
        return False
    config = json.loads((path.parent / 'config.json').read_text())
    expected = dict(model_stage='count_only', fixed_gaussians=None, seed=44, count_cost=0.,
        batch_size=32, gradient_accumulation=1, precision='bf16', epochs=200, early_stop_patience=0,
        val_every=0, validation_cadence='epoch_end_only', validation_at_start=False,
        lr=1e-4, min_lr=1e-4, warmup_epochs=0, max_gaussians=row['maximum'],
        initial_expected_count=512, query_bank_capacity=row['maximum'], spatial_allocation=False,
        query_selection='learned_bank_prefix', center_prediction='original_gmae_direct_tanh_means_no_anchors',
        val_samples=8 if phase == 'probe' else 256,
        train_limit=64 if phase == 'probe' else None, max_steps=2 if phase == 'probe' else None)
    if any(config.get(key) != value for key, value in expected.items()):
        return False
    if (config.get('source_sha256') != row['training_source_sha256'] or
            receipt.get('source_sha256') != row['training_source_sha256']):
        return False
    checkpoint = path.parent / 'last.pt'
    return checkpoint.is_file() and digest(checkpoint) == receipt.get('checkpoint_sha256')


def stop_children(children):
    for child in children:
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for child in children:
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()


def execute(args, plan, suite_lock_fd):
    locks, children = [], []
    state = dict(status='running', started_at=now(), controller_pid=os.getpid(),
                 phase='admission', runs={}, formal_training_started=False)
    interrupted = [False]
    def on_signal(signum, frame):
        interrupted[0] = True
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    try:
        STORE.mkdir(parents=True, exist_ok=True)
        for row in {item['gpu']['uuid']: item for item in plan['runs']}.values():
            for prefix in ('.spatial_fixed_lr_', '.spatial_two_gpu_', '.s12_reparam_', '.count_only_prefix_'):
                lock = (STORE / f"{prefix}{row['gpu']['uuid']}.lock").open('a+')
                locks.append(lock)
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        available = {row['uuid']: row for row in inventory()}
        if any(not available[row['gpu']['uuid']]['idle'] for row in plan['runs']):
            raise RuntimeError('Selected GPUs became busy; no CUDA process was launched')
        for phase in ('cuda', 'probe', 'training'):
            if interrupted[0]:
                raise InterruptedError('controller interrupted')
            if verify_source_seal() != plan['source_sha256']:
                raise RuntimeError('Source seal differs from the plan')
            print(json.dumps(dict(phase=phase, status='starting', time=now())), flush=True)
            state.update(phase=phase, updated_at=now(), runs={})
            children.clear()
            logs = []
            try:
                for row in plan['runs']:
                    name, base = row['name'], args.outdir / row['name']
                    if phase_verified(args.outdir, row, phase):
                        state['runs'][name] = dict(status='verified_complete')
                        continue
                    base.mkdir(exist_ok=True)
                    command = list(row[phase + '_command'])
                    if phase in ('probe', 'training'):
                        run_dir = base / phase
                        if (run_dir / 'last.pt').exists():
                            command += ['--resume', str(run_dir / 'last.pt')]
                        elif (run_dir / 'config.json').exists():
                            raise RuntimeError(f'Existing run has no resumable checkpoint: {run_dir}')
                    elif (base / 'cuda_checks.json').exists():
                        raise RuntimeError(f'CUDA receipt failed verification: {base}')
                    log = (base / f'{phase}.log').open('a', buffering=1)
                    logs.append(log)
                    cache = base / 'cache'
                    for directory in ('torch_extensions', 'matplotlib', 'tmp'):
                        (cache / directory).mkdir(parents=True, exist_ok=True)
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=row['gpu']['uuid'],
                               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
                               PYTHONDONTWRITEBYTECODE='1', MAX_JOBS='2', TORCH_CUDA_ARCH_LIST='8.0',
                               TORCH_EXTENSIONS_DIR=str(cache / 'torch_extensions'),
                               MPLCONFIGDIR=str(cache / 'matplotlib'), TMPDIR=str(cache / 'tmp'))
                    child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                             stderr=subprocess.STDOUT, start_new_session=True,
                                             pass_fds=(suite_lock_fd, *(handle.fileno() for handle in locks)))
                    children.append(child)
                    state['formal_training_started'] |= phase == 'training'
                    state['runs'][name] = dict(status='running', pid=child.pid, gpu=row['gpu'],
                        query_bank_capacity=row['maximum'], command=command, log=str(base / f'{phase}.log'))
                atomic_json(args.outdir / 'suite_status.json', state)
                heartbeat = time.monotonic()
                while any(child.poll() is None for child in children):
                    if interrupted[0]:
                        raise InterruptedError('controller interrupted; resume uses each last.pt')
                    if any(child.poll() not in (None, 0) for child in children):
                        raise RuntimeError(f'{phase} child failed; inspect per-run logs')
                    if time.monotonic() - heartbeat >= 10:
                        state['updated_at'] = now()
                        atomic_json(args.outdir / 'suite_status.json', state)
                        heartbeat = time.monotonic()
                    time.sleep(1)
                if interrupted[0] or any(child.returncode != 0 for child in children):
                    raise RuntimeError(f'{phase} interrupted or failed; inspect per-run logs')
                if not all(phase_verified(args.outdir, row, phase) for row in plan['runs']):
                    raise RuntimeError(f'{phase} lacks verified completion receipts')
                state.update(updated_at=now(), runs={row['name']: dict(status='verified_complete') for row in plan['runs']})
                atomic_json(args.outdir / 'suite_status.json', state)
                print(json.dumps(dict(phase=phase, status='verified_complete', time=now())), flush=True)
            finally:
                stop_children(children)
                for log in logs:
                    log.close()
        state.update(status='completed', finished_at=now(), phase='training', formal_training_started=True)
        atomic_json(args.outdir / 'completion.json', state)
        atomic_json(args.outdir / 'suite_status.json', state)
    except BaseException as error:
        state.update(status='failed', error=str(error), updated_at=now())
        atomic_json(args.outdir / 'suite_status.json', state)
        raise
    finally:
        for lock in locks:
            lock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--check-only', action='store_true')
    modes.add_argument('--status', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--outdir', type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument('--image-dir', type=Path, default=DATA / 'img_align_celeba')
    parser.add_argument('--partition-file', type=Path, default=DATA / 'list_eval_partition.txt')
    args = parser.parse_args()
    for key in ('outdir', 'image_dir', 'partition_file'):
        setattr(args, key, getattr(args, key).resolve())
    if args.status:
        path = args.outdir / 'suite_status.json'
        state = json.loads(path.read_text()) if path.exists() else dict(status='not_started', outdir=str(args.outdir))
        state['training_progress'] = {}
        for name, _ in EXPERIMENTS:
            progress = args.outdir / name / 'training/progress.json'
            if progress.exists():
                state['training_progress'][name] = json.loads(progress.read_text())
        print(json.dumps(state, indent=2))
        return
    plan, devices = build_plan(args)
    if args.check_only:
        print(json.dumps(dict(status='preflight_passed_no_training_started', plan=plan,
            gpu_inventory=devices, gpu_allocation_deferred=True,
            formal_training_started=False, cuda_check_started=False), indent=2))
        return
    if not all(row['idle'] for row in devices):
        raise SystemExit('The allocated training GPU must be idle before starting the two new arms.')
    if args.resume:
        if json.loads((args.outdir / 'plan.json').read_text()) != plan:
            raise SystemExit('Resume requires unchanged source, recipe, data and GPU UUID bindings.')
    else:
        args.outdir.mkdir(parents=True, exist_ok=False)
    with (args.outdir / '.suite.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            atomic_json(args.outdir / 'plan.json', plan)
        print(json.dumps(dict(status='admitted', outdir=str(args.outdir), runs=[row['name'] for row in plan['runs']])), flush=True)
        execute(args, plan, lock.fileno())


if __name__ == '__main__':
    main()
