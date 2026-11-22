#!/usr/bin/env python3
"""Resume the two unfinished continuous-density arms on two independently bound GPUs.

Stop the previous four-GPU platform task yourself before executing with
--previous-task-stopped. Shared-filesystem locks and absent local PIDs do not
prove that remote workers stopped. Admission additionally requires 120 seconds
without original training-artifact writes and a 10-second stable observation.
--check-only and --status are CPU/read-only and never launch or stop workers.
Original scientific sources, plan, receipts, and completed arms are preserved.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_4gpu import (DEFAULT_OUTDIR, SETTINGS, atomic_json, digest,
                      training_command, variant)
from launch_s12_reparam import STORE, inventory

SELECTED_NAMES = ('transport_cost001', 'transport_fixed512')
COMPLETED_NAMES = ('transport_cost0', 'density_score_fixed512')
LOCK_PREFIXES = ('.spatial_fixed_lr_', '.spatial_two_gpu_', '.s12_reparam_')
QUIET_SECONDS = 120
STABILITY_SECONDS = 10


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(Path(path).read_text())


def trainer():
    from training import train_dynamic
    return train_dynamic


def rows_by_name(plan):
    rows = plan.get('runs', [])
    result = {row['name']: row for row in rows}
    if len(rows) != 4 or set(result) != set(SELECTED_NAMES + COMPLETED_NAMES):
        raise ValueError('Original plan must contain exactly the four known arms')
    return result


def run_dir(outdir, name):
    return Path(outdir) / name / 'joint_s12'


def normalized(value):
    # Config JSON stores tuples as lists; checkpoints retain Python tuples.
    return json.loads(json.dumps(value, default=str))


def load_suite(outdir):
    """Read and validate the sealed original recipe, imports, sources and data."""
    outdir = Path(outdir).resolve()
    plan = read_json(outdir / 'plan.json')
    if (plan.get('source_root') != str(ROOT) or plan.get('output_root') != str(outdir)
            or plan.get('format_version') != 1):
        raise ValueError('Original plan paths/version differ; this is not a recipe migration')
    if any(digest(ROOT / name) != value for name, value in plan['source_sha256'].items()):
        raise ValueError('Sealed source hashes changed')
    t = trainer()
    expected_source = {name: digest(ROOT / name) for name in t.SOURCE_FILES}
    required_seals = set(t.SOURCE_FILES) | {'launch_4gpu.sh', 'scripts/run_4gpu.py',
        'scripts/check_transport_cuda.py', 'scripts/launch_s12_reparam.py'}
    if set(plan['source_sha256']) != required_seals:
        raise ValueError('Original plan source seal is incomplete')
    partition = Path(plan['partition_file'])
    image_dir = Path(plan['image_dir'])
    if not image_dir.is_dir() or digest(partition) != plan['partition_sha256']:
        raise ValueError('Original data path/partition changed')
    splits = t.parse_partitions(partition)
    needed = set(splits[0] + splits[1][:256])
    # Avoid 163k remote stat calls. Original trainer/probe checks file types and
    # decodes images; this CPU audit verifies partition/name coverage.
    with os.scandir(image_dir) as entries:
        present = {entry.name for entry in entries}
    missing = needed - present
    if missing:
        raise ValueError(f'Missing selected training/validation images: {sorted(missing)[:5]}')
    recipe_args = argparse.Namespace(outdir=outdir, image_dir=image_dir, partition_file=partition)
    for name, row in rows_by_name(plan).items():
        mode, fixed = SETTINGS[name]
        cost = .001 if name == 'transport_cost001' else 0.
        if (row.get('poisson_mode') != mode or row.get('fixed_gaussians') != fixed
                or row.get('count_cost') != cost or row.get('training_source_sha256') != expected_source):
            raise ValueError(f'{name}: scientific identity/source differs')
        expected = training_command(recipe_args, name, '0.001' if cost else '0', 'training')
        expected[0] = plan['python']
        if row.get('training_command') != expected:
            raise ValueError(f'{name}: recorded training recipe differs')
        probe = training_command(recipe_args, name, '0.001' if cost else '0', 'probe')
        probe[0] = plan['python']
        cuda = [plan['python'], str(ROOT/'scripts/check_transport_cuda.py'),
            '--output', str(outdir/name/'cuda_checks.json'), '--precision', 'both',
            '--capacity-batch-size', '16', '--max-gaussians', '1024',
            '--poisson-mode', mode, '--count-cost', '0.001' if cost else '0']
        if fixed is not None:
            cuda += ['--fixed-gaussians', str(fixed)]
        if row.get('probe_command') != probe or row.get('cuda_command') != cuda:
            raise ValueError(f'{name}: recorded CUDA/probe recipe differs')
        if not Path(expected[0]).is_file():
            raise ValueError(f'Original Python executable is unavailable: {expected[0]}')
        config = read_json(run_dir(outdir, name) / 'config.json')
        parsed = t.arguments(expected[3:])
        for key, value in vars(parsed).items():
            if config.get(key) != normalized(value):
                raise ValueError(f'{name}: original config differs from command: {key}')
        if config.get('source_sha256') != expected_source:
            raise ValueError(f'{name}: original config source seal differs')
        derived = dict(model=t.MODEL_CONFIG, reader_config=t.reader_configuration(parsed),
            model_format_version=t.MODEL_FORMAT_VERSION, sampling=t.sampling_metadata(parsed),
            lr_schedule_kind='linear_warmup_cosine')
        if any(normalized(config.get(k)) != normalized(v) for k,v in derived.items()):
            raise ValueError(f'{name}: derived model/sampling/schedule config differs')
        manifest = read_json(run_dir(outdir, name) / 'manifest.json')
        expected_manifest = dict(image_dir=str(image_dir), partition_file=str(partition),
            partition_sha256=plan['partition_sha256'], train_count=len(splits[0]), val_count=256,
            train_names_sha256=t.names_hash(splits[0]), val_names_sha256=t.names_hash(splits[1][:256]),
            physical_microbatch_size=16, gradient_accumulation=2, effective_batch_size=32,
            model_variant=variant(row), model_stage='dual_ca', model_format_version=t.MODEL_FORMAT_VERSION,
            reader_config=t.reader_configuration(parsed), sampling=t.sampling_metadata(parsed))
        if any(manifest.get(k) != v for k, v in expected_manifest.items()):
            raise ValueError(f'{name}: data/model manifest differs')
        if (config.get('steps_per_epoch') != math.ceil(math.ceil(len(splits[0])/16)/2)
                or config.get('microbatches_per_epoch') != math.ceil(len(splits[0])/16)):
            raise ValueError(f'{name}: original epoch geometry differs')
    return plan


def resume_command(row, outdir):
    if row['name'] not in SELECTED_NAMES:
        raise ValueError('Completed/unrecognized arms may not be resumed by this launcher')
    command = list(row['training_command'])
    forbidden = {'--resume', '--continue-from', '--continue-best-from', '--transfer-from', '--init-from'}
    if any(word.split('=')[0] in forbidden for word in command):
        raise ValueError('Original command contains an unexpected initialization override')
    checkpoint = run_dir(outdir, row['name']) / 'last.pt'
    if not checkpoint.is_file():
        raise ValueError(f'No full last.pt checkpoint; refusing scratch fallback: {checkpoint}')
    if (checkpoint.parent / 'completion.json').exists():
        raise ValueError(f'{row["name"]} is already completed; refusing relaunch')
    return command + ['--resume', str(checkpoint)]


def checkpoint_audit(checkpoint, config, manifest, row):
    """Validate CPU-loaded full resume state without consuming any training RNG."""
    import torch
    t = trainer()
    required = {'model', 'optimizer', 'scaler', 'epoch', 'next_batch', 'step', 'best_val',
        'config', 'manifest', 'rng', 'sampling_rng', 'sampler_state', 'lineage',
        'lr_schedule', 'count_baseline_state', 'early_stopping', 'epoch_best_metric'}
    if required - set(checkpoint):
        raise ValueError(f'Incomplete resume checkpoint: {sorted(required-set(checkpoint))}')
    if (checkpoint.get('format_version') != 2 or checkpoint.get('model_format_version') != t.MODEL_FORMAT_VERSION
            or checkpoint.get('model_stage') != 'dual_ca' or checkpoint.get('variant') != variant(row)
            or checkpoint['manifest'] != manifest):
        raise ValueError('Checkpoint model format/variant/data manifest mismatch')
    for key in (*t.RESUME_KEYS, 'steps_per_epoch', 'lr_schedule_kind', 'source_sha256'):
        if key not in checkpoint['config'] or normalized(checkpoint['config'][key]) != normalized(config.get(key)):
            raise ValueError(f'Checkpoint resume config mismatch: {key}')
    if config.get('source_sha256') != row['training_source_sha256']:
        raise ValueError('Checkpoint scientific source mismatch')
    epoch, batch, step = (checkpoint[key] for key in ('epoch', 'next_batch', 'step'))
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (epoch, batch, step)):
        raise ValueError('Invalid checkpoint epoch/batch/step')
    if (epoch > config['epochs'] or not 0 <= batch < config['microbatches_per_epoch']
            or batch % config['gradient_accumulation']
            or step != epoch * config['steps_per_epoch'] + batch // config['gradient_accumulation']):
        raise ValueError('Checkpoint step/epoch/optimizer-boundary mismatch')
    sampler = dict(seed=config['seed'], epoch=epoch, next_batch=batch,
        batch_size=config['batch_size'], gradient_accumulation=config['gradient_accumulation'],
        effective_batch_size=config['batch_size']*config['gradient_accumulation'],
        train_names_sha256=manifest['train_names_sha256'])
    if checkpoint['sampler_state'] != sampler:
        raise ValueError('Checkpoint sampler state mismatch')
    es = t.EpochEarlyStopping(config['early_stop_patience'], config['early_stop_min_delta'],
        state=checkpoint['early_stopping'])
    observed = epoch if epoch > checkpoint['lineage'].get('starting_epoch', 0) else None
    if es.last_epoch != observed:
        raise ValueError('Checkpoint early-stop epoch state disagrees with sampler epoch; '
            'possible interrupted epoch-boundary save; no automatic rollback or state repair')
    schedule = t.WarmupCosineSchedule(config['lr'], config['min_lr'], config['warmup_epochs'],
        config['epochs'], config['steps_per_epoch'])
    schedule.validate_state(checkpoint['lr_schedule'], step)
    if not checkpoint['model'] or not isinstance(checkpoint['scaler'], dict):
        raise ValueError('Missing model/scaler state')
    optimizer = checkpoint['optimizer']
    if not optimizer.get('param_groups') or (step and not optimizer.get('state')):
        raise ValueError('Missing full optimizer state')
    ids = []
    for group in optimizer['param_groups']:
        if (group.get('lr') != config['lr'] or list(group.get('betas', ())) != config['optimizer_betas']
                or group.get('weight_decay') != config['weight_decay']):
            raise ValueError('Optimizer hyperparameters do not match unchanged recipe')
        ids.extend(group['params'])
    if len(set(ids)) != len(ids) or set(optimizer['state']) - set(ids):
        raise ValueError('Malformed optimizer parameter mapping')
    for value in optimizer['state'].values():
        if not {'step', 'exp_avg', 'exp_avg_sq'} <= set(value):
            raise ValueError('Incomplete AdamW state')
    rng = checkpoint['rng']
    if not isinstance(rng, dict) or set(rng) != {'python', 'numpy', 'torch', 'cuda'}:
        raise ValueError('Missing global RNG state')
    import random
    import numpy as np
    random.Random().setstate(rng['python'])
    np.random.RandomState().set_state(rng['numpy'])
    if not torch.is_tensor(rng['torch']):
        raise ValueError('Missing CPU RNG tensor')
    torch.Generator(device='cpu').set_state(rng['torch'].cpu())
    if not isinstance(rng['cuda'], list) or len(rng['cuda']) != 1:
        raise ValueError('Resume requires the original single-device CUDA RNG state')
    sampling = checkpoint['sampling_rng']
    if not isinstance(sampling, dict) or set(sampling) != {'format_version', 'count', 'position'} or sampling['format_version'] != 1:
        raise ValueError('Missing/incompatible count and position RNG state')
    for value in [rng['cuda'][0], sampling['count'], sampling['position']]:
        if not torch.is_tensor(value) or value.dtype != torch.uint8 or value.ndim != 1 or value.numel() == 0:
            raise ValueError('Malformed CUDA/count/position RNG state tensor')
    baseline = checkpoint['count_baseline_state']
    if baseline.get('updates') != step or not math.isfinite(float(baseline.get('value', float('nan')))):
        raise ValueError('Count baseline state does not match completed optimizer updates')
    if not math.isfinite(float(checkpoint['best_val'])):
        raise ValueError('Nonfinite checkpoint best validation metric')
    if checkpoint['epoch_best_metric'] is not None and not math.isfinite(float(checkpoint['epoch_best_metric'])):
        raise ValueError('Nonfinite checkpoint current epoch validation metric')
    return dict(epoch=epoch, next_batch=batch, step=step, best_val=checkpoint['best_val'],
        early_stopping=checkpoint['early_stopping'], cumulative_epoch_budget=config['epochs'],
        optimizer_states=len(optimizer['state']), full_state_verified=True)


def load_checkpoint(path):
    import torch
    # A file descriptor binds this read to one atomic checkpoint incarnation.
    with Path(path).open('rb') as handle:
        before = os.fstat(handle.fileno())
        checkpoint = torch.load(handle, map_location='cpu', weights_only=False)
        after = os.fstat(handle.fileno())
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f'Checkpoint changed during CPU audit: {path}')
    return checkpoint


def verify_completion(outdir, row, checkpoint=None):
    base = run_dir(outdir, row['name'])
    receipt = read_json(base / 'completion.json')
    config, manifest = read_json(base/'config.json'), read_json(base/'manifest.json')
    if (receipt.get('status') != 'completed' or receipt.get('execution_kind') != 'full_selected_training'
            or receipt.get('variant') != variant(row)
            or receipt.get('source_sha256') != row['training_source_sha256']
            or receipt.get('max_steps') is not None or receipt.get('train_limit') is not None
            or receipt.get('checkpoint_sha256') != digest(base/'last.pt')):
        raise ValueError(f'{row["name"]}: no valid formal completion receipt')
    checkpoint = load_checkpoint(base/'last.pt') if checkpoint is None else checkpoint
    metadata = checkpoint_audit(checkpoint, config, manifest, row)
    epoch, step = metadata['epoch'], metadata['step']
    if (receipt.get('full_epochs_completed') != epoch or receipt.get('step') != step
            or receipt.get('next_batch') != 0 or metadata['next_batch'] != 0
            or step != epoch * config['steps_per_epoch']
            or receipt.get('early_stopping') != metadata['early_stopping']
            or receipt.get('requested_epochs') != config['epochs']):
        raise ValueError(f'{row["name"]}: inconsistent completion boundary')
    es = metadata['early_stopping']
    legitimate_stop = (receipt.get('early_stopped') is True and
        receipt.get('termination_reason') == 'early_stopping' and es['bad_epochs'] >= es['patience'] > 0)
    reached_budget = (epoch == config['epochs'] and receipt.get('termination_reason') == 'max_epochs'
        and receipt.get('early_stopped') is False)
    if not (legitimate_stop or reached_budget):
        raise ValueError(f'{row["name"]}: completion lacks a valid terminal condition')
    return dict(status='verified_completed', **metadata, checkpoint_sha256=receipt['checkpoint_sha256'],
        termination_reason=receipt['termination_reason'])


def observe_artifacts(outdir):
    observed = {}
    for name in SELECTED_NAMES:
        base = run_dir(outdir, name)
        paths = [base/leaf for leaf in ('last.pt', 'best.pt', 'progress.json', 'events.jsonl',
            'metrics.csv', 'failure.json', 'completion.json')]
        paths.append(base.parent/'training.log')
        for path in paths:
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            observed[str(path)] = dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                ctime_ns=stat.st_ctime_ns, inode=stat.st_ino)
    return observed


def handoff_blockers(observation, now_seconds, quiet_seconds=QUIET_SECONDS):
    recent = [path for path, value in observation.items()
        if now_seconds - max(value['mtime_ns'], value['ctime_ns']) / 1e9 < quiet_seconds]
    return [f'Training artifacts are fresh (<{quiet_seconds}s); previous remote workers may still be active: '
            + ', '.join(recent)] if recent else []


def require_stable(before, after):
    if before != after:
        changed = [key for key in set(before)|set(after) if before.get(key) != after.get(key)]
        raise ValueError(f'Training artifacts changed during handoff; refusing concurrent writers: {changed}')


@contextmanager
def existing_lock(path):
    # Read-only open is deliberate: status/check-only never create or truncate locks.
    with Path(path).open('r') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield handle
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def lock_blockers(outdir):
    blocked = []
    paths = [Path(outdir)/'.suite.lock'] + [run_dir(outdir, name)/'.run.lock' for name in SELECTED_NAMES]
    for path in paths:
        try:
            with existing_lock(path):
                pass
        except (OSError, ValueError) as error:
            blocked.append(f'Original suite/run lock unavailable: {path}: {error}')
    return blocked


def bind_devices(gpus, devices):
    if len(gpus) != 2:
        raise ValueError('Exactly two target GPU selectors are required')
    selected = []
    for selector in gpus:
        matches = [row for row in devices if selector in (str(row['index']), row['uuid'])]
        if len(matches) != 1:
            raise ValueError(f'Target GPU is unavailable or ambiguous: {selector}')
        selected.append(matches[0])
    if len({row['uuid'] for row in selected}) != 2:
        raise ValueError('The two arms require two distinct GPU UUIDs')
    return selected


def inspect_suite(outdir, gpus, previous_task_stopped=False, inventory_fn=inventory, now_seconds=None):
    """CPU/read-only preparation; launch_ready never bypasses the stability wait."""
    plan = load_suite(outdir)
    rows = rows_by_name(plan)
    observation = observe_artifacts(outdir)
    blockers = handoff_blockers(observation, time.time() if now_seconds is None else now_seconds)
    blockers.extend(lock_blockers(outdir))
    if not previous_task_stopped:
        blockers.append('Execution requires --previous-task-stopped after stopping the old platform task')
    devices, selected = [], []
    try:
        devices = inventory_fn()
        selected = bind_devices(gpus, devices)
        blockers.extend(f'Target GPU is busy: {row["uuid"]}' for row in selected if not row['idle'])
        for gpu in selected:
            for prefix in LOCK_PREFIXES:
                path = STORE/f'{prefix}{gpu["uuid"]}.lock'
                if path.exists():
                    try:
                        with existing_lock(path):
                            pass
                    except OSError as error:
                        blockers.append(f'Target GPU lock unavailable: {path}: {error}')
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        blockers.append(str(error))
    completed = {name: verify_completion(outdir, rows[name]) for name in COMPLETED_NAMES}
    checkpoints, commands = {}, {}
    for name in SELECTED_NAMES:
        base = run_dir(outdir, name)
        if (base/'completion.json').exists():
            checkpoints[name] = verify_completion(outdir, rows[name])
            blockers.append(f'{name} already formally completed; this fixed two-arm launcher will not rerun it')
            continue
        commands[name] = resume_command(rows[name], outdir)
        # An atomic live snapshot can be audited, but never certified as stopped.
        checkpoint = load_checkpoint(base/'last.pt')
        checkpoints[name] = checkpoint_audit(checkpoint, read_json(base/'config.json'),
            read_json(base/'manifest.json'), rows[name])
        del checkpoint
        checkpoints[name]['checkpoint_sha256'] = digest(base/'last.pt')
    try:
        require_stable(observation, observe_artifacts(outdir))
    except ValueError as error:
        blockers.append(str(error))
    return dict(status='checked_no_training_started', checked_at=now(), launch_ready=not blockers,
        blockers=blockers, previous_task_stopped=previous_task_stopped,
        stability_observation_still_required_seconds=STABILITY_SECONDS,
        quiet_seconds_required=QUIET_SECONDS, gpu_inventory=devices,
        target_bindings={name: dict(index=gpu['index'], uuid=gpu['uuid'])
            for name, gpu in zip(SELECTED_NAMES, selected)},
        preserved_completed=completed, resume_checkpoints=checkpoints, commands=commands,
        formal_training_started=False, cuda_check_started=False,
        original_plan_sha256=digest(Path(outdir)/'plan.json'))


def status(outdir):
    plan = load_suite(outdir)
    rows = rows_by_name(plan)
    reports = {}
    for name in SELECTED_NAMES + COMPLETED_NAMES:
        base = run_dir(outdir, name)
        if (base/'completion.json').exists():
            reports[name] = verify_completion(outdir, rows[name])
        else:
            progress = read_json(base/'progress.json') if (base/'progress.json').exists() else {}
            times = [(base/leaf).stat().st_mtime for leaf in ('events.jsonl', 'metrics.csv', 'progress.json')
                if (base/leaf).exists()]
            age = time.time() - max(times) if times else None
            reports[name] = dict(status='recent_training_writes' if age is not None and age < QUIET_SECONDS
                else 'no_recent_writes_stop_not_proven', progress=progress, latest_write_age_seconds=age)
    migration = None
    migration_root = Path(outdir)/'resume_migrations'
    candidates = sorted(migration_root.glob('*/status.json')) if migration_root.exists() else []
    if candidates:
        latest = candidates[-1]
        migration = dict(directory=str(latest.parent), admission_path=str(latest.parent/'admission.json'),
            recorded_status=read_json(latest), status_file_age_seconds=time.time()-latest.stat().st_mtime,
            controller_liveness='not_inferred_from_saved_status_or_remote_pid')
    return dict(status='all_four_verified_completed' if all(v['status']=='verified_completed'
        for v in reports.values()) else 'unfinished_arms_remain', checked_at=now(), runs=reports,
        latest_migration=migration,
        note='Completion/progress/artifact timestamps are authoritative; old suite_status is not a heartbeat')


def protected_hashes(outdir):
    paths = [Path(outdir)/'plan.json', Path(outdir)/'suite_status.json']
    for name in SELECTED_NAMES + COMPLETED_NAMES:
        paths.extend(run_dir(outdir, name)/leaf for leaf in ('config.json', 'manifest.json', 'lineage.json'))
    for name in COMPLETED_NAMES:
        paths.extend(run_dir(outdir, name)/leaf for leaf in ('last.pt', 'best.pt', 'completion.json', 'progress.json'))
    return {str(path): digest(path) for path in paths if path.is_file()}


def verify_hashes(hashes):
    changed = [name for name, value in hashes.items() if not Path(name).is_file() or digest(name) != value]
    if changed:
        raise ValueError(f'Protected original artifacts changed: {changed}')


def replace_option(command, option, value):
    command = list(command)
    if command.count(option) != 1:
        raise ValueError(f'Expected exactly one {option}')
    command[command.index(option)+1] = str(value)
    return command


def phase_commands(plan, outdir, migration, checkpoint_hashes):
    result = {phase: {} for phase in ('cuda', 'resumed_capacity', 'probe', 'training')}
    for name in SELECTED_NAMES:
        row = rows_by_name(plan)[name]
        result['cuda'][name] = replace_option(row['cuda_command'], '--output', migration/name/'cuda_checks.json')
        result['resumed_capacity'][name] = [plan['python'], '-B', str(Path(__file__).resolve()),
            '--outdir', str(outdir), '--capacity-worker', name,
            '--worker-output', str(migration/name/'resumed_capacity.json'),
            '--expected-checkpoint-sha256', checkpoint_hashes[name]]
        result['probe'][name] = replace_option(row['probe_command'], '--outdir', migration/name/'probe')
        result['training'][name] = resume_command(row, outdir)
    return result


def verify_phase(plan, migration, bindings, name, phase, checkpoint_sha256):
    row = rows_by_name(plan)[name]
    base = migration/name
    if phase == 'probe':
        receipt = read_json(base/'probe/completion.json')
        config = read_json(base/'probe/config.json')
        expected = trainer().arguments(replace_option(row['probe_command'], '--outdir', base/'probe')[3:])
        if any(config.get(k) != normalized(v) for k, v in vars(expected).items()):
            raise ValueError(f'{name}: isolated probe recipe differs')
        valid = (receipt.get('status') == 'completed' and receipt.get('execution_kind') == 'bounded_training_probe'
            and receipt.get('step') == 2 and receipt.get('variant') == variant(row)
            and receipt.get('checkpoint_sha256') == digest(base/'probe/last.pt'))
    elif phase == 'cuda':
        receipt = read_json(base/'cuda_checks.json')
        kinds = {('fp32', 'three_update_smoke'), ('bf16', 'three_update_smoke')}
        kind = 'fixed_K_capacity' if row['fixed_gaussians'] is not None else 'forced_maximum_K_capacity'
        kinds |= {('fp32', kind), ('bf16', kind)}
        valid = (receipt.get('status') == 'passed_real_cuda_checks'
            and receipt.get('gpu_uuid') == bindings[name]['uuid']
            and receipt.get('source_root') == str(ROOT)
            and receipt.get('poisson_mode') == row['poisson_mode']
            and receipt.get('fixed_gaussians') == row['fixed_gaussians']
            and receipt.get('count_cost') == row['count_cost']
            and {(r['precision'], r['kind']) for r in receipt.get('checks', [])} == kinds
            and all(r['batch'] == 16 and r['maximum'] == 1024
                and r['counts'] == [row['fixed_gaussians'] or 1024]*16
                for r in receipt.get('checks', []) if r['kind'].endswith('_capacity')))
    else:
        receipt = read_json(base/'resumed_capacity.json')
        valid = (receipt.get('status') == 'passed_resumed_capacity'
            and receipt.get('gpu_uuid') == bindings[name]['uuid']
            and receipt.get('checkpoint_sha256') == checkpoint_sha256
            and receipt.get('updates') == 2 and receipt.get('physical_batch') == 16
            and receipt.get('gradient_accumulation') == 2 and receipt.get('precision') == 'bf16'
            and receipt.get('forced_count') == (row['fixed_gaussians'] or 1024))
    if not valid or receipt.get('source_sha256') != row['training_source_sha256']:
        raise ValueError(f'{name}: {phase} receipt failed verification')


def capacity_worker(outdir, name, output, expected_hash):
    """Discarded child-only updates; no original checkpoint/RNG/artifact is written."""
    import contextlib
    from unittest.mock import patch
    import torch
    from src.intensity_gmae import bounded_poisson_statistics
    from src.poisson_relaxation import TotalCountSample
    from training.reparam_runtime import SamplingGenerators
    from training.reparam_objectives import continuous_objective
    t = trainer()
    if name not in SELECTED_NAMES or not os.environ.get('CUDA_VISIBLE_DEVICES', '').startswith('GPU-'):
        raise ValueError('Capacity worker requires one admitted UUID and an unfinished arm')
    if output.exists():
        raise ValueError('Capacity receipt must be new')
    plan = read_json(Path(outdir)/'plan.json')
    row = rows_by_name(plan)[name]
    base = run_dir(outdir, name)
    if digest(base/'last.pt') != expected_hash:
        raise ValueError('Checkpoint changed before resumed capacity check')
    checkpoint = load_checkpoint(base/'last.pt')
    config, manifest = read_json(base/'config.json'), read_json(base/'manifest.json')
    checkpoint_audit(checkpoint, config, manifest, row)
    args = t.arguments(row['training_command'][3:])
    torch.set_num_threads(args.threads)
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    if not torch.cuda.is_bf16_supported():
        raise ValueError('Target GPU does not support original BF16 precision')
    model = t.build_model(args).to(device).train()
    model.load_state_dict(checkpoint['model'], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
        betas=tuple(args.optimizer_betas), weight_decay=args.weight_decay)
    optimizer.load_state_dict(checkpoint['optimizer'])
    streams = SamplingGenerators(device, args.seed)
    streams.load_state_dict(checkpoint['sampling_rng'])
    t.restore_rng(checkpoint['rng'])
    baseline = dict(checkpoint['count_baseline_state'])
    del checkpoint
    def forced_count(rates, maximum, mode='sample', generator=None):
        logits, _, expected = bounded_poisson_statistics(rates, maximum)
        total = torch.full((len(rates),), maximum, device=rates.device, dtype=torch.long)
        return TotalCountSample(total, logits.log_softmax(-1)[:, -1], expected)
    forced = row['fixed_gaussians'] or args.max_gaussians
    reports = []
    torch.cuda.reset_peak_memory_stats(device)
    for update in range(2):
        optimizer.zero_grad(set_to_none=True)
        rewards = []
        for microbatch in range(args.gradient_accumulation):
            images = torch.rand(args.batch_size, 3, *t.MODEL_CONFIG['image_size'], device=device)
            guard = patch('src.spatial_gmae.sample_total_count', side_effect=forced_count) if row['fixed_gaussians'] is None else contextlib.nullcontext()
            with guard, torch.autocast('cuda', dtype=torch.bfloat16):
                aux = model(images, return_aux=True, return_imgs=True, **streams.kwargs())
                loss, _ = continuous_objective(aux, args, baseline)
            if not torch.isfinite(loss) or not torch.isfinite(aux['reconstructions']).all() or not (aux['counts'] == forced).all():
                raise ValueError('Resumed capacity forward is nonfinite or wrong K')
            rewards.append(aux['reconstruction_loss_per_image'].detach())
            (loss / args.gradient_accumulation).backward()
            reports.append(dict(update=update+1, microbatch=microbatch+1, loss=float(loss.detach())))
            del aux, loss, images
        torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
        optimizer.step()
        t.update_baseline(baseline, torch.cat(rewards), args.baseline_decay)
    torch.cuda.synchronize(device)
    if digest(base/'last.pt') != expected_hash:
        raise ValueError('Original checkpoint changed during resumed capacity check')
    atomic_json(output, dict(status='passed_resumed_capacity', checked_at=now(),
        gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'], checkpoint_sha256=expected_hash,
        source_sha256=row['training_source_sha256'], updates=2, physical_batch=args.batch_size,
        gradient_accumulation=args.gradient_accumulation, precision=args.precision, forced_count=forced,
        restored_model=True, restored_optimizer=True, restored_global_rng=True, restored_sampling_rng=True,
        peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20, checks=reports,
        formal_training_started=False, original_artifacts_written=False))


def execute(args, plan, report):
    if not args.previous_task_stopped:
        raise ValueError('--previous-task-stopped is required; this launcher never stops the old task')
    if not report['launch_ready']:
        raise ValueError('Launch blocked: ' + '; '.join(report['blockers']))
    outdir = args.outdir
    bindings = report['target_bindings']
    with ExitStack() as stack:
        stack.enter_context(existing_lock(outdir/'.suite.lock'))
        # The source suite lock remains held through all probes and all trainers.
        for gpu in sorted(bindings.values(), key=lambda row: row['uuid']):
            for prefix in LOCK_PREFIXES:
                handle = stack.enter_context((STORE/f'{prefix}{gpu["uuid"]}.lock').open('a+'))
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_locks = [stack.enter_context(existing_lock(run_dir(outdir, name)/'.run.lock')) for name in SELECTED_NAMES]
        fresh = {r['uuid']: r for r in inventory()}
        if any(uuid not in fresh or not fresh[uuid]['idle'] for uuid in (r['uuid'] for r in bindings.values())):
            raise ValueError('Target GPU became busy during admission; no child launched')
        before = observe_artifacts(outdir)
        blocked = handoff_blockers(before, time.time())
        if blocked:
            raise ValueError('; '.join(blocked))
        print(json.dumps(dict(status='observing_stopped_artifacts', seconds=STABILITY_SECONDS)), flush=True)
        time.sleep(STABILITY_SECONDS)
        require_stable(before, observe_artifacts(outdir))
        original = protected_hashes(outdir)
        checkpoint_hashes = {name: digest(run_dir(outdir, name)/'last.pt') for name in SELECTED_NAMES}
        if any(checkpoint_hashes[name] != report['resume_checkpoints'][name]['checkpoint_sha256'] for name in SELECTED_NAMES):
            raise ValueError('Checkpoint changed since CPU audit')
        migration = outdir/'resume_migrations'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')+f'_{os.getpid()}')
        migration.mkdir(parents=True, exist_ok=False)
        for name in SELECTED_NAMES:
            (migration/name).mkdir()
        commands = phase_commands(plan, outdir, migration, checkpoint_hashes)
        evidence = dict(format_version=1, created_at=now(), source_root=str(ROOT),
            original_plan_sha256=digest(outdir/'plan.json'), original_artifact_sha256=original,
            launcher_sha256={name:digest(ROOT/name) for name in ('launch_2gpu.sh','scripts/resume_2gpu.py')},
            previous_task_stopped=True, quiet_seconds=QUIET_SECONDS, stable_seconds=STABILITY_SECONDS,
            old_bindings={name:rows_by_name(plan)[name]['gpu'] for name in SELECTED_NAMES},
            target_bindings=bindings, checkpoint_sha256=checkpoint_hashes,
            resume_checkpoints=report['resume_checkpoints'], commands=commands,
            preserved_completed=report['preserved_completed'])
        atomic_json(migration/'admission.json', evidence)
        state = dict(status='running', started_at=now(), controller_pid=os.getpid(),
            migration_dir=str(migration), target_bindings=bindings, formal_training_started=False)
        children, stop = {}, [False]
        def signal_children(signum, frame):
            stop[0] = True
            for child in children.values():
                if child.poll() is None:
                    child.send_signal(signal.SIGTERM)
        old_handlers = {sig:signal.signal(sig, signal_children) for sig in (signal.SIGTERM, signal.SIGINT)}
        try:
            for phase in ('cuda', 'resumed_capacity', 'probe', 'training'):
                if stop[0]:
                    raise InterruptedError('Resume controller interrupted')
                verify_hashes(original)
                if any(digest(ROOT/name) != value for name,value in plan['source_sha256'].items()):
                    raise ValueError('Scientific source changed before next phase')
                require_stable(before, observe_artifacts(outdir))
                if any(digest(run_dir(outdir,name)/'last.pt') != checkpoint_hashes[name] for name in SELECTED_NAMES):
                    raise ValueError('Original last.pt changed during preflight')
                if phase == 'training':
                    for handle in run_locks:
                        fcntl.flock(handle, fcntl.LOCK_UN)
                    # Trainers immediately acquire their own locks. Original suite
                    # and GPU locks remain owned by this controller throughout.
                    blockers = lock_blockers_for_runs(outdir)
                    if blockers:
                        raise ValueError('; '.join(blockers))
                state.update(phase=phase, updated_at=now(), runs={})
                children.clear()
                with ExitStack() as logs:
                    try:
                        for name in SELECTED_NAMES:
                            if stop[0]:
                                raise InterruptedError('Resume controller interrupted before child admission')
                            log_path = migration/name/f'{phase}.log'
                            log = logs.enter_context(log_path.open('x', buffering=1))
                            env = dict(os.environ, CUDA_VISIBLE_DEVICES=bindings[name]['uuid'],
                                OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')
                            child = subprocess.Popen(commands[phase][name], cwd=ROOT, env=env,
                                stdout=log, stderr=subprocess.STDOUT)
                            children[name] = child
                            if phase == 'training':
                                state['formal_training_started'] = True
                            state['runs'][name] = dict(status='running', pid=child.pid, log=str(log_path))
                            atomic_json(migration/'status.json', state)
                        while any(child.poll() is None for child in children.values()):
                            failed = [name for name,child in children.items() if child.poll() not in (None,0)]
                            if failed:
                                raise RuntimeError(f'{phase} failed: {failed}; stopping only this controller\'s children')
                            if stop[0]:
                                raise InterruptedError('Resume controller interrupted')
                            time.sleep(1)
                        if any(child.returncode != 0 for child in children.values()):
                            raise RuntimeError(f'{phase} child failed; inspect isolated logs')
                    finally:
                        for child in children.values():
                            if child.poll() is None:
                                child.terminate()
                        for child in children.values():
                            child.wait()
                for name in SELECTED_NAMES:
                    if phase == 'training':
                        receipt = verify_completion(outdir, rows_by_name(plan)[name])
                    else:
                        verify_phase(plan, migration, bindings, name, phase, checkpoint_hashes[name])
                        receipt = dict(status='verified_complete')
                    state['runs'][name] = receipt
                atomic_json(migration/'status.json', state)
                print(json.dumps(dict(phase=phase,status='verified_complete',migration=str(migration))),flush=True)
            verify_hashes(original)
            state.update(status='completed', finished_at=now(), all_four_verified_completed=True)
            atomic_json(migration/'completion.json', state)
            atomic_json(migration/'status.json', state)
        except BaseException as error:
            state.update(status='failed', error=str(error), updated_at=now())
            atomic_json(migration/'status.json', state)
            raise
        finally:
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)


def lock_blockers_for_runs(outdir):
    result = []
    for name in SELECTED_NAMES:
        try:
            with existing_lock(run_dir(outdir,name)/'.run.lock'):
                pass
        except OSError as error:
            result.append(f'Run lock became busy: {name}: {error}')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--check-only', action='store_true', help='CPU/read-only audit; never CUDA/launch')
    modes.add_argument('--status', action='store_true', help='Read authoritative per-arm terminal/progress state')
    parser.add_argument('--outdir', type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument('--gpus', nargs=2, default=['0','1'], metavar=('COST001_GPU','FIXED512_GPU'))
    parser.add_argument('--previous-task-stopped', action='store_true',
        help='Declare old four-GPU task was stopped; quiet/stable artifacts and locks are still required')
    parser.add_argument('--capacity-worker', choices=SELECTED_NAMES, help=argparse.SUPPRESS)
    parser.add_argument('--worker-output', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--expected-checkpoint-sha256', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.outdir = args.outdir.resolve()
    if args.capacity_worker:
        if args.check_only or args.status or not args.worker_output or not args.expected_checkpoint_sha256:
            parser.error('Incomplete internal capacity worker invocation')
        capacity_worker(args.outdir,args.capacity_worker,args.worker_output,args.expected_checkpoint_sha256)
        return 0
    if args.status:
        print(json.dumps(status(args.outdir), indent=2))
        return 0
    report = inspect_suite(args.outdir,args.gpus,args.previous_task_stopped)
    print(json.dumps(report, indent=2), flush=True)
    if args.check_only:
        return 0
    if not report['launch_ready']:
        raise SystemExit('Launch blocked; review blockers above. No CUDA or training process was launched.')
    execute(args,load_suite(args.outdir),report)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
