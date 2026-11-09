#!/usr/bin/env python3
"""Preserve completed 50-epoch runs and strictly continue both models to 75."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
STORE = Path('/projects/xts0030/public/cxx/gaussian_mae')
EXPERIMENT = STORE / 'experiments/intensity_poisson_20261105'
SESSION = STORE / 'continuations/both_50_to_75ep_20261107'
TARGET_EPOCHS = 75


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(f'{path.name}.tmp.{os.getpid()}')
    with temporary.open('w') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def unlocked(path):
    with Path(path).open('a+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(handle, fcntl.LOCK_UN)


def gpu_inventory():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu',
                                   '--format=csv,noheader,nounits'], text=True)
    result = []
    for row in raw.strip().splitlines():
        index, uuid, name, total, free, utilization = [s.strip() for s in row.split(',')]
        result.append(dict(index=int(index), uuid=uuid, name=name,
                           total_mib=int(total), free_mib=int(free), utilization=int(utilization)))
    return result


def copy_verified(source, destination):
    if destination.exists():
        raise FileExistsError(destination)
    wanted = sha(source)
    temporary = destination.with_name(f'{destination.name}.tmp.{os.getpid()}')
    shutil.copy2(source, temporary)
    if sha(temporary) != wanted or sha(source) != wanted:
        raise ValueError(f'Checkpoint identity changed: {source}')
    os.replace(temporary, destination)
    return wanted


def prepare():
    import torch  # CPU loading only; no CUDA context or RNG consumption in trainers.
    if (SESSION/'plan.json').exists():
        raise FileExistsError('Prepared plan already exists; inspect it before running')
    inventory = gpu_inventory()
    if len(inventory) < 2:
        raise RuntimeError('Two visible GPUs are required for the prepared parallel plan')
    # Match the previous placement on the same observed A100s.
    by_index = {gpu['index']: gpu for gpu in inventory}
    definitions = [
        ('baseline', STORE/'runs/celeba_50ep_seed44_b32_v1', STORE/'runs/celeba_75ep_seed44_b32_v1',
         by_index[1], 'GMAE_RUN_DIR', 'GMAE_GPU', ROOT/'repro/launch_celeba.sh', ROOT/'runs/.celeba_training.lock'),
        ('dynamic', EXPERIMENT/'intensity_50ep_seed44_b32_v1', EXPERIMENT/'intensity_75ep_seed44_b32_v1',
         by_index[0], 'GMAE_INTENSITY_RUN_DIR', 'GMAE_INTENSITY_GPU', ROOT/'repro/launch_intensity_celeba.sh', EXPERIMENT/'.training.lock'),
    ]
    jobs, parent_protected, source_hashes = [], {}, {}
    for label, parent, run, gpu, run_env, gpu_env, launcher, project_lock in definitions:
        receipt = json.loads((parent/'completion.json').read_text())
        assert receipt['status'] == 'completed'
        assert receipt['full_epochs_completed'] == 50 and receipt['step'] == 254350
        assert receipt['next_batch'] == 0 and receipt['execution_kind'] == 'full_selected_training'
        assert receipt['max_steps'] is None and receipt['train_limit'] is None
        unlocked(parent/'.run.lock')
        unlocked(project_lock)
        if run.exists() and any(run.iterdir()):
            raise FileExistsError(f'New continuation directory must be empty: {run}')
        for filename in ('last.pt', 'best.pt', 'completion.json', 'manifest.json',
                         'config.json', 'resume_config.json', 'lineage.json', 'metrics.csv', 'events.jsonl'):
            p = parent/filename
            if p.exists():
                parent_protected[str(p)] = sha(p)
        if sha(parent/'last.pt') != receipt['checkpoint_sha256']:
            raise ValueError(f'Parent completion checkpoint mismatch: {label}')
        checkpoint = torch.load(parent/'last.pt', map_location='cpu', weights_only=False)
        for field in ('model', 'optimizer', 'scaler', 'rng', 'config', 'manifest', 'best_val'):
            if field not in checkpoint:
                raise ValueError(f'Missing resume field {field}: {label}')
        assert checkpoint['epoch'] == 50 and checkpoint['step'] == 254350 and checkpoint['next_batch'] == 0
        config, manifest = checkpoint['config'], checkpoint['manifest']
        assert manifest == json.loads((parent/'manifest.json').read_text())
        assert config['batch_size'] == 32 and config['seed'] == 44 and config['precision'] == 'bf16'
        assert config['lr'] == 1e-4 and config['weight_decay'] == .01
        assert manifest['train_count'] == 162770 and manifest['val_count'] == 256
        for source, wanted in config['source_sha256'].items():
            if sha(ROOT/source) != wanted:
                raise ValueError(f'Runtime source changed: {source}')
            source_hashes[source] = wanted
        assert checkpoint['optimizer']['state']
        optimizer_steps = sorted({int(state['step'].item()) if hasattr(state['step'], 'item')
                                  else int(state['step']) for state in checkpoint['optimizer']['state'].values()})
        assert optimizer_steps == [254350]
        assert all(key in checkpoint['rng'] for key in ('python', 'numpy', 'torch', 'cuda'))
        extra = {}
        if label == 'dynamic':
            assert checkpoint['variant'] == 'intensity_poisson_dynamic_queries_v1'
            assert checkpoint['count_baseline_state']['updates'] == checkpoint['step']
            extra['count_baseline_state'] = checkpoint['count_baseline_state']
        run.mkdir(parents=True, exist_ok=True)
        copied = {}
        for filename in ('last.pt', 'best.pt'):
            copied[filename] = copy_verified(parent/filename, run/filename)
        # Best remains the historical best if the next 25 epochs never improve it.
        prior_best = torch.load(parent/'best.pt', map_location='cpu', weights_only=False)
        assert prior_best['best_val'] == checkpoint['best_val']
        best_at_start = dict(step=prior_best['step'], epoch=prior_best['epoch'],
                             next_batch=prior_best['next_batch'], val_mse=checkpoint['best_val'])
        args = ['--epochs', str(TARGET_EPOCHS), '--resume', str(run/'last.pt')]
        for key in ('batch_size', 'precision', 'seed', 'workers', 'threads', 'memory_fraction',
                    'val_samples', 'val_seed', 'val_every', 'vis_samples', 'save_every', 'log_every', 'lr', 'weight_decay'):
            args.extend(['--'+key.replace('_','-'), str(config[key])])
        if label == 'dynamic':
            for key in ('initial_expected_count', 'max_gaussians', 'fourier_bands', 'count_cost',
                        'reference_budget', 'baseline_decay'):
                args.extend(['--'+key.replace('_','-'), str(config[key])])
            args.extend(['--intensity-grid', *map(str, config['intensity_grid'])])
        target_steps = TARGET_EPOCHS * math.ceil(manifest['train_count']/config['batch_size'])
        job = dict(label=label, parent=str(parent), run=str(run), gpu=gpu,
            start_epoch=50, start_step=254350, target_epoch=TARGET_EPOCHS, target_steps=target_steps,
            additional_epochs=25, additional_steps=target_steps-254350,
            command=['bash', str(launcher), *args],
            environment={run_env:str(run), gpu_env:gpu['uuid'], 'GMAE_BATCH_SIZE':'32',
                         'GMAE_INTENSITY_ROOT':str(EXPERIMENT), 'PYTHONUNBUFFERED':'1'},
            project_lock=str(project_lock), memory_fraction=config['memory_fraction'],
            copied_checkpoint_sha256=copied, best_at_start=best_at_start,
            restore_model_optimizer_scaler_rng=True, **extra)
        jobs.append(job)
        write_json(run/'lineage.json', dict(kind='strict_resume_50_to_75_epochs', prepared_at=now(),
            **job, source_sha256=config['source_sha256'], parent_config=config))
        write_json(run/'parent_completion_50ep.json', receipt)
        shutil.copy2(parent/'manifest.json', run/'manifest.json')
        write_json(run/'config.json', dict(config, epochs=75, outdir=str(run), resume=str(run/'last.pt'),
                                          continuation_prepared_at=now()))
        del checkpoint, prior_best
    plan = dict(prepared_at=now(), status='prepared', target_epochs=75,
        scope='Both existing models: strict resume from completed 50 epochs; identical recipe except total epoch target',
        jobs=jobs, protected_parent_artifacts=parent_protected, source_sha256=source_hashes,
        gpu_inventory_at_preparation=inventory, controller_source_sha256=sha(Path(__file__)),
        data_and_initialization_boundary='Preserves existing unequal training lineage; no new architecture or training schedule')
    write_json(SESSION/'plan.json', plan)
    print(json.dumps(dict(status='prepared', plan=str(SESSION/'plan.json'),
        jobs=[dict(label=j['label'], run=j['run'], target_steps=j['target_steps']) for j in jobs])))


def run():
    plan = json.loads((SESSION/'plan.json').read_text())
    state_path = SESSION/'status.json'
    controller_lock = (SESSION/'.controller.lock').open('a+')
    fcntl.flock(controller_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for source, wanted in plan['source_sha256'].items():
        if sha(ROOT/source) != wanted:
            raise ValueError(f'Runtime source changed since preparation: {source}')
    for job in plan['jobs']:
        for filename, wanted in job['copied_checkpoint_sha256'].items():
            if sha(Path(job['run'])/filename) != wanted:
                raise ValueError(f'Prepared checkpoint changed: {job["label"]}/{filename}')
    children, handles, states = {}, {}, {}
    failure_seen = False
    while True:
        inventory = {gpu['uuid']:gpu for gpu in gpu_inventory()}
        for job in plan['jobs']:
            label, run_dir = job['label'], Path(job['run'])
            if label not in children:
                current = inventory.get(job['gpu']['uuid'])
                required_mib = int(job['memory_fraction']*job['gpu']['total_mib'])+2048
                if current is None or current['free_mib'] < required_mib:
                    states[label] = dict(phase='waiting_for_resources', run=str(run_dir),
                        free_mib=None if current is None else current['free_mib'], required_mib=required_mib)
                    continue
                try:
                    unlocked(job['project_lock'])
                    unlocked(run_dir/'.run.lock')
                except BlockingIOError:
                    states[label] = dict(phase='waiting_for_training_lock', run=str(run_dir))
                    continue
                handle = (run_dir/'train.log').open('a', buffering=1)
                environment = os.environ.copy()
                environment.update(job['environment'])
                child = subprocess.Popen(job['command'], cwd=ROOT, env=environment,
                    stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT)
                children[label], handles[label] = child, handle
                try:
                    start_ticks = Path(f'/proc/{child.pid}/stat').read_text().rsplit(')',1)[1].split()[19]
                except (OSError, IndexError):
                    start_ticks = None  # A short-lived launch failure is handled by poll below.
                launch = dict(launched_at=now(), controller_pid=os.getpid(), pid=child.pid,
                    start_ticks=start_ticks, command=job['command'], environment=job['environment'],
                    gpu_uuid=job['gpu']['uuid'], parent=str(job['parent']),
                    start_epoch=50, target_epochs=75, target_steps=job['target_steps'],
                    inherited_best=job['best_at_start'])
                write_json(run_dir/'launch.json', launch)
            child = children[label]
            code = child.poll()
            previous = states.get(label,{})
            if code is None:
                progress = None
                if (run_dir/'progress.json').exists():
                    progress=json.loads((run_dir/'progress.json').read_text())
                states[label] = dict(phase='running' if progress else 'starting', pid=child.pid,
                    run=str(run_dir), gpu_uuid=job['gpu']['uuid'], progress=progress)
            elif previous.get('phase') not in ('complete', 'failed'):
                handles[label].close()
                try:
                    receipt = json.loads((run_dir/'completion.json').read_text())
                    assert code == 0 and receipt['status'] == 'completed'
                    assert receipt['full_epochs_completed'] == 75 and receipt['requested_epochs'] == 75
                    assert receipt['step'] == job['target_steps'] and receipt['next_batch'] == 0
                    assert receipt['max_steps'] is None and receipt['train_limit'] is None
                    assert sha(run_dir/'last.pt') == receipt['checkpoint_sha256']
                    assert (run_dir/'best.pt').is_file()
                    states[label] = dict(phase='complete', exit_code=code, run=str(run_dir), receipt=receipt)
                except Exception as error:
                    failure_seen = True
                    states[label] = dict(phase='failed', exit_code=code, run=str(run_dir), error=repr(error))
        phases = [states.get(job['label'],{}).get('phase') for job in plan['jobs']]
        terminal = all(phase in ('complete','failed') for phase in phases)
        phase = ('failed' if failure_seen else 'complete') if terminal else ('running_with_failure' if failure_seen else 'running')
        state = dict(updated_at=now(), controller_pid=os.getpid(), phase=phase,
                     completed=terminal and not failure_seen, jobs=states)
        write_json(state_path,state)
        if terminal:
            preserved = {path:sha(Path(path))==wanted
                         for path,wanted in plan['protected_parent_artifacts'].items()}
            state['protected_parent_artifacts_unchanged'] = all(preserved.values())
            state['parent_artifact_checks'] = preserved
            if not all(preserved.values()):
                failure_seen = True
                state.update(phase='failed', completed=False,
                             preservation_error='A protected 50-epoch artifact changed')
            write_json(SESSION/('completion.json' if not failure_seen else 'failure.json'),state)
            write_json(state_path,state)
            if failure_seen:
                raise RuntimeError('At least one continuation failed; other workload was preserved')
            return
        time.sleep(15)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--run', action='store_true')
    args=parser.parse_args()
    SESSION.mkdir(parents=True,exist_ok=True)
    try:
        prepare() if args.prepare else run()
    except BaseException as error:
        write_json(SESSION/'controller_error.json',dict(at=now(),error=repr(error),traceback=traceback.format_exc()))
        raise


if __name__=='__main__':
    main()
