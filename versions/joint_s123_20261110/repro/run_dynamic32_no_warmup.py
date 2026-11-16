#!/usr/bin/env python3
"""Prepare or launch the legacy dynamic32 recipe with zero warmup epochs."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
STORE = Path('/projects/xts0030/public/cxx/gaussian_mae')
EXPERIMENTS = STORE / 'experiments'
REFERENCE = EXPERIMENTS / 'paper_recipe_200ep_20261107/dynamic_200ep_seed44_b32'
PYTHON = ROOT / '.venv/bin/python'
RUNNER = 'repro/train_intensity_celeba_paper200.py'


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temporary.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def build_plan(outdir):
    config = json.loads((REFERENCE / 'config.json').read_text())
    if (config['batch_size'], config['epochs'], config['seed']) != (32, 200, 44):
        raise ValueError('Reference is not the expected dynamic32/200-epoch/seed44 experiment')
    source_hashes = config['source_sha256']
    for relative, expected in source_hashes.items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f'Reference source changed: {relative}')
    initial = Path(config['init_from'])
    verification = json.loads((REFERENCE.parent / 'shared_initialization_verification.json').read_text())
    if (verification['status'] != 'passed' or verification['trained_steps'] != 0
            or verification['trained_epochs'] != 0 or not verification['no_pretrained_data_exposure']
            or sha(initial) != verification['snapshot_sha256']):
        raise ValueError('Expected the verified, untrained step0 initialization')
    selected = dict(config)
    selected['warmup_epochs'] = 0.0
    selected['outdir'] = str(outdir)
    selected['init_from'] = str(outdir / 'initialization/untrained_shared_seed44.pt')
    selected['resume'] = None
    options = ('image_dir', 'partition_file', 'epochs', 'batch_size', 'precision', 'seed',
        'val_seed', 'workers', 'threads', 'memory_fraction', 'lr', 'warmup_epochs', 'min_lr',
        'optimizer_betas', 'weight_decay', 'val_samples', 'vis_samples', 'val_every',
        'save_every', 'log_every', 'intensity_grid', 'initial_expected_count',
        'max_gaussians', 'fourier_bands', 'count_cost', 'reference_budget', 'baseline_decay')
    command = [str(PYTHON), '-u', str(outdir / 'source_snapshot' / RUNNER), '--outdir', str(outdir)]
    for key in options:
        value = selected[key]
        command += ['--' + key.replace('_', '-')]
        command += [str(item) for item in value] if isinstance(value, (tuple, list)) else [str(value)]
    command += ['--init-from', selected['init_from']]
    return dict(created_at=now(), status='prepared_not_started', variant='dynamic32_no_warmup',
        reference_run=str(REFERENCE), reference_config_sha256=sha(REFERENCE / 'config.json'),
        run=str(outdir), initialization_source=str(initial),
        initialization_sha256=verification['snapshot_sha256'], pretrained_weights_used=False,
        starting_step=0, inherited_optimizer=False, inherited_rng=False,
        source_sha256=source_hashes, command=command,
        schedule=dict(kind='cosine_without_warmup', warmup_epochs=0, warmup_steps=0,
            peak_lr=selected['lr'], min_lr=selected['min_lr'], epochs=selected['epochs'],
            steps_per_epoch=config['steps_per_epoch'], total_steps=selected['epochs'] * config['steps_per_epoch']),
        recipe={key: selected[key] for key in options},
        intended_training_change=dict(warmup_epochs=dict(before=config['warmup_epochs'], after=0)),
        gpu_selection='automatic; require an idle GPU and the configured memory cap plus 2 GiB',
        test_used=False, early_stopping=False)


def verify_prepared(outdir, plan):
    if Path(plan['run']) != outdir or plan['schedule']['warmup_steps'] != 0:
        raise ValueError('Prepared directory or schedule differs from this version')
    for relative, expected in plan['source_sha256'].items():
        if sha(outdir / 'source_snapshot' / relative) != expected:
            raise ValueError(f'Prepared source changed: {relative}')
    if sha(outdir / 'initialization/untrained_shared_seed44.pt') != plan['initialization_sha256']:
        raise ValueError('Prepared step0 initialization changed')


def prepare(outdir, plan):
    if outdir.exists() and any(outdir.iterdir()):
        raise FileExistsError(f'Preserve existing files; choose a new output directory: {outdir}')
    outdir.mkdir(parents=True, exist_ok=True)
    for relative, expected in plan['source_sha256'].items():
        target = outdir / 'source_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
        if sha(target) != expected:
            raise ValueError(f'Source changed during preparation: {relative}')
        target.chmod(0o444)
    initial = outdir / 'initialization/untrained_shared_seed44.pt'
    initial.parent.mkdir()
    shutil.copy2(plan['initialization_source'], initial)
    initial.chmod(0o444)
    verify_prepared(outdir, plan)
    write_json(outdir / 'preparation.json', plan)


def inventory():
    result = subprocess.check_output(['nvidia-smi',
        '--query-gpu=index,uuid,name,memory.total,memory.free',
        '--format=csv,noheader,nounits'], text=True)
    active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid',
        '--format=csv,noheader'], text=True)
    busy = {line.strip() for line in active.splitlines() if line.strip()}
    devices = []
    for line in result.splitlines():
        index, uuid, name, total, free = [part.strip() for part in line.split(',')]
        devices.append(dict(index=int(index), uuid=uuid, name=name,
            total_mib=int(total), free_mib=int(free), idle=uuid not in busy))
    return sorted(devices, key=lambda gpu: (-gpu['free_mib'], gpu['index']))


def lock(path):
    handle = path.open('a+')
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.set_inheritable(handle.fileno(), True)
    return handle


def launch(outdir, plan, resume, gpu_index=None):
    launch_lock = lock(outdir / '.launch.lock')
    verify_prepared(outdir, plan)
    command = list(plan['command'])
    if (outdir / 'completion.json').exists():
        raise ValueError('This experiment already completed')
    if resume:
        checkpoint = outdir / 'last.pt'
        if not checkpoint.is_file():
            raise FileNotFoundError('Resume requires this experiment\'s own last.pt')
        index = command.index('--init-from')
        command[index:index + 2] = ['--resume', str(checkpoint)]
    elif (outdir / 'config.json').exists():
        raise FileExistsError('Training already started; use --resume for this experiment only')
    fraction = plan['recipe']['memory_fraction']
    chosen = None
    gpu_lock = None
    for candidate in inventory():
        if gpu_index is not None and candidate['index'] != gpu_index:
            continue
        required = fraction * candidate['total_mib'] + 2048
        if not candidate['idle'] or candidate['free_mib'] < required:
            continue
        try:
            gpu_lock = lock(EXPERIMENTS / f".dynamic32_no_warmup.{candidate['uuid']}.lock")
        except BlockingIOError:
            continue
        refreshed = next(gpu for gpu in inventory() if gpu['uuid'] == candidate['uuid'])
        if refreshed['idle'] and refreshed['free_mib'] >= required:
            chosen = refreshed
            break
        gpu_lock.close()
        gpu_lock = None
    if chosen is None:
        target = 'the requested GPU' if gpu_index is not None else 'an idle GPU'
        raise RuntimeError(f'Could not use {target} with enough free memory; the prepared version is retained')
    environment = os.environ.copy()
    environment.update(CUDA_VISIBLE_DEVICES=chosen['uuid'], CUDA_DEVICE_ORDER='PCI_BUS_ID',
        OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
        PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
        TORCH_HOME=str(outdir / 'cache/torch'), TORCH_EXTENSIONS_DIR=str(outdir / 'cache/torch_extensions'),
        CUDA_CACHE_PATH=str(outdir / 'cache/cuda'))
    for directory in ['cache/torch', 'cache/torch_extensions', 'cache/cuda']:
        (outdir / directory).mkdir(parents=True, exist_ok=True)
    write_json(outdir / f"launch_{datetime.now().strftime('%Y%m%dT%H%M%S')}.json",
        dict(started_at=now(), pid=os.getpid(), command=command, gpu=chosen, resume=resume,
             warmup_epochs=0, preparation=str(outdir / 'preparation.json')))
    print(json.dumps(dict(status='launching', run=str(outdir), gpu=chosen, resume=resume), ensure_ascii=False), flush=True)
    # Keep both locks across exec; this process becomes the trainer.
    assert launch_lock and gpu_lock
    os.chdir(outdir / 'source_snapshot')
    os.execve(str(PYTHON), command, environment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, help='Independent experiment directory; default is timestamped')
    parser.add_argument('--gpu', type=int, help='Physical GPU index; default selects an idle GPU automatically')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--dry-run', action='store_true', help='Print the recipe; no writes or GPU access')
    modes.add_argument('--prepare-only', action='store_true', help='Freeze sources and step0 weights without launching')
    parser.add_argument('--resume', action='store_true', help='Resume only this no-warmup experiment; requires --outdir')
    args = parser.parse_args()
    if args.gpu is not None and args.gpu < 0:
        parser.error('--gpu must be a nonnegative physical index')
    if args.resume and (args.outdir is None or args.prepare_only):
        parser.error('--resume requires --outdir and cannot be combined with --prepare-only')
    stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%dT%H%M%S')
    outdir = (args.outdir or EXPERIMENTS / f'dynamic32_no_warmup_{stamp}').resolve()
    if outdir == REFERENCE.resolve() or outdir in REFERENCE.resolve().parents or REFERENCE.resolve() in outdir.parents:
        parser.error('Use an independent directory outside the reference experiment')
    manifest = outdir / 'preparation.json'
    if manifest.exists():
        plan = json.loads(manifest.read_text())
        verify_prepared(outdir, plan)
    else:
        if args.resume:
            parser.error('Resume requires an existing preparation.json')
        plan = build_plan(outdir)
    if args.dry_run:
        preview = dict(plan, status='dry_run_no_training', resume=args.resume, requested_gpu=args.gpu)
        if args.resume:
            command = list(plan['command'])
            index = command.index('--init-from')
            command[index:index + 2] = ['--resume', str(outdir / 'last.pt')]
            preview['command'] = command
        print(json.dumps(preview, ensure_ascii=False, indent=2))
        return
    if not manifest.exists():
        prepare(outdir, plan)
    if args.prepare_only:
        print(json.dumps(dict(status='prepared_not_started', run=str(outdir), schedule=plan['schedule']), ensure_ascii=False, indent=2))
        return
    launch(outdir, plan, args.resume, args.gpu)


if __name__ == '__main__':
    main()
