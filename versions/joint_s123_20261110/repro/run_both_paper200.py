#!/usr/bin/env python3
"""Prepare and supervise paired fresh 200-epoch CelebA experiments."""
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
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
STORE = Path('/projects/xts0030/public/cxx/gaussian_mae')
OLD_EXP = STORE/'experiments/intensity_poisson_20261105'
SESSION = STORE/'experiments/paper_recipe_200ep_20261107'
PYTHON = ROOT/'.venv/bin/python'
TOTAL_STEPS = 200 * 5087
SOURCES = ('src/gmae.py', 'src/intensity_gmae.py', 'repro/paper_schedule.py',
           'repro/train_celeba_paper200.py', 'repro/train_intensity_celeba_paper200.py',
           'repro/run_both_paper200.py')


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(f'{path.name}.tmp.{os.getpid()}')
    with temporary.open('w') as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def inventory():
    raw = subprocess.check_output(['nvidia-smi',
        '--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True)
    values = []
    for line in raw.strip().splitlines():
        index, uuid, name, total, free, util = [part.strip() for part in line.split(',')]
        values.append(dict(index=int(index), uuid=uuid, name=name,
                           total_mib=int(total), free_mib=int(free), utilization=int(util)))
    return values


def unlocked(path):
    with Path(path).open('a+') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(handle, fcntl.LOCK_UN)


def prepare():
    import sys
    sys.path.insert(0, str(ROOT))
    import torch
    from src.gmae import GMAE
    from src.intensity_gmae import IntensityGMAE
    from repro.train_celeba_paper200 import MODEL_CONFIG
    if (SESSION/'plan.json').exists():
        raise FileExistsError('An existing experiment plan must not be overwritten or relaunched')
    if (SESSION/'fresh_initialization.pt').exists():
        raise FileExistsError('Existing initialization requires inspection before preparing again')
    gpus = inventory()
    if len(gpus) < 2:
        raise RuntimeError('This paired plan requires two visible GPUs')
    by_index = {g['index']: g for g in gpus}
    receipt = json.loads((STORE/'celeba/download_receipt.json').read_text())
    assert receipt['status'] == 'complete' and receipt['image_count'] == 202599
    assert receipt['all_zip_entry_crcs_verified']
    assert receipt['archive']['md5'] == '00d2c5bc6d35e252742224ab0c1e8fcb'
    assert receipt['official_partition']['md5'] == 'd32c9cbf5e040fd4025c592c306e6668'
    protected = {}
    for directory in (ROOT/'runs/celeba_2ep_seed44_b32_v1',
                      STORE/'runs/celeba_50ep_seed44_b32_v1',
                      STORE/'runs/celeba_75ep_seed44_b32_v1',
                      OLD_EXP/'pilot_2ep_seed44_b32_v1',
                      OLD_EXP/'intensity_50ep_seed44_b32_v1',
                      OLD_EXP/'intensity_75ep_seed44_b32_v1'):
        assert json.loads((directory/'completion.json').read_text())['status'] == 'completed'
        for filename in ('last.pt', 'best.pt', 'completion.json', 'manifest.json',
                         'config.json', 'resume_config.json', 'lineage.json', 'metrics.csv', 'events.jsonl'):
            path = directory/filename
            if path.exists():
                protected[str(path)] = sha(path)
    for filename in ('repro/train_celeba.py', 'repro/train_intensity_celeba.py',
                     'repro/launch_celeba.sh', 'repro/launch_intensity_celeba.sh'):
        protected[str(ROOT/filename)] = sha(ROOT/filename)
    torch.set_num_threads(4)
    torch.manual_seed(44)
    baseline = GMAE(**MODEL_CONFIG)
    snapshot = SESSION/'fresh_initialization.pt'
    torch.save(dict(model=baseline.state_dict(), epoch=0, step=0, seed=44,
                    initialization='random_seed44_untrained'), snapshot)
    snapshot.chmod(0o444)
    torch.manual_seed(44)
    dynamic = IntensityGMAE(**MODEL_CONFIG, intensity_grid=(8, 8),
                           initial_expected_count=512., max_gaussians=1024, fourier_bands=4)
    common = {name: value for name, value in baseline.state_dict().items()
              if name in dynamic.state_dict() and value.shape == dynamic.state_dict()[name].shape}
    missing, unexpected = dynamic.load_state_dict(common, strict=False)
    assert not unexpected
    assert missing and all(name.startswith(('intensity_head.', 'dynamic_query.')) for name in missing)
    assert all(torch.equal(value, dynamic.state_dict()[name]) for name, value in common.items())
    shared_info = dict(status='passed', snapshot=str(snapshot), snapshot_sha256=sha(snapshot),
        trained_steps=0, trained_epochs=0, no_pretrained_data_exposure=True,
        shared_tensor_count=len(common), shared_tensor_elements=sum(v.numel() for v in common.values()),
        all_shared_tensors_equal=True, dynamic_new_tensors=missing,
        baseline_only_tensors=sorted(set(baseline.state_dict())-set(common)),
        optimizer_rng_and_step_not_inherited=True)
    write_json(SESSION/'shared_initialization_verification.json', shared_info)
    del baseline, dynamic
    jobs = []
    definitions = [('baseline', 'train_celeba_paper200.py', by_index[1], .20, ROOT/'runs/.celeba_training.lock'),
                   ('dynamic', 'train_intensity_celeba_paper200.py', by_index[0], .70, OLD_EXP/'.training.lock')]
    for label, runner, gpu, fraction, project_lock in definitions:
        run_dir = SESSION/f'{label}_200ep_seed44_b32'
        if run_dir.exists() and any(run_dir.iterdir()):
            raise FileExistsError(run_dir)
        unlocked(project_lock)
        run_dir.mkdir(exist_ok=True)
        args = ['--image-dir', str(STORE/'celeba/img_align_celeba'),
                '--partition-file', str(STORE/'celeba/list_eval_partition.txt'),
                '--outdir', str(run_dir), '--epochs', '200', '--batch-size', '32',
                '--precision', 'bf16', '--seed', '44', '--val-seed', '1044',
                '--workers', '4', '--threads', '4', '--memory-fraction', str(fraction),
                '--lr', '0.0001', '--warmup-epochs', '20', '--min-lr', '0',
                '--optimizer-betas', '0.9', '0.95', '--weight-decay', '0.05',
                '--val-samples', '256', '--vis-samples', '4', '--val-every', '1000',
                '--save-every', '1000', '--log-every', '100', '--init-from', str(snapshot)]
        if label == 'dynamic':
            args += ['--intensity-grid', '8', '8', '--initial-expected-count', '512',
                     '--max-gaussians', '1024', '--fourier-bands', '4', '--count-cost', '.001',
                     '--reference-budget', '512', '--baseline-decay', '.95']
        jobs.append(dict(label=label, run=str(run_dir), gpu=gpu, memory_fraction=fraction,
            project_lock=str(project_lock), target_epochs=200, target_steps=TOTAL_STEPS,
            command=['flock', '-n', str(project_lock), str(PYTHON), '-u', str(ROOT/'repro'/runner), *args],
            environment=dict(CUDA_VISIBLE_DEVICES=gpu['uuid'], OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                TORCH_HOME=str(ROOT/'.cache/torch'), TORCH_EXTENSIONS_DIR=str(ROOT/'.cache/torch_extensions'),
                PYTHONUNBUFFERED='1')))
    plan = dict(prepared_at=now(), status='prepared', target_epochs=200, target_steps=TOTAL_STEPS,
        jobs=jobs, shared_initialization=shared_info, protected_historical_artifacts=protected,
        source_sha256={name: sha(ROOT/name) for name in SOURCES},
        optimizer=dict(name='AdamW', betas=[.9, .95], weight_decay=.05),
        schedule=dict(kind='linear_warmup_cosine', actual_peak_lr=1e-4, min_lr=0,
            warmup_epochs=20, decay_epochs=180, steps_per_epoch=5087, batch_scaling=False),
        early_stopping=dict(enabled=False, reason='User requested complete 200 epochs; validation MSE selects best'),
        scope='Fresh paired CelebA adaptation of paper optimization settings; not full ImageNet reproduction',
        gpu_inventory_at_preparation=gpus)
    write_json(SESSION/'plan.json', plan)
    print(json.dumps(dict(status='prepared', plan=str(SESSION/'plan.json'), shared=shared_info), ensure_ascii=False))


def run():
    lock = (SESSION/'.controller.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (SESSION/'controller_started.json').exists():
        raise RuntimeError('Experiment already launched; inspect trainers and locks before recovery')
    plan = json.loads((SESSION/'plan.json').read_text())
    checks = json.loads((SESSION/'preflight.json').read_text())
    assert checks['status'] == 'passed' and checks['real_gpu_training_verified']
    for path, wanted in plan['source_sha256'].items():
        if sha(ROOT/path) != wanted:
            raise ValueError(f'Source changed after preparation: {path}')
    assert sha(plan['shared_initialization']['snapshot']) == plan['shared_initialization']['snapshot_sha256']
    for job in plan['jobs']:
        if (Path(job['run'])/'config.json').exists():
            raise FileExistsError(f'Existing trainer artifacts: {job["run"]}')
    write_json(SESSION/'controller_started.json', dict(started_at=now(), pid=os.getpid()))
    children, handles, states = {}, {}, {}
    while True:
        gpus = {gpu['uuid']: gpu for gpu in inventory()}
        for job in plan['jobs']:
            label, directory = job['label'], Path(job['run'])
            if label not in children:
                gpu = gpus.get(job['gpu']['uuid'])
                required = int(job['gpu']['total_mib'] * job['memory_fraction']) + 2048
                if gpu is None or gpu['free_mib'] < required:
                    states[label] = dict(phase='waiting_for_resources', run=str(directory), required_mib=required)
                    continue
                try:
                    unlocked(job['project_lock'])
                    unlocked(directory/'.run.lock')
                except BlockingIOError:
                    states[label] = dict(phase='waiting_for_training_lock', run=str(directory))
                    continue
                environment = os.environ.copy()
                environment.update(job['environment'])
                handle = (directory/'train.log').open('a', buffering=1)
                child = subprocess.Popen(job['command'], cwd=ROOT, env=environment,
                    stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT)
                children[label], handles[label] = child, handle
                write_json(directory/'launch.json', dict(launched_at=now(), pid=child.pid,
                    controller_pid=os.getpid(), gpu=job['gpu'], command=job['command'],
                    environment=job['environment'], fresh_from_epoch=0, target_epochs=200))
            child = children[label]
            code = child.poll()
            if code is None:
                progress_path = directory/'progress.json'
                progress = json.loads(progress_path.read_text()) if progress_path.exists() else None
                states[label] = dict(phase='running' if progress else 'starting', pid=child.pid,
                    run=str(directory), gpu=job['gpu'], progress=progress)
            elif states.get(label, {}).get('phase') not in ('complete', 'failed'):
                handles[label].close()
                try:
                    receipt = json.loads((directory/'completion.json').read_text())
                    assert code == 0 and receipt['status'] == 'completed'
                    assert receipt['full_epochs_completed'] == receipt['requested_epochs'] == 200
                    assert receipt['step'] == TOTAL_STEPS and receipt['next_batch'] == 0
                    assert receipt['max_steps'] is None and receipt['train_limit'] is None
                    assert sha(directory/'last.pt') == receipt['checkpoint_sha256']
                    assert (directory/'best.pt').is_file()
                    states[label] = dict(phase='complete', run=str(directory), exit_code=code, receipt=receipt)
                except Exception as error:
                    states[label] = dict(phase='failed', run=str(directory), exit_code=code, error=repr(error))
        phases = [states.get(job['label'], {}).get('phase') for job in plan['jobs']]
        terminal = all(phase in ('complete', 'failed') for phase in phases)
        failed = 'failed' in phases
        phase = ('failed' if failed else 'complete') if terminal else ('running_with_failure' if failed else 'running')
        state = dict(updated_at=now(), controller_pid=os.getpid(), phase=phase,
                     completed=terminal and not failed, jobs=states)
        if terminal:
            preservation = {path: sha(path) == wanted for path, wanted in plan['protected_historical_artifacts'].items()}
            state['protected_historical_artifacts_unchanged'] = all(preservation.values())
            state['preservation_checks'] = preservation
            if not all(preservation.values()):
                state.update(phase='failed', completed=False)
            write_json(SESSION/('completion.json' if state['completed'] else 'failure.json'), state)
        write_json(SESSION/'status.json', state)
        if terminal:
            return
        time.sleep(15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--run', action='store_true')
    args = parser.parse_args()
    SESSION.mkdir(parents=True, exist_ok=True)
    prepare() if args.prepare else run()


if __name__ == '__main__':
    main()
