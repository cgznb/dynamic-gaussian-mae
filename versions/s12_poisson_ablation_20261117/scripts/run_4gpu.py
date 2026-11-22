#!/usr/bin/env python3
"""Four independent dynamic-count and fixed-count continuous-density runs.

All four devices must pass real CUDA and real-data probes before any formal run
starts. The controller owns the GPU locks through every phase. No DDP is used.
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

from launch_s12_reparam import ROOT, STORE, import_receipt, inventory

DEFAULT_OUTDIR = STORE / 's12_poisson_ablation_4gpu_20261117'
DATA = STORE.parent / 'celeba'
EXPERIMENTS = (('transport_cost001', '0.001'), ('transport_cost0', '0'),
               ('transport_fixed512', '0'), ('density_score_fixed512', '0'))
SETTINGS = {
    'transport_cost001': ('transport_score', None),
    'transport_cost0': ('transport_score', None),
    'transport_fixed512': ('transport_score', 512),
    'density_score_fixed512': ('density_score', 512),
}


def variant(row):
    suffix = f"_fixed_total{row['fixed_gaussians']}" if row['fixed_gaussians'] is not None else ''
    return f"spatial_dual_ca_{row['poisson_mode']}{suffix}_v1"



def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024*1024), b''):
            result.update(chunk)
    return result.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    with temporary.open('w') as handle:
        json.dump(value, handle, indent=2)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def training_command(args, name, cost, phase, resume=False):
    outdir = args.outdir / name / ('probe' if phase == 'probe' else 'joint_s12')
    mode, fixed = SETTINGS[name]
    command = [sys.executable, '-u', str(ROOT / 'training/train_dynamic.py'),
        '--image-dir', str(args.image_dir), '--partition-file', str(args.partition_file),
        '--outdir', str(outdir), '--model-stage', 'dual_ca', '--joint-s12-from-scratch',
        '--poisson-mode', mode, '--device', 'cuda:0',
        '--epochs', '200', '--batch-size', '16', '--gradient-accumulation', '2',
        '--precision', 'bf16', '--memory-fraction', '0.75', '--workers', '4', '--threads', '4',
        '--warmup-epochs', '0', '--lr', '1e-4', '--min-lr', '1e-4',
        '--optimizer-betas', '0.9', '0.95', '--weight-decay', '0.05',
        '--early-stop-patience', '10', '--early-stop-min-delta', '0',
        '--intensity-grid', '8', '8', '--initial-expected-count', '512', '--max-gaussians', '1024',
        '--count-cost', cost, '--reference-budget', '512', '--baseline-decay', '0.95',
        '--seed', '44', '--val-seed', '1044', '--val-samples', '8' if phase == 'probe' else '256',
        '--vis-samples', '4', '--val-every', '1000', '--save-every', '500', '--log-every', '20',
        '--density-bandwidth-cells', '0.65', '--density-uniform-mix', '0.001',
        '--inverse-cdf-iterations', '32', '--eval-position-seed', '2044',
        '--val-random-draws', '1', '--sampling-gradient-every', '1000']
    if fixed is not None:
        command += ['--fixed-gaussians', str(fixed)]
    if phase == 'probe':
        command += ['--train-limit', '64', '--max-steps', '2']
    if resume:
        command += ['--resume', str(outdir / 'last.pt')]
    return command


def build_plan(args):
    paths = import_receipt()
    for path in (args.image_dir, args.partition_file):
        if not path.exists():
            raise ValueError(f'Missing data path: {path}')
    training_hashes = {name: digest(ROOT/name) for name in paths.pop('source_files')}
    hashes = dict(training_hashes)
    for name in ('launch_4gpu.sh', 'scripts/run_4gpu.py', 'scripts/check_transport_cuda.py',
                 'scripts/launch_s12_reparam.py'):
        hashes[name] = digest(ROOT/name)
    devices = inventory()
    selected = []
    for selector in args.gpus:
        matching = [row for row in devices if selector in (str(row['index']), row['uuid'])]
        if len(matching) != 1:
            raise ValueError(f'Four distinct GPUs are required; selector {selector} is unavailable. Visible physical indices: {[r["index"] for r in devices]}')
        selected.append(matching[0])
    if len(selected) != 4 or len({row['uuid'] for row in selected}) != 4:
        raise ValueError('The four runs require four distinct GPUs')
    runs = []
    for (name, cost), gpu in zip(EXPERIMENTS, selected):
        mode, fixed = SETTINGS[name]
        fixed_flags = ['--fixed-gaussians', str(fixed)] if fixed is not None else []
        runs.append(dict(name=name, count_cost=float(cost), poisson_mode=mode, fixed_gaussians=fixed,
            gpu=dict(index=gpu['index'], uuid=gpu['uuid']),
            training_source_sha256=training_hashes,
            cuda_command=[sys.executable, str(ROOT/'scripts/check_transport_cuda.py'),
                '--output', str(args.outdir/name/'cuda_checks.json'), '--precision', 'both',
                '--capacity-batch-size', '16', '--max-gaussians', '1024',
                '--poisson-mode', mode, '--count-cost', cost, *fixed_flags],
            probe_command=training_command(args,name,cost,'probe'),
            training_command=training_command(args,name,cost,'training')))
    plan = dict(format_version=1, source_root=str(ROOT), python=sys.executable,
        imports=paths, source_sha256=hashes, output_root=str(args.outdir),
        image_dir=str(args.image_dir), partition_file=str(args.partition_file),
        partition_sha256=digest(args.partition_file), runs=runs,
        protocol=dict(independent_runs=True, ddp=False, epochs=200, early_stop_patience=10,
            physical_batch_per_gpu=16, gradient_accumulation=2, effective_batch_per_run=32,
            precision='bf16', lr=1e-4, seed=44, initialization='random_joint_s12',
            required_phases=['cuda', 'probe', 'training']))
    return plan, selected


def phase_verified(outdir, row, phase):
    base = outdir/row['name']
    path = base/'cuda_checks.json' if phase == 'cuda' else base/('probe' if phase == 'probe' else 'joint_s12')/'completion.json'
    if not path.exists():
        return False
    receipt = json.loads(path.read_text())
    if phase == 'cuda':
        return (receipt.get('status') == 'passed_real_cuda_checks'
                and receipt.get('gpu_uuid') == row['gpu']['uuid']
                and receipt.get('source_root') == str(ROOT)
                and receipt.get('poisson_mode') == row['poisson_mode']
                and receipt.get('fixed_gaussians') == row['fixed_gaussians']
                and receipt.get('count_cost') == row['count_cost']
                and receipt.get('source_sha256') == row['training_source_sha256']
                and {(x['precision'],x['kind']) for x in receipt.get('checks',[])} == {
                    ('fp32','three_update_smoke'),('bf16','three_update_smoke'),
                    ('fp32','fixed_K_capacity' if row['fixed_gaussians'] is not None else 'forced_maximum_K_capacity'),
                    ('bf16','fixed_K_capacity' if row['fixed_gaussians'] is not None else 'forced_maximum_K_capacity')}
                and all(x['batch']==16 and x['maximum']==1024
                        and x['counts']==[row['fixed_gaussians'] or 1024]*16
                        for x in receipt.get('checks',[]) if x['kind'].endswith('_capacity')))
    expected_kind = 'bounded_training_probe' if phase == 'probe' else 'full_selected_training'
    if (receipt.get('status') != 'completed' or receipt.get('execution_kind') != expected_kind
            or receipt.get('variant') != variant(row)):
        return False
    if phase == 'probe' and receipt.get('step') != 2:
        return False
    config = json.loads((path.parent/'config.json').read_text())
    expected = dict(poisson_mode=row['poisson_mode'],model_stage='dual_ca',joint_s12_from_scratch=True,
        fixed_gaussians=row['fixed_gaussians'],count_cost=row['count_cost'],seed=44,batch_size=16,gradient_accumulation=2,
        precision='bf16',epochs=200,early_stop_patience=10,lr=1e-4,min_lr=1e-4,warmup_epochs=0,
        max_gaussians=1024,initial_expected_count=512,val_samples=8 if phase=='probe' else 256,
        train_limit=64 if phase=='probe' else None,max_steps=2 if phase=='probe' else None)
    if any(config.get(key)!=value for key,value in expected.items()):
        return False
    if (config.get('source_sha256') != row['training_source_sha256']
            or receipt.get('source_sha256') != row['training_source_sha256']):
        return False
    checkpoint = path.parent/'last.pt'
    return checkpoint.is_file() and digest(checkpoint) == receipt.get('checkpoint_sha256')


def execute(args, plan):
    # Parent retains all locks until every owned child has stopped.
    locks = []
    children = []
    state = dict(status='running', started_at=now(), controller_pid=os.getpid(),
                 phase='admission', runs={}, formal_training_started=False)
    stop = [False]
    def on_signal(signum, frame):
        stop[0] = True
        for child in children:
            if child.poll() is None:
                child.send_signal(signal.SIGTERM)
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    try:
        STORE.mkdir(parents=True, exist_ok=True)
        for row in sorted(plan['runs'], key=lambda r:r['gpu']['uuid']):
            for prefix in ('.spatial_fixed_lr_', '.spatial_two_gpu_', '.s12_reparam_'):
                lock = (STORE/f"{prefix}{row['gpu']['uuid']}.lock").open('a+')
                fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
                locks.append(lock)
        available = {row['uuid']:row for row in inventory()}
        if any(not available[row['gpu']['uuid']]['idle'] for row in plan['runs']):
            raise RuntimeError('All four selected GPUs must be idle; no child was launched')
        for phase in ('cuda', 'probe', 'training'):
            if stop[0]:
                raise InterruptedError('controller interrupted')
            if any(digest(ROOT/name)!=value for name,value in plan['source_sha256'].items()):
                raise RuntimeError('Source files changed after plan creation; refusing the next phase')
            print(json.dumps(dict(phase=phase,status='starting',time=now())),flush=True)
            state.update(phase=phase, updated_at=now(), runs={})
            children.clear()
            logs = []
            try:
                for row in plan['runs']:
                    name = row['name']
                    if phase_verified(args.outdir,row,phase):
                        state['runs'][name] = dict(status='verified_complete')
                        continue
                    base = args.outdir/name
                    base.mkdir(exist_ok=True)
                    command = list(row[phase+'_command'])
                    if phase in ('probe','training'):
                        run_dir = base/('probe' if phase=='probe' else 'joint_s12')
                        if (run_dir/'last.pt').exists():
                            command += ['--resume',str(run_dir/'last.pt')]
                        elif (run_dir/'config.json').exists():
                            raise RuntimeError(f'Run has no resumable checkpoint: {run_dir}')
                    elif (base/'cuda_checks.json').exists():
                        raise RuntimeError(f'CUDA receipt failed verification: {base}')
                    log = (base/f'{phase}.log').open('a',buffering=1)
                    logs.append(log)
                    env = dict(os.environ,CUDA_VISIBLE_DEVICES=row['gpu']['uuid'],
                               OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
                    child = subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                    children.append(child)
                    if phase == 'training':
                        state['formal_training_started'] = True
                    state['runs'][name] = dict(status='running',pid=child.pid,gpu=row['gpu'],
                        count_cost=row['count_cost'],poisson_mode=row['poisson_mode'],fixed_gaussians=row['fixed_gaussians'],
                        command=command,log=str(base/f'{phase}.log'))
                atomic_json(args.outdir/'suite_status.json',state)
                while any(child.poll() is None for child in children):
                    if stop[0]:
                        on_signal(signal.SIGTERM,None)
                    time.sleep(1)
                if stop[0]:
                    raise InterruptedError('controller interrupted; resume uses each last.pt')
                if any(child.returncode != 0 for child in children):
                    raise RuntimeError(f'{phase} child failed; inspect per-run logs')
                if not all(phase_verified(args.outdir,row,phase) for row in plan['runs']):
                    raise RuntimeError(f'{phase} did not produce verified completion receipts')
                state.update(updated_at=now(),runs={row['name']:dict(status='verified_complete') for row in plan['runs']})
                atomic_json(args.outdir/'suite_status.json',state)
                print(json.dumps(dict(phase=phase,status='verified_complete',time=now())),flush=True)
            finally:
                for child in children:
                    if child.poll() is None:
                        child.terminate()
                for child in children:
                    child.wait()
                for log in logs:
                    log.close()
        state.update(status='completed',finished_at=now(),phase='training',formal_training_started=True)
        atomic_json(args.outdir/'completion.json',state)
        atomic_json(args.outdir/'suite_status.json',state)
        print(json.dumps(state,indent=2),flush=True)
    except BaseException as error:
        state.update(status='failed',error=str(error),updated_at=now())
        atomic_json(args.outdir/'suite_status.json',state)
        raise
    finally:
        for lock in locks:
            lock.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--check-only',action='store_true')
    modes.add_argument('--status',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--gpus',nargs=4,default=['0','1','2','3'])
    parser.add_argument('--outdir',type=Path,default=DEFAULT_OUTDIR)
    parser.add_argument('--image-dir',type=Path,default=DATA/'img_align_celeba')
    parser.add_argument('--partition-file',type=Path,default=DATA/'list_eval_partition.txt')
    args=parser.parse_args()
    args.outdir=args.outdir.resolve()
    args.image_dir=args.image_dir.resolve()
    args.partition_file=args.partition_file.resolve()
    if args.status:
        path=args.outdir/'suite_status.json'
        state=json.loads(path.read_text()) if path.exists() else dict(status='not_started',outdir=str(args.outdir))
        state['training_progress']={}
        for name,_ in EXPERIMENTS:
            progress=args.outdir/name/'joint_s12/progress.json'
            if progress.exists():state['training_progress'][name]=json.loads(progress.read_text())
        print(json.dumps(state,indent=2))
        return
    plan,devices=build_plan(args)
    if args.check_only:
        print(json.dumps(dict(status='preflight_passed_no_training_started',plan=plan,
            gpu_inventory=devices,all_four_gpus_idle=all(row['idle'] for row in devices),
            formal_training_started=False,cuda_check_started=False),indent=2))
        return
    if not all(row['idle'] for row in devices):
        raise SystemExit('All four selected GPUs must be idle; existing jobs were left running.')
    if args.resume:
        recorded=json.loads((args.outdir/'plan.json').read_text())
        if recorded != plan:
            raise SystemExit('Resume requires unchanged source, recipe, data paths and GPU UUID bindings.')
    else:
        args.outdir.mkdir(parents=True,exist_ok=False)
    with (args.outdir/'.suite.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not args.resume:
            atomic_json(args.outdir/'plan.json',plan)
        print(json.dumps(dict(status='admitted',outdir=str(args.outdir),
            stages=['CUDA checks on all four GPUs','real-data probes for all four arms','four independent training runs']),indent=2),flush=True)
        execute(args,plan)


if __name__=='__main__':main()
