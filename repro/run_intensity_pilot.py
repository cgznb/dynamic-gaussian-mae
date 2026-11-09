#!/usr/bin/env python3
"""Finish the isolated two-epoch pilot, then compare its immutable final model."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def write_state(path, **fields):
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(dict(updated_at=now(), controller_pid=os.getpid(), **fields), indent=2) + '\n')
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-root', type=Path, default=Path(
        '/projects/xts0030/public/cxx/gaussian_mae/experiments/intensity_poisson_20261105'))
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()
    experiment = args.experiment_root.resolve()
    experiment.mkdir(parents=True, exist_ok=True)
    run = experiment / 'pilot_2ep_seed44_b32_v1'
    state = experiment / 'pilot_controller.json'
    lock = (experiment / '.controller.lock').open('a+')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    env = os.environ.copy()
    env.update(GMAE_INTENSITY_ROOT=str(experiment), GMAE_INTENSITY_RUN_DIR=str(run),
               GMAE_INTENSITY_GPU=args.gpu)
    command = ['bash', str(ROOT / 'repro/launch_intensity_celeba.sh'), '--log-every', '50']
    try:
        completed = run / 'completion.json'
        receipt = json.loads(completed.read_text()) if completed.exists() else {}
        if receipt.get('execution_kind') != 'full_selected_training' or receipt.get('full_epochs_completed') != 2:
            with (run / 'train.log').open('a') as handle:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
                write_state(state, phase='training', training_pid=child.pid, command=command,
                            run=str(run), gpu=args.gpu)
                code = child.wait()
            if code:
                raise RuntimeError(f'Intensity training exited with code {code}')
        receipt = json.loads(completed.read_text())
        if receipt.get('status') != 'completed' or receipt.get('full_epochs_completed') != 2:
            raise RuntimeError('Two full epochs did not complete')
        snapshot = experiment / 'snapshots' / f"dynamic_step{receipt['step']:08d}.pt"
        snapshot.parent.mkdir(exist_ok=True)
        if not snapshot.exists():
            temporary = snapshot.with_suffix('.tmp.pt')
            shutil.copy2(run / 'last.pt', temporary)
            os.replace(temporary, snapshot)
        data = Path(env.get('GMAE_DATA_DIR', '/projects/xts0030/public/cxx/gaussian_mae/celeba'))
        compare = [sys.executable, '-u', str(ROOT / 'repro/compare_intensity_celeba.py'),
            '--baseline', str(experiment / 'parent/baseline_2ep_last.pt'),
            '--dynamic', str(snapshot), '--outdir', str(experiment / 'comparison_final'),
            '--image-dir', str(data / 'img_align_celeba'),
            '--partition-file', str(data / 'list_eval_partition.txt'),
            '--val-samples', '256', '--batch-size', '32']
        write_state(state, phase='final_comparison', command=compare, gpu=args.gpu)
        env['CUDA_VISIBLE_DEVICES'] = args.gpu
        with (experiment / 'comparison_final.log').open('a') as handle:
            subprocess.run(compare, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)
        result = json.loads((experiment / 'comparison_final/comparison.json').read_text())
        write_state(state, phase='complete', completed=True, finished_at=now(),
                    run=str(run), comparison=result)
    except BaseException as error:
        write_state(state, phase='failed', completed=False, error_type=type(error).__name__,
                    error=str(error), traceback=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()
