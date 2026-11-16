#!/usr/bin/env python3
"""Continue the isolated intensity model to 50 epochs and compare frozen weights.

Training retains the pilot's exact source, optimizer, RNG and batch recipe.
The final comparison uses the frozen two-epoch baseline and is exploratory:
the models have unequal training exposure and are not a matched ablation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
TARGET_EPOCHS = 50
TARGET_STEPS = 254350  # 50 * ceil(162770 / 32)
BOUNDARY = ("Exploratory 50-epoch intensity model versus frozen two-epoch baseline; "
            "unequal training exposure and fresh pilot optimization, not a matched ablation or an efficacy claim")


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, payload):
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with temporary.open('w') as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def write_state(path, **fields):
    atomic_json(path, dict(updated_at=now(), controller_pid=os.getpid(), **fields))


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def complete_receipt(path):
    if not path.exists():
        return None
    receipt = json.loads(path.read_text())
    if (receipt.get('status') == 'completed'
            and receipt.get('variant') == 'intensity_poisson_dynamic_queries_v1'
            and receipt.get('execution_kind') == 'full_selected_training'
            and receipt.get('full_epochs_completed') == TARGET_EPOCHS
            and receipt.get('requested_epochs') == TARGET_EPOCHS
            and receipt.get('step') == TARGET_STEPS
            and receipt.get('next_batch') == 0
            and receipt.get('max_steps') is None and receipt.get('train_limit') is None):
        return receipt
    return None


def process_identity(pid, run):
    """Check PID identity without signaling, importing CUDA or touching its files."""
    try:
        proc = Path('/proc') / str(pid)
        arguments = proc.joinpath('cmdline').read_bytes().split(b'\0')
        arguments = [item.decode(errors='replace') for item in arguments if item]
        if not any(item.endswith('/train_intensity_celeba.py') or item == 'repro/train_intensity_celeba.py'
                   for item in arguments):
            return None
        index = arguments.index('--outdir')
        if Path(arguments[index + 1]).resolve() != run:
            return None
        # Linux field 22, after the possibly spaced parenthesized process name.
        start_ticks = proc.joinpath('stat').read_text().rsplit(')', 1)[1].split()[19]
        return dict(pid=pid, start_ticks=start_ticks)
    except (OSError, ValueError, IndexError):
        return None


def existing_trainer(run):
    try:
        record = (run / '.run.lock').read_text()
    except OSError:
        return None
    match = re.search(r'\bpid=(\d+)\b', record)
    return process_identity(int(match.group(1)), run) if match else None


def freeze_checkpoint(source, destination, expected_hash):
    if sha256(source) != expected_hash:
        raise ValueError('Final checkpoint SHA differs from the completed training receipt')
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256(destination) != expected_hash:
            raise ValueError(f'Existing frozen snapshot has a different SHA: {destination}')
        return
    temporary = destination.with_name(f'{destination.name}.tmp.{os.getpid()}')
    shutil.copy2(source, temporary)
    if sha256(temporary) != expected_hash or sha256(source) != expected_hash:
        temporary.unlink(missing_ok=True)
        raise ValueError('Final checkpoint changed while snapshotting')
    os.replace(temporary, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment-root', type=Path, default=Path(
        '/projects/xts0030/public/cxx/gaussian_mae/experiments/intensity_poisson_20261105'))
    parser.add_argument('--gpu', default='0')
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('training_args', nargs=argparse.REMAINDER,
                        help='Optional launcher overrides after --; completion still requires the full 50-epoch recipe')
    args = parser.parse_args()
    experiment = args.experiment_root.resolve()
    experiment.mkdir(parents=True, exist_ok=True)
    run = (args.run_dir or experiment / 'intensity_50ep_seed44_b32_v1').resolve()
    state = experiment / 'controller_50ep.json'
    lock = (experiment / '.controller_50ep.lock').open('a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Another 50-epoch intensity controller already owns this experiment')
    env = os.environ.copy()
    env.update(GMAE_INTENSITY_ROOT=str(experiment), GMAE_INTENSITY_RUN_DIR=str(run),
               GMAE_INTENSITY_GPU=args.gpu)
    overrides = args.training_args[1:] if args.training_args[:1] == ['--'] else args.training_args
    command = ['bash', str(ROOT / 'repro/continue_intensity_50ep.sh'), *overrides]
    try:
        if not (run / 'last.pt').is_file():
            raise FileNotFoundError(f'Prepare the independent continuation checkpoint first: {run / "last.pt"}')
        completed = run / 'completion.json'
        receipt = complete_receipt(completed)
        active = existing_trainer(run)
        if active:
            write_state(state, phase='training', adopted_existing_trainer=True,
                        training_process=active, run=str(run), gpu=args.gpu)
            last_report = time.monotonic()
            while process_identity(active['pid'], run) == active:
                time.sleep(5)
                if time.monotonic() - last_report > 30:
                    write_state(state, phase='training', adopted_existing_trainer=True,
                                training_process=active, run=str(run), gpu=args.gpu)
                    last_report = time.monotonic()
            receipt = complete_receipt(completed)
            if receipt is None:
                raise RuntimeError('Adopted trainer exited without completing 50 epochs; inspect its failure receipt before restarting')
        elif receipt is None:
            with (run / 'train.log').open('a') as handle:
                child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
                write_state(state, phase='training', training_pid=child.pid, command=command,
                            run=str(run), gpu=args.gpu, target_epochs=TARGET_EPOCHS, target_steps=TARGET_STEPS)
                code = child.wait()
            if code:
                raise RuntimeError(f'Intensity continuation exited with code {code}')
            receipt = complete_receipt(completed)
        if receipt is None:
            raise RuntimeError('A completed 50-epoch / 254350-step training receipt is required')
        snapshot = experiment / 'snapshots' / f"dynamic_50ep_step{receipt['step']:08d}.pt"
        freeze_checkpoint(run / 'last.pt', snapshot, receipt['checkpoint_sha256'])
        data = Path(env.get('GMAE_DATA_DIR', '/projects/xts0030/public/cxx/gaussian_mae/celeba'))
        baseline = experiment / 'parent/baseline_2ep_last.pt'
        baseline_hash = sha256(baseline)
        comparison_directory = experiment / 'comparison_50ep_final'
        compare = [sys.executable, '-u', str(ROOT / 'repro/compare_intensity_celeba.py'),
            '--baseline', str(baseline), '--dynamic', str(snapshot), '--outdir', str(comparison_directory),
            '--image-dir', str(data / 'img_align_celeba'), '--partition-file', str(data / 'list_eval_partition.txt'),
            '--val-samples', '256', '--batch-size', '32', '--val-seed', '1044', '--precision', 'bf16',
            '--memory-fraction', '0.70']
        write_state(state, phase='final_comparison', command=compare, run=str(run), gpu=args.gpu,
                    snapshot=str(snapshot), snapshot_sha256=receipt['checkpoint_sha256'], comparison_boundary=BOUNDARY)
        env['CUDA_VISIBLE_DEVICES'] = args.gpu
        with (experiment / 'comparison_50ep_final.log').open('a') as handle:
            subprocess.run(compare, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)
        result_path = comparison_directory / 'comparison.json'
        result = json.loads(result_path.read_text())
        if (result.get('samples') != 256 or not result.get('same_images') or not result.get('same_masks')
                or result.get('dynamic_step') != TARGET_STEPS
                or result.get('dynamic_sha256') != receipt['checkpoint_sha256']
                or result.get('baseline_sha256') != baseline_hash):
            raise ValueError('Final comparison lacks the required matched images/masks or frozen checkpoint identities')
        result.update(boundary=BOUNDARY, dynamic_full_epochs=TARGET_EPOCHS, baseline_full_epochs=2,
                      matched_training=False, controller_source_sha256=sha256(Path(__file__).resolve()))
        atomic_json(result_path, result)
        write_state(state, phase='complete', completed=True, finished_at=now(), run=str(run),
                    snapshot=str(snapshot), snapshot_sha256=receipt['checkpoint_sha256'], comparison=result)
    except BaseException as error:
        write_state(state, phase='failed', completed=False, run=str(run), error_type=type(error).__name__,
                    error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    main()
