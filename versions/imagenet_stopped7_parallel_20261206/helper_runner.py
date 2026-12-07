#!/usr/bin/env python3
"""Second four-GPU allocation for three existing, frozen ImageNet probes.

Only scheduler state and fresh GPU smoke output live under the helper root.
The original trainer and model snapshots are immutable.  Formal outputs keep
their existing locations; the separately installed torchrun gate serializes
the helper and original job before either can start the same model.
"""
from __future__ import annotations

import argparse
import errno
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone

SUITE = Path('/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_stopped7_downstream_20261205')
MODEL_IDS = ('s1_head', 's3_head', 's3_fixed')
HELPER = SUITE / 'parallel_split_20261206'
STOP = threading.Event()
MUTEX = threading.Lock()
CHILDREN: dict[str, subprocess.Popen] = {}
STATE = {'phase': 'initializing', 'active_model': None}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.{threading.get_ident()}.tmp')
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    os.replace(temp, path)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Cannot load required implementation: {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def require_deployed_gate(suite=SUITE):
    gate_file = suite / 'runtime/parallel_gate.py'
    startup_file = suite / 'runtime/python_deps/sitecustomize.py'
    plan_file = suite / 'parallel_split_20261206/gate_plan.json'
    for path in (gate_file, startup_file, plan_file):
        if not path.is_file():
            raise RuntimeError(f'Scheduling gate is not deployed: {path}')
    gate = load_module('gmae_helper_parallel_gate_validator', gate_file)
    plan = gate.validate_plan(suite, plan_file)
    if plan['enabled'] is not True or tuple(plan['models']) != MODEL_IDS:
        raise RuntimeError('Helper model ownership differs from the enabled gate plan')
    loaded = sys.modules.get('sitecustomize')
    if loaded is None or Path(loaded.__file__).resolve() != startup_file.resolve():
        raise RuntimeError('This Python did not load the required scheduling sitecustomize')
    search_path = os.environ.get('PYTHONPATH', '').split(os.pathsep)
    if not search_path or Path(search_path[0]).resolve() != startup_file.parent.resolve():
        raise RuntimeError('Future torchrun processes must load the gate from the first PYTHONPATH entry')
    return {'plan_path': str(plan_file), 'plan_sha256': sha256(plan_file),
            'gate_sha256': sha256(gate_file), 'sitecustomize_sha256': sha256(startup_file),
            'models': list(MODEL_IDS)}


def cross_node_probe(helper=HELPER, *, timeout=180.0, max_arm_age=600.0):
    """Prove that this new allocation sees the root's shared mkdir lock."""
    probe = helper / 'cross_node_probe'
    armed_path = probe / 'armed.json'
    armed = json.loads(armed_path.read_text())
    attempt = armed.get('attempt_id')
    if not isinstance(attempt, str) or not attempt or len(attempt) > 200:
        raise RuntimeError('Cross-node probe is missing an attempt identity')
    armed_at = datetime.fromisoformat(armed['armed_at'])
    if armed_at.tzinfo is None:
        raise RuntimeError('Cross-node probe arming timestamp must include timezone')
    age = (datetime.now(timezone.utc) - armed_at).total_seconds()
    if not -30 <= age <= max_arm_age:
        raise RuntimeError(f'Cross-node probe is stale or in the future: age={age:.1f}s')
    lock_path = helper / 'locks/cross_node_probe.lockdir'
    # Parent prepares the lock and armed receipt before submitting this allocation.
    if not lock_path.is_dir():
        raise RuntimeError('Cross-node probe lock was not prepared')
    identity = {'attempt_id': attempt, 'hostname': socket.gethostname(), 'pid': os.getpid(),
                'armed_at': armed['armed_at'], 'lock_path': str(lock_path)}
    try:
        lock_path.mkdir()
    except FileExistsError:
        pass
    else:
        # Root must create the directory first.  If the helper can create it,
        # the shared filesystem is not providing a usable cross-container gate.
        lock_path.rmdir()
        raise RuntimeError('Cross-node mkdir probe did not block: root lock absent or mount is not shared')
    write_json(probe / 'remote_saw_blocked.json', {**identity, 'observed_at': now(), 'status': 'blocked_as_expected'})
    deadline = time.monotonic() + timeout
    while not STOP.is_set():
        # An arming rewrite must never release a different attempt by mistake.
        if json.loads(armed_path.read_text()).get('attempt_id') != attempt:
            raise RuntimeError('Cross-node probe attempt changed during handshake')
        try:
            lock_path.mkdir()
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError('Root did not release the cross-node probe within the handshake deadline')
            STOP.wait(0.2)
            continue
        result = {**identity, 'completed_at': now(), 'status': 'passed',
                  'checks': ['remote_observed_existing_mkdir_lock', 'remote_acquired_after_root_release']}
        write_json(probe / 'passed.json', result)
        lock_path.rmdir()
        return result
    raise RuntimeError('Cross-node probe interrupted')


def set_phase(phase, model=None):
    with MUTEX:
        STATE.update(phase=phase, active_model=model)


def heartbeat():
    while not STOP.wait(30):
        with MUTEX:
            payload = {**STATE, 'active_processes': {k: p.pid for k, p in CHILDREN.items()}}
        payload.update(status='running', updated_at=now(), role='helper', model_ids=list(MODEL_IDS))
        write_json(HELPER / 'progress.json', payload)
        print(json.dumps({'event': 'heartbeat', **payload}), flush=True)


def stop_children(signum=None, frame=None):
    STOP.set()
    with MUTEX:
        processes = list(CHILDREN.values())
    for process in processes:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    if signum:
        raise SystemExit(128 + signum)


def reap_children():
    with MUTEX:
        processes = list(CHILDREN.values())
    for process in processes:
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=10)


def trainer_command(model_id, *, smoke=False):
    output = HELPER / 'smoke_results' if smoke else SUITE / 'results'
    command = [sys.executable, '-u', '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=4',
               str(SUITE / 'source/linprobe/train_imagenet_linear_probe_ddp.py'),
               '--manifest', str(SUITE / 'inputs/manifest.json'), '--model-id', model_id,
               '--output-root', str(output), '--batch-size', '512', '--feature-accumulation-steps', '2',
               '--epochs', '90', '--auto-resume']
    return command + (['--smoke-test'] if smoke else [])


def run_child(key, command):
    if STOP.is_set():
        raise RuntimeError('Helper interrupted before child launch')
    log_path = HELPER / 'logs' / (key + '.log')
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started_at = now()
    print(json.dumps({'event': 'starting', 'key': key, 'time': started_at, 'log': str(log_path)}), flush=True)
    with log_path.open('a', buffering=1) as log:
        log.write(json.dumps({'started_at': started_at, 'command': command}) + '\n')
        process = subprocess.Popen(command, cwd=SUITE / 'source', env=os.environ.copy(),
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        with MUTEX:
            CHILDREN[key] = process
        try:
            code = process.wait()
        except BaseException:
            # Keep the child registered for signal handling and final reaping.
            raise
        else:
            with MUTEX:
                CHILDREN.pop(key, None)
    receipt = {'key': key, 'started_at': started_at, 'finished_at': now(), 'exit_code': code, 'log': str(log_path)}
    write_json(HELPER / 'process_receipts' / (key + '.json'), receipt)
    print(json.dumps({'event': 'finished', **receipt}), flush=True)
    if code:
        raise RuntimeError(f'{key} exited {code}; see {log_path}')
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--status', action='store_true')
    args = parser.parse_args(argv)
    if args.status:
        for name in ('startup.json', 'progress.json', 'failure.json', 'completion.json'):
            path = HELPER / name
            if path.exists():
                print(name, path.read_text())
        return
    HELPER.mkdir(parents=True, exist_ok=True)
    gate = require_deployed_gate()
    original = load_module('gmae_stopped7_original_runner', SUITE / 'source/runner.py')
    if args.check_only:
        check = original.check_inputs(SUITE, SUITE / 'inputs/manifest.json')
        result = {'status': 'check_passed', 'checked_at': now(), 'gate': gate, 'inputs': check,
                  'model_ids': list(MODEL_IDS), 'gpu_operations': False, 'cross_node_probe': 'deferred_to_new_allocation'}
        write_json(HELPER / 'local_preflight.json', result)
        print(json.dumps(result), flush=True)
        return
    if os.environ.get('GMAE_ZENITH_JOB') != '1' or os.environ.get('GMAE_SPLIT_ROLE') != 'helper':
        raise RuntimeError('Helper GPU execution requires its explicit Zenith entrypoint and role')
    with (HELPER / 'helper.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.set_inheritable(lock.fileno(), False)
        signal.signal(signal.SIGTERM, stop_children)
        signal.signal(signal.SIGINT, stop_children)
        old_failure = HELPER / 'failure.json'
        if old_failure.exists():
            archive = HELPER / 'failure_history'
            archive.mkdir(exist_ok=True)
            os.replace(old_failure, archive / f'failure_{time.time_ns()}.json')
        beat = threading.Thread(target=heartbeat, daemon=True)
        terminal = 'interrupted'
        started = time.monotonic()
        beat.start()
        try:
            set_phase('cross_node_lock_probe')
            cross_node = cross_node_probe()
            set_phase('preflight')
            check = original.check_inputs(SUITE, SUITE / 'inputs/manifest.json')
            slots, gpu_info = original.gpu_slots()
            write_json(HELPER / 'runtime_preflight.json', {'checked_at': now(), 'gate': gate,
                       'inputs': check, 'cross_node_lock_probe': cross_node})
            write_json(HELPER / 'startup.json', {'started_at': now(), 'role': 'helper', 'model_ids': list(MODEL_IDS),
                       'gpus': gpu_info, 'gpu_slots': slots, 'execution_class': 'standard', 'nodes': 1,
                       'manifest_sha256': check['manifest_sha256'], 'gate_plan_sha256': gate['plan_sha256'],
                       'formal_output_root': str(SUITE / 'results'), 'smoke_output_root': str(HELPER / 'smoke_results')})
            from linprobe.train_imagenet_linear_probe_ddp import verify_completion
            entries = {m['id']: m for m in json.loads((SUITE / 'inputs/manifest.json').read_text())['models']}
            for model_id in MODEL_IDS:
                set_phase('gpu_smoke', model_id)
                run_child('linprobe_smoke_' + model_id, trainer_command(model_id, smoke=True))
                verify_completion(entries[model_id], HELPER / 'smoke_results' / model_id / 'online_linear_probe_90ep_smoke',
                                  expected_epochs=1, expected_steps_per_epoch=2, expected_val_samples=512, smoke=True)
            write_json(HELPER / 'smoke_completion.json', {'completed_at': now(), 'models': list(MODEL_IDS),
                       'status': 'passed', 'manifest_sha256': check['manifest_sha256']})
            results = []
            for model_id in MODEL_IDS:
                # Recheck the gate before every formal child. The child's own
                # sitecustomize checks it again before acquiring the model lock.
                require_deployed_gate()
                set_phase('online_linear_probe', model_id)
                run_child('linprobe_' + model_id, trainer_command(model_id))
                outdir = SUITE / 'results' / model_id / 'online_linear_probe_90ep'
                completion = verify_completion(entries[model_id], outdir)
                results.append({'model_id': model_id, 'epochs_completed': completion['epochs_completed'],
                                'receipt': str(outdir / 'completion.json'), 'sha256': sha256(outdir / 'completion.json')})
            write_json(HELPER / 'completion.json', {'status': 'completed', 'completed_at': now(), 'role': 'helper',
                       'model_ids': list(MODEL_IDS), 'model_count': 3, 'online_head_count': 15,
                       'manifest_sha256': check['manifest_sha256'], 'elapsed_seconds': time.monotonic() - started,
                       'results': results, 'scope': 'Only the three helper online probes; not the seven-model suite'})
            terminal = 'completed'
        except BaseException as exc:
            terminal = 'interrupted' if isinstance(exc, (KeyboardInterrupt, SystemExit)) else 'failed'
            write_json(HELPER / 'failure.json', {'status': terminal, 'time': now(), 'role': 'helper',
                       'error': str(exc), 'traceback': traceback.format_exc()})
            raise
        finally:
            stop_children()
            reap_children()
            beat.join(timeout=5)
            write_json(HELPER / 'progress.json', {'status': terminal, 'updated_at': now(), 'role': 'helper',
                       'model_ids': list(MODEL_IDS), 'active_processes': {}})


if __name__ == '__main__':
    main()
