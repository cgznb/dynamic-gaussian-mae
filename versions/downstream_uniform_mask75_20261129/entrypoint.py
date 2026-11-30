#!/usr/bin/env python3
"""Status and durable background invocation for the sealed Uniform suite."""
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import fcntl
import json
import os
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent


def read(p):
    return json.loads(p.read_text()) if p.exists() else None


def identity(pid):
    try:
        stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return dict(start_ticks=stat[19], cmdline=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode())
    except (FileNotFoundError, ProcessLookupError):
        return None


def status():
    matrix = read(ROOT/'run/matrix.json')
    receipt = read(ROOT/'background_launch.json')
    alive = False
    if receipt:
        current = identity(receipt['pid'])
        alive = bool(current and current == receipt['process_identity'])
    rows = list(matrix['jobs'].values()) if matrix else []
    return dict(suite=str(ROOT), background_controller_alive=alive,
        background_pid=receipt['pid'] if receipt else None,
        phase=matrix.get('phase') if matrix else 'not_started',
        job_counts=dict(Counter(r['status'] for r in rows)),
        active_jobs=[key for key,row in matrix['jobs'].items() if row['status']=='running'] if matrix else [],
        completion=read(ROOT/'run/completion.json'), failure=read(ROOT/'run/failure.json'))


def main():
    args = sys.argv[1:]
    if '--status' in args:
        if args != ['--status']:
            raise ValueError('--status cannot be combined with execution options')
        print(json.dumps(status(), ensure_ascii=False, indent=2))
        return
    background = '--background' in args
    args = [arg for arg in args if arg != '--background']
    if background and '--check-only' in args:
        raise ValueError('--background and --check-only cannot be combined')
    command = [sys.executable, '-u', str(ROOT/'source/run_fixed.py'), '--suite-root', str(ROOT), '--gpu-count', '1', *args]
    if not background:
        os.execv(sys.executable, command)
    with (ROOT/'.background_launch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = status()
        if current['background_controller_alive']:
            print(json.dumps(current, ensure_ascii=False, indent=2))
            return
        if '--no-wait' not in command:
            command.append('--no-wait')
        log_path = ROOT/'controller.log'
        with log_path.open('ab', buffering=0) as log:
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    cwd=str(ROOT), start_new_session=True, close_fds=True)
        process_identity = identity(proc.pid)
        receipt = dict(launched_at=datetime.now(timezone.utc).isoformat(), pid=proc.pid,
                       process_identity=process_identity, command=command, log=str(log_path),
                       state='controller_started_preflight_pending')
        (ROOT/'background_launch.json').write_text(json.dumps(receipt, indent=2)+'\n')
        print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
