#!/usr/bin/env python3
"""Explicit check/train launcher; requires an idle GPU before any CUDA work."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STORE = Path('/projects/xts0030/public/cxx/gaussian_mae/experiments')


def inventory():
    output = subprocess.check_output(['nvidia-smi',
        '--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu',
        '--format=csv,noheader,nounits'],text=True)
    rows=[]
    for line in output.splitlines():
        index,uuid,name,total,free,util=[x.strip() for x in line.split(',')]
        rows.append(dict(index=int(index),uuid=uuid,name=name,total_mib=int(total),
                         free_mib=int(free),utilization=int(util)))
    output=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
                                    '--format=csv,noheader,nounits'],text=True)
    busy={line.split(',')[0].strip() for line in output.splitlines() if line.strip()}
    for row in rows:
        row['has_compute_process']=row['uuid'] in busy
        row['idle']=is_idle(row)
    return rows


def is_idle(row):
    return (not row['has_compute_process'] and row['utilization'] <= 5
            and row['free_mib'] >= .90*row['total_mib'])


def import_receipt():
    code = ('import json,sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); '
        'import src.spatial_gmae as m; import training.train_dynamic as t; '
        'root=Path(sys.argv[1]).resolve(); '
        'assert Path(m.__file__).resolve()==root/"src/spatial_gmae.py"; '
        'assert Path(t.__file__).resolve()==root/"training/train_dynamic.py"; '
        'print(json.dumps(dict(model_file=m.__file__,trainer_file=t.__file__,source_files=t.SOURCE_FILES)))')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
    return json.loads(subprocess.check_output([sys.executable,'-c',code,str(ROOT)],
                                              cwd=ROOT,env=env,text=True))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--check-only',action='store_true')
    modes.add_argument('--cuda-check',action='store_true')
    modes.add_argument('--train',action='store_true')
    parser.add_argument('--gpu',default='auto',help='Physical index or full GPU UUID')
    parser.add_argument('--receipt',type=Path,help='New launcher receipt file')
    parser.add_argument('arguments',nargs=argparse.REMAINDER)
    args=parser.parse_args()
    rest=args.arguments[1:] if args.arguments[:1]==['--'] else args.arguments
    if args.receipt and args.receipt.exists():
        parser.error('--receipt must name a new file')
    if args.check_only and rest:
        parser.error('--check-only does not run forwarded commands')
    paths=import_receipt()
    source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in paths.pop('source_files')}
    devices=inventory()
    selected=[row for row in devices if row['idle'] and args.gpu in ('auto',str(row['index']),row['uuid'])]
    receipt=dict(checked_at=datetime.now(timezone.utc).isoformat(),version_root=str(ROOT),
        python=sys.executable,imports=paths,source_sha256=source_hashes,gpus=devices,
        cuda_check_started=False,formal_training_started=False)
    if args.check_only:
        receipt.update(status='code_preflight_passed',idle_gpu_available=bool(selected))
        if args.receipt:
            args.receipt.parent.mkdir(parents=True,exist_ok=True)
            args.receipt.write_text(json.dumps(receipt,indent=2)+'\n')
        print(json.dumps(receipt,indent=2))
        return
    if not selected:
        raise SystemExit('No idle GPU is available; no CUDA process was launched.')
    for flag in rest:
        if flag.split('=')[0] in {'--device','--poisson-mode','--model-stage','--fixed-gaussians'}:
            parser.error(f'{flag}: launcher owns device and transport model selection')
    gpu=selected[0]
    # Coordinate with both established GMAE launcher families, plus this version.
    STORE.mkdir(parents=True,exist_ok=True)
    locks=[]
    for prefix in ('.spatial_fixed_lr_', '.spatial_two_gpu_', '.s12_reparam_'):
        lock=(STORE/f"{prefix}{gpu['uuid']}.lock").open('a+')
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise SystemExit(f"GPU lock is held: {lock.name}")
        locks.append(lock)
    current=next(row for row in inventory() if row['uuid']==gpu['uuid'])
    if not current['idle']:
        raise SystemExit('GPU became busy during admission; no CUDA process was launched.')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu['uuid'],OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    if args.cuda_check:
        command=[sys.executable,str(ROOT/'scripts/check_transport_cuda.py'),*rest]
    else:
        command=[sys.executable,'-u',str(ROOT/'training/train_dynamic.py'),
            '--model-stage','dual_ca','--joint-s12-from-scratch','--poisson-mode','transport_score',
            '--device','cuda:0',*rest]
    receipt.pop('formal_training_started')
    receipt.pop('cuda_check_started')
    receipt.update(gpu_binding=gpu,command=command,environment_overrides={k:env[k] for k in
        ('CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS')},status='running',
        cuda_check_requested=args.cuda_check,training_requested=args.train)
    print(json.dumps(receipt,indent=2),flush=True)
    print(shlex.join(command),flush=True)
    if args.receipt:
        args.receipt.parent.mkdir(parents=True,exist_ok=True)
        args.receipt.write_text(json.dumps(receipt,indent=2)+'\n')
    child=subprocess.Popen(command,cwd=ROOT,env=env)
    def forward_signal(signum,frame):
        if child.poll() is None: child.send_signal(signum)
    signal.signal(signal.SIGTERM,forward_signal)
    signal.signal(signal.SIGINT,forward_signal)
    returncode=child.wait()
    receipt.update(status='child_exited',returncode=returncode,child_pid=child.pid,
                   finished_at=datetime.now(timezone.utc).isoformat())
    if args.receipt: args.receipt.write_text(json.dumps(receipt,indent=2)+'\n')
    for lock in locks: lock.close()
    raise SystemExit(returncode)


if __name__=='__main__':main()
