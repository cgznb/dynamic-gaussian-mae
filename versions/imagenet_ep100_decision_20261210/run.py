"""Run one sealed seed44 backbone per GPU using the epoch-100 comparison protocol."""
import argparse
import gc
from datetime import datetime
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from evaluation.common import utc_now, write_json

ROOT = Path('/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_ep100_decision_20261210')
MANIFEST = ROOT / 'manifest.json'


def completed_lewm(manifest):
    run = Path(manifest['optional_lewm_run'])
    receipt = run / 'completion.json'
    if not receipt.exists():
        return None
    row = json.loads(receipt.read_text())
    if row.get('step') != 31200 or row.get('full_epochs_completed') != 100:
        return None
    return dict(id='lewm_head_100ep', family='symbreak', variant='camera_head',
                checkpoint_epoch=100, checkpoint_step=31200, checkpoint=row['checkpoint'],
                checkpoint_sha256=row['checkpoint_sha256'], source_root=str(run/'source'),
                source_sha256=row['source_sha256'], run_dir=str(run),
                checkpoint_selection={'policy':'exact_epoch_final','epoch':100})


def logged_pretrain_cost(entry):
    log = Path(entry['run_dir']) / 'events.jsonl'
    segments = []
    start = end = None
    cards = 0
    for line in log.open():
        event = json.loads(line)
        stamp = datetime.fromisoformat(event['time'])
        if event['event'] in {'started', 'resumed'}:
            if start is not None:
                segments.append((end-start).total_seconds()*cards/3600)
            start = end = stamp
            cards = event.get('world_size', cards)
        if start is not None:
            end = stamp
        if event['event']=='validation' and event.get('step')==31200:
            break
    else:
        return {'event_log':str(log),'event_coverage_complete':False}
    if start is not None:
        segments.append((end-start).total_seconds()*cards/3600)
    return {'event_log':str(log),'pretrain_event_gpu_hours_to_e100':sum(segments),'segments':len(segments)}


def evaluate(manifest, entry):
    import torch
    from evaluation.adapter import ModelAdapter
    from classify import run_classify
    from geometry import run_geometry
    from voc import run_voc

    out = ROOT / 'results' / entry['id']
    out.mkdir(parents=True, exist_ok=True)
    def progress(stage, **meta):
        record = dict(model_id=entry['id'],stage=stage,utc=utc_now(),host=socket.gethostname(),
                      device=os.getenv('CUDA_VISIBLE_DEVICES'),pid=os.getpid(),**meta)
        write_json(out/'progress.json',record)
        print(json.dumps(record),flush=True)

    if hashlib.sha256(Path(manifest['crop_csv']).read_bytes()).hexdigest()!=manifest['crop_sha256']:
        raise ValueError('Crop manifest digest changed')
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    sys.path.insert(0,entry['source_root'])
    progress('verify_and_load_checkpoint')
    adapter = ModelAdapter(entry,torch.device('cuda:0'))
    if (adapter.meta['checkpoint_epoch'],adapter.meta['checkpoint_step'])!=(100,31200):
        raise ValueError(f"Expected epoch 100 and step 31200: {adapter.meta}")
    progress('backbone_loaded',checkpoint=entry['checkpoint_sha256'],gpu=torch.cuda.get_device_name(0))
    timers={}
    begin=time.time()
    stages=(
        ('geometry',lambda:run_geometry(adapter,out/'geometry',Path(manifest['crop_csv']),Path(manifest['data_root']))),
        ('voc21',lambda:run_voc(adapter,out/'voc21',Path(manifest['voc_root']))),
        ('classification',lambda:run_classify(adapter,out/'classification',entry,Path(manifest['data_root']),entry['id'])),
    )
    for stage,fn in stages:
        progress(stage)
        start=time.time()
        fn()
        if not (out/stage/'completion.json').is_file():
            raise RuntimeError(f'Missing {stage} receipt')
        timers[stage]=time.time()-start
        gc.collect()
        torch.cuda.empty_cache()
    write_json(out/'completion.json',dict(status='completed',model_id=entry['id'],utc=utc_now(),
               epoch=100,step=31200,checkpoint_sha256=entry['checkpoint_sha256'],
               last_invocation_stage_seconds=timers,last_invocation_seconds=time.time()-begin))
    progress('completed')


def launch_worker(entry,gpu):
    log=ROOT/'logs'/f"{entry['id']}.log"
    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    with log.open('a',buffering=1) as stream:
        return subprocess.Popen([sys.executable,'-u',__file__,'--model',entry['id']],
                                env=env,stdout=stream,stderr=subprocess.STDOUT)


def drive(manifest):
    gpu_slots=os.environ.get('CUDA_VISIBLE_DEVICES','0,1,2,3').split(',')
    if len(gpu_slots)!=4 or len(set(gpu_slots))!=4:
        raise ValueError(f'Expected exactly four GPUs, got {gpu_slots}')
    assigned=list(manifest['models'])
    status={'started_at':utc_now(),'host':socket.gethostname(),'models':[x['id'] for x in assigned]}
    write_json(ROOT/'startup.json',status)
    active={gpu:launch_worker(entry,gpu) for gpu,entry in zip(gpu_slots,assigned)}
    failures=[]
    extra=None
    while active:
        for gpu,proc in list(active.items()):
            rc=proc.poll()
            if rc is None: continue
            del active[gpu]
            if rc: failures.append({'gpu':gpu,'pid':proc.pid,'exit':rc})
            if not failures and extra is None:
                extra=completed_lewm(manifest)
                if extra:
                    write_json(ROOT/'lewm_entry.json',extra)
                    assigned.append(extra)
                    active[gpu]=launch_worker(extra,gpu)
        if active: time.sleep(5)
    if failures:
        write_json(ROOT/'failure.json',{'utc':utc_now(),'failures':failures})
        raise RuntimeError(f'Workers failed: {failures}')
    from compare import summarize
    comparison=summarize(ROOT,assigned)
    write_json(ROOT/'comparison.json',comparison)
    timings={e['id']:dict(logged_pretrain_cost(e),evaluation=json.loads((ROOT/'results'/e['id']/'completion.json').read_text())['last_invocation_stage_seconds']) for e in assigned}
    write_json(ROOT/'timing.json',{'models':timings,'evaluation_units':'single GPU seconds per stage for this invocation','pretraining_units':'logged GPU hours, not billing'})
    report={'utc':utc_now(),'completed_models':[e['id'] for e in assigned],
            'scheduled_models_completed':True,'planned_models':5,
            'pending_models':[] if extra else ['lewm_head_100ep']}
    write_json(ROOT/'available_arms_completed.json',report)
    if extra: write_json(ROOT/'completion.json',dict(report,status='completed'))
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model')
    args=parser.parse_args()
    manifest=json.loads(MANIFEST.read_text())
    if args.model:
        if args.model=='lewm_head_100ep':
            entry=json.loads((ROOT/'lewm_entry.json').read_text())
        else:
            entry=next(e for e in manifest['models'] if e['id']==args.model)
        evaluate(manifest,entry)
    else:
        drive(manifest)
