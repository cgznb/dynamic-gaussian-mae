"""Serial, explicitly shared-GPU training of six missing baseline probes."""
import argparse
import csv
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import runner_core as core
from resource_worker import verify_selection_gate


def task_specs(manifest, suite, output):
    prefix = [sys.executable, str(suite/'source/resource_worker.py'), '--memory-limit-gib',
              str(manifest['pytorch_allocator_limit_gib'])]
    fits, evaluations = [], []
    for kind in manifest['heads']:
        for seed in manifest['seeds']:
            key = f'baseline200_attributes_{kind}_spatial_clean100_seed{seed}'
            target = output/'probes'/key
            command = prefix + ['probe','train','--task','attributes','--head',kind,'--readout','spatial',
                '--train-condition','clean','--fraction','1.0','--train-cache',manifest['feature_caches']['train_clean']['path'],
                '--val-cache',manifest['feature_caches']['val_clean']['path'],'--data-root',manifest['data_root'],
                '--outdir',str(target),'--seed',str(seed),'--device','cuda:0','--epochs',str(manifest['epochs']),
                '--patience',str(manifest['patience']),'--batch-size',str(manifest['batch_size']),
                '--lr',str(manifest['learning_rate']),'--weight-decay',str(manifest['weight_decay'])]
            fits.append(dict(id=key,phase='fit',head=kind,seed=seed,command=command,receipt=str(target/'completion.json')))
            for condition in manifest['conditions']:
                destination = output/'evaluations'/key/condition
                command = prefix + ['--selection-gate',str(output/'validation_selection_complete.json'),
                    'probe','evaluate','--checkpoint',str(target/'best.pt'),
                    '--cache',manifest['feature_caches']['test_'+condition]['path'],
                    '--data-root',manifest['data_root'],'--outdir',str(destination),
                    '--device','cuda:0','--batch-size',str(manifest['batch_size'])]
                evaluations.append(dict(id=f'eval_{key}_{condition}',phase='evaluate',head=kind,seed=seed,
                    condition=condition,command=command,receipt=str(destination/'completion.json'),
                    metrics=str(destination/'metrics.json')))
    return dict(fit=fits,evaluate=evaluations)


def verify_seals(suite, manifest):
    for relative, expected in manifest['source_sha256'].items():
        if core.digest(suite/'source'/relative) != expected:
            raise ValueError(f'Sealed source changed: {relative}')
    for relative, expected in manifest['entrypoint_sha256'].items():
        if core.digest(suite/relative) != expected:
            raise ValueError(f'Sealed launcher changed: {relative}')
    reference = Path(manifest['reference_suite'])
    if (core.digest(reference/'suite.json') != manifest['reference_suite_sha256'] or
            core.digest(reference/'run/completion.json') != manifest['reference_completion_sha256']):
        raise ValueError('Historical reference identity changed')
    for name, sha in manifest['reference_results_sha256'].items():
        if core.digest(reference/'run'/name) != sha:
            raise ValueError('Historical reference results changed')
    for key, cache in manifest['feature_caches'].items():
        root = Path(cache['path'])
        if (core.digest(root/'metadata.json') != cache['metadata_sha256'] or
                core.digest(root/'completion.json') != cache['receipt_sha256']):
            raise ValueError(f'Historical feature provenance changed: {key}')


def preflight(suite, manifest, output):
    from data import load_metadata
    from train_probe import FeatureCache, validate_pair
    verify_seals(suite, manifest)
    metadata = load_metadata(manifest['data_root'])
    if metadata['hashes'] != manifest['data_hashes']:
        raise ValueError('Official annotation identities changed')
    caches = [FeatureCache(manifest['feature_caches'][key]['path'], 'attributes', metadata,
        split, require_clean=True, readout='spatial') for key,split in [('train_clean','train'),('val_clean','val')]]
    validate_pair(*caches)
    expected = manifest['models'][0]['checkpoint_sha256']
    if any(c.identity['checkpoint_sha256'] != expected or c.identity['model_id'] != 'baseline200' for c in caches):
        raise ValueError('Training features belong to another encoder')
    receipt = dict(completed=True, checked_at=core.now(), encoder_frozen=True,
        train_samples=len(caches[0].names),val_samples=len(caches[1].names),
        input_dim=6144,output_dim=40,train_condition='clean',source_seals_verified=True,
        cache_content_hashes_verified=True,test_feature_arrays_read=False,gpu_execution_started=False)
    core.write(output/'cpu_preflight.json',receipt)
    return receipt


def select_gpu(uuid, minimum_gib):
    raw = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.free',
        '--format=csv,noheader,nounits'],text=True)
    for line in raw.splitlines():
        index,key,total,free = [s.strip() for s in line.split(',')]
        if uuid in [index,key]:
            return dict(index=index,uuid=key,total_mib=float(total),free_mib=float(free),
                        enough_free_memory=float(free)>=minimum_gib*1024)
    raise ValueError(f'GPU is not present locally: {uuid}')


def open_gate(output, fits, matrix, seal):
    selected = {}
    for job in fits:
        row=matrix['jobs'][job['id']]
        if row['status']!='completed':
            raise ValueError('All six heads must finish validation selection before test access')
        selected[job['id']]=core.verify_job(job,row['receipt_sha256'])['best_checkpoint_sha256']
    gate=dict(completed=True,expected_head_count=6,selected_heads=selected,
        selection='clean official validation macro AP',test_used_for_selection=False,suite_sha256=seal)
    path=output/'validation_selection_complete.json'
    if path.exists() and core.read(path)!=gate:
        raise ValueError('Existing test-access gate differs from selected heads')
    core.write(path,gate)


def summarize(manifest, output, jobs):
    import numpy as np
    rows=[]
    for job in jobs:
        metric=core.read(job['metrics'])
        row=dict(model='baseline200',task='attributes',recipe=f'{job["head"]}_spatial_clean100',
            readout='spatial',head=job['head'],fraction=1.,train_condition='clean',seed=job['seed'],condition=job['condition'])
        row.update({k:v for k,v in metric.items() if isinstance(v,(int,float)) or v is None})
        rows.append(row)
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with (output/'results_per_seed.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)
    groups=[]
    for head in manifest['heads']:
        for condition in manifest['conditions']:
            chosen=[r for r in rows if r['head']==head and r['condition']==condition]
            group={k:chosen[0][k] for k in ['model','task','recipe','readout','head','fraction','train_condition','condition']}
            group.update(seeds=[r['seed'] for r in chosen],metrics={})
            for key in columns:
                if key in group or key=='seed':continue
                values=[r.get(key) for r in chosen]
                if all(isinstance(v,(float,int)) and not isinstance(v,bool) for v in values):
                    group['metrics'][key]=dict(mean=float(np.mean(values)),sd=float(np.std(values,ddof=1)))
            groups.append(group)
    core.write(output/'results_summary.json',dict(groups=groups,encoder_frozen=True,test_used_for_selection=False,
        sd_interpretation='Sample SD across downstream seeds 17,44,203; not pretraining-seed uncertainty'))
    historical=core.read(Path(manifest['reference_suite'])/'run/results_summary.json')
    previous=[g for g in historical['groups'] if g['model']=='baseline200' and g['task']=='attributes'
              and g['fraction']==1. and g['train_condition']=='clean']
    core.write(output/'readout_comparison.json',dict(groups=previous+groups,
        original_checkpoint_sha256=manifest['models'][0]['original_checkpoint_sha256'],
        historical_reference=manifest['reference_suite'],test_used_for_selection=False,
        interpretation='All prespecified readouts are reported; no test-based readout selection'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite-root',type=Path,required=True)
    parser.add_argument('--gpu')
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    suite=args.suite_root.resolve();manifest=core.read(suite/'suite.json')
    seal=core.digest(suite/'suite.json');output=suite/'run'
    phases=task_specs(manifest,suite,output)
    if {k:len(v) for k,v in phases.items()}!=manifest['expected_jobs']:
        raise ValueError('Experiment matrix differs from sealed six-head protocol')
    if args.check_only:
        receipt=preflight(suite,manifest,suite/'checks')
        print(receipt,flush=True);return
    if not manifest.get('user_authorized_gpu_sharing') or manifest['max_concurrent_gpu_workers']!=1:
        raise ValueError('Shared execution requires the authorized serial policy')
    output.mkdir(exist_ok=True);(output/'logs').mkdir(exist_ok=True)
    child=None
    def interrupted(signum,frame):raise KeyboardInterrupt(f'Interrupted by signal {signum}')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    with (output/'.controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        contract=dict(suite_sha256=seal,jobs_sha256=core.identity(phases))
        matrix=core.read(output/'matrix.json') if (output/'matrix.json').exists() else dict(contract=contract,jobs={})
        if matrix['contract']!=contract:raise ValueError('Existing run contract differs')
        for jobs in phases.values():
            for job in jobs:
                if job['id'] not in matrix['jobs']:
                    matrix['jobs'][job['id']]=dict(job,status='pending',command_sha256=core.identity(job['command']))
        def save(phase):
            matrix.update(phase=phase,heartbeat_at=core.now(),controller_pid=os.getpid())
            core.write(output/'matrix.json',matrix)
        def run_child(command, log_path, row=None):
            nonlocal child
            with log_path.open('ab') as log:
                child=subprocess.Popen(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu['uuid'],
                    OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2'),
                    stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fileno(),))
                if row is not None:
                    row['pid']=child.pid
                    save(matrix['phase'])
                while child.poll() is None:
                    save(matrix['phase']);time.sleep(5)
            if child.returncode:raise RuntimeError(f'Worker exited {child.returncode}; see {log_path}')
        def wait_memory():
            while not select_gpu(gpu['uuid'],manifest['minimum_free_memory_gib'])['enough_free_memory']:
                save('waiting_for_free_memory');time.sleep(30)
        try:
            save('cpu_preflight');preflight(suite,manifest,output)
            gpu=select_gpu(args.gpu or manifest['preferred_gpu_uuid'],manifest['minimum_free_memory_gib'])
            external=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
            wait_memory();save('capacity_check')
            command=[sys.executable,str(suite/'source/resource_worker.py'),'--memory-limit-gib',
                str(manifest['pytorch_allocator_limit_gib']),'--train-cache',manifest['feature_caches']['train_clean']['path'],
                '--receipt',str(output/'capacity_check.json'),'capacity']
            run_child(command,output/'logs/capacity_check.log')
            capacity=core.read(output/'capacity_check.json')
            if capacity.get('completed') is not True:raise ValueError('Capacity check did not complete')
            core.write(output/'launch_verification.json',dict(verified_at=core.now(),gpu=gpu,
                sharing_authorized=True,existing_processes=external.splitlines(),max_concurrent_gpu_workers=1,
                pytorch_allocator_limit_gib=manifest['pytorch_allocator_limit_gib'],
                capacity_receipt_sha256=core.digest(output/'capacity_check.json'),capacity_passed=True))
            for phase,jobs in phases.items():
                if phase=='evaluate':
                    open_gate(output,phases['fit'],matrix,seal)
                    verify_seals(suite,manifest)
                for job in jobs:
                    row=matrix['jobs'][job['id']]
                    if row['command_sha256']!=core.identity(job['command']):raise ValueError('Job command changed')
                    if row['status']=='completed':
                        core.verify_job(job,row['receipt_sha256']);continue
                    wait_memory();save(phase)
                    log=output/'logs'/f'{job["id"]}.log'
                    row.update(status='running',started_at=core.now(),gpu_uuid=gpu['uuid'],log=str(log))
                    save(phase)
                    print(f'[{phase}] {job["id"]}',flush=True)
                    run_child(job['command'],log,row)
                    core.verify_job(job)
                    row.update(status='completed',finished_at=core.now(),receipt_sha256=core.digest(job['receipt']))
                    save(phase)
            summarize(manifest,output,phases['evaluate'])
            core.write(output/'completion.json',dict(completed=True,status='completed',finished_at=core.now(),
                contract=contract,trained_heads=6,evaluations=30,encoder_frozen=True,test_used_for_selection=False,
                results_sha256={name:core.digest(output/name) for name in
                    ['results_summary.json','results_per_seed.csv','readout_comparison.json']}))
            save('completed')
        except BaseException as exc:
            if child is not None and child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL);child.wait(timeout=10)
            for row in matrix['jobs'].values():
                if row['status']=='running':row.update(status='interrupted' if isinstance(exc,KeyboardInterrupt) else 'failed',error=repr(exc))
            core.write(output/'failure.json',dict(failed_at=core.now(),error=repr(exc)))
            save('failed');raise


if __name__ == '__main__':
    main()
