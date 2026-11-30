"""CPU-only exact-model, sampler, data, and metric verification."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import torch
from common import ROOT,PROTOCOL,atomic_json,now,sha,data_records


def verify_preparation():
    receipt=json.loads((ROOT/'preparation.json').read_text())
    if not receipt['cpu_prepared'] or receipt['cuda_initialized']:
        raise RuntimeError('CPU preparation incomplete or used CUDA')
    for path,expected in receipt['source_sha256'].items():
        if sha(ROOT/path)!=expected:raise RuntimeError(f'Prepared source changed: {path}')
    if sha(ROOT/'models.json')!=receipt['models_sha256']:raise RuntimeError('Model inventory changed')
    if sha(ROOT/'run/cpu_validation.json')!=receipt['cpu_validation_sha256']:raise RuntimeError('CPU metrics validation changed')
    for spec in json.loads((ROOT/'models.json').read_text())['models']:
        if sha(spec['checkpoint'])!=spec['checkpoint_sha256']:raise RuntimeError('Checkpoint changed')
        for rel,expected in spec['source_sha256'].items():
            if sha(Path(spec['source'])/rel)!=expected:raise RuntimeError('Frozen source changed')
    for dataset,spec in receipt['datasets'].items():
        if sha(spec['records'])!=spec['records_sha256']:raise RuntimeError('Dataset record list changed')
    return dict(verified=True,cpu_prepared=True,gpu_preflight_complete=(ROOT/'run/preflight_complete.json').exists(),
        sealed=(ROOT/'suite.json').exists(),formal_evaluation_launched=(ROOT/'run/launch_receipt.json').exists(),
        inference_jobs=12,quantitative_jobs=6,model_count=3)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    if args.check_only or (ROOT/'preparation.json').exists():
        print(json.dumps(verify_preparation()));return
    if torch.cuda.is_initialized():raise RuntimeError('CPU preparation must not initialize CUDA')
    torch.set_num_threads(2)
    inventory=json.loads((ROOT/'models.json').read_text())
    expected={'uniform_dynamic_countcost0_best89','uniform_fixed512_best112','uniform_fixed1024_best75'}
    if {m['id'] for m in inventory['models']}!=expected:raise RuntimeError('Unexpected Uniform inventory')
    from infer import load_model
    checks=[]
    for spec in inventory['models']:
        model,loaded=load_model(spec['id'],device='cpu')
        cfg=spec['model_config']
        if cfg['allocation_mode']!='uniform' or model.allocation_mode!='uniform':raise RuntimeError('Uniform policy changed')
        if spec['completion']['test_used'] is not False:raise RuntimeError('Test used in checkpoint selection')
        rates=torch.full((1,64),8.)
        skew=torch.arange(1,65,dtype=torch.float32)[None];skew=skew/skew.sum()*512.
        a=model.sample_counts(rates,count_mode='deterministic')
        b=model.sample_counts(skew,count_mode='deterministic')
        if not torch.equal(a[0],b[0]) or not torch.equal(a[1],b[1]):raise RuntimeError('Allocation depends on unequal cell rates')
        if a[0].sum()!=a[1].sum() or int(a[0].max()-a[0].min())>1:raise RuntimeError('Uniform deterministic allocation invalid')
        if spec['fixed_gaussians'] is not None and int(a[1][0])!=spec['fixed_gaussians']:raise RuntimeError('Fixed count changed')
        checks.append(dict(model=spec['id'],strict_state_loading=True,checkpoint_sha256=spec['checkpoint_sha256'],
            selected_epoch=spec['selected_epoch'],selected_step=spec['selected_step'],parameters=sum(p.numel() for p in model.parameters()),
            native_model_class=type(model).__name__,allocation_mode=model.allocation_mode,fixed_gaussians=model.fixed_gaussians,
            native_eval_count_mode='deterministic',synthetic_uniform_allocation_independent_of_cell_rate_distribution=True,
            synthetic_gaussian_count=int(a[1][0]),mask_ratio=float(model.masking_ratio),device='cpu'))
        del model;gc.collect()
    datasets={}
    directory_files={}
    def exists_file(filename):
        path=Path(filename);directory=path.parent
        if directory not in directory_files:
            directory_files[directory]={entry.name for entry in os.scandir(directory) if entry.is_file()}
        return path.name in directory_files[directory]
    for name,count in [('celeba_layers',64),('celeba_reconstruction',19962),('bsds500',200),('voc2012',1449)]:
        rows=data_records(name)
        if len(rows)!=count:raise RuntimeError(f'Wrong split size {name}: {len(rows)}')
        for row in rows:
            if not exists_file(row['image']):raise FileNotFoundError(row['image'])
            if 'annotation' in row and not exists_file(row['annotation']):raise FileNotFoundError(row['annotation'])
        path=ROOT/'data'/f'{name}_records.json';atomic_json(path,rows)
        datasets[name]=dict(samples=count,records=str(path),records_sha256=sha(path))
    subprocess.run([sys.executable,str(ROOT/'source/test_protocol.py')],check=True)
    source={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'source').glob('*.py'))}
    source['launch_1gpu.sh']=sha(ROOT/'launch_1gpu.sh')
    atomic_json(ROOT/'preparation.json',dict(prepared_at=now(),cpu_prepared=True,gpu_preflight_complete=False,
        formal_evaluation_launched=False,models=checks,models_sha256=sha(ROOT/'models.json'),source_sha256=source,
        cpu_validation_sha256=sha(ROOT/'run/cpu_validation.json'),datasets=datasets,protocol=PROTOCOL,
        expected_inference_jobs=12,expected_quantitative_jobs=6,training_jobs=0,
        selection='completed Uniform training validation-best, no downstream selection',cuda_initialized=torch.cuda.is_initialized(),
        reference_suite='/projects/xts0030/public/cxx/planned_tasks/gmae_camera_six_downstream_20261125/decoder'))
    if torch.cuda.is_initialized():raise RuntimeError('CPU preparation unexpectedly initialized CUDA')
    print(json.dumps(verify_preparation()),flush=True)


if __name__=='__main__':main()
