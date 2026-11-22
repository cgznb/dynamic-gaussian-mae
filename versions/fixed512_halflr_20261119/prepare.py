"""Package both branch origins using pinned model-state hashes and real CPU loads."""
import argparse
import ast
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
STORE = Path('/projects/xts0030/public/cxx/gaussian_mae')
TASK = STORE.parent / 'planned_tasks/gmae_fixed512_halflr_2gpu_20261119'
PARENTS = {'batch4': ('spatial_fixed_count_b_2gpu_20261115', 4, 8, 641000),
           'batch32': ('spatial_legacy_b_fixed_batch32_20261118', 32, 1, 691000)}
MODEL_FILES = ROOT/'source_snapshot'
sys.path.insert(0, str(MODEL_FILES))
from training import train_dynamic as td
import torch

def sha(f):
    h = hashlib.sha256()
    with f.open('rb') as src:
        for b in iter(lambda:src.read(2**21), b''): h.update(b)
    return h.hexdigest()

def write(f, obj):
    f.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+'\n')

def main():
    if TASK.exists(): raise FileExistsError(TASK)
    pkg = Path(tempfile.mkdtemp(prefix='.fixed512_prep_',dir=TASK.parent))
    (pkg/'parents').mkdir()
    parents={}; checks={}
    for n,(family,b,a,step) in PARENTS.items():
        src=STORE/'experiments'/family/'b_fixed512/joint_s12'; target=pkg/'parents'/f'{n}.pt'
        # The original training replaces best.pt atomically. Pin the opened inode.
        with (src/'best.pt').open('rb') as inp, target.open('xb') as out:
            st=os.fstat(inp.fileno()); shutil.copyfileobj(inp,out,2**21); out.flush(); os.fsync(out.fileno())
            st2=os.fstat(inp.fileno()); assert (st.st_size,st.st_mtime_ns)==(st2.st_size,st2.st_mtime_ns)
            inp.seek(0); h=hashlib.sha256()
            for block in iter(lambda:inp.read(2**21),b''): h.update(block)
        digest=sha(target); assert h.hexdigest()==digest
        ck=torch.load(target,map_location='cpu'); cfg=ck['config']; m=ck['manifest']; val=ck['last_validation']
        assert (cfg['batch_size'],cfg['gradient_accumulation'],ck['step'])==(b,a,step)
        assert m==json.loads((src/'manifest.json').read_text()) and m['test_used'] is False
        assert val['samples']==256 and val['generated_count_min']==val['generated_count_max']==512
        assert ck['best_val']==val['full_image_mse'] and ck['step']==val['step']
        new=dict(cfg,lr=5e-5,min_lr=5e-5,source_sha256={p:sha(MODEL_FILES/p) for p in td.SOURCE_FILES})
        td.validate_best_lr_branch(ck,new,m)
        for wrong in [dict(new,lr=1e-4),dict(new,fixed_gaussians=None),dict(new,batch_size=a)]:
            try: td.validate_best_lr_branch(ck,wrong,m)
            except ValueError: pass
            else: raise AssertionError('Incompatible branch accepted')
        model=td.build_model(argparse.Namespace(**cfg)); model.load_state_dict(ck['model'],strict=True)
        opt=torch.optim.AdamW(model.parameters()); opt.load_state_dict(ck['optimizer'])
        old_moment=next(iter(opt.state.values()))['exp_avg']; before=old_moment.clone()
        schedule=td.WarmupCosineSchedule(5e-5,5e-5,0.,200,5087); schedule.apply(opt,step)
        assert all(g['lr']==5e-5 for g in opt.param_groups) and torch.equal(old_moment,before)
        sampler=ck['sampler_state']; assert sampler==dict(seed=44,epoch=ck['epoch'],next_batch=ck['next_batch'],batch_size=b,gradient_accumulation=a,effective_batch_size=32,train_names_sha256=m['train_names_sha256'])
        assert ck['rng'] and ck['count_baseline_state']['updates']==step and model.fixed_gaussians==512
        parents[n]=dict(original=str(src/'best.pt'),sha256=digest,epoch=ck['epoch'],step=step,next_batch=ck['next_batch'],epoch_fraction=step/5087,best_val=ck['best_val'],captured_at=datetime.now(timezone.utc).isoformat(),config={k:cfg[k] for k in ('batch_size','gradient_accumulation','lr','min_lr','warmup_epochs','epochs','model_stage','seed','count_cost','fixed_gaussians')})
        checks[n]=dict(model_tensor_count=len(ck['model']),optimizer_states=len(opt.state),
                       source_and_manifest_checked=True,sampler_and_rng_present=True,half_lr_accepted=True,
                       incompatible_cases_rejected=3,parent_sha256=digest,observed_lr=opt.param_groups[0]['lr'])
        target.chmod(0o444); del ck,model,opt
    write(pkg/'parents.json',parents); write(pkg/'cpu_validation.json',dict(status='passed',gpu_training_started=False,checks=checks))
    files={}
    for f in sorted(MODEL_FILES.rglob('*.py')):
        rel=f.relative_to(MODEL_FILES); ast.parse(f.read_text()); to=pkg/'source_snapshot'/rel
        to.parent.mkdir(exist_ok=True,parents=True); shutil.copyfile(f,to); to.chmod(0o444); files[str(rel)]=sha(to)
    shutil.copyfile(ROOT/'launch_2gpu.sh',pkg/'launch_2gpu.sh'); (pkg/'launch_2gpu.sh').chmod(0o555)
    subprocess.run(['bash','-n',str(pkg/'launch_2gpu.sh')],check=True)
    partition=STORE/'celeba/list_eval_partition.txt'; part_hash=sha(partition)
    assert part_hash=='fc955bcb3ef8fbdf7d5640d9a8693a8431b5f2ee291a5c1449a1549e7e073fe7'
    write(pkg/'seal.json',dict(expected_gpu_count=2,partition_sha256=part_hash,source_sha256=files,
          parent_sha256={f'parents/{n}.pt':v['sha256'] for n,v in parents.items()},
          package_sha256={f:sha(pkg/f) for f in ('parents.json','launch_2gpu.sh','cpu_validation.json')}))
    for f in ('seal.json','parents.json','cpu_validation.json'): (pkg/f).chmod(0o444)
    pkg.rename(TASK); print(TASK)

if __name__=='__main__': main()
