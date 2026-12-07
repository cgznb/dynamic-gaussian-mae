"""Frozen fixed-view cache, exact kNN and 90-epoch cached linear probes."""
from __future__ import annotations
import csv
import json
import math
import os
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from .common import Stage, write_json
from .estimators import LARS, make_stratified_holdout_mask, make_concat_readout


def atomic_torch_save(path, value):
    path=Path(path)
    temporary=path.with_name(path.name+f'.tmp.{os.getpid()}')
    torch.save(value,temporary)
    os.replace(temporary,path)


@torch.no_grad()
def extract_features(adapter,datasets,args,identity,data_identity,output):
    protocol={'dataset':data_identity,'train_n':1281167,'val_n':50000,'mask':0.,'transform':'Resize256BicubicAA_CenterCrop224_RGB01',
              'readouts':['CLS','mean_patch'],'dtype':'float16 cache after bf16 encoder/readout','batch_size':args.feature_batch_size}
    stage=Stage(output,'features',identity,protocol)
    if stage.done(): return stage.summary()
    started=time.monotonic()
    details={}
    artifacts=[]
    for split,dataset in datasets.items():
        expected=1281167 if split=='train' else 50000
        if len(dataset)!=expected: raise ValueError(f'Incorrect {split} count')
        progress_path=stage.root/f'{split}_progress.json'
        progress=json.loads(progress_path.read_text()) if progress_path.exists() else {'offset':0,'dim':None}
        offset=int(progress['offset'])
        if offset<0 or offset>len(dataset): raise ValueError('Invalid feature offset')
        arrays=None
        if progress['dim'] is not None:
            arrays=[np.load(stage.root/f'{split}_{name}.npy',mmap_mode='r+') for name in ('cls','mean','labels')]
            if arrays[0].shape!=(len(dataset),progress['dim']) or arrays[1].shape!=arrays[0].shape or arrays[2].shape!=(len(dataset),):
                raise ValueError('Partial feature cache shape mismatch')
        loader=DataLoader(Subset(dataset,range(offset,len(dataset))),batch_size=args.feature_batch_size,shuffle=False,
                          num_workers=args.workers,pin_memory=True,persistent_workers=False)
        for batch_no,(images,labels,indices) in enumerate(loader):
            if not torch.equal(indices,torch.arange(offset,offset+len(images))): raise ValueError('Feature sample order mismatch')
            cls,mean=adapter.encode(images.to(adapter.device,non_blocking=True))
            dim=cls.shape[1]
            if cls.shape!=mean.shape: raise ValueError('CLS/mean dimensions differ')
            if arrays is None:
                arrays=[np.lib.format.open_memmap(stage.root/f'{split}_{name}.npy',mode='w+',dtype=dtype,shape=shape)
                        for name,dtype,shape in [('cls',np.float16,(len(dataset),dim)),('mean',np.float16,(len(dataset),dim)),('labels',np.int64,(len(dataset),))]]
            arrays[0][offset:offset+len(images)]=cls.half().cpu().numpy()
            arrays[1][offset:offset+len(images)]=mean.half().cpu().numpy()
            arrays[2][offset:offset+len(images)]=labels.numpy()
            offset+=len(images)
            if batch_no%100==0 or offset==len(dataset):
                for array in arrays: array.flush()
                write_json(progress_path,{'offset':offset,'dim':dim})
                print(f'[features {split}] {offset}/{len(dataset)}',flush=True)
        if offset!=len(dataset) or arrays is None: raise ValueError('Incomplete features')
        expected_labels=np.asarray(dataset.labels,dtype=np.int64)
        if not np.array_equal(arrays[2],expected_labels): raise ValueError('Feature labels do not match source index')
        details[split]={'samples':offset,'dim':arrays[0].shape[1]}
        artifacts.extend(f'{split}_{name}.npy' for name in ('cls','mean','labels'))
        del arrays
    return stage.finish({'splits':details,'model':adapter.meta,'elapsed_sec':time.monotonic()-started},artifacts)


def load_features(output):
    root=Path(output)/'features'
    values={}
    for split in ('train','val'):
        values[split]={name:torch.from_numpy(np.load(root/f'{split}_{name}.npy',mmap_mode='c')) for name in ('cls','mean','labels')}
    return values


@torch.no_grad()
def exact_knn(train_f,train_y,val_f,val_y,device,args,ks=(1,10,20),temperature=.07):
    started=time.monotonic()
    maximum=max(ks)
    tr=F.normalize(train_f.to(device=device,dtype=torch.float32),dim=-1).half()
    va=F.normalize(val_f.to(device=device,dtype=torch.float32),dim=-1).half()
    ty=train_y.to(device=device,dtype=torch.long)
    vy=val_y.to(device=device,dtype=torch.long)
    hits={k:[0,0] for k in ks}
    predictions=[]
    for start in range(0,len(va),args.knn_val_chunk):
        query=va[start:start+args.knn_val_chunk]
        truth=vy[start:start+len(query)]
        best=torch.full((len(query),maximum),-1e4,device=device)
        best_labels=torch.zeros((len(query),maximum),device=device,dtype=torch.long)
        for train_start in range(0,len(tr),args.knn_train_chunk):
            sims=(query@tr[train_start:train_start+args.knn_train_chunk].T).float()
            n=min(maximum,sims.shape[1])
            sim,idx=torch.topk(sims,n,dim=-1,sorted=True)
            labels=ty[train_start+idx]
            merged=torch.cat((best,sim),-1)
            merged_labels=torch.cat((best_labels,labels),-1)
            best,indices=torch.topk(merged,maximum,dim=-1,sorted=True)
            best_labels=merged_labels.gather(1,indices)
        per_k=[]
        for k in ks:
            scores=torch.zeros((len(query),1000),device=device)
            scores.scatter_add_(1,best_labels[:,:k],torch.exp(best[:,:k]/temperature))
            top5=scores.topk(5,dim=-1).indices
            hits[k][0]+=int((top5[:,0]==truth).sum())
            hits[k][1]+=int((top5==truth[:,None]).any(-1).sum())
            per_k.append(top5.cpu().numpy())
        predictions.append(np.stack(per_k,1))
        if start%(args.knn_val_chunk*20)==0: print(f'[kNN] {start+len(query)}/{len(va)}',flush=True)
    result={f'k{k}':{'top1':round(100*hits[k][0]/len(va),3),'top5':round(100*hits[k][1]/len(va),3),'top1_hits':hits[k][0],'top5_hits':hits[k][1],'n':len(va)} for k in ks}
    result['elapsed_sec']=time.monotonic()-started
    return result,np.concatenate(predictions)


def readout(features,name):
    if name=='mean_cls':
        return tuple(make_concat_readout(features[split]['cls'],features[split]['mean']) for split in ('train','val'))
    return features['train'][name],features['val'][name]


def knn(args,identity,data_identity,output,device):
    protocol={'dataset':data_identity,'k':[1,10,20],'temperature':.07,'similarity':'exact_cosine_fp16_matrix_products',
              'readouts':['cls','mean','mean_cls'],'concat':'L2_normalize_each_component_then_concat',
              'val_chunk':args.knn_val_chunk,'train_chunk':args.knn_train_chunk}
    stage=Stage(output,'knn',identity,protocol)
    if stage.done(): return stage.summary()
    features=load_features(output)
    results={}
    artifacts=[]
    for name in ('cls','mean','mean_cls'):
        sub=Stage(stage.root,name,identity,protocol)
        if sub.done(): results[name]=sub.summary(); continue
        train,val=readout(features,name)
        result,predictions=exact_knn(train,features['train']['labels'],val,features['val']['labels'],device,args)
        np.savez(sub.root/'predictions.npz',top5=predictions,labels=features['val']['labels'].numpy(),ks=np.array([1,10,20]))
        sub.finish(result,['predictions.npz'])
        results[name]=result
        del train,val
        torch.cuda.empty_cache()
    for name in results:
        artifacts.extend([f'{name}/completion.json',f'{name}/summary.json',f'{name}/predictions.npz'])
    return stage.finish({'results':results},artifacts)


@torch.no_grad()
def evaluate_head(head,x,y,batch_size=4096):
    head.eval()
    top1=top5=0
    loss_sum=0.
    for start in range(0,len(x),batch_size):
        truth=y[start:start+batch_size]
        logits=head(x[start:start+batch_size].float())
        loss_sum+=float(F.cross_entropy(logits,truth,reduction='sum'))
        five=logits.topk(5,-1).indices
        top1+=int((five[:,0]==truth).sum())
        top5+=int((five==truth[:,None]).any(-1).sum())
    return {'top1':100*top1/len(x),'top5':100*top5/len(x),'loss':loss_sum/len(x),'n':len(x),'top1_hits':top1,'top5_hits':top5}


def plot_curve(rows,path,title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    axes[0].plot([r['epoch'] for r in rows],[r['train_loss'] for r in rows],label='Train CE')
    axes[0].plot([r['epoch'] for r in rows],[r['eval_loss'] for r in rows],label='Eval CE')
    axes[1].plot([r['epoch'] for r in rows],[r['top1'] for r in rows],label='Top-1')
    axes[1].plot([r['epoch'] for r in rows],[r['top5'] for r in rows],label='Top-5')
    for ax in axes: ax.set_xlabel('Head epoch'); ax.grid(alpha=.25); ax.legend()
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path); plt.close(fig)


def train_cached_head(train_x,train_y,eval_x,eval_y,device,stage,*,blr=.1,epochs=90,warmup_epochs=10,batch_size=4096,seed=44):
    if stage.done(): return stage.summary()
    torch.manual_seed(seed)
    started=time.monotonic()
    dim=train_x.shape[1]
    steps_per_epoch=len(train_x)//batch_size
    if steps_per_epoch<1: raise ValueError('Cached probe train split smaller than batch size')
    total_steps=steps_per_epoch*epochs
    warmup_steps=steps_per_epoch*warmup_epochs
    peak_lr=blr*batch_size/256
    tx=train_x.to(device=device,dtype=torch.float16)
    ty=train_y.to(device=device,dtype=torch.long)
    ex=eval_x.to(device=device,dtype=torch.float16)
    ey=eval_y.to(device=device,dtype=torch.long)
    head=nn.Sequential(nn.BatchNorm1d(dim,affine=False,eps=1e-6),nn.Linear(dim,1000)).to(device)
    nn.init.trunc_normal_(head[1].weight,std=.01); nn.init.zeros_(head[1].bias)
    optimizer=LARS(head.parameters(),lr=peak_lr,weight_decay=0.,momentum=.9)
    generator=torch.Generator(device=device).manual_seed(seed)
    resume_path=stage.root/'last.pt'
    rows=[]; step=0; first_epoch=0
    if resume_path.exists():
        saved=torch.load(resume_path,map_location=device,weights_only=False)
        if saved['contract_sha256']!=stage.digest: raise ValueError('Cached probe resume contract mismatch')
        head.load_state_dict(saved['head'],strict=True); optimizer.load_state_dict(saved['optimizer'])
        generator.set_state(saved['generator_state'].cpu())
        rows=saved['rows']; step=int(saved['step']); first_epoch=int(saved['epoch'])
    for ep in range(first_epoch,epochs):
        head.train()
        order=torch.randperm(len(tx),device=device,generator=generator)
        loss_total=0.
        for batch in range(steps_per_epoch):
            if step<warmup_steps: lr=peak_lr*(step+1)/max(1,warmup_steps)
            else: lr=.5*peak_lr*(1+math.cos(math.pi*(step-warmup_steps)/max(1,total_steps-warmup_steps)))
            for group in optimizer.param_groups: group['lr']=lr
            indices=order[batch*batch_size:(batch+1)*batch_size]
            logits=head(tx[indices].float()); loss=F.cross_entropy(logits,ty[indices])
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            loss_total+=float(loss.detach()); step+=1
        scores=evaluate_head(head,ex,ey)
        row={'epoch':ep+1,'step':step,'train_loss':loss_total/steps_per_epoch,'eval_loss':scores['loss'],'top1':scores['top1'],'top5':scores['top5'],'lr':lr}
        rows.append(row)
        with (stage.root/'metrics.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(row)); writer.writeheader(); writer.writerows(rows)
        atomic_torch_save(resume_path,{'contract_sha256':stage.digest,'head':head.state_dict(),'optimizer':optimizer.state_dict(),
                                    'generator_state':generator.get_state(),'epoch':ep+1,'step':step,'rows':rows})
        print(f'[cached LP {stage.root.name}] epoch={ep+1}/{epochs} top1={scores["top1"]:.3f}',flush=True)
    # Always the fixed final epoch is the reported/selected score, matching legacy.
    final=evaluate_head(head,ex,ey)
    atomic_torch_save(stage.root/'head_final.pt',{'head':head.state_dict(),'dim':dim,'epoch':epochs,'step':step,'contract_sha256':stage.digest})
    plot_curve(rows,stage.root/'curve.png',f'Cached 1-view LARS BLR={blr}')
    best=max(rows,key=lambda row:row['top1'])
    summary={'blr':blr,'peak_lr':peak_lr,'epochs':epochs,'steps':step,'train_n':len(tx),'eval_n':len(ex),
             'batch_size':batch_size,'seed':seed,'selection':f'final_epoch{epochs}','top1':round(final['top1'],3),'top5':round(final['top5'],3),
             'final':final,'best_descriptive_only':best,'elapsed_sec':time.monotonic()-started}
    return stage.finish(summary,['metrics.csv','curve.png','head_final.pt','last.pt'])


def cached_probe(args,identity,data_identity,output,device):
    protocol={'dataset':data_identity,'epochs':90,'warmup_epochs':10,'batch_size':4096,'seed':44,'head':'BN_nonaffine_eps1e-6+Linear',
              'optimizer':'LARS_momentum0.9_wd0_trust0.001','blr_candidates':[.05,.1,.2],'standard_blr':.1,'holdout_per_class':10,
              'selection':'maximum_final90_top1_on_train_only_holdout_ties_first_candidate','final_epoch':'90; best_val_is_descriptive_only',
              'concat':'L2_normalize_each_component_then_concat','readouts':['cls','mean','mean_cls']}
    stage=Stage(output,'cached_probe',identity,protocol)
    if stage.done(): return stage.summary()
    features=load_features(output)
    labels=features['train']['labels']; val_labels=features['val']['labels']
    holdout=torch.from_numpy(make_stratified_holdout_mask(labels.numpy(),10,44))
    if int(holdout.sum())!=10000: raise ValueError('Expected exactly 10K holdout')
    keep=~holdout
    np.save(stage.root/'holdout_indices.npy',np.flatnonzero(holdout.numpy()))
    results={}; artifacts=['holdout_indices.npy']
    for name in ('cls','mean','mean_cls'):
        train,val=readout(features,name)
        holdout_results={}
        fits=[]
        for blr in (.05,.1,.2):
            fit=Stage(stage.root,f'{name}_holdout_blr{blr}',identity,{**protocol,'readout':name,'blr':blr,'split':'train_minus_holdout_to_holdout'})
            score=train_cached_head(train[keep],labels[keep],train[holdout],labels[holdout],device,fit,blr=blr)
            holdout_results[str(blr)]=score['top1']; fits.append(fit)
        selected=float(max(holdout_results.items(),key=lambda pair:pair[1])[0])
        final_results={}
        for blr in dict.fromkeys((.1,selected)):
            fit=Stage(stage.root,f'{name}_full_blr{blr}',identity,{**protocol,'readout':name,'blr':blr,'split':'full_train_to_val'})
            score=train_cached_head(train,labels,val,val_labels,device,fit,blr=blr)
            final_results[str(blr)]=score; fits.append(fit)
        results[name]={'standard_blr01':final_results['0.1'],'holdout_selected':final_results[str(selected)],
                       'holdout_final_scores':holdout_results,'selected_blr':selected}
        for fit in fits:
            rel=fit.root.relative_to(stage.root)
            artifacts.extend(str(rel/path) for path in ('completion.json','summary.json','metrics.csv','curve.png','head_final.pt','last.pt'))
        del train,val
        torch.cuda.empty_cache()
    return stage.finish({'results':results,'note':'Frozen fixed-view LP; online augmentation LP is a separate stage. One pretraining seed, not independent seed replication.'},artifacts)
