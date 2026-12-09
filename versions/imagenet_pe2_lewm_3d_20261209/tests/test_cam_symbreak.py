#!/usr/bin/env python3
"""Section 8 acceptance suite; real CUDA checks are mandatory, never silently skipped.

Run with the repository .venv/bin/python. --only accepts the full test name or
its number (1..6). Receipts contain measurements, seeds and exact CLI commands.
CPU rasterizer tests check model wiring only; CUDA tests use actual gsplat.
"""
from __future__ import annotations
import argparse
import contextlib
import csv
import gc
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from unittest import mock

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
PKG = Path(__file__).resolve().parents[1]
REPO = PKG.parents[1]
BASE = REPO / 'versions/imagenet_paper_exact_v2_20261202'
ART = Path(os.environ.get('CAM_SYMBREAK_TEST_ARTIFACTS', str(REPO / 'work/cam_symbreak_acceptance_20261203')))
ART.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PKG))
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import default_collate
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode
from src import paper_exact_gmae as model_module
from training import imagenet_data as data

DATA_ROOT = Path('/projects/xts0030/public/datasets/imagenet')
INDEX = Path('/projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_index_v1.json.gz')
VARIANTS = ('fixed', 'camera_head', 'camera_token')
GAUSS_KEYS = ('means', 'quats', 'scales', 'opacities', 'colors')


def seed_all(seed=123):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def cuda_required():
    assert torch.cuda.is_available(), 'This acceptance suite requires the authorized local A100'
    assert 'A100' in torch.cuda.get_device_name(), torch.cuda.get_device_name()
    return torch.device('cuda:0')


def receipt(name, result):
    path = ART / (name + '.json')
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'receipt': str(path), **result}, allow_nan=False), flush=True)


def tiny_cfg(**kw):
    cfg = dict(image_size=(64,64), patch_size=16, encoder_dim=64,
               encoder_depth=2, encoder_heads=4, encoder_dim_head=16,
               decoder_dim=64, decoder_depth=2, decoder_heads=4,
               decoder_dim_head=16, num_gaussians=32, masking_ratio=.75,
               camera_model='pinhole', camera_z=5., quat_activation='sigmoid',
               normalize_encoder_input=True)
    cfg.update(kw); return cfg


def camera_cfg(full=False):
    return (dict(camera_dim=384, camera_heads=6, camera_reader_depth=1,
                 camera_trunk_depth=4, camera_iterations=4) if full else
            dict(camera_dim=32,camera_heads=4,camera_reader_depth=1,
                 camera_trunk_depth=2,camera_iterations=2))


def sym_cfg(**kw):
    cfg=dict(camera_shift_mode='principal_point',xy_bound=2.5,
             camera_max_log_focal_delta=1.2,camera_max_shift=1.5)
    cfg.update(kw); return cfg


def build(variant='camera_head', device='cuda', full=False, **kw):
    cfg = tiny_cfg(**kw)
    if full:
        cfg.update(image_size=(224,224), encoder_dim=768,encoder_depth=12,
                   encoder_heads=12,encoder_dim_head=64,decoder_dim=512,
                   decoder_depth=8,decoder_heads=16,decoder_dim_head=32,
                   num_gaussians=512)
    return model_module.build_paper_exact_gmae_model(
        variant,cfg,camera_cfg(full),init_seed=44,
        rasterizer_fn=dummy_rasterizer if str(device)=='cpu' else None).to(device)


def dummy_rasterizer(means,quats,scales,opacities,colors,viewmats,Ks,width,height,
                     covars=None,**kw):
    assert not viewmats.requires_grad and not Ks.requires_grad
    cov = covars.mean() if covars is not None else scales.mean()
    val=torch.sigmoid(means.mean(-2)+colors.mean(-2)+.1*opacities.mean()+.1*cov)
    rgb=val.reshape(*val.shape[:-1],1,1,1,3).expand(*val.shape[:-1],1,height,width,3).clone()
    return rgb,torch.ones_like(rgb[...,:1]),{}


def check_grads(m):
    absent=[n for n,p in m.named_parameters() if p.requires_grad and p.grad is None]
    bad=[n for n,p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not absent, f'unused parameters: {absent}'
    assert not bad, f'nonfinite gradients: {bad}'


def test_v2_backward_compat_step0_bit_identical():
    spec=importlib.util.spec_from_file_location('sealed_v2_model',BASE/'src/paper_exact_gmae.py')
    old=importlib.util.module_from_spec(spec); sys.modules[spec.name]=old;spec.loader.exec_module(old)
    rows=[]
    for device in ('cpu',cuda_required()):
        seed_all(91)
        imgs=torch.rand(2,3,64,64,device=device)
        perm=torch.rand(2,16,device=device).argsort(-1)
        outs=[]
        for v in VARIANTS:
            oldm=old.build_paper_exact_gmae_model(v,tiny_cfg(),camera_cfg(),init_seed=44,
                rasterizer_fn=dummy_rasterizer if str(device)=='cpu' else None).to(device)
            newm=build(v,device)
            for key,value in oldm.state_dict().items():
                assert torch.equal(value,newm.state_dict()[key]), (v,key)
            ctx=torch.autocast('cuda',dtype=torch.bfloat16) if str(device)!='cpu' else contextlib.nullcontext()
            with ctx:
                a=oldm(imgs,rand_perm=perm,return_imgs=True,return_aux=True)
                b=newm(imgs,rand_perm=perm,return_imgs=True,return_aux=True)
            assert torch.equal(a[0],b[0]), (v,device,'loss',a[0],b[0])
            assert torch.equal(a[1],b[1]), (v,device,'pixels',float((a[1]-b[1]).abs().max()))
            outs.append((b[0].detach().cpu(),b[1].detach().cpu()))
            rows.append(dict(device=str(device),variant=v,loss=float(b[0]),max_error=0.))
            del oldm,newm,a,b
        for x in outs[1:]:
            assert torch.equal(x[0],outs[0][0]) and torch.equal(x[1],outs[0][1])
    receipt('test1_step0',{'status':'passed','comparisons':rows})


def test_principal_point_m_matrix_and_batched_cuda_parity():
    device=cuda_required();seed_all(32)
    from gsplat import rasterization
    m=build(device=device,**sym_cfg())
    raw=torch.randn(3,48,14,device=device)
    means,quats,scales,opacities,colors=m.decode_gaussian_params(raw,.15)
    means=means.clone();means[:,0,:2]=100. # invisible Gaussian: radii<=0 path
    camera_params=torch.tensor([[-.38,.27,-.23],[.24,-.35,.19],[.71,.63,-.52]],device=device,requires_grad=True)
    cams=m._camera_from_parameters(camera_params,160.)
    observed=[]
    def checked(*args,**kw):
        assert not args[5].requires_grad and not args[6].requires_grad
        result=rasterization(*args,**kw)
        observed.append(bool((result[2]['radii']<=0).any()))
        return result
    m._custom_rasterizer_fn=checked
    # Enable TF32 deliberately: camera M / covariance computations must stay IEEE.
    old_tf=torch.backends.cuda.matmul.allow_tf32;torch.backends.cuda.matmul.allow_tf32=True
    try:
        m.batched_rasterize=False
        loop=m.render_view_batch(means,quats,scales,opacities,colors,focal_length=160.,cameras=cams)
        native=[]
        for i in range(3):
            f,px,py=cams[i].detach()
            K=torch.tensor([[1.,0.,32.],[0.,1.,32.],[0.,0.,1.]],device=device)
            K[0,0]=f;K[1,1]=f;K[0,2]=32*(1+px);K[1,2]=32*(1+py)
            V=torch.eye(4,device=device);V[2,3]=5.
            rgb,_,_=rasterization(means[i],quats[i],scales[i],opacities[i],colors[i],
                                  V[None],K[None],64,64,packed=False,backgrounds=torch.ones(1,3,device=device))
            native.append(rgb[0].permute(2,0,1))
        native=torch.stack(native)
        native_err=float((loop-native).abs().max());assert native_err<1e-5,native_err
        m.batched_rasterize=True
        batched=m.render_view_batch(means,quats,scales,opacities,colors,focal_length=160.,cameras=cams)
        batch_err=float((loop-batched).abs().max());assert batch_err<1e-5,batch_err
        target=torch.linspace(0,1,64,device=device)[None,None,None,:]
        ((batched-target).square().mean()).backward()
        assert torch.isfinite(camera_params.grad).all() and (camera_params.grad.abs().sum(0)>0).all()
        assert any(observed)
        # Orthogonal geometry modes also retain valid camera gradients.
        modes=[]
        for shift,zmode in [('world_xy','fixed'),('world_xy','dolly_zoom'),('principal_point','dolly_zoom')]:
            m.camera_shift_mode=shift;m.camera_z_mode=zmode
            p=camera_params.detach().clone().requires_grad_()
            out=m.render_view_batch(means,quats,scales,opacities,colors,focal_length=160.,cameras=m._camera_from_parameters(p,160.))
            out.square().mean().backward()
            assert torch.isfinite(p.grad).all() and (p.grad.abs().sum(0)>0).all()
            modes.append([shift,zmode])
        receipt('test2_rasterization',dict(status='passed',native_max_error=native_err,
            batched_max_error=batch_err,grad=camera_params.grad.tolist(),offscreen=True,modes=modes))
    finally:torch.backends.cuda.matmul.allow_tf32=old_tf


def _pair_batch(n=2,size=64):
    tr=data.PairedDualCropTransform(image_size=size,randaug_mode='none')
    seed_all(117)
    y,x=np.mgrid[:128,:160]
    image=Image.fromarray(np.stack((x,y,(x+y)%256),-1).astype(np.uint8))
    samples=[tr(image) for _ in range(n)]
    return default_collate(samples)


def test_scheme1_dual_crop_geometry_and_grad():
    errors=[]
    for sampling in ('nested','overlap'):
        tr=data.PairedDualCropTransform(image_size=64,sampling=sampling,randaug_mode='none')
        yy,xx=np.mgrid[:181,:239]
        im=Image.fromarray(np.stack([xx,yy,(xx+yy)%256],-1).astype(np.uint8))
        for seed in range(16):
            seed_all(seed);a,b,meta=tr(im)
            # Crop boxes are in the shared-flipped original coordinate system.
            ta,la,ha,wa=map(float,meta['crop_a']);tb,lb,hb,wb=map(float,meta['crop_b'])
            assert ha==wa and hb==wb
            alpha=float(meta['alpha_a2b']);bx=float(meta['beta_x_a2b']);by=float(meta['beta_y_a2b'])
            u=torch.linspace(max(la,lb),min(la+wa,lb+wb),31,dtype=torch.float64)
            v=torch.linspace(max(ta,tb),min(ta+ha,tb+hb),31,dtype=torch.float64)
            ua=(u-la)*64/wa;ub=(u-lb)*64/wb
            va=(v-ta)*64/ha;vb=(v-tb)*64/hb
            error=max(float((ub-32-alpha*(ua-32)-32*bx).abs().max()),
                      float((vb-32-alpha*(va-32)-32*by).abs().max()))
            assert error<1e-3,error;errors.append(error)
            assert abs(float(meta['alpha_b2a'])*alpha-1)<1e-6
            for key,top,left,h,w in [('box_in_a',ta,la,ha,wa),('box_in_b',tb,lb,hb,wb)]:
                oy0=max(ta,tb);oy1=min(ta+ha,tb+hb);ox0=max(la,lb);ox1=min(la+wa,lb+wb)
                expected=[max(0,min(64,math.ceil((oy0-top)*64/h+2))),max(0,min(64,math.ceil((ox0-left)*64/w+2))),
                          max(0,min(64,math.floor((oy1-top)*64/h-2))),max(0,min(64,math.floor((ox1-left)*64/w-2)))]
                assert meta[key].tolist()==expected,(meta[key],expected)
            src=TF.hflip(im) if bool(meta['hflipped']) else im
            for out,box in [(a,(ta,la,ha,wa)),(b,(tb,lb,hb,wb))]:
                expected=TF.to_tensor(TF.resized_crop(src,*map(int,box),[64,64],InterpolationMode.BICUBIC,antialias=True))
                assert torch.equal(out,expected)
    results=[]
    for device in ('cpu',cuda_required()):
        a,b,meta=_pair_batch();a=a.to(device);b=b.to(device);meta={k:v.to(device) for k,v in meta.items()}
        for variant in VARIANTS:
            m=build(variant,device,**sym_cfg())
            loss,aux=m.forward_dual_crop(a,b,meta,focal_length=160.,dual_cfg={})
            assert torch.isfinite(loss);loss.backward();check_grads(m)
            if variant=='fixed':assert float(aux['equiv_loss'])==0 and float(aux['anchor_loss'])==0
            results.append(dict(device=str(device),variant=variant,loss=float(loss)))
    receipt('test3_dual_crop',dict(status='passed',max_coordinate_error=max(errors),runs=results))


def _ddp_worker(rank,init_file,output,use_cuda=False):
    torch.set_num_threads(2);seed_all(123+rank)
    dist.init_process_group('gloo',init_method='file://'+init_file,rank=rank,world_size=2)
    device=cuda_required() if use_cuda else torch.device('cpu')
    rows=[]
    for variant in VARIANTS:
        model=build(variant,device,**sym_cfg())
        ddp=DistributedDataParallel(model,device_ids=[0] if use_cuda else None,find_unused_parameters=False)
        opt=torch.optim.SGD(ddp.parameters(),lr=.0001)
        for step in range(3):
            opt.zero_grad(set_to_none=True)
            imgs=torch.rand(2,3,64,64,device=device)
            valid=torch.zeros(2,3,device=device) if rank==0 or step==0 else torch.ones(2,3,device=device)
            loss,aux=ddp(imgs,focal_length=160.,return_aux=True,cam_sup_targets=torch.zeros(2,3,device=device),
                cam_sup_valid=valid,cam_sup_conf=torch.ones(2,device=device),cam_sup_cfg={'weight':.05,'detach_encoder':step==2})
            loss.backward();check_grads(model)
            assert torch.isfinite(loss)
            if variant!='fixed':assert model.camera_pose_head.pose_branch[-1].weight.grad.abs().sum()>0
            opt.step()
        rows.append(variant)
    Path(output+f'.rank{rank}.json').write_text(json.dumps(rows))
    dist.destroy_process_group()


def run_command(cmd,log,env=None):
    merged=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2')
    if env:merged.update(env)
    with (ART/log).open('w') as f:
        result=subprocess.run(list(map(str,cmd)),stdout=f,stderr=subprocess.STDOUT,env=merged,cwd=REPO)
    assert result.returncode==0, f'command failed ({result.returncode}): {cmd}; see {ART/log}'
    return str(ART/log)


def test_scheme2_exif_mock_crop_transform_and_sparse_ddp():
    # Tools operate on a small index retaining real ImageNet paths and row order.
    with gzip.open(INDEX,'rt') as f:full_index=json.load(f)
    chosen=[];sources=set()
    for row in full_index['train'][::101]:
        with Image.open(DATA_ROOT/row[0]) as im:
            ex=dict(im.getexif())
            with contextlib.suppress(Exception):ex.update(im.getexif().get_ifd(34665))
            source='f35' if ex.get(41989,0) else ('plane' if ex.get(37386,0) and ex.get(41486,0) and ex.get(41488,0) else None)
        if source:
            chosen.append(row);sources.add(source)
        if len(chosen)>=16 and sources=={'f35','plane'}:break
    assert sources=={'f35','plane'},sources
    rows=chosen+full_index['train'][:32]
    payload=dict(full_index);payload['train']=rows;payload['val']=full_index['val'][:8]
    payload['summary']=dict(full_index['summary'])
    for split in ('train','val'):
        payload['summary'][split+'_images']=len(payload[split])
        payload['summary'][split+'_paths_sha256']=data._sha256_lines([f'{p}\t{y}' for p,y in payload[split]])
    ix=ART/'real_subset_index.json.gz'
    with gzip.open(ix,'wt') as f:json.dump(payload,f)
    exif=ART/'real_subset_exif.npz';teacher=ART/'real_subset_mock.npz'
    for script,out,extra in [('extract_imagenet_exif_camera.py',exif,['--workers','2']),
                             ('extract_imagenet_teacher_camera.py',teacher,['--teacher','mock'])]:
        run_command([sys.executable,PKG/'tools'/script,'--data-root',DATA_ROOT,'--index-cache',ix,
                     '--output',out]+extra,script+'.log')
    with np.load(exif) as extracted:
        for confidence in (1.,.8):
            assert ((np.isclose(extracted['train_conf'],confidence)) & (extracted['train_valid']==1)).any()
    cache=data.CameraLabelCache(teacher,index_payload=payload)
    assert cache.get_train(0) is not None
    corrupt=dict(payload);corrupt['train']=list(reversed(payload['train']))
    try:data.CameraLabelCache(teacher,index_payload=corrupt)
    except ValueError:pass
    else:raise AssertionError('cache accepted wrong index SHA256')
    im=Image.new('RGB',(320,240),(32,64,128))
    tr=data.TrackedPretrainTransform(image_size=64,randaug_mode='none')
    with mock.patch.object(data.transforms.RandomResizedCrop,'get_params',return_value=(24,51,120,160)),mock.patch.object(data.random,'random',return_value=0.):
        _,target=tr(im,400.,True,.8)
    assert abs(target[0]-400*64/math.sqrt(120*160))<1e-5
    assert abs(target[1]+(320-102-160)/160)<1e-6
    assert abs(target[2]-(240-48-120)/120)<1e-6
    # Stronger distributed check: one rank entirely empty, another alternates labels.
    for use_cuda in (False,True):
        with tempfile.TemporaryDirectory(prefix='cam_sparse_ddp_') as td:
            init_file=str(Path(td)/'init');output=str(Path(td)/'result')
            mp.spawn(_ddp_worker,args=(init_file,output,use_cuda),nprocs=2,join=True)
            assert all(Path(output+f'.rank{r}.json').exists() for r in (0,1))
    device=cuda_required()
    cuda_rows=[]
    for variant in VARIANTS:
        m=build(variant,device,**sym_cfg())
        loss,aux=m(torch.rand(2,3,64,64,device=device),focal_length=160.,return_aux=True,
            cam_sup_targets=torch.zeros(2,3,device=device),cam_sup_valid=torch.zeros(2,3,device=device),
            cam_sup_conf=torch.ones(2,device=device),cam_sup_cfg={'weight':.05})
        loss.backward();check_grads(m)
        assert float(aux['cam_sup_loss'])==0.
        if variant!='fixed':assert m.camera_pose_head.pose_branch[-1].weight.grad.abs().sum()>0
        cuda_rows.append(variant)
    receipt('test4_weak_supervision',dict(status='passed',real_exif_sources=sorted(sources),
        real_index=str(ix),exif_cache=str(exif),mock_cache=str(teacher),ddp_ranks=2,ddp_devices=['cpu','cuda_gloo_same_A100'],cuda_variants=cuda_rows))


def circles(size=64):
    images=[]
    for i in range(8):
        image=Image.new('RGB',(size,size),'white');draw=ImageDraw.Draw(image)
        radius=[8,15,10,18][i%4];cx=[20,43,20,43][i%4];cy=20 if i<4 else 43
        draw.ellipse((cx-radius,cy-radius,cx+radius,cy+radius),fill=(30,65,110))
        images.append(image)
    return images


def _toy(scheme, backbone_lr=.003):
    seed_all(456)
    device=cuda_required();pil=circles();imgs=torch.stack([TF.to_tensor(i) for i in pil]).to(device)
    if scheme=='s1_dual_crop':
        # Both prescribed nested boxes contain the whole circle. This removes
        # truncation as a confounder from the 40-step mechanism experiment.
        pil=[]
        for i in range(8):
            image=Image.new('RGB',(128,128),'white');draw=ImageDraw.Draw(image)
            radius=[12,20,14,22][i%4];cx=48 if i%2==0 else 80;cy=48 if i<4 else 80
            draw.ellipse((cx-radius,cy-radius,cx+radius,cy+radius),fill=(30,65,110))
            pil.append(image)

    m=model_module.build_paper_exact_gmae_model('camera_head',
        tiny_cfg(**sym_cfg(canonical_mode='hard' if scheme=='s3_canon_hard' else 'none',num_gaussians=64,patch_size=8)),
        dict(camera_cfg(),camera_iterations=4),init_seed=44).to(device)
    # Fixture-only, image-independent visible-cloud initialization. The production
    # Xavier initialization and the original Step-0 parity test remain untouched.
    # Every parameter remains trainable and the camera's zero delta head is intact.
    with torch.no_grad():
        m.to_gaussians.weight[:3].mul_(.1)
        m.to_gaussians.bias[:3].zero_()
        m.to_gaussians.weight[7:10].zero_()
        m.to_gaussians.bias[7:10].fill_(math.log(.2/.8))
    cam_params=[];other=[]
    for n,p in m.named_parameters():
        (cam_params if n.startswith('camera_') else other).append(p)
    opt=torch.optim.AdamW([{'params':other,'lr':backbone_lr},{'params':cam_params,'lr':backbone_lr*.1}],weight_decay=.01)
    trace=[]
    pair=data.PairedDualCropTransform(image_size=64,randaug_mode='none')
    fixed_perm=torch.tensor([i for i in range(64) if (i//8)%2!=0 or i%2!=0]+[i for i in range(64) if (i//8)%2==0 and i%2==0],device=device).repeat(8,1)
    if scheme=='s1_dual_crop':
        boxes=((0,0,128,128),(8,24,96,96))
        a,b,meta=default_collate([pair(im,boxes=boxes if i%2==0 else boxes[::-1],hflipped=False) for i,im in enumerate(pil)])
        a=a.to(device);b=b.to(device);meta={k:v.to(device) for k,v in meta.items()}


    evaluation_images=torch.cat((a,b),0) if scheme=='s1_dual_crop' else imgs
    evaluation_perm=torch.cat((fixed_perm,fixed_perm.roll(1,-1)),0) if scheme=='s1_dual_crop' else fixed_perm
    with torch.no_grad():
        initial_state=m.predict_view_state(evaluation_images,focal_length=160.,scale_factor=1.,rand_perm=evaluation_perm)
        initial_pred=m.render_view_batch(*[initial_state[k] for k in GAUSS_KEYS],focal_length=160.,cameras=initial_state['cameras'])
        initial_white_fraction=float((initial_pred>=.999).all(1).float().mean())
        assert torch.equal(initial_state['cameras'][:,0],torch.full_like(initial_state['cameras'][:,0],160.))
        assert not initial_state['cameras'][:,1:].any()
    for step in range(40):
        # A fixed warmup/cosine schedule finishes at a small LR; never select a
        # checkpoint using counterfactual metrics or extend the 40-step budget.
        lr_factor=min((step+1)/5.,1.)*(.2+.8*.5*(1+math.cos(math.pi*max(step-4,0)/35)))
        opt.param_groups[0]['lr']=backbone_lr*lr_factor
        opt.param_groups[1]['lr']=backbone_lr*.1*lr_factor
        opt.zero_grad(set_to_none=True)
        if scheme=='s1_dual_crop':
            loss,aux=m.forward_dual_crop(a,b,meta,focal_length=160.,rand_perm=(fixed_perm,fixed_perm.roll(1,-1)),dual_cfg={
                'xview_loss_weight':.5*min((step+1)/10,1.),'equiv_loss_weight':.1,'cam_anchor_weight':.001})
        else:loss,aux=m(imgs,focal_length=160.,return_aux=True,rand_perm=fixed_perm)
        assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        trace.append(float(loss))
    m.eval()
    eval_perm=fixed_perm
    if scheme=='s1_dual_crop':
        # Evaluate every trained view, with its actual training mask, in one
        # common 16-view counterfactual distribution (eight source images).
        imgs=torch.cat((a,b),0);eval_perm=torch.cat((fixed_perm,fixed_perm.roll(1,-1)),0)
    with torch.no_grad():
        state=m.predict_view_state(imgs,focal_length=160.,scale_factor=1.,rand_perm=eval_perm)
        cams=state['cameras'];args=[state[k] for k in GAUSS_KEYS]
        pred=m.render_view_batch(*args,focal_length=160.,cameras=cams)
        mean=m.render_view_batch(*args,focal_length=160.,cameras=cams.mean(0,keepdim=True).expand_as(cams))
        cv=float(cams[:,0].std(unbiased=False)/cams[:,0].mean())
        shift=float(cams[:,1:].std(0,unbiased=False).square().sum().sqrt())
        delta=float((mean-imgs).square().mean()-(pred-imgs).square().mean())
    result=dict(scheme=scheme,steps=40,data_seed=456,model_init_seed=44,focal_cv=cv,shift_rms=shift,cf_delta_mse=delta,
                initial_white_fraction=initial_white_fraction,final_white_fraction=float((pred>=.999).all(1).float().mean()),
                toy_initialization='means weight x0.1, means bias0; scale head weight0 and bias logit(0.2); camera zero delta unchanged; all parameters trainable',background_rgb=[255,255,255],
                render_min=float(pred.min()),render_max=float(pred.max()),opacity_mean=float(state['opacities'].mean()),
                means_xy_abs_mean=float(state['means'][...,:2].abs().mean()),
                pred_full_mse=float((pred-imgs).square().mean()),mean_cam_full_mse=float((mean-imgs).square().mean()),
                loss_trace=trace,cameras=cams.cpu().tolist(),optimizer='AdamW',backbone_lr=backbone_lr,camera_lr=backbone_lr*.1,camera_lr_scale=.1,
                image_size=64,num_gaussians=64,patch_size=8,camera_iterations=4,masking_ratio=.75,evaluation_visible_grid='even rows and columns',
                dual_pairs='fixed full-circle nested crops; alternating role order' if scheme=='s1_dual_crop' else None,
                lr_schedule='5-step warmup plus cosine to 20 percent; final step only',
                equiv_loss_weight=.1 if scheme=='s1_dual_crop' else 0.,
                evaluation_images='all 16 views A+B from eight source circles' if scheme=='s1_dual_crop' else 'original eight circles',
                interpretation='40-step mechanism overfit smoke; not ImageNet efficacy or generalization')
    receipt('toy_'+scheme,result)
    assert cv>.03,(scheme,'focal_cv',cv)
    assert shift>.03,(scheme,'shift_rms',shift)
    assert delta>0,(scheme,'cf_delta_mse',delta)
    return result


def test_scheme3_canonical_hard_invariants_and_symmetry_break_toy():
    device=cuda_required();seed_all(71);m=build(device=device,**sym_cfg(canonical_mode='hard'))
    raw=torch.randn(8,512,14,device=device)
    means,q,s,o,c,stats=m.decode_gaussian_params(raw,return_stats=True)
    w=(o+1e-4)/(o+1e-4).sum(-1,keepdim=True)
    centroid=(w[...,None]*means).sum(-2)
    r=(w*means[...,:2].square().sum(-1)).sum(-1).sqrt()
    g=(w[...,None]*s.log()).sum(-2).mean(-1).exp()
    assert centroid.abs().max()<1e-5
    assert (r-.7).abs().max()<1e-4
    assert (g-.08).abs().max()<1e-4
    assert (means[...,2]+5).min()>2.5
    distant=torch.randn(8,20,14,device=device);distant[...,:3]=100.;distant[...,10]=math.log(1e-4/(1-1e-4))
    augmented=m.decode_gaussian_params(torch.cat([raw,distant],1),return_stats=True)
    oo=augmented[3];ww=(oo+1e-4)/(oo+1e-4).sum(-1,keepdim=True)
    assert ((ww[...,None]*augmented[0]).sum(-2)).abs().max()<1e-5
    # Low opacity points shift the visible cloud by at most their bounded mass.
    effective_shift=(augmented[0][:,:512]-means).abs().mean()
    assert effective_shift<1e-3,effective_shift
    invariants=dict(centroid_max=float(centroid.abs().max()),radius_max_error=float((r-.7).abs().max()),
                    scale_max_error=float((g-.08).abs().max()),distractor_mean_shift=float(effective_shift))
    del m,raw,means,q,s,o,c,stats,augmented;gc.collect();torch.cuda.empty_cache()
    results=[_toy(scheme) for scheme in ('s1_dual_crop','s3_canon_hard')]
    receipt('test5_canonical_toy',dict(status='passed',invariants=invariants,toys=results))


def _capacity():
    device=cuda_required();seed_all(44)
    with gzip.open(INDEX,'rt') as f:idx=json.load(f)
    pil=[]
    for p,_ in idx['train'][:128]:
        with Image.open(DATA_ROOT/p) as im:pil.append(im.convert('RGB'))
    records=[]
    for scheme,bs in [('s1_dual_crop',64),('s2_weak_sup',128),('s3_canon_hard',128)]:
        gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        m=build(device=device,full=True,**sym_cfg(canonical_mode='hard' if scheme=='s3_canon_hard' else 'none',batched_rasterize=scheme=='s1_dual_crop'))
        opt=torch.optim.AdamW(m.parameters(),lr=1e-5,betas=(.9,.95))
        if scheme=='s1_dual_crop':
            tr=data.PairedDualCropTransform(randaug_mode='photometric')
            a,b,meta=default_collate([tr(im) for im in pil[:bs]])
            a=a.to(device);b=b.to(device);meta={k:v.to(device) for k,v in meta.items()}
        elif scheme=='s2_weak_sup':
            tr=data.TrackedPretrainTransform(randaug_mode='photometric')
            values=[tr(im,float(max(im.size)),True,1.) for im in pil[:bs]]
            a=torch.stack([x[0] for x in values]).to(device)
            targets=torch.tensor([[math.log(v[1][0]/320.),v[1][1],v[1][2]] for v in values],device=device)
        else:
            tr=data.build_pretrain_transform(224)
            a=torch.stack([tr(im) for im in pil[:bs]]).to(device)
        trace=[];torch.cuda.synchronize();start=time.monotonic()
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                if scheme=='s1_dual_crop':loss,aux=m.forward_dual_crop(a,b,meta,dual_cfg={})
                elif scheme=='s2_weak_sup':loss,aux=m(a,return_aux=True,cam_sup_targets=targets,
                    cam_sup_valid=torch.ones(bs,3,device=device),cam_sup_conf=torch.ones(bs,device=device),cam_sup_cfg={'weight':.05})
                else:loss,aux=m(a,return_aux=True)
            assert torch.isfinite(loss);loss.backward();check_grads(m)
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();trace.append(float(loss))
        torch.cuda.synchronize();elapsed=time.monotonic()-start
        record=dict(scheme=scheme,batch_size=bs,steps=2,precision='bf16',peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,source_images_per_second=bs*2/elapsed,
                    elapsed_seconds=elapsed,loss=trace,model='ViT-B 768d-12L / 512d-8L / 512 Gaussians')
        assert record['peak_reserved_gib']<80,record
        records.append(record);receipt('capacity_'+scheme,record)
        del m,opt,a,loss,aux
        if scheme=='s1_dual_crop':del b,meta
    gc.collect();torch.cuda.empty_cache()
    return records


def _resume_and_presets():
    # Actual ImageNet photos, isolated small imagefolder and cache; no source data modification.
    root=Path(tempfile.mkdtemp(prefix='cli_acceptance_',dir=ART));ds=root/'data'
    with gzip.open(INDEX,'rt') as f:ix=json.load(f)
    for split,n in [('train',24),('val',8)]:
        (ds/split/'class0').mkdir(parents=True)
        for i,(p,_) in enumerate(ix[split][:n]):
            (ds/split/'class0'/f'{i:03d}.JPEG').symlink_to(DATA_ROOT/p)
    out=root/'run'
    common=[sys.executable,PKG/'training/train_cam_symbreak_ddp.py','--variant','camera_token','--data-root',ds,
        '--no-strict-imagenet1k','--outdir',out,'--image-size','64','--patch-size','16',
        '--encoder-dim','64','--encoder-depth','2','--encoder-heads','4','--encoder-dim-head','16',
        '--decoder-dim','64','--decoder-depth','2','--decoder-heads','4','--decoder-dim-head','16',
        '--camera-dim','32','--camera-heads','4','--camera-trunk-depth','2','--camera-iterations','2',
        '--num-gaussians','32','--epochs','2','--warmup-epochs','1','--per-gpu-batch-size','4',
        '--grad-accum-steps','2','--expected-world-size','1','--expected-effective-batch-size','8',
        '--val-samples','8','--cf-eval-samples','8','--val-batch-size','4','--workers','0','--threads','2',
        '--precision','bf16','--camera-shift-mode','principal_point','--xy-bound','2.5',
        '--canonical-mode','soft','--dual-crop','--dual-crop-randaug','none','--focal-length','160',
        '--save-every-steps','1','--log-every-steps','1']
    run_command(common+['--max-steps','2'],'resume_phase1.log')
    assert (out/'last.pt').is_file()
    run_command(common+['--auto-resume'],'resume_phase2.log')
    comp=json.loads((out/'completion.json').read_text())
    assert comp['step']==6 and comp['full_epochs_completed']==2,comp
    with (out/'metrics.csv').open() as f:rows=list(csv.DictReader(f))
    csv_required='train_xview_mse train_equiv_loss train_anchor_loss train_cam_sup_loss train_canon_loss val_focal_cv val_shift_rms val_cf_pred_cam_mse val_cf_mean_cam_mse val_cf_delta_mse val_cf_shuffle_delta_mse val_gauss_centroid_xy_rms val_gauss_centroid_z_abs val_gauss_rxy_mean val_gauss_rxy_std val_gauss_gscale_mean val_gauss_gscale_std val_dual_xview_mse val_dual_logf_mae val_dual_shift_mae val_dual_focal_corr val_cam_sup_logf_mae val_cam_sup_focal_corr val_cam_sup_shift_mae'.split()
    assert rows and set(csv_required)<=set(rows[0]),set(csv_required)-set(rows[0])
    assert any(r['val_cf_pred_cam_mse'] and math.isfinite(float(r['val_cf_pred_cam_mse'])) for r in rows)
    assert (out/'events.jsonl').is_file() and (out/'progress.json').is_file()
    continuous=root/'continuous'
    contiguous_cmd=list(common);contiguous_cmd[contiguous_cmd.index('--outdir')+1]=continuous
    run_command(contiguous_cmd,'resume_continuous.log')
    resumed=torch.load(out/'last.pt',map_location='cpu')
    uninterrupted=torch.load(continuous/'last.pt',map_location='cpu')
    weight_key='model' if 'model' in resumed else 'model_state_dict'
    errors={k:float((v-uninterrupted[weight_key][k]).abs().max()) for k,v in resumed[weight_key].items() if v.is_floating_point()}
    repeat=root/'continuous_repeat'
    repeat_cmd=list(contiguous_cmd);repeat_cmd[repeat_cmd.index('--outdir')+1]=repeat
    run_command(repeat_cmd,'resume_continuous_repeat.log')
    repeated=torch.load(repeat/'last.pt',map_location='cpu')
    repeat_error=max(float((v-repeated[weight_key][k]).abs().max()) for k,v in uninterrupted[weight_key].items() if v.is_floating_point())
    resume_error=max(errors.values())
    # gsplat backward uses CUDA atomic accumulation; even uninterrupted replicas
    # need not be bit-identical. Step-0 rendering above remains strict torch.equal.
    assert resume_error <= max(1e-6, 4*repeat_error) and resume_error < 1e-5, (resume_error, repeat_error)
    for ck in (uninterrupted,repeated):
        for key in ('epoch','next_micro_batch','step'):
            assert resumed[key]==ck[key], (key,resumed[key],ck[key])
        assert resumed['lr_schedule']==ck['lr_schedule']
        for idx,state in resumed['optimizer']['state'].items():
            assert torch.equal(state['step'],ck['optimizer']['state'][idx]['step'])
    resume_numerics=dict(resume_max_weight_error=resume_error,continuous_repeat_max_weight_error=repeat_error,
                         cause='gsplat backward atomic accumulation; exact step/epoch/schedule/optimizer counts')
    del resumed,uninterrupted,repeated

    configs=json.loads((out/'config.json').read_text())
    # Required invariant coverage is introspected from the actual trainer.
    from training import train_cam_symbreak_ddp as trainer
    required='camera_shift_mode camera_z_mode camera_max_log_focal_delta camera_max_shift xy_bound batched_rasterize dual_crop dual_crop_sampling dual_crop_symmetric dual_crop_randaug dual_crop_min_overlap xview_loss_weight xview_warmup_epochs xview_detach_gaussians equiv_loss_weight equiv_shift_weight cam_anchor_weight cam_sup_cache cam_sup_geom_mode cam_sup_focal_ref cam_sup_weight cam_sup_focal_weight cam_sup_shift_weight cam_sup_huber_beta cam_sup_randaug cam_sup_detach_encoder cam_sup_sparse_scale canonical_mode canonical_weight_mode canonical_hard_scale_mode canonical_r0 canonical_s0 canonical_s_delta_max canon_center_weight canon_spread_weight canon_scale_weight canon_svar_weight canon_warmup_epochs cf_eval_samples cf_eval_every_epochs cam_sup_cache_sha256'.split()
    assert set(required)<=set(trainer.RESUME_INVARIANT_KEYS),set(required)-set(trainer.RESUME_INVARIANT_KEYS)
    assert set(required)<=set(configs),set(required)-set(configs)
    # Use full ImageNet index with a structurally valid deterministic mock cache; do not claim physical labels.
    fullmock=ART/'full_index_mock_preflight.npz'
    arrays={};md={'format_version':1,'provider':'synthetic_mock_preflight','created_at':'2026-12-03T00:00:00Z','train_median_norm_focal':1.}
    for split in ('train','val'):
        n=len(ix[split]);arrays[split+'_focal_px']=np.full(n,256.,np.float32)
        arrays[split+'_orig_wh']=np.full((n,2),256,np.uint16);arrays[split+'_valid']=np.ones(n,np.uint8)
        arrays[split+'_conf']=np.ones(n,np.float32);md[split+'_paths_sha256']=ix['summary'][split+'_paths_sha256'];md[split+'_valid_count']=n
    arrays['metadata_json']=np.array(json.dumps(md));np.savez_compressed(fullmock,**arrays)
    presets=['baseline_v2','s1_dual_crop','s2_weak_sup','s3_canon_soft','s3_canon_hard','s13_dual_canon_soft']
    logs=[]
    for p in presets:
        cmd=['bash',REPO/'scripts/launch_imagenet_pe2_cam_symbreak_1x8.sh','--check-only',p]
        if p=='s2_weak_sup':cmd+=['--cam-sup-cache',fullmock]
        log=run_command(cmd,'preflight_'+p+'.log');logs.append(log)
        reports=Path(log).read_text();decoder=json.JSONDecoder();parsed=[]
        while reports.strip():
            report,end=decoder.raw_decode(reports.lstrip());parsed.append(report);reports=reports.lstrip()[end:]
        assert len(parsed)==3 and {r['variant'] for r in parsed}==set(VARIANTS)
        for report in parsed:
            assert report['status']=='preflight_ok' and report['effective_batch_size']==4096
            assert abs(report['peak_lr']-.0016)<1e-12
            assert report['per_gpu_batch_size']==(64 if p in ('s1_dual_crop','s13_dual_canon_soft') else 128)

    return dict(outdir=str(out),completion=comp,resume_numerics=resume_numerics,preset_logs=logs,commands=[list(map(str,common+['--max-steps','2'])),list(map(str,common+['--auto-resume']))])


def test_real_cuda_capacity_and_autoresume():
    capacities=_capacity();resume=_resume_and_presets()
    before=json.loads((ART/'baseline_before.json').read_text())
    after={str(p.relative_to(BASE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(BASE.rglob('*')) if p.is_file()}
    assert before==after,'Original sealed directory changed'
    receipt('test6_capacity_autoresume',dict(status='passed',capacities=capacities,resume=resume,original_package_unchanged=True))


TESTS=[test_v2_backward_compat_step0_bit_identical,test_principal_point_m_matrix_and_batched_cuda_parity,
       test_scheme1_dual_crop_geometry_and_grad,test_scheme2_exif_mock_crop_transform_and_sparse_ddp,
       test_scheme3_canonical_hard_invariants_and_symmetry_break_toy,test_real_cuda_capacity_and_autoresume]


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--only',nargs='+');args=parser.parse_args()
    torch.set_num_threads(2)
    selected=TESTS if not args.only else [t for i,t in enumerate(TESTS,1) if str(i) in args.only or t.__name__ in args.only]
    run_id=str(time.time_ns())
    summary_path=ART/'acceptance_summary.json'
    if summary_path.exists():
        history=ART/'summary_history';history.mkdir(exist_ok=True)
        (history/(run_id+'_previous.json')).write_text(summary_path.read_text())
    outcomes=[];active_test='source_preflight';source_snapshot={}
    common=dict(run_id=run_id,selected_tests=[t.__name__ for t in selected],python=sys.executable,
                torch=torch.__version__,gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None)
    receipt('acceptance_summary',dict(status='running',tests=[],all_six=False,**common))
    try:
        assert selected,'No tests selected'
        snapshot={str(p.relative_to(BASE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(BASE.rglob('*')) if p.is_file()}
        baseline_receipt=ART/'baseline_before.json'
        if not baseline_receipt.exists():baseline_receipt.write_text(json.dumps(snapshot,indent=2)+'\n')
        else:assert json.loads(baseline_receipt.read_text())==snapshot,'Original baseline changed before tests'
        seal=json.loads((BASE/'source_seal.json').read_text())
        for file,expected in seal['files'].items():assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==expected, file
        source_snapshot={str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(PKG.rglob('*')) if p.is_file() and p.suffix in ('.py','.sh')}
        for test in selected:
            active_test=test.__name__
            print('[RUN] '+active_test,flush=True);start=time.monotonic()
            test();gc.collect();torch.cuda.empty_cache()
            outcomes.append(dict(test=active_test,status='passed',seconds=time.monotonic()-start))
            receipt('acceptance_summary',dict(status='running',tests=outcomes,all_six=False,
                                             active_test=active_test,source_sha256=source_snapshot,**common))
            print('[PASS] '+active_test,flush=True)
        active_test='source_postflight'
        assert source_snapshot=={str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(PKG.rglob('*')) if p.is_file() and p.suffix in ('.py','.sh')},'Source modified during test run'
    except BaseException as error:
        receipt('acceptance_summary',dict(status='failed',tests=outcomes,all_six=False,
                failed_test=active_test,error=repr(error),source_sha256=source_snapshot,**common))
        raise
    receipt('acceptance_summary',dict(status='passed',tests=outcomes,all_six=len(selected)==6,
                                     source_sha256=source_snapshot,**common))


if __name__=='__main__':main()
