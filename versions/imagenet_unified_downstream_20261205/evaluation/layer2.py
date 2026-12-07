"""Historical zero-shot foreground/localization and boundary estimators.

These are not supervised semantic segmentation or object detection benchmarks.
"""
from __future__ import annotations
import concurrent.futures
import json
import multiprocessing
import os
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .common import Stage, sha256_file, write_json
from .estimators import (file_seed, load_letterboxed, unletterbox, edge_strength, sobel_strength,
                         segmentation_counts, bbox_from_mask, box_iou, load_voc_gt_boxes,
                         _score_bsds_one, precision_recall, summarize_boundaries)

LAYERS = (4,8,16,32,64)


def layer_cuts(k, layers):
    if k < 0 or layers < 1:
        raise ValueError('Invalid layer cardinality')
    return [(j*k)//layers for j in range(1,layers+1)]


@torch.no_grad()
def compute_layer_maps(adapter, gaussians, camera, key):
    """Slice fully decoded/canonicalized tensors; never decode a prefix again."""
    means = gaussians[0]
    k = len(means)
    white = torch.ones((*adapter.model.image_size,3),device=adapter.device)
    depth_order = torch.argsort(means[:,2],descending=False)
    ordered = tuple(value[depth_order] for value in gaussians)
    needed = sorted({cut for layers in LAYERS for cut in layer_cuts(k,layers)})
    renders = {0:white}
    for cut in needed:
        if cut:
            renders[cut] = adapter.render_one(tuple(value[:cut] for value in ordered),camera).clamp(0,1)
    out = {'reconstruction':renders[k].cpu().numpy()}
    for layers in LAYERS:
        result = torch.zeros(adapter.model.image_size,device=adapter.device,dtype=torch.uint8)
        previous = white
        for j,cut in enumerate(layer_cuts(k,layers)):
            current = renders[cut]
            result = torch.where((current-previous).abs().mean(-1)>.02,j+1,result)
            previous=current
        out[f'depth_L{layers}']=result.cpu().numpy()
    rng = np.random.default_rng(file_seed(key,seed=1044))
    order = torch.from_numpy(rng.permutation(k)).to(adapter.device)
    randomized=tuple(value[order] for value in gaussians)
    previous=white
    result=torch.zeros(adapter.model.image_size,device=adapter.device,dtype=torch.uint8)
    random_renders={0:white}
    for j,cut in enumerate(layer_cuts(k,16)):
        if cut not in random_renders:
            random_renders[cut]=adapter.render_one(tuple(value[:cut] for value in randomized),camera).clamp(0,1)
        current=random_renders[cut]
        result=torch.where((current-previous).abs().mean(-1)>.02,j+1,result)
        previous=current
    out['random_L16']=result.cpu().numpy()
    return out


def image_maps(adapter,path,key):
    image,geom=load_letterboxed(path)
    tensor=torch.from_numpy(image).permute(2,0,1)[None].to(adapter.device)
    state=adapter.decode(tensor,0.,amp=False)
    maps=compute_layer_maps(adapter,state['gaussians'][0],state['cameras'][0],key)
    return maps,geom,int(state['counts'][0])


def layer_protocol(adapter):
    return {"mask":0.,"precision":"fp32_historical_layer2", "layers":list(LAYERS),"size":224,"resize":"white_letterbox_bicubic_then_map_to_original",
            "cuts":"floor(j*K/L); zero/duplicate cuts permitted", "rgb_change_threshold":.02,"canonicalization":"full_set_once_before_prefix_slicing",
            "depth_order":"ascending_decoded_z", "random_control":"filename_sha_seed1044_native_z_retained", "model":adapter.meta}


@torch.no_grad()
def voc(adapter,args,identity,output):
    root=Path(args.voc_root)
    list_path=root/'ImageSets/Segmentation/val.txt'
    names=list_path.read_text().split()
    if len(names)!=1449 or len(set(names))!=1449:
        raise ValueError('VOC must contain the unique 1449-image segmentation validation list')
    protocol={**layer_protocol(adapter),"dataset_root":str(root),"list_sha256":sha256_file(list_path),"samples":1449,
              "foreground":"normalized_layer_rank > 0.5; complement reported separately", "bbox":"one_foreground_bbox_vs_best_gt; CorLoc0.5", "void_label":255}
    stage=Stage(output,'voc',identity,protocol)
    if stage.done(): return stage.summary()
    started=time.monotonic()
    rows=[]
    for i,name in enumerate(names):
        record=stage.root/'image_results'/f'{name}.json'
        if record.exists():
            row=json.loads(record.read_text())
            if row['id']!=name: raise ValueError('VOC partial cache id mismatch')
            rows.append(row)
            continue
        maps,geom,k=image_maps(adapter,root/'JPEGImages'/f'{name}.jpg',f'voc2012/val/{name}.jpg')
        truth=np.asarray(Image.open(root/'SegmentationClass'/f'{name}.png'))
        boxes=load_voc_gt_boxes(root/'Annotations'/f'{name}.xml')
        methods={}
        fg16=None
        for layers in LAYERS:
            ranks=unletterbox(maps[f'depth_L{layers}'].astype(np.float32)/layers,geom,nearest=True)
            fg=ranks>.5
            methods[f'depth_L{layers}']=segmentation_counts(fg,truth)
            methods[f'depth_L{layers}_complement']=segmentation_counts(~fg,truth)
            if layers==16: fg16=fg
        random_rank=unletterbox(maps['random_L16'].astype(np.float32)/16,geom,nearest=True)
        methods['random_L16']=segmentation_counts(random_rank>.5,truth)
        methods['all_foreground']=segmentation_counts(np.ones_like(truth,dtype=bool),truth)
        methods['all_background']=segmentation_counts(np.zeros_like(truth,dtype=bool),truth)
        box=bbox_from_mask(fg16)
        best_iou=max((box_iou(box,gt) for gt in boxes),default=None)
        row={'id':name,'K':k,'methods':methods,'gt_box_count':len(boxes),'best_box_iou':best_iou}
        write_json(record,row)
        rows.append(row)
        if (i+1)%100==0: print(f'[VOC] {i+1}/{len(names)}',flush=True)
    methods={}
    for name in rows[0]['methods']:
        records=[row['methods'][name] for row in rows]
        sums={key:sum(r[key] for r in records) for key in ('intersection','union','pred_fg','true_fg','valid_pixels')}
        methods[name]={'mean_image_iou':float(np.mean([r['iou'] for r in records])),
                       'mean_image_dice':float(np.mean([r['dice'] for r in records])),
                       'pooled_iou':sums['intersection']/max(1,sums['union']),
                       'pooled_dice':2*sums['intersection']/max(1,sums['pred_fg']+sums['true_fg']),**sums}
    all_box=[r['best_box_iou'] for r in rows if r['gt_box_count']]
    single=[r['best_box_iou'] for r in rows if r['gt_box_count']==1]
    detection={'images_with_boxes':len(all_box),'mean_best_box_iou_all':float(np.mean(all_box)) if all_box else None,
               'corloc_at_50_all':float(np.mean(np.asarray(all_box)>=.5)) if all_box else None,
               'single_object_count':len(single),'single_object_mean_box_iou':float(np.mean(single)) if single else None,
               'single_object_corloc_at_50':float(np.mean(np.asarray(single)>=.5)) if single else None}
    write_json(stage.root/'per_image.json',rows)
    return stage.finish({'samples':len(rows),'methods':methods,'detection_L16':detection,'elapsed_sec':time.monotonic()-started,
                         'scope':'zero-shot binary foreground and single-box localization; not semantic mIoU or detection mAP'},['per_image.json'])


def _score_cached_bsds(task):
    source,target,ann=map(Path,task)
    if target.exists():
        with np.load(target) as saved:
            return target.stem,{key:saved[key] for key in saved.files}
    with np.load(source) as data:
        edges={key:data[key] for key in data.files if key!='rgb'}
        rgb=data['rgb']
    scored=_score_bsds_one((str(ann),edges,rgb))
    target.parent.mkdir(parents=True,exist_ok=True)
    temporary=target.with_name(target.name+f'.tmp.{os.getpid()}')
    with temporary.open('wb') as stream: np.savez(stream,**scored)
    os.replace(temporary,target)
    return target.stem,scored


@torch.no_grad()
def bsds(adapter,args,identity,output):
    root=Path(args.bsds_root)
    paths=sorted((root/'images/test').glob('*.jpg'))
    if len(paths)!=200: raise ValueError('BSDS must contain 200 test images')
    vendor=Path(args.bsds_vendor)
    vendor_hashes={str(p.relative_to(vendor)):sha256_file(p) for p in sorted((vendor/'bsds').glob('*')) if p.suffix in {'.py','.so'}}
    if not vendor_hashes: raise ValueError('BSDS evaluator source seal is empty')
    protocol={**layer_protocol(adapter),'dataset_root':str(root),'samples':200,'filenames':[p.name for p in paths],'bsds_vendor_sha256':vendor_hashes,
              'max_dist':.0075,'thinning':True,'thresholds':'0.01..0.99','controls':['random_L16','reconstruction_sobel','reconstruction_canny_25_51'],
              'estimators':'historical_py_bsds500_ODS_interpolated_OIS_pooled_best_per_image_AP_grid101'}
    stage=Stage(output,'bsds',identity,protocol)
    if stage.done(): return stage.summary()
    started=time.monotonic()
    tasks=[]
    for i,path in enumerate(paths):
        inferred=stage.root/'inference_cache'/f'{path.stem}.npz'
        scored=stage.root/'score_cache'/f'{path.stem}.npz'
        ann=root/'groundTruth/test'/f'{path.stem}.mat'
        if not inferred.exists() and not scored.exists():
            maps,geom,_=image_maps(adapter,path,f'bsds500/test/{path.name}')
            edges={f'depth_L{layers}':unletterbox(edge_strength(maps[f'depth_L{layers}'],layers),geom) for layers in LAYERS}
            edges['random_L16']=unletterbox(edge_strength(maps['random_L16'],16),geom)
            edges['reconstruction_sobel']=unletterbox(sobel_strength(maps['reconstruction']),geom)
            edges['rgb']=np.stack([unletterbox(maps['reconstruction'][...,c],geom) for c in range(3)],-1)
            inferred.parent.mkdir(parents=True,exist_ok=True)
            temporary=inferred.with_name(inferred.name+'.tmp')
            with temporary.open('wb') as stream: np.savez_compressed(stream,**edges)
            os.replace(temporary,inferred)
        tasks.append((str(inferred),str(scored),str(ann)))
        if (i+1)%50==0: print(f'[BSDS inference] {i+1}/200',flush=True)
    scores=[]
    # spawn avoids forking a process with an initialized CUDA context.
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.bsds_workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        for i,(name,score) in enumerate(pool.map(_score_cached_bsds,tasks)):
            if name!=paths[i].stem: raise ValueError('BSDS ordering changed')
            scores.append(score)
            if (i+1)%25==0: print(f'[BSDS scoring] {i+1}/200',flush=True)
    methods={}
    for name in scores[0]:
        if name=='reconstruction_canny_fixed':
            recall,precision,f1=precision_recall(np.stack([s[name] for s in scores]).sum(0))
            methods[name]={'f1':float(f1),'recall':float(recall),'precision':float(precision)}
        else: methods[name]=summarize_boundaries([s[name] for s in scores])
    np.savez(stage.root/'per_image_counts.npz',ids=np.array([p.stem for p in paths]),**{name:np.stack([s[name] for s in scores]) for name in scores[0]})
    return stage.finish({'samples':200,'methods':methods,'elapsed_sec':time.monotonic()-started,
                         'scope':'zero-shot layer-change boundaries; not supervised edge detection'},['per_image_counts.npz'])
