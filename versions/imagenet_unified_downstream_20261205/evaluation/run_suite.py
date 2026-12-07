"""Single-GPU, single-model entrypoint; launcher owns GPU allocation."""
from __future__ import annotations
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from .common import (Stage, evaluation_source_hashes, read_model_entry, sha256_file,
                     verify_stage_completion, write_json)
from .adapter import ModelAdapter

STAGE_GROUPS={'layer1':['reconstruction','camera'],'layer2':['voc','bsds'],
              'layer3':['features','knn','cached_probe']}
STAGE_ORDER=['reconstruction','camera','voc','bsds','features','knn','cached_probe']


def arguments():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--model-id',required=True)
    parser.add_argument('--output-root',required=True)
    parser.add_argument('--stages',default='layer1,layer2,layer3')
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--data-root',default='/projects/xts0030/public/datasets/imagenet')
    parser.add_argument('--index-cache',default='/projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_index_v1.json.gz')
    parser.add_argument('--voc-root',default='/projects/xts0030/public/datasets/voc2012/VOCdevkit/VOC2012')
    parser.add_argument('--bsds-root',default='/projects/xts0030/public/datasets/bsds500/BSR/BSDS500/data')
    parser.add_argument('--bsds-vendor',default=os.environ.get('GMAE_BSDS_VENDOR','/projects/xts0030/public/cxx/planned_tasks/gmae_decoder_layers_six_models_20261121/vendor/py-bsds500'))
    parser.add_argument('--torch-home',default=os.environ.get('TORCH_HOME','/personal_fast_storage/GMAE/.cache/torch'))
    parser.add_argument('--batch-size',type=int,default=64)
    parser.add_argument('--feature-batch-size',type=int,default=256)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--bsds-workers',type=int,default=4)
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--knn-val-chunk',type=int,default=256)
    parser.add_argument('--knn-train-chunk',type=int,default=131072)
    parser.add_argument('--smoke-test',action='store_true')
    args=parser.parse_args()
    for key in ('batch_size','feature_batch_size','bsds_workers','threads','knn_val_chunk','knn_train_chunk'):
        if getattr(args,key)<1: parser.error(f'{key} must be positive')
    if args.workers<0: parser.error('workers must be nonnegative')
    return args


def data_sets(adapter,args):
    index_path=Path(args.index_cache)
    if not index_path.is_file(): raise FileNotFoundError(f'Immutable ImageNet index required: {index_path}')
    index=adapter.data.build_or_load_imagenet_index(Path(args.data_root),cache_path=index_path,strict_imagenet1k=True,is_rank0=False)
    transform=adapter.data.build_eval_transform(224)
    datasets={split:adapter.data.ImageNetPretrainDataset(Path(args.data_root),index[split],transform) for split in ('train','val')}
    identity={'root':str(Path(args.data_root).resolve()),'index_sha256':sha256_file(index_path),'counts':{key:len(value) for key,value in datasets.items()},
              'transform':'source.build_eval_transform(224), RGB01; model handles own normalization'}
    return datasets,identity


@torch.no_grad()
def smoke_test(adapter,dataset,args,identity,data_identity,output):
    from .layer2 import compute_layer_maps
    from .estimators import InceptionPool3, batch_ssim, make_ssim_window, evaluate_boundaries_bin
    protocol={'samples':2,'masks':[0.,.75],'batch_size':args.batch_size,'feature_batch_size':args.feature_batch_size,
              'native_parity_atol':2e-5,'dataset':data_identity,'checks':['native_render','encoder','variable_zero_count','layer_maps','BSDS_matching','Inception','SSIM','capacity']}
    stage=Stage(output,'smoke',identity,protocol)
    if stage.done(): return stage.summary()
    started=time.monotonic()
    images=torch.stack([dataset[i][0] for i in (0,100)]).to(adapter.device)
    indices=torch.tensor([0,100])
    results=[]
    for mask in (0.,.75):
        permutation=adapter.data.deterministic_patch_perm(1044,indices,adapter.model.num_patches).to(adapter.device) if mask else None
        state=adapter.decode(images,mask,permutation)
        actual=adapter.render(state)
        kwargs={'focal_length':adapter.focal,'scale_factor':adapter.scale,'masking_ratio':mask,'rand_perm':permutation,'return_imgs':True}
        if adapter.family=='count': kwargs['count_mode']='deterministic'
        with adapter.autocast(): expected=adapter.model(images,**kwargs)[1].float()
        error=float((actual-expected).abs().max())
        if not torch.isfinite(actual).all() or error>2e-5: raise ValueError(f'Native adapter parity failed mask={mask}: {error}')
        gaussian_copies=[tuple(x.clone() for x in values) for values in state['gaussians']]
        alternate=state['cameras'].mean(0).clone(); alternate[0]*=1.01
        adapter.render(state,alternate)
        if any(not torch.equal(x,y) for old,new in zip(gaussian_copies,state['gaussians']) for x,y in zip(old,new)):
            raise ValueError('Camera intervention mutated Gaussian tensors')
        results.append({'mask':mask,'max_abs_native_difference':error,'counts':state['counts'].cpu().tolist()})
    if adapter.family=='count':
        forced=torch.tensor([0,min(3,adapter.model.max_gaussians)],device=adapter.device)
        state=adapter.decode(images,.75,permutation,forced_counts=forced)
        actual=adapter.render(state)
        with adapter.autocast(): expected=adapter.model(images,focal_length=adapter.focal,scale_factor=adapter.scale,masking_ratio=.75,rand_perm=permutation,
                                                        forced_counts=forced,count_mode='deterministic',return_imgs=True)[1].float()
        if not torch.allclose(actual,expected,atol=2e-5,rtol=0) or not torch.equal(actual[0],torch.ones_like(actual[0])):
            raise ValueError('Zero/variable count parity failed')
        zero_maps=compute_layer_maps(adapter,state['gaussians'][0],state['cameras'][0],'smoke_zero')
        if any(np.any(value) for key,value in zero_maps.items() if key!='reconstruction'): raise ValueError('Zero-count layers must be all zero')
    state=adapter.decode(images[:1],0.,amp=False)
    maps=compute_layer_maps(adapter,state['gaussians'][0],state['cameras'][0],'smoke_layers')
    if maps['depth_L64'].shape!=(224,224): raise ValueError('Layer map shape mismatch')
    feature_cls,feature_mean=adapter.encode(images)
    if feature_cls.shape!=(2,768) or feature_mean.shape!=(2,768): raise ValueError('Unexpected encoder readout shape')
    boundary=np.zeros((16,16),dtype=bool); boundary[:,8]=True
    counts=evaluate_boundaries_bin(boundary,[boundary],max_dist=.0075,apply_thinning=True)
    if tuple(float(value) for value in counts)!=(16.,16.,16.,16.): raise ValueError(f'BSDS matching fixture failed: {counts}')
    inception=InceptionPool3(adapter.device)
    features=inception(images)
    if features.shape!=(2,2048) or not torch.isfinite(features).all(): raise ValueError('Inception check failed')
    ssim=batch_ssim(images,images,make_ssim_window(device=adapter.device))
    if not torch.allclose(ssim,torch.ones_like(ssim),atol=1e-6): raise ValueError('SSIM self-identity failed')
    del inception
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(adapter.device)
    capacity_batch=images[:1].expand(args.batch_size,-1,-1,-1).contiguous()
    capacity_state=adapter.decode(capacity_batch,0.)
    capacity_prediction=adapter.render(capacity_state)
    if not torch.isfinite(capacity_prediction).all(): raise ValueError('Reconstruction capacity probe nonfinite')
    reconstruction_peak=int(torch.cuda.max_memory_allocated(adapter.device))
    del capacity_batch,capacity_state,capacity_prediction
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(adapter.device)
    capacity_batch=images[:1].expand(args.feature_batch_size,-1,-1,-1).contiguous()
    capacity_features=adapter.encode(capacity_batch)
    if any(not torch.isfinite(value).all() for value in capacity_features): raise ValueError('Feature capacity probe nonfinite')
    feature_peak=int(torch.cuda.max_memory_allocated(adapter.device))
    summary={'status':'passed','model':adapter.meta,'native_parity':results,'feature_shape':list(feature_cls.shape),
             'bsds_fixture_counts':list(map(float,counts)),'reconstruction_peak_allocated_bytes':reconstruction_peak,
             'feature_peak_allocated_bytes':feature_peak,'elapsed_sec':time.monotonic()-started}
    return stage.finish(summary)


def main():
    args=arguments()
    os.environ['GMAE_BSDS_VENDOR']=args.bsds_vendor
    os.environ['TORCH_HOME']=args.torch_home
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name]=str(args.threads)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    if not torch.cuda.is_available() or not args.device.startswith('cuda'):
        raise RuntimeError('This execution entrypoint requires the allocated CUDA worker; CPU checks use evaluation.cpu_tests')
    torch.cuda.set_device(torch.device(args.device))
    entry=read_model_entry(args.manifest,args.model_id)
    adapter=ModelAdapter(entry,args.device)
    runtime={name:importlib.metadata.version(name) for name in ('torch','torchvision','numpy','scipy','scikit-image')}
    identity={'entry':entry,'evaluation_sources':evaluation_source_hashes(),'runtime':runtime,'tf32':True}
    datasets,data_identity=data_sets(adapter,args)
    output=Path(args.output_root)/entry['id']/'evaluation'
    selected=set()
    for name in args.stages.split(','):
        if name in STAGE_GROUPS: selected.update(STAGE_GROUPS[name])
        elif name in STAGE_ORDER: selected.add(name)
        else: raise ValueError(f'Unknown stage {name}')
    if args.smoke_test or 'reconstruction' in selected:
        weights=Path(torch.hub.get_dir())/'checkpoints/inception_v3_google-0cc3c7bd.pth'
        if not weights.is_file(): raise FileNotFoundError(f'Pre-staged Inception weight required: {weights}')
    if args.smoke_test:
        smoke_test(adapter,datasets['val'],args,identity,data_identity,output)
        return 0
    from . import layer1,layer2,layer3
    for stage in STAGE_ORDER:
        if stage not in selected: continue
        print(f'[{entry["id"]}] starting {stage}',flush=True)
        if stage=='reconstruction': layer1.reconstruction(adapter,datasets['val'],args,identity,data_identity,output)
        elif stage=='camera': layer1.camera_interventions(adapter,datasets['val'],args,identity,data_identity,output)
        elif stage=='voc': layer2.voc(adapter,args,identity,output)
        elif stage=='bsds': layer2.bsds(adapter,args,identity,output)
        elif stage=='features': layer3.extract_features(adapter,datasets,args,identity,data_identity,output)
        else:
            if not verify_stage_completion(output/'features',entry): raise ValueError('Completed matching feature cache required')
            # The remaining stages train only tiny heads or perform kNN.
            adapter.model.cpu(); torch.cuda.empty_cache()
            if stage=='knn': layer3.knn(args,identity,data_identity,output,adapter.device)
            else: layer3.cached_probe(args,identity,data_identity,output,adapter.device)
    write_json(output/'requested_stages_completed.json',{'model_id':entry['id'],'stages':[name for name in STAGE_ORDER if name in selected],
                                                        'all_completions_verified':all(verify_stage_completion(output/name,entry) for name in selected)})
    return 0


if __name__=='__main__':
    raise SystemExit(main())
