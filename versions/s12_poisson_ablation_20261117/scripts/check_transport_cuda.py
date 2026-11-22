#!/usr/bin/env python3
"""Real gsplat short checks and forced maximum-K capacity; synthetic data only.

Invoke through launch_s12_reparam.sh --cuda-check, which owns GPU admission.
No formal pretraining checkpoint or completion receipt is produced here.
"""
import argparse
import contextlib
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--precision',choices=['fp32','bf16','both'],default='both')
    parser.add_argument('--capacity-batch-size',type=int,default=16)
    parser.add_argument('--max-gaussians',type=int,default=1024)
    parser.add_argument('--fixed-gaussians',type=int)
    parser.add_argument('--poisson-mode',choices=['transport_score','density_score'],default='transport_score')
    parser.add_argument('--count-cost',type=float,default=.001)
    args=parser.parse_args()
    if args.output.exists():parser.error('output receipt must be new')
    if args.capacity_batch_size<1 or args.max_gaussians<1:parser.error('capacity values must be positive')
    if args.fixed_gaussians is not None and (not 1 <= args.fixed_gaussians <= args.max_gaussians or args.count_cost != 0):
        parser.error('fixed K must be within capacity and count-cost must be zero')
    if args.poisson_mode == 'density_score' and args.fixed_gaussians is None:
        parser.error('density_score requires fixed K')
    if not os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-'):
        raise SystemExit('Use the guarded launcher with a single GPU UUID binding')
    import torch
    import gsplat
    from src.spatial_gmae import SpatialIntensityGMAE
    from src.intensity_gmae import bounded_poisson_statistics
    from src.poisson_relaxation import TotalCountSample
    from training.reparam_runtime import SamplingGenerators
    from training.reparam_objectives import continuous_objective,rate_gradient_norms
    from training.train_dynamic import MODEL_CONFIG, SOURCE_FILES, sha256
    torch.set_num_threads(4)
    device=torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(.75,device)
    reports=[]
    def forced_count(rates,maximum,mode='sample',generator=None):
        logits,_,expected=bounded_poisson_statistics(rates,maximum)
        totals=torch.full((len(rates),),maximum,device=rates.device,dtype=torch.long)
        return TotalCountSample(totals,logits.log_softmax(-1)[:,-1],expected)
    precisions=['fp32','bf16'] if args.precision=='both' else [args.precision]
    for precision in precisions:
        if precision=='bf16' and not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 unsupported')
        for capacity in (False,True):
            torch.manual_seed(44)
            torch.cuda.reset_peak_memory_stats(device)
            started=time.perf_counter()
            cfg=dict(MODEL_CONFIG) if capacity else dict(image_size=(32,32),patch_size=8,
                encoder_dim=32,encoder_depth=1,encoder_heads=4,encoder_dim_head=8,
                decoder_dim=32,decoder_depth=1,decoder_heads=4,decoder_dim_head=8,
                dropout=0,masking_ratio=.75)
            maximum=args.max_gaussians if capacity else 16
            batch=args.capacity_batch_size if capacity else 2
            fixed = (min(args.fixed_gaussians, maximum) if args.fixed_gaussians is not None else None)
            model=SpatialIntensityGMAE(**cfg,model_stage='dual_ca',poisson_mode=args.poisson_mode,
                fixed_gaussians=fixed,
                reader_heads=8 if capacity else 4,intensity_grid=(8,8) if capacity else (2,2),
                initial_expected_count=min(512,maximum) if capacity else 8,
                max_gaussians=maximum).to(device).train()
            optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
            streams=SamplingGenerators(device,44)
            images=torch.rand(batch,3,*cfg['image_size'],device=device)
            objective_args=argparse.Namespace(count_cost=args.count_cost,reference_budget=512.)
            reader_seen=False
            gradient_checks=[]
            for update in range(1 if capacity else 3):
                optimizer.zero_grad(set_to_none=True)
                amp=torch.autocast('cuda',dtype=torch.bfloat16) if precision=='bf16' else contextlib.nullcontext()
                forced=(patch('src.spatial_gmae.sample_total_count',side_effect=forced_count)
                        if capacity and fixed is None else contextlib.nullcontext())
                with forced,amp:
                    aux=model(images,return_aux=True,return_imgs=True,**streams.kwargs())
                    loss,_=continuous_objective(aux,objective_args,dict(value=0.2))
                if not torch.isfinite(loss) or not torch.isfinite(aux['reconstructions']).all():
                    raise FloatingPointError('nonfinite CUDA forward')
                norms=rate_gradient_norms(aux,objective_args,dict(value=0.2))
                coordinate_gradient = None
                if args.poisson_mode == 'density_score':
                    if aux['positions'].requires_grad or norms['position_rate_grad_norm'] != 0:
                        raise AssertionError('density score control leaked a pathwise rate gradient')
                    if norms['spatial_score_rate_grad_norm'] <= 0:
                        raise AssertionError('missing spatial score gradient')
                else:
                    coordinate_gradient=torch.autograd.grad(aux['reconstruction_loss_per_image'].mean(),
                        aux['positions'],retain_graph=True)[0]
                    if not torch.isfinite(coordinate_gradient).all() or not coordinate_gradient.abs().sum()>0:
                        raise AssertionError('real renderer has no finite nonzero coordinate gradient')
                    if norms['position_rate_grad_norm']<=0:raise AssertionError('no reconstruction path to rates')
                if fixed is not None and (norms['total_rate_grad_norm'] != 0 or not (aux['counts'] == fixed).all()):
                    raise AssertionError('fixed-count control used a total-score gradient or changed K')
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),float('inf'),error_if_nonfinite=True)
                reader_norm=sum(float(p.grad.abs().sum()) for p in model.intensity_reader.parameters() if p.grad is not None)
                reader_seen |= reader_norm>0
                optimizer.step()
                gradient_checks.append(dict(update=update+1,**norms,intensity_reader_gradient_sum=reader_norm,
                    coordinate_gradient_norm=float(coordinate_gradient.norm()) if coordinate_gradient is not None else None))
            if not capacity and not reader_seen:raise AssertionError('S1 reader stayed gradient-free after updates')
            torch.cuda.synchronize(device)
            kind = ('fixed_K_capacity' if fixed is not None else 'forced_maximum_K_capacity') if capacity else 'three_update_smoke'
            reports.append(dict(precision=precision,kind=kind,
                batch=batch,maximum=maximum,counts=aux['counts'].tolist(),mse=float(aux['reconstruction_loss_per_image'].mean()),
                gradients=gradient_checks,peak_allocated_mib=torch.cuda.max_memory_allocated(device)/2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved(device)/2**20,elapsed_seconds=time.perf_counter()-started))
            del model,optimizer,aux,loss,coordinate_gradient
            gc.collect();torch.cuda.empty_cache()
    receipt=dict(status='passed_real_cuda_checks',created_at=datetime.now(timezone.utc).isoformat(),
        torch=str(torch.__version__),gsplat=getattr(gsplat,'__version__','unknown'),
        gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES'],source_root=str(ROOT),checks=reports,
        poisson_mode=args.poisson_mode,fixed_gaussians=args.fixed_gaussians,count_cost=args.count_cost,
        source_sha256={name:sha256(ROOT/name) for name in SOURCE_FILES},
        formal_training_started=False,scope='synthetic short gradients and maximum K capacity only')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__=='__main__':main()
