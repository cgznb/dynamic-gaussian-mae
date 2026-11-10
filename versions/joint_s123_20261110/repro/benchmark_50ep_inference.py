#!/usr/bin/env python3
"""Bounded read-only inference benchmark of three completed GMAE models.

Results describe a shared A100 with an existing BST workload, not exclusive-GPU
latency or a controlled training-speed experiment. No training state is changed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from repro.train_celeba import CelebA, MODEL_CONFIG, atomic_json, parse_partitions, sha256, utc_now
from src.gmae import GMAE
from src.intensity_gmae import IntensityGMAE

STORAGE = Path('/projects/xts0030/public/cxx/gaussian_mae')
EXPERIMENT = STORAGE / 'experiments/intensity_poisson_20261105'


def telemetry():
    result = {}
    for name, fields in [('gpus', 'index,uuid,name,utilization.gpu,memory.used,memory.free'),
                         ('compute_apps', 'gpu_uuid,pid,used_memory')]:
        flag = '--query-gpu=' if name == 'gpus' else '--query-compute-apps='
        p = subprocess.run(['nvidia-smi', flag + fields, '--format=csv'],
                           text=True, capture_output=True, check=False)
        result[name] = p.stdout.strip()
        if p.returncode:
            result[name + '_error'] = p.stderr.strip()
    return result


def load_verified(path, device, dynamic):
    before = sha256(path)
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    if before != sha256(path):
        raise ValueError('Checkpoint changed during benchmark setup')
    for name in ['src/gmae.py', 'src/intensity_gmae.py']:
        expected = ckpt['config']['source_sha256'].get(name)
        if expected is not None and expected != sha256(ROOT / name):
            raise ValueError('Runtime model source differs from checkpoint: ' + name)
    config = ckpt['config']
    if dynamic:
        model = IntensityGMAE(**config.get('model', MODEL_CONFIG), **config['intensity_model'])
    else:
        model = GMAE(**config.get('model', MODEL_CONFIG))
    model.load_state_dict(ckpt['model'], strict=True)
    info = dict(checkpoint=str(path), sha256=before, step=ckpt['step'], epoch=ckpt['epoch'],
                parameter_count=sum(p.numel() for p in model.parameters()))
    return model.to(device).eval(), info


@torch.inference_mode()
def forward(model, images, dynamic, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        if dynamic:
            return model(images, return_aux=True, return_imgs=True, return_mask=True,
                         count_mode='deterministic')
        return model(images, return_imgs=True, return_mask=True, loss_reduction='mean')


def get_output(output, dynamic):
    if dynamic:
        return output['reconstructions'], output['mask'], output['counts']
    return output[1], output[4], None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, default=EXPERIMENT/'presentation_20261106/benchmark')
    parser.add_argument('--batch-size', type=int, default=8, choices=[8])
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--memory-fraction', type=float, default=.10, choices=[.10])
    parser.add_argument('--mask-seed', type=int, default=1044)
    parser.add_argument('--order-seed', type=int, default=20261106)
    args = parser.parse_args()
    if args.warmup < 3 or args.repeats < 15:
        parser.error('Require at least three warmups and fifteen repeats')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '1':
        parser.error('This bounded benchmark must run with CUDA_VISIBLE_DEVICES=1')
    args.outdir.mkdir(parents=True, exist_ok=True)
    if (args.outdir/'benchmark.json').exists():
        raise FileExistsError('Benchmark already exists; preserve result')
    args_dict = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    plan = dict(created_at=utc_now(), args=args_dict, command=sys.argv,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                protocol='Preload all three models and one identical input batch. Same fixed mask, '
                         'BF16 eval, deterministic counts, three warmup rounds then seeded '
                         'interleaved model order. End-to-end forward synchronized per call; '
                         'excludes loading and data I/O. All models remain resident throughout.',
                boundary='Exploratory timing under simultaneous BST work on shared physical GPU1. '
                         'Not exclusive-GPU latency, not a training-speed comparison, '
                         'not proof that lower Gaussian count causally accelerates the model.',
                telemetry_before=telemetry())
    atomic_json(args.outdir/'plan.json', plan)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    device = torch.device('cuda:0')
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    checkpoints = {
        'baseline_last': STORAGE/'runs/celeba_50ep_seed44_b32_v1/last.pt',
        'dynamic_last': EXPERIMENT/'intensity_50ep_seed44_b32_v1/last.pt',
        'dynamic_best': EXPERIMENT/'intensity_50ep_seed44_b32_v1/best.pt',
    }
    protected = {name:sha256(ROOT/name) for name in [
        'src/gmae.py','src/intensity_gmae.py','repro/train_celeba.py','repro/train_intensity_celeba.py']}
    models, model_info = {}, {}
    for tag, path in checkpoints.items():
        models[tag], model_info[tag] = load_verified(path, device, tag.startswith('dynamic'))
    names = parse_partitions(STORAGE/'celeba/list_eval_partition.txt')[1][:args.batch_size]
    data = CelebA(STORAGE/'celeba/img_align_celeba', names)
    images = torch.stack([data[i] for i in range(len(data))]).to(device)
    reference_mask = None
    for tag, model in models.items():
        output = forward(model, images, tag.startswith('dynamic'), args.mask_seed)
        rendered, mask, counts = get_output(output, tag.startswith('dynamic'))
        assert torch.isfinite(rendered).all().item()
        mask_cpu = mask.cpu().numpy()
        if reference_mask is None:
            reference_mask = mask_cpu
        else:
            assert np.array_equal(reference_mask, mask_cpu), 'Preflight mask mismatch'
        model_info[tag]['gaussian_counts'] = [512]*len(images) if counts is None else counts.cpu().tolist()
        model_info[tag]['first_batch_mse'] = float((rendered.float()-images).square().mean())
        del output, rendered, mask, counts
    rng = random.Random(args.order_seed)
    tags = list(models)
    for round_index in range(args.warmup):
        order = rng.sample(tags, len(tags))
        for tag in order:
            output = forward(models[tag], images, tag.startswith('dynamic'), args.mask_seed)
            torch.cuda.synchronize(device)
            del output
    rows = []
    resident = torch.cuda.memory_allocated(device)
    for round_index in range(args.repeats):
        order = rng.sample(tags, len(tags))
        for order_index, tag in enumerate(order):
            torch.cuda.synchronize(device)
            before_allocated = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start = time.perf_counter()
            start_event.record()
            output = forward(models[tag], images, tag.startswith('dynamic'), args.mask_seed)
            end_event.record()
            torch.cuda.synchronize(device)
            elapsed = time.perf_counter()-start
            row = dict(round=round_index, order=order_index, model=tag,
                       batch_size=len(images), wall_ms=elapsed*1000,
                       cuda_event_ms=float(start_event.elapsed_time(end_event)),
                       images_per_second=len(images)/elapsed,
                       allocated_before_mib=before_allocated/1024**2,
                       peak_allocated_mib=torch.cuda.max_memory_allocated(device)/1024**2,
                       temporary_peak_mib=(torch.cuda.max_memory_allocated(device)-before_allocated)/1024**2,
                       peak_reserved_mib=torch.cuda.max_memory_reserved(device)/1024**2)
            rows.append(row)
            del output, start_event, end_event
        print(json.dumps(dict(round_completed=round_index+1, repeats=args.repeats)), flush=True)
    with (args.outdir/'measurements.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    aggregate = {}
    for tag in tags:
        measured = [row for row in rows if row['model']==tag]
        wall=np.array([r['wall_ms'] for r in measured])
        cuda=np.array([r['cuda_event_ms'] for r in measured])
        aggregate[tag]=dict(repeats=len(wall), wall_median_ms=float(np.median(wall)),
                           wall_q25_ms=float(np.quantile(wall,.25)),wall_q75_ms=float(np.quantile(wall,.75)),
                           wall_min_ms=float(wall.min()), wall_max_ms=float(wall.max()),
                           cuda_event_median_ms=float(np.median(cuda)),
                           images_per_second_at_median=len(images)/(float(np.median(wall))/1000),
                           peak_allocated_max_mib=max(r['peak_allocated_mib'] for r in measured),
                           temporary_peak_max_mib=max(r['temporary_peak_mib'] for r in measured),
                           temporary_peak_median_mib=float(np.median([r['temporary_peak_mib'] for r in measured])),
                           mean_gaussians=float(np.mean(model_info[tag]['gaussian_counts'])))
    for name,digest in protected.items():
        assert sha256(ROOT/name)==digest, 'Protected source changed while benchmarking'
    for tag,path in checkpoints.items():
        assert sha256(path)==model_info[tag]['sha256'], 'Completed checkpoint changed'
    receipt=dict(completed=True, evaluated_at=utc_now(),**plan,models=model_info,results=aggregate,
                 filenames=names,mask_sha256=hashlib.sha256(reference_mask.tobytes()).hexdigest(),
                 same_images=True,same_masks=True,precision='bf16',count_mode='deterministic',
                 resident_allocated_mib=resident/1024**2,
                 memory_definition='peak_allocated includes all three model weights and the shared input; '
                                   'temporary_peak subtracts live allocated bytes immediately before forward. '
                                   'Allocator reserved bytes and nvidia-smi memory are not model tensor usage.',
                 torch_version=torch.__version__,cuda_version=torch.version.cuda,
                 gpu_name=torch.cuda.get_device_name(device),telemetry_after=telemetry(),
                 protected_sources_sha256=protected,
                 benchmark_source_sha256=sha256(Path(__file__)))
    atomic_json(args.outdir/'benchmark.json',receipt)
    print(json.dumps(aggregate,indent=2),flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        if '--outdir' in sys.argv:
            failure_dir=Path(sys.argv[sys.argv.index('--outdir')+1])
        else:
            failure_dir=EXPERIMENT/'presentation_20261106/benchmark'
        failure_dir.mkdir(parents=True,exist_ok=True)
        atomic_json(failure_dir/'failure.json',dict(failed_at=utc_now(),error=repr(exc),traceback=traceback.format_exc()))
        raise
