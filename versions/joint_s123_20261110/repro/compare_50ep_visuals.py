#!/usr/bin/env python3
"""Paired, read-only evaluation of completed GMAE checkpoints and visual caches.

This compares final vs final and validation-selected best vs best separately.
The dynamic model inherited compatible two-epoch baseline weights before its
own training: equal evaluation does not make these runs a matched ablation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from repro.train_celeba import (CelebA, MODEL_CONFIG, atomic_json, autocast,
                               make_loader, names_hash, parse_partitions,
                               sha256, utc_now)
from src.gmae import GMAE
from src.intensity_gmae import IntensityGMAE

STORAGE = Path('/projects/xts0030/public/cxx/gaussian_mae')
EXPERIMENT = STORAGE / 'experiments/intensity_poisson_20261105'


def seed_mask(seed, device):
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed(seed)


def verified_load(path):
    before = sha256(path)
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    if before != sha256(path):
        raise ValueError(f'Checkpoint changed while loading: {path}')
    for name in ('src/gmae.py', 'src/intensity_gmae.py'):
        expected = checkpoint['config']['source_sha256'].get(name)
        if expected is not None and sha256(ROOT / name) != expected:
            raise ValueError(f'Checkpoint/source mismatch: {name}')
    return checkpoint, before


@torch.inference_mode()
def evaluate(args, pair):
    outdir = args.outdir / pair
    outdir.mkdir(parents=True, exist_ok=True)
    if (outdir / 'summary.json').exists():
        raise FileExistsError(f'Already evaluated; preserve artifacts: {outdir}')
    baseline_path, dynamic_path = args.baseline / f'{pair}.pt', args.dynamic / f'{pair}.pt'
    base_ckpt, base_hash = verified_load(baseline_path)
    dyn_ckpt, dyn_hash = verified_load(dynamic_path)
    receipts = {label: json.loads((run / 'completion.json').read_text())
                for label, run in [('baseline', args.baseline), ('dynamic', args.dynamic)]}
    for receipt in receipts.values():
        assert receipt['status'] == 'completed'
    if pair == 'last':
        for run, checkpoint, digest in [(args.baseline, base_ckpt, base_hash),
                                        (args.dynamic, dyn_ckpt, dyn_hash)]:
            receipt = json.loads((run / 'completion.json').read_text())
            assert receipt['status'] == 'completed'
            assert receipt['full_epochs_completed'] == checkpoint['epoch']
            assert receipt['step'] == checkpoint['step']
            assert receipt['next_batch'] == checkpoint['next_batch'] == 0
            assert receipt['checkpoint_sha256'] == digest
    device = torch.device(args.device)
    baseline = GMAE(**base_ckpt['config'].get('model', MODEL_CONFIG)).to(device).eval()
    baseline.load_state_dict(base_ckpt['model'], strict=True)
    config = dyn_ckpt['config']
    dynamic = IntensityGMAE(**config.get('model', MODEL_CONFIG),
                            **config['intensity_model']).to(device).eval()
    dynamic.load_state_dict(dyn_ckpt['model'], strict=True)
    parameter_counts = dict(baseline=sum(p.numel() for p in baseline.parameters()),
                            dynamic=sum(p.numel() for p in dynamic.parameters()))
    metadata = dict(baseline_step=base_ckpt['step'], dynamic_step=dyn_ckpt['step'],
                    baseline_epoch=base_ckpt['epoch'], dynamic_epoch=dyn_ckpt['epoch'],
                    baseline_completed_epochs=receipts['baseline']['full_epochs_completed'],
                    dynamic_completed_epochs=receipts['dynamic']['full_epochs_completed'],
                    baseline_next_batch=base_ckpt['next_batch'], dynamic_next_batch=dyn_ckpt['next_batch'])
    del base_ckpt, dyn_ckpt
    names = parse_partitions(args.partition_file)[1][:args.val_samples]
    dataset = CelebA(args.image_dir, names)
    rows, arrays = [], {k: [] for k in ['images', 'masks', 'baseline', 'dynamic',
                'intensity', 'counts', 'positions', 'dynamic_centers', 'baseline_centers']}
    mask_digest = hashlib.sha256()
    started = time.monotonic()
    for batch_index, images in enumerate(make_loader(dataset, args)):
        images = images.to(device, non_blocking=True)
        seed_mask(args.val_seed + batch_index, device)
        with autocast(args):
            _, base_images, base_means, _, base_mask = baseline(images, return_imgs=True,
                return_mask=True, loss_reduction='mean')
        seed_mask(args.val_seed + batch_index, device)
        with autocast(args):
            result = dynamic(images, return_aux=True, return_imgs=True,
                             return_mask=True, count_mode='deterministic')
        if not torch.equal(base_mask, result['mask']):
            raise AssertionError('Models received different visible patches')
        predictions = result['reconstructions']
        losses, masked_losses = [], []
        for reconstruction in (base_images, predictions):
            if not torch.isfinite(reconstruction).all():
                raise FloatingPointError('Nonfinite rendered image')
            error = (reconstruction.float() - images.float()).square()
            losses.append(error.mean((1, 2, 3)))
            masked_losses.append((error * base_mask).sum((1, 2, 3)) /
                                  (3 * base_mask.sum((1, 2, 3))))
        if not torch.allclose(losses[1], result['reconstruction_loss_per_image'], atol=1e-7, rtol=1e-5):
            raise AssertionError('Metric disagrees with model reconstruction MSE')
        mask_cpu = base_mask.cpu().numpy()
        assert np.all(mask_cpu.sum((1, 2, 3)) == 429 * 64), 'Unexpected patch mask ratio'
        mask_digest.update(mask_cpu.tobytes())
        for i in range(len(images)):
            b, d = float(losses[0][i]), float(losses[1][i])
            rows.append(dict(filename=names[len(rows)], baseline_mse=b, dynamic_mse=d,
                baseline_psnr=float(-10 * np.log10(max(b, 1e-20))),
                dynamic_psnr=float(-10 * np.log10(max(d, 1e-20))),
                baseline_masked_mse=float(masked_losses[0][i]),
                dynamic_masked_mse=float(masked_losses[1][i]),
                gaussian_count=int(result['counts'][i]),
                expected_count=float(result['expected_count'][i]), mse_delta=d-b))
        batch = len(images)
        capacity = dynamic.max_gaussians
        positions = np.full((batch, capacity, 2), np.nan, dtype=np.float32)
        centers = np.full_like(positions, np.nan)
        for i, n in enumerate(result['counts'].tolist()):
            positions[i, :n] = result['positions'][i, :n].float().cpu().numpy()
            centers[i, :n] = (150 * result['gaussian_means'][i, :n, :2] +
                              images.new_tensor((88, 104))).float().cpu().numpy()
        arrays['images'].append(images.mul(255).round().to(torch.uint8).cpu().numpy())
        arrays['masks'].append(mask_cpu)
        arrays['baseline'].append(base_images.float().cpu().numpy().astype(np.float16))
        arrays['dynamic'].append(predictions.float().cpu().numpy().astype(np.float16))
        arrays['intensity'].append(result['intensity'].float().cpu().numpy())
        arrays['counts'].append(result['counts'].cpu().numpy())
        arrays['positions'].append(positions)
        arrays['dynamic_centers'].append(centers)
        arrays['baseline_centers'].append((150 * base_means[..., :2] +
                                          images.new_tensor((88, 104))).float().cpu().numpy())
        print(json.dumps(dict(pair=pair, evaluated=len(rows), total=len(dataset),
                              elapsed_seconds=round(time.monotonic()-started, 1))), flush=True)
    with (outdir / 'per_image.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    values = {key: np.array([r[key] for r in rows]) for key in rows[0] if key != 'filename'}
    baseline_mse, dynamic_mse = values['baseline_mse'].mean(), values['dynamic_mse'].mean()
    summary = dict(evaluated_at=utc_now(), pair=pair, samples=len(rows),
        same_images=True, same_masks=True, test_used=False, validation_is_subset=True,
        batch_size=args.batch_size, val_seed=args.val_seed,
        masking='seed reset to val_seed + batch_index before each model; equality asserted for every image',
        mask_sha256=mask_digest.hexdigest(), precision=args.precision, device=args.device,
        memory_fraction=args.memory_fraction,
        metric='mean per-image RGB full-image MSE on original float32 renderer output, data range 1',
        psnr_definition='mean_i[-10 log10(MSE_i)]; distinct from -10 log10(mean_i[MSE_i])',
        cached_image_precision='float16 for visualizations only; metrics use original float32 outputs',
        image_dir=str(args.image_dir), partition_file=str(args.partition_file),
        partition_sha256=sha256(args.partition_file), validation_names_sha256=names_hash(names),
        baseline_checkpoint=str(baseline_path), baseline_sha256=base_hash,
        dynamic_checkpoint=str(dynamic_path), dynamic_sha256=dyn_hash, **metadata,
        parameter_counts=parameter_counts,
        baseline_full_image_mse=float(baseline_mse), dynamic_full_image_mse=float(dynamic_mse),
        mse_difference=float(dynamic_mse-baseline_mse),
        mse_relative_change_percent=float(100*(dynamic_mse/baseline_mse-1)),
        baseline_mean_psnr_db=float(values['baseline_psnr'].mean()),
        dynamic_mean_psnr_db=float(values['dynamic_psnr'].mean()),
        baseline_overall_psnr_db=float(-10*np.log10(baseline_mse)),
        dynamic_overall_psnr_db=float(-10*np.log10(dynamic_mse)),
        baseline_masked_mse=float(values['baseline_masked_mse'].mean()),
        dynamic_masked_mse=float(values['dynamic_masked_mse'].mean()),
        dynamic_win_images=int((values['mse_delta']<0).sum()),
        baseline_win_images=int((values['mse_delta']>0).sum()),
        tie_images=int((values['mse_delta']==0).sum()),
        baseline_gaussians=512, min_gaussians=int(values['gaussian_count'].min()),
        max_gaussians=int(values['gaussian_count'].max()),
        mean_gaussians=float(values['gaussian_count'].mean()),
        gaussian_reduction_percent=float(100*(1-values['gaussian_count'].mean()/512)),
        intensity_semantics='8x8 integrated anchor-generation rates; not opacity, RGB, or a final-center density',
        boundary='Same validation images/masks, final-vs-final or validation-selected-best-vs-best. '
                 f"Original trained {receipts['baseline']['full_epochs_completed']} total epochs; "
                 'dynamic inherited compatible original two-epoch weights '
                 f"then trained {receipts['dynamic']['full_epochs_completed']} own epochs, "
                 'initially with a new query/intensity module and fresh optimizer. '
                 'Not matched initialization/exposure, not a test-set or architecture-only efficacy claim.',
        source_sha256={name:sha256(ROOT/name) for name in
            ('src/gmae.py','src/intensity_gmae.py','repro/compare_50ep_visuals.py')})
    # Float16 caches avoid large raw tensors; quantitative metrics above retain
    # the original precision. Padding has NaNs, never fake center coordinates.
    np.savez_compressed(outdir/'visual_data.npz', filenames=np.array(names),
                        **{k:np.concatenate(v) for k,v in arrays.items()})
    atomic_json(outdir/'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)
    del baseline, dynamic
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=STORAGE/'runs/celeba_50ep_seed44_b32_v1')
    parser.add_argument('--dynamic', type=Path, default=EXPERIMENT/'intensity_50ep_seed44_b32_v1')
    parser.add_argument('--outdir', type=Path, default=EXPERIMENT/'comparison_matched_50ep_20261106')
    parser.add_argument('--image-dir', type=Path, default=STORAGE/'celeba/img_align_celeba')
    parser.add_argument('--partition-file', type=Path, default=STORAGE/'celeba/list_eval_partition.txt')
    parser.add_argument('--pairs', nargs='+', choices=['last','best'], default=['last','best'])
    parser.add_argument('--val-samples', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--seed', type=int, default=44)
    parser.add_argument('--val-seed', type=int, default=1044)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--precision', choices=['bf16','fp32'], default='bf16')
    parser.add_argument('--memory-fraction', type=float, default=.10)
    args = parser.parse_args()
    if not 1 <= args.val_samples <= 19867 or args.batch_size < 1:
        parser.error('Invalid validation count or batch size')
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    args.outdir.mkdir(parents=True, exist_ok=True)
    atomic_json(args.outdir/'evaluation_plan.json', dict(created_at=utc_now(),
        **{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}))
    for pair in args.pairs:
        evaluate(args, pair)


if __name__ == '__main__':
    main()
