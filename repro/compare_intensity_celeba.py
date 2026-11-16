#!/usr/bin/env python3
"""Reevaluate a frozen baseline and dynamic model with identical validation masks."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from repro.train_celeba import (CelebA, MODEL_CONFIG, atomic_json, autocast,
                               make_loader, names_hash, parse_partitions, sha256, utc_now)
from src.gmae import GMAE
from src.intensity_gmae import IntensityGMAE


def display_grid(path, images, mask, baseline, dynamic, intensity, counts):
    height, width = images.shape[-2:]
    canvas = Image.new('RGB', (5 * width, len(images) * (height + 22)), 'white')
    from PIL import ImageDraw
    draw = ImageDraw.Draw(canvas)
    for row in range(len(images)):
        heat = intensity[row].detach().float().cpu()[None, None]
        heat = F.interpolate(heat, (height, width), mode='bilinear', align_corners=False)[0, 0]
        heat = heat / heat.max().clamp_min(1e-8)
        heat = torch.stack((heat, 0.3 * heat, 1 - heat), dim=0)
        columns = (images[row], images[row].masked_fill(mask[row].expand_as(images[row]), .5),
                   baseline[row], dynamic[row], heat)
        labels = ('original', 'masked', 'baseline K=512', f'dynamic K={int(counts[row])}', 'relative intensity')
        y = row * (height + 22)
        for column, (tensor, label) in enumerate(zip(columns, labels)):
            array = tensor.detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
            canvas.paste(Image.fromarray((array * 255).round().astype(np.uint8)), (column * width, y + 22))
            draw.text((column * width + 3, y + 3), label, fill='black')
    canvas.save(path)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--dynamic', type=Path, required=True)
    parser.add_argument('--outdir', type=Path, required=True)
    parser.add_argument('--image-dir', type=Path, required=True)
    parser.add_argument('--partition-file', type=Path, required=True)
    parser.add_argument('--val-samples', type=int, default=256)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--precision', choices=['bf16', 'fp32'], default='bf16')
    parser.add_argument('--memory-fraction', type=float, default=.7)
    parser.add_argument('--val-seed', type=int, default=1044)
    parser.add_argument('--seed', type=int, default=44)
    args = parser.parse_args()
    if args.val_samples < 1 or args.batch_size < 1:
        parser.error('Positive validation count and batch size required')
    args.outdir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    baseline_hash, dynamic_hash = sha256(args.baseline), sha256(args.dynamic)
    original = torch.load(args.baseline, map_location='cpu', weights_only=False)
    candidate = torch.load(args.dynamic, map_location='cpu', weights_only=False)
    if baseline_hash != sha256(args.baseline) or dynamic_hash != sha256(args.dynamic):
        raise ValueError('Checkpoint changed while loading; compare immutable snapshots')
    for name in ('src/gmae.py', 'src/intensity_gmae.py'):
        if candidate['config']['source_sha256'][name] != sha256(ROOT / name):
            raise ValueError(f'Comparison model source differs from checkpoint: {name}')
    baseline = GMAE(**original['config'].get('model', MODEL_CONFIG)).to(device).eval()
    baseline.load_state_dict(original['model'], strict=True)
    config = candidate['config']
    extra = config.get('intensity_model', {})
    # Runner records these separately from the unchanged encoder/decoder config.
    dynamic_kwargs = dict(
        intensity_grid=tuple(extra.get('intensity_grid', config.get('intensity_grid', (8, 8)))),
        initial_expected_count=extra.get('initial_expected_count', config.get('initial_expected_count', 512)),
        max_gaussians=extra.get('max_gaussians', config.get('max_gaussians', 1024)),
        fourier_bands=extra.get('fourier_bands', config.get('fourier_bands', 4)))
    dynamic = IntensityGMAE(**config.get('model', MODEL_CONFIG), **dynamic_kwargs).to(device).eval()
    dynamic.load_state_dict(candidate['model'], strict=True)
    names = parse_partitions(args.partition_file)[1][:args.val_samples]
    dataset = CelebA(args.image_dir, names)
    rows = []
    for batch_index, images in enumerate(make_loader(dataset, args)):
        images = images.to(device, non_blocking=True)
        # Reset per batch so equal visible masks are independent of either
        # model's other random draws and of previous batch cardinalities.
        torch.manual_seed(args.val_seed + batch_index)
        if device.type == 'cuda':
            torch.cuda.manual_seed(args.val_seed + batch_index)
        with autocast(args):
            _, base_images, _, _, base_mask = baseline(images, return_imgs=True,
                return_mask=True, loss_reduction='mean')
        torch.manual_seed(args.val_seed + batch_index)
        if device.type == 'cuda':
            torch.cuda.manual_seed(args.val_seed + batch_index)
        with autocast(args):
            result = dynamic(images, return_aux=True, return_imgs=True,
                             return_mask=True, count_mode='deterministic')
        if not torch.equal(base_mask, result['mask']):
            raise AssertionError('Baseline/dynamic validation masks differ')
        prediction = result['reconstructions']
        base_loss = (base_images.float() - images.float()).square().mean((1, 2, 3))
        new_loss = (prediction.float() - images.float()).square().mean((1, 2, 3))
        if not torch.isfinite(base_loss).all() or not torch.isfinite(new_loss).all():
            raise FloatingPointError('Nonfinite comparison')
        for index in range(len(images)):
            rows.append(dict(filename=names[len(rows)], baseline_mse=float(base_loss[index]),
                dynamic_mse=float(new_loss[index]), gaussian_count=int(result['counts'][index]),
                expected_count=float(result['expected_count'][index])))
        if batch_index == 0:
            display_grid(args.outdir / 'reconstructions.png', images[:4], base_mask[:4],
                base_images[:4], prediction[:4], result['intensity'][:4], result['counts'][:4])
    with (args.outdir / 'per_image.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    baseline_mse = float(np.mean([x['baseline_mse'] for x in rows]))
    dynamic_mse = float(np.mean([x['dynamic_mse'] for x in rows]))
    receipt = dict(evaluated_at=utc_now(), samples=len(rows), test_used=False,
        same_images=True, same_masks=True, val_seed=args.val_seed,
        masking='seed reset to val_seed + batch_index for each model and batch',
        batch_size=args.batch_size, precision=args.precision, device=args.device,
        image_dir=str(args.image_dir.resolve()), partition_file=str(args.partition_file.resolve()),
        partition_sha256=sha256(args.partition_file),
        source_sha256={name: sha256(ROOT / name) for name in
                       ('src/gmae.py', 'src/intensity_gmae.py', 'repro/compare_intensity_celeba.py')},
        validation_names_sha256=names_hash(names), baseline_checkpoint=str(args.baseline.resolve()),
        baseline_sha256=baseline_hash, baseline_step=original['step'],
        dynamic_checkpoint=str(args.dynamic.resolve()), dynamic_sha256=dynamic_hash,
        dynamic_step=candidate['step'], baseline_full_image_mse=baseline_mse,
        dynamic_full_image_mse=dynamic_mse, mse_difference=dynamic_mse-baseline_mse,
        mean_gaussians=float(np.mean([x['gaussian_count'] for x in rows])),
        min_gaussians=min(x['gaussian_count'] for x in rows),
        max_gaussians=max(x['gaussian_count'] for x in rows),
        boundary='Warm-start pilot versus frozen parent; unequal additional training, no efficacy claim')
    atomic_json(args.outdir / 'comparison.json', receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
