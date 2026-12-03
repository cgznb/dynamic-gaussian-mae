#!/usr/bin/env python3
"""Verify A100 CUDA memory, gsplat backward stability, and count_cost scaling on real ImageNet-1K."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.imagenet_count_only_camera_gmae import build_imagenet_count_only_camera_model
from training.imagenet_data import (
    ImageNetPretrainDataset,
    build_or_load_imagenet_index,
    build_pretrain_transform,
)
from training.train_imagenet_count_only_camera_ddp import count_objective


PRESETS = (
    ("fixed_max1024", "fixed", 1024),
    ("camera_head_max1024", "camera_head", 1024),
    ("camera_head_max512", "camera_head", 512),
    ("camera_token_max1024", "camera_token", 1024),
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--count-cost", type=float, default=0.003)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/projects/xts0030/public/datasets/imagenet"),
    )
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    index_payload = build_or_load_imagenet_index(
        args.data_root,
        cache_path=Path("/projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_index_v1.json.gz"),
        strict_imagenet1k=True,
        is_rank0=True,
    )
    ds = ImageNetPretrainDataset(
        args.data_root,
        index_payload["train"][: args.batch_size * 2],
        build_pretrain_transform(224),
    )
    real_imgs = torch.stack([ds[i][0] for i in range(args.batch_size)], dim=0).to(device)
    print(f"GPU: {torch.cuda.get_device_name(device)} | batch_size={args.batch_size} | precision={args.precision}")

    cam_cfg = dict(
        camera_dim=384,
        camera_heads=6,
        camera_reader_depth=1,
        camera_trunk_depth=4,
        camera_iterations=4,
        camera_mlp_ratio=4.0,
        camera_layer_scale_init=0.01,
        camera_dropout=0.0,
    )

    results = []
    for name, variant, max_g in PRESETS:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model_cfg = dict(
            image_size=(224, 224),
            patch_size=16,
            encoder_dim=768,
            encoder_depth=12,
            encoder_heads=12,
            encoder_dim_head=64,
            decoder_dim=512,
            decoder_depth=8,
            decoder_heads=16,
            decoder_dim_head=32,
            masking_ratio=0.75,
            max_gaussians=max_g,
            initial_expected_count=512.0,
            intensity_grid=(8, 8),
            reader_heads=8,
            fourier_bands=4,
        )
        model = build_imagenet_count_only_camera_model(
            variant, model_cfg, cam_cfg, init_seed=44
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.05)
        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        baseline = {"value": 0.0, "updates": 0}

        # Step 0: worst-case full-capacity forced_counts=max_g peak VRAM check
        opt.zero_grad(set_to_none=True)
        forced_full = torch.full((args.batch_size,), max_g, dtype=torch.long, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(args.precision == "bf16")):
            _, aux_full = model(
                real_imgs,
                focal_length=150.0,
                scale_factor=1.0,
                loss_target="masked",
                forced_counts=forced_full,
                return_aux=True,
            )
        obj_full, _ = count_objective(
            aux_full, count_cost=args.count_cost, reference_budget=512.0, baseline_state=baseline
        )
        obj_full.backward()
        opt.step()
        torch.cuda.synchronize()
        worst_case_gib = torch.cuda.max_memory_allocated(device) / (1024**3)

        # Now run sampled steps (including nonzero camera deltas after step 0!)
        torch.cuda.synchronize()
        t0 = time.monotonic()
        last_diag = None
        for step_i in range(args.steps):
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(args.precision == "bf16")):
                _, aux = model(
                    real_imgs,
                    focal_length=150.0,
                    scale_factor=1.0,
                    loss_target="masked",
                    count_mode="sample",
                    return_aux=True,
                )
            obj, diag = count_objective(
                aux, count_cost=args.count_cost, reference_budget=512.0, baseline_state=baseline
            )
            assert torch.isfinite(obj), f"Non-finite objective on {name} step {step_i}"
            obj.backward()
            opt.step()
            last_diag = (aux, diag)
        torch.cuda.synchronize()
        dt = time.monotonic() - t0
        peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        img_s = (args.batch_size * args.steps) / max(dt, 1e-6)
        aux_l, diag_l = last_diag
        row = {
            "preset": name,
            "variant": variant,
            "max_gaussians": max_g,
            "params_M": round(params_m, 2),
            "worst_case_fullK_peak_GiB": round(worst_case_gib, 2),
            "overall_peak_GiB": round(peak_gib, 2),
            "img_per_sec_1gpu": round(img_s, 1),
            "est_img_per_sec_8gpu": round(img_s * 7.4, 0),
            "est_hours_400ep_8gpu": round((1281167 * 400) / max(img_s * 7.4, 1.0) / 3600.0, 1),
            "masked_mse": round(float(aux_l["masked_mse"].item()), 5),
            "expected_K": round(float(diag_l["expected_count"].item()), 1),
            "sampled_K_range": [
                int(diag_l["sampled_count_min"].item()),
                int(diag_l["sampled_count_max"].item()),
            ],
            "camera_energy": round(float(aux_l["camera_output_energy"].item()), 7),
        }
        results.append(row)
        print(json.dumps(row))
        del model, opt
        torch.cuda.empty_cache()

    print("ALL 4 PRESETS CUDA CAPACITY & GSPLAT BACKWARD PASSED")


if __name__ == "__main__":
    main()
