#!/usr/bin/env python3
"""Benchmark ViT-Base Camera GMAE VRAM & throughput with real CUDA gsplat."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time

import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.imagenet_camera_gmae import CAMERA_VARIANTS, build_imagenet_camera_model


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=CAMERA_VARIANTS, default=list(CAMERA_VARIANTS))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--warmup-iters", type=int, default=1)
    parser.add_argument("--bench-iters", type=int, default=2)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for gsplat capacity benchmark")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True

    model_cfg = dict(
        image_size=(224, 224),
        patch_size=16,
        encoder_dim=768,
        encoder_depth=12,
        encoder_heads=12,
        encoder_dim_head=64,
        dropout=0.0,
        emb_dropout=0.0,
        decoder_dim=512,
        masking_ratio=0.75,
        decoder_depth=8,
        decoder_heads=16,
        decoder_dim_head=32,
        channels=3,
        num_gaussians=512,
    )
    camera_cfg = dict(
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
    amp_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    use_amp = args.precision != "fp32"

    for variant in args.variants:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        model = build_imagenet_camera_model(
            variant, model_cfg, camera_cfg, init_seed=44
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=1e-4, betas=(0.9, 0.95), weight_decay=0.05
        )
        torch.manual_seed(1234)
        images = torch.rand(args.batch_size, 3, 224, 224, device=device)

        step0_loss = None
        for idx in range(args.warmup_iters + args.bench_iters):
            if idx == args.warmup_iters:
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                loss, aux = model(
                    images,
                    focal_length=150.0,
                    scale_factor=1.0,
                    loss_target="masked",
                    loss_reduction="mean",
                    return_aux=True,
                )
            if idx == 0:
                step0_loss = float(loss.detach().item())
            loss.backward()
            missing_grads = [
                n for n, p in model.named_parameters() if p.requires_grad and p.grad is None
            ]
            if missing_grads:
                raise RuntimeError(f"{variant} has unused parameters: {missing_grads}")
            optimizer.step()

        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        sps_per_gpu = (args.batch_size * args.bench_iters) / elapsed
        peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        reserved_mib = torch.cuda.max_memory_reserved(device) / (1024.0 * 1024.0)

        results.append(
            {
                "variant": variant,
                "parameters": sum(p.numel() for p in model.parameters()),
                "batch_size": args.batch_size,
                "precision": args.precision,
                "step0_masked_mse": step0_loss,
                "final_step_masked_mse": float(aux["masked_mse"].item()),
                "final_step_full_mse": float(aux["full_image_mse"].item()),
                "final_camera_energy": float(aux["camera_output_energy"].item()),
                "samples_per_sec_1gpu": round(sps_per_gpu, 2),
                "projected_samples_per_sec_16gpu": round(sps_per_gpu * 16.0, 1),
                "peak_allocated_mib": round(peak_mib, 1),
                "peak_reserved_mib": round(reserved_mib, 1),
            }
        )
        del model, optimizer, images
        gc.collect()
        torch.cuda.empty_cache()

    payload = {
        "gpu": torch.cuda.get_device_name(device),
        "results": results,
    }
    text = json.dumps(payload, indent=2)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
