#!/usr/bin/env python3
"""Real CUDA gradient and worst-case K capacity checks for Count-only + Camera."""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    with tmp.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=["fixed", "camera_head", "camera_token"], required=True)
    parser.add_argument("--max-gaussians", type=int, choices=[512, 1024], required=True)
    parser.add_argument("--count-cost", type=float, default=0.0)
    parser.add_argument("--capacity-batch-size", type=int, default=32)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--memory-fraction", type=float, default=0.40)
    args = parser.parse_args(argv)

    if args.capacity_batch_size < 1 or args.gradient_accumulation < 1:
        parser.error("batch and accumulation must be positive")
    binding = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not binding.startswith("GPU-") or "," in binding:
        raise SystemExit("Run check_cuda.py through launch.sh with one UUID-bound GPU per worker")

    import gsplat
    import torch
    from src.count_only_camera_gmae import build_count_only_camera_model
    from training import train_count_only_camera as trainer

    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Exactly one visible BF16-capable GPU is required")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)

    reports = []
    for precision, capacity in [("fp32", False), ("bf16", False), ("bf16", True)]:
        torch.manual_seed(44)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.monotonic()
        if capacity:
            model_args = trainer.arguments(
                [
                    "--variant",
                    args.variant,
                    "--image-dir",
                    str(ROOT),
                    "--partition-file",
                    str(ROOT / "unused"),
                    "--outdir",
                    str(args.output.parent),
                    "--max-gaussians",
                    str(args.max_gaussians),
                    "--count-cost",
                    str(args.count_cost),
                ]
            )
            model = trainer.build_model(model_args)
            batch = args.capacity_batch_size
            maximum = args.max_gaussians
            accumulation = args.gradient_accumulation
            focal_length = 150.0
        else:
            small_model_cfg = dict(
                image_size=(32, 32),
                patch_size=8,
                encoder_dim=32,
                encoder_depth=1,
                encoder_heads=4,
                encoder_dim_head=8,
                decoder_dim=32,
                decoder_depth=1,
                decoder_heads=4,
                decoder_dim_head=8,
                dropout=0.0,
                masking_ratio=0.75,
            )
            small_count_cfg = dict(
                intensity_grid=(2, 2),
                initial_expected_count=8.0,
                max_gaussians=16,
                fourier_bands=2,
                reader_heads=4,
                reader_chunk_size=8,
            )
            small_cam_cfg = (
                {}
                if args.variant == "fixed"
                else dict(
                    camera_dim=32,
                    camera_heads=4,
                    camera_trunk_depth=1,
                    camera_iterations=2,
                    camera_reader_depth=1,
                )
            )
            model = build_count_only_camera_model(
                args.variant, small_model_cfg, small_count_cfg, small_cam_cfg
            )
            batch, maximum, accumulation, focal_length = 2, 16, 1, 16.0

        model = model.to(device).train()
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=1e-4, betas=(0.9, 0.999), weight_decay=0.01
        )
        objective_args = argparse.Namespace(count_cost=args.count_cost, reference_budget=512.0)
        baseline = dict(value=0.2, updates=1)
        reader_seen = False
        camera_seen = args.variant == "fixed"
        gradient_records = []

        for update in range(1 if capacity else 3):
            optimizer.zero_grad(set_to_none=True)
            rewards = []
            for _ in range(accumulation):
                images = torch.rand(batch, 3, *model.image_size, device=device)
                forced = (
                    torch.full((batch,), maximum, device=device, dtype=torch.long)
                    if capacity
                    else None
                )
                amp = (
                    torch.autocast("cuda", dtype=torch.bfloat16)
                    if precision == "bf16"
                    else contextlib.nullcontext()
                )
                with amp:
                    aux = model(
                        images,
                        focal_length=focal_length,
                        return_aux=True,
                        return_imgs=True,
                        forced_counts=forced,
                    )
                    objective, _ = trainer.count_objective(aux, objective_args, baseline)
                if not torch.isfinite(objective) or not torch.isfinite(aux["reconstructions"]).all():
                    raise FloatingPointError("Nonfinite real CUDA forward")
                if not torch.equal(aux["valid_gaussian_mask"].sum(-1), aux["counts"]):
                    raise AssertionError("Prefix mask differs from total K")
                (objective / accumulation).backward()
                rewards.append(aux["reconstruction_loss_per_image"].detach())
                measured_mse = float(aux["reconstruction_loss_per_image"].mean())
                counts = aux["counts"].tolist()
                del aux, objective, images

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float("inf"), error_if_nonfinite=True
            )
            prefixes = [
                ("query", "gaussian_tokens"),
                ("count_head", "intensity_head."),
                ("reader", "intensity_reader."),
            ]
            if args.variant != "fixed":
                prefixes.append(("camera_pose_head", "camera_pose_head."))
            if args.variant == "camera_head":
                prefixes.append(("camera_input_projection", "camera_input_projection."))
            if args.variant == "camera_token":
                prefixes.append(("camera_reader", "camera_reader."))

            norms = {
                label: trainer.parameter_gradient_norm(model, prefix)
                for label, prefix in prefixes
            }
            if norms["query"] <= 0:
                raise AssertionError(f"Missing real-renderer query gradients: {norms}")
            if not capacity and norms["count_head"] <= 0:
                raise AssertionError(f"Missing real-renderer count_head gradients: {norms}")
            reader_seen |= norms["reader"] > 0
            if args.variant != "fixed":
                camera_seen |= norms["camera_pose_head"] > 0
            gradient_records.append(dict(update=update + 1, **norms))
            optimizer.step()
            trainer.update_baseline(baseline, torch.cat(rewards), 0.95)

        if not capacity and not reader_seen:
            raise AssertionError("S1 reader remained gradient-free through all updates")
        if not capacity and not camera_seen:
            raise AssertionError("Camera branch remained gradient-free through all updates")

        torch.cuda.synchronize(device)
        reports.append(
            dict(
                precision=precision,
                kind="forced_maximum_K_capacity" if capacity else "three_update_smoke",
                batch=batch,
                maximum=maximum,
                gradient_accumulation=accumulation,
                counts=counts,
                mse=measured_mse,
                gradients=gradient_records,
                peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20,
                elapsed_seconds=time.monotonic() - started,
            )
        )
        del model, optimizer, rewards
        gc.collect()
        torch.cuda.empty_cache()

    receipt = dict(
        status="passed_real_cuda_checks",
        created_at=utc_now(),
        gpu_uuid=binding,
        variant=args.variant,
        query_bank_capacity=args.max_gaussians,
        count_cost=args.count_cost,
        source_root=str(ROOT),
        source_sha256={name: digest(ROOT / name) for name in trainer.SOURCE_FILES},
        torch=str(torch.__version__),
        gsplat=getattr(gsplat, "__version__", "unknown"),
        checks=reports,
        formal_training_started=False,
    )
    atomic_json(args.output, receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
