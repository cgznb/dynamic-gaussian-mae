#!/usr/bin/env python3
"""DDP trainer for the isolated VarGMAE-PE2 direction-one experiments."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from src.var_gmae import VarGMAEPE2, compute_vargmae_losses, hard_clip_gaussians
from training.imagenet_data import (
    ExactStepDistributedSampler,
    ImageNetPretrainDataset,
    build_or_load_imagenet_index,
    build_pretrain_transform,
    select_stratified_subset,
)
from training.schedule import WarmupCosineSchedule


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("A1", "A2", "A3"), default="A2")
    parser.add_argument("--data-root", type=Path, default=Path("/projects/xts0030/public/datasets/imagenet"))
    parser.add_argument("--index-cache", type=Path, default=None)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--per-gpu-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--warmup-epochs", type=float, default=10.0)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--masking-ratio", type=float, default=0.75)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--focal-length", type=float, default=560.0)
    parser.add_argument("--camera-z", type=float, default=5.0)
    parser.add_argument("--smoke-steps", type=int, default=0, help="Stop after this many optimizer steps when > 0")
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"), default="bf16")
    parser.add_argument("--save-every-epochs", type=int, default=1)
    parser.add_argument("--strict-imagenet1k", action=argparse.BooleanOptionalAction, default=False)
    return parser.parse_args(argv)


def setup_distributed():
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world > 1
    if distributed:
        if not torch.cuda.is_available():
            raise RuntimeError("DDP training requires CUDA")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    return distributed, world, rank, local_rank, device


def seed_everything(seed: int, rank: int):
    value = int(seed) + int(rank) * 100003
    random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def gate_schedule(epoch: float, total_epochs: int) -> tuple[float, bool]:
    """Design contract: 1.0 through ep20, cosine to 0.25 by ep80, then STE."""
    epoch = float(epoch)
    if epoch <= 20.0:
        return 1.0, False
    if epoch < 80.0:
        phase = (epoch - 20.0) / 60.0
        temp = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * phase))
        return float(temp), False
    return 0.25, True


def autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return torch.autocast(device_type=device.type, enabled=False)
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype, enabled=True)


def build_optimizer(model, lr: float, weight_decay: float):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim <= 1 or name.endswith("bias") or "norm" in name.lower():
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": float(weight_decay)}, {"params": no_decay, "weight_decay": 0.0}],
        lr=float(lr), betas=(0.9, 0.95), eps=1e-8,
    )


def scalar(value):
    if torch.is_tensor(value):
        return float(value.detach().float().cpu().item())
    return float(value)


def write_jsonl(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()


def main(argv=None):
    args = parse_args(argv)
    distributed, world, rank, local_rank, device = setup_distributed()
    seed_everything(args.seed, rank)
    is_main = rank == 0
    args.outdir.mkdir(parents=True, exist_ok=True)
    if is_main:
        (args.outdir / "config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n", encoding="utf-8")

    index = build_or_load_imagenet_index(
        args.data_root,
        args.index_cache,
        strict_imagenet1k=args.strict_imagenet1k,
        is_rank0=is_main,
        barrier_fn=dist.barrier if distributed else None,
    )
    rows = select_stratified_subset(index["train"], args.max_train_samples)
    transform = build_pretrain_transform(args.image_size)
    dataset = ImageNetPretrainDataset(args.data_root, rows, transform)
    sampler = ExactStepDistributedSampler(
        len(dataset), world_size=world, rank=rank,
        per_gpu_batch_size=args.per_gpu_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.per_gpu_batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    model = VarGMAEPE2(
        image_size=args.image_size,
        patch_size=16,
        masking_ratio=args.masking_ratio,
        num_gaussians=512,
        camera_model="pinhole",
        camera_z=args.camera_z,
        experiment=args.experiment,
        var_mode="voxel" if args.experiment == "A3" else "gate",
    ).to(device)
    if distributed:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
    raw_model = model.module if isinstance(model, DDP) else model
    optimizer = build_optimizer(model, args.lr, args.weight_decay)
    steps_per_epoch = max(1, len(loader) // max(args.grad_accum_steps, 1))
    schedule = WarmupCosineSchedule(args.lr, args.min_lr, args.warmup_epochs, args.epochs, steps_per_epoch)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda" and args.precision == "fp16")
    metrics_path = args.outdir / "events.jsonl"
    global_step = 0
    schedule.apply(optimizer, global_step)
    optimizer.zero_grad(set_to_none=True)
    start_time = time.time()

    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        model.train()
        gate_temp, hard_ste = gate_schedule(epoch, args.epochs)
        running = {}
        epoch_updates = 0
        for micro_step, batch in enumerate(loader):
            images = batch[0].to(device, non_blocking=True)
            with autocast_context(device, args.precision):
                state = raw_model.predict_view_state(
                    images,
                    focal_length=args.focal_length,
                    gate_temp=gate_temp,
                    hard_ste=hard_ste,
                )
                total, aux = compute_vargmae_losses(
                    raw_model,
                    state,
                    state["gt_patches"],
                    state["masked_indices"],
                    state["unmasked_indices"],
                    epoch=epoch,
                    focal_length=args.focal_length,
                    lod_weight=0.0 if args.experiment == "A1" else 0.15,
                    budget_weight=0.0 if args.experiment in ("A1", "A3") else 0.02,
                    bin_weight=0.0 if args.experiment in ("A1", "A3") else 0.005,
                )
                loss = total / max(args.grad_accum_steps, 1)
            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            if (micro_step + 1) % max(args.grad_accum_steps, 1) == 0:
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                epoch_updates += 1
                lr = schedule.apply(optimizer, global_step)
                for key, value in aux.items():
                    running[key] = running.get(key, 0.0) + scalar(value)
                running["loss"] = running.get("loss", 0.0) + scalar(total)
                if args.smoke_steps > 0 and global_step >= args.smoke_steps:
                    break
        if is_main:
            row = {
                "epoch": epoch,
                "step": global_step,
                "experiment": args.experiment,
                "gate_temp": gate_temp,
                "hard_ste": hard_ste,
                "lr": lr if "lr" in locals() else args.lr,
                "elapsed_sec": time.time() - start_time,
            }
            for key, value in running.items():
                row[key] = value / max(1, epoch_updates)
            # Explicit names are kept in every event for downstream dashboards.
            for key in ("active_k_mean", "active_k_std", "active_k_min", "active_k_max", "hard_active_k_mean"):
                row.setdefault(key, float("nan"))
            write_jsonl(metrics_path, row)
            if args.save_every_epochs and (epoch + 1) % args.save_every_epochs == 0:
                torch.save({"model": raw_model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch, "step": global_step}, args.outdir / "last.pt")
        if args.smoke_steps > 0 and global_step >= args.smoke_steps:
            break
    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
