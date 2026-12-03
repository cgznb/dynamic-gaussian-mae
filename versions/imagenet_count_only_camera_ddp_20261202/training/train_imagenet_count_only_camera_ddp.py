#!/usr/bin/env python3
"""Multi-GPU DDP ImageNet-1K pretraining for Count-only + Camera GMAE variants.

Integrates S1 bounded-Poisson dynamic Gaussian prefix counting with the
paper-aligned ImageNet-1K ViT-Base Camera GMAE recipe (arXiv:2501.03229v1):
- Dataset: ImageNet-1K (1,281,167 train / 50,000 val, 224x224, patch_size=16)
- Architecture: ViT-Base encoder (768d, 12L, 12H) + lightweight ViT decoder
  (512d, 8L, 16H) + S1 8x8 SpatialCrossAttentionReader + dynamic prefix
  query bank up to max_gaussians (512 or 1024), masking_ratio=0.75
- Objective: masked-only pixel RGB MSE (loss_target="masked", scale_factor=1.0)
  + count REINFORCE (detached per-image MSE, in-batch LOO baseline)
  + count_cost * E[K] / reference_budget
- Schedule: 400 epochs, 20-epoch linear warmup + cosine decay, AdamW
  (peak_lr=1e-4, min_lr=0.0, betas=(0.9, 0.95), weight_decay=0.05)
- Default 1x8 topology: world_size=8, per_gpu_batch_size=128, grad_accum_steps=4
  -> effective_batch_size=4096 (exact match to 2x8 fixed-count baselines).
"""
from __future__ import annotations

import argparse
import contextlib
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import socket
import subprocess
import sys
import time
import traceback

import numpy as np
from PIL import Image
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Subset

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_ROOT.parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.imagenet_count_only_camera_gmae import (
    CAMERA_VARIANTS,
    LOSS_TARGETS,
    build_imagenet_count_only_camera_model,
)
from training.imagenet_data import (
    ExactStepDistributedSampler,
    ImageNetPretrainDataset,
    build_eval_transform,
    build_or_load_imagenet_index,
    build_pretrain_transform,
    deterministic_patch_perm,
    select_stratified_subset,
    shard_validation_indices,
)
from training.schedule import WarmupCosineSchedule

SOURCE_FILES = (
    "src/__init__.py",
    "src/spatial_reader.py",
    "src/imagenet_count_only_camera_gmae.py",
    "training/__init__.py",
    "training/imagenet_data.py",
    "training/schedule.py",
    "training/train_imagenet_count_only_camera_ddp.py",
)

RESUME_INVARIANT_KEYS = (
    "variant",
    "image_size",
    "patch_size",
    "masking_ratio",
    "encoder_dim",
    "encoder_depth",
    "encoder_heads",
    "encoder_dim_head",
    "decoder_dim",
    "decoder_depth",
    "decoder_heads",
    "decoder_dim_head",
    "max_gaussians",
    "initial_expected_count",
    "reference_budget",
    "count_cost",
    "intensity_grid",
    "reader_heads",
    "fourier_bands",
    "scale_factor",
    "focal_length",
    "loss_target",
    "camera_dim",
    "camera_heads",
    "camera_reader_depth",
    "camera_trunk_depth",
    "camera_iterations",
    "camera_mlp_ratio",
    "camera_layer_scale_init",
    "effective_batch_size",
    "epochs",
    "warmup_epochs",
    "peak_lr",
    "min_lr",
    "weight_decay",
    "optimizer_betas",
    "steps_per_epoch",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def atomic_torch_save(payload: dict, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def psnr_from_mse(mse: float) -> float:
    if mse <= 0.0:
        return 99.0
    return float(-10.0 * math.log10(max(mse, 1e-12)))


def count_objective(
    aux: dict,
    *,
    count_cost: float,
    reference_budget: float,
    baseline_state: dict,
) -> tuple[torch.Tensor, dict]:
    """Compute total objective = recon_mse + REINFORCE + cardinality_penalty.

    Per-image reconstruction loss is strictly detached inside REINFORCE so the
    camera and Gaussian heads receive only smooth deterministic rendering MSE
    gradients while the S1 intensity head receives policy + cardinality gradients.
    """
    reconstruction = aux["reconstruction_loss_per_image"].float()
    log_probability = aux["count_log_prob"].float()
    expected_count = aux["expected_count"].float()
    for name, tensor in (
        ("reconstruction", reconstruction),
        ("count_log_prob", log_probability),
        ("expected_count", expected_count),
    ):
        if tensor.ndim != 1 or not torch.isfinite(tensor).all():
            raise FloatingPointError(f"Invalid per-image {name}")
    if (
        reconstruction.shape != log_probability.shape
        or reconstruction.shape != expected_count.shape
    ):
        raise ValueError(
            "reconstruction, count_log_prob, and expected_count must share [B] shape"
        )

    reward = reconstruction.detach()
    if len(reward) > 1:
        baseline = (reward.sum() - reward) / float(len(reward) - 1)
    else:
        baseline = reward.new_full(reward.shape, float(baseline_state["value"]))

    policy_loss = ((reward - baseline.detach()) * log_probability).mean()
    cardinality_penalty = (
        float(count_cost) * expected_count.mean() / float(reference_budget)
    )
    objective = reconstruction.mean() + policy_loss + cardinality_penalty
    diag = {
        "reconstruction_loss": reconstruction.mean().detach(),
        "policy_loss": policy_loss.detach(),
        "cardinality_penalty": cardinality_penalty.detach(),
        "expected_count": expected_count.mean().detach(),
        "raw_expected_count": aux["raw_expected_count"].float().mean().detach(),
        "sampled_count_mean": aux["counts"].float().mean().detach(),
        "sampled_count_min": aux["counts"].min().detach(),
        "sampled_count_max": aux["counts"].max().detach(),
    }
    return objective, diag


def update_baseline(
    baseline_state: dict, reconstruction_mean: float, decay: float
) -> None:
    if baseline_state["updates"]:
        baseline_state["value"] = (
            decay * float(baseline_state["value"])
            + (1.0 - decay) * float(reconstruction_mean)
        )
    else:
        baseline_state["value"] = float(reconstruction_mean)
    baseline_state["updates"] = int(baseline_state["updates"]) + 1


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=CAMERA_VARIANTS, required=True)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("/projects/xts0030/public/datasets/imagenet"),
    )
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--index-cache", type=Path, default=None)
    parser.add_argument(
        "--strict-imagenet1k",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    # Model architecture (paper ViT-Base + lightweight decoder)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--masking-ratio", type=float, default=0.75)
    parser.add_argument("--encoder-dim", type=int, default=768)
    parser.add_argument("--encoder-depth", type=int, default=12)
    parser.add_argument("--encoder-heads", type=int, default=12)
    parser.add_argument("--encoder-dim-head", type=int, default=64)
    parser.add_argument("--decoder-dim", type=int, default=512)
    parser.add_argument("--decoder-depth", type=int, default=8)
    parser.add_argument("--decoder-heads", type=int, default=16)
    parser.add_argument("--decoder-dim-head", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--emb-dropout", type=float, default=0.0)

    # S1 Count-only dynamic Gaussian parameters
    parser.add_argument("--max-gaussians", type=int, default=1024)
    parser.add_argument("--initial-expected-count", type=float, default=512.0)
    parser.add_argument("--reference-budget", type=float, default=512.0)
    parser.add_argument("--count-cost", type=float, default=0.003)
    parser.add_argument("--baseline-decay", type=float, default=0.95)
    parser.add_argument("--intensity-grid", type=int, nargs=2, default=[8, 8])
    parser.add_argument("--reader-heads", type=int, default=8)
    parser.add_argument("--fourier-bands", type=int, default=4)

    # Rendering & objective
    parser.add_argument("--scale-factor", type=float, default=1.0)
    parser.add_argument("--focal-length", type=float, default=150.0)
    parser.add_argument("--loss-target", choices=LOSS_TARGETS, default="masked")

    # Camera module
    parser.add_argument("--camera-dim", type=int, default=384)
    parser.add_argument("--camera-heads", type=int, default=6)
    parser.add_argument("--camera-reader-depth", type=int, default=1)
    parser.add_argument("--camera-trunk-depth", type=int, default=4)
    parser.add_argument("--camera-iterations", type=int, default=4)
    parser.add_argument("--camera-mlp-ratio", type=float, default=4.0)
    parser.add_argument("--camera-layer-scale-init", type=float, default=0.01)
    parser.add_argument("--camera-dropout", type=float, default=0.0)

    # Optimization & schedule (1x8 default: 8 * 128 * 4 = 4096)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--warmup-epochs", type=int, default=20)
    parser.add_argument("--per-gpu-batch-size", type=int, default=128)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--expected-world-size", type=int, default=None)
    parser.add_argument("--expected-effective-batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-scaling", choices=("none", "mae256"), default="none")
    parser.add_argument("--min-lr", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--optimizer-betas", type=float, nargs=2, default=[0.9, 0.95])
    parser.add_argument(
        "--wd-exclude-norm-bias",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--clip-grad-norm", type=float, default=None)
    parser.add_argument("--crop-scale", type=float, nargs=2, default=[0.2, 1.0])
    parser.add_argument("--randaugment", action="store_true")

    # Precision & runtime
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--backend", choices=("auto", "nccl", "gloo"), default="auto")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--memory-fraction", type=float, default=None)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--val-seed", type=int, default=1044)
    parser.add_argument("--val-samples", type=int, default=4096)
    parser.add_argument("--val-batch-size", type=int, default=None)
    parser.add_argument("--val-every-epochs", type=int, default=1)
    parser.add_argument("--vis-samples", type=int, default=4)
    parser.add_argument("--log-every-steps", type=int, default=20)
    parser.add_argument("--save-every-epochs", type=int, default=1)
    parser.add_argument("--save-every-steps", type=int, default=100)
    parser.add_argument("--milestone-every-epochs", type=int, default=50)
    parser.add_argument("--early-stopping-patience", type=int, default=0)

    # Resume / debug / preflight
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--check-only", action="store_true")

    args = parser.parse_args(argv)
    _validate_args(parser, args)
    return args


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    if args.warmup_epochs < 0 or args.warmup_epochs > args.epochs:
        parser.error("--warmup-epochs must be in [0, epochs]")
    if args.per_gpu_batch_size <= 0 or args.grad_accum_steps <= 0:
        parser.error("--per-gpu-batch-size and --grad-accum-steps must be positive")
    if args.max_gaussians <= 0:
        parser.error("--max-gaussians must be positive")
    if not math.isfinite(args.initial_expected_count) or args.initial_expected_count <= 0:
        parser.error("--initial-expected-count must be positive")
    if not math.isfinite(args.reference_budget) or args.reference_budget <= 0:
        parser.error("--reference-budget must be positive")
    if not math.isfinite(args.count_cost) or args.count_cost < 0:
        parser.error("--count-cost must be finite nonnegative")
    if not math.isfinite(args.baseline_decay) or not (0.0 <= args.baseline_decay < 1.0):
        parser.error("--baseline-decay must be in [0, 1)")
    if args.scale_factor <= 0.0 or args.focal_length <= 0.0:
        parser.error("--scale-factor and --focal-length must be positive")
    if args.lr <= 0.0 or args.min_lr < 0.0 or args.min_lr > args.lr:
        parser.error("--lr must be > 0 and 0 <= --min-lr <= --lr")
    if args.weight_decay < 0.0:
        parser.error("--weight-decay must be nonnegative")
    if any(not 0.0 <= b < 1.0 for b in args.optimizer_betas):
        parser.error("--optimizer-betas must be in [0, 1)")
    if not (0.0 < args.crop_scale[0] <= args.crop_scale[1] <= 1.0):
        parser.error("--crop-scale must satisfy 0 < min <= max <= 1")
    if args.clip_grad_norm is not None and args.clip_grad_norm <= 0.0:
        parser.error("--clip-grad-norm must be positive when set")
    if args.early_stopping_patience < 0:
        parser.error("--early-stopping-patience must be >= 0")
    if args.train_limit is not None and args.train_limit <= 0:
        parser.error("--train-limit must be positive")
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    if args.save_every_steps is not None and args.save_every_steps <= 0:
        parser.error("--save-every-steps must be positive")
    if args.resume is not None and args.auto_resume:
        parser.error("Pass either --resume or --auto-resume, not both")


def model_and_camera_configs(args: argparse.Namespace) -> tuple[dict, dict]:
    model_cfg = dict(
        image_size=(args.image_size, args.image_size),
        patch_size=args.patch_size,
        encoder_dim=args.encoder_dim,
        encoder_depth=args.encoder_depth,
        encoder_heads=args.encoder_heads,
        encoder_dim_head=args.encoder_dim_head,
        dropout=args.dropout,
        emb_dropout=args.emb_dropout,
        decoder_dim=args.decoder_dim,
        masking_ratio=args.masking_ratio,
        decoder_depth=args.decoder_depth,
        decoder_heads=args.decoder_heads,
        decoder_dim_head=args.decoder_dim_head,
        channels=3,
        max_gaussians=args.max_gaussians,
        initial_expected_count=args.initial_expected_count,
        intensity_grid=tuple(int(x) for x in args.intensity_grid),
        reader_heads=args.reader_heads,
        fourier_bands=args.fourier_bands,
    )
    camera_cfg = dict(
        camera_dim=args.camera_dim,
        camera_heads=args.camera_heads,
        camera_reader_depth=args.camera_reader_depth,
        camera_trunk_depth=args.camera_trunk_depth,
        camera_iterations=args.camera_iterations,
        camera_mlp_ratio=args.camera_mlp_ratio,
        camera_layer_scale_init=args.camera_layer_scale_init,
        camera_dropout=args.camera_dropout,
    )
    return model_cfg, camera_cfg


def build_optimizer(model: torch.nn.Module, peak_lr: float, args: argparse.Namespace):
    if not args.wd_exclude_norm_bias or args.weight_decay == 0.0:
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW(
            params,
            lr=peak_lr,
            betas=tuple(args.optimizer_betas),
            weight_decay=args.weight_decay,
        )

    no_decay_names = {
        "pos_embedding",
        "decoder_pos_embedding",
        "cls_token",
        "gaussian_tokens",
    }
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if (
            param.ndim <= 1
            or name in no_decay_names
            or leaf in {"bias", "gamma", "raw_sigma", "query_token", "empty_camera_tokens"}
        ):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": float(args.weight_decay)},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        param_groups,
        lr=peak_lr,
        betas=tuple(args.optimizer_betas),
    )


def init_distributed(args: argparse.Namespace) -> tuple[bool, int, int, int, torch.device]:
    env_world = int(os.environ.get("WORLD_SIZE", "1"))
    env_rank = int(os.environ.get("RANK", "0"))
    env_local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_ddp = env_world > 1 or "RANK" in os.environ

    if args.device == "cpu":
        use_cuda = False
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via --device cuda, but unavailable")
        use_cuda = True
    else:
        use_cuda = torch.cuda.is_available()

    if not use_cuda and args.precision != "fp32":
        raise ValueError("CPU execution requires --precision fp32")

    if use_cuda:
        device = torch.device(f"cuda:{env_local_rank}" if use_ddp else "cuda:0")
        torch.cuda.set_device(device)
        if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("Selected CUDA GPU does not support bf16")
        if args.memory_fraction is not None:
            torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    else:
        device = torch.device("cpu")

    if use_ddp:
        backend = args.backend
        if backend == "auto":
            backend = "nccl" if use_cuda else "gloo"
        dist.init_process_group(
            backend=backend,
            timeout=timedelta(minutes=30),
        )
    return use_ddp, env_rank, env_local_rank, env_world, device


def barrier_if_ddp(use_ddp: bool, device: torch.device) -> None:
    if not use_ddp:
        return
    if device.type == "cuda" and dist.get_backend() == "nccl":
        dist.barrier(device_ids=[device.index])
    else:
        dist.barrier()


def all_reduce_op(tensor: torch.Tensor, use_ddp: bool, op=dist.ReduceOp.SUM) -> torch.Tensor:
    if use_ddp:
        dist.all_reduce(tensor, op=op)
    return tensor


def set_deterministic_stream_seed(
    base_seed: int, rank: int, epoch: int, micro_step: int = 0
) -> None:
    derived = (
        int(base_seed)
        + int(rank) * 10_007
        + int(epoch) * 1_000_003
        + int(micro_step) * 97
    ) % (2**31 - 1)
    random.seed(derived)
    np.random.seed(derived)
    torch.manual_seed(derived)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(derived)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed + worker_id)
    np.random.seed(worker_seed + worker_id)


def autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "fp32":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def save_visualization_grid(
    path: Path,
    images: torch.Tensor,
    masks: torch.Tensor,
    predictions: torch.Tensor,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    gt = images.detach().float().clamp(0.0, 1.0).cpu()
    pred = predictions.detach().float().clamp(0.0, 1.0).cpu()
    mask_f = masks.detach().float().cpu()
    masked_input = gt * (1.0 - mask_f) + 0.5 * mask_f
    composite = gt * (1.0 - mask_f) + pred * mask_f

    panels = []
    for i in range(gt.shape[0]):
        row = torch.cat([gt[i], masked_input[i], composite[i], pred[i]], dim=2)
        panels.append(row)
    grid = torch.cat(panels, dim=1)
    arr = (grid.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(arr).save(path)


@torch.no_grad()
def evaluate_validation(
    raw_model: torch.nn.Module,
    val_dataset: ImageNetPretrainDataset,
    args: argparse.Namespace,
    *,
    use_ddp: bool,
    rank: int,
    world_size: int,
    device: torch.device,
    outdir: Path,
    epoch: int,
    step: int,
) -> dict:
    raw_model.eval()
    shard_indices = shard_validation_indices(len(val_dataset), world_size, rank)
    val_bs = args.val_batch_size or args.per_gpu_batch_size
    subset = Subset(val_dataset, shard_indices)
    loader = DataLoader(
        subset,
        batch_size=val_bs,
        shuffle=False,
        num_workers=min(args.workers, 4),
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    # [count, masked_mse, full_mse, visible_mse, cam_energy,
    #  focal_sum, focal_sq, tx_sum, tx_sq, ty_sum, ty_sq,
    #  exp_k_sum, raw_k_sum, gen_k_sum, gen_k_sq]
    stats = torch.zeros(15, device=device, dtype=torch.float64)
    gen_k_min = torch.tensor(float("inf"), device=device, dtype=torch.float64)
    gen_k_max = torch.tensor(float("-inf"), device=device, dtype=torch.float64)

    for batch_idx, (images, _labels, sample_indices) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        perms = deterministic_patch_perm(
            args.val_seed, sample_indices, raw_model.num_patches
        ).to(device, non_blocking=True)
        want_vis = rank == 0 and batch_idx == 0 and args.vis_samples > 0

        with autocast_context(device, args.precision):
            if want_vis:
                loss, pred_imgs, _, _, mask, aux = raw_model(
                    images,
                    focal_length=args.focal_length,
                    scale_factor=args.scale_factor,
                    loss_target=args.loss_target,
                    loss_reduction="mean",
                    rand_perm=perms,
                    count_mode="deterministic",
                    return_imgs=True,
                    return_mask=True,
                    return_aux=True,
                )
                vis_n = min(args.vis_samples, images.shape[0])
                save_visualization_grid(
                    outdir / "visualizations" / f"epoch_{epoch:04d}_step_{step:08d}.png",
                    images[:vis_n],
                    mask[:vis_n],
                    pred_imgs[:vis_n],
                )
            else:
                loss, aux = raw_model(
                    images,
                    focal_length=args.focal_length,
                    scale_factor=args.scale_factor,
                    loss_target=args.loss_target,
                    loss_reduction="mean",
                    rand_perm=perms,
                    count_mode="deterministic",
                    return_aux=True,
                )

        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite validation loss on rank {rank}")

        bsz = float(images.shape[0])
        cam = aux["camera"].double()
        focal, tx, ty = cam[:, 0], cam[:, 1], cam[:, 2]
        exp_k = aux["expected_count"].double()
        raw_k = aux["raw_expected_count"].double()
        gen_k = aux["counts"].double()

        stats[0] += bsz
        stats[1] += float(aux["masked_mse"].item()) * bsz
        stats[2] += float(aux["full_image_mse"].item()) * bsz
        stats[3] += float(aux["visible_mse"].item()) * bsz
        stats[4] += float(aux["camera_output_energy"].item()) * bsz
        stats[5] += focal.sum()
        stats[6] += focal.square().sum()
        stats[7] += tx.sum()
        stats[8] += tx.square().sum()
        stats[9] += ty.sum()
        stats[10] += ty.square().sum()
        stats[11] += exp_k.sum()
        stats[12] += raw_k.sum()
        stats[13] += gen_k.sum()
        stats[14] += gen_k.square().sum()
        gen_k_min = torch.minimum(gen_k_min, gen_k.min())
        gen_k_max = torch.maximum(gen_k_max, gen_k.max())

    all_reduce_op(stats, use_ddp, dist.ReduceOp.SUM)
    all_reduce_op(gen_k_min, use_ddp, dist.ReduceOp.MIN)
    all_reduce_op(gen_k_max, use_ddp, dist.ReduceOp.MAX)

    total_n = max(1.0, float(stats[0].item()))
    masked_mse = float(stats[1].item() / total_n)
    full_mse = float(stats[2].item() / total_n)
    visible_mse = float(stats[3].item() / total_n)
    cam_energy = float(stats[4].item() / total_n)

    focal_mean = float(stats[5].item() / total_n)
    focal_std = math.sqrt(max(0.0, float(stats[6].item() / total_n) - focal_mean**2))
    tx_mean = float(stats[7].item() / total_n)
    tx_std = math.sqrt(max(0.0, float(stats[8].item() / total_n) - tx_mean**2))
    ty_mean = float(stats[9].item() / total_n)
    ty_std = math.sqrt(max(0.0, float(stats[10].item() / total_n) - ty_mean**2))

    expected_k_mean = float(stats[11].item() / total_n)
    raw_k_mean = float(stats[12].item() / total_n)
    generated_k_mean = float(stats[13].item() / total_n)
    generated_k_std = math.sqrt(
        max(0.0, float(stats[14].item() / total_n) - generated_k_mean**2)
    )

    selection_mse = masked_mse if args.loss_target == "masked" else full_mse
    return {
        "epoch": int(epoch),
        "step": int(step),
        "samples": int(round(total_n)),
        "selection_metric": f"{args.loss_target}_mse",
        "selection_mse": selection_mse,
        "masked_mse": masked_mse,
        "full_image_mse": full_mse,
        "visible_mse": visible_mse,
        "masked_psnr": psnr_from_mse(masked_mse),
        "full_psnr": psnr_from_mse(full_mse),
        "camera_output_energy": cam_energy,
        "focal_mean": focal_mean,
        "focal_std": focal_std,
        "tx_mean": tx_mean,
        "tx_std": tx_std,
        "ty_mean": ty_mean,
        "ty_std": ty_std,
        "expected_count_mean": expected_k_mean,
        "raw_expected_count_mean": raw_k_mean,
        "generated_count_mean": generated_k_mean,
        "generated_count_std": generated_k_std,
        "generated_count_min": int(gen_k_min.item()) if math.isfinite(gen_k_min.item()) else 0,
        "generated_count_max": int(gen_k_max.item()) if math.isfinite(gen_k_max.item()) else 0,
    }


def run_check_only(args: argparse.Namespace) -> int:
    world_size = args.expected_world_size or int(os.environ.get("WORLD_SIZE", "8"))
    effective_batch = world_size * args.per_gpu_batch_size * args.grad_accum_steps
    if (
        args.expected_effective_batch_size is not None
        and effective_batch != args.expected_effective_batch_size
    ):
        raise ValueError(
            f"Effective batch mismatch: {effective_batch} != {args.expected_effective_batch_size}"
        )
    peak_lr = (
        args.lr * effective_batch / 256.0 if args.lr_scaling == "mae256" else args.lr
    )
    cache_path = args.index_cache
    if cache_path is None and args.strict_imagenet1k:
        cache_path = Path(
            "/projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_index_v1.json.gz"
        )
    index_payload = build_or_load_imagenet_index(
        args.data_root,
        cache_path=cache_path,
        strict_imagenet1k=args.strict_imagenet1k,
        is_rank0=True,
    )
    train_count = (
        min(args.train_limit, len(index_payload["train"]))
        if args.train_limit
        else len(index_payload["train"])
    )
    steps_per_epoch = train_count // effective_batch
    if steps_per_epoch < 1:
        raise ValueError(
            f"train_count ({train_count}) < effective_batch_size ({effective_batch})"
        )
    schedule = WarmupCosineSchedule(
        peak_lr=peak_lr,
        min_lr=args.min_lr,
        warmup_epochs=args.warmup_epochs,
        total_epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
    )
    model_cfg, camera_cfg = model_and_camera_configs(args)
    model = build_imagenet_count_only_camera_model(
        args.variant, model_cfg, camera_cfg, init_seed=args.seed
    )
    param_count = sum(p.numel() for p in model.parameters())
    report = {
        "status": "preflight_ok",
        "checked_at": utc_now(),
        "variant": args.variant,
        "max_gaussians": args.max_gaussians,
        "count_cost": args.count_cost,
        "initial_expected_count": args.initial_expected_count,
        "reference_budget": args.reference_budget,
        "parameters": param_count,
        "world_size_assumed": world_size,
        "per_gpu_batch_size": args.per_gpu_batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "effective_batch_size": effective_batch,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": schedule.total_steps,
        "warmup_steps": schedule.warmup_steps,
        "peak_lr": peak_lr,
        "loss_target": args.loss_target,
        "scale_factor": args.scale_factor,
        "dataset_summary": index_payload["summary"],
        "source_sha256": {rel: sha256_file(PKG_ROOT / rel) for rel in SOURCE_FILES},
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.check_only:
        return run_check_only(args)

    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    use_ddp, rank, local_rank, world_size, device = init_distributed(args)
    is_rank0 = rank == 0
    outdir = args.outdir.resolve()

    try:
        if args.expected_world_size is not None and world_size != args.expected_world_size:
            raise RuntimeError(
                f"Expected world_size={args.expected_world_size}, got world_size={world_size}"
            )
        effective_batch_size = (
            world_size * args.per_gpu_batch_size * args.grad_accum_steps
        )
        if (
            args.expected_effective_batch_size is not None
            and effective_batch_size != args.expected_effective_batch_size
        ):
            raise RuntimeError(
                f"Expected effective_batch_size={args.expected_effective_batch_size}, "
                f"got {effective_batch_size} ({world_size} * {args.per_gpu_batch_size} * {args.grad_accum_steps})"
            )

        peak_lr = (
            args.lr * effective_batch_size / 256.0
            if args.lr_scaling == "mae256"
            else args.lr
        )

        if is_rank0:
            outdir.mkdir(parents=True, exist_ok=True)
            (outdir / "checkpoints").mkdir(exist_ok=True)
            (outdir / "source").mkdir(exist_ok=True)
        barrier_if_ddp(use_ddp, device)

        cache_path = args.index_cache
        if cache_path is None:
            if args.strict_imagenet1k:
                cache_path = Path(
                    "/projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_index_v1.json.gz"
                )
            else:
                cache_path = outdir / "dataset_index_cache.json.gz"

        index_payload = build_or_load_imagenet_index(
            args.data_root,
            cache_path=cache_path,
            strict_imagenet1k=args.strict_imagenet1k,
            is_rank0=is_rank0,
            barrier_fn=lambda: barrier_if_ddp(use_ddp, device),
        )

        train_rows = (
            index_payload["train"][: args.train_limit]
            if args.train_limit
            else index_payload["train"]
        )
        val_rows = select_stratified_subset(index_payload["val"], args.val_samples)

        train_dataset = ImageNetPretrainDataset(
            args.data_root,
            train_rows,
            build_pretrain_transform(
                args.image_size,
                crop_scale=tuple(args.crop_scale),
                randaugment=args.randaugment,
            ),
        )
        val_dataset = ImageNetPretrainDataset(
            args.data_root,
            val_rows,
            build_eval_transform(args.image_size),
        )

        sampler = ExactStepDistributedSampler(
            len(train_dataset),
            world_size=world_size,
            rank=rank,
            per_gpu_batch_size=args.per_gpu_batch_size,
            grad_accum_steps=args.grad_accum_steps,
            seed=args.seed,
        )
        steps_per_epoch = sampler.steps_per_epoch
        schedule = WarmupCosineSchedule(
            peak_lr=peak_lr,
            min_lr=args.min_lr,
            warmup_epochs=args.warmup_epochs,
            total_epochs=args.epochs,
            steps_per_epoch=steps_per_epoch,
        )

        model_cfg, camera_cfg = model_and_camera_configs(args)
        raw_model = build_imagenet_count_only_camera_model(
            args.variant, model_cfg, camera_cfg, init_seed=args.seed
        ).to(device)
        param_count = sum(p.numel() for p in raw_model.parameters())

        optimizer = build_optimizer(raw_model, peak_lr, args)
        schedule.apply(optimizer, 0)
        scaler = torch.cuda.amp.GradScaler(
            enabled=(device.type == "cuda" and args.precision == "fp16")
        )

        source_hashes = {rel: sha256_file(PKG_ROOT / rel) for rel in SOURCE_FILES}
        try:
            git_commit = subprocess.check_output(
                ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            git_commit = None

        manifest = {
            "data_root": str(args.data_root.resolve()),
            "strict_imagenet1k": bool(args.strict_imagenet1k),
            "dataset_summary": index_payload["summary"],
            "train_selected_count": len(train_dataset),
            "train_used_per_epoch": sampler.total_used_samples,
            "val_selected_count": len(val_dataset),
            "val_selection": "stratified_even_stride_over_sorted_label_and_path",
            "model_stage": "count_only",
            "query_selection": "learned_bank_prefix",
            "objective": (
                f"{args.loss_target} RGB MSE + count REINFORCE (LOO baseline, detached MSE) "
                "+ count_cost * E[K] / reference_budget"
            ),
        }
        run_config = {
            k: (str(v) if isinstance(v, Path) else list(v) if isinstance(v, tuple) else v)
            for k, v in vars(args).items()
        }
        run_config.update(
            {
                "world_size": world_size,
                "effective_batch_size": effective_batch_size,
                "steps_per_epoch": steps_per_epoch,
                "total_steps": schedule.total_steps,
                "warmup_steps": schedule.warmup_steps,
                "peak_lr": peak_lr,
                "parameters": param_count,
                "model_config": model_cfg,
                "camera_config": camera_cfg,
                "source_commit": git_commit,
                "source_sha256": source_hashes,
                "torch_version": str(torch.__version__),
                "cuda_version": torch.version.cuda,
                "gpu_name": (
                    torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
                ),
            }
        )

        resume_path = args.resume
        if resume_path is None and args.auto_resume:
            candidate = outdir / "last.pt"
            if candidate.is_file():
                resume_path = candidate

        start_epoch = 0
        skip_micro_batches = 0
        completed_steps = 0
        best_val_mse = math.inf
        best_epoch = 0
        patience_counter = 0
        baseline_state = {"value": 0.0, "updates": 0}
        last_validation = None

        if resume_path is not None:
            ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
            saved_cfg = ckpt.get("config", {})
            for key in RESUME_INVARIANT_KEYS:
                if key in saved_cfg and saved_cfg[key] != run_config.get(key):
                    raise ValueError(
                        f"Resume mismatch for {key}: saved={saved_cfg[key]!r} vs current={run_config.get(key)!r}"
                    )
            raw_model.load_state_dict(ckpt["model"], strict=True)
            optimizer.load_state_dict(ckpt["optimizer"])
            if "scaler" in ckpt and scaler.is_enabled():
                scaler.load_state_dict(ckpt["scaler"])
            start_epoch = int(ckpt["epoch"])
            skip_micro_batches = int(ckpt.get("next_micro_batch", 0))
            completed_steps = int(ckpt["step"])
            best_val_mse = float(ckpt.get("best_val_mse", math.inf))
            best_epoch = int(ckpt.get("best_epoch", 0))
            patience_counter = int(ckpt.get("patience_counter", 0))
            if "baseline_state" in ckpt:
                baseline_state = dict(ckpt["baseline_state"])
            last_validation = ckpt.get("last_validation")

        ddp_model: torch.nn.Module = (
            DDP(
                raw_model,
                device_ids=[local_rank] if device.type == "cuda" else None,
                output_device=local_rank if device.type == "cuda" else None,
                find_unused_parameters=False,
                gradient_as_bucket_view=True,
            )
            if use_ddp
            else raw_model
        )

        events_path = outdir / "events.jsonl"
        metrics_csv_path = outdir / "metrics.csv"
        csv_fields = [
            "time",
            "kind",
            "step",
            "epoch",
            "lr",
            "train_total_loss",
            "train_recon_loss",
            "train_policy_loss",
            "train_cardinality_penalty",
            "train_masked_mse",
            "train_full_mse",
            "train_visible_mse",
            "train_expected_count",
            "train_sampled_count_mean",
            "train_sampled_count_min",
            "train_sampled_count_max",
            "train_camera_energy",
            "val_selection_mse",
            "val_masked_mse",
            "val_full_mse",
            "val_visible_mse",
            "val_masked_psnr",
            "val_full_psnr",
            "val_expected_count",
            "val_raw_expected_count",
            "val_generated_count_mean",
            "val_generated_count_std",
            "val_generated_count_min",
            "val_generated_count_max",
            "val_camera_energy",
            "val_focal_mean",
            "val_focal_std",
            "val_tx_mean",
            "val_tx_std",
            "val_ty_mean",
            "val_ty_std",
            "patience_counter",
            "samples_per_sec_global",
            "cuda_peak_allocated_mib",
        ]

        def write_event(kind: str, **fields) -> None:
            if not is_rank0:
                return
            record = {"time": utc_now(), "kind": kind, **fields}
            with events_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")

        def write_csv_row(row: dict) -> None:
            if not is_rank0:
                return
            exists = metrics_csv_path.is_file() and metrics_csv_path.stat().st_size > 0
            with metrics_csv_path.open("a", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=csv_fields)
                if not exists:
                    writer.writeheader()
                writer.writerow({k: row.get(k, "") for k in csv_fields})

        def save_state(
            target: Path,
            *,
            epoch_val: int,
            next_micro: int,
            step_val: int,
        ) -> None:
            if not is_rank0:
                return
            payload = {
                "format_version": 1,
                "saved_at": utc_now(),
                "variant": args.variant,
                "max_gaussians": int(args.max_gaussians),
                "count_cost": float(args.count_cost),
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "lr_schedule": schedule.state_dict(step_val),
                "baseline_state": dict(baseline_state),
                "epoch": int(epoch_val),
                "next_micro_batch": int(next_micro),
                "step": int(step_val),
                "best_val_mse": float(best_val_mse),
                "best_epoch": int(best_epoch),
                "patience_counter": int(patience_counter),
                "last_validation": last_validation,
                "config": run_config,
                "manifest": manifest,
            }
            atomic_torch_save(payload, target)

        if is_rank0:
            atomic_json(outdir / "manifest.json", manifest)
            atomic_json(
                outdir / ("resume_config.json" if resume_path else "config.json"),
                run_config,
            )
            for rel in SOURCE_FILES:
                dst = outdir / "source" / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(PKG_ROOT / rel, dst)
            if resume_path is not None:
                write_event(
                    "resumed",
                    checkpoint=str(resume_path),
                    epoch=start_epoch,
                    next_micro_batch=skip_micro_batches,
                    step=completed_steps,
                )
            else:
                write_event(
                    "started",
                    variant=args.variant,
                    max_gaussians=args.max_gaussians,
                    count_cost=args.count_cost,
                    world_size=world_size,
                    effective_batch_size=effective_batch_size,
                    parameters=param_count,
                    hostname=socket.gethostname(),
                )

        barrier_if_ddp(use_ddp, device)
        run_started_mono = time.monotonic()
        stopped_early = False
        stop_reason = None
        full_epochs_completed = start_epoch

        loader_gen = torch.Generator(device="cpu")
        loader_gen.manual_seed(args.seed + rank * 10_007)
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.per_gpu_batch_size,
            sampler=sampler,
            num_workers=args.workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(args.workers > 0),
            prefetch_factor=(2 if args.workers > 0 else None),
            worker_init_fn=seed_worker,
            generator=loader_gen,
            drop_last=False,
        )

        for epoch in range(start_epoch, args.epochs):
            ddp_model.train()
            initial_skip = skip_micro_batches if epoch == start_epoch else 0
            sampler.set_epoch(epoch, skip_micro_batches=initial_skip)
            set_deterministic_stream_seed(args.seed, rank, epoch, initial_skip)

            optimizer.zero_grad(set_to_none=True)
            # [total_loss, recon, policy, penalty, masked_mse, full_mse, vis_mse,
            #  exp_k, samp_k_mean, cam_energy]
            accum_stats = torch.zeros(10, device=device, dtype=torch.float64)
            step_k_min = torch.tensor(float("inf"), device=device, dtype=torch.float64)
            step_k_max = torch.tensor(float("-inf"), device=device, dtype=torch.float64)
            window_samples = 0
            window_t0 = time.monotonic()

            for local_idx, (images, _labels, _indices) in enumerate(train_loader):
                micro_idx = initial_skip + local_idx
                in_step_offset = micro_idx % args.grad_accum_steps
                is_sync_step = (in_step_offset == args.grad_accum_steps - 1)

                if in_step_offset == 0:
                    current_lr = schedule.apply(optimizer, completed_steps)
                else:
                    current_lr = optimizer.param_groups[0]["lr"]

                images = images.to(device, non_blocking=True)
                sync_ctx = (
                    contextlib.nullcontext()
                    if (not use_ddp or is_sync_step)
                    else ddp_model.no_sync()
                )

                with sync_ctx:
                    with autocast_context(device, args.precision):
                        _, aux = ddp_model(
                            images,
                            focal_length=args.focal_length,
                            scale_factor=args.scale_factor,
                            loss_target=args.loss_target,
                            loss_reduction="mean",
                            count_mode="sample",
                            return_aux=True,
                        )
                    objective, diag = count_objective(
                        aux,
                        count_cost=args.count_cost,
                        reference_budget=args.reference_budget,
                        baseline_state=baseline_state,
                    )
                    scaled_loss = objective / float(args.grad_accum_steps)
                    if not torch.isfinite(objective):
                        raise FloatingPointError(
                            f"Non-finite training objective on rank {rank} at epoch {epoch + 1}, step {completed_steps + 1}"
                        )
                    if scaler.is_enabled():
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                accum_stats[0] += float(objective.detach().item())
                accum_stats[1] += float(diag["reconstruction_loss"].item())
                accum_stats[2] += float(diag["policy_loss"].item())
                accum_stats[3] += float(diag["cardinality_penalty"].item())
                accum_stats[4] += float(aux["masked_mse"].item())
                accum_stats[5] += float(aux["full_image_mse"].item())
                accum_stats[6] += float(aux["visible_mse"].item())
                accum_stats[7] += float(diag["expected_count"].item())
                accum_stats[8] += float(diag["sampled_count_mean"].item())
                accum_stats[9] += float(aux["camera_output_energy"].item())
                step_k_min = torch.minimum(
                    step_k_min, diag["sampled_count_min"].to(torch.float64)
                )
                step_k_max = torch.maximum(
                    step_k_max, diag["sampled_count_max"].to(torch.float64)
                )

                if not is_sync_step:
                    continue

                if args.clip_grad_norm is not None:
                    if scaler.is_enabled():
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        raw_model.parameters(), args.clip_grad_norm
                    )

                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                # Update EMA fallback baseline deterministically across step mean
                step_recon_mean = float(accum_stats[1].item() / float(args.grad_accum_steps))
                update_baseline(baseline_state, step_recon_mean, args.baseline_decay)

                completed_steps += 1
                window_samples += effective_batch_size

                should_log = (
                    completed_steps == 1
                    or completed_steps % args.log_every_steps == 0
                    or (micro_idx + 1) == sampler.micro_batches_per_epoch
                    or (args.max_steps is not None and completed_steps >= args.max_steps)
                )
                if should_log:
                    step_means = accum_stats.clone() / float(args.grad_accum_steps)
                    all_reduce_op(step_means, use_ddp, dist.ReduceOp.SUM)
                    step_means /= float(world_size)
                    all_reduce_op(step_k_min, use_ddp, dist.ReduceOp.MIN)
                    all_reduce_op(step_k_max, use_ddp, dist.ReduceOp.MAX)

                    elapsed_w = max(1e-6, time.monotonic() - window_t0)
                    sps_global = window_samples / elapsed_w
                    peak_mib = (
                        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
                        if device.type == "cuda"
                        else 0.0
                    )
                    vals = [float(step_means[i].item()) for i in range(10)]
                    k_min_v = int(step_k_min.item()) if math.isfinite(step_k_min.item()) else 0
                    k_max_v = int(step_k_max.item()) if math.isfinite(step_k_max.item()) else 0

                    write_event(
                        "train",
                        epoch=epoch + 1,
                        step=completed_steps,
                        lr=current_lr,
                        train_total_loss=vals[0],
                        train_recon_loss=vals[1],
                        train_policy_loss=vals[2],
                        train_cardinality_penalty=vals[3],
                        train_masked_mse=vals[4],
                        train_full_mse=vals[5],
                        train_visible_mse=vals[6],
                        train_expected_count=vals[7],
                        train_sampled_count_mean=vals[8],
                        train_sampled_count_min=k_min_v,
                        train_sampled_count_max=k_max_v,
                        train_camera_energy=vals[9],
                        samples_per_sec_global=sps_global,
                        cuda_peak_allocated_mib=peak_mib,
                    )
                    write_csv_row(
                        {
                            "time": utc_now(),
                            "kind": "train",
                            "step": completed_steps,
                            "epoch": epoch + 1,
                            "lr": current_lr,
                            "train_total_loss": vals[0],
                            "train_recon_loss": vals[1],
                            "train_policy_loss": vals[2],
                            "train_cardinality_penalty": vals[3],
                            "train_masked_mse": vals[4],
                            "train_full_mse": vals[5],
                            "train_visible_mse": vals[6],
                            "train_expected_count": vals[7],
                            "train_sampled_count_mean": vals[8],
                            "train_sampled_count_min": k_min_v,
                            "train_sampled_count_max": k_max_v,
                            "train_camera_energy": vals[9],
                            "samples_per_sec_global": sps_global,
                            "cuda_peak_allocated_mib": peak_mib,
                        }
                    )
                    if is_rank0:
                        atomic_json(
                            outdir / "progress.json",
                            {
                                "status": "running",
                                "variant": args.variant,
                                "max_gaussians": args.max_gaussians,
                                "count_cost": args.count_cost,
                                "epoch": epoch + 1,
                                "requested_epochs": args.epochs,
                                "step": completed_steps,
                                "total_steps": schedule.total_steps,
                                "lr": current_lr,
                                "train_masked_mse": vals[4],
                                "train_full_mse": vals[5],
                                "train_expected_count": vals[7],
                                "train_sampled_count_mean": vals[8],
                                "train_sampled_count_min": k_min_v,
                                "train_sampled_count_max": k_max_v,
                                "best_val_mse": None if math.isinf(best_val_mse) else best_val_mse,
                                "samples_per_sec_global": sps_global,
                                "updated_at": utc_now(),
                            },
                        )
                    window_samples = 0
                    window_t0 = time.monotonic()

                accum_stats.zero_()
                step_k_min.fill_(float("inf"))
                step_k_max.fill_(float("-inf"))

                if (
                    args.save_every_steps is not None
                    and completed_steps % args.save_every_steps == 0
                    and (micro_idx + 1) < sampler.micro_batches_per_epoch
                ):
                    save_state(
                        outdir / "last.pt",
                        epoch_val=epoch,
                        next_micro=micro_idx + 1,
                        step_val=completed_steps,
                    )
                    barrier_if_ddp(use_ddp, device)

                if args.max_steps is not None and completed_steps >= args.max_steps:
                    stop_reason = "max_steps_reached"
                    save_state(
                        outdir / "last.pt",
                        epoch_val=(
                            epoch + 1
                            if (micro_idx + 1) >= sampler.micro_batches_per_epoch
                            else epoch
                        ),
                        next_micro=(
                            0
                            if (micro_idx + 1) >= sampler.micro_batches_per_epoch
                            else micro_idx + 1
                        ),
                        step_val=completed_steps,
                    )
                    break

            skip_micro_batches = 0
            if stop_reason == "max_steps_reached":
                if completed_steps == (epoch + 1) * steps_per_epoch:
                    full_epochs_completed = epoch + 1
                break

            full_epochs_completed = epoch + 1
            completed_epoch = epoch + 1

            should_val = (
                completed_epoch % args.val_every_epochs == 0
                or completed_epoch == args.epochs
            )
            if should_val:
                val_metrics = evaluate_validation(
                    raw_model,
                    val_dataset,
                    args,
                    use_ddp=use_ddp,
                    rank=rank,
                    world_size=world_size,
                    device=device,
                    outdir=outdir,
                    epoch=completed_epoch,
                    step=completed_steps,
                )
                improved = val_metrics["selection_mse"] < best_val_mse
                if improved:
                    best_val_mse = val_metrics["selection_mse"]
                    best_epoch = completed_epoch
                    patience_counter = 0
                else:
                    patience_counter += 1

                early_trigger = (
                    args.early_stopping_patience > 0
                    and patience_counter >= args.early_stopping_patience
                )
                val_metrics.update(
                    {
                        "improved": improved,
                        "best_val_mse": best_val_mse,
                        "best_epoch": best_epoch,
                        "patience_counter": patience_counter,
                        "early_stopping_triggered": early_trigger,
                        "learning_rate": schedule.lr_for_step(completed_steps),
                    }
                )
                last_validation = val_metrics

                peak_mib = (
                    torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
                    if device.type == "cuda"
                    else 0.0
                )
                write_event("validation", **val_metrics)
                write_csv_row(
                    {
                        "time": utc_now(),
                        "kind": "val",
                        "step": completed_steps,
                        "epoch": completed_epoch,
                        "lr": val_metrics["learning_rate"],
                        "val_selection_mse": val_metrics["selection_mse"],
                        "val_masked_mse": val_metrics["masked_mse"],
                        "val_full_mse": val_metrics["full_image_mse"],
                        "val_visible_mse": val_metrics["visible_mse"],
                        "val_masked_psnr": val_metrics["masked_psnr"],
                        "val_full_psnr": val_metrics["full_psnr"],
                        "val_expected_count": val_metrics["expected_count_mean"],
                        "val_raw_expected_count": val_metrics["raw_expected_count_mean"],
                        "val_generated_count_mean": val_metrics["generated_count_mean"],
                        "val_generated_count_std": val_metrics["generated_count_std"],
                        "val_generated_count_min": val_metrics["generated_count_min"],
                        "val_generated_count_max": val_metrics["generated_count_max"],
                        "val_camera_energy": val_metrics["camera_output_energy"],
                        "val_focal_mean": val_metrics["focal_mean"],
                        "val_focal_std": val_metrics["focal_std"],
                        "val_tx_mean": val_metrics["tx_mean"],
                        "val_tx_std": val_metrics["tx_std"],
                        "val_ty_mean": val_metrics["ty_mean"],
                        "val_ty_std": val_metrics["ty_std"],
                        "patience_counter": patience_counter,
                        "cuda_peak_allocated_mib": peak_mib,
                    }
                )
                if improved:
                    save_state(
                        outdir / "best.pt",
                        epoch_val=completed_epoch,
                        next_micro=0,
                        step_val=completed_steps,
                    )
                if early_trigger:
                    stopped_early = True
                    stop_reason = f"early_stopping_patience_{args.early_stopping_patience}"

            if (
                completed_epoch % args.save_every_epochs == 0
                or completed_epoch == args.epochs
                or stopped_early
            ):
                save_state(
                    outdir / "last.pt",
                    epoch_val=completed_epoch,
                    next_micro=0,
                    step_val=completed_steps,
                )
            if (
                args.milestone_every_epochs > 0
                and completed_epoch % args.milestone_every_epochs == 0
            ):
                save_state(
                    outdir / "checkpoints" / f"epoch_{completed_epoch:04d}.pt",
                    epoch_val=completed_epoch,
                    next_micro=0,
                    step_val=completed_steps,
                )

            barrier_if_ddp(use_ddp, device)
            if stopped_early:
                break

        if last_validation is None:
            last_validation = evaluate_validation(
                raw_model,
                val_dataset,
                args,
                use_ddp=use_ddp,
                rank=rank,
                world_size=world_size,
                device=device,
                outdir=outdir,
                epoch=full_epochs_completed,
                step=completed_steps,
            )
            if last_validation["selection_mse"] < best_val_mse:
                best_val_mse = last_validation["selection_mse"]
                best_epoch = full_epochs_completed
                save_state(
                    outdir / "best.pt",
                    epoch_val=full_epochs_completed,
                    next_micro=0,
                    step_val=completed_steps,
                )
            save_state(
                outdir / "last.pt",
                epoch_val=full_epochs_completed,
                next_micro=(
                    0
                    if completed_steps == full_epochs_completed * steps_per_epoch
                    else (completed_steps % steps_per_epoch) * args.grad_accum_steps
                ),
                step_val=completed_steps,
            )

        if is_rank0:
            last_ckpt = outdir / "last.pt"
            if not last_ckpt.is_file():
                save_state(
                    last_ckpt,
                    epoch_val=full_epochs_completed,
                    next_micro=0,
                    step_val=completed_steps,
                )
            execution_kind = (
                "bounded_training_probe"
                if (args.max_steps is not None or args.train_limit is not None)
                else "full_imagenet1k_pretraining"
            )
            completion = {
                "status": "completed",
                "execution_kind": execution_kind,
                "variant": args.variant,
                "max_gaussians": args.max_gaussians,
                "count_cost": args.count_cost,
                "world_size": world_size,
                "effective_batch_size": effective_batch_size,
                "loss_target": args.loss_target,
                "scale_factor": args.scale_factor,
                "requested_epochs": args.epochs,
                "full_epochs_completed": full_epochs_completed,
                "step": completed_steps,
                "stopped_early": stopped_early,
                "stop_reason": stop_reason,
                "best_val_mse": best_val_mse,
                "best_epoch": best_epoch,
                "last_validation": last_validation,
                "duration_seconds": time.monotonic() - run_started_mono,
                "finished_at": utc_now(),
                "checkpoint": str(last_ckpt),
                "checkpoint_sha256": sha256_file(last_ckpt),
                "source_sha256": source_hashes,
            }
            atomic_json(outdir / "completion.json", completion)
            atomic_json(
                outdir / "progress.json",
                {
                    "status": "completed",
                    "variant": args.variant,
                    "max_gaussians": args.max_gaussians,
                    "count_cost": args.count_cost,
                    "epoch": full_epochs_completed,
                    "step": completed_steps,
                    "best_val_mse": best_val_mse,
                    "updated_at": utc_now(),
                },
            )
            write_event("completed", **completion)

        barrier_if_ddp(use_ddp, device)
        return 0

    except Exception as exc:
        if is_rank0:
            atomic_json(
                outdir / "failure.json",
                {
                    "status": "failed",
                    "variant": args.variant,
                    "max_gaussians": args.max_gaussians,
                    "count_cost": args.count_cost,
                    "rank": rank,
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                    "failed_at": utc_now(),
                },
            )
        raise
    finally:
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    raise SystemExit(main())
