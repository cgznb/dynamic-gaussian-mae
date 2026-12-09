#!/usr/bin/env python3
"""Multi-node / multi-GPU DDP ImageNet-1K pretraining for Paper-Exact v2 Camera GMAE.

Aligns all 9 audited items to GMAE (arXiv:2501.03229v1) & MAE (He et al., 2022):
- Variants: fixed, camera_head, camera_token (step-0 bit-identical across all 3)
- Input & PatchEmbed: ImageNet mean/std normalized Encoder input + Conv2d PatchEmbed
  (no per-patch LayerNorm); raw [0, 1] RGB unnormalized masked-patch MSE target
- Augmentation: RandomResizedCrop(224, scale=(0.2, 1.0)) + HFlip + RandAug(9, 0.5)
- Positional embeddings: Fixed non-learnable 2D sin-cos (Encoder + Decoder)
- Decoder: Retains projected Encoder CLS token alongside visible patch tokens
- Rendering: Differentiable perspective pinhole (z=5.0, fx=560.0, white bg [1,1,1]),
  quaternion sigmoid activation (Sec 4.1), scale_factor=1.0, K=512
- Init & Norm: MAE xavier_uniform_ on Linear/PatchEmbed, normal_(0.02) on tokens,
  LayerNorm(eps=1e-6)
- Optimization: AdamW(blr=1e-4 -> peak_lr=1.6e-3 @ B=4096 via mae256 linear scaling,
  min_lr=0.0, betas=(0.9, 0.95), wd=0.05), 20-ep linear warmup + 400-ep cosine decay, bf16
"""
from __future__ import annotations

import argparse
import contextlib
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import multiprocessing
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
from torch.utils.data import DataLoader, Subset, Dataset

PKG_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PKG_ROOT.parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.paper_exact_gmae import (
    CAMERA_MODELS,
    CAMERA_VARIANTS,
    LOSS_TARGETS,
    QUAT_ACTIVATIONS,
    build_paper_exact_gmae_model,
)
from src.sigreg import latent_collapse_metrics, sigreg_loss
from training.imagenet_data import (
    CameraLabelCache, CameraSupervisedImageNetDataset, DualCropCameraSupervisedDataset,
    DualCropImageNetDataset, PairedDualCropTransform, TrackedPretrainTransform, TrackedEvalTransform,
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
    "src/paper_exact_gmae.py",
    "src/sigreg.py",
    "src/world_model.py",
    "training/__init__.py",
    "training/imagenet_data.py",
    "training/schedule.py",
    "training/train_cam_symbreak_ddp.py",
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
    "num_gaussians",
    "scale_factor",
    "camera_model",
    "camera_z",
    "focal_length",
    "quat_activation",
    "normalize_encoder_input",
    "randaugment",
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
    "lr_scaling",
    "camera_lr_scale",
    "peak_lr",
    "min_lr",
    "weight_decay",
    "optimizer_betas",
    "steps_per_epoch",
)


# Every new experiment setting is serialized via vars(args) and resume protected.
SYMBREAK_OPTIONS = {
    "camera_shift_mode": (str, "world_xy", ("world_xy", "principal_point")),
    "camera_z_mode": (str, "fixed", ("fixed", "dolly_zoom")),
    "camera_max_log_focal_delta": (float, 0.0, None),
    "camera_max_shift": (float, 0.0, None), "xy_bound": (float, 1.0, None),
    "batched_rasterize": (bool, False, None), "dual_crop": (bool, False, None),
    "dual_crop_sampling": (str, "nested", ("nested", "overlap")),
    "dual_crop_symmetric": (bool, True, None),
    "dual_crop_randaug": (str, "photometric", ("photometric", "photometric_shared", "none")),
    "dual_crop_min_overlap": (float, 0.30, None),
    "xview_loss_weight": (float, 0.5, None), "xview_warmup_epochs": (float, 10.0, None),
    "xview_detach_gaussians": (bool, False, None), "equiv_loss_weight": (float, 0.1, None),
    "equiv_shift_weight": (float, 1.0, None), "cam_anchor_weight": (float, 1e-3, None),
    "cam_sup_cache": (Path, None, None),
    "cam_sup_geom_mode": (str, "ratio_wide_xy", ("ratio_wide_xy", "dolly_zoom")),
    "cam_sup_focal_ref": (float, 0.0, None), "cam_sup_weight": (float, 0.05, None),
    "cam_sup_focal_weight": (float, 1.0, None), "cam_sup_shift_weight": (float, 0.5, None),
    "cam_sup_huber_beta": (float, 0.1, None),
    "cam_sup_randaug": (str, "photometric", ("photometric", "full", "none")),
    "cam_sup_detach_encoder": (bool, False, None), "cam_sup_sparse_scale": (bool, True, None),
    "canonical_mode": (str, "none", ("none", "soft", "hard")),
    "canonical_weight_mode": (str, "opacity", ("opacity", "uniform")),
    "canonical_hard_scale_mode": (str, "independent_s0", ("independent_s0", "coupled_with_rxy")),
    "canonical_r0": (float, 0.70, None), "canonical_s0": (float, 0.08, None),
    "canonical_s_delta_max": (float, 0.8, None),
    "canon_center_weight": (float, 0.05, None), "canon_spread_weight": (float, 0.05, None),
    "canon_scale_weight": (float, 0.05, None), "canon_svar_weight": (float, 0.005, None),
    "canon_warmup_epochs": (float, 0.0, None),
    "cf_eval_samples": (int, 512, None), "cf_eval_every_epochs": (int, 1, None),
    # PE2 LeWorldModel-3D (positions 1/3/4/5). Defaults leave the cam_symbreak recipe untouched.
    "cam_equiv_detach_encoder": (bool, False, None),
    "cam_sigreg_weight": (float, 0.0, None),
    "cam_sigreg_warmup_epochs": (float, 0.0, None),
    "cam_sigreg_focal_std": (float, 0.20, None),
    "cam_sigreg_shift_std": (float, 0.15, None),
    "cam_sigreg_slices": (int, 64, None),
    "wm_feat_mode": (str, "mean_cls", ("cls", "mean", "mean_cls")),
    "wm_dim": (int, 256, None),
    "wm_projector_hidden_dim": (int, 512, None),
    "wm_predictor_depth": (int, 2, None),
    "wm_pred_weight": (float, 0.0, None),
    "wm_sigreg_weight": (float, 0.0, None),
    "wm_warmup_epochs": (float, 10.0, None),
    "wm_sigreg_slices": (int, 256, None),
    "wm_stopgrad_target": (bool, False, None),
    "sigreg_knots": (int, 17, None),
    "sigreg_tmax": (float, 3.0, None),
}
MODEL_SYMBREAK_KEYS = (
    "camera_shift_mode", "camera_z_mode", "camera_max_log_focal_delta", "camera_max_shift",
    "xy_bound", "canonical_mode", "canonical_weight_mode", "canonical_hard_scale_mode",
    "canonical_r0", "canonical_s0", "canonical_s_delta_max", "batched_rasterize",
    "wm_feat_mode", "wm_dim", "wm_projector_hidden_dim", "wm_predictor_depth",
)
TRAIN_EXTRA_KEYS = ("xview_mse", "equiv_loss", "anchor_loss", "cam_sup_loss", "canon_loss",
                    "wm_pred_loss", "wm_sigreg_loss", "cam_sigreg_loss")
VAL_EXTRA_KEYS = (
    "focal_cv", "shift_rms", "cf_pred_cam_mse", "cf_mean_cam_mse", "cf_delta_mse",
    "cf_shuffle_delta_mse", "gauss_centroid_xy_rms", "gauss_centroid_z_abs",
    "gauss_rxy_mean", "gauss_rxy_std", "gauss_gscale_mean", "gauss_gscale_std",
    "dual_xview_mse", "dual_logf_mae", "dual_shift_mae", "dual_focal_corr",
    "cam_sup_logf_mae", "cam_sup_focal_corr", "cam_sup_shift_mae",
    "wm_pred_mse", "wm_null_mse", "wm_action_shuffle_delta",
    "wm_z_std_mean", "wm_z_std_min", "wm_z_eff_rank", "wm_sigreg", "cam_sigreg",
)
RESUME_INVARIANT_KEYS += tuple(SYMBREAK_OPTIONS) + (
    "cam_sup_cache_sha256", "seed", "val_seed", "crop_scale", "randaugment_num_ops",
    "randaugment_magnitude", "randaugment_mstd", "clip_grad_norm", "precision",
    "dropout", "emb_dropout", "camera_dropout", "add_gauss_pos", "wd_exclude_norm_bias",
    "val_samples", "train_limit",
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

    # Paper-Exact v2 architecture & Gaussian / Pinhole configs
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
    parser.add_argument("--num-gaussians", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--emb-dropout", type=float, default=0.0)
    parser.add_argument("--add-gauss-pos", action="store_true", default=False)
    parser.add_argument("--scale-factor", type=float, default=1.0)
    parser.add_argument("--camera-model", choices=CAMERA_MODELS, default="pinhole")
    parser.add_argument("--camera-z", type=float, default=5.0)
    parser.add_argument("--focal-length", type=float, default=560.0)
    parser.add_argument("--quat-activation", choices=QUAT_ACTIVATIONS, default="sigmoid")
    parser.add_argument(
        "--normalize-encoder-input",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--loss-target", choices=LOSS_TARGETS, default="masked")

    # Camera branch architecture
    parser.add_argument("--camera-dim", type=int, default=384)
    parser.add_argument("--camera-heads", type=int, default=6)
    parser.add_argument("--camera-reader-depth", type=int, default=1)
    parser.add_argument("--camera-trunk-depth", type=int, default=4)
    parser.add_argument("--camera-iterations", type=int, default=4)
    parser.add_argument("--camera-mlp-ratio", type=float, default=4.0)
    parser.add_argument("--camera-layer-scale-init", type=float, default=0.01)
    parser.add_argument("--camera-dropout", type=float, default=0.0)

    # Paper Table 5 optimization & schedule (mae256 linear LR scaling + RandAug(9, 0.5))
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--warmup-epochs", type=float, default=20.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=0.0)
    parser.add_argument(
        "--lr-scaling",
        choices=("none", "mae256"),
        default="mae256",
        help="'mae256' (Paper Table 5 / MAE default) scales --lr by eff_batch/256 (1e-4 -> 1.6e-3 @ B=4096).",
    )
    parser.add_argument(
        "--camera-lr-scale",
        type=float,
        default=0.1,
        help="LR multiplier for camera_* modules relative to backbone LR (prevents exp(focal)/tx divergence at high backbone LR without artificial clamping).",
    )
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument(
        "--optimizer-betas", type=float, nargs=2, default=(0.9, 0.95), metavar=("B1", "B2")
    )
    parser.add_argument(
        "--wd-exclude-norm-bias",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--clip-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--randaugment",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--randaugment-num-ops", type=int, default=2)
    parser.add_argument("--randaugment-magnitude", type=float, default=9.0)
    parser.add_argument("--randaugment-mstd", type=float, default=0.5)
    parser.add_argument(
        "--crop-scale", type=float, nargs=2, default=(0.2, 1.0), metavar=("MIN", "MAX")
    )

    # Distributed & batch configuration
    parser.add_argument("--per-gpu-batch-size", type=int, default=128)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--expected-world-size", type=int, default=None)
    parser.add_argument("--expected-effective-batch-size", type=int, default=None)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--backend", choices=("auto", "nccl", "gloo"), default="auto")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--memory-fraction", type=float, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--val-seed", type=int, default=1044)

    # Validation, logging, checkpointing & resume
    parser.add_argument("--val-samples", type=int, default=4096)
    parser.add_argument("--val-batch-size", type=int, default=None)
    parser.add_argument("--val-every-epochs", type=int, default=1)
    parser.add_argument("--vis-samples", type=int, default=8)
    parser.add_argument("--log-every-steps", type=int, default=20)
    parser.add_argument("--save-every-epochs", type=int, default=1)
    parser.add_argument("--milestone-every-epochs", type=int, default=50)
    parser.add_argument("--save-every-steps", type=int, default=None)
    parser.add_argument("--early-stopping-patience", type=int, default=0)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--auto-resume", action="store_true", default=False)
    parser.add_argument("--train-limit", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--check-only", action="store_true", default=False)

    for name, (kind, default, choices) in SYMBREAK_OPTIONS.items():
        kwargs = dict(default=default)
        if kind is bool:
            kwargs["action"] = argparse.BooleanOptionalAction
        else:
            kwargs["type"] = kind
            if choices is not None:
                kwargs["choices"] = choices
        parser.add_argument("--" + name.replace("_", "-"), **kwargs)

    args = parser.parse_args(argv)
    _validate_args(parser, args)
    return args


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    for name in (
        "image_size",
        "patch_size",
        "encoder_dim",
        "encoder_depth",
        "encoder_heads",
        "encoder_dim_head",
        "decoder_dim",
        "decoder_depth",
        "decoder_heads",
        "decoder_dim_head",
        "num_gaussians",
        "camera_dim",
        "camera_heads",
        "camera_reader_depth",
        "camera_trunk_depth",
        "camera_iterations",
        "epochs",
        "per_gpu_batch_size",
        "grad_accum_steps",
        "threads",
        "val_samples",
        "val_every_epochs",
        "vis_samples",
        "log_every_steps",
        "save_every_epochs",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.image_size % args.patch_size != 0:
        parser.error("--image-size must be divisible by --patch-size")
    if not 0.0 < args.masking_ratio < 1.0:
        parser.error("--masking-ratio must be in (0, 1)")
    if args.camera_dim % args.camera_heads != 0:
        parser.error("--camera-dim must be divisible by --camera-heads")
    if args.scale_factor <= 0.0 or args.focal_length <= 0.0:
        parser.error("--scale-factor and --focal-length must be positive")
    if args.camera_z <= 1.0:
        parser.error("--camera-z must be > 1.0")
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    if not 0.0 <= args.warmup_epochs < args.epochs:
        parser.error("--warmup-epochs must be in [0, epochs)")
    if args.lr <= 0.0 or not 0.0 <= args.min_lr <= args.lr:
        parser.error("Require 0 <= --min-lr <= --lr and --lr > 0")
    if args.canonical_mode == "hard" and args.camera_z <= 2.5:
        parser.error("hard canonical mode requires --camera-z > 2.5")
    if args.dual_crop and args.camera_shift_mode != "principal_point":
        parser.error("--dual-crop requires --camera-shift-mode principal_point")
    if args.dual_crop and (args.camera_z_mode == "dolly_zoom" or
                          (args.cam_sup_cache and args.cam_sup_geom_mode == "dolly_zoom")):
        parser.error("dual crops share one optical center; dolly_zoom is incompatible with exact crop equivariance")
    if (args.dual_crop or args.cam_sup_cache) and args.camera_model != "pinhole":
        parser.error("crop geometry and camera supervision require pinhole projection")
    if args.cam_sup_cache:
        if args.cam_sup_shift_weight > 0 and args.camera_shift_mode != "principal_point":
            parser.error("crop principal-point supervision requires principal_point shift mode")
        if args.cam_sup_randaug == "full" and args.cam_sup_shift_weight > 0 and not args.dual_crop:
            parser.error("full RandAug distorts principal-point labels; use photometric or shift weight 0")
        if args.cam_sup_geom_mode == "dolly_zoom":
            args.camera_z_mode = "dolly_zoom"
    for name in ("xy_bound", "canonical_r0", "canonical_s0", "canonical_s_delta_max", "cam_sup_huber_beta", "cf_eval_every_epochs"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    for name in SYMBREAK_OPTIONS:
        if name.endswith(("weight", "warmup_epochs")) or name in ("camera_max_log_focal_delta", "camera_max_shift", "cam_sup_focal_ref", "cf_eval_samples"):
            if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
                parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if not 0 < args.dual_crop_min_overlap <= 1:
        parser.error("--dual-crop-min-overlap must be in (0, 1]")
    # PE2 LeWorldModel-3D: weights/warmups are covered by the nonnegative loop above.
    if args.wm_pred_weight > 0 and not args.dual_crop:
        parser.error("--wm-pred-weight > 0 requires --dual-crop (the predictor needs a crop action A->B)")
    for name in ("wm_dim", "wm_projector_hidden_dim", "wm_predictor_depth", "wm_sigreg_slices",
                 "cam_sigreg_slices", "sigreg_knots", "cam_sigreg_focal_std", "cam_sigreg_shift_std",
                 "sigreg_tmax"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    if args.sigreg_knots < 2:
        parser.error("--sigreg-knots must be >= 2 for the trapezoidal Epps-Pulley quadrature")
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
        num_gaussians=args.num_gaussians,
        add_gauss_pos=args.add_gauss_pos,
        camera_model=args.camera_model,
        camera_z=args.camera_z,
        quat_activation=args.quat_activation,
        normalize_encoder_input=args.normalize_encoder_input,
    )
    model_cfg.update({key: getattr(args, key) for key in MODEL_SYMBREAK_KEYS})
    # wm_* modules exist only when a LeWM loss is active, so default checkpoints keep
    # the exact cam_symbreak state_dict and strict loading works in both directions.
    model_cfg["wm_enabled"] = bool(args.wm_pred_weight > 0 or args.wm_sigreg_weight > 0)
    model_cfg["wm_predictor_enabled"] = bool(args.wm_pred_weight > 0 and args.dual_crop)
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
    cam_lr_scale = float(getattr(args, "camera_lr_scale", 1.0))
    no_decay_names = {
        "cls_token",
        "gaussian_tokens",
        "gaussian_pos_emb",
        "camera_query_token",
    }
    buckets: dict[tuple[bool, bool], list[torch.nn.Parameter]] = {
        (False, False): [],  # backbone, decay
        (False, True): [],   # backbone, no_decay
        (True, False): [],   # camera, decay
        (True, True): [],    # camera, no_decay
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_cam = name.startswith("camera_")
        leaf = name.rsplit(".", 1)[-1]
        is_no_decay = bool(
            args.wd_exclude_norm_bias
            and (
                param.ndim <= 1
                or name in no_decay_names
                or leaf in {"bias", "gamma", "camera_query_token", "empty_camera_tokens"}
            )
        )
        buckets[(is_cam, is_no_decay)].append(param)

    param_groups = []
    for (is_cam, is_no_decay), params in buckets.items():
        if not params:
            continue
        scale = cam_lr_scale if is_cam else 1.0
        wd = 0.0 if (is_no_decay or args.weight_decay == 0.0) else float(args.weight_decay)
        param_groups.append(
            {
                "params": params,
                "weight_decay": wd,
                "lr_scale": scale,
                "lr": peak_lr * scale,
            }
        )
    return torch.optim.AdamW(
        param_groups,
        lr=peak_lr,
        betas=tuple(args.optimizer_betas),
    )


def init_distributed(args: argparse.Namespace):
    env_world = int(os.environ.get("WORLD_SIZE", "1"))
    env_rank = int(os.environ.get("RANK", "0"))
    env_local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_ddp = env_world > 1 or "RANK" in os.environ

    if args.device == "cpu":
        use_cuda = False
    elif args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via --device cuda, but CUDA is unavailable")
        use_cuda = True
    else:
        use_cuda = torch.cuda.is_available()

    if not use_cuda and args.precision != "fp32":
        raise ValueError("CPU execution requires --precision fp32")

    if use_cuda:
        device = torch.device(f"cuda:{env_local_rank}" if use_ddp else "cuda:0")
        torch.cuda.set_device(device)
        if args.memory_fraction is not None:
            torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    else:
        device = torch.device("cpu")

    if use_ddp:
        backend = args.backend
        if backend == "auto":
            backend = "nccl" if use_cuda else "gloo"
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=30))
    return use_ddp, env_rank, env_local_rank, env_world, device


def barrier_if_ddp(use_ddp: bool, device: torch.device) -> None:
    if not use_ddp:
        return
    if device.type == "cuda" and dist.get_backend() == "nccl":
        dist.barrier(device_ids=[device.index])
    else:
        dist.barrier()


def all_reduce_sum(tensor: torch.Tensor, use_ddp: bool) -> torch.Tensor:
    if use_ddp:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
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
    panels = [torch.cat([gt[i], masked_input[i], composite[i], pred[i]], dim=2) for i in range(gt.shape[0])]
    grid = torch.cat(panels, dim=1)
    arr = (grid.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    Image.fromarray(arr).save(path)


class EpochSeededDataset(Dataset):
    """Stateless sample augmentation, independent of worker prefetch and resume skips."""
    def __init__(self, dataset, seed):
        self.dataset, self.seed = dataset, int(seed)
        self.epoch = multiprocessing.Value('q', 0)

    def __len__(self):
        return len(self.dataset)

    def set_epoch(self, epoch):
        self.epoch.value = int(epoch)

    def __getitem__(self, index):
        seed = (self.seed + self.epoch.value * 1000003 + int(index) * 97531) % (2**32)
        py_state, np_state, cpu_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
        try:
            random.seed(seed)
            np.random.seed(seed)
            # Do not seed CUDA from loader workers or disturb the model RNG.
            torch.random.default_generator.manual_seed(seed)
            return self.dataset[index]
        finally:
            random.setstate(py_state)
            np.random.set_state(np_state)
            torch.set_rng_state(cpu_state)


def prepare_camera_cache(args, index_payload):
    args.cam_sup_cache_sha256 = None
    if args.cam_sup_cache is None:
        return None
    cache = CameraLabelCache(args.cam_sup_cache, index_payload, strict=True, image_size=args.image_size)
    args.cam_sup_cache_sha256 = sha256_file(args.cam_sup_cache)
    if args.cam_sup_focal_ref == 0:
        args.cam_sup_focal_ref = float(cache.recommended_focal_ref)
    if args.cam_sup_focal_ref <= 0:
        raise ValueError("Camera cache has no valid training focals; provide --cam-sup-focal-ref > 0")
    if args.cam_sup_geom_mode == "dolly_zoom":
        args.focal_length = args.cam_sup_focal_ref
    return cache


def make_datasets(args, index_payload):
    cache = prepare_camera_cache(args, index_payload)
    train_rows = index_payload["train"][:args.train_limit] if args.train_limit else index_payload["train"]
    val_rows = select_stratified_subset(index_payload["val"], args.val_samples)
    original_val_indices = {row[0]: i for i, row in enumerate(index_payload["val"])}
    val_map = [original_val_indices[row[0]] for row in val_rows]
    augmentation = dict(randaugment_num_ops=args.randaugment_num_ops,
                        randaugment_magnitude=args.randaugment_magnitude,
                        randaugment_mstd=args.randaugment_mstd)
    sup = dict(cache=cache, focal_ref=args.cam_sup_focal_ref,
               max_log_focal_delta=args.camera_max_log_focal_delta,
               supervise_shift=args.cam_sup_shift_weight > 0)
    paired = lambda: PairedDualCropTransform(args.image_size, sampling=args.dual_crop_sampling,
                    min_overlap=args.dual_crop_min_overlap, randaug_mode=args.dual_crop_randaug, **augmentation)
    if args.dual_crop:
        if cache is not None:
            train_dataset = DualCropCameraSupervisedDataset(args.data_root, train_rows, paired(), split="train", **sup)
        else:
            train_dataset = DualCropImageNetDataset(args.data_root, train_rows, paired())
    elif cache is not None:
        train_dataset = CameraSupervisedImageNetDataset(args.data_root, train_rows,
            TrackedPretrainTransform(args.image_size, crop_scale=tuple(args.crop_scale),
                                     randaug_mode=args.cam_sup_randaug, **augmentation), split="train", **sup)
    else:
        train_dataset = ImageNetPretrainDataset(args.data_root, train_rows,
            build_pretrain_transform(args.image_size, crop_scale=tuple(args.crop_scale),
                                     randaugment=args.randaugment, **augmentation))
    if cache is not None:
        # Diagnostics compare with physical teacher labels, including values outside
        # the model's bounded focal range. Only training targets are clipped.
        val_sup = dict(sup, max_log_focal_delta=0.0)
        val_dataset = CameraSupervisedImageNetDataset(args.data_root, val_rows,
            TrackedEvalTransform(args.image_size), split="val", index_map=val_map, **val_sup)
    else:
        val_dataset = ImageNetPretrainDataset(args.data_root, val_rows, build_eval_transform(args.image_size))
    # Main validation is ALWAYS the original single-view CenterCrop protocol.
    if args.dual_crop:
        dual_val = DualCropImageNetDataset(args.data_root, val_rows,
            PairedDualCropTransform(args.image_size, sampling=args.dual_crop_sampling,
                min_overlap=args.dual_crop_min_overlap, randaug_mode="none"))
        val_dataset.dual_dataset = EpochSeededDataset(dual_val, args.val_seed)
    val_dataset.rows_for_diagnostics = val_rows
    return EpochSeededDataset(train_dataset, args.seed), val_dataset


def loss_configs(args, epoch_fraction):
    def ramp(length):
        return min(1.0, max(0.0, epoch_fraction / length)) if length > 0 else 1.0
    dual = {k: getattr(args, k) for k in ("xview_loss_weight", "equiv_loss_weight", "equiv_shift_weight",
                "cam_anchor_weight", "dual_crop_symmetric", "xview_detach_gaussians")}
    dual["xview_loss_weight"] *= ramp(args.xview_warmup_epochs)
    canonical = dict(center_w=args.canon_center_weight, spread_w=args.canon_spread_weight,
                     scale_w=args.canon_scale_weight, svar_w=args.canon_svar_weight,
                     weight=ramp(args.canon_warmup_epochs))
    supervision = dict(weight=args.cam_sup_weight, focal_weight=args.cam_sup_focal_weight,
                       shift_weight=args.cam_sup_shift_weight, huber_beta=args.cam_sup_huber_beta,
                       sparse_scale_by_valid_frac=args.cam_sup_sparse_scale,
                       detach_encoder=args.cam_sup_detach_encoder)
    # LeWM weights are passed unwarmed into the model; the *weight* is ramped here so
    # the model always executes every wm_* term (DDP needs the full graph).
    wm = dict(
        wm_pred_weight=float(args.wm_pred_weight) * ramp(args.wm_warmup_epochs),
        wm_sigreg_weight=float(args.wm_sigreg_weight),
        cam_sigreg_weight=float(args.cam_sigreg_weight) * ramp(args.cam_sigreg_warmup_epochs),
        cam_sigreg_active=bool(float(args.cam_sigreg_weight) > 0.0),
        cam_sigreg_focal_std=float(args.cam_sigreg_focal_std),
        cam_sigreg_shift_std=float(args.cam_sigreg_shift_std),
        cam_sigreg_slices=int(args.cam_sigreg_slices),
        wm_sigreg_slices=int(args.wm_sigreg_slices),
        sigreg_knots=int(args.sigreg_knots),
        sigreg_tmax=float(args.sigreg_tmax),
        wm_stopgrad_target=bool(args.wm_stopgrad_target),
        cam_equiv_detach_encoder=bool(args.cam_equiv_detach_encoder),
        sync_ddp=True,
    )
    return dual, canonical, supervision, wm


def to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {k: to_device(v, device) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(to_device(v, device) for v in value)
    return value


def unpack_batch(batch, args, device, *, dual=False):
    batch = to_device(batch, device)
    kwargs = {}
    if dual:
        images, images_b, meta = batch[:3]
        kwargs.update(img_b=images_b, crop_meta=meta)
        if args.cam_sup_cache is not None:
            kwargs.update(cam_sup_targets=(batch[3], batch[6]),
                          cam_sup_valid=(batch[4], batch[7]), cam_sup_conf=(batch[5], batch[8]))
    else:
        images = batch[0]
        if args.cam_sup_cache is not None:
            kwargs.update(cam_sup_targets=batch[1], cam_sup_valid=batch[2], cam_sup_conf=batch[3])
    return images, kwargs, batch[-1]


def pearson_from_sums(s):
    n, x, y, xx, yy, xy = [float(v) for v in s]
    a, b = n * xx - x * x, n * yy - y * y
    return (n * xy - x * y) / math.sqrt(a * b) if a > 1e-15 and b > 1e-15 else None


def correlation_sums(x, y):
    x, y = x.double().flatten(), y.double().flatten()
    return torch.stack((x.new_tensor(x.numel()), x.sum(), y.sum(), x.square().sum(), y.square().sum(), (x*y).sum()))


@torch.no_grad()
def evaluate_validation(raw_model, val_dataset, args, *, use_ddp, rank, world_size,
                        device, outdir, epoch, step):
    raw_model.eval()
    val_bs = args.val_batch_size or args.per_gpu_batch_size
    loader = DataLoader(Subset(val_dataset, shard_validation_indices(len(val_dataset), world_size, rank)),
                        batch_size=val_bs, shuffle=False, num_workers=min(args.workers, 4),
                        pin_memory=device.type == "cuda")
    # Stratify the counterfactual subset with rotated intra-stratum offsets so
    # 1x8 / 2x8 DDP ranks receive balanced shards while keeping the exact same
    # deterministic subset across any world_size.
    cf_ids: set[int] = set()
    if args.cf_eval_samples:
        total_val = len(val_dataset.rows_for_diagnostics)
        limit = min(int(args.cf_eval_samples), total_val)
        if limit >= total_val:
            cf_ids = set(range(total_val))
        else:
            for k in range(limit):
                base_idx = int(k * total_val // limit)
                next_idx = int((k + 1) * total_val // limit)
                span = max(1, next_idx - base_idx)
                offset = (k + (k // span)) % span
                cf_ids.add(base_idx + offset)
    do_cf = bool(cf_ids) and epoch % args.cf_eval_every_epochs == 0
    stats = torch.zeros(17, device=device, dtype=torch.float64)
    sup_stats = torch.zeros(4, device=device, dtype=torch.float64)
    sup_corr = torch.zeros(6, device=device, dtype=torch.float64)
    stored = []
    cam_sum = torch.zeros(4, device=device, dtype=torch.float64)
    render_keys = ("means", "quats", "scales", "opacities", "colors")
    for batch_idx, batch in enumerate(loader):
        images, sup, sample_indices = unpack_batch(batch, args, device)
        perms = deterministic_patch_perm(args.val_seed, sample_indices.cpu(), raw_model.num_patches).to(device)
        with autocast_context(device, args.precision):
            state = raw_model.predict_view_state(images, focal_length=args.focal_length,
                                                  scale_factor=args.scale_factor, rand_perm=perms)
            pred = raw_model.render_view_batch(*(state[k] for k in render_keys),
                                               focal_length=args.focal_length, cameras=state["cameras"])
            metrics = raw_model.compute_patch_mse_metrics(pred, state["gt_patches"].float(),
                            state["masked_indices"], state["unmasked_indices"], args.loss_target, "mean")
        if not torch.isfinite(metrics["loss"]):
            raise FloatingPointError(f"Non-finite validation loss on rank {rank}")
        if rank == 0 and batch_idx == 0 and args.vis_samples:
            mask = torch.zeros(images.shape[0], raw_model.num_patches, device=device)
            mask.scatter_(1, state["masked_indices"], 1)
            side = args.image_size // args.patch_size
            mask = mask.reshape(-1, 1, side, side).repeat_interleave(args.patch_size, -2).repeat_interleave(args.patch_size, -1)
            n = min(args.vis_samples, images.shape[0])
            save_visualization_grid(outdir / "visualizations" / f"epoch_{epoch:04d}_step_{step:08d}.png",
                                    images[:n], mask[:n], pred[:n])
        cam = state["cameras"].double()
        stats[0] += len(images)
        for j, key in enumerate(("masked_mse_per_img", "full_mse_per_img", "visible_mse_per_img"), 1):
            stats[j] += metrics[key].double().sum()
        stats[4] += state["camera_parameters"].float().square().mean(-1).double().sum()
        for j in range(3):
            stats[5+2*j] += cam[:,j].sum()
            stats[6+2*j] += cam[:,j].square().sum()
        gs = state["gaussian_stats"]
        stats[11] += gs["centroid_xy_norm"].double().sum()
        stats[12] += gs["centroid_z_abs"].double().sum()
        stats[13] += gs["r_xy"].double().sum()
        stats[14] += gs["r_xy"].double().square().sum()
        stats[15] += gs["gscale"].double().sum()
        stats[16] += gs["gscale"].double().square().sum()
        if sup:
            eff = state["effective_camera_parameters"].float()
            targets, valid = sup["cam_sup_targets"], sup["cam_sup_valid"]
            valid = valid.bool()
            delta = (eff-targets).abs()
            sup_stats[0] += delta[:,0][valid[:,0]].double().sum()
            sup_stats[1] += valid[:,0].sum()
            sup_stats[2] += delta[:,1:][valid[:,1:]].double().sum()
            sup_stats[3] += valid[:,1:].sum()
            # Physical focal correlation, with the same fixed f_ref for prediction and labels.
            sup_corr += correlation_sums(eff[:,0][valid[:,0]].exp(), targets[:,0][valid[:,0]].exp())
        selected = [i for i, idx in enumerate(sample_indices.tolist()) if idx in cf_ids] if do_cf else []
        if selected:
            saved = {k: state[k][selected].detach().float().cpu() for k in render_keys}
            saved.update(camera=cam[selected].float().cpu(), images=images[selected].float().cpu(),
                         ids=sample_indices[selected].cpu(),
                         pred_mse=(pred[selected].float()-images[selected].float()).square().mean((1,2,3)).double().cpu())
            stored.append(saved)
            cam_sum[0] += len(selected)
            cam_sum[1:] += cam[selected].sum(0)
    all_reduce_sum(stats, use_ddp)
    all_reduce_sum(sup_stats, use_ddp)
    all_reduce_sum(sup_corr, use_ddp)
    n = max(1., float(stats[0]))
    result = {k: None for k in VAL_EXTRA_KEYS}
    masked, full, visible = (float(stats[j]/n) for j in (1,2,3))
    result.update(epoch=int(epoch), step=int(step), samples=int(n), selection_metric="masked_mse",
                  selection_mse=masked, masked_mse=masked, full_image_mse=full,
                  visible_mse=visible, masked_psnr=psnr_from_mse(masked), full_psnr=psnr_from_mse(full),
                  camera_output_energy=float(stats[4]/n))
    for j, key in enumerate(("focal", "tx", "ty")):
        mean = float(stats[5+2*j]/n)
        result[key+"_mean"] = mean
        result[key+"_std"] = math.sqrt(max(0., float(stats[6+2*j]/n)-mean*mean))
    result.update(focal_cv=result["focal_std"]/max(result["focal_mean"],1e-6),
                  shift_rms=math.hypot(result["tx_std"], result["ty_std"]),
                  gauss_centroid_xy_rms=float(stats[11]/n), gauss_centroid_z_abs=float(stats[12]/n),
                  gauss_rxy_mean=float(stats[13]/n), gauss_gscale_mean=float(stats[15]/n))
    result["gauss_rxy_std"] = math.sqrt(max(0., float(stats[14]/n)-result["gauss_rxy_mean"]**2))
    result["gauss_gscale_std"] = math.sqrt(max(0., float(stats[16]/n)-result["gauss_gscale_mean"]**2))
    if sup_stats[1] > 0:
        result["cam_sup_logf_mae"] = float(sup_stats[0]/sup_stats[1])
        result["cam_sup_focal_corr"] = pearson_from_sums(sup_corr)
    if sup_stats[3] > 0:
        result["cam_sup_shift_mae"] = float(sup_stats[2]/sup_stats[3])
    if do_cf:
        all_reduce_sum(cam_sum, use_ddp)
        mean_cam = (cam_sum[1:]/cam_sum[0].clamp_min(1)).float()
        cf = torch.zeros(4, device=device, dtype=torch.float64)
        # Use a deterministic cycle across the whole subset, including rank/batch boundaries.
        local_cams = [(int(idx), camera.tolist()) for saved in stored for idx, camera in zip(saved["ids"], saved["camera"])]
        gathered = [None] * world_size if use_ddp else [local_cams]
        if use_ddp:
            dist.all_gather_object(gathered, local_cams)
        ordered = sorted(row for rows in gathered for row in rows)
        shuffled = {ordered[i][0]: ordered[(i+1)%len(ordered)][1] for i in range(len(ordered))}
        for saved in stored:
            gaussians = [saved[k].to(device) for k in render_keys]
            cams = torch.tensor([shuffled[int(idx)] for idx in saved["ids"]], device=device)
            gt = saved["images"].to(device)
            cf[0] += len(gt)
            cf[1] += saved["pred_mse"].sum().to(device)
            for j, cameras in ((2, mean_cam.expand(len(gt),-1)), (3, cams)):
                pred = raw_model.render_view_batch(*gaussians, focal_length=args.focal_length, cameras=cameras)
                cf[j] += (pred-gt).float().square().mean((1,2,3)).double().sum()
        all_reduce_sum(cf, use_ddp)
        result.update(cf_samples=int(cf[0]), cf_pred_cam_mse=float(cf[1]/cf[0]),
                      cf_mean_cam_mse=float(cf[2]/cf[0]), cf_delta_mse=float((cf[2]-cf[1])/cf[0]),
                      cf_shuffle_delta_mse=float((cf[3]-cf[1])/cf[0]))
    if do_cf and args.dual_crop:
        dloader = DataLoader(Subset(val_dataset.dual_dataset, [i for pos, i in enumerate(sorted(cf_ids)) if pos % world_size == rank]),
                             batch_size=val_bs, num_workers=min(args.workers,4), shuffle=False)
        ds = torch.zeros(4, device=device, dtype=torch.float64)
        dcorr = torch.zeros(6, device=device, dtype=torch.float64)
        wm_rows = []  # (val id, z_A, z_B, action A->B, e_A, e_B) on CPU for an ordered all-gather
        for ia, ib, meta, _, indices in dloader:
            ia, ib, meta = to_device((ia,ib,meta), device)
            pa = deterministic_patch_perm(args.val_seed, indices, raw_model.num_patches).to(device)
            pb = deterministic_patch_perm(args.val_seed+1, indices, raw_model.num_patches).to(device)
            with autocast_context(device, args.precision):
                a = raw_model.predict_view_state(ia, focal_length=args.focal_length, scale_factor=args.scale_factor, rand_perm=pa)
                b = raw_model.predict_view_state(ib, focal_length=args.focal_length, scale_factor=args.scale_factor, rand_perm=pb)
                xloss = 0.
                directions = ((a,b,ib,"a2b","box_in_b"),(b,a,ia,"b2a","box_in_a")) if args.dual_crop_symmetric else ((a,b,ib,"a2b","box_in_b"),)
                for source, target, gt, direction, box_key in directions:
                    cameras = target["cameras"]
                    if args.variant == "fixed":
                        cameras = torch.stack((meta["alpha_"+direction]*args.focal_length,
                                               meta["beta_x_"+direction], meta["beta_y_"+direction]),-1)
                    pred = raw_model.render_view_batch(*(source[k] for k in render_keys), focal_length=args.focal_length, cameras=cameras)
                    yy, xx = torch.meshgrid(torch.arange(args.image_size,device=device),torch.arange(args.image_size,device=device),indexing="ij")
                    box = meta[box_key]
                    mask = (yy>=box[:,0,None,None]) & (yy<box[:,2,None,None]) & (xx>=box[:,1,None,None]) & (xx<box[:,3,None,None])
                    xloss = xloss + ((pred-gt).float().square()*mask[:,None]).sum((1,2,3))/(3*mask.sum((1,2)).clamp_min(1))
            ca, cb = a["effective_camera_parameters"].float(), b["effective_camera_parameters"].float()
            alpha = meta["alpha_a2b"].float()
            beta = torch.stack((meta["beta_x_a2b"],meta["beta_y_a2b"]),-1)
            delta = cb[:,0]-ca[:,0]
            ds[0] += len(ia)
            ds[1] += xloss.double().sum()/len(directions)
            ds[2] += (delta-alpha.log()).abs().double().sum()
            ds[3] += (cb[:,1:]-alpha[:,None]*ca[:,1:]-beta).abs().mean(-1).double().sum()
            dcorr += correlation_sums(delta,alpha.log())
            act = torch.stack((alpha.log(), meta["beta_x_a2b"].float(), meta["beta_y_a2b"].float()), -1)
            za = a["wm_latent"].float() if a.get("wm_latent") is not None else None
            zb = b["wm_latent"].float() if b.get("wm_latent") is not None else None
            for i, idx in enumerate(indices.tolist()):
                wm_rows.append((int(idx),
                                None if za is None else za[i].cpu(), None if zb is None else zb[i].cpu(),
                                act[i].cpu(), ca[i].cpu(), cb[i].cpu()))
        all_reduce_sum(ds,use_ddp)
        all_reduce_sum(dcorr,use_ddp)
        result.update(dual_xview_mse=float(ds[1]/ds[0]), dual_logf_mae=float(ds[2]/ds[0]),
                      dual_shift_mae=float(ds[3]/ds[0]), dual_focal_corr=pearson_from_sums(dcorr))
        result.update(lewm_3d_validation_diagnostics(raw_model, wm_rows, args, use_ddp=use_ddp,
                                                     world_size=world_size, device=device))
    return result


@torch.no_grad()
def lewm_3d_validation_diagnostics(raw_model, local_rows, args, *, use_ddp, world_size, device):
    """World-model and camera-SIGReg diagnostics on the fixed dual-crop CF subset.

    Every rank gathers the same id-ordered rows (512 pairs by default), so the
    values are independent of world_size and of the DDP shard layout.
    """
    out = {}
    gathered = [None] * world_size if use_ddp else [local_rows]
    if use_ddp:
        dist.all_gather_object(gathered, local_rows)
    rows = sorted((row for part in gathered for row in part), key=lambda r: r[0])
    if len(rows) < 2:
        return out
    act = torch.stack([r[3] for r in rows]).to(device).float()
    sigreg_kw = dict(num_knots=int(args.sigreg_knots), t_max=float(args.sigreg_tmax), sync_ddp=False)
    if getattr(raw_model, "wm_projector", None) is not None and rows[0][1] is not None:
        za = torch.stack([r[1] for r in rows]).to(device).float()
        zb = torch.stack([r[2] for r in rows]).to(device).float()
        # Null model: "nothing changes between crops", i.e. P(z, a) = z.
        out["wm_null_mse"] = float((za - zb).square().mean(-1).mean())
        predictor = getattr(raw_model, "wm_predictor", None)
        if predictor is not None:
            pred_mse = float((predictor(za, act) - zb).square().mean(-1).mean())
            shuffled = float((predictor(za, torch.roll(act, 1, dims=0)) - zb).square().mean(-1).mean())
            out["wm_pred_mse"] = pred_mse
            out["wm_action_shuffle_delta"] = shuffled - pred_mse
        z_all = torch.cat((za, zb), 0)
        collapse = latent_collapse_metrics(z_all)
        out.update(wm_z_std_mean=collapse["z_std_mean"], wm_z_std_min=collapse["z_std_min"],
                   wm_z_eff_rank=collapse["z_eff_rank"])
        gen = torch.Generator(device=z_all.device).manual_seed(int(args.val_seed))
        out["wm_sigreg"] = float(sigreg_loss(z_all, num_slices=int(args.wm_sigreg_slices),
                                             generator=gen, **sigreg_kw))
    if args.variant != "fixed" and float(args.cam_sigreg_weight) > 0:
        cams = torch.cat((torch.stack([r[4] for r in rows]), torch.stack([r[5] for r in rows])), 0)
        cams = cams.to(device).float()
        sigma = cams.new_tensor([args.cam_sigreg_focal_std, args.cam_sigreg_shift_std, args.cam_sigreg_shift_std])
        gen = torch.Generator(device=cams.device).manual_seed(int(args.val_seed) + 1)
        out["cam_sigreg"] = float(sigreg_loss(cams / sigma, num_slices=int(args.cam_sigreg_slices),
                                              generator=gen, **sigreg_kw))
    return out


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
    prepare_camera_cache(args, index_payload)
    train_count = (
        min(args.train_limit, len(index_payload["train"]))
        if args.train_limit
        else len(index_payload["train"])
    )
    steps_per_epoch = train_count // effective_batch
    schedule = WarmupCosineSchedule(
        peak_lr=peak_lr,
        min_lr=args.min_lr,
        warmup_epochs=args.warmup_epochs,
        total_epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
    )
    model_cfg, camera_cfg = model_and_camera_configs(args)
    model = build_paper_exact_gmae_model(
        args.variant, model_cfg, camera_cfg, init_seed=args.seed
    )
    param_count = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    report = {
        "status": "preflight_ok",
        "recipe": "paper_exact_v2_lewm_3d",
        "symbreak_config": {k: str(getattr(args,k)) if isinstance(getattr(args,k), Path) else getattr(args,k) for k in SYMBREAK_OPTIONS},
        "batched_rasterize": bool(args.batched_rasterize),
        "dual_crop": bool(args.dual_crop),
        "dual_crop_randaug": args.dual_crop_randaug,
        "wm_enabled": bool(model_cfg["wm_enabled"]),
        "wm_predictor_enabled": bool(model_cfg["wm_predictor_enabled"]),
        "wm_parameters": sum(p.numel() for n, p in model.named_parameters() if n.startswith("wm_")),
        "max_steps": args.max_steps,
        "cam_sup_cache_sha256": args.cam_sup_cache_sha256,
        "checked_at": utc_now(),
        "variant": args.variant,
        "parameters": param_count,
        "trainable_parameters": trainable_params,
        "world_size_assumed": world_size,
        "per_gpu_batch_size": args.per_gpu_batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "effective_batch_size": effective_batch,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": schedule.total_steps,
        "warmup_steps": schedule.warmup_steps,
        "lr_scaling": args.lr_scaling,
        "peak_lr": peak_lr,
        "camera_model": args.camera_model,
        "camera_z": args.camera_z,
        "focal_length": args.focal_length,
        "quat_activation": args.quat_activation,
        "normalize_encoder_input": args.normalize_encoder_input,
        "randaugment": args.randaugment,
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
                f"got {effective_batch_size}"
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

        train_dataset, val_dataset = make_datasets(args, index_payload)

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
        raw_model = build_paper_exact_gmae_model(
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
        }
        run_config = {
            k: (str(v) if isinstance(v, Path) else list(v) if isinstance(v, tuple) else v)
            for k, v in vars(args).items()
        }
        run_config.update(
            {
                "recipe": "paper_exact_v2_lewm_3d",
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
        last_validation = None

        if resume_path is not None:
            ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
            if ckpt["manifest"]["dataset_summary"] != manifest["dataset_summary"]:
                raise ValueError("Resume dataset manifest mismatch")
            for key in RESUME_INVARIANT_KEYS:
                if ckpt["config"].get(key) != run_config.get(key):
                    raise ValueError(
                        f"Resume config mismatch on '{key}': "
                        f"{ckpt['config'].get(key)!r} != {run_config.get(key)!r}"
                    )
            raw_model.load_state_dict(ckpt["model"], strict=True)
            optimizer.load_state_dict(ckpt["optimizer"])
            scaler.load_state_dict(ckpt["scaler"])
            start_epoch = int(ckpt["epoch"])
            skip_micro_batches = int(ckpt.get("next_micro_batch", 0))
            if skip_micro_batches > 0:
                if (
                    ckpt["config"].get("world_size") != world_size
                    or ckpt["config"].get("per_gpu_batch_size") != args.per_gpu_batch_size
                    or ckpt["config"].get("grad_accum_steps") != args.grad_accum_steps
                ):
                    raise ValueError(
                        "Mid-epoch resume requires identical world_size, per_gpu_batch_size, and grad_accum_steps"
                    )
            completed_steps = int(ckpt["step"])
            best_val_mse = float(ckpt["best_val_mse"])
            best_epoch = int(ckpt.get("best_epoch", 0))
            patience_counter = int(ckpt.get("patience_counter", 0))
            last_validation = ckpt.get("last_validation")
            schedule.validate_state(ckpt["lr_schedule"], completed_steps)
            schedule.apply(optimizer, completed_steps)

        ddp_model = (
            DDP(
                raw_model,
                device_ids=[device.index] if device.type == "cuda" else None,
                broadcast_buffers=False,
                find_unused_parameters=False,
            )
            if use_ddp
            else raw_model
        )

        events_path = outdir / "events.jsonl"
        metrics_path = outdir / "metrics.csv"
        csv_fields = ["train_" + k for k in TRAIN_EXTRA_KEYS] + ["val_" + k for k in VAL_EXTRA_KEYS] + [
            "time",
            "kind",
            "step",
            "epoch",
            "lr",
            "train_loss",
            "train_masked_mse",
            "train_full_mse",
            "train_visible_mse",
            "train_camera_energy",
            "val_selection_mse",
            "val_masked_mse",
            "val_full_mse",
            "val_visible_mse",
            "val_masked_psnr",
            "val_full_psnr",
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

        def write_event(kind: str, **payload) -> None:
            if not is_rank0:
                return
            record = {"event": kind, "time": utc_now(), **payload}
            with events_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")

        def write_csv_row(row: dict) -> None:
            if not is_rank0:
                return
            exists = metrics_path.is_file() and metrics_path.stat().st_size > 0
            with metrics_path.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=csv_fields)
                if not exists:
                    writer.writeheader()
                writer.writerow({k: row.get(k, "") for k in csv_fields})

        def save_state(target: Path, *, epoch_val: int, next_micro: int, step_val: int) -> None:
            if not is_rank0:
                return
            payload = {
                "format_version": 2,
                "saved_at": utc_now(),
                "variant": args.variant,
                "model": raw_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "lr_schedule": schedule.state_dict(step_val),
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
                    world_size=world_size,
                    effective_batch_size=effective_batch_size,
                    peak_lr=peak_lr,
                    camera_model=args.camera_model,
                    focal_length=args.focal_length,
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
            train_dataset.set_epoch(epoch)
            set_deterministic_stream_seed(args.seed, rank, epoch, initial_skip)

            optimizer.zero_grad(set_to_none=True)
            accum_stats = torch.zeros(5 + len(TRAIN_EXTRA_KEYS), device=device, dtype=torch.float64)
            window_samples = 0
            window_t0 = time.monotonic()

            for local_idx, batch in enumerate(train_loader):
                micro_idx = initial_skip + local_idx
                in_step_offset = micro_idx % args.grad_accum_steps
                is_sync_step = (in_step_offset == args.grad_accum_steps - 1)

                if in_step_offset == 0:
                    current_lr = schedule.apply(optimizer, completed_steps)
                else:
                    current_lr = optimizer.param_groups[0]["lr"]

                images, extra_kwargs, _indices = unpack_batch(batch, args, device, dual=args.dual_crop)
                set_deterministic_stream_seed(args.seed, rank, epoch, micro_idx)
                dual_cfg, canon_cfg, sup_cfg, wm_cfg = loss_configs(args, epoch + micro_idx / sampler.micro_batches_per_epoch)
                sync_ctx = (
                    contextlib.nullcontext()
                    if (not use_ddp or is_sync_step)
                    else ddp_model.no_sync()
                )

                with sync_ctx:
                    with autocast_context(device, args.precision):
                        loss, aux = ddp_model(
                            images,
                            focal_length=args.focal_length,
                            scale_factor=args.scale_factor,
                            loss_target=args.loss_target,
                            loss_reduction="mean",
                            return_aux=True,
                            dual_cfg=dual_cfg, canonical_loss_cfg=canon_cfg, cam_sup_cfg=sup_cfg,
                            wm_cfg=wm_cfg,
                            **extra_kwargs,
                        )
                        scaled_loss = loss / float(args.grad_accum_steps)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(
                            f"Non-finite training loss on rank {rank} at epoch {epoch + 1}, step {completed_steps + 1}"
                        )
                    if scaler.is_enabled():
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                accum_stats[0] += float(loss.detach().item())
                accum_stats[1] += float(aux["masked_mse"].item())
                accum_stats[2] += float(aux["full_image_mse"].item())
                accum_stats[3] += float(aux["visible_mse"].item())
                accum_stats[4] += float(aux["camera_output_energy"].item())

                # TRAIN_EXTRA_KEYS names are CSV/log columns; canon_loss is aux['canonical_loss'].
                for j, key in enumerate(TRAIN_EXTRA_KEYS, 5):
                    accum_stats[j] += float(aux.get("canonical_loss" if key == "canon_loss" else key, 0.0))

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
                    all_reduce_sum(step_means, use_ddp)
                    step_means /= float(world_size)
                    elapsed_w = max(1e-6, time.monotonic() - window_t0)
                    sps_global = window_samples / elapsed_w
                    peak_mib = (
                        torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
                        if device.type == "cuda"
                        else 0.0
                    )
                    train_extra = {"train_" + k: float(step_means[j]) for j, k in enumerate(TRAIN_EXTRA_KEYS, 5)}
                    train_loss_v = float(step_means[0].item())
                    train_masked_v = float(step_means[1].item())
                    train_full_v = float(step_means[2].item())
                    train_vis_v = float(step_means[3].item())
                    train_cam_v = float(step_means[4].item())

                    write_event(
                        "train",
                        epoch=epoch + 1,
                        step=completed_steps,
                        lr=current_lr,
                        train_loss=train_loss_v,
                        **train_extra,
                        train_masked_mse=train_masked_v,
                        train_full_mse=train_full_v,
                        train_visible_mse=train_vis_v,
                        train_camera_energy=train_cam_v,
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
                            "train_loss": train_loss_v,
                            **train_extra,
                            "train_masked_mse": train_masked_v,
                            "train_full_mse": train_full_v,
                            "train_visible_mse": train_vis_v,
                            "train_camera_energy": train_cam_v,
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
                                "epoch": epoch + 1,
                                "requested_epochs": args.epochs,
                                "step": completed_steps,
                                "total_steps": schedule.total_steps,
                                "lr": current_lr,
                                **train_extra,
                                "train_masked_mse": train_masked_v,
                                "train_full_mse": train_full_v,
                                "best_val_mse": (None if not math.isfinite(best_val_mse) else best_val_mse),
                                "samples_per_sec_global": sps_global,
                                "updated_at": utc_now(),
                            },
                        )
                    window_samples = 0
                    window_t0 = time.monotonic()

                accum_stats.zero_()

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
                write_event("validation", **val_metrics, **{"val_" + k: val_metrics.get(k) for k in VAL_EXTRA_KEYS})
                write_csv_row(
                    {
                        "time": utc_now(),
                        "kind": "val",
                        "step": completed_steps,
                        "epoch": completed_epoch,
                        "lr": val_metrics["learning_rate"],
                        **{"val_" + k: val_metrics.get(k) for k in VAL_EXTRA_KEYS},
                        "val_selection_mse": val_metrics["selection_mse"],
                        "val_masked_mse": val_metrics["masked_mse"],
                        "val_full_mse": val_metrics["full_image_mse"],
                        "val_visible_mse": val_metrics["visible_mse"],
                        "val_masked_psnr": val_metrics["masked_psnr"],
                        "val_full_psnr": val_metrics["full_psnr"],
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

        if last_validation is None or last_validation.get("step") != completed_steps:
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
            last_validation["learning_rate"] = schedule.lr_for_step(completed_steps)
            peak_mib = (
                torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
                if device.type == "cuda"
                else 0.0
            )
            write_event("validation", **last_validation, **{"val_" + k: last_validation.get(k) for k in VAL_EXTRA_KEYS})
            write_csv_row(
                {
                    "time": utc_now(),
                    "kind": "val",
                    "step": completed_steps,
                    "epoch": full_epochs_completed,
                    "lr": last_validation["learning_rate"],
                    **{"val_" + k: last_validation.get(k) for k in VAL_EXTRA_KEYS},
                    "val_selection_mse": last_validation["selection_mse"],
                    "val_masked_mse": last_validation["masked_mse"],
                    "val_full_mse": last_validation["full_image_mse"],
                    "val_visible_mse": last_validation["visible_mse"],
                    "val_masked_psnr": last_validation["masked_psnr"],
                    "val_full_psnr": last_validation["full_psnr"],
                    "val_camera_energy": last_validation["camera_output_energy"],
                    "val_focal_mean": last_validation["focal_mean"],
                    "val_focal_std": last_validation["focal_std"],
                    "val_tx_mean": last_validation["tx_mean"],
                    "val_tx_std": last_validation["tx_std"],
                    "val_ty_mean": last_validation["ty_mean"],
                    "val_ty_std": last_validation["ty_std"],
                    "patience_counter": patience_counter,
                    "cuda_peak_allocated_mib": peak_mib,
                }
            )
            if last_validation["selection_mse"] < best_val_mse:
                best_val_mse = last_validation["selection_mse"]
                best_epoch = full_epochs_completed
                save_state(
                    outdir / "best.pt",
                    epoch_val=full_epochs_completed,
                    next_micro=(completed_steps % steps_per_epoch) * args.grad_accum_steps,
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
                if (args.max_steps is not None or args.train_limit is not None or not args.strict_imagenet1k)
                else "full_imagenet1k_pretraining"
            )
            completion = {
                "status": "completed",
                "recipe": "paper_exact_v2_lewm_3d",
                "execution_kind": execution_kind,
                "variant": args.variant,
                "world_size": world_size,
                "effective_batch_size": effective_batch_size,
                "peak_lr": peak_lr,
                "camera_model": args.camera_model,
                "focal_length": args.focal_length,
                "quat_activation": args.quat_activation,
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
                    "epoch": full_epochs_completed,
                    "step": completed_steps,
                    "best_val_mse": best_val_mse,
                    **{"val_" + k: last_validation.get(k) for k in VAL_EXTRA_KEYS},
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
