#!/usr/bin/env python3
"""Matched CelebA training for Count-only dynamic Gaussians + Camera variants.

Combines S1 bounded-Poisson total-count prefix selection with Fixed Camera,
Camera Head, and Camera Token under a unified training contract:
- Optimizer: AdamW(lr=1e-4, betas=(0.9, 0.999), weight_decay=0.01)
- LR schedule: MultiStepLR(milestones=[100, 200], gamma=0.5) -> 1e-4 / 5e-5 / 2.5e-5
- Budget: 300 epochs with true epoch-end early stopping (patience=25)
- Count estimator: REINFORCE with in-batch leave-one-out baseline (EMA fallback for B=1)
- Validation: strictly epoch-end-only, deterministic K=round(E[K]), full-image RGB MSE
"""
from __future__ import annotations

import argparse
import contextlib
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.count_only_camera_gmae import CAMERA_VARIANTS, build_count_only_camera_model
from training.early_stopping import EpochEarlyStopping

MODEL_FORMAT_VERSION = 1
CAMERA_REFERENCE_FOCAL = 150.0
SCALE_FACTOR = 0.15

MODEL_CONFIG = dict(
    image_size=(208, 176),
    patch_size=8,
    encoder_dim=384,
    encoder_depth=6,
    encoder_heads=8,
    encoder_dim_head=64,
    dropout=0.1,
    emb_dropout=0.0,
    decoder_dim=384,
    masking_ratio=0.75,
    decoder_depth=6,
    decoder_heads=8,
    decoder_dim_head=64,
    channels=3,
    num_gaussians=512,
    add_gauss_pos=False,
)

SOURCE_FILES = (
    "src/gmae.py",
    "src/gmae_camera.py",
    "src/intensity_gmae.py",
    "src/spatial_reader.py",
    "src/spatial_gmae.py",
    "src/count_only_gmae.py",
    "src/count_only_camera_gmae.py",
    "training/early_stopping.py",
    "training/train_count_only_camera.py",
)

RESUME_KEYS = (
    "variant",
    "batch_size",
    "gradient_accumulation",
    "seed",
    "val_seed",
    "val_samples",
    "precision",
    "epochs",
    "lr",
    "lr_milestones",
    "lr_gamma",
    "weight_decay",
    "optimizer_betas",
    "early_stop_patience",
    "early_stop_min_delta",
    "intensity_grid",
    "initial_expected_count",
    "max_gaussians",
    "fourier_bands",
    "count_cost",
    "reference_budget",
    "baseline_decay",
    "reader_heads",
    "reader_depth",
    "reader_chunk_size",
    "reader_dropout",
    "reader_ffn_ratio",
    "camera",
    "model",
    "model_format_version",
    "validation_policy",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path | str, value) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def names_hash(names: list[str]) -> str:
    return hashlib.sha256(("\n".join(names) + "\n").encode()).hexdigest()


def parse_partitions(path: Path | str) -> dict[int, list[str]]:
    partitions: dict[int, list[str]] = {0: [], 1: [], 2: []}
    seen = set()
    for line_number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 2 or fields[1] not in {"0", "1", "2"}:
            raise ValueError(f"Invalid CelebA partition at line {line_number}: {line!r}")
        name, split = fields
        if name in seen or Path(name).name != name:
            raise ValueError(f"Duplicate or invalid image name at line {line_number}: {name}")
        seen.add(name)
        partitions[int(split)].append(name)
    for names in partitions.values():
        names.sort()
    counts = {str(k): len(v) for k, v in partitions.items()}
    if counts != {"0": 162770, "1": 19867, "2": 19962}:
        raise ValueError(
            f"Expected official CelebA 162770/19867/19962 partition; found {counts}"
        )
    return partitions


class CelebA(Dataset):
    def __init__(self, image_dir: Path | str, names: list[str]):
        self.image_dir = Path(image_dir)
        self.names = names

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, index: int) -> torch.Tensor:
        path = self.image_dir / self.names[index]
        with Image.open(path) as source:
            image = source.convert("RGB")
            width, height = image.size
            left = int(round((width - 176) / 2.0))
            top = int(round((height - 208) / 2.0))
            image = image.crop((left, top, left + 176, top + 208))
            array = np.array(image, dtype=np.uint8, copy=True)
        return torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)


def seed_worker(_worker_id: int) -> None:
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def make_loader(dataset: Dataset, args, epoch: int = 0, next_batch: int = 0, training: bool = False):
    generator = torch.Generator().manual_seed(args.seed + epoch * 100003 + (0 if training else 17))
    if training:
        indices = torch.randperm(len(dataset), generator=generator).tolist()
        indices = indices[next_batch * args.batch_size :]
    else:
        indices = list(range(len(dataset)))
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=indices,
        num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"),
        persistent_workers=args.workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=False,
    )


def rng_state() -> dict:
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path: Path | str, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def autocast(args):
    if args.precision == "fp32":
        return contextlib.nullcontext()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.precision]
    return torch.autocast(
        device_type=torch.device(args.device).type,
        dtype=dtype,
        enabled=True,
    )


def parameter_gradient_norm(model: torch.nn.Module, prefix: str) -> float:
    values = [
        p.grad.detach().float().norm()
        for name, p in model.named_parameters()
        if name.startswith(prefix) and p.grad is not None
    ]
    return float(torch.stack(values).norm()) if values else 0.0


def count_objective(aux: dict, args, baseline_state: dict):
    """Return total objective and diagnostics without mutating baseline_state.

    Uses in-batch leave-one-out baseline for batch > 1 and previous EMA for
    batch == 1. Per-image MSE is detached inside REINFORCE so the camera branch
    receives only smooth deterministic reconstruction gradients.
    """
    reconstruction = aux["reconstruction_loss_per_image"].float()
    log_probability = aux["count_log_prob"].float()
    expected_count = aux["expected_count"].float()
    for name, tensor in (
        ("reconstruction", reconstruction),
        ("count log probability", log_probability),
        ("expected count", expected_count),
    ):
        if tensor.ndim != 1 or not torch.isfinite(tensor).all():
            raise FloatingPointError(f"Invalid per-image {name}")
    if (
        reconstruction.shape != log_probability.shape
        or reconstruction.shape != expected_count.shape
    ):
        raise ValueError(
            "Reconstruction, count log probability and expected count must share [batch] shape"
        )
    reward = reconstruction.detach()
    if len(reward) > 1:
        baseline = (reward.sum() - reward) / (len(reward) - 1)
    else:
        baseline = reward.new_full(reward.shape, baseline_state["value"])
    policy_loss = ((reward - baseline.detach()) * log_probability).mean()
    count_penalty = args.count_cost * expected_count.mean() / args.reference_budget
    objective = reconstruction.mean() + policy_loss + count_penalty
    diagnostics = dict(
        reconstruction_loss=reconstruction.mean(),
        policy_loss=policy_loss,
        cardinality_penalty=count_penalty,
        expected_count=expected_count.mean(),
        raw_expected_count=aux["raw_expected_count"].float().mean(),
        sampled_count_mean=aux["counts"].float().mean(),
        sampled_count_min=aux["counts"].min(),
        sampled_count_max=aux["counts"].max(),
        camera_output_energy=aux["camera_output_energy"].float(),
    )
    return objective, diagnostics


def update_baseline(baseline_state: dict, reconstruction: torch.Tensor, decay: float) -> None:
    value = float(reconstruction.detach().mean())
    baseline_state["value"] = (
        decay * baseline_state["value"] + (1.0 - decay) * value
        if baseline_state["updates"]
        else value
    )
    baseline_state["updates"] += 1


def camera_config(args) -> dict:
    common = dict(
        camera_dim=args.camera_dim,
        camera_heads=args.camera_heads,
        camera_trunk_depth=args.camera_trunk_depth,
        camera_iterations=args.camera_iterations,
        camera_mlp_ratio=args.camera_mlp_ratio,
        camera_layer_scale_init=args.camera_layer_scale_init,
        camera_dropout=args.camera_dropout,
    )
    if args.variant == "camera_token":
        common["camera_reader_depth"] = args.camera_reader_depth
        return common
    if args.variant == "camera_head":
        return common
    return {}


def count_config(args) -> dict:
    return dict(
        intensity_grid=tuple(args.intensity_grid),
        initial_expected_count=args.initial_expected_count,
        max_gaussians=args.max_gaussians,
        fourier_bands=args.fourier_bands,
        reader_heads=args.reader_heads,
        reader_depth=args.reader_depth,
        reader_chunk_size=args.reader_chunk_size,
        reader_dropout=args.reader_dropout,
        reader_ffn_ratio=args.reader_ffn_ratio,
    )


def build_model(args):
    return build_count_only_camera_model(
        args.variant,
        MODEL_CONFIG,
        count_config(args),
        camera_config(args),
    )


def image_grid(path: Path, images, mask, predictions, intensity, camera=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = len(images)
    height, width = images.shape[-2:]
    canvas = Image.new("RGB", (4 * width, count * height), "white")
    masked = images.masked_fill(mask.expand_as(images), 0.5)
    for row in range(count):
        for column, batch in enumerate((images, masked, predictions)):
            array = (
                (batch[row].detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255)
                .round()
                .astype(np.uint8)
            )
            canvas.paste(Image.fromarray(array), (column * width, row * height))
        values = intensity[row].detach().float().cpu().numpy()
        maximum = max(float(values.max()), 1e-12)
        scaled = np.clip(values / maximum, 0, 1)
        heat = np.stack((scaled, np.sqrt(scaled), 1 - scaled), axis=-1)
        heat = Image.fromarray((heat * 255).round().astype(np.uint8)).resize(
            (width, height), Image.Resampling.NEAREST
        )
        canvas.paste(heat, (3 * width, row * height))
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}.png")
    canvas.save(temporary)
    os.replace(temporary, path)
    payload = dict(
        display_columns=[
            "original",
            "masked_input",
            "reconstruction",
            "count_rate_contributions_not_allocation",
        ],
        display_normalization="each_image_max_only_for_heatmap",
        count_rate_contributions=intensity[:count].detach().float().cpu().tolist(),
        spatial_allocation=False,
    )
    if camera is not None:
        payload["predicted_camera_focal_tx_ty"] = camera[:count].detach().float().cpu().tolist()
    atomic_json(path.with_suffix(".intensity.json"), payload)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=CAMERA_VARIANTS, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--partition-file", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gradient-accumulation", type=int, default=1)
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--memory-fraction", type=float, default=0.40)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--val-seed", type=int, default=1044)
    # Camera three-variant optimizer recipe + 300-epoch MultiStepLR schedule
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-milestones", type=int, nargs="+", default=[100, 200])
    parser.add_argument("--lr-gamma", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--optimizer-betas", type=float, nargs=2, default=[0.9, 0.999])
    parser.add_argument("--early-stop-patience", type=int, default=25)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0)
    # Count-only S1 settings
    parser.add_argument("--intensity-grid", nargs=2, type=int, default=[8, 8], metavar=("H", "W"))
    parser.add_argument("--initial-expected-count", type=float, default=512.0)
    parser.add_argument("--max-gaussians", type=int, default=512)
    parser.add_argument("--fourier-bands", type=int, default=4)
    parser.add_argument("--count-cost", type=float, default=0.0)
    parser.add_argument("--reference-budget", type=float, default=512.0)
    parser.add_argument("--baseline-decay", type=float, default=0.95)
    parser.add_argument("--reader-heads", type=int, default=8)
    parser.add_argument("--reader-depth", type=int, default=1)
    parser.add_argument("--reader-chunk-size", type=int, default=128)
    parser.add_argument("--reader-dropout", type=float, default=0.0)
    parser.add_argument("--reader-ffn-ratio", type=float, default=4.0)
    # Camera branch settings (matching src/gmae_camera.py defaults)
    parser.add_argument("--camera-dim", type=int, default=384)
    parser.add_argument("--camera-heads", type=int, default=6)
    parser.add_argument("--camera-reader-depth", type=int, default=1)
    parser.add_argument("--camera-trunk-depth", type=int, default=4)
    parser.add_argument("--camera-iterations", type=int, default=4)
    parser.add_argument("--camera-mlp-ratio", type=float, default=4.0)
    parser.add_argument("--camera-layer-scale-init", type=float, default=0.01)
    parser.add_argument("--camera-dropout", type=float, default=0.0)
    # Runtime / logging / validation
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--val-samples", type=int, default=256)
    parser.add_argument("--vis-samples", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args(argv)

    for name in (
        "epochs",
        "batch_size",
        "gradient_accumulation",
        "threads",
        "val_samples",
        "vis_samples",
        "log_every",
        "save_every",
        "max_gaussians",
        "fourier_bands",
        "reader_heads",
        "reader_chunk_size",
        "camera_dim",
        "camera_heads",
        "camera_reader_depth",
        "camera_trunk_depth",
        "camera_iterations",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.reader_depth != 1:
        parser.error("--reader-depth currently supports 1 only")
    if MODEL_CONFIG["decoder_dim"] % args.reader_heads != 0:
        parser.error("--reader-heads must divide decoder_dim")
    if args.camera_dim % args.camera_heads != 0:
        parser.error("--camera-dim must be divisible by --camera-heads")
    if any(x <= 0 for x in args.intensity_grid):
        parser.error("--intensity-grid dimensions must be positive")
    if args.workers < 0 or not 0 < args.memory_fraction <= 1:
        parser.error("workers must be nonnegative and memory-fraction in (0,1]")
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    if args.train_limit is not None and args.train_limit <= 0:
        parser.error("--train-limit must be positive")
    if args.precision != "fp32" and not args.device.startswith("cuda"):
        parser.error("This runner requires --precision fp32 on CPU")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite positive")
    if not args.lr_milestones or any(m <= 0 for m in args.lr_milestones):
        parser.error("--lr-milestones must be positive integers")
    if sorted(set(args.lr_milestones)) != list(args.lr_milestones):
        parser.error("--lr-milestones must be strictly increasing")
    if not math.isfinite(args.lr_gamma) or not 0 < args.lr_gamma <= 1:
        parser.error("--lr-gamma must be in (0, 1]")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be finite nonnegative")
    if any(not math.isfinite(beta) or not 0 <= beta < 1 for beta in args.optimizer_betas):
        parser.error("--optimizer-betas must be in [0, 1)")
    if args.early_stop_patience < 0 or not math.isfinite(args.early_stop_min_delta) or args.early_stop_min_delta < 0:
        parser.error("early-stop patience and min-delta must be nonnegative")
    if (
        not math.isfinite(args.initial_expected_count)
        or args.initial_expected_count <= 0
        or args.initial_expected_count > args.max_gaussians
    ):
        parser.error("--initial-expected-count must be in (0, max_gaussians]")
    if not math.isfinite(args.count_cost) or args.count_cost < 0:
        parser.error("--count-cost must be finite nonnegative")
    if not math.isfinite(args.reference_budget) or args.reference_budget <= 0:
        parser.error("--reference-budget must be finite positive")
    if not math.isfinite(args.baseline_decay) or not 0 <= args.baseline_decay < 1:
        parser.error("--baseline-decay must be in [0, 1)")
    if not math.isfinite(args.reader_ffn_ratio) or args.reader_ffn_ratio <= 0:
        parser.error("--reader-ffn-ratio must be positive")
    if not 0 <= args.reader_dropout < 1 or not 0 <= args.camera_dropout < 1:
        parser.error("dropouts must be in [0, 1)")
    if not math.isfinite(args.camera_mlp_ratio) or args.camera_mlp_ratio <= 0:
        parser.error("--camera-mlp-ratio must be positive")
    if not math.isfinite(args.camera_layer_scale_init) or args.camera_layer_scale_init <= 0:
        parser.error("--camera-layer-scale-init must be positive")
    return args


@torch.no_grad()
def validate(model, dataset: Dataset, args, outdir: Path, epoch: int, step: int) -> dict:
    device = torch.device(args.device)
    cuda_devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    model.eval()
    total_mse = 0.0
    total_camera_energy = 0.0
    expected_sum = 0.0
    raw_expected_sum = 0.0
    visible_sum = 0.0
    masked_sum = 0.0
    generated_sum = 0
    min_generated = math.inf
    max_generated = 0
    total_focal = total_focal_sq = 0.0
    total_tx = total_tx_sq = 0.0
    total_ty = total_ty_sq = 0.0
    count = 0

    with torch.random.fork_rng(devices=cuda_devices):
        torch.random.default_generator.manual_seed(args.val_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(args.val_seed)
        for batch_index, images in enumerate(make_loader(dataset, args)):
            images = images.to(device, non_blocking=True)
            with autocast(args):
                aux = model(
                    images,
                    focal_length=CAMERA_REFERENCE_FOCAL,
                    scale_factor=SCALE_FACTOR,
                    return_aux=True,
                    count_mode="deterministic",
                    return_imgs=batch_index == 0,
                    return_mask=batch_index == 0,
                    loss_reduction="mean",
                )
                mse = aux["reconstruction_loss_per_image"].float().mean()
                if batch_index == 0:
                    image_grid(
                        outdir / "visualizations" / f"epoch_{epoch:04d}_step_{step:08d}.png",
                        images[: args.vis_samples],
                        aux["mask"][: args.vis_samples],
                        aux["reconstructions"][: args.vis_samples],
                        aux["intensity"][: args.vis_samples],
                        camera=aux["camera"],
                    )
            if not torch.isfinite(mse):
                raise FloatingPointError("Non-finite validation MSE")
            batch_size = len(images)
            total_mse += float(mse) * batch_size
            total_camera_energy += float(aux["camera_output_energy"].float()) * batch_size
            expected_sum += float(aux["expected_count"].float().sum())
            raw_expected_sum += float(aux["raw_expected_count"].float().sum())
            visible_sum += float(aux["visible_mse"].float().sum())
            masked_sum += float(aux["masked_mse"].float().sum())
            generated_sum += int(aux["counts"].sum())
            min_generated = min(min_generated, int(aux["counts"].min()))
            max_generated = max(max_generated, int(aux["counts"].max()))
            if aux["camera"] is not None:
                cam = aux["camera"].float()
                total_focal += float(cam[:, 0].sum())
                total_focal_sq += float(cam[:, 0].square().sum())
                total_tx += float(cam[:, 1].sum())
                total_tx_sq += float(cam[:, 1].square().sum())
                total_ty += float(cam[:, 2].sum())
                total_ty_sq += float(cam[:, 2].square().sum())
            count += batch_size

    model.train()
    values = dict(
        full_image_mse=total_mse / count,
        visible_mse=visible_sum / count,
        masked_mse=masked_sum / count,
        expected_count=expected_sum / count,
        raw_expected_count=raw_expected_sum / count,
        generated_count_mean=generated_sum / count,
        generated_count_min=int(min_generated),
        generated_count_max=int(max_generated),
        camera_output_energy=total_camera_energy / count,
        count_mode="rounded_bounded_expected_total_then_query_prefix",
        samples=count,
    )
    if args.variant != "fixed":
        focal_mean = total_focal / count
        tx_mean = total_tx / count
        ty_mean = total_ty / count
        values.update(
            focal_mean=focal_mean,
            focal_std=max(total_focal_sq / count - focal_mean**2, 0.0) ** 0.5,
            tx_mean=tx_mean,
            tx_std=max(total_tx_sq / count - tx_mean**2, 0.0) ** 0.5,
            ty_mean=ty_mean,
            ty_std=max(total_ty_sq / count - ty_mean**2, 0.0) ** 0.5,
        )
    return values


def train(args, outdir: Path, event) -> dict:
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("high")
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; real gsplat training requires a CUDA GPU")
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
        if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("Selected GPU does not support bfloat16")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    splits = parse_partitions(args.partition_file)
    train_names = splits[0][: args.train_limit] if args.train_limit else splits[0]
    val_names = splits[1][: args.val_samples]
    train_data = CelebA(args.image_dir, train_names)
    val_data = CelebA(args.image_dir, val_names)
    for name in train_names + val_names:
        if not (args.image_dir / name).is_file():
            raise FileNotFoundError(f"Missing selected image: {args.image_dir / name}")

    manifest = dict(
        partition_file=str(args.partition_file.resolve()),
        partition_sha256=sha256(args.partition_file),
        image_dir=str(args.image_dir.resolve()),
        official_counts={str(k): len(v) for k, v in splits.items()},
        train_count=len(train_names),
        val_count=len(val_names),
        train_names_sha256=names_hash(train_names),
        val_names_sha256=names_hash(val_names),
        val_selection="first sorted official validation filenames",
        test_used=False,
        variant=args.variant,
        model_stage="count_only",
        model_format_version=MODEL_FORMAT_VERSION,
        query_bank_capacity=args.max_gaussians,
        query_selection="learned_bank_prefix",
        spatial_allocation=False,
        objective="full-image RGB MSE + count REINFORCE (LOO baseline) + count_cost * E[K] / reference_budget",
        validation_objective="full-image RGB MSE only; deterministic K=round(E[K]); fixed masks",
        camera_supervision="none",
        camera_regularization="none",
    )

    try:
        commit = subprocess.check_output(
            ["git", "-C", str(ROOT.parents[1]), "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None

    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(
        model=dict(MODEL_CONFIG, num_gaussians=args.max_gaussians),
        camera=camera_config(args),
        model_format_version=MODEL_FORMAT_VERSION,
        validation_policy="epoch_end_only",
        optimizer_name="AdamW",
        optimizer_betas=list(args.optimizer_betas),
        lr_milestones=list(args.lr_milestones),
        lr_schedule_kind="MultiStepLR_epoch_end",
        count_estimator="REINFORCE coefficient=1; leave-one-out baseline for batch>1; previous EMA for batch=1",
        upstream_commit=commit,
        torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        source_sha256={name: sha256(ROOT / name) for name in SOURCE_FILES},
        started_at=utc_now(),
    )

    if args.resume:
        old_manifest = (
            json.loads((outdir / "manifest.json").read_text())
            if (outdir / "manifest.json").exists()
            else None
        )
        if old_manifest is not None and old_manifest != manifest:
            raise ValueError("Resume data manifest differs from the original run")
    atomic_json(outdir / "manifest.json", manifest)
    atomic_json(outdir / ("resume_config.json" if args.resume else "config.json"), config)
    atomic_json(outdir / "train_filenames.json", train_names)
    atomic_json(outdir / "validation_filenames.json", val_names)
    source_dir = outdir / "source"
    source_dir.mkdir(exist_ok=True)
    for relative in SOURCE_FILES:
        dest = source_dir / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, dest)

    model = build_model(args).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=tuple(args.optimizer_betas),
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=list(args.lr_milestones),
        gamma=args.lr_gamma,
    )
    scaler = torch.cuda.amp.GradScaler(
        enabled=device.type == "cuda" and args.precision == "fp16"
    )

    if not args.resume:
        # Reset RNG after model initialization so all 12 variants share the
        # exact same data permutation and masking sequence.
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)

    epoch, next_batch, step, best_val = 0, 0, 0, math.inf
    last_validation = None
    validation_count = 0
    stop_reason = None
    baseline_state = dict(value=0.0, updates=0)
    early_stopping = EpochEarlyStopping(
        args.early_stop_patience, args.early_stop_min_delta
    )

    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint["manifest"] != manifest:
            raise ValueError("Checkpoint data manifest mismatch")
        for key in RESUME_KEYS:
            if checkpoint["config"].get(key) != config.get(key):
                raise ValueError(f"Resume requires unchanged {key}")
        if checkpoint["config"]["source_sha256"] != config["source_sha256"]:
            raise ValueError("Resume source files differ from checkpoint source hashes")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        epoch, next_batch, step, best_val = (
            checkpoint[key] for key in ("epoch", "next_batch", "step", "best_val")
        )
        last_validation = checkpoint.get("last_validation")
        validation_count = int(checkpoint.get("validation_count", 0))
        baseline_state = dict(checkpoint["baseline_state"])
        early_stopping = EpochEarlyStopping(
            args.early_stop_patience,
            args.early_stop_min_delta,
            state=checkpoint["early_stopping"],
        )
        if early_stopping.should_stop:
            stop_reason = f"early_stopping_patience_{args.early_stop_patience}"
        restore_rng(checkpoint["rng"])
        for old_receipt in ("completion.json", "failure.json"):
            old_path = outdir / old_receipt
            if old_path.exists():
                os.replace(
                    old_path,
                    outdir / f"{old_path.stem}.before_resume_step_{step}.{time.time_ns()}.json",
                )
        event(
            "resumed",
            variant=args.variant,
            epoch=epoch,
            next_batch=next_batch,
            step=step,
            learning_rate=optimizer.param_groups[0]["lr"],
            patience_counter=early_stopping.bad_epochs,
            checkpoint=str(args.resume.resolve()),
        )
    else:
        event(
            "started",
            max_gaussians=args.max_gaussians,
            count_cost=args.count_cost,
            parameters=sum(p.numel() for p in model.parameters()),
            learning_rate=args.lr,
            lr_milestones=list(args.lr_milestones),
            lr_gamma=args.lr_gamma,
            early_stop_patience=args.early_stop_patience,
            **manifest,
        )

    def write_progress(status: str = "running") -> None:
        atomic_json(
            outdir / "progress.json",
            dict(
                status=status,
                variant=args.variant,
                max_gaussians=args.max_gaussians,
                count_cost=args.count_cost,
                epoch=epoch,
                next_batch=next_batch,
                step=step,
                best_val=best_val if math.isfinite(best_val) else None,
                learning_rate=optimizer.param_groups[0]["lr"],
                patience_counter=early_stopping.bad_epochs,
                stop_reason=stop_reason,
                updated_at=utc_now(),
                pid=os.getpid(),
                validation_policy="epoch_end_only",
                resume=str(args.resume.resolve()) if args.resume else None,
            ),
        )

    write_progress("running")
    model.train()

    metrics_path = outdir / "metrics.csv"
    metrics_handle = metrics_path.open("a", newline="", buffering=1)
    fieldnames = [
        "time",
        "kind",
        "step",
        "epoch",
        "batch",
        "train_mse",
        "train_total_loss",
        "train_policy_loss",
        "train_cardinality_penalty",
        "train_expected_count",
        "train_sampled_count_mean",
        "train_learning_rate",
        "train_camera_output_energy",
        "val_mse",
        "val_visible_mse",
        "val_masked_mse",
        "val_expected_count",
        "val_raw_expected_count",
        "val_generated_count_mean",
        "val_generated_count_min",
        "val_generated_count_max",
        "val_learning_rate",
        "val_patience_counter",
        "val_camera_output_energy",
        "val_focal_mean",
        "val_focal_std",
        "val_tx_mean",
        "val_tx_std",
        "val_ty_mean",
        "val_ty_std",
        "samples_per_second",
        "cuda_peak_allocated_mib",
    ]
    writer = csv.DictWriter(metrics_handle, fieldnames=fieldnames)
    if metrics_path.stat().st_size == 0:
        writer.writeheader()

    start_time = time.monotonic()
    rolling_mse = 0.0
    rolling_total = 0.0
    rolling_policy = 0.0
    rolling_penalty = 0.0
    rolling_expected = 0.0
    rolling_sampled = 0.0
    rolling_cam_energy = 0.0
    rolling_count = 0
    rolling_time = time.monotonic()

    def checkpoint_payload() -> dict:
        return dict(
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),
            rng=rng_state(),
            epoch=epoch,
            next_batch=next_batch,
            step=step,
            best_val=best_val,
            last_validation=last_validation,
            validation_count=validation_count,
            baseline_state=dict(baseline_state),
            early_stopping=early_stopping.state_dict(),
            config=config,
            manifest=manifest,
            variant=args.variant,
            model_stage="count_only",
            model_format_version=MODEL_FORMAT_VERSION,
            saved_at=utc_now(),
        )

    def checkpoint_now(best: bool = False) -> None:
        payload = checkpoint_payload()
        save_checkpoint(outdir / "last.pt", payload)
        if best:
            save_checkpoint(outdir / "best.pt", payload)
        write_progress("running")

    def validation_now() -> bool:
        nonlocal best_val, last_validation, validation_count, stop_reason
        values = validate(model, val_data, args, outdir, epoch, step)
        validation_count += 1
        improved = values["full_image_mse"] < best_val
        if improved:
            best_val = values["full_image_mse"]
        triggered = early_stopping.observe(values["full_image_mse"], epoch)
        if triggered:
            stop_reason = f"early_stopping_patience_{args.early_stop_patience}"
        last_validation = dict(
            step=step,
            epoch=epoch,
            best_val=best_val,
            improved=improved,
            patience_counter=early_stopping.bad_epochs,
            early_stopping_triggered=triggered,
            learning_rate_before_step=optimizer.param_groups[0]["lr"],
            **values,
        )
        event("validation", variant=args.variant, **last_validation)
        writer.writerow(
            dict(
                time=utc_now(),
                kind="validation",
                step=step,
                epoch=epoch,
                batch=next_batch,
                val_mse=values["full_image_mse"],
                val_visible_mse=values["visible_mse"],
                val_masked_mse=values["masked_mse"],
                val_expected_count=values["expected_count"],
                val_raw_expected_count=values["raw_expected_count"],
                val_generated_count_mean=values["generated_count_mean"],
                val_generated_count_min=values["generated_count_min"],
                val_generated_count_max=values["generated_count_max"],
                val_learning_rate=optimizer.param_groups[0]["lr"],
                val_patience_counter=early_stopping.bad_epochs,
                val_camera_output_energy=values["camera_output_energy"],
                val_focal_mean=values.get("focal_mean"),
                val_focal_std=values.get("focal_std"),
                val_tx_mean=values.get("tx_mean"),
                val_tx_std=values.get("tx_std"),
                val_ty_mean=values.get("ty_mean"),
                val_ty_std=values.get("ty_std"),
            )
        )
        return improved

    try:
        while (
            epoch < args.epochs
            and stop_reason is None
            and (args.max_steps is None or step < args.max_steps)
        ):
            total_batches = math.ceil(len(train_data) / args.batch_size)
            loader = make_loader(train_data, args, epoch, next_batch, training=True)
            accum_batches = 0
            accum_rewards = []
            optimizer.zero_grad(set_to_none=True)

            for images in loader:
                images = images.to(device, non_blocking=True)
                with autocast(args):
                    aux = model(
                        images,
                        focal_length=CAMERA_REFERENCE_FOCAL,
                        scale_factor=SCALE_FACTOR,
                        return_aux=True,
                        count_mode="sample",
                        loss_reduction="mean",
                    )
                    objective, diag = count_objective(aux, args, baseline_state)
                if not torch.isfinite(objective):
                    raise FloatingPointError(f"Non-finite training objective at step {step}")

                window_start_batch = next_batch - accum_batches
                window_size = min(args.gradient_accumulation, total_batches - window_start_batch)
                next_batch += 1
                accum_batches += 1
                is_epoch_end = next_batch == total_batches
                do_step = (accum_batches == window_size) or is_epoch_end

                scaler.scale(objective / window_size).backward()
                accum_rewards.append(aux["reconstruction_loss_per_image"].detach())

                batch_n = len(images)
                rolling_mse += float(diag["reconstruction_loss"].detach()) * batch_n
                rolling_total += float(objective.detach()) * batch_n
                rolling_policy += float(diag["policy_loss"].detach()) * batch_n
                rolling_penalty += float(diag["cardinality_penalty"].detach()) * batch_n
                rolling_expected += float(diag["expected_count"].detach()) * batch_n
                rolling_sampled += float(diag["sampled_count_mean"].detach()) * batch_n
                rolling_cam_energy += float(diag["camera_output_energy"].detach()) * batch_n
                rolling_count += batch_n

                if do_step:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), float("inf"), error_if_nonfinite=True
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    update_baseline(
                        baseline_state,
                        torch.cat(accum_rewards),
                        args.baseline_decay,
                    )
                    accum_batches = 0
                    accum_rewards = []
                    step += 1

                    if step == 1 or step % args.log_every == 0:
                        elapsed = time.monotonic() - rolling_time
                        fields = dict(
                            step=step,
                            epoch=epoch,
                            batch=next_batch,
                            train_mse=rolling_mse / rolling_count,
                            train_total_loss=rolling_total / rolling_count,
                            train_policy_loss=rolling_policy / rolling_count,
                            train_cardinality_penalty=rolling_penalty / rolling_count,
                            train_expected_count=rolling_expected / rolling_count,
                            train_sampled_count_mean=rolling_sampled / rolling_count,
                            train_learning_rate=optimizer.param_groups[0]["lr"],
                            train_camera_output_energy=rolling_cam_energy / rolling_count,
                            samples_per_second=rolling_count / max(elapsed, 1e-9),
                            cuda_peak_allocated_mib=(
                                torch.cuda.max_memory_allocated(device) / 2**20
                                if device.type == "cuda"
                                else 0.0
                            ),
                        )
                        event("train", variant=args.variant, **fields)
                        writer.writerow(dict(time=utc_now(), kind="train", **fields))
                        rolling_mse = rolling_total = rolling_policy = 0.0
                        rolling_penalty = rolling_expected = rolling_sampled = 0.0
                        rolling_cam_energy = 0.0
                        rolling_count = 0
                        rolling_time = time.monotonic()

                if is_epoch_end:
                    epoch += 1
                    next_batch = 0
                    improved = validation_now()
                    # Milestones [100, 200] apply after epochs 100 and 200 are validated,
                    # so epoch 101 runs at 5e-5 and epoch 201 runs at 2.5e-5.
                    scheduler.step()
                    checkpoint_now(best=improved)
                    event(
                        "epoch_completed",
                        variant=args.variant,
                        epoch=epoch,
                        step=step,
                        next_learning_rate=optimizer.param_groups[0]["lr"],
                        patience_counter=early_stopping.bad_epochs,
                        early_stopping_triggered=stop_reason is not None,
                    )
                    break

                if do_step and step % args.save_every == 0:
                    checkpoint_now()
                if args.max_steps is not None and step >= args.max_steps:
                    break
            del loader

        checkpoint_now()
        status = (
            "early_stopped"
            if stop_reason is not None
            else ("max_steps_reached" if args.max_steps is not None and step >= args.max_steps else "completed")
        )
        completion = dict(
            status=status,
            stop_reason=stop_reason,
            variant=args.variant,
            max_gaussians=args.max_gaussians,
            count_cost=args.count_cost,
            epoch=epoch,
            next_batch=next_batch,
            step=step,
            best_val=best_val if math.isfinite(best_val) else None,
            best_epoch=early_stopping.best_epoch,
            validation_count=validation_count,
            last_validation=last_validation,
            final_learning_rate=optimizer.param_groups[0]["lr"],
            patience_counter=early_stopping.bad_epochs,
            early_stopping=early_stopping.state_dict(),
            elapsed_seconds=time.monotonic() - start_time,
            completed_at=utc_now(),
            checkpoint=str((outdir / "last.pt").resolve()),
            best_checkpoint=str((outdir / "best.pt").resolve()) if (outdir / "best.pt").exists() else None,
            source_sha256=config["source_sha256"],
        )
        atomic_json(outdir / "completion.json", completion)
        write_progress(status)
        event("completed", **completion)
        return completion
    except Exception as error:
        failure = dict(
            status="failed",
            variant=args.variant,
            epoch=epoch,
            next_batch=next_batch,
            step=step,
            error_type=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc(),
            failed_at=utc_now(),
        )
        atomic_json(outdir / "failure.json", failure)
        write_progress("failed")
        event("failed", **failure)
        raise
    finally:
        metrics_handle.close()


def main(argv=None) -> None:
    args = arguments(argv)
    outdir = args.outdir
    outdir.mkdir(parents=True, exist_ok=True)
    lock_path = outdir / ".train.lock"
    with lock_path.open("w") as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit(f"Another training process already holds {lock_path}") from error
        events_path = outdir / "events.jsonl"
        with events_path.open("a", buffering=1) as events_handle:
            def event(kind: str, **fields) -> None:
                record = dict(time=utc_now(), kind=kind, **fields)
                events_handle.write(json.dumps(record, sort_keys=True) + "\n")
                events_handle.flush()

            train(args, outdir, event)


if __name__ == "__main__":
    main()
