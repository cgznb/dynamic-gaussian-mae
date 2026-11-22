#!/usr/bin/env python3
"""Train legacy, S1 or S2 spatial Gaussian MAE with isolated run state.

S1 replaces intensity pooling with position-conditioned cross-attention.
Initialization, cross-stage transfer and same-stage resume are distinct.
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
from src.intensity_gmae import IntensityGMAE
from repro.paper_schedule import WarmupCosineSchedule
from training.checkpoint_loading import MODEL_FORMAT_VERSION, load_model_initialization, read_checkpoint
from training.early_stopping import EpochEarlyStopping

MODEL_CONFIG = dict(image_size=(208, 176), patch_size=8, encoder_dim=384,
    encoder_depth=6, encoder_heads=8, encoder_dim_head=64, dropout=0.1,
    emb_dropout=0.0, decoder_dim=384, masking_ratio=0.75, decoder_depth=6,
    decoder_heads=8, decoder_dim_head=64, channels=3, num_gaussians=512,
    add_gauss_pos=False)

SOURCE_FILES = ("src/gmae.py", "src/intensity_gmae.py", "src/spatial_reader.py",
                "src/spatial_gmae.py", "training/train_dynamic.py",
                "training/checkpoint_loading.py", "repro/paper_schedule.py", "training/early_stopping.py")
# The explicitly supported pre-patience trainer. All other behavioral source
# files must retain their hashes for a completed fixed-LR continuation.
CONTINUATION_PARENT_TRAINER_SHA256 = "efd2771d83cbf9c4cc862c93a7c3e5182d343d692a9c4aa16fde05dae92c7c34"
BRANCH_PARENT_TRAINER_SHA256 = "b766e4a870f854e640b4a40e901ada517beb195881dd24d487f7f6e47bd9ec74"
RESUME_KEYS = ("batch_size", "gradient_accumulation", "seed", "precision", "lr", "weight_decay", "intensity_grid",
    "initial_expected_count", "max_gaussians", "fourier_bands", "count_cost",
    "reference_budget", "baseline_decay", "val_seed", "val_every", "val_samples",
    "epochs", "warmup_epochs", "min_lr", "optimizer_betas", "model_stage",
    "reader_heads", "reader_depth", "reader_chunk_size", "reader_dropout", "reader_ffn_ratio",
    "reader_config", "model_format_version", "model", "intensity_model", "device",
    "early_stop_patience", "early_stop_min_delta", "joint_s12_from_scratch", "fixed_gaussians")


def count_objective(aux, args, baseline_state):
    """Return objective and diagnostics; do not update the control-variate state.

    A leave-one-out reward is independent of each image's own sampled counts.
    For batch size one, the EMA from *previous* batches has the same property.
    Including the current reward in its own baseline would bias the estimator.
    The positive REINFORCE sign is correct because we minimize expected MSE.
    """
    reconstruction = aux["reconstruction_loss_per_image"].float()
    log_probability = aux["count_log_prob"].float()
    expected_count = aux["expected_count"].float()
    for name, tensor in (("reconstruction", reconstruction), ("count log probability", log_probability),
                         ("expected count", expected_count)):
        if tensor.ndim != 1 or not torch.isfinite(tensor).all():
            raise FloatingPointError(f"Invalid per-image {name}")
    if reconstruction.shape != log_probability.shape or reconstruction.shape != expected_count.shape:
        raise ValueError("Reconstruction, count log probability and expected count must share [batch] shape")
    reward = reconstruction.detach()
    if len(reward) > 1:
        baseline = (reward.sum() - reward) / (len(reward) - 1)
    else:
        baseline = reward.new_full(reward.shape, baseline_state["value"])
    policy_loss = ((reward - baseline.detach()) * log_probability).mean()
    count_penalty = args.count_cost * expected_count.mean() / args.reference_budget
    objective = reconstruction.mean() + policy_loss + count_penalty
    return objective, dict(reconstruction_loss=reconstruction.mean(), policy_loss=policy_loss,
        cardinality_penalty=count_penalty, expected_count=expected_count.mean(),
        raw_expected_count=aux["raw_expected_count"].float().mean(),
        sampled_count_mean=aux["counts"].float().mean(),
        sampled_count_min=aux["counts"].min(), sampled_count_max=aux["counts"].max())


def update_baseline(baseline_state, reconstruction, decay):
    value = float(reconstruction.detach().mean())
    baseline_state["value"] = (decay * baseline_state["value"] + (1 - decay) * value
        if baseline_state["updates"] else value)
    baseline_state["updates"] += 1


def reader_configuration(args):
    return dict(dim=MODEL_CONFIG["decoder_dim"], heads=args.reader_heads,
        depth=args.reader_depth, query_chunk_size=args.reader_chunk_size,
        dropout=args.reader_dropout, ffn_ratio=args.reader_ffn_ratio,
        fourier_bands=args.fourier_bands, sigma_min=0.02, sigma_max=1.0,
        sigma_initial=0.25, nonlocal_last_head=True, attention_arithmetic="fp32")


def build_model(args):
    common = dict(MODEL_CONFIG, intensity_grid=tuple(args.intensity_grid),
        initial_expected_count=args.initial_expected_count, max_gaussians=args.max_gaussians,
        fourier_bands=args.fourier_bands, fixed_gaussians=getattr(args, "fixed_gaussians", None))
    if args.model_stage == "legacy":
        return IntensityGMAE(**common)
    if args.model_stage not in {"intensity_ca", "dual_ca"}:
        raise ValueError("Unknown model stage")
    from src.spatial_gmae import SpatialIntensityGMAE
    return SpatialIntensityGMAE(**common, model_stage=args.model_stage,
        reader_heads=args.reader_heads, reader_depth=args.reader_depth,
        reader_chunk_size=args.reader_chunk_size, reader_dropout=args.reader_dropout,
        reader_ffn_ratio=args.reader_ffn_ratio)


def warmstart(model, path, stage="intensity_ca"):
    return load_model_initialization(model, path, mode="init", target_stage=stage)


def parameter_gradient_norm(model, prefix):
    values = [p.grad.detach().float().norm() for name, p in model.named_parameters()
              if name.startswith(prefix) and p.grad is not None]
    return float(torch.stack(values).norm()) if values else 0.0


def model_variant(stage, fixed_gaussians=None):
    if fixed_gaussians is not None:
        return f"spatial_{stage}_fixed_total{fixed_gaussians}_v1"
    return "intensity_poisson_dynamic_queries_v1" if stage == "legacy" else f"spatial_{stage}_v1"


def validate_fixed_configuration(args):
    fixed = getattr(args, "fixed_gaussians", None)
    if fixed is None:
        return
    if isinstance(fixed, bool) or not isinstance(fixed, int) or not 1 <= fixed <= args.max_gaussians:
        raise ValueError("--fixed-gaussians must be a positive integer <= max-gaussians")
    if args.count_cost != 0:
        raise ValueError("Fixed-count experiments require --count-cost 0")
    if args.model_stage != "dual_ca" or not args.joint_s12_from_scratch:
        raise ValueError("Fixed-count B requires dual_ca and --joint-s12-from-scratch")
    if any(getattr(args, key, None) for key in ("init_from", "transfer_from", "continue_from")):
        raise ValueError("Fixed-count B must start from random initialization or resume its own run")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def names_hash(names):
    return hashlib.sha256(("\n".join(names) + "\n").encode()).hexdigest()


def parse_partitions(path):
    partitions = {0: [], 1: [], 2: []}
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
        raise ValueError(f"Expected official CelebA 162770/19867/19962 partition; found {counts}")
    return partitions


class CelebA(Dataset):
    def __init__(self, image_dir, names):
        self.image_dir = Path(image_dir)
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        path = self.image_dir / self.names[index]
        with Image.open(path) as source:
            image = source.convert("RGB")
            width, height = image.size
            # Matches the upstream CenterCrop((208, 176)) on aligned CelebA images.
            left = int(round((width - 176) / 2.0))
            top = int(round((height - 208) / 2.0))
            image = image.crop((left, top, left + 176, top + 208))
            array = np.array(image, dtype=np.uint8, copy=True)
        return torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)


def seed_worker(_):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


def make_loader(dataset, args, epoch=0, next_batch=0, training=False):
    generator = torch.Generator().manual_seed(args.seed + epoch * 100003 + (0 if training else 17))
    if training:
        indices = torch.randperm(len(dataset), generator=generator).tolist()
        indices = indices[next_batch * args.batch_size:]
    else:
        indices = list(range(len(dataset)))
    return DataLoader(dataset, batch_size=args.batch_size, sampler=indices,
        num_workers=args.workers, pin_memory=args.device.startswith("cuda"),
        persistent_workers=args.workers > 0, worker_init_fn=seed_worker,
        generator=generator, drop_last=False)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def image_grid(path, images, mask, predictions, intensity):
    count = len(images)
    height, width = images.shape[-2:]
    canvas = Image.new("RGB", (4 * width, count * height), "white")
    masked = images.masked_fill(mask.expand_as(images), 0.5)
    for row in range(count):
        for column, batch in enumerate((images, masked, predictions)):
            array = (batch[row].detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            canvas.paste(Image.fromarray(array), (column * width, row * height))
        values = intensity[row].detach().float().cpu().numpy()
        maximum = max(float(values.max()), 1e-12)
        # Normalize display only; the adjacent JSON keeps the actual rates.
        scaled = np.clip(values / maximum, 0, 1)
        heat = np.stack((scaled, np.sqrt(scaled), 1 - scaled), axis=-1)
        heat = Image.fromarray((heat * 255).round().astype(np.uint8)).resize((width, height), Image.Resampling.NEAREST)
        canvas.paste(heat, (3 * width, row * height))
    temporary = path.with_name(path.name + ".tmp.png")
    canvas.save(temporary)
    os.replace(temporary, path)
    atomic_json(path.with_suffix(".intensity.json"), dict(
        display_columns=["original", "masked_input", "reconstruction", "intensity_per_cell"],
        display_normalization="each_image_max_only_for_heatmap",
        intensity_per_cell=intensity[:count].detach().float().cpu().tolist()))


def autocast(args):
    if args.precision == "fp32":
        return contextlib.nullcontext()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.precision]
    return torch.autocast(device_type=torch.device(args.device).type, dtype=dtype,
        enabled=args.precision != "fp32")


@torch.no_grad()
def validate(model, dataset, args, outdir, step):
    device = torch.device(args.device)
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    model.eval()
    total_loss = 0.0
    count = 0
    expected_sum = 0.0
    visible_sum, masked_sum, partition_metric_count = 0.0, 0.0, 0
    generated_sum = 0
    min_generated, max_generated = math.inf, 0
    # Validation mask draws do not consume the training RNG sequence.
    with torch.random.fork_rng(devices=cuda_devices):
        # torch.manual_seed also seeds every CUDA device; seed only the CPU
        # generator here, and the selected CUDA generator below.
        torch.random.default_generator.manual_seed(args.val_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(args.val_seed)
        for batch_index, images in enumerate(make_loader(dataset, args)):
            images = images.to(device, non_blocking=True)
            with autocast(args):
                auxiliary = model(images, 150.0, 0.15, return_aux=True,
                    count_mode="deterministic", return_imgs=batch_index == 0,
                    return_mask=batch_index == 0, loss_reduction="mean")
                loss = auxiliary["reconstruction_loss_per_image"].float().mean()
                if batch_index == 0:
                    image_grid(outdir / "visualizations" / f"step_{step:08d}.png",
                        images[:args.vis_samples], auxiliary["mask"][:args.vis_samples],
                        auxiliary["reconstructions"][:args.vis_samples],
                        auxiliary["intensity"][:args.vis_samples])
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite validation loss")
            total_loss += float(loss) * len(images)
            expected_sum += float(auxiliary["expected_count"].float().sum())
            generated_sum += int(auxiliary["counts"].sum())
            if "visible_mse" in auxiliary and "masked_mse" in auxiliary:
                visible_sum += float(auxiliary["visible_mse"].float().sum())
                masked_sum += float(auxiliary["masked_mse"].float().sum())
                partition_metric_count += len(images)
            min_generated = min(min_generated, int(auxiliary["counts"].min()))
            max_generated = max(max_generated, int(auxiliary["counts"].max()))
            count += len(images)
    model.train()
    return dict(full_image_mse=total_loss / count, expected_count=expected_sum / count,
        visible_mse=visible_sum / partition_metric_count if partition_metric_count else None,
        masked_mse=masked_sum / partition_metric_count if partition_metric_count else None,
        generated_count_mean=generated_sum / count, generated_count_min=min_generated,
        generated_count_max=max_generated, count_mode="deterministic_largest_remainder", samples=count)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--partition-file", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gradient-accumulation", type=int, default=1,
        help="Physical microbatches per optimizer update; effective batch=batch-size times this value")
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--memory-fraction", type=float, default=0.75)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--val-seed", type=int, default=1044)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--optimizer-betas", type=float, nargs=2, default=[0.9, 0.95])
    parser.add_argument("--warmup-epochs", type=float, default=20.)
    parser.add_argument("--min-lr", type=float, default=0.)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--val-samples", type=int, default=256)
    parser.add_argument("--vis-samples", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--val-every", type=int, default=200,
        help="Extra validation interval in optimizer steps; 0 validates only at completed epoch boundaries")
    parser.add_argument("--save-every", type=int, default=1000)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--resume", type=Path, help="Same-stage complete run state")
    initialization.add_argument("--branch-from-best", type=Path,
        help="Branch the sealed legacy batch32 best checkpoint into a new outdir at exactly half its constant LR")
    initialization.add_argument("--continue-from", type=Path,
        help="Completed fixed-LR S1 last.pt; inherit optimizer/RNG and extend total --epochs in a new outdir")
    initialization.add_argument("--init-from", type=Path, help="Untrained shared model-only initialization, step0/epoch0")
    initialization.add_argument("--transfer-from", type=Path, help="Legacy trained weights to S1; fresh optimizer, RNG and schedule")
    parser.add_argument("--model-stage", choices=["legacy", "intensity_ca", "dual_ca"], default="legacy")
    parser.add_argument("--continue-best-from", type=Path,
        help="Immutable best.pt from the completed parent, required with --continue-from")
    parser.add_argument("--allow-count-cost-change", action="store_true",
        help="Explicit completed-50-epoch S1 continuation ablation: count-cost 0.001 to 0 only")
    parser.add_argument("--joint-s12-from-scratch", action="store_true",
        help="Explicitly train both spatial readers from random initialization in dual_ca")
    parser.add_argument("--early-stop-patience", type=int, default=0,
        help="Stop after this many completed epochs without improvement; 0 disables")
    parser.add_argument("--early-stop-min-delta", type=float, default=0.)
    parser.add_argument("--reader-heads", type=int, default=8)
    parser.add_argument("--reader-depth", type=int, default=1)
    parser.add_argument("--reader-chunk-size", type=int, default=128)
    parser.add_argument("--reader-dropout", type=float, default=0.0)
    parser.add_argument("--reader-ffn-ratio", type=float, default=4.0)
    parser.add_argument("--intensity-grid", nargs=2, type=int, default=[8, 8], metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--initial-expected-count", type=float, default=512.)
    parser.add_argument("--max-gaussians", type=int, default=1024)
    parser.add_argument("--fixed-gaussians", type=int,
        help="Exact total per image; learn only multinomial spatial allocation")
    parser.add_argument("--fourier-bands", type=int, default=4)
    parser.add_argument("--count-cost", type=float, default=0.001)
    parser.add_argument("--reference-budget", type=float, default=512.)
    parser.add_argument("--baseline-decay", type=float, default=0.95)
    args = parser.parse_args(argv)
    try:
        validate_fixed_configuration(args)
    except ValueError as error:
        parser.error(str(error))
    if args.reader_heads < 1 or MODEL_CONFIG["decoder_dim"] % args.reader_heads:
        parser.error("reader-heads must be positive and divide decoder_dim")
    if args.reader_depth != 1:
        parser.error("the first reader version only supports --reader-depth 1")
    if args.reader_chunk_size < 1:
        parser.error("--reader-chunk-size must be positive")
    if not math.isfinite(args.reader_dropout) or not 0 <= args.reader_dropout < 1:
        parser.error("--reader-dropout must be in [0,1)")
    if not math.isfinite(args.reader_ffn_ratio) or args.reader_ffn_ratio <= 0:
        parser.error("--reader-ffn-ratio must be finite positive")
    if args.transfer_from and args.model_stage not in {"intensity_ca", "dual_ca"}:
        parser.error("--transfer-from requires --model-stage intensity_ca or dual_ca")
    if args.continue_best_from and not args.continue_from:
        parser.error("--continue-best-from requires --continue-from")
    if args.continue_from and not args.continue_best_from:
        parser.error("--continue-from requires --continue-best-from")
    if args.continue_from and args.model_stage != "intensity_ca":
        parser.error("--continue-from supports the completed fixed-LR S1 only")
    if args.allow_count_cost_change and (not args.continue_from or args.count_cost != 0):
        parser.error("--allow-count-cost-change requires --continue-from and --count-cost 0")
    if args.branch_from_best and (args.model_stage != "dual_ca" or not args.joint_s12_from_scratch):
        parser.error("--branch-from-best requires the original dual_ca joint-S12 model recipe")
    if args.joint_s12_from_scratch and (args.model_stage != "dual_ca" or
            args.transfer_from or args.init_from or args.continue_from):
        parser.error("--joint-s12-from-scratch requires dual_ca and no initialization/transfer/continuation")
    if args.model_stage == "dual_ca" and not (args.transfer_from or args.resume or args.joint_s12_from_scratch):
        parser.error("S2 requires --transfer-from S1, --resume S2, or explicit --joint-s12-from-scratch")
    if args.early_stop_patience < 0 or not math.isfinite(args.early_stop_min_delta) or args.early_stop_min_delta < 0:
        parser.error("Early-stop patience and finite min-delta must be nonnegative")
    if args.val_every < 0:
        parser.error("--val-every must be nonnegative; 0 means epoch-boundary validation only")
    for name in ("epochs", "batch_size", "gradient_accumulation", "threads", "val_samples", "vis_samples", "log_every", "save_every"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.workers < 0 or not 0 < args.memory_fraction <= 1:
        parser.error("workers must be nonnegative and memory-fraction must be in (0,1]")
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    if args.train_limit is not None and args.train_limit <= 0:
        parser.error("--train-limit must be positive")
    if args.precision != "fp32" and not args.device.startswith("cuda"):
        parser.error("This runner requires --precision fp32 for CPU")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be finite positive")
    if not math.isfinite(args.min_lr) or not 0 <= args.min_lr <= args.lr:
        parser.error("--min-lr must be finite and between zero and --lr")
    if not math.isfinite(args.warmup_epochs) or not 0 <= args.warmup_epochs < args.epochs:
        parser.error("--warmup-epochs must be finite and in [0, epochs)")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be finite nonnegative")
    if any(not math.isfinite(beta) or not 0 <= beta < 1 for beta in args.optimizer_betas):
        parser.error("--optimizer-betas must both be finite and in [0,1)")
    if any(x <= 0 for x in args.intensity_grid) or args.max_gaussians < 1 or args.fourier_bands < 1:
        parser.error("intensity grid, max Gaussians and Fourier bands must be positive")
    if (not math.isfinite(args.initial_expected_count) or args.initial_expected_count <= 0
            or args.initial_expected_count > args.max_gaussians):
        parser.error("initial expected count must be positive and no greater than max Gaussians")
    if not math.isfinite(args.count_cost) or args.count_cost < 0:
        parser.error("count cost must be finite and nonnegative")
    if not math.isfinite(args.reference_budget) or args.reference_budget <= 0 or not 0 <= args.baseline_decay < 1:
        parser.error("reference budget must be finite positive and baseline decay in [0,1)")
    return args


def validate_continuation(checkpoint, best_checkpoint, config, manifest):
    """Approve only an epoch-complete fixed-LR S1 extension before mutation."""
    if checkpoint.get("manifest") != manifest or best_checkpoint.get("manifest") != manifest:
        raise ValueError("Continuation data/model manifest mismatch")
    for candidate in (checkpoint, best_checkpoint):
        if (candidate.get("model_stage") != "intensity_ca" or
                candidate.get("variant") != model_variant("intensity_ca") or
                candidate.get("model_format_version") != MODEL_FORMAT_VERSION):
            raise ValueError("Continuation requires matching current-format S1 checkpoints")
    old = checkpoint["config"]
    if best_checkpoint.get("config") != old:
        raise ValueError("Continuation best checkpoint configuration differs from last checkpoint")
    allow_count_cost_change = config.get("allow_count_cost_change", False)
    if allow_count_cost_change and (old.get("count_cost") != .001 or
            config["count_cost"] != 0 or old.get("epochs") != 50):
        raise ValueError("Count-cost change supports a completed 50-epoch parent with 0.001 to 0 only")
    new_only_keys = {"early_stop_patience", "early_stop_min_delta", "joint_s12_from_scratch"}
    for key in (*RESUME_KEYS, "steps_per_epoch", "lr_schedule_kind"):
        if key == "count_cost" and allow_count_cost_change:
            continue
        if key not in ({"epochs"} | new_only_keys) and old.get(key) != config[key]:
            raise ValueError(f"Continuation requires unchanged {key}")
    if (old.get("warmup_epochs") != 0 or old.get("min_lr") != old.get("lr") or
            config["warmup_epochs"] != 0 or config["min_lr"] != config["lr"]):
        raise ValueError("Continuation supports constant learning rate without warmup only")
    if (checkpoint.get("epoch") != old["epochs"] or checkpoint.get("next_batch") != 0 or
            checkpoint.get("step") != old["epochs"] * old["steps_per_epoch"] or
            config["epochs"] <= old["epochs"]):
        raise ValueError("Continuation requires a completed parent and a larger total epoch budget")
    old_schedule = WarmupCosineSchedule(old["lr"], old["min_lr"], old["warmup_epochs"],
        old["epochs"], old["steps_per_epoch"])
    old_schedule.validate_state(checkpoint["lr_schedule"], checkpoint["step"])
    expected_sources = {key: value for key, value in config["source_sha256"].items()
        if key != "training/early_stopping.py"}
    expected_sources["training/train_dynamic.py"] = CONTINUATION_PARENT_TRAINER_SHA256
    if old.get("source_sha256") != expected_sources:
        raise ValueError("Continuation parent behavioral source hashes differ from the supported fixed-LR trainer")
    if (not math.isfinite(checkpoint["best_val"]) or
            best_checkpoint.get("best_val") != checkpoint["best_val"] or
            best_checkpoint.get("last_validation", {}).get("full_image_mse") != checkpoint["best_val"] or
            not 0 <= best_checkpoint.get("step", -1) <= checkpoint["step"]):
        raise ValueError("Continuation best checkpoint does not represent the parent's best validation metric")


def validate_best_lr_branch(checkpoint, config, manifest):
    """Authorize half LR and, optionally, epoch-only validation in a new branch."""
    old = checkpoint.get("config", {})
    if (checkpoint.get("manifest") != manifest or checkpoint.get("model_stage") != "dual_ca"
            or checkpoint.get("variant") != model_variant("dual_ca")
            or checkpoint.get("model_format_version") != MODEL_FORMAT_VERSION):
        raise ValueError("Best-LR branch requires the original dual_ca data/model manifest")
    for key in (*RESUME_KEYS, "steps_per_epoch", "microbatches_per_epoch", "lr_schedule_kind"):
        if key == "val_every" and config.get(key) == 0:
            continue
        if key not in {"lr", "min_lr"} and old.get(key) != config.get(key):
            raise ValueError(f"Best-LR branch requires unchanged {key}")
    if (old.get("lr") != old.get("min_lr") or old.get("warmup_epochs") != 0
            or config["lr"] != old.get("lr", 0) / 2 or config["min_lr"] != config["lr"]
            or config["warmup_epochs"] != 0 or old.get("count_cost") != 0
            or not old.get("joint_s12_from_scratch")):
        raise ValueError("Best-LR branch requires exactly half the constant LR and count_cost=0")
    expected_sources = dict(config["source_sha256"])
    expected_sources["training/train_dynamic.py"] = BRANCH_PARENT_TRAINER_SHA256
    if old.get("source_sha256") != expected_sources:
        raise ValueError("Best-LR branch parent behavioral source hashes differ")
    metric = checkpoint.get("best_val")
    validation = checkpoint.get("last_validation") or {}
    if (not isinstance(metric, (int, float)) or not math.isfinite(metric)
            or validation.get("full_image_mse") != metric
            or validation.get("step") != checkpoint.get("step")):
        raise ValueError("Best-LR branch requires a checkpoint at its best validation step")
    epoch, step, next_batch = (checkpoint.get(key) for key in ("epoch", "step", "next_batch"))
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (epoch, step, next_batch)):
        raise ValueError("Best-LR branch checkpoint counters must be integers")
    if (not 0 <= epoch < config["epochs"] or not 0 < step < config["epochs"] * config["steps_per_epoch"]
            or not 0 <= next_batch < config["microbatches_per_epoch"]
            or next_batch % config["gradient_accumulation"]
            or step != epoch * config["steps_per_epoch"] + next_batch // config["gradient_accumulation"]):
        raise ValueError("Best-LR branch requires a consistent optimizer boundary before the epoch horizon")
    previous_schedule = WarmupCosineSchedule(old["lr"], old["min_lr"], old["warmup_epochs"],
        old["epochs"], old["steps_per_epoch"])
    previous_schedule.validate_state(checkpoint["lr_schedule"], step)
    groups = checkpoint.get("optimizer", {}).get("param_groups", [])
    if not groups or not checkpoint["optimizer"].get("state"):
        raise ValueError("Best-LR branch requires populated AdamW state")
    if any(group.get("lr") != old["lr"] or list(group.get("betas", [])) != old["optimizer_betas"]
            or group.get("weight_decay") != old["weight_decay"] for group in groups):
        raise ValueError("Best-LR branch optimizer policy differs from its parent configuration")


def train(args, outdir, event):
    args.gradient_accumulation = getattr(args, "gradient_accumulation", 1)
    if (isinstance(args.gradient_accumulation, bool) or not isinstance(args.gradient_accumulation, int)
            or args.gradient_accumulation < 1):
        raise ValueError("gradient_accumulation must be a positive integer")
    if isinstance(args.val_every, bool) or not isinstance(args.val_every, int) or args.val_every < 0:
        raise ValueError("val_every must be a nonnegative integer; 0 means epoch-boundary validation only")
    # Defaults preserve callers that construct a Namespace for the older runner.
    for key, default in (("continue_from", None), ("continue_best_from", None), ("branch_from_best", None),
            ("allow_count_cost_change", False), ("joint_s12_from_scratch", False),
            ("early_stop_patience", 0), ("early_stop_min_delta", 0.), ("fixed_gaussians", None)):
        if not hasattr(args, key):
            setattr(args, key, default)
    validate_fixed_configuration(args)
    if args.allow_count_cost_change and (not args.continue_from or args.count_cost != 0):
        raise ValueError("--allow-count-cost-change requires --continue-from and --count-cost 0")
    if sum(bool(getattr(args, key, None)) for key in ("resume", "continue_from", "init_from", "transfer_from",
            "branch_from_best")) > 1:
        raise ValueError("Resume, continuation, initialization and transfer are mutually exclusive")
    if args.branch_from_best and (outdir.resolve() == args.branch_from_best.resolve().parent
            or (outdir / "config.json").exists() or (outdir / "best.pt").exists() or (outdir / "last.pt").exists()):
        raise ValueError("Best-LR branch requires a new outdir separate from the parent")
    if args.continue_from and (outdir.resolve() == args.continue_from.resolve().parent or
            not args.continue_best_from):
        raise ValueError("Continuation requires a new outdir and an immutable best parent")
    if args.model_stage not in {"legacy", "intensity_ca", "dual_ca"}:
        raise ValueError("Unknown model stage")
    if args.transfer_from and outdir.resolve() == args.transfer_from.resolve().parent:
        raise ValueError("Cross-stage transfer requires a new outdir")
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
    train_names = splits[0][:args.train_limit] if args.train_limit else splits[0]
    val_names = splits[1][:args.val_samples]
    train_data = CelebA(args.image_dir, train_names)
    val_data = CelebA(args.image_dir, val_names)
    microbatches_per_epoch = math.ceil(len(train_data) / args.batch_size)
    steps_per_epoch = math.ceil(microbatches_per_epoch / args.gradient_accumulation)
    effective_batch_size = args.batch_size * args.gradient_accumulation
    schedule = WarmupCosineSchedule(peak_lr=args.lr, min_lr=args.min_lr,
        warmup_epochs=args.warmup_epochs, total_epochs=args.epochs, steps_per_epoch=steps_per_epoch)
    for name in train_names + val_names:
        if not (args.image_dir / name).is_file():
            raise FileNotFoundError(f"Missing selected image: {args.image_dir / name}")
    manifest = dict(partition_file=str(args.partition_file.resolve()),
        partition_sha256=sha256(args.partition_file), image_dir=str(args.image_dir.resolve()),
        official_counts={str(k): len(v) for k, v in splits.items()},
        train_count=len(train_names), val_count=len(val_names),
        physical_microbatch_size=args.batch_size, gradient_accumulation=args.gradient_accumulation,
        effective_batch_size=effective_batch_size,
        train_names_sha256=names_hash(train_names), val_names_sha256=names_hash(val_names),
        val_selection="first sorted official validation filenames", test_used=False,
        objective="full-image RGB MSE plus exact count score-function surrogate and expected-cardinality cost",
        validation_objective="full-image RGB MSE only; deterministic count allocation; fixed masks",
        model_variant=model_variant(args.model_stage, args.fixed_gaussians), model_stage=args.model_stage,
        model_format_version=MODEL_FORMAT_VERSION, reader_config=reader_configuration(args),
        count_distribution="independent cell Poisson counts conditioned on total <= max_gaussians; zero allowed",
        expected_count_semantics="conditioned expectation; raw_expected_count is the unconditioned sum of cell rates",
        reproduction_scope="exploratory third-party CelebA reconstruction, not paper ImageNet reproduction")
    if args.fixed_gaussians is not None:
        manifest.update(fixed_gaussians=args.fixed_gaussians,
            objective="full-image RGB MSE plus multinomial allocation REINFORCE; no count penalty",
            count_distribution="fixed total K; multinomial cell counts with probabilities rates / sum(rates)",
            expected_count_semantics="constant K; raw_expected_count is only unnormalized intensity sum")
    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        diff = subprocess.check_output(["git", "-C", str(ROOT), "diff", "--", "src/gmae.py"], text=True)
    except (OSError, subprocess.CalledProcessError):
        commit, diff = None, ""
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(model_stage=args.model_stage, model_format_version=MODEL_FORMAT_VERSION,
        reader_config=reader_configuration(args), model=MODEL_CONFIG, intensity_model=dict(intensity_grid=list(args.intensity_grid),
        initial_expected_count=args.initial_expected_count, max_gaussians=args.max_gaussians,
        fourier_bands=args.fourier_bands),
        count_estimator="REINFORCE coefficient=1; leave-one-out baseline for batch>1; previous EMA for batch=1",
        upstream_commit=commit, torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda, gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        source_sha256={name: sha256(ROOT / name) for name in SOURCE_FILES},
        optimizer_name="AdamW", optimizer_betas=list(args.optimizer_betas),
        lr_schedule_kind="linear_warmup_cosine", steps_per_epoch=steps_per_epoch,
        microbatches_per_epoch=microbatches_per_epoch,
        physical_microbatch_size=args.batch_size, effective_batch_size=effective_batch_size,
        validation_cadence="epoch_end_only" if args.val_every == 0 else "interval_and_epoch_end",
        accumulation_weighting="microbatch mean times actual images / actual optimizer-group images",
        accumulation_count_baseline="microbatch leave-one-out; previous optimizer-group EMA for singleton; EMA updated once per group",
        lr_schedule_initial=schedule.state_dict(0),
        started_at=utc_now(), resume_guarantee="epoch permutation and RNG restored; CUDA rasterizer bitwise determinism is not guaranteed")
    if args.fixed_gaussians is not None:
        config["intensity_model"]["fixed_gaussians"] = args.fixed_gaussians
        config["count_estimator"] = "allocation-only multinomial REINFORCE coefficient=1; existing baseline unchanged"
    if args.resume:
        old_manifest = json.loads((outdir / "manifest.json").read_text()) if (outdir / "manifest.json").exists() else None
        if old_manifest is not None and old_manifest != manifest:
            differing = sorted(key for key in set(old_manifest) | set(manifest)
                if old_manifest.get(key) != manifest.get(key))
            raise ValueError(f"Resume data/model manifest differs from the original run: {differing}")
    model = build_model(args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
        betas=tuple(args.optimizer_betas), weight_decay=args.weight_decay)
    schedule.apply(optimizer, 0)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda" and args.precision == "fp16")
    epoch, next_batch, step, best_val = 0, 0, 0, math.inf
    baseline_state = dict(value=0., updates=0)
    epoch_best_metric = math.inf
    early_stopping = EpochEarlyStopping(args.early_stop_patience, args.early_stop_min_delta)
    if args.resume or args.continue_from or args.branch_from_best:
        checkpoint_path = args.resume or args.continue_from or args.branch_from_best
        checkpoint, checkpoint_hash = read_checkpoint(checkpoint_path)
        if checkpoint["manifest"] != manifest:
            raise ValueError("Checkpoint data manifest mismatch")
        if checkpoint.get("model_stage") != args.model_stage:
            raise ValueError("Resume stage mismatch; use --transfer-from with a new outdir for cross-stage training")
        if checkpoint.get("model_format_version") != MODEL_FORMAT_VERSION:
            raise ValueError("Resume model format mismatch; use --transfer-from for older legacy weights")
        if checkpoint.get("variant") != model_variant(args.model_stage):
            raise ValueError("Resume checkpoint variant mismatch")
        if args.branch_from_best:
            validate_best_lr_branch(checkpoint, config, manifest)
        elif args.continue_from:
            best_checkpoint, best_checkpoint_hash = read_checkpoint(args.continue_best_from)
            validate_continuation(checkpoint, best_checkpoint, config, manifest)
        else:
            for key in (*RESUME_KEYS, "steps_per_epoch", "lr_schedule_kind"):
                if checkpoint["config"][key] != config[key]:
                    raise ValueError(f"Resume requires unchanged {key}")
            if checkpoint["config"]["source_sha256"] != config["source_sha256"]:
                raise ValueError("Resume source files differ from checkpoint source hashes")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        epoch, next_batch, step, best_val = (checkpoint[k] for k in ("epoch", "next_batch", "step", "best_val"))
        if not args.continue_from and not args.branch_from_best:
            schedule.validate_state(checkpoint["lr_schedule"], step)
        if args.branch_from_best:
            # AdamW.load_state_dict restores the old LR; replace it before any update or snapshot.
            schedule.apply(optimizer, step)
        baseline_state = dict(checkpoint["count_baseline_state"])
        if checkpoint["sampler_state"] != dict(seed=args.seed, epoch=epoch, next_batch=next_batch,
                batch_size=args.batch_size, gradient_accumulation=args.gradient_accumulation,
                effective_batch_size=effective_batch_size,
                train_names_sha256=manifest["train_names_sha256"]):
            raise ValueError("Resume sampler state mismatch")
        if (not 0 <= next_batch < microbatches_per_epoch or
                next_batch % args.gradient_accumulation != 0):
            raise ValueError("Resume requires an optimizer boundary in the physical microbatch sequence")
        lineage = dict(checkpoint["lineage"])
        if args.branch_from_best:
            lineage = dict(initialization="best_checkpoint_half_lr_branch", parent_lineage=lineage,
                parent_checkpoint=str(args.branch_from_best.resolve()), parent_checkpoint_sha256=checkpoint_hash,
                starting_step=step, starting_epoch=epoch, starting_next_batch=next_batch,
                parent_best_val=best_val, inherited_optimizer=True, inherited_rng=True,
                inherited_step=True, inherited_sampler=True, inherited_count_baseline=True,
                inherited_scheduler=False, scheduler_policy="half_constant_lr_same_cumulative_horizon",
                intended_training_change=dict(lr=dict(before=checkpoint["config"]["lr"], after=args.lr),
                    min_lr=dict(before=checkpoint["config"]["min_lr"], after=args.min_lr)),
                early_stopping_reset=True, early_stopping_initial_best=best_val,
                cumulative_epoch_limit=args.epochs,
                remaining_optimizer_updates=args.epochs * steps_per_epoch - step,
                model_stage=args.model_stage, model_format_version=MODEL_FORMAT_VERSION,
                variant=model_variant(args.model_stage), fixed_gaussians=args.fixed_gaussians,
                fixed_query_bank=False, created_at=utc_now())
            if args.val_every != checkpoint["config"]["val_every"]:
                lineage["intended_training_change"]["val_every"] = dict(
                    before=checkpoint["config"]["val_every"], after=args.val_every,
                    policy="epoch_end_only")
            early_stopping = EpochEarlyStopping(args.early_stop_patience, args.early_stop_min_delta,
                initial_best=best_val)
            epoch_best_metric = math.inf
            config["lr_schedule_initial"] = schedule.state_dict(step)
            atomic_json(outdir / "lineage.json", lineage)
        elif args.continue_from:
            lineage = dict(initialization="completed_fixed_lr_continuation",
                parent_checkpoint=str(args.continue_from.resolve()), parent_checkpoint_sha256=checkpoint_hash,
                parent_best_checkpoint=str(args.continue_best_from.resolve()),
                parent_best_checkpoint_sha256=best_checkpoint_hash, parent_lineage=lineage,
                starting_step=step, starting_epoch=epoch, inherited_optimizer=True,
                inherited_rng=True, inherited_step=True, inherited_scheduler="constant_lr_extended_horizon",
                inherited_count_baseline=True, previous_epochs=checkpoint["config"]["epochs"],
                additional_epoch_budget=args.epochs - epoch, model_stage=args.model_stage,
                model_format_version=MODEL_FORMAT_VERSION, variant=model_variant(args.model_stage),
                fixed_query_bank=False, created_at=utc_now())
            if args.allow_count_cost_change:
                lineage.update(count_cost_change_authorized=True,
                    intended_training_change=dict(count_cost=dict(
                        before=checkpoint["config"]["count_cost"], after=args.count_cost)))
            early_stopping = EpochEarlyStopping(args.early_stop_patience, args.early_stop_min_delta,
                initial_best=best_val)
            # Retain the old best even if all continuation epochs are worse.
            save_checkpoint(outdir / "best.pt", best_checkpoint)
            if sha256(args.continue_best_from) != best_checkpoint_hash:
                raise ValueError("Continuation best parent changed during copying")
            del best_checkpoint
            atomic_json(outdir / "lineage.json", lineage)
        else:
            early_stopping = EpochEarlyStopping(args.early_stop_patience, args.early_stop_min_delta,
                state=checkpoint["early_stopping"])
            epoch_best_metric = checkpoint["epoch_best_metric"]
            if epoch_best_metric is None:
                epoch_best_metric = math.inf
            expected_observed_epoch = epoch if epoch > lineage.get("starting_epoch", 0) else None
            if early_stopping.last_epoch != expected_observed_epoch:
                raise ValueError("Resume early-stop epoch state disagrees with sampler epoch")
        restore_rng(checkpoint["rng"])
        if args.resume:
            for old_receipt in ("completion.json", "failure.json"):
                old_path = outdir / old_receipt
                if old_path.exists():
                    os.replace(old_path, outdir / f"{old_path.stem}.before_resume_step_{step}.{time.time_ns()}.json")
        event("resumed" if args.resume else "continued", epoch=epoch, next_batch=next_batch,
            step=step, checkpoint=str(checkpoint_path.resolve()), early_stopping=early_stopping.state_dict())
    else:
        lineage = (warmstart(model, args.init_from, args.model_stage) if args.init_from else
            load_model_initialization(model, args.transfer_from, mode="transfer", target_stage=args.model_stage, target_config=config)
            if args.transfer_from else dict(initialization="random_joint_s12" if args.joint_s12_from_scratch else "random", inherited_optimizer=False,
                inherited_rng=False, inherited_step=False))
        lineage.update(variant=model_variant(args.model_stage), model_stage=args.model_stage,
            model_format_version=MODEL_FORMAT_VERSION, created_at=utc_now(),
            fixed_query_bank=False, starting_step=0, starting_epoch=0)
        atomic_json(outdir / "lineage.json", lineage)
        event("started", parameters=sum(p.numel() for p in model.parameters()), **manifest)
    atomic_json(outdir / "manifest.json", manifest)
    atomic_json(outdir / ("resume_config.json" if args.resume else "config.json"), config)
    (outdir / "source_model.patch").write_text(diff)
    atomic_json(outdir / "train_filenames.json", train_names)
    atomic_json(outdir / "validation_filenames.json", val_names)
    (outdir / "source").mkdir(exist_ok=True)
    for relative in SOURCE_FILES:
        shutil.copy2(ROOT / relative, outdir / "source" / Path(relative).name)
    atomic_json(outdir / "progress.json", dict(status="running", epoch=epoch,
        next_batch=next_batch, step=step, updated_at=utc_now(), pid=os.getpid(),
        resume=str(args.resume.resolve()) if args.resume else None))
    model.train()
    last_val_step = -1
    last_validation = None
    if args.resume or args.continue_from or args.branch_from_best:
        # Keep the parent's recorded score without an extra evaluation on entry.
        # In epoch-only mode this also preserves validation metadata across an
        # interruption before the next complete epoch.
        last_validation = checkpoint.get("last_validation")
        if last_validation is not None:
            last_validation = dict(last_validation)
            last_val_step = last_validation["step"]
    metrics_path = outdir / "metrics.csv"
    metrics_handle = metrics_path.open("a", newline="", buffering=1)
    writer = csv.DictWriter(metrics_handle, fieldnames=["time", "step", "epoch", "batch", "train_mse", "val_mse",
        "learning_rate",
        "objective", "policy_loss", "cardinality_penalty", "expected_count", "raw_expected_count",
        "sampled_count_mean", "sampled_count_min", "sampled_count_max", "intensity_gradient_norm",
        "val_generated_count_mean", "val_generated_count_min", "val_generated_count_max",
        "samples_per_second", "cuda_peak_allocated_mib", "cuda_peak_reserved_mib",
        "intensity_reader_grad_norm", "query_reader_grad_norm", "visible_mse", "masked_mse",
        "physical_microbatch_size", "gradient_accumulation", "effective_batch_size",
        "optimizer_group_samples", "optimizer_group_microbatches"])
    if metrics_path.stat().st_size == 0:
        writer.writeheader()
    start_time = time.monotonic()
    rolling_sum, rolling_count, rolling_time = 0.0, 0, time.monotonic()
    group_microbatches = 0

    def checkpoint_payload():
        if group_microbatches:
            raise RuntimeError("Checkpoints may only be written at complete optimizer boundaries")
        return dict(format_version=2, model_format_version=MODEL_FORMAT_VERSION,
            model_stage=args.model_stage, reader_config=reader_configuration(args),
            variant=model_variant(args.model_stage), lineage=lineage,
            parent_checkpoint_sha256=lineage.get("parent_checkpoint_sha256"),
            sampler_state=dict(seed=args.seed, epoch=epoch, next_batch=next_batch,
                batch_size=args.batch_size, gradient_accumulation=args.gradient_accumulation,
                effective_batch_size=effective_batch_size,
                train_names_sha256=manifest["train_names_sha256"]),
            model=model.state_dict(), optimizer=optimizer.state_dict(),
            scaler=scaler.state_dict(), epoch=epoch, next_batch=next_batch, step=step,
            best_val=best_val, rng=rng_state(), config=config, manifest=manifest,
            saved_at=utc_now(), last_validation=last_validation, count_baseline_state=dict(baseline_state),
            early_stopping=early_stopping.state_dict(),
            epoch_best_metric=epoch_best_metric if math.isfinite(epoch_best_metric) else None,
            lr_schedule=schedule.state_dict(step))

    def checkpoint_now(best=False):
        payload = checkpoint_payload()
        save_checkpoint(outdir / "last.pt", payload)
        if best:
            save_checkpoint(outdir / "best.pt", payload)
        atomic_json(outdir / "progress.json", dict(status="running", epoch=epoch,
            next_batch=next_batch, step=step, best_val=best_val if math.isfinite(best_val) else None,
            last_validation=last_validation, early_stopping=early_stopping.state_dict(), updated_at=utc_now()))

    def validation_now(*, for_patience=True):
        nonlocal best_val, last_val_step, last_validation, epoch_best_metric
        validation = validate(model, val_data, args, outdir, step)
        score = validation["full_image_mse"]
        if not math.isfinite(score):
            raise FloatingPointError("Validation MSE must be finite")
        if for_patience:
            epoch_best_metric = min(epoch_best_metric, score)
        improved = score < best_val
        best_val = min(best_val, score)
        last_val_step = step
        last_validation = dict(step=step, learning_rate=float(optimizer.param_groups[0]["lr"]), **validation)
        event("validation", epoch=epoch, **last_validation)
        writer.writerow(dict(time=utc_now(), step=step, epoch=epoch, batch=next_batch, val_mse=score,
            learning_rate=last_validation["learning_rate"],
            expected_count=validation["expected_count"], val_generated_count_mean=validation["generated_count_mean"],
            val_generated_count_min=validation["generated_count_min"], val_generated_count_max=validation["generated_count_max"],
            visible_mse=validation["visible_mse"], masked_mse=validation["masked_mse"]))
        if improved:
            checkpoint_now(best=True)

    try:
        if args.branch_from_best:
            # Retain the selected parent if every continuation epoch is worse.
            # All inherited weights/states are saved with the new branch's
            # LR, source identity and cadence, so best.pt is also resumable.
            checkpoint_now(best=True)
            event("branched_from_best", epoch=epoch, next_batch=next_batch, step=step,
                best_val=best_val, learning_rate=float(optimizer.param_groups[0]["lr"]),
                validation_cadence=config["validation_cadence"])
        if not args.resume and not args.continue_from and not args.branch_from_best and args.val_every > 0:
            validation_now()
            early_stopping = EpochEarlyStopping(args.early_stop_patience, args.early_stop_min_delta,
                initial_best=best_val)
            epoch_best_metric = math.inf
            checkpoint_now()
            rolling_time = time.monotonic()
        while (epoch < args.epochs and not early_stopping.should_stop and
                (args.max_steps is None or step < args.max_steps)):
            total_batches = microbatches_per_epoch
            loader = make_loader(train_data, args, epoch, next_batch, training=True)
            for images in loader:
                if group_microbatches == 0:
                    learning_rate = schedule.apply(optimizer, step)
                    optimizer.zero_grad(set_to_none=True)
                    group_target_microbatches = min(args.gradient_accumulation, total_batches - next_batch)
                    group_target_samples = min(group_target_microbatches * args.batch_size,
                        len(train_data) - next_batch * args.batch_size)
                    group_samples = 0
                    group_rewards = []
                    group_diagnostics = {}
                    group_objective = 0.0
                    group_visible_mse = group_masked_mse = None
                images = images.to(device, non_blocking=True)
                sample_count = len(images)
                weight = sample_count / group_target_samples
                with autocast(args):
                    auxiliary = model(images, 150.0, 0.15, return_aux=True, count_mode="sample", loss_reduction="mean")
                    loss, diagnostics = count_objective(auxiliary, args, baseline_state)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at step {step}")
                scaler.scale(loss * weight).backward()
                # Retain only detached per-image rewards and scalar diagnostics.
                # Each microbatch graph is released by its own backward call.
                group_rewards.append(auxiliary["reconstruction_loss_per_image"].detach())
                group_objective += float(loss.detach()) * weight
                for name, value in diagnostics.items():
                    value = float(value.detach())
                    if name == "sampled_count_min":
                        group_diagnostics[name] = min(group_diagnostics.get(name, math.inf), value)
                    elif name == "sampled_count_max":
                        group_diagnostics[name] = max(group_diagnostics.get(name, -math.inf), value)
                    else:
                        group_diagnostics[name] = group_diagnostics.get(name, 0.0) + value * weight
                if "visible_mse" in auxiliary:
                    group_visible_mse = (group_visible_mse or 0.0) + float(auxiliary["visible_mse"].detach().float().mean()) * weight
                if "masked_mse" in auxiliary:
                    group_masked_mse = (group_masked_mse or 0.0) + float(auxiliary["masked_mse"].detach().float().mean()) * weight
                group_samples += sample_count
                group_microbatches += 1
                next_batch += 1
                del images, auxiliary, loss, diagnostics
                if group_microbatches < group_target_microbatches:
                    continue
                if group_samples != group_target_samples:
                    raise RuntimeError("Physical microbatch sample count differs from the planned optimizer group")
                scaler.unscale_(optimizer)
                # Infinite max_norm checks finite gradients without changing their scale.
                torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
                intensity_gradients = [parameter.grad.detach().float().norm() for name, parameter in model.named_parameters()
                    if name.startswith("intensity_head.") and parameter.grad is not None]
                intensity_gradient_norm = float(torch.stack(intensity_gradients).norm()) if intensity_gradients else 0.0
                scaler.step(optimizer)
                scaler.update()
                update_baseline(baseline_state, torch.cat(group_rewards), args.baseline_decay)
                completed_group_microbatches = group_microbatches
                group_microbatches = 0
                group_rewards.clear()
                step += 1
                rolling_sum += group_diagnostics["reconstruction_loss"] * group_samples
                rolling_count += group_samples
                if step == 1 or step % args.log_every == 0:
                    elapsed = time.monotonic() - rolling_time
                    fields = dict(step=step, epoch=epoch, batch=next_batch,
                        physical_microbatch_size=args.batch_size, gradient_accumulation=args.gradient_accumulation,
                        effective_batch_size=effective_batch_size, optimizer_group_samples=group_samples,
                        optimizer_group_microbatches=completed_group_microbatches,
                        learning_rate=learning_rate,
                        train_mse=rolling_sum / rolling_count,
                        samples_per_second=rolling_count / max(elapsed, 1e-9),
                        objective=group_objective,
                        intensity_gradient_norm=float(intensity_gradient_norm),
                        intensity_reader_grad_norm=parameter_gradient_norm(model, "intensity_reader.") if args.model_stage != "legacy" else None,
                        query_reader_grad_norm=parameter_gradient_norm(model, "query_reader.") if args.model_stage == "dual_ca" else None,
                        visible_mse=group_visible_mse, masked_mse=group_masked_mse,
                        cuda_peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == "cuda" else 0,
                        cuda_peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2 ** 20 if device.type == "cuda" else 0,
                        **{name: value for name, value in group_diagnostics.items() if name != "reconstruction_loss"})
                    event("train", **fields)
                    writer.writerow(dict(time=utc_now(), **fields))
                    rolling_sum, rolling_count, rolling_time = 0.0, 0, time.monotonic()
                if next_batch == total_batches:
                    epoch += 1
                    next_batch = 0
                    validation_now()
                    early_stopping.observe(epoch_best_metric, epoch)
                    event("early_stop_epoch", epoch=epoch, step=step,
                        epoch_best_metric=epoch_best_metric, **early_stopping.state_dict())
                    epoch_best_metric = math.inf
                    checkpoint_now()
                    event("epoch_completed", epoch=epoch, step=step)
                    break
                if args.val_every > 0 and step % args.val_every == 0:
                    validation_now()
                    rolling_time = time.monotonic()
                if step % args.save_every == 0:
                    checkpoint_now()
                if args.max_steps is not None and step >= args.max_steps:
                    break
            del loader
        if args.val_every > 0 and last_val_step != step:
            # An operator's bounded probe may stop between scheduled checks.
            # Such diagnostic validation must not alter epoch patience on resume.
            validation_now(for_patience=False)
        checkpoint_now()
        receipt = dict(status="completed", model_stage=args.model_stage, model_format_version=MODEL_FORMAT_VERSION,
            variant=model_variant(args.model_stage, args.fixed_gaussians), finished_at=utc_now(), step=step,
            full_epochs_completed=epoch, next_batch=next_batch, requested_epochs=args.epochs,
            early_stopped=early_stopping.should_stop, early_stopping=early_stopping.state_dict(),
            termination_reason=("early_stopping" if early_stopping.should_stop else
                "bounded_probe" if args.max_steps or args.train_limit else "max_epochs"),
            starting_epoch=lineage.get("starting_epoch", 0),
            newly_completed_epochs=epoch - lineage.get("starting_epoch", 0),
            physical_microbatch_size=args.batch_size, gradient_accumulation=args.gradient_accumulation,
            effective_batch_size=effective_batch_size,
            max_steps=args.max_steps, train_limit=args.train_limit,
            execution_kind="bounded_training_probe" if args.max_steps or args.train_limit else "full_selected_training",
            duration_seconds=time.monotonic() - start_time,
            best_val_mse=best_val if math.isfinite(best_val) else None,
            lr_schedule=schedule.state_dict(step), optimizer_betas=list(args.optimizer_betas),
            last_validation=last_validation, validation_is_subset=len(val_data) < 19867,
            fixed_query_bank=False, fixed_gaussians=args.fixed_gaussians,
            count_distribution=manifest["count_distribution"],
            count_baseline_state=dict(baseline_state),
            test_used=False, upstream_commit=commit,
            checkpoint=str((outdir / "last.pt").resolve()),
            checkpoint_sha256=sha256(outdir / "last.pt"), source_sha256=config["source_sha256"])
        atomic_json(outdir / "completion.json", receipt)
        atomic_json(outdir / "progress.json", receipt)
        event("completed", **receipt)
    except BaseException as error:
        # last.pt remains the most recent complete atomic checkpoint.
        failure = dict(status="failed", time=utc_now(), error_type=type(error).__name__,
            error=str(error), traceback=traceback.format_exc(), epoch=epoch, next_batch=next_batch,
            step=step, recover_from="last.pt if present")
        atomic_json(outdir / "failure.json", failure)
        atomic_json(outdir / "progress.json", failure)
        event("failed", **failure)
        raise
    finally:
        metrics_handle.close()


def main():
    args = arguments()
    outdir = args.outdir.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "visualizations").mkdir(exist_ok=True)
    lock = (outdir / ".run.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Another process owns this run directory: {outdir}")
    if not args.resume and (outdir / "config.json").exists():
        raise SystemExit(f"Existing run directory; use --resume or a new --outdir: {outdir}")
    lock.seek(0)
    lock.truncate()
    lock.write(f"pid={os.getpid()} started={utc_now()}\n")
    lock.flush()
    with (outdir / "events.jsonl").open("a", buffering=1) as handle:
        def event(kind, **fields):
            record = dict(event=kind, logged_at=utc_now(), **fields)
            line = json.dumps(record, sort_keys=True, allow_nan=False)
            handle.write(line + "\n")
            print(line, flush=True)
        try:
            train(args, outdir, event)
        except BaseException as error:
            if not (outdir / "failure.json").exists():
                failure = dict(status="failed", time=utc_now(), error_type=type(error).__name__,
                    error=str(error), traceback=traceback.format_exc())
                atomic_json(outdir / "failure.json", failure)
                atomic_json(outdir / "progress.json", failure)
            raise
    lock.close()


if __name__ == "__main__":
    main()
