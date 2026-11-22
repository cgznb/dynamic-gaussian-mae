#!/usr/bin/env python3
"""Train a reconstruction-gain predictor with a frozen S2 Gaussian MAE.

The target is passed only to the supervision/evaluation code. The predictor
and controller receive visible context, placement and reconstruction only.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.gain_controller import (APPEND_ACTION_VERSION, GainConfig, append_cell_block,
    build_base_state, predict_with_gain)
from src.gain_predictor import ReconstructionGainPredictor
from src.spatial_gmae import SpatialIntensityGMAE
from training.gain_supervision import supervise_candidates
from training.checkpoint_loading import MODEL_FORMAT_VERSION, read_checkpoint, sha256
from training.early_stopping import EpochEarlyStopping
from training.train_dynamic import (CelebA, WarmupCosineSchedule, atomic_json,
    make_loader, names_hash, parse_partitions, restore_rng, rng_state, save_checkpoint, utc_now)

SOURCE_FILES = ("src/gmae.py", "src/intensity_gmae.py", "src/spatial_reader.py",
    "src/spatial_gmae.py", "src/gain_predictor.py", "src/gain_controller.py",
    "training/gain_supervision.py", "training/checkpoint_loading.py",
    "training/train_dynamic.py", "training/train_gain.py", "training/early_stopping.py",
    "repro/paper_schedule.py")
ACTION_VERSION = APPEND_ACTION_VERSION
VARIANT = "frozen_s2_reconstruction_gain_v1"
RESUME_KEYS = ("batch_size", "seed", "val_seed", "precision", "teacher_precision", "lr",
    "weight_decay", "optimizer_betas", "epochs", "warmup_epochs", "min_lr", "val_samples",
    "val_every", "gain_scale_pilot_images", "gain_config", "source_sha256", "steps_per_epoch",
    "teacher_checkpoint_sha256", "action_version", "teacher_numeric_policy", "device",
    "early_stop_patience", "early_stop_min_delta")


def load_teacher(path, device="cpu"):
    # Labels and deployed decisions share the same full FP32 numeric policy.
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    checkpoint, fingerprint = read_checkpoint(path)
    if checkpoint.get("model_stage") != "dual_ca" or checkpoint.get("model_format_version") != MODEL_FORMAT_VERSION:
        raise ValueError("Gain training requires a complete S2 dual_ca checkpoint of the current model format")
    config = checkpoint.get("config", {})
    for key in ("model", "intensity_model", "reader_config"):
        if key not in config:
            raise ValueError(f"Teacher checkpoint lacks {key} configuration")
    reader = config["reader_config"]
    model = SpatialIntensityGMAE(**config["model"], **config["intensity_model"], model_stage="dual_ca",
        reader_heads=reader["heads"], reader_depth=reader["depth"],
        reader_chunk_size=reader["query_chunk_size"], reader_dropout=reader["dropout"],
        reader_ffn_ratio=reader["ffn_ratio"])
    model.load_state_dict(checkpoint["model"], strict=True)
    for key, value in model.reader_config.items():
        if reader.get(key) != value:
            raise ValueError(f"Teacher reader configuration mismatch: {key}")
    model.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    return model, config, fingerprint


def teacher_fingerprint(teacher):
    digest = hashlib.sha256()
    for key, value in teacher.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def check_frozen(teacher):
    if teacher.training or any(p.requires_grad or p.grad is not None for p in teacher.parameters()):
        raise RuntimeError("The S2 teacher must remain eval(), frozen and gradient-free")


def fixed_random_seed(seed, device):
    """Restore both CPU and selected-device randomness after validation/pilot."""
    device = torch.device(device)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    return torch.random.fork_rng(devices=devices)


def seed_local_torch(seed, device):
    torch.random.default_generator.manual_seed(seed)
    if torch.device(device).type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)


def sample_candidates(placement, cells, count, block_size, capacity, generator):
    """Uniform samples without replacement; -1 means no probe at capacity."""
    count = min(count, cells)
    selected = torch.full((len(placement.totals), count), -1, dtype=torch.long)
    for b, total in enumerate(placement.totals.tolist()):
        if total + block_size <= capacity:
            selected[b] = torch.randperm(cells, generator=generator)[:count]
    return selected.to(placement.positions.device)


@torch.no_grad()
def prefix_state(context, teacher, predictor, config, generator, depth, *, uniform_only=False):
    placement, reconstruction, rates, cell_features, expected = build_base_state(context, teacher)
    cells = math.prod(teacher.intensity_grid)
    for _ in range(depth):
        eligible = placement.totals + config.block_size <= teacher.max_gaussians
        if not eligible.any():
            break
        uniform = torch.randint(cells, (len(eligible),), generator=generator).to(eligible.device)
        if uniform_only:
            chosen = uniform
        else:
            predicted = predictor(context, reconstruction, placement, cell_features).argmax(-1)
            explore = (torch.rand(len(eligible), generator=generator) < config.exploration_prob).to(eligible.device)
            chosen = torch.where(explore, uniform, predicted)
        chosen = chosen.masked_fill(~eligible, -1)
        placement = append_cell_block(placement, chosen, config.block_size, intensity_grid=teacher.intensity_grid)
        reconstruction = teacher.decode_and_render(context, placement).reconstructions
    return placement, reconstruction, rates, cell_features, expected


@torch.no_grad()
def estimate_gain_scale(teacher, predictor, dataset, names, args, config):
    """Train-only, fixed-mask pilot with its own RNG and persisted identifiers."""
    generator = torch.Generator().manual_seed(args.seed + 900001)
    records, square_sum, count = [], 0.0, 0
    pilot_args = argparse.Namespace(**vars(args))
    pilot_args.batch_size = min(args.batch_size, len(dataset))
    offset = 0
    with fixed_random_seed(args.seed + 900000, args.device):
        seed_local_torch(args.seed + 900000, args.device)
        for images in make_loader(dataset, pilot_args):
            images = images.to(args.device)
            context = teacher.encode_visible(images)
            placement, reconstruction, _, _, _ = build_base_state(context, teacher)
            selected = sample_candidates(placement, math.prod(teacher.intensity_grid),
                config.candidates_per_state, config.block_size, teacher.max_gaussians, generator)
            labels, valid = supervise_candidates(context, teacher, placement, reconstruction,
                images, selected, config.block_size, intensity_grid=teacher.intensity_grid)
            values = labels[valid].double()
            square_sum += float(values.square().sum())
            count += values.numel()
            for b in range(len(images)):
                records.append(dict(image=names[offset + b], visible_indices=context.visible_indices[b].cpu().tolist(),
                    candidate_cells=selected[b].cpu().tolist(), valid=valid[b].cpu().tolist(),
                    gains=labels[b].cpu().tolist()))
            offset += len(images)
    if not count:
        raise ValueError("Gain-scale pilot has no valid candidates; teacher base counts leave no action capacity")
    scale = max(math.sqrt(square_sum / count), 1e-6)
    return scale, dict(split="training", images=names, mask_seed=args.seed + 900000,
        candidate_seed=args.seed + 900001, action_version=ACTION_VERSION,
        gain_config=asdict(config), teacher_precision="fp32", samples=records,
        label_count=count, gain_scale=scale, estimator="max(sqrt(mean(delta**2)),1e-6); no centering")


def _tensor_mean(values):
    return float(torch.cat(values).float().mean()) if values else None


@torch.no_grad()
def evaluate(teacher, predictor, dataset, args, config, *, outdir=None, step=0):
    """Fixed open-loop probes and target-free closed-loop decisions on validation."""
    check_frozen(teacher)
    previous_training = predictor.training
    predictor.eval()
    generator = torch.Generator().manual_seed(args.val_seed + 1)
    totals = dict(base_mse=0., final_mse=0., base_count=0., added_count=0., final_count=0., objective=0.)
    squared_gain_error, label_count, image_count = 0., 0, 0
    labels_all, chosen_predicted, chosen_actual = [], [], []
    stop_counts = {key: 0 for key in ("predicted_gain", "capacity", "max_rounds")}
    start = time.monotonic()
    if torch.device(args.device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(args.device)
    with fixed_random_seed(args.val_seed, args.device):
        seed_local_torch(args.val_seed, args.device)
        for batch_index, images in enumerate(make_loader(dataset, args)):
            images = images.to(args.device)
            context = teacher.encode_visible(images)
            depth = batch_index % max(config.max_rounds, 1)
            placement, reconstruction, _, cell_features, _ = prefix_state(context, teacher, predictor,
                config, generator, depth, uniform_only=True)
            selected = sample_candidates(placement, math.prod(teacher.intensity_grid),
                config.candidates_per_state, config.block_size, teacher.max_gaussians, generator)
            labels, valid = supervise_candidates(context, teacher, placement, reconstruction,
                images, selected, config.block_size, intensity_grid=teacher.intensity_grid)
            normalized = predictor(context, reconstruction, placement, cell_features)
            probed = normalized.gather(1, selected.clamp_min(0))
            squared_gain_error += float(((probed - labels / predictor.gain_scale).square())[valid].sum())
            label_count += int(valid.sum())
            if valid.any():
                labels_all.append(labels[valid].cpu())
            result = predict_with_gain(context, teacher, predictor, config)
            base_mse = (result.base_reconstructions - images).square().mean((1, 2, 3))
            final_mse = (result.reconstructions - images).square().mean((1, 2, 3))
            totals["base_mse"] += float(base_mse.sum())
            totals["final_mse"] += float(final_mse.sum())
            totals["base_count"] += float(result.base_count.sum())
            totals["added_count"] += float(result.added_count.sum())
            totals["final_count"] += float(result.final_count.sum())
            totals["objective"] += float((final_mse + config.count_cost * result.final_count / config.reference_budget).sum())
            for reason in result.stop_reason:
                stop_counts[reason] += 1
            # Replay only the already selected actions for after-the-fact GT
            # diagnostics. These losses never enter the inference controller.
            replay_placement, replay_image, _, _, _ = build_base_state(context, teacher)
            actual_by_round = torch.zeros_like(result.selected_predicted_gains)
            for r in range(result.selected_cells.shape[1]):
                chosen = result.selected_cells[:, r]
                active = chosen >= 0
                if not active.any():
                    continue
                new_placement = append_cell_block(replay_placement, chosen, config.block_size,
                    intensity_grid=teacher.intensity_grid)
                new_image = teacher.decode_and_render(context, new_placement).reconstructions
                actual = ((replay_image - images).square() - (new_image - images).square()).mean((1, 2, 3))
                actual_by_round[:, r] = actual
                chosen_actual.append(actual[active].cpu())
                chosen_predicted.append(result.selected_predicted_gains[:, r][active].cpu())
                replay_placement, replay_image = new_placement, new_image
            if outdir is not None and batch_index == 0:
                save_gain_visualization(Path(outdir), images, context, result, actual_by_round, step,
                    current_reconstruction=reconstruction,
                    current_gain_map=normalized * predictor.gain_scale,
                    intensity_grid=teacher.intensity_grid)
            image_count += len(images)
    if previous_training:
        predictor.train()
    check_frozen(teacher)
    labels_tensor = torch.cat(labels_all) if labels_all else torch.empty(0)
    seconds = time.monotonic() - start
    return dict(**{key: value / image_count for key, value in totals.items()},
        gain_loss=squared_gain_error / label_count if label_count else None,
        gain_scale=float(predictor.gain_scale), label_mean=float(labels_tensor.mean()) if label_count else None,
        label_std=float(labels_tensor.std(unbiased=False)) if label_count else None,
        positive_gain_fraction=float((labels_tensor > 0).float().mean()) if label_count else None,
        selected_predicted_gain=_tensor_mean(chosen_predicted), selected_actual_gain=_tensor_mean(chosen_actual),
        stop_reason_fractions={key: value / image_count for key, value in stop_counts.items()},
        samples=image_count, probed_labels=label_count, seconds=seconds,
        samples_per_second=image_count / max(seconds, 1e-9), teacher_frozen=True,
        cuda_peak_allocated_mib=torch.cuda.max_memory_allocated(args.device) / 2**20 if torch.device(args.device).type == "cuda" else 0.,
        diagnostics="actual selected gains are evaluated after target-free decisions; extra replay decoding cost included")


def save_gain_visualization(outdir, images, context, result, actual_by_round, step, *,
        current_reconstruction, current_gain_map, intensity_grid):
    """Save compact reconstruction and action diagnostics, separately from inputs."""
    from PIL import Image
    outdir.mkdir(parents=True, exist_ok=True)
    height, width = images.shape[-2:]
    count = min(4, len(images))
    canvas = Image.new("RGB", (7 * width, count * height))
    for row in range(count):
        for column, batch in enumerate((context.visible_rgb, result.base_reconstructions,
                current_reconstruction, result.reconstructions, images)):
            array = batch[row].detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
            canvas.paste(Image.fromarray((array * 255).round().astype(np.uint8)), (column * width, row * height))
        rates = result.rates[row].detach().float().cpu().reshape(*intensity_grid).numpy()
        scaled = rates / max(float(rates.max()), 1e-12)
        intensity_rgb = np.stack((scaled, np.sqrt(scaled), 1 - scaled), -1)
        gains = current_gain_map[row].detach().float().cpu().reshape(*intensity_grid).numpy()
        signed = gains / max(float(np.abs(gains).max()), 1e-12)
        gain_rgb = np.stack((np.maximum(signed, 0), 1 - np.abs(signed), np.maximum(-signed, 0)), -1)
        for column, values in ((5, intensity_rgb), (6, gain_rgb)):
            heatmap = Image.fromarray((values * 255).round().astype(np.uint8)).resize((width, height), Image.Resampling.NEAREST)
            canvas.paste(heatmap, (column * width, row * height))
    canvas.save(outdir / f"step_{step:08d}.png")
    atomic_json(outdir / f"step_{step:08d}.json", dict(
        columns=["visible_rgb", "base_reconstruction", "current_fixed_probe_state_reconstruction",
            "final_controller_reconstruction", "target_evaluation_diagnostic", "intensity_map", "predicted_gain_map"],
        intensity=result.rates.cpu().tolist(), selected_cells=result.selected_cells.cpu().tolist(),
        current_predicted_gain_map=current_gain_map.cpu().reshape(len(images), *intensity_grid).tolist(),
        gain_map_colors="red=positive, blue=negative, green=zero; display normalized per image only",
        selected_predicted_gains=result.selected_predicted_gains.cpu().tolist(),
        selected_actual_gains_evaluation_diagnostic=actual_by_round.cpu().tolist(),
        base_count=result.base_count.cpu().tolist(), added_count=result.added_count.cpu().tolist(),
        final_count=result.final_count.cpu().tolist(), stop_reason=result.stop_reason))


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("image-dir", "partition-file", "outdir", "teacher-checkpoint"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=["fp32"], default="fp32")
    parser.add_argument("--teacher-precision", choices=["fp32"], default="fp32")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--warmup-epochs", type=float, default=2.)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--min-lr", type=float, default=0.)
    parser.add_argument("--early-stop-patience", type=int, default=0,
        help="Stop after this many completed epochs without validation-objective improvement; 0 disables")
    parser.add_argument("--early-stop-min-delta", type=float, default=0.)
    parser.add_argument("--weight-decay", type=float, default=.05)
    parser.add_argument("--optimizer-betas", nargs=2, type=float, default=[.9, .95])
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--val-seed", type=int, default=1044)
    parser.add_argument("--val-samples", type=int, default=256)
    parser.add_argument("--val-every", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--memory-fraction", type=float, default=.75)
    parser.add_argument("--gain-block-size", type=int, default=8)
    parser.add_argument("--gain-max-rounds", type=int, default=4)
    parser.add_argument("--gain-candidates-per-state", type=int, default=4)
    parser.add_argument("--gain-exploration-prob", type=float, default=.5)
    parser.add_argument("--gain-scale-pilot-images", type=int, default=256)
    parser.add_argument("--count-cost", type=float, default=None, help="Default: parent S2 value; override is recorded")
    parser.add_argument("--reference-budget", type=float, default=None, help="Default: parent S2 value; override is recorded")
    args = parser.parse_args(argv)
    if args.early_stop_patience < 0:
        parser.error("early-stop-patience must be nonnegative")
    if not math.isfinite(args.early_stop_min_delta) or args.early_stop_min_delta < 0:
        parser.error("early-stop-min-delta must be finite nonnegative")
    for key in ("epochs", "batch_size", "threads", "val_samples", "val_every", "save_every", "log_every",
                "gain_block_size", "gain_max_rounds", "gain_candidates_per_state", "gain_scale_pilot_images"):
        if getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if args.workers < 0 or not math.isfinite(args.memory_fraction) or not 0 < args.memory_fraction <= 1:
        parser.error("workers must be nonnegative; memory fraction must be in (0,1]")
    for key in ("train_limit", "max_steps"):
        if getattr(args, key) is not None and getattr(args, key) < 1:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if not math.isfinite(args.gain_exploration_prob) or not 0 <= args.gain_exploration_prob <= 1:
        parser.error("gain exploration probability must be in [0,1]")
    if not math.isfinite(args.lr) or args.lr <= 0 or not math.isfinite(args.min_lr) or not 0 <= args.min_lr <= args.lr:
        parser.error("Require finite lr>0 and 0<=min-lr<=lr")
    if not math.isfinite(args.warmup_epochs) or not 0 <= args.warmup_epochs < args.epochs:
        parser.error("warmup epochs must be in [0,epochs)")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0 or any(not math.isfinite(v) or not 0 <= v < 1 for v in args.optimizer_betas):
        parser.error("weight decay must be nonnegative; Adam betas must be in [0,1)")
    if args.count_cost is not None and (not math.isfinite(args.count_cost) or args.count_cost < 0):
        parser.error("count cost must be finite nonnegative")
    if args.reference_budget is not None and (not math.isfinite(args.reference_budget) or args.reference_budget <= 0):
        parser.error("reference budget must be finite positive")
    return args


def train(args, outdir, event):
    outdir = Path(outdir)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    teacher, teacher_config, teacher_hash = load_teacher(args.teacher_checkpoint, device)
    initial_teacher_hash = teacher_fingerprint(teacher)
    if outdir.resolve() == args.teacher_checkpoint.resolve().parent:
        raise ValueError("Gain training requires a new outdir, separate from its S2 teacher")
    cost = teacher_config["count_cost"] if args.count_cost is None else args.count_cost
    budget = teacher_config["reference_budget"] if args.reference_budget is None else args.reference_budget
    gain_config = GainConfig(block_size=args.gain_block_size, max_rounds=args.gain_max_rounds,
        candidates_per_state=args.gain_candidates_per_state, exploration_prob=args.gain_exploration_prob,
        count_cost=cost, reference_budget=budget)
    if gain_config.block_size > teacher.max_gaussians or teacher.max_gaussians <= 0:
        raise ValueError("Gain action block must fit within positive teacher max_gaussians")
    predictor = ReconstructionGainPredictor(dim=teacher.decoder_dim, intensity_grid=teacher.intensity_grid,
        max_gaussians=teacher.max_gaussians, fourier_bands=teacher.fourier_bands,
        heads=teacher_config["reader_config"]["heads"]).to(device)
    predictor.trained_block_size = gain_config.block_size
    splits = parse_partitions(args.partition_file)
    train_names = splits[0][:args.train_limit] if args.train_limit else splits[0]
    val_names = splits[1][:args.val_samples]
    if not train_names or not val_names:
        raise ValueError("Training and validation subsets must be nonempty")
    for name in train_names + val_names:
        if not (args.image_dir / name).is_file():
            raise FileNotFoundError(args.image_dir / name)
    train_data, val_data = CelebA(args.image_dir, train_names), CelebA(args.image_dir, val_names)
    steps_per_epoch = math.ceil(len(train_data) / args.batch_size)
    schedule = WarmupCosineSchedule(args.lr, args.min_lr, args.warmup_epochs, args.epochs, steps_per_epoch)
    optimizer = torch.optim.AdamW(predictor.parameters(), lr=args.lr, betas=tuple(args.optimizer_betas), weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    manifest = dict(partition_file=str(args.partition_file.resolve()), partition_sha256=sha256(args.partition_file),
        image_dir=str(args.image_dir.resolve()), official_counts={str(k): len(v) for k, v in splits.items()},
        train_names_sha256=names_hash(train_names), val_names_sha256=names_hash(val_names),
        train_count=len(train_names), val_count=len(val_names), test_used=False,
        teacher_checkpoint_sha256=teacher_hash, teacher_stage="dual_ca", teacher_precision="fp32",
        gain_config=asdict(gain_config), action_version=ACTION_VERSION)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(gain_config=asdict(gain_config), action_version=ACTION_VERSION,
        model_stage="gain", model_format_version=MODEL_FORMAT_VERSION,
        teacher_numeric_policy="fp32_no_autocast_no_tf32",
        teacher_checkpoint_sha256=teacher_hash, teacher_config=teacher_config, steps_per_epoch=steps_per_epoch,
        source_sha256={name: sha256(ROOT / name) for name in SOURCE_FILES}, started_at=utc_now())
    epoch = next_batch = step = batches_seen = skipped_batches = 0
    last_validation = None
    last_validation_step = -1
    epoch_best_metric = None
    best_metric = math.inf
    early_stopping = EpochEarlyStopping(args.early_stop_patience, args.early_stop_min_delta)
    generator = torch.Generator().manual_seed(args.seed + 700001)
    if args.resume:
        checkpoint, _ = read_checkpoint(args.resume)
        if checkpoint.get("variant") != VARIANT or checkpoint.get("model_stage") != "gain":
            raise ValueError("--resume requires a gain checkpoint")
        if checkpoint.get("model_format_version") != MODEL_FORMAT_VERSION:
            raise ValueError("Gain checkpoint model format mismatch")
        if checkpoint.get("action_version") != ACTION_VERSION:
            raise ValueError("Gain checkpoint action definition mismatch")
        if checkpoint.get("teacher_state_sha256") != initial_teacher_hash:
            raise ValueError("Gain checkpoint teacher parameter state mismatch")
        if checkpoint["manifest"] != manifest:
            raise ValueError("Gain resume manifest/teacher/action mismatch")
        for key in RESUME_KEYS:
            if checkpoint["config"][key] != config[key]:
                raise ValueError(f"Gain resume requires unchanged {key}")
        predictor.load_state_dict(checkpoint["gain_predictor"], strict=True)
        if float(predictor.gain_scale) != checkpoint["gain_scale"]:
            raise ValueError("Checkpoint gain scale metadata disagrees with predictor state")
        if not math.isfinite(float(predictor.gain_scale)) or float(predictor.gain_scale) <= 0:
            raise ValueError("Gain scale must be finite and positive")
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        epoch, next_batch, step, batches_seen, skipped_batches, best_metric = (checkpoint[key] for key in
            ("epoch", "next_batch", "step", "batches_seen", "skipped_batches", "best_metric"))
        if checkpoint["sampler_state"] != dict(epoch=epoch, next_batch=next_batch, seed=args.seed,
                batch_size=args.batch_size, train_names_sha256=manifest["train_names_sha256"]):
            raise ValueError("Gain resume sampler state mismatch")
        schedule.validate_state(checkpoint["lr_schedule"], step)
        generator.set_state(checkpoint["rollout_rng_state"])
        pilot_manifest = checkpoint["pilot_manifest"]
        last_validation = checkpoint["last_validation"]
        last_validation_step = checkpoint["last_validation_step"]
        epoch_best_metric = checkpoint["epoch_best_metric"]
        early_stopping = EpochEarlyStopping(args.early_stop_patience, args.early_stop_min_delta,
            state=checkpoint["early_stopping"])
        if (early_stopping.last_epoch or 0) != epoch:
            raise ValueError("Gain resume early-stopping epoch mismatch")
        if (not isinstance(last_validation_step, int) or
                not 0 <= last_validation_step <= step):
            raise ValueError("Gain resume last-validation step mismatch")
        if epoch_best_metric is not None and not math.isfinite(epoch_best_metric):
            raise ValueError("Gain resume epoch metric must be finite or None")
        if next_batch == 0 and epoch_best_metric is not None:
            raise ValueError("Gain resume epoch metric must be reset at epoch boundaries")
        restore_rng(checkpoint["rng"])
        event("resumed", step=step, epoch=epoch, next_batch=next_batch, gain_scale=float(predictor.gain_scale))
    else:
        pilot_names = train_names[:args.gain_scale_pilot_images]
        scale, pilot_manifest = estimate_gain_scale(teacher, predictor, CelebA(args.image_dir, pilot_names),
            pilot_names, args, gain_config)
        predictor.gain_scale.fill_(scale)
        event("gain_scale_estimated", gain_scale=float(predictor.gain_scale), training_images=len(pilot_names))
    atomic_json(outdir / "pilot_manifest.json", pilot_manifest)
    atomic_json(outdir / "manifest.json", manifest)
    atomic_json(outdir / ("resume_config.json" if args.resume else "config.json"), config)
    atomic_json(outdir / "train_filenames.json", train_names)
    atomic_json(outdir / "validation_filenames.json", val_names)
    source_dir = outdir / "source"
    source_dir.mkdir(exist_ok=True)
    for name in SOURCE_FILES:
        shutil.copy2(ROOT / name, source_dir / Path(name).name)
    if args.resume:
        for name in ("completion.json", "failure.json"):
            path = outdir / name
            if path.exists():
                os.replace(path, outdir / f"{path.stem}.before_resume_step_{step}.{time.time_ns()}.json")
    predictor.train()
    start = time.monotonic()

    def payload():
        return dict(format_version=1, variant=VARIANT, model_stage="gain", model_format_version=MODEL_FORMAT_VERSION,
            gain_predictor=predictor.state_dict(), predictor_config=predictor.configuration(),
            optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), lr_schedule=schedule.state_dict(step),
            gain_scale=float(predictor.gain_scale), gain_config=asdict(gain_config), action_version=ACTION_VERSION,
            teacher_checkpoint_sha256=teacher_hash, teacher_config=teacher_config,
            teacher_state_sha256=initial_teacher_hash, epoch=epoch, next_batch=next_batch, step=step,
            batches_seen=batches_seen, skipped_batches=skipped_batches, best_metric=best_metric,
            rng=rng_state(), rollout_rng_state=generator.get_state(), config=config, manifest=manifest,
            pilot_manifest=pilot_manifest, last_validation=last_validation,
            last_validation_step=last_validation_step, early_stopping=early_stopping.state_dict(),
            epoch_best_metric=epoch_best_metric,
            sampler_state=dict(epoch=epoch, next_batch=next_batch, seed=args.seed,
                batch_size=args.batch_size, train_names_sha256=manifest["train_names_sha256"]), saved_at=utc_now())

    def save(best=False):
        state = payload()
        save_checkpoint(outdir / "last.pt", state)
        if best:
            save_checkpoint(outdir / "best.pt", state)
        atomic_json(outdir / "progress.json", dict(status="running", model_stage="gain", step=step,
            epoch=epoch, next_batch=next_batch, skipped_batches=skipped_batches, gain_scale=float(predictor.gain_scale),
            best_metric=best_metric if math.isfinite(best_metric) else None, last_validation=last_validation,
            early_stopping=early_stopping.state_dict(), epoch_best_metric=epoch_best_metric,
            updated_at=utc_now()))

    def validate_now(*, baseline=False, completed_epoch=False, track_epoch=True):
        nonlocal best_metric, last_validation, last_validation_step, epoch_best_metric, early_stopping
        last_validation = evaluate(teacher, predictor, val_data, args, gain_config,
            outdir=outdir / "visualizations", step=step)
        metric = float(last_validation["objective"])
        if not math.isfinite(metric):
            raise FloatingPointError("Non-finite gain validation objective")
        improved = metric < best_metric
        best_metric = min(best_metric, metric)
        last_validation_step = step
        if baseline:
            # Step zero establishes a comparator, never a bad training epoch.
            early_stopping = EpochEarlyStopping(args.early_stop_patience, args.early_stop_min_delta,
                initial_best=best_metric)
        elif track_epoch:
            epoch_best_metric = metric if epoch_best_metric is None else min(epoch_best_metric, metric)
        if completed_epoch:
            early_stopping.observe(epoch_best_metric, epoch)
            epoch_best_metric = None
            event("early_stopping_epoch", step=step, epoch=epoch,
                monitor="validation objective: final_mse + count_cost * final_count / reference_budget",
                **early_stopping.state_dict())
        event("validation", step=step, epoch=epoch, **last_validation)
        check_frozen(teacher)
        if teacher_fingerprint(teacher) != initial_teacher_hash:
            raise RuntimeError("Teacher state changed during gain training")
        save(best=improved)

    if not args.resume:
        validate_now(baseline=True)
    while (epoch < args.epochs and not early_stopping.should_stop
            and (args.max_steps is None or step < args.max_steps)):
        for images in make_loader(train_data, args, epoch, next_batch, training=True):
            images = images.to(device)
            batch_start = time.monotonic()
            with torch.no_grad():
                context = teacher.encode_visible(images)
                depth = int(torch.randint(gain_config.max_rounds, (1,), generator=generator))
                placement, reconstruction, _, cell_features, _ = prefix_state(context, teacher, predictor,
                    gain_config, generator, depth)
                selected = sample_candidates(placement, math.prod(teacher.intensity_grid),
                    gain_config.candidates_per_state, gain_config.block_size, teacher.max_gaussians, generator)
                labels, valid = supervise_candidates(context, teacher, placement, reconstruction,
                    images, selected, gain_config.block_size, intensity_grid=teacher.intensity_grid)
            optimizer.zero_grad(set_to_none=True)
            next_batch += 1
            batches_seen += 1
            if valid.any():
                normalized = predictor(context, reconstruction, placement, cell_features)
                selected_output = normalized.gather(1, selected.clamp_min(0))
                loss = (selected_output - labels / predictor.gain_scale).square()[valid].mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite gain loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(predictor.parameters(), float("inf"), error_if_nonfinite=True)
                learning_rate = schedule.apply(optimizer, step)
                optimizer.step()
                step += 1
                if step == 1 or step % args.log_every == 0:
                    values = labels[valid]
                    event("train", step=step, epoch=epoch, batch=next_batch, rollout_depth=depth,
                        gain_loss=float(loss.detach()), gain_scale=float(predictor.gain_scale),
                        label_mean=float(values.mean()), label_std=float(values.std(unbiased=False)),
                        positive_gain_fraction=float((values > 0).float().mean()),
                        predicted_selected_gain=float((selected_output[valid].detach() * predictor.gain_scale).mean()),
                        learning_rate=learning_rate, seconds=time.monotonic() - batch_start,
                        samples_per_second=len(images) / max(time.monotonic() - batch_start, 1e-9), teacher_frozen=True,
                        cuda_peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.)
            else:
                skipped_batches += 1
                event("batch_skipped", epoch=epoch, batch=next_batch, reason="no_valid_probe_candidates", skipped_batches=skipped_batches)
            check_frozen(teacher)
            end_epoch = next_batch == steps_per_epoch
            if end_epoch:
                epoch += 1
                next_batch = 0
            if end_epoch or (valid.any() and step % args.val_every == 0):
                validate_now(completed_epoch=end_epoch)
            elif valid.any() and step % args.save_every == 0:
                save()
            if end_epoch or (args.max_steps is not None and step >= args.max_steps):
                break
    if last_validation_step != step:
        # Bounded probes can end between planned validation points. This
        # diagnostic must not change patience on a later exact-state resume.
        validate_now(track_epoch=False)
    save()
    termination_reason = ("early_stopping" if early_stopping.should_stop else
        "max_epochs" if epoch >= args.epochs else "bounded_probe")
    receipt = dict(status="completed", completed=True, model_stage="gain", step=step, epoch=epoch,
        finished_at=utc_now(),
        full_epochs_completed=epoch, requested_epochs=args.epochs,
        early_stopped=early_stopping.should_stop, termination_reason=termination_reason,
        early_stopping=early_stopping.state_dict(), epoch_best_metric=epoch_best_metric,
        early_stopping_monitor="validation objective: final_mse + count_cost * final_count / reference_budget",
        next_batch=next_batch, skipped_batches=skipped_batches, teacher_frozen=True,
        teacher_checkpoint_sha256=teacher_hash, gain_scale=float(predictor.gain_scale), best_metric=best_metric,
        last_validation=last_validation, seconds=time.monotonic() - start,
        execution_kind="bounded_training_probe" if args.max_steps or args.train_limit else "full_selected_training",
        checkpoint=str((outdir / "last.pt").resolve()), checkpoint_sha256=sha256(outdir / "last.pt"), test_used=False)
    atomic_json(outdir / "completion.json", receipt)
    atomic_json(outdir / "progress.json", receipt)
    event("completed", **receipt)


def load_gain_bundle(teacher_checkpoint, gain_checkpoint, device="cpu"):
    teacher, teacher_config, teacher_hash = load_teacher(teacher_checkpoint, device)
    checkpoint, _ = read_checkpoint(gain_checkpoint)
    if checkpoint.get("variant") != VARIANT or checkpoint.get("teacher_checkpoint_sha256") != teacher_hash:
        raise ValueError("Gain checkpoint variant or frozen teacher hash mismatch")
    if checkpoint.get("action_version") != ACTION_VERSION:
        raise ValueError("Unsupported gain action definition")
    if checkpoint.get("model_format_version") != MODEL_FORMAT_VERSION:
        raise ValueError("Gain model format mismatch")
    if checkpoint.get("teacher_state_sha256") != teacher_fingerprint(teacher):
        raise ValueError("Frozen teacher state mismatch")
    constructor_keys = ("dim", "intensity_grid", "max_gaussians", "fourier_bands", "heads")
    predictor = ReconstructionGainPredictor(**{key: checkpoint["predictor_config"][key]
        for key in constructor_keys}).to(device)
    if predictor.configuration() != checkpoint["predictor_config"]:
        raise ValueError("Gain predictor architecture metadata mismatch")
    predictor.load_state_dict(checkpoint["gain_predictor"], strict=True)
    if float(predictor.gain_scale) != checkpoint["gain_scale"]:
        raise ValueError("Gain scale metadata/state mismatch")
    if not math.isfinite(float(predictor.gain_scale)) or float(predictor.gain_scale) <= 0:
        raise ValueError("Gain scale must be finite and positive")
    predictor.eval()
    predictor.trained_block_size = checkpoint["gain_config"]["block_size"]
    return teacher, predictor, GainConfig(**checkpoint["gain_config"]), checkpoint


def main():
    args = arguments()
    outdir = args.outdir.resolve()
    # Reject before taking a lock or writing failure/progress receipts; a
    # mistaken --resume must never alter its teacher's experiment directory.
    if outdir == args.teacher_checkpoint.resolve().parent:
        raise SystemExit("Gain training requires an outdir separate from the S2 teacher")
    outdir.mkdir(parents=True, exist_ok=True)
    lock = (outdir / ".run.lock").open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another process owns this gain run directory")
    if not args.resume and (outdir / "config.json").exists():
        raise SystemExit("Existing run directory; use --resume or a new --outdir")
    with (outdir / "events.jsonl").open("a", buffering=1) as handle:
        def event(kind, **fields):
            line = json.dumps(dict(event=kind, logged_at=utc_now(), **fields), allow_nan=False, sort_keys=True)
            handle.write(line + "\n")
            print(line, flush=True)
        try:
            train(args, outdir, event)
        except BaseException as error:
            failure = dict(status="failed", error_type=type(error).__name__, error=str(error), time=utc_now())
            atomic_json(outdir / "failure.json", failure)
            atomic_json(outdir / "progress.json", failure)
            raise


if __name__ == "__main__":
    main()
