#!/usr/bin/env python3
"""Joint S1/S2/S3 training from scratch with exact optimizer-boundary resume.

S1/S2 backbone and online signed-gain prediction update together. Candidate
gain labels are detached contemporaneous counterfactuals; inference never
receives target pixels. This is a separate variant from staged training.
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
from src.joint_gmae import JointGMAE
from repro.paper_schedule import WarmupCosineSchedule
from training.checkpoint_loading import read_checkpoint

MODEL_FORMAT_VERSION = 3

MODEL_CONFIG = dict(image_size=(208, 176), patch_size=8, encoder_dim=384,
    encoder_depth=6, encoder_heads=8, encoder_dim_head=64, dropout=0.1,
    emb_dropout=0.0, decoder_dim=384, masking_ratio=0.75, decoder_depth=6,
    decoder_heads=8, decoder_dim_head=64, channels=3, num_gaussians=512,
    add_gauss_pos=False)

SOURCE_FILES = ("src/gmae.py", "src/intensity_gmae.py", "src/spatial_reader.py",
                "src/spatial_gmae.py", "src/gain_predictor.py", "src/gain_controller.py",
                "src/joint_gmae.py", "training/train_joint.py",
                "training/checkpoint_loading.py", "repro/paper_schedule.py")
RESUME_KEYS = ("batch_size", "gradient_accumulation", "seed", "precision", "lr", "weight_decay", "intensity_grid",
    "initial_expected_count", "max_gaussians", "fourier_bands", "count_cost",
    "reference_budget", "baseline_decay", "val_seed", "val_every", "val_samples",
    "epochs", "warmup_epochs", "min_lr", "optimizer_betas", "model_stage",
    "reader_heads", "reader_depth", "reader_chunk_size", "reader_dropout", "reader_ffn_ratio",
    "reader_config", "model_format_version", "model", "intensity_model", "device",
    "gain_loss_weight", "gain_scale", "gain_block_size", "gain_max_rounds",
    "gain_candidates_per_state", "gain_exploration_prob")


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
    return JointGMAE(**MODEL_CONFIG, intensity_grid=tuple(args.intensity_grid),
        initial_expected_count=args.initial_expected_count, max_gaussians=args.max_gaussians,
        fourier_bands=args.fourier_bands, reader_heads=args.reader_heads,
        reader_depth=args.reader_depth, reader_chunk_size=args.reader_chunk_size,
        reader_dropout=args.reader_dropout, reader_ffn_ratio=args.reader_ffn_ratio,
        gain_scale=args.gain_scale, gain_block_size=args.gain_block_size,
        gain_max_rounds=args.gain_max_rounds,
        gain_candidates_per_state=args.gain_candidates_per_state,
        gain_exploration_prob=args.gain_exploration_prob,
        gain_count_cost=args.count_cost, gain_reference_budget=args.reference_budget)


def parameter_gradient_norm(model, prefix):
    values = [p.grad.detach().float().norm() for name, p in model.named_parameters()
              if name.startswith(prefix) and p.grad is not None]
    return float(torch.stack(values).norm()) if values else 0.0


def model_variant(stage):
    return "joint_s123_online_v1"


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
    """Evaluate deterministic base and target-free closed-loop decisions.

    Target images are used to score the already chosen reconstruction, and
    for detached calibration diagnostics. They never select append actions.
    All mask/candidate RNG is isolated from the training stream.
    """
    device = torch.device(args.device)
    cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    previous_training = model.training
    model.eval()
    totals = dict(base_mse=0., final_mse=0., base_count=0., added_count=0.,
        final_count=0., objective=0., expected_count=0., visible_mse=0., masked_mse=0.)
    count, calibration_count, calibration_squared = 0, 0, 0.
    min_generated, max_generated = math.inf, 0
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            torch.random.default_generator.manual_seed(args.val_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed(args.val_seed)
            for batch_index, images in enumerate(make_loader(dataset, args)):
                images = images.to(device, non_blocking=True)
                result = model.evaluate_batch(images, count_cost=args.count_cost,
                    reference_budget=args.reference_budget)
                for key in totals:
                    values = result.get(key)
                    if values is None:
                        if key == "expected_count":
                            values = result["base_count"].float()
                        elif key in {"visible_mse", "masked_mse"}:
                            values = result["final_mse"]
                        else:
                            raise ValueError(f"Joint validation missing {key}")
                    if not torch.isfinite(values).all():
                        raise FloatingPointError(f"Nonfinite joint validation {key}")
                    totals[key] += float(values.float().sum())
                calibration_squared += float(result["gain_squared_error_sum"])
                calibration_count += int(result["gain_label_count"])
                min_generated = min(min_generated, int(result["final_count"].min()))
                max_generated = max(max_generated, int(result["final_count"].max()))
                if batch_index == 0:
                    image_grid(outdir / "visualizations" / f"step_{step:08d}.png",
                        images[:args.vis_samples], result["mask"][:args.vis_samples],
                        result["reconstructions"][:args.vis_samples],
                        result["intensity"][:args.vis_samples])
                count += len(images)
    finally:
        model.train(previous_training)
    if not count:
        raise ValueError("Joint validation dataset is empty")
    return dict(full_image_mse=totals["final_mse"] / count,
        base_mse=totals["base_mse"] / count,
        selection_objective=totals["objective"] / count,
        expected_count=totals["expected_count"] / count,
        base_count_mean=totals["base_count"] / count,
        added_count_mean=totals["added_count"] / count,
        generated_count_mean=totals["final_count"] / count,
        generated_count_min=min_generated, generated_count_max=max_generated,
        visible_mse=totals["visible_mse"] / count,
        masked_mse=totals["masked_mse"] / count,
        gain_rmse=math.sqrt(calibration_squared / calibration_count) if calibration_count else None,
        gain_label_count=calibration_count, samples=count,
        count_mode="deterministic_largest_remainder_plus_target_free_gain_actions")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--partition-file", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation", type=int, default=8,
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
    parser.add_argument("--warmup-epochs", type=float, default=0.)
    parser.add_argument("--min-lr", type=float, default=0.)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--val-samples", type=int, default=256)
    parser.add_argument("--vis-samples", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--val-every", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=1000)
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--resume", type=Path, help="Same-stage complete run state")
    
    
    parser.add_argument("--model-stage", choices=["joint_s123"], default="joint_s123")
    parser.add_argument("--reader-heads", type=int, default=8)
    parser.add_argument("--reader-depth", type=int, default=1)
    parser.add_argument("--reader-chunk-size", type=int, default=128)
    parser.add_argument("--reader-dropout", type=float, default=0.0)
    parser.add_argument("--reader-ffn-ratio", type=float, default=4.0)
    parser.add_argument("--intensity-grid", nargs=2, type=int, default=[8, 8], metavar=("HEIGHT", "WIDTH"))
    parser.add_argument("--initial-expected-count", type=float, default=512.)
    parser.add_argument("--max-gaussians", type=int, default=1024)
    parser.add_argument("--fourier-bands", type=int, default=4)
    parser.add_argument("--count-cost", type=float, default=0.001)
    parser.add_argument("--reference-budget", type=float, default=512.)
    parser.add_argument("--baseline-decay", type=float, default=0.95)
    parser.add_argument("--gain-loss-weight", type=float, default=.01)
    parser.add_argument("--gain-scale", type=float, default=.001,
        help="Fixed gain unit in full-image MSE; never fitted on validation/test")
    parser.add_argument("--gain-block-size", type=int, default=8)
    parser.add_argument("--gain-max-rounds", type=int, default=4)
    parser.add_argument("--gain-candidates-per-state", type=int, default=4)
    parser.add_argument("--gain-exploration-prob", type=float, default=.5)
    args = parser.parse_args(argv)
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
    if not math.isfinite(args.gain_loss_weight) or args.gain_loss_weight <= 0:
        parser.error("gain-loss-weight must be finite positive for joint training")
    if not math.isfinite(args.gain_scale) or args.gain_scale <= 0:
        parser.error("gain-scale must be finite positive")
    for name in ("gain_block_size", "gain_candidates_per_state"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.gain_max_rounds < 0 or not math.isfinite(args.gain_exploration_prob) or not 0 <= args.gain_exploration_prob <= 1:
        parser.error("gain-max-rounds must be nonnegative and exploration probability in [0,1]")
    for name in ("epochs", "batch_size", "gradient_accumulation", "threads", "val_samples", "vis_samples", "log_every", "val_every", "save_every"):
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


def train(args, outdir, event):
    args.gradient_accumulation = getattr(args, "gradient_accumulation", 1)
    if (isinstance(args.gradient_accumulation, bool) or not isinstance(args.gradient_accumulation, int)
            or args.gradient_accumulation < 1):
        raise ValueError("gradient_accumulation must be a positive integer")
    if args.model_stage != "joint_s123":
        raise ValueError("This entrypoint only supports the independent joint_s123 variant")
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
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
        objective="base full-image RGB MSE + count REINFORCE + expected-cardinality cost + weighted online signed-gain MSE",
        validation_objective="closed-loop full-image MSE + count_cost * final_count / reference_budget",
        joint_semantics="dual_ca backbone and gain predictor share each optimizer update; gain features retain backbone gradients",
        gain_supervision="detached same-step eval/no-grad counterfactual gains; no permanently frozen teacher",
        inference_target_access=False, gain_scale_semantics="fixed unit in full-image MSE, no dataset fit",
        validation_numeric_policy="fp32_no_autocast_no_tf32", gain_label_numeric_policy="fp32_no_autocast_no_tf32",
        main_reconstruction_precision=args.precision,
        comparison_boundary="historical BF16 validation needs a common numerical policy for strict matched comparison",
        model_variant=model_variant(args.model_stage), model_stage=args.model_stage,
        model_format_version=MODEL_FORMAT_VERSION, reader_config=reader_configuration(args),
        count_distribution="independent cell Poisson counts conditioned on total <= max_gaussians; zero allowed",
        expected_count_semantics="conditioned expectation; raw_expected_count is the unconditioned sum of cell rates",
        reproduction_scope="exploratory third-party CelebA reconstruction, not paper ImageNet reproduction")
    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        diff = subprocess.check_output(["git", "-C", str(ROOT), "diff", "--", "src/gmae.py"], text=True)
    except (OSError, subprocess.CalledProcessError):
        commit, diff = None, ""
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(gain_config=dict(loss_weight=args.gain_loss_weight, scale=args.gain_scale,
        block_size=args.gain_block_size, max_rounds=args.gain_max_rounds,
        candidates_per_state=args.gain_candidates_per_state, exploration_prob=args.gain_exploration_prob),
        checkpoint_selection="validation final_mse + count_cost * final_count / reference_budget",
        model_stage=args.model_stage, model_format_version=MODEL_FORMAT_VERSION,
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
        accumulation_weighting="microbatch mean times actual images / actual optimizer-group images",
        accumulation_count_baseline="microbatch leave-one-out; previous optimizer-group EMA for singleton; EMA updated once per group",
        lr_schedule_initial=schedule.state_dict(0),
        started_at=utc_now(), resume_guarantee="epoch permutation and RNG restored; CUDA rasterizer bitwise determinism is not guaranteed")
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
    if args.resume:
        checkpoint, _ = read_checkpoint(args.resume)
        if checkpoint["manifest"] != manifest:
            raise ValueError("Checkpoint data manifest mismatch")
        if checkpoint.get("model_stage") != args.model_stage:
            raise ValueError("Resume variant mismatch; joint resume requires a checkpoint from this joint variant")
        if checkpoint.get("model_format_version") != MODEL_FORMAT_VERSION:
            raise ValueError("Resume model format mismatch; joint resume requires this joint model format")
        if checkpoint.get("variant") != model_variant(args.model_stage):
            raise ValueError("Resume checkpoint variant mismatch")
        for key in (*RESUME_KEYS, "steps_per_epoch", "lr_schedule_kind"):
            if checkpoint["config"][key] != config[key]:
                raise ValueError(f"Resume requires unchanged {key}")
        if checkpoint["config"]["source_sha256"] != config["source_sha256"]:
            raise ValueError("Resume source files differ from checkpoint source hashes")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        epoch, next_batch, step, best_val = (checkpoint[k] for k in ("epoch", "next_batch", "step", "best_val"))
        schedule.validate_state(checkpoint["lr_schedule"], step)
        baseline_state = dict(checkpoint["count_baseline_state"])
        if checkpoint["sampler_state"] != dict(seed=args.seed, epoch=epoch, next_batch=next_batch,
                batch_size=args.batch_size, gradient_accumulation=args.gradient_accumulation,
                effective_batch_size=effective_batch_size,
                train_names_sha256=manifest["train_names_sha256"]):
            raise ValueError("Resume sampler state mismatch")
        if (not 0 <= next_batch < microbatches_per_epoch or
                next_batch % args.gradient_accumulation != 0):
            raise ValueError("Resume requires an optimizer boundary in the physical microbatch sequence")
        lineage = checkpoint["lineage"]
        restore_rng(checkpoint["rng"])
        for old_receipt in ("completion.json", "failure.json"):
            old_path = outdir / old_receipt
            if old_path.exists():
                os.replace(old_path, outdir / f"{old_path.stem}.before_resume_step_{step}.{time.time_ns()}.json")
        event("resumed", epoch=epoch, next_batch=next_batch, step=step, checkpoint=str(args.resume.resolve()))
    else:
        lineage = dict(initialization="random_joint_dual_ca_and_gain", inherited_optimizer=False,
            inherited_rng=False, inherited_step=False, pretrained_weights_used=False,
            gain_feature_gradients="encoder + intensity_reader + global_feature",
            gain_label_gradients="stop_gradient", teacher_frozen=False,
            discrete_action_gradients="Poisson score-function only; append argmax and stopping are not differentiable")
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
        next_batch=next_batch, step=step, best_val_selection_objective=None,
        best_checkpoint_criterion=config["checkpoint_selection"], updated_at=utc_now(), pid=os.getpid(),
        resume=str(args.resume.resolve()) if args.resume else None))
    model.train()
    last_val_step = -1
    last_validation = None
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
        "optimizer_group_samples", "optimizer_group_microbatches", "gain_loss", "gain_valid_candidates",
        "gain_label_rms", "gain_rollout_depth", "gain_positive_fraction",
        "gain_label_mean", "gain_predicted_mean", "gain_predictor_grad_norm", "encoder_grad_norm",
        "val_base_mse", "val_final_mse", "val_gain_rmse", "val_selection_objective",
        "val_base_count", "val_added_count"])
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
            best_val=best_val, best_val_selection_objective=best_val,
            best_checkpoint_criterion=config["checkpoint_selection"],
            rng=rng_state(), config=config, manifest=manifest,
            saved_at=utc_now(), last_validation=last_validation, count_baseline_state=dict(baseline_state),
            lr_schedule=schedule.state_dict(step))

    def checkpoint_now(best=False):
        payload = checkpoint_payload()
        save_checkpoint(outdir / "last.pt", payload)
        if best:
            save_checkpoint(outdir / "best.pt", payload)
        atomic_json(outdir / "progress.json", dict(status="running", epoch=epoch,
            next_batch=next_batch, step=step, best_val=best_val if math.isfinite(best_val) else None,
            best_val_selection_objective=best_val if math.isfinite(best_val) else None,
            best_checkpoint_criterion=config["checkpoint_selection"],
            last_validation=last_validation, updated_at=utc_now()))

    def validation_now():
        nonlocal best_val, last_val_step, last_validation
        validation = validate(model, val_data, args, outdir, step)
        score = validation["selection_objective"]
        improved = score < best_val
        best_val = min(best_val, score)
        last_val_step = step
        last_validation = dict(step=step, learning_rate=float(optimizer.param_groups[0]["lr"]), **validation)
        event("validation", epoch=epoch, **last_validation)
        writer.writerow(dict(time=utc_now(), step=step, epoch=epoch, batch=next_batch, val_mse=validation["full_image_mse"],
            learning_rate=last_validation["learning_rate"],
            val_base_mse=validation["base_mse"], val_final_mse=validation["full_image_mse"],
            val_gain_rmse=validation["gain_rmse"], val_selection_objective=score,
            val_base_count=validation["base_count_mean"], val_added_count=validation["added_count_mean"],
            expected_count=validation["expected_count"], val_generated_count_mean=validation["generated_count_mean"],
            val_generated_count_min=validation["generated_count_min"], val_generated_count_max=validation["generated_count_max"],
            visible_mse=validation["visible_mse"], masked_mse=validation["masked_mse"]))
        if improved:
            checkpoint_now(best=True)

    try:
        if not args.resume:
            validation_now()
            checkpoint_now()
            rolling_time = time.monotonic()
        while epoch < args.epochs and (args.max_steps is None or step < args.max_steps):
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
                    loss = loss + args.gain_loss_weight * auxiliary["gain_loss"]
                    diagnostics.update(gain_loss=auxiliary["gain_loss"],
                        gain_valid_candidates=auxiliary["gain_valid_candidates"],
                        gain_label_rms=auxiliary["gain_label_rms"],
                        gain_rollout_depth=auxiliary["gain_rollout_depth"],
                        gain_positive_fraction=auxiliary["gain_positive_fraction"],
                        gain_label_mean=auxiliary["gain_label_mean"],
                        gain_predicted_mean=auxiliary["gain_predicted_mean"])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at step {step}")
                scaler.scale(loss * weight).backward()
                # Retain only detached per-image rewards and scalar diagnostics.
                # Each microbatch graph is released by its own backward call.
                group_rewards.append(auxiliary["reconstruction_loss_per_image"].detach())
                group_objective += float(loss.detach()) * weight
                for name, value in diagnostics.items():
                    value = float(value.detach()) if torch.is_tensor(value) else float(value)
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
                    if name.startswith("backbone.intensity_head.") and parameter.grad is not None]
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
                        intensity_reader_grad_norm=parameter_gradient_norm(model, "backbone.intensity_reader."),
                        query_reader_grad_norm=parameter_gradient_norm(model, "backbone.query_reader."),
                        gain_predictor_grad_norm=parameter_gradient_norm(model, "gain_predictor."),
                        encoder_grad_norm=parameter_gradient_norm(model, "backbone.encoder."),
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
                    checkpoint_now()
                    event("epoch_completed", epoch=epoch, step=step)
                    break
                if step % args.val_every == 0:
                    validation_now()
                    rolling_time = time.monotonic()
                if step % args.save_every == 0:
                    checkpoint_now()
                if args.max_steps is not None and step >= args.max_steps:
                    break
            del loader
        if last_val_step != step:
            validation_now()
        checkpoint_now()
        full_budget_completed = epoch == args.epochs and next_batch == 0 and step == schedule.total_steps
        is_probe = args.max_steps is not None or args.train_limit is not None
        receipt = dict(status="completed" if full_budget_completed and not is_probe else "probe_completed",
            training_completed=bool(full_budget_completed and not is_probe), model_stage=args.model_stage, model_format_version=MODEL_FORMAT_VERSION,
            variant=model_variant(args.model_stage), finished_at=utc_now(), step=step,
            full_epochs_completed=epoch, next_batch=next_batch, requested_epochs=args.epochs,
            physical_microbatch_size=args.batch_size, gradient_accumulation=args.gradient_accumulation,
            effective_batch_size=effective_batch_size,
            max_steps=args.max_steps, train_limit=args.train_limit,
            execution_kind="bounded_training_probe" if is_probe else "full_selected_training",
            duration_seconds=time.monotonic() - start_time, best_val_selection_objective=best_val, best_checkpoint_criterion=config["checkpoint_selection"],
            lr_schedule=schedule.state_dict(step), optimizer_betas=list(args.optimizer_betas),
            last_validation=last_validation, validation_is_subset=len(val_data) < 19867,
            fixed_query_bank=False, count_distribution=manifest["count_distribution"],
            count_baseline_state=dict(baseline_state),
            test_used=False, upstream_commit=commit,
            checkpoint=str((outdir / "last.pt").resolve()),
            checkpoint_sha256=sha256(outdir / "last.pt"), source_sha256=config["source_sha256"])
        atomic_json(outdir / "completion.json", receipt)
        atomic_json(outdir / "progress.json", receipt)
        event("completed" if receipt["training_completed"] else "probe_completed", **receipt)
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
