#!/usr/bin/env python3
"""Train the fixed-query CelebA baseline with linear warmup and cosine decay."""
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
from src.gmae import GMAE
from training.schedule import WarmupCosineSchedule

MODEL_CONFIG = dict(image_size=(208, 176), patch_size=8, encoder_dim=384,
    encoder_depth=6, encoder_heads=8, encoder_dim_head=64, dropout=0.1,
    emb_dropout=0.0, decoder_dim=384, masking_ratio=0.75, decoder_depth=6,
    decoder_heads=8, decoder_dim_head=64, channels=3, num_gaussians=512,
    add_gauss_pos=False)

SOURCE_FILES = ("src/gmae.py", "training/train_baseline.py", "training/schedule.py")
UPSTREAM_COMMIT = "3c0648030d6d4f3c34d8f161d423dd211d07b222"

RESUME_KEYS = ("batch_size", "seed", "precision", "lr", "weight_decay", "epochs",
               "warmup_epochs", "min_lr", "optimizer_betas", "val_seed", "val_every", "val_samples")


def load_fresh_initialization(model, path):
    """Load a shared, untrained baseline snapshot without optimization history."""
    digest = sha256(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if sha256(path) != digest:
        raise ValueError("Initialization checkpoint changed while reading")
    if any(payload.get(key, 0) != 0 for key in ("step", "epoch")):
        raise ValueError("Fresh training requires an untrained step0/epoch0 snapshot")
    if any(key in payload for key in ("optimizer", "rng", "scaler")):
        raise ValueError("Fresh initialization must contain model weights only")
    model.load_state_dict(payload.get("model", payload), strict=True)
    return dict(initialization="random_shared_snapshot", parent_checkpoint=str(path.resolve()),
                parent_checkpoint_sha256=digest, parent_step=0, parent_epoch=0,
                inherited_optimizer=False, inherited_rng=False, inherited_step=False)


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


def image_grid(path, images, mask, predictions):
    count = len(images)
    height, width = images.shape[-2:]
    canvas = Image.new("RGB", (3 * width, count * height), "white")
    masked = images.masked_fill(mask.expand_as(images), 0.5)
    for row in range(count):
        for column, batch in enumerate((images, masked, predictions)):
            array = (batch[row].detach().float().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            canvas.paste(Image.fromarray(array), (column * width, row * height))
    temporary = path.with_name(path.name + ".tmp.png")
    canvas.save(temporary)
    os.replace(temporary, path)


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
    # Validation mask draws do not consume the training RNG sequence.
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(args.val_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(args.val_seed)
        for batch_index, images in enumerate(make_loader(dataset, args)):
            images = images.to(device, non_blocking=True)
            with autocast(args):
                if batch_index == 0:
                    loss, predictions, _, _, mask = model(images, 150.0, 0.15,
                        return_imgs=True, return_mask=True, loss_reduction="mean")
                    image_grid(outdir / "visualizations" / f"step_{step:08d}.png",
                        images[:args.vis_samples], mask[:args.vis_samples], predictions[:args.vis_samples])
                else:
                    loss = model(images, 150.0, 0.15, loss_reduction="mean")
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite validation loss")
            total_loss += float(loss) * len(images)
            count += len(images)
    model.train()
    return total_loss / count


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--partition-file", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--memory-fraction", type=float, default=0.20)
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
    parser.add_argument("--val-every", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--init-from", type=Path, help="Untrained shared model-only initialization, step0/epoch0")
    args = parser.parse_args()
    for name in ("epochs", "batch_size", "threads", "val_samples", "vis_samples", "log_every", "val_every", "save_every"):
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
    if args.resume and args.init_from:
        parser.error("--resume and --init-from are mutually exclusive")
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
    return args


def train(args, outdir, event):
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
    steps_per_epoch = math.ceil(len(train_data) / args.batch_size)
    schedule = WarmupCosineSchedule(peak_lr=args.lr, min_lr=args.min_lr,
        warmup_epochs=args.warmup_epochs, total_epochs=args.epochs, steps_per_epoch=steps_per_epoch)
    for name in train_names + val_names:
        if not (args.image_dir / name).is_file():
            raise FileNotFoundError(f"Missing selected image: {args.image_dir / name}")
    manifest = dict(partition_file=str(args.partition_file.resolve()),
        partition_sha256=sha256(args.partition_file), image_dir=str(args.image_dir.resolve()),
        official_counts={str(k): len(v) for k, v in splits.items()},
        train_count=len(train_names), val_count=len(val_names),
        train_names_sha256=names_hash(train_names), val_names_sha256=names_hash(val_names),
        val_selection="first sorted official validation filenames", test_used=False,
        objective="full-image RGB MSE, mean over pixels/channels/images",
        reproduction_scope="third-party CelebA reconstruction, not paper ImageNet reproduction")
    try:
        commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        diff = subprocess.check_output(["git", "-C", str(ROOT), "diff", "--", "src/gmae.py"], text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        commit, diff = None, ""
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(model=MODEL_CONFIG, source_commit=commit, upstream_commit=UPSTREAM_COMMIT, torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda, gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        source_sha256={name: sha256(ROOT / name) for name in SOURCE_FILES},
        optimizer_name="AdamW", optimizer_betas=list(args.optimizer_betas),
        lr_schedule_kind="linear_warmup_cosine", steps_per_epoch=steps_per_epoch,
        lr_schedule_initial=schedule.state_dict(0),
        started_at=utc_now(), resume_guarantee="epoch permutation and RNG restored; CUDA rasterizer bitwise determinism is not guaranteed")
    if args.resume:
        old_manifest = json.loads((outdir / "manifest.json").read_text()) if (outdir / "manifest.json").exists() else None
        if old_manifest is not None and old_manifest != manifest:
            raise ValueError("Resume data manifest differs from the original run")
    atomic_json(outdir / "manifest.json", manifest)
    atomic_json(outdir / ("resume_config.json" if args.resume else "config.json"), config)
    (outdir / "source_model.patch").write_text(diff)
    atomic_json(outdir / "train_filenames.json", train_names)
    atomic_json(outdir / "validation_filenames.json", val_names)
    (outdir / "source").mkdir(exist_ok=True)
    for relative in SOURCE_FILES:
        shutil.copy2(ROOT / relative, outdir / "source" / Path(relative).name)
    model = GMAE(**MODEL_CONFIG).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
        betas=tuple(args.optimizer_betas), weight_decay=args.weight_decay)
    schedule.apply(optimizer, 0)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda" and args.precision == "fp16")
    epoch, next_batch, step, best_val = 0, 0, 0, math.inf
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint["manifest"] != manifest:
            raise ValueError("Checkpoint data manifest mismatch")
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
        restore_rng(checkpoint["rng"])
        for old_receipt in ("completion.json", "failure.json"):
            old_path = outdir / old_receipt
            if old_path.exists():
                os.replace(old_path, outdir / f"{old_path.stem}.before_resume_step_{step}.{time.time_ns()}.json")
        event("resumed", epoch=epoch, next_batch=next_batch, step=step, checkpoint=str(args.resume.resolve()))
    else:
        lineage = (load_fresh_initialization(model, args.init_from) if args.init_from else dict(
            initialization="random", inherited_optimizer=False, inherited_rng=False, inherited_step=False))
        lineage.update(created_at=utc_now(), starting_step=0, starting_epoch=0)
        atomic_json(outdir / "lineage.json", lineage)
        event("started", parameters=sum(p.numel() for p in model.parameters()), **manifest)
    atomic_json(outdir / "progress.json", dict(status="running", epoch=epoch,
        next_batch=next_batch, step=step, updated_at=utc_now(), pid=os.getpid(),
        resume=str(args.resume.resolve()) if args.resume else None))
    model.train()
    last_val_step = -1
    last_validation = None
    metrics_path = outdir / "metrics.csv"
    metrics_handle = metrics_path.open("a", newline="", buffering=1)
    writer = csv.DictWriter(metrics_handle, fieldnames=["time", "step", "epoch", "batch", "train_mse", "val_mse", "learning_rate", "samples_per_second", "cuda_peak_allocated_mib"])
    if metrics_path.stat().st_size == 0:
        writer.writeheader()
    start_time = time.monotonic()
    rolling_sum, rolling_count, rolling_time = 0.0, 0, time.monotonic()

    def checkpoint_payload():
        return dict(format_version=1, model=model.state_dict(), optimizer=optimizer.state_dict(),
            scaler=scaler.state_dict(), epoch=epoch, next_batch=next_batch, step=step,
            best_val=best_val, rng=rng_state(), config=config, manifest=manifest,
            saved_at=utc_now(), last_validation=last_validation, lr_schedule=schedule.state_dict(step))

    def checkpoint_now(best=False):
        payload = checkpoint_payload()
        save_checkpoint(outdir / "last.pt", payload)
        if best:
            save_checkpoint(outdir / "best.pt", payload)
        atomic_json(outdir / "progress.json", dict(status="running", epoch=epoch,
            next_batch=next_batch, step=step, best_val=best_val if math.isfinite(best_val) else None,
            last_validation=last_validation, updated_at=utc_now()))

    def validation_now():
        nonlocal best_val, last_val_step, last_validation
        score = validate(model, val_data, args, outdir, step)
        improved = score < best_val
        best_val = min(best_val, score)
        last_val_step = step
        last_validation = dict(step=step, full_image_mse=score, samples=len(val_data),
            learning_rate=float(optimizer.param_groups[0]["lr"]))
        event("validation", epoch=epoch, **last_validation)
        writer.writerow(dict(time=utc_now(), step=step, epoch=epoch, batch=next_batch,
            val_mse=score, learning_rate=last_validation["learning_rate"]))
        if improved:
            checkpoint_now(best=True)

    try:
        if not args.resume:
            validation_now()
            checkpoint_now()
            rolling_time = time.monotonic()
        while epoch < args.epochs and (args.max_steps is None or step < args.max_steps):
            total_batches = math.ceil(len(train_data) / args.batch_size)
            loader = make_loader(train_data, args, epoch, next_batch, training=True)
            for images in loader:
                images = images.to(device, non_blocking=True)
                learning_rate = schedule.apply(optimizer, step)
                optimizer.zero_grad(set_to_none=True)
                with autocast(args):
                    loss = model(images, 150.0, 0.15, loss_reduction="mean")
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at step {step}")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                # Infinite max_norm checks finite gradients without changing their scale.
                torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                step += 1
                next_batch += 1
                rolling_sum += float(loss.detach()) * len(images)
                rolling_count += len(images)
                if step == 1 or step % args.log_every == 0:
                    elapsed = time.monotonic() - rolling_time
                    fields = dict(step=step, epoch=epoch, batch=next_batch,
                        learning_rate=learning_rate,
                        train_mse=rolling_sum / rolling_count,
                        samples_per_second=rolling_count / max(elapsed, 1e-9),
                        cuda_peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == "cuda" else 0)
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
        receipt = dict(status="completed", finished_at=utc_now(), step=step,
            full_epochs_completed=epoch, next_batch=next_batch, requested_epochs=args.epochs,
            max_steps=args.max_steps, train_limit=args.train_limit,
            execution_kind="bounded_training_probe" if args.max_steps or args.train_limit else "full_selected_training",
            duration_seconds=time.monotonic() - start_time, best_val_mse=best_val,
            lr_schedule=schedule.state_dict(step), optimizer_betas=list(args.optimizer_betas),
            last_validation=last_validation, validation_is_subset=len(val_data) < 19867,
            test_used=False, source_commit=commit, upstream_commit=UPSTREAM_COMMIT,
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
