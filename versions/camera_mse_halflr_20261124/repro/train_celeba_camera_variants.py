#!/usr/bin/env python3
"""Matched CelebA training for fixed and learnable-camera GMAE variants.

Validation is deliberately epoch-end-only.  The three variants use the same
data order, masking protocol, optimizer recipe, and fixed validation subset;
only the camera readout differs.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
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
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.gmae_camera import build_camera_model
from repro.train_celeba import (
    MODEL_CONFIG,
    CelebA,
    atomic_json,
    autocast,
    image_grid,
    make_loader,
    names_hash,
    parse_partitions,
    restore_rng,
    rng_state,
    save_checkpoint,
    seed_worker,
    sha256,
    utc_now,
)


SOURCE_FILES = (
    "src/gmae.py",
    "src/gmae_camera.py",
    "repro/train_celeba_camera_variants.py",
    "repro/train_celeba.py",
    "repro/branch.py",
)
VARIANTS = ("fixed", "camera_head", "camera_token")
CAMERA_REFERENCE_FOCAL = 150.0


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--partition-file", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--memory-fraction", type=float, default=0.20)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--val-seed", type=int, default=1044)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr-drop-epoch", type=int, default=100)
    parser.add_argument("--lr-drop-factor", type=float, default=0.5)
    parser.add_argument("--early-stopping-patience", type=int, default=15)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--val-samples", type=int, default=256)
    parser.add_argument("--vis-samples", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--fork-epoch200", action="store_true")
    parser.add_argument(
        "--epoch-end-only",
        action="store_true",
        help="Required explicit contract: validate once after each completed epoch.",
    )
    parser.add_argument("--camera-dim", type=int, default=384)
    parser.add_argument("--camera-heads", type=int, default=6)
    parser.add_argument("--camera-reader-depth", type=int, default=1)
    parser.add_argument("--camera-trunk-depth", type=int, default=4)
    parser.add_argument("--camera-iterations", type=int, default=4)
    parser.add_argument("--camera-mlp-ratio", type=float, default=4.0)
    parser.add_argument("--camera-layer-scale-init", type=float, default=0.01)
    parser.add_argument("--camera-dropout", type=float, default=0.0)
    args = parser.parse_args()

    for name in (
        "epochs",
        "batch_size",
        "threads",
        "val_samples",
        "vis_samples",
        "log_every",
        "save_every",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.workers < 0 or not 0 < args.memory_fraction <= 1:
        parser.error("workers must be nonnegative and memory-fraction must be in (0,1]")
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    if args.train_limit is not None and args.train_limit <= 0:
        parser.error("--train-limit must be positive")
    if args.lr <= 0:
        parser.error("--lr must be positive")
    if args.lr_drop_epoch <= 0:
        parser.error("--lr-drop-epoch must be positive")
    if not 0 < args.lr_drop_factor < 1:
        parser.error("--lr-drop-factor must be in (0,1)")
    if args.early_stopping_patience <= 0:
        parser.error("--early-stopping-patience must be positive")
    for name in (
        "camera_dim",
        "camera_heads",
        "camera_reader_depth",
        "camera_trunk_depth",
        "camera_iterations",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.camera_dim % args.camera_heads != 0:
        parser.error("--camera-dim must be divisible by --camera-heads")
    if args.camera_mlp_ratio <= 0:
        parser.error("--camera-mlp-ratio must be positive")
    if args.camera_layer_scale_init <= 0:
        parser.error("--camera-layer-scale-init must be positive")
    if not 0 <= args.camera_dropout < 1:
        parser.error("--camera-dropout must be in [0,1)")
    if args.precision != "fp32" and not args.device.startswith("cuda"):
        parser.error("This runner requires --precision fp32 for CPU")
    if not args.epoch_end_only:
        parser.error("Pass --epoch-end-only; validation cadence is part of this experiment contract")
    return args


def camera_config(args):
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


def build_model(args):
    return build_camera_model(args.variant, MODEL_CONFIG, camera_config(args))


def call_model(model, variant, images, *, return_imgs=False, return_mask=False):
    common = dict(
        # This is only the neutral coordinate/reference scale.  It is not a
        # camera label and is not used as a target or regularizer.
        focal_length=CAMERA_REFERENCE_FOCAL,
        scale_factor=0.15,
        loss_reduction="mean",
        return_imgs=return_imgs,
        return_mask=return_mask,
    )
    if variant == "fixed":
        return model(images, **common)
    return model(images, return_aux=True, **common)


def result_to_training_values(variant, result):
    if variant == "fixed":
        return result, result, result.new_zeros(())
    loss, aux = result
    return loss, aux["reconstruction_mse"], aux["camera_output_energy"]


@torch.no_grad()
def validate(model, variant, dataset, args, outdir, epoch, step):
    device = torch.device(args.device)
    cuda_devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    model.eval()
    total_reconstruction = 0.0
    total_loss = 0.0
    total_camera_output_energy = 0.0
    total_focal = 0.0
    total_focal_sq = 0.0
    total_tx = 0.0
    total_tx_sq = 0.0
    total_ty = 0.0
    total_ty_sq = 0.0
    count = 0

    # Validation masking is deterministic and does not consume training RNG.
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(args.val_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed(args.val_seed)
        for batch_index, images in enumerate(make_loader(dataset, args)):
            images = images.to(device, non_blocking=True)
            with autocast(args):
                if batch_index == 0:
                    result = call_model(
                        model,
                        variant,
                        images,
                        return_imgs=True,
                        return_mask=True,
                    )
                    if variant == "fixed":
                        loss, predictions, _, _, mask = result
                        aux = None
                    else:
                        loss, predictions, _, _, mask, aux = result
                    image_grid(
                        outdir / "visualizations" / f"epoch_{epoch:04d}_step_{step:08d}.png",
                        images[: args.vis_samples],
                        mask[: args.vis_samples],
                        predictions[: args.vis_samples],
                    )
                else:
                    result = call_model(model, variant, images)
                    if variant == "fixed":
                        loss = result
                        aux = None
                    else:
                        loss, aux = result
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite validation loss")
            if variant == "fixed":
                reconstruction = loss
                camera_output_energy = loss.new_zeros(())
            else:
                reconstruction = aux["reconstruction_mse"]
                camera_output_energy = aux["camera_output_energy"]
                camera = aux["camera"].float()
                total_focal += float(camera[:, 0].sum())
                total_focal_sq += float(camera[:, 0].square().sum())
                total_tx += float(camera[:, 1].sum())
                total_tx_sq += float(camera[:, 1].square().sum())
                total_ty += float(camera[:, 2].sum())
                total_ty_sq += float(camera[:, 2].square().sum())
            total_reconstruction += float(reconstruction) * len(images)
            total_loss += float(loss) * len(images)
            total_camera_output_energy += float(camera_output_energy) * len(images)
            count += len(images)
    model.train()
    focal_mean = total_focal / count
    tx_mean = total_tx / count
    ty_mean = total_ty / count
    values = dict(
        full_image_mse=total_reconstruction / count,
        total_loss=total_loss / count,
        camera_output_energy=total_camera_output_energy / count,
        samples=count,
    )
    if variant != "fixed":
        values.update(
            focal_mean=focal_mean,
            focal_std=max(total_focal_sq / count - focal_mean**2, 0.0) ** 0.5,
            tx_mean=tx_mean,
            tx_std=max(total_tx_sq / count - tx_mean**2, 0.0) ** 0.5,
            ty_mean=ty_mean,
            ty_std=max(total_ty_sq / count - ty_mean**2, 0.0) ** 0.5,
        )
    return values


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
        objective="full-image RGB MSE only, mean over pixels/channels/images",
        camera_supervision="none",
        camera_regularization="none",
        reproduction_scope="third-party CelebA reconstruction with matched camera ablations",
    )
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
        diff = subprocess.check_output(
            ["git", "-C", str(ROOT), "diff", "--", *SOURCE_FILES], text=True
        )
    except (OSError, subprocess.CalledProcessError):
        commit, diff = None, ""

    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(
        model=MODEL_CONFIG,
        variant=args.variant,
        camera=camera_config(args),
        validation_policy="epoch_end_only",
        upstream_commit=commit,
        torch_version=str(torch.__version__),
        cuda_version=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        source_sha256={name: sha256(ROOT / name) for name in SOURCE_FILES},
        started_at=utc_now(),
        resume_guarantee="epoch permutation and RNG restored; CUDA rasterizer bitwise determinism is not guaranteed",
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
    (outdir / "source_model.patch").write_text(diff)
    atomic_json(outdir / "train_filenames.json", train_names)
    atomic_json(outdir / "validation_filenames.json", val_names)
    source_dir = outdir / "source"
    source_dir.mkdir(exist_ok=True)
    for relative in SOURCE_FILES:
        shutil.copy2(ROOT / relative, source_dir / Path(relative).name)

    model = build_model(args).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[args.lr_drop_epoch],
        gamma=args.lr_drop_factor,
    )
    scaler = torch.cuda.amp.GradScaler(
        enabled=device.type == "cuda" and args.precision == "fp16"
    )
    if not args.resume:
        # Extra camera parameters consume RNG during initialization.  Reset
        # the training RNG afterward so all three variants share the same
        # masking sequence for the matched experiment.
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
    epoch, next_batch, step, best_val = 0, 0, 0, math.inf
    last_validation = None
    no_improvement_epochs = 0
    validation_count = 0
    stop_reason = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if checkpoint["manifest"] != manifest:
            raise ValueError("Checkpoint data manifest mismatch")
        if args.fork_epoch200:
            from branch import rebase
            rebase(checkpoint, config, args.resume, outdir)
        for key in (
            "variant",
            "batch_size",
            "seed",
            "precision",
            "lr",
            "lr_drop_epoch",
            "lr_drop_factor",
            "early_stopping_patience",
            "weight_decay",
            "validation_policy",
            "camera",
        ):
            if checkpoint["config"][key] != config[key]:
                raise ValueError(f"Resume requires unchanged {key}")
        if checkpoint["config"]["source_sha256"] != config["source_sha256"]:
            raise ValueError("Resume source files differ from checkpoint source hashes")
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler.load_state_dict(checkpoint["scaler"])
        if "scheduler" not in checkpoint:
            raise ValueError("Checkpoint is missing the learning-rate scheduler state")
        scheduler.load_state_dict(checkpoint["scheduler"])
        epoch, next_batch, step, best_val = (
            checkpoint[key] for key in ("epoch", "next_batch", "step", "best_val")
        )
        last_validation = checkpoint.get("last_validation")
        no_improvement_epochs = int(checkpoint.get("patience_counter", 0))
        validation_count = int(checkpoint.get("validation_count", 0))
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
            patience_counter=no_improvement_epochs,
            checkpoint=str(args.resume.resolve()),
        )
    else:
        event(
            "started",
            variant=args.variant,
            parameters=sum(p.numel() for p in model.parameters()),
            learning_rate=args.lr,
            lr_drop_epoch=args.lr_drop_epoch,
            lr_drop_factor=args.lr_drop_factor,
            early_stopping_patience=args.early_stopping_patience,
            **manifest,
        )

    atomic_json(
        outdir / "progress.json",
        dict(
            status="running",
            variant=args.variant,
            epoch=epoch,
            next_batch=next_batch,
            step=step,
            learning_rate=optimizer.param_groups[0]["lr"],
            patience_counter=no_improvement_epochs,
            updated_at=utc_now(),
            pid=os.getpid(),
            validation_policy="epoch_end_only",
            resume=str(args.resume.resolve()) if args.resume else None,
        ),
    )
    model.train()
    last_val_step = last_validation["step"] if last_validation else -1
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
        "train_learning_rate",
        "train_camera_output_energy",
        "val_mse",
        "val_total_loss",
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
    rolling_sum = 0.0
    rolling_total = 0.0
    rolling_camera_output_energy = 0.0
    rolling_count = 0
    rolling_time = time.monotonic()

    def checkpoint_payload():
        return dict(
            format_version=2,
            model=model.state_dict(),
            optimizer=optimizer.state_dict(),
            scaler=scaler.state_dict(),
            scheduler=scheduler.state_dict(),
            epoch=epoch,
            next_batch=next_batch,
            step=step,
            best_val=best_val,
            patience_counter=no_improvement_epochs,
            validation_count=validation_count,
            rng=rng_state(),
            config=config,
            manifest=manifest,
            saved_at=utc_now(),
            last_validation=last_validation,
        )

    def checkpoint_now(best=False):
        payload = checkpoint_payload()
        save_checkpoint(outdir / "last.pt", payload)
        if best:
            save_checkpoint(outdir / "best.pt", payload)
        atomic_json(
            outdir / "progress.json",
            dict(
                status="running",
                variant=args.variant,
                epoch=epoch,
                next_batch=next_batch,
                step=step,
                best_val=best_val if math.isfinite(best_val) else None,
                learning_rate=optimizer.param_groups[0]["lr"],
                patience_counter=no_improvement_epochs,
                last_validation=last_validation,
                updated_at=utc_now(),
                validation_policy="epoch_end_only",
            ),
        )

    def validation_now():
        nonlocal best_val, last_val_step, last_validation, validation_count
        nonlocal no_improvement_epochs, stop_reason
        values = validate(model, args.variant, val_data, args, outdir, epoch, step)
        score = values["full_image_mse"]
        improved = score < best_val
        if improved:
            best_val = score
            no_improvement_epochs = 0
        else:
            no_improvement_epochs += 1
        if no_improvement_epochs >= args.early_stopping_patience:
            stop_reason = "early_stopping_patience"
        last_val_step = step
        validation_count += 1
        last_validation = dict(
            step=step,
            epoch=epoch,
            learning_rate=optimizer.param_groups[0]["lr"],
            improved=improved,
            patience_counter=no_improvement_epochs,
            early_stopping_triggered=stop_reason is not None,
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
                val_total_loss=values["total_loss"],
                val_learning_rate=optimizer.param_groups[0]["lr"],
                val_patience_counter=no_improvement_epochs,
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
        # No step-0 validation: the formal protocol is exactly one validation
        # after each completed epoch.  A short max-steps probe may therefore
        # finish without a validation record if it stops mid-epoch.
        while stop_reason is None and epoch < args.epochs and (args.max_steps is None or step < args.max_steps):
            total_batches = math.ceil(len(train_data) / args.batch_size)
            loader = make_loader(train_data, args, epoch, next_batch, training=True)
            for images in loader:
                images = images.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with autocast(args):
                    result = call_model(model, args.variant, images)
                    loss, reconstruction, camera_output_energy = result_to_training_values(
                        args.variant, result
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at step {step}")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float("inf"), error_if_nonfinite=True
                )
                scaler.step(optimizer)
                scaler.update()
                step += 1
                next_batch += 1
                rolling_sum += float(reconstruction.detach()) * len(images)
                rolling_total += float(loss.detach()) * len(images)
                rolling_camera_output_energy += float(camera_output_energy.detach()) * len(images)
                rolling_count += len(images)
                if step == 1 or step % args.log_every == 0:
                    elapsed = time.monotonic() - rolling_time
                    fields = dict(
                        step=step,
                        epoch=epoch,
                        batch=next_batch,
                        train_mse=rolling_sum / rolling_count,
                        train_total_loss=rolling_total / rolling_count,
                        train_learning_rate=optimizer.param_groups[0]["lr"],
                        train_camera_output_energy=(
                            rolling_camera_output_energy / rolling_count
                        ),
                        samples_per_second=rolling_count / max(elapsed, 1e-9),
                        cuda_peak_allocated_mib=(
                            torch.cuda.max_memory_allocated(device) / 2**20
                            if device.type == "cuda"
                            else 0
                        ),
                    )
                    event("train", variant=args.variant, **fields)
                    writer.writerow(dict(time=utc_now(), kind="train", **fields))
                    rolling_sum = rolling_total = rolling_camera_output_energy = 0.0
                    rolling_count = 0
                    rolling_time = time.monotonic()
                if next_batch == total_batches:
                    epoch += 1
                    next_batch = 0
                    improved = validation_now()
                    # The milestone is applied after epoch 100 has been
                    # validated, so epoch 101 is the first epoch at half LR.
                    scheduler.step()
                    if improved:
                        checkpoint_now(best=True)
                    checkpoint_now()
                    event(
                        "epoch_completed",
                        variant=args.variant,
                        epoch=epoch,
                        step=step,
                        learning_rate=optimizer.param_groups[0]["lr"],
                        patience_counter=no_improvement_epochs,
                        early_stopping_triggered=stop_reason is not None,
                    )
                    if stop_reason is not None:
                        break
                    break
                if step % args.save_every == 0:
                    checkpoint_now()
                if args.max_steps is not None and step >= args.max_steps:
                    break
            del loader

        checkpoint_now()
        receipt = dict(
            status="completed",
            finished_at=utc_now(),
            variant=args.variant,
            step=step,
            full_epochs_completed=epoch,
            next_batch=next_batch,
            requested_epochs=args.epochs,
            max_steps=args.max_steps,
            train_limit=args.train_limit,
            execution_kind=(
                "bounded_training_probe"
                if args.max_steps or args.train_limit
                else "full_selected_training"
            ),
            duration_seconds=time.monotonic() - start_time,
            best_val_mse=best_val if math.isfinite(best_val) else None,
            last_validation=last_validation,
            stopped_early=stop_reason is not None,
            stop_reason=stop_reason,
            patience_counter=no_improvement_epochs,
            early_stopping_patience=args.early_stopping_patience,
            lr_drop_epoch=args.lr_drop_epoch,
            lr_drop_factor=args.lr_drop_factor,
            final_learning_rate=optimizer.param_groups[0]["lr"],
            validation_policy="epoch_end_only",
            validation_count=validation_count,
            validation_is_subset=len(val_data) < 19867,
            test_used=False,
            upstream_commit=commit,
            checkpoint=str((outdir / "last.pt").resolve()),
            checkpoint_sha256=sha256(outdir / "last.pt"),
            source_sha256=config["source_sha256"],
        )
        atomic_json(outdir / "completion.json", receipt)
        atomic_json(outdir / "progress.json", receipt)
        event("completed", **receipt)
    except BaseException as error:
        failure = dict(
            status="failed",
            time=utc_now(),
            variant=args.variant,
            error_type=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc(),
            epoch=epoch,
            next_batch=next_batch,
            step=step,
            recover_from="last.pt if present",
        )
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
                failure = dict(
                    status="failed",
                    time=utc_now(),
                    error_type=type(error).__name__,
                    error=str(error),
                    traceback=traceback.format_exc(),
                )
                atomic_json(outdir / "failure.json", failure)
                atomic_json(outdir / "progress.json", failure)
            raise
    lock.close()


if __name__ == "__main__":
    main()
