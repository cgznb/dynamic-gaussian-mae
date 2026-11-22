#!/usr/bin/env python3
"""Freeze the three live legacy batch32 best checkpoints for the half-LR continuation.

CPU-only and read-only with respect to the live training runs: best.pt is copied,
never opened for writing, and every copy is validated against the live progress
receipt before it is promoted into the immutable parents directory.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

STORE = Path("/projects/xts0030/public/cxx/gaussian_mae")
TASK = Path("/projects/xts0030/public/cxx/planned_tasks/gmae_legacy_b_batch32_halflr_20261120")
RUNS = {
    "b_countcost0": STORE / "experiments/spatial_legacy_b_dynamic_batch32_20261118/b_countcost0/joint_s12",
    "b_fixed512": STORE / "experiments/spatial_legacy_b_fixed_batch32_20261118/b_fixed512/joint_s12",
    "b_fixed1024": STORE / "experiments/spatial_legacy_b_fixed_batch32_20261118/b_fixed1024/joint_s12",
}
FIXED = {"b_countcost0": None, "b_fixed512": 512, "b_fixed1024": 1024}
PARENT_TRAINER = "b766e4a870f854e640b4a40e901ada517beb195881dd24d487f7f6e47bd9ec74"
EXPECTED_SOURCES = {
    "src/gmae.py": "b1e71a3d6cf8236e44aa26c6c7436fe8937c072cbf3792aa53a690960d67b31b",
    "src/intensity_gmae.py": "05d02ef2ecc4a55f17a23aef8bb91739a25d0dba880df1676c7ada1effeb01a0",
    "src/spatial_reader.py": "eba7b1300251ea5bd92767a187a3cf0bcb9eb5d8a12896da059b018aff63206a",
    "src/spatial_gmae.py": "c3fb11f24b45b62784916e308c114712c96ae998637ec1c7cf180b5a9d9eff70",
    "training/checkpoint_loading.py": "b778d7a194fefc5af303a472b19bf7d7e9451ffd37d9d8deb50a2a085d9610bf",
    "repro/paper_schedule.py": "c82d23a02270c8e9b379eab578ff19b6e2cc6f628189d2a470cb1508e827b9c6",
    "training/early_stopping.py": "0077eacad1aaca603767ea01ad55368be6aa51626e0c8f64448d1849004305c2",
    "training/train_dynamic.py": PARENT_TRAINER,
}
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
import torch  # noqa: E402
from repro.paper_schedule import WarmupCosineSchedule  # noqa: E402
from training.checkpoint_loading import MODEL_FORMAT_VERSION, read_checkpoint  # noqa: E402


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(path.read_text())


def validate(chain, checkpoint, reference):
    cfg = checkpoint.get("config", {})
    expected = dict(batch_size=32, gradient_accumulation=1, lr=1e-4, min_lr=1e-4,
        warmup_epochs=0., epochs=200, model_stage="dual_ca", seed=44, count_cost=0.,
        fixed_gaussians=FIXED[chain], val_seed=1044, val_samples=256,
        steps_per_epoch=5087, microbatches_per_epoch=5087)
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"{chain}: parent config {key}={cfg.get(key)!r} != {value!r}")
    if not cfg.get("joint_s12_from_scratch"):
        raise ValueError(f"{chain}: parent was not joint S12 from scratch")
    if cfg.get("source_sha256") != EXPECTED_SOURCES:
        raise ValueError(f"{chain}: parent behavioral source hashes differ")
    if (checkpoint.get("variant") != "spatial_dual_ca_v1"
            or checkpoint.get("model_stage") != "dual_ca"
            or checkpoint.get("model_format_version") != MODEL_FORMAT_VERSION):
        raise ValueError(f"{chain}: parent variant/stage/format mismatch")
    metric = checkpoint.get("best_val")
    validation = checkpoint.get("last_validation") or {}
    if (not isinstance(metric, (int, float)) or metric != validation.get("full_image_mse")
            or validation.get("step") != checkpoint.get("step") or validation.get("samples") != 256):
        raise ValueError(f"{chain}: checkpoint is not at its best validation step")
    if metric != reference:
        raise ValueError(f"{chain}: checkpoint best {metric!r} != live receipt {reference!r}")
    epoch, step, next_batch = (checkpoint[k] for k in ("epoch", "step", "next_batch"))
    if (not isinstance(epoch, int) or not isinstance(step, int) or not isinstance(next_batch, int)
            or not 0 <= epoch < 200 or not 0 < step < 200 * 5087
            or not 0 <= next_batch < 5087
            or next_batch % 1 or step != epoch * 5087 + next_batch):
        raise ValueError(f"{chain}: inconsistent optimizer boundary counters")
    WarmupCosineSchedule(1e-4, 1e-4, 0., 200, 5087).validate_state(checkpoint["lr_schedule"], step)
    groups = checkpoint.get("optimizer", {}).get("param_groups", [])
    if (not groups or not checkpoint["optimizer"].get("state")
            or any(group.get("lr") != 1e-4 or list(group.get("betas", [])) != [0.9, 0.95]
                or group.get("weight_decay") != 0.05 for group in groups)):
        raise ValueError(f"{chain}: parent optimizer policy differs")
    if checkpoint.get("count_baseline_state") is None or checkpoint.get("rng") is None:
        raise ValueError(f"{chain}: missing inherited baseline or RNG state")
    return epoch, step, next_batch, metric


def main():
    parents = TASK / "parents"
    parents.mkdir(parents=True, exist_ok=True)
    capture = dict(schema_version=1, captured_at=now(), store=str(STORE), chains={})
    for chain, live in RUNS.items():
        live_hashes = {name: digest(live / name) for name in ("config.json", "progress.json")}
        for attempt in range(5):
            progress = read(live / "progress.json")
            completion = read(live / "completion.json") if (live / "completion.json").exists() else {}
            if progress.get("status") == "completed" and completion:
                reference = completion.get("best_val_mse")
            elif progress.get("status") == "running":
                reference = progress.get("best_val")
            else:
                raise ValueError(f"{chain}: unrecognized live state {progress.get('status')!r}")
            source = live / "best.pt"
            stat = source.stat()
            temporary = parents / f".{chain}.tmp.{os.getpid()}.{time.time_ns()}"
            shutil.copyfile(source, temporary)
            checkpoint, checkpoint_hash = read_checkpoint(temporary)
            epoch, step, next_batch, metric = validate(chain, checkpoint, reference)
            progress_after = read(live / "progress.json")
            if progress_after.get("best_val") != progress.get("best_val") or progress_after.get("step") != progress.get("step"):
                temporary.unlink()
                time.sleep(4)
                continue
            destination = parents / f"{chain}_best.pt"
            os.replace(temporary, destination)
            metadata = dict(chain=chain, parent_run=str(live), step=step, epoch=epoch, next_batch=next_batch,
                best_val=metric, epoch_fraction=step / 5087,
                last_validation=dict(full_image_mse=metric, step=step, samples=256),
                config={key: checkpoint["config"].get(key) for key in (
                    "batch_size", "gradient_accumulation", "lr", "min_lr", "warmup_epochs", "epochs",
                    "model_stage", "seed", "count_cost", "fixed_gaussians", "joint_s12_from_scratch",
                    "val_seed", "val_samples")},
                source_sha256=EXPECTED_SOURCES, captured_at=now())
            (parents / f"{chain}_metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
            capture["chains"][chain] = dict(sha256=checkpoint_hash, bytes=stat.st_size,
                parent_run=str(live), parent_inode=stat.st_ino, parent_mtime_ns=stat.st_mtime_ns,
                parent_status=progress.get("status"), live_receipt_best=reference,
                captured_at=now(), live_artifacts_sha256=live_hashes)
            break
        else:
            raise RuntimeError(f"{chain}: live best checkpoint kept changing; capture aborted")
    (parents / "capture.json").write_text(json.dumps(capture, indent=2, sort_keys=True) + "\n")
    print(json.dumps(dict(status="captured", parents=str(parents), chains={
        chain: {key: value[key] for key in ("sha256", "parent_status", "live_receipt_best")}
        for chain, value in capture["chains"].items()}), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
