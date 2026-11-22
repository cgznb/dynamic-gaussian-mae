#!/usr/bin/env python3
"""Evaluate a saved gain controller on an independent official CelebA split."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.train_dynamic import CelebA, atomic_json, names_hash, parse_partitions
from training.train_gain import SOURCE_FILES, evaluate, load_gain_bundle, sha256


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("image-dir", "partition-file", "teacher-checkpoint", "gain-checkpoint", "outdir"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--val-samples", type=int, default=256)
    parser.add_argument("--val-seed", type=int, default=1044)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--memory-fraction", type=float, default=.75,
        help="CUDA allocator limit, applied before loading the teacher and gain predictor")
    parser.add_argument("--gain-max-rounds", type=int, default=None,
        help="Optional recorded override; zero exactly evaluates S2 base inference")
    parser.add_argument("--count-cost", type=float, default=None, help="Optional recorded threshold override")
    parser.add_argument("--reference-budget", type=float, default=None, help="Optional recorded threshold override")
    args = parser.parse_args(argv)
    if min(args.val_samples, args.batch_size, args.threads) < 1 or args.workers < 0:
        parser.error("sample count, batch size and threads must be positive; workers must be nonnegative")
    if not math.isfinite(args.memory_fraction) or not 0 < args.memory_fraction <= 1:
        parser.error("memory-fraction must be finite and in (0,1]")
    if args.gain_max_rounds is not None and args.gain_max_rounds < 0:
        parser.error("gain-max-rounds must be nonnegative")
    if args.count_cost is not None and (not math.isfinite(args.count_cost) or args.count_cost < 0):
        parser.error("count-cost must be finite nonnegative")
    if args.reference_budget is not None and (not math.isfinite(args.reference_budget) or args.reference_budget <= 0):
        parser.error("reference-budget must be finite positive")
    if args.split == "test" and any(value is not None for value in
            (args.gain_max_rounds, args.count_cost, args.reference_budget)):
        parser.error("Test evaluation must use checkpoint settings; choose overrides using validation only")
    return args


def main():
    args = arguments()
    torch.set_num_threads(args.threads)
    # Match the S3 label generator's complete FP32 numeric policy before any
    # checkpoint tensors are moved to the target device.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    teacher, predictor, saved_config, checkpoint = load_gain_bundle(
        args.teacher_checkpoint, args.gain_checkpoint, args.device)
    overrides = {}
    for argument, field in (("gain_max_rounds", "max_rounds"), ("count_cost", "count_cost"),
                            ("reference_budget", "reference_budget")):
        value = getattr(args, argument)
        if value is not None:
            overrides[field] = value
    config = replace(saved_config, **overrides)
    partitions = parse_partitions(args.partition_file)
    names = partitions[1 if args.split == "validation" else 2][:args.val_samples]
    if not names:
        raise ValueError("No evaluation samples")
    outdir = args.outdir.resolve()
    if (outdir / "evaluation.json").exists():
        raise SystemExit("Evaluation output already exists; choose a new --outdir")
    if outdir in {args.teacher_checkpoint.resolve().parent, args.gain_checkpoint.resolve().parent}:
        raise SystemExit("Use a separate evaluation directory")
    outdir.mkdir(parents=True, exist_ok=True)
    result = evaluate(teacher, predictor, CelebA(args.image_dir, names), args, config,
        outdir=outdir / "visualizations", step=checkpoint["step"])
    record = dict(status="completed", split=args.split, model_stage="gain",
        device=str(device), memory_fraction=args.memory_fraction,
        teacher_numeric_policy="fp32_no_autocast_no_tf32",
        evaluation_source_sha256={name: sha256(ROOT / name)
            for name in (*SOURCE_FILES, "scripts/eval_gain.py")},
        teacher_checkpoint_sha256=sha256(args.teacher_checkpoint),
        gain_checkpoint_sha256=sha256(args.gain_checkpoint),
        checkpoint_gain_config=asdict(saved_config), effective_gain_config=asdict(config),
        recorded_overrides=overrides, block_size_override_allowed=False,
        partition_sha256=sha256(args.partition_file), selected_names_sha256=names_hash(names),
        selected_names=names, checkpoint_selection=False, metrics=result)
    atomic_json(outdir / "evaluation.json", record)
    import json
    print(json.dumps(record, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
