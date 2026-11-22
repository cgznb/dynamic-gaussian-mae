#!/usr/bin/env python3
"""Measure validation-only encoder throughput on one parent-selected CUDA GPU.

This module does not modify the sealed source, checkpoint, scientific protocol,
or feature caches. The parent should launch each device's benchmark separately
with CUDA_VISIBLE_DEVICES restricted to one GPU.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time


CANDIDATE_BATCH_SIZES = (16, 32, 64, 128, 256)
MEMORY_FRACTION = .75
NUMERICAL_ATOL = 1e-5
NUMERICAL_RTOL = 1e-4


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def is_cuda_oom(error):
    """Recover CUDA allocation exhaustion only; propagate other runtime faults."""
    import torch
    return (isinstance(error, torch.cuda.OutOfMemoryError)
            or (isinstance(error, RuntimeError) and "cuda out of memory" in str(error).lower()))


def select_extract_candidate(candidates, initial_free_bytes, memory_fraction=MEMORY_FRACTION):
    """Choose highest measured throughput strictly below the reservation limit."""
    if initial_free_bytes <= 0 or not 0 < memory_fraction < 1:
        raise ValueError("Initial free bytes must be positive and memory fraction in (0,1)")
    references = [row for row in candidates if row.get("batch_size") == 16
                  and row.get("status") == "measured" and row.get("measured_images", 0) > 0
                  and isinstance(row.get("images_per_second"), (int, float))
                  and math.isfinite(row["images_per_second"]) and row["images_per_second"] > 0
                  and row.get("numerical_check", {}).get("passed") is True
                  and row.get("numerical_check", {}).get("reference_batch_size") == 16]
    if len(references) != 1:
        raise RuntimeError("One successfully measured batch16 numerical reference is required")
    limit = initial_free_bytes * memory_fraction
    accepted = []
    for candidate in candidates:
        throughput = candidate.get("images_per_second")
        peak = candidate.get("peak_reserved_bytes")
        if (candidate.get("status") == "measured" and isinstance(throughput, (int, float))
                and math.isfinite(throughput) and throughput > 0
                and isinstance(peak, (int, float)) and math.isfinite(peak)
                and 0 <= peak < limit and candidate.get("measured_images", 0) > 0
                and candidate.get("numerical_check", {}).get("passed") is True
                and candidate.get("numerical_check", {}).get("reference_batch_size") == 16):
            accepted.append(candidate)
    if not accepted:
        raise RuntimeError("No measured batch fits the 75% initial-free-memory limit")
    return max(accepted, key=lambda item: (item["images_per_second"], -item["batch_size"]))


def compare_feature_arrays(reference, observed, atol=NUMERICAL_ATOL, rtol=NUMERICAL_RTOL):
    """Compare matching, ordered FP32 readouts; near-zero errors use abs tolerance."""
    import numpy as np
    result = dict(reference_batch_size=16, atol=atol, rtol=rtol,
                  relative_error_denominator_floor=1e-12, features={}, passed=True)
    for feature in ("global", "cls", "mean_cls", "spatial"):
        left, right = np.asarray(reference[feature]), np.asarray(observed[feature])
        if left.shape != right.shape or left.ndim != 2 or left.size == 0:
            raise ValueError(f"Numerical comparison requires matching nonempty ordered {feature} arrays")
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            raise ValueError(f"Nonfinite numerical comparison input: {feature}")
        difference = np.abs(right.astype(np.float64) - left.astype(np.float64))
        close = bool(np.allclose(right, left, rtol=rtol, atol=atol))
        stored_difference = np.abs(right.astype(np.float16).astype(np.float32)
                                   - left.astype(np.float16).astype(np.float32))
        result["features"][feature] = dict(shape=list(left.shape), allclose=close,
            max_abs=float(difference.max()),
            max_rel=float((difference / np.maximum(np.abs(left), 1e-12)).max()),
            float16_storage_max_abs=float(stored_difference.max()),
            float16_storage_changed_values=int(np.count_nonzero(stored_difference)))
        result["passed"] = result["passed"] and close
    return result


def _load_source_module(source, filename):
    path = Path(source) / filename
    unique_name = "_performance8_" + filename.removesuffix(".py") + "_" + sha256(path)[:12]
    spec = importlib.util.spec_from_file_location(unique_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load source module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = module
    spec.loader.exec_module(module)
    return module


def validation_names(data_module, data_root, count):
    """Read only the partition and validation images, without task annotations."""
    if count < max(CANDIDATE_BATCH_SIZES):
        raise ValueError("At least 256 validation images are required to measure every candidate")
    path = Path(data_root) / "list_eval_partition.txt"
    hashes = data_module.file_hashes(path)
    if hashes["md5"] != data_module.OFFICIAL_MD5[path.name]:
        raise ValueError("Official CelebA partition MD5 mismatch")
    partitions = data_module._read_partitions(path)
    counts = {part: sum(value == part for value in partitions.values()) for part in (0, 1, 2)}
    if counts != data_module.OFFICIAL_SPLIT_COUNTS:
        raise ValueError("Official CelebA partition counts differ")
    names = sorted(name for name, part in partitions.items() if part == 1)[:count]
    if len(names) != count:
        raise ValueError("Not enough official validation images for this profile")
    return names, hashes


def _run_pass(torch, np, loader, model, encoder_module, mask_seed, expected_names, capture=False):
    """Match original extraction numerics and CPU readout conversion, no writes."""
    seen = 0
    captured = {key: [] for key in ("global", "cls", "mean_cls", "spatial")} if capture else None
    with torch.inference_mode():
        for images, names in loader:
            if list(names) != expected_names[seen:seen + len(images)]:
                raise RuntimeError("Benchmark filename order differs from the shared validation manifest")
            images = images.to("cuda:0", dtype=torch.float32, non_blocking=True)
            mask = encoder_module.make_visible_mask(names, "clean", mask_seed, model.num_patches, "cuda:0")
            features = model(images, mask)
            for name in ("global", "cls", "mean_cls", "spatial"):
                values = features[name].float().cpu().numpy()
                if not np.isfinite(values).all() or np.any(np.abs(values) > np.finfo(np.float16).max):
                    raise ValueError(f"Nonfinite or float16-overflowing benchmark features: {name}")
                if capture:
                    captured[name].append(values.copy())
                # Formal extraction stores this representation in mmap arrays.
                # Here only conversion is exercised, never a formal cache write.
                converted = values.astype(np.float16)
                del converted, values
            seen += len(images)
            del features, images, mask
    if capture:
        return seen, {name: np.concatenate(blocks, axis=0) for name, blocks in captured.items()}
    return seen


def _measure_candidate(torch, np, data_module, encoder_module, model, names, args, batch_size,
                       reference_features=None):
    from torch.utils.data import DataLoader
    loader = DataLoader(data_module.CelebADataset(args.data_root, names), batch_size=batch_size,
                        shuffle=False, num_workers=args.workers, pin_memory=True,
                        persistent_workers=args.workers > 0)
    try:
        # Every candidate sees the same warmup images, then the same two complete
        # validation passes. Loader workers, image decoding and transfers are real.
        warmup_images, warmup_features = _run_pass(torch, np, loader, model, encoder_module,
                                                  args.mask_seed, names, capture=True)
        if batch_size != 16 and reference_features is None:
            raise RuntimeError("Batch16 must finish successfully before measuring other candidates")
        numerical_check = compare_feature_arrays(
            warmup_features if batch_size == 16 else reference_features, warmup_features)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        measured_images = 0
        for _ in range(args.repeats):
            measured_images += _run_pass(torch, np, loader, model, encoder_module, args.mask_seed, names)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        if warmup_images != len(names) or measured_images != len(names) * args.repeats:
            raise RuntimeError("Benchmark image counts differ between candidates")
        return dict(batch_size=batch_size, status="measured", warmup_images=warmup_images,
                    measured_images=measured_images, measured_passes=args.repeats,
                    measured_batches=math.ceil(len(names) / batch_size) * args.repeats,
                    elapsed_seconds=elapsed, images_per_second=measured_images / elapsed,
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    numerical_check=numerical_check, _warmup_features=warmup_features)
    finally:
        # Explicit shutdown prevents one candidate's prefetched image workers
        # from competing with the next candidate or retaining its inherited lock.
        iterator = getattr(loader, "_iterator", None)
        if iterator is not None:
            iterator._shutdown_workers()
        del loader


def _attempt_candidate(torch, np, data_module, encoder_module, model, names, args, batch_size,
                       reference_features=None):
    try:
        return _measure_candidate(torch, np, data_module, encoder_module, model, names, args, batch_size,
                                  reference_features)
    except RuntimeError as error:
        if not is_cuda_oom(error):
            raise
        result = dict(batch_size=batch_size, status="cuda_oom", error=str(error),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    measured_images=0, images_per_second=None)
        # The failed forward's traceback owns frame locals, including tensors.
        # Preserve text/peak telemetry, then release those frames before the
        # caller collects cycles and empties CUDA's cache for fallback selection.
        error.__traceback__ = None
        return result


def benchmark_extract(args):
    import numpy as np
    import torch
    if args.workers < 0 or args.workers > 4 or args.repeats < 2 or args.samples < 256:
        raise ValueError("Use workers 0..4, at least 2 measured passes and at least 256 validation images")
    if args.samples % 256:
        raise ValueError("samples must be a multiple of 256 so all candidates have full batches")
    if args.lock_fd is not None:
        os.fstat(args.lock_fd)  # Verify parent's inherited lock remains open.
    source, checkpoint = Path(args.source).resolve(), Path(args.checkpoint).resolve()
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / ".benchmark.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another benchmark owns {outdir}") from error
        if (outdir / "profile.json").exists():
            raise FileExistsError(f"Preserve the existing profile; use a fresh directory: {outdir}")
        started_at = utc_now()
        wall_start = time.perf_counter()
        sys.dont_write_bytecode = True
        hashes = {name: sha256(source / name) for name in ("data.py", "encoder.py", "extract.py")}
        data_module = _load_source_module(source, "data.py")
        encoder_module = _load_source_module(source, "encoder.py")
        names, partition_hashes = validation_names(data_module, args.data_root, args.samples)
        checkpoint_sha256 = sha256(checkpoint)
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Parent must expose exactly one CUDA GPU to each benchmark")
        torch.cuda.set_device(0)
        torch.cuda.empty_cache()
        initial_free, total_bytes = torch.cuda.mem_get_info()
        model = encoder_module.FrozenEncoder.load(checkpoint).to("cuda:0").eval()
        if sha256(checkpoint) != checkpoint_sha256:
            raise RuntimeError("Checkpoint changed during benchmark load")
        profile = dict(schema_version=1, mode="extract", status="running", completed=False,
                       started_at=started_at, gpu_name=torch.cuda.get_device_name(0),
                       cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                       initial_free_bytes=initial_free, device_total_bytes=total_bytes,
                       memory_fraction=MEMORY_FRACTION, memory_limit_bytes=initial_free * MEMORY_FRACTION,
                       source=str(source), source_sha256=hashes, checkpoint=str(checkpoint),
                       checkpoint_sha256=checkpoint_sha256, data_root=str(Path(args.data_root).resolve()),
                       partition_hashes=partition_hashes, split="val", condition="clean",
                       names_sha256=hashlib.sha256("\n".join(names).encode()).hexdigest(),
                       sample_count=len(names), warmup_passes=1, measured_passes=args.repeats,
                       mask_seed=args.mask_seed, mask_protocol=encoder_module.MASK_PROTOCOL,
                       feature_protocol=encoder_module.FEATURE_PROTOCOL,
                       numeric_precision="float32_tf32_disabled", workers=args.workers, torch_threads=2,
                       numerical_validation=dict(reference_batch_size=16, atol=NUMERICAL_ATOL,
                            rtol=NUMERICAL_RTOL, source="same ordered warmup images; no additional GPU forwards"),
                       torch_version=str(torch.__version__), numpy_version=np.__version__,
                       timing_scope="real validation image loading + encoder + CPU float16 conversion; excludes formal cache writes",
                       test_images_read=False, task_annotations_read=False, formal_cache_written=False,
                       inherited_parent_lock=args.lock_fd is not None,
                       parent_lock_lifetime="kept open through benchmark; forked loader workers inherit and close at explicit shutdown",
                       candidates=[])
        atomic_json(outdir / "progress.json", profile)
        reference_features = None
        for batch_size in CANDIDATE_BATCH_SIZES:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            result = _attempt_candidate(torch, np, data_module, encoder_module, model, names, args, batch_size,
                                        reference_features)
            warmup_features = result.pop("_warmup_features", None)
            if batch_size == 16 and result["status"] == "measured":
                reference_features = warmup_features
            del warmup_features
            result["within_memory_limit"] = result["peak_reserved_bytes"] < profile["memory_limit_bytes"]
            profile["candidates"].append(result)
            profile["wall_seconds_so_far"] = time.perf_counter() - wall_start
            atomic_json(outdir / "progress.json", profile)
            print(json.dumps(result, sort_keys=True), flush=True)
            # Once a batch exhausts CUDA memory, larger candidates cannot be a
            # safe promotion under this same model/shape. Keep prior measured
            # candidates as the fallback and record all unattempted larger sizes.
            if result["status"] == "cuda_oom":
                for larger in CANDIDATE_BATCH_SIZES:
                    if larger > batch_size:
                        profile["candidates"].append(dict(batch_size=larger, status="skipped_after_cuda_oom",
                                                          reason=f"batch{batch_size}exhaustedCUDAmemory"))
                gc.collect()
                torch.cuda.empty_cache()
                break
        selected = select_extract_candidate(profile["candidates"], initial_free)
        if {name: sha256(source / name) for name in hashes} != hashes:
            raise RuntimeError("Source changed during benchmark")
        if sha256(checkpoint) != checkpoint_sha256:
            raise RuntimeError("Checkpoint changed during benchmark")
        profile.update(status="complete", completed=True, completed_at=utc_now(),
                       wall_seconds=time.perf_counter() - wall_start,
                       extract_batch_size=selected["batch_size"],
                       selected_images_per_second=selected["images_per_second"],
                       selected_peak_reserved_bytes=selected["peak_reserved_bytes"],
                       selection="highest measured throughput passing batch16 FP32 comparison and peak reserved strictly below 75% initial free bytes")
        atomic_json(outdir / "profile.json", profile)
        atomic_json(outdir / "progress.json", profile)
        return profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--mode", choices=("extract", "probe"), default="extract")
    parser.add_argument("--train-cache", type=Path)
    parser.add_argument("--lock-fd", type=int)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--mask-seed", type=int, default=1044)
    args = parser.parse_args()
    if args.mode == "probe":
        raise NotImplementedError("Probe concurrency profiling is provided by the separate probe benchmark module")
    try:
        profile = benchmark_extract(args)
    except BaseException as error:
        args.outdir.mkdir(parents=True, exist_ok=True)
        atomic_json(args.outdir / "failure.json", dict(completed=False, failed_at=utc_now(), error=repr(error)))
        raise
    print(json.dumps(dict(profile=str(args.outdir / "profile.json"), extract_batch_size=profile["extract_batch_size"],
                          images_per_second=profile["selected_images_per_second"])), flush=True)


if __name__ == "__main__":
    main()
