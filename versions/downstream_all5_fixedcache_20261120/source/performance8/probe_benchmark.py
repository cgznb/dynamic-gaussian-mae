#!/usr/bin/env python3
"""Measure small frozen-probe concurrency on one reserved CUDA GPU.

Only a fixed mask75 training feature cache is read. Probe weights and optimizer states
are discarded. Fixed synthetic landmark targets are used for throughput only;
this is not downstream fitting or evaluation and never reads held-out data.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

GIB = 1024 ** 3
BATCH_SIZE = 1024
THREADS_PER_WORKER = 2
CONTEXT_ALLOWANCE_BYTES = GIB
SAFETY_HEADROOM_BYTES = 2 * GIB
HOST_MEMORY_PER_WORKER_BYTES = 2 * GIB


def atomic_json(path, payload):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


def read_json(path):
    with Path(path).open() as stream:
        return json.load(stream)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def effective_cpu_count(affinity_count=None, quota_text=None):
    """Honor CPU affinity and a finite cgroup CPU quota, when available."""
    if affinity_count is None:
        affinity_count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    if quota_text is None:
        path = Path("/sys/fs/cgroup/cpu.max")
        if path.is_file():
            quota_text = path.read_text().strip()
        else:
            quota = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
            period = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
            if quota.is_file() and period.is_file():
                value = int(quota.read_text())
                quota_text = f"{value} {int(period.read_text())}" if value > 0 else "max 100000"
    capacity = float(affinity_count)
    if quota_text:
        quota, period = quota_text.split()
        if quota != "max" and int(quota) > 0:
            capacity = min(capacity, int(quota) / int(period))
    return capacity


def effective_host_memory(proc_text=None, cgroup_max=None, cgroup_current=None):
    """Use the smaller of host MemAvailable and the cgroup's remaining memory."""
    if proc_text is None:
        proc_text = Path("/proc/meminfo").read_text()
    available = None
    for line in proc_text.splitlines():
        if line.startswith("MemAvailable:"):
            available = int(line.split()[1]) * 1024
            break
    if available is None:
        raise RuntimeError("cannot determine host RAM budget: /proc/meminfo has no MemAvailable")
    if cgroup_max is None and cgroup_current is None:
        maximum = Path("/sys/fs/cgroup/memory.max")
        current = Path("/sys/fs/cgroup/memory.current")
        if not maximum.is_file() or not current.is_file():
            maximum = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
            current = Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
        if maximum.is_file() and current.is_file():
            cgroup_max = maximum.read_text().strip()
            cgroup_current = current.read_text().strip()
    limit = None; used = None; remaining = None
    if cgroup_current is not None:
        used = int(cgroup_current)
    if cgroup_max is not None and str(cgroup_max).strip() != "max":
        raw_limit = int(cgroup_max)
        if 0 <= raw_limit < 2 ** 60:
            if used is None:
                raise RuntimeError("finite cgroup memory limit has no usage counter")
            limit = raw_limit
            remaining = max(0, limit - used)
    effective = min(available, remaining) if remaining is not None else available
    sources = []
    if effective == available:
        sources.append("/proc/meminfo:MemAvailable")
    if remaining is not None and effective == remaining:
        sources.append("cgroup_memory_limit_minus_current")
    return {"proc_memavailable_bytes": available, "cgroup_limit_bytes": limit,
            "cgroup_current_bytes": used, "cgroup_remaining_bytes": remaining,
            "effective_available_bytes": effective, "limiting_sources": sources}


def allowed_candidates(cpu_budget, candidates=(1, 2, 4), host_memory_per_gpu=None):
    return [slots for slots in candidates if slots * THREADS_PER_WORKER <= cpu_budget
            and (host_memory_per_gpu is None or slots * HOST_MEMORY_PER_WORKER_BYTES <= host_memory_per_gpu)]


def select_candidate(candidates, relative_tolerance=0.03):
    valid = [row for row in candidates if row.get("status") == "completed" and row.get("memory_admissible")
             and math.isfinite(row.get("aggregate_samples_per_second", float("nan")))
             and row["aggregate_samples_per_second"] > 0]
    if not valid:
        raise RuntimeError("no probe concurrency candidate completed within the memory budget")
    best = max(row["aggregate_samples_per_second"] for row in valid)
    near_best = [row for row in valid if row["aggregate_samples_per_second"] >= best * (1 - relative_tolerance)]
    return min(near_best, key=lambda row: row["slots"])


def aggregate_statistics(workers, telemetry_peak_bytes=0, initial_free_bytes=None):
    start = min(row["started_monotonic"] for row in workers)
    end = max(row["finished_monotonic"] for row in workers)
    elapsed = end - start
    if elapsed <= 0:
        raise ValueError("benchmark timing interval must be positive")
    allocator_peak_sum = sum(row["peak_reserved_bytes"] for row in workers)
    conservative_peak = max(allocator_peak_sum + len(workers) * CONTEXT_ALLOWANCE_BYTES, telemetry_peak_bytes)
    required = conservative_peak + SAFETY_HEADROOM_BYTES
    available = initial_free_bytes if initial_free_bytes is not None else min(row["free_before_model_bytes"] for row in workers)
    return {"samples": sum(row["samples"] for row in workers), "measured_wall_seconds": elapsed,
            "aggregate_samples_per_second": sum(row["samples"] for row in workers) / elapsed,
            "start_skew_seconds": max(row["started_monotonic"] for row in workers) - start,
            "sum_worker_peak_reserved_bytes": allocator_peak_sum,
            "sum_worker_peak_allocated_bytes": sum(row["peak_allocated_bytes"] for row in workers),
            "sampled_all_child_process_peak_bytes": telemetry_peak_bytes,
            "context_allowance_per_worker_bytes": CONTEXT_ALLOWANCE_BYTES,
            "conservative_peak_with_context_bytes": conservative_peak,
            "safety_headroom_bytes": SAFETY_HEADROOM_BYTES, "required_memory_bytes": required,
            "available_memory_bytes": available, "memory_admissible": required <= available,
            "memory_scope": "all benchmark children; CUDA allocator peaks plus context allowance; external workloads excluded from available free memory"}


def is_cuda_oom(error):
    message = str(error).lower()
    return "out of memory" in message and ("cuda" in message or "cublas_status_alloc_failed" in message)


def cleanup_children(children, grace_seconds=5.0):
    """Terminate only process groups created by this profiler."""
    for child in children:
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + grace_seconds
    while any(child.poll() is None for child in children) and time.monotonic() < deadline:
        time.sleep(0.05)
    for child in children:
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"could not reap benchmark child {child.pid}")


def set_parent_death_signal(expected_parent):
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "PR_SET_PDEATHSIG failed")
    if os.getppid() != expected_parent:
        raise RuntimeError("profiler parent exited before worker startup")


def query_gpu(visible_gpu):
    try:
        result = subprocess.run(["nvidia-smi", f"--id={visible_gpu}", "--query-gpu=uuid,memory.total,memory.free",
                                 "--format=csv,noheader,nounits"], text=True, capture_output=True, timeout=5, check=True)
        fields = result.stdout.strip().split(",")
        if len(fields) != 3 or "\n" in result.stdout.strip():
            raise ValueError("expected exactly one GPU in telemetry")
        return {"uuid": fields[0].strip(), "total_bytes": int(fields[1]) * 1024 ** 2,
                "free_bytes": int(fields[2]) * 1024 ** 2}
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return {"unavailable": str(error)}


def sample_child_context_memory(pids):
    try:
        result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
                                 "--format=csv,noheader,nounits"], text=True, capture_output=True, timeout=5, check=True)
        total = 0; matched = set()
        for line in result.stdout.splitlines():
            fields = line.split(",")
            if len(fields) == 2 and fields[0].strip().isdigit() and int(fields[0]) in pids:
                value = fields[1].strip()
                if value.isdigit():
                    total += int(value) * 1024 ** 2; matched.add(int(fields[0]))
        return total, len(matched)
    except (OSError, subprocess.SubprocessError):
        return 0, 0


def validate_training_cache(directory):
    import numpy as np
    directory = Path(directory).resolve()
    metadata = read_json(directory / "metadata.json")
    completion = read_json(directory / "completion.json")
    if (metadata.get("split") != "train" or metadata.get("condition") != "mask75"
            or metadata.get("mask_resampled_each_epoch") is not False
            or metadata.get("mask_seed") != 1044):
        raise ValueError("probe profiling accepts only fixed mask75 training features")
    if metadata.get("execution_kind") != "full_split":
        raise ValueError("probe profiling requires a completed full training split")
    if completion.get("completed") is not True or completion.get("status") not in ("complete", "completed"):
        raise ValueError("training feature cache completion is missing or contradictory")
    if completion.get("metadata_sha256") != sha256(directory / "metadata.json"):
        raise ValueError("training feature metadata digest mismatch")
    for filename in ("spatial.npy", "names.json"):
        if completion.get("files", {}).get(filename, {}).get("sha256") != sha256(directory / filename):
            raise ValueError(f"training cache artifact digest mismatch: {filename}")
    features = np.load(directory / "spatial.npy", mmap_mode="r", allow_pickle=False)
    names = read_json(directory / "names.json")
    if features.dtype != np.dtype("float16") or features.shape != (len(names), 6144) or len(names) < BATCH_SIZE:
        raise ValueError("expected float16 training spatial features [N>=1024,6144]")
    if len(set(names)) != len(names):
        raise ValueError("duplicate training filenames")
    digest = hashlib.sha256("\n".join(names).encode()).hexdigest()
    if digest != metadata.get("names_sha256") or digest != completion.get("names_sha256"):
        raise ValueError("training filenames digest mismatch")
    return {"directory": str(directory), "count": len(names), "shape": list(features.shape),
            "metadata_sha256": sha256(directory / "metadata.json"),
            "completion_sha256": sha256(directory / "completion.json"),
            "spatial_sha256": completion["files"]["spatial.npy"]["sha256"],
            "model_id": metadata.get("model_id"), "extraction_signature": metadata.get("extraction_signature")}


def worker_main(args):
    directory = Path(args.candidate_dir)
    result_path = directory / f"worker_{args.worker_index}.json"
    try:
        set_parent_death_signal(args.parent_pid)
        if args.lock_fd is not None:
            os.fstat(args.lock_fd)
        import numpy as np
        import torch
        from torch import nn
        sys.path.insert(0, str(Path(args.source).resolve()))
        from train_probe import fit_standardizer, feature_batch
        torch.set_num_threads(THREADS_PER_WORKER)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("each profiler worker must see exactly one available CUDA GPU")
        torch.cuda.set_device(0)
        torch.manual_seed(7000 + args.worker_index)
        setup_started = time.monotonic()
        features = np.load(Path(args.train_cache) / "spatial.npy", mmap_mode="r", allow_pickle=False)
        if features.ndim != 2 or features.shape[1] != 6144 or features.dtype != np.float16:
            raise ValueError("unexpected spatial feature layout")
        selected = np.arange(len(features), dtype=np.int64)
        mean, std = fit_standardizer(features, selected)
        cache = type("Cache", (), {"features": features})()
        free_before, total_memory = torch.cuda.mem_get_info(0)
        device = torch.device("cuda:0")
        head = (nn.Sequential(nn.Linear(6144, 256), nn.GELU(), nn.Dropout(.1), nn.Linear(256, 10))
                if args.head == 'mlp' else nn.Linear(6144, 10)).to(device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
        loss_fn = nn.SmoothL1Loss()
        # Targets are intentionally synthetic: no held-out data or labels read.
        target_row = np.asarray([.3, .35, .7, .35, .5, .5, .35, .7, .65, .7], dtype=np.float32)
        targets = np.tile(target_row, (len(features), 1))
        rng = np.random.default_rng(7000 + args.worker_index)
        order = rng.permutation(selected); cursor = 0

        def update():
            nonlocal cursor, order
            if cursor + BATCH_SIZE > len(order):
                order = rng.permutation(selected); cursor = 0
            indices = order[cursor:cursor + BATCH_SIZE]; cursor += BATCH_SIZE
            x = feature_batch(cache, indices, mean, std, device)
            y = torch.from_numpy(np.ascontiguousarray(targets[indices])).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(head(x), y)
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite probe benchmark loss")
            loss.backward(); optimizer.step()
            return float(loss.detach())

        for _ in range(args.warmup_steps):
            update()
        torch.cuda.synchronize()
        setup_seconds = time.monotonic() - setup_started
        atomic_json(directory / f"ready_{args.worker_index}.json",
                    {"token": args.run_token, "pid": os.getpid(), "setup_seconds": setup_seconds})
        barrier_path = directory / "start.json"
        wait_deadline = time.monotonic() + args.setup_timeout
        while not barrier_path.exists():
            if os.getppid() != args.parent_pid:
                raise RuntimeError("profiler parent disappeared")
            if time.monotonic() > wait_deadline:
                raise TimeoutError("timed out waiting for the shared benchmark barrier")
            time.sleep(.02)
        barrier = read_json(barrier_path)
        if barrier.get("token") != args.run_token:
            raise ValueError("stale benchmark barrier token")
        while time.monotonic() < barrier["start_monotonic"]:
            time.sleep(min(.01, max(0, barrier["start_monotonic"] - time.monotonic())))
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.monotonic(); steps = 0; last_loss = None
        while time.monotonic() - started < args.seconds or steps < args.min_steps:
            if os.getppid() != args.parent_pid:
                raise RuntimeError("profiler parent disappeared")
            last_loss = update(); steps += 1
        torch.cuda.synchronize()
        finished = time.monotonic()
        result = {"status": "completed", "token": args.run_token, "pid": os.getpid(),
                  "worker_index": args.worker_index, "steps": steps, "samples": steps * BATCH_SIZE,
                  "batch_size": BATCH_SIZE, "threads": THREADS_PER_WORKER,
                  "started_monotonic": started, "finished_monotonic": finished,
                  "seconds": finished - started, "setup_seconds": setup_seconds,
                  "samples_per_second": steps * BATCH_SIZE / (finished - started), "last_loss": last_loss,
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                  "free_before_model_bytes": free_before, "gpu_total_bytes": total_memory,
                  "synthetic_targets": True, "formal_training_or_evaluation": False}
        atomic_json(result_path, result)
        return 0
    except BaseException as error:
        atomic_json(result_path, {"status": "oom" if is_cuda_oom(error) else "failed",
                    "token": args.run_token, "pid": os.getpid(), "worker_index": args.worker_index,
                    "error_type": type(error).__name__, "error": str(error)})
        return 42 if is_cuda_oom(error) else 1


def run_candidate(args, slots, directory, visible_gpu):
    directory.mkdir(parents=True, exist_ok=False)
    token = uuid.uuid4().hex
    children = []; logs = []
    gpu_before = query_gpu(visible_gpu)
    telemetry_peak = 0; telemetry_max_matched = 0
    try:
        for index in range(slots):
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--source", args.source,
                       "--train-cache", args.train_cache, "--outdir", args.outdir,
                       "--head", args.head,
                       "--candidate-dir", str(directory), "--worker-index", str(index),
                       "--parent-pid", str(os.getpid()), "--run-token", token,
                       "--seconds", str(args.seconds), "--min-steps", str(args.min_steps),
                       "--warmup-steps", str(args.warmup_steps), "--setup-timeout", str(args.setup_timeout)]
            pass_fds = ()
            if args.lock_fd is not None:
                command.extend(["--lock-fd", str(args.lock_fd)]); pass_fds = (args.lock_fd,)
            environment = dict(os.environ, OMP_NUM_THREADS=str(THREADS_PER_WORKER),
                               MKL_NUM_THREADS=str(THREADS_PER_WORKER), OPENBLAS_NUM_THREADS=str(THREADS_PER_WORKER))
            log = (directory / f"worker_{index}.log").open("w"); logs.append(log)
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment,
                                     pass_fds=pass_fds, start_new_session=True)
            children.append(child)
        setup_deadline = time.monotonic() + args.setup_timeout
        barrier_written = False; measured_deadline = None
        while True:
            results = [read_json(directory / f"worker_{index}.json")
                       for index in range(slots) if (directory / f"worker_{index}.json").exists()]
            if any(row.get("token") != token for row in results):
                raise RuntimeError("stale worker result token")
            failed = [row for row in results if row["status"] != "completed"]
            if failed:
                if all(row["status"] == "oom" for row in failed):
                    return {"slots": slots, "status": "oom", "workers": results, "gpu_before": gpu_before}
                raise RuntimeError(f"probe candidate {slots} failed: {failed}")
            for index, child in enumerate(children):
                if child.poll() is not None and not (directory / f"worker_{index}.json").exists():
                    raise RuntimeError(f"probe child {index} exited {child.returncode} without a result; see {directory}")
            if not barrier_written:
                ready = [read_json(directory / f"ready_{index}.json") for index in range(slots)
                         if (directory / f"ready_{index}.json").exists()]
                if any(row.get("token") != token for row in ready):
                    raise RuntimeError("stale worker readiness token")
                if len(ready) == slots:
                    start = time.monotonic() + .3
                    atomic_json(directory / "start.json", {"token": token, "start_monotonic": start})
                    barrier_written = True
                    measured_deadline = start + max(60, args.seconds * 6)
                elif time.monotonic() > setup_deadline:
                    raise TimeoutError(f"probe candidate {slots} did not finish startup within {args.setup_timeout}s")
            if barrier_written:
                memory, matched = sample_child_context_memory({child.pid for child in children})
                telemetry_peak = max(telemetry_peak, memory); telemetry_max_matched = max(telemetry_max_matched, matched)
                if len(results) == slots:
                    stats = aggregate_statistics(results, telemetry_peak, gpu_before.get("free_bytes"))
                    if stats["start_skew_seconds"] > max(.5, args.seconds * .05):
                        raise RuntimeError(f"worker start skew too large for a valid comparison: {stats['start_skew_seconds']:.3f}s")
                    return {"slots": slots, "status": "completed", "workers": results,
                            "gpu_before": gpu_before, "telemetry_max_matched_children": telemetry_max_matched, **stats}
                if time.monotonic() > measured_deadline:
                    raise TimeoutError(f"probe candidate {slots} timed out after its synchronized start")
            time.sleep(.25)
    finally:
        cleanup_children(children)
        for log in logs:
            log.close()


@contextmanager
def profiler_lock(directory):
    with (directory / ".probe_profile.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another probe profiler owns this output directory") from error
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def run_profile(args):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible or visible == "-1":
        raise ValueError("set CUDA_VISIBLE_DEVICES to exactly one reserved physical GPU")
    if args.lock_fd is not None:
        os.fstat(args.lock_fd)
    available_cpus = effective_cpu_count()
    budget = args.cpu_budget if args.cpu_budget is not None else math.floor(available_cpus / args.sharing_gpus)
    if budget <= 0 or budget > available_cpus:
        raise ValueError(f"invalid per-GPU CPU budget {budget}; effective CPU capacity is {available_cpus}")
    host_memory = effective_host_memory()
    host_per_gpu = host_memory["effective_available_bytes"] // args.sharing_gpus
    allowed = allowed_candidates(budget, host_memory_per_gpu=host_per_gpu)
    if not allowed:
        raise ValueError(f"at least {THREADS_PER_WORKER} CPU cores and {HOST_MEMORY_PER_WORKER_BYTES} host RAM bytes per GPU are required; "
                         f"actual budgets are {budget} cores and {host_per_gpu} bytes after sharing across {args.sharing_gpus} GPUs; "
                         f"RAM limiting sources: {host_memory['limiting_sources']}")
    source = Path(args.source).resolve()
    for name in ("train_probe.py", "metrics.py", "data.py"):
        if not (source / name).is_file():
            raise ValueError(f"missing probe source: {source / name}")
    cache = validate_training_cache(args.train_cache)
    outdir = Path(args.outdir).resolve(); outdir.mkdir(parents=True, exist_ok=True)
    report = {"schema_version": 1, "status": "profiling", "completed": False,
              "execution_kind": "discarded_probe_throughput_benchmark", "formal_training_or_evaluation": False,
              "test_read": False, "source": str(source), "train_cache": cache,
              "source_sha256": {name: sha256(source / name) for name in ("train_probe.py", "metrics.py", "data.py")},
              "benchmark_source_sha256": sha256(Path(__file__)), "visible_gpu": visible,
              "effective_cpu_capacity": available_cpus, "cpu_budget_per_gpu": budget,
              "host_memory": host_memory, "host_memory_budget_per_gpu_bytes": host_per_gpu,
              "host_memory_per_worker_bytes": HOST_MEMORY_PER_WORKER_BYTES,
              "sharing_gpus": args.sharing_gpus, "threads_per_worker": THREADS_PER_WORKER,
              "batch_size": BATCH_SIZE, "timed_seconds_minimum": args.seconds,
              "warmup_steps": args.warmup_steps, "relative_selection_tolerance": args.tolerance,
              "synthetic_targets": True, "head": args.head, "loss": "SmoothL1",
              "optimizer": {"name": "AdamW", "lr": .001, "weight_decay": .01},
              "timing_scope": "concurrent training batches including real mmap gathers, CPU float32 standardization, CPU-to-GPU copies, forward/backward/AdamW; initialization, one-time statistics fitting and validation metrics excluded",
              "candidates": []}
    with profiler_lock(outdir):
        trial_root = outdir / "trials" / uuid.uuid4().hex
        trial_root.mkdir(parents=True)
        try:
            first_oom = None
            for slots in (1, 2, 4):
                if slots not in allowed:
                    reasons = []
                    if slots * THREADS_PER_WORKER > budget:
                        reasons.append("cpu_budget")
                    if slots * HOST_MEMORY_PER_WORKER_BYTES > host_per_gpu:
                        reasons.append("host_memory_budget")
                    row = {"slots": slots, "status": "skipped_resource_budget", "limiting_resources": reasons,
                           "required_cpu_cores": slots * THREADS_PER_WORKER,
                           "required_host_memory_bytes": slots * HOST_MEMORY_PER_WORKER_BYTES}
                elif first_oom is not None and slots > first_oom:
                    row = {"slots": slots, "status": "skipped_after_smaller_candidate_oom"}
                else:
                    print(json.dumps({"event": "probe_candidate_start", "slots": slots}), flush=True)
                    row = run_candidate(args, slots, trial_root / f"slots_{slots}", visible)
                    if row["status"] == "oom":
                        first_oom = slots
                report["candidates"].append(row)
                atomic_json(outdir / "progress.json", report)
                print(json.dumps({"event": "probe_candidate_done", "slots": slots, "status": row["status"],
                                  "samples_per_second": row.get("aggregate_samples_per_second")}), flush=True)
            selected = select_candidate(report["candidates"], args.tolerance)
            for name, expected in report["source_sha256"].items():
                if sha256(source / name) != expected:
                    raise RuntimeError(f"probe source changed during profiling: {name}")
            if sha256(Path(__file__)) != report["benchmark_source_sha256"]:
                raise RuntimeError("probe benchmark source changed during profiling")
            for name, key in (("metadata.json", "metadata_sha256"), ("completion.json", "completion_sha256")):
                if sha256(Path(cache["directory"]) / name) != cache[key]:
                    raise RuntimeError(f"training cache {name} changed during profiling")
            report.update(status="completed", completed=True, probe_slots_per_gpu=selected["slots"],
                          selected_aggregate_samples_per_second=selected["aggregate_samples_per_second"],
                          selected_required_memory_bytes=selected["required_memory_bytes"],
                          selected_cpu_cores_per_gpu=selected["slots"] * THREADS_PER_WORKER,
                          selected_host_memory_budget_bytes=selected["slots"] * HOST_MEMORY_PER_WORKER_BYTES,
                          source_and_cache_receipts_stable=True,
                          selection_rule="highest measured aggregate throughput; within tolerance prefer fewer workers; enforce CPU, host RAM and GPU memory budgets")
            atomic_json(outdir / "profile.json", report)
            return report
        except BaseException as error:
            report.update(status="failed", completed=False, error_type=type(error).__name__, error=str(error))
            atomic_json(outdir / "profile.json", report)
            raise


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--train-cache", required=True)
    parser.add_argument("--head", choices=('linear', 'mlp'), default='linear')
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--lock-fd", type=int)
    parser.add_argument("--cpu-budget", type=int, help="CPU cores reserved for this GPU's probe workers")
    parser.add_argument("--sharing-gpus", type=int, default=8)
    parser.add_argument("--seconds", type=float, default=12.)
    parser.add_argument("--min-steps", type=int, default=20)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--setup-timeout", type=float, default=240.)
    parser.add_argument("--tolerance", type=float, default=.03)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--candidate-dir", help=argparse.SUPPRESS)
    parser.add_argument("--worker-index", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--parent-pid", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--run-token", help=argparse.SUPPRESS)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.seconds <= 0 or args.min_steps <= 0 or args.warmup_steps < 1 or args.setup_timeout <= 0 or args.sharing_gpus < 1 or not 0 <= args.tolerance < 1:
        raise ValueError("invalid benchmark timing, CPU sharing or selection arguments")
    if args.worker:
        return worker_main(args)
    old_handlers = {}
    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f"probe profiler interrupted by signal {signum}")
    for signum in (signal.SIGINT, signal.SIGTERM):
        old_handlers[signum] = signal.signal(signum, interrupted)
    try:
        run_profile(args)
        return 0
    finally:
        for signum, handler in old_handlers.items():
            signal.signal(signum, handler)


if __name__ == "__main__":
    raise SystemExit(main())
