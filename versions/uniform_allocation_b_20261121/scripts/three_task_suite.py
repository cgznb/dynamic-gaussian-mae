#!/usr/bin/env python3
"""Prepare and supervise three uniform-allocation B runs on two GPUs.

The first selected idle GPU runs the dynamic and fixed-512 jobs concurrently;
the second selected idle GPU runs fixed-1024.  Each job is an independent
single-GPU process with its own output directory, lock, CUDA allocator cap and
capacity profile.  No existing GPU process is stopped or adopted.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
from run_spatial_stages import (StageController, digest_file, digest_json, gpu_inventory,
    now, process_identity, read_json, same_process, write_json)

STORE = Path("/projects/xts0030/public/cxx/gaussian_mae")
DEFAULT_OUTDIR = STORE / "experiments/uniform_allocation_b_20261121_2gpu_3tasks"
TRAIN_IMAGES = 162770
PHYSICAL_BATCH = 4
GRADIENT_ACCUMULATION = 8
STEPS_PER_EPOCH = math.ceil(math.ceil(TRAIN_IMAGES / PHYSICAL_BATCH) / GRADIENT_ACCUMULATION)
VALIDATION_EVERY = STEPS_PER_EPOCH
TASKS = (
    dict(name="dynamic_uniform_countcost0", gpu_slot=0, fixed=None, memory_fraction=.40),
    dict(name="fixed512_uniform", gpu_slot=0, fixed=512, memory_fraction=.40),
    dict(name="fixed1024_uniform", gpu_slot=1, fixed=1024, memory_fraction=.80),
)
SOURCE_FILES = (
    "src/gmae.py", "src/intensity_gmae.py", "src/spatial_reader.py", "src/spatial_gmae.py",
    "training/train_dynamic.py", "training/checkpoint_loading.py", "training/early_stopping.py",
    "repro/paper_schedule.py", "scripts/profile_spatial_training.py", "scripts/run_spatial_stages.py",
)
# These are the sources imported and hashed by the CUDA profile child.  The
# staged controller remains in the full source seal above, but it is not
# imported by the profile process and therefore cannot appear in its receipt.
PROFILE_SOURCE_FILES = tuple(name for name in SOURCE_FILES
                             if name != "scripts/run_spatial_stages.py")


def sha256(path: Path) -> str:
    return digest_file(path)


def source_hashes() -> dict[str, str]:
    result = {}
    for relative in SOURCE_FILES:
        path = (ROOT / relative).resolve()
        if not path.is_file() or not path.is_relative_to(ROOT):
            raise FileNotFoundError(f"Missing sealed source file: {relative}")
        result[relative] = sha256(path)
    return result


def split_counts(path: Path) -> dict[int, int]:
    counts = {0: 0, 1: 0, 2: 0}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 2 or fields[1] not in {"0", "1", "2"}:
            raise ValueError(f"Invalid CelebA partition line: {line!r}")
        counts[int(fields[1])] += 1
    if counts != {0: 162770, 1: 19867, 2: 19962}:
        raise ValueError(f"Expected official CelebA split, found {counts}")
    return counts


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--image-dir", type=Path, default=STORE / "celeba/img_align_celeba")
    parser.add_argument("--partition-file", type=Path, default=STORE / "celeba/list_eval_partition.txt")
    parser.add_argument("--shared-memory-fraction", type=float, default=.40,
                        help="Per-process CUDA allocator cap for the two jobs sharing GPU0")
    parser.add_argument("--single-memory-fraction", type=float, default=.80,
                        help="Per-process CUDA allocator cap for the sole job on GPU1")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--poll-seconds", type=float, default=15.)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check-only", action="store_true", help="Validate inputs and print plans; never launch")
    modes.add_argument("--prepare-only", action="store_true", help="Write plans and protocol; never launch")
    modes.add_argument("--foreground", action="store_true", help="Keep the supervisor attached")
    modes.add_argument("--background", action="store_true", help="Detach the supervisor after admission")
    modes.add_argument("--status", action="store_true", help="Read suite and per-task status")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args(argv)
    args.outdir = args.outdir.resolve()
    if args.outdir == ROOT or args.outdir.is_relative_to(ROOT):
        parser.error("Outputs must be outside the sealed task package")
    for name in ("shared_memory_fraction", "single_memory_fraction"):
        value = getattr(args, name)
        if not math.isfinite(value) or not .1 <= value <= .9:
            parser.error(f"--{name.replace('_', '-')} must be in [.1,.9]")
    if args.workers < 0 or not 0 < args.poll_seconds <= 30:
        parser.error("workers must be nonnegative and poll-seconds must be in (0,30]")
    if args.background and (args.check_only or args.prepare_only or args.foreground or args.status):
        parser.error("--background cannot be combined with another execution mode")
    return args


def validate_inputs(args):
    counts = split_counts(args.partition_file)
    if not args.image_dir.is_dir():
        raise FileNotFoundError(f"CelebA image directory is unavailable: {args.image_dir}")
    source = source_hashes()
    profile_source = {name: source[name] for name in PROFILE_SOURCE_FILES}
    return dict(schema_version=1, task_root=str(ROOT), source_sha256=source,
        profile_source_sha256=profile_source,
        image_dir=str(args.image_dir.resolve()), partition_file=str(args.partition_file.resolve()),
        partition_sha256=sha256(args.partition_file), official_counts=counts,
        seed=44, val_seed=1044, max_epochs=200, early_stop_patience=10,
        physical_microbatch_size=PHYSICAL_BATCH, gradient_accumulation=GRADIENT_ACCUMULATION,
        effective_batch_size=PHYSICAL_BATCH * GRADIENT_ACCUMULATION,
        steps_per_epoch=STEPS_PER_EPOCH, val_every_steps=VALIDATION_EVERY,
        validation="one full validation pass at every completed epoch; deterministic allocation",
        allocation_mode="uniform", cell_probability="p(cell)=1/64 over 8x8=64 cells",
        total_count_variants={task["name"]: task["fixed"] for task in TASKS},
        training_lineage="fresh random dual_ca S1+S2, seed44; no parent checkpoint",
        downstream_included=False)


def select_gpus():
    devices = sorted(gpu_inventory(), key=lambda row: row["index"])
    if len(devices) < 2:
        raise RuntimeError(f"This suite needs two visible GPUs; detected {len(devices)}")
    idle = [row for row in devices if row.get("compute_processes") == []]
    if len(idle) < 2:
        busy = [dict(index=row["index"], uuid=row["uuid"], processes=row.get("compute_processes"))
                for row in devices if row.get("compute_processes")]
        raise RuntimeError("Fewer than two idle GPUs are available; existing jobs were left running: "
                           + json.dumps(busy, sort_keys=True))
    return devices, idle[:2]


def plan_for(args, protocol, devices, selected, task):
    gpu = selected[task["gpu_slot"]]
    fraction = args.shared_memory_fraction if task["gpu_slot"] == 0 else args.single_memory_fraction
    session = args.outdir / task["name"]
    fixed = task["fixed"]
    # Keep the virtual-environment entrypoint. Resolving its symlink points at
    # the bare base interpreter, which does not carry the environment's torch.
    py = sys.executable
    command = [py, "{snapshot_root}/training/train_dynamic.py",
        "--image-dir", protocol["image_dir"], "--partition-file", protocol["partition_file"],
        "--outdir", "{outdir}", "--device", "cuda:0", "--memory-fraction", str(fraction),
        "--workers", str(args.workers), "--threads", "4", "--seed", "44", "--val-seed", "1044",
        "--val-samples", "256", "--val-every", str(VALIDATION_EVERY), "--save-every", str(VALIDATION_EVERY),
        "--log-every", "20", "--epochs", "200", "--warmup-epochs", "0", "--lr", "0.0001",
        "--min-lr", "0.0001", "--early-stop-patience", "10", "--early-stop-min-delta", "0",
        "--batch-size", str(PHYSICAL_BATCH), "--gradient-accumulation", str(GRADIENT_ACCUMULATION),
        "--joint-s12-from-scratch", "--model-stage", "dual_ca", "--precision", "bf16",
        "--optimizer-betas", "0.9", "0.95", "--weight-decay", "0.05", "--count-cost", "0",
        "--reference-budget", "512", "--vis-samples", "4", "--initial-expected-count", "512",
        "--max-gaussians", "1024", "--allocation-mode", "uniform"]
    if fixed is not None:
        command += ["--fixed-gaussians", str(fixed)]
    profile = [py, "{snapshot_root}/scripts/profile_spatial_training.py",
        "--image-dir", protocol["image_dir"], "--partition-file", protocol["partition_file"],
        "--output", "{profile_receipt}", "--device", "cuda:0", "--memory-fraction", str(fraction),
        "--steps", "2", "--threads", "4", "--seed", "44", "--gpu-uuid", "{gpu_uuid}",
        "--profile-name", "{stage}", "--source-seal-sha256", "{source_seal_sha256}",
        "--command-sha256", "{command_sha256}", "--stage", "dual_ca", "--batch-size", "4",
        "--gradient-accumulation", "8", "--from-scratch", "--count-cost", "0", "--max-gaussians", "1024",
        "--allocation-mode", "uniform"]
    if fixed is not None:
        profile += ["--fixed-gaussians", str(fixed)]
    return dict(schema_version=1, python=py, snapshot_root=str(ROOT),
        gpu=dict(index=gpu["index"], uuid=gpu["uuid"]), visible_gpu_count=len(devices),
        expected_gpu_count=len(devices), require_idle_gpu=(task["gpu_slot"] == 1),
        strict_capacity_receipt=True,
        gpu_lock_path=str(args.outdir.parent / f".uniform_{task['name']}_{gpu['uuid']}.lock"),
        parent=dict(kind="random", seed=44), poll_seconds=args.poll_seconds,
        memory_budget_fraction=.95, global_headroom_bytes=2 * 2**30,
        source_sha256=protocol["source_sha256"],
        profile_source_sha256=protocol["profile_source_sha256"], protected_artifacts={},
        environment=dict(CUDA_VISIBLE_DEVICES="{gpu_uuid}", OMP_NUM_THREADS="4",
            MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", PYTHONUNBUFFERED="1",
            PYTHONDONTWRITEBYTECODE="1", TORCH_HOME=str(session / "cache/torch"),
            TORCH_EXTENSIONS_DIR=str(session / "cache/torch_extensions"),
            CUDA_CACHE_PATH=str(session / "cache/cuda")),
        stages=[dict(name="joint_s12", kind="dynamic", model_stage="dual_ca",
            fixed_gaussians=fixed, allocation_mode="uniform", outdir=str(session / "joint_s12"),
            expected_epochs=200, expected_steps=200 * STEPS_PER_EPOCH, starting_epoch=0,
            early_stop_patience=10, minimum_free_bytes=8 * 2**30, command=command,
            profile_command=profile, profile_receipt=str(session / "profiles/joint_s12.json"))])


def field_differences(saved, current, path=""):
    if isinstance(saved, dict) and isinstance(current, dict):
        return [row for key in sorted(set(saved) | set(current))
            for row in field_differences(saved.get(key), current.get(key), f"{path}.{key}" if path else key)]
    if isinstance(saved, list) and isinstance(current, list) and len(saved) == len(current):
        return [row for index, (old, new) in enumerate(zip(saved, current))
            for row in field_differences(old, new, f"{path}[{index}]")]
    return [] if saved == current else [dict(field=path, saved=saved, current=current)]


def runtime_artifacts(outdir):
    evidence = []
    for path in outdir.rglob("*") if outdir.exists() else ():
        if path.is_file() and path.name not in {"plan.json"}:
            evidence.append(str(path.relative_to(outdir)))
    return sorted(evidence)


def prepare(args, protocol, devices, selected):
    args.outdir.mkdir(parents=True, exist_ok=True)
    protocol_path = args.outdir / "suite_protocol.json"
    if protocol_path.exists():
        old = read_json(protocol_path)
        if field_differences(old, protocol):
            raise ValueError("Existing suite protocol differs from this new experiment")
    else:
        write_json(protocol_path, protocol)
    plans = []
    for task in TASKS:
        plan = plan_for(args, protocol, devices, selected, task)
        session = args.outdir / task["name"]
        session.mkdir(parents=True, exist_ok=True)
        path = session / "plan.json"
        if path.exists():
            old = read_json(path)
            differences = field_differences(old, plan)
            if differences:
                if runtime_artifacts(args.outdir):
                    raise ValueError(f"Existing started plan differs for {task['name']}: "
                                     + json.dumps(differences, sort_keys=True))
                write_json(path, plan)
        else:
            write_json(path, plan)
        for relative in ("profiles", "joint_s12", "cache/torch", "cache/torch_extensions", "cache/cuda"):
            (session / relative).mkdir(parents=True, exist_ok=True)
        StageController(session, retry_failed=args.retry_failed).verify_sources()
        plans.append(plan)
    write_json(args.outdir / "gpu_binding.json", dict(created_at=now(), selected=selected,
        visible_devices=devices, mapping={task["name"]: selected[task["gpu_slot"]] for task in TASKS}))
    return plans


def report_status(outdir):
    result = dict(outdir=str(outdir), checked_at=now())
    suite = outdir / "suite_status.json"
    result["suite"] = read_json(suite) if suite.exists() else {"status": "not_started"}
    for task in TASKS:
        path = outdir / task["name"] / "status.json"
        result[task["name"]] = read_json(path) if path.exists() else {"status": "not_started"}
    print(json.dumps(result, indent=2, sort_keys=True))


def child_live(state):
    return same_process(state.get("controller")) or same_process(state.get("child"))


def supervise(args, protocol, devices, selected):
    args.outdir.parent.mkdir(parents=True, exist_ok=True)
    with (args.outdir.parent / f".{args.outdir.name}.launch.lock").open("a+") as admission:
        fcntl.flock(admission, fcntl.LOCK_EX)
        plans = prepare(args, protocol, devices, selected)
    with (args.outdir / ".suite.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps(dict(status="already_running", outdir=str(args.outdir))))
            return 0
        suite_state = read_json(args.outdir / "suite_status.json") if (args.outdir / "suite_status.json").exists() else {}
        processes = {}
        workers = {}
        def update(status):
            suite_state.update(status=status, completed=status == "completed", heartbeat_at=now(),
                controller=process_identity(os.getpid()), jobs_total=len(TASKS), workers=workers)
            write_json(args.outdir / "suite_status.json", suite_state)
        update("starting")
        for task in TASKS:
            name = task["name"]
            session = args.outdir / name
            old = read_json(session / "status.json") if (session / "status.json").exists() else {}
            if old.get("status") == "completed" and not child_live(old):
                workers[name] = dict(status="completed")
                continue
            if old.get("status") == "failed" and not args.retry_failed and not child_live(old):
                workers[name] = dict(status="failed", error="previous failure; use --retry-failed")
                continue
            command = [sys.executable, "-u", str(SCRIPTS / "run_spatial_stages.py"),
                       "--session", str(session), "--run"]
            if args.retry_failed:
                command.append("--retry-failed")
            log = (session / "controller.log").open("a", buffering=1)
            child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            identity = process_identity(child.pid)
            log.close()
            if identity is None:
                raise RuntimeError(f"Controller exited before identity capture: {name}")
            processes[name] = child
            workers[name] = dict(status="controller_started", controller=identity)
            update("running")
        while True:
            pending = False
            for task in TASKS:
                name = task["name"]
                session = args.outdir / name
                status_path = session / "status.json"
                chain = read_json(status_path) if status_path.exists() else {}
                proc = processes.get(name)
                live = bool(proc and proc.poll() is None) or child_live(chain)
                if chain.get("status") == "completed" and not live:
                    workers[name] = dict(status="completed", stages_done=chain.get("stages_done", {}))
                elif chain.get("status") == "failed" and not live:
                    workers[name] = dict(status="failed", error=chain.get("error"))
                elif live:
                    pending = True
                    workers[name] = dict(status=chain.get("status", "starting"), stage=chain.get("stage"),
                                         controller=chain.get("controller"), child=chain.get("child"))
                else:
                    workers[name] = dict(status="failed", returncode=proc.returncode if proc else None,
                                         error=chain.get("error", "controller exited without terminal receipt"))
            update("running" if pending else ("completed" if all(row["status"] == "completed" for row in workers.values()) else "failed"))
            if not pending:
                terminal = dict(suite_state, finished_at=now(), jobs_completed=sum(
                    row["status"] == "completed" for row in workers.values()))
                if terminal["status"] == "completed":
                    write_json(args.outdir / "completion.json", terminal)
                else:
                    write_json(args.outdir / "failure.json", terminal)
                return 0 if terminal["status"] == "completed" else 1
            time.sleep(args.poll_seconds)


def main(argv=None):
    args = arguments(argv)
    if args.status:
        report_status(args.outdir)
        return 0
    try:
        protocol = validate_inputs(args)
        devices, selected = select_gpus()
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
        print(json.dumps(dict(status="preflight_failed_no_training_started", error=str(error)), indent=2))
        return 2
    preview = dict(protocol, visible_devices=devices,
                   selected_gpus=selected,
                   mapping={task["name"]: selected[task["gpu_slot"]] for task in TASKS})
    if args.check_only:
        plans = [plan_for(args, protocol, devices, selected, task) for task in TASKS]
        print(json.dumps(dict(status="preflight_passed_no_training_started", protocol=preview,
            plans={task["name"]: plan["stages"] for task, plan in zip(TASKS, plans)}), indent=2))
        return 0
    if args.prepare_only:
        args.outdir.parent.mkdir(parents=True, exist_ok=True)
        with (args.outdir.parent / f".{args.outdir.name}.launch.lock").open("a+") as admission:
            fcntl.flock(admission, fcntl.LOCK_EX)
            prepare(args, protocol, devices, selected)
        print(json.dumps(dict(status="prepared_no_training_started", outdir=str(args.outdir),
                              mapping=preview["mapping"]), indent=2))
        return 0
    if args.background:
        args.outdir.parent.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-u", str(Path(__file__).resolve()), *sys.argv[1:], "--foreground"]
        log_path = args.outdir.parent / f"{args.outdir.name}.supervisor.log"
        with log_path.open("a", buffering=1) as log:
            child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print(json.dumps(dict(status="supervisor_spawned", controller=process_identity(child.pid),
                              outdir=str(args.outdir), log=str(log_path), training_started=False), indent=2))
        return 0
    return supervise(args, protocol, devices, selected)


if __name__ == "__main__":
    raise SystemExit(main())
