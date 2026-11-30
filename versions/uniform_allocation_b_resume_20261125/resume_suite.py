"""Isolated, sequential, single-GPU same-stage recovery of the retry3 suite."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

PACKAGE = Path(__file__).resolve().parent
SOURCE = PACKAGE.parent / "uniform_allocation_b_20261121"
STORE = Path("/projects/xts0030/public/cxx/gaussian_mae/experiments")
PARENT = STORE / "uniform_allocation_b_20261121_2gpu_3tasks_retry3"
DEFAULT_OUTDIR = STORE / "uniform_allocation_b_20261121_retry3_local_1gpu_resume_20261125"
VARIANTS = {"dynamic": "dynamic_uniform_countcost0", "fixed512": "fixed512_uniform"}
FILES = ("last.pt", "best.pt", "manifest.json", "config.json", "lineage.json")
sys.path.insert(0, str(SOURCE / "scripts"))
from run_spatial_stages import (StageController, digest_file, gpu_inventory, now,
                               process_identity, read_json, same_process, write_json)


@contextmanager
def locked(path, *, create=False):
    """Lock existing source files without writing to them."""
    with Path(path).open("a+" if create else "r") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process owns lock: {path}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


@contextmanager
def source_locks(names):
    with ExitStack() as stack:
        stack.enter_context(locked(PARENT / ".suite.lock"))
        for name in names:
            session = PARENT / name
            stack.enter_context(locked(session / ".controller.lock"))
            stack.enter_context(locked(session / "joint_s12/.run.lock"))
            state = read_json(session / "status.json")
            if same_process(state.get("controller")) or same_process(state.get("child")):
                raise RuntimeError(f"Original task is still running: {name}")
        yield


def trainer_module():
    # A main-checkout src/__init__.py would override the sealed src namespace.
    # Match the original controller's child cwd and remove the checkout path.
    os.chdir(SOURCE)
    sys.path[:] = [entry for entry in sys.path
                   if entry and Path(entry).resolve() != SOURCE.parent.parent.resolve()]
    sys.path.insert(0, str(SOURCE))
    from training import train_dynamic
    from src import gmae, intensity_gmae, spatial_gmae, spatial_reader
    modules = (train_dynamic, gmae, intensity_gmae, spatial_gmae, spatial_reader)
    if any(not Path(module.__file__).resolve().is_relative_to(SOURCE.resolve()) for module in modules):
        raise RuntimeError("Trainer import escaped the sealed source package")
    return train_dynamic


def fingerprint(paths):
    return {str(path): dict(size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns,
                           sha256=digest_file(path)) for path in paths}


def validate_inputs(name, directory, plan):
    """CPU-only checks; do not construct a CUDA context or write output."""
    import torch
    trainer = trainer_module()
    for relative, expected in plan["source_sha256"].items():
        if digest_file(SOURCE / relative) != expected:
            raise ValueError(f"Sealed source changed: {relative}")
    values = dict(snapshot_root=str(SOURCE), session=str(PARENT / name),
                  outdir=plan["stages"][0]["outdir"], parent_seed=plan["parent"]["seed"],
                  gpu_index=str(plan["gpu"]["index"]), gpu_uuid=plan["gpu"]["uuid"])
    command = [argument.format_map(values) for argument in plan["stages"][0]["command"]]
    args = trainer.arguments(command[2:])
    config = dict(vars(args), reader_config=trainer.reader_configuration(args),
                  model_format_version=trainer.MODEL_FORMAT_VERSION, model=trainer.MODEL_CONFIG,
                  intensity_model=dict(intensity_grid=list(args.intensity_grid),
                      initial_expected_count=args.initial_expected_count,
                      max_gaussians=args.max_gaussians, fourier_bands=args.fourier_bands,
                      allocation_mode=args.allocation_mode))
    if args.fixed_gaussians is not None:
        config["intensity_model"]["fixed_gaussians"] = args.fixed_gaussians
    saved = read_json(directory / "config.json")
    manifest = read_json(directory / "manifest.json")
    splits = trainer.parse_partitions(args.partition_file)
    train_names, val_names = splits[0], splits[1][:args.val_samples]
    steps = math.ceil(math.ceil(len(train_names) / args.batch_size) / args.gradient_accumulation)
    expected_manifest = dict(partition_file=str(args.partition_file.resolve()),
        partition_sha256=digest_file(args.partition_file), image_dir=str(args.image_dir.resolve()),
        official_counts={str(k): len(v) for k, v in splits.items()},
        train_count=len(train_names), val_count=len(val_names),
        train_names_sha256=trainer.names_hash(train_names), val_names_sha256=trainer.names_hash(val_names),
        physical_microbatch_size=args.batch_size, gradient_accumulation=args.gradient_accumulation,
        effective_batch_size=args.batch_size * args.gradient_accumulation,
        model_stage=args.model_stage, model_variant=trainer.model_variant(args.model_stage, args.fixed_gaussians),
        model_format_version=trainer.MODEL_FORMAT_VERSION, reader_config=trainer.reader_configuration(args),
        allocation_mode=args.allocation_mode, test_used=False)
    for key, value in expected_manifest.items():
        if manifest.get(key) != value:
            raise ValueError(f"Dataset/model manifest mismatch for {name}: {key}")
    sampled_names = train_names[:2] + train_names[-2:] + val_names[:2] + val_names[-2:]
    missing = next((filename for filename in sampled_names
                    if not (args.image_dir / filename).is_file()), None)
    if missing:
        raise FileNotFoundError(f"Missing selected image: {missing}")
    checkpoint = torch.load(directory / "last.pt", map_location="cpu", weights_only=False)
    best = torch.load(directory / "best.pt", map_location="cpu", weights_only=False)
    if checkpoint["manifest"] != manifest or best["manifest"] != manifest:
        raise ValueError(f"Checkpoint manifest mismatch: {name}")
    expected_sources = {relative: digest_file(SOURCE / relative) for relative in trainer.SOURCE_FILES}
    config.update(steps_per_epoch=steps, lr_schedule_kind="linear_warmup_cosine")
    for label, payload in (("last", checkpoint), ("best", best)):
        if payload["config"]["source_sha256"] != expected_sources:
            raise ValueError(f"{name}/{label}: trainer source hashes differ")
        for key in (*trainer.RESUME_KEYS, "steps_per_epoch", "lr_schedule_kind"):
            # JSON config represents MODEL_CONFIG tuples as lists; checkpoints
            # retain Python types and use the trainer's exact comparison.
            json_value = json.loads(json.dumps(config[key]))
            if payload["config"].get(key) != config[key] or saved.get(key) != json_value:
                raise ValueError(f"{name}/{label}: unchanged resume configuration required: {key}")
    if (best["step"] > checkpoint["step"] or best["best_val"] != checkpoint["best_val"]
            or best["last_validation"]["full_image_mse"] != checkpoint["best_val"]):
        raise ValueError(f"The best checkpoint does not match last.pt: {name}")
    if checkpoint["lineage"] != read_json(directory / "lineage.json"):
        raise ValueError(f"Checkpoint lineage mismatch: {name}")
    if checkpoint["next_batch"] != 0 or checkpoint["step"] != checkpoint["epoch"] * steps:
        raise ValueError(f"Expected a saved complete epoch for this recovery: {name}")
    if checkpoint["epoch"] >= args.epochs:
        raise ValueError(f"Checkpoint already reached the training cap: {name}")
    required = ("optimizer", "scaler", "rng", "sampler_state", "early_stopping",
                "count_baseline_state", "lr_schedule")
    if any(key not in checkpoint for key in required):
        raise ValueError(f"Incomplete resumable state: {name}")
    if torch.cuda.is_initialized():
        raise RuntimeError("CPU preflight unexpectedly created a CUDA context")
    return dict(epoch=checkpoint["epoch"], next_epoch=checkpoint["epoch"] + 1,
                step=checkpoint["step"], best_val=checkpoint["best_val"],
                max_epochs=args.epochs, early_stop_patience=args.early_stop_patience)


def select_device(root, names):
    devices = gpu_inventory()
    existing = [read_json(root / name / "plan.json") for name in names
                if (root / name / "plan.json").is_file()]
    if existing:
        bound = existing[0]["gpu"]
        if any(plan["gpu"] != bound or plan["expected_gpu_count"] != len(devices) for plan in existing):
            raise ValueError("Prepared plans have different device bindings; use a new output root")
        selected = next((row for row in devices
                         if row["index"] == bound["index"] and row["uuid"] == bound["uuid"]), None)
        if selected is None:
            raise ValueError("Prepared GPU is unavailable; use a new output root")
    else:
        selected = next((row for row in devices if row.get("compute_processes") == []), None)
        if selected is None and len(devices) == 1:
            selected = devices[0]
    if selected is None:
        raise RuntimeError("No unambiguous GPU binding is available; existing jobs were left running")
    return devices, selected


def local_plan(original, session, devices, device, hashes, *, allow_shared_gpu=False):
    plan = deepcopy(original)
    plan.update(gpu={key: device[key] for key in ("index", "uuid")},
        expected_gpu_count=len(devices), visible_gpu_count=len(devices), require_idle_gpu=not allow_shared_gpu,
        gpu_lock_path=str(session.parent.parent / f".uniform_local_resume_{device['uuid']}.lock"),
        protected_artifacts={str(session / "inputs" / filename): value
                             for filename, value in hashes.items()})
    for key, relative in (("TORCH_HOME", "torch"), ("TORCH_EXTENSIONS_DIR", "torch_extensions"),
                          ("CUDA_CACHE_PATH", "cuda")):
        plan["environment"][key] = str(session / "cache" / relative)
    plan["stages"][0]["outdir"] = str(session / "joint_s12")
    plan["stages"][0]["profile_receipt"] = str(session / "profiles/joint_s12.json")
    return plan


def check_or_prepare(root, names, devices, device, *, prepare, allow_shared_gpu=False, parallel=False):
    summaries = {}
    with ExitStack() as guards:
        fresh_names = [name for name in names if not (root / name).exists()]
        if fresh_names:
            guards.enter_context(source_locks(fresh_names))
        for name in names:
            session, source_run = root / name, PARENT / name / "joint_s12"
            if session.exists():
                original = read_json(session / "inputs/source_plan.json")
                provenance = read_json(session / "resume_provenance.json")
                hashes = provenance["input_sha256"]
                saved_plan = read_json(session / "plan.json")
                authorization_path = session / "shared_gpu_authorization.json"
                parallel_authorization_path = session / "parallel_gpu_authorization.json"
                authorized = authorization_path.is_file()
                expected = local_plan(original, session, devices, device, hashes,
                                      allow_shared_gpu=allow_shared_gpu or authorized)
                if parallel_authorization_path.is_file():
                    expected["gpu_lock_path"] = read_json(parallel_authorization_path)["gpu_lock_path_after"]
                elif parallel and not (session / "status.json").exists():
                    expected["gpu_lock_path"] = str(root.parent / f".uniform_local_resume_{device['uuid']}_{name}.lock")
                if saved_plan != expected:
                    changed = {key for key in set(saved_plan) | set(expected)
                               if saved_plan.get(key) != expected.get(key)}
                    runtime = ("status.json", "controller_events.jsonl", "profiles/joint_s12.json",
                               "joint_s12/events.jsonl", "joint_s12/resume_config.json",
                               "joint_s12/.run.lock")
                    can_authorize = (changed <= {"require_idle_gpu", "gpu_lock_path"}
                                     and ("require_idle_gpu" not in changed or
                                          (allow_shared_gpu and saved_plan.get("require_idle_gpu") is True))
                                     and ("gpu_lock_path" not in changed or parallel)
                                     and not any((session / path).exists() for path in runtime))
                    if not can_authorize:
                        raise ValueError(f"Existing plan differs; it will not be overwritten: {session}")
                    if prepare:
                        with locked(session / ".controller.lock", create=True):
                            if any((session / path).exists() for path in runtime):
                                raise RuntimeError(f"Task started before shared-GPU authorization: {session}")
                            for filename in ("last.pt", "best.pt"):
                                if digest_file(session / "joint_s12" / filename) != hashes[filename]:
                                    raise RuntimeError(f"Prepared working checkpoint changed: {session}/{filename}")
                            authorization = dict(authorized_at=now(),
                                authorization="explicit execution-mode flags; user authorized GPU sharing/concurrent tasks",
                                prior_plan=saved_plan, changed_fields=sorted(changed),
                                plan_sha256_before=digest_file(session / "plan.json"),
                                gpu=expected["gpu"], observed_processes=device.get("compute_processes"),
                                gpu_lock_path_after=expected["gpu_lock_path"],
                                training_parameters_unchanged=True)
                            receipts = ([authorization_path] if "require_idle_gpu" in changed else [])
                            if "gpu_lock_path" in changed:
                                receipts.append(parallel_authorization_path)
                            for receipt in receipts:
                                write_json(receipt, authorization)
                            write_json(session / "plan.json", expected)
                            authorization["plan_sha256_after"] = digest_file(session / "plan.json")
                            for receipt in receipts:
                                write_json(receipt, authorization)
                controller = StageController(session)
                controller.verify_sources()
                summaries[name] = validate_inputs(name, session / "inputs", original)
                if not (session / "joint_s12/last.pt").is_file() or not (session / "joint_s12/best.pt").is_file():
                    raise FileNotFoundError(f"Working checkpoints missing: {session}")
                continue
            original = read_json(PARENT / name / "plan.json")
            StageController(PARENT / name).verify_sources()
            if (source_run / "completion.json").exists():
                raise ValueError(f"Original task has a completion receipt; inspect before recovery: {name}")
            paths = [source_run / filename for filename in FILES] + [PARENT / name / "plan.json"]
            before = fingerprint(paths)
            summaries[name] = validate_inputs(name, source_run, original)
            hashes = {filename: before[str(source_run / filename)]["sha256"] for filename in FILES}
            hashes["source_plan.json"] = before[str(PARENT / name / "plan.json")]["sha256"]
            plan = local_plan(original, session, devices, device, hashes,
                              allow_shared_gpu=allow_shared_gpu)
            if parallel:
                plan["gpu_lock_path"] = str(root.parent / f".uniform_local_resume_{device['uuid']}_{name}.lock")
            if not prepare:
                if fingerprint(paths) != before:
                    raise RuntimeError(f"Original files changed during preflight: {name}")
                continue
            root.mkdir(parents=True, exist_ok=True)
            temporary = Path(tempfile.mkdtemp(prefix=f".{name}.prepare.", dir=root))
            try:
                for relative in ("inputs", "joint_s12", "profiles", "cache/torch",
                                 "cache/torch_extensions", "cache/cuda"):
                    (temporary / relative).mkdir(parents=True, exist_ok=True)
                for filename in FILES:
                    immutable, working = temporary / "inputs" / filename, temporary / "joint_s12" / filename
                    shutil.copy2(source_run / filename, immutable)
                    if digest_file(immutable) != hashes[filename]:
                        raise RuntimeError(f"Input copy hash mismatch: {name}/{filename}")
                    shutil.copy2(immutable, working)
                    if digest_file(working) != hashes[filename]:
                        raise RuntimeError(f"Working copy hash mismatch: {name}/{filename}")
                    immutable.chmod(0o444)
                source_plan = temporary / "inputs/source_plan.json"
                shutil.copy2(PARENT / name / "plan.json", source_plan)
                source_plan.chmod(0o444)
                if digest_file(source_plan) != hashes["source_plan.json"] or fingerprint(paths) != before:
                    raise RuntimeError(f"Original files changed during copying: {name}")
                write_json(temporary / "plan.json", plan)
                if allow_shared_gpu:
                    write_json(temporary / "shared_gpu_authorization.json", dict(authorized_at=now(),
                        authorization="explicit --allow-shared-gpu; user authorized sharing",
                        changed_fields=["require_idle_gpu"], gpu=plan["gpu"],
                        observed_processes=device.get("compute_processes"),
                        training_parameters_unchanged=True))
                if parallel:
                    write_json(temporary / "parallel_gpu_authorization.json", dict(authorized_at=now(),
                        authorization="explicit --parallel", gpu_lock_path_after=plan["gpu_lock_path"],
                        changed_fields=["gpu_lock_path"], training_parameters_unchanged=True))
                write_json(temporary / "resume_provenance.json", dict(schema_version=1,
                    execution_kind="same_stage_resume", prepared_at=now(), training_started=False,
                    original_suite=str(PARENT), original_run=str(source_run),
                    original_checkpoint=str(source_run / "last.pt"),
                    source_checkpoint_sha256=hashes["last.pt"], input_sha256=hashes,
                    resume_state=summaries[name], recovery_order=list(VARIANTS.values()),
                    log_policy="new logs start at the restored checkpoint; original logs remain in original_run",
                    source_snapshot=before, source_snapshot_verified_unchanged=True))
                os.rename(temporary, session)
                StageController(session).verify_sources()
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
    return summaries


def status(root):
    result = dict(outdir=str(root), checked_at=now(), tasks={})
    if (root / "suite_status.json").exists():
        result["suite"] = read_json(root / "suite_status.json")
    for name in VARIANTS.values():
        session = root / name
        state = read_json(session / "status.json") if (session / "status.json").exists() else {}
        if state:
            result["tasks"][name] = dict(status=state.get("status"), heartbeat_at=state.get("heartbeat_at"),
                process_alive=same_process(state.get("controller")) or same_process(state.get("child")))
        else:
            result["tasks"][name] = dict(status="prepared" if (session / "plan.json").exists() else "not_prepared")
    return result


def supervise_parallel(root, names, *, retry_failed):
    """Each stage controller can adopt an already running training child."""
    write_json(root / "parallel_launch_authorization.json", dict(authorized_at=now(),
        authorization="explicit --parallel; user requested concurrent training", tasks=names))
    processes = {}
    suite = dict(status="starting", execution_kind="same_stage_resume", execution_mode="parallel",
                 started_at=now(), controller=process_identity(os.getpid()), tasks=names, workers={})
    write_json(root / "suite_status.json", suite)
    for name in names:
        session = root / name
        controller = StageController(session, retry_failed=retry_failed)
        if controller.completed_receipt(controller.plan["stages"][0]) is not None:
            continue
        if same_process(controller.state.get("controller")):
            continue
        command = [sys.executable, "-u", str(SOURCE / "scripts/run_spatial_stages.py"),
                   "--session", str(session), "--run"]
        if retry_failed:
            command.append("--retry-failed")
        with (session / "parallel_controller.log").open("a", buffering=1) as log:
            processes[name] = subprocess.Popen(command, cwd=SOURCE, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    while True:
        workers = {}
        for name in names:
            session = root / name
            state = read_json(session / "status.json") if (session / "status.json").exists() else {}
            proc = processes.get(name)
            live = ((proc is not None and proc.poll() is None)
                    or same_process(state.get("controller")) or same_process(state.get("child")))
            if state.get("status") == "completed" and not live:
                worker_status = "completed"
            elif live:
                worker_status = state.get("status", "starting")
            else:
                worker_status = "failed"
            workers[name] = dict(status=worker_status, live=live, controller=state.get("controller"),
                                 child=state.get("child"), error=state.get("error"))
        pending = any(row["live"] for row in workers.values())
        completed = all(row["status"] == "completed" for row in workers.values())
        suite.update(status="running" if pending else "completed" if completed else "failed",
                     heartbeat_at=now(), workers=workers)
        write_json(root / "suite_status.json", suite)
        if not pending:
            suite["finished_at"] = now()
            write_json(root / ("completion.json" if completed else "failure.json"), suite)
            return 0 if completed else 1
        time.sleep(15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--variant", choices=["all", *VARIANTS], default="all")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--allow-shared-gpu", action="store_true",
                        help="Explicitly permit other GPU jobs; retain allocator and capacity limits")
    parser.add_argument("--parallel", action="store_true",
                        help="Run selected tasks concurrently; preserve any already running trainer")
    modes = parser.add_mutually_exclusive_group()
    for mode in ("check-only", "prepare-only", "status", "foreground"):
        modes.add_argument(f"--{mode}", action="store_true")
    args = parser.parse_args()
    root = args.outdir.resolve()
    if root == PARENT or root.is_relative_to(PARENT) or root == SOURCE or root.is_relative_to(SOURCE):
        parser.error("Use a new output root outside the original suite and sealed sources")
    if root == PACKAGE or root.is_relative_to(PACKAGE):
        parser.error("Outputs must stay outside this launcher package")
    names = list(VARIANTS.values()) if args.variant == "all" else [VARIANTS[args.variant]]
    parallel = args.parallel or (root / "parallel_launch_authorization.json").is_file()
    if args.status:
        print(json.dumps(status(root), indent=2))
        return 0
    devices, device = select_device(root, names)
    if args.check_only or not (args.prepare_only or args.foreground):
        summaries = check_or_prepare(root, names, devices, device, prepare=False,
                                     allow_shared_gpu=args.allow_shared_gpu, parallel=parallel)
        print(json.dumps(dict(status="preflight_passed_no_training_started", outdir=str(root),
            gpu={key: device[key] for key in ("index", "uuid", "name", "compute_processes")},
            gpu_idle=device.get("compute_processes") == [], tasks=summaries), indent=2))
        return 0
    root.mkdir(parents=True, exist_ok=True)
    with locked(root / ".suite.lock", create=True):
        summaries = check_or_prepare(root, names, devices, device, prepare=True,
                                     allow_shared_gpu=args.allow_shared_gpu, parallel=parallel)
        if args.prepare_only:
            print(json.dumps(dict(status="prepared_no_training_started", outdir=str(root),
                gpu_idle=device.get("compute_processes") == [],
                compute_processes=device.get("compute_processes"), tasks=summaries), indent=2))
            return 0
        if parallel:
            return supervise_parallel(root, names, retry_failed=args.retry_failed)
        suite = dict(status="running", execution_kind="same_stage_resume", started_at=now(),
                     controller=process_identity(os.getpid()), recovery_order=names, completed=[])
        write_json(root / "suite_status.json", suite)
        for name in names:
            controller = StageController(root / name, retry_failed=args.retry_failed)
            if controller.completed_receipt(controller.plan["stages"][0]) is None:
                suite.update(active_task=name, heartbeat_at=now())
                write_json(root / "suite_status.json", suite)
                try:
                    controller.run()
                except BaseException as exc:
                    suite.update(status="failed", error=str(exc), heartbeat_at=now())
                    write_json(root / "suite_status.json", suite)
                    raise
            suite["completed"].append(name)
        suite.update(status="completed", active_task=None, finished_at=now())
        write_json(root / "suite_status.json", suite)
        write_json(root / "completion.json", suite)
        print(json.dumps(suite, indent=2))
        return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print(json.dumps(dict(status="launcher_failed", error=str(error)), indent=2), file=sys.stderr)
        raise SystemExit(2)
