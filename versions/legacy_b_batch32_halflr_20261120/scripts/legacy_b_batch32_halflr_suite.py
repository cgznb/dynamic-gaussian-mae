#!/usr/bin/env python3
"""Continue legacy B at physical batch32 from frozen best checkpoints at half LR (5e-5)."""
from __future__ import annotations

import argparse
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
TASK = ROOT.parent
sys.path.insert(0, str(ROOT / "scripts"))
from run_spatial_stages import (StageController, digest_file, digest_json, gpu_inventory,
    now, process_identity, read_json, same_process, write_json)

STORE = Path("/projects/xts0030/public/cxx/gaussian_mae")
GROUPS = {"fixed": ("b_fixed512", "b_fixed1024"), "dynamic": ("b_countcost0",)}
FIXED_COUNTS = {"b_fixed512": 512, "b_fixed1024": 1024, "b_countcost0": None}
PARENTS = {chain: f"parents/{chain}_best.pt" for chain in FIXED_COUNTS}
DEFAULT_OUTDIRS = {group: STORE / f"experiments/spatial_legacy_b_{group}_batch32_halflr_20261120"
    for group in GROUPS}


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=tuple(GROUPS), required=True)
    p.add_argument("--outdir", type=Path)
    p.add_argument("--image-dir", type=Path, default=STORE / "celeba/img_align_celeba")
    p.add_argument("--partition-file", type=Path, default=STORE / "celeba/list_eval_partition.txt")
    p.add_argument("--lr-policy", choices=("fixed",), default="fixed",
        help="All stages continue at fixed LR 5e-5 without warmup.")
    p.add_argument("--memory-fraction", type=float, default=.8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--poll-seconds", type=float, default=15.)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--check-only", action="store_true", help="Read-only validation and GPU inventory; no CUDA jobs")
    modes.add_argument("--prepare-only", action="store_true", help="Write sealed plans without launching workers")
    modes.add_argument("--foreground", action="store_true", help="Keep the suite supervisor attached")
    modes.add_argument("--status", action="store_true", help="Read current suite/chain progress")
    p.add_argument("--retry-failed", action="store_true", help="Explicitly retry a failed chain from its last atomic checkpoint")
    p.add_argument("--run-internal", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if not math.isfinite(args.memory_fraction) or not .1 <= args.memory_fraction <= .9:
        p.error("memory-fraction must be in [.1,.9]")
    if args.workers < 0 or not 0 < args.poll_seconds <= 30:
        p.error("workers must be nonnegative; poll-seconds must be in (0,30]")
    args.chains = GROUPS[args.group]
    args.gpu_count = len(args.chains)
    args.outdir = (args.outdir or DEFAULT_OUTDIRS[args.group]).resolve()
    if args.outdir == TASK or args.outdir.is_relative_to(TASK):
        p.error("Run outputs must be outside this immutable task package")
    return args


def verify_seal():
    seal = read_json(TASK / "seal.json")
    if seal.get("expected_gpu_counts") != {"fixed": 2, "dynamic": 1}:
        raise ValueError("Expected a sealed two-GPU fixed and one-GPU dynamic package")
    if set(seal.get("parent_sha256", {})) != set(PARENTS.values()):
        raise ValueError("Exactly three frozen best parents must be sealed")
    if not {"parents/capture.json"} <= set(seal.get("package_sha256", {})):
        raise ValueError("Parent capture receipt must be sealed")
    for relative, expected in seal["source_sha256"].items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT) or digest_file(path) != expected:
            raise ValueError(f"Sealed source changed: {relative}")
    for relative, expected in seal["parent_sha256"].items():
        path = (TASK / relative).resolve()
        if not path.is_relative_to(TASK / "parents") or digest_file(path) != expected:
            raise ValueError(f"Immutable parent changed: {relative}")
    for relative, expected in seal.get("package_sha256", {}).items():
        path = (TASK / relative).resolve()
        if not path.is_relative_to(TASK) or digest_file(path) != expected:
            raise ValueError(f"Task entrypoint or documentation changed: {relative}")
    return seal


def split_counts(path):
    counts = {0: 0, 1: 0, 2: 0}
    with path.open() as f:
        for line in f:
            name, split = line.split()
            if split not in {"0", "1", "2"} or not name:
                raise ValueError("Invalid official partition file")
            counts[int(split)] += 1
    return counts


def runtime_versions():
    code = ("import json, torch, gsplat, einops, numpy, PIL; "
        "print(json.dumps(dict(torch=str(torch.__version__), cuda=torch.version.cuda, "
        "gsplat=getattr(gsplat, '__version__', 'unknown'))))")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise RuntimeError("GMAE runtime dependency check failed: " + result.stderr[-2000:])
    return json.loads(result.stdout.splitlines()[-1])


def protocol(args, seal):
    counts = split_counts(args.partition_file)
    if counts != {0: 162770, 1: 19867, 2: 19962}:
        raise ValueError("Expected official CelebA 162770/19867/19962 split")
    if digest_file(args.partition_file) != seal["partition_sha256"]:
        raise ValueError("Partition differs from the pinned B experiment")
    if not args.image_dir.is_dir():
        raise ValueError("CelebA image directory is unavailable")
    capture = read_json(TASK / "parents/capture.json")
    parents = {}
    for chain in args.chains:
        metadata = read_json(TASK / f"parents/{chain}_metadata.json")
        entry = capture["chains"][chain]
        if entry["sha256"] != seal["parent_sha256"][PARENTS[chain]]:
            raise ValueError(f"Frozen parent differs from its sealed capture: {chain}")
        parent_config = metadata["config"]
        expected = dict(batch_size=32, gradient_accumulation=1, lr=1e-4, min_lr=1e-4,
            warmup_epochs=0., epochs=200, model_stage="dual_ca", seed=44, count_cost=0.,
            fixed_gaussians=FIXED_COUNTS[chain])
        if any(parent_config.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Frozen parent is not the requested legacy batch32 recipe: {chain}")
        if (metadata["last_validation"]["full_image_mse"] != metadata["best_val"]
                or metadata["last_validation"]["step"] != metadata["step"]
                or not 0 <= metadata["epoch"] < 200 or not 0 < metadata["step"] < 200 * 5087):
            raise ValueError(f"Frozen parent metadata is inconsistent with a selected best checkpoint: {chain}")
        parents[chain] = metadata
    return dict(schema_version=1, expected_gpu_count=args.gpu_count,
        suite_group=args.group, experiment_names=list(args.chains), task_root=str(TASK), runtime=runtime_versions(),
        source_sha256=seal["source_sha256"],
        parent_sha256={chain: seal["parent_sha256"][PARENTS[chain]] for chain in args.chains},
        parent_checkpoints={chain: str(TASK / PARENTS[chain]) for chain in args.chains},
        parent_steps={chain: parents[chain]["step"] for chain in args.chains},
        parent_epochs={chain: parents[chain]["epoch"] for chain in args.chains},
        parent_next_batches={chain: parents[chain]["next_batch"] for chain in args.chains},
        parent_best_validation_mse={chain: parents[chain]["best_val"] for chain in args.chains},
        python=str(Path(sys.executable).absolute()), image_dir=str(args.image_dir.resolve()),
        partition_file=str(args.partition_file.resolve()), partition_sha256=digest_file(args.partition_file),
        train_images=counts[0], validation_images=256, test_used=False, seed=44, val_seed=1044,
        validation_frequency="once_per_completed_epoch", val_every=0,
        physical_microbatch_size=32, gradient_accumulation=1, effective_batch_size=32,
        early_stop_patience=10, early_stop_min_delta=0., maximum_epochs=200,
        epoch_budget_semantics="cumulative including inherited parent training",
        memory_fraction=args.memory_fraction, workers=args.workers, poll_seconds=args.poll_seconds,
        lr_policy=args.lr_policy, no_warmup=True, starting_lr=5e-5, parent_learning_rate=1e-4,
        early_stop_reset=True,
        initialization="same-stage continuation from frozen selected best at half LR; optimizer/RNG/sampler inherited",
        inherited_states=["model", "optimizer", "rng", "sampler", "step", "count_baseline"],
        count_cost=0., fixed_counts={name: FIXED_COUNTS[name] for name in args.chains},
        intensity_grid=[8, 8], max_gaussians=1024,
        allocation="training multinomial with normalized current intensity; validation largest remainder",
        count_estimator=("allocation-only REINFORCE; no total-count sampling or likelihood"
            if args.group == "fixed" else "bounded Poisson total-count and multinomial allocation REINFORCE"),
        selection_metric="validation full-image RGB MSE", downstream_included=False)


def build_plan(args, spec, seal, gpu, chain):
    session = args.outdir / chain
    count = FIXED_COUNTS[chain]
    parent_checkpoint = spec["parent_checkpoints"][chain]
    parent_sha = spec["parent_sha256"][chain]
    py = str(Path(sys.executable).absolute())
    steps = math.ceil(spec["train_images"] / 32)
    command = [py, "{snapshot_root}/training/train_dynamic.py",
        "--image-dir", spec["image_dir"], "--partition-file", spec["partition_file"],
        "--outdir", "{outdir}", "--device", "cuda:0", "--memory-fraction", str(args.memory_fraction),
        "--workers", str(args.workers), "--threads", "4", "--seed", "44", "--val-seed", "1044",
        "--val-samples", "256", "--val-every", "0", "--save-every", "500", "--log-every", "20",
        "--epochs", "200", "--warmup-epochs", "0", "--lr", "0.00005", "--min-lr", "0.00005",
        "--early-stop-patience", "10", "--early-stop-min-delta", "0", "--batch-size", "32",
        "--joint-s12-from-scratch", "--branch-from-best", "{parent_checkpoint}",
        "--model-stage", "dual_ca", "--gradient-accumulation", "1",
        "--precision", "bf16", "--optimizer-betas", "0.9", "0.95", "--weight-decay", "0.05",
        "--count-cost", "0", "--reference-budget", "512", "--vis-samples", "4",
        "--initial-expected-count", "512", "--max-gaussians", "1024"]
    profile = [py, "{snapshot_root}/scripts/profile_spatial_training.py",
        "--image-dir", spec["image_dir"], "--partition-file", spec["partition_file"],
        "--output", "{profile_receipt}", "--device", "cuda:0", "--memory-fraction", str(args.memory_fraction),
        "--steps", "2", "--threads", "4", "--seed", "44", "--gpu-uuid", "{gpu_uuid}",
        "--profile-name", "{stage}", "--source-seal-sha256", "{source_seal_sha256}",
        "--command-sha256", "{command_sha256}", "--stage", "dual_ca", "--batch-size", "32",
        "--gradient-accumulation", "1", "--checkpoint", "{parent_checkpoint}", "--count-cost", "0",
        "--max-gaussians", "1024"]
    if count is not None:
        command += ["--fixed-gaussians", str(count)]
        profile += ["--fixed-gaussians", str(count)]
    stage = dict(name="joint_s12", kind="dynamic", model_stage="dual_ca", fixed_gaussians=count,
        outdir=str(session / "joint_s12"), expected_epochs=200, expected_steps=200 * steps,
        starting_epoch=spec["parent_epochs"][chain], starting_step=spec["parent_steps"][chain],
        early_stop_patience=10, minimum_free_bytes=8 * 2**30,
        command=command, profile_command=profile,
        profile_receipt=str(session / "profiles/joint_s12.json"),
        freeze_best_to=str(session / "parents/joint_s12_best.pt"))
    return dict(schema_version=1, python=py, snapshot_root=str(ROOT), gpu=dict(index=gpu["index"], uuid=gpu["uuid"]),
        expected_gpu_count=args.gpu_count, require_idle_gpu=True, strict_capacity_receipt=True,
        gpu_lock_path=str(STORE / "experiments" / f".spatial_two_gpu_{gpu['uuid']}.lock"),
        parent=dict(kind="checkpoint", checkpoint=parent_checkpoint, sha256=parent_sha),
        poll_seconds=args.poll_seconds,
        memory_budget_fraction=.95, global_headroom_bytes=2 * 2**30,
        source_sha256=seal["source_sha256"], protected_artifacts={parent_checkpoint: parent_sha},
        environment=dict(CUDA_VISIBLE_DEVICES="{gpu_uuid}", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
            OPENBLAS_NUM_THREADS="4", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
            TORCH_HOME=str(session / "cache/torch"),
            TORCH_EXTENSIONS_DIR=str(session / "cache/torch_extensions"),
            CUDA_CACHE_PATH=str(session / "cache/cuda")), stages=[stage])


def inventory_for_group(args):
    devices = sorted(gpu_inventory(), key=lambda d: d["index"])
    if len(devices) != args.gpu_count or len({d["uuid"] for d in devices}) != args.gpu_count:
        raise ValueError(f"This launcher requires exactly {args.gpu_count} distinct physical GPUs; detected {len(devices)}")
    if args.gpu_count == 1 and devices[0]["index"] != 0:
        raise ValueError("The one-GPU allocation must expose physical GPU index 0")
    if any(d.get("compute_processes") is None for d in devices):
        raise ValueError("GPU process telemetry is unavailable")
    return devices


def field_differences(saved, current, path=""):
    """Report exact changed fields instead of attributing every mismatch to GPUs."""
    if isinstance(saved, dict) and isinstance(current, dict):
        rows = []
        for key in sorted(set(saved) | set(current)):
            name = f"{path}.{key}" if path else key
            if key not in saved or key not in current:
                rows.append(dict(field=name, saved=saved.get(key), current=current.get(key)))
            else:
                rows.extend(field_differences(saved[key], current[key], name))
        return rows
    if isinstance(saved, list) and isinstance(current, list) and len(saved) == len(current):
        return [row for index, (a, b) in enumerate(zip(saved, current))
                for row in field_differences(a, b, f"{path}[{index}]")]
    return [] if saved == current else [dict(field=path, saved=saved, current=current)]


def runtime_artifacts(outdir, chains):
    """Any execution evidence prevents automatic migration of a prepared plan."""
    evidence = []
    for name in ("suite_status.json", "completion.json", "failure.json"):
        if (outdir / name).exists():
            evidence.append(name)
    for chain in chains:
        session = outdir / chain
        if not session.exists():
            continue
        for path in session.rglob("*"):
            if (path.is_file() or path.is_symlink()) and path != session / "plan.json":
                evidence.append(str(path.relative_to(outdir)))
    return sorted(evidence)


def execution_binding(spec, plans):
    return dict(schema_version=1, protocol_sha256=digest_json(spec),
        gpu_bindings={name: plan["gpu"] for name, plan in zip(spec["experiment_names"], plans)},
        plan_sha256={name: digest_json(plan) for name, plan in zip(spec["experiment_names"], plans)})


def verify_execution_binding(outdir, expected):
    path = outdir / "execution_binding.json"
    if path.exists():
        saved = read_json(path)
        differences = field_differences({key: saved.get(key) for key in expected}, expected)
        if differences:
            raise ValueError("Execution is already bound; automatic migration is disabled: " +
                json.dumps(differences, sort_keys=True))


def inspect_preparation(args, spec, seal, devices):
    protocol_path = args.outdir / "suite_protocol.json"
    if protocol_path.exists():
        differences = field_differences(read_json(protocol_path), spec)
        if differences:
            raise ValueError("Existing suite protocol differs: " + json.dumps(differences, sort_keys=True))
    elif args.outdir.exists():
        if any(args.outdir.iterdir()):
            raise ValueError("Refusing a nonempty output directory without suite_protocol.json")
    plans, changes = [], {}
    if len(devices) != args.gpu_count:
        raise ValueError("GPU inventory does not cover every experiment")
    for chain, gpu in zip(args.chains, devices):
        plan = build_plan(args, spec, seal, gpu, chain)
        path = args.outdir / chain / "plan.json"
        if path.exists():
            differences = field_differences(read_json(path), plan)
            if differences:
                if any(row["field"] not in {"gpu.index", "gpu.uuid", "gpu_lock_path"} for row in differences):
                    raise ValueError(f"Existing plan differs for {chain}: " + json.dumps(differences, sort_keys=True))
                changes[chain] = differences
        plans.append(plan)
    verify_execution_binding(args.outdir, execution_binding(spec, plans))
    if changes:
        evidence = runtime_artifacts(args.outdir, args.chains)
        if evidence:
            raise ValueError("GPU rebinding requires an unstarted suite; execution artifacts exist: " +
                json.dumps(dict(artifacts=evidence, differences=changes), sort_keys=True))
    return plans, changes


def claim_execution(outdir, spec, plans):
    """Atomically bind the first real launch, including across shared-FS nodes."""
    expected = execution_binding(spec, plans)
    verify_execution_binding(outdir, expected)
    path = outdir / "execution_binding.json"
    if path.exists():
        return
    temporary = outdir / f".execution_binding.{os.getpid()}.{time.time_ns()}.json"
    write_json(temporary, dict(expected, bound_at=now(), hostname=os.uname().nodename))
    try:
        try:
            os.link(temporary, path)
        except FileExistsError:
            # Another launch won the claim; only the identical binding may proceed.
            pass
        verify_execution_binding(outdir, expected)
    finally:
        temporary.unlink(missing_ok=True)


def prepare(args, spec, seal, devices, *, start_run=False):
    plans, changes = inspect_preparation(args, spec, seal, devices)
    args.outdir.mkdir(parents=True, exist_ok=True)
    protocol_path = args.outdir / "suite_protocol.json"
    if not protocol_path.exists():
        write_json(protocol_path, spec)
    if start_run:
        claim_execution(args.outdir, spec, plans)
    if changes and start_run:
        # Archive all original plans before replacing their GPU bindings.
        history = args.outdir / "gpu_binding_history" / str(time.time_ns())
        history.mkdir(parents=True)
        for chain in changes:
            old = read_json(args.outdir / chain / "plan.json")
            write_json(history / f"{chain}.before.json", old)
        write_json(history / "receipt.json", dict(changed_at=now(), reason="first execution on allocated GPUs",
            training_started=False, allowed_fields=["gpu.index", "gpu.uuid", "gpu_lock_path"], changes=changes,
            previous_execution_artifacts=[]))
    prepared_plans = []
    for chain, proposed in zip(args.chains, plans):
        session = args.outdir / chain
        session.mkdir(exist_ok=True)
        path = session / "plan.json"
        # Preparation can use a different node. Its UUIDs stay provisional until execution.
        plan = read_json(path) if path.exists() and chain in changes and not start_run else proposed
        if not path.exists():
            write_json(path, plan)
        elif chain in changes and start_run:
            verify_execution_binding(args.outdir, execution_binding(spec, plans))
            write_json(path, plan)
        for relative in ("profiles", "joint_s12", "cache/torch", "cache/torch_extensions", "cache/cuda"):
            (session / relative).mkdir(parents=True, exist_ok=True)
        controller = StageController(session, retry_failed=args.retry_failed)
        controller.verify_sources()
        prepared_plans.append(plan)
    return prepared_plans


def report_status(outdir, chains):
    value = dict(outdir=str(outdir), checked_at=now())
    for name, path in [("suite", outdir / "suite_status.json"), *[(name, outdir / name / "status.json") for name in chains]]:
        value[name] = read_json(path) if path.exists() else {"status": "not_started"}
    print(json.dumps(value, indent=2, sort_keys=True))


def child_live(state):
    return same_process(state.get("controller")) or same_process(state.get("child"))


def supervise(args, spec, seal, devices):
    # Atomic mkdir and a temporary preparation lock serialize all launchers,
    # including first launch before suite_protocol.json exists.
    args.outdir.parent.mkdir(parents=True, exist_ok=True)
    with (args.outdir.parent / f".{args.outdir.name}.launch.lock").open("a+") as admission:
        fcntl.flock(admission, fcntl.LOCK_EX)
        plans = prepare(args, spec, seal, devices, start_run=True)
    with (args.outdir / ".suite.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps(dict(status="already_running", outdir=str(args.outdir))))
            return 0
        state_path = args.outdir / "suite_status.json"
        state = read_json(state_path) if state_path.exists() else {}
        launched = {}
        processes = {}
        def update(status):
            state.update(status=status, completed=status == "completed", heartbeat_at=now(),
                controller=process_identity(os.getpid()), expected_gpu_count=args.gpu_count,
                gpu_bindings=[p["gpu"] for p in plans], source_seal_sha256=digest_json(seal["source_sha256"]),
                chains=launched)
            write_json(state_path, state)
        previous_failure = args.outdir / "failure.json"
        if previous_failure.exists() and args.retry_failed:
            os.replace(previous_failure, args.outdir / f"failure.before_retry.{time.time_ns()}.json")
        update("starting")
        for chain in args.chains:
            session = args.outdir / chain
            status_path = session / "status.json"
            chain_state = read_json(status_path) if status_path.exists() else {}
            previous = state.get("workers", {}).get(chain)
            if same_process(previous) or same_process(chain_state.get("controller")):
                identity = previous if same_process(previous) else chain_state["controller"]
                state.setdefault("workers", {})[chain] = identity
                launched[chain] = dict(status="adopting_existing_controller", controller=identity)
                continue
            if chain_state.get("status") == "failed" and not args.retry_failed and not child_live(chain_state):
                launched[chain] = dict(status="failed", error="Previous chain failed; inspect its logs before --retry-failed")
                continue
            command = [sys.executable, "-u", str(ROOT / "scripts/run_spatial_stages.py"), "--session", str(session), "--run"]
            if args.retry_failed or (chain_state.get("status") == "failed" and child_live(chain_state)):
                command += ["--retry-failed"]
            with (session / "controller.log").open("a", buffering=1) as log:
                child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True)
            identity = process_identity(child.pid)
            if identity is None:
                raise RuntimeError(f"Chain {chain} exited before identity capture")
            processes[chain] = child
            state.setdefault("workers", {})[chain] = identity
            launched[chain] = dict(status="controller_started", controller=identity)
            update("running")
        while True:
            unsettled = False
            for chain in args.chains:
                session = args.outdir / chain
                path = session / "status.json"
                chain_state = read_json(path) if path.exists() else {}
                worker = state.get("workers", {}).get(chain) or launched[chain].get("controller")
                proc = processes.get(chain)
                code = proc.poll() if proc else None
                controller_live = same_process(worker) or same_process(chain_state.get("controller"))
                # Recreate a lost controller to adopt its surviving child or
                # verify the terminal receipt. This never retries a failed fit.
                if (not controller_live and chain_state and chain_state.get("status") not in {"completed", "failed"}
                        and (chain_state.get("child") or chain_state.get("stages_done"))):
                    command = [sys.executable, "-u", str(ROOT / "scripts/run_spatial_stages.py"), "--session", str(session), "--run"]
                    with (session / "controller.log").open("a", buffering=1) as log:
                        adopted = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                            stderr=subprocess.STDOUT, start_new_session=True)
                    worker = process_identity(adopted.pid)
                    if worker is None:
                        raise RuntimeError(f"Replacement controller exited before identity capture: {chain}")
                    processes[chain] = adopted
                    state.setdefault("workers", {})[chain] = worker
                    code = None
                live = same_process(worker) or child_live(chain_state)
                if chain_state.get("status") == "completed" and not live:
                    verifier = StageController(session)
                    for stage in verifier.plan["stages"]:
                        if verifier.completed_receipt(stage) is None:
                            raise RuntimeError(f"Missing terminal receipt for {chain}/{stage['name']}")
                    launched[chain] = dict(status="completed", stages_done=chain_state.get("stages_done", {}))
                elif live:
                    unsettled = True
                    launched[chain] = dict(status=chain_state.get("status", "starting"), stage=chain_state.get("stage"),
                        controller=worker, child=chain_state.get("child"), waiting_reason=chain_state.get("waiting_reason"))
                else:
                    launched[chain] = dict(status="failed", returncode=code,
                        error=chain_state.get("error", launched[chain].get("error", "Controller exited without verified completion")))
            if not unsettled:
                success = all(v["status"] == "completed" for v in launched.values())
                update("completed" if success else "failed")
                terminal = dict(state, finished_at=now(), jobs_completed=sum(
                    value["status"] == "completed" for value in launched.values()), jobs_total=len(args.chains))
                if success:
                    terminal["receipts"] = {f"{name}/{stage['name']}": dict(
                        path=str(Path(stage["outdir"]) / "completion.json"),
                        sha256=digest_file(Path(stage["outdir"]) / "completion.json"))
                        for name, plan in zip(args.chains, plans) for stage in plan["stages"]}
                    write_json(args.outdir / "completion.json", terminal)
                else:
                    write_json(args.outdir / "failure.json", terminal)
                return 0 if success else 1
            update("running")
            time.sleep(args.poll_seconds)


def main(argv=None):
    args = arguments(argv)
    if args.status:
        report_status(args.outdir, args.chains)
        return 0
    seal = verify_seal()
    spec = protocol(args, seal)
    devices = inventory_for_group(args)
    if args.check_only:
        plans, binding_changes = inspect_preparation(args, spec, seal, devices)
        print(json.dumps(dict(status="preflight_passed_no_training_started", checked_at=now(), expected_gpu_count=args.gpu_count,
            gpu_inventory=devices, protocol=spec, gpu_rebinding_on_first_execution=binding_changes,
            stages={chain: [{k: s[k] for k in ("name", "model_stage", "expected_epochs", "starting_epoch", "early_stop_patience", "command")}
                for s in plan["stages"]] for chain, plan in zip(args.chains, plans)}), indent=2))
        return 0
    if args.prepare_only:
        args.outdir.parent.mkdir(parents=True, exist_ok=True)
        with (args.outdir.parent / f".{args.outdir.name}.launch.lock").open("a+") as admission:
            fcntl.flock(admission, fcntl.LOCK_EX)
            prepare(args, spec, seal, devices)
        print(json.dumps(dict(status="prepared_no_training_started", outdir=str(args.outdir))))
        return 0
    if args.foreground or args.run_internal:
        return supervise(args, spec, seal, devices)
    args.outdir.parent.mkdir(parents=True, exist_ok=True)
    # Supervisor detaches so shell/UI exit cannot falsely terminate the suite.
    command = [sys.executable, "-u", str(Path(__file__).resolve()), *sys.argv[1:], "--run-internal"]
    log_path = args.outdir.parent / f"{args.outdir.name}.supervisor.log"
    with log_path.open("a", buffering=1) as log:
        child = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True)
    print(json.dumps(dict(status="supervisor_spawned", controller=process_identity(child.pid),
        outdir=str(args.outdir), log=str(log_path), training_started=False,
        note="Each chain waits for an idle GPU and passes a real capacity profile before training."), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
