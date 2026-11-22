#!/usr/bin/env python3
"""Run two independent GMAE stage chains, one on each discovered idle GPU."""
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
DEFAULT_OUTDIR = STORE / "experiments/spatial_2gpu_patience10_20261110"
NAMES = ("a_s1_continue_s2_s3", "b_joint_s12_s3")


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    p.add_argument("--image-dir", type=Path, default=STORE / "celeba/img_align_celeba")
    p.add_argument("--partition-file", type=Path, default=STORE / "celeba/list_eval_partition.txt")
    p.add_argument("--lr-policy", choices=("fixed",), default="fixed",
        help="All stages use fixed LR 1e-4 without warmup.")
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
    args.outdir = args.outdir.resolve()
    if args.outdir == TASK or args.outdir.is_relative_to(TASK):
        p.error("Run outputs must be outside this immutable task package")
    return args


def verify_seal():
    seal = read_json(TASK / "seal.json")
    if seal.get("expected_gpu_count") != 2:
        raise ValueError("This task requires two GPUs")
    for relative, expected in seal["source_sha256"].items():
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT) or digest_file(path) != expected:
            raise ValueError(f"Sealed source changed: {relative}")
    for relative, expected in seal["parent_sha256"].items():
        path = (TASK / relative).resolve()
        if not path.is_relative_to(TASK / "parents") or digest_file(path) != expected:
            raise ValueError(f"Immutable parent changed: {relative}")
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
    versions = json.loads(result.stdout.splitlines()[-1])
    parent_config = read_json(TASK / "parents/s1_50ep/config.json")
    if versions["torch"] != parent_config["torch_version"] or versions["cuda"] != parent_config["cuda_version"]:
        raise ValueError("S1 continuation requires the original PyTorch/CUDA runtime versions")
    return versions


def protocol(args, seal):
    counts = split_counts(args.partition_file)
    parent_manifest = read_json(TASK / "parents/s1_50ep/manifest.json")
    if digest_file(args.partition_file) != parent_manifest["partition_sha256"]:
        raise ValueError("Partition file differs from the completed S1 parent")
    if counts[0] != parent_manifest["train_count"] or counts[1] < 256:
        raise ValueError("Official training/validation cardinality differs from parent")
    if not args.image_dir.is_dir():
        raise ValueError("CelebA image directory is unavailable")
    return dict(schema_version=1, expected_gpu_count=2, task_root=str(TASK), runtime=runtime_versions(),
        source_sha256=seal["source_sha256"], parent_sha256=seal["parent_sha256"],
        python=str(Path(sys.executable).absolute()), image_dir=str(args.image_dir.resolve()),
        partition_file=str(args.partition_file.resolve()), partition_sha256=digest_file(args.partition_file),
        train_images=counts[0], validation_images=256, test_used=False, seed=44, val_seed=1044,
        physical_microbatch_size=4, gradient_accumulation=8, effective_batch_size=32,
        gain_batch_size=8, early_stop_patience=10, early_stop_min_delta=0.,
        memory_fraction=args.memory_fraction, workers=args.workers, poll_seconds=args.poll_seconds,
        lr_policy=args.lr_policy, no_warmup=True, starting_lr=1e-4,
        s1_continuation=dict(start_epoch=50, maximum_additional_epochs=150, maximum_total_epochs=200,
            constant_lr=1e-4, inherit_optimizer_rng_sampler_and_count_ema=True),
        new_stage_max_epochs=200,
        selection_metrics=dict(s1="validation full-image RGB MSE", s2="validation full-image RGB MSE",
            joint_s12="validation full-image RGB MSE", s3="validation final_mse + count_cost * final_count / reference_budget"),
        stage_transition="immutable previous-stage best checkpoint", joint_s12_initialization="random from scratch")


def build_plan(args, spec, seal, gpu, chain):
    session = args.outdir / chain
    py = spec["python"]
    steps_dynamic = math.ceil(math.ceil(spec["train_images"] / 4) / 8)
    steps_gain = math.ceil(spec["train_images"] / 8)
    common = ["--image-dir", spec["image_dir"], "--partition-file", spec["partition_file"],
        "--outdir", "{outdir}", "--device", "cuda:0", "--memory-fraction", str(args.memory_fraction),
        "--workers", str(args.workers), "--threads", "4", "--seed", "44", "--val-seed", "1044",
        "--val-samples", "256", "--val-every", "1000", "--save-every", "500",
        "--epochs", "200", "--warmup-epochs", "0", "--lr", "0.0001",
        "--early-stop-patience", "10", "--early-stop-min-delta", "0"]
    profile_common = [py, "{snapshot_root}/scripts/profile_spatial_training.py",
        "--image-dir", spec["image_dir"], "--partition-file", spec["partition_file"],
        "--output", "{profile_receipt}", "--device", "cuda:0", "--memory-fraction", str(args.memory_fraction),
        "--steps", "2", "--threads", "4", "--seed", "44", "--gpu-uuid", "{gpu_uuid}",
        "--profile-name", "{stage}", "--source-seal-sha256", "{source_seal_sha256}",
        "--command-sha256", "{command_sha256}"]
    def stage(name, model_stage, initialization=(), scratch=False, starting_epoch=0):
        gain = model_stage == "gain"
        command = [py, "{snapshot_root}/training/train_gain.py" if gain else "{snapshot_root}/training/train_dynamic.py", *common,
            "--min-lr", "0.0001",
            "--batch-size", "8" if gain else "4", "--log-every", "50" if gain else "20", *initialization]
        if gain:
            command += ["--teacher-checkpoint", "{parent_checkpoint}", "--precision", "fp32", "--teacher-precision", "fp32",
                "--gain-block-size", "8", "--gain-max-rounds", "4", "--gain-candidates-per-state", "4",
                "--gain-exploration-prob", "0.5", "--gain-scale-pilot-images", "256"]
        else:
            command += ["--model-stage", model_stage, "--gradient-accumulation", "8", "--precision", "bf16",
                "--optimizer-betas", "0.9", "0.95", "--weight-decay", "0.05",
                "--count-cost", "0.001", "--reference-budget", "512", "--vis-samples", "4"]
        prof = [*profile_common, "--stage", model_stage, "--batch-size", "8" if gain else "4",
            "--gradient-accumulation", "1" if gain else "8"]
        prof += ["--from-scratch"] if scratch else ["--checkpoint", "{parent_checkpoint}"]
        return dict(name=name, kind="gain" if gain else "dynamic", model_stage=model_stage,
            outdir=str(session / name), expected_epochs=200,
            expected_steps=200 * (steps_gain if gain else steps_dynamic), starting_epoch=starting_epoch,
            early_stop_patience=10, minimum_free_bytes=8 * 2**30,
            command=command, profile_command=prof, profile_receipt=str(session / "profiles" / f"{name}.json"),
            freeze_best_to=str(session / "parents" / f"{name}_best.pt"))
    parent_last = TASK / "parents/s1_50ep/last.pt"
    parent_best = TASK / "parents/s1_50ep/best.pt"
    if chain == NAMES[0]:
        parent = dict(kind="checkpoint", checkpoint=str(parent_last), sha256=seal["parent_sha256"]["parents/s1_50ep/last.pt"])
        stages = [stage("s1_continue", "intensity_ca", ["--continue-from", "{parent_checkpoint}",
            "--continue-best-from", str(parent_best)], starting_epoch=50),
            stage("s2", "dual_ca", ["--transfer-from", "{parent_checkpoint}"]), stage("s3", "gain")]
    else:
        parent = dict(kind="random", seed=44)
        stages = [stage("joint_s12", "dual_ca", ["--joint-s12-from-scratch"], scratch=True), stage("s3", "gain")]
    return dict(schema_version=1, python=py, snapshot_root=str(ROOT), gpu=dict(index=gpu["index"], uuid=gpu["uuid"]),
        expected_gpu_count=2, require_idle_gpu=True, strict_capacity_receipt=True,
        gpu_lock_path=str(STORE / "experiments" / f".spatial_two_gpu_{gpu['uuid']}.lock"),
        parent=parent, poll_seconds=args.poll_seconds, memory_budget_fraction=.95, global_headroom_bytes=2 * 2**30,
        source_sha256=seal["source_sha256"],
        protected_artifacts={str(TASK / relative): value for relative, value in seal["parent_sha256"].items()},
        environment=dict(CUDA_VISIBLE_DEVICES="{gpu_uuid}", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONUNBUFFERED="1",
            TORCH_HOME="/personal_fast_storage/GMAE/.cache/torch", TORCH_EXTENSIONS_DIR="/personal_fast_storage/GMAE/.cache/torch_extensions"),
        stages=stages)


def inventory_two():
    devices = sorted(gpu_inventory(), key=lambda d: d["index"])
    if len(devices) != 2 or len({d["uuid"] for d in devices}) != 2:
        raise ValueError(f"This launcher requires exactly 2 distinct physical GPUs; detected {len(devices)}")
    if any(d.get("compute_processes") is None for d in devices):
        raise ValueError("GPU process telemetry is unavailable")
    return devices


def prepare(args, spec, seal, devices):
    args.outdir.mkdir(parents=True, exist_ok=True)
    protocol_path = args.outdir / "suite_protocol.json"
    if protocol_path.exists():
        if read_json(protocol_path) != spec:
            raise ValueError("Existing suite protocol differs; use the original options or a new outdir")
    else:
        if any(args.outdir.iterdir()):
            raise ValueError("Refusing a nonempty output directory without suite_protocol.json")
        write_json(protocol_path, spec)
    plans = []
    for chain, gpu in zip(NAMES, devices):
        session = args.outdir / chain
        session.mkdir(exist_ok=True)
        plan = build_plan(args, spec, seal, gpu, chain)
        path = session / "plan.json"
        if path.exists() and read_json(path) != plan:
            raise ValueError("Existing plan differs, including GPU UUID binding; no migration or overwrite was performed")
        if not path.exists():
            write_json(path, plan)
        controller = StageController(session, retry_failed=args.retry_failed)
        controller.verify_sources()
        plans.append(plan)
    return plans


def report_status(outdir):
    value = dict(outdir=str(outdir), checked_at=now())
    for name, path in [("suite", outdir / "suite_status.json"), *[(name, outdir / name / "status.json") for name in NAMES]]:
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
        plans = prepare(args, spec, seal, devices)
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
                controller=process_identity(os.getpid()), expected_gpu_count=2,
                gpu_bindings=[p["gpu"] for p in plans], source_seal_sha256=digest_json(seal["source_sha256"]),
                chains=launched)
            write_json(state_path, state)
        update("starting")
        for chain in NAMES:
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
            for chain in NAMES:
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
                return 0 if success else 1
            update("running")
            time.sleep(args.poll_seconds)


def main(argv=None):
    args = arguments(argv)
    if args.status:
        report_status(args.outdir)
        return 0
    seal = verify_seal()
    spec = protocol(args, seal)
    devices = inventory_two()
    if args.check_only:
        plans = [build_plan(args, spec, seal, gpu, chain) for chain, gpu in zip(NAMES, devices)]
        print(json.dumps(dict(status="preflight_passed_no_training_started", checked_at=now(), expected_gpu_count=2,
            gpu_inventory=devices, protocol=spec,
            stages={chain: [{k: s[k] for k in ("name", "model_stage", "expected_epochs", "starting_epoch", "early_stop_patience", "command")}
                for s in plan["stages"]] for chain, plan in zip(NAMES, plans)}), indent=2))
        return 0
    if args.prepare_only:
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
