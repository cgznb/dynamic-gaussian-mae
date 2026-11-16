#!/usr/bin/env python3
"""Prepare and supervise a sealed joint experiment on one wholly idle GPU.

The waiting controller imports only the standard library. It observes every
GPU process and existing reservation lock, never signals another workload,
and does not create a CUDA context until admission has succeeded.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
STORE = Path("/projects/xts0030/public/cxx/gaussian_mae")
DEFAULT_PYTHON = "/personal_fast_storage/GMAE/.venv/bin/python"
REQUIRED_SOURCES = ("src/joint_gmae.py", "training/train_joint.py",
                    "scripts/launch_joint.py", "scripts/profile_joint.py")


def now():
    return datetime.now(timezone.utc).isoformat()


def digest_file(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("w") as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def process_identity(pid):
    try:
        fields = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(") ", 1)[1].split()
        return dict(pid=int(pid), start_ticks=int(fields[19]), state=fields[0])
    except (OSError, ValueError, IndexError):
        return None


def same_process(identity):
    live = process_identity(identity.get("pid")) if identity else None
    return bool(live and live["start_ticks"] == identity.get("start_ticks") and live["state"] != "Z")


def gpu_inventory():
    raw = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu",
                                   "--format=csv,noheader,nounits"], text=True, timeout=20)
    devices = []
    for line in raw.splitlines():
        index, uuid, name, total, used, free, utilization = (item.strip() for item in line.split(","))
        devices.append(dict(index=int(index), uuid=uuid, name=name, total_bytes=int(total) * 2**20,
                            used_bytes=int(used) * 2**20, free_bytes=int(free) * 2**20,
                            utilization_percent=int(utilization), compute_processes=None))
    # Missing process telemetry is unknown capacity, never an empty GPU.
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory",
                                       "--format=csv,noheader,nounits"], text=True, timeout=20)
    observed = []
    for line in processes.splitlines():
        if not line.strip():
            continue
        uuid, pid, used = (item.strip() for item in line.split(","))
        observed.append(dict(uuid=uuid, pid=int(pid), used_memory_mib=used))
    for device in devices:
        device["compute_processes"] = [item for item in observed if item["uuid"] == device["uuid"]]
    return devices


def idle_reason(device, fraction=.7):
    if device.get("compute_processes") is None:
        return "process_telemetry_unknown"
    if device["compute_processes"]:
        return "active_compute_processes"
    if device["used_bytes"] > 1024 * 2**20:
        return "occupied_memory"
    if device["utilization_percent"] > 5:
        return "gpu_utilization"
    if device["total_bytes"] - device["used_bytes"] < math.ceil(fraction * device["total_bytes"]) + 2 * 2**30:
        return "insufficient_headroom"
    return None


def lock_is_held(path):
    path = Path(path)
    if not path.exists():
        return False
    try:
        with path.open("r+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(handle, fcntl.LOCK_UN)
        return False
    except BlockingIOError:
        return True
    except OSError:
        # An unreadable reservation cannot be treated as released.
        return True


def foreign_locks(experiments, uuid):
    experiments = Path(experiments)
    candidates = list(experiments.glob(f"*{uuid}*.lock"))
    own_name = f".joint_s123.{uuid}.lock"
    candidates = [path for path in candidates if path.name != own_name]
    # Earlier staged launchers use a generic filename; read their UUID binding.
    for path in experiments.glob("spatial*/plan.json"):
        try:
            plan = read_json(path)
            candidate = Path(plan.get("gpu_lock_path", ""))
            if plan.get("gpu", {}).get("uuid") == uuid and candidate.parent == experiments:
                candidates.append(candidate)
        except (OSError, ValueError, TypeError):
            continue
    return sorted({str(path) for path in candidates if lock_is_held(path)})


def training_command(python, root, run, image_dir, partition):
    return [str(python), "-u", str(root / "training/train_joint.py"),
        "--image-dir", str(image_dir), "--partition-file", str(partition),
        "--outdir", str(run / "training"), "--epochs", "200",
        "--batch-size", "4", "--gradient-accumulation", "8", "--precision", "bf16",
        "--device", "cuda:0", "--memory-fraction", "0.7", "--workers", "4", "--threads", "4",
        "--seed", "44", "--val-seed", "1044", "--lr", "0.0001", "--min-lr", "0", "--warmup-epochs", "0",
        "--optimizer-betas", "0.9", "0.95", "--weight-decay", "0.05",
        "--val-samples", "256", "--vis-samples", "4", "--val-every", "1000", "--save-every", "1000", "--log-every", "20",
        "--count-cost", "0.001", "--reference-budget", "512", "--gain-loss-weight", "0.01", "--gain-scale", "0.001",
        "--gain-block-size", "8", "--gain-max-rounds", "4", "--gain-candidates-per-state", "4", "--gain-exploration-prob", "0.5"]


def trainer_source_hashes(snapshot):
    """Read the trainer's literal source list without importing torch/CUDA."""
    snapshot = Path(snapshot).resolve()
    tree = ast.parse((snapshot / "training/train_joint.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "SOURCE_FILES" for target in node.targets):
            names = ast.literal_eval(node.value)
            if not isinstance(names, tuple) or not names or len(set(names)) != len(names):
                raise ValueError("Trainer source-file list must be a nonempty unique tuple")
            result = {}
            for name in names:
                path = (snapshot / name).resolve()
                if not path.is_relative_to(snapshot) or not path.is_file():
                    raise ValueError("Trainer source path escapes the sealed snapshot")
                result[name] = digest_file(path)
            if not {"src/joint_gmae.py", "training/train_joint.py"}.issubset(result):
                raise ValueError("Joint model and trainer must be source-sealed")
            return result
    raise ValueError("Trainer lacks a literal SOURCE_FILES seal")


def recheck_idle_gpu(uuid, experiments, fraction):
    """Reject a foreign arrival in the profile-to-training launch gap."""
    repeated = next((item for item in gpu_inventory() if item["uuid"] == uuid), None)
    if repeated is None:
        raise ValueError("Admitted GPU disappeared before training launch")
    reason = idle_reason(repeated, fraction)
    conflicts = foreign_locks(experiments, uuid)
    if reason is not None or conflicts:
        raise ValueError(f"GPU occupied or reserved before training launch: {reason}, {conflicts}")
    return repeated


def validate_terminal_receipt(final, plan):
    if (final.get("status") != "completed" or final.get("training_completed") is not True
            or final.get("execution_kind") != "full_selected_training" or final.get("full_epochs_completed") != plan["expected_epochs"]
            or final.get("step") != plan["expected_steps"] or final.get("next_batch") != 0 or final.get("test_used") is not False):
        raise ValueError("Trainer exited without the required full 200-epoch terminal receipt")
    expected = plan.get("trainer_source_sha256")
    if not expected or final.get("source_sha256") != expected:
        raise ValueError("Terminal trainer source hashes differ from the exact sealed trainer source set")


def prepare(run, *, python=DEFAULT_PYTHON, image_dir=None, partition=None):
    run = Path(run).resolve()
    if run.exists():
        raise ValueError(f"Fresh preparation requires a new output directory: {run}")
    image_dir = Path(image_dir or STORE / "celeba/img_align_celeba").resolve()
    partition = Path(partition or STORE / "celeba/list_eval_partition.txt").resolve()
    if not Path(python).is_file() or not image_dir.is_dir() or not partition.is_file():
        raise ValueError("Python executable and official CelebA data paths must exist")
    for name in REQUIRED_SOURCES:
        if not (ROOT / name).is_file():
            raise ValueError(f"Joint implementation is incomplete: {name}")
    counts = {"0": 0, "1": 0, "2": 0}
    seen = set()
    for line in partition.read_text().splitlines():
        if not line.strip():
            continue
        name, split = line.split()
        if split not in counts or name in seen or Path(name).name != name:
            raise ValueError("Invalid official partition membership")
        counts[split] += 1
        seen.add(name)
    if counts != {"0": 162770, "1": 19867, "2": 19962}:
        raise ValueError(f"Unexpected official partition counts: {counts}")
    run.mkdir(parents=True)
    snapshot = run / "source_snapshot"
    shutil.copytree(ROOT, snapshot, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".cache", ".git", ".venv"))
    hashes = {str(path.relative_to(snapshot)): digest_file(path) for path in sorted(snapshot.rglob("*")) if path.is_file()}
    command = training_command(python, snapshot, run, image_dir, partition)
    plan = dict(schema_version=1, variant="joint_s123_online_v1", created_at=now(),
        python=str(Path(python).absolute()), snapshot_root=str(snapshot), source_sha256=hashes,
        trainer_source_sha256=trainer_source_hashes(snapshot),
        source_seal_sha256=digest_json(hashes), run_root=str(run), experiments_root=str(run.parent),
        image_dir=str(image_dir), partition_file=str(partition), partition_sha256=digest_file(partition), official_counts=counts,
        training_command=command, training_command_sha256=digest_json(command),
        expected_epochs=200, expected_steps=1017400, expected_next_batch=0,
        physical_batch=4, accumulation=8, effective_batch=32, visible_gpu_count=1,
        memory_fraction=.7, gpu_selection="automatic_first_wholly_idle_uuid", idle_confirmations=3,
        poll_seconds=10, initialization="random_from_scratch", test_used=False,
        admission_policy="zero compute processes, <=1GiB occupied, <=5 percent utilization, foreign reservation locks released; recheck under lock",
        training_recipe=dict(lr=1e-4, min_lr=0., warmup_epochs=0., schedule="cosine", epochs=200, seed=44,
                             val_seed=1044, validation_images=256, gain_loss_weight=.01, gain_scale=.001),
        profile=dict(steps_per_case=2, cases=["max_capacity_1024", "append_trajectory_near_capacity"],
                     experiment_results=False, must_pass_before_training=True))
    write_json(run / "plan.json", plan)
    write_json(run / "status.json", dict(status="prepared", updated_at=now(), training_started=False, training_completed=False,
                                         source_seal_sha256=plan["source_seal_sha256"]))
    return plan


class Controller:
    def __init__(self, run):
        self.run = Path(run).resolve()
        self.plan = read_json(self.run / "plan.json")
        self.plan_sha256 = digest_file(self.run / "plan.json")
        self.snapshot = Path(self.plan["snapshot_root"])
        self.child = None
        self.gpu_lock = None
        self.controller_lock = None

    def verify_sources(self):
        if self.plan.get("schema_version") != 1 or self.plan["run_root"] != str(self.run):
            raise ValueError("Unsupported or relocated plan")
        if self.snapshot != self.run / "source_snapshot":
            raise ValueError("Snapshot must be within the independent run root")
        if digest_json(self.plan["source_sha256"]) != self.plan["source_seal_sha256"]:
            raise ValueError("Source seal is inconsistent")
        for name, expected in self.plan["source_sha256"].items():
            path = (self.snapshot / name).resolve()
            if not path.is_relative_to(self.snapshot) or not path.is_file() or digest_file(path) != expected:
                raise ValueError(f"Sealed source changed: {name}")
        if digest_json(self.plan["training_command"]) != self.plan["training_command_sha256"]:
            raise ValueError("Training command seal is inconsistent")
        if trainer_source_hashes(self.snapshot) != self.plan.get("trainer_source_sha256"):
            raise ValueError("Trainer source list differs from the sealed plan")
        if digest_file(self.plan["partition_file"]) != self.plan["partition_sha256"]:
            raise ValueError("Official data partition changed")

    def update(self, status, **fields):
        value = dict(status=status, updated_at=now(), controller=process_identity(os.getpid()),
            plan_sha256=self.plan_sha256, source_seal_sha256=self.plan["source_seal_sha256"],
            training_completed=status == "completed", **fields)
        write_json(self.run / "status.json", value)
        return value

    def event(self, event_name, **fields):
        value = dict(event=event_name, time=now(), **fields)
        line = json.dumps(value, sort_keys=True, allow_nan=False)
        with (self.run / "controller_events.jsonl").open("a", buffering=1) as handle:
            handle.write(line + "\n")
        print(line, flush=True)

    def acquire_idle_gpu(self):
        stable = {}
        while True:
            try:
                inventory = gpu_inventory()
                errors = None
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                inventory, errors = [], str(error)
            decisions = []
            for device in inventory:
                uuid = device["uuid"]
                reason = idle_reason(device, self.plan["memory_fraction"])
                conflicts = foreign_locks(self.plan["experiments_root"], uuid)
                if conflicts:
                    reason = "foreign_reservation_lock"
                stable[uuid] = stable.get(uuid, 0) + 1 if reason is None else 0
                decisions.append(dict(gpu=device, wait_reason=reason, reservation_locks=conflicts,
                                      consecutive_idle_observations=stable[uuid]))
                if stable[uuid] < self.plan["idle_confirmations"]:
                    continue
                lock_path = Path(self.plan["experiments_root"]) / f".joint_s123.{uuid}.lock"
                handle = lock_path.open("a+")
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.close()
                    continue
                try:
                    repeated = next(item for item in gpu_inventory() if item["uuid"] == uuid)
                    if idle_reason(repeated, self.plan["memory_fraction"]) is not None or foreign_locks(self.plan["experiments_root"], uuid):
                        raise ValueError("GPU changed or was reserved during admission")
                except (OSError, subprocess.SubprocessError, ValueError, StopIteration):
                    handle.close()
                    stable[uuid] = 0
                    continue
                self.gpu_lock = handle
                handle.seek(0)
                handle.truncate()
                handle.write(json.dumps(dict(controller=process_identity(os.getpid()), run=str(self.run), uuid=uuid)) + "\n")
                handle.flush()
                return repeated
            self.update("waiting_for_idle_gpu", training_started=False, inventory=decisions, telemetry_error=errors,
                        visible_gpu_count=len(inventory))
            time.sleep(self.plan["poll_seconds"])

    def environment(self, uuid):
        environment = os.environ.copy()
        environment.update(CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONUNBUFFERED="1",
            OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1",
            TORCH_EXTENSIONS_DIR=str(self.run / "cache/torch_extensions"), CUDA_CACHE_PATH=str(self.run / "cache/cuda"))
        return environment

    def recheck_training_gpu(self, gpu):
        return recheck_idle_gpu(gpu["uuid"], self.plan["experiments_root"], self.plan["memory_fraction"])

    def child_run(self, command, kind, gpu):
        self.verify_sources()
        log = self.run / f"{kind}.log"
        with log.open("a", buffering=1) as handle:
            self.child = subprocess.Popen(command, cwd=self.snapshot, env=self.environment(gpu["uuid"]),
                                          stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT,
                                          pass_fds=(self.gpu_lock.fileno(),))
            identity = process_identity(self.child.pid)
            write_json(self.run / f"{kind}_launch.json", dict(command=command, command_sha256=digest_json(command),
                child=identity, gpu=gpu, visible_gpu_count=1, cuda_visible_devices=gpu["uuid"], launched_at=now(),
                source_seal_sha256=self.plan["source_seal_sha256"], log=str(log)))
            self.event("child_launched", kind=kind, child=identity, gpu_uuid=gpu["uuid"])
            while self.child.poll() is None:
                self.update("profiling" if kind == "profile" else "running", training_started=kind == "training",
                            child=identity, gpu=gpu, visible_gpu_count=1, phase=kind, log=str(log))
                time.sleep(self.plan["poll_seconds"])
            code = self.child.returncode
        self.event("child_exited", kind=kind, returncode=code, child=identity)
        if code != 0:
            raise RuntimeError(f"{kind} child failed with exit code {code}; see {log}")

    def run_controller(self):
        self.verify_sources()
        self.controller_lock = (self.run / ".controller.lock").open("a+")
        try:
            fcntl.flock(self.controller_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another controller owns this experiment")
        prior = read_json(self.run / "status.json")
        if prior.get("status") == "completed":
            raise ValueError("This experiment is already complete")
        if same_process(prior.get("child")):
            raise ValueError("A previously launched child is still alive; refusing a duplicate")
        if (self.run / "training/config.json").exists():
            raise ValueError("Existing training state requires explicit trainer resume; automatic fresh relaunch refused")
        if (self.run / "failure.json").exists():
            raise ValueError("This attempt has a failure receipt; inspect it before any new attempt")
        if (self.run / "capacity_profile.json").exists():
            raise ValueError("A profile already exists; inspect the previous attempt rather than silently reusing it")
        try:
            gpu = self.acquire_idle_gpu()
            self.event("gpu_admitted", gpu=gpu, visible_gpu_count=1)
            self.verify_sources()
            profile = [self.plan["python"], "-u", str(self.snapshot / "scripts/profile_joint.py"),
                "--plan", str(self.run / "plan.json"), "--gpu-uuid", gpu["uuid"], "--output", str(self.run / "capacity_profile.json")]
            self.child_run(profile, "profile", gpu)
            receipt = read_json(self.run / "capacity_profile.json")
            if (receipt.get("status") != "passed" or receipt.get("source_seal_sha256") != self.plan["source_seal_sha256"]
                    or receipt.get("training_command_sha256") != self.plan["training_command_sha256"]
                    or receipt.get("gpu_uuid") != gpu["uuid"] or receipt.get("visible_gpu_count") != 1
                    or not receipt.get("finite_forward_backward_optimizer") or len(receipt.get("cases", [])) != 2):
                raise ValueError("Capacity profile did not validate this exact sealed run and GPU")
            gpu = self.recheck_training_gpu(gpu)
            self.child_run(self.plan["training_command"], "training", gpu)
            final = read_json(self.run / "training/completion.json")
            validate_terminal_receipt(final, self.plan)
            checkpoint = self.run / "training/last.pt"
            if final.get("checkpoint_sha256") != digest_file(checkpoint):
                raise ValueError("Final checkpoint hash does not match the terminal receipt")
            completed = dict(status="completed", finished_at=now(), training_completed=True, gpu=gpu,
                controller=process_identity(os.getpid()), source_seal_sha256=self.plan["source_seal_sha256"],
                training_receipt=str(self.run / "training/completion.json"), checkpoint_sha256=final["checkpoint_sha256"],
                epochs=final["full_epochs_completed"], steps=final["step"], test_used=False)
            write_json(self.run / "completion.json", completed)
            self.update("completed", training_started=True, gpu=gpu, training_receipt=completed["training_receipt"])
            self.event("completed", **{key: value for key, value in completed.items() if key != "status"})
        except BaseException as error:
            failure = dict(status="failed", failed_at=now(), error_type=type(error).__name__, error=str(error),
                           traceback=traceback.format_exc(), child=process_identity(self.child.pid) if self.child else None)
            # A surviving child is reported, never terminated or relaunched.
            write_json(self.run / "failure.json", failure)
            self.update("failed", training_started=(self.run / "training/config.json").exists(),
                        error=str(error), child=failure["child"])
            raise
        finally:
            # The child inherits the lock FD, so a surviving child keeps its GPU
            # reservation if this controller is interrupted or exits abnormally.
            if self.gpu_lock:
                self.gpu_lock.close()
            if self.controller_lock:
                self.controller_lock.close()


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", "--session", dest="outdir", type=Path,
                        help="Independent experiment root; choose a new directory for preparation")
    parser.add_argument("--python", default=DEFAULT_PYTHON)
    parser.add_argument("--image-dir", type=Path, default=STORE / "celeba/img_align_celeba")
    parser.add_argument("--partition-file", type=Path, default=STORE / "celeba/list_eval_partition.txt")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--prepare", action="store_true", help="Seal source and plan without GPU work")
    action.add_argument("--dry-run", action="store_true", help="Print the exact recipe without writing or GPU work")
    action.add_argument("--run", action="store_true", help="Prepare if needed, then wait persistently for an idle GPU")
    return parser.parse_args(argv)


def main():
    args = arguments()
    run = (args.outdir or STORE / "experiments" / ("joint_s123_200ep_seed44_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))).resolve()
    if args.dry_run:
        print(json.dumps(dict(output=str(run), gpu_selection="auto; wholly idle only", training_started=False,
            command=training_command(args.python, run / "source_snapshot", run, args.image_dir, args.partition_file)), indent=2))
        return
    if not (run / "plan.json").exists():
        prepare(run, python=args.python, image_dir=args.image_dir, partition=args.partition_file)
    if args.prepare:
        Controller(run).verify_sources()
        print(json.dumps(dict(status="prepared", plan=str(run / "plan.json"), training_started=False)))
        return
    Controller(run).run_controller()


if __name__ == "__main__":
    main()
