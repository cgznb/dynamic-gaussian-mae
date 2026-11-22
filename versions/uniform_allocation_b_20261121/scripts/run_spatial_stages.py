#!/usr/bin/env python3
"""Persistently supervise sealed S1 -> S2 -> gain -> evaluation commands.

The plan supplies command argument lists and stage-specific capacity probes.
No shell is used, and waiting never creates a CUDA context. Existing GPU
processes are observed but never stopped. A failed child is terminal until an
operator explicitly restarts with --retry-failed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

# Profile receipts contain the model/trainer sources imported by the bounded
# CUDA child.  Older plans predate the explicit profile_source_sha256 field;
# this list provides a backward-compatible default for those plans.
DEFAULT_PROFILE_SOURCE_FILES = frozenset({
    "src/gmae.py", "src/intensity_gmae.py", "src/spatial_reader.py", "src/spatial_gmae.py",
    "src/gain_controller.py", "src/gain_predictor.py",
    "training/train_dynamic.py", "training/checkpoint_loading.py", "training/early_stopping.py",
    "training/gain_supervision.py", "training/train_gain.py", "repro/paper_schedule.py",
    "scripts/profile_spatial_training.py",
})


def now():
    return datetime.now(timezone.utc).isoformat()


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def process_identity(pid):
    try:
        text = Path(f"/proc/{int(pid)}/stat").read_text()
        tail = text.rsplit(") ", 1)[1].split()
        # starttime is Linux stat field 22; tail starts at field 3.
        return dict(pid=int(pid), start_ticks=int(tail[19]), state=tail[0])
    except (OSError, ValueError, IndexError):
        return None


def same_process(identity):
    live = process_identity(identity["pid"]) if identity else None
    return bool(live and live["start_ticks"] == identity.get("start_ticks") and live["state"] != "Z")


def gpu_inventory(test_inventory=None):
    if test_inventory is not None:
        return read_json(test_inventory)
    raw = subprocess.check_output(["nvidia-smi",
        "--query-gpu=index,uuid,name,memory.total,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True, timeout=20)
    devices = []
    for line in raw.splitlines():
        index, uuid, name, total, free, utilization = (part.strip() for part in line.split(","))
        devices.append(dict(index=int(index), uuid=uuid, name=name,
            total_bytes=int(total) * 2**20, free_bytes=int(free) * 2**20,
            utilization_percent=int(utilization)))
    try:
        raw_processes = subprocess.check_output(["nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
            text=True, timeout=20)
        processes = []
        for line in raw_processes.splitlines():
            uuid, pid, used = (part.strip() for part in line.split(","))
            processes.append(dict(uuid=uuid, pid=int(pid), used_memory_mib=used,
                used_memory_bytes=int(used) * 2**20 if used.isdigit() else 0))
        for device in devices:
            device["compute_processes"] = [p for p in processes if p["uuid"] == device["uuid"]]
    except (OSError, subprocess.SubprocessError, ValueError):
        for device in devices:
            device["compute_processes"] = None
    return devices


class StageController:
    def __init__(self, session, *, test_inventory=None, retry_failed=False):
        self.session = Path(session).resolve()
        self.plan_path = self.session / "plan.json"
        self.plan = read_json(self.plan_path)
        self.plan_sha256 = digest_file(self.plan_path)
        self.root = Path(self.plan["snapshot_root"]).resolve()
        self.poll_seconds = float(self.plan.get("poll_seconds", 30))
        if not 0 < self.poll_seconds <= 30:
            raise ValueError("poll_seconds must be in (0,30]")
        self.memory_budget_fraction = float(self.plan.get("memory_budget_fraction", .9))
        if not 0 < self.memory_budget_fraction <= 1:
            raise ValueError("memory_budget_fraction must be in (0,1]")
        self.test_inventory = test_inventory
        self.retry_failed = retry_failed
        self.initial_parent = dict(self.plan.get("parent", dict(kind="random", seed=44)))
        self.source_seal_sha256 = digest_json(self.plan["source_sha256"])
        self.state_path = self.session / "status.json"
        self.state = read_json(self.state_path) if self.state_path.exists() else {}
        if self.state and self.state.get("plan_sha256") != self.plan_sha256:
            raise ValueError("The plan changed after controller execution began")
        self.lock = None
        self.gpu_lock = None
        self.child = None
        self.event_file = None
        self._validate_plan()

    def profile_source_hashes(self):
        explicit = self.plan.get("profile_source_sha256")
        if explicit is not None:
            return explicit
        candidates = {name: expected for name, expected in self.plan["source_sha256"].items()
                      if name in DEFAULT_PROFILE_SOURCE_FILES}
        return candidates or self.plan["source_sha256"]

    def _validate_plan(self):
        if self.plan.get("schema_version") != 1:
            raise ValueError("Unsupported staged plan schema")
        if not Path(self.plan["python"]).is_file():
            raise ValueError("Plan Python executable is missing")
        names = []
        for stage in self.plan["stages"]:
            names.append(stage["name"])
            if stage["kind"] not in {"dynamic", "gain", "evaluation"}:
                raise ValueError("Stage kind must be dynamic, gain or evaluation")
            self._session_path(stage["outdir"])
            if stage["kind"] != "evaluation":
                if stage["expected_epochs"] < 1 or stage["expected_steps"] < 1:
                    raise ValueError("Expected full-training epochs and steps must be positive")
                if "freeze_best_to" in stage:
                    self._session_path(stage["freeze_best_to"])
            self._session_path(stage["profile_receipt"])
            if not stage.get("profile_command") or not stage.get("command"):
                raise ValueError("Each stage needs argument-list profile and training/evaluation commands")
            if int(stage.get("minimum_free_bytes", 0)) < 0:
                raise ValueError("minimum_free_bytes must be nonnegative")
        if not names or len(set(names)) != len(names):
            raise ValueError("Stage names must be nonempty and unique")
        if not self.plan["source_sha256"]:
            raise ValueError("A nonempty immutable source seal is required")
        profile_sources = self.profile_source_hashes()
        if not isinstance(profile_sources, dict) or not profile_sources:
            raise ValueError("A nonempty profile source seal is required")
        if any(name not in self.plan["source_sha256"]
               or self.plan["source_sha256"][name] != expected
               for name, expected in profile_sources.items()):
            raise ValueError("Profile source seal must be a matching subset of the immutable source seal")
        kind = self.initial_parent.get("kind", "checkpoint")
        if kind == "random":
            seed = self.initial_parent.get("seed", 44)
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                raise ValueError("Random initialization seed must be a nonnegative integer")
            self.initial_parent["seed"] = seed
            if any(key in self.initial_parent for key in ("checkpoint", "sha256")):
                raise ValueError("Random initialization cannot specify a parent checkpoint or hash")
            first = self.plan["stages"][0]
            if first["kind"] != "dynamic":
                raise ValueError("A random root must begin with full dynamic-model training")
            forbidden = {"--init-from", "--transfer-from", "--resume"}
            if any(str(argument).split("=", 1)[0] in forbidden for argument in first["command"]):
                raise ValueError("A random first-stage plan must omit initialization, transfer and resume flags")
            if any(str(argument).split("=", 1)[0] in (forbidden | {"--checkpoint"})
                    for argument in first["profile_command"]):
                raise ValueError("A random first-stage capacity profile must not load a checkpoint")
            if "--seed" in first["command"]:
                index = first["command"].index("--seed")
                if (index + 1 >= len(first["command"]) or
                        (first["command"][index + 1] != "{parent_seed}" and int(first["command"][index + 1]) != seed)):
                    raise ValueError("Random-root seed disagrees with the first training command")
        elif kind != "checkpoint" or not all(key in self.initial_parent for key in ("checkpoint", "sha256")):
            raise ValueError("Initial parent must be a checkpoint+hash or kind=random with a seed")

    def _session_path(self, path):
        resolved = Path(path).resolve()
        if not resolved.is_relative_to(self.session):
            raise ValueError(f"Stage output must stay inside its isolated session: {path}")
        if resolved == self.root or resolved.is_relative_to(self.root):
            raise ValueError("Stage outputs cannot write into the sealed source snapshot")
        return resolved

    def event(self, event_name, **fields):
        record = dict(event=event_name, time=now(), controller_pid=os.getpid(), **fields)
        line = json.dumps(record, sort_keys=True, allow_nan=False)
        if self.event_file:
            self.event_file.write(line + "\n")
        print(line, flush=True)

    def update(self, status, **fields):
        self.state.update(status=status, heartbeat_at=now(), controller=process_identity(os.getpid()),
            plan_sha256=self.plan_sha256, source_seal_sha256=self.source_seal_sha256, **fields)
        write_json(self.state_path, self.state)

    def verify_sources(self):
        if digest_file(self.plan_path) != self.plan_sha256:
            raise ValueError("Plan changed while controller was running")
        for relative, expected in self.plan["source_sha256"].items():
            path = (self.root / relative).resolve()
            if not path.is_relative_to(self.root) or digest_file(path) != expected:
                raise ValueError(f"Sealed source changed: {relative}")
        for path, expected in self.plan.get("protected_artifacts", {}).items():
            if digest_file(path) != expected:
                raise ValueError(f"Protected artifact changed: {path}")

    def selected_gpu(self):
        devices = gpu_inventory(self.test_inventory)
        expected_count = self.plan.get("expected_gpu_count")
        if expected_count is not None and len(devices) != expected_count:
            raise ValueError(f"Expected {expected_count} physical GPUs, found {len(devices)}")
        expected = self.plan["gpu"]
        matches = [device for device in devices if device["index"] == expected["index"]]
        if len(matches) != 1 or matches[0]["uuid"] != expected["uuid"]:
            raise ValueError("GPU index/UUID identity no longer matches the authorized device")
        selected = dict(matches[0])
        processes = selected.get("compute_processes")
        reservations = self.plan.get("gpu_reservations", [])
        if reservations and processes is None:
            raise RuntimeError("GPU process telemetry is unavailable; cannot verify protected reservations")
        additional = 0
        active = []
        for reservation in reservations:
            if reservation["uuid"] != selected["uuid"]:
                continue
            matches = [p for p in (processes or []) if p["pid"] == reservation["host_pid"]]
            live = bool(matches) or same_process(reservation.get("container_identity"))
            if live:
                used = sum(p.get("used_memory_bytes", int(p.get("used_memory_mib", 0)) * 2**20) for p in matches)
                pending = max(0, int(reservation["reservation_bytes"]) - used)
                additional += pending
                active.append(dict(**reservation, observed_used_bytes=used, additional_reserved_bytes=pending))
        headroom = int(self.plan.get("global_headroom_bytes", 0))
        used_total = selected["total_bytes"] - selected["free_bytes"]
        budget_free = int(selected["total_bytes"] * self.memory_budget_fraction) - used_total
        selected.update(effective_free_bytes=max(0, min(selected["free_bytes"], budget_free) - additional - headroom),
            additional_reserved_bytes=additional, active_reservations=active,
            global_headroom_bytes=headroom, memory_budget_fraction=self.memory_budget_fraction)
        return selected, devices

    def acquire_gpu(self, stage):
        path = Path(self.plan["gpu_lock_path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            candidate = path.open("a+")
            try:
                fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                candidate.close()
                self.update("waiting_for_resources", stage=stage["name"], waiting_reason="cooperative_gpu_lock", child=None)
                time.sleep(self.poll_seconds)
                continue
            self.gpu_lock = candidate
            device, inventory = self.selected_gpu()
            if self.plan.get("require_idle_gpu") and device.get("compute_processes") != []:
                fcntl.flock(candidate, fcntl.LOCK_UN)
                candidate.close()
                self.gpu_lock = None
                self.update("waiting_for_resources", stage=stage["name"], waiting_reason="gpu_has_existing_compute_jobs",
                    gpu_inventory=inventory, admission_gpu=device, child=None)
                time.sleep(self.poll_seconds)
                continue
            minimum = int(stage.get("minimum_free_bytes", 0))
            if device["effective_free_bytes"] >= minimum:
                self.update("admitted", stage=stage["name"], gpu_inventory=inventory, admission_gpu=device, child=None)
                return
            fcntl.flock(candidate, fcntl.LOCK_UN)
            candidate.close()
            self.gpu_lock = None
            self.update("waiting_for_resources", stage=stage["name"], waiting_reason="minimum_free_memory",
                required_free_bytes=minimum, gpu_inventory=inventory, admission_gpu=device, child=None)
            time.sleep(self.poll_seconds)

    def release_gpu(self):
        if self.gpu_lock:
            # An inherited descriptor shares the flock's open-file description.
            # Closing only our descriptor preserves the child's reservation if
            # the controller is interrupted while that child is still alive.
            live_child = bool(self.child is not None and self.child.poll() is None) or same_process(self.state.get("child"))
            if not live_child:
                fcntl.flock(self.gpu_lock, fcntl.LOCK_UN)
            self.gpu_lock.close()
            self.gpu_lock = None

    def expand_command(self, stage, parent, *, profile=False):
        values = dict(snapshot_root=str(self.root), session=str(self.session), outdir=str(stage["outdir"]),
            gpu_index=str(self.plan["gpu"]["index"]), gpu_uuid=self.plan["gpu"]["uuid"],
            profile_receipt=str(stage["profile_receipt"]), stage=stage["name"],
            source_seal_sha256=self.source_seal_sha256)
        if parent.get("kind") == "random":
            values["parent_seed"] = str(parent["seed"])
        else:
            values.update(parent_checkpoint=parent["checkpoint"], parent_sha256=parent["sha256"])
        if profile:
            values["command_sha256"] = digest_json(self.expand_command(stage, parent))
        values.update({str(key): str(value) for key, value in stage.get("variables", {}).items()})
        try:
            command = [str(argument).format_map(values) for argument in stage["profile_command" if profile else "command"]]
        except KeyError as error:
            raise ValueError(f"Unavailable command placeholder {error}; a random root has no parent checkpoint") from error
        if not command or Path(command[0]).resolve() != Path(self.plan["python"]).resolve():
            raise ValueError("Commands must use the plan's fixed Python executable")
        return command

    def monitor(self, stage, identity, *, child=None, kind="training"):
        while same_process(identity):
            self.update("profiling" if kind == "profile" else "running", stage=stage["name"],
                child=identity, child_kind=kind, gpu_inventory=gpu_inventory(self.test_inventory))
            time.sleep(self.poll_seconds)
            if child is not None and child.poll() is not None:
                break
        if child is not None:
            return child.wait()
        return None

    def launch(self, stage, command, kind):
        self.verify_sources()
        directory = self.session / "controller_logs"
        directory.mkdir(exist_ok=True)
        log_path = directory / f"{stage['name']}.{kind}.log"
        environment = dict(os.environ)
        substitutions = dict(snapshot_root=str(self.root), session=str(self.session),
            gpu_index=str(self.plan["gpu"]["index"]), gpu_uuid=self.plan["gpu"]["uuid"])
        environment.update({str(key): str(value).format_map(substitutions)
            for key, value in self.plan.get("environment", {}).items()})
        with log_path.open("a", buffering=1) as handle:
            child = subprocess.Popen(command, cwd=self.root, stdout=handle, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True,
                pass_fds=(self.gpu_lock.fileno(),) if self.gpu_lock else (), env=environment)
            identity = process_identity(child.pid)
            if identity is None:
                code = child.wait()
                raise RuntimeError(f"{kind} child disappeared before identity capture: {code}")
            self.child = child
            self.update("profiling" if kind == "profile" else "running", stage=stage["name"],
                command=command, command_sha256=digest_json(command), child=identity, child_kind=kind,
                log_path=str(log_path), child_started_at=now())
            self.event("child_started", stage=stage["name"], kind=kind, child=identity,
                command=command, log_path=str(log_path))
            code = self.monitor(stage, identity, child=child, kind=kind)
            self.child = None
            self.event("child_finished", stage=stage["name"], kind=kind, returncode=code)
            self.update("child_finished", child=None, last_returncode=code)
            return code

    def profile(self, stage, parent, training_command):
        path = Path(stage["profile_receipt"])
        expected_command_hash = digest_json(self.expand_command(stage, parent))
        checks = dict(stage=stage["name"], gpu_uuid=self.plan["gpu"]["uuid"],
            source_seal_sha256=self.source_seal_sha256, command_sha256=expected_command_hash)
        cached_receipt = None
        if path.exists():
            existing = read_json(path)
            if (str(existing.get("status", "")).startswith("passed")
                    and all(existing.get(key) == value for key, value in checks.items())):
                cached_receipt = existing
        while True:
            self.acquire_gpu(stage)
            if cached_receipt is None:
                if path.exists():
                    archive = path.with_name(f"{path.stem}.before_profile.{time.time_ns()}{path.suffix}")
                    os.replace(path, archive)
                command = self.expand_command(stage, parent, profile=True)
                started = time.time()
                code = self.launch(stage, command, "profile")
                if code != 0:
                    raise RuntimeError(f"Stage capacity profile failed with exit code {code}")
                receipt = read_json(path)
                if path.stat().st_mtime < started - 1:
                    raise ValueError("Capacity profile receipt predates this profiling attempt")
            else:
                receipt = cached_receipt
            for key, expected in checks.items():
                if receipt.get(key) != expected:
                    raise ValueError(f"Capacity profile identity mismatch: {key}")
            if not str(receipt.get("status", "")).startswith("passed"):
                if receipt.get("status") in {"insufficient_resources", "waiting_for_resources"}:
                    self.release_gpu()
                    self.update("waiting_for_resources", stage=stage["name"], waiting_reason="capacity_profile",
                        profile_receipt=str(path), capacity_profile=receipt, child=None)
                    time.sleep(self.poll_seconds)
                    continue
                raise ValueError("Capacity profile did not pass")
            required = receipt.get("required_free_bytes")
            if isinstance(required, bool) or not isinstance(required, int) or required <= 0:
                raise ValueError("Capacity profile must report positive required_free_bytes")
            if self.plan.get("strict_capacity_receipt"):
                profile = receipt.get("profile", {})
                if stage.get("fixed_gaussians") is not None and (
                        receipt.get("fixed_gaussians") != stage["fixed_gaussians"] or
                        profile.get("forced_total") != stage["fixed_gaussians"]):
                    raise ValueError("Capacity receipt has the wrong fixed Gaussian total")
                steps = profile.get("steps", [])
                expected_parent = None if parent.get("kind") == "random" else parent["sha256"]
                if (receipt.get("status") != "passed" or receipt.get("execution_kind") != "worst_case_capacity_profile"
                        or receipt.get("finite_forward_backward_optimizer") is not True
                        or receipt.get("source_checkpoint_sha256") != expected_parent
                        or (expected_parent is not None and receipt.get("source_checkpoint_unchanged") is not True)
                        or profile.get("validation", {}).get("finite") is not True
                        or not isinstance(steps, list) or len(steps) < 2
                        or profile.get("optimizer_state_entries", 0) <= 0
                        or any(not step.get("gradient_norms") for step in steps)
                        or any(receipt.get(key, 0) <= 0 for key in ("peak_allocated_bytes", "peak_reserved_bytes"))):
                    raise ValueError("Capacity receipt lacks a complete finite real-model training/validation profile")
                source_hashes = receipt.get("source_sha256", {})
                # The profile process seals the model/trainer sources it
                # imports.  The controller also has a full immutable seal,
                # but controller-only files are not expected in this child
                # receipt.  Extra helper-source hashes are allowed.
                profile_sources = self.profile_source_hashes()
                if (not source_hashes or any(source_hashes.get(name) != expected
                                             for name, expected in profile_sources.items())):
                    raise ValueError("Capacity receipt source hashes disagree with sealed source")
            cached_receipt = receipt
            device, inventory = self.selected_gpu()
            if self.plan.get("require_idle_gpu") and device.get("compute_processes") != []:
                self.release_gpu()
                self.update("waiting_for_resources", stage=stage["name"], waiting_reason="gpu_became_busy_during_profile",
                    capacity_profile=receipt, gpu_inventory=inventory, admission_gpu=device, child=None)
                time.sleep(self.poll_seconds)
                continue
            if self.plan.get("strict_capacity_receipt") and required > int(device["total_bytes"] * self.memory_budget_fraction) - device["global_headroom_bytes"]:
                raise ValueError("Profile requires more memory than this GPU's full available task budget")
            if device["effective_free_bytes"] < required:
                self.release_gpu()
                self.update("waiting_for_resources", stage=stage["name"], waiting_reason="profiled_free_memory",
                    required_free_bytes=required, capacity_profile=receipt, gpu_inventory=inventory,
                    admission_gpu=device, child=None)
                time.sleep(self.poll_seconds)
                continue
            self.update("capacity_verified", stage=stage["name"], capacity_profile=receipt,
                profile_receipt=str(path), gpu_inventory=inventory, admission_gpu=device, child=None)
            self.event("capacity_verified", stage=stage["name"], profile_receipt=str(path), required_free_bytes=required)
            return

    def completed_receipt(self, stage):
        path = Path(stage["outdir"]) / ("evaluation.json" if stage["kind"] == "evaluation" else "completion.json")
        if not path.is_file():
            return None
        receipt = read_json(path)
        if receipt.get("status") != "completed":
            return None
        if stage["kind"] == "evaluation":
            if receipt.get("split") != "validation":
                raise ValueError("The staged evaluation must use the independent validation split")
            return receipt
        if receipt.get("execution_kind") != "full_selected_training":
            raise ValueError("A bounded probe cannot complete a full staged training run")
        epoch_key = "full_epochs_completed" if stage["kind"] == "dynamic" else "epoch"
        skipped = receipt.get("skipped_batches", 0) if stage["kind"] == "gain" else 0
        if isinstance(skipped, bool) or not isinstance(skipped, int) or skipped < 0:
            raise ValueError("Gain skipped-batch count is invalid")
        actual_steps = receipt.get("step")
        actual_epochs = receipt.get(epoch_key)
        if stage.get("early_stop_patience"):
            if isinstance(actual_epochs, bool) or not isinstance(actual_epochs, int):
                raise ValueError("Invalid completed epoch count")
            minimum = int(stage.get("starting_epoch", 0))
            target = stage["expected_epochs"]
            if not minimum <= actual_epochs <= target or receipt.get("requested_epochs") != target:
                raise ValueError("Training receipt epoch budget mismatch")
            steps_per_epoch, remainder = divmod(stage["expected_steps"], target)
            if remainder or isinstance(actual_steps, bool) or not isinstance(actual_steps, int) or actual_steps + skipped != actual_epochs * steps_per_epoch:
                raise ValueError("Training receipt optimizer/batch counts disagree with completed epochs")
            early = receipt.get("early_stopped") is True
            if early:
                state = receipt.get("early_stopping", {})
                patience = stage["early_stop_patience"]
                if (receipt.get("termination_reason") != "early_stopping" or state.get("patience") != patience
                        or state.get("bad_epochs", -1) < patience or state.get("last_epoch") != actual_epochs
                        or actual_epochs < minimum + patience):
                    raise ValueError("Invalid early-stopping terminal state")
            elif actual_epochs != target or receipt.get("termination_reason") != "max_epochs":
                raise ValueError("Training lacks a valid full-budget or early-stop terminal reason")
        elif (receipt.get(epoch_key) != stage["expected_epochs"] or not isinstance(actual_steps, int)
                or actual_steps + skipped != stage["expected_steps"]):
            raise ValueError("Training receipt has incomplete epoch/optimizer-step targets")
        if stage["kind"] == "gain" and receipt.get("completed") is not True:
            raise ValueError("Gain training lacks completed=true")
        if receipt.get("next_batch") != 0:
            raise ValueError("Training stopped inside an epoch")
        expected_stage = stage.get("model_stage")
        if stage.get("fixed_gaussians") is not None:
            total = stage["fixed_gaussians"]
            validation = receipt.get("last_validation", {})
            if receipt.get("fixed_gaussians") != total or any(validation.get(key) != total
                    for key in ("expected_count", "generated_count_mean", "generated_count_min", "generated_count_max")):
                raise ValueError("Completion receipt does not confirm the exact fixed Gaussian total")
        if expected_stage and receipt.get("model_stage") != expected_stage:
            raise ValueError("Training receipt model stage mismatch")
        last = Path(stage["outdir"]) / "last.pt"
        if not last.is_file() or receipt.get("checkpoint_sha256") != digest_file(last):
            raise ValueError("Terminal training checkpoint hash does not match its receipt")
        return receipt

    def freeze_best(self, stage):
        source = Path(stage["outdir"]) / "best.pt"
        target = self._session_path(stage["freeze_best_to"])
        source_hash = digest_file(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if digest_file(target) != source_hash:
                raise ValueError("A frozen stage parent already exists with different content")
        else:
            temporary = target.with_name(f"{target.name}.tmp.{os.getpid()}")
            with source.open("rb") as source_handle, temporary.open("xb") as target_handle:
                shutil.copyfileobj(source_handle, target_handle, length=4 * 1024 * 1024)
                target_handle.flush()
                os.fsync(target_handle.fileno())
            if digest_file(source) != source_hash or digest_file(temporary) != source_hash:
                temporary.unlink(missing_ok=True)
                raise ValueError("Best checkpoint changed during parent freezing")
            temporary.chmod(0o444)
            os.link(temporary, target)
            temporary.unlink()
        parent = dict(checkpoint=str(target), sha256=source_hash, source_stage=stage["name"],
            source_checkpoint=str(source), frozen_at=now())
        write_json(target.with_suffix(target.suffix + ".parent.json"), parent)
        self.event("parent_frozen", **parent)
        return parent

    def run(self):
        self.lock = (self.session / ".controller.lock").open("a+")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another controller owns this staged session")
        self.event_file = (self.session / "controller_events.jsonl").open("a", buffering=1)
        try:
            self.verify_sources()
            if self.state.get("status") == "failed" and not self.retry_failed:
                raise RuntimeError("The previous controller failed; inspect logs and use --retry-failed explicitly")
            parent = dict(self.initial_parent)
            prior_child = dict(stage=self.state.get("stage"), identity=self.state.get("child"),
                kind=self.state.get("child_kind", "training"))
            if parent.get("kind") == "random":
                self.update(self.state.get("status", "prepared"), initialization_root=dict(
                    kind="random", seed=parent["seed"], pretrained_weights=False), parent=parent)
                self.event("random_initialization_root", seed=parent["seed"], pretrained_weights=False)
            elif digest_file(parent["checkpoint"]) != parent["sha256"]:
                raise ValueError("The immutable initial parent hash changed")
            for index, stage in enumerate(self.plan["stages"]):
                self.verify_sources()
                if parent.get("kind") != "random" and digest_file(parent["checkpoint"]) != parent["sha256"]:
                    raise ValueError("Frozen parent changed before stage admission")
                completed = self.completed_receipt(stage)
                if completed is None:
                    previous_child = prior_child["identity"]
                    if prior_child["stage"] == stage["name"] and same_process(previous_child):
                        self.event("adopting_child", stage=stage["name"], child=previous_child)
                        previous_kind = prior_child["kind"]
                        self.monitor(stage, previous_child, kind=previous_kind)
                        self.update("adopted_child_finished", child=None)
                        completed = self.completed_receipt(stage)
                        if completed is None and previous_kind != "profile":
                            raise RuntimeError("An adopted child stopped without full completion; inspect logs before retry")
                        prior_child["identity"] = None
                    elif (prior_child["stage"] == stage["name"] and previous_child
                            and prior_child["kind"] != "profile" and not self.retry_failed):
                        raise RuntimeError("Previous training child disappeared without completion; inspect logs and use --retry-failed")
                    if completed is None:
                        command = self.expand_command(stage, parent)
                        if stage["kind"] != "evaluation" and (Path(stage["outdir"]) / "last.pt").exists():
                            # Initialization and resume are mutually exclusive;
                            # retain every other original CLI setting.
                            for flag in ("--init-from", "--transfer-from", "--continue-from", "--continue-best-from"):
                                if flag in command:
                                    position = command.index(flag)
                                    del command[position:position + 2]
                            if "--allow-count-cost-change" in command:
                                command.remove("--allow-count-cost-change")
                            command += ["--resume", str(Path(stage["outdir"]) / "last.pt")]
                        self.profile(stage, parent, command)
                        code = self.launch(stage, command, "evaluation" if stage["kind"] == "evaluation" else "training")
                        self.release_gpu()
                        if code != 0:
                            raise RuntimeError(f"Stage {stage['name']} exited with code {code}; no automatic retry")
                        completed = self.completed_receipt(stage)
                        if completed is None:
                            raise RuntimeError("Child exited without the required full completion receipt")
                record = dict(stage=stage["name"], index=index, completion=completed, verified_at=now())
                stages_done = dict(self.state.get("stages_done", {}))
                stages_done[stage["name"]] = record
                live_prior = same_process(prior_child["identity"])
                self.update("stage_completed", stage=prior_child["stage"] if live_prior else stage["name"],
                    child=prior_child["identity"] if live_prior else None, stages_done=stages_done)
                self.event("stage_completed", stage=stage["name"], index=index)
                if stage.get("freeze_best_to"):
                    parent = self.freeze_best(stage)
                    self.update("parent_frozen", parent=parent)
            self.verify_sources()
            self.update("completed", completed=True, child=None, completed_at=now())
            self.event("completed", stages=len(self.plan["stages"]))
            return 0
        except BaseException as error:
            self.update("failed", completed=False, error_type=type(error).__name__, error=str(error),
                failed_at=now(), child=self.state.get("child"))
            self.event("failed", error_type=type(error).__name__, error=str(error))
            raise
        finally:
            self.release_gpu()
            if self.event_file:
                self.event_file.close()
            if self.lock:
                self.lock.close()


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--run", action="store_true", help="Execute the prepared plan; default validates only")
    parser.add_argument("--retry-failed", action="store_true", help="After inspection, resume an incomplete stage once")
    parser.add_argument("--test-inventory", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--test-mode", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.test_inventory and not args.test_mode:
        parser.error("Synthetic GPU inventory is restricted to explicit --test-mode")
    return args


def main():
    args = arguments()
    controller = StageController(args.session, test_inventory=args.test_inventory, retry_failed=args.retry_failed)
    if not args.run:
        controller.verify_sources()
        print(json.dumps(dict(status="prepared_plan_valid", plan_sha256=controller.plan_sha256,
            source_seal_sha256=controller.source_seal_sha256, stages=[s["name"] for s in controller.plan["stages"]]), indent=2))
        return
    raise SystemExit(controller.run())


if __name__ == "__main__":
    main()
