#!/usr/bin/env python3
"""Explicitly authorized GPU0 joint launch beside one verified protected S2.

This policy is separate from the idle-only queue. It never changes, releases,
signals or waits upon the protected experiment's ownership lock or processes.
Only the exact recorded protected child may already occupy the admitted GPU.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import launch_joint as base

GPU_UUID = "GPU-7ae1393c-5e61-02c5-5a1f-8bc0e3762198"
DEFAULT_PROTECTED = base.STORE / "experiments/spatial_scratch_gpu0_20261109T092815"
EXPECTED_CHILD = dict(pid=3132721, start_ticks=1829905443)
EXPECTED_OWNER = dict(pid=2931232, start_ticks=1819232193)
EXPECTED_HOST_PID = 1631235


def process_record(pid):
    identity = base.process_identity(pid)
    if identity is None or identity["state"] == "Z":
        raise ValueError("Protected process is absent or not alive")
    path = Path(f"/proc/{int(pid)}")
    command_raw = (path / "cmdline").read_bytes()
    command = command_raw.decode().rstrip("\0").split("\0")
    environment = dict(item.split("=", 1) for item in (path / "environ").read_text().split("\0") if "=" in item)
    return dict(**identity, command_sha256=hashlib.sha256(command_raw).hexdigest(), command=command,
                cuda_visible_devices=environment.get("CUDA_VISIBLE_DEVICES"))


def argument_value(command, key):
    try:
        return command[command.index(key) + 1]
    except (ValueError, IndexError):
        raise ValueError(f"Protected command lacks {key}")


def capture_protected(session):
    session = Path(session).resolve()
    if session != DEFAULT_PROTECTED.resolve():
        raise ValueError("This explicit authorization protects the recorded existing scratch session only")
    plan = base.read_json(session / "plan.json")
    status = base.read_json(session / "status.json")
    if plan.get("gpu") != {"index": 0, "uuid": GPU_UUID}:
        raise ValueError("Protected plan is not bound to the authorized physical GPU0")
    if status.get("stage") != "s2" or status.get("status") != "running":
        raise ValueError("The explicitly protected S2 stage is no longer running")
    child = process_record(EXPECTED_CHILD["pid"])
    owner = process_record(EXPECTED_OWNER["pid"])
    for live, expected in [(child, EXPECTED_CHILD), (owner, EXPECTED_OWNER)]:
        if live["start_ticks"] != expected["start_ticks"]:
            raise ValueError("Protected PID was reused")
    if any(status.get("child", {}).get(key) != value for key, value in EXPECTED_CHILD.items()):
        raise ValueError("Protected session child identity differs from the authorized S2")
    if any(status.get("controller", {}).get(key) != value for key, value in EXPECTED_OWNER.items()):
        raise ValueError("Protected owner identity differs from the authorized controller")
    if child["cuda_visible_devices"] != GPU_UUID or owner["cuda_visible_devices"] != GPU_UUID:
        raise ValueError("Protected process CUDA bindings differ from GPU0")
    if str(session / "source_snapshot/training/train_dynamic.py") not in child["command"]:
        raise ValueError("Protected child is not the recorded spatial trainer")
    if Path(argument_value(child["command"], "--outdir")).resolve() != session / "s2":
        raise ValueError("Protected child output does not match S2")
    if float(argument_value(child["command"], "--memory-fraction")) != .1:
        raise ValueError("Protected child's enforced memory fraction is not 0.10")
    if Path(argument_value(owner["command"], "--session")).resolve() != session:
        raise ValueError("Protected owner controls another session")
    config_path = session / "s2/config.json"
    config = base.read_json(config_path)
    if config.get("memory_fraction") != .1 or config.get("model_stage") != "dual_ca":
        raise ValueError("Protected runtime configuration differs from the reserved S2")
    lock_path = Path(plan["gpu_lock_path"])
    if lock_path != session.parent / ".gpu0_spatial_stages.lock" or not base.lock_is_held(lock_path):
        raise ValueError("Protected owner no longer holds the expected reservation lock")
    return dict(session=str(session), session_plan_sha256=base.digest_file(session / "plan.json"),
        stage="s2", child={key: child[key] for key in ("pid", "start_ticks", "command_sha256", "cuda_visible_devices")},
        owner={key: owner[key] for key in ("pid", "start_ticks", "command_sha256", "cuda_visible_devices")},
        host_pid=EXPECTED_HOST_PID, gpu_uuid=GPU_UUID, memory_fraction=.1,
        runtime_config_sha256=base.digest_file(config_path), allowed_foreign_lock=str(lock_path),
        host_pid_mapping_basis="unique_GPU0_NVML_process_correlated_with_exact_live_S2_CUDA_binding",
        observed_at=base.now())


def verify_protected(record):
    current = capture_protected(record["session"])
    # Observation time and normal R/S process transitions are not identity.
    for key, expected in record.items():
        if key == "observed_at":
            continue
        if current.get(key) != expected:
            raise ValueError(f"Protected experiment changed before launch: {key}")


def sharing_reason(device, protected, joint_fraction=.7, margin_bytes=2 * 2**30):
    if device.get("index") != 0 or device.get("uuid") != protected["gpu_uuid"]:
        return "wrong_physical_gpu"
    processes = device.get("compute_processes")
    if processes is None:
        return "unknown_process_telemetry"
    if len(processes) != 1 or processes[0].get("pid") != protected["host_pid"]:
        return "unrecognized_compute_process"
    used = str(processes[0].get("used_memory_mib", ""))
    if not used.isdigit() or device.get("free_bytes") is None:
        return "unknown_memory_telemetry"
    protected_actual = int(used) * 2**20
    protected_reserve = math.ceil(protected["memory_fraction"] * device["total_bytes"])
    joint_reserve = math.ceil(joint_fraction * device["total_bytes"])
    if protected_reserve + joint_reserve + margin_bytes > device["total_bytes"]:
        return "reservation_budget_exceeds_total"
    # Actual free includes driver/context allocations. Reserve the protected
    # process's remaining allocator headroom before admitting the joint cap.
    future_protected = max(protected_reserve - protected_actual, 0)
    if device["free_bytes"] - future_protected < joint_reserve + margin_bytes:
        return "insufficient_protected_headroom"
    return None


def admitted_gpu(plan):
    admission = plan.get("admission", {})
    if admission.get("policy") != "explicit_gpu0_protected_s2_colocation" or admission.get("user_authorized_sharing") is not True:
        raise ValueError("GPU0 sharing requires the explicit recorded user authorization")
    protected = admission["protected"]
    verify_protected(protected)
    inventory = base.gpu_inventory()
    gpu = next((item for item in inventory if item["uuid"] == protected["gpu_uuid"]), None)
    if gpu is None:
        raise ValueError("Authorized GPU0 is absent")
    reason = sharing_reason(gpu, protected, plan["memory_fraction"], admission["margin_bytes"])
    if reason:
        raise ValueError(f"GPU0 colocation guard rejected admission: {reason}")
    foreign = base.foreign_locks(plan["experiments_root"], gpu["uuid"])
    if set(foreign) != {protected["allowed_foreign_lock"]}:
        raise ValueError(f"GPU0 has an unrecognized or missing reservation lock: {foreign}")
    return gpu


def prepare_shared(run, *, python=base.DEFAULT_PYTHON, image_dir=None, partition=None, protected_session=DEFAULT_PROTECTED):
    protected = capture_protected(protected_session)
    # Read-only live validation precedes source copying or a GPU context.
    base_plan = dict(memory_fraction=.7, experiments_root=str(Path(run).resolve().parent),
        admission=dict(policy="explicit_gpu0_protected_s2_colocation", user_authorized_sharing=True,
                       protected=protected, margin_bytes=2 * 2**30))
    admitted_gpu(base_plan)
    plan = base.prepare(run, python=python, image_dir=image_dir, partition=partition)
    plan.update(gpu_selection="explicit_physical_gpu0_with_protected_s2", admission=base_plan["admission"],
        admission_policy="exact protected S2 PID/startticks/cmd/UUID; no other compute process; reserve S2 10% + joint 70% + 2GiB; own lock; recheck after profile",
        user_authorization="GPU0，直接启动联合版", replaces_waiting_idle_run=str(base.STORE / "experiments/joint_s123_200ep_seed44_20261110"))
    base.write_json(Path(run) / "plan.json", plan)
    base.write_json(Path(run) / "status.json", dict(status="prepared_gpu0_colocation", updated_at=base.now(),
        training_started=False, training_completed=False, admission=plan["admission"], source_seal_sha256=plan["source_seal_sha256"]))
    return plan


class GPU0Controller(base.Controller):
    def verify_sources(self):
        super().verify_sources()
        admission = self.plan.get("admission", {})
        if admission.get("policy") != "explicit_gpu0_protected_s2_colocation" or admission.get("user_authorized_sharing") is not True:
            raise ValueError("This controller requires an explicitly authorized GPU0 sharing plan")
        if self.plan.get("memory_fraction") != .7 or admission["protected"].get("memory_fraction") != .1:
            raise ValueError("Protected/joint allocator fractions differ from authorized capacity reservations")

    def acquire_idle_gpu(self):
        # Method name preserves the base controller contract; this distinct
        # authorized policy admits the one identified protected S2 process.
        gpu = admitted_gpu(self.plan)
        path = Path(self.plan["experiments_root"]) / f".joint_s123.{gpu['uuid']}.lock"
        handle = path.open("a+")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            raise ValueError("Another joint controller owns the GPU0 reservation")
        try:
            gpu = admitted_gpu(self.plan)
        except BaseException:
            handle.close()
            raise
        self.gpu_lock = handle
        handle.seek(0)
        handle.truncate()
        handle.write(json.dumps(dict(controller=base.process_identity(os.getpid()), run=str(self.run),
            uuid=gpu["uuid"], policy="explicit_gpu0_protected_s2_colocation")) + "\n")
        handle.flush()
        return gpu

    def recheck_training_gpu(self, gpu):
        # The capacity child has exited. Only the original protected S2 may
        # remain; an unrelated arrival prevents the training child from launch.
        return admitted_gpu(self.plan)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", "--outdir", dest="session", type=Path, required=True)
    parser.add_argument("--python", default=base.DEFAULT_PYTHON)
    parser.add_argument("--image-dir", type=Path, default=base.STORE / "celeba/img_align_celeba")
    parser.add_argument("--partition-file", type=Path, default=base.STORE / "celeba/list_eval_partition.txt")
    parser.add_argument("--protected-session", type=Path, default=DEFAULT_PROTECTED)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--run", action="store_true")
    return parser.parse_args(argv)


def main():
    args = arguments()
    run = args.session.resolve()
    if not (run / "plan.json").exists():
        prepare_shared(run, python=args.python, image_dir=args.image_dir, partition=args.partition_file,
                       protected_session=args.protected_session)
    if args.prepare:
        GPU0Controller(run).verify_sources()
        print(json.dumps(dict(status="prepared_gpu0_colocation", plan=str(run / "plan.json"), training_started=False)))
        return
    GPU0Controller(run).run_controller()


if __name__ == "__main__":
    main()
