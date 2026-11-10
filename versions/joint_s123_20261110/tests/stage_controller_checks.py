#!/usr/bin/env python3
"""CPU process tests for staged receipt gates, capacity waits and parent seals."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("spatial_controller_checks", ROOT / "scripts/run_spatial_stages.py")
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)

FAKE_RUNNER = r'''
import argparse, hashlib, json, os, time
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--mode',required=True)
p.add_argument('--stage',required=True)
p.add_argument('--outdir',required=True)
p.add_argument('--parent')
p.add_argument('--resume')
p.add_argument('--transfer-from')
p.add_argument('--teacher-checkpoint')
p.add_argument('--profile-receipt')
p.add_argument('--gpu-uuid')
p.add_argument('--source-seal-sha256')
p.add_argument('--command-sha256')
p.add_argument('--incomplete',action='store_true')
p.add_argument('--pause',type=float,default=0)
a=p.parse_args()
d=Path(a.outdir)
d.mkdir(parents=True,exist_ok=True)
if a.mode=='profile':
    Path(a.profile_receipt).parent.mkdir(parents=True,exist_ok=True)
    Path(a.profile_receipt).write_text(json.dumps(dict(status='passed_real_capacity_profile',stage=a.stage,
        gpu_uuid=a.gpu_uuid,source_seal_sha256=a.source_seal_sha256,command_sha256=a.command_sha256,
        required_free_bytes=10,peak_torch_allocated_bytes=5,peak_torch_reserved_bytes=6)))
elif a.mode=='evaluation':
    (d/'evaluation.json').write_text(json.dumps(dict(status='completed',split='validation')))
else:
    time.sleep(a.pause)
    last=d/'last.pt'
    last.write_bytes(('terminal_'+a.stage).encode())
    (d/'best.pt').write_bytes(('selected_best_'+a.stage).encode())
    parent=a.transfer_from or a.teacher_checkpoint or a.parent
    (d/'observed.json').write_text(json.dumps(dict(resume=a.resume,parent=parent,
        parent_content=Path(parent).read_text() if parent else None,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))))
    r=dict(status='completed',execution_kind='full_selected_training',next_batch=0,step=1 if a.incomplete else 2,
        checkpoint_sha256=hashlib.sha256(last.read_bytes()).hexdigest())
    if a.stage=='s3':
        r.update(epoch=1,completed=True,model_stage='gain')
    else:
        r.update(full_epochs_completed=1,model_stage='intensity_ca' if a.stage=='s1' else 'dual_ca')
    (d/'completion.json').write_text(json.dumps(r))
'''


def prepare(directory, *, incomplete=False, low_capacity=False):
    session = directory / "session"
    session.mkdir(parents=True)
    source = session / "source_snapshot"
    source.mkdir()
    script = source / "fake_runner.py"
    script.write_text(FAKE_RUNNER)
    initial = session / "parent_initial.pt"
    initial.write_text("frozen_initial_parent")
    inventory = directory / "inventory.json"
    controller.write_json(inventory, [dict(index=0, uuid="GPU-CPU-TEST", name="synthetic", total_bytes=1000,
        free_bytes=1 if low_capacity else 950, compute_processes=[])])
    stages = []
    for name, kind, stage_name in (("s1", "dynamic", "intensity_ca"), ("s2", "dynamic", "dual_ca"),
            ("s3", "gain", "gain"), ("evaluation", "evaluation", "gain")):
        outdir = session / name
        command = [sys.executable, str(script), "--mode", "evaluation" if kind == "evaluation" else "train",
            "--stage", name, "--outdir", str(outdir)]
        if kind == "dynamic":
            command += ["--transfer-from", "{parent_checkpoint}"]
        elif kind == "gain":
            command += ["--teacher-checkpoint", "{parent_checkpoint}"]
        if incomplete and name == "s1":
            command += ["--incomplete"]
        stages.append(dict(name=name, kind=kind, model_stage=stage_name, outdir=str(outdir),
            expected_epochs=1, expected_steps=2, minimum_free_bytes=10,
            command=command, freeze_best_to=str(session / "parents" / f"{name}_best.pt") if kind != "evaluation" else None,
            profile_receipt=str(session / "profiles" / f"{name}.json"),
            profile_command=[sys.executable, str(script), "--mode", "profile", "--stage", name,
                "--outdir", str(session / "profiles"), "--profile-receipt", "{profile_receipt}",
                "--gpu-uuid", "{gpu_uuid}", "--source-seal-sha256", "{source_seal_sha256}",
                "--command-sha256", "{command_sha256}"]))
    for stage in stages:
        if stage["freeze_best_to"] is None:
            del stage["freeze_best_to"]
    plan = dict(schema_version=1, snapshot_root=str(source), python=sys.executable,
        gpu=dict(index=0, uuid="GPU-CPU-TEST"), gpu_lock_path=str(directory / "gpu.lock"), poll_seconds=.03,
        source_sha256={"fake_runner.py": controller.digest_file(script)},
        parent=dict(checkpoint=str(initial), sha256=controller.digest_file(initial)), stages=stages)
    controller.write_json(session / "plan.json", plan)
    return session, inventory, plan


def launch(session, inventory, *, extra=None):
    return subprocess.Popen([sys.executable, str(ROOT / "scripts/run_spatial_stages.py"), "--session", str(session),
        "--run", "--test-mode", "--test-inventory", str(inventory), *(extra or [])],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def wait_state(session, status, deadline=5):
    end = time.monotonic() + deadline
    while time.monotonic() < end:
        path = session / "status.json"
        if path.exists():
            state = controller.read_json(path)
            if state["status"] == status:
                return state
        time.sleep(.02)
    raise AssertionError(f"Controller did not reach {status}")


def wait_stage(session, stage, deadline=5):
    end = time.monotonic() + deadline
    while time.monotonic() < end:
        path = session / "status.json"
        if path.exists():
            state = controller.read_json(path)
            if state["status"] == "running" and state.get("stage") == stage:
                return state
        time.sleep(.01)
    raise AssertionError(f"Controller did not start {stage}")


def main():
    with tempfile.TemporaryDirectory(prefix="spatial_stage_controller_") as temporary:
        base = Path(temporary)
        session, inventory, plan = prepare(base / "success", low_capacity=True)
        child = launch(session, inventory)
        waiting = wait_state(session, "waiting_for_resources")
        assert waiting["child"] is None
        assert not (session / "s1").exists(), "Resource waiting must not launch model work"
        updated = controller.read_json(inventory)
        updated[0]["free_bytes"] = 950
        controller.write_json(inventory, updated)
        stdout, stderr = child.communicate(timeout=15)
        assert child.returncode == 0, (stdout, stderr)
        final = controller.read_json(session / "status.json")
        assert final["completed"] and final["status"] == "completed"
        assert list(final["stages_done"]) == ["evaluation", "s1", "s2", "s3"]  # sorted JSON object
        assert controller.read_json(session / "s2/observed.json")["parent_content"] == "selected_best_s1"
        assert controller.read_json(session / "s3/observed.json")["parent_content"] == "selected_best_s2"
        assert (session / "parents/s1_best.pt").stat().st_mode & 0o222 == 0
        # Completed restart verifies receipts and immutable parents, without
        # launching a second optimizer process.
        count_before = (session / "controller_events.jsonl").read_text().count('"event": "child_started"')
        again = launch(session, inventory)
        output, error = again.communicate(timeout=5)
        assert again.returncode == 0, (output, error)
        count_after = (session / "controller_events.jsonl").read_text().count('"event": "child_started"')
        assert count_before == count_after

        # Random initialization creates the full first model with no pretrained
        # checkpoint. Only subsequent stages consume immutable selected bests.
        random_session, random_inventory, random_plan = prepare(base / "random_root")
        Path(random_plan["parent"]["checkpoint"]).unlink()
        random_plan["parent"] = dict(kind="random", seed=44)
        first_command = random_plan["stages"][0]["command"]
        start = first_command.index("--transfer-from")
        del first_command[start:start + 2]
        controller.write_json(random_session / "plan.json", random_plan)
        random_run = launch(random_session, random_inventory)
        output, error = random_run.communicate(timeout=10)
        assert random_run.returncode == 0, (output, error)
        observed = controller.read_json(random_session / "s1/observed.json")
        assert observed["parent"] is None and observed["resume"] is None
        assert controller.read_json(random_session / "s2/observed.json")["parent_content"] == "selected_best_s1"
        assert controller.read_json(random_session / "s3/observed.json")["parent_content"] == "selected_best_s2"
        state = controller.read_json(random_session / "status.json")
        assert state["initialization_root"] == dict(kind="random", seed=44, pretrained_weights=False)
        assert state["completed"]

        # A fresh controller can resume existing same-stage optimizer state;
        # initialization is removed, while the profile binds the original argv.
        resumed_session, resumed_inventory, resumed_plan = prepare(base / "resume")
        (resumed_session / "s1").mkdir()
        (resumed_session / "s1/last.pt").write_text("interrupted_state")
        resumed_plan["environment"] = {"CUDA_VISIBLE_DEVICES": "{gpu_uuid}"}
        controller.write_json(resumed_session / "plan.json", resumed_plan)
        resumed = launch(resumed_session, resumed_inventory)
        output, error = resumed.communicate(timeout=10)
        assert resumed.returncode == 0, (output, error)
        observed = controller.read_json(resumed_session / "s1/observed.json")
        assert observed["resume"] == str(resumed_session / "s1/last.pt") and observed["parent"] is None
        assert observed["cuda_visible_devices"] == "GPU-CPU-TEST"

        # Kill only the synthetic controller. Its child continues under the
        # inherited cooperative lock and is adopted without a duplicate launch.
        adopted_session, adopted_inventory, adopted_plan = prepare(base / "adopt")
        adopted_plan["stages"][1]["command"] += ["--pause", ".8"]
        controller.write_json(adopted_session / "plan.json", adopted_plan)
        first_controller = launch(adopted_session, adopted_inventory)
        active = wait_stage(adopted_session, "s2")
        first_controller.terminate()
        first_controller.communicate(timeout=5)
        assert controller.same_process(active["child"])
        lock = Path(adopted_plan["gpu_lock_path"]).open("a+")
        try:
            controller.fcntl.flock(lock, controller.fcntl.LOCK_EX | controller.fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise AssertionError("A live orphan child lost its GPU reservation lock")
        finally:
            lock.close()
        second_controller = launch(adopted_session, adopted_inventory)
        output, error = second_controller.communicate(timeout=10)
        assert second_controller.returncode == 0, (output, error)
        events = [json.loads(line) for line in (adopted_session / "controller_events.jsonl").read_text().splitlines()]
        assert sum(e["event"] == "child_started" and e.get("stage") == "s2" and e.get("kind") == "training" for e in events) == 1
        assert any(e["event"] == "adopting_child" and e["stage"] == "s2" for e in events)

        bad_session, bad_inventory, _ = prepare(base / "incomplete", incomplete=True)
        failed = launch(bad_session, bad_inventory)
        output, error = failed.communicate(timeout=10)
        assert failed.returncode != 0
        assert controller.read_json(bad_session / "status.json")["status"] == "failed"
        assert not (bad_session / "s2").exists()

        # Reservation protects an allocator cap's currently unused portion.
        reserved_session, reserved_inventory, reserved_plan = prepare(base / "reservation")
        reserved_plan["gpu_reservations"] = [dict(host_pid=123, uuid="GPU-CPU-TEST", reservation_bytes=800)]
        controller.write_json(reserved_session / "plan.json", reserved_plan)
        controller.write_json(reserved_inventory, [dict(index=0, uuid="GPU-CPU-TEST", total_bytes=1000,
            free_bytes=800, compute_processes=[dict(pid=123, uuid="GPU-CPU-TEST", used_memory_bytes=100)])])
        object_ = controller.StageController(reserved_session, test_inventory=reserved_inventory)
        device, _ = object_.selected_gpu()
        assert device["additional_reserved_bytes"] == 700 and device["effective_free_bytes"] == 0

        # A sealed source mutation is detected before executing any child.
        sealed_session, sealed_inventory, sealed_plan = prepare(base / "source_mutation")
        Path(sealed_plan["snapshot_root"], "fake_runner.py").write_text("changed")
        sealed = launch(sealed_session, sealed_inventory)
        output, error = sealed.communicate(timeout=5)
        assert sealed.returncode != 0 and not (sealed_session / "s1").exists()
        report = dict(status="passed", cpu_only=True, synthetic_gpu_inventory=True,
            wait_without_child=True, strict_full_receipts_gate_next_stage=True,
            immutable_selected_best_parent_handoff=True, completed_restart_no_duplicate_child=True,
            unused_other_job_allocator_reservation_protected=True, source_seal_mutation_rejected=True,
            same_stage_resume_removes_initialization=True, child_environment_bound=True,
            live_child_lock_and_orphan_adoption_after_controller_death=True,
            random_full_model_root_and_later_checkpoint_handoffs=True,
            test_boundary="Fake stage processes and checkpoint bytes; no CUDA or reconstruction claim")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
