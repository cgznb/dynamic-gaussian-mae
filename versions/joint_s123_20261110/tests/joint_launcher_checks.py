#!/usr/bin/env python3
"""CPU-only admission, locking, sealed preparation and terminal-state guards."""
from __future__ import annotations

from contextlib import contextmanager
import copy
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("joint_launch_checks_target", ROOT / "scripts/launch_joint.py")
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)


def expect_error(operation, contains):
    try:
        operation()
    except ValueError as error:
        assert contains.lower() in str(error).lower(), str(error)
    else:
        raise AssertionError(f"Expected {contains} failure")


class EndObservation(Exception):
    pass


def run_checks(directory):
    # Importing a waiting controller must not import torch or allocate CUDA.
    assert "torch" not in sys.modules
    idle = dict(index=0, uuid="GPU-test", name="test", total_bytes=80 * 2**30,
                used_bytes=0, utilization_percent=0, compute_processes=[])
    assert launch.idle_reason(idle) is None
    for update, reason in [({"compute_processes": None}, "unknown"),
            ({"compute_processes": [{"pid": 123, "used_memory_mib": "N/A"}]}, "active"),
            ({"used_bytes": 2 * 2**30}, "memory"), ({"utilization_percent": 50}, "utilization")]:
        item = {**idle, **update}
        assert reason in launch.idle_reason(item)
    # Live process identity includes start ticks and rejects a reused PID token.
    current = launch.process_identity(os.getpid())
    assert launch.same_process(current)
    assert not launch.same_process({**current, "start_ticks": current["start_ticks"] - 1})
    lock = directory / ".spatial_fixed_lr_GPU-test.lock"
    with lock.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert launch.lock_is_held(lock)
        assert str(lock) in launch.foreign_locks(directory, "GPU-test")
    assert not launch.lock_is_held(lock)
    # A generic old stage-controller lock is tied to its plan's GPU UUID.
    stage = directory / "spatial_scratch"
    stage.mkdir()
    generic = directory / ".gpu0_spatial_stages.lock"
    launch.write_json(stage / "plan.json", {"gpu": {"uuid": "GPU-test"}, "gpu_lock_path": str(generic)})
    with generic.open("a+") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert str(generic) in launch.foreign_locks(directory, "GPU-test")
        assert str(generic) not in launch.foreign_locks(directory, "GPU-another")
    source = directory / "source"
    source.mkdir()
    for relative in launch.REQUIRED_SOURCES:
        path = source / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# sealed test source\n")
    (source / "training/train_joint.py").write_text('''SOURCE_FILES = ("src/joint_gmae.py", "training/train_joint.py")
if __name__ == "__main__":
    import argparse,hashlib,json,time
    from pathlib import Path
    parser=argparse.ArgumentParser()
    parser.add_argument("--outdir",required=True)
    args,_=parser.parse_known_args()
    out=Path(args.outdir);out.mkdir(parents=True,exist_ok=True)
    plan=json.loads((out.parent/"plan.json").read_text())
    checkpoint=out/"last.pt";checkpoint.write_bytes(b"cpu orchestration fixture")
    receipt=dict(status="completed",training_completed=True,execution_kind="full_selected_training",
        full_epochs_completed=200,step=1017400,next_batch=0,test_used=False,
        source_sha256=plan["trainer_source_sha256"],checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    time.sleep(.05)
    (out/"completion.json").write_text(json.dumps(receipt))
    print("fixture trainer completed",flush=True)
''')
    (source / "scripts/profile_joint.py").write_text('''if __name__ == "__main__":
    import argparse,json,time
    from pathlib import Path
    parser=argparse.ArgumentParser()
    parser.add_argument("--plan",required=True);parser.add_argument("--gpu-uuid",required=True);parser.add_argument("--output",required=True)
    args=parser.parse_args();plan=json.loads(Path(args.plan).read_text())
    receipt=dict(status="passed",source_seal_sha256=plan["source_seal_sha256"],
        training_command_sha256=plan["training_command_sha256"],gpu_uuid=args.gpu_uuid,
        visible_gpu_count=1,finite_forward_backward_optimizer=True,cases=[{},{}])
    time.sleep(.05)
    Path(args.output).write_text(json.dumps(receipt))
    print("fixture profile completed",flush=True)
''')
    protected = source / "protected_training_snapshot.json"
    protected.write_text('{"active_training": "preserved"}\n')
    data = directory / "images"
    data.mkdir()
    partition = directory / "partition.txt"
    offset = 0
    with partition.open("w") as handle:
        for split, count in [("0", 162770), ("1", 19867), ("2", 19962)]:
            for index in range(count):
                handle.write(f"{offset + index:06d}.jpg {split}\n")
            offset += count
    previous_root = launch.ROOT
    launch.ROOT = source
    try:
        run = directory / "experiment"
        plan = launch.prepare(run, python=sys.executable, image_dir=data, partition=partition)
        controller = launch.Controller(run)
        controller.verify_sources()
        assert plan["expected_steps"] == 1017400 and plan["expected_epochs"] == 200
        assert plan["physical_batch"] * plan["accumulation"] == plan["effective_batch"] == 32
        assert plan["visible_gpu_count"] == 1 and not plan["test_used"]
        assert plan["training_recipe"]["warmup_epochs"] == 0 and plan["training_recipe"]["min_lr"] == 0
        assert launch.read_json(run / "status.json")["training_started"] is False
        terminal = dict(status="completed", training_completed=True, execution_kind="full_selected_training",
            full_epochs_completed=200, step=1017400, next_batch=0, test_used=False,
            source_sha256=plan["trainer_source_sha256"])
        launch.validate_terminal_receipt(terminal, plan)
        expect_error(lambda: launch.validate_terminal_receipt({**terminal, "source_sha256": {}}, plan), "source")
        expect_error(lambda: launch.validate_terminal_receipt({**terminal, "training_completed": False}, plan), "terminal")
        expect_error(lambda: launch.validate_terminal_receipt({**terminal, "step": 2}, plan), "terminal")
        assert launch.digest_file(protected) == launch.digest_file(run / "source_snapshot/protected_training_snapshot.json")
        expect_error(lambda: launch.prepare(run, python=sys.executable, image_dir=data, partition=partition), "new output")
        # Busy/unknown GPU observations persist a waiting status and launch no child.
        original_inventory, original_sleep = launch.gpu_inventory, launch.time.sleep
        try:
            launch.gpu_inventory = lambda: [{**idle, "compute_processes": [{"pid": 123}]}]
            expect_error(lambda: launch.recheck_idle_gpu("GPU-test", directory, .7), "occupied")
            launch.time.sleep = lambda _: (_ for _ in ()).throw(EndObservation())
            try:
                controller.acquire_idle_gpu()
            except EndObservation:
                pass
            state = launch.read_json(run / "status.json")
            assert state["status"] == "waiting_for_idle_gpu" and state["training_started"] is False
            assert state["inventory"][0]["wait_reason"] == "active_compute_processes"
            assert controller.child is None
            # Even an idle GPU must be observed repeatedly and rechecked under lock.
            observations = []
            launch.gpu_inventory = lambda: observations.append(1) or [copy.deepcopy(idle)]
            launch.time.sleep = lambda _: None
            selected = controller.acquire_idle_gpu()
            assert selected["uuid"] == idle["uuid"] and len(observations) == 4
            assert launch.lock_is_held(directory / ".joint_s123.GPU-test.lock")
            assert launch.recheck_idle_gpu("GPU-test", directory, .7)["uuid"] == "GPU-test"
            with generic.open("a+") as foreign:
                fcntl.flock(foreign, fcntl.LOCK_EX | fcntl.LOCK_NB)
                expect_error(lambda: launch.recheck_idle_gpu("GPU-test", directory, .7), "reserved")
            controller.gpu_lock.close()
            controller.gpu_lock = None
        finally:
            launch.gpu_inventory, launch.time.sleep = original_inventory, original_sleep
        # Exercise the real subprocess/event/heartbeat path for both phases.
        # No event or Popen method is mocked: the children merely print an
        # environment/lock observation and briefly sleep, without importing torch.
        controller.plan["poll_seconds"] = .01
        lifecycle_lock = directory / ".joint_lifecycle.lock"
        controller.gpu_lock = lifecycle_lock.open("a+")
        fcntl.flock(controller.gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        child_code = (
            "import fcntl,json,os,time; "
            "fd=int(os.environ['JOINT_TEST_LOCK_FD']); os.fstat(fd); "
            "print(json.dumps({'gpu':os.environ['CUDA_VISIBLE_DEVICES'],'lock_fd_inherited':True}),flush=True); "
            "time.sleep(.08)"
        )
        original_environment = controller.environment
        controller.environment = lambda uuid: {**original_environment(uuid), "JOINT_TEST_LOCK_FD": str(controller.gpu_lock.fileno())}
        try:
            for phase, expected_status in [("profile", "profiling"), ("training", "running")]:
                controller.child_run([sys.executable, "-u", "-c", child_code], phase, idle)
                assert controller.child.returncode == 0
                child_launch = launch.read_json(run / f"{phase}_launch.json")
                assert child_launch["child"]["start_ticks"] > 0
                assert child_launch["visible_gpu_count"] == 1
                observed_child = json.loads((run / f"{phase}.log").read_text().splitlines()[-1])
                assert observed_child == {"gpu": "GPU-test", "lock_fd_inherited": True}
                heartbeat = launch.read_json(run / "status.json")
                assert heartbeat["status"] == expected_status and heartbeat["phase"] == phase
                assert heartbeat["child"] == child_launch["child"]
                assert heartbeat["training_started"] == (phase == "training")
            events = [json.loads(line) for line in (run / "controller_events.jsonl").read_text().splitlines()]
            assert [(item["event"], item["kind"]) for item in events] == [
                ("child_launched", "profile"), ("child_exited", "profile"),
                ("child_launched", "training"), ("child_exited", "training")]
            assert all(item["returncode"] == 0 for item in events if item["event"] == "child_exited")
            assert launch.lock_is_held(lifecycle_lock)
        finally:
            controller.environment = original_environment
            controller.gpu_lock.close()
            controller.gpu_lock = None
        # Continue through the actual controller's complete launch path. These
        # harmless child programs produce tiny fixture receipts/checkpoints;
        # only GPU admission is substituted, with the event writer untouched.
        full_controller = launch.Controller(run)
        full_controller.plan["poll_seconds"] = .01
        rechecks = []

        def admit_fixture():
            full_controller.gpu_lock = lifecycle_lock.open("a+")
            fcntl.flock(full_controller.gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return copy.deepcopy(idle)

        full_controller.acquire_idle_gpu = admit_fixture
        full_controller.recheck_training_gpu = lambda gpu: rechecks.append(gpu["uuid"]) or gpu
        full_controller.run_controller()
        assert rechecks == ["GPU-test"]
        assert launch.read_json(run / "status.json")["status"] == "completed"
        assert launch.read_json(run / "completion.json")["training_completed"] is True
        assert not (run / "failure.json").exists()
        terminal_events = [json.loads(line) for line in (run / "controller_events.jsonl").read_text().splitlines()]
        assert [event["event"] for event in terminal_events[-6:]] == [
            "gpu_admitted", "child_launched", "child_exited", "child_launched", "child_exited", "completed"]
        assert launch.read_json(run / "training/completion.json")["checkpoint_sha256"] == launch.digest_file(run / "training/last.pt")
        sealed = run / "source_snapshot/src/joint_gmae.py"
        sealed.write_text("# altered\n")
        expect_error(controller.verify_sources, "sealed source")
        assert protected.read_text() == '{"active_training": "preserved"}\n'
    finally:
        launch.ROOT = previous_root
    return dict(status="passed", cuda_context_created=False, active_process_and_unknown_telemetry_rejected=True,
        uuid_specific_and_legacy_reservation_locks_checked=True, repeated_idle_observation_and_lock_recheck=True,
        source_seal_and_official_partition_checked=True, protected_files_unchanged=True,
        waiting_state_persisted_without_launch=True, budget_200ep_1017400_steps_and_one_gpu_bound=True,
        real_profile_training_subprocess_events_heartbeat_and_inherited_lock=True,
        real_controller_profile_to_terminal_subprocess_smoke=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="joint_launcher_checks_") as temporary:
        print(json.dumps(run_checks(Path(temporary)), sort_keys=True))
