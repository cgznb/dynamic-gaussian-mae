#!/usr/bin/env python3
"""CPU-only checks for explicitly allowlisted GPU0/S2 colocation admission."""
from __future__ import annotations

import copy
import fcntl
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import launch_joint as base
import launch_joint_gpu0 as shared


def expect_error(operation, text):
    try:
        operation()
    except ValueError as error:
        assert text.lower() in str(error).lower(), str(error)
    else:
        raise AssertionError(f"Expected explicit rejection containing {text}")


def checks(directory):
    assert "torch" not in sys.modules
    protected_lock = directory / ".gpu0_spatial_stages.lock"
    protected = dict(gpu_uuid=shared.GPU_UUID, host_pid=shared.EXPECTED_HOST_PID,
                     memory_fraction=.1, allowed_foreign_lock=str(protected_lock))
    device = dict(index=0, uuid=shared.GPU_UUID, total_bytes=80 * 2**30, free_bytes=75 * 2**30,
                  used_bytes=4 * 2**30, utilization_percent=70,
                  compute_processes=[dict(pid=shared.EXPECTED_HOST_PID, uuid=shared.GPU_UUID, used_memory_mib="4096")])
    assert shared.sharing_reason(device, protected) is None
    # GPU utilization is allowed only by this explicit sharing policy; unknown
    # or any additional process remains inadmissible even if memory is ample.
    for change, reason in [({"uuid": "GPU-other"}, "wrong"),
            ({"compute_processes": None}, "unknown"),
            ({"compute_processes": []}, "unrecognized"),
            ({"compute_processes": device["compute_processes"] + [dict(pid=9, used_memory_mib="1")]}, "unrecognized"),
            ({"compute_processes": [dict(pid=shared.EXPECTED_HOST_PID, used_memory_mib="N/A")]}, "unknown"),
            ({"free_bytes": 58 * 2**30}, "headroom")]:
        assert reason in shared.sharing_reason({**device, **change}, protected)
    # Reserve the full protected allocator cap, not only its current 4GiB use.
    assert shared.sharing_reason({**device, "free_bytes": 61 * 2**30}, protected) == "insufficient_protected_headroom"
    assert shared.sharing_reason(device, protected, joint_fraction=.9) == "reservation_budget_exceeds_total"
    plan = dict(memory_fraction=.7, experiments_root=str(directory),
        admission=dict(policy="explicit_gpu0_protected_s2_colocation", user_authorized_sharing=True,
                       protected=protected, margin_bytes=2 * 2**30))
    original_verify, original_inventory, original_foreign = shared.verify_protected, base.gpu_inventory, base.foreign_locks
    observed = []
    try:
        shared.verify_protected = lambda item: observed.append(copy.deepcopy(item))
        base.gpu_inventory = lambda: [copy.deepcopy(device)]
        base.foreign_locks = lambda experiments, uuid: [str(protected_lock)]
        assert shared.admitted_gpu(plan)["uuid"] == shared.GPU_UUID
        assert observed[-1] == protected
        expect_error(lambda: shared.admitted_gpu({**plan, "admission": {**plan["admission"], "user_authorized_sharing": False}}), "authorization")
        base.foreign_locks = lambda experiments, uuid: [str(protected_lock), str(directory / ".unrecognized.lock")]
        expect_error(lambda: shared.admitted_gpu(plan), "reservation")
        base.foreign_locks = lambda experiments, uuid: [str(protected_lock)]
        shared.verify_protected = lambda item: (_ for _ in ()).throw(ValueError("Protected PID was reused"))
        expect_error(lambda: shared.admitted_gpu(plan), "reused")
        shared.verify_protected = lambda item: observed.append(copy.deepcopy(item))
        controller = object.__new__(shared.GPU0Controller)
        controller.plan = plan
        controller.run = directory / "new_joint"
        controller.gpu_lock = None
        # The protected reservation is held throughout both admission checks.
        with protected_lock.open("a+") as original_owner:
            fcntl.flock(original_owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            gpu = controller.acquire_idle_gpu()
            assert base.lock_is_held(protected_lock)
            joint_lock = directory / f".joint_s123.{shared.GPU_UUID}.lock"
            assert base.lock_is_held(joint_lock)
            assert controller.recheck_training_gpu(gpu)["uuid"] == shared.GPU_UUID
            base.gpu_inventory = lambda: [{**device, "compute_processes": device["compute_processes"] + [dict(pid=99, used_memory_mib="1")]}]
            expect_error(lambda: controller.recheck_training_gpu(gpu), "unrecognized")
            assert base.lock_is_held(protected_lock)
            controller.gpu_lock.close()
            controller.gpu_lock = None
            assert not base.lock_is_held(joint_lock)
            # Releasing our own descriptor does not release the old S2 lock.
            assert base.lock_is_held(protected_lock)
        # Another joint owner cannot be bypassed by the sharing policy.
        base.gpu_inventory = lambda: [copy.deepcopy(device)]
        with joint_lock.open("a+") as competing_joint:
            fcntl.flock(competing_joint, fcntl.LOCK_EX | fcntl.LOCK_NB)
            expect_error(controller.acquire_idle_gpu, "joint controller")
    finally:
        shared.verify_protected, base.gpu_inventory, base.foreign_locks = original_verify, original_inventory, original_foreign
    return dict(status="passed", cuda_context_created=False, explicit_authorization_required=True,
        exact_protected_identity_checked_before_profile_and_training=True, unknown_or_extra_gpu_process_rejected=True,
        full_s2_allocator_headroom_reserved=True, original_s2_lock_preserved=True,
        competing_joint_lock_rejected=True, postprofile_foreign_arrival_rejected=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="joint_gpu0_launcher_checks_") as temporary:
        print(json.dumps(checks(Path(temporary)), sort_keys=True))
