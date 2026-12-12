#!/usr/bin/env python3
"""Offline unit tests covering all 6 safety guardrails of zenith_lp_watchdog.py."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from zenith_lp_watchdog import WatchdogEngine


class FakeZenithClient:
    def __init__(self):
        self.jobs = []
        self.replicas = {}
        self.logs = {}
        self.log_requests = []
        self.ops = {}
        self.posted = []
        self._op_seq = 0

    def list_jobs(self, page_size=50, max_pages=2):
        return list(self.jobs)

    def get_operation(self, op_id):
        return 200, dict(self.ops[op_id])

    def get_job(self, job_id):
        for j in self.jobs:
            if j["job_id"] == job_id:
                return 200, dict(j)
        return 404, {}

    def get_replicas(self, job_id):
        return 200, list(self.replicas.get(job_id, []))

    def get_job_logs(self, job_id, worker_id=None):
        key = (job_id, worker_id)
        self.log_requests.append(key)
        return self.logs.get(key, (200, ""))

    def create_job(self, offering_id, payload, idempotency_key):
        self._op_seq += 1
        op_id = f"op-test-{self._op_seq}"
        self.posted.append((offering_id, payload, idempotency_key, op_id))
        self.ops[op_id] = {"operation_id": op_id, "state": "RUNNING", "stage": "MAIN_INTENT", "job_id": None}
        return 202, {"accepted": True, "operation_id": op_id, "state": "CLAIMED"}


def _make_manifest(tmp: Path):
    def t(tid, prefix):
        d = tmp / tid
        d.mkdir(parents=True, exist_ok=True)
        return {
            "id": tid,
            "enabled": True,
            "name_prefix": prefix,
            "entrypoint": f"bash run.sh {tid}",
            "completion_files": [str(d / "completion.json")],
            "failure_files": [str(d / "failure.json")],
            "progress_files": [str(d / "progress.json")],
        }

    return {
        "zenith": {
            "base_url": "https://fake",
            "token_path": "/dev/null",
            "vendor": "volcengine",
            "offering_id": "off-1x8",
            "project_id": "proj-1",
            "image_id": "img-1",
            "execution_class": "low_priority",
            "replicas": 1,
            "resource_zone": "5",
        },
        "defaults": {
            "min_restart_interval_sec": 0,
            "max_restarts_without_progress": 2,
            "max_total_restarts": 10,
        },
        "tasks": [
            t("completed_task", "P-COMP"),
            t("active_task", "P-ACT"),
            t("preempted_task", "P-PRE"),
            t("crashed_file_task", "P-CRASHF"),
            t("crashed_exit_task", "P-CRASHE"),
        ],
    }


def test_all_6_guardrails():
    with tempfile.TemporaryDirectory(prefix="wd_test_") as td:
        tmp = Path(td)
        manifest = _make_manifest(tmp)
        state_dir = tmp / "state"
        client = FakeZenithClient()

        now_ms = int(time.time() * 1000)
        # 1. Completed task has completion.json even though job is STOPPED -> MUST NOT restart
        (tmp / "completed_task" / "completion.json").write_text("{}")
        client.jobs.append({"job_id": "j-comp", "name": "P-COMP-1", "status": "STOPPED", "execution_class": "low_priority", "created_at": now_ms})

        # 2. Active task is RUNNING -> MUST NOT restart
        client.jobs.append({"job_id": "j-act", "name": "P-ACT-1", "status": "RUNNING", "execution_class": "low_priority", "created_at": now_ms})

        # 3. Preempted task: STOPPED with exit_code=143 & preemption msg, no failure.json -> MUST restart
        (tmp / "preempted_task" / "progress.json").write_text(json.dumps({"step": 500, "epoch": 2}))
        client.jobs.append({"job_id": "j-pre", "name": "P-PRE-1", "status": "STOPPED", "execution_class": "low_priority", "created_at": now_ms})
        client.replicas["j-pre"] = [{"status": "Stopped", "exit_code": 143, "failure_message": "实例被删除于 2026-12-03"}]

        # 4. Code failure with failure.json -> MUST BLOCK
        (tmp / "crashed_file_task" / "failure.json").write_text(json.dumps({"error": "CUDA OOM"}))
        client.jobs.append({"job_id": "j-cf", "name": "P-CRASHF-1", "status": "STOPPED", "execution_class": "low_priority", "created_at": now_ms - 60000})
        client.replicas["j-cf"] = [{"status": "Stopped", "exit_code": 143, "failure_message": ""}]

        # 5. Code failure with exit_code=1 -> MUST BLOCK
        client.jobs.append({"job_id": "j-ce", "name": "P-CRASHE-1", "status": "STOPPED", "execution_class": "low_priority", "created_at": now_ms})
        client.replicas["j-ce"] = [{"status": "Stopped", "exit_code": 1, "failure_message": "Traceback RuntimeError"}]

        # Pass 1: dry-run posts NOTHING
        eng_dry = WatchdogEngine(manifest, client, state_dir=state_dir, dry_run=True)
        r_dry = eng_dry.reconcile_once()
        act_dry = {r["id"]: r["action"] for r in r_dry["tasks"]}
        assert act_dry == {
            "completed_task": "COMPLETED",
            "active_task": "ACTIVE",
            "preempted_task": "DRY_RUN_WOULD_RESTART",
            "crashed_file_task": "BLOCKED",
            "crashed_exit_task": "BLOCKED",
        }, f"Unexpected dry-run actions: {act_dry}"
        assert len(client.posted) == 0

        # Pass 2: live reconcile posts ONLY preempted_task once
        eng = WatchdogEngine(manifest, client, state_dir=state_dir, dry_run=False)
        r1 = eng.reconcile_once()
        act1 = {r["id"]: r["action"] for r in r1["tasks"]}
        assert act1["preempted_task"] == "RESTART_SUBMITTED"
        assert len(client.posted) == 1
        op_id = client.posted[0][3]

        # Pass 3: while op is RUNNING, MUST NOT double-POST!
        r2 = eng.reconcile_once()
        act2 = {r["id"]: r["action"] for r in r2["tasks"]}
        assert act2["preempted_task"] == "WAIT_INFLIGHT_OP"
        assert len(client.posted) == 1

        # Pass 4: op resolves to new job j-pre-2 which gets preempted AGAIN with ZERO step progress -> 2nd restart
        client.ops[op_id] = {"operation_id": op_id, "state": "SUCCEEDED", "stage": "MAIN_INTENT", "job_id": "j-pre-2"}
        client.jobs.append({"job_id": "j-pre-2", "name": "P-PRE-AR1", "status": "STOPPED", "execution_class": "low_priority", "created_at": now_ms + 1000})
        client.replicas["j-pre-2"] = [{"status": "Stopped", "exit_code": 143, "failure_message": "实例被删除"}]
        r3 = eng.reconcile_once()
        assert {r["id"]: r["action"] for r in r3["tasks"]}["preempted_task"] == "RESTART_SUBMITTED"
        assert len(client.posted) == 2

        # Pass 5: 2nd restart ALSO dies without step progress -> hits max_restarts_without_progress=2 circuit breaker!
        op2 = client.posted[1][3]
        client.ops[op2] = {"operation_id": op2, "state": "SUCCEEDED", "stage": "MAIN_INTENT", "job_id": "j-pre-3"}
        client.jobs.append({"job_id": "j-pre-3", "name": "P-PRE-AR2", "status": "STOPPED", "execution_class": "low_priority", "created_at": now_ms + 2000})
        client.replicas["j-pre-3"] = [{"status": "Stopped", "exit_code": 143, "failure_message": "实例被删除"}]
        r4 = eng.reconcile_once()
        assert {r["id"]: r["action"] for r in r4["tasks"]}["preempted_task"] == "PAUSED_NO_PROGRESS"
        assert len(client.posted) == 2

        # Pass 6: once step advances (500 -> 600), circuit breaker resets cleanly and allows restart!
        (tmp / "preempted_task" / "progress.json").write_text(json.dumps({"step": 600, "epoch": 3}))
        r5 = eng.reconcile_once()
        assert {r["id"]: r["action"] for r in r5["tasks"]}["preempted_task"] == "RESTART_SUBMITTED"
        assert len(client.posted) == 3

        print("ALL 6 WATCHDOG GUARDRAIL TESTS PASSED!")


def _hardware_case(tmp, *, status="FAILED", state_message="", failure_message="", error=None,
                   stale=False, log_reply=None, exit_code=1):
    manifest = _make_manifest(tmp)
    task = manifest["tasks"][2]
    manifest["tasks"] = [task]
    start = time.time() - 60
    client = FakeZenithClient()
    client.jobs.append({"job_id": "j-ecc", "name": "P-PRE-1", "status": status,
                        "state_message": state_message, "created_at": int(start * 1000),
                        "execution_class": "low_priority"})
    client.replicas["j-ecc"] = [{"worker_id": "w-ecc", "status": "Stopped", "exit_code": exit_code,
                                 "started_at": int(start * 1000), "failure_message": failure_message}]
    if error is not None:
        path = Path(task["failure_files"][0])
        path.write_text(json.dumps({"error": error}))
        if stale:
            os.utime(path, (start - 300, start - 300))
    if log_reply is not None:
        client.logs["j-ecc", None] = log_reply
        client.logs["j-ecc", "w-ecc"] = log_reply
    return manifest, client


def test_fatal_ecc_evidence_restarts_exit_one():
    for case in [
        {"state_message": "GPU不可纠正ECC错误"},
        {"failure_message": "torch.AcceleratorError: CUDA error: uncorrectable ECC error encountered"},
        {"error": "RuntimeError: CUDA_ERROR_ECC_UNCORRECTABLE"},
        {"log_reply": (200, "[rank3] RuntimeError: CUDA error: uncorrectable ECC error encountered")},
        *({"failure_message": f"NVRM: Xid (PCI:0000:3b:00): {xid}, pid=930, name=python"}
          for xid in (48, 94, 95)),
    ]:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            manifest, client = _hardware_case(tmp, **case)
            eng = WatchdogEngine(manifest, client, state_dir=tmp/"state", dry_run=False)
            row = eng.reconcile_once()["tasks"][0]
            assert row["action"] == "RESTART_SUBMITTED", (case, row)
            assert len(client.posted) == 1
            if "log_reply" in case:
                assert any(job == "j-ecc" for job, worker in client.log_requests)


def test_unsupported_or_stale_ecc_evidence_blocks():
    fatal = "RuntimeError: CUDA error: uncorrectable ECC error encountered"
    for case in [
        {"failure_message": "Correctable ECC error count = 1"},
        {"failure_message": "Uncorrectable ECC error count = 0"},
        {"failure_message": "NVRM: Xid (PCI:0000:3b:00): 13, Graphics Engine Exception"},
        {"error": fatal, "stale": True},
        {"log_reply": (503, fatal)},
        {"failure_message": "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 64 MiB"},
        {"failure_message": "FileNotFoundError: [Errno 2] dataset index missing"},
        {"state_message": fatal, "error": "FileNotFoundError: [Errno 2] dataset index missing"},
        {"status": "CANCELLED", "failure_message": fatal},
        {"status": "STOPPED", "state_message": "Stopped by user", "failure_message": fatal, "exit_code": 143},
    ]:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            manifest, client = _hardware_case(tmp, **case)
            eng = WatchdogEngine(manifest, client, state_dir=tmp/"state", dry_run=False)
            row = eng.reconcile_once()["tasks"][0]
            assert row["action"] == "BLOCKED", (case, row)
            assert not client.posted


def test_ecc_retry_respects_existing_limits():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        manifest, client = _hardware_case(tmp, state_message="CUDA_ERROR_ECC_UNCORRECTABLE")
        manifest["defaults"].update(min_restart_interval_sec=3600, max_total_restarts=2)
        eng = WatchdogEngine(manifest, client, state_dir=tmp/"state", dry_run=False)
        assert eng.reconcile_once()["tasks"][0]["action"] == "RESTART_SUBMITTED"
        assert eng.reconcile_once()["tasks"][0]["action"] == "WAIT_INFLIGHT_OP"
        assert len(client.posted) == 1
        op = client.posted[-1][3]
        client.ops[op] = {"state": "SUCCEEDED", "job_id": "j-ecc-2"}
        client.jobs.append(dict(client.jobs[0], job_id="j-ecc-2", name="P-PRE-AR1",
                                created_at=client.jobs[0]["created_at"]+1000))
        client.replicas["j-ecc-2"] = client.replicas["j-ecc"]
        assert eng.reconcile_once()["tasks"][0]["action"] == "COOLDOWN"
        assert len(client.posted) == 1
        manifest["defaults"]["min_restart_interval_sec"] = 0
        eng = WatchdogEngine(manifest, client, state_dir=tmp/"state", dry_run=False)
        assert eng.reconcile_once()["tasks"][0]["action"] == "RESTART_SUBMITTED"
        op = client.posted[-1][3]
        client.ops[op] = {"state": "SUCCEEDED", "job_id": "j-ecc-3"}
        client.jobs.append(dict(client.jobs[-1], job_id="j-ecc-3", name="P-PRE-AR2",
                                created_at=client.jobs[-1]["created_at"]+1000))
        client.replicas["j-ecc-3"] = client.replicas["j-ecc"]
        assert eng.reconcile_once()["tasks"][0]["action"] == "PAUSED_MAX_RESTARTS"
        assert len(client.posted) == 2


if __name__ == "__main__":
    test_all_6_guardrails()
    test_fatal_ecc_evidence_restarts_exit_one()
    test_unsupported_or_stale_ecc_evidence_blocks()
    test_ecc_retry_respects_existing_limits()
