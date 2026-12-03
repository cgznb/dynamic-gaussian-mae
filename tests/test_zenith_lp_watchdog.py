#!/usr/bin/env python3
"""Offline unit tests covering all 6 safety guardrails of zenith_lp_watchdog.py."""
from __future__ import annotations

import json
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


if __name__ == "__main__":
    test_all_6_guardrails()
