"""Offline regression tests for ambiguous job submission and delayed visibility."""
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_zenith_lp_watchdog import FakeZenithClient, WatchdogEngine, _make_manifest
import zenith_lp_watchdog as wd


class RetryIdentityTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.state_dir = root / "state"
        self.manifest = _make_manifest(root)
        self.manifest["tasks"] = [t for t in self.manifest["tasks"] if t["id"] == "preempted_task"]
        self.client = FakeZenithClient()
        self.client.jobs = [dict(job_id="old", name="P-PRE-original", status="STOPPED",
                                 execution_class="low_priority", created_at=1000)]
        self.client.replicas["old"] = [dict(exit_code=143, failure_message="preempted by scheduler")]

    def engine(self):
        return WatchdogEngine(self.manifest, self.client, state_dir=self.state_dir)

    def replay_same_request(self, outcome):
        dispatched = []

        def first(offering, body, key):
            dispatched.append((offering, deepcopy(body), key))
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        with patch.object(self.client, "create_job", side_effect=first):
            result = self.engine().reconcile_once()["tasks"][0]
            self.assertEqual(result["action"], "WAIT_POST_UNKNOWN")

        class NextDate(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime(2041, 1, 2, tzinfo=timezone.utc)

        self.manifest["tasks"][0]["entrypoint"] = "changed since initial dispatch"
        self.manifest["tasks"][0]["offering_id"] = "another-offer"
        with patch.object(wd, "datetime", NextDate), patch.object(
            self.client, "create_job", return_value=(202, {"operation_id": "op-replay"})
        ) as replay:
            reloaded = self.engine()
            result = reloaded.reconcile_once()["tasks"][0]
        replay.assert_called_once_with(*dispatched[0])
        self.assertEqual(result["operation_id"], "op-replay")
        self.assertEqual(reloaded.state["tasks"]["preempted_task"]["restart_count"], 1)

    def test_timeout(self):
        self.replay_same_request(TimeoutError("response lost"))

    def test_http_503(self):
        self.replay_same_request((503, {}))

    def test_http_409(self):
        self.replay_same_request((409, {"error": "conflict"}))

    def test_http_202_missing_operation_id(self):
        self.replay_same_request((202, {}))

    def test_recover_already_visible_job_without_double_count(self):
        def submit(offering, body, key):
            self.client.jobs.append(dict(job_id="ar1", name=body["name"], status="RUNNING",
                                         execution_class="low_priority", created_at=2000))
            raise TimeoutError("response lost")

        with patch.object(self.client, "create_job", side_effect=submit):
            self.assertEqual(self.engine().reconcile_once()["tasks"][0]["action"], "WAIT_POST_UNKNOWN")
        with patch.object(self.client, "create_job") as post:
            for _ in range(2):
                reloaded = self.engine()
                self.assertEqual(reloaded.reconcile_once()["tasks"][0]["action"], "ACTIVE")
                state = reloaded.state["tasks"]["preempted_task"]
                self.assertEqual((state["current_job_id"], state["restart_count"], state["pending_idempotency_key"]),
                                 ("ar1", 1, None))
            post.assert_not_called()

    def test_resolved_operation_precedes_job_visibility(self):
        result = self.engine().reconcile_once()["tasks"][0]
        op = result["operation_id"]
        self.client.ops[op] = dict(state="SUCCEEDED", job_id="new")
        for _ in range(2):
            reloaded = self.engine()
            self.assertEqual(reloaded.reconcile_once()["tasks"][0]["action"], "WAIT_JOB_VISIBILITY")
            self.assertEqual(reloaded.state["tasks"]["preempted_task"]["pending_operation_id"], op)
        self.client.jobs.append(dict(job_id="new", status="RUNNING", name=self.client.posted[0][1]["name"],
                                     execution_class="low_priority", created_at=2000))
        self.assertEqual(self.engine().reconcile_once()["tasks"][0]["action"], "ACTIVE")
        self.assertEqual(len(self.client.posted), 1)

    def test_legacy_orphan_key_is_not_replaced(self):
        reloaded = self.engine()
        ts = reloaded._task_state("preempted_task")
        ts.update(pending_idempotency_key="legacy-key", last_restart_ts=1)
        reloaded._save_state()
        self.assertEqual(self.engine().reconcile_once()["tasks"][0]["action"], "WAIT_LEGACY_POST_UNKNOWN")
        self.assertFalse(self.client.posted)
        self.client.jobs.append(dict(job_id="found", name="P-PRE-AR1-19700101", status="RUNNING", created_at=2000))
        reloaded = self.engine()
        self.assertEqual(reloaded.reconcile_once()["tasks"][0]["action"], "ACTIVE")
        self.assertEqual(reloaded.state["tasks"]["preempted_task"]["restart_count"], 1)


if __name__ == "__main__":
    unittest.main()
