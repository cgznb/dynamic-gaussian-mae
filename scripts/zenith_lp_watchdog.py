#!/usr/bin/env python3
"""Production-grade, idempotent auto-resume watchdog for Zenith low-priority GPU jobs.

Safety Guardrails:
1. Completion Check First: skips any task whose `completion_files` all exist on VePFS.
2. Active-Job & In-Flight Operation Deduplication: checks both tracked `pending_operation_id`
   and live `GET /ai/jobs` before EVER posting a new job. Never creates duplicates.
3. Preemption-Only Restart Filter: distinguishes low-priority eviction/preemption
   (`STOPPED`, `exit_code in {143, 137, None}`, preemption messages, no fresh `failure.json`)
   from real code/CUDA crashes (blocks restart and logs `BLOCKED_CODE_FAILURE`).
4. Persisted Idempotency-Key BEFORE POST + Single-Instance `flock` Lock.
5. Cooldown (`min_restart_interval_sec`) + No-Progress Circuit Breaker
   (`max_restarts_without_progress`) + Total Restart Cap (`max_total_restarts`).
6. Security: reads bearer token strictly in-memory; never logs or writes it.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import sys
import time
from typing import Any
import urllib.error
import urllib.request
import uuid


DEFAULT_MANIFEST = Path("/personal_fast_storage/GMAE/configs/zenith_lp_watchdog_manifest.json")

ACTIVE_JOB_STATUSES = {
    "RUNNING",
    "PENDING",
    "CREATING",
    "DEPLOYING",
    "QUEUED",
    "INITIALIZING",
    "STARTING",
    "RECONCILING",
    "SCHEDULED",
}
STOPPED_PREEMPTABLE_STATUSES = {
    "STOPPED",
    "PREEMPTED",
    "EVICTED",
    "CANCELLED",
    "CANCELED",
    "INTERRUPTED",
}
PREEMPTION_EXIT_CODES = {None, 137, 143}
PREEMPTION_KEYWORDS = (
    "实例被删除",
    "抢占",
    "回收",
    "preempt",
    "evict",
    "spot",
    "reclaim",
    "terminated",
    "deleted",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


class ZenithClient:
    """Minimal zero-dependency HTTP JSON client for Zenith Personal API."""

    def __init__(self, base_url: str, token_path: Path, vendor: str = "volcengine", timeout: int = 30):
        self.base_url = base_url.rstrip("/")
        self.token_path = Path(token_path)
        self.vendor = vendor
        self.timeout = int(timeout)

    def _read_token(self) -> str:
        tok = self.token_path.read_text(encoding="utf-8").strip()
        if not tok:
            raise RuntimeError(f"Empty Zenith token file: {self.token_path}")
        return tok

    def request(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        url = path if path.startswith("http") else f"{self.base_url}{path}"
        headers = {
            "Authorization": f"Bearer {self._read_token()}",
            "Accept": "application/json",
        }
        data = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode("utf-8")
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                return resp.status, json.loads(body) if body.strip() else {}
        except urllib.error.HTTPError as err:
            body = err.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(body)
            except Exception:
                parsed = {"raw_body": body[:500]}
            return err.code, parsed

    def list_jobs(self, page_size: int = 50, max_pages: int = 5) -> list[dict[str, Any]]:
        all_jobs: list[dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            st, data = self.request("GET", f"/ai/jobs?page={page}&page_size={page_size}")
            if st != 200:
                raise RuntimeError(f"GET /ai/jobs failed with http={st}: {data}")
            items = data.get("jobs") or data.get("items") or []
            all_jobs.extend(items)
            if len(items) < page_size:
                break
        return all_jobs

    def get_operation(self, op_id: str) -> tuple[int, dict[str, Any]]:
        st, raw = self.request("GET", f"/operations/{op_id}")
        op = raw.get("operation", raw) if isinstance(raw, dict) else {}
        return st, op

    def get_job(self, job_id: str) -> tuple[int, dict[str, Any]]:
        st, raw = self.request("GET", f"/ai/jobs/{self.vendor}/{job_id}")
        job = raw.get("job", raw) if isinstance(raw, dict) else {}
        return st, job

    def get_replicas(self, job_id: str) -> tuple[int, list[dict[str, Any]]]:
        st, raw = self.request("GET", f"/ai/jobs/{self.vendor}/{job_id}/replicas")
        reps = raw.get("replicas") or raw.get("items") or [] if isinstance(raw, dict) else []
        return st, reps

    def create_job(
        self, offering_id: str, payload: dict[str, Any], idempotency_key: str
    ) -> tuple[int, dict[str, Any]]:
        return self.request(
            "POST",
            f"/compute-offerings/{offering_id}/jobs",
            payload=payload,
            idempotency_key=idempotency_key,
        )


def is_task_completed(task: dict[str, Any]) -> bool:
    comp_files = task.get("completion_files") or []
    return bool(comp_files) and all(Path(p).is_file() for p in comp_files)


def read_progress_signature(task: dict[str, Any]) -> dict[str, Any]:
    """Extract a monotonic progress tuple (completed_count, total_steps, max_epoch)."""
    comp_count = sum(1 for p in (task.get("completion_files") or []) if Path(p).is_file())
    total_steps = 0
    total_epochs = 0
    latest_updated = ""
    for pstr in task.get("progress_files") or []:
        p = Path(pstr)
        if not p.is_file():
            continue
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        step = d.get("step")
        if step is None:
            step = d.get("global_step")
        if isinstance(step, (int, float)):
            total_steps += int(step)
        ep = d.get("epoch")
        if isinstance(ep, (int, float)):
            total_epochs += int(ep)
        upd = str(d.get("updated_at") or "")
        if upd > latest_updated:
            latest_updated = upd
    return {
        "completed_files": comp_count,
        "total_steps": total_steps,
        "total_epochs": total_epochs,
        "latest_updated": latest_updated,
    }


def find_fresh_failure_file(task: dict[str, Any], since_epoch_sec: float | None = None) -> str | None:
    """Return path to a failure.json file if present (and newer than job start if provided)."""
    for pstr in task.get("failure_files") or []:
        p = Path(pstr)
        if not p.is_file():
            continue
        if since_epoch_sec is None or p.stat().st_mtime >= (since_epoch_sec - 5.0):
            return str(p)
    return None


def classify_stopped_job(
    task: dict[str, Any],
    job: dict[str, Any],
    replicas: list[dict[str, Any]],
) -> tuple[bool, str]:
    """Return (is_safe_to_restart, reason_string)."""
    status = str(job.get("status") or "").upper()
    if status == "SUCCEEDED":
        # Wait: if job exited 0 cleanly, only restart if task is NOT completed (rare) — safer to check
        return False, "job_status_SUCCEEDED_without_completion_file"

    started_ms = job.get("created_at")
    if replicas and replicas[0].get("started_at"):
        started_ms = replicas[0].get("started_at")
    started_sec = (float(started_ms) / 1000.0) if started_ms else None

    fail_file = find_fresh_failure_file(task, since_epoch_sec=started_sec)
    if fail_file is not None:
        return False, f"BLOCKED_CODE_FAILURE: failure_file={fail_file}"

    if status == "FAILED":
        # Inspect replicas; some platforms mark spot eviction as FAILED with exit 143/137
        for r in replicas:
            ec = r.get("exit_code")
            msg = str(r.get("failure_message") or "").lower()
            if ec in PREEMPTION_EXIT_CODES and any(k in msg for k in PREEMPTION_KEYWORDS):
                return True, f"preempted_marked_failed(exit={ec})"
        return False, f"BLOCKED_CODE_FAILURE: job_status=FAILED replicas={replicas}"

    if status not in STOPPED_PREEMPTABLE_STATUSES:
        return False, f"unrecognized_terminal_status={status}"

    # Verify replicas did not exit with a Python/CUDA error code (e.g., 1, 2, 139)
    if replicas:
        for r in replicas:
            ec = r.get("exit_code")
            msg = str(r.get("failure_message") or "").lower()
            has_preempt_kw = any(k in msg for k in PREEMPTION_KEYWORDS)
            if ec not in PREEMPTION_EXIT_CODES and not has_preempt_kw:
                return False, f"BLOCKED_CODE_FAILURE: replica exit_code={ec} msg={r.get('failure_message')!r}"
        ec0 = replicas[0].get("exit_code")
        msg0 = replicas[0].get("failure_message") or ""
        return True, f"clean_preemption(status={status}, exit={ec0}, msg={msg0!r})"

    return True, f"clean_preemption(status={status}, no_replicas)"


def match_jobs_for_task(jobs: list[dict[str, Any]], name_prefix: str) -> list[dict[str, Any]]:
    matched = [
        j
        for j in jobs
        if str(j.get("name") or "").startswith(name_prefix)
        and str(j.get("execution_class") or "low_priority") == "low_priority"
    ]
    matched.sort(key=lambda j: int(j.get("created_at") or 0), reverse=True)
    return matched


class WatchdogEngine:
    def __init__(
        self,
        manifest: dict[str, Any],
        client: ZenithClient,
        *,
        state_dir: Path,
        dry_run: bool = False,
        min_restart_interval_sec: int | None = None,
        max_restarts_without_progress: int | None = None,
        max_total_restarts: int | None = None,
    ):
        self.manifest = manifest
        self.client = client
        self.state_dir = Path(state_dir)
        self.state_path = self.state_dir / "state.json"
        self.events_path = self.state_dir / "events.jsonl"
        self.dry_run = bool(dry_run)
        defaults = manifest.get("defaults") or {}
        self.min_restart_interval_sec = int(
            defaults.get("min_restart_interval_sec", 180)
            if min_restart_interval_sec is None
            else min_restart_interval_sec
        )
        self.max_restarts_without_progress = int(
            defaults.get("max_restarts_without_progress", 5)
            if max_restarts_without_progress is None
            else max_restarts_without_progress
        )
        self.max_total_restarts = int(
            defaults.get("max_total_restarts", 50)
            if max_total_restarts is None
            else max_total_restarts
        )
        self.state = self._load_state()

    def _load_state(self) -> dict[str, Any]:
        if self.state_path.is_file():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"format_version": 1, "tasks": {}, "updated_at": utc_now()}

    def _save_state(self) -> None:
        self.state["updated_at"] = utc_now()
        if not self.dry_run:
            atomic_write_json(self.state_path, self.state)

    def _log_event(self, event_type: str, task_id: str, **details: Any) -> None:
        rec = {"time": utc_now(), "event": event_type, "task_id": task_id, "dry_run": self.dry_run, **details}
        if not self.dry_run:
            append_jsonl(self.events_path, rec)
        print(f"[{rec['time']}] [{event_type}] {task_id}: {json.dumps(details, ensure_ascii=False)}", flush=True)

    def _task_state(self, task_id: str) -> dict[str, Any]:
        tasks = self.state.setdefault("tasks", {})
        return tasks.setdefault(
            task_id,
            {
                "status": "unknown",
                "current_job_id": None,
                "pending_operation_id": None,
                "pending_idempotency_key": None,
                "restart_count": 0,
                "restarts_without_progress": 0,
                "last_progress_steps": -1,
                "last_progress_completed_files": -1,
                "last_restart_ts": 0.0,
                "last_reason": "",
            },
        )

    def reconcile_once(self) -> dict[str, Any]:
        jobs = self.client.list_jobs(page_size=50, max_pages=5)
        zenith_cfg = self.manifest["zenith"]
        now_ts = time.time()
        summary_rows: list[dict[str, Any]] = []

        for task in self.manifest.get("tasks") or []:
            tid = task["id"]
            ts = self._task_state(tid)

            if not task.get("enabled", True):
                ts["status"] = "disabled"
                summary_rows.append({"id": tid, "action": "DISABLED"})
                continue

            prog = read_progress_signature(task)
            if (
                prog["total_steps"] > ts["last_progress_steps"]
                or prog["completed_files"] > ts["last_progress_completed_files"]
            ):
                ts["last_progress_steps"] = prog["total_steps"]
                ts["last_progress_completed_files"] = prog["completed_files"]
                ts["restarts_without_progress"] = 0

            # Guard 1: Already completed on VePFS
            if is_task_completed(task):
                if ts["status"] != "completed":
                    self._log_event("TASK_COMPLETED", tid, progress=prog)
                ts["status"] = "completed"
                ts["pending_operation_id"] = None
                ts["pending_idempotency_key"] = None
                summary_rows.append({"id": tid, "action": "COMPLETED", "progress": prog})
                continue

            # Guard 2: Track existing in-flight Zenith operation FIRST (never double-POST)
            if ts.get("pending_operation_id"):
                op_id = ts["pending_operation_id"]
                op_http, op = self.client.get_operation(op_id)
                op_state = str(op.get("state") or "").upper()
                op_job_id = op.get("job_id")
                if op_http == 200 and op_state in ("CLAIMED", "RUNNING", "PENDING"):
                    ts["status"] = f"op_{op_state.lower()}"
                    summary_rows.append(
                        {"id": tid, "action": "WAIT_INFLIGHT_OP", "operation_id": op_id, "stage": op.get("stage")}
                    )
                    continue
                if op_http == 200 and op_state == "SUCCEEDED" and op_job_id:
                    self._log_event("OP_RESOLVED", tid, operation_id=op_id, job_id=op_job_id)
                    ts["current_job_id"] = op_job_id
                    ts["pending_operation_id"] = None
                    ts["pending_idempotency_key"] = None
                    # Refresh single job status directly in case list_jobs predated resolution
                    _, fresh_job = self.client.get_job(op_job_id)
                    if fresh_job and str(fresh_job.get("status") or "").upper() in ACTIVE_JOB_STATUSES:
                        ts["status"] = str(fresh_job.get("status")).lower()
                        summary_rows.append(
                            {"id": tid, "action": "ACTIVE", "job_id": op_job_id, "job_status": fresh_job.get("status"), "progress": prog}
                        )
                        continue
                elif op_http == 200 and op_state in ("FAILED", "CANCELLED", "CANCELED"):
                    self._log_event("OP_FAILED", tid, operation_id=op_id, op_state=op_state, error=op.get("error") or op.get("error_message"))
                    ts["pending_operation_id"] = None
                    ts["pending_idempotency_key"] = None
                else:
                    # Unknown/transient API status — do NOT double-POST!
                    summary_rows.append({"id": tid, "action": "WAIT_OP_UNKNOWN", "operation_id": op_id, "http": op_http})
                    continue

            # Guard 3: Check live jobs matching name_prefix (plus directly refresh tracked current_job_id if outside page window)
            matched = match_jobs_for_task(jobs, task["name_prefix"])
            tracked_jid = ts.get("current_job_id")
            if tracked_jid and not any(str(j.get("job_id")) == str(tracked_jid) for j in matched):
                j_http, tracked_job = self.client.get_job(str(tracked_jid))
                if j_http == 200 and tracked_job and tracked_job.get("job_id"):
                    matched.append(tracked_job)
                    matched.sort(key=lambda j: int(j.get("created_at") or 0), reverse=True)
            active = [j for j in matched if str(j.get("status") or "").upper() in ACTIVE_JOB_STATUSES]
            if active:
                top = active[0]
                ts["current_job_id"] = top.get("job_id")
                ts["status"] = str(top.get("status") or "active").lower()
                ts["last_reason"] = ""
                summary_rows.append(
                    {
                        "id": tid,
                        "action": "ACTIVE",
                        "job_id": top.get("job_id"),
                        "job_status": top.get("status"),
                        "progress": prog,
                    }
                )
                continue

            # No active job exists! Inspect the latest job for this task
            if not matched:
                ts["status"] = "no_job_found"
                summary_rows.append({"id": tid, "action": "NO_HISTORY_JOB_SKIP"})
                continue

            latest = matched[0]
            latest_jid = str(latest.get("job_id"))
            _, replicas = self.client.get_replicas(latest_jid)
            safe, reason = classify_stopped_job(task, latest, replicas)
            ts["last_reason"] = reason

            if not safe:
                if ts["status"] != "blocked":
                    self._log_event("RESTART_BLOCKED", tid, latest_job_id=latest_jid, reason=reason, progress=prog)
                ts["status"] = "blocked"
                summary_rows.append({"id": tid, "action": "BLOCKED", "job_id": latest_jid, "reason": reason})
                continue

            # Guard 5: Cooldown & Circuit Breakers
            if ts["restart_count"] >= self.max_total_restarts:
                ts["status"] = "paused_max_restarts"
                summary_rows.append({"id": tid, "action": "PAUSED_MAX_RESTARTS", "restart_count": ts["restart_count"]})
                continue

            if ts["restarts_without_progress"] >= self.max_restarts_without_progress:
                if ts["status"] != "paused_no_progress":
                    self._log_event(
                        "PAUSED_NO_PROGRESS",
                        tid,
                        restarts_without_progress=ts["restarts_without_progress"],
                        progress=prog,
                    )
                ts["status"] = "paused_no_progress"
                summary_rows.append(
                    {"id": tid, "action": "PAUSED_NO_PROGRESS", "restarts_without_progress": ts["restarts_without_progress"]}
                )
                continue

            elapsed_since = now_ts - float(ts.get("last_restart_ts") or 0.0)
            if elapsed_since < self.min_restart_interval_sec:
                wait_s = int(round(self.min_restart_interval_sec - elapsed_since))
                ts["status"] = "cooldown"
                summary_rows.append({"id": tid, "action": "COOLDOWN", "wait_sec": wait_s, "stopped_job_id": latest_jid})
                continue

            # All guardrails passed -> Submit idempotent auto-resume job!
            next_attempt = int(ts["restart_count"]) + 1
            date_tag = datetime.now(timezone.utc).strftime("%Y%m%d")
            new_name = f"{task['name_prefix']}-AR{next_attempt}-{date_tag}"
            req_body = {
                "name": new_name,
                "description": (
                    f"{task.get('description', tid)} "
                    f"(Watchdog auto-resume #{next_attempt} after {latest_jid}: {reason}; steps={prog['total_steps']})."
                ),
                "entrypoint": task["entrypoint"],
                "project_id": task.get("project_id", zenith_cfg["project_id"]),
                "image_id": task.get("image_id", zenith_cfg["image_id"]),
                "execution_class": task.get("execution_class", zenith_cfg.get("execution_class", "low_priority")),
                "replicas": int(task.get("replicas", zenith_cfg.get("replicas", 1))),
                "resource_zone": str(task.get("resource_zone", zenith_cfg.get("resource_zone", "5"))),
            }

            if self.dry_run:
                self._log_event(
                    "DRY_RUN_WOULD_RESTART",
                    tid,
                    stopped_job_id=latest_jid,
                    reason=reason,
                    new_name=new_name,
                    progress=prog,
                )
                summary_rows.append(
                    {"id": tid, "action": "DRY_RUN_WOULD_RESTART", "stopped_job_id": latest_jid, "new_name": new_name}
                )
                continue

            # Guard 4: Persist Idempotency-Key BEFORE sending POST!
            idem_key = f"gmae-wd-{tid.replace('_', '-')}-ar{next_attempt}-{uuid.uuid4().hex[:10]}"
            ts["pending_idempotency_key"] = idem_key
            ts["last_restart_ts"] = now_ts
            self._save_state()

            offering_id = task.get("offering_id", zenith_cfg["offering_id"])
            post_http, post_resp = self.client.create_job(offering_id, req_body, idem_key)
            op_id = post_resp.get("operation_id") or post_resp.get("id")
            if post_http in (200, 201, 202) and op_id:
                ts["pending_operation_id"] = op_id
                ts["restart_count"] = next_attempt
                ts["restarts_without_progress"] = int(ts["restarts_without_progress"]) + 1
                ts["status"] = "restarting"
                self._save_state()
                self._log_event(
                    "RESTART_SUBMITTED",
                    tid,
                    stopped_job_id=latest_jid,
                    reason=reason,
                    new_name=new_name,
                    operation_id=op_id,
                    idempotency_key=idem_key,
                    attempt=next_attempt,
                    progress=prog,
                )
                summary_rows.append(
                    {"id": tid, "action": "RESTART_SUBMITTED", "operation_id": op_id, "new_name": new_name}
                )
            else:
                ts["pending_idempotency_key"] = None
                ts["status"] = f"post_error_{post_http}"
                self._save_state()
                self._log_event(
                    "RESTART_POST_FAILED",
                    tid,
                    stopped_job_id=latest_jid,
                    http_status=post_http,
                    response=post_resp,
                )
                summary_rows.append({"id": tid, "action": "POST_FAILED", "http_status": post_http})

        self._save_state()
        return {"checked_at": utc_now(), "dry_run": self.dry_run, "tasks": summary_rows}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Zenith low-priority preemption auto-resume watchdog.")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--state-dir", type=Path, default=None)
    p.add_argument("--interval", type=int, default=None, help="Polling interval in seconds for daemon mode.")
    p.add_argument("--min-restart-interval", type=int, default=None)
    p.add_argument("--max-restarts-without-progress", type=int, default=None)
    p.add_argument("--max-total-restarts", type=int, default=None)
    p.add_argument("--once", action="store_true", help="Run a single reconciliation pass and exit.")
    p.add_argument("--dry-run", action="store_true", help="Inspect and report actions without submitting jobs.")
    p.add_argument("--status", action="store_true", help="Print current watchdog state file and exit.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    defaults = manifest.get("defaults") or {}
    state_dir = args.state_dir or Path(defaults.get("state_dir", "/projects/xts0030/public/cxx/gaussian_mae/watchdog"))
    state_dir.mkdir(parents=True, exist_ok=True)

    if args.status:
        sp = state_dir / "state.json"
        if sp.is_file():
            print(sp.read_text(encoding="utf-8"))
        else:
            print(json.dumps({"state_dir": str(state_dir), "status": "no_state_yet"}, indent=2))
        return 0

    # Acquire exclusive single-instance lock for mutating runs (skip for read-only --dry-run)
    lock_fd = None
    if not args.dry_run:
        lock_path = state_dir / "watchdog.lock"
        lock_fd = lock_path.open("w", encoding="utf-8")
        try:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"ERROR: Another zenith_lp_watchdog instance already holds {lock_path}", file=sys.stderr)
            return 2

    zen = manifest["zenith"]
    client = ZenithClient(zen["base_url"], Path(zen["token_path"]), vendor=zen.get("vendor", "volcengine"))
    engine = WatchdogEngine(
        manifest,
        client,
        state_dir=state_dir,
        dry_run=args.dry_run,
        min_restart_interval_sec=args.min_restart_interval,
        max_restarts_without_progress=args.max_restarts_without_progress,
        max_total_restarts=args.max_total_restarts,
    )

    stop_requested = False

    def _handle_signal(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"[{utc_now()}] Received signal {signum}; shutting down cleanly...", flush=True)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    interval = int(args.interval if args.interval is not None else defaults.get("poll_interval_sec", 120))

    try:
        while not stop_requested:
            try:
                report = engine.reconcile_once()
                actions = {r["id"]: r["action"] for r in report["tasks"]}
                print(f"[{report['checked_at']}] PASS summary: {json.dumps(actions, ensure_ascii=False)}", flush=True)
                if args.once:
                    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
                    break
                # Stop daemon cleanly once all enabled tasks are completed
                enabled_rows = [r for r in report["tasks"] if r["action"] != "DISABLED"]
                if enabled_rows and all(r["action"] == "COMPLETED" for r in enabled_rows):
                    print(f"[{utc_now()}] All enabled tasks COMPLETED! Watchdog exiting cleanly.", flush=True)
                    break
            except Exception as exc:
                print(f"[{utc_now()}] [WARN] Reconcile error (will retry next cycle): {exc!r}", flush=True)
                if args.once:
                    raise
            # Interruptible sleep
            sleep_end = time.monotonic() + interval
            while not stop_requested and time.monotonic() < sleep_end:
                time.sleep(min(2.0, max(0.1, sleep_end - time.monotonic())))
        return 0
    finally:
        if lock_fd is not None:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
            lock_fd.close()


if __name__ == "__main__":
    raise SystemExit(main())
