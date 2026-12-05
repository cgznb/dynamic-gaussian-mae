#!/usr/bin/env python3
"""Submit 2-GPU low_priority continuation for the 4 remaining cc0 tasks of job_4gpu_fixed_head."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
import uuid

BASE_URL = "https://zenith.bza.edu.cn/pt/api2"
TOKEN_PATH = Path("/root/.config/zenith/token")
OFFERING_ID = "5u5uztodd6f42r1jxrdh9lq87"
OFFERING_NAME = "A100-80GB-2"
PROJECT_ID = "3yrlktafz6ll5j8ex11lb7uje"
IMAGE_ID = "vemlp-cn-beijing.cr.volces.com/preset-images/cuda:12.1.1-py3.10-ubuntu22.04"
AUDIT_DIR = Path(
    "/projects/xts0030/public/cxx/gaussian_mae/experiments/count_only_camera_12tasks_20261129/zenith_submissions/repack_2gpu_lp_20261204"
)
JOB_NAME = "GMAE-CountOnly-Camera-2GPU-4cc0-LP-20261204"
ENTRYPOINT = "bash /personal_fast_storage/GMAE/versions/count_only_camera_20261129/launch_zenith_4gpu_8tasks.sh --resume"
DESCRIPTION = (
    "Repacked 2-GPU low_priority continuation of GMAE-CountOnly-Camera-4GPU-8tasks-sf-20261129 "
    "(t-20261129223337-9ldwx): auto-skips 4 completed cc0001 tasks and resumes the 4 remaining cc0 tasks "
    "(fixed/camera_head x max512/max1024, 2 slots/GPU x 2 A100-80GB) from last.pt."
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def api_request(
    method: str,
    path: str,
    token: str,
    *,
    payload: dict | None = None,
    idempotency_key: str | None = None,
) -> tuple[int, dict]:
    url = path if path.startswith("http") else f"{BASE_URL}{path}"
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    if idempotency_key:
        headers["Idempotency-Key"] = idempotency_key
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                return resp.status, json.loads(body) if body.strip() else {}
        except urllib.error.HTTPError as err:
            body = err.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(body)
            except Exception:
                parsed = {"raw_body": body}
            return err.code, parsed
        except (TimeoutError, urllib.error.URLError, OSError) as err:
            last_err = err
            print(f"[RETRY {attempt + 1}/3 {method} {path}] {err!r}", flush=True)
            time.sleep(3.0)
    raise RuntimeError(f"Request {method} {path} failed after 3 attempts: {last_err!r}")


def main() -> int:
    token = TOKEN_PATH.read_text(encoding="utf-8").strip()
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    key_file = AUDIT_DIR / "idempotency_key.txt"
    if key_file.is_file() and key_file.read_text(encoding="utf-8").strip():
        idem_key = key_file.read_text(encoding="utf-8").strip()
    else:
        idem_key = f"gmae-cc-2gpu-lp-{uuid.uuid4().hex[:12]}"
        key_file.write_text(idem_key + "\n", encoding="utf-8")

    request_body = {
        "name": JOB_NAME,
        "description": DESCRIPTION,
        "entrypoint": ENTRYPOINT,
        "project_id": PROJECT_ID,
        "image_id": IMAGE_ID,
        "execution_class": "low_priority",
        "replicas": 1,
        "resource_zone": "5",
    }
    write_json(
        AUDIT_DIR / "submission_request.json",
        {
            "created_at_utc": utc_now(),
            "idempotency_key": idem_key,
            "offering_id": OFFERING_ID,
            "offering_name": OFFERING_NAME,
            "request": request_body,
        },
    )
    status, resp = api_request(
        "POST",
        f"/compute-offerings/{OFFERING_ID}/jobs",
        token,
        payload=request_body,
        idempotency_key=idem_key,
    )
    write_json(
        AUDIT_DIR / "post_response.json",
        {"posted_at_utc": utc_now(), "http_status": status, "response": resp},
    )
    op_id = resp.get("operation_id") or resp.get("id")
    print(f"[POST {JOB_NAME}] http={status} op_id={op_id} state={resp.get('state')}", flush=True)
    if not op_id:
        return 1

    deadline = time.monotonic() + 120.0
    op = {}
    while time.monotonic() < deadline:
        op_http, raw = api_request("GET", f"/operations/{op_id}", token)
        op = raw.get("operation", raw) if isinstance(raw, dict) else {}
        write_json(
            AUDIT_DIR / "operation_final.json",
            {"polled_at_utc": utc_now(), "http_status": op_http, "operation": op},
        )
        print(
            f"[POLL] op={op_id} state={op.get('state')} stage={op.get('stage')} job_id={op.get('job_id')}",
            flush=True,
        )
        if op.get("state") in ("SUCCEEDED", "FAILED", "CANCELLED"):
            break
        time.sleep(4.0)

    jid = op.get("job_id")
    if jid:
        vendor = op.get("vendor") or "volcengine"
        js, jd = api_request("GET", f"/ai/jobs/{vendor}/{jid}", token)
        rs, rd = api_request("GET", f"/ai/jobs/{vendor}/{jid}/replicas", token)
        write_json(
            AUDIT_DIR / "job_live.json",
            {"checked_at_utc": utc_now(), "vendor": vendor, "job_id": jid, "job": jd, "replicas": rd},
        )
        print(f"[LIVE] job_id={jid} status={(jd.get('job') or {}).get('status')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

