#!/usr/bin/env python3
"""Submit ONE 1x8 low-priority Zenith Zone 5 job for ImageNet-1K 90-epoch Linear Probing."""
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
OFFERING_ID = "3t6oxy7o61mwpq10i656vnhv5"
OFFERING_NAME = "A100-80GB-8"
PROJECT_ID = "3yrlktafz6ll5j8ex11lb7uje"
IMAGE_ID = "vemlp-cn-beijing.cr.volces.com/preset-images/cuda:12.1.1-py3.10-ubuntu22.04"
AUDIT_DIR = Path(
    "/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet1k_vitb_camera_20261202/online_linear_probe_90ep/zenith_submission"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def api_request(method: str, path: str, token: str, *, payload: dict | None = None, idempotency_key: str | None = None) -> tuple[int, dict]:
    url = path if path.startswith("http") else f"{BASE_URL}{path}"
    headers = {
        "Authorization": f"Bearer {token}",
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
        with urllib.request.urlopen(req, timeout=30) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(body) if body.strip() else {}
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"raw_body": body}
        return err.code, parsed


def main() -> int:
    token = TOKEN_PATH.read_text(encoding="utf-8").strip()
    if not token:
        raise RuntimeError("Empty Zenith API token")

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    key_file = AUDIT_DIR / "idempotency_key.txt"
    if key_file.is_file() and key_file.read_text(encoding="utf-8").strip():
        idem_key = key_file.read_text(encoding="utf-8").strip()
    else:
        idem_key = f"gmae-in1k-vitb-cam-linprobe90-1x8-lp-{uuid.uuid4().hex[:12]}"
        key_file.write_text(idem_key + "\n", encoding="utf-8")

    request_body = {
        "name": "GMAE-IN1K-ViTB-Cam-LinProbe90-1x8-LP-20261202",
        "description": (
            "ImageNet-1K 90-epoch online-augmented MAE/GMAE linear probing across completed "
            "400ep ViT-Base camera checkpoints (fixed, camera_head, camera_token; 5 disjoint heads: "
            "LARS Mean/CLS/Mean+CLS & AdamW Mean/CLS; eff_batch=4096 on 1x8 A100-80GB low_priority)."
        ),
        "entrypoint": "bash /personal_fast_storage/GMAE/scripts/launch_imagenet_linear_probe_1x8.sh all",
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
    print(f"[submit] POST status={status} response={json.dumps(resp)}", flush=True)

    op_id = resp.get("operation_id") or resp.get("id")
    if not op_id:
        return 1 if status >= 400 else 0

    op_data = resp
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        op_status, raw_op = api_request("GET", f"/operations/{op_id}", token)
        op_data = raw_op.get("operation", raw_op) if isinstance(raw_op, dict) else {}
        state = op_data.get("state")
        stage = op_data.get("stage")
        print(f"[poll] op={op_id} http={op_status} state={state} stage={stage}", flush=True)
        write_json(AUDIT_DIR / "operation_final.json", {"polled_at_utc": utc_now(), "http_status": op_status, "operation": op_data})
        if state in ("SUCCEEDED", "FAILED", "CANCELLED"):
            break
        time.sleep(5.0)

    result = op_data.get("result") or {}
    job_id = result.get("job_id") or op_data.get("job_id")
    vendor = result.get("vendor") or op_data.get("vendor") or "volcengine"
    if job_id:
        j_status, j_data = api_request("GET", f"/ai/jobs/{vendor}/{job_id}", token)
        r_status, r_data = api_request("GET", f"/ai/jobs/{vendor}/{job_id}/replicas", token)
        live = {
            "checked_at_utc": utc_now(),
            "vendor": vendor,
            "job_id": job_id,
            "job_http_status": j_status,
            "job": j_data,
            "replicas_http_status": r_status,
            "replicas": r_data,
        }
        write_json(AUDIT_DIR / "job_live.json", live)
        print(f"[live] job_id={job_id} status={j_data.get('status')} replicas={len(r_data.get('items', r_data.get('replicas', [])) if isinstance(r_data, dict) else [])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
