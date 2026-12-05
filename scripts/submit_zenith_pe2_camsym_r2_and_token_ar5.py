#!/usr/bin/env python3
"""Resubmit Batch 1 CamSym jobs (R2 after short container-local TMPDIR fix) + pe2_camera_token AR5 resume.

Persists Idempotency-Key and submission payload before every POST.
"""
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
AUDIT_ROOT = Path(
    "/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_pe2_cam_symbreak_20261203/zenith_submissions/batch1_r2_and_token_ar5_20261203"
)

JOBS = (
    (
        "s1_dual_crop_camera_head_r2",
        "bash /personal_fast_storage/GMAE/scripts/launch_imagenet_pe2_cam_symbreak_1x8.sh s1_dual_crop camera_head",
        "standard",
        "GMAE-IN1K-ViTB-CamSym-S1Dual-Head-1x8-STD-R2-20261203",
        "PE2 Camera Symmetry-Breaking Batch1 R2 (short container-local TMPDIR fix): s1_dual_crop camera_head (nested dual-crop cross-view reprojection + relative camera equivariance, principal_point, xy_bound=2.5, batched_rasterize, 1x8 A100-80GB standard, B=4096, 400ep).",
    ),
    (
        "s13_dual_canon_soft_camera_head_r2",
        "bash /personal_fast_storage/GMAE/scripts/launch_imagenet_pe2_cam_symbreak_1x8.sh s13_dual_canon_soft camera_head",
        "standard",
        "GMAE-IN1K-ViTB-CamSym-S13DualSoft-Head-1x8-STD-R2-20261203",
        "PE2 Camera Symmetry-Breaking Batch1 R2 (short container-local TMPDIR fix): s13_dual_canon_soft camera_head (dual-crop cross-view reprojection + opacity-weighted canonical 3D soft prior, principal_point, xy_bound=2.5, batched_rasterize, 1x8 A100-80GB standard, B=4096, 400ep).",
    ),
    (
        "s3_canon_hard_camera_head_r2",
        "bash /personal_fast_storage/GMAE/scripts/launch_imagenet_pe2_cam_symbreak_1x8.sh s3_canon_hard camera_head",
        "low_priority",
        "GMAE-IN1K-ViTB-CamSym-S3Hard-Head-1x8-LP-R2-20261203",
        "PE2 Camera Symmetry-Breaking Batch1 R2 (short container-local TMPDIR fix): s3_canon_hard camera_head (opacity-weighted hard canonical 3D quotient gauge r0=0.70 s0=0.08, principal_point, xy_bound=2.5, 1x8 A100-80GB low_priority, B=4096, 400ep).",
    ),
    (
        "s3_canon_hard_fixed_r2",
        "bash /personal_fast_storage/GMAE/scripts/launch_imagenet_pe2_cam_symbreak_1x8.sh s3_canon_hard fixed",
        "low_priority",
        "GMAE-IN1K-ViTB-CamSym-S3Hard-Fixed-1x8-LP-R2-20261203",
        "PE2 Camera Symmetry-Breaking Batch1 R2 (short container-local TMPDIR fix): s3_canon_hard fixed control (opacity-weighted hard canonical 3D quotient gauge r0=0.70 s0=0.08, fixed camera baseline, 1x8 A100-80GB low_priority, B=4096, 400ep).",
    ),
    (
        "pe2_camera_token_ar5",
        "bash /personal_fast_storage/GMAE/scripts/launch_imagenet_paper_exact_v2_1x8.sh camera_token",
        "low_priority",
        "GMAE-IN1K-ViTB-PE2-Pinhole-Token-1x8-LP-AR5-20261203",
        "Manual unblock resume #5 of Paper-Exact v2 ImageNet-1K ViT-Base Pinhole Camera Token (1x8 low_priority) after transient 30-min NCCL AllReduce stall on t-20261204001007-ms2v8; auto-resuming from intact Ep 69 last.pt (step 21640).",
    ),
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
    if not token:
        raise RuntimeError("Empty Zenith API token")

    AUDIT_ROOT.mkdir(parents=True, exist_ok=True)
    records = []

    for slug, entrypoint, exec_class, job_name, desc in JOBS:
        vdir = AUDIT_ROOT / slug
        vdir.mkdir(parents=True, exist_ok=True)
        key_file = vdir / "idempotency_key.txt"
        if key_file.is_file() and key_file.read_text(encoding="utf-8").strip():
            idem_key = key_file.read_text(encoding="utf-8").strip()
        else:
            idem_key = f"gmae-r2-{slug.replace('_', '-')[:28]}-{uuid.uuid4().hex[:10]}"
            key_file.write_text(idem_key + "\n", encoding="utf-8")

        request_body = {
            "name": job_name,
            "description": desc,
            "entrypoint": entrypoint,
            "project_id": PROJECT_ID,
            "image_id": IMAGE_ID,
            "execution_class": exec_class,
            "replicas": 1,
            "resource_zone": "5",
        }
        write_json(
            vdir / "submission_request.json",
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
            vdir / "post_response.json",
            {"posted_at_utc": utc_now(), "http_status": status, "response": resp},
        )
        op_id = resp.get("operation_id") or resp.get("id")
        print(
            f"[POST {slug} ({exec_class})] http={status} op_id={op_id} state={resp.get('state')} msg={resp.get('message') or resp.get('detail')}",
            flush=True,
        )
        records.append(
            {
                "slug": slug,
                "entrypoint": entrypoint,
                "execution_class": exec_class,
                "job_name": job_name,
                "idempotency_key": idem_key,
                "post_http": status,
                "operation_id": op_id,
                "post_response": resp,
                "vdir": vdir,
            }
        )
        time.sleep(2.0)

    deadline = time.monotonic() + 180.0
    while time.monotonic() < deadline:
        pending = 0
        for rec in records:
            if rec.get("state") in ("SUCCEEDED", "FAILED", "CANCELLED") or not rec.get("operation_id"):
                continue
            op_http, raw = api_request("GET", f"/operations/{rec['operation_id']}", token)
            op = raw.get("operation", raw) if isinstance(raw, dict) else {}
            rec["state"] = op.get("state")
            rec["stage"] = op.get("stage")
            rec["finalization_state"] = op.get("finalization_state")
            rec["vendor"] = op.get("vendor")
            rec["job_id"] = op.get("job_id")
            rec["job_url"] = op.get("job_url")
            rec["error"] = op.get("error") or op.get("error_message")
            write_json(
                rec["vdir"] / "operation_final.json",
                {"polled_at_utc": utc_now(), "http_status": op_http, "operation": op},
            )
            print(
                f"[POLL {rec['slug']}] op={rec['operation_id']} state={rec['state']} stage={rec['stage']} job_id={rec['job_id']}",
                flush=True,
            )
            if rec["state"] not in ("SUCCEEDED", "FAILED", "CANCELLED"):
                pending += 1
        if pending == 0:
            break
        time.sleep(5.0)

    summary_jobs = []
    for rec in records:
        entry = {
            "slug": rec["slug"],
            "execution_class": rec["execution_class"],
            "job_name": rec["job_name"],
            "idempotency_key": rec["idempotency_key"],
            "post_http": rec["post_http"],
            "operation_id": rec.get("operation_id"),
            "state": rec.get("state"),
            "stage": rec.get("stage"),
            "finalization_state": rec.get("finalization_state"),
            "vendor": rec.get("vendor"),
            "job_id": rec.get("job_id"),
            "job_url": rec.get("job_url"),
            "error": rec.get("error"),
        }
        if rec.get("job_id"):
            vendor = rec.get("vendor") or "volcengine"
            js, jd = api_request("GET", f"/ai/jobs/{vendor}/{rec['job_id']}", token)
            rs, rd = api_request("GET", f"/ai/jobs/{vendor}/{rec['job_id']}/replicas", token)
            write_json(
                rec["vdir"] / "job_live.json",
                {
                    "checked_at_utc": utc_now(),
                    "vendor": vendor,
                    "job_id": rec["job_id"],
                    "job_http_status": js,
                    "job": jd,
                    "replicas_http_status": rs,
                    "replicas": rd,
                },
            )
            entry["live_status"] = (jd.get("job") or {}).get("status") if isinstance(jd, dict) else None
            entry["replicas_live"] = (rd.get("replicas") or []) if isinstance(rd, dict) else []
            r_stat = entry["replicas_live"][0].get("status") if entry["replicas_live"] else None
            print(
                f"[LIVE {rec['slug']}] job_id={rec['job_id']} job_status={entry['live_status']} replica_status={r_stat}",
                flush=True,
            )
        summary_jobs.append(entry)

    write_json(
        AUDIT_ROOT / "submissions_summary.json",
        {"updated_at": utc_now(), "offering_id": OFFERING_ID, "offering_name": OFFERING_NAME, "jobs": summary_jobs},
    )
    print("SUMMARY_WRITTEN:", AUDIT_ROOT / "submissions_summary.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
