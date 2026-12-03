#!/usr/bin/env python3
"""Sequentially submit the 4 ImageNet-1K Count-only + Camera 1x8 low_priority jobs to Zenith Zone 5.

Security & Idempotency guarantees:
- Reads Bearer token from /root/.config/zenith/token strictly in memory; never prints or writes it.
- Persists Idempotency-Key and request payload to VePFS BEFORE sending POST.
- Reuses the exact saved Idempotency-Key on replay/restart to prevent duplicate submissions.
- Submits sequentially and polls each operation to terminal state before dispatching the next
  to avoid concurrent STORAGE_INTENT 502 errors.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
import uuid

BASE = "https://zenith.bza.edu.cn/pt/api2"
OFFERING_ID = "3t6oxy7o61mwpq10i656vnhv5"
OFFERING_NAME = "A100-80GB-8"
PROJECT_ID = "3yrlktafz6ll5j8ex11lb7uje"
IMAGE_ID = "vemlp-cn-beijing.cr.volces.com/preset-images/cuda:12.1.1-py3.10-ubuntu22.04"

RUN_ROOT = Path(
    "/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_count_only_camera_ddp_20261202"
)
SUB_ROOT = RUN_ROOT / "zenith_submissions" / "zone5_1x8_lp_20261202"

JOBS = (
    (
        "fixed_max1024",
        "GMAE-IN1K-ViTB-CntCam-Fixed-Max1024-1x8-LP-20261202",
        "ImageNet-1K ViT-Base Count-only dynamic Gaussian + Fixed Camera (max_gaussians=1024, count_cost=0.003, mask=0.75, masked-only MSE, sf=1.0, 400ep, eff_batch=4096 on 1x8 A100-80GB low_priority).",
    ),
    (
        "camera_head_max1024",
        "GMAE-IN1K-ViTB-CntCam-Head-Max1024-1x8-LP-20261202",
        "ImageNet-1K ViT-Base Count-only dynamic Gaussian + Camera Head (max_gaussians=1024, count_cost=0.003, mask=0.75, masked-only MSE, sf=1.0, 400ep, eff_batch=4096 on 1x8 A100-80GB low_priority).",
    ),
    (
        "camera_head_max512",
        "GMAE-IN1K-ViTB-CntCam-Head-Max512-1x8-LP-20261202",
        "ImageNet-1K ViT-Base Count-only dynamic Gaussian + Camera Head (max_gaussians=512, count_cost=0.003, mask=0.75, masked-only MSE, sf=1.0, 400ep, eff_batch=4096 on 1x8 A100-80GB low_priority).",
    ),
    (
        "camera_token_max1024",
        "GMAE-IN1K-ViTB-CntCam-Token-Max1024-1x8-LP-20261202",
        "ImageNet-1K ViT-Base Count-only dynamic Gaussian + Camera Token (max_gaussians=1024, count_cost=0.003, mask=0.75, masked-only MSE, sf=1.0, 400ep, eff_batch=4096 on 1x8 A100-80GB low_priority).",
    ),
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def make_api_caller(token: str):
    def api_call(method: str, path: str, payload=None, extra_headers=None):
        data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        if extra_headers:
            headers.update(extra_headers)
        req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(raw)
            except Exception:
                body = {"raw_error": raw}
            return e.code, body

    return api_call


def main() -> int:
    token = Path("/root/.config/zenith/token").read_text(encoding="utf-8").strip()
    assert len(token) > 10, "Empty Zenith token"
    api_call = make_api_caller(token)

    summary_rows = []
    for preset, job_name, desc in JOBS:
        pdir = SUB_ROOT / preset
        pdir.mkdir(parents=True, exist_ok=True)
        req_file = pdir / "submission_request.json"
        key_file = pdir / "idempotency_key.txt"
        post_file = pdir / "post_response.json"
        op_file = pdir / "operation_final.json"

        if op_file.is_file():
            existing_op = json.loads(op_file.read_text(encoding="utf-8"))
            op = existing_op.get("body", {}).get("operation", {})
            if op.get("state") == "SUCCEEDED" and op.get("job_id"):
                print(f"[SKIP] {preset} already succeeded -> job_id={op.get('job_id')}")
                summary_rows.append(
                    {
                        "preset": preset,
                        "job_name": job_name,
                        "operation_id": op.get("operation_id"),
                        "state": op.get("state"),
                        "job_id": op.get("job_id"),
                    }
                )
                continue

        if req_file.is_file() and key_file.is_file():
            saved = json.loads(req_file.read_text(encoding="utf-8"))
            idem_key = key_file.read_text(encoding="utf-8").strip()
            payload = saved["request"]
        else:
            idem_key = f"gmae-in1k-cntcam-{preset.replace('_', '-')}-1x8-lp-{uuid.uuid4().hex[:16]}"
            payload = {
                "name": job_name,
                "description": desc,
                "entrypoint": f"bash /personal_fast_storage/GMAE/scripts/launch_imagenet_count_only_camera_ddp_1x8.sh {preset}",
                "project_id": PROJECT_ID,
                "image_id": IMAGE_ID,
                "execution_class": "low_priority",
                "replicas": 1,
                "resource_zone": "5",
            }
            key_file.write_text(idem_key + "\n", encoding="utf-8")
            write_json(
                req_file,
                {
                    "created_at_utc": utc_now(),
                    "idempotency_key": idem_key,
                    "offering_id": OFFERING_ID,
                    "offering_name": OFFERING_NAME,
                    "request": payload,
                },
            )

        print(f"[POST] {preset} ({job_name}) ...")
        st, body = api_call(
            "POST",
            f"/compute-offerings/{OFFERING_ID}/jobs",
            payload=payload,
            extra_headers={"Idempotency-Key": idem_key},
        )
        write_json(
            post_file,
            {"http_status": st, "received_at": utc_now(), "body": body},
        )
        op_id = body.get("operation_id")
        print(f"  POST http={st} operation_id={op_id} state={body.get('state')}")
        if st not in (200, 201, 202) or not op_id:
            summary_rows.append(
                {
                    "preset": preset,
                    "job_name": job_name,
                    "http_status": st,
                    "error": body,
                }
            )
            continue

        # Poll operation sequentially every 5s (up to 40 polls = 200s)
        op_data = None
        for poll_i in range(40):
            time.sleep(5)
            st_op, body_op = api_call("GET", f"/operations/{op_id}")
            op = body_op.get("operation", {})
            state = op.get("state")
            print(
                f"  [poll {poll_i}] {preset} op={op_id} state={state} "
                f"stage={op.get('stage')} fin={op.get('finalization_state')} job_id={op.get('job_id')}"
            )
            op_data = {"http_status": st_op, "polled_at": utc_now(), "body": body_op}
            if state in ("SUCCEEDED", "FAILED", "UNKNOWN", "CANCELLED"):
                write_json(op_file, op_data)
                break

        op_final = (op_data or {}).get("body", {}).get("operation", {})
        summary_rows.append(
            {
                "preset": preset,
                "job_name": job_name,
                "operation_id": op_id,
                "state": op_final.get("state"),
                "stage": op_final.get("stage"),
                "finalization_state": op_final.get("finalization_state"),
                "job_id": op_final.get("job_id"),
                "job_url": op_final.get("job_url"),
            }
        )
        # Brief pause between sequential creations to keep Volcengine storage/job APIs calm
        time.sleep(3)

    write_json(
        SUB_ROOT / "submissions_summary.json",
        {"updated_at": utc_now(), "offering_id": OFFERING_ID, "jobs": summary_rows},
    )
    print("\n=== SUBMISSION SUMMARY ===")
    print(json.dumps(summary_rows, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
