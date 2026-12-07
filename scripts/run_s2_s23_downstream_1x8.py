#!/usr/bin/env python3
"""Run unified frozen downstream evaluation (Recon/Camera/VOC/BSDS/kNN/CachedLP + 90ep Online LP)
for completed S2 and S2+S3 hard 400-epoch ImageNet checkpoints on 1x8 A100."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import torch


SYMBREAK_SOURCE = Path("/personal_fast_storage/GMAE/versions/imagenet_paper_exact_v2_cam_symbreak_20261203")
UNIFIED_PKG = Path("/personal_fast_storage/GMAE/versions/imagenet_unified_downstream_20261205")
EXTRA_DEPS = Path("/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_stopped7_downstream_20261205/runtime/python_deps")
BSDS_VENDOR = Path("/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_stopped7_downstream_20261205/runtime/py-bsds500")
PYTHON_BIN = Path("/personal_fast_storage/GMAE/.venv/bin/python")
TORCHRUN_BIN = Path("/personal_fast_storage/GMAE/.venv/bin/torchrun")

SOURCE_FILES = (
    "src/__init__.py",
    "src/paper_exact_gmae.py",
    "training/__init__.py",
    "training/imagenet_data.py",
    "training/schedule.py",
    "training/train_cam_symbreak_ddp.py",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def build_manifest(models: list[tuple[str, Path]], manifest_path: Path) -> dict:
    src_hashes = {rel: sha256_file(SYMBREAK_SOURCE / rel) for rel in SOURCE_FILES}
    entries = []
    for model_id, run_dir in models:
        ckpt_path = run_dir / "best.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing best.pt for {model_id}: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        epoch = int(ckpt["epoch"])
        step = int(ckpt["step"])
        best_mse = float(ckpt["best_val_mse"])
        variant = str(ckpt["config"].get("variant", "camera_head"))
        del ckpt
        entries.append(
            {
                "id": model_id,
                "family": "symbreak",
                "variant": variant,
                "checkpoint": str(ckpt_path),
                "source_root": str(SYMBREAK_SOURCE),
                "checkpoint_sha256": sha256_file(ckpt_path),
                "source_sha256": src_hashes,
                "run_dir": str(run_dir),
                "checkpoint_epoch": epoch,
                "checkpoint_step": step,
                "checkpoint_selection": {
                    "policy": "original_training_best.pt",
                    "metric": "masked_mse",
                    "selection_mse": best_mse,
                },
                "training_completed": (run_dir / "completion.json").is_file(),
            }
        )
    payload = {"created_at": utc_now(), "models": entries}
    write_json_atomic(manifest_path, payload)
    return payload


def run_downstream(s2_run: Path, s23_run: Path, eval_root: Path) -> None:
    eval_root.mkdir(parents=True, exist_ok=True)
    manifest_path = eval_root / "manifest.json"
    models = [
        ("s2_weak_sup_head", s2_run),
        ("s23_weak_sup_canon_hard_head", s23_run),
    ]
    if not manifest_path.is_file():
        build_manifest(models, manifest_path)

    env = os.environ.copy()
    py_paths = [str(UNIFIED_PKG), str(EXTRA_DEPS)]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(py_paths)
    env["GMAE_BSDS_VENDOR"] = str(BSDS_VENDOR)
    env["TORCH_HOME"] = "/personal_fast_storage/GMAE/.cache/torch"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["TMPDIR"] = "/tmp/gmae_s2_eval"
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)

    results_root = eval_root / "results"
    results_root.mkdir(parents=True, exist_ok=True)

    # Phase 4A: Single-GPU evaluation suites in parallel on cuda:0 and cuda:1
    procs = []
    for gpu_idx, (model_id, _) in enumerate(models):
        cached_done = results_root / model_id / "evaluation" / "cached_probe" / "completion.json"
        if cached_done.is_file():
            print(f"[downstream] {model_id} evaluation stages already complete; skipping.", flush=True)
            continue
        cmd = [
            str(PYTHON_BIN),
            "-m",
            "evaluation.run_suite",
            "--manifest",
            str(manifest_path),
            "--model-id",
            model_id,
            "--output-root",
            str(results_root),
            "--stages",
            "layer1,layer2,layer3",
            "--device",
            f"cuda:{gpu_idx}",
            "--bsds-vendor",
            str(BSDS_VENDOR),
            "--workers",
            "4",
            "--bsds-workers",
            "4",
        ]
        print(f"[downstream] Launching eval suite for {model_id} on cuda:{gpu_idx}", flush=True)
        procs.append((model_id, subprocess.Popen(cmd, env=env)))

    for model_id, proc in procs:
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"Evaluation suite failed for {model_id} with exit code {rc}")

    # Phase 4B: 8-GPU DDP 90-epoch Online Linear Probe sequentially per model (batch 512 x 1 x 8 = 4096)
    for model_id, _ in models:
        lp_done = results_root / model_id / "online_linear_probe_90ep" / "completion.json"
        if lp_done.is_file():
            print(f"[downstream] {model_id} online 90ep LP already complete; skipping.", flush=True)
            continue
        cmd = [
            str(TORCHRUN_BIN),
            "--standalone",
            "--nnodes=1",
            "--nproc_per_node=8",
            "-m",
            "linprobe.train_imagenet_linear_probe_ddp",
            "--manifest",
            str(manifest_path),
            "--model-id",
            model_id,
            "--output-root",
            str(results_root),
            "--epochs",
            "90",
            "--warmup-epochs",
            "10",
            "--batch-size",
            "512",
            "--feature-accumulation-steps",
            "1",
            "--expected-world-size",
            "8",
            "--expected-effective-batch-size",
            "4096",
            "--precision",
            "bf16",
            "--workers",
            "8",
            "--threads",
            "4",
            "--seed",
            "44",
            "--auto-resume",
        ]
        print(f"[downstream] Launching 8-GPU online 90ep LP for {model_id}", flush=True)
        rc = subprocess.call(cmd, env=env)
        if rc != 0:
            raise RuntimeError(f"Online 90ep LP failed for {model_id} with exit code {rc}")

    write_json_atomic(
        eval_root / "completion.json",
        {
            "status": "completed",
            "completed_at": utc_now(),
            "models": [m[0] for m in models],
            "results_root": str(results_root),
        },
    )
    print(f"[downstream] ALL downstream evaluations completed -> {eval_root / 'completion.json'}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s2-run", required=True, type=Path)
    parser.add_argument("--s23-run", required=True, type=Path)
    parser.add_argument("--eval-root", required=True, type=Path)
    args = parser.parse_args()
    run_downstream(args.s2_run, args.s23_run, args.eval_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
