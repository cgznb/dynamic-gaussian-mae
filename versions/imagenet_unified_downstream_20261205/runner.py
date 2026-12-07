#!/usr/bin/env python3
"""One authorized four-GPU allocation; seven immutable partial checkpoints."""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime, timezone

PACKAGE = Path(__file__).resolve().parent
EXPECTED_IDS = {"count_fixed1024", "count_head512", "count_head1024", "count_token1024", "s1_head", "s3_fixed", "s3_head"}
STAGES = ("reconstruction", "camera", "voc", "bsds", "features", "knn", "cached_probe")
DATA_PATHS = {
    "imagenet_train": "/projects/xts0030/public/datasets/imagenet/train",
    "imagenet_val": "/projects/xts0030/public/datasets/imagenet/val",
    "imagenet_index": "/projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_index_v1.json.gz",
    "voc": "/projects/xts0030/public/datasets/voc2012/VOCdevkit/VOC2012/ImageSets/Segmentation/val.txt",
    "bsds": "/projects/xts0030/public/datasets/bsds500/BSR/BSDS500/data/groundTruth/test",
    "inception": "/personal_fast_storage/GMAE/.cache/torch/hub/checkpoints/inception_v3_google-0cc3c7bd.pth",
}
PROCESSES: dict[str, subprocess.Popen] = {}
MUTEX = threading.Lock()
STOP = threading.Event()


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(temp, path)


def check_inputs(root, manifest, *, hashes=True):
    data = json.loads(manifest.read_text())
    entries = data["models"]
    ids = [m["id"] for m in entries]
    if len(ids) != 7 or set(ids) != EXPECTED_IDS:
        raise ValueError(f"Expected exactly the approved seven IDs, found {ids}")
    for m in entries:
        if m["family"] not in ("count", "symbreak"):
            raise ValueError(f"Unapproved family: {m['family']}")
        if m.get("training_completed") is not False:
            raise ValueError("All seven models must be explicitly labelled partial training")
        cp, source = Path(m["checkpoint"]), Path(m["source_root"])
        for path in (cp, source):
            if not path.is_relative_to(root / "inputs") or not path.exists():
                raise ValueError(f"Input is not an isolated suite snapshot: {path}")
        if hashes and sha256(cp) != m["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint hash changed: {m['id']}")
        if not isinstance(m["source_sha256"], dict) or not m["source_sha256"]:
            raise ValueError("Missing source hash inventory")
        if hashes:
            for name, expected in m["source_sha256"].items():
                if sha256(source / name) != expected:
                    raise ValueError(f"Source hash changed: {m['id']}/{name}")
    for name, path in DATA_PATHS.items():
        if not Path(path).exists():
            raise FileNotFoundError(f"{name}: {path}")
    packages = {}
    for name in ("torch", "torchvision", "numpy", "scipy", "skimage", "cv2", "matplotlib", "gsplat", "einops"):
        module = importlib.import_module(name)
        packages[name] = {"version": getattr(module, "__version__", None), "file": getattr(module, "__file__", None)}
    seal = PACKAGE / "source_manifest.json"
    if seal.exists():
        for rel, expected in json.loads(seal.read_text())["sha256"].items():
            if sha256(PACKAGE / rel) != expected:
                raise ValueError(f"Evaluation implementation changed: {rel}")
    runtime_seal = root / "runtime" / "manifest.json"
    if runtime_seal.exists():
        for rel, expected in json.loads(runtime_seal.read_text())["sha256"].items():
            if sha256(root / "runtime" / rel) != expected:
                raise ValueError(f"Isolated evaluation dependency changed: {rel}")
    return {"checked_at": now(), "model_ids": ids, "manifest_sha256": sha256(manifest), "packages": packages,
            "hashes_verified": hashes, "implementation_sealed": seal.exists(),
            "runtime_sealed": runtime_seal.exists()}


def gpu_slots():
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 4:
        raise RuntimeError("This launcher requires exactly four allocated CUDA GPUs")
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    slots = [x.strip() for x in raw.split(",") if x.strip()] if raw else [str(i) for i in range(4)]
    if len(slots) != 4:
        raise RuntimeError(f"Expected four visible slots, found {len(slots)}")
    return slots, [{"logical_id": i, "name": torch.cuda.get_device_name(i),
                    "total_memory": torch.cuda.get_device_properties(i).total_memory} for i in range(4)]


def run_child(key, cmd, env, root):
    if STOP.is_set():
        raise RuntimeError("Suite interrupted")
    log_path = root / "logs" / (key + ".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"event": "starting", "key": key, "time": now(), "log": str(log_path)}), flush=True)
    with log_path.open("a", buffering=1) as out:
        out.write(json.dumps({"started_at": now(), "command": cmd}) + "\n")
        proc = subprocess.Popen(cmd, cwd=PACKAGE, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        with MUTEX:
            PROCESSES[key] = proc
        try:
            code = proc.wait()
        finally:
            with MUTEX:
                PROCESSES.pop(key, None)
    receipt = {"key": key, "exit_code": code, "finished_at": now(), "log": str(log_path)}
    write_json(root / "process_receipts" / (key + ".json"), receipt)
    print(json.dumps({"event": "finished", **receipt}), flush=True)
    if code:
        raise RuntimeError(f"{key} exited {code}; see {log_path}")


def heartbeat(root, manifest_hash):
    while not STOP.wait(30):
        with MUTEX:
            active = {k: v.pid for k, v in PROCESSES.items()}
        payload = {"status": "running", "updated_at": now(), "active_processes": active, "manifest_sha256": manifest_hash}
        write_json(root / "progress.json", payload)
        print(json.dumps({"event": "heartbeat", **payload}), flush=True)


def stop_children(signum=None, frame=None):
    STOP.set()
    with MUTEX:
        children = list(PROCESSES.values())
    for proc in children:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    if signum:
        raise SystemExit(128 + signum)


def evaluation_cmd(manifest, model_id, root, smoke):
    cmd = [sys.executable, "-u", "-m", "evaluation.run_suite", "--manifest", str(manifest),
           "--model-id", model_id, "--output-root", str(root / "results"),
           "--batch-size", "16", "--feature-batch-size", "512", "--workers", "4", "--bsds-workers", "4"]
    return cmd + (["--smoke-test"] if smoke else ["--stages", "layer1,layer2,layer3"])


def parallel_evaluation(ids, slots, manifest, root, smoke):
    # Fixed per-worker queues keep each subprocess on one allocation GPU.
    queues = [ids[i::4] for i in range(4)]
    def worker(slot, group):
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = slot
        for mid in group:
            run_child(("eval_smoke_" if smoke else "evaluation_") + mid,
                      evaluation_cmd(manifest, mid, root, smoke), env, root)
    errors = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(worker, slot, group) for slot, group in zip(slots, queues)]
        for job in concurrent.futures.as_completed(jobs):
            try:
                job.result()
            except Exception as exc:
                errors.append(str(exc))
    if errors:
        raise RuntimeError("; ".join(errors))


def linear_cmd(manifest, mid, root, smoke):
    cmd = [sys.executable, "-u", "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=4",
           str(PACKAGE / "linprobe" / "train_imagenet_linear_probe_ddp.py"),
           "--manifest", str(manifest), "--model-id", mid, "--output-root", str(root / "results"),
           "--batch-size", "512", "--feature-accumulation-steps", "2", "--epochs", "90", "--auto-resume"]
    return cmd + (["--smoke-test"] if smoke else [])


def collect(root, ids):
    rows, missing = [], []
    for mid in ids:
        for stage in STAGES:
            path = root / "results" / mid / "evaluation" / stage / "completion.json"
            if not path.is_file():
                missing.append(str(path))
            else:
                if json.loads(path.read_text()).get("status") != "completed":
                    raise ValueError(f"Failed evaluation receipt: {path}")
                rows.append({"model_id": mid, "stage": stage, "receipt": str(path), "sha256": sha256(path)})
        path = root / "results" / mid / "online_linear_probe_90ep" / "completion.json"
        if not path.is_file():
            missing.append(str(path))
        else:
            result = json.loads(path.read_text())
            if result.get("status") != "completed" or result.get("epochs_completed") != 90:
                raise ValueError(f"Incomplete online probe: {mid}")
            rows.append({"model_id": mid, "stage": "online_linear_probe_90ep", "receipt": str(path), "sha256": sha256(path)})
    if missing:
        raise RuntimeError(f"Missing scientific completion receipts: {missing}")
    from evaluation.common import verify_stage_completion
    from linprobe.train_imagenet_linear_probe_ddp import verify_completion
    entries = {m["id"]: m for m in json.loads((root / "inputs" / "manifest.json").read_text())["models"]}
    for mid in ids:
        for stage in STAGES:
            if not verify_stage_completion(root / "results" / mid / "evaluation" / stage, entries[mid]):
                raise ValueError(f"Missing verified stage: {mid}/{stage}")
        verify_completion(entries[mid], root / "results" / mid / "online_linear_probe_90ep")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite-root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--smoke-only", action="store_true")
    args = ap.parse_args()
    root = args.suite_root.resolve()
    manifest = args.manifest or root / "inputs" / "manifest.json"
    if args.status:
        for name in ("completion.json", "failure.json", "progress.json", "startup.json"):
            path = root / name
            if path.exists():
                print(name, path.read_text())
        return
    check = check_inputs(root, manifest)
    write_json(root / ("local_preflight.json" if args.check_only else "runtime_preflight.json"), check)
    print(json.dumps({"event": "preflight_passed", **check}), flush=True)
    if args.check_only:
        return
    if os.environ.get("GMAE_ZENITH_JOB") != "1":
        raise RuntimeError("GPU execution requires the explicitly configured Zenith job entrypoint")
    lock = (root / "suite.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    old_failure = root / "failure.json"
    if old_failure.exists():
        archive = root / "failure_history"
        archive.mkdir(exist_ok=True)
        os.replace(old_failure, archive / f"failure_{time.time_ns()}.json")
    slots, gpu_info = gpu_slots()
    ids = check["model_ids"]
    signal.signal(signal.SIGTERM, stop_children)
    signal.signal(signal.SIGINT, stop_children)
    write_json(root / "startup.json", {"started_at": now(), "manifest_sha256": check["manifest_sha256"],
               "model_ids": ids, "gpus": gpu_info, "gpu_slots": slots, "execution_class": "standard", "nodes": 1})
    beat = threading.Thread(target=heartbeat, args=(root, check["manifest_sha256"]), daemon=True)
    beat.start()
    start = time.monotonic()
    terminal_status = "interrupted"
    try:
        parallel_evaluation(ids, slots, manifest, root, smoke=True)
        for mid in ids:
            run_child("linprobe_smoke_" + mid, linear_cmd(manifest, mid, root, True), os.environ.copy(), root)
        write_json(root / "smoke_completion.json", {"completed_at": now(), "models": ids, "manifest_sha256": check["manifest_sha256"]})
        if args.smoke_only:
            terminal_status = "smoke_completed"
            return
        parallel_evaluation(ids, slots, manifest, root, smoke=False)
        for mid in ids:
            run_child("linprobe_" + mid, linear_cmd(manifest, mid, root, False), os.environ.copy(), root)
        results = collect(root, ids)
        write_json(root / "completion.json", {"status": "completed", "completed_at": now(), "model_count": 7,
                   "online_head_count": 35, "pretraining_status": "partial", "elapsed_seconds": time.monotonic()-start,
                   "manifest_sha256": check["manifest_sha256"], "results": results})
        terminal_status = "completed"
    except BaseException as exc:
        terminal_status = "interrupted" if isinstance(exc, (SystemExit, KeyboardInterrupt)) else "failed"
        write_json(root / "failure.json", {"status": "failed", "time": now(), "error": str(exc), "traceback": traceback.format_exc()})
        raise
    finally:
        stop_children()
        beat.join(timeout=5)
        write_json(root / "progress.json", {"status": terminal_status, "updated_at": now(),
                   "manifest_sha256": check["manifest_sha256"], "active_processes": {}})
        lock.close()


if __name__ == "__main__":
    main()
