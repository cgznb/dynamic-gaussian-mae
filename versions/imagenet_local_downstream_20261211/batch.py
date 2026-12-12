"""Serial local downstream queue for the matched ImageNet GMAE experiments."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from evaluation.common import read_model_entry, sha256_file, utc_now, verify_stage_completion, write_json

BASE = Path("/projects/xts0030/public/cxx/gaussian_mae")
ROOT = BASE / "evals/imagenet_local_downstream_20261211"
ANCHOR = BASE / "evals/imagenet_pe2_anchors_and_s1fix_s3hard_20261210"
DECISION = BASE / "evals/imagenet_ep100_decision_20261210"
CAM = BASE / "runs/imagenet1k_vitb_pe2_cam_symbreak_20261203"
LEWM = BASE / "runs/imagenet1k_vitb_pe2_lewm_3d_20261209/lewm3d_s1_fix"
TOKEN_RUN = LEWM / "camera_token_seed44"
FIXED = "s1fix_fixed_200ep"
TOKEN = "s1fix_token_100ep"
WTOKEN = "lewm_token_100ep"
HEAD = "lewm_head_100ep"
S12 = "s1fix_s2_head_100ep"
S2 = "s2_head_200ep"
PLAN = [
    (FIXED, "features,knn"), (FIXED, "classification"), (FIXED, "voc21"), ("pe2_fixed_200ep", "voc21"),
    (HEAD, "geometry"), (HEAD, "voc21"), (HEAD, "classification"), (HEAD, "five_arm_comparison"),
    (TOKEN, "features,knn"), (TOKEN, "classification"), (TOKEN, "geometry"),
    (S12, "classification"), (S12, "geometry"), (S2, "features"), (S2, "classification"),
    (WTOKEN, "features,knn"), (WTOKEN, "classification"), (WTOKEN, "geometry"),
]


def read(path):
    return json.loads(path.read_text())


def final_model(name, run, epoch):
    info = read(run / "completion.json")
    if (info["status"], info["full_epochs_completed"], info["step"]) != ("completed", epoch, 312 * epoch):
        raise ValueError(f"Wrong completion for {name}")
    return dict(id=name, family="symbreak", variant=info["variant"], checkpoint=info["checkpoint"],
                checkpoint_sha256=info["checkpoint_sha256"], checkpoint_epoch=epoch, checkpoint_step=312 * epoch,
                run_dir=str(run), source_root=str(run / "source"), source_sha256=info["source_sha256"],
                checkpoint_selection=dict(policy="exact_epoch_final", epoch=epoch))


def snapshot(name, run, epoch):
    ckpt = run / "checkpoints" / f"epoch_{epoch:04d}.pt"
    cfg = read(run / "config.json")
    return dict(id=name, family="symbreak", variant=cfg["variant"], checkpoint=str(ckpt),
                checkpoint_sha256=sha256_file(ckpt), checkpoint_epoch=epoch, checkpoint_step=312 * epoch,
                run_dir=str(run), source_root=str(run / "source"), source_sha256=cfg["source_sha256"],
                checkpoint_selection=dict(policy="exact_epoch_snapshot", epoch=epoch))


def prepare():
    if (ROOT / "manifest.json").is_file():
        return
    orig = read(DECISION / "manifest.json")
    anchors = read(ANCHOR / "manifest.json")["models"]
    entries = [m for m in anchors if m["checkpoint_epoch"] == 200]
    entries.extend([
        final_model(FIXED, BASE / "continuations/imagenet_s1fix_fixed_ep100_to_ep200_20261210/training", 200),
        final_model(HEAD, LEWM / "camera_head_seed44", 100),
        final_model(TOKEN, CAM / "s1_fix_shared_detach_w01/camera_token_seed44", 100),
        final_model(S12, CAM / "s1_fix_shared_detach_w01_s2_hybrid/camera_head_seed44", 100),
        snapshot(S2, CAM / "s2_weak_sup_hybrid_fullra/camera_head_seed44", 200)])
    reused = []
    for m in entries[:2]:
        path = ANCHOR / "results" / m["id"] / "evaluation"
        for rel in ("knn", "cached_probe/mean_cls_full_blr0.1"):
            if not verify_stage_completion(path / rel, m):
                raise RuntimeError(f"Missing matching baseline: {path / rel}")
            reused.append(str(path / rel / "completion.json"))
    manifest = {k: orig[k] for k in ("protocol_version","data_root","index_cache","voc_root","crop_csv","crop_sha256")}
    manifest.update(models=entries, created_at=utc_now(), plan=PLAN, reused_baseline_receipts=reused,
                    queued_exact_e100=dict(id=WTOKEN, run_dir=str(TOKEN_RUN), checkpoint_step=31200))
    write_json(ROOT / "manifest.json", manifest)


def wait_token():
    path = ROOT / "token_manifest.json"
    if path.is_file():
        return path
    while True:
        final = TOKEN_RUN / "completion.json"
        snap = TOKEN_RUN / "checkpoints/epoch_0100.pt"
        if final.is_file() and read(final)["full_epochs_completed"] == 100:
            entry = final_model(WTOKEN, TOKEN_RUN, 100)
        elif snap.is_file():
            entry = snapshot(WTOKEN, TOKEN_RUN, 100)
        else:
            if final.is_file():
                raise RuntimeError("LeWM Token finished without its epoch-100 checkpoint")
            write_json(ROOT / "status.json", dict(pid=os.getpid(), utc=utc_now(), status="waiting_exact_e100",
                       model=WTOKEN, training_progress=read(TOKEN_RUN / "progress.json")))
            time.sleep(120)
            continue
        write_json(path, {"models": [entry]})
        return path


def worker(model, stage, manifest):
    from downstream import evaluate
    evaluate(model, stage, manifest)


def drive():
    prepare()
    pid = os.getpid()
    write_json(ROOT / "startup.json", dict(utc=utc_now(), pid=pid, host=socket.gethostname(),
               gpu=os.environ["CUDA_VISIBLE_DEVICES"], stages=len(PLAN)))
    for model, stage in PLAN:
        manifest = wait_token() if model == WTOKEN else ROOT / "manifest.json"
        entry = read_model_entry(manifest, model)
        env = dict(os.environ, PYTHONPATH=entry["source_root"] + os.pathsep + os.environ["PYTHONPATH"])
        if stage in {"features", "features,knn"}:
            args = [sys.executable, "-u", "-m", "evaluation.run_suite", "--manifest", str(manifest),
                    "--model-id", model, "--output-root", str(ROOT / "results"), "--stages", stage,
                    "--workers", "6", "--threads", "6", "--device", "cuda:0"]
        else:
            args = [sys.executable, "-u", __file__, "--worker", model, stage, str(manifest)]
        record = dict(status="running", utc=utc_now(), model=model, stage=stage, pid=pid, checkpoint=entry["checkpoint_sha256"])
        print(json.dumps(record), flush=True)
        write_json(ROOT / "status.json", record)
        with (ROOT / "logs" / f"{model}.log").open("a",buffering=1) as out:
            proc = subprocess.run(args, stdout=out, stderr=subprocess.STDOUT, env=env)
        if proc.returncode:
            write_json(ROOT / "status.json", dict(record, status="failed", exit_code=proc.returncode, utc=utc_now()))
            raise RuntimeError(f"{model} {stage} failed, see logs")
        print(f"{utc_now()} finished {model} {stage}", flush=True)
    report = dict(status="completed", stages=PLAN, utc=utc_now())
    write_json(ROOT / "completion.json", report)
    write_json(ROOT / "status.json", report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", nargs=3)
    args = ap.parse_args()
    if args.worker:
        model, stage, manifest = args.worker
        worker(model, stage, Path(manifest))
    else:
        drive()
