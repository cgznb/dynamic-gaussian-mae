"""Exercise the real B2 trainer, saved PE2 evaluator entrypoint and auto-resume."""

import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image
import pytest
import torch


@pytest.fixture
def single_cuda_process(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("The trainer round trip uses CUDA gsplat")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.delenv(key, raising=False)
    threads = torch.get_num_threads()
    precision = torch.get_float32_matmul_precision()
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    try:
        with torch.cuda.device(0), torch.random.fork_rng(devices=[0]):
            torch.cuda.reset_peak_memory_stats()
            yield
    finally:
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_num_threads(threads)
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
        torch.set_float32_matmul_precision(precision)
        torch.cuda.empty_cache()


@torch.no_grad()
def _check_downstream(run, checkpoint):
    # Load the actual snapshotted factory as an independent file, as PE2 evaluators do.
    spec = importlib.util.spec_from_file_location("_roundtrip_pe2", run / "source/src/paper_exact_gmae.py")
    pe2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pe2)
    config = checkpoint["config"]
    model = pe2.build_paper_exact_gmae_model(
        checkpoint["variant"], config["model_config"], config["camera_config"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    # Both rotation rows start at zero and receive gradients through gsplat.
    weights = model.cam_head.delta_head[-1].weight
    assert weights.shape[0] == 5 and torch.isfinite(weights).all()
    assert (weights[3:5].abs().sum(1) > 0).all()
    x = torch.rand(2, 3, 224, 224)
    tokens, _, masked, visible = model.encode_visible(x, masking_ratio=0.0)
    assert masked.shape == (2, 0) and visible.shape == (2, 196)
    assert tokens.shape == (2, 197, 48)
    cls, mean = tokens[:, 0], tokens[:, 1:].mean(1)
    assert cls.shape == mean.shape == (2, 48)
    assert torch.isfinite(cls).all() and torch.isfinite(mean).all()


def _training_case(tmp_path, epochs):
    data, run = tmp_path / "synthetic", tmp_path / "run"
    rng = np.random.default_rng(20261212)
    for split, count in (("train", 4), ("val", 2)):
        folder = data / split / "class0"
        folder.mkdir(parents=True)
        for i in range(count):
            pixels = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(folder / f"{i}.png")

    args = [
        "--preset", "B2", "--camera-dof-mode", "fov_pp_rot2", "--device", "cuda",
        "--data-root", str(data), "--outdir", str(run), "--no-strict-imagenet1k",
        "--train-limit", "4", "--epochs", str(epochs), "--warmup-epochs", "0",
        "--per-gpu-batch-size", "2", "--grad-accum-steps", "1", "--workers", "0", "--threads", "2",
        "--val-samples", "2", "--val-batch-size", "2", "--cf-eval-samples", "2", "--vis-samples", "0",
        "--lr-scaling", "none", "--min-lr", "1e-5", "--log-every-steps", "1",
        "--encoder-dim", "48", "--encoder-heads", "3", "--encoder-dim-head", "16",
        "--decoder-dim", "32", "--decoder-heads", "4", "--decoder-dim-head", "8",
        "--camera-dim", "24", "--camera-heads", "3",
    ]
    return args, run


def test_b2_rot2_training_roundtrip(tmp_path, single_cuda_process):
    from training import train_cam_decouple_ddp as trainer

    args, run = _training_case(tmp_path, epochs=1)
    assert trainer.main(args) == 0
    completion = json.loads((run / "completion.json").read_text())
    assert completion["status"] == "completed" and completion["execution_kind"] == "bounded_training_probe"
    assert completion["step"] == 2 and completion["full_epochs_completed"] == 1
    assert completion["last_validation"]["cf_samples"] == 2
    with (run / "metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["kind"], int(r["step"])) for r in rows] == [("train", 1), ("train", 2), ("val", 2)]
    for row in rows[:2]:
        assert float(row["lr"]) > 0
        for key in ("loss", "xview_mse", "equiv_1", "equiv_2", "equiv_3", "cam_sigreg_loss", "canonical_loss"):
            assert math.isfinite(float(row["train_" + key]))
    assert float(rows[0]["train_cam_sched_prob"]) == pytest.approx(0.8)
    assert [float(row["train_xview_loss_weight"]) for row in rows[:2]] == pytest.approx([0.0, 0.005])
    for key in ("selection_mse", "dual_logf_mae", "dual_shift_mae_px", "cam_sigreg", "cf_delta_mse"):
        assert math.isfinite(float(rows[-1]["val_" + key]))

    last = run / "last.pt"
    digest = hashlib.sha256(last.read_bytes()).hexdigest()
    assert digest == completion["checkpoint_sha256"] and (run / "best.pt").is_file()
    checkpoint = torch.load(last, map_location="cpu", weights_only=False)
    assert checkpoint["variant"] == "B2" and checkpoint["config"]["camera_dof_mode"] == "fov_pp_rot2"
    assert checkpoint["config"]["xview_warmup_epochs"] == 10
    assert checkpoint["config"]["camera_max_shift"] == 1.5
    assert checkpoint["step"] == checkpoint["lr_schedule"]["completed_steps"] == 2
    _check_downstream(run, checkpoint)

    original_events = (run / "events.jsonl").read_bytes()
    assert trainer.main([*args, "--auto-resume"]) == 0
    assert hashlib.sha256(last.read_bytes()).hexdigest() == digest
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    assert [e["step"] for e in events if e["event"] == "train"] == [1, 2]
    assert (run / "events.jsonl").read_bytes() == original_events
    print(f"B2 rot2 trainer steps=2 checkpoint={digest} "
          f"peak_allocated_MiB={torch.cuda.max_memory_allocated() / 2**20:.2f} "
          f"peak_reserved_MiB={torch.cuda.max_memory_reserved() / 2**20:.2f}")


def test_b2_max_steps_resume_at_epoch_boundary(tmp_path, single_cuda_process):
    from training import train_cam_decouple_ddp as trainer

    args, run = _training_case(tmp_path, epochs=2)
    assert trainer.main([*args, "--max-steps", "2"]) == 0
    checkpoint = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    assert (checkpoint["epoch"], checkpoint["next_micro_batch"], checkpoint["step"]) == (1, 0, 2)
    schedule = checkpoint["lr_schedule"]
    assert schedule["total_steps"] == 4 and schedule["completed_steps"] == 2
    assert schedule["next_lr"] > schedule["min_lr"]

    assert trainer.main([*args, "--auto-resume"]) == 0
    completion = json.loads((run / "completion.json").read_text())
    assert completion["step"] == 4 and completion["full_epochs_completed"] == 2
    with (run / "metrics.csv").open(newline="") as stream:
        train = [row for row in csv.DictReader(stream) if row["kind"] == "train"]
    assert [int(row["step"]) for row in train] == [1, 2, 3, 4]
    assert float(train[2]["lr"]) == pytest.approx(schedule["next_lr"])
    assert [float(row["train_xview_loss_weight"]) for row in train] == pytest.approx([0, 0.005, 0.01, 0.015])
