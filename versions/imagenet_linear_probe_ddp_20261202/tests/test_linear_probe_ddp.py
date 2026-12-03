#!/usr/bin/env python3
"""Unit & 2-rank CPU DDP verification tests for 8-GPU Online Linear Probing."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from PIL import Image
import torch
import torch.nn.functional as F

PKG_ROOT = Path(__file__).resolve().parent.parent
PRETRAIN_PKG_ROOT = Path("/personal_fast_storage/GMAE/versions/imagenet_camera_ddp_20261130")
for p in (PKG_ROOT, PRETRAIN_PKG_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src.imagenet_camera_gmae import build_imagenet_camera_model
from linprobe.train_imagenet_linear_probe_ddp import (
    GlobalBatchNorm1d,
    LARS,
    MultiHeadLinearProbe,
    build_head_optimizers,
    build_head_specs,
    build_linprobe_train_transform,
    compute_cosine_lr,
    extract_frozen_features,
)


def _tiny_model_config() -> dict:
    return {
        "image_size": 32,
        "patch_size": 16,
        "encoder_dim": 32,
        "encoder_depth": 2,
        "encoder_heads": 4,
        "encoder_dim_head": 8,
        "decoder_dim": 32,
        "decoder_depth": 1,
        "decoder_heads": 4,
        "decoder_dim_head": 8,
        "num_gaussians": 16,
        "masking_ratio": 0.75,
        "pool": "cls",
    }


def test_lars_and_schedule() -> None:
    # Verify LARS scales 2D weights by trust_coefficient * ||p|| / ||g|| and skips 1D biases
    w = torch.nn.Parameter(torch.full((4, 8), 2.0))
    b = torch.nn.Parameter(torch.zeros(4))
    w.grad = torch.full((4, 8), 10.0)
    b.grad = torch.full((4,), 10.0)
    opt = LARS([w, b], lr=1.0, weight_decay=0.0, momentum=0.9, trust_coefficient=0.001)
    w_before = w.detach().clone()
    opt.step()
    # ||w|| / ||g|| = 2 / 10 = 0.2 -> q = 0.001 * 0.2 = 0.0002 -> dp = 0.002 -> w_new = 2.0 - 0.002
    assert torch.allclose(w.detach(), w_before - 0.002, atol=1e-6), f"Unexpected LARS weight update: {w}"
    # 1D bias is not LARS-scaled: b_new = 0 - 1.0 * 10.0 = -10.0
    assert torch.allclose(b.detach(), torch.full((4,), -10.0), atol=1e-6), f"Unexpected LARS bias update: {b}"

    # Verify cosine warmup schedule
    lr0 = compute_cosine_lr(0, total_steps=90, warmup_steps=10, peak_lr=1.6)
    lr9 = compute_cosine_lr(9, total_steps=90, warmup_steps=10, peak_lr=1.6)
    lr50 = compute_cosine_lr(50, total_steps=90, warmup_steps=10, peak_lr=1.6)
    lr90 = compute_cosine_lr(90, total_steps=90, warmup_steps=10, peak_lr=1.6)
    assert abs(lr0 - 0.16) < 1e-6
    assert abs(lr9 - 1.6) < 1e-6
    assert abs(lr50 - 0.8) < 1e-6
    assert abs(lr90 - 0.0) < 1e-6


def test_global_bn_matches_pytorch_bn() -> None:
    torch.manual_seed(7)
    gbn = GlobalBatchNorm1d(16, eps=1e-6, momentum=0.1)
    ref = torch.nn.BatchNorm1d(16, eps=1e-6, momentum=0.1, affine=False)
    for _ in range(5):
        x = torch.randn(32, 16) * 3.0 + 1.5
        y_g = gbn(x)
        y_r = ref(x)
        assert torch.allclose(y_g, y_r, atol=1e-5), "Train GlobalBatchNorm1d mismatch vs PyTorch BN1d"
    assert torch.allclose(gbn.running_mean, ref.running_mean, atol=1e-5)
    assert torch.allclose(gbn.running_var, ref.running_var, atol=1e-5)
    gbn.eval()
    ref.eval()
    x_eval = torch.randn(11, 16)
    assert torch.allclose(gbn(x_eval), ref(x_eval), atol=1e-5), "Eval GlobalBatchNorm1d mismatch"


def test_multihead_disjoint_gradients_and_transform() -> None:
    # Confirm transform outputs strictly [0, 1] RGB (no negative ImageNet-normalized values)
    tf = build_linprobe_train_transform(image_size=32)
    img = Image.new("RGB", (48, 48), color=(0, 128, 255))
    t = tf(img)
    assert t.shape == (3, 32, 32)
    assert float(t.min()) >= 0.0 and float(t.max()) <= 1.0

    # Confirm multi-head joint sum loss produces exact identical grads to individual head losses
    torch.manual_seed(11)
    specs = build_head_specs(encoder_dim=32)
    probe_joint = MultiHeadLinearProbe(specs, num_classes=10)
    probe_solo = MultiHeadLinearProbe(specs, num_classes=10)
    probe_solo.load_state_dict(probe_joint.state_dict())

    feats = {
        "mean": torch.randn(16, 32),
        "cls": torch.randn(16, 32),
        "mean_cls": torch.randn(16, 64),
    }
    targets = torch.randint(0, 10, (16,))

    tot, _, _ = probe_joint(feats, targets)
    assert tot is not None
    tot.backward()

    for spec in specs:
        logits = probe_solo.heads[spec.name](feats[spec.feature])
        loss = F.cross_entropy(logits, targets)
        loss.backward()
        assert torch.allclose(
            probe_joint.heads[spec.name].fc.weight.grad,
            probe_solo.heads[spec.name].fc.weight.grad,
            atol=1e-6,
        ), f"Gradient leakage detected in head {spec.name}"


def _make_synthetic_dataset(root: Path, num_classes: int = 8, train_per_cls: int = 8, val_per_cls: int = 3) -> None:
    for split, per_cls in (("train", train_per_cls), ("val", val_per_cls)):
        for c in range(num_classes):
            cdir = root / split / f"cls_{c:03d}"
            cdir.mkdir(parents=True, exist_ok=True)
            for i in range(per_cls):
                r = (c * 31 + i * 7) % 255
                g = (c * 57 + i * 13) % 255
                b = (c * 83 + i * 17) % 255
                Image.new("RGB", (40, 40), color=(r, g, b)).save(cdir / f"img_{i:02d}.png")


def test_2rank_cpu_ddp_and_auto_resume() -> None:
    with tempfile.TemporaryDirectory(prefix="gmae_lp_ddp_test_") as td:
        tmp = Path(td)
        data_root = tmp / "data"
        _make_synthetic_dataset(data_root, num_classes=8, train_per_cls=8, val_per_cls=3)
        # 64 train images, 24 val images across 8 classes

        ckpt_path = tmp / "tiny_camera_head_best.pt"
        mcfg = _tiny_model_config()
        model = build_imagenet_camera_model("camera_head", mcfg, None)
        orig_encoder_w = model.encoder.layers[0][0].to_qkv.weight.detach().clone()
        torch.save(
            {
                "epoch": 400,
                "step": 1000,
                "config": {"model_config": mcfg, "camera_config": None},
                "model": model.state_dict(),
            },
            ckpt_path,
        )

        suite_root = tmp / "suite"
        outdir = suite_root / "camera_head"
        index_cache = tmp / "index.json.gz"
        torchrun_bin = Path(sys.executable).parent / "torchrun"
        script_path = PKG_ROOT / "linprobe" / "train_imagenet_linear_probe_ddp.py"

        base_cmd = [
            str(torchrun_bin),
            "--standalone",
            "--nnodes=1",
            "--nproc_per_node=2",
            str(script_path),
            "--variant", "camera_head",
            "--checkpoint", str(ckpt_path),
            "--data-root", str(data_root),
            "--index-cache", str(index_cache),
            "--suite-root", str(suite_root),
            "--outdir", str(outdir),
            "--warmup-epochs", "1",
            "--per-gpu-batch-size", "8",
            "--grad-accum-steps", "1",
            "--val-batch-size", "5",
            "--expected-world-size", "2",
            "--expected-effective-batch-size", "16",
            "--num-classes", "8",
            "--precision", "fp32",
            "--workers", "0",
            "--threads", "2",
            "--seed", "44",
            "--no-strict-imagenet1k",
            "--backend", "gloo",
            "--auto-resume",
        ]

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ""

        # Phase 1: run 2 epochs
        r1 = subprocess.run(base_cmd + ["--epochs", "2"], env=env, capture_output=True, text=True)
        assert r1.returncode == 0, f"Phase 1 DDP failed:\nSTDOUT:\n{r1.stdout}\nSTDERR:\n{r1.stderr}"
        assert (outdir / "completion.json").is_file()
        c1 = json.loads((outdir / "completion.json").read_text())
        assert c1["epochs_completed"] == 2
        assert c1["final_val"]["lars_mean"]["val_samples"] == 24
        assert c1["final_val"]["lars_cls"]["val_samples"] == 24
        assert c1["final_val"]["adamw_mean"]["val_samples"] == 24

        # Simulate preemption after epoch 2 by deleting completion.json and extending to 4 epochs
        (outdir / "completion.json").unlink()
        r2 = subprocess.run(base_cmd + ["--epochs", "4"], env=env, capture_output=True, text=True)
        assert r2.returncode == 0, f"Phase 2 Resume DDP failed:\nSTDOUT:\n{r2.stdout}\nSTDERR:\n{r2.stderr}"
        assert "Resumed from" in r2.stdout, f"Expected auto-resume message in stdout:\n{r2.stdout}"
        c2 = json.loads((outdir / "completion.json").read_text())
        assert c2["epochs_completed"] == 4
        assert c2["global_step"] == 16  # 64 // 16 = 4 steps/epoch * 4 epochs

        # Confirm completion skip works cleanly
        r3 = subprocess.run(base_cmd + ["--epochs", "4"], env=env, capture_output=True, text=True)
        assert r3.returncode == 0
        assert "Already completed" in r3.stdout

        # Confirm suite_summary.json was written cleanly
        ss = json.loads((suite_root / "suite_summary.json").read_text())
        assert ss["variants"]["camera_head"]["status"] == "completed"
        assert ss["variants"]["camera_head"]["epochs_completed"] == 4

        # Confirm backbone weights untouched on disk
        ckpt_after = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        assert torch.equal(ckpt_after["model"]["encoder.layers.0.0.to_qkv.weight"], orig_encoder_w)


if __name__ == "__main__":
    test_lars_and_schedule()
    print("[PASS] test_lars_and_schedule")
    test_global_bn_matches_pytorch_bn()
    print("[PASS] test_global_bn_matches_pytorch_bn")
    test_multihead_disjoint_gradients_and_transform()
    print("[PASS] test_multihead_disjoint_gradients_and_transform")
    test_2rank_cpu_ddp_and_auto_resume()
    print("[PASS] test_2rank_cpu_ddp_and_auto_resume")
    print("ALL LINEAR PROBE DDP TESTS PASSED!")
