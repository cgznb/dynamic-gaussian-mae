#!/usr/bin/env python3
"""CPU unit tests and 2-rank DDP + auto-resume checks for Count-only + Camera ImageNet GMAE."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from PIL import Image
import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.imagenet_count_only_camera_gmae import (
    CAMERA_VARIANTS,
    build_imagenet_count_only_camera_model,
)
from training.train_imagenet_count_only_camera_ddp import count_objective


def make_dummy_rasterizer():
    """Differentiable CPU rasterizer mimicking orthographic Gaussian splatting."""

    def rasterize(
        means,
        quats,
        scales,
        opacities,
        colors,
        viewmat,
        Ks,
        width,
        height,
        **kwargs,
    ):
        # Differentiably depend on means, quats, scales, opacities, colors
        n = means.shape[0]
        if n == 0:
            rgb = torch.ones((1, height, width, 3), dtype=means.dtype, device=means.device)
            alpha = torch.zeros((1, height, width, 1), dtype=means.dtype, device=means.device)
            return rgb, alpha, {}
        w = (
            opacities[:, None]
            * (1.0 + 0.1 * scales.mean(dim=-1, keepdim=True))
            * (1.0 + 0.05 * means[:, :2].mean(dim=-1, keepdim=True))
            * (1.0 + 0.01 * quats.mean(dim=-1, keepdim=True))
        )
        # Spatially varying grid based on Gaussian x,y so translations/zooms have rich grads
        ys = torch.linspace(-1.0, 1.0, height, device=means.device, dtype=means.dtype)
        xs = torch.linspace(-1.0, 1.0, width, device=means.device, dtype=means.dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")  # [H, W]
        mean_x = means[:, 0].mean()
        mean_y = means[:, 1].mean()
        mean_z = means[:, 2].mean()
        mean_s = scales.mean()
        base_color = (w * colors).mean(dim=0)  # [3]
        spatial = torch.sigmoid(
            (xx - mean_x) * (1.0 + mean_s) + (yy - mean_y) * (1.0 + mean_z)
        )
        rgb = (
            base_color[None, None, :] * 0.5 + spatial[..., None] * 0.5
        ).unsqueeze(0)
        alpha = torch.ones((1, height, width, 1), dtype=means.dtype, device=means.device)
        return rgb, alpha, {}

    return rasterize


def small_model_cfg(max_gaussians: int = 16) -> dict:
    return dict(
        image_size=(32, 32),
        patch_size=8,
        encoder_dim=48,
        encoder_depth=2,
        encoder_heads=4,
        encoder_dim_head=12,
        decoder_dim=32,
        decoder_depth=2,
        decoder_heads=4,
        decoder_dim_head=8,
        masking_ratio=0.75,
        max_gaussians=max_gaussians,
        initial_expected_count=8.0,
        intensity_grid=(4, 4),
        reader_heads=4,
        fourier_bands=2,
        rasterizer_fn=make_dummy_rasterizer(),
    )


def small_camera_cfg() -> dict:
    return dict(
        camera_dim=24,
        camera_heads=4,
        camera_reader_depth=1,
        camera_trunk_depth=2,
        camera_iterations=2,
        camera_mlp_ratio=2.0,
        camera_layer_scale_init=0.01,
        camera_dropout=0.0,
    )


def test_sdpa_padding_isolation_and_equivalence():
    torch.manual_seed(0)
    cfg = small_model_cfg(max_gaussians=16)
    model = build_imagenet_count_only_camera_model("fixed", cfg, init_seed=44)
    model.eval()
    bsz, n_vis, slots = 3, 4, 10
    counts = torch.tensor([2, 6, 10], dtype=torch.long)
    active = torch.arange(slots)[None] < counts[:, None]
    key_mask = torch.cat((torch.ones((bsz, n_vis), dtype=torch.bool), active), dim=1)

    tokens_a = torch.randn(bsz, n_vis + slots, cfg["decoder_dim"])
    tokens_b = tokens_a.clone()
    # Corrupt all inactive padding slots with huge values
    inactive_full = ~key_mask
    tokens_b[inactive_full] = 1234.5

    out_a = model.decoder(tokens_a, key_mask=key_mask)
    out_b = model.decoder(tokens_b, key_mask=key_mask)

    # Active positions (visible + active Gaussians) must be IDENTICAL!
    diff = (out_a[key_mask] - out_b[key_mask]).abs().max().item()
    assert diff < 1e-5, f"Padding contaminated active tokens: max_diff={diff}"

    # Check exact numerical match against manual masked attention
    x = tokens_a.clone()
    for attn, ff in model.decoder.layers:
        xn = attn.norm(x)
        q, k, v = attn.to_qkv(xn).chunk(3, dim=-1)
        q = q.reshape(bsz, n_vis + slots, attn.heads, attn.dim_head).transpose(1, 2)
        k = k.reshape(bsz, n_vis + slots, attn.heads, attn.dim_head).transpose(1, 2)
        v = v.reshape(bsz, n_vis + slots, attn.heads, attn.dim_head).transpose(1, 2)
        logits = torch.matmul(q, k.transpose(-1, -2)) * (attn.dim_head ** -0.5)
        logits = logits.masked_fill(~key_mask[:, None, None, :], float("-inf"))
        w = torch.softmax(logits, dim=-1)
        manual_out = torch.matmul(w, v).transpose(1, 2).reshape(bsz, n_vis + slots, -1)
        x = x + attn.to_out(manual_out)
        x = x + ff(x)
    manual_final = model.decoder.norm(x)
    eq_diff = (out_a[key_mask] - manual_final[key_mask]).abs().max().item()
    assert eq_diff < 1e-5, f"SDPA masked attn diverged from manual: max_diff={eq_diff}"
    print(f"[PASS] SDPA padding isolation (diff={diff:.2e}) & manual equivalence (diff={eq_diff:.2e})")


def test_matched_init_and_step0_loss():
    cfg16 = small_model_cfg(max_gaussians=16)
    cfg32 = small_model_cfg(max_gaussians=32)
    cam_cfg = small_camera_cfg()

    models = {
        v: build_imagenet_count_only_camera_model(v, cfg16, cam_cfg, init_seed=44)
        for v in CAMERA_VARIANTS
    }
    m_fixed32 = build_imagenet_count_only_camera_model("fixed", cfg32, cam_cfg, init_seed=44)

    # Prefix gaussian_tokens[:16] must match bit-for-bit across capacities
    assert torch.equal(models["fixed"].gaussian_tokens, m_fixed32.gaussian_tokens[:16])
    assert torch.equal(models["fixed"].encoder.norm.weight, models["camera_head"].encoder.norm.weight)
    assert torch.equal(models["fixed"].intensity_head[0].weight, models["camera_token"].intensity_head[0].weight)

    torch.manual_seed(7)
    imgs = torch.rand(4, 3, 32, 32)
    perms = torch.stack([torch.randperm(16) for _ in range(4)], dim=0)
    forced = torch.tensor([4, 7, 10, 12], dtype=torch.long)

    losses = {}
    for v, m in models.items():
        m.eval()
        loss, aux = m(
            imgs,
            focal_length=150.0,
            scale_factor=1.0,
            loss_target="masked",
            rand_perm=perms,
            forced_counts=forced,
            return_aux=True,
        )
        losses[v] = float(loss.item())
        assert torch.allclose(aux["camera"][:, 0], torch.full((4,), 150.0), atol=1e-5)
    assert abs(losses["fixed"] - losses["camera_head"]) < 1e-6
    assert abs(losses["fixed"] - losses["camera_token"]) < 1e-6
    print(f"[PASS] Matched trunk/prefix init & step-0 loss match ({losses['fixed']:.8f})")


def test_gradients_and_edge_cases():
    cfg = small_model_cfg(max_gaussians=16)
    cam_cfg = small_camera_cfg()
    torch.manual_seed(11)
    imgs = torch.rand(4, 3, 32, 32)
    baseline = {"value": 0.0, "updates": 0}

    for v in CAMERA_VARIANTS:
        m = build_imagenet_count_only_camera_model(v, cfg, cam_cfg, init_seed=44)
        m.train()
        _, aux = m(
            imgs,
            focal_length=150.0,
            scale_factor=1.0,
            loss_target="masked",
            count_mode="sample",
            return_aux=True,
        )
        obj, diag = count_objective(
            aux, count_cost=0.003, reference_budget=8.0, baseline_state=baseline
        )
        obj.backward()

        missing = [n for n, p in m.named_parameters() if p.requires_grad and p.grad is None]
        assert not missing, f"{v} has None grads: {missing[:5]}"
        assert m.intensity_head[-1].bias.grad.abs().item() > 0.0
        if v != "fixed":
            cam_grad = m.camera_pose_head.camera_branch[-1].weight.grad.abs().sum().item()
            assert cam_grad > 0.0, f"{v} camera head got zero grad"

        # Verify zero-count edge case & masking_ratio=0.0 full-image inference
        m.zero_grad(set_to_none=True)
        _, aux0 = m(
            imgs,
            masking_ratio=0.0,
            forced_counts=torch.zeros(4, dtype=torch.long),
            return_aux=True,
        )
        obj0, _ = count_objective(
            aux0, count_cost=0.003, reference_budget=8.0, baseline_state=baseline
        )
        obj0.backward()
        assert torch.isfinite(obj0)
    print("[PASS] All 3 variants: non-None grads, camera grads, masking_ratio=0.0, forced_counts=0")


def test_ddp_2rank_and_resume():
    tmp_root = Path(tempfile.mkdtemp(prefix="gmae_cnt_cam_ddp_", dir="/personal_fast_storage/GMAE/.cache"))
    try:
        data_root = tmp_root / "fake_in1k"
        for split, n_imgs in (("train", 16), ("val", 8)):
            for c in range(2):
                cdir = data_root / split / f"n0000000{c}"
                cdir.mkdir(parents=True, exist_ok=True)
                for i in range(n_imgs // 2):
                    arr = torch.randint(0, 256, (32, 32, 3), dtype=torch.uint8).numpy()
                    Image.fromarray(arr).save(cdir / f"img_{i:03d}.JPEG")

        outdir = tmp_root / "run_camera_head"
        torchrun = str(Path(sys.executable).parent / "torchrun")
        trainer = str(PKG_ROOT / "training" / "train_imagenet_count_only_camera_ddp.py")
        common = [
            torchrun,
            "--standalone",
            "--nnodes=1",
            "--nproc_per_node=2",
            trainer,
            "--variant", "camera_head",
            "--data-root", str(data_root),
            "--outdir", str(outdir),
            "--no-strict-imagenet1k",
            "--device", "cpu",
            "--backend", "gloo",
            "--precision", "fp32",
            "--image-size", "32",
            "--patch-size", "8",
            "--encoder-dim", "48",
            "--encoder-depth", "2",
            "--encoder-heads", "4",
            "--encoder-dim-head", "12",
            "--decoder-dim", "32",
            "--decoder-depth", "2",
            "--decoder-heads", "4",
            "--decoder-dim-head", "8",
            "--max-gaussians", "16",
            "--initial-expected-count", "8",
            "--reference-budget", "8",
            "--count-cost", "0.003",
            "--intensity-grid", "4", "4",
            "--reader-heads", "4",
            "--fourier-bands", "2",
            "--camera-dim", "24",
            "--camera-heads", "4",
            "--camera-trunk-depth", "2",
            "--camera-iterations", "2",
            "--per-gpu-batch-size", "2",
            "--grad-accum-steps", "2",
            "--expected-world-size", "2",
            "--expected-effective-batch-size", "8",
            "--epochs", "2",
            "--warmup-epochs", "1",
            "--workers", "0",
            "--threads", "1",
            "--val-samples", "8",
            "--log-every-steps", "1",
            "--vis-samples", "0",
        ]
        # Patch rasterizer via env? No—on CPU without gsplat CUDA we run check-only + verify
        # import & CPU check-only, and for 2-rank torchrun we use a tiny sitecustomize or wrapper
        wrapper = tmp_root / "run_ddp_with_dummy_rast.py"
        wrapper.write_text(
            f"""
import sys
sys.path.insert(0, {str(PKG_ROOT)!r})
import src.imagenet_count_only_camera_gmae as mod
from tests.model_and_ddp_checks import make_dummy_rasterizer
mod._default_gsplat_rasterizer = make_dummy_rasterizer
from training.train_imagenet_count_only_camera_ddp import main
raise SystemExit(main())
"""
        )
        cmd1 = [torchrun, "--standalone", "--nnodes=1", "--nproc_per_node=2", str(wrapper)] + common[5:] + ["--max-steps", "2"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        r1 = subprocess.run(cmd1, env=env, capture_output=True, text=True)
        assert r1.returncode == 0, f"DDP run1 failed:\n{r1.stdout}\n{r1.stderr}"
        assert (outdir / "last.pt").is_file()
        assert (outdir / "completion.json").is_file()
        comp1 = json.loads((outdir / "completion.json").read_text())
        assert comp1["step"] == 2 and comp1["stop_reason"] == "max_steps_reached"

        # Auto-resume to full 2 epochs (4 steps)
        (outdir / "completion.json").unlink()
        cmd2 = [torchrun, "--standalone", "--nnodes=1", "--nproc_per_node=2", str(wrapper)] + common[5:] + ["--auto-resume"]
        r2 = subprocess.run(cmd2, env=env, capture_output=True, text=True)
        assert r2.returncode == 0, f"DDP resume failed:\n{r2.stdout}\n{r2.stderr}"
        comp2 = json.loads((outdir / "completion.json").read_text())
        assert comp2["full_epochs_completed"] == 2 and comp2["step"] == 4
        assert comp2["last_validation"]["generated_count_mean"] > 0
        print("[PASS] 2-rank torchrun DDP + grad_accum=2 + --auto-resume verified end-to-end")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    test_sdpa_padding_isolation_and_equivalence()
    test_matched_init_and_step0_loss()
    test_gradients_and_edge_cases()
    test_ddp_2rank_and_resume()
    print("ALL CPU & 2-RANK DDP CHECKS PASSED")
