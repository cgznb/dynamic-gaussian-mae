#!/usr/bin/env python3
"""CPU & multi-process DDP checks for ImageNet ViT-Base Camera GMAE."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

from PIL import Image
import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.imagenet_camera_gmae import CAMERA_VARIANTS, build_imagenet_camera_model


def surrogate_rasterizer(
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
    """Differentiable CPU rasterizer exercising means, scales, colors, opacities & viewmat."""
    dtype = means.dtype
    device = means.device
    ys = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype)
    xs = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")

    zoom = viewmat[0, 0, 0]
    cam_tx = viewmat[0, 0, 3]
    cam_ty = viewmat[0, 1, 3]
    proj_x = zoom * means[:, 0] + cam_tx
    proj_y = zoom * means[:, 1] + cam_ty
    quat_term = (quats.square().sum(dim=-1, keepdim=True) * 0.0)  # keep graph connected
    sx = scales[:, 0].clamp_min(0.05)
    sy = scales[:, 1].clamp_min(0.05) + scales[:, 2] * 0.01 + means[:, 2].abs() * 0.01

    dx2 = (grid_x.unsqueeze(0) - proj_x[:, None, None]).square() / sx[:, None, None].square()
    dy2 = (grid_y.unsqueeze(0) - proj_y[:, None, None]).square() / sy[:, None, None].square()
    weights = torch.exp(-0.5 * (dx2 + dy2)) * opacities[:, None, None]
    weights = weights + quat_term[:, :, None]

    alpha = weights.sum(dim=0, keepdim=True).clamp(0.0, 1.0)  # [1, H, W]
    rgb = torch.einsum("nhw,nc->hwc", weights, colors)
    bg = 1.0 - alpha.permute(1, 2, 0)
    rendered = (rgb + bg).clamp(0.0, 1.0).unsqueeze(0)  # [1, H, W, 3]
    return rendered, alpha.unsqueeze(-1), {}


def test_masked_mse_and_matched_variants() -> None:
    small_cfg = dict(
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
        num_gaussians=12,
        masking_ratio=0.75,
        rasterizer_fn=surrogate_rasterizer,
    )
    cam_cfg = dict(
        camera_dim=24,
        camera_heads=4,
        camera_reader_depth=1,
        camera_trunk_depth=2,
        camera_iterations=2,
        camera_mlp_ratio=2.0,
        camera_layer_scale_init=0.01,
        camera_dropout=0.0,
    )

    models = {
        v: build_imagenet_camera_model(v, small_cfg, cam_cfg, init_seed=44)
        for v in CAMERA_VARIANTS
    }

    # 1. Verify shared GMAE trunk weights match identically across all 3 variants.
    fixed_sd = models["fixed"].state_dict()
    for variant in ("camera_head", "camera_token"):
        other_sd = models[variant].state_dict()
        for key, tensor in fixed_sd.items():
            assert torch.equal(tensor, other_sd[key]), f"Mismatch on {variant}:{key}"

    # 2. Verify exact step-0 equivalence & exact masked-pixel MSE math.
    torch.manual_seed(77)
    imgs = torch.rand(3, 3, 32, 32)
    perms = torch.stack([torch.randperm(16) for _ in range(3)], dim=0)

    step0_losses = {}
    for variant, model in models.items():
        model.train()
        loss, pred_imgs, _, _, pixel_mask, aux = model(
            imgs,
            focal_length=150.0,
            scale_factor=1.0,
            loss_target="masked",
            loss_reduction="mean",
            rand_perm=perms,
            return_imgs=True,
            return_mask=True,
            return_aux=True,
        )
        step0_losses[variant] = float(loss.detach().item())

        # Independent pixel-space boolean mask MSE verification:
        mask_bool = pixel_mask.expand_as(imgs)
        expected_masked_mse = (pred_imgs - imgs).square()[mask_bool].mean().item()
        expected_full_mse = (pred_imgs - imgs).square().mean().item()
        assert math.isclose(step0_losses[variant], expected_masked_mse, rel_tol=1e-5, abs_tol=1e-6)
        assert math.isclose(aux["full_image_mse"].item(), expected_full_mse, rel_tol=1e-5, abs_tol=1e-6)

        # Neutral step-0 camera check:
        assert torch.allclose(aux["camera"][:, 0], torch.full((3,), 150.0))
        assert torch.allclose(aux["camera"][:, 1:], torch.zeros((3, 2)))

        # Step 0 backward: ALL trainable parameters must receive non-None gradients (DDP contract).
        loss.backward()
        none_grads = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not none_grads, f"{variant} step-0 None grads: {none_grads}"

        # Step 1 after AdamW update: camera moves away from zero for learnable variants.
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        opt.step()
        opt.zero_grad(set_to_none=True)
        loss2, aux2 = model(
            imgs,
            focal_length=150.0,
            scale_factor=1.0,
            loss_target="masked",
            rand_perm=perms,
            return_aux=True,
        )
        loss2.backward()
        none_grads_2 = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
        assert not none_grads_2, f"{variant} step-1 None grads: {none_grads_2}"
        if variant != "fixed":
            assert aux2["camera_output_energy"].item() > 0.0, f"{variant} camera did not move after step"

    assert math.isclose(step0_losses["fixed"], step0_losses["camera_head"], rel_tol=1e-6, abs_tol=1e-7)
    assert math.isclose(step0_losses["fixed"], step0_losses["camera_token"], rel_tol=1e-6, abs_tol=1e-7)

    # 3. Verify masking_ratio=0.0 full-image test-time inference works cleanly.
    for variant, model in models.items():
        model.eval()
        with torch.no_grad():
            loss_full_vis, pred_vis, _, _, mask_vis, aux_vis = model(
                imgs,
                scale_factor=1.0,
                loss_target="masked",
                masking_ratio=0.0,
                return_imgs=True,
                return_mask=True,
                return_aux=True,
            )
            assert pred_vis.shape == imgs.shape
            assert int(mask_vis.sum().item()) == 0
            assert math.isfinite(loss_full_vis.item())


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_two_rank_cpu_ddp_and_resume() -> None:
    """Verify 2-process torchrun DDP + grad accumulation + resume with surrogate rasterizer."""
    with tempfile.TemporaryDirectory(prefix="gmae_imagenet_ddp_test_") as tmp:
        tmp_path = Path(tmp)
        data_root = tmp_path / "imagenet_tiny"
        for split, per_cls in (("train", 10), ("val", 4)):
            for cls_idx in range(2):
                cls_dir = data_root / split / f"n0000000{cls_idx}"
                cls_dir.mkdir(parents=True, exist_ok=True)
                for j in range(per_cls):
                    arr = torch.randint(0, 255, (40, 48, 3), dtype=torch.uint8).numpy()
                    Image.fromarray(arr).save(cls_dir / f"img_{j:03d}.jpg")

        # Small wrapper injecting surrogate_rasterizer for CPU-only 2-rank DDP verification.
        wrapper = tmp_path / "cpu_ddp_entry.py"
        wrapper.write_text(
            f"""import sys
sys.path.insert(0, {str(PKG_ROOT)!r})
import src.imagenet_camera_gmae as mod
from tests.model_and_ddp_checks import surrogate_rasterizer
mod._default_gsplat_rasterizer = lambda: surrogate_rasterizer
from training.train_imagenet_camera_ddp import main
raise SystemExit(main())
""",
            encoding="utf-8",
        )

        outdir = tmp_path / "run_camera_token"
        torchrun = str(PKG_ROOT.parents[1] / ".venv" / "bin" / "torchrun")
        base_args = [
            "--variant", "camera_token",
            "--data-root", str(data_root),
            "--no-strict-imagenet1k",
            "--outdir", str(outdir),
            "--image-size", "32",
            "--patch-size", "8",
            "--encoder-dim", "32",
            "--encoder-depth", "1",
            "--encoder-heads", "4",
            "--encoder-dim-head", "8",
            "--decoder-dim", "32",
            "--decoder-depth", "1",
            "--decoder-heads", "4",
            "--decoder-dim-head", "8",
            "--num-gaussians", "8",
            "--camera-dim", "16",
            "--camera-heads", "4",
            "--camera-trunk-depth", "1",
            "--camera-iterations", "2",
            "--per-gpu-batch-size", "2",
            "--grad-accum-steps", "2",
            "--expected-world-size", "2",
            "--expected-effective-batch-size", "8",
            "--precision", "fp32",
            "--device", "cpu",
            "--backend", "gloo",
            "--workers", "0",
            "--threads", "1",
            "--val-samples", "6",
            "--vis-samples", "2",
            "--warmup-epochs", "1",
        ]

        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        # Phase 1: train 1 epoch on 2 DDP ranks (20 train images // eff_batch 8 = 2 steps/epoch)
        cmd1 = [
            torchrun,
            "--nnodes=1",
            "--nproc_per_node=2",
            f"--master_port={_free_port()}",
            str(wrapper),
            *base_args,
            "--epochs", "2",
            "--max-steps", "2",
        ]
        subprocess.run(cmd1, env=env, check=True)
        comp1 = json.loads((outdir / "completion.json").read_text())
        assert comp1["full_epochs_completed"] == 1
        assert comp1["step"] == 2
        assert (outdir / "best.pt").is_file()
        assert (outdir / "last.pt").is_file()

        # Phase 2: auto-resume to finish epoch 2 (total 4 steps)
        cmd2 = [
            torchrun,
            "--nnodes=1",
            "--nproc_per_node=2",
            f"--master_port={_free_port()}",
            str(wrapper),
            *base_args,
            "--epochs", "2",
            "--auto-resume",
        ]
        subprocess.run(cmd2, env=env, check=True)
        comp2 = json.loads((outdir / "completion.json").read_text())
        assert comp2["status"] == "completed"
        assert comp2["full_epochs_completed"] == 2
        assert comp2["step"] == 4
        assert comp2["execution_kind"] == "full_imagenet1k_pretraining"


if __name__ == "__main__":
    test_masked_mse_and_matched_variants()
    print("[PASS] CPU masked-MSE math, step-0 matched init, mask0 eval & grad checks")
    test_two_rank_cpu_ddp_and_resume()
    print("[PASS] 2-rank DDP training, gradient accumulation, validation & auto-resume checks")
