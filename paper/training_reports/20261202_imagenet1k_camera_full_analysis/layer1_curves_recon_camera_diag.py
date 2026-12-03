#!/usr/bin/env python3
"""Layer 1 Analysis for completed ImageNet-1K ViT-Base 400-epoch Camera GMAE suite.

Computes and exports:
1. 400-epoch training & camera trajectory curves (masked/full/visible MSE, focal, tx/ty).
2. Full 50,000-image ImageNet-1K validation reconstruction at masking_ratio=0.0
   (paper Fig. 5 & Sec. 4.3): MSE, per-image PSNR, global PSNR, SSIM, exact rFID
   (InceptionV3 pool3), plus 50K camera & Gaussian geometry statistics.
3. Counterfactual camera ablation (4,096 stratified val images, both mask=0.0 and
   mask=0.75): Native predicted camera vs Locked global-mean camera vs Locked
   base fixed camera (150, 0, 0), plus correlation of predicted focal with image stats.
4. Visual figures:
   - training_curves.png
   - recon_50k_visual_grid.png (GT vs Fixed vs Camera Head vs Camera Token at mask=0.0)
   - depth_layers_progressive.png (Paper Fig. 7: K=32,64,128,256,512 depth-ordered renders)
"""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import linalg
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import torchvision.models as tv_models

PKG_ROOT = Path("/personal_fast_storage/GMAE/versions/imagenet_camera_ddp_20261130")
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.imagenet_camera_gmae import build_imagenet_camera_model
from training.imagenet_data import (
    ImageNetPretrainDataset,
    build_eval_transform,
    build_or_load_imagenet_index,
    deterministic_patch_perm,
    select_stratified_subset,
)

RUN_ROOT = Path("/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_camera_ddp_20261130")
DATA_ROOT = Path("/projects/xts0030/public/datasets/imagenet")
INDEX_CACHE = Path("/projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_index_v1.json.gz")
REPORT_DIR = Path("/personal_fast_storage/GMAE/paper/training_reports/20261202_imagenet1k_camera_full_analysis")
EVAL_ROOT = Path("/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet1k_vitb_camera_20261202")

VARIANTS = ("fixed", "camera_head", "camera_token")
LABELS = {"fixed": "Fixed Camera", "camera_head": "Camera Head", "camera_token": "Camera Token"}
COLORS = {"fixed": "#2563eb", "camera_head": "#dc2626", "camera_token": "#059669"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_model(variant: str, device: torch.device):
    run_dir = RUN_ROOT / f"{variant}_vitb_mask75_sf1_b4096_seed44"
    ckpt_path = run_dir / "best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = build_imagenet_camera_model(
        variant, cfg["model_config"], cfg.get("camera_config")
    )
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device).eval()
    meta = {
        "variant": variant,
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "best_epoch": int(ckpt["epoch"]),
        "step": int(ckpt["step"]),
        "best_val_masked_mse": float(ckpt["best_val_mse"]),
        "focal_length": float(cfg["focal_length"]),
        "scale_factor": float(cfg["scale_factor"]),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    return model, meta


def make_ssim_window(window_size: int = 11, sigma: float = 1.5, device: torch.device = torch.device("cuda")):
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    win2d = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)  # [1, 1, K, K]
    return win2d.expand(3, 1, window_size, window_size).contiguous()


def batch_ssim(img1: torch.Tensor, img2: torch.Tensor, window: torch.Tensor) -> torch.Tensor:
    """Compute per-image SSIM in [0, 1] matching standard 11x11 Gaussian window."""
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    pad = window.shape[-1] // 2
    mu1 = F.conv2d(img1, window, padding=pad, groups=3)
    mu2 = F.conv2d(img2, window, padding=pad, groups=3)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, window, padding=pad, groups=3) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=pad, groups=3) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=pad, groups=3) - mu1_mu2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / den.clamp_min(1e-12)
    return ssim_map.mean(dim=(1, 2, 3))


class InceptionPool3(torch.nn.Module):
    def __init__(self, device: torch.device):
        super().__init__()
        m = tv_models.inception_v3(weights=tv_models.Inception_V3_Weights.IMAGENET1K_V1)
        m.fc = torch.nn.Identity()
        m.aux_logits = False
        m.AuxLogits = None
        self.net = m.to(device).eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x in [0, 1] float32 [B, 3, H, W] -> bilinear resize to 299x299 + ImageNet norm
        x = F.interpolate(x.clamp(0.0, 1.0), size=(299, 299), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            feat = self.net(x)
        return feat.float()


def frechet_distance(mu1: np.ndarray, sigma1: np.ndarray, mu2: np.ndarray, sigma2: np.ndarray) -> float:
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * 1e-6
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2.0 * np.trace(covmean))


class RunningCov:
    def __init__(self, dim: int):
        self.dim = dim
        self.n = 0
        self.sum = np.zeros(dim, dtype=np.float64)
        self.sum_sq = np.zeros((dim, dim), dtype=np.float64)

    def update(self, x: np.ndarray) -> None:
        x64 = x.astype(np.float64, copy=False)
        self.n += x64.shape[0]
        self.sum += x64.sum(axis=0)
        self.sum_sq += x64.T @ x64

    def stats(self) -> tuple[np.ndarray, np.ndarray]:
        mu = self.sum / self.n
        cov = (self.sum_sq - self.n * np.outer(mu, mu)) / max(1, self.n - 1)
        return mu, cov


def plot_training_curves() -> dict:
    curves = {}
    for v in VARIANTS:
        mcsv = RUN_ROOT / f"{v}_vitb_mask75_sf1_b4096_seed44" / "metrics.csv"
        rows = []
        with mcsv.open() as f:
            for r in csv.DictReader(f):
                if r.get("kind") == "val":
                    rows.append({
                        "epoch": int(float(r["epoch"])),
                        "masked_mse": float(r["val_masked_mse"]),
                        "full_mse": float(r["val_full_mse"]),
                        "visible_mse": float(r["val_visible_mse"]),
                        "focal_mean": float(r["val_focal_mean"]),
                        "focal_std": float(r["val_focal_std"]),
                        "tx_mean": float(r["val_tx_mean"]),
                        "ty_mean": float(r["val_ty_mean"]),
                        "cam_energy": float(r["val_camera_energy"]),
                    })
        curves[v] = rows

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=160)
    ax = axes[0, 0]
    for v in VARIANTS:
        xs = [r["epoch"] for r in curves[v]]
        ys = [r["masked_mse"] for r in curves[v]]
        ax.plot(xs, ys, label=f"{LABELS[v]} (best {min(ys):.5f})", color=COLORS[v], lw=1.8)
    ax.set_title("Validation Masked MSE (Epochs 1-400)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Masked MSE")
    ax.set_ylim(0.0175, 0.042)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    ax = axes[0, 1]
    for v in VARIANTS:
        pts = [r for r in curves[v] if r["epoch"] >= 100]
        ax.plot([r["epoch"] for r in pts], [r["masked_mse"] for r in pts], label=LABELS[v], color=COLORS[v], lw=1.8)
    ax.set_title("Validation Masked MSE Zoom (Epochs 100-400)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Masked MSE")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    ax = axes[1, 0]
    for v in VARIANTS:
        xs = [r["epoch"] for r in curves[v]]
        ys = [r["focal_mean"] for r in curves[v]]
        ax.plot(xs, ys, label=f"{LABELS[v]} (final {ys[-1]:.2f})", color=COLORS[v], lw=1.8)
    ax.set_title("Predicted Orthographic Focal Length Mean")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Focal Length (px)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    ax = axes[1, 1]
    for v in ("camera_head", "camera_token"):
        xs = [r["epoch"] for r in curves[v]]
        ax.plot(xs, [r["focal_std"] for r in curves[v]], label=f"{LABELS[v]} focal_std", color=COLORS[v], lw=1.8)
    ax.set_title("Per-Image Focal Std Across 4,096 Val Images")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Focal Std (px)")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    fig.suptitle("ImageNet-1K ViT-Base 400-Epoch Pretraining & Camera Dynamics (K=512, mask=0.75)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = REPORT_DIR / "layer1_training_curves.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    print(f"[Layer1] Saved {out_png}", flush=True)
    return {
        v: {
            "best_epoch": min(curves[v], key=lambda r: r["masked_mse"])["epoch"],
            "best_masked_mse": min(curves[v], key=lambda r: r["masked_mse"])["masked_mse"],
            "ep400": curves[v][-1],
        }
        for v in VARIANTS
    }


@torch.no_grad()
def forward_with_gaussians_and_camera(
    model,
    images: torch.Tensor,
    *,
    focal_length: float,
    scale_factor: float,
    masking_ratio: float,
    rand_perm: torch.Tensor | None = None,
    override_camera: torch.Tensor | None = None,
):
    """Run model once and return rendered [B,3,H,W], cameras [B,3], and unpacked Gaussian params."""
    device = images.device
    batch = images.shape[0]
    batch_range = torch.arange(batch, device=device)[:, None]
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        encoded_tokens, gt_patches, masked_indices, unmasked_indices = model.encode_visible(
            images, masking_ratio=masking_ratio, rand_perm=rand_perm
        )
        decoder_tokens = model.enc_to_dec(encoded_tokens)
        unmasked_decoder_tokens = (
            decoder_tokens[:, 1:] if model.pool == "cls" else decoder_tokens
        )
        visible_pos = model.decoder_pos_embedding.expand(batch, -1, -1)[
            batch_range, unmasked_indices
        ]
        unmasked_decoder_tokens = unmasked_decoder_tokens + visible_pos.to(unmasked_decoder_tokens.dtype)
        g_tokens = model.gaussian_tokens.unsqueeze(0).expand(batch, -1, -1).to(device, unmasked_decoder_tokens.dtype)
        all_tokens = torch.cat((unmasked_decoder_tokens, g_tokens), dim=1)
        decoded_tokens = model.decoder(all_tokens)
        visible_count = unmasked_decoder_tokens.shape[1]
        cam_params = model._predict_camera_parameters(encoded_tokens, decoded_tokens, visible_count)
        g_raw = model.to_gaussians(decoded_tokens[:, visible_count:])

    g_raw_f32 = g_raw.float()
    if override_camera is not None:
        cameras = override_camera.to(device=device, dtype=torch.float32)
        if cameras.ndim == 1:
            cameras = cameras.unsqueeze(0).expand(batch, -1)
    elif cam_params is None:
        cameras = torch.tensor([focal_length, 0.0, 0.0], device=device, dtype=torch.float32).unsqueeze(0).expand(batch, -1)
    else:
        cameras = model._camera_from_parameters(cam_params, focal_length)

    means, quats, scales, opacities, colors = model.decode_gaussian_params(g_raw_f32, scale_factor)
    rendered = []
    for i in range(batch):
        rgb, _, _ = model.rasterize(
            means[i],
            quats[i],
            scales[i],
            opacities[i],
            colors[i],
            focal_length=focal_length,
            camera=None if (cam_params is None and override_camera is None) else cameras[i],
        )
        rendered.append(rgb[0].permute(2, 0, 1).float())
    pred_imgs = torch.stack(rendered, dim=0)
    return pred_imgs, cameras, (means, quats, scales, opacities, colors), (gt_patches.float(), masked_indices, unmasked_indices)


@torch.no_grad()
def run_full_50k_reconstruction(val_dataset, device: torch.device, models: dict, metas: dict):
    loader = DataLoader(
        val_dataset,
        batch_size=128,
        shuffle=False,
        num_workers=16,
        pin_memory=True,
        persistent_workers=False,
    )
    ssim_win = make_ssim_window(device=device)
    inception = InceptionPool3(device=device)

    # First pass: GT Inception stats (cached on VePFS so reusable!)
    gt_stats_file = EVAL_ROOT / "cache" / "in1k_val50k_inception_gt.npz"
    if gt_stats_file.is_file():
        z = np.load(gt_stats_file)
        gt_mu, gt_cov = z["mu"], z["cov"]
        print("[Layer1] Loaded cached 50K GT Inception stats", flush=True)
    else:
        t0 = time.monotonic()
        gt_rc = RunningCov(2048)
        for imgs, _, _ in loader:
            imgs = imgs.to(device, non_blocking=True)
            feats = inception(imgs).cpu().numpy()
            gt_rc.update(feats)
        gt_mu, gt_cov = gt_rc.stats()
        gt_stats_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(gt_stats_file, mu=gt_mu, cov=gt_cov)
        print(f"[Layer1] Computed 50K GT Inception stats in {time.monotonic()-t0:.1f}s", flush=True)

    results = {}
    for v in VARIANTS:
        t0 = time.monotonic()
        model = models[v]
        fl = metas[v]["focal_length"]
        sf = metas[v]["scale_factor"]
        rc = RunningCov(2048)
        n_total = 0
        mse_sum = 0.0
        psnr_sum = 0.0
        ssim_sum = 0.0
        focals, txs, tys = [], [], []
        z_means, z_stds, s_means, op_means, xy_abs_means = [], [], [], [], []

        for bidx, (imgs, _, _) in enumerate(loader):
            imgs = imgs.to(device, non_blocking=True)
            pred, cams, (means, quats, scales, opacities, colors), _ = forward_with_gaussians_and_camera(
                model, imgs, focal_length=fl, scale_factor=sf, masking_ratio=0.0
            )
            pred_c = pred.clamp(0.0, 1.0)
            per_mse = (pred_c - imgs).square().mean(dim=(1, 2, 3))
            per_psnr = -10.0 * torch.log10(per_mse.clamp_min(1e-12))
            per_ssim = batch_ssim(pred_c, imgs, ssim_win)
            feats = inception(pred_c).cpu().numpy()
            rc.update(feats)

            bsz = imgs.shape[0]
            n_total += bsz
            mse_sum += float(per_mse.sum().item())
            psnr_sum += float(per_psnr.sum().item())
            ssim_sum += float(per_ssim.sum().item())

            cams_np = cams.cpu().numpy()
            focals.append(cams_np[:, 0])
            txs.append(cams_np[:, 1])
            tys.append(cams_np[:, 2])

            z_means.append(float(means[..., 2].mean().item()))
            z_stds.append(float(means[..., 2].std().item()))
            s_means.append(float(scales.mean().item()))
            op_means.append(float(opacities.mean().item()))
            xy_abs_means.append(float(means[..., :2].abs().mean().item()))

            if (bidx + 1) % 100 == 0 or (bidx + 1) == len(loader):
                print(f"  [50K recon {v}] {n_total}/50000 ({time.monotonic()-t0:.1f}s)", flush=True)

        pred_mu, pred_cov = rc.stats()
        rfid = frechet_distance(gt_mu, gt_cov, pred_mu, pred_cov)
        focal_all = np.concatenate(focals)
        tx_all = np.concatenate(txs)
        ty_all = np.concatenate(tys)
        mean_mse = mse_sum / n_total
        results[v] = {
            "samples": n_total,
            "masking_ratio": 0.0,
            "mean_mse": mean_mse,
            "mean_per_image_psnr": psnr_sum / n_total,
            "global_psnr_from_mean_mse": float(-10.0 * math.log10(max(mean_mse, 1e-12))),
            "mean_ssim": ssim_sum / n_total,
            "rFID": rfid,
            "camera_mask0": {
                "focal_mean": float(focal_all.mean()),
                "focal_std": float(focal_all.std()),
                "focal_p05": float(np.percentile(focal_all, 5)),
                "focal_p95": float(np.percentile(focal_all, 95)),
                "focal_min": float(focal_all.min()),
                "focal_max": float(focal_all.max()),
                "tx_mean": float(tx_all.mean()),
                "tx_std": float(tx_all.std()),
                "ty_mean": float(ty_all.mean()),
                "ty_std": float(ty_all.std()),
            },
            "gaussian_geometry_mask0": {
                "z_mean": float(np.mean(z_means)),
                "z_std": float(np.mean(z_stds)),
                "scale_mean": float(np.mean(s_means)),
                "opacity_mean": float(np.mean(op_means)),
                "xy_abs_mean": float(np.mean(xy_abs_means)),
            },
            "elapsed_sec": round(time.monotonic() - t0, 1),
        }
        print(f"[Layer1] 50K {v}: MSE={mean_mse:.6f} PSNR={results[v]['mean_per_image_psnr']:.3f} SSIM={results[v]['mean_ssim']:.4f} rFID={rfid:.2f}", flush=True)
    return results


@torch.no_grad()
def run_counterfactual_camera_ablation(val_dataset, val_rows, device: torch.device, models: dict, metas: dict, recon50k: dict):
    # Use the exact same 4,096 stratified subset as training validation!
    subset_indices = [
        int(round(i * (len(val_rows) - 1) / (4096 - 1))) for i in range(4096)
    ]
    sub = Subset(val_dataset, subset_indices)
    loader = DataLoader(sub, batch_size=128, shuffle=False, num_workers=12, pin_memory=True)

    out = {}
    for v in ("camera_head", "camera_token"):
        model = models[v]
        fl = metas[v]["focal_length"]
        sf = metas[v]["scale_factor"]
        out[v] = {}
        for mask_ratio in (0.0, 0.75):
            # First pass: native camera + collect mean camera + image cues
            native_cams = []
            img_luma, img_grad = [], []
            native_full_sum, native_masked_sum, n_cnt = 0.0, 0.0, 0
            for imgs, _, sample_idx in loader:
                imgs = imgs.to(device, non_blocking=True)
                perms = deterministic_patch_perm(1044, sample_idx, model.num_patches).to(device) if mask_ratio > 0 else None
                pred, cams, _, (gt_p, masked_i, _) = forward_with_gaussians_and_camera(
                    model, imgs, focal_length=fl, scale_factor=sf, masking_ratio=mask_ratio, rand_perm=perms
                )
                pred_p = model.patchify(pred.clamp(0.0, 1.0))
                sq = (pred_p - gt_p).square().mean(dim=-1)
                full_m = sq.mean(dim=-1)
                if masked_i.shape[1] > 0:
                    br = torch.arange(imgs.shape[0], device=device)[:, None]
                    mask_m = sq[br, masked_i].mean(dim=-1)
                else:
                    mask_m = full_m
                native_full_sum += float(full_m.sum().item())
                native_masked_sum += float(mask_m.sum().item())
                n_cnt += imgs.shape[0]
                native_cams.append(cams.cpu().numpy())
                # Simple image cues: mean luminance & spatial gradient energy
                gray = 0.2126 * imgs[:, 0] + 0.7152 * imgs[:, 1] + 0.0722 * imgs[:, 2]
                gx = (gray[:, :, 1:] - gray[:, :, :-1]).abs().mean(dim=(1, 2))
                gy = (gray[:, 1:, :] - gray[:, :-1, :]).abs().mean(dim=(1, 2))
                img_luma.append(gray.mean(dim=(1, 2)).cpu().numpy())
                img_grad.append((gx + gy).cpu().numpy())

            cams_arr = np.concatenate(native_cams, axis=0)
            mean_cam = torch.tensor(cams_arr.mean(axis=0), device=device, dtype=torch.float32)
            base_cam = torch.tensor([fl, 0.0, 0.0], device=device, dtype=torch.float32)

            luma_arr = np.concatenate(img_luma)
            grad_arr = np.concatenate(img_grad)
            f_arr = cams_arr[:, 0]
            corr_luma = float(np.corrcoef(f_arr, luma_arr)[0, 1]) if f_arr.std() > 1e-8 else 0.0
            corr_grad = float(np.corrcoef(f_arr, grad_arr)[0, 1]) if f_arr.std() > 1e-8 else 0.0

            def eval_override(cam_vec):
                f_sum, m_sum, n = 0.0, 0.0, 0
                for imgs, _, sample_idx in loader:
                    imgs = imgs.to(device, non_blocking=True)
                    perms = deterministic_patch_perm(1044, sample_idx, model.num_patches).to(device) if mask_ratio > 0 else None
                    pred, _, _, (gt_p, masked_i, _) = forward_with_gaussians_and_camera(
                        model, imgs, focal_length=fl, scale_factor=sf, masking_ratio=mask_ratio, rand_perm=perms, override_camera=cam_vec
                    )
                    pred_p = model.patchify(pred.clamp(0.0, 1.0))
                    sq = (pred_p - gt_p).square().mean(dim=-1)
                    full_m = sq.mean(dim=-1)
                    if masked_i.shape[1] > 0:
                        br = torch.arange(imgs.shape[0], device=device)[:, None]
                        mask_m = sq[br, masked_i].mean(dim=-1)
                    else:
                        mask_m = full_m
                    f_sum += float(full_m.sum().item())
                    m_sum += float(mask_m.sum().item())
                    n += imgs.shape[0]
                return {"full_mse": f_sum / n, "masked_mse": m_sum / n}

            res_mean = eval_override(mean_cam)
            res_base = eval_override(base_cam)
            out[v][f"mask_{mask_ratio}"] = {
                "samples": n_cnt,
                "native": {"full_mse": native_full_sum / n_cnt, "masked_mse": native_masked_sum / n_cnt},
                "locked_global_mean_camera": res_mean,
                "locked_base_fixed_150": res_base,
                "mean_camera": mean_cam.cpu().tolist(),
                "focal_std": float(f_arr.std()),
                "focal_corr_luminance": corr_luma,
                "focal_corr_edge_energy": corr_grad,
            }
            print(f"[Counterfactual {v} mask={mask_ratio}] native={native_masked_sum/n_cnt:.6f} mean_cam={res_mean['masked_mse']:.6f} fixed150={res_base['masked_mse']:.6f}", flush=True)
    return out


@torch.no_grad()
def save_visual_comparisons(val_dataset, device: torch.device, models: dict, metas: dict):
    # Pick 8 visually diverse validation images across 1000 classes
    pick_ids = [100, 3500, 9200, 16500, 23100, 31400, 39800, 46200]
    imgs = torch.stack([val_dataset[i][0] for i in pick_ids], dim=0).to(device)

    # 1. Full reconstruction visual grid (GT | Fixed | Camera Head | Camera Token)
    preds = {}
    all_params = {}
    all_cams = {}
    for v in VARIANTS:
        pred, cams, params, _ = forward_with_gaussians_and_camera(
            models[v], imgs, focal_length=metas[v]["focal_length"], scale_factor=metas[v]["scale_factor"], masking_ratio=0.0
        )
        preds[v] = pred.clamp(0.0, 1.0).cpu()
        all_params[v] = params
        all_cams[v] = cams

    fig, axes = plt.subplots(len(pick_ids), 4, figsize=(10, 20), dpi=140)
    col_titles = ["Ground Truth", "Fixed Camera", "Camera Head", "Camera Token"]
    for r in range(len(pick_ids)):
        row_imgs = [imgs[r].cpu(), preds["fixed"][r], preds["camera_head"][r], preds["camera_token"][r]]
        for c in range(4):
            axes[r, c].imshow(row_imgs[c].permute(1, 2, 0).numpy())
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=11, fontweight="bold")
    fig.suptitle("ImageNet-1K Full-Image Reconstruction (mask_ratio=0.0, K=512)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(REPORT_DIR / "layer1_recon_visual_grid.png")
    plt.close(fig)

    # 2. Paper Fig. 7 style progressive depth-ordered Gaussian renders (K=32,64,128,256,512)
    ks = [32, 64, 128, 256, 512]
    fig, axes = plt.subplots(3, len(ks) + 1, figsize=(14, 7.2), dpi=140)
    sample_idx = 1  # single clear object image
    gt_np = imgs[sample_idx].cpu().permute(1, 2, 0).numpy()
    for row_i, v in enumerate(VARIANTS):
        axes[row_i, 0].imshow(gt_np)
        axes[row_i, 0].set_ylabel(LABELS[v], fontsize=10, fontweight="bold")
        axes[row_i, 0].set_xticks([]); axes[row_i, 0].set_yticks([])
        if row_i == 0:
            axes[row_i, 0].set_title("GT", fontsize=10, fontweight="bold")
        means, quats, scales, opacities, colors = all_params[v]
        m = means[sample_idx]; q = quats[sample_idx]; s = scales[sample_idx]
        op = opacities[sample_idx]; col = colors[sample_idx]
        order = torch.argsort(m[:, 2], dim=0, descending=False)  # near to far (ascending z)
        cam = None if v == "fixed" else all_cams[v][sample_idx]
        for col_i, k in enumerate(ks, start=1):
            idx = order[:k]
            rgb, _, _ = models[v].rasterize(
                m[idx], q[idx], s[idx], op[idx], col[idx],
                focal_length=metas[v]["focal_length"], camera=cam
            )
            axes[row_i, col_i].imshow(rgb[0].clamp(0.0, 1.0).cpu().numpy())
            axes[row_i, col_i].axis("off")
            if row_i == 0:
                axes[row_i, col_i].set_title(f"Top-{k} near z", fontsize=10, fontweight="bold")
    fig.suptitle("Depth-Ordered Progressive Gaussian Rendering (Paper Fig. 7)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(REPORT_DIR / "layer1_depth_layers_progressive.png")
    plt.close(fig)
    print("[Layer1] Saved visual grids", flush=True)


def main() -> int:
    t_all = time.monotonic()
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)

    print("=== Layer 1.1: Training & Camera Trajectory Curves ===", flush=True)
    curve_summary = plot_training_curves()

    print("=== Layer 1.2: Loading Models & ImageNet-1K 50K Val ===", flush=True)
    index_payload = build_or_load_imagenet_index(
        DATA_ROOT, cache_path=INDEX_CACHE, strict_imagenet1k=True, is_rank0=True
    )
    val_rows = index_payload["val"]
    val_dataset = ImageNetPretrainDataset(DATA_ROOT, val_rows, build_eval_transform(224))
    models, metas = {}, {}
    for v in VARIANTS:
        models[v], metas[v] = load_model(v, device)
        print(f"  Loaded {v}: best_ep={metas[v]['best_epoch']} best_masked_mse={metas[v]['best_val_masked_mse']:.6f}", flush=True)

    print("=== Layer 1.3: Full 50,000-image mask=0.0 Reconstruction + rFID + Camera/Geometry Stats ===", flush=True)
    recon50k = run_full_50k_reconstruction(val_dataset, device, models, metas)

    print("=== Layer 1.4: Counterfactual Camera Ablation (4,096 stratified val) ===", flush=True)
    cf = run_counterfactual_camera_ablation(val_dataset, val_rows, device, models, metas, recon50k)

    print("=== Layer 1.5: Visual Grids ===", flush=True)
    save_visual_comparisons(val_dataset, device, models, metas)

    summary = {
        "generated_at": utc_now(),
        "elapsed_seconds": round(time.monotonic() - t_all, 1),
        "models": metas,
        "training_curves": curve_summary,
        "reconstruction_50k_mask0": recon50k,
        "counterfactual_camera_ablation": cf,
    }
    write_json(REPORT_DIR / "layer1_summary.json", summary)
    write_json(EVAL_ROOT / "layer1_summary.json", summary)
    print(f"=== LAYER 1 COMPLETE in {time.monotonic() - t_all:.1f}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
