#!/usr/bin/env python3
"""Causal decomposition of count_head512 degradation (ep125 -> ep150 -> ep200 -> ep312).

Evaluates saved checkpoints on the exact training validation protocol (4096 stratified
ImageNet val images, val_seed=1044 deterministic mask75, bf16 forward + fp32 rasterize):
  Exp A: Native + Forced Fixed-K sweep K in {128, 136, 160, 192, 224, 256} on ep125/150/200/312.
  Exp B: Cross-checkpoint per-image K swap (ep125 <-> ep150 <-> ep312).
  Exp C: Camera counterfactual / cross-checkpoint camera lock (native vs own-mean vs ep125-mean vs ep150-mean).
  Exp D: Prefix self-attention interference & slot-group anatomy (how much adding slots 128..191
         perturbs slots 0..127's decoded Gaussians + opacity/scale stats by slot band + mask0 check).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

COUNT_PKG = Path("/personal_fast_storage/GMAE/versions/imagenet_count_only_camera_ddp_20261202")
if str(COUNT_PKG) not in sys.path:
    sys.path.insert(0, str(COUNT_PKG))

from src.imagenet_count_only_camera_gmae import build_imagenet_count_only_camera_model
from training.imagenet_data import (
    ImageNetPretrainDataset,
    build_eval_transform,
    build_or_load_imagenet_index,
    select_stratified_subset,
)
from training.train_imagenet_count_only_camera_ddp import deterministic_patch_perm

RUN_DIR = Path(
    "/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_count_only_camera_ddp_20261202/camera_head_max512_cc0003_mask75_sf1_b4096_seed44"
)
DATA_ROOT = Path("/projects/xts0030/public/datasets/imagenet")
INDEX_CACHE = Path("/projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_index_v1.json.gz")
OUT_DIR = Path("/projects/xts0030/public/cxx/gaussian_mae/evals/count_head512_causal_diag_20261207")

CHECKPOINTS = [
    ("ep125", RUN_DIR / "best.pt"),
    ("ep150", RUN_DIR / "checkpoints" / "epoch_0150.pt"),
    ("ep200", RUN_DIR / "checkpoints" / "epoch_0200.pt"),
    ("ep312", RUN_DIR / "last.pt"),
]
FIXED_KS = [128, 136, 160, 192, 224, 256]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def load_ckpt_model(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    variant = cfg.get("variant", "camera_head")
    model = build_imagenet_count_only_camera_model(variant, cfg["model_config"], cfg.get("camera_config"))
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device).eval().requires_grad_(False)
    meta = {
        "path": str(ckpt_path),
        "epoch": int(ckpt["epoch"]),
        "step": int(ckpt["step"]),
        "best_val_mse": float(ckpt.get("best_val_mse", float("nan"))),
        "focal_length": float(cfg["focal_length"]),
        "scale_factor": float(cfg["scale_factor"]),
        "val_seed": int(cfg.get("val_seed", 1044)),
        "val_samples": int(cfg.get("val_samples", 4096)),
    }
    del ckpt
    return model, meta


@torch.no_grad()
def eval_model_pass(
    model,
    loader: DataLoader,
    *,
    device: torch.device,
    val_seed: int,
    focal_length: float,
    scale_factor: float,
    masking_ratio: float = 0.75,
    forced_k_array: np.ndarray | None = None,
    forced_camera_vec: list[float] | None = None,
    collect_per_image: bool = False,
) -> tuple[dict, dict | None]:
    n_total = 0
    masked_sum = 0.0
    visible_sum = 0.0
    full_sum = 0.0
    exp_k_sum = 0.0
    gen_k_sum = 0.0
    gen_k_sq = 0.0
    gen_k_min = 10**9
    gen_k_max = -1
    cam_sums = np.zeros(3, dtype=np.float64)
    cam_sq = np.zeros(3, dtype=np.float64)

    per_img_k = []
    per_img_masked = []
    per_img_cam = []

    offset = 0
    forced_cam_t = (
        torch.tensor(forced_camera_vec, device=device, dtype=torch.float32)
        if forced_camera_vec is not None
        else None
    )

    for images, _labels, sample_indices in loader:
        bsz = images.shape[0]
        images = images.to(device, non_blocking=True)
        perms = deterministic_patch_perm(val_seed, sample_indices, model.num_patches).to(device, non_blocking=True)
        if forced_k_array is not None:
            fc = torch.from_numpy(forced_k_array[offset : offset + bsz]).to(device=device, dtype=torch.int64)
        else:
            fc = None
        offset += bsz

        if forced_cam_t is None:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _loss, aux = model(
                    images,
                    focal_length=focal_length,
                    scale_factor=scale_factor,
                    loss_target="masked",
                    loss_reduction="mean",
                    masking_ratio=masking_ratio,
                    rand_perm=perms,
                    count_mode="deterministic",
                    forced_counts=fc,
                    return_imgs=False,
                    return_mask=False,
                    return_aux=True,
                )
            m_mse = aux["reconstruction_loss_per_image"].float()
            v_mse_mean = float(aux["visible_mse"].item())
            f_mse_mean = float(aux["full_image_mse"].item())
            counts = aux["counts"].long()
            exp_k = aux["expected_count"].float()
            cams = aux["camera"].float()
        else:
            # Manual decode + forced camera rasterize (exact parity with model.forward)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                encoded, gt_patches, masked_idx, visible_idx = model.encode_visible(
                    images, masking_ratio=masking_ratio, rand_perm=perms
                )
                dec_tokens = model.enc_to_dec(encoded)
                if model.pool == "cls":
                    global_feat, unmasked_feat = dec_tokens[:, 0], dec_tokens[:, 1:]
                else:
                    global_feat, unmasked_feat = dec_tokens.mean(dim=1), dec_tokens
                rates = model.predict_intensity(unmasked_feat, visible_idx, global_feat)
                counts, _, exp_k = model.sample_total(rates, "deterministic", forced_counts=fc)
                batch_range = torch.arange(bsz, device=device)[:, None]
                vis_pos = model.decoder_pos_embedding.expand(bsz, -1, -1)[batch_range, visible_idx]
                observed = unmasked_feat + vis_pos.to(unmasked_feat.dtype)
                slots = int(counts.max().item())
                active = torch.arange(slots, device=device)[None] < counts[:, None]
                if slots > 0:
                    queries = model.gaussian_tokens[:slots].to(dtype=observed.dtype, device=device).unsqueeze(0).expand(bsz, -1, -1)
                    queries = queries.masked_fill(~active[..., None], 0.0)
                    key_mask = torch.cat((torch.ones((bsz, observed.shape[1]), device=device, dtype=torch.bool), active), dim=1)
                    decoded = model.decoder(torch.cat((observed, queries), dim=1), key_mask=key_mask)
                    raw_g = model.to_gaussians(decoded[:, observed.shape[1] :]).float().masked_fill(~active[..., None], 0.0)
                else:
                    raw_g = observed.new_empty((bsz, 0, 14), dtype=torch.float32)

            cams = forced_cam_t.unsqueeze(0).expand(bsz, -1)
            preds = []
            for i in range(bsz):
                k_i = int(counts[i].item())
                if k_i == 0:
                    preds.append(torch.ones((3, *model.image_size), device=device, dtype=torch.float32))
                else:
                    g = model.decode_gaussian_params(raw_g[i, :k_i], scale_factor=scale_factor)
                    rgb, _, _ = model.rasterize(*g, focal_length=focal_length, camera=cams[i])
                    preds.append(rgb[0].permute(2, 0, 1).float())
            pred_imgs = torch.stack(preds, dim=0)
            pred_patches = model.patchify(pred_imgs).float()
            gt_f = gt_patches.float()
            patch_err = (pred_patches - gt_f).square().mean(dim=-1)
            f_mse = patch_err.mean(dim=-1)
            m_mse = patch_err.gather(1, masked_idx).mean(dim=-1) if masked_idx.shape[1] > 0 else f_mse
            v_mse = patch_err.gather(1, visible_idx).mean(dim=-1) if visible_idx.shape[1] > 0 else f_mse
            v_mse_mean = float(v_mse.mean().item())
            f_mse_mean = float(f_mse.mean().item())

        n_total += bsz
        masked_sum += float(m_mse.sum().item())
        visible_sum += v_mse_mean * bsz
        full_sum += f_mse_mean * bsz
        exp_k_sum += float(exp_k.sum().item())
        c_f = counts.float()
        gen_k_sum += float(c_f.sum().item())
        gen_k_sq += float((c_f * c_f).sum().item())
        gen_k_min = min(gen_k_min, int(counts.min().item()))
        gen_k_max = max(gen_k_max, int(counts.max().item()))
        cam_np = cams.cpu().numpy().astype(np.float64)
        cam_sums += cam_np.sum(axis=0)
        cam_sq += (cam_np * cam_np).sum(axis=0)

        if collect_per_image:
            per_img_k.append(counts.cpu().numpy().astype(np.int64))
            per_img_masked.append(m_mse.cpu().numpy().astype(np.float32))
            per_img_cam.append(cam_np.astype(np.float32))

    cam_mean = cam_sums / n_total
    cam_std = np.sqrt(np.maximum(0.0, cam_sq / n_total - cam_mean * cam_mean))
    k_mean = gen_k_sum / n_total
    k_std = float(np.sqrt(max(0.0, gen_k_sq / n_total - k_mean * k_mean)))
    summary = {
        "samples": n_total,
        "masked_mse": masked_sum / n_total,
        "visible_mse": visible_sum / n_total,
        "full_mse": full_sum / n_total,
        "expected_k_mean": exp_k_sum / n_total,
        "gen_k_mean": k_mean,
        "gen_k_std": k_std,
        "gen_k_min": gen_k_min,
        "gen_k_max": gen_k_max,
        "focal_mean": float(cam_mean[0]),
        "focal_std": float(cam_std[0]),
        "tx_mean": float(cam_mean[1]),
        "ty_mean": float(cam_mean[2]),
    }
    extra = None
    if collect_per_image:
        extra = {
            "counts": np.concatenate(per_img_k, axis=0),
            "masked_mse": np.concatenate(per_img_masked, axis=0),
            "cameras": np.concatenate(per_img_cam, axis=0),
        }
    return summary, extra


@torch.no_grad()
def analyze_prefix_interference(
    model,
    loader: DataLoader,
    *,
    device: torch.device,
    val_seed: int,
    scale_factor: float,
    max_samples: int = 512,
) -> dict:
    """Measure how much forcing K=192 vs K=128 perturbs slots 0..127's decoded Gaussians
    and compare opacity/scale of slots [0:128], [128:192], [192:224]."""
    drifts_xyz, drifts_rgb, drifts_opa, drifts_scale = [], [], [], []
    band_stats = {b: {"opa": [], "scale": []} for b in ("0_128", "128_192", "192_224")}
    seen = 0
    for images, _labels, sample_indices in loader:
        if seen >= max_samples:
            break
        take = min(images.shape[0], max_samples - seen)
        images = images[:take].to(device, non_blocking=True)
        sample_indices = sample_indices[:take]
        perms = deterministic_patch_perm(val_seed, sample_indices, model.num_patches).to(device, non_blocking=True)
        seen += take

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            encoded, _, _, visible_idx = model.encode_visible(images, masking_ratio=0.75, rand_perm=perms)
            dec_tokens = model.enc_to_dec(encoded)
            unmasked_feat = dec_tokens[:, 1:] if model.pool == "cls" else dec_tokens
            batch_range = torch.arange(take, device=device)[:, None]
            vis_pos = model.decoder_pos_embedding.expand(take, -1, -1)[batch_range, visible_idx]
            observed = unmasked_feat + vis_pos.to(unmasked_feat.dtype)
            vis_n = observed.shape[1]

            decoded_by_k = {}
            for k in (128, 192, 224):
                q = model.gaussian_tokens[:k].to(dtype=observed.dtype, device=device).unsqueeze(0).expand(take, -1, -1)
                dec = model.decoder(torch.cat((observed, q), dim=1))
                raw = model.to_gaussians(dec[:, vis_n:]).float()
                decoded_by_k[k] = model.decode_gaussian_params(raw, scale_factor=scale_factor)

        m128, _, s128, o128, c128 = decoded_by_k[128]
        m192, _, s192, o192, c192 = decoded_by_k[192]
        m224, _, s224, o224, c224 = decoded_by_k[224]

        drifts_xyz.append(float((m192[:, :128] - m128).norm(dim=-1).mean().item()))
        drifts_rgb.append(float((c192[:, :128] - c128).abs().mean().item()))
        drifts_opa.append(float((o192[:, :128] - o128).abs().mean().item()))
        drifts_scale.append(float((s192[:, :128] - s128).abs().mean().item()))

        band_stats["0_128"]["opa"].append(float(o224[:, :128].mean().item()))
        band_stats["0_128"]["scale"].append(float(s224[:, :128].mean().item()))
        band_stats["128_192"]["opa"].append(float(o224[:, 128:192].mean().item()))
        band_stats["128_192"]["scale"].append(float(s224[:, 128:192].mean().item()))
        band_stats["192_224"]["opa"].append(float(o224[:, 192:224].mean().item()))
        band_stats["192_224"]["scale"].append(float(s224[:, 192:224].mean().item()))

    return {
        "samples": seen,
        "prefix_0_128_drift_when_K_128_to_192": {
            "xyz_l2_mean": float(np.mean(drifts_xyz)),
            "rgb_l1_mean": float(np.mean(drifts_rgb)),
            "opacity_l1_mean": float(np.mean(drifts_opa)),
            "scale_l1_mean": float(np.mean(drifts_scale)),
        },
        "slot_band_stats_at_K224": {
            b: {"opacity_mean": float(np.mean(v["opa"])), "scale_mean": float(np.mean(v["scale"]))}
            for b, v in band_stats.items()
        },
    }


def main() -> int:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    index = build_or_load_imagenet_index(DATA_ROOT, cache_path=INDEX_CACHE, strict_imagenet1k=True, is_rank0=True)
    val_rows = select_stratified_subset(index["val"], 4096)
    val_ds = ImageNetPretrainDataset(DATA_ROOT, val_rows, build_eval_transform(224))
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False, num_workers=8, pin_memory=True, drop_last=False)

    results = {
        "created_at": utc_now(),
        "run_dir": str(RUN_DIR),
        "val_samples": len(val_ds),
        "val_seed": 1044,
        "fixed_ks": FIXED_KS,
        "checkpoints": {},
        "exp_a_fixed_k_sweep_mask75": {},
        "exp_b_cross_k_swap_mask75": {},
        "exp_c_camera_interventions_mask75": {},
        "exp_d_prefix_interference": {},
        "exp_e_mask0_check": {},
    }

    native_k_by_ckpt: dict[str, np.ndarray] = {}
    native_cam_mean_by_ckpt: dict[str, list[float]] = {}

    # Pass 1: Load each checkpoint, run native + fixed-K sweep + prefix interference + mask0 check
    for tag, ckpt_path in CHECKPOINTS:
        print(f"\n=== [{tag}] Loading {ckpt_path} ===", flush=True)
        model, meta = load_ckpt_model(ckpt_path, device)
        results["checkpoints"][tag] = meta

        # Native mask75
        nat_sum, nat_extra = eval_model_pass(
            model,
            val_loader,
            device=device,
            val_seed=meta["val_seed"],
            focal_length=meta["focal_length"],
            scale_factor=meta["scale_factor"],
            masking_ratio=0.75,
            collect_per_image=True,
        )
        native_k_by_ckpt[tag] = nat_extra["counts"]
        native_cam_mean_by_ckpt[tag] = [nat_sum["focal_mean"], nat_sum["tx_mean"], nat_sum["ty_mean"]]
        print(
            f"  [{tag}] NATIVE mask75: masked_mse={nat_sum['masked_mse']:.6f} vis={nat_sum['visible_mse']:.6f} "
            f"K={nat_sum['gen_k_mean']:.2f}±{nat_sum['gen_k_std']:.2f} f={nat_sum['focal_mean']:.2f}",
            flush=True,
        )

        sweep = {"native": nat_sum}
        for k in FIXED_KS:
            k_arr = np.full(len(val_ds), k, dtype=np.int64)
            s, _ = eval_model_pass(
                model,
                val_loader,
                device=device,
                val_seed=meta["val_seed"],
                focal_length=meta["focal_length"],
                scale_factor=meta["scale_factor"],
                masking_ratio=0.75,
                forced_k_array=k_arr,
            )
            sweep[f"K{k}"] = s
            print(
                f"  [{tag}] FIXED K={k:3d}: masked_mse={s['masked_mse']:.6f} vis={s['visible_mse']:.6f} full={s['full_mse']:.6f}",
                flush=True,
            )
        results["exp_a_fixed_k_sweep_mask75"][tag] = sweep

        # Prefix interference + slot anatomy
        results["exp_d_prefix_interference"][tag] = analyze_prefix_interference(
            model, val_loader, device=device, val_seed=meta["val_seed"], scale_factor=meta["scale_factor"], max_samples=512
        )

        # Mask 0.0 check on native, K128, K192 (on 1024-sample stratified subset for speed)
        sub1024 = DataLoader(Subset(val_ds, list(range(0, len(val_ds), 4))), batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
        m0 = {}
        for label, fk in [("native", None), ("K128", np.full(1024, 128, np.int64)), ("K192", np.full(1024, 192, np.int64))]:
            s0, _ = eval_model_pass(
                model,
                sub1024,
                device=device,
                val_seed=meta["val_seed"],
                focal_length=meta["focal_length"],
                scale_factor=meta["scale_factor"],
                masking_ratio=0.0,
                forced_k_array=fk,
            )
            m0[label] = s0
        results["exp_e_mask0_check"][tag] = m0
        del model
        torch.cuda.empty_cache()

    # Pass 2: Cross-checkpoint K swap & Camera swap between ep125, ep150, ep312
    print("\n=== PASS 2: CROSS-CHECKPOINT K-SWAP & CAMERA INTERVENTIONS ===", flush=True)
    for tag, ckpt_path in [c for c in CHECKPOINTS if c[0] in ("ep125", "ep150", "ep312")]:
        model, meta = load_ckpt_model(ckpt_path, device)
        k_swaps = {}
        for src_tag in ("ep125", "ep150", "ep312"):
            s, _ = eval_model_pass(
                model,
                val_loader,
                device=device,
                val_seed=meta["val_seed"],
                focal_length=meta["focal_length"],
                scale_factor=meta["scale_factor"],
                masking_ratio=0.75,
                forced_k_array=native_k_by_ckpt[src_tag],
            )
            k_swaps[f"using_K_of_{src_tag}"] = s
            print(f"  [weights={tag}] using K of {src_tag}: masked_mse={s['masked_mse']:.6f} vis={s['visible_mse']:.6f}", flush=True)
        results["exp_b_cross_k_swap_mask75"][tag] = k_swaps

        cam_swaps = {}
        for cam_tag in ("ep125", "ep150", "ep312"):
            s, _ = eval_model_pass(
                model,
                val_loader,
                device=device,
                val_seed=meta["val_seed"],
                focal_length=meta["focal_length"],
                scale_factor=meta["scale_factor"],
                masking_ratio=0.75,
                forced_camera_vec=native_cam_mean_by_ckpt[cam_tag],
            )
            cam_swaps[f"locked_cam_of_{cam_tag}"] = s
            print(f"  [weights={tag}] locked cam of {cam_tag} ({native_cam_mean_by_ckpt[cam_tag][0]:.2f}): masked_mse={s['masked_mse']:.6f}", flush=True)
        results["exp_c_camera_interventions_mask75"][tag] = cam_swaps
        del model
        torch.cuda.empty_cache()

    results["elapsed_sec"] = time.time() - t_start
    results["status"] = "completed"
    write_json_atomic(OUT_DIR / "causal_diagnostic_results.json", results)
    write_json_atomic(OUT_DIR / "completion.json", {"status": "completed", "completed_at": utc_now(), "elapsed_sec": results["elapsed_sec"]})
    print(f"\n[DONE] Saved full causal diagnostic results to {OUT_DIR / 'causal_diagnostic_results.json'} in {results['elapsed_sec']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
