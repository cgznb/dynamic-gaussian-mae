#!/usr/bin/env python3
"""Layer 3 Representation Analysis on Full ImageNet-1K: k-NN & Linear Probing.

Evaluates frozen ViT-Base encoders of the 3 completed 400-epoch ImageNet-1K
Camera GMAE models (fixed, camera_head, camera_token) across 3 readouts:
  - CLS (768-d)
  - Mean Patch (768-d)
  - Mean+CLS (1536-d, L2-normalized concat for k-NN / concat for LP)

Protocol:
1. Extract frozen encoder features once on full ImageNet-1K (1,281,167 train +
   50,000 val, masking_ratio=0.0, standard Resize(256)+CenterCrop(224), bf16),
   caching float16 features to VePFS so all downstream probes run in seconds.
2. Exact GPU cosine-weighted k-NN (DINO/MAE formula, T=0.07, k in {1, 10, 20})
   on full 1.28M train -> 50K val for CLS, Mean, and Mean+CLS.
3. Full 1.28M train -> 50K val MAE-style Linear Probing:
   BatchNorm1d(dim, affine=False) + Linear(dim, 1000), 90 epochs, 10-epoch
   linear warmup + cosine decay, batch_size=4096, weight_decay=0.0, LARS
   optimizer (blr=0.1 -> lr=1.6, plus leak-free 10K train-holdout check over
   blr in {0.05, 0.1, 0.2}; ImageNet val is never used for hyperparameter selection).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

PKG_ROOT = Path("/personal_fast_storage/GMAE/versions/imagenet_camera_ddp_20261130")
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from src.imagenet_camera_gmae import build_imagenet_camera_model
from training.imagenet_data import (
    ImageNetPretrainDataset,
    build_eval_transform,
    build_or_load_imagenet_index,
)

RUN_ROOT = Path("/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_camera_ddp_20261130")
DATA_ROOT = Path("/projects/xts0030/public/datasets/imagenet")
INDEX_CACHE = Path("/projects/xts0030/public/cxx/gaussian_mae/cache/imagenet1k_index_v1.json.gz")
REPORT_DIR = Path("/personal_fast_storage/GMAE/paper/training_reports/20261202_imagenet1k_camera_full_analysis")
EVAL_ROOT = Path("/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet1k_vitb_camera_20261202")
FEAT_ROOT = EVAL_ROOT / "features_in1k_mask0"

VARIANTS = ("fixed", "camera_head", "camera_token")
LABELS = {"fixed": "Fixed Camera", "camera_head": "Camera Head", "camera_token": "Camera Token"}
COLORS = {"fixed": "#2563eb", "camera_head": "#dc2626", "camera_token": "#059669"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_encoder_model(variant: str, device: torch.device):
    ckpt_path = RUN_ROOT / f"{variant}_vitb_mask75_sf1_b4096_seed44" / "best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = build_imagenet_camera_model(
        variant, cfg["model_config"], cfg.get("camera_config")
    )
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device).eval()
    return model


@torch.no_grad()
def extract_split_features(model, dataset, device: torch.device, batch_size: int = 512, num_workers: int = 24):
    n = len(dataset)
    cls_out = torch.empty((n, 768), dtype=torch.float16)
    mean_out = torch.empty((n, 768), dtype=torch.float16)
    labels_out = torch.empty((n,), dtype=torch.int64)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        prefetch_factor=2,
    )
    t0 = time.monotonic()
    offset = 0
    for bidx, (imgs, labels, _) in enumerate(loader):
        bsz = imgs.shape[0]
        imgs = imgs.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            enc_tokens, _, _, _ = model.encode_visible(imgs, masking_ratio=0.0)
            cls_f = enc_tokens[:, 0]
            mean_f = enc_tokens[:, 1:].mean(dim=1)
        cls_out[offset : offset + bsz].copy_(cls_f.to(torch.float16).cpu())
        mean_out[offset : offset + bsz].copy_(mean_f.to(torch.float16).cpu())
        labels_out[offset : offset + bsz].copy_(labels)
        offset += bsz
        if (bidx + 1) % 400 == 0 or offset == n:
            sps = offset / max(1e-6, time.monotonic() - t0)
            print(f"    extracted {offset}/{n} ({sps:.0f} img/s, {time.monotonic()-t0:.1f}s)", flush=True)
    return cls_out, mean_out, labels_out


def get_or_extract_features(variant: str, train_ds, val_ds, device: torch.device):
    vdir = FEAT_ROOT / variant
    vdir.mkdir(parents=True, exist_ok=True)
    done_flag = vdir / "done.json"
    if done_flag.is_file():
        print(f"  [Layer3] Loading cached features for {variant}", flush=True)
        return (
            torch.load(vdir / "train_cls.pt", weights_only=True),
            torch.load(vdir / "train_mean.pt", weights_only=True),
            torch.load(vdir / "train_labels.pt", weights_only=True),
            torch.load(vdir / "val_cls.pt", weights_only=True),
            torch.load(vdir / "val_mean.pt", weights_only=True),
            torch.load(vdir / "val_labels.pt", weights_only=True),
        )

    print(f"  [Layer3] Extracting full ImageNet-1K features for {variant}...", flush=True)
    t0 = time.monotonic()
    model = load_encoder_model(variant, device)
    val_cls, val_mean, val_y = extract_split_features(model, val_ds, device)
    train_cls, train_mean, train_y = extract_split_features(model, train_ds, device)
    del model
    torch.cuda.empty_cache()

    torch.save(train_cls, vdir / "train_cls.pt")
    torch.save(train_mean, vdir / "train_mean.pt")
    torch.save(train_y, vdir / "train_labels.pt")
    torch.save(val_cls, vdir / "val_cls.pt")
    torch.save(val_mean, vdir / "val_mean.pt")
    torch.save(val_y, vdir / "val_labels.pt")
    write_json(done_flag, {"variant": variant, "train_n": len(train_y), "val_n": len(val_y), "elapsed_sec": round(time.monotonic() - t0, 1)})
    print(f"  [Layer3] Cached {variant} features in {time.monotonic()-t0:.1f}s", flush=True)
    return train_cls, train_mean, train_y, val_cls, val_mean, val_y


@torch.no_grad()
def evaluate_knn_gpu(
    train_f: torch.Tensor,
    train_y: torch.Tensor,
    val_f: torch.Tensor,
    val_y: torch.Tensor,
    device: torch.device,
    ks=(1, 10, 20),
    temperature: float = 0.07,
) -> dict:
    """Exact cosine-weighted k-NN over all 1.28M train -> 50K val on A100-80GB."""
    t0 = time.monotonic()
    max_k = max(ks)
    # Normalize in float32, store in float16 on GPU (~2GB for 768d, ~4GB for 1536d)
    tr = F.normalize(train_f.to(device=device, dtype=torch.float32), dim=-1).to(torch.float16)
    ty = train_y.to(device=device, dtype=torch.long)
    va = F.normalize(val_f.to(device=device, dtype=torch.float32), dim=-1).to(torch.float16)
    vy = val_y.to(device=device, dtype=torch.long)

    n_val = va.shape[0]
    n_train = tr.shape[0]
    val_chunk = 512
    train_chunk = 262144

    top1_hits = {k: 0 for k in ks}
    top5_hits = {k: 0 for k in ks}

    for vs in range(0, n_val, val_chunk):
        ve = min(n_val, vs + val_chunk)
        q = va[vs:ve]  # [B, D]
        q_y = vy[vs:ve]
        best_sims = torch.full((ve - vs, max_k), -1e4, device=device, dtype=torch.float32)
        best_lbls = torch.zeros((ve - vs, max_k), device=device, dtype=torch.long)

        for ts in range(0, n_train, train_chunk):
            te = min(n_train, ts + train_chunk)
            sims = torch.matmul(q, tr[ts:te].T).float()  # [B, C]
            c_sims, c_idx = torch.topk(sims, k=max_k, dim=-1, largest=True, sorted=True)
            c_lbls = ty[ts + c_idx]
            merged_sims = torch.cat((best_sims, c_sims), dim=-1)
            merged_lbls = torch.cat((best_lbls, c_lbls), dim=-1)
            best_sims, top_m = torch.topk(merged_sims, k=max_k, dim=-1, largest=True, sorted=True)
            best_lbls = merged_lbls.gather(1, top_m)

        for k in ks:
            ksims = best_sims[:, :k]
            klbls = best_lbls[:, :k]
            weights = torch.exp(ksims / temperature)
            scores = torch.zeros((ve - vs, 1000), device=device, dtype=torch.float32)
            scores.scatter_add_(1, klbls, weights)
            top5 = torch.topk(scores, k=5, dim=-1).indices
            top1_hits[k] += int((top5[:, 0] == q_y).sum().item())
            top5_hits[k] += int((top5 == q_y[:, None]).any(dim=-1).sum().item())

    del tr, va, ty, vy
    torch.cuda.empty_cache()
    out = {
        f"k{k}": {
            "top1": round(100.0 * top1_hits[k] / n_val, 3),
            "top5": round(100.0 * top5_hits[k] / n_val, 3),
        }
        for k in ks
    }
    out["elapsed_sec"] = round(time.monotonic() - t0, 1)
    return out


class LARS(torch.optim.Optimizer):
    """Exact LARS optimizer used by MAE/GMAE linear probing."""

    def __init__(self, params, lr=0.1, weight_decay=0.0, momentum=0.9, trust_coef=0.001):
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, trust_coef=trust_coef)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                dp = p.grad
                if g["weight_decay"] != 0:
                    dp = dp.add(p, alpha=g["weight_decay"])
                if p.ndim > 1:
                    param_norm = torch.norm(p)
                    grad_norm = torch.norm(dp)
                    q = 1.0 if (param_norm == 0 or grad_norm == 0) else g["trust_coef"] * param_norm / grad_norm
                    dp = dp.mul(q)
                state = self.state[p]
                if "mu" not in state:
                    state["mu"] = torch.zeros_like(p)
                mu = state["mu"]
                mu.mul_(g["momentum"]).add_(dp)
                p.add_(mu, alpha=-g["lr"])


def make_stratified_holdout_mask(labels: np.ndarray, per_class: int = 10, seed: int = 44) -> np.ndarray:
    """Select deterministic 10,000-sample (10/class) holdout from train for leak-free LR selection."""
    rng = np.random.default_rng(seed)
    mask = np.zeros(len(labels), dtype=bool)
    for c in range(1000):
        idx = np.flatnonzero(labels == c)
        chosen = rng.choice(idx, size=min(per_class, len(idx)), replace=False)
        mask[chosen] = True
    return mask


def train_linear_probe(
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    eval_x: torch.Tensor,
    eval_y: torch.Tensor,
    device: torch.device,
    *,
    blr: float = 0.1,
    epochs: int = 90,
    warmup_epochs: int = 10,
    batch_size: int = 4096,
    seed: int = 44,
) -> dict:
    """MAE-style BN(affine=False) + Linear + LARS cosine linear probe on cached features."""
    torch.manual_seed(seed)
    t0 = time.monotonic()
    dim = train_x.shape[1]
    n_train = train_x.shape[0]
    steps_per_epoch = n_train // batch_size
    total_steps = steps_per_epoch * epochs
    warmup_steps = steps_per_epoch * warmup_epochs
    peak_lr = blr * batch_size / 256.0

    # Keep feature matrices on A100-80GB for blazing-fast 90-epoch probing (~20s!)
    tx = train_x.to(device=device, dtype=torch.float16)
    ty = train_y.to(device=device, dtype=torch.long)
    ex = eval_x.to(device=device, dtype=torch.float16)
    ey = eval_y.to(device=device, dtype=torch.long)

    head = nn.Sequential(
        nn.BatchNorm1d(dim, affine=False, eps=1e-6),
        nn.Linear(dim, 1000),
    ).to(device)
    nn.init.trunc_normal_(head[1].weight, std=0.01)
    nn.init.zeros_(head[1].bias)

    opt = LARS(head.parameters(), lr=peak_lr, weight_decay=0.0, momentum=0.9)
    gen = torch.Generator(device=device).manual_seed(seed)

    step = 0
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(n_train, device=device, generator=gen)
        for b in range(steps_per_epoch):
            if step < warmup_steps:
                lr = peak_lr * float(step + 1) / max(1, warmup_steps)
            else:
                prog = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr = 0.5 * peak_lr * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr

            idx = perm[b * batch_size : (b + 1) * batch_size]
            xb = tx[idx].float()
            yb = ty[idx]
            logits = head(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1

    # Evaluate final epoch (and record top1/top5)
    head.eval()
    top1, top5, total = 0, 0, ex.shape[0]
    with torch.no_grad():
        for s in range(0, total, 4096):
            e = min(total, s + 4096)
            logits = head(ex[s:e].float())
            t5 = torch.topk(logits, k=5, dim=-1).indices
            top1 += int((t5[:, 0] == ey[s:e]).sum().item())
            top5 += int((t5 == ey[s:e, None]).any(dim=-1).sum().item())

    del tx, ty, ex, ey, head, opt
    torch.cuda.empty_cache()
    return {
        "blr": blr,
        "peak_lr": peak_lr,
        "epochs": epochs,
        "top1": round(100.0 * top1 / total, 3),
        "top5": round(100.0 * top5 / total, 3),
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }


def make_concat_readout(cls_f: torch.Tensor, mean_f: torch.Tensor) -> torch.Tensor:
    c = F.normalize(cls_f.float(), dim=-1).to(torch.float16)
    m = F.normalize(mean_f.float(), dim=-1).to(torch.float16)
    return torch.cat((m, c), dim=-1)


def plot_layer3(summary: dict):
    readouts = ("cls", "mean", "mean_cls")
    r_labels = {"cls": "CLS (768d)", "mean": "Mean Patch (768d)", "mean_cls": "Mean+CLS (1536d)"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), dpi=160)

    x = np.arange(len(readouts))
    w = 0.25
    for i, v in enumerate(VARIANTS):
        knn_vals = [summary["results"][v]["knn"][r]["k20"]["top1"] for r in readouts]
        lp_vals = [summary["results"][v]["linear_probe_standard_blr01"][r]["top1"] for r in readouts]
        b1 = axes[0].bar(x + (i - 1) * w, knn_vals, width=w, label=LABELS[v], color=COLORS[v], alpha=0.9)
        b2 = axes[1].bar(x + (i - 1) * w, lp_vals, width=w, label=LABELS[v], color=COLORS[v], alpha=0.9)
        for rect in b1:
            axes[0].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.3, f"{rect.get_height():.1f}", ha="center", va="bottom", fontsize=8)
        for rect in b2:
            axes[1].text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 0.3, f"{rect.get_height():.1f}", ha="center", va="bottom", fontsize=8)

    for ax, title in zip(axes, ("ImageNet-1K k-NN Top-1 (k=20, 1.28M->50K)", "ImageNet-1K Linear Probe Top-1 (90ep LARS, Frozen 1-View)")):
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([r_labels[r] for r in readouts])
        ax.set_ylabel("Top-1 Accuracy (%)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend()

    fig.suptitle("ImageNet-1K Frozen ViT-Base Representation Quality Across Camera Variants", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(REPORT_DIR / "layer3_representation_comparison.png")
    plt.close(fig)
    print("[Layer3] Saved layer3_representation_comparison.png", flush=True)


def main() -> int:
    t0 = time.monotonic()
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    index_payload = build_or_load_imagenet_index(
        DATA_ROOT, cache_path=INDEX_CACHE, strict_imagenet1k=True, is_rank0=True
    )
    train_ds = ImageNetPretrainDataset(DATA_ROOT, index_payload["train"], build_eval_transform(224))
    val_ds = ImageNetPretrainDataset(DATA_ROOT, index_payload["val"], build_eval_transform(224))

    all_results = {}
    holdout_mask = None

    for v in VARIANTS:
        print(f"\n================ Layer 3: {v} ================", flush=True)
        tr_cls, tr_mean, tr_y, va_cls, va_mean, va_y = get_or_extract_features(v, train_ds, val_ds, device)
        tr_mc = make_concat_readout(tr_cls, tr_mean)
        va_mc = make_concat_readout(va_cls, va_mean)

        if holdout_mask is None:
            holdout_mask = make_stratified_holdout_mask(tr_y.numpy(), per_class=10, seed=44)
        keep_mask = ~holdout_mask

        readout_map = {
            "cls": (tr_cls, va_cls),
            "mean": (tr_mean, va_mean),
            "mean_cls": (tr_mc, va_mc),
        }

        knn_res = {}
        lp_std_res = {}
        lp_tuned_res = {}

        for rname, (tx, vx) in readout_map.items():
            # 1. k-NN
            k_out = evaluate_knn_gpu(tx, tr_y, vx, va_y, device)
            knn_res[rname] = k_out
            print(f"  [k-NN {v}/{rname}] k1={k_out['k1']['top1']:.2f}% k10={k_out['k10']['top1']:.2f}% k20={k_out['k20']['top1']:.2f}% (top5={k_out['k20']['top5']:.2f}%)", flush=True)

            # 2. Leak-free BLR selection on 10K train holdout (blr in {0.05, 0.1, 0.2})
            holdout_scores = {}
            for blr in (0.05, 0.1, 0.2):
                hs = train_linear_probe(
                    tx[keep_mask], tr_y[keep_mask], tx[holdout_mask], tr_y[holdout_mask],
                    device, blr=blr, epochs=90, warmup_epochs=10, batch_size=4096, seed=44,
                )
                holdout_scores[str(blr)] = hs["top1"]
            best_blr = float(max(holdout_scores.items(), key=lambda kv: kv[1])[0])

            # 3. Full 1.28M train -> 50K val at standard MAE blr=0.1
            std_lp = train_linear_probe(
                tx, tr_y, vx, va_y, device, blr=0.1, epochs=90, warmup_epochs=10, batch_size=4096, seed=44
            )
            lp_std_res[rname] = std_lp

            # If holdout selected a different blr, also train full 1.28M at best_blr
            if abs(best_blr - 0.1) > 1e-9:
                tuned_lp = train_linear_probe(
                    tx, tr_y, vx, va_y, device, blr=best_blr, epochs=90, warmup_epochs=10, batch_size=4096, seed=44
                )
            else:
                tuned_lp = dict(std_lp)
            tuned_lp["holdout_blr_scores"] = holdout_scores
            tuned_lp["selected_blr"] = best_blr
            lp_tuned_res[rname] = tuned_lp
            print(f"  [LP {v}/{rname}] std(blr=0.1) Top1={std_lp['top1']:.2f}% Top5={std_lp['top5']:.2f}% | holdout_best(blr={best_blr}) Top1={tuned_lp['top1']:.2f}%", flush=True)

        all_results[v] = {
            "knn": knn_res,
            "linear_probe_standard_blr01": lp_std_res,
            "linear_probe_holdout_selected": lp_tuned_res,
        }
        del tr_cls, tr_mean, tr_mc, va_cls, va_mean, va_mc
        torch.cuda.empty_cache()

    summary = {
        "generated_at": utc_now(),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "protocol": {
            "dataset": "ImageNet-1K (1,281,167 train / 50,000 val)",
            "masking_ratio": 0.0,
            "feature_view": "1-view Resize(256)+CenterCrop(224), frozen ViT-Base encoder",
            "knn": "Exact cosine-weighted k-NN (T=0.07, k=1,10,20)",
            "linear_probe": "BN(affine=False)+Linear, LARS(momentum=0.9, wd=0), 90ep (warmup 10), batch=4096; holdout BLR selection on 10K train split (val never used for selection)",
            "note_vs_online_mae_lp": "Cached 1-view linear probing is strictly matched across all 3 models; online RandomResizedCrop 90ep probing (paper Table 1 61.9%) adds online data augmentation.",
        },
        "results": all_results,
    }
    write_json(REPORT_DIR / "layer3_summary.json", summary)
    write_json(EVAL_ROOT / "layer3_summary.json", summary)
    plot_layer3(summary)
    print(f"=== LAYER 3 COMPLETE in {time.monotonic() - t0:.1f}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
