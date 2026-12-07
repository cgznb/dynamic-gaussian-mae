"""Metric estimators copied verbatim from the sealed historical 20261202 suite.

Only orchestration, family decoding, variable-K cuts, and provenance differ.
This local torchvision Inception score is rFID, not pytorch-fid/TF-FID.
"""
from __future__ import annotations
import hashlib
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy import linalg
from scipy.io import loadmat
from skimage.filters import sobel
import torch
from torch import nn
import torch.nn.functional as F
import torchvision.models as tv_models
sys.path.insert(0, os.environ.get("GMAE_BSDS_VENDOR", "/projects/xts0030/public/cxx/planned_tasks/gmae_decoder_layers_six_models_20261121/vendor/py-bsds500"))
from bsds.evaluate_boundaries import evaluate_boundaries_bin
THRESHOLDS = np.arange(1, 100, dtype=np.float64) / 100.0
IMG_SIZE = 224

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



def file_seed(key: str, seed: int = 1044) -> int:
    return int.from_bytes(hashlib.sha256(f"{seed}\0{key}".encode()).digest()[:8], "little") % (2**31 - 1)



def load_letterboxed(path: Path, size: int = IMG_SIZE):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = min(size / w, size / h)
    nw = max(1, round(w * scale))
    nh = max(1, round(h * scale))
    left = (size - nw) // 2
    top = (size - nh) // 2
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(img.resize((nw, nh), Image.Resampling.BICUBIC), (left, top))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    geom = {"original_wh": [w, h], "content_ltrb": [left, top, left + nw, top + nh]}
    return arr, geom



def unletterbox(array: np.ndarray, geom: dict, nearest: bool = False) -> np.ndarray:
    l, t, r, b = geom["content_ltrb"]
    crop = np.asarray(array)[t:b, l:r]
    mode = Image.Resampling.NEAREST if nearest else Image.Resampling.BILINEAR
    return np.asarray(
        Image.fromarray(crop.astype(np.float32), mode="F").resize(tuple(geom["original_wh"]), mode),
        dtype=np.float32,
    )



def edge_strength(layer_map: np.ndarray, layers: int) -> np.ndarray:
    rank = layer_map.astype(np.float32) / float(layers)
    edge = np.zeros_like(rank)
    dy = np.abs(rank[1:] - rank[:-1])
    dx = np.abs(rank[:, 1:] - rank[:, :-1])
    edge[1:] = np.maximum(edge[1:], dy)
    edge[:-1] = np.maximum(edge[:-1], dy)
    edge[:, 1:] = np.maximum(edge[:, 1:], dx)
    edge[:, :-1] = np.maximum(edge[:, :-1], dx)
    return edge



def sobel_strength(rgb: np.ndarray) -> np.ndarray:
    gray = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    return np.clip(sobel(gray), 0.0, 1.0).astype(np.float32)



def segmentation_counts(pred_bool: np.ndarray, gt_label: np.ndarray) -> dict:
    valid = gt_label != 255
    truth = (gt_label > 0) & valid
    pred = pred_bool.astype(bool) & valid
    inter = int((pred & truth).sum())
    union = int((pred | truth).sum())
    p = int(pred.sum())
    t = int(truth.sum())
    return {
        "intersection": inter,
        "union": union,
        "pred_fg": p,
        "true_fg": t,
        "valid_pixels": int(valid.sum()),
        "iou": inter / union if union else 1.0,
        "dice": 2 * inter / (p + t) if (p + t) else 1.0,
    }



def bbox_from_mask(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))



def box_iou(b1, b2) -> float:
    if b1 is None or b2 is None:
        return 0.0
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return float(inter / union) if union > 0 else 0.0



def load_voc_gt_boxes(xml_path: Path) -> list[tuple[float, float, float, float]]:
    root = ET.parse(xml_path).getroot()
    boxes = []
    for obj in root.findall("object"):
        bb = obj.find("bndbox")
        if bb is None:
            continue
        boxes.append((
            float(bb.findtext("xmin")) - 1.0,
            float(bb.findtext("ymin")) - 1.0,
            float(bb.findtext("xmax")),
            float(bb.findtext("ymax")),
        ))
    return boxes



def _score_bsds_one(args):
    cv2.setNumThreads(1)
    ann_path, edges_dict, rgb_orig = args
    raw = loadmat(ann_path)["groundTruth"]
    gt = [raw[0, i]["Boundaries"][0, 0].astype(bool) for i in range(raw.shape[1])]
    res = {}
    for mk, edge in edges_dict.items():
        cache = {}
        counts = []
        for thr in THRESHOLDS:
            binary = edge >= thr
            k = np.packbits(binary).tobytes()
            if k not in cache:
                cache[k] = np.array(
                    evaluate_boundaries_bin(binary, gt, max_dist=0.0075, apply_thinning=True),
                    dtype=np.float64,
                )
            counts.append(cache[k])
        res[mk] = np.stack(counts)
    gray = cv2.cvtColor(np.uint8(np.clip(rgb_orig * 255.0, 0, 255)), cv2.COLOR_RGB2GRAY)
    canny = cv2.Canny(gray, 25, 51) > 0
    res["reconstruction_canny_fixed"] = np.array(evaluate_boundaries_bin(canny, gt, max_dist=0.0075, apply_thinning=True), dtype=np.float64)
    return res



def precision_recall(counts: np.ndarray):
    counts = np.asarray(counts, dtype=np.float64)
    cr, sr, cp, sp = np.moveaxis(counts, -1, 0)
    r = cr / np.maximum(sr, 1.0)
    p = cp / np.maximum(sp, 1.0)
    f = 2 * p * r / (p + r + ((p + r) == 0))
    return r, p, f



def interpolated_max_f(recall, precision, thresholds=THRESHOLDS):
    best = (-1.0, float(thresholds[0]), float(recall[0]), float(precision[0]))
    for i in range(1, len(thresholds)):
        d = np.linspace(0.0, 1.0, 100)
        r = recall[i] * d + recall[i - 1] * (1.0 - d)
        p = precision[i] * d + precision[i - 1] * (1.0 - d)
        f = 2 * p * r / (p + r + ((p + r) == 0))
        j = int(np.argmax(f))
        if f[j] > best[0]:
            best = (float(f[j]), float(thresholds[i] * d[j] + thresholds[i - 1] * (1.0 - d[j])), float(r[j]), float(p[j]))
    return {"f1": best[0], "threshold": best[1], "recall": best[2], "precision": best[3]}



def summarize_boundaries(per_image: list[np.ndarray]) -> dict:
    data = np.asarray(per_image, dtype=np.float64)  # [N, 99, 4]
    r, p, _ = precision_recall(data.sum(0))
    ods = interpolated_max_f(r, p)
    sample_f = precision_recall(data)[2]
    best_idx = np.argmax(sample_f, axis=1)
    best_counts = data[np.arange(len(data)), best_idx].sum(0)
    _, _, fb = precision_recall(best_counts)
    unique, rev = np.unique(r[::-1], return_index=True)
    indices = len(r) - 1 - rev
    if len(unique) > 1:
        interp = np.interp(np.arange(101) / 100.0, unique, p[indices], left=0.0, right=0.0)
        ap = float(interp.sum() * 0.01)
    else:
        ap = 0.0
    return {
        "ods": float(ods["f1"]),
        "ois": float(fb),
        "ap": ap,
        "ods_threshold": float(ods["threshold"]),
    }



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



def make_concat_readout(cls_f: torch.Tensor, mean_f: torch.Tensor) -> torch.Tensor:
    c = F.normalize(cls_f.float(), dim=-1).to(torch.float16)
    m = F.normalize(mean_f.float(), dim=-1).to(torch.float16)
    return torch.cat((m, c), dim=-1)


