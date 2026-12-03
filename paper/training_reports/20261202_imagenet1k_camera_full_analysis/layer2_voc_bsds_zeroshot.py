#!/usr/bin/env python3
"""Layer 2 Zero-Shot Gaussian Downstream Evaluation on PASCAL VOC 2012 & BSDS500.

Evaluates the completed 400-epoch ImageNet-1K ViT-Base Camera GMAE models
(fixed, camera_head, camera_token) under the paper Section 4.3 complete-image
inference protocol (masking_ratio=0.0, 224x224, scale_factor=1.0, native
predicted camera preserved):
1. PASCAL VOC 2012 val (1,449 images):
   - Depth-ordered cumulative Gaussian layering for L in {4, 8, 16, 32, 64}
   - Filename-seeded random Gaussian permutation control (random_L16)
   - Foreground complement sensitivity (reported separately, never tuned on GT)
   - Single-object detection bbox IoU / CorLoc@0.5 (Paper Table 3 style)
2. BSDS500 test (200 images):
   - Official py-bsds500 boundary evaluation (max_dist=0.0075, thinning=True,
     99 thresholds 0.01..0.99): ODS, OIS, AP
   - Depth-ordered layers L in {4, 8, 16, 32, 64}, random_L16 control,
     reconstruction Sobel control, and fixed Canny (25/51) control.
"""
from __future__ import annotations

import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.io import loadmat
from skimage.filters import sobel
import torch

PKG_ROOT = Path("/personal_fast_storage/GMAE/versions/imagenet_camera_ddp_20261130")
BSDS_VENDOR = Path("/projects/xts0030/public/cxx/planned_tasks/gmae_decoder_layers_six_models_20261121/vendor/py-bsds500")
for p in (str(PKG_ROOT), str(BSDS_VENDOR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from bsds.evaluate_boundaries import evaluate_boundaries_bin
from src.imagenet_camera_gmae import build_imagenet_camera_model

RUN_ROOT = Path("/projects/xts0030/public/cxx/gaussian_mae/runs/imagenet1k_vitb_camera_ddp_20261130")
VOC_ROOT = Path("/projects/xts0030/public/datasets/voc2012/VOCdevkit/VOC2012")
BSDS_ROOT = Path("/projects/xts0030/public/datasets/bsds500/BSR/BSDS500/data")
REPORT_DIR = Path("/personal_fast_storage/GMAE/paper/training_reports/20261202_imagenet1k_camera_full_analysis")
EVAL_ROOT = Path("/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet1k_vitb_camera_20261202")

VARIANTS = ("fixed", "camera_head", "camera_token")
LABELS = {"fixed": "Fixed Camera", "camera_head": "Camera Head", "camera_token": "Camera Token"}
COLORS = {"fixed": "#2563eb", "camera_head": "#dc2626", "camera_token": "#059669"}
LAYERS = (4, 8, 16, 32, 64)
THRESHOLDS = np.arange(1, 100, dtype=np.float64) / 100.0
RGB_CHANGE_THRESHOLD = 0.02
IMG_SIZE = 224


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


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


def load_model(variant: str, device: torch.device):
    ckpt_path = RUN_ROOT / f"{variant}_vitb_mask75_sf1_b4096_seed44" / "best.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = build_imagenet_camera_model(
        variant, cfg["model_config"], cfg.get("camera_config")
    )
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device).eval()
    return model, float(cfg["focal_length"]), float(cfg["scale_factor"])


@torch.no_grad()
def predict_gaussians_and_camera(model, img_hwc: np.ndarray, fl: float, sf: float, device: torch.device):
    x = torch.from_numpy(img_hwc).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)
    encoded_tokens, _, _, unmasked_indices = model.encode_visible(x, masking_ratio=0.0)
    decoder_tokens = model.enc_to_dec(encoded_tokens)
    unmasked_dec = decoder_tokens[:, 1:] if model.pool == "cls" else decoder_tokens
    visible_pos = model.decoder_pos_embedding[:, unmasked_indices[0]]
    unmasked_dec = unmasked_dec + visible_pos
    g_tokens = model.gaussian_tokens.unsqueeze(0).to(device=device, dtype=unmasked_dec.dtype)
    decoded = model.decoder(torch.cat((unmasked_dec, g_tokens), dim=1))
    vis_cnt = unmasked_dec.shape[1]
    cam_params = model._predict_camera_parameters(encoded_tokens, decoded, vis_cnt)
    camera = None if cam_params is None else model._camera_from_parameters(cam_params, fl)[0]
    g_raw = model.to_gaussians(decoded[:, vis_cnt:])[0].float()
    means, quats, scales, opacities, colors = model.decode_gaussian_params(g_raw, sf)
    return means, quats, scales, opacities, colors, camera


@torch.no_grad()
def compute_layer_maps_for_image(
    model,
    means: torch.Tensor,
    quats: torch.Tensor,
    scales: torch.Tensor,
    opacities: torch.Tensor,
    colors: torch.Tensor,
    camera: torch.Tensor | None,
    fl: float,
    key: str,
) -> dict:
    """Exact bit-identical cumulative layering for L in {4,8,16,32,64} + random_L16.

    Because K=512 is divisible by 64, the 64 cumulative renders for L=64
    (cuts 8, 16, ..., 512) contain all exact cuts for L=32, 16, 8, 4.
    """
    k_total = means.shape[0]
    assert k_total == 512, f"Expected K=512, got {k_total}"
    device = means.device
    white = torch.ones((IMG_SIZE, IMG_SIZE, 3), device=device, dtype=torch.float32)

    # 1. Depth order: ascending camera-space z (near to far)
    depth_order = torch.argsort(means[:, 2], dim=0, descending=False)
    m_d = means[depth_order]
    q_d = quats[depth_order]
    s_d = scales[depth_order]
    o_d = opacities[depth_order]
    c_d = colors[depth_order]

    cum_renders = []
    for step_idx in range(1, 65):
        cut = step_idx * 8  # exact floor(step_idx * 512 / 64)
        rgb, _, _ = model.rasterize(
            m_d[:cut], q_d[:cut], s_d[:cut], o_d[:cut], c_d[:cut],
            focal_length=fl, camera=camera,
        )
        cum_renders.append(rgb[0].clamp(0.0, 1.0))

    out = {"reconstruction": cum_renders[-1].cpu().numpy()}
    for L in LAYERS:
        stride = 64 // L
        layer_map = torch.zeros((IMG_SIZE, IMG_SIZE), device=device, dtype=torch.uint8)
        prev = white
        for j in range(L):
            curr = cum_renders[(j + 1) * stride - 1]
            diff = (curr - prev).abs().mean(dim=-1)
            layer_map = torch.where(diff > RGB_CHANGE_THRESHOLD, torch.tensor(j + 1, device=device, dtype=torch.uint8), layer_map)
            prev = curr
        out[f"depth_L{L}"] = layer_map.cpu().numpy()

    # 2. Random control (L=16, filename-seeded permutation, native depth retained)
    rng = np.random.default_rng(file_seed(key, seed=1044))
    perm = torch.from_numpy(rng.permutation(k_total)).to(device=device, dtype=torch.long)
    m_r, q_r, s_r, o_r, c_r = means[perm], quats[perm], scales[perm], opacities[perm], colors[perm]
    layer_map_r = torch.zeros((IMG_SIZE, IMG_SIZE), device=device, dtype=torch.uint8)
    prev = white
    for j in range(16):
        cut = (j + 1) * 32
        rgb, _, _ = model.rasterize(
            m_r[:cut], q_r[:cut], s_r[:cut], o_r[:cut], c_r[:cut],
            focal_length=fl, camera=camera,
        )
        curr = rgb[0].clamp(0.0, 1.0)
        diff = (curr - prev).abs().mean(dim=-1)
        layer_map_r = torch.where(diff > RGB_CHANGE_THRESHOLD, torch.tensor(j + 1, device=device, dtype=torch.uint8), layer_map_r)
        prev = curr
    out["random_L16"] = layer_map_r.cpu().numpy()
    return out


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


def evaluate_voc(models: dict, device: torch.device) -> tuple[dict, dict]:
    names = (VOC_ROOT / "ImageSets/Segmentation/val.txt").read_text().split()
    print(f"=== Layer 2.1: PASCAL VOC 2012 Val ({len(names)} images, mask=0.0) ===", flush=True)
    vis_picks = [names[10], names[120], names[450], names[900]]
    vis_cache = {n: {} for n in vis_picks}
    all_res = {}

    for v in VARIANTS:
        t0 = time.monotonic()
        model, fl, sf = models[v]
        method_keys = [f"depth_L{L}" for L in LAYERS] + [f"depth_L{L}_complement" for L in LAYERS] + ["random_L16"]
        acc = {mk: {"iou": [], "dice": [], "inter": 0, "union": 0, "p": 0, "t": 0} for mk in method_keys}
        det_ious_l16 = []
        det_corloc50_l16 = []
        det_single_ious_l16 = []

        for idx, name in enumerate(names):
            img_path = VOC_ROOT / "JPEGImages" / f"{name}.jpg"
            seg_path = VOC_ROOT / "SegmentationClass" / f"{name}.png"
            xml_path = VOC_ROOT / "Annotations" / f"{name}.xml"
            img_hwc, geom = load_letterboxed(img_path)
            gt_seg = np.asarray(Image.open(seg_path))
            gt_boxes = load_voc_gt_boxes(xml_path) if xml_path.is_file() else []

            means, quats, scales, opacities, colors, cam = predict_gaussians_and_camera(
                model, img_hwc, fl, sf, device
            )
            maps = compute_layer_maps_for_image(
                model, means, quats, scales, opacities, colors, cam, fl, key=f"voc2012/val/{name}.jpg"
            )
            for L in LAYERS:
                ranks = unletterbox(maps[f"depth_L{L}"].astype(np.float32) / L, geom, nearest=True)
                fg = ranks > 0.5
                c = segmentation_counts(fg, gt_seg)
                a = acc[f"depth_L{L}"]
                a["iou"].append(c["iou"]); a["dice"].append(c["dice"])
                a["inter"] += c["intersection"]; a["union"] += c["union"]
                a["p"] += c["pred_fg"]; a["t"] += c["true_fg"]

                cc = segmentation_counts(~fg, gt_seg)
                ac = acc[f"depth_L{L}_complement"]
                ac["iou"].append(cc["iou"]); ac["dice"].append(cc["dice"])
                ac["inter"] += cc["intersection"]; ac["union"] += cc["union"]
                ac["p"] += cc["pred_fg"]; ac["t"] += cc["true_fg"]

                if L == 16:
                    pred_box = bbox_from_mask(fg)
                    if gt_boxes:
                        best_biou = max(box_iou(pred_box, gb) for gb in gt_boxes)
                        det_ious_l16.append(best_biou)
                        det_corloc50_l16.append(1.0 if best_biou >= 0.5 else 0.0)
                        if len(gt_boxes) == 1:
                            det_single_ious_l16.append(best_biou)
                    if name in vis_cache:
                        if "gt_img" not in vis_cache[name]:
                            vis_cache[name]["gt_img"] = np.asarray(Image.open(img_path).convert("RGB"))
                            vis_cache[name]["gt_mask"] = ((gt_seg > 0) & (gt_seg != 255)).astype(np.float32)
                        vis_cache[name][v] = fg.astype(np.float32)

            ranks_r = unletterbox(maps["random_L16"].astype(np.float32) / 16.0, geom, nearest=True)
            cr = segmentation_counts(ranks_r > 0.5, gt_seg)
            ar = acc["random_L16"]
            ar["iou"].append(cr["iou"]); ar["dice"].append(cr["dice"])
            ar["inter"] += cr["intersection"]; ar["union"] += cr["union"]
            ar["p"] += cr["pred_fg"]; ar["t"] += cr["true_fg"]

            if (idx + 1) % 300 == 0 or (idx + 1) == len(names):
                print(f"  [VOC {v}] {idx+1}/{len(names)} ({time.monotonic()-t0:.1f}s) L16 mIoU={100*np.mean(acc['depth_L16']['iou']):.2f}%", flush=True)

        summary = {"samples": len(names), "elapsed_sec": round(time.monotonic() - t0, 1), "methods": {}}
        for mk, a in acc.items():
            summary["methods"][mk] = {
                "mean_image_iou": float(np.mean(a["iou"])),
                "mean_image_dice": float(np.mean(a["dice"])),
                "pooled_iou": float(a["inter"] / max(1, a["union"])),
                "pooled_dice": float(2 * a["inter"] / max(1, a["p"] + a["t"])),
            }
        summary["detection_L16"] = {
            "mean_best_box_iou_all": float(np.mean(det_ious_l16)) if det_ious_l16 else 0.0,
            "corloc_at_50_all": float(np.mean(det_corloc50_l16)) if det_corloc50_l16 else 0.0,
            "single_object_count": len(det_single_ious_l16),
            "single_object_mean_box_iou": float(np.mean(det_single_ious_l16)) if det_single_ious_l16 else 0.0,
            "single_object_corloc_at_50": float(np.mean([x >= 0.5 for x in det_single_ious_l16])) if det_single_ious_l16 else 0.0,
        }
        all_res[v] = summary
        print(f"[VOC {v} DONE] L16 IoU={100*summary['methods']['depth_L16']['mean_image_iou']:.2f}% Dice={100*summary['methods']['depth_L16']['mean_image_dice']:.2f}% RandIoU={100*summary['methods']['random_L16']['mean_image_iou']:.2f}% SingleObjBoxIoU={100*summary['detection_L16']['single_object_mean_box_iou']:.2f}%", flush=True)
    return all_res, vis_cache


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


def evaluate_bsds(models: dict, device: torch.device) -> tuple[dict, dict]:
    img_paths = sorted((BSDS_ROOT / "images/test").glob("*.jpg"))
    print(f"=== Layer 2.2: BSDS500 Test ({len(img_paths)} images, mask=0.0, 32 CPU workers) ===", flush=True)
    vis_picks = [img_paths[5].stem, img_paths[40].stem, img_paths[105].stem, img_paths[160].stem]
    vis_cache = {s: {} for s in vis_picks}
    all_res = {}

    for v in VARIANTS:
        t0 = time.monotonic()
        model, fl, sf = models[v]
        tasks = []
        for p in img_paths:
            stem = p.stem
            ann = BSDS_ROOT / "groundTruth/test" / f"{stem}.mat"
            img_hwc, geom = load_letterboxed(p)
            means, quats, scales, opacities, colors, cam = predict_gaussians_and_camera(
                model, img_hwc, fl, sf, device
            )
            maps = compute_layer_maps_for_image(
                model, means, quats, scales, opacities, colors, cam, fl, key=f"bsds500/test/{p.name}"
            )
            edges = {f"depth_L{L}": unletterbox(edge_strength(maps[f"depth_L{L}"], L), geom) for L in LAYERS}
            edges["random_L16"] = unletterbox(edge_strength(maps["random_L16"], 16), geom)
            edges["reconstruction_sobel"] = unletterbox(sobel_strength(maps["reconstruction"]), geom)
            rgb_orig = np.stack([unletterbox(maps["reconstruction"][..., c], geom) for c in range(3)], axis=-1)
            tasks.append((str(ann), edges, rgb_orig))

            if stem in vis_cache:
                if "gt_img" not in vis_cache[stem]:
                    vis_cache[stem]["gt_img"] = np.asarray(Image.open(p).convert("RGB"))
                    raw = loadmat(ann)["groundTruth"]
                    vis_cache[stem]["gt_edge"] = np.mean(
                        [raw[0, i]["Boundaries"][0, 0].astype(np.float32) for i in range(raw.shape[1])],
                        axis=0,
                    )
                vis_cache[stem][v] = edges["depth_L16"]

        t_inf = time.monotonic() - t0
        print(f"  [BSDS {v}] GPU inference done in {t_inf:.1f}s; scoring with 32 CPU workers...", flush=True)
        with concurrent.futures.ProcessPoolExecutor(max_workers=32) as pool:
            scored = list(pool.map(_score_bsds_one, tasks))

        methods = {}
        for mk in scored[0].keys():
            if mk == "reconstruction_canny_fixed":
                r, p_v, f = precision_recall(np.stack([s[mk] for s in scored]).sum(0))
                methods[mk] = {"f1": float(f), "recall": float(r), "precision": float(p_v)}
            else:
                methods[mk] = summarize_boundaries([s[mk] for s in scored])

        all_res[v] = {
            "samples": len(img_paths),
            "elapsed_sec": round(time.monotonic() - t0, 1),
            "methods": methods,
        }
        m16 = methods["depth_L16"]
        mr = methods["random_L16"]
        ms = methods["reconstruction_sobel"]
        print(f"[BSDS {v} DONE] L16 ODS={m16['ods']:.4f} OIS={m16['ois']:.4f} AP={m16['ap']:.4f} | RandL16 ODS={mr['ods']:.4f} | Sobel ODS={ms['ods']:.4f}", flush=True)
    return all_res, vis_cache


def plot_layer2_figures(voc_res: dict, bsds_res: dict, voc_vis: dict, bsds_vis: dict):
    # 1. Layer scaling plot (Paper Fig. 8 style)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=160)
    ls = list(LAYERS)
    for v in VARIANTS:
        axes[0].plot(ls, [100 * voc_res[v]["methods"][f"depth_L{L}"]["mean_image_iou"] for L in ls], marker="o", label=LABELS[v], color=COLORS[v], lw=2)
        axes[1].plot(ls, [bsds_res[v]["methods"][f"depth_L{L}"]["ods"] for L in ls], marker="o", label=LABELS[v], color=COLORS[v], lw=2)
        axes[2].plot(ls, [bsds_res[v]["methods"][f"depth_L{L}"]["ap"] for L in ls], marker="o", label=LABELS[v], color=COLORS[v], lw=2)

    axes[0].set_title("PASCAL VOC 2012 Zero-Shot FG IoU (%)")
    axes[0].set_xlabel("Depth Layers L"); axes[0].set_ylabel("Mean Image IoU (%)"); axes[0].set_xscale("log", base=2); axes[0].set_xticks(ls); axes[0].set_xticklabels(ls); axes[0].grid(alpha=0.3); axes[0].legend()
    axes[1].set_title("BSDS500 Zero-Shot Edge ODS")
    axes[1].set_xlabel("Depth Layers L"); axes[1].set_ylabel("ODS F1"); axes[1].set_xscale("log", base=2); axes[1].set_xticks(ls); axes[1].set_xticklabels(ls); axes[1].grid(alpha=0.3); axes[1].legend()
    axes[2].set_title("BSDS500 Zero-Shot Edge AP")
    axes[2].set_xlabel("Depth Layers L"); axes[2].set_ylabel("AP"); axes[2].set_xscale("log", base=2); axes[2].set_xticks(ls); axes[2].set_xticklabels(ls); axes[2].grid(alpha=0.3); axes[2].legend()

    fig.suptitle("ImageNet-1K GMAE Zero-Shot Gaussian Layering vs Depth Granularity (mask=0.0)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(REPORT_DIR / "layer2_voc_bsds_layer_scaling.png")
    plt.close(fig)

    # 2. Qualitative VOC + BSDS visual panel
    fig, axes = plt.subplots(8, 5, figsize=(13, 19), dpi=130)
    voc_names = list(voc_vis.keys())
    bsds_names = list(bsds_vis.keys())
    titles_voc = ["VOC Image", "GT Foreground", "Fixed (L16)", "Camera Head (L16)", "Camera Token (L16)"]
    for r, n in enumerate(voc_names):
        d = voc_vis[n]
        cols = [d["gt_img"], d["gt_mask"], d["fixed"], d["camera_head"], d["camera_token"]]
        for c in range(5):
            if c == 0:
                axes[r, c].imshow(cols[c])
            else:
                axes[r, c].imshow(cols[c], cmap="gray", vmin=0, vmax=1)
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(titles_voc[c], fontsize=10, fontweight="bold")

    titles_bsds = ["BSDS500 Image", "GT Boundaries", "Fixed (L16 Edge)", "Camera Head (L16)", "Camera Token (L16)"]
    for i, n in enumerate(bsds_names):
        r = i + 4
        d = bsds_vis[n]
        cols = [d["gt_img"], d["gt_edge"], d["fixed"], d["camera_head"], d["camera_token"]]
        for c in range(5):
            if c == 0:
                axes[r, c].imshow(cols[c])
            else:
                axes[r, c].imshow(cols[c], cmap="magma", vmin=0, vmax=max(0.25, float(np.percentile(cols[c], 99))))
            axes[r, c].axis("off")
            if i == 0:
                axes[r, c].set_title(titles_bsds[c], fontsize=10, fontweight="bold")

    fig.suptitle("Zero-Shot PASCAL VOC Segmentation & BSDS500 Depth-Edge Maps (mask=0.0, L=16)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(REPORT_DIR / "layer2_voc_bsds_visuals.png")
    plt.close(fig)
    print("[Layer2] Saved layer scaling & qualitative visual figures", flush=True)


def main() -> int:
    t0 = time.monotonic()
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    models = {v: load_model(v, device) for v in VARIANTS}
    voc_res, voc_vis = evaluate_voc(models, device)
    bsds_res, bsds_vis = evaluate_bsds(models, device)
    plot_layer2_figures(voc_res, bsds_res, voc_vis, bsds_vis)

    summary = {
        "generated_at": utc_now(),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "protocol": {
            "masking_ratio": 0.0,
            "input_size": [224, 224],
            "scale_factor": 1.0,
            "base_focal_length": 150.0,
            "native_camera_preserved": True,
            "layers": list(LAYERS),
            "rgb_change_threshold": RGB_CHANGE_THRESHOLD,
            "voc_split": "val (1,449 images)",
            "bsds_split": "test (200 images, official py-bsds500 max_dist=0.0075)",
        },
        "voc2012": voc_res,
        "bsds500": bsds_res,
    }
    write_json(REPORT_DIR / "layer2_summary.json", summary)
    write_json(EVAL_ROOT / "layer2_summary.json", summary)
    print(f"=== LAYER 2 COMPLETE in {time.monotonic() - t0:.1f}s ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
