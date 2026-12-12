"""Paired endpoint comparisons for complete arms of the epoch-100 study (CPU)."""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np


REPLICATES = 5000
BOOT_SEED = 20261210
HEAD_SEEDS = (17, 44, 71)
P_FIXED, P_HEAD = "pe2_fixed_100ep", "pe2_head_100ep"
S_FIXED, S_HEAD, LEWM = "s1fix_fixed_100ep", "s1fix_head_100ep", "lewm_head_100ep"
PAIRS = ((P_HEAD, P_FIXED), (S_HEAD, S_FIXED), (S_FIXED, P_FIXED), (S_FIXED, P_HEAD),
         (S_HEAD, P_HEAD), (LEWM, S_HEAD), (LEWM, P_HEAD))


def require(ok, error):
    if not ok:
        raise ValueError(error)


def load_arm(root, entry):
    name = entry["id"]
    arm = root / "results" / name
    done = json.loads((arm / "completion.json").read_text())
    require(done["status"] == "completed" and done["checkpoint_sha256"] == entry["checkpoint_sha256"]
            and (done["epoch"], done["step"]) == (100, 31200), f"Epoch-100 receipt mismatch for {name}")
    with np.load(arm / "classification" / "predictions.npz", allow_pickle=False) as p:
        idx = p["sample_index"]
        order = np.argsort(idx)
        target = p["target"][order]
        top1, top5, correct = p["top1"][order], p["top5"][order], p["correct"][order]
    require(np.array_equal(idx[order], np.arange(50000)) and top5.shape == (50000, 5)
            and np.array_equal(top1, top5[:, 0]) and np.array_equal(correct, top1 == target),
            f"Invalid classification predictions for {name}")
    hits = np.stack((correct, (target[:, None] == top5).any(1)), axis=-1)
    with gzip.open(arm / "geometry" / "per_source.csv.gz", "rt") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["val_index"]))
    geometry_ids = [(int(r["val_index"]), int(r["label"]), r["relative_path"]) for r in rows]
    geo = np.array([[float(r["focal_mae"]), float(r["shift_mae_px"])] for r in rows])
    require(len(rows) == 5000 and len({r[0] for r in geometry_ids}) == 5000
            and np.isfinite(geo).all() and (geo >= 0).all(), f"Invalid geometry records for {name}")
    require(all(0 <= i < len(target) and target[i] == label for i, label, _ in geometry_ids),
            f"Geometry/validation target mismatch for {name}")
    parts, ids, gt = [], None, None
    for seed in HEAD_SEEDS:
        path = arm / "voc21" / f"seed_{seed}" / "per_image_confusion.npz"
        with np.load(path, allow_pickle=False) as z:
            names = z["image_ids"]
            perm = np.argsort(names)
            names, conf = names[perm], z["confusion"][perm]
        require(len(np.unique(names)) == 1449 and conf.shape == (1449, 21, 21)
                and np.issubdtype(conf.dtype, np.integer) and (conf >= 0).all(),
                f"Invalid VOC confusion matrices for {name}, seed {seed}")
        ground_truth = conf.sum(axis=2, dtype=np.int64)
        if ids is not None:
            require(np.array_equal(ids, names) and np.array_equal(gt, ground_truth),
                    f"VOC annotation mismatch between seeds for {name}")
        ids, gt = names, ground_truth
        tp = conf.diagonal(axis1=1, axis2=2)
        union = ground_truth + conf.sum(axis=1, dtype=np.int64) - tp
        parts.append(np.stack((tp, union), axis=-1))
    return dict(target=target, hits=hits, geometry_ids=geometry_ids, geo=geo, voc_ids=ids,
                gt=gt, voc=np.stack(parts, axis=1), checkpoint_sha256=entry["checkpoint_sha256"])


def class_bootstrap(values, labels, per_class, rng):
    """Resample images within class; the same image draw is applied to all models and endpoints."""
    classes, counts = np.unique(labels, return_counts=True)
    k = len(classes)
    require(np.array_equal(classes, np.arange(1000)) and np.all(counts == per_class),
            "Unexpected per-class validation denominators")
    ordered = values[np.argsort(labels, kind="stable")]
    offsets = np.arange(k, dtype=np.int32)[None, :, None] * per_class
    output = np.empty((REPLICATES,) + values.shape[1:], dtype=np.float64)
    for i in range(0, REPLICATES, 16):
        n = min(16, REPLICATES-i)
        indices = rng.integers(0, per_class, size=(n, k, per_class), dtype=np.int32) + offsets
        output[i:i+n] = ordered[indices.reshape(n, -1)].mean(axis=1, dtype=np.float64)
    return output


def ious(totals):
    tp, union = totals[..., 0], totals[..., 1]
    return np.divide(tp, union, out=np.full(tp.shape, np.nan), where=union > 0)


def voc_bootstrap(terms, pairs, rng):
    # Image-specific TP and union are additive sufficient statistics for global IoU.
    # Dims: image, model, head seed, class, (TP,union). Integer pixel sums are exact in fp64.
    count, models = terms.shape[:2]
    flat = np.ascontiguousarray(terms.reshape(count, -1), dtype=np.float64)
    output = {p: np.empty(REPLICATES) for p in pairs}
    filled = {p: 0 for p in pairs}
    rejected = {p: 0 for p in pairs}
    attempts = 0
    while any(n < REPLICATES for n in filled.values()):
        n = min(128, max(REPLICATES - size for size in filled.values()))
        if attempts + n > REPLICATES * 20:
            raise ValueError("Frequent undefined VOC classes prevent 5000 valid paired draws")
        indices = rng.integers(count, size=(n, count), dtype=np.int32)
        bins = (indices + np.arange(n, dtype=np.int32)[:, None] * count).ravel()
        freq = np.bincount(bins, minlength=n*count).reshape(n, count).astype(np.float64)
        scores = ious((freq @ flat).reshape(n, models, 3, 21, 2)).mean(axis=-1)
        for a, b in pairs:
            p = (a,b)
            remaining = REPLICATES - filled[p]
            if remaining == 0:
                continue
            diff = 100 * (scores[:, a] - scores[:, b]).mean(axis=-1)
            valid = np.flatnonzero(np.isfinite(diff))[:remaining]
            rejected[p] += (int(valid[-1])+1-len(valid) if len(valid)==remaining else n-len(valid))
            output[p][filled[p]:filled[p]+len(valid)] = diff[valid]
            filled[p] += len(valid)
        attempts += n
    return output, rejected


def interval(estimate, samples):
    lower, upper = np.percentile(samples, [2.5, 97.5])
    return dict(delta=float(estimate), ci95=[float(lower), float(upper)])


def summarize(ROOT, assigned):
    root = Path(ROOT)
    manifest = json.loads((root/"manifest.json").read_text())
    registry = {e["id"]: e for e in manifest["models"]}
    if (root/"lewm_entry.json").exists():
        extra = json.loads((root/"lewm_entry.json").read_text())
        registry[extra["id"]] = extra
    entries = [registry[x] if isinstance(x, str) else x for x in assigned]
    names = [e["id"] for e in entries]
    require(len(names)==len(set(names)), "Duplicated model IDs")
    arm = [load_arm(root, e) for e in entries]
    pairs = [(names.index(a), names.index(b)) for a,b in PAIRS if a in names and b in names]
    tables, deltas = {}, {}
    if arm:
        ref = arm[0]
        for x in arm[1:]:
            require(np.array_equal(ref["target"], x["target"]) and ref["geometry_ids"] == x["geometry_ids"]
                    and np.array_equal(ref["voc_ids"], x["voc_ids"]) and np.array_equal(ref["gt"], x["gt"]),
                    "Paired model predictions must use identical samples, targets and crop geometry")
        hits = np.stack([x["hits"] for x in arm], axis=1)
        geo = np.stack([x["geo"] for x in arm], axis=1)
        voc = np.stack([x["voc"] for x in arm], axis=1)
        classification = 100 * hits.mean(axis=0)
        geometry = geo.mean(axis=0)
        class_ious = ious(voc.sum(axis=0))
        require(np.isfinite(class_ious).all(), "Undefined VOC class IoU on full validation")
        miou = 100 * class_ious.mean(axis=-1)
        for i, name in enumerate(names):
            tables[name] = dict(checkpoint_sha256=arm[i]["checkpoint_sha256"],
                top1_pct=float(classification[i,0]), top5_pct=float(classification[i,1]),
                top1_correct=int(hits[:,i,0].sum()), top5_correct=int(hits[:,i,1].sum()),
                voc_miou_pct=float(miou[i].mean()), voc_seed_miou_pct=miou[i].tolist(),
                voc_seed_sd_pp=float(miou[i].std(ddof=1)),
                voc_per_class_iou_pct=(100*class_ious[i].mean(axis=0)).tolist(),
                focal_mae=float(geometry[i,0]), shift_mae_px=float(geometry[i,1]))
        if pairs:
            streams = np.random.SeedSequence(BOOT_SEED).spawn(3)
            cls_draws = 100 * class_bootstrap(hits, ref["target"], 50, np.random.default_rng(streams[0]))
            labels = np.array([r[1] for r in ref["geometry_ids"]])
            geo_draws = class_bootstrap(geo, labels, 5, np.random.default_rng(streams[1]))
            voc_draws, redraws = voc_bootstrap(voc, pairs, np.random.default_rng(streams[2]))
            for a,b in pairs:
                key = f"{names[a]}_minus_{names[b]}"
                delta = dict(candidate=names[a], reference=names[b],
                             voc_miou_pp=interval(miou[a].mean()-miou[b].mean(), voc_draws[a,b]),
                             voc_redraws=redraws[a,b])
                for j,k in enumerate(("top1_pp", "top5_pp")):
                    delta[k] = interval(classification[a,j]-classification[b,j], cls_draws[:,a,j]-cls_draws[:,b,j])
                for j,k in enumerate(("focal_mae", "shift_mae_px")):
                    delta[k] = interval(geometry[a,j]-geometry[b,j], geo_draws[:,a,j]-geo_draws[:,b,j])
                deltas[key] = delta
    primary = deltas.get(f"{LEWM}_minus_{S_HEAD}")
    gate = dict(status="pending", primary=f"{LEWM}_minus_{S_HEAD}")
    if primary is not None:
        checks = dict(voc_gain_at_least_1pp=primary["voc_miou_pp"]["delta"] >= 1,
                      voc_lower_gt_zero=primary["voc_miou_pp"]["ci95"][0] > 0,
                      classification_lower_gt_minus_0p5pp=primary["top1_pp"]["ci95"][0] > -0.5,
                      focal_upper_lte_0p01=primary["focal_mae"]["ci95"][1] <= 0.01,
                      shift_upper_lte_1px=primary["shift_mae_px"]["ci95"][1] <= 1)
        gate.update(status="passed" if all(checks.values()) else "criteria_not_met", checks=checks)
    return dict(tables=tables, comparisons=deltas, expansion_gate=gate,
                protocol=dict(replicates=REPLICATES, rng_seed=BOOT_SEED, head_seeds=list(HEAD_SEEDS),
                              resampling="paired per image, stratified by class for ImageNet and geometry",
                              ci="percentile 2.5 and 97.5", imagenet_images=50000, crop_sources=5000, voc_images=1449))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    args = ap.parse_args()
    complete = sorted(p.parent.name for p in (args.root/"results").glob("*/completion.json"))
    print(json.dumps(summarize(args.root, complete), ensure_ascii=False, allow_nan=False, indent=2))
