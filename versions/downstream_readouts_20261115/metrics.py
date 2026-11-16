"""Dependency-free metrics for the frozen CelebA probes.

AP uses the non-interpolated precision-recall definition, grouping equal scores.
Undefined ranking/BA metrics are null and macro denominators are explicit.
"""
from __future__ import annotations

import numpy as np


def _binary_inputs(labels, scores):
    y = np.asarray(labels)
    p = np.asarray(scores, dtype=np.float64)
    if y.shape != p.shape or y.ndim not in (1, 2) or y.size == 0:
        raise ValueError("labels and scores must be nonempty, matching 1D or 2D arrays")
    if not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("labels and scores must be finite")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("binary labels must be 0 or 1")
    if ((p < 0) | (p > 1)).any():
        raise ValueError("scores must be probabilities in [0, 1]")
    return y.astype(np.int64), p


def _curve(y, p):
    order = np.argsort(-p, kind="stable")
    ys, ps = y[order], p[order]
    ends = np.r_[np.flatnonzero(ps[:-1] != ps[1:]), len(ps) - 1]
    tp = np.cumsum(ys)[ends].astype(np.float64)
    fp = ends + 1 - tp
    return tp, fp, ps[ends]


def average_precision(labels, scores):
    y, p = _binary_inputs(labels, scores)
    if y.ndim != 1:
        raise ValueError("average_precision expects a single attribute")
    positives = int(y.sum())
    if not positives:
        return None
    tp, fp, _ = _curve(y, p)
    return float(np.sum(np.diff(np.r_[0.0, tp]) / positives * tp / (tp + fp)))


def roc_auc(labels, scores):
    y, p = _binary_inputs(labels, scores)
    if y.ndim != 1:
        raise ValueError("roc_auc expects a single attribute")
    positives, negatives = int(y.sum()), int((1 - y).sum())
    if not positives or not negatives:
        return None
    tp, fp, _ = _curve(y, p)
    return float(np.trapz(np.r_[0.0, tp / positives], np.r_[0.0, fp / negatives]))


def validation_f1_thresholds(labels, scores):
    """Per-attribute thresholds; ties prefer the highest threshold.

    A validation attribute with no positives predicts all negative. No test
    labels or scores may be used to choose these thresholds.
    """
    y, p = _binary_inputs(labels, scores)
    if y.ndim != 2:
        raise ValueError("threshold selection expects [images, attributes]")
    thresholds = []
    for j in range(y.shape[1]):
        if not y[:, j].sum():
            thresholds.append(float(np.nextafter(p[:, j].max(), np.inf)))
            continue
        tp, fp, values = _curve(y[:, j], p[:, j])
        f1 = 2 * tp / (y[:, j].sum() + tp + fp)
        thresholds.append(float(values[int(np.argmax(f1))]))
    return np.asarray(thresholds, dtype=np.float64)


def attribute_metrics(labels, scores, thresholds=None, attribute_names=None):
    y, p = _binary_inputs(labels, scores)
    if y.ndim != 2:
        raise ValueError("attribute metrics expect [images, attributes]")
    width = y.shape[1]
    t = np.full(width, 0.5) if thresholds is None else np.asarray(thresholds, dtype=np.float64)
    if t.shape != (width,) or not np.isfinite(t).all():
        raise ValueError("one finite threshold is required per attribute")
    names = list(attribute_names or [str(i) for i in range(width)])
    if len(names) != width or len(set(names)) != width:
        raise ValueError("attribute names must be unique and match the label width")
    rows = []
    for j, name in enumerate(names):
        pred = p[:, j] >= t[j]
        positive = y[:, j].astype(bool)
        tp = int(np.sum(pred & positive)); fp = int(np.sum(pred & ~positive))
        tn = int(np.sum(~pred & ~positive)); fn = int(np.sum(~pred & positive))
        sensitivity = tp / (tp + fn) if tp + fn else None
        specificity = tn / (tn + fp) if tn + fp else None
        rows.append({"attribute": name, "n": len(y), "positive": tp + fn,
                     "negative": tn + fp, "prevalence": (tp + fn) / len(y),
                     "threshold": float(t[j]), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
                     "ap": average_precision(y[:, j], p[:, j]),
                     "auroc": roc_auc(y[:, j], p[:, j]),
                     "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
                     "balanced_accuracy": (sensitivity + specificity) / 2
                     if sensitivity is not None and specificity is not None else None,
                     "accuracy": (tp + tn) / len(y), "sensitivity": sensitivity,
                     "specificity": specificity})
    result = {"samples": len(y), "attributes": width, "per_attribute": rows,
              "undefined_policy": "AP null without positives; AUROC and BA null without both classes; F1 zero for empty denominator"}
    for key in ("ap", "auroc", "f1", "balanced_accuracy", "accuracy", "sensitivity", "specificity"):
        values = [row[key] for row in rows if row[key] is not None]
        result["macro_" + key] = float(np.mean(values)) if values else None
        result["macro_" + key + "_attributes"] = len(values)
    return result


def landmark_metrics(targets, predictions, image_size=(176, 208), cutoff=0.1):
    """Five-point NME: mean point error / target interocular distance.

    Inputs are cropped coordinates normalized by width=176, height=208.
    Point order must be left eye, right eye, nose, left mouth, right mouth.
    """
    target = np.asarray(targets, dtype=np.float64)
    pred = np.asarray(predictions, dtype=np.float64)
    if target.shape != pred.shape or target.ndim not in (2, 3) or target.size == 0:
        raise ValueError("landmark targets and predictions must have matching Nx10 or Nx5x2 shape")
    if (target.ndim == 2 and target.shape[1] != 10) or (target.ndim == 3 and target.shape[1:] != (5, 2)):
        raise ValueError("landmarks require five (x,y) points")
    if not np.isfinite(target).all() or not np.isfinite(pred).all():
        raise ValueError("landmarks must be finite")
    if cutoff <= 0 or len(image_size) != 2 or min(image_size) <= 0:
        raise ValueError("positive cutoff and image size are required")
    scale = np.asarray(image_size, dtype=np.float64)
    target = target.reshape(-1, 5, 2) * scale
    pred = pred.reshape(-1, 5, 2) * scale
    interocular = np.linalg.norm(target[:, 0] - target[:, 1], axis=1)
    if np.any(interocular <= 0):
        raise ValueError("target eye distance must be positive for every image")
    errors = np.linalg.norm(target - pred, axis=2)
    nme = errors.mean(axis=1) / interocular
    return {"samples": len(target), "nme": float(nme.mean()),
            "median_nme": float(np.median(nme)), "mean_point_error_pixels": float(errors.mean()),
            "failure_rate": float(np.mean(nme > cutoff)), "failure_threshold": float(cutoff),
            "ced_auc": float(np.maximum(0, cutoff - nme).mean() / cutoff),
            "ced_auc_cutoff": float(cutoff), "normalization": "ground_truth_interocular_distance",
            "coordinate_convention": "cropped x/176, y/208; metric computed after pixel rescaling"}
