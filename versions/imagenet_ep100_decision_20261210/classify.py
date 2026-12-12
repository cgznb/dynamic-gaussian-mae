"""Exact epoch-100 frozen ImageNet classification and paired prediction export."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from evaluation.common import Stage, fingerprint, sha256_file
from evaluation.run_suite import data_sets

RUNS = Path("/projects/xts0030/public/cxx/gaussian_mae")
ANCHORS = RUNS / "evals/imagenet_pe2_anchors_and_s1fix_s3hard_20261210"
INDEX = RUNS / "cache/imagenet1k_index_v1.json.gz"
INDEX_SHA256 = "209e8103a11f3ad2ec4e7da0e125f47e68584a5d38ec75c93bdce585fc0b841f"
FIT_NAME = "mean_cls_full_blr0.1"
FIT_PROTOCOL = {
    "epochs": 90, "warmup_epochs": 10, "batch_size": 4096, "seed": 44,
    "head": "BN_nonaffine_eps1e-6+Linear", "optimizer": "LARS_momentum0.9_wd0_trust0.001",
    "concat": "L2_normalize_each_component_then_concat", "readout": "mean_cls",
    "blr": 0.1, "split": "full_train_to_val",
}
FEATURE_PROTOCOL = {
    "train_n": 1281167, "val_n": 50000, "mask": 0.0, "readouts": ["CLS", "mean_patch"],
    "transform": "Resize256BicubicAA_CenterCrop224_RGB01",
    "dtype": "float16 cache after bf16 encoder/readout", "batch_size": 256,
}


def _verified_external(root, entry, protocol, required):
    """Validate an immutable historical stage without invoking writing Stage constructors."""
    if not (root / "completion.json").is_file():
        return False
    contract = json.loads((root / "contract.json").read_text())
    receipt = json.loads((root / "completion.json").read_text())
    origin = contract["model"]["entry"]
    for key in ("checkpoint_sha256", "checkpoint_epoch", "checkpoint_step", "variant"):
        if origin[key] != entry[key]:
            raise ValueError(f"Existing {root} uses a different {key}")
    for key in ("src/paper_exact_gmae.py", "training/imagenet_data.py"):
        if origin["source_sha256"][key] != entry["source_sha256"][key]:
            raise ValueError(f"Cached backbone or image transform differs at {root}: {key}")
    for key, expected in protocol.items():
        if contract["protocol"].get(key) != expected:
            raise ValueError(f"Protocol mismatch at {root}: {key}")
    if (contract["version"] != "unified-400ep-pe2-s13-20261207-v1"
            or contract["stage"] != root.name or receipt["status"] != "completed"
            or receipt["contract_sha256"] != fingerprint(contract)):
        raise ValueError(f"Invalid completion contract: {root}")
    artifacts = {a["path"]: a for a in receipt["artifacts"]}
    if not required.issubset(artifacts):
        raise ValueError(f"Incomplete artifact manifest: {root}")
    for rel, row in artifacts.items():
        path = (root / rel).resolve()
        if (not path.is_relative_to(root.resolve()) or path.stat().st_size != row["bytes"]
                or sha256_file(path) != row["sha256"]):
            raise ValueError(f"Artifact does not match its sealed receipt: {path}")
    return True


def _concat(features):
    # Keep peak host memory bounded when multiple single-GPU workers share one node.
    from evaluation.estimators import make_concat_readout
    cls, mean = features["cls"], features["mean"]
    result = torch.empty((len(cls), cls.shape[1] + mean.shape[1]), dtype=torch.float16)
    for start in range(0, len(cls), 8192):
        sl = slice(start, start + 8192)
        result[sl] = make_concat_readout(cls[sl], mean[sl])
    return result


@torch.no_grad()
def _replay(fit_root, val_x, targets, device, path, expected):
    state = torch.load(fit_root / "head_final.pt", map_location="cpu", weights_only=True)
    fit_contract = json.loads((fit_root / "contract.json").read_text())
    if (state["epoch"] != 90 or state["step"] != 28080 or state["dim"] != val_x.shape[1]
            or state["contract_sha256"] != fingerprint(fit_contract)):
        raise ValueError(f"Unexpected final classification head metadata at {fit_root}")
    head = nn.Sequential(nn.BatchNorm1d(state["dim"], affine=False, eps=1e-6), nn.Linear(state["dim"], 1000))
    head.load_state_dict(state["head"], strict=True)
    head = head.to(device).eval()
    all_top5 = []
    for start in range(0, len(val_x), 4096):
        logits = head(val_x[start:start + 4096].to(device=device, dtype=torch.float32))
        all_top5.append(logits.topk(5, dim=-1).indices.to(torch.int16).cpu().numpy())
    top5 = np.concatenate(all_top5)
    target = targets.numpy()
    top1 = top5[:, 0]
    correct = top1 == target
    hits1, hits5 = int(correct.sum()), int((top5 == target[:, None]).any(axis=1).sum())
    if (hits1, hits5, len(target)) != (expected["top1_hits"], expected["top5_hits"], 50000):
        raise ValueError(f"Prediction replay differs from original final epoch: {hits1}, {hits5}")
    temp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, sample_index=np.arange(len(target)), target=target,
                            top1=top1, top5=top5, correct=correct)
    os.replace(temp, path)
    return hits1, hits5


def run_classify(adapter, out: Path, entry: dict, data_root: Path, model_id: str):
    from evaluation import layer3
    from evaluation import estimators

    if (entry["checkpoint_epoch"], entry["checkpoint_step"]) != (100, 31200):
        raise ValueError("Classification requires exact epoch 100, step 31200")
    if (adapter.meta["checkpoint_epoch"], adapter.meta["checkpoint_step"]) != (100, 31200):
        raise ValueError("Loaded adapter does not contain the exact epoch-100 checkpoint")
    out = Path(out)
    if out.resolve().is_relative_to(ANCHORS.resolve()):
        raise ValueError("Classification outputs must be isolated from the anchor suite")
    args = SimpleNamespace(data_root=str(data_root), index_cache=str(INDEX), feature_batch_size=256, workers=4)
    datasets, data_identity = data_sets(adapter, args)
    if data_identity["index_sha256"] != INDEX_SHA256 or data_identity["counts"] != {"train": 1281167, "val": 50000}:
        raise ValueError("ImageNet index differs from the frozen classification protocol")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    identity = {"id": model_id, "checkpoint_sha256": entry["checkpoint_sha256"],
                "checkpoint_epoch": 100, "checkpoint_step": 31200, "source_sha256": entry["source_sha256"],
                "layer3_sha256": sha256_file(layer3.__file__), "estimators_sha256": sha256_file(estimators.__file__),
                "classification_sha256": sha256_file(__file__)}
    fit_protocol = {"dataset": data_identity, **FIT_PROTOCOL}
    output_stage = Stage(out.parent, out.name, identity, fit_protocol)
    if output_stage.done():
        return output_stage.summary()
    feature_dir = out / "features"
    fit_root = out / FIT_NAME
    if model_id in {"pe2_head_100ep", "pe2_fixed_100ep"}:
        existing = ANCHORS / "results" / model_id / "evaluation"
        required = {f"{s}_{part}.npy" for s in ("train", "val") for part in ("mean", "cls", "labels")}
        if _verified_external(existing / "features", entry, {"dataset": data_identity, **FEATURE_PROTOCOL}, required | {"summary.json"}):
            feature_dir = existing / "features"
            candidate = existing / "cached_probe" / FIT_NAME
            if _verified_external(candidate, entry, fit_protocol, {"head_final.pt", "summary.json"}):
                fit_root = candidate
    if feature_dir.parent == out:
        estimated = sum(FEATURE_PROTOCOL[k] for k in ("train_n", "val_n")) * (2 * 768 * 2 + 8)
        existing_bytes = sum(f.stat().st_size for f in feature_dir.glob("*.npy"))
        if shutil.disk_usage(out).free < max(0, estimated - existing_bytes) + 64 * 1024**2:
            raise OSError("Insufficient free space for the exact ImageNet features and probe")
        layer3.extract_features(adapter, datasets, args, identity, data_identity, out)
    features = layer3.load_features(feature_dir.parent)
    for split, count in (("train", 1281167), ("val", 50000)):
        cached = features[split]
        if (cached["cls"].shape != (count, 768) or cached["mean"].shape != (count, 768)
                or not np.array_equal(cached["labels"].numpy(), datasets[split].labels)):
            raise ValueError(f"Feature cache and ImageNet {split} differ")
    val_x = _concat(features["val"])
    targets = features["val"]["labels"]
    if fit_root.parent == out:
        fit = Stage(out, FIT_NAME, identity, fit_protocol)
        if not fit.done():
            layer3.train_cached_head(_concat(features["train"]), features["train"]["labels"],
                                     val_x, targets, adapter.device, fit)
    summary = json.loads((fit_root / "summary.json").read_text())
    hits1, hits5 = _replay(fit_root, val_x, targets, adapter.device, out / "predictions.npz", summary["final"])
    result = {
        "model_id": model_id, "checkpoint_sha256": entry["checkpoint_sha256"], "checkpoint_epoch": 100,
        "readout": "mean_cls", "source": "cached_standard_blr0.1_final_epoch90",
        "n": 50000, "top1": 100 * hits1 / 50000, "top5": 100 * hits5 / 50000,
        "top1_hits": hits1, "top5_hits": hits5, "feature_receipt": str(feature_dir / "completion.json"),
        "feature_receipt_sha256": sha256_file(feature_dir / "completion.json"),
        "head_receipt": str(fit_root / "completion.json"), "head_receipt_sha256": sha256_file(fit_root / "completion.json"),
        "index_sha256": INDEX_SHA256, "feature_reused": feature_dir.parent != out, "head_reused": fit_root.parent != out,
    }
    return output_stage.finish(result, ["predictions.npz"])
