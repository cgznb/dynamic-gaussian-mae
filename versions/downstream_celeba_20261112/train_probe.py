#!/usr/bin/env python3
"""Train and evaluate frozen, memory-mapped CelebA linear probes."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn

from data import load_metadata, task_targets
from metrics import attribute_metrics, landmark_metrics, validation_f1_thresholds

FORMAT_VERSION = 1
FEATURES = {"attributes": ("global.npy", 384, 40), "landmarks": ("spatial.npy", 6144, 10)}


@contextmanager
def output_lock(directory):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".probe.lock").open("a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another probe worker owns output directory: {directory}") from error
        try:
            yield directory
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def configure_numerics():
    """Configure only when executing a worker, never initialize CUDA on import."""
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def require_terminal_receipt(receipt, description):
    if receipt.get("completed") is not True or receipt.get("status") not in ("completed", "complete"):
        raise ValueError(f"{description} does not have a consistent completion receipt")


def verify_artifacts(directory, receipt, required):
    artifacts = receipt.get("artifacts_sha256", {})
    for filename in required:
        expected = artifacts.get(filename)
        path = Path(directory) / filename
        if not expected or not path.is_file() or file_hash(path) != expected:
            raise ValueError(f"completed artifact missing or changed: {path}")


def names_hash(names):
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush(); os.fsync(handle.fileno())
    os.replace(temp, path)


def atomic_checkpoint(path, value):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as handle:
        torch.save(value, handle)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(temp, path)


def read_json(path):
    with Path(path).open() as handle:
        return json.load(handle)


def metadata_indices(metadata, names):
    lookup = metadata.get("name_to_index") or {str(name): i for i, name in enumerate(metadata["names"])}
    try:
        return np.asarray([lookup[name] for name in names], dtype=np.int64)
    except KeyError as error:
        raise ValueError(f"cache image missing from annotation metadata: {error}") from error


def split_values(metadata, names):
    raw = np.asarray(metadata["splits"])[metadata_indices(metadata, names)]
    split_map = {"0": "train", "1": "val", "2": "test", "train": "train", "val": "val", "validation": "val", "test": "test"}
    try:
        return {split_map[str(value)] for value in raw}
    except KeyError as error:
        raise ValueError(f"unknown official split: {error}") from error


def cache_identity(meta):
    """Fields independent of the dataset split and masking condition."""
    keys = ("model_id", "model_name", "model", "checkpoint_sha256", "checkpoint_hash", "source_sha256", "source_seal_sha256", "feature_version", "feature_schema", "extraction_version", "extraction_signature", "protocol_sha256")
    return {key: meta[key] for key in keys if key in meta}


class FeatureCache:
    def __init__(self, directory, task, metadata, expected_split=None, require_clean=False):
        self.directory = Path(directory).resolve()
        self.metadata = read_json(self.directory / "metadata.json")
        receipt = read_json(self.directory / "completion.json")
        require_terminal_receipt(receipt, f"feature cache {self.directory}")
        self.names = [str(name) for name in read_json(self.directory / "names.json")]
        if not self.names or len(set(self.names)) != len(self.names):
            raise ValueError("cache filenames must be nonempty and unique")
        self.names_sha256 = names_hash(self.names)
        for artifact in (self.metadata, receipt):
            if artifact.get("names_sha256") != self.names_sha256:
                raise ValueError("feature cache filename digest mismatch")
        if receipt.get("metadata_sha256") != file_hash(self.directory / "metadata.json"):
            raise ValueError("feature cache metadata digest mismatch")
        if self.metadata.get("annotation_hashes") != metadata.get("hashes"):
            raise ValueError("feature cache annotations differ from current labels")
        if self.metadata.get("execution_kind") != "full_split":
            raise ValueError("downstream fitting/evaluation requires a full-split feature cache")
        self.splits = split_values(metadata, self.names)
        if len(self.splits) != 1 or (expected_split and self.splits != {expected_split}):
            raise ValueError(f"cache split mismatch: expected {expected_split}, found {self.splits}")
        self.split = next(iter(self.splits))
        expected_names = {str(name) for name, split in zip(metadata["names"], metadata["splits"])
                          if str(split) in {"train": ("0", "train"), "val": ("1", "val", "validation"), "test": ("2", "test")}[self.split]}
        if set(self.names) != expected_names:
            raise ValueError("feature cache does not cover exactly its official split")
        if self.metadata.get("split") != self.split:
            raise ValueError("feature metadata split differs from official labels")
        condition = self.metadata.get("condition", self.metadata.get("mask_condition"))
        if require_clean and condition != "clean":
            raise ValueError(f"training and selection require a clean cache; condition={condition!r}")
        filename, width, _ = FEATURES[task]
        files = receipt.get("files", {})
        for artifact in (filename, "names.json"):
            expected_hash = files.get(artifact, {}).get("sha256")
            if not expected_hash or file_hash(self.directory / artifact) != expected_hash:
                raise ValueError(f"feature cache file digest mismatch: {artifact}")
        self.features = np.load(self.directory / filename, mmap_mode="r", allow_pickle=False)
        expected_feature = files[filename]
        if (self.features.shape != (len(self.names), width) or self.features.dtype != np.dtype("float16")
                or list(self.features.shape) != expected_feature.get("shape")
                or str(self.features.dtype) != expected_feature.get("dtype")):
            raise ValueError(f"invalid feature shape/dtype: {self.features.shape}/{self.features.dtype}")
        self.targets = np.asarray(task_targets(metadata, self.names, task), dtype=np.float32)
        if self.targets.shape != (len(self.names), FEATURES[task][2]) or not np.isfinite(self.targets).all():
            raise ValueError("invalid downstream targets")
        if task == "attributes" and not np.isin(self.targets, [0, 1]).all():
            raise ValueError("attributes must be binary")
        self.identity = cache_identity(self.metadata)
        if not all(self.identity.get(key) for key in ("model_id", "checkpoint_sha256", "extraction_signature")):
            raise ValueError("feature cache has no model/checkpoint/extraction provenance")

    def descriptor(self):
        return {"directory": str(self.directory), "names_sha256": self.names_sha256,
                "samples": len(self.names), "split": self.split,
                "metadata_sha256": file_hash(self.directory / "metadata.json"),
                "completion_sha256": file_hash(self.directory / "completion.json"),
                "identity": self.identity}


def validate_pair(train, val):
    if train.splits != {"train"} or val.splits != {"val"}:
        raise ValueError("head fitting requires official train and clean validation splits")
    if set(train.names) & set(val.names):
        raise ValueError("train and validation names overlap")
    if train.identity != val.identity:
        raise ValueError("train and validation feature model provenance differs")


def choose_subset(names, fraction, seed):
    if fraction not in (0.1, 1.0):
        raise ValueError("fraction must be 0.1 or 1.0")
    sorted_indices = np.asarray(sorted(range(len(names)), key=lambda i: names[i]), dtype=np.int64)
    if fraction == 1.0:
        return sorted_indices
    selected = np.random.default_rng(seed).choice(sorted_indices, max(1, int(np.floor(len(names) * fraction))), replace=False)
    return np.asarray(sorted(selected, key=lambda i: names[i]), dtype=np.int64)


def fit_standardizer(features, indices, chunk_size=1024):
    sums = np.zeros(features.shape[1], dtype=np.float64)
    squares = np.zeros_like(sums)
    for start in range(0, len(indices), chunk_size):
        values = np.asarray(features[indices[start:start + chunk_size]], dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite training features")
        sums += values.sum(axis=0); squares += np.square(values).sum(axis=0)
    mean = sums / len(indices)
    variance = np.maximum(0.0, squares / len(indices) - mean * mean)
    std = np.sqrt(variance)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def feature_batch(cache, indices, mean, std, device):
    values = np.asarray(cache.features[indices], dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite feature values")
    values = (values - mean) / std
    return torch.from_numpy(values).to(device)


@torch.no_grad()
def predict(head, cache, mean, std, task, device, batch_size):
    head.eval()
    result = np.empty((len(cache.names), FEATURES[task][2]), dtype=np.float32)
    for start in range(0, len(cache.names), batch_size):
        stop = min(start + batch_size, len(cache.names))
        output = head(feature_batch(cache, slice(start, stop), mean, std, device))
        if task == "attributes":
            output = torch.sigmoid(output)
        result[start:stop] = output.float().cpu().numpy()
    if not np.isfinite(result).all():
        raise ValueError("nonfinite probe predictions")
    return result


def seed_everything(seed, device):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def rng_state(device):
    result = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if device.type == "cuda":
        result["cuda"] = torch.cuda.get_rng_state_all()
    return result


def restore_rng(state, device):
    random.setstate(state["python"]); np.random.set_state(state["numpy"]); torch.set_rng_state(state["torch"])
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format_version") != FORMAT_VERSION or checkpoint.get("kind") != "celeba_frozen_linear_probe":
        raise ValueError("not a compatible frozen CelebA probe checkpoint")
    return checkpoint


def annotation_digest(metadata):
    hashes = metadata.get("hashes", {})
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def training_contract(args, train, val, subset_names, metadata):
    return {"task": args.task, "fraction": args.fraction, "seed": args.seed,
            "epochs": args.epochs, "patience": args.patience, "batch_size": args.batch_size,
            "lr": args.lr, "weight_decay": args.weight_decay,
            "numeric_precision": "float32_tf32_disabled", "torch_threads": 2,
            "landmark_loss": "smooth_l1", "train_cache": train.descriptor(),
            "val_cache": val.descriptor(), "subset_names_sha256": names_hash(subset_names),
            "annotation_sha256": annotation_digest(metadata), "feature": FEATURES[args.task][0],
            "source_sha256": {name: file_hash(Path(__file__).resolve().parent / name)
                              for name in ("train_probe.py", "metrics.py", "data.py")},
            "head": "linear", "standardization": "selected_training_images_only"}


def train_probe(args):
    with output_lock(args.outdir):
        configure_numerics()
        return _train_probe(args)


def _train_probe(args):
    outdir = Path(args.outdir).resolve()
    metadata = load_metadata(args.data_root)
    train = FeatureCache(args.train_cache, args.task, metadata, "train", require_clean=True)
    val = FeatureCache(args.val_cache, args.task, metadata, "val", require_clean=True)
    validate_pair(train, val)
    selected = choose_subset(train.names, args.fraction, args.seed)
    subset_names = [train.names[index] for index in selected]
    contract = training_contract(args, train, val, subset_names, metadata)
    completion_path = outdir / "completion.json"
    if completion_path.exists():
        receipt = read_json(completion_path)
        require_terminal_receipt(receipt, "completed probe training")
        if receipt.get("contract") != contract:
            raise ValueError("existing completed training contract differs; use a fresh output directory")
        verify_artifacts(outdir, receipt, ("best.pt", "last.pt", "manifest.json", "validation_metrics.json", "history.json"))
        if receipt.get("best_checkpoint_sha256") != file_hash(outdir / "best.pt") or receipt.get("last_checkpoint_sha256") != file_hash(outdir / "last.pt"):
            raise ValueError("completed checkpoint digest mismatch")
        return receipt
    device = torch.device(args.device)
    seed_everything(args.seed, device)
    head = nn.Linear(FEATURES[args.task][1], FEATURES[args.task][2]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_path, last_path = outdir / "best.pt", outdir / "last.pt"
    start_epoch, bad_epochs = 0, 0
    best_value = -float("inf") if args.task == "attributes" else float("inf")
    best_epoch = None
    if last_path.exists():
        state = load_checkpoint(last_path)
        if state["contract"] != contract:
            raise ValueError("existing checkpoint contract differs; use a fresh output directory")
        head.load_state_dict(state["head"]); optimizer.load_state_dict(state["optimizer"])
        for value in optimizer.state.values():
            for key, tensor in value.items():
                if isinstance(tensor, torch.Tensor):
                    value[key] = tensor.to(device)
        mean, std = state["mean"], state["std"]
        start_epoch, bad_epochs = state["next_epoch"], state["bad_epochs"]
        best_value, best_epoch = state["best_value"], state["best_epoch"]
        restore_rng(state["rng"], device)
        if not best_path.exists():
            raise ValueError("last checkpoint exists without the selected best checkpoint")
    else:
        if (outdir / "completion.json").exists() or best_path.exists():
            raise ValueError("incomplete existing output without last.pt; use a fresh output directory")
        mean, std = fit_standardizer(train.features, selected)
    atomic_json(outdir / "manifest.json", {"format_version": FORMAT_VERSION, "contract": contract,
                "train_subset_names": subset_names, "train_subset_count": len(selected),
                "selection_split": "val", "test_used_for_training_or_selection": False})
    criterion = nn.BCEWithLogitsLoss() if args.task == "attributes" else nn.SmoothL1Loss()
    rows = read_json(outdir / "history.json") if (outdir / "history.json").exists() else []
    rows = [row for row in rows if row["epoch"] < start_epoch]
    for epoch in range(start_epoch, args.epochs):
        if bad_epochs >= args.patience:
            break
        seed_everything(args.seed + epoch, device)
        order = np.random.default_rng(args.seed + epoch).permutation(selected)
        head.train(); loss_sum = 0.0; seen = 0
        for start in range(0, len(order), args.batch_size):
            indices = order[start:start + args.batch_size]
            x = feature_batch(train, indices, mean, std, device)
            target = torch.from_numpy(np.ascontiguousarray(train.targets[indices])).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(x), target)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward(); optimizer.step()
            loss_sum += float(loss.detach()) * len(indices); seen += len(indices)
        predictions = predict(head, val, mean, std, args.task, device, args.batch_size)
        thresholds = None
        if args.task == "attributes":
            thresholds = validation_f1_thresholds(val.targets, predictions)
            metrics = attribute_metrics(val.targets, predictions, thresholds, metadata.get("attribute_names"))
            value = metrics["macro_ap"]
            if value is None:
                raise ValueError("validation has no positive attributes; selection AP undefined")
            improved = value > best_value
        else:
            metrics = landmark_metrics(val.targets, predictions)
            value = metrics["nme"]
            improved = value < best_value
        if improved:
            best_value, best_epoch, bad_epochs = value, epoch, 0
        else:
            bad_epochs += 1
        state = {"format_version": FORMAT_VERSION, "kind": "celeba_frozen_linear_probe", "task": args.task,
                 "contract": contract, "head": copy.deepcopy(head.state_dict()),
                 "optimizer": optimizer.state_dict(), "mean": mean, "std": std,
                 "next_epoch": epoch + 1, "best_value": best_value, "best_epoch": best_epoch,
                 "bad_epochs": bad_epochs, "validation_metrics": metrics, "thresholds": thresholds,
                 "threshold_source": "selected_checkpoint_clean_validation_per_attribute_max_F1" if thresholds is not None else None,
                 "rng": rng_state(device), "attribute_names": metadata.get("attribute_names"),
                 "arguments": vars(args), "saved_at_unix": time.time()}
        if improved:
            atomic_checkpoint(best_path, state)
            atomic_json(outdir / "validation_metrics.json", metrics)
        atomic_checkpoint(last_path, state)
        rows.append({"epoch": epoch, "train_loss": loss_sum / seen, "selection_value": value,
                     "best_value": best_value, "improved": improved, "bad_epochs": bad_epochs})
        atomic_json(outdir / "history.json", rows)
        print(json.dumps(rows[-1], allow_nan=False), flush=True)
    if not best_path.exists():
        raise ValueError("training produced no selected checkpoint")
    selected_state = load_checkpoint(best_path)
    terminal_state = load_checkpoint(last_path)
    receipt = {"status": "completed", "completed": True, "task": args.task,
               "best_checkpoint": str(best_path), "best_checkpoint_sha256": file_hash(best_path),
               "last_checkpoint": str(last_path), "last_checkpoint_sha256": file_hash(last_path),
               "epochs_completed": terminal_state["next_epoch"], "best_epoch": selected_state["best_epoch"],
               "selection_metric": "macro_ap" if args.task == "attributes" else "nme",
               "selection_value": selected_state["best_value"], "test_used": False,
               "early_stopped": terminal_state["bad_epochs"] >= args.patience,
               "contract": contract, "completed_at_unix": time.time(),
               "artifacts_sha256": {name: file_hash(outdir / name) for name in
                                    ("best.pt", "last.pt", "manifest.json", "validation_metrics.json", "history.json")}}
    atomic_json(outdir / "completion.json", receipt)
    return receipt


def evaluate_probe(args):
    with output_lock(args.outdir):
        configure_numerics()
        return _evaluate_probe(args)


def _evaluate_probe(args):
    checkpoint = load_checkpoint(args.checkpoint)
    if checkpoint["next_epoch"] - 1 != checkpoint["best_epoch"]:
        raise ValueError("evaluate requires a validation-selected best checkpoint")
    task = checkpoint["task"]
    metadata = load_metadata(args.data_root)
    if checkpoint["contract"]["annotation_sha256"] != annotation_digest(metadata):
        raise ValueError("evaluation annotations differ from fitting annotations")
    cache = FeatureCache(args.cache, task, metadata)
    if cache.split not in ("val", "test"):
        raise ValueError("evaluation accepts official val/test caches only")
    if cache.identity != checkpoint["contract"]["train_cache"]["identity"]:
        raise ValueError("evaluation cache and probe model provenance differs")
    outdir = Path(args.outdir).resolve()
    contract = {"task": task, "checkpoint_sha256": file_hash(args.checkpoint),
                "cache": cache.descriptor(), "annotation_sha256": annotation_digest(metadata),
                "batch_size": args.batch_size, "device": args.device,
                "numeric_precision": "float32_tf32_disabled", "torch_threads": 2,
                "source_sha256": {name: file_hash(Path(__file__).resolve().parent / name)
                                  for name in ("train_probe.py", "metrics.py", "data.py")}}
    manifest_path = outdir / "evaluation_manifest.json"
    if manifest_path.exists() and read_json(manifest_path).get("contract") != contract:
        raise ValueError("existing evaluation contract differs; use a fresh output directory")
    completion_path = outdir / "completion.json"
    if completion_path.exists():
        receipt = read_json(completion_path)
        require_terminal_receipt(receipt, "completed probe evaluation")
        if receipt.get("contract") != contract:
            raise ValueError("existing evaluation contract differs; use a fresh output directory")
        verify_artifacts(outdir, receipt, ("evaluation_manifest.json", "metrics.json", "predictions.npz"))
        if receipt.get("metrics_sha256") != file_hash(outdir / "metrics.json") or receipt.get("predictions_sha256") != file_hash(outdir / "predictions.npz"):
            raise ValueError("completed evaluation artifact digest mismatch")
        return receipt
    if not manifest_path.exists() and any((outdir / name).exists() for name in ("metrics.json", "predictions.npz")):
        raise ValueError("existing evaluation artifacts lack their original contract")
    atomic_json(manifest_path, {"contract": contract, "selection_uses_test": False})
    device = torch.device(args.device)
    head = nn.Linear(FEATURES[task][1], FEATURES[task][2]).to(device)
    head.load_state_dict(checkpoint["head"])
    predictions = predict(head, cache, checkpoint["mean"], checkpoint["std"], task, device, args.batch_size)
    if task == "attributes":
        if checkpoint["thresholds"] is None:
            raise ValueError("attribute head lacks validation-selected thresholds")
        metrics = attribute_metrics(cache.targets, predictions, checkpoint["thresholds"], checkpoint.get("attribute_names"))
        metrics["threshold_source"] = checkpoint["threshold_source"]
    else:
        metrics = landmark_metrics(cache.targets, predictions)
    metrics.update({"task": task, "split": cache.split, "condition": cache.metadata.get("condition"),
                    "checkpoint": str(Path(args.checkpoint).resolve()), "checkpoint_sha256": file_hash(args.checkpoint),
                    "cache": cache.descriptor(), "selection_uses_test": False,
                    "fraction": checkpoint["contract"]["fraction"], "seed": checkpoint["contract"]["seed"],
                    "best_epoch": checkpoint["best_epoch"], "selection_value": checkpoint["best_value"]})
    atomic_json(outdir / "metrics.json", metrics)
    temp = outdir / "predictions.npz.tmp"
    with temp.open("wb") as handle:
        np.savez_compressed(handle, names=np.asarray(cache.names), targets=cache.targets, predictions=predictions,
                            thresholds=checkpoint["thresholds"] if task == "attributes" else np.asarray([], dtype=np.float64))
        handle.flush(); os.fsync(handle.fileno())
    os.replace(temp, outdir / "predictions.npz")
    receipt = {"status": "completed", "completed": True, "task": task, "split": cache.split,
               "samples": len(cache.names), "metrics_sha256": file_hash(outdir / "metrics.json"),
               "predictions_sha256": file_hash(outdir / "predictions.npz"),
               "checkpoint_sha256": metrics["checkpoint_sha256"], "completed_at_unix": time.time(),
               "contract": contract, "artifacts_sha256": {name: file_hash(outdir / name) for name in
                                                           ("evaluation_manifest.json", "metrics.json", "predictions.npz")}}
    atomic_json(outdir / "completion.json", receipt)
    return receipt


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train")
    train.add_argument("--task", choices=tuple(FEATURES), required=True)
    train.add_argument("--train-cache", required=True); train.add_argument("--val-cache", required=True)
    train.add_argument("--data-root", required=True); train.add_argument("--outdir", required=True)
    train.add_argument("--fraction", type=float, choices=(0.1, 1.0), default=1.0)
    train.add_argument("--seed", type=int, default=44)
    train.add_argument("--device", default="cuda:0"); train.add_argument("--epochs", type=int, default=50)
    train.add_argument("--patience", type=int, default=10); train.add_argument("--batch-size", type=int, default=1024)
    train.add_argument("--lr", type=float, default=0.001); train.add_argument("--weight-decay", type=float, default=0.01)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--checkpoint", required=True); evaluate.add_argument("--cache", required=True)
    evaluate.add_argument("--data-root", required=True); evaluate.add_argument("--outdir", required=True)
    evaluate.add_argument("--device", default="cuda:0"); evaluate.add_argument("--batch-size", type=int, default=1024)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.batch_size <= 0:
        raise ValueError("batch size must be positive")
    if args.command == "train":
        if args.epochs <= 0 or args.patience <= 0 or args.lr <= 0 or args.weight_decay < 0:
            raise ValueError("invalid training hyperparameters")
        return train_probe(args)
    return evaluate_probe(args)


if __name__ == "__main__":
    main()
