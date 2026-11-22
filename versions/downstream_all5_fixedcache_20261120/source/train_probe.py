#!/usr/bin/env python3
"""Train and evaluate frozen CelebA linear/MLP probes with train-only statistics."""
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
READOUTS = {"mean": ("global.npy", 384), "cls": ("cls.npy", 384),
            "mean_cls": ("mean_cls.npy", 768), "spatial": ("spatial.npy", 6144)}


def resolve_readout(task, readout="legacy"):
    return ("mean" if task == "attributes" else "spatial") if readout == "legacy" else readout


def feature_configuration(task, readout="legacy"):
    filename, width = READOUTS[resolve_readout(task, readout)]
    return filename, width, FEATURES[task][2]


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
    def __init__(self, directory, task, metadata, expected_split=None, require_clean=False, expected_condition=None,
                 readout="legacy"):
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
        self.condition = condition
        if require_clean and condition != "clean":
            raise ValueError(f"training and selection require a clean cache; condition={condition!r}")
        if expected_condition is not None and condition != expected_condition:
            raise ValueError(f"cache condition mismatch: expected {expected_condition}, found {condition}")
        self.readout = resolve_readout(task, readout)
        filename, width, _ = feature_configuration(task, self.readout)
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
        self.identity["readout"] = self.readout
        if not all(self.identity.get(key) for key in ("model_id", "checkpoint_sha256", "extraction_signature")):
            raise ValueError("feature cache has no model/checkpoint/extraction provenance")

    def descriptor(self):
        return {"directory": str(self.directory), "names_sha256": self.names_sha256,
                "samples": len(self.names), "split": self.split,
                "condition": self.condition, "readout": self.readout,
                "metadata_sha256": file_hash(self.directory / "metadata.json"),
                "completion_sha256": file_hash(self.directory / "completion.json"),
                "identity": self.identity}


def validate_pair(train, val):
    for cache in (train, val):
        if (cache.metadata.get("mask_resampled_each_epoch") is not False
                or cache.metadata.get("mask_seed") != 1044):
            raise ValueError("fixed-cache fitting requires immutable mask75 views with seed1044")
    if train.splits != {"train"} or val.splits != {"val"} or val.condition != "mask75":
        raise ValueError("head fitting requires official train and mask75 validation splits")
    if train.condition != "mask75":
        raise ValueError("unsupported training mask condition")
    if set(train.names) & set(val.names):
        raise ValueError("train and validation names overlap")
    if train.identity != val.identity:
        raise ValueError("train and validation feature model provenance differs")


def choose_subset(names, fraction, seed):
    if fraction not in (0.01, 0.1, 1.0):
        raise ValueError("fraction must be 0.01, 0.1 or 1.0")
    sorted_indices = np.asarray(sorted(range(len(names)), key=lambda i: names[i]), dtype=np.int64)
    if fraction == 1.0:
        return sorted_indices
    selected = np.random.default_rng(seed).choice(sorted_indices, max(1, int(np.floor(len(names) * fraction))), replace=False)
    return np.asarray(sorted(selected, key=lambda i: names[i]), dtype=np.int64)


def fit_landmark_mean(targets, selected):
    values = np.asarray(targets, dtype=np.float64)[selected]
    if values.ndim != 2 or values.shape[1] != 10 or not len(values) or not np.isfinite(values).all():
        raise ValueError("landmark mean requires finite selected training targets [N,10]")
    return values.mean(axis=0).astype(np.float32)


def mean_landmark_baseline(training_mean, evaluation_targets):
    """Evaluate an already fitted train-only mean; never refit on evaluation data."""
    center = np.asarray(training_mean, dtype=np.float32)
    targets = np.asarray(evaluation_targets)
    if center.shape != (10,) or not np.isfinite(center).all():
        raise ValueError("expected ten finite train-only mean coordinates")
    return landmark_metrics(targets, np.broadcast_to(center, targets.shape))


def head_configuration(task, head_type, readout="legacy"):
    if head_type not in ("linear", "mlp"):
        raise ValueError(f"unsupported head: {head_type}")
    return {"type": head_type, "input_dim": feature_configuration(task, readout)[1], "output_dim": FEATURES[task][2],
            "readout": resolve_readout(task, readout),
            "hidden_dim": 256 if head_type == "mlp" else None,
            "activation": "GELU" if head_type == "mlp" else None,
            "dropout": 0.1 if head_type == "mlp" else 0.0}


def build_head(task, head_type, training_landmark_mean=None, initialize=True, readout="legacy"):
    config = head_configuration(task, head_type, readout)
    if head_type == "linear":
        head = nn.Linear(config["input_dim"], config["output_dim"])
        output_layer = head
    else:
        head = nn.Sequential(nn.Linear(config["input_dim"], 256), nn.GELU(), nn.Dropout(0.1),
                             nn.Linear(256, config["output_dim"]))
        output_layer = head[-1]
    if task == "landmarks" and initialize:
        center = np.asarray(training_landmark_mean, dtype=np.float32)
        if center.shape != (10,) or not np.isfinite(center).all():
            raise ValueError("landmark output initialization requires selected-training mean coordinates")
        with torch.no_grad():
            output_layer.weight.zero_()
            output_layer.bias.copy_(torch.from_numpy(center))
    return head


def normalize_training_arguments(args):
    # Defaults also support programmatic callers using the earlier Namespace.
    args.head = getattr(args, "head", "linear")
    args.readout = resolve_readout(args.task, getattr(args, "readout", "legacy"))
    args.train_condition = getattr(args, "train_condition", "clean")
    if args.lr is None:
        args.lr = 1e-4 if args.task == "landmarks" else 1e-3
    return args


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


def training_contract(args, train, val, subset_names, metadata, training_landmark_mean=None):
    return {"task": args.task, "fraction": args.fraction, "seed": args.seed,
            "epochs": args.epochs, "patience": args.patience, "batch_size": args.batch_size,
            "lr": args.lr, "weight_decay": args.weight_decay,
            "numeric_precision": "float32_tf32_disabled", "torch_threads": 2,
            "landmark_loss": "smooth_l1", "train_cache": train.descriptor(),
            "val_cache": val.descriptor(), "subset_names_sha256": names_hash(subset_names),
            "annotation_sha256": annotation_digest(metadata), "feature": feature_configuration(args.task, args.readout)[0], "readout": args.readout,
            "source_sha256": {name: file_hash(Path(__file__).resolve().parent / name)
                              for name in ("train_probe.py", "metrics.py", "data.py")},
            "head": args.head, "head_config": head_configuration(args.task, args.head, args.readout),
            "train_condition": args.train_condition, "selection_condition": "mask75",
            "train_mask_resampled_each_epoch": False,
            "train_mask_seed": train.metadata["mask_seed"],
            "train_feature_policy": "fixed_mask75_cache_v1",
            "landmark_train_mean": training_landmark_mean.tolist() if training_landmark_mean is not None else None,
            "output_initialization": "zero_output_weights_bias_selected_training_mean; learns residual from mean"
            if args.task == "landmarks" else "PyTorch_seeded_default",
            "standardization": "selected_training_images_only"}


def train_probe(args):
    normalize_training_arguments(args)
    with output_lock(args.outdir):
        configure_numerics()
        return _train_probe(args)


def _train_probe(args):
    outdir = Path(args.outdir).resolve()
    metadata = load_metadata(args.data_root)
    train = FeatureCache(args.train_cache, args.task, metadata, "train", expected_condition=args.train_condition, readout=args.readout)
    val = FeatureCache(args.val_cache, args.task, metadata, "val", expected_condition="mask75", readout=args.readout)
    validate_pair(train, val)
    selected = choose_subset(train.names, args.fraction, args.seed)
    subset_names = [train.names[index] for index in selected]
    training_landmark_mean = fit_landmark_mean(train.targets, selected) if args.task == "landmarks" else None
    val_mean_baseline = mean_landmark_baseline(training_landmark_mean, val.targets) if args.task == "landmarks" else None
    contract = training_contract(args, train, val, subset_names, metadata, training_landmark_mean)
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
    head = build_head(args.task, args.head, training_landmark_mean, readout=args.readout).to(device)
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
                "val_mean_baseline": val_mean_baseline,
                "selection_split": "val", "test_used_for_training_or_selection": False})
    criterion = nn.BCEWithLogitsLoss() if args.task == "attributes" else nn.SmoothL1Loss()
    rows = (state.get("history_rows", []) if last_path.exists() else [])
    if not rows and (outdir / "history.json").exists():
        rows = read_json(outdir / "history.json")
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
            metrics["val_mean_baseline_nme"] = val_mean_baseline["nme"]
            metrics["val_mean_baseline"] = val_mean_baseline
            value = metrics["nme"]
            improved = value < best_value
        if improved:
            best_value, best_epoch, bad_epochs = value, epoch, 0
        else:
            bad_epochs += 1
        row = {"epoch": epoch, "train_loss": loss_sum / seen, "selection_value": value,
               "best_value": best_value, "improved": improved, "bad_epochs": bad_epochs}
        state = {"format_version": FORMAT_VERSION, "kind": "celeba_frozen_linear_probe", "task": args.task,
                 "contract": contract, "head": copy.deepcopy(head.state_dict()),
                 "optimizer": optimizer.state_dict(), "mean": mean, "std": std,
                 "next_epoch": epoch + 1, "best_value": best_value, "best_epoch": best_epoch,
                 "bad_epochs": bad_epochs, "validation_metrics": metrics, "thresholds": thresholds,
                 "threshold_source": "selected_checkpoint_mask75_validation_per_attribute_max_F1" if thresholds is not None else None,
                 "rng": rng_state(device), "attribute_names": metadata.get("attribute_names"),
                 "head_config": head_configuration(args.task, args.head, args.readout),
                 "landmark_train_mean": training_landmark_mean,
                 "arguments": vars(args), "saved_at_unix": time.time(), "history_rows": rows + [row]}
        if improved:
            atomic_checkpoint(best_path, state)
            atomic_json(outdir / "validation_metrics.json", metrics)
        atomic_checkpoint(last_path, state)
        rows.append(row)
        atomic_json(outdir / "history.json", rows)
        print(json.dumps(rows[-1], allow_nan=False), flush=True)
    if not best_path.exists():
        raise ValueError("training produced no selected checkpoint")
    selected_state = load_checkpoint(best_path)
    terminal_state = load_checkpoint(last_path)
    # A crash after the final checkpoint but before history.json must not lose its final row.
    atomic_json(outdir / "history.json", terminal_state["history_rows"])
    receipt = {"status": "completed", "completed": True, "task": args.task,
               "best_checkpoint": str(best_path), "best_checkpoint_sha256": file_hash(best_path),
               "last_checkpoint": str(last_path), "last_checkpoint_sha256": file_hash(last_path),
               "epochs_completed": terminal_state["next_epoch"], "best_epoch": selected_state["best_epoch"],
               "selection_metric": "macro_ap" if args.task == "attributes" else "nme",
               "selection_value": selected_state["best_value"], "test_used": False,
               "head": args.head, "head_config": head_configuration(args.task, args.head, args.readout),
               "train_condition": args.train_condition,
               "landmark_train_mean": contract["landmark_train_mean"],
               "val_mean_baseline_nme": val_mean_baseline["nme"] if val_mean_baseline is not None else None,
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
    readout = checkpoint["contract"].get("readout", "legacy")
    metadata = load_metadata(args.data_root)
    if checkpoint["contract"]["annotation_sha256"] != annotation_digest(metadata):
        raise ValueError("evaluation annotations differ from fitting annotations")
    cache = FeatureCache(args.cache, task, metadata, readout=readout)
    if cache.condition != "mask75":
        raise ValueError("this suite only evaluates 75 percent masked inputs")
    if cache.split not in ("val", "test"):
        raise ValueError("evaluation accepts official val/test caches only")
    if cache.identity != checkpoint["contract"]["train_cache"]["identity"]:
        raise ValueError("evaluation cache and probe model provenance differs")
    outdir = Path(args.outdir).resolve()
    contract = {"task": task, "checkpoint_sha256": file_hash(args.checkpoint),
                "cache": cache.descriptor(), "annotation_sha256": annotation_digest(metadata),
                "batch_size": args.batch_size, "device": args.device,
                "numeric_precision": "float32_tf32_disabled", "torch_threads": 2,
                "head_config": checkpoint["contract"].get("head_config", head_configuration(task, "linear", readout)),
                "train_condition": checkpoint["contract"].get("train_condition", "clean"),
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
    head_type = checkpoint["contract"].get("head", "linear")
    expected_head_config = head_configuration(task, head_type, readout)
    if (checkpoint.get("head_config", expected_head_config) != expected_head_config
            or checkpoint["contract"].get("head_config", expected_head_config) != expected_head_config):
        raise ValueError("checkpoint head construction differs from its contract")
    head = build_head(task, head_type, initialize=False, readout=readout).to(device)
    head.load_state_dict(checkpoint["head"])
    predictions = predict(head, cache, checkpoint["mean"], checkpoint["std"], task, device, args.batch_size)
    if task == "attributes":
        if checkpoint["thresholds"] is None:
            raise ValueError("attribute head lacks validation-selected thresholds")
        metrics = attribute_metrics(cache.targets, predictions, checkpoint["thresholds"], checkpoint.get("attribute_names"))
        metrics["threshold_source"] = checkpoint["threshold_source"]
    else:
        metrics = landmark_metrics(cache.targets, predictions)
        training_landmark_mean = checkpoint.get("landmark_train_mean")
        if training_landmark_mean is not None:
            baseline = mean_landmark_baseline(training_landmark_mean, cache.targets)
            metrics["train_mean_baseline"] = baseline
            metrics["mean_baseline_nme"] = baseline["nme"]
            metrics["mean_baseline_failure_rate"] = baseline["failure_rate"]
    metrics.update({"task": task, "split": cache.split, "condition": cache.metadata.get("condition"),
                    "checkpoint": str(Path(args.checkpoint).resolve()), "checkpoint_sha256": file_hash(args.checkpoint),
                    "cache": cache.descriptor(), "selection_uses_test": False,
                    "fraction": checkpoint["contract"]["fraction"], "seed": checkpoint["contract"]["seed"],
                    "head": head_type, "head_config": expected_head_config, "readout": resolve_readout(task, readout),
                    "train_condition": checkpoint["contract"].get("train_condition", "clean"),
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
    train.add_argument("--head", choices=("linear", "mlp"), default="linear")
    train.add_argument("--readout", choices=("legacy", *READOUTS), default="legacy")
    train.add_argument("--train-condition", choices=("clean", "mask50", "mask75"), default="clean")
    train.add_argument("--fraction", type=float, choices=(0.01, 0.1, 1.0), default=1.0)
    train.add_argument("--seed", type=int, default=44)
    train.add_argument("--device", default="cuda:0"); train.add_argument("--epochs", type=int, default=200)
    train.add_argument("--patience", type=int, default=30); train.add_argument("--batch-size", type=int, default=1024)
    train.add_argument("--lr", type=float, default=None, help="defaults: attributes 1e-3, landmarks 1e-4")
    train.add_argument("--weight-decay", type=float, default=0.01)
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
        normalize_training_arguments(args)
        if args.epochs <= 0 or args.patience <= 0 or args.lr <= 0 or args.weight_decay < 0:
            raise ValueError("invalid training hyperparameters")
        return train_probe(args)
    return evaluate_probe(args)


if __name__ == "__main__":
    main()
