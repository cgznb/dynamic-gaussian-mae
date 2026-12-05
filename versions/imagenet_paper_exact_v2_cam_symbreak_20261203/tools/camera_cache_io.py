"""Index-aligned NPZ cache I/O shared by offline EXIF and teacher extractors."""
from __future__ import annotations
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
from importlib import metadata as package_metadata


def package_versions(names):
    """Record installed distributions without importing optional teacher stacks."""
    result = {}
    for name in names:
        try:
            result[name] = package_metadata.version(name)
        except package_metadata.PackageNotFoundError:
            result[name] = "not-distribution-versioned"
    return result


def paths_sha256(rows):
    digest = hashlib.sha256()
    for path, label in rows:
        digest.update(f"{path}\t{label}\n".encode())
    return digest.hexdigest()


def load_index(path, data_root=None):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        index = json.load(handle)
    if index.get("format_version") != 1:
        raise ValueError("Unsupported ImageNet index format_version")
    if data_root is not None and Path(index["data_root"]).resolve() != Path(data_root).resolve():
        raise ValueError("--data-root does not match the supplied ImageNet index")
    for split in ("train", "val"):
        sha = paths_sha256(index[split])
        stored = index.get("summary", {}).get(f"{split}_paths_sha256")
        if stored is not None and stored != sha:
            raise ValueError(f"Corrupt {split} index paths hash")
    return index


def empty_arrays(index):
    result = {}
    for split in ("train", "val"):
        n = len(index[split])
        result.update({f"{split}_focal_px": np.full(n, np.nan, dtype=np.float32),
                       f"{split}_orig_wh": np.zeros((n, 2), dtype=np.uint16),
                       f"{split}_conf": np.zeros(n, dtype=np.float32),
                       f"{split}_valid": np.zeros(n, dtype=np.uint8),
                       f"{split}_processed": np.zeros(n, dtype=np.uint8)})
    return result


def filter_focal(focal, conf, width, height):
    valid = math.isfinite(float(focal)) and max(width, height) > 0 and 0.23 <= float(focal)/max(width, height) <= 5.70
    confidence = float(np.clip(conf, 0, 1)) if math.isfinite(float(conf)) else 0.0
    return (float(focal), confidence, 1) if valid and confidence > 0 else (float("nan"), 0.0, 0)


def cache_metadata(index, arrays, provider, **extra):
    meta = {"format_version": 1, "provider": provider,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "num_shards": 1}
    for split in ("train", "val"):
        meta[f"{split}_paths_sha256"] = paths_sha256(index[split])
        meta[f"{split}_valid_count"] = int(arrays[f"{split}_valid"].sum())
        meta[f"{split}_processed_count"] = int(arrays[f"{split}_processed"].sum())
    good = arrays["train_valid"].astype(bool)
    wh = arrays["train_orig_wh"][good].astype(np.float64)
    norm = arrays["train_focal_px"][good] / np.sqrt(wh[:,0]*wh[:,1])
    meta["train_median_norm_focal"] = float(np.median(norm)) if len(norm) else None
    meta.update(extra)
    return meta


def atomic_save_cache(output, arrays, metadata):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + f".tmp.{os.getpid()}")
    try:
        with open(tmp, "wb") as handle:
            np.savez_compressed(handle, metadata_json=np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False)), **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, output)
    finally:
        if tmp.exists():
            tmp.unlink()


def read_cache(path):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata_json"].item()))
        arrays = {key: data[key].copy() for key in data.files if key != "metadata_json"}
    return arrays, meta


def merge_shards(paths, index, output):
    result, metas = empty_arrays(index), []
    seen = {split: np.zeros(len(index[split]), bool) for split in ("train", "val")}
    for path in paths:
        arrays, meta = read_cache(path)
        metas.append(meta)
        for split in ("train", "val"):
            if meta.get(f"{split}_paths_sha256") != paths_sha256(index[split]):
                raise ValueError(f"Shard {path} {split} index mismatch")
            take = arrays[f"{split}_processed"].astype(bool)
            if take.shape != seen[split].shape or np.any(take & seen[split]):
                raise ValueError(f"Shard {path} overlap or length mismatch in {split}")
            for key, value in arrays.items():
                if key.startswith(split + "_"):
                    if key not in result:
                        result[key] = np.zeros_like(value)
                    result[key][take] = value[take]
            seen[split] |= take
    if not metas:
        raise ValueError("No shards supplied")
    providers = {meta["provider"] for meta in metas}
    if len(providers) != 1:
        raise ValueError("Cannot merge shards from different teacher providers")
    provenance = metas[0].get("provenance")
    if any(meta.get("provenance") != provenance for meta in metas):
        raise ValueError("Cannot merge shards with different or missing extraction provenance")
    total = metas[0].get("num_shards", 1)
    ranks = {meta.get("shard_rank", 0) for meta in metas}
    if len(metas) != total or ranks != set(range(total)) or any(meta.get("num_shards", 1) != total for meta in metas):
        raise ValueError("Missing, duplicated, or inconsistent shard ranks")
    if not all(mask.all() for mask in seen.values()):
        raise ValueError("Incomplete shard coverage")
    extra = dict(merged_from=[str(p) for p in paths])
    if provenance is not None:
        extra["provenance"] = provenance
    extra["extraction_devices"] = sorted({str(meta.get("extraction_device", "cpu")) for meta in metas})
    metadata = cache_metadata(index, result, metas[0]["provider"], **extra)
    atomic_save_cache(output, result, metadata)
    return metadata
