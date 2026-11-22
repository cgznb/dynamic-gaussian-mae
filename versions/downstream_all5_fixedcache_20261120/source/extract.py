#!/usr/bin/env python3
"""Extract isolated, frozen encoder caches without importing any renderer."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

try:
    from .data import CelebADataset, load_metadata
    from .encoder import FrozenEncoder, FEATURE_PROTOCOL, MASK_PROTOCOL, make_visible_mask, feature_dimensions
except ImportError:
    from data import CelebADataset, load_metadata
    from encoder import FrozenEncoder, FEATURE_PROTOCOL, MASK_PROTOCOL, make_visible_mask, feature_dimensions


CONDITIONS = ("clean", "mask25", "mask50", "mask75", "mask90")
TRAIN_CONDITIONS = ("clean", "mask50", "mask75")
MASK_CACHE_POLICY = "fixed filename+mask_seed per condition; reused unchanged across downstream epochs; no online resampling"


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def names_sha256(names):
    return hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _sync_file(path):
    with Path(path).open("rb") as stream:
        os.fsync(stream.fileno())


def _verified_cache(outdir, expected_identity=None):
    """Validate complete bytes and self-consistent provenance, without CUDA."""
    outdir = Path(outdir)
    receipt_path = outdir / "completion.json"
    if not receipt_path.exists():
        return None
    receipt = json.loads(receipt_path.read_text())
    metadata_path = outdir / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    if receipt.get("completed") is not True or receipt.get("status") != "complete":
        raise ValueError(f"Invalid existing completion receipt: {receipt_path}")
    identity = metadata.get("identity")
    if not isinstance(identity, dict) or canonical_hash(identity) != metadata.get("identity_sha256"):
        raise ValueError("Completed cache identity is missing or inconsistent")
    if any(metadata.get(key) != value for key, value in identity.items()):
        raise ValueError("Completed cache metadata differs from its identity")
    if expected_identity is not None and identity != expected_identity:
        raise ValueError(f"Completed cache identity differs; select a new output directory: {outdir}")
    if receipt.get("metadata_sha256") != sha256(metadata_path):
        raise ValueError("Completed cache metadata hash mismatch")
    common = metadata.get("extraction_protocol")
    if not isinstance(common, dict) or canonical_hash(common) != metadata.get("extraction_signature"):
        raise ValueError("Completed cache extraction signature is invalid")
    if any(metadata.get(key) != value for key, value in common.items()):
        raise ValueError("Completed cache common provenance differs from its signature")
    for key in ("checkpoint_sha256", "extraction_signature", "names_sha256", "count", "split",
                "condition", "execution_kind", "start_index", "stop_index", "split_total_count",
                "split_names_sha256", "shard_index", "num_shards"):
        if receipt.get(key) != metadata.get(key):
            raise ValueError(f"Completed cache receipt/metadata mismatch: {key}")
    if set(receipt.get("files", {})) != {f"{name}.npy" for name in feature_dimensions(384)} | {"names.json"}:
        raise ValueError("Completed cache receipt must cover all four readout arrays and names")
    for filename, info in receipt["files"].items():
        if sha256(outdir / filename) != info["sha256"]:
            raise ValueError(f"Completed cache file hash mismatch: {filename}")
    for feature in feature_dimensions(384):
        values = np.load(outdir / f"{feature}.npy", mmap_mode="r", allow_pickle=False)
        if list(values.shape) != metadata["feature_shapes"][feature] or values.dtype != np.float16:
            raise ValueError(f"Completed cache shape/dtype mismatch: {feature}")
        if list(values.shape) != receipt["files"][f"{feature}.npy"]["shape"]:
            raise ValueError(f"Completed cache receipt shape mismatch: {feature}")
        if receipt["files"][f"{feature}.npy"].get("dtype") != "float16":
            raise ValueError(f"Completed cache receipt dtype mismatch: {feature}")
    names = json.loads((outdir / "names.json").read_text())
    if (not names or len(names) != metadata["count"] or names != sorted(set(names))
            or names_sha256(names) != metadata["names_sha256"]):
        raise ValueError("Completed cache filename digest mismatch")
    return dict(receipt=receipt, metadata=metadata, names=names, directory=outdir)


def _verify_existing(outdir, identity):
    result = _verified_cache(outdir, identity)
    return result["receipt"] if result else None


def _validate_extract_args(args):
    if args.batch_size <= 0 or args.workers < 0 or args.torch_threads <= 0:
        raise ValueError("batch-size/torch-threads must be positive and workers nonnegative")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("limit must be positive")
    if args.condition not in CONDITIONS or args.split not in {"train", "val", "test"}:
        raise ValueError("Unsupported split or masking condition")
    if args.split == "train" and args.condition not in TRAIN_CONDITIONS:
        raise ValueError("Training caches support clean, mask50 or mask75 only")
    shard, count = getattr(args, "shard_index", None), getattr(args, "num_shards", None)
    if (shard is None) != (count is None):
        raise ValueError("shard-index and num-shards must be supplied together")
    if count is not None and (count < 1 or not 0 <= shard < count):
        raise ValueError("Require num-shards >= 1 and 0 <= shard-index < num-shards")
    if count is not None and args.limit is not None:
        raise ValueError("A bounded capacity probe cannot also be an official split shard")


def official_split_names(annotations, split):
    split_id = {"train": 0, "val": 1, "test": 2}[split]
    if len(annotations["names"]) != len(annotations["splits"]):
        raise ValueError("Annotation names and split lengths differ")
    names = sorted(name for name, part in zip(annotations["names"], annotations["splits"]) if part == split_id)
    if not names or len(names) != len(set(names)):
        raise ValueError("Official split names must be nonempty and unique")
    return names


def shard_bounds(total, index, count):
    if total <= 0 or count < 1 or count > total or not 0 <= index < count:
        raise ValueError("Invalid nonempty contiguous shard range")
    return total * index // count, total * (index + 1) // count


def _cache_spec(args, model_config=None):
    """Construct authoritative identities using CPU-only reads and hashes."""
    _validate_extract_args(args)
    checkpoint = Path(args.checkpoint).resolve()
    checkpoint_digest = sha256(checkpoint)
    if model_config is None:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model_config = payload.get("model_config") or payload.get("config", {}).get("model")
        del payload
        if not isinstance(model_config, dict):
            raise ValueError("Checkpoint has no model configuration")
    if sha256(checkpoint) != checkpoint_digest:
        raise RuntimeError("Checkpoint changed while reading identity")
    annotations = load_metadata(args.data_root)
    all_names = official_split_names(annotations, args.split)
    shard, count = getattr(args, "shard_index", None), getattr(args, "num_shards", None)
    start, stop = (shard_bounds(len(all_names), shard, count) if count is not None
                   else (0, min(args.limit, len(all_names)) if args.limit is not None else len(all_names)))
    names = all_names[start:stop]
    suite_dir = Path(__file__).resolve().parent
    source_hashes = {name: sha256(suite_dir / name) for name in ("data.py", "encoder.py", "extract.py")}
    common = dict(checkpoint_sha256=checkpoint_digest, model_config=model_config,
                  feature_protocol=FEATURE_PROTOCOL, mask_protocol=MASK_PROTOCOL,
                  mask_seed=args.mask_seed, mask_cache_policy=MASK_CACHE_POLICY,
                  mask_resampled_each_epoch=False, data_root=str(Path(args.data_root).resolve()),
                  partition_sha256=annotations["hashes"]["list_eval_partition.txt"]["sha256"],
                  source_sha256=source_hashes, inference_dtype="float32", storage_dtype="float16",
                  torch_version=str(torch.__version__), numpy_version=np.__version__,
                  image_input="aligned RGB [0,1], center crop H208 W176, no resize or augmentation",
                  spatial_order="row-major 4x4 cells; D channels contiguous; adaptive bins; visible denominator")
    common = json.loads(json.dumps(common))  # Normalize tuple-valued checkpoint configs to JSON identity.
    execution = "split_shard" if count is not None else ("bounded_probe" if args.limit is not None else "full_split")
    identity = dict(**common, model_id=args.model_id or checkpoint.stem,
                    extraction_signature=canonical_hash({k: v for k, v in common.items() if k != "mask_seed"}),
                    view_signature=canonical_hash(common), split=args.split, condition=args.condition,
                    names_sha256=names_sha256(names), count=len(names), execution_kind=execution,
                    split_total_count=len(all_names), split_names_sha256=names_sha256(all_names),
                    start_index=start, stop_index=stop, shard_index=shard, num_shards=count,
                    requested_limit=args.limit, batch_size=args.batch_size, device=str(torch.device(args.device)),
                    torch_threads=args.torch_threads)
    return dict(identity=identity, common=common, annotations=annotations, names=names,
                checkpoint=checkpoint, checkpoint_digest=checkpoint_digest)


def cache_expected_identity(args):
    """Public CPU-only identity helper for controller recovery of extract jobs."""
    if getattr(args, "merge_shards", None):
        raise ValueError("Use validate_completed_args for merge jobs")
    return _cache_spec(args)["identity"]


def validate_completed_args(args):
    """Return a verified receipt or None, without constructing a CUDA model."""
    if not (Path(args.outdir) / "completion.json").exists():
        return None
    if getattr(args, "merge_shards", None):
        return merge_shards(args.merge_shards, args, validate_only=True)
    return _verify_existing(Path(args.outdir), cache_expected_identity(args))


def extract(args):
    spec = _cache_spec(args)
    identity, common = spec["identity"], spec["common"]
    annotations, names = spec["annotations"], spec["names"]
    checkpoint, checkpoint_digest = spec["checkpoint"], spec["checkpoint_digest"]
    execution_kind = identity["execution_kind"]
    torch.set_num_threads(args.torch_threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Only CPU and CUDA extraction are supported")
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / ".extract.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another extractor owns {outdir}") from exc
        existing = _verify_existing(outdir, identity)
        if existing is not None:
            print(json.dumps(dict(status="verified_existing", outdir=str(outdir), count=len(names))), flush=True)
            return existing
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("Requested CUDA device is unavailable")
            torch.cuda.set_device(device)
            torch.cuda.reset_peak_memory_stats(device)
        model = FrozenEncoder.load(checkpoint)
        if sha256(checkpoint) != checkpoint_digest:
            raise RuntimeError("Checkpoint changed while loading; use an immutable export")
        features_shape = {name: [len(names), width] for name, width in feature_dimensions(model.dim).items()}
        metadata = dict(identity, schema_version=2, identity=identity, extraction_protocol=common,
                        identity_sha256=canonical_hash(identity),
                        feature_shapes=features_shape, dtype="float16",
                        checkpoint_path=str(checkpoint), label_inputs_to_encoder=False,
                        annotations_verified=True, annotation_hashes=annotations["hashes"],
                        timing_scope="encoder feature extraction including image loading and cache writes; not full GMAE inference")
        atomic_json(outdir / "metadata.json", metadata)
        atomic_json(outdir / "names.json", names)
        arrays = {key: np.lib.format.open_memmap(outdir / f".{key}.npy.partial", mode="w+",
                                                dtype=np.float16, shape=tuple(shape))
                  for key, shape in features_shape.items()}
        model = model.to(device).eval()
        loader = DataLoader(CelebADataset(args.data_root, names), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda",
                            persistent_workers=args.workers > 0)
        started_at = datetime.now(timezone.utc).isoformat()
        start = time.perf_counter()
        offset = 0
        with torch.inference_mode():
            for images, batch_names in loader:
                if list(batch_names) != names[offset:offset + len(images)]:
                    raise RuntimeError("DataLoader filename order differs from the cache manifest")
                images = images.to(device, dtype=torch.float32, non_blocking=device.type == "cuda")
                mask = make_visible_mask(batch_names, args.condition, args.mask_seed, model.num_patches, device)
                outputs = model(images, mask)
                for feature, array in arrays.items():
                    values = outputs[feature].float().cpu().numpy()
                    if not np.isfinite(values).all() or np.any(np.abs(values) > np.finfo(np.float16).max):
                        raise ValueError(f"Nonfinite or float16-overflowing features: {feature}")
                    array[offset:offset + len(images)] = values.astype(np.float16)
                offset += len(images)
                if offset == len(names) or offset % max(args.batch_size * 100, 1) == 0:
                    elapsed = time.perf_counter() - start
                    atomic_json(outdir / "progress.json", dict(status="extracting", count=offset,
                                target=len(names), elapsed_seconds=elapsed, images_per_second=offset / elapsed))
        if offset != len(names):
            raise RuntimeError("Extraction ended before every manifest image was written")
        for feature, array in arrays.items():
            array.flush()
            temporary = outdir / f".{feature}.npy.partial"
            _sync_file(temporary)
            os.replace(temporary, outdir / f"{feature}.npy")
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        files = {f"{feature}.npy": dict(sha256=sha256(outdir / f"{feature}.npy"),
                                       shape=shape, dtype="float16") for feature, shape in features_shape.items()}
        files["names.json"] = dict(sha256=sha256(outdir / "names.json"))
        receipt = dict(schema_version=2, status="complete", completed=True, count=offset,
                       split=args.split, condition=args.condition, execution_kind=execution_kind,
                       **{key: identity[key] for key in ("start_index", "stop_index", "split_total_count",
                                                          "split_names_sha256", "shard_index", "num_shards")},
                       names_sha256=identity["names_sha256"], checkpoint_sha256=checkpoint_digest,
                       extraction_signature=identity["extraction_signature"],
                       metadata_sha256=sha256(outdir / "metadata.json"), files=files,
                       started_at=started_at, completed_at=datetime.now(timezone.utc).isoformat(),
                       extraction_wall_seconds=elapsed, images_per_second=offset / elapsed,
                       timing_scope=metadata["timing_scope"],
                       peak_cuda_allocated_bytes=(torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None),
                       peak_cuda_reserved_bytes=(torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None))
        atomic_json(outdir / "completion.json", receipt)
        atomic_json(outdir / "progress.json", dict(status="complete", count=offset, target=len(names)))
        print(json.dumps(receipt, sort_keys=True), flush=True)
        return receipt


def _file_state(path):
    info = Path(path).stat()
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def merge_shards(shard_dirs, args, *, validate_only=False, chunk_rows=2048):
    """Validate and stream contiguous shards into an ordinary full-split cache.

    This path loads no encoder and touches no test images. It reads annotation
    manifests, checkpoint/source hashes and completed feature caches on CPU.
    Individual shard batches/devices may differ; all scientific provenance must
    agree. No source shard is removed or rewritten.
    """
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    if args.limit is not None or getattr(args, "shard_index", None) is not None or getattr(args, "num_shards", None) is not None:
        raise ValueError("Merge describes the full split and cannot specify limit or shard selection")
    directories = [Path(path).resolve() for path in shard_dirs]
    outdir = Path(args.outdir).resolve()
    if not directories or len(set(directories)) != len(directories) or outdir in directories:
        raise ValueError("Merge requires distinct source directories and a separate output directory")
    # Expected identity is computed before any CUDA setup and independently of
    # shard metadata, so changed source/checkpoint/partition bytes are rejected.
    spec = _cache_spec(args)
    requested, common = spec["identity"], spec["common"]
    names, annotations = spec["names"], spec["annotations"]
    with ExitStack() as locks:
        caches = []
        for directory in directories:
            if not directory.is_dir():
                raise FileNotFoundError(f"Missing shard directory: {directory}")
            handle = locks.enter_context((directory / ".extract.lock").open("a"))
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"Shard is still owned by an extractor: {directory}") from error
            cache = _verified_cache(directory)
            if cache is None:
                raise ValueError(f"Shard has no completion receipt: {directory}")
            meta = cache["metadata"]
            if meta["execution_kind"] != "split_shard":
                raise ValueError(f"Merge accepts only split_shard caches: {directory}")
            for key in ("model_id", "checkpoint_sha256", "extraction_signature", "split", "condition",
                        "split_total_count", "split_names_sha256"):
                if meta.get(key) != requested[key]:
                    raise ValueError(f"Shard provenance mismatch for {key}: {directory}")
            if meta.get("extraction_protocol") != common or meta.get("annotation_hashes") != annotations["hashes"]:
                raise ValueError(f"Shard source/mask/data signature differs: {directory}")
            count, index = meta.get("num_shards"), meta.get("shard_index")
            if not isinstance(count, int) or not isinstance(index, int):
                raise ValueError("Shard count/index must be integers")
            start, stop = shard_bounds(len(names), index, count)
            if (meta["start_index"], meta["stop_index"]) != (start, stop) or cache["names"] != names[start:stop]:
                raise ValueError(f"Shard is not its exact official contiguous filename range: {directory}")
            if meta["count"] != stop - start:
                raise ValueError("Shard count differs from its official range")
            tracked = ("metadata.json", "completion.json", "names.json", *[f"{name}.npy" for name in feature_dimensions(384)])
            cache["file_states"] = {filename: _file_state(directory / filename) for filename in tracked}
            cache["receipt_sha256"] = sha256(directory / "completion.json")
            caches.append(cache)
        caches.sort(key=lambda item: item["metadata"]["start_index"])
        expected_shards = caches[0]["metadata"]["num_shards"]
        if (len(caches) != expected_shards
                or any(cache["metadata"]["num_shards"] != expected_shards for cache in caches)
                or [cache["metadata"]["shard_index"] for cache in caches] != list(range(expected_shards))):
            raise ValueError("Shard collection has duplicate indices, missing shards or mixed shard counts")
        cursor = 0
        for cache in caches:
            if cache["metadata"]["start_index"] != cursor:
                raise ValueError("Shard collection has an overlap or a gap")
            cursor = cache["metadata"]["stop_index"]
        if cursor != len(names):
            raise ValueError("Shard collection does not cover the entire official split")
        widths = {feature: caches[0]["metadata"]["feature_shapes"][feature][1] for feature in feature_dimensions(384)}
        if widths != feature_dimensions(int(common["model_config"]["encoder_dim"])):
            raise ValueError("Shard feature widths differ from the checkpoint architecture")
        for cache in caches:
            for feature, width in widths.items():
                if cache["metadata"]["feature_shapes"][feature] != [cache["metadata"]["count"], width]:
                    raise ValueError("Feature shapes differ across shards")
        lineage = [dict(directory=str(cache["directory"]),
                        shard_index=cache["metadata"]["shard_index"], num_shards=expected_shards,
                        start_index=cache["metadata"]["start_index"], stop_index=cache["metadata"]["stop_index"],
                        batch_size=cache["metadata"]["batch_size"], device=cache["metadata"]["device"],
                        torch_threads=cache["metadata"]["torch_threads"],
                        names_sha256=cache["metadata"]["names_sha256"],
                        metadata_sha256=cache["receipt"]["metadata_sha256"],
                        receipt_sha256=cache["receipt_sha256"]) for cache in caches]
        identity = dict(requested, batch_size=None, device="merged_shards", torch_threads=None,
                        merge_sources=lineage, merge_protocol="contiguous-official-order-chunked-mmap-v1")
        existing = _verify_existing(outdir, identity)
        if validate_only:
            return existing
        if existing is not None:
            print(json.dumps(dict(status="verified_existing_merge", outdir=str(outdir), count=len(names))), flush=True)
            return existing
        outdir.mkdir(parents=True, exist_ok=True)
        output_lock = locks.enter_context((outdir / ".extract.lock").open("a"))
        try:
            fcntl.flock(output_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another operation owns merged output: {outdir}") from error
        # Close the check/acquire race against another completed merger.
        existing = _verify_existing(outdir, identity)
        if existing is not None:
            return existing
        started_at = datetime.now(timezone.utc).isoformat()
        start_time = time.perf_counter()
        shapes = {feature: [len(names), width] for feature, width in widths.items()}
        metadata = dict(identity, schema_version=2, identity=identity, extraction_protocol=common,
                        identity_sha256=canonical_hash(identity), feature_shapes=shapes, dtype="float16",
                        checkpoint_path=str(spec["checkpoint"]), label_inputs_to_encoder=False,
                        annotations_verified=True, annotation_hashes=annotations["hashes"],
                        timing_scope="CPU merge of verified completed shards; no model inference or test image reads")
        atomic_json(outdir / "metadata.json", metadata)
        atomic_json(outdir / "names.json", names)
        for feature, shape in shapes.items():
            temporary = outdir / f".{feature}.npy.partial"
            destination = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float16, shape=tuple(shape))
            for cache in caches:
                values = np.load(cache["directory"] / f"{feature}.npy", mmap_mode="r", allow_pickle=False)
                target_start = cache["metadata"]["start_index"]
                for local_start in range(0, len(values), chunk_rows):
                    block = values[local_start:local_start + chunk_rows]
                    if not np.isfinite(block).all():
                        raise ValueError(f"Nonfinite shard features: {cache['directory']}/{feature}.npy")
                    destination[target_start + local_start:target_start + local_start + len(block)] = block
                del values
            destination.flush()
            del destination
            _sync_file(temporary)
            os.replace(temporary, outdir / f"{feature}.npy")
        for cache in caches:
            if any(_file_state(cache["directory"] / filename) != state for filename, state in cache["file_states"].items()):
                raise RuntimeError("A completed source shard changed during merge")
        if sha256(spec["checkpoint"]) != spec["checkpoint_digest"]:
            raise RuntimeError("Checkpoint changed during merge")
        source_dir = Path(__file__).resolve().parent
        if any(sha256(source_dir / filename) != digest for filename, digest in common["source_sha256"].items()):
            raise RuntimeError("Extraction source changed during merge")
        files = {f"{feature}.npy": dict(sha256=sha256(outdir / f"{feature}.npy"), shape=shape, dtype="float16")
                 for feature, shape in shapes.items()}
        files["names.json"] = dict(sha256=sha256(outdir / "names.json"))
        receipt = dict(schema_version=2, status="complete", completed=True,
                       **{key: identity[key] for key in ("count", "split", "condition", "execution_kind",
                            "start_index", "stop_index", "split_total_count", "split_names_sha256",
                            "shard_index", "num_shards", "names_sha256", "checkpoint_sha256", "extraction_signature")},
                       metadata_sha256=sha256(outdir / "metadata.json"), files=files,
                       started_at=started_at, completed_at=datetime.now(timezone.utc).isoformat(),
                       merge_wall_seconds=time.perf_counter() - start_time, merged_shards=expected_shards,
                       merge_sources=lineage, timing_scope=metadata["timing_scope"], test_images_read=False)
        atomic_json(outdir / "completion.json", receipt)
        atomic_json(outdir / "progress.json", dict(status="complete", count=len(names), target=len(names)))
        print(json.dumps(dict(status="merged", count=len(names), shards=expected_shards, outdir=str(outdir))), flush=True)
        return receipt


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mask-seed", type=int, default=1044)
    parser.add_argument("--model-id")
    parser.add_argument("--limit", type=int, help="Bounded capacity/smoke probe, never a full-split cache")
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--shard-index", type=int, help="Zero-based index of a contiguous official-split shard")
    parser.add_argument("--num-shards", type=int, help="Total shards; supply with --shard-index")
    parser.add_argument("--merge-shards", type=Path, nargs="+", help="Verify and merge every completed shard into a full-split cache; CPU only")
    return parser


def main():
    args = build_parser().parse_args()
    if args.merge_shards:
        merge_shards(args.merge_shards, args)
    else:
        extract(args)


if __name__ == "__main__":
    main()
