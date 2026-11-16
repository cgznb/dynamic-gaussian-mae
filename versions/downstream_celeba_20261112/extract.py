#!/usr/bin/env python3
"""Extract isolated, frozen encoder caches without importing any renderer."""
from __future__ import annotations

import argparse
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
    from .encoder import FrozenEncoder, FEATURE_PROTOCOL, MASK_PROTOCOL, make_visible_mask
except ImportError:
    from data import CelebADataset, load_metadata
    from encoder import FrozenEncoder, FEATURE_PROTOCOL, MASK_PROTOCOL, make_visible_mask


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


def _verify_existing(outdir, identity):
    receipt_path = outdir / "completion.json"
    if not receipt_path.exists():
        return None
    receipt = json.loads(receipt_path.read_text())
    metadata_path = outdir / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    if not receipt.get("completed") or receipt.get("status") != "complete":
        raise ValueError(f"Invalid existing completion receipt: {receipt_path}")
    if metadata.get("identity_sha256") != canonical_hash(identity):
        raise ValueError(f"Completed cache identity differs; select a new output directory: {outdir}")
    if receipt.get("metadata_sha256") != sha256(metadata_path):
        raise ValueError("Completed cache metadata hash mismatch")
    for filename, info in receipt["files"].items():
        if sha256(outdir / filename) != info["sha256"]:
            raise ValueError(f"Completed cache file hash mismatch: {filename}")
    for feature in ("global", "spatial"):
        values = np.load(outdir / f"{feature}.npy", mmap_mode="r", allow_pickle=False)
        if list(values.shape) != metadata["feature_shapes"][feature] or values.dtype != np.float16:
            raise ValueError(f"Completed cache shape/dtype mismatch: {feature}")
    names = json.loads((outdir / "names.json").read_text())
    if names_sha256(names) != metadata["names_sha256"]:
        raise ValueError("Completed cache filename digest mismatch")
    return receipt


def extract(args):
    if args.batch_size <= 0 or args.workers < 0 or args.torch_threads <= 0:
        raise ValueError("batch-size/torch-threads must be positive and workers nonnegative")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("limit must be positive")
    if args.split == "train" and args.condition != "clean":
        raise ValueError("This protocol trains probes only on clean training features")
    torch.set_num_threads(args.torch_threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Only CPU and CUDA extraction are supported")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA device is unavailable")
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    checkpoint = Path(args.checkpoint).resolve()
    checkpoint_digest = sha256(checkpoint)
    model = FrozenEncoder.load(checkpoint)
    if sha256(checkpoint) != checkpoint_digest:
        raise RuntimeError("Checkpoint changed while loading; use an immutable export")
    annotations = load_metadata(args.data_root)
    split_id = {"train": 0, "val": 1, "test": 2}[args.split]
    names = [name for name, part in zip(annotations["names"], annotations["splits"]) if part == split_id]
    if args.limit is not None:
        names = names[:args.limit]
    if not names:
        raise ValueError("Selected split is empty")
    suite_dir = Path(__file__).resolve().parent
    source_hashes = {name: sha256(suite_dir / name) for name in ("data.py", "encoder.py", "extract.py")}
    # The common signature permits comparing clean training features against
    # any held-out corruption while requiring identical encoder and readout.
    common = dict(checkpoint_sha256=checkpoint_digest, model_config=model.model_config,
                  feature_protocol=FEATURE_PROTOCOL, mask_protocol=MASK_PROTOCOL,
                  mask_seed=args.mask_seed, data_root=str(Path(args.data_root).resolve()),
                  partition_sha256=annotations["hashes"]["list_eval_partition.txt"]["sha256"],
                  source_sha256=source_hashes, inference_dtype="float32", storage_dtype="float16",
                  torch_version=str(torch.__version__), numpy_version=np.__version__,
                  image_input="aligned RGB [0,1], center crop H208 W176, no resize or augmentation",
                  spatial_order="row-major 4x4 cells; D channels contiguous; adaptive bins; visible denominator")
    execution_kind = "bounded_probe" if args.limit is not None else "full_split"
    identity = dict(**common, model_id=args.model_id or checkpoint.stem,
                    extraction_signature=canonical_hash(common), split=args.split, condition=args.condition,
                    names_sha256=names_sha256(names), count=len(names), execution_kind=execution_kind,
                    requested_limit=args.limit, batch_size=args.batch_size, device=str(device),
                    torch_threads=args.torch_threads)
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
        features_shape = {"global": [len(names), model.dim], "spatial": [len(names), 16 * model.dim]}
        metadata = dict(identity, schema_version=1, identity_sha256=canonical_hash(identity),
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
        receipt = dict(schema_version=1, status="complete", completed=True, count=offset,
                       split=args.split, condition=args.condition, execution_kind=execution_kind,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--condition", choices=("clean", "mask50", "mask75"), required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--mask-seed", type=int, default=1044)
    parser.add_argument("--model-id")
    parser.add_argument("--limit", type=int, help="Bounded capacity/smoke probe, never a full-split cache")
    parser.add_argument("--torch-threads", type=int, default=2)
    extract(parser.parse_args())


if __name__ == "__main__":
    main()
