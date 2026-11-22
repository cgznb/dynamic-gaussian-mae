#!/usr/bin/env python3
"""Validate separate encoder/view signatures without changing sealed extraction bytes.

The source extractor hashes its common protocol without mask_seed for the encoder
namespace, and with mask_seed for the view identity. Its old verifier accidentally
compares the latter to the former. Preserve data.py/encoder.py/extract.py and all
cached bytes; this entrypoint corrects only that comparison and verifies both.
"""
import json
from pathlib import Path
import numpy as np
import extract as original
from extract import canonical_hash, feature_dimensions, names_sha256, sha256

def verified_cache(outdir, expected_identity=None):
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
    if (not isinstance(common, dict)
            or canonical_hash({k: v for k, v in common.items() if k != "mask_seed"}) != metadata.get("extraction_signature")
            or canonical_hash(common) != metadata.get("view_signature")):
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


def validate_completed_args(args):
    if args.merge_shards:
        raise ValueError("Fixed-cache suite does not merge or regenerate training shards")
    if not (Path(args.outdir) / "completion.json").exists():
        return None
    result = verified_cache(args.outdir, original.cache_expected_identity(args))
    return result["receipt"]


def main(argv=None):
    args = original.build_parser().parse_args(argv)
    if args.merge_shards:
        raise ValueError("Fixed-cache suite does not merge training shards")
    existing = validate_completed_args(args)
    if existing is not None:
        print(json.dumps(dict(status="verified_existing", outdir=str(args.outdir))), flush=True)
        return existing
    # With no completion receipt the legacy extractor does not enter its faulty
    # completed-cache verification branch. Its numerical extraction is unchanged.
    receipt = original.extract(args)
    verified_cache(args.outdir, original.cache_expected_identity(args))
    return receipt


if __name__ == "__main__":
    main()
