#!/usr/bin/env python3
"""Same-image retrieval from masked queries; this is not identity recognition."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch

from data import load_metadata
from train_probe import (FeatureCache, atomic_json, configure_numerics, file_hash,
                         output_lock, read_json, require_terminal_receipt, verify_artifacts)


FORMAT_VERSION = 1
QUERY_CONDITIONS = {"mask75"}
PROVENANCE_KEYS = ("model_id", "checkpoint_sha256", "extraction_signature")


def verify_selection_gate(path):
    """Verify the full fit matrix and selected artifacts before reading test caches."""
    path = Path(path).resolve()
    gate = read_json(path)
    if gate.get("completed") is not True or gate.get("test_used_for_selection") is not False:
        raise ValueError("retrieval requires a completed validation-only selection gate")
    matrix = read_json(path.parent / "matrix.json")
    selected = gate.get("selected_heads")
    if not isinstance(selected, dict) or not selected:
        raise ValueError("selection gate has no selected heads")
    fits = {key: row for key, row in matrix.get("jobs", {}).items() if row.get("phase") == "fit"}
    if not fits or set(fits) != set(selected):
        raise ValueError("selection gate must cover every fit job exactly")
    expected = gate.get("expected_head_ids")
    if expected is None:
        # The historical suite has 3 models x 2 tasks x 2 label budgets x 3 seeds.
        if len(selected) != 36:
            raise ValueError("legacy selection gate requires all 36 selected heads")
    elif (not isinstance(expected, list) or len(expected) != len(set(expected))
          or set(expected) != set(selected)):
        raise ValueError("selection gate differs from its expected head IDs")
    if gate.get("expected_head_count", len(selected)) != len(selected):
        raise ValueError("selection gate expected head count differs")
    suite_sha = matrix.get("contract", {}).get("suite_sha256")
    if not suite_sha or (gate.get("suite_sha256") is not None and gate["suite_sha256"] != suite_sha):
        raise ValueError("selection gate suite namespace differs from matrix")
    identities, receipts = [], {}
    for key, row in sorted(fits.items()):
        if row.get("status") != "completed":
            raise ValueError(f"fit job is not completed: {key}")
        receipt_path = Path(row["receipt"]).resolve()
        if not receipt_path.is_relative_to(path.parent):
            raise ValueError(f"selected head is outside this run namespace: {key}")
        command = row.get("command", [])
        if command.count("--outdir") != 1:
            raise ValueError(f"fit job has no unambiguous output directory: {key}")
        outdir = Path(row.get("outdir", command[command.index("--outdir") + 1])).resolve()
        if row.get("group_job_id"):
            parent = matrix["jobs"].get(row["group_job_id"], {})
            if parent.get("status") != "completed" or parent.get("command") != command:
                raise ValueError("selected head has no completed matching training group")
        if receipt_path != outdir / "completion.json":
            raise ValueError(f"fit receipt and output directory differ: {key}")
        receipt = read_json(receipt_path)
        require_terminal_receipt(receipt, f"selected fit {key}")
        if row.get("receipt_sha256") != file_hash(receipt_path):
            raise ValueError(f"selected fit receipt changed: {key}")
        if receipt.get("test_used") is not False:
            raise ValueError(f"selected fit did not exclude test data: {key}")
        checkpoint = outdir / "best.pt"
        if (receipt.get("best_checkpoint_sha256") != selected[key]
                or file_hash(checkpoint) != selected[key]):
            raise ValueError(f"selected head checkpoint changed: {key}")
        verify_artifacts(outdir, receipt,
                         ("best.pt", "last.pt", "manifest.json", "validation_metrics.json", "history.json"))
        contract = receipt["contract"]
        train, val = contract["train_cache"], contract["val_cache"]
        if train.get("split") != "train" or val.get("split") != "val":
            raise ValueError(f"selected head has invalid training/validation splits: {key}")
        if train.get("condition") != "mask75" or val.get("condition") != "mask75":
            raise ValueError("selected head must use mask75 training and validation")
        verify_fixed_contract(contract)
        if train.get("identity") != val.get("identity"):
            raise ValueError(f"selected head feature namespaces differ: {key}")
        identity = {field: train["identity"].get(field) for field in PROVENANCE_KEYS}
        if not all(identity.values()):
            raise ValueError(f"selected head lacks model provenance: {key}")
        if identity not in identities:
            identities.append(identity)
        receipts[key] = {"receipt_sha256": file_hash(receipt_path), "best_sha256": selected[key]}
    return {"path": str(path), "sha256": file_hash(path), "suite_sha256": suite_sha,
            "selected_head_count": len(selected), "selected_fit_receipts": receipts,
            "model_identities": identities, "test_used_for_selection": False}


def verify_fixed_contract(contract):
    if (contract.get("train_mask_resampled_each_epoch") is not False
            or contract.get("train_feature_policy") != "fixed_mask75_cache_v1"
            or contract.get("train_mask_seed") != 1044):
        raise ValueError("selected head does not use the fixed mask75 cache contract")


def verify_cache_pair(gallery, query, gate):
    if gallery.split != "test" or query.split != "test":
        raise ValueError("same-image retrieval requires official test caches")
    if gallery.names != query.names:
        raise ValueError("query and gallery filenames/order differ")
    if gallery.identity != query.identity:
        raise ValueError("query and gallery model/extraction namespaces differ")
    if gallery.metadata.get("condition") != "mask75":
        raise ValueError("retrieval gallery must also have 75 percent masking")
    if gallery.metadata.get("mask_seed") == query.metadata.get("mask_seed"):
        raise ValueError("independent query/gallery masks are required; identical views are forbidden")
    if gallery.directory == query.directory:
        raise ValueError("query and gallery cannot use the same cache")
    if query.metadata.get("condition") not in QUERY_CONDITIONS:
        raise ValueError("retrieval queries require mask25/50/75/90")
    for field in ("mask_protocol", "feature_protocol", "annotation_hashes"):
        if gallery.metadata.get(field) != query.metadata.get(field):
            raise ValueError(f"query and gallery cache protocol differs: {field}")
    identity = {field: gallery.identity.get(field) for field in PROVENANCE_KEYS}
    if identity not in gate["model_identities"]:
        raise ValueError("retrieval model namespace was not included in validation selection")


def cosine_ranks(gallery, queries, device="cpu", batch_size=512):
    """Rank the same row as positive; tied scores use ascending gallery row order.

    At most 512 x gallery-size similarities are materialized at once. All score
    arithmetic is float32, with TF32 disabled by the worker before calling here.
    """
    if not isinstance(batch_size, int) or not 1 <= batch_size <= 512:
        raise ValueError("retrieval batch size must be between 1 and 512")
    if gallery.ndim != 2 or queries.shape != gallery.shape or min(gallery.shape) < 1:
        raise ValueError("query/gallery features must have equal nonempty [N,D] shapes")
    device = torch.device(device)
    values = np.asarray(gallery, dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite gallery features")
    gallery_tensor = torch.from_numpy(values).to(device)
    norms = gallery_tensor.norm(dim=1, keepdim=True)
    if not bool((norms > 0).all()):
        raise ValueError("zero-norm gallery features have undefined cosine similarity")
    gallery_tensor = gallery_tensor / norms
    gallery_indices = torch.arange(len(gallery), device=device).unsqueeze(0)
    ranks = np.empty(len(queries), dtype=np.int64)
    with torch.inference_mode():
        for start in range(0, len(queries), batch_size):
            stop = min(start + batch_size, len(queries))
            query_values = np.array(queries[start:stop], dtype=np.float32, copy=True)
            if not np.isfinite(query_values).all():
                raise ValueError("nonfinite query features")
            query_tensor = torch.from_numpy(query_values).to(device)
            query_norms = query_tensor.norm(dim=1, keepdim=True)
            if not bool((query_norms > 0).all()):
                raise ValueError("zero-norm query features have undefined cosine similarity")
            scores = (query_tensor / query_norms) @ gallery_tensor.T
            positive_indices = torch.arange(start, stop, device=device).unsqueeze(1)
            positive_scores = scores.gather(1, positive_indices)
            higher = (scores > positive_scores).sum(1)
            tied_before = ((scores == positive_scores) & (gallery_indices < positive_indices)).sum(1)
            ranks[start:stop] = (1 + higher + tied_before).cpu().numpy()
    return ranks


def rank_metrics(ranks):
    ranks = np.asarray(ranks)
    if ranks.ndim != 1 or not len(ranks) or not np.issubdtype(ranks.dtype, np.integer) or (ranks < 1).any():
        raise ValueError("retrieval ranks must be a nonempty positive integer vector")
    return {"queries": len(ranks), "recall_at_1": float(np.mean(ranks <= 1)),
            "recall_at_5": float(np.mean(ranks <= 5)), "recall_at_10": float(np.mean(ranks <= 10)),
            "mrr": float(np.mean(1. / ranks)), "median_rank": float(np.median(ranks))}


def atomic_ranks(path, names, ranks):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, names=np.asarray(names), ranks=ranks)
        handle.flush(); os.fsync(handle.fileno())
    os.replace(temp, path)


def evaluate(args):
    # This order is deliberate: no annotation or test feature file is opened
    # until every validation-selected head has passed the independent gate.
    gate = verify_selection_gate(args.selection_gate)
    metadata = load_metadata(args.data_root)
    gallery = FeatureCache(args.gallery_cache, "attributes", metadata, expected_split="test", expected_condition="mask75", readout=getattr(args, "readout", "mean"))
    query = FeatureCache(args.query_cache, "attributes", metadata, expected_split="test", readout=getattr(args, "readout", "mean"))
    verify_cache_pair(gallery, query, gate)
    source = Path(__file__).resolve().parent
    contract = {"format_version": FORMAT_VERSION, "task": "same_image_masked_retrieval",
                "positive_definition": "an independently 75-percent-masked view of the identical source image; one positive per query",
                "identity_recognition": False, "gallery": gallery.descriptor(), "query": query.descriptor(),
                "condition": query.metadata["condition"], "gallery_condition": gallery.metadata["condition"],
                "query_mask_seed": query.metadata["mask_seed"], "gallery_mask_seed": gallery.metadata["mask_seed"],
                "readout": gallery.readout, "selection_gate": gate,
                "normalization": "per-image L2, no fitted standardization", "similarity": "cosine",
                "tie_break": "ascending canonical gallery row index", "precision": "float32_tf32_disabled",
                "batch_size": args.batch_size, "source_sha256":
                {name: file_hash(source / name) for name in ("retrieval.py", "train_probe.py", "data.py")}}
    with output_lock(args.outdir) as outdir:
        receipt_path = outdir / "completion.json"
        provenance_path = outdir / "provenance.json"
        if receipt_path.exists():
            receipt = read_json(receipt_path)
            require_terminal_receipt(receipt, "same-image retrieval")
            if receipt.get("contract") != contract:
                raise ValueError("completed retrieval contract differs; use a new output directory")
            verify_artifacts(outdir, receipt, ("metrics.json", "provenance.json", "ranks.npz"))
            return receipt
        if provenance_path.exists() and read_json(provenance_path) != contract:
            raise ValueError("partial retrieval contract differs; use a new output directory")
        atomic_json(provenance_path, contract)
        configure_numerics()
        ranks = cosine_ranks(gallery.features, query.features, args.device, args.batch_size)
        metrics = rank_metrics(ranks)
        metrics.update({"task": "same_image_masked_retrieval", "identity_recognition": False,
                        "model_id": gallery.identity["model_id"], "condition": query.metadata["condition"],
                        "readout": gallery.readout, "gallery_images": len(gallery.names), "positive_count_per_query": 1,
                        "test_used_for_selection": False})
        atomic_json(outdir / "metrics.json", metrics)
        atomic_ranks(outdir / "ranks.npz", query.names, ranks)
        receipt = {"status": "completed", "completed": True, "completed_at_unix": time.time(),
                   "contract": contract, "metrics": metrics, "artifacts_sha256":
                   {name: file_hash(outdir / name) for name in ("metrics.json", "provenance.json", "ranks.npz")}}
        atomic_json(receipt_path, receipt)
        return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery-cache", "--gallery", dest="gallery_cache", required=True)
    parser.add_argument("--query-cache", "--query", dest="query_cache", required=True)
    parser.add_argument("--selection-gate", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--readout", choices=("mean", "cls", "mean_cls"), default="mean")
    parser.add_argument("--batch-size", type=int, default=512)
    args = parser.parse_args(argv)
    if not 1 <= args.batch_size <= 512:
        parser.error("--batch-size must be between 1 and 512")
    return evaluate(args)


if __name__ == "__main__":
    main()
