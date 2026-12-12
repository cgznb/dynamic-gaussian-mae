"""Reuse the sealed crop, segmentation and classification endpoints, single process per stage."""
from pathlib import Path
import json
import subprocess
import sys

import torch
from evaluation.adapter import ModelAdapter
from evaluation.common import Stage, read_model_entry, sha256_file, utc_now, verify_stage_completion, write_json
from evaluation import layer3
from batch import DECISION, ROOT, HEAD, read


def cached_classifier(entry, destination, feature_dir, device):
    from classify import _concat, _replay, FIT_NAME, FIT_PROTOCOL, INDEX_SHA256
    if not verify_stage_completion(feature_dir, entry):
        raise RuntimeError(f"Matching features required for {entry['id']}")
    contract = read(feature_dir / "contract.json")
    dataset = contract["protocol"]["dataset"]
    if dataset["index_sha256"] != INDEX_SHA256 or dataset["counts"] != dict(train=1281167, val=50000):
        raise ValueError("Unexpected cached dataset")
    identity = dict(entry=entry, feature_receipt_sha256=sha256_file(feature_dir / "completion.json"),
                    script_sha256=sha256_file(__file__))
    protocol = dict(dataset=dataset, **FIT_PROTOCOL)
    stage = Stage(destination.parent, destination.name, identity, protocol)
    if stage.done():
        return stage.summary()
    features = layer3.load_features(feature_dir.parent)
    val = features["val"]
    val_x = _concat(val)
    fit = Stage(destination, FIT_NAME, identity, protocol)
    if not fit.done():
        train = features["train"]
        layer3.train_cached_head(_concat(train), train["labels"], val_x, val["labels"], device, fit)
    summary = fit.summary()
    hits1, hits5 = _replay(fit.root, val_x, val["labels"], device, destination / "predictions.npz", summary["final"])
    return stage.finish(dict(model_id=entry["id"], checkpoint_sha256=entry["checkpoint_sha256"],
                             checkpoint_epoch=entry["checkpoint_epoch"], top1=100*hits1/50000, top5=100*hits5/50000,
                             readout="mean_cls", source="cached_standard_blr0.1_final_epoch90", n=50000,
                             top1_hits=hits1, top5_hits=hits5, feature_receipt=str(feature_dir/"completion.json"),
                             head_receipt=str(fit.root/"completion.json"), index_sha256=INDEX_SHA256),
                        ["predictions.npz", FIT_NAME + "/completion.json"])


def five_arms(entry):
    import compare
    shared = ROOT / "decision_e100"
    results = shared / "results"
    results.mkdir(parents=True, exist_ok=True)
    old = read(DECISION / "manifest.json")
    write_json(shared / "manifest.json",old)
    write_json(shared / "lewm_entry.json",entry)
    arm = ROOT / "results" / HEAD
    for stage in ("geometry","classification","voc21"):
        if read(arm / stage / "completion.json")["status"] != "completed":
            raise ValueError(f"Incomplete {stage} for {HEAD}")
    write_json(arm/"completion.json",dict(status="completed", model_id=HEAD, epoch=100, step=31200,
                                         utc=utc_now(), checkpoint_sha256=entry["checkpoint_sha256"]))
    assigned = list(old["models"]) + [entry]
    for item in assigned:
        name = item["id"]
        directory = results / name
        origin = arm if name == HEAD else DECISION / "results" / name
        if not directory.exists():
            directory.symlink_to(origin, target_is_directory=True)
        if directory.resolve() != origin.resolve():
            raise ValueError(f"Unexpected prior result path for {name}")
    # Retain the original gate and include a direct paired effect versus the paper Fixed.
    compare.PAIRS = (*compare.PAIRS, (HEAD, compare.P_FIXED))
    result = compare.summarize(shared, assigned)
    write_json(shared/"comparison.json", result)
    write_json(shared/"completion.json",dict(status="completed", utc=utc_now(), models=[x["id"] for x in assigned],
                                           expansion_gate=result["expansion_gate"]))


def evaluate(name, stage, manifest):
    entry = read_model_entry(manifest, name)
    settings = read(ROOT / "manifest.json")
    dest = ROOT / "results" / name / stage
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if stage == "five_arm_comparison":
        five_arms(entry)
    else:
        sys.path.insert(0, entry["source_root"])
        adapter = ModelAdapter(entry, "cuda:0")
        expected = entry["checkpoint_epoch"], entry["checkpoint_step"]
        if (adapter.meta["checkpoint_epoch"], adapter.meta["checkpoint_step"]) != expected:
            raise ValueError(f"Wrong epoch or step for {name}")
        if stage == "geometry":
            if entry["variant"] == "camera_token":
                from token_geometry import run_geometry
            else:
                from geometry import run_geometry
            run_geometry(adapter, dest, Path(settings["crop_csv"]), Path(settings["data_root"]))
        elif stage == "voc21":
            from voc import run_voc
            run_voc(adapter, dest, Path(settings["voc_root"]))
        elif stage == "classification":
            features = dest.parent / "evaluation/features"
            if features.is_dir():
                cached_classifier(entry, dest, features, adapter.device)
            else:
                from classify import run_classify
                run_classify(adapter, dest, entry, Path(settings["data_root"]), name)
        else:
            raise ValueError(f"Unexpected stage {stage}")
        receipt = read(dest / "completion.json")
        if receipt["status"] != "completed":
            raise RuntimeError(f"Missing completed receipt for {name} {stage}")
    report = Path("/personal_fast_storage/GMAE/work/imagenet_local_downstream_20261211/compare_fixed.py")
    if report.is_file():
        subprocess.run([sys.executable, str(report)], check=False)
