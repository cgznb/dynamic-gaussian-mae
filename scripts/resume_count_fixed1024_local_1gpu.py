#!/usr/bin/env python3
"""Resume count_fixed1024 online 90-epoch frozen linear probe locally on 1x A100
from epoch 74/90 (saved by the stopped 4-GPU Zenith job t-20261207091340-2c46c).

Preserves exact mathematical batching:
  4 GPUs x batch 512 x accum 2 = 4096 (GlobalBN batch 4096, 312 steps/epoch)
  1 GPU  x batch 512 x accum 8 = 4096 (GlobalBN batch 4096, 312 steps/epoch)
Does not modify any sealed package files; records explicit 1-GPU resume provenance.
"""
from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import torch
from torch.utils.data import DataLoader, Subset

UNIFIED_PKG = Path("/personal_fast_storage/GMAE/versions/imagenet_unified_downstream_20261205")
EXTRA_DEPS = Path("/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_stopped7_downstream_20261205/runtime/python_deps")
for p in (str(UNIFIED_PKG), str(EXTRA_DEPS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from linprobe.train_imagenet_linear_probe_ddp import (
    DEFAULT_DATA_ROOT,
    DEFAULT_INDEX_CACHE,
    MultiHeadLinearProbe,
    atomic_torch_save,
    atomic_write_json,
    batch_topk_hits,
    build_head_optimizers,
    build_head_specs,
    build_linprobe_train_transform,
    compute_cosine_lr,
    concatenate_feature_batches,
    evaluate_probe,
    extract_frozen_features,
    json_digest,
    load_frozen_backbone,
    load_manifest_model,
    merge_prediction_shards,
    plot_history,
    seed_everything,
    sha256_file,
    utc_now,
    write_history,
)


def main() -> int:
    suite_root = Path("/projects/xts0030/public/cxx/gaussian_mae/evals/imagenet_stopped7_downstream_20261205")
    manifest_path = suite_root / "inputs" / "manifest.json"
    output_root = suite_root / "results"
    model_id = "count_fixed1024"
    outdir = output_root / model_id / "online_linear_probe_90ep"
    checkpoint_path = outdir / "last.pt"
    completion_path = outdir / "completion.json"

    if completion_path.exists():
        print(f"[{model_id}] completion.json already exists: {completion_path}", flush=True)
        return 0
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Expected checkpoint at {checkpoint_path}")

    # One-time safety backup of ep74 state before local 1-GPU resume
    backup_dir = outdir / "pre_local_1gpu_backup_ep74"
    if not backup_dir.exists():
        backup_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("last.pt", "progress.json", "metrics.csv", "metrics.json", "run_manifest.json"):
            src = outdir / fname
            if src.is_file():
                shutil.copy2(src, backup_dir / fname)
        print(f"[{model_id}] Backed up pre-resume ep74 artifacts to {backup_dir}", flush=True)

    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    epochs = 90
    warmup_epochs = 10
    batch_size = 512
    feature_accum = 8
    val_batch_size = 512
    world_size = 1
    rank = 0
    eff_batch = world_size * batch_size * feature_accum  # 4096
    seed = 44
    workers = 12
    use_bf16 = True

    entry = load_manifest_model(manifest_path, model_id)
    seed_everything(seed)
    backbone, backbone_meta, data = load_frozen_backbone(entry, device)
    index = data.build_or_load_imagenet_index(
        DEFAULT_DATA_ROOT, DEFAULT_INDEX_CACHE, strict_imagenet1k=True, is_rank0=True
    )
    train_rows = index["train"]
    val_rows = index["val"]
    size = int(backbone_meta["image_size"][0])
    train_ds = data.ImageNetPretrainDataset(DEFAULT_DATA_ROOT, train_rows, build_linprobe_train_transform(size))
    val_ds = data.ImageNetPretrainDataset(DEFAULT_DATA_ROOT, val_rows, data.build_eval_transform(size))
    sampler = data.ExactStepDistributedSampler(
        len(train_ds),
        world_size=world_size,
        rank=rank,
        per_gpu_batch_size=batch_size,
        grad_accum_steps=feature_accum,
        seed=seed,
    )
    steps_per_epoch = sampler.steps_per_epoch
    if steps_per_epoch != 312:
        raise RuntimeError(f"Expected 312 steps/epoch, got {steps_per_epoch}")

    # Load checkpoint and verify backbone identity
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if state.get("backbone_sha256") != entry["checkpoint_sha256"]:
        raise RuntimeError("Backbone SHA-256 mismatch in last.pt")
    orig_protocol_hash = state.get("protocol_sha256")
    start_epoch = int(state["epoch"])
    global_step = int(state["global_step"])
    history = state["history"]
    best_val = state["best_val"]
    prior_elapsed = float(state["elapsed_sec"])
    if global_step != start_epoch * steps_per_epoch or len(history) != start_epoch:
        raise RuntimeError(f"Step/history mismatch: epoch={start_epoch}, step={global_step}, hist={len(history)}")

    seed_everything(seed)
    specs = build_head_specs(backbone_meta["encoder_dim"])
    probe = MultiHeadLinearProbe(specs, num_classes=1000).to(device)
    optimizers, peak_lrs = build_head_optimizers(probe, effective_batch_size=eff_batch)
    probe.load_state_dict(state["probe_state_dict"], strict=True)
    for name, optimizer in optimizers.items():
        optimizer.load_state_dict(state["optimizers"][name])
    del state

    orig_manifest = json.loads((outdir / "run_manifest.json").read_text(encoding="utf-8"))
    protocol = dict(orig_manifest["protocol"])
    protocol["local_1gpu_resume"] = {
        "resumed_from_epoch": start_epoch,
        "original_world_size": 4,
        "original_feature_accumulation_steps": 2,
        "original_protocol_sha256": orig_protocol_hash,
        "resumed_world_size": world_size,
        "resumed_encoder_microbatch_per_gpu": batch_size,
        "resumed_feature_accumulation_steps": feature_accum,
        "resumed_head_batch_per_gpu": batch_size * feature_accum,
        "effective_batch_size": eff_batch,
        "global_bn_batch": eff_batch,
        "resumed_at": utc_now(),
        "reason": "User stopped 4-GPU Zenith job t-20261207091340-2c46c at epoch 74/90; finishing remaining 16 epochs locally on 1x A100.",
    }
    protocol_hash = json_digest(protocol)
    atomic_write_json(
        outdir / "run_manifest_local_1gpu_resume.json",
        {
            "created_at": utc_now(),
            "backbone": backbone_meta,
            "protocol": protocol,
            "protocol_sha256": protocol_hash,
            "heads": [{**asdict(s), "peak_lr": peak_lrs[s.name]} for s in specs],
        },
    )

    print(
        f"[{model_id}] Resuming locally on 1x A100 from epoch={start_epoch}/90 step={global_step}/28080 "
        f"(batch={batch_size} x accum={feature_accum} = {eff_batch}, GlobalBN=4096)",
        flush=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=False,
    )
    val_loader = DataLoader(
        Subset(val_ds, data.shard_validation_indices(len(val_ds), world_size, rank)),
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=min(workers, 8),
        pin_memory=True,
        drop_last=False,
        persistent_workers=False,
    )

    session_start = time.monotonic()
    final_metrics = history[-1]["val"] if history else {}

    try:
        for epoch in range(start_epoch, epochs):
            seed_everything(seed + epoch * 100003 + rank * 1009)
            sampler.set_epoch(epoch)
            backbone.eval()
            probe.train()
            train_start = time.monotonic()
            accum = torch.zeros((len(specs), 2), dtype=torch.float64, device=device)
            samples = torch.zeros(1, dtype=torch.float64, device=device)
            feature_batches, target_batches = [], []
            lr_values = {}
            steps_this_epoch = 0

            for images, targets, _ in train_loader:
                if images.shape[0] != batch_size:
                    raise RuntimeError("Exact-step sampler returned a partial microbatch")
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                feature_batches.append(extract_frozen_features(backbone, images, device_type="cuda", use_bf16=use_bf16))
                target_batches.append(targets)
                if len(feature_batches) < feature_accum:
                    continue
                features, step_targets = concatenate_feature_batches(feature_batches, target_batches)
                feature_batches, target_batches = [], []
                for spec in specs:
                    lr = compute_cosine_lr(
                        global_step,
                        total_steps=steps_per_epoch * epochs,
                        warmup_steps=steps_per_epoch * warmup_epochs,
                        peak_lr=peak_lrs[spec.name],
                    )
                    lr_values[spec.name] = lr
                    for group in optimizers[spec.name].param_groups:
                        group["lr"] = lr
                    optimizers[spec.name].zero_grad(set_to_none=True)
                total_loss, losses, logits = probe(features, step_targets)
                total_loss.backward()
                for optimizer in optimizers.values():
                    optimizer.step()
                n = step_targets.shape[0]
                samples += n
                for i, spec in enumerate(specs):
                    hits, _ = batch_topk_hits(logits[spec.name], step_targets)
                    accum[i, 0] += losses[spec.name].item() * n
                    accum[i, 1] += hits
                global_step += 1
                steps_this_epoch += 1
                if steps_this_epoch % 20 == 0:
                    dt_ep = time.monotonic() - train_start
                    ips = (steps_this_epoch * eff_batch) / max(dt_ep, 1e-6)
                    print(
                        f"[{model_id}] epoch={epoch+1}/{epochs} step={steps_this_epoch}/{steps_per_epoch} "
                        f"global_step={global_step} ({ips:.0f} img/s)",
                        flush=True,
                    )

            if feature_batches or steps_this_epoch != steps_per_epoch:
                raise RuntimeError("Incomplete feature batch or wrong optimizer step count")
            seen = int(samples.item())
            if seen != steps_per_epoch * eff_batch:
                raise RuntimeError("Training example accounting mismatch")
            throughput = seen / max(1e-6, time.monotonic() - train_start)
            train_metrics = {
                spec.name: {
                    "train_loss": float(accum[i, 0].item()) / seen,
                    "train_top1": 100.0 * float(accum[i, 1].item()) / seen,
                }
                for i, spec in enumerate(specs)
            }
            final_metrics = evaluate_probe(backbone, probe, val_loader, device=device, use_bf16=use_bf16, is_dist=False)
            elapsed = prior_elapsed + time.monotonic() - session_start
            for spec in specs:
                name = spec.name
                if final_metrics[name]["val_top1"] > best_val[name]["val_top1"]:
                    best_val[name] = {"epoch": epoch + 1, **final_metrics[name]}
                    atomic_torch_save(
                        {
                            "epoch": epoch + 1,
                            "head": name,
                            "head_state_dict": probe.heads[name].state_dict(),
                            "val_metrics": final_metrics[name],
                            "protocol_sha256": protocol_hash,
                        },
                        outdir / f"best_{name}.pt",
                    )
            history.append(
                {
                    "epoch": epoch + 1,
                    "step": global_step,
                    "elapsed_sec": elapsed,
                    "img_per_sec": throughput,
                    "train": train_metrics,
                    "val": final_metrics,
                    "lr": lr_values,
                }
            )
            atomic_torch_save(
                {
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "elapsed_sec": elapsed,
                    "backbone_sha256": entry["checkpoint_sha256"],
                    "protocol_sha256": protocol_hash,
                    "probe_state_dict": probe.state_dict(),
                    "optimizers": {k: opt.state_dict() for k, opt in optimizers.items()},
                    "history": history,
                    "best_val": best_val,
                },
                checkpoint_path,
            )
            write_history(outdir, history)
            atomic_write_json(
                outdir / "progress.json",
                {
                    "status": "running",
                    "model_id": model_id,
                    "epoch": epoch + 1,
                    "total_epochs": epochs,
                    "global_step": global_step,
                    "total_steps": steps_per_epoch * epochs,
                    "elapsed_sec": elapsed,
                    "last_train": train_metrics,
                    "last_val": final_metrics,
                    "best_val": best_val,
                    "resumed_locally_1gpu_from_epoch": start_epoch,
                    "updated_at": utc_now(),
                },
            )
            print(
                f"[{model_id}] epoch={epoch+1}/{epochs} "
                + " ".join(f'{n}={v["val_top1"]:.3f}' for n, v in final_metrics.items()),
                flush=True,
            )

        if global_step != steps_per_epoch * epochs:
            raise RuntimeError("Final optimizer step count mismatch")
        final_metrics = evaluate_probe(
            backbone,
            probe,
            val_loader,
            device=device,
            use_bf16=use_bf16,
            is_dist=False,
            prediction_path=outdir / "final_predictions.rank000.npz",
        )
        if any(value["val_samples"] != len(val_ds) for value in final_metrics.values()):
            raise RuntimeError("Final validation sample count mismatch")
        prediction_receipt = merge_prediction_shards(outdir, world_size, val_rows, final_metrics)
        plot_history(outdir, history)
        elapsed = prior_elapsed + time.monotonic() - session_start
        completion = {
            "status": "completed",
            "completed_at": utc_now(),
            "model_id": model_id,
            "epochs_completed": epochs,
            "global_step": global_step,
            "total_elapsed_sec": elapsed,
            "backbone": backbone_meta,
            "protocol_sha256": protocol_hash,
            "protocol": protocol,
            "best_val": best_val,
            "final_val": final_metrics,
            "final_predictions": prediction_receipt,
            "artifacts": {
                name: {"sha256": sha256_file(outdir / name), "bytes": (outdir / name).stat().st_size}
                for name in (
                    "last.pt",
                    "metrics.csv",
                    "metrics.json",
                    "training_curves.pdf",
                    "training_curves.png",
                    "final_predictions.npz",
                )
            },
            "max_memory_allocated_bytes_rank0": torch.cuda.max_memory_allocated(device),
        }
        atomic_write_json(completion_path, completion)
        atomic_write_json(outdir / "progress.json", completion)
        if (outdir / "failure.json").exists():
            (outdir / "failure.json").unlink()
        print(f"[{model_id}] completed: {completion_path}", flush=True)
        return 0
    except Exception as exc:
        atomic_write_json(
            outdir / "failure.json",
            {"status": "failed", "model_id": model_id, "error": repr(exc), "traceback": traceback.format_exc(), "failed_at": utc_now()},
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
