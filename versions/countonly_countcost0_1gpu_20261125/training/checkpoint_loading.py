"""Explicit model-only initialization for the legacy and S1 dynamic models.

All source keys are checked before applying any tensors. Optimizer, scheduler,
RNG and score-function EMA states never cross a stage boundary.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import torch


MODEL_FORMAT_VERSION = 3
SHARED_PREFIXES = ("patch_to_emb.", "pos_embedding", "cls_token", "encoder.",
                   "enc_to_dec.", "decoder.", "to_gaussians.")
DYNAMIC_PREFIXES = ("intensity_head.", "dynamic_query.")
LEGACY_ONLY_KEYS = {"feat_pos_emb.weight", "gaussian_tokens", "gaussian_pos_emb.weight"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_checkpoint(path):
    """Load an immutable snapshot and return its verified content hash."""
    path = Path(path)
    fingerprint = sha256(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if sha256(path) != fingerprint:
        raise ValueError("Checkpoint changed while reading; use an immutable snapshot")
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a model state dictionary or checkpoint dictionary")
    return checkpoint, fingerprint


def load_model_initialization(model, path, *, mode="init", target_stage="intensity_ca", target_config=None):
    """Validate and apply a shared step-zero snapshot or legacy -> S1 transfer.

    A complete fixed-query GMAE snapshot must provide every shared backbone,
    decoder and Gaussian-head tensor. A trained IntensityGMAE additionally
    provides every intensity_head and dynamic_query tensor. Only the obsolete
    visible-order embedding and fixed Gaussian banks are explicitly skipped.
    """
    if mode not in {"init", "transfer"}:
        raise ValueError("mode must be init or transfer")
    if target_stage not in {"legacy", "intensity_ca", "dual_ca"}:
        raise ValueError("Unknown target model stage")
    checkpoint, fingerprint = read_checkpoint(path)
    state = checkpoint.get("model", checkpoint)
    if not isinstance(state, dict) or not state or any(not isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError("Model weights must be a nonempty tensor state dictionary")
    source_stage = checkpoint.get("model_stage", checkpoint.get("config", {}).get("model_stage", "legacy"))
    if target_stage == "dual_ca":
        if mode != "transfer" or source_stage != "intensity_ca":
            raise ValueError("S2 requires --transfer-from an S1 intensity_ca checkpoint")
        if checkpoint.get("model_format_version") != MODEL_FORMAT_VERSION:
            raise ValueError("S1 -> S2 transfer requires the current model format")
        own = model.state_dict()
        new_keys = {key for key in own if key.startswith("query_reader.")}
        required = set(own) - new_keys
        if set(state) != required:
            raise ValueError(f"S1 -> S2 key mismatch; missing={sorted(required - set(state))}, unexpected={sorted(set(state) - required)}")
        if target_config is not None:
            for key in ("model", "intensity_model", "reader_config"):
                if checkpoint.get("config", {}).get(key) != target_config[key]:
                    raise ValueError(f"S1 -> S2 configuration mismatch: {key}")
        merged = {}
        for key, target_value in own.items():
            source_key = "intensity_reader." + key[len("query_reader."):] if key in new_keys else key
            if source_key not in state or target_value.shape != state[source_key].shape:
                raise ValueError(f"S1 -> S2 shape mismatch: {key}")
            merged[key] = state[source_key].clone()
        model.load_state_dict(merged, strict=True)
        return dict(initialization="cross_stage_model_transfer", source_stage=source_stage,
            target_stage=target_stage, parent_checkpoint=str(Path(path).resolve()),
            parent_checkpoint_sha256=fingerprint, parent_step=checkpoint.get("step"),
            parent_epoch=checkpoint.get("epoch"), loaded_keys=sorted(state),
            newly_initialized_keys=[], copied_query_reader_from="intensity_reader",
            copied_keys=sorted(new_keys), skipped_parent_keys=[], ignored_parent_keys=[],
            inherited_optimizer=False, inherited_rng=False, inherited_step=False,
            inherited_scheduler=False, inherited_count_baseline=False)
    if source_stage != "legacy":
        raise ValueError(f"Unsupported source stage {source_stage!r}; same-stage checkpoints require --resume")
    if mode == "init":
        if any(checkpoint.get(key, 0) != 0 for key in ("step", "epoch")):
            raise ValueError("--init-from requires an untrained step0/epoch0 snapshot; use --transfer-from")
        if any(key in checkpoint for key in ("optimizer", "rng", "scaler", "lr_schedule", "count_baseline_state")):
            raise ValueError("--init-from requires model-only untrained weights")
    elif target_stage != "intensity_ca":
        raise ValueError("--transfer-from in this delivery supports legacy -> intensity_ca only")

    own = model.state_dict()
    allowed_target = (*SHARED_PREFIXES, *DYNAMIC_PREFIXES, "feat_pos_emb.") if target_stage == "legacy" else (
        *SHARED_PREFIXES, *DYNAMIC_PREFIXES, "intensity_reader.", "observed_pos_proj.")
    unknown_target = {key for key in own if not key.startswith(allowed_target)}
    if unknown_target:
        raise ValueError(f"Target keys have no initialization rule: {sorted(unknown_target)}")
    shared = {key for key in own if key.startswith(SHARED_PREFIXES)}
    dynamic = {key for key in own if key.startswith(DYNAMIC_PREFIXES)}
    source_dynamic = any(key.startswith(DYNAMIC_PREFIXES) for key in state)
    allowed_source = shared | dynamic | LEGACY_ONLY_KEYS
    unexpected = set(state) - allowed_source
    if unexpected:
        raise ValueError(f"Unexpected source model keys: {sorted(unexpected)}")
    required = shared | (dynamic if source_dynamic else set())
    if target_stage == "legacy":
        required |= {key for key in own if key.startswith("feat_pos_emb.")}
    missing = required - set(state)
    if missing:
        raise ValueError(f"Missing required source model keys: {sorted(missing)}")
    # init-from deliberately shares only the backbone, even for an untrained
    # dynamic snapshot; transfer-from also carries the trained dynamic heads.
    selected = required if mode == "transfer" or target_stage == "legacy" else shared
    if target_stage == "legacy" and source_dynamic:
        selected |= dynamic
    for key in selected:
        if own[key].shape != state[key].shape:
            raise ValueError(f"Shape mismatch for {key}: source {tuple(state[key].shape)}, target {tuple(own[key].shape)}")
    # Validate dynamic tensors even when they are intentionally not inherited.
    for key in dynamic & set(state):
        if own[key].shape != state[key].shape:
            raise ValueError(f"Shape mismatch for {key}: source {tuple(state[key].shape)}, target {tuple(own[key].shape)}")
    merged = {key: state[key] if key in selected else value for key, value in own.items()}
    model.load_state_dict(merged, strict=True)
    skipped = sorted(set(state) - selected)
    return dict(initialization="random_shared_snapshot" if mode == "init" else "cross_stage_model_transfer",
        source_stage=source_stage, target_stage=target_stage, parent_checkpoint=str(Path(path).resolve()),
        parent_checkpoint_sha256=fingerprint, parent_step=checkpoint.get("step"), parent_epoch=checkpoint.get("epoch"),
        loaded_keys=sorted(selected), newly_initialized_keys=sorted(set(own) - selected),
        skipped_parent_keys=skipped, ignored_parent_keys=skipped,
        skip_reasons={key: "obsolete legacy visible-order embedding or fixed Gaussian bank"
            if key in LEGACY_ONLY_KEYS else "init-from shares backbone only" for key in skipped},
        inherited_optimizer=False, inherited_rng=False, inherited_step=False,
        inherited_scheduler=False, inherited_count_baseline=False)
