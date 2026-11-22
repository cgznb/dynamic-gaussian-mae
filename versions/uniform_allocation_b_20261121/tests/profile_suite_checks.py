#!/usr/bin/env python3
"""CPU checks for suite capacity-profile construction; no CUDA work is run."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("suite_capacity_profile", ROOT / "scripts/profile_spatial_training.py")
profile = importlib.util.module_from_spec(spec)
spec.loader.exec_module(profile)
import training.train_dynamic as dynamic


def rejected(call, contains=None):
    try:
        call()
    except (ValueError, SystemExit) as error:
        if contains:
            assert contains in str(error), str(error)
        return
    raise AssertionError("Expected invalid profile input to be rejected")


def args(base, stage="intensity_ca", scratch=False):
    return profile.arguments([
        "--stage", stage,
        *( ["--from-scratch"] if scratch else ["--checkpoint", str(base / "parent.pt")] ),
        "--image-dir", str(base / "images"), "--partition-file", str(base / "partition.txt"),
        "--output", str(base / "new_profile.json"), "--memory-fraction", ".8",
        "--batch-size", "4", "--gradient-accumulation", "1" if stage == "gain" else "8",
    ])


def main():
    torch.set_num_threads(1)
    assert "intensity_reader." not in profile.required_spatial_gradients(
        profile.arguments(["--stage", "dual_ca", "--from-scratch", "--image-dir", "/images",
                           "--partition-file", "/partition", "--output", "/tmp/profile.json",
                           "--memory-fraction", ".8", "--fixed-gaussians", "512",
                           "--allocation-mode", "uniform", "--count-cost", "0"]))
    assert "intensity_reader." in profile.required_spatial_gradients(
        profile.arguments(["--stage", "dual_ca", "--from-scratch", "--image-dir", "/images",
                           "--partition-file", "/partition", "--output", "/tmp/profile2.json",
                           "--memory-fraction", ".8", "--allocation-mode", "uniform"]))
    tiny = dict(profile.MODEL_CONFIG, image_size=(16, 16), encoder_dim=32,
        encoder_depth=1, encoder_heads=8, encoder_dim_head=4,
        decoder_dim=32, decoder_depth=1, decoder_heads=8, decoder_dim_head=4,
        dropout=0., masking_ratio=.5)
    with tempfile.TemporaryDirectory(prefix="gmae_profile_suite_cpu_") as tmp, \
            patch.object(profile, "MODEL_CONFIG", tiny), patch.object(dynamic, "MODEL_CONFIG", tiny):
        base = Path(tmp)
        configured = args(base)
        build_args = profile.model_arguments(configured, "intensity_ca")
        original = dynamic.build_model(build_args)
        # Nontrivial state lets this detect silently rebuilding fresh S1 weights.
        with torch.no_grad():
            original.observed_pos_proj.weight.fill_(.314159)
        config = dict(model=tiny, intensity_model=dict(intensity_grid=[8, 8],
            initial_expected_count=512., max_gaussians=1024, fourier_bands=4),
            reader_config=dynamic.reader_configuration(build_args))
        state = dict(model_stage="intensity_ca", model_format_version=dynamic.MODEL_FORMAT_VERSION,
            model=original.state_dict(), config=config)
        torch.save(state, configured.checkpoint)
        original_file_hash = profile.sha256(configured.checkpoint)
        loaded, lineage = profile.build_profile_model(configured)
        assert lineage["initialization"] == "strict_model_state_only"
        assert lineage["source_stage"] == lineage["target_stage"] == "intensity_ca"
        assert lineage["source_checkpoint_sha256"] == original_file_hash
        assert lineage["capacity_initialization_only"]
        assert not lineage["inherited_optimizer"] and not lineage["inherited_rng"]
        assert all(torch.equal(tensor, loaded.state_dict()[name]) for name, tensor in original.state_dict().items())
        assert profile.sha256(configured.checkpoint) == original_file_hash

        corrupt = copy.deepcopy(state)
        corrupt["config"]["reader_config"]["heads"] = 4
        torch.save(corrupt, configured.checkpoint)
        rejected(lambda: profile.build_profile_model(configured), "reader_config")
        corrupt = copy.deepcopy(state)
        corrupt["model_format_version"] = -1
        torch.save(corrupt, configured.checkpoint)
        rejected(lambda: profile.build_profile_model(configured), "different model format")
        corrupt = copy.deepcopy(state)
        corrupt["model"].pop(next(iter(corrupt["model"])))
        torch.save(corrupt, configured.checkpoint)
        try:
            profile.build_profile_model(configured)
        except RuntimeError as error:
            assert "Missing key" in str(error)
        else:
            raise AssertionError("Missing S1 tensors were accepted")

        # Existing S1->S2 capacity-only copying remains strict and independent.
        torch.save(state, configured.checkpoint)
        transferred, parent = profile.build_profile_model(args(base, "dual_ca"))
        assert parent["source_stage"] == "intensity_ca" and parent["target_stage"] == "dual_ca"
        assert parent["copied_query_reader_from"] == "intensity_reader"
        assert transferred.intensity_reader is not transferred.query_reader
        for intensity, query in zip(transferred.intensity_reader.parameters(), transferred.query_reader.parameters()):
            assert torch.equal(intensity, query) and intensity.data_ptr() != query.data_ptr()

        # Scratch joint construction must never try to open a source checkpoint.
        with patch.object(profile, "read_checkpoint", side_effect=AssertionError("scratch opened checkpoint")):
            fresh, lineage = profile.build_profile_model(args(base, "dual_ca", scratch=True))
            assert lineage["source_checkpoint_sha256"] is None and lineage["from_scratch"]
            assert lineage["target_stage"] == fresh.model_stage == "dual_ca"
            assert not lineage["loaded_keys"] and not lineage["inherited_optimizer"]
            assert fresh.intensity_reader is not fresh.query_reader
            for intensity, query in zip(fresh.intensity_reader.parameters(), fresh.query_reader.parameters()):
                assert intensity.requires_grad and query.requires_grad
                assert torch.equal(intensity, query) and intensity.data_ptr() != query.data_ptr()
            # The gradient fields need independently trainable storage.
            sum(p.square().sum() for p in fresh.intensity_reader.parameters()).backward()
            assert all(p.grad is None for p in fresh.query_reader.parameters())
            sum(p.square().sum() for p in fresh.query_reader.parameters()).backward()
            assert all(p.grad is not None for p in fresh.query_reader.parameters())
            single, lineage = profile.build_profile_model(args(base, "intensity_ca", scratch=True))
            assert single.model_stage == "intensity_ca" and not hasattr(single, "query_reader")

        rejected(lambda: args(base, "gain", scratch=True))
        backwards = copy.deepcopy(state)
        backwards["model_stage"] = "dual_ca"
        torch.save(backwards, configured.checkpoint)
        rejected(lambda: profile.build_profile_model(configured), "same-stage S1 checkpoint")
    print("CPU suite capacity checks passed: continued S1, scratch joint S1+S2, strict parent contracts")


if __name__ == "__main__":
    main()
