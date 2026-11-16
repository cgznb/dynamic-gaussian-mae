#!/usr/bin/env python3
"""CPU checks of S1 migration and exact training-state restoration.

The orchestration check uses synthetic images and a mock model. Migration
checks use actual tiny model parameter dictionaries, without CUDA rendering.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)

from src.gmae import GMAE
from src.intensity_gmae import IntensityGMAE
from src.spatial_gmae import SpatialIntensityGMAE
from training import train_dynamic as runner
from training.checkpoint_loading import load_model_initialization


def assert_equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    elif isinstance(left, dict):
        assert set(left) == set(right)
        for key in left:
            assert_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_equal(a, b)
    else:
        assert left == right


def expect_error(action, contains=None):
    try:
        action()
    except ValueError as error:
        assert contains is None or contains.lower() in str(error).lower(), str(error)
    else:
        raise AssertionError("Expected an explicit failure")


def tiny_configuration():
    return dict(image_size=(16, 24), patch_size=8, encoder_dim=16,
        encoder_depth=1, encoder_heads=2, encoder_dim_head=8, decoder_dim=16,
        decoder_depth=1, decoder_heads=2, decoder_dim_head=8, masking_ratio=.5,
        channels=3, dropout=0., emb_dropout=0., add_gauss_pos=False)


def spatial():
    return SpatialIntensityGMAE(**tiny_configuration(), intensity_grid=(2, 3),
        initial_expected_count=2., max_gaussians=8, reader_heads=2)


def migration_checks(directory):
    shared = GMAE(**tiny_configuration(), num_gaussians=8)
    baseline_path = directory / "shared.pt"
    torch.save(dict(model=shared.state_dict(), step=0, epoch=0), baseline_path)
    target = spatial()
    fresh_reader = {k: v.clone() for k, v in target.state_dict().items() if k.startswith("intensity_reader.")}
    lineage = load_model_initialization(target, baseline_path, mode="init")
    for key in lineage["loaded_keys"]:
        assert torch.equal(target.state_dict()[key], shared.state_dict()[key]), key
    for key, value in fresh_reader.items():
        assert torch.equal(target.state_dict()[key], value)
    assert "feat_pos_emb.weight" in lineage["skipped_parent_keys"]
    assert "gaussian_tokens" in lineage["skipped_parent_keys"]
    assert len(lineage["parent_checkpoint_sha256"]) == 64

    dynamic = IntensityGMAE(**tiny_configuration(), intensity_grid=(2, 3),
        initial_expected_count=2., max_gaussians=8)
    trained_path = directory / "trained.pt"
    trained = dict(model=dynamic.state_dict(), step=9, epoch=2,
        optimizer={"must_not": "inherit"}, rng={"must_not": "inherit"})
    torch.save(trained, trained_path)
    expect_error(lambda: load_model_initialization(target, trained_path, mode="init"), "untrained")
    lineage = load_model_initialization(target, trained_path, mode="transfer")
    assert any(k.startswith("intensity_head.") for k in lineage["loaded_keys"])
    assert any(k.startswith("dynamic_query.") for k in lineage["loaded_keys"])
    assert not lineage["inherited_optimizer"] and not lineage["inherited_rng"]
    for key in lineage["loaded_keys"]:
        assert torch.equal(target.state_dict()[key], dynamic.state_dict()[key]), key
    original = copy.deepcopy(target.state_dict())
    for kind in ("unknown", "missing", "shape", "stage", "partial_dynamic"):
        broken = copy.deepcopy(trained)
        if kind == "unknown":
            broken["model"]["mystery.weight"] = torch.ones(1)
        elif kind == "missing":
            del broken["model"]["pos_embedding"]
        elif kind == "shape":
            broken["model"]["pos_embedding"] = torch.ones(1, 2, 7)
        elif kind == "stage":
            broken["model_stage"] = "dual_ca"
        else:
            del broken["model"]["dynamic_query.0.weight"]
        path = directory / f"broken_{kind}.pt"
        torch.save(broken, path)
        expect_error(lambda: load_model_initialization(target, path, mode="transfer"))
        assert_equal(target.state_dict(), original)
    s1_path = directory / "s1.pt"
    s1 = spatial()
    s2 = SpatialIntensityGMAE(**tiny_configuration(), intensity_grid=(2, 3),
        initial_expected_count=2., max_gaussians=8, reader_heads=2, model_stage="dual_ca")
    metadata = dict(model=tiny_configuration(), intensity_model=dict(intensity_grid=[2, 3],
        initial_expected_count=2., max_gaussians=8, fourier_bands=4), reader_config=s1.reader_config)
    torch.save(dict(model=s1.state_dict(), model_stage="intensity_ca", model_format_version=2,
        step=20, epoch=3, config=metadata), s1_path)
    lineage = load_model_initialization(s2, s1_path, mode="transfer", target_stage="dual_ca", target_config=metadata)
    assert lineage["copied_query_reader_from"] == "intensity_reader"
    for key, value in s1.state_dict().items():
        assert torch.equal(value, s2.state_dict()[key]), key
    for (key, first), (_, second) in zip(s2.intensity_reader.named_parameters(), s2.query_reader.named_parameters()):
        assert torch.equal(first, second), key
        assert first is not second and first.data_ptr() != second.data_ptr(), key
    broken_config = copy.deepcopy(metadata)
    broken_config["intensity_model"]["intensity_grid"] = [3, 2]
    expect_error(lambda: load_model_initialization(s2, s1_path, mode="transfer", target_stage="dual_ca",
        target_config=broken_config), "configuration")
    expect_error(lambda: load_model_initialization(s2, trained_path, mode="transfer", target_stage="dual_ca"), "S1")
    return dict(status="passed", shared_tensor_identity=True, trained_dynamic_transfer=True,
        obsolete_keys_recorded=True, malformed_key_shape_stage_rejected_before_mutation=True,
        s1_to_s2_shared_exact_and_query_reader_copied_independent=True, s2_wrong_source_or_config_rejected=True)


class MockSpatial(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(1, 3)
        self.intensity_reader = torch.nn.Linear(1, 1)

    def forward(self, images, *args, count_mode="sample", return_imgs=False, return_mask=False, **kwargs):
        batch = len(images)
        signal = torch.ones(batch, 1)
        rates = torch.nn.functional.softplus(self.intensity_reader(signal).squeeze(-1))
        support = torch.arange(3, dtype=rates.dtype)
        logits = support[None] * rates.log()[:, None] - torch.lgamma(support + 1)
        distribution = torch.distributions.Categorical(logits=logits)
        expected = (distribution.probs * support).sum(-1)
        counts = distribution.sample() if count_mode == "sample" else expected.round().long()
        rgb = self.encoder(signal) + counts[:, None].float() / 10
        rgb = torch.nn.functional.dropout(rgb, p=.1, training=self.training).sigmoid()
        prediction = rgb[:, :, None, None].expand_as(images)
        error = (prediction - images).square().mean((1, 2, 3))
        mask = (torch.rand(batch, 1, 26, 22) < .75).repeat_interleave(8, 2).repeat_interleave(8, 3)
        aux = dict(reconstruction_loss_per_image=error, count_log_prob=distribution.log_prob(counts),
            expected_count=expected, raw_expected_count=rates, counts=counts,
            intensity=rates[:, None, None].expand(batch, 2, 2) / 4,
            visible_mse=error, masked_mse=error)
        if return_imgs:
            aux["reconstructions"] = prediction
        if return_mask:
            aux["mask"] = mask
        return aux


def runner_checks(directory):
    images = directory / "images"
    images.mkdir()
    names = [f"{i:06d}.jpg" for i in range(1, 7)]
    for index, name in enumerate(names):
        Image.fromarray(np.full((218, 178, 3), index * 30, dtype=np.uint8)).save(images / name)
    partition = directory / "partition.txt"
    partition.write_text("Synthetic partition; parser mocked for CPU orchestration only\n")
    original_factory, original_parser, original_sha = runner.build_model, runner.parse_partitions, runner.sha256
    # Other development agents may edit model files while this mock runner is
    # executing. Hold that external input fixed for orchestration equivalence;
    # the explicit corrupted-hash test below still exercises the resume guard.
    source_hashes = {str((ROOT / name).resolve()): original_sha(ROOT / name) for name in runner.SOURCE_FILES}
    runner.sha256 = lambda path: source_hashes.get(str(Path(path).resolve())) or original_sha(path)
    runner.build_model = lambda _: MockSpatial()
    runner.parse_partitions = lambda _: {0: names[:4], 1: names[4:], 2: []}
    base = ["--image-dir", str(images), "--partition-file", str(partition), "--outdir", str(directory),
        "--device", "cpu", "--precision", "fp32", "--workers", "0", "--threads", "1",
        "--model-stage", "intensity_ca", "--epochs", "3", "--warmup-epochs", "1",
        "--batch-size", "2", "--val-samples", "2", "--vis-samples", "1", "--val-every", "2",
        "--save-every", "2", "--log-every", "1", "--max-gaussians", "2", "--initial-expected-count", "1"]

    def run(name, steps, resume=None, override=None):
        outdir = directory / name
        outdir.mkdir(exist_ok=True)
        (outdir / "visualizations").mkdir(exist_ok=True)
        args = runner.arguments(base + ["--outdir", str(outdir), "--max-steps", str(steps)]
            + (["--resume", str(resume)] if resume else []) + (override or []))
        events = []
        runner.train(args, outdir, lambda kind, **fields: events.append(dict(event=kind, **fields)))
        return events

    try:
        first = run("resumed", 3)
        second = run("resumed", 6, directory / "resumed/last.pt")
        direct = run("direct", 6)
        a = torch.load(directory / "resumed/last.pt", weights_only=False)
        b = torch.load(directory / "direct/last.pt", weights_only=False)
        for key in ("model", "optimizer", "scaler", "rng", "lr_schedule", "sampler_state", "count_baseline_state"):
            assert_equal(a[key], b[key])
        assert (a["epoch"], a["next_batch"], a["step"]) == (3, 0, 6)
        rates = lambda events: [(e["step"], e["learning_rate"]) for e in events if e["event"] == "train"]
        assert rates(first + second) == rates(direct)
        assert a["model_stage"] == "intensity_ca" and a["model_format_version"] == 2
        assert "training/checkpoint_loading.py" in a["config"]["source_sha256"]
        assert all(e["query_reader_grad_norm"] is None for e in direct if e["event"] == "train")
        expect_error(lambda: run("resumed", 6, directory / "resumed/last.pt", ["--reader-chunk-size", "64"]), "reader_config")
        expect_error(lambda: run("resumed", 6, directory / "resumed/last.pt", ["--model-stage", "legacy"]), "manifest")
        broken = copy.deepcopy(a)
        broken["config"]["source_sha256"]["src/spatial_gmae.py"] = "changed"
        broken_path = directory / "changed_source.pt"
        torch.save(broken, broken_path)
        expect_error(lambda: run("resumed", 6, broken_path), "source")
        broken = copy.deepcopy(a)
        broken["model_stage"] = "legacy"
        torch.save(broken, broken_path)
        expect_error(lambda: run("resumed", 6, broken_path), "stage")
        # Fixed validation masks do not move the training random stream.
        model = MockSpatial().train()
        args = runner.arguments(base)
        state = runner.rng_state()
        runner.validate(model, runner.CelebA(images, names[4:]), args, directory / "direct", 100)
        assert_equal(state, runner.rng_state())
        for bad in (["--model-stage", "dual_ca"], ["--reader-depth", "2"], ["--reader-heads", "7"],
                    ["--resume", "x", "--transfer-from", "y"], ["--reference-budget", "0"]):
            with contextlib.redirect_stderr(io.StringIO()):
                try:
                    runner.arguments(base + bad)
                except SystemExit as error:
                    assert error.code != 0
                else:
                    raise AssertionError(f"Invalid CLI accepted: {bad}")
    finally:
        runner.build_model, runner.parse_partitions, runner.sha256 = original_factory, original_parser, original_sha
    return dict(status="passed", exact_model_optimizer_scaler_rng_sampler_schedule_resume=True,
        reader_config_and_cross_stage_resume_rejected=True, fixed_validation_rng_isolation=True,
        invalid_stage_initialization_and_cli_rejected=True, synthetic_training_steps=6)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="spatial_runner_checks_") as temporary:
        directory = Path(temporary)
        report = dict(status="passed", migration=migration_checks(directory),
            runner=runner_checks(directory), boundary="CPU tiny parameter models and mock renderer-free runner; no training efficacy claim")
    print(json.dumps(report, indent=2))
