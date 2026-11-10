#!/usr/bin/env python3
"""S3 pilot, end-to-end updates, full resume and strict bundle loading on CPU.

Uses actual tiny S2/head parameters, synthetic images and a mock renderer.
No checkpoint or data from an active experiment is modified.
"""
from __future__ import annotations

import copy
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spatial_model_checks import mock_rasterization
from runner_checks import assert_equal, expect_error
import src.gmae as gmae_module
from src.spatial_gmae import SpatialIntensityGMAE
from src.gain_controller import GainConfig
from training import train_gain as runner
from scripts import eval_gain

torch.set_num_threads(1)
gmae_module.rasterization = mock_rasterization


def run_checks(directory):
    images = directory / "images"
    images.mkdir()
    names = [f"{index:06d}.jpg" for index in range(1, 7)]
    for index, name in enumerate(names):
        array = np.full((218, 178, 3), 20 + 30 * index, dtype=np.uint8)
        Image.fromarray(array).save(images / name)
    partition = directory / "partition.txt"
    partition.write_text("\n".join(f"{name} {0 if index < 4 else 1}"
                                    for index, name in enumerate(names)))
    model_config = dict(image_size=(208, 176), patch_size=16, encoder_dim=16,
        encoder_depth=1, encoder_heads=2, encoder_dim_head=8, decoder_dim=16,
        decoder_depth=1, decoder_heads=2, decoder_dim_head=8, masking_ratio=.75,
        channels=3, dropout=0., emb_dropout=0., num_gaussians=1, add_gauss_pos=False)
    intensity_config = dict(intensity_grid=[2, 2], initial_expected_count=3.,
                            max_gaussians=40, fourier_bands=2)
    teacher = SpatialIntensityGMAE(**model_config, **intensity_config,
        model_stage="dual_ca", reader_heads=2, reader_chunk_size=2)
    teacher_path = directory / "teacher.pt"
    torch.save(dict(model=teacher.state_dict(), model_stage="dual_ca", model_format_version=2,
        config=dict(model=model_config, intensity_model=intensity_config,
            reader_config=teacher.reader_config,
            count_cost=.001, reference_budget=512.)), teacher_path)
    teacher_before = runner.sha256(teacher_path)
    base = ["--image-dir", str(images), "--partition-file", str(partition),
        "--teacher-checkpoint", str(teacher_path), "--device", "cpu", "--precision", "fp32",
        "--teacher-precision", "fp32", "--epochs", "3", "--warmup-epochs", "1",
        "--batch-size", "2", "--workers", "0", "--threads", "1", "--val-samples", "2",
        "--train-limit", "4", "--gain-scale-pilot-images", "4", "--gain-max-rounds", "2",
        "--gain-candidates-per-state", "2", "--val-every", "2", "--save-every", "1", "--log-every", "1"]
    original_parser, original_sha = runner.parse_partitions, runner.sha256
    source_hashes = {str((ROOT / path).resolve()): original_sha(ROOT / path) for path in runner.SOURCE_FILES}
    # Other agents may still edit source while this check executes. A separate
    # tampered-checkpoint check below verifies the real source-hash guard.
    runner.sha256 = lambda path: source_hashes.get(str(Path(path).resolve())) or original_sha(path)
    runner.parse_partitions = lambda _: {0: names[:4], 1: names[4:], 2: []}

    def train(name, steps, resume=None, extra=()):
        outdir = directory / name
        outdir.mkdir(exist_ok=True)
        command = base + ["--outdir", str(outdir), "--max-steps", str(steps)]
        if resume:
            command += ["--resume", str(resume)]
        args = runner.arguments(command + list(extra))
        events = []
        runner.train(args, outdir, lambda kind, **fields: events.append(dict(event=kind, **fields)))
        return events

    try:
        first = train("resumed", 3)
        continuation = train("resumed", 6, directory / "resumed/last.pt")
        direct_events = train("direct", 6)
        resumed = torch.load(directory / "resumed/last.pt", weights_only=False)
        direct = torch.load(directory / "direct/last.pt", weights_only=False)
        for key in ("gain_predictor", "optimizer", "scaler", "lr_schedule", "rng",
                    "rollout_rng_state", "sampler_state", "gain_scale", "pilot_manifest"):
            assert_equal(resumed[key], direct[key])
        assert resumed["step"] == 6 and resumed["epoch"] == 3 and resumed["next_batch"] == 0
        assert not any(event["event"] == "gain_scale_estimated" for event in continuation)
        assert resumed["teacher_checkpoint_sha256"] == teacher_before
        assert runner.sha256(teacher_path) == teacher_before
        assert all(record["image"] in names[:4] for record in resumed["pilot_manifest"]["samples"])
        assert all(record["image"] not in names[4:] for record in resumed["pilot_manifest"]["samples"])
        assert any(event.get("rollout_depth") == 1 for event in first + continuation)
        teacher_loaded, predictor, config, checkpoint = runner.load_gain_bundle(
            teacher_path, directory / "resumed/last.pt", "cpu")
        assert not teacher_loaded.training and all(not p.requires_grad for p in teacher_loaded.parameters())
        assert not predictor.training and config.block_size == 8
        assert float(predictor.gain_scale) == resumed["gain_scale"]
        # Exercise the independent evaluation CLI, including its recorded
        # zero-round override. It must return the teacher's base reconstruction.
        old_eval_parser, old_argv = eval_gain.parse_partitions, sys.argv
        evaluation = directory / "evaluation"
        try:
            eval_gain.parse_partitions = runner.parse_partitions
            sys.argv = ["eval_gain.py", "--image-dir", str(images), "--partition-file", str(partition),
                "--teacher-checkpoint", str(teacher_path), "--gain-checkpoint", str(directory / "resumed/last.pt"),
                "--outdir", str(evaluation), "--device", "cpu", "--workers", "0", "--threads", "1",
                "--batch-size", "2", "--val-samples", "2", "--gain-max-rounds", "0",
                "--memory-fraction", ".10"]
            with contextlib.redirect_stdout(io.StringIO()):
                eval_gain.main()
        finally:
            eval_gain.parse_partitions, sys.argv = old_eval_parser, old_argv
        evaluation_receipt = json.loads((evaluation / "evaluation.json").read_text())
        assert evaluation_receipt["metrics"]["base_mse"] == evaluation_receipt["metrics"]["final_mse"]
        assert evaluation_receipt["metrics"]["added_count"] == 0
        assert evaluation_receipt["recorded_overrides"] == {"max_rounds": 0}
        assert evaluation_receipt["memory_fraction"] == .10
        assert evaluation_receipt["teacher_numeric_policy"] == "fp32_no_autocast_no_tf32"
        assert torch.get_float32_matmul_precision() == "highest"
        assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
        diagnostic = json.loads(next((evaluation / "visualizations").glob("*.json")).read_text())
        assert "current_predicted_gain_map" in diagnostic
        # Pilot restores the training RNG and uses its own candidate stream.
        args = runner.arguments(base + ["--outdir", str(directory / "pilot")])
        state = runner.rng_state()
        pilot, _ = runner.estimate_gain_scale(teacher_loaded, predictor,
            runner.CelebA(images, names[:4]), names[:4], args, config)
        assert_equal(state, runner.rng_state())
        assert np.isfinite(pilot) and pilot > 0
        expect_error(lambda: train("resumed", 6, directory / "resumed/last.pt",
            ["--gain-block-size", "4"]), "mismatch")
        broken = copy.deepcopy(resumed)
        broken["config"]["source_sha256"]["src/gain_predictor.py"] = "changed"
        broken_path = directory / "broken.pt"
        torch.save(broken, broken_path)
        expect_error(lambda: train("resumed", 6, broken_path), "source")
        broken = copy.deepcopy(resumed)
        broken["teacher_checkpoint_sha256"] = "changed"
        torch.save(broken, broken_path)
        expect_error(lambda: runner.load_gain_bundle(teacher_path, broken_path), "hash")
        broken = copy.deepcopy(resumed)
        broken["action_version"] = "changed"
        torch.save(broken, broken_path)
        expect_error(lambda: runner.load_gain_bundle(teacher_path, broken_path), "action")
        broken = copy.deepcopy(resumed)
        broken["gain_scale"] *= 2
        torch.save(broken, broken_path)
        expect_error(lambda: runner.load_gain_bundle(teacher_path, broken_path), "scale")
        broken = copy.deepcopy(resumed)
        broken["gain_scale"] = -1.
        broken["gain_predictor"]["gain_scale"].fill_(-1.)
        torch.save(broken, broken_path)
        expect_error(lambda: train("resumed", 6, broken_path), "positive")
    finally:
        runner.parse_partitions, runner.sha256 = original_parser, original_sha
    return dict(status="passed", synthetic_optimizer_steps=6,
        model_optimizer_scaler_schedule_rng_rollout_sampler_resume_exact=True,
        train_only_pilot_rng_isolation_and_no_recompute_on_resume=True,
        appended_states_seen_in_training=True, teacher_file_unchanged=True,
        bundle_roundtrip_and_teacher_action_source_scale_guards=True,
        independent_evaluation_cli_zero_rounds_and_gain_map=True,
        boundary="CPU actual tiny modules, synthetic images and mock renderer; no quality claim")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="gain_runner_checks_") as temporary:
        print(json.dumps(run_checks(Path(temporary)), indent=2))
