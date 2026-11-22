#!/usr/bin/env python3
"""Exercise epoch-based S3 stopping with actual tiny teacher/head CPU updates.

Only reconstruction rasterization and validation metrics are controlled; the
training loop, AdamW, sampler, RNG, checkpoints and frozen-teacher checks run.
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
from training import train_gain as runner


def run_checks(directory):
    torch.set_num_threads(1)
    gmae_module.rasterization = mock_rasterization
    images = directory / "images"
    images.mkdir()
    names = [f"{i:06d}.jpg" for i in range(6)]
    for index, name in enumerate(names):
        Image.fromarray(np.full((218, 178, 3), 20 + 30 * index, dtype=np.uint8)).save(images / name)
    partition = directory / "partition.txt"
    partition.write_text("\n".join(f"{name} {int(i >= 4)}" for i, name in enumerate(names)))
    model_config = dict(image_size=(208, 176), patch_size=16, encoder_dim=16,
        encoder_depth=1, encoder_heads=2, encoder_dim_head=8, decoder_dim=16,
        decoder_depth=1, decoder_heads=2, decoder_dim_head=8, masking_ratio=.75,
        channels=3, dropout=0., emb_dropout=0., num_gaussians=1, add_gauss_pos=False)
    intensity_config = dict(intensity_grid=[2, 2], initial_expected_count=3., max_gaussians=40, fourier_bands=2)
    torch.manual_seed(71)
    teacher = SpatialIntensityGMAE(**model_config, **intensity_config,
        model_stage="dual_ca", reader_heads=2, reader_chunk_size=2)
    teacher_path = directory / "teacher.pt"
    torch.save(dict(model=teacher.state_dict(), model_stage="dual_ca", model_format_version=2,
        config=dict(model=model_config, intensity_model=intensity_config, reader_config=teacher.reader_config,
                    count_cost=.001, reference_budget=512.)), teacher_path)
    teacher_before = runner.sha256(teacher_path)
    base = ["--image-dir", str(images), "--partition-file", str(partition),
        "--teacher-checkpoint", str(teacher_path), "--device", "cpu", "--precision", "fp32",
        "--teacher-precision", "fp32", "--epochs", "30", "--warmup-epochs", "0",
        "--min-lr", "0.0001", "--batch-size", "2", "--workers", "0", "--threads", "1",
        "--val-samples", "2", "--gain-scale-pilot-images", "4", "--gain-max-rounds", "1",
        "--gain-candidates-per-state", "1", "--val-every", "1", "--save-every", "1", "--log-every", "100"]
    original_parser, original_sha, original_evaluate = runner.parse_partitions, runner.sha256, runner.evaluate
    source_hashes = {str((ROOT / path).resolve()): original_sha(ROOT / path) for path in runner.SOURCE_FILES}
    runner.sha256 = lambda path: source_hashes.get(str(Path(path).resolve())) or original_sha(path)
    runner.parse_partitions = lambda _: {0: names[:4], 1: names[4:], 2: []}

    def train(name, patience=10, *, resume=None, max_steps=None, profile="constant", extra=()):
        outdir = directory / name
        outdir.mkdir(exist_ok=True)
        validation_steps = []

        def controlled_evaluate(teacher, predictor, dataset, args, config, *, outdir=None, step=0):
            validation_steps.append(step)
            objective = ((1.0 if step == 0 else .9 if step == 1 else 1.1) if profile == "reset" else
                (1.0 if step == 0 else .5 if step == 3 else 1.1) if profile == "probe" else 1.0)
            # Gain regression diagnostics decrease; stopping must monitor the
            # deployed reconstruction/count objective, not these diagnostics.
            return dict(objective=objective, final_mse=objective / 2,
                        gain_loss=1. / (step + 1), samples=2, teacher_frozen=True)

        runner.evaluate = controlled_evaluate
        command = base + ["--outdir", str(outdir), "--early-stop-patience", str(patience)]
        if resume is not None:
            command += ["--resume", str(resume)]
        if max_steps is not None:
            command += ["--max-steps", str(max_steps)]
        events = []
        runner.train(runner.arguments(command + list(extra)), outdir,
            lambda kind, **fields: events.append(dict(event=kind, **fields)))
        return events, validation_steps, torch.load(outdir / "last.pt", weights_only=False)

    try:
        events, validations, checkpoint = train("patience10")
        receipt = json.loads((directory / "patience10/completion.json").read_text())
        assert receipt["status"] == "completed" and receipt["early_stopped"]
        assert receipt["termination_reason"] == "early_stopping"
        assert receipt["full_epochs_completed"] == receipt["epoch"] == 10
        assert receipt["requested_epochs"] == 30 and receipt["step"] == 20 and receipt["next_batch"] == 0
        assert receipt["execution_kind"] == "full_selected_training"
        assert checkpoint["early_stopping"]["bad_epochs"] == 10
        assert checkpoint["epoch_best_metric"] is None
        assert len(validations) == 21 and validations == list(range(21))
        assert len([e for e in events if e["event"] == "early_stopping_epoch"]) == 10
        assert receipt["checkpoint_sha256"] == original_sha(directory / "patience10/last.pt")
        assert teacher_before == original_sha(teacher_path)
        assert checkpoint["teacher_state_sha256"] == runner.teacher_fingerprint(teacher.eval().requires_grad_(False))
        assert not checkpoint["best_metric"] > 1.0
        best = torch.load(directory / "patience10/best.pt", weights_only=False)
        assert best["epoch"] == 0 and best["step"] == 0
        # Improvement at an intermediate validation resets epoch patience even
        # when the score at that epoch's end is worse than the starting score.
        _, direct_validations, direct = train("direct", 2, profile="reset")
        direct_receipt = json.loads((directory / "direct/completion.json").read_text())
        assert direct_receipt["epoch"] == 3 and direct_receipt["step"] == 6
        assert direct["early_stopping"]["best"] == .9
        assert direct["early_stopping"]["best_epoch"] == 1
        _, _, partial = train("resumed", 2, profile="reset", max_steps=3)
        assert partial["epoch"] == 1 and partial["next_batch"] == 1
        assert partial["epoch_best_metric"] == 1.1
        assert partial["early_stopping"]["bad_epochs"] == 0
        assert json.loads((directory / "resumed/completion.json").read_text())["termination_reason"] == "bounded_probe"
        _, resumed_validations, resumed = train("resumed", 2, profile="reset", resume=directory / "resumed/last.pt")
        for key in ("gain_predictor", "optimizer", "scaler", "lr_schedule", "rng", "rollout_rng_state",
                    "sampler_state", "gain_scale", "pilot_manifest", "early_stopping", "epoch_best_metric"):
            assert_equal(resumed[key], direct[key])
        assert resumed_validations == [4, 5, 6]
        assert direct_validations == list(range(7))
        # A probe's extra terminal evaluation between planned validation
        # points is a diagnostic, so its unusually good value cannot reset
        # the later resumed run's epoch patience.
        _, _, probe_direct = train("probe_direct", 2, profile="probe", extra=["--val-every", "2"])
        _, _, probe_partial = train("probe_resumed", 2, profile="probe", max_steps=3,
            extra=["--val-every", "2"])
        assert probe_partial["epoch_best_metric"] is None
        assert probe_partial["early_stopping"]["best"] == 1.0
        _, _, probe_resumed = train("probe_resumed", 2, profile="probe",
            resume=directory / "probe_resumed/last.pt", extra=["--val-every", "2"])
        assert probe_resumed["epoch"] == probe_direct["epoch"] == 2
        assert_equal(probe_resumed["early_stopping"], probe_direct["early_stopping"])
        # A completed epoch budget is distinct from early stopping, and
        # disabled patience keeps the existing trainer behavior.
        _, budget_validations, budget = train("budget", 0, extra=["--epochs", "1"])
        budget_receipt = json.loads((directory / "budget/completion.json").read_text())
        assert budget_receipt["termination_reason"] == "max_epochs" and not budget_receipt["early_stopped"]
        assert budget_receipt["full_epochs_completed"] == 1 and budget_validations == [0, 1, 2]
        # Resume is strict for the stopping policy and persisted epoch state.
        expect_error(lambda: train("resumed", 3, resume=directory / "resumed/last.pt"), "early_stop_patience")
        broken = copy.deepcopy(resumed)
        broken["early_stopping"]["last_epoch"] = 1
        broken_path = directory / "broken.pt"
        torch.save(broken, broken_path)
        expect_error(lambda: train("resumed", 2, resume=broken_path), "early-stopping epoch")
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                runner.arguments(base + ["--outdir", str(directory / "invalid"),
                    "--early-stop-patience", "-1"])
                raise AssertionError("Negative patience was accepted")
            except SystemExit as error:
                assert error.code == 2
    finally:
        runner.parse_partitions, runner.sha256, runner.evaluate = original_parser, original_sha, original_evaluate
    return dict(status="passed", patience10_counts_completed_epochs_not_validations=True,
        intermediate_improvement_resets_epoch_counter=True, step0_and_final_validation_not_bad_epochs=True,
        exact_mid_epoch_resume_including_early_stop_and_epoch_metric=True,
        unscheduled_probe_diagnostic_does_not_reset_patience=True,
        terminal_early_stopping_vs_epoch_budget_vs_probe_distinguished=True,
        teacher_unchanged_and_checkpoint_hash_verified=True,
        boundary="CPU tiny actual S2/head and AdamW, mock renderer and controlled validation objective; no quality claim")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="gain_earlystop_checks_") as temporary:
        print(json.dumps(run_checks(Path(temporary)), indent=2))
