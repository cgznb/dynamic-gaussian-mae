#!/usr/bin/env python3
"""CPU integration oracles for epoch-only validation and frozen-best branches.

The real runner, AdamW, RNG, sampler and checkpoint code run on tiny synthetic
images with a differentiable mock model. No CUDA or live run is accessed.
"""
from __future__ import annotations

import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from training import train_dynamic as runner
from runner_checks import MockSpatial, assert_equal


def validation_score(score):
    return dict(full_image_mse=score, expected_count=1., visible_mse=score, masked_mse=score,
        generated_count_mean=1., generated_count_min=1, generated_count_max=1,
        count_mode="deterministic_largest_remainder", samples=2)


class EpochValidationChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        temporary = tempfile.TemporaryDirectory(prefix="gmae_epoch_only_cpu_")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        images = self.directory / "images"
        images.mkdir()
        names = [f"{i:06d}.jpg" for i in range(8)]
        for index, name in enumerate(names):
            Image.fromarray(np.full((218, 178, 3), index * 25, np.uint8)).save(images / name)
        partition = self.directory / "partition.txt"
        partition.write_text("Synthetic partition; parser mocked for CPU tests\n")
        self.base = ["--image-dir", str(images), "--partition-file", str(partition),
            "--device", "cpu", "--precision", "fp32", "--workers", "0", "--threads", "1",
            "--model-stage", "dual_ca", "--joint-s12-from-scratch", "--count-cost", "0",
            "--epochs", "4", "--warmup-epochs", "0", "--lr", ".0001", "--min-lr", ".0001",
            "--batch-size", "2", "--val-samples", "2", "--vis-samples", "1", "--val-every", "0",
            "--save-every", "1", "--log-every", "1", "--initial-expected-count", "1", "--max-gaussians", "2"]
        for name, value in (("build_model", lambda _: MockSpatial()),
                ("parse_partitions", lambda _: {0: names[:6], 1: names[6:], 2: []}),
                ("validate", lambda *args: validation_score(.6))):
            mocked = patch.object(runner, name, value)
            mocked.start()
            self.addCleanup(mocked.stop)

    def run_training(self, label, *overrides):
        out = self.directory / label
        out.mkdir(exist_ok=True)
        (out / "visualizations").mkdir(exist_ok=True)
        args = runner.arguments(self.base + ["--outdir", str(out)] + list(overrides))
        events = []
        runner.train(args, out, lambda kind, **fields: events.append(dict(event=kind, **fields)))
        return torch.load(out / "last.pt", map_location="cpu", weights_only=False), events

    def make_parent(self, patience=0):
        # Three updates per epoch. Step 4 is a selected best inside epoch 2.
        with patch.object(runner, "validate", lambda model, data, args, out, step:
                validation_score(.5 if step == 4 else 1.)):
            self.run_training("parent", "--val-every", "1", "--max-steps", "4",
                "--early-stop-patience", str(patience))
        path = self.directory / "parent/best.pt"
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        self.assertEqual((checkpoint["epoch"], checkpoint["next_batch"], checkpoint["step"]), (1, 1, 4))
        # Pin the synthetic parent's trainer hash to the one explicitly supported
        # by the production branch validator; all other source hashes stay real.
        checkpoint["config"]["source_sha256"]["training/train_dynamic.py"] = runner.BRANCH_PARENT_TRAINER_SHA256
        torch.save(checkpoint, path)
        return path, checkpoint

    def branch(self, label, parent, *overrides):
        return self.run_training(label, "--branch-from-best", str(parent),
            "--lr", ".00005", "--min-lr", ".00005", *overrides)

    @staticmethod
    def validations(events):
        return [(row["epoch"], row["step"]) for row in events if row["event"] == "validation"]

    def test_zero_interval_cli_and_negative_rejection(self):
        args = runner.arguments(self.base + ["--outdir", str(self.directory / "unused")])
        self.assertEqual(args.val_every, 0)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.arguments(self.base + ["--outdir", str(self.directory / "unused"), "--val-every", "-1"])

    def test_epoch_only_has_no_startup_interval_or_duplicate_final_validation(self):
        state, events = self.run_training("epochs")
        self.assertEqual(self.validations(events), [(1, 3), (2, 6), (3, 9), (4, 12)])
        self.assertEqual(state["last_validation"]["step"], 12)
        self.assertEqual(state["config"]["validation_cadence"], "epoch_end_only")

    def test_legacy_positive_interval_keeps_initial_and_periodic_checks(self):
        _, events = self.run_training("interval", "--val-every", "2")
        self.assertEqual([step for _, step in self.validations(events)], [0, 2, 3, 4, 6, 8, 9, 10, 12])

    def test_bounded_epoch_only_probe_does_not_invent_mid_epoch_validation(self):
        state, events = self.run_training("probe", "--max-steps", "2")
        self.assertEqual(self.validations(events), [])
        self.assertIsNone(state["last_validation"])
        receipt = json.loads((self.directory / "probe/completion.json").read_text())
        self.assertIsNone(receipt["best_val_mse"])
        self.assertEqual(receipt["execution_kind"], "bounded_training_probe")

    def test_branch_preserves_parent_best_and_resets_epoch_patience(self):
        path, parent = self.make_parent(patience=2)
        parent_hash = runner.sha256(path)
        state, events = self.branch("branch", path, "--early-stop-patience", "2")
        self.assertEqual(self.validations(events), [(2, 6), (3, 9)])
        self.assertEqual(state["early_stopping"]["bad_epochs"], 2)
        self.assertEqual(state["epoch"], 3)
        best = torch.load(self.directory / "branch/best.pt", map_location="cpu", weights_only=False)
        for key in ("model", "scaler", "rng", "sampler_state", "count_baseline_state"):
            assert_equal(best[key], parent[key])
        expected_optimizer = copy.deepcopy(parent["optimizer"])
        for group in expected_optimizer["param_groups"]:
            group["lr"] = 5e-5
        assert_equal(best["optimizer"], expected_optimizer)
        self.assertEqual(best["best_val"], .5)
        self.assertEqual(best["early_stopping"]["bad_epochs"], 0)
        self.assertEqual(best["config"]["val_every"], 0)
        self.assertEqual(best["last_validation"], parent["last_validation"])
        self.assertEqual(best["lineage"]["intended_training_change"]["val_every"],
            dict(before=1, after=0, policy="epoch_end_only"))
        self.assertEqual(runner.sha256(path), parent_hash)

    def test_interrupted_branch_is_identical_and_never_validates_at_resume(self):
        path, _ = self.make_parent()
        direct, events = self.branch("direct", path)
        split, first_events = self.branch("split", path, "--max-steps", "5")
        self.assertEqual(self.validations(first_events), [])
        self.assertEqual(split["last_validation"]["step"], 4)
        resumed, second_events = self.run_training("split", "--resume", str(self.directory / "split/last.pt"),
            "--lr", ".00005", "--min-lr", ".00005")
        self.assertEqual(self.validations(events), [(2, 6), (3, 9), (4, 12)])
        self.assertEqual(self.validations(first_events + second_events), self.validations(events))
        for key in ("model", "optimizer", "scaler", "rng", "sampler_state", "count_baseline_state",
                "lr_schedule", "early_stopping", "epoch_best_metric", "last_validation"):
            assert_equal(direct[key], resumed[key])
        with self.assertRaisesRegex(ValueError, "unchanged val_every"):
            self.run_training("split", "--resume", str(self.directory / "split/last.pt"),
                "--lr", ".00005", "--min-lr", ".00005", "--val-every", "1")

    def test_branch_rejects_unrequested_interval_and_scientific_changes(self):
        path, _ = self.make_parent()
        with self.assertRaisesRegex(ValueError, "unchanged val_every"):
            self.branch("bad_interval", path, "--val-every", "2")
        with self.assertRaisesRegex(ValueError, "manifest mismatch|unchanged batch_size"):
            self.branch("bad_batch", path, "--batch-size", "3")
        with self.assertRaisesRegex(ValueError, "half the constant LR"):
            self.run_training("bad_lr", "--branch-from-best", str(path), "--lr", ".00003", "--min-lr", ".00003")

    def test_fixed_count_parent_and_resume_keep_legacy_checkpoint_identity(self):
        for fixed in (512, 1024):
            with self.subTest(fixed_gaussians=fixed):
                original_base = self.base
                original_directory = self.directory
                self.base = original_base + ["--fixed-gaussians", str(fixed),
                    "--max-gaussians", "1024", "--initial-expected-count", "512"]
                self.directory = original_directory / str(fixed)
                self.directory.mkdir()
                try:
                    path, parent = self.make_parent()
                    self.assertEqual(parent["variant"], "spatial_dual_ca_v1")
                    self.assertEqual(parent["manifest"]["model_variant"], f"spatial_dual_ca_fixed_total{fixed}_v1")
                    self.branch("branch", path, "--max-steps", "5")
                    resumed, events = self.run_training("branch", "--resume", str(self.directory / "branch/last.pt"),
                        "--lr", ".00005", "--min-lr", ".00005")
                    self.assertEqual(self.validations(events), [(2, 6), (3, 9), (4, 12)])
                    self.assertEqual(resumed["config"]["fixed_gaussians"], fixed)
                    self.assertEqual(resumed["variant"], parent["variant"])
                finally:
                    self.base = original_base
                    self.directory = original_directory


if __name__ == "__main__":
    unittest.main(verbosity=2)
