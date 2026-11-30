#!/usr/bin/env python3
"""CPU end-to-end tests for trainer, MultiStepLR, true early stopping, resume, and 12-task suite."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
torch.set_num_threads(1)


def mock_rasterization(
    means, quats, scales, opacities, colors, viewmats, Ks, width, height, **kwargs
):
    ones = torch.ones_like(means[:, :1])
    hom = torch.cat((means, ones), dim=-1)
    cam_xyz = hom @ viewmats[0].transpose(0, 1)
    proj_xy = cam_xyz[:, :2] * Ks[0, 0, 0] + Ks[0, :2, 2]
    signal = (
        0.01 * proj_xy.mean()
        + cam_xyz[:, 2].mean()
        + quats.mean()
        + scales.mean()
        + opacities.mean()
        + colors.mean()
    )
    image = signal.sigmoid().expand(1, height, width, 3)
    return image, image.new_ones(1, height, width, 1), {}


mock_gsplat = types.ModuleType("gsplat")
mock_gsplat.rasterization = mock_rasterization
sys.modules["gsplat"] = mock_gsplat

import run_suite
from training import train_count_only_camera as trainer

TINY_MODEL_CONFIG = dict(
    image_size=(24, 16),
    patch_size=8,
    encoder_dim=16,
    encoder_depth=1,
    encoder_heads=2,
    encoder_dim_head=8,
    dropout=0.0,
    emb_dropout=0.0,
    decoder_dim=16,
    masking_ratio=0.65,
    decoder_depth=1,
    decoder_heads=2,
    decoder_dim_head=8,
    channels=3,
    num_gaussians=12,
    add_gauss_pos=False,
)


class FakeDataset(torch.utils.data.Dataset):
    def __init__(self, image_dir, names):
        self.names = names
        self.data = [
            torch.full((3, 24, 16), ((i + 1) % 7) / 8.0, dtype=torch.float32)
            for i in range(len(names))
        ]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        return self.data[idx]


def make_fake_data(tmp_dir: Path, n_train: int = 8, n_val: int = 4):
    img_dir = tmp_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    part_file = tmp_dir / "partition.txt"
    train_names = [f"train_{i:04d}.jpg" for i in range(n_train)]
    val_names = [f"val_{i:04d}.jpg" for i in range(n_val)]
    for name in train_names + val_names:
        Image.new("RGB", (16, 24), (120, 140, 160)).save(img_dir / name)
    part_file.write_text("\n".join([f"{n} 0" for n in train_names] + [f"{n} 1" for n in val_names]) + "\n")
    return img_dir, part_file, {0: train_names, 1: val_names, 2: []}


def tiny_cli_args(img_dir: Path, part_file: Path, outdir: Path, variant: str, extra: list[str] | None = None):
    argv = [
        "--variant",
        variant,
        "--image-dir",
        str(img_dir),
        "--partition-file",
        str(part_file),
        "--outdir",
        str(outdir),
        "--device",
        "cpu",
        "--precision",
        "fp32",
        "--batch-size",
        "4",
        "--workers",
        "0",
        "--threads",
        "1",
        "--val-samples",
        "4",
        "--vis-samples",
        "2",
        "--log-every",
        "1",
        "--save-every",
        "100",
        "--intensity-grid",
        "2",
        "2",
        "--initial-expected-count",
        "6",
        "--max-gaussians",
        "12",
        "--fourier-bands",
        "2",
        "--reader-heads",
        "2",
        "--reader-chunk-size",
        "4",
        "--camera-dim",
        "16",
        "--camera-heads",
        "2",
        "--camera-trunk-depth",
        "1",
        "--camera-iterations",
        "2",
        "--camera-mlp-ratio",
        "2.0",
    ]
    if extra:
        argv.extend(extra)
    return trainer.arguments(argv)


class RunnerAndSuiteChecks(unittest.TestCase):
    def test_default_recipe_matches_user_specification(self):
        args = trainer.arguments(
            [
                "--variant",
                "camera_head",
                "--image-dir",
                "/tmp",
                "--partition-file",
                "/tmp/part.txt",
                "--outdir",
                "/tmp/out",
            ]
        )
        self.assertEqual(args.epochs, 300)
        self.assertEqual(args.early_stop_patience, 25)
        self.assertEqual(args.lr, 1e-4)
        self.assertEqual(args.lr_milestones, [100, 200])
        self.assertEqual(args.lr_gamma, 0.5)
        self.assertEqual(args.weight_decay, 0.01)
        self.assertEqual(args.optimizer_betas, [0.9, 0.999])
        self.assertEqual(args.initial_expected_count, 512.0)
        self.assertEqual(args.reference_budget, 512.0)
        self.assertEqual(args.batch_size, 32)
        self.assertEqual(args.precision, "bf16")

    def test_multistep_lr_drops_50_and_75_percent_and_logs_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img_dir, part_file, splits = make_fake_data(tmp_dir)
            outdir = tmp_dir / "run_lr"
            outdir.mkdir()
            args = tiny_cli_args(
                img_dir,
                part_file,
                outdir,
                "camera_head",
                [
                    "--epochs",
                    "5",
                    "--lr",
                    "1e-4",
                    "--lr-milestones",
                    "2",
                    "4",
                    "--lr-gamma",
                    "0.5",
                    "--early-stop-patience",
                    "0",
                    "--count-cost",
                    "0.001",
                ],
            )
            events = []
            with mock.patch.object(trainer, "MODEL_CONFIG", TINY_MODEL_CONFIG), mock.patch.object(
                trainer, "parse_partitions", return_value=splits
            ), mock.patch.object(trainer, "CelebA", FakeDataset):
                completion = trainer.train(args, outdir, lambda kind, **kw: events.append((kind, kw)))

            self.assertEqual(completion["status"], "completed")
            self.assertEqual(completion["epoch"], 5)
            self.assertAlmostEqual(completion["final_learning_rate"], 2.5e-5, places=10)

            with (outdir / "metrics.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            val_rows = [r for r in rows if r["kind"] == "validation"]
            self.assertEqual(len(val_rows), 5)
            val_lrs = [float(r["val_learning_rate"]) for r in val_rows]
            self.assertEqual(val_lrs, [1e-4, 1e-4, 5e-5, 5e-5, 2.5e-5])
            # Camera stats are logged for camera_head
            self.assertTrue(all(r["val_focal_mean"] != "" for r in val_rows))

    def test_true_early_stopping_breaks_outer_epoch_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img_dir, part_file, splits = make_fake_data(tmp_dir)
            outdir = tmp_dir / "run_es"
            outdir.mkdir()
            args = tiny_cli_args(
                img_dir,
                part_file,
                outdir,
                "fixed",
                [
                    "--epochs",
                    "10",
                    "--early-stop-patience",
                    "3",
                    "--lr-milestones",
                    "5",
                    "8",
                ],
            )
            val_mses = iter([0.20, 0.21, 0.22, 0.23, 0.19, 0.18])

            def fake_validate(model, dataset, v_args, v_out, epoch, step):
                return dict(
                    full_image_mse=next(val_mses),
                    visible_mse=0.1,
                    masked_mse=0.2,
                    expected_count=6.0,
                    raw_expected_count=6.0,
                    generated_count_mean=6.0,
                    generated_count_min=6,
                    generated_count_max=6,
                    camera_output_energy=0.0,
                    count_mode="rounded_bounded_expected_total_then_query_prefix",
                    samples=4,
                )

            with mock.patch.object(trainer, "MODEL_CONFIG", TINY_MODEL_CONFIG), mock.patch.object(
                trainer, "parse_partitions", return_value=splits
            ), mock.patch.object(trainer, "CelebA", FakeDataset), mock.patch.object(
                trainer, "validate", side_effect=fake_validate
            ):
                completion = trainer.train(args, outdir, lambda kind, **kw: None)

            # Epoch 1 sets best=0.20; epochs 2, 3, 4 are 3 consecutive bad epochs -> MUST stop at epoch 4!
            self.assertEqual(completion["status"], "early_stopped")
            self.assertEqual(completion["stop_reason"], "early_stopping_patience_3")
            self.assertEqual(completion["epoch"], 4)
            self.assertEqual(completion["best_epoch"], 1)
            self.assertEqual(completion["patience_counter"], 3)
            self.assertAlmostEqual(completion["best_val"], 0.20, places=8)
            self.assertTrue((outdir / "best.pt").is_file())
            self.assertTrue((outdir / "completion.json").is_file())

    def test_exact_resume_matches_uninterrupted_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            img_dir, part_file, splits = make_fake_data(tmp_dir)
            full_dir = tmp_dir / "full"
            split_dir = tmp_dir / "split"
            full_dir.mkdir()
            split_dir.mkdir()

            extra = ["--epochs", "2", "--early-stop-patience", "25", "--lr-milestones", "1", "2", "--count-cost", "0.0"]
            args_full = tiny_cli_args(img_dir, part_file, full_dir, "camera_token", extra)
            args_part1 = tiny_cli_args(img_dir, part_file, split_dir, "camera_token", extra + ["--max-steps", "3"])

            with mock.patch.object(trainer, "MODEL_CONFIG", TINY_MODEL_CONFIG), mock.patch.object(
                trainer, "parse_partitions", return_value=splits
            ), mock.patch.object(trainer, "CelebA", FakeDataset):
                comp_full = trainer.train(args_full, full_dir, lambda kind, **kw: None)
                comp_part1 = trainer.train(args_part1, split_dir, lambda kind, **kw: None)
                self.assertEqual(comp_part1["status"], "max_steps_reached")
                self.assertEqual(comp_part1["step"], 3)

                args_part2 = tiny_cli_args(
                    img_dir,
                    part_file,
                    split_dir,
                    "camera_token",
                    extra + ["--resume", str(split_dir / "last.pt")],
                )
                comp_part2 = trainer.train(args_part2, split_dir, lambda kind, **kw: None)

                # Mismatched count_cost on resume must be rejected
                args_bad = tiny_cli_args(
                    img_dir,
                    part_file,
                    split_dir,
                    "camera_token",
                    [
                        "--epochs",
                        "2",
                        "--early-stop-patience",
                        "25",
                        "--lr-milestones",
                        "1",
                        "2",
                        "--count-cost",
                        "0.001",
                        "--resume",
                        str(split_dir / "last.pt"),
                    ],
                )
                with self.assertRaises(ValueError):
                    trainer.train(args_bad, split_dir, lambda kind, **kw: None)

            self.assertEqual(comp_full["step"], comp_part2["step"])
            self.assertEqual(comp_full["epoch"], comp_part2["epoch"])
            self.assertAlmostEqual(comp_full["best_val"], comp_part2["best_val"], places=7)
            ckpt_full = torch.load(full_dir / "last.pt", map_location="cpu", weights_only=False)
            ckpt_resumed = torch.load(split_dir / "last.pt", map_location="cpu", weights_only=False)
            for name, tensor in ckpt_full["model"].items():
                torch.testing.assert_close(tensor, ckpt_resumed["model"][name], atol=1e-6, rtol=1e-6)
            self.assertEqual(ckpt_full["early_stopping"], ckpt_resumed["early_stopping"])
            self.assertAlmostEqual(
                ckpt_full["baseline_state"]["value"],
                ckpt_resumed["baseline_state"]["value"],
                places=7,
            )

    def test_12_task_catalog_cli_parsing_and_launch_list(self):
        self.assertEqual(len(run_suite.TASKS), 12)
        self.assertEqual(len({t.name for t in run_suite.TASKS}), 12)
        self.assertEqual({t.variant for t in run_suite.TASKS}, {"fixed", "camera_head", "camera_token"})
        self.assertEqual({t.max_gaussians for t in run_suite.TASKS}, {512, 1024})
        self.assertEqual({t.count_cost for t in run_suite.TASKS}, {0.0, 0.001})

        suite_args = run_suite.parse_args([])
        for spec in run_suite.TASKS:
            cmd = run_suite.training_command(suite_args, spec, "training")
            parsed = trainer.arguments(cmd[3:])
            self.assertEqual(parsed.variant, spec.variant)
            self.assertEqual(parsed.max_gaussians, spec.max_gaussians)
            self.assertEqual(parsed.count_cost, spec.count_cost)
            self.assertEqual(parsed.epochs, 300)
            self.assertEqual(parsed.early_stop_patience, 25)
            self.assertEqual(parsed.lr, 1e-4)
            self.assertEqual(parsed.lr_milestones, [100, 200])
            self.assertEqual(parsed.lr_gamma, 0.5)
            self.assertEqual(parsed.weight_decay, 0.01)
            self.assertEqual(parsed.optimizer_betas, [0.9, 0.999])
            self.assertEqual(parsed.initial_expected_count, 512.0)
            self.assertEqual(parsed.reference_budget, 512.0)

        listed = subprocess.check_output(
            ["bash", str(ROOT / "launch.sh"), "--list"], text=True
        )
        self.assertIn("Total tasks: 12", listed)
        for spec in run_suite.TASKS:
            self.assertIn(spec.name, listed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
