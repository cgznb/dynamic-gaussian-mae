#!/usr/bin/env python3
"""CPU oracles for actual-sample weighting and optimizer-boundary resume."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from training import train_dynamic as runner


class DeterministicModel(torch.nn.Module):
    """No stochastic masks/counts/dropout: a large batch has an exact mean oracle.

    The count score is identically zero in this fixture. Ordinary microbatch
    LOO baselines remain unbiased but need not match a large batch realization.
    Reconstruction and expected-count penalty both have nonzero gradients.
    """
    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(3, 3)
        self.intensity_reader = torch.nn.Linear(3, 1)

    def forward(self, images, *args, return_imgs=False, return_mask=False, **kwargs):
        signal = images.mean((2, 3))
        prediction = self.encoder(signal).sigmoid()[:, :, None, None].expand_as(images)
        rate = torch.nn.functional.softplus(self.intensity_reader(signal).squeeze(-1))
        error = (prediction - images).square().mean((1, 2, 3))
        mask = torch.zeros(len(images), 1, *images.shape[-2:], dtype=torch.bool)
        mask[:, :, :images.shape[-2] // 2] = True
        result = dict(reconstruction_loss_per_image=error, count_log_prob=torch.zeros_like(rate),
            expected_count=rate, raw_expected_count=rate, counts=torch.ones(len(images), dtype=torch.long),
            intensity=rate[:, None, None].expand(-1, 2, 2) / 4,
            visible_mse=error, masked_mse=error)
        if return_imgs:
            result["reconstructions"] = prediction
        if return_mask:
            result["mask"] = mask
        return result


def equal_nested(left, right):
    if torch.is_tensor(left):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            equal_nested(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            equal_nested(a, b)
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    else:
        assert left == right


def main():
    torch.set_num_threads(1)
    original_factory, original_partitions = runner.build_model, runner.parse_partitions
    original_hash, original_step = runner.sha256, torch.optim.AdamW.step
    source_hashes = {str((ROOT / name).resolve()): original_hash(ROOT / name) for name in runner.SOURCE_FILES}
    runner.sha256 = lambda path: source_hashes.get(str(Path(path).resolve())) or original_hash(path)
    runner.build_model = lambda args: DeterministicModel()
    recorded_gradients = []

    def record_step(optimizer, *args, **kwargs):
        recorded_gradients.append([parameter.grad.detach().clone() if parameter.grad is not None else None
            for group in optimizer.param_groups for parameter in group["params"]])
        return original_step(optimizer, *args, **kwargs)

    torch.optim.AdamW.step = record_step
    try:
        with tempfile.TemporaryDirectory(prefix="gmae_accumulation_checks_") as temporary:
            directory = Path(temporary)
            image_dir = directory / "images"
            image_dir.mkdir()
            names = [f"{index:06d}.jpg" for index in range(1, 15)]
            for index, name in enumerate(names):
                rgb = np.array([20 + index * 7, 35 + index * 5, 60 + index * 3], dtype=np.uint8)
                Image.fromarray(np.broadcast_to(rgb, (218, 178, 3)).copy()).save(image_dir / name)
            partition = directory / "partition.txt"
            partition.write_text("Synthetic deterministic runner partition; parser mocked\n")

            def run(label, train_count, microbatch, accumulation, maximum_steps=6, resume=None):
                runner.parse_partitions = lambda path: {0: names[:train_count], 1: names[12:], 2: []}
                outdir = directory / label
                outdir.mkdir(exist_ok=True)
                (outdir / "visualizations").mkdir(exist_ok=True)
                argv = ["--image-dir", str(image_dir), "--partition-file", str(partition),
                    "--outdir", str(outdir), "--device", "cpu", "--precision", "fp32",
                    "--epochs", "2", "--warmup-epochs", "1", "--batch-size", str(microbatch),
                    "--gradient-accumulation", str(accumulation), "--workers", "0", "--threads", "1",
                    "--val-samples", "2", "--vis-samples", "1", "--val-every", "2", "--save-every", "2",
                    "--log-every", "1", "--model-stage", "intensity_ca", "--initial-expected-count", "1",
                    "--max-gaussians", "2", "--count-cost", ".03", "--reference-budget", "1",
                    "--max-steps", str(maximum_steps)]
                if resume:
                    argv += ["--resume", str(resume)]
                args = runner.arguments(argv)
                events = []
                recorded_gradients.clear()
                runner.train(args, outdir, lambda event, **values: events.append(dict(event=event, **values)))
                gradients = copy.deepcopy(recorded_gradients)
                checkpoint = torch.load(outdir / "last.pt", map_location="cpu", weights_only=False)
                return checkpoint, events, gradients

            for count in (11, 9):
                full, full_events, full_gradients = run(f"full_{count}", count, 4, 1)
                accumulated, accumulated_events, gradients = run(f"accumulated_{count}", count, 2, 2)
                assert len(gradients) == len(full_gradients) == 6
                for group, reference_group in zip(gradients, full_gradients):
                    for gradient, reference in zip(group, reference_group):
                        torch.testing.assert_close(gradient, reference, atol=2e-7, rtol=2e-5)
                for key, value in full["model"].items():
                    torch.testing.assert_close(accumulated["model"][key], value, atol=2e-7, rtol=2e-5)
                assert full["config"]["steps_per_epoch"] == accumulated["config"]["steps_per_epoch"] == 3
                assert accumulated["count_baseline_state"]["updates"] == 6
                assert accumulated["manifest"]["effective_batch_size"] == 4
                actual = [event["optimizer_group_samples"] for event in accumulated_events if event["event"] == "train"]
                assert actual == [4, 4, count - 8] * 2
                microcounts = [event["optimizer_group_microbatches"] for event in accumulated_events if event["event"] == "train"]
                assert microcounts == ([2, 2, 2] if count == 11 else [2, 2, 1]) * 2
                for a, b in zip(full_events, accumulated_events):
                    if a["event"] == b["event"] == "train":
                        assert a["learning_rate"] == b["learning_rate"]

            first, _, _ = run("resumed", 11, 2, 2, maximum_steps=1)
            assert (first["step"], first["epoch"], first["next_batch"]) == (1, 0, 2)
            resumed, _, _ = run("resumed", 11, 2, 2, resume=directory / "resumed/last.pt")
            direct, _, _ = run("uninterrupted", 11, 2, 2)
            for key in ("model", "optimizer", "scaler", "rng", "lr_schedule", "sampler_state", "count_baseline_state"):
                equal_nested(resumed[key], direct[key])
            assert (resumed["epoch"], resumed["next_batch"], resumed["step"]) == (2, 0, 6)
            assert resumed["sampler_state"]["gradient_accumulation"] == 2

            invalid = copy.deepcopy(first)
            invalid["next_batch"] = invalid["sampler_state"]["next_batch"] = 1
            bad_checkpoint = directory / "partial_optimizer_group.pt"
            torch.save(invalid, bad_checkpoint)
            try:
                run("invalid_resume", 11, 2, 2, resume=bad_checkpoint)
            except ValueError as error:
                assert "optimizer boundary" in str(error)
            else:
                raise AssertionError("A partial optimizer-group checkpoint was accepted")
    finally:
        runner.build_model, runner.parse_partitions, runner.sha256 = original_factory, original_partitions, original_hash
        torch.optim.AdamW.step = original_step
    print(json.dumps(dict(status="passed", accumulated_gradients_equal_full_batch=True,
        short_microbatch_and_short_optimizer_group_weighted_by_actual_images=True,
        effective_batch_optimizer_schedule=True, ema_updates_once_per_optimizer_group=True,
        mid_epoch_resume_model_optimizer_rng_sampler_schedule_exact=True,
        partial_optimizer_group_resume_rejected=True,
        boundary="CPU deterministic fixture; stochastic microbatch LOO has different variance than a full-batch estimator"), indent=2))


if __name__ == "__main__":
    main()
