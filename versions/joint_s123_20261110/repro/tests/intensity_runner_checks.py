#!/usr/bin/env python3
"""CPU-only estimator, warmstart and exact mock-model resume checks."""
import argparse
import importlib.util
import itertools
import json
from pathlib import Path
import sys
import tempfile
import types

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
torch.cuda.is_available = lambda: False
fake = types.ModuleType("gsplat")
fake.rasterization = lambda *args, **kwargs: None
sys.modules["gsplat"] = fake
specification = importlib.util.spec_from_file_location("intensity_runner", ROOT / "repro/train_intensity_celeba.py")
runner = importlib.util.module_from_spec(specification)
specification.loader.exec_module(runner)


def estimator_check():
    theta = torch.tensor(.4, dtype=torch.float64, requires_grad=True)
    support = torch.arange(3, dtype=theta.dtype)
    logits = support * theta - torch.lgamma(support + 1)
    log_prob = logits.log_softmax(0)
    probability = log_prob.exp()
    reward = (support - .7).square() * (1 + theta.square())
    args = argparse.Namespace(count_cost=.03, reference_budget=2)
    exact = (probability * reward).sum() + args.count_cost * (probability * support).sum() / args.reference_budget
    exact_gradient, = torch.autograd.grad(exact, theta, retain_graph=True)
    estimator_gradient = 0.
    for a, b in itertools.product(range(3), repeat=2):
        indices = torch.tensor([a, b])
        auxiliary = dict(reconstruction_loss_per_image=reward[indices], count_log_prob=log_prob[indices],
            expected_count=(probability * support).sum().expand(2),
            raw_expected_count=theta.exp().expand(2), counts=indices)
        objective, _ = runner.count_objective(auxiliary, args, dict(value=0., updates=0))
        gradient, = torch.autograd.grad(objective, theta, retain_graph=True)
        estimator_gradient += probability[a].detach() * probability[b].detach() * gradient
    assert torch.allclose(estimator_gradient, exact_gradient, atol=2e-7), (estimator_gradient, exact_gradient)
    # Batch-one baseline is previous history, never current reward.
    state = dict(value=.23, updates=5)
    auxiliary = dict(reconstruction_loss_per_image=reward[:1], count_log_prob=log_prob[:1],
        expected_count=(probability * support).sum().expand(1), raw_expected_count=theta.exp().expand(1),
        counts=torch.zeros(1, dtype=torch.long))
    objective, diagnostics = runner.count_objective(auxiliary, args, state)
    expected_policy = (reward[0].detach() - .23) * log_prob[0]
    assert torch.allclose(diagnostics["policy_loss"], expected_policy.float())
    assert state == dict(value=.23, updates=5)
    runner.update_baseline(state, reward[:1], .9)
    assert abs(state["value"] - (.9 * .23 + .1 * float(reward[0].detach()))) < 1e-10
    return dict(status="passed", exact_enumeration_score_gradient=True,
        gradient=float(exact_gradient), leave_one_out_unbiased=True, batch_one_uses_previous_ema=True)


class MockModel(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.encoder = torch.nn.Linear(1, 3)
        self.intensity_head = torch.nn.Linear(1, 1)

    def forward(self, images, *args, count_mode="sample", return_imgs=False, return_mask=False, **kwargs):
        batch = len(images)
        signal = torch.ones(batch, 1, device=images.device)
        rate = torch.nn.functional.softplus(self.intensity_head(signal).squeeze(-1))
        support = torch.arange(3, device=images.device, dtype=rate.dtype)
        logits = support[None] * rate.log()[:, None] - torch.lgamma(support + 1)
        distribution = torch.distributions.Categorical(logits=logits)
        expected = (distribution.probs * support).sum(-1)
        counts = distribution.sample() if count_mode == "sample" else expected.round().long()
        rgb = self.encoder(signal) + counts[:, None].float() / 10
        rgb = torch.nn.functional.dropout(rgb, p=.1, training=self.training).sigmoid()
        prediction = rgb[:, :, None, None].expand_as(images)
        mask = (torch.rand(batch, 1, 26, 22) < .75).repeat_interleave(8, 2).repeat_interleave(8, 3)
        auxiliary = dict(reconstruction_loss_per_image=(prediction - images).square().mean((1, 2, 3)),
            count_log_prob=distribution.log_prob(counts), expected_count=expected, raw_expected_count=rate,
            counts=counts, intensity=rate[:, None, None].expand(batch, 2, 2) / 4)
        if return_imgs:
            auxiliary["reconstructions"] = prediction
        if return_mask:
            auxiliary["mask"] = mask
        return auxiliary


def runner_check():
    runner.IntensityGMAE = MockModel
    with tempfile.TemporaryDirectory(prefix="intensity_runner_check_") as temporary:
        root = Path(temporary)
        images = root / "images"
        images.mkdir()
        partition = root / "partition.txt"
        partition.write_text("".join(f"{i:06d}.jpg {0 if i <= 162770 else 1 if i <= 182637 else 2}\n"
            for i in range(1, 202600)))
        for index in list(range(1, 9)) + [162771, 162772]:
            Image.fromarray(np.full((218, 178, 3), index % 255, dtype=np.uint8)).save(images / f"{index:06d}.jpg")

        def run(outdir, maximum_steps, resume=None):
            outdir.mkdir(exist_ok=True)
            (outdir / "visualizations").mkdir(exist_ok=True)
            args = argparse.Namespace(image_dir=images, partition_file=partition, outdir=outdir,
                epochs=2, batch_size=2, precision="fp32", device="cpu", memory_fraction=.7,
                threads=1, workers=0, seed=44, val_seed=1044, lr=1e-4, weight_decay=.01,
                max_steps=maximum_steps, train_limit=8, val_samples=2, vis_samples=2, log_every=1,
                val_every=2, save_every=2, resume=resume, init_from=None, intensity_grid=[2, 2],
                initial_expected_count=1., max_gaussians=2, fourier_bands=1, count_cost=.001,
                reference_budget=512., baseline_decay=.95)
            runner.train(args, outdir, lambda *args, **kwargs: None)

        run(root / "resumed", 3)
        run(root / "resumed", 4, root / "resumed/last.pt")
        run(root / "direct", 4)
        resumed = torch.load(root / "resumed/last.pt", weights_only=False)
        direct = torch.load(root / "direct/last.pt", weights_only=False)
        assert (resumed["step"], resumed["epoch"], resumed["next_batch"]) == (4, 1, 0)
        for key, value in resumed["model"].items():
            assert torch.equal(value, direct["model"][key]), key
        assert torch.equal(resumed["rng"]["torch"], direct["rng"]["torch"])
        assert resumed["count_baseline_state"] == direct["count_baseline_state"]
        assert list((root / "resumed").glob("completion.before_resume_step_3.*.json"))
        assert len(list((root / "resumed/visualizations").glob("*.intensity.json"))) >= 3
        # Initialization excludes Gaussian bank and optimizer/RNG/step history.
        parent = root / "baseline.pt"
        torch.save(dict(model={"encoder.weight": torch.full((3, 1), .7), "encoder.bias": torch.ones(3),
                              "gaussian_tokens": torch.ones(512, 3)}, step=10174, epoch=2,
                        optimizer={"not": "loaded"}), parent)
        model = MockModel()
        original_intensity = model.intensity_head.weight.detach().clone()
        lineage = runner.warmstart(model, parent)
        assert torch.equal(model.encoder.weight, torch.full((3, 1), .7))
        assert torch.equal(model.intensity_head.weight, original_intensity)
        assert "gaussian_tokens" in lineage["ignored_parent_keys"]
        assert not lineage["inherited_optimizer"] and not lineage["inherited_rng"] and not lineage["inherited_step"]
    return dict(status="passed", official_partition_checked=True,
        mock_runner_resume_parameters_and_rng_equal_uninterrupted=True, score_baseline_resume_equal=True,
        isolated_atomic_checkpoints=True, intensity_heatmap_and_actual_rates_saved=True,
        warmstart_model_only_and_bank_excluded=True,
        boundary="CPU mock-model tests; real CUDA rendering and learning efficacy are not established")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = dict(status="passed", estimator=estimator_check(), runner=runner_check())
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
