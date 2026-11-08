#!/usr/bin/env python3
"""Exact count-law and dynamic-query checks; CPU with a differentiable mock renderer."""
import itertools
from pathlib import Path
import sys
import types

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)


def mock_rasterization(means, quats, scales, opacities, colors, viewmats, Ks,
                       width, height, **kwargs):
    assert means.dtype == colors.dtype == torch.float32
    signal = means[:, :2].mean() + quats.mean() + scales.mean() + opacities.mean() + colors.mean()
    return signal.sigmoid().expand(1, height, width, 3), torch.ones(1, height, width, 1), {}


mock_gsplat = types.ModuleType("gsplat")
mock_gsplat.rasterization = mock_rasterization
sys.modules["gsplat"] = mock_gsplat
from src.intensity_gmae import (IntensityGMAE, bounded_poisson_log_prob,
                                bounded_poisson_statistics, largest_remainder_counts)


def tiny_model(**kwargs):
    config = dict(image_size=(24, 16), patch_size=8, encoder_dim=16, encoder_depth=1,
                  encoder_heads=2, encoder_dim_head=8, decoder_dim=16, decoder_depth=1,
                  decoder_heads=2, decoder_dim_head=8, num_gaussians=512,
                  masking_ratio=.65, dropout=0, intensity_grid=(2, 2),
                  initial_expected_count=5, max_gaussians=12, fourier_bands=2)
    config.update(kwargs)
    return IntensityGMAE(**config)


def count_law_checks():
    rates = torch.tensor([[.4, 1.3]], requires_grad=True)
    support = torch.tensor([x for x in itertools.product(range(4), repeat=2) if sum(x) <= 3])
    logs = bounded_poisson_log_prob(rates.expand(len(support), -1), support, 3)
    probabilities = logs.exp()
    assert torch.allclose(probabilities.sum(), torch.tensor(1.), atol=2e-6)
    # E[score] = 0 for the exact bounded joint law, not clipped Poisson.
    score = torch.autograd.grad((probabilities.detach() * logs).sum(), rates)[0]
    assert torch.allclose(score, torch.zeros_like(score), atol=2e-6), score
    log_scale = torch.tensor(0., requires_grad=True)
    logits, _, expectation = bounded_poisson_statistics(rates.detach() * log_scale.exp(), 3)
    derivative = torch.autograd.grad(expectation.sum(), log_scale)[0]
    ks = torch.arange(4).float()
    variance = ((ks - expectation[:, None]).square() * logits.softmax(-1)).sum()
    assert torch.allclose(derivative, variance, atol=2e-6)
    assert torch.allclose(expectation, (probabilities.detach() * support.sum(-1)).sum()[None], atol=2e-6)
    allocated = largest_remainder_counts(torch.tensor([[1., 1., 1.], [.1, 2., .1]]),
                                          torch.tensor([2, 0]))
    assert allocated.tolist() == [[1, 1, 0], [0, 0, 0]]
    model = tiny_model(max_gaussians=3)
    draw_rates = torch.tensor([[.7, 1.1, .4, .8]], requires_grad=True).expand(20000, -1)
    counts, totals, _, actual_expected = model.sample_counts(draw_rates)
    assert torch.equal(counts.sum(-1), totals)
    assert totals.max() <= 3 and totals.min() == 0
    assert abs(totals.float().mean().item() - actual_expected[0].item()) < .03


def model_and_gradient_checks():
    torch.manual_seed(44)
    model = tiny_model()
    assert not any("gaussian_tokens" in key or "gaussian_pos_emb" in key for key, _ in model.named_parameters())
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in tiny_model(max_gaussians=31).parameters())
    images = torch.rand(3, 3, 24, 16)
    aux = model(images, return_imgs=True, return_mask=True, return_aux=True)
    assert aux["reconstructions"].shape == images.shape
    assert aux["mask"].shape == (3, 1, 24, 16)
    assert torch.equal(aux["valid_gaussian_mask"].sum(-1), aux["counts"])
    assert torch.equal(aux["cell_counts"].sum(-1), aux["counts"])
    assert aux["positions"].shape[1] == aux["counts"].max()
    assert (aux["positions"][aux["valid_gaussian_mask"]] >= 0).all()
    assert (aux["positions"][aux["valid_gaussian_mask"]] <= 1).all()
    reward = aux["reconstruction_loss_per_image"]
    # Independent constant baseline; score term is separate from pathwise loss.
    objective = reward.mean() + ((reward.detach() - .2) * aux["count_log_prob"]).mean()
    objective.backward()
    for name in ["intensity_head.2.weight", "dynamic_query.0.weight", "to_gaussians.weight"]:
        gradient = dict(model.named_parameters())[name].grad
        assert gradient is not None and torch.isfinite(gradient).all() and gradient.abs().sum() > 0, name
    # Padding must not change a valid token's output, even with extreme pad values.
    model.eval()
    tokens = torch.randn(2, 6, 16)
    key_mask = torch.tensor([[True, True, True, False, False, False], [True] * 6])
    padded = model._decode_with_padding_mask(tokens, key_mask)
    single = model._decode_with_padding_mask(tokens[:1, :3], key_mask[:1, :3])
    assert torch.allclose(padded[0, :3], single[0], atol=2e-6)
    tokens[0, 3:] = torch.randn(3, 16) * 1000
    changed = model._decode_with_padding_mask(tokens, key_mask)
    assert torch.allclose(padded[0, :3], changed[0, :3], atol=2e-6)


def no_hidden_content_and_zero_checks():
    model = tiny_model().eval()
    image = torch.rand(1, 3, 24, 16)
    torch.manual_seed(123)
    first = model(image, return_aux=True, return_imgs=True, return_mask=True)
    changed = torch.where(first["mask"], torch.rand_like(image) * 17, image)
    torch.manual_seed(123)
    second = model(changed, return_aux=True, return_imgs=True, return_mask=True)
    for name in ["intensity", "positions", "reconstructions"]:
        assert torch.equal(first[name], second[name]), name
    zero = tiny_model(max_gaussians=0)
    aux = zero(image, return_aux=True, return_imgs=True)
    assert aux["counts"].item() == 0 and aux["expected_count"].item() == 0
    assert torch.equal(aux["reconstructions"], torch.ones_like(image))
    assert aux["gaussian_means"].shape == (1, 0, 3)
    assert aux["count_log_prob"].item() == 0 and aux["count_log_prob"].requires_grad
    (aux["reconstruction_loss_per_image"].mean() + aux["count_log_prob"].mean()).backward()


if __name__ == "__main__":
    count_law_checks()
    model_and_gradient_checks()
    no_hidden_content_and_zero_checks()
    print("passed: exact bounded count law, score identity, count variance gradient, empirical sampling, "
          "dynamic-query gradients, padding isolation, hidden-content isolation, zero counts; "
          "CPU mocked renderer, no CUDA or efficacy claim")
