#!/usr/bin/env python3
"""Distribution and gradient oracles for B; CPU only, independent of renderer."""
import json
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)
from src.continuous_density import (ContinuousDensitySampler, DensityConfig,
    TruncatedGaussianBasis, implicit_inverse_cdf)
from src.poisson_relaxation import sample_total_count
from src.intensity_gmae import bounded_poisson_statistics


class DensityChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17011)

    def test_normalization_and_conditional_distribution(self):
        sampler = ContinuousDensitySampler((2, 2), 30000, DensityConfig(inverse_iterations=60))
        weights = torch.tensor([[[.04, .46], [.40, .10]]], dtype=torch.float64)
        noise = torch.rand(1, 30000, 2, dtype=torch.float64)
        xy, diag = sampler(weights, noise)
        bins = (xy[..., 1]*2).long()*2+(xy[..., 0]*2).long()
        empirical = torch.bincount(bins.flatten(), minlength=4).double()/30000
        basis = TruncatedGaussianBasis(2, .65, weights)
        endpoints = torch.tensor([0., .5, 1.], dtype=torch.float64)
        mass = basis.cdf(endpoints)[1:, 1:]-basis.cdf(endpoints)[:-1, 1:]
        expected = .001*.25+.999*torch.einsum('ia,ab,jb->ij', mass, weights[0], mass)
        torch.testing.assert_close(empirical, expected.flatten(), atol=.012, rtol=0)
        self.assertAlmostEqual(float(expected.sum()), 1., places=12)
        self.assertLess(float(diag['cdf_residual_max'].max()), 2e-14)
        grid = torch.linspace(0, 1, 10001, dtype=torch.float64)
        integral = torch.trapz(basis.pdf(grid), grid, dim=0)
        torch.testing.assert_close(integral, torch.ones_like(integral), atol=2e-8, rtol=0)

    def test_full_two_dimensional_chain_gradcheck(self):
        noise = torch.tensor([[[.02,.04],[.12,.8],[.55,.49],[.82,.1],[.98,.99]]], dtype=torch.float64)
        sampler = ContinuousDensitySampler((2, 3), 8, DensityConfig(inverse_iterations=60))
        logits = torch.randn(1, 2, 3, dtype=torch.float64, requires_grad=True)
        transform = lambda x: sampler(x.flatten(1).softmax(-1).reshape_as(x), noise)[0]
        self.assertTrue(torch.autograd.gradcheck(transform, (logits,), eps=1e-6, atol=2e-5, rtol=1e-3))
        default = ContinuousDensitySampler((8, 8), 8, DensityConfig(inverse_iterations=60))
        logits = torch.randn(1, 8, 8, dtype=torch.float64, requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(
            lambda x: default(x.flatten(1).softmax(-1).reshape_as(x), noise)[0],
            (logits,), eps=1e-6, atol=2e-5, rtol=1e-3, fast_mode=True))

    def test_scale_invariance_and_nonzero_tangent_gradient(self):
        sampler = ContinuousDensitySampler((2, 2), 7)
        rates = torch.tensor([[[1., 8.], [2., 3.]]], requires_grad=True)
        noise = torch.rand(1, 7, 2)
        normalize = lambda r: r/r.sum((-2,-1), keepdim=True)
        first, _ = sampler(normalize(rates), noise)
        second, _ = sampler(normalize(rates*7), noise)
        torch.testing.assert_close(first, second, atol=2e-6, rtol=1e-5)
        gradient = torch.autograd.grad(first.square().sum(), rates)[0]
        self.assertGreater(float(gradient.norm()), 1e-3)
        self.assertLess(abs(float((rates*gradient).sum())), 1e-5)

    def test_total_distribution_and_exact_score(self):
        rates = torch.full((30000, 2), 1.35)
        samples = sample_total_count(rates, 8, generator=torch.Generator().manual_seed(17))
        logits, _, expected = bounded_poisson_statistics(rates[:1], 8)
        empirical = torch.bincount(samples.totals, minlength=9).float()/len(rates)
        torch.testing.assert_close(empirical, logits.softmax(-1)[0], atol=.012, rtol=0)
        rates = torch.tensor([[1.2, 2.3]], requires_grad=True)
        count = sample_total_count(rates, 8, generator=torch.Generator().manual_seed(44))
        gradient = torch.autograd.grad(count.log_prob.sum(), rates)[0]
        reference = ((count.totals-count.expected)/rates.sum(-1))[:,None].expand_as(rates)
        torch.testing.assert_close(gradient, reference, atol=2e-6, rtol=2e-5)
        for values, cap in (([1e-8,1e-8], 8), ([1e6,1e6], 8), ([1.,2.], 0)):
            sample = sample_total_count(torch.tensor([values]), cap)
            self.assertTrue(torch.isfinite(sample.log_prob).all())
            self.assertTrue((sample.totals <= cap).all())

    def test_hybrid_gradient_matches_enumeration(self):
        rates = torch.tensor([[[.8,1.1],[.7,1.3]]], requires_grad=True)
        sampler = ContinuousDensitySampler((2,2), 6)
        positions, _ = sampler(rates/rates.sum(), torch.rand(1,6,2))
        logits, _, _ = bounded_poisson_statistics(rates.flatten(1), 6)
        logp = logits.log_softmax(-1)[0]
        losses = torch.stack([rates.sum()*0+1] + [
            (positions[0,:k].mean(0)-.3).square().sum()+.02*k for k in range(1,7)])
        exact = (logp.exp()*losses).sum()
        hybrid = (logp.exp().detach()*(losses+(losses.detach()-.4)*logp)).sum()
        first = torch.autograd.grad(exact, rates, retain_graph=True)[0]
        second = torch.autograd.grad(hybrid, rates)[0]
        torch.testing.assert_close(first, second, atol=2e-6, rtol=2e-5)

    def test_fp32_autocast_sobol_prefix_and_empty_slots(self):
        sampler = ContinuousDensitySampler((8,8), 1024)
        weights = torch.full((2,8,8), 1/64.)
        noise = sampler.noise(2, 1024, weights, 'deterministic')
        with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
            positions, diag = sampler(weights, noise)
        self.assertEqual(positions.dtype, torch.float32)
        self.assertTrue(torch.isfinite(positions).all())
        self.assertLess(float(diag['cdf_residual_max'].max()), 2e-6)
        short, _ = sampler(weights, sampler.noise(2, 25, weights, 'deterministic'))
        torch.testing.assert_close(short, positions[:,:25], atol=2e-7, rtol=0)
        empty, diag = sampler(weights, noise[:,:0])
        self.assertEqual(empty.shape, (2,0,2))
        self.assertEqual(sum(p.numel() for p in sampler.parameters()), 0)

    def test_invalid_configuration_and_support_rejected(self):
        for kwargs in ({'uniform_mix':0}, {'bandwidth_cells':float('nan')}, {'inverse_iterations':8}):
            with self.assertRaises(ValueError): DensityConfig(**kwargs)
        sampler = ContinuousDensitySampler((2,2), 3)
        for weights in (torch.ones(1,2,2), torch.full((1,2,2),float('nan'))):
            with self.assertRaises(ValueError): sampler(weights,torch.rand(1,3,2))


if __name__ == '__main__':
    unittest.main(verbosity=2)
