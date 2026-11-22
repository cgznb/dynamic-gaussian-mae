#!/usr/bin/env python3
"""Fixed-count ablation and independent analytic spatial-gradient oracles."""
import math
import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]
from spatial_model_checks import tiny_model, mock_rasterization
import src.gmae as gmae_module
gmae_module.rasterization = mock_rasterization
from src.continuous_density import ContinuousDensitySampler, DensityConfig
from training.reparam_runtime import SamplingGenerators
from training.reparam_objectives import continuous_objective, rate_gradient_norms

torch.set_num_threads(1)


class AblationChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.images = torch.rand(3, 3, 24, 16)
        self.visible = torch.tensor([[0, 3], [1, 4], [2, 5]])
        self.args = types.SimpleNamespace(count_cost=0., reference_budget=512.)

    def model(self, mode, fixed=5):
        torch.manual_seed(44)
        return tiny_model(model_stage='dual_ca', poisson_mode=mode, fixed_gaussians=fixed)

    def forward(self, model):
        streams = SamplingGenerators('cpu', 71)
        before = streams.count.get_state().clone()
        with patch('src.spatial_gmae.sample_total_count', side_effect=AssertionError('fixed K called Poisson')):
            aux = model(self.images, return_aux=True, return_imgs=True, count_mode='sample',
                        visible_indices=self.visible, **streams.kwargs())
        self.assertTrue(torch.equal(before, streams.count.get_state()))
        return aux

    def test_identical_initialization_and_forward_but_distinct_gradients(self):
        path, score = self.model('transport_score'), self.model('density_score')
        self.assertEqual(path.state_dict().keys(), score.state_dict().keys())
        for key, value in path.state_dict().items():
            self.assertTrue(torch.equal(value, score.state_dict()[key]), key)
        a, b = self.forward(path), self.forward(score)
        for key in ('rates', 'counts', 'positions', 'reconstructions'):
            self.assertTrue(torch.equal(a[key], b[key]), key)
        self.assertTrue(a['positions'].requires_grad)
        self.assertFalse(b['positions'].requires_grad)
        self.assertTrue(torch.equal(a['counts'], torch.full((3,), 5)))
        self.assertTrue(torch.equal(a['expected_count'], torch.full((3,), 5.)))
        for aux in (a, b):
            norms = rate_gradient_norms(aux, self.args, dict(value=.2))
            self.assertEqual(norms['total_rate_grad_norm'], 0)
            is_score = aux['policy_estimator'] == 'spatial_only_score'
            self.assertGreater(norms['spatial_score_rate_grad_norm' if is_score else 'position_rate_grad_norm'], 0)
            self.assertEqual(norms['position_rate_grad_norm' if is_score else 'spatial_score_rate_grad_norm'], 0)
            loss, diagnostics = continuous_objective(aux, self.args, dict(value=.2))
            self.assertEqual(float(diagnostics['cardinality_penalty']), 0)
            self.assertEqual(float(diagnostics['total_policy_loss']), 0)
            loss.backward()
        for model in (path, score):
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_fixed_pathwise_is_plain_reconstruction_and_never_reads_policy(self):
        aux = self.forward(self.model('transport_score'))
        poisoned = dict(aux, total_log_prob=torch.full((3,), float('nan')),
                        spatial_log_prob=torch.full((3,), float('nan')))
        loss, diagnostics = continuous_objective(poisoned, self.args, dict(value=.2))
        torch.testing.assert_close(loss, aux['reconstruction_loss_per_image'].mean(), rtol=0, atol=0)
        self.assertEqual(float(diagnostics['policy_loss']), 0)
        with self.assertRaises(ValueError):
            continuous_objective(aux, types.SimpleNamespace(count_cost=.001, reference_budget=512.), dict(value=.2))

    def test_spatial_score_sum_padding_sample_detach_and_positive_log_pdf(self):
        sampler = ContinuousDensitySampler((2, 2), 5, DensityConfig(bandwidth_cells=.25))
        logits = torch.tensor([[[3., -2.], [-1., 0.]]], dtype=torch.float64, requires_grad=True)
        weights = logits.flatten(1).softmax(-1).reshape_as(logits)
        xy = torch.tensor([[[.25, .25], [.25, .25], [float('nan'), float('nan')]]],
                          dtype=torch.float64, requires_grad=True)
        valid = torch.tensor([[True, True, False]])
        logp = sampler.joint_log_prob(weights, xy, valid)
        single = sampler.density(weights, xy[:, :1].detach()).log().squeeze(-1)
        torch.testing.assert_close(logp, 2*single)
        self.assertGreater(float(logp), 0)
        grad_logits, grad_xy = torch.autograd.grad(logp.sum(), (logits, xy), allow_unused=True)
        self.assertGreater(float(grad_logits.norm()), 0)
        self.assertIsNone(grad_xy)
        empty = sampler.joint_log_prob(weights, xy[:, :0], valid[:, :0])
        torch.testing.assert_close(empty, torch.zeros_like(empty))

    def test_both_estimators_match_analytic_two_anchor_expectation(self):
        # E[x1+y2+.4*x1*x2] = E[x]+E[y]+.4*E[x]^2 for independent anchors.
        # The oracle uses analytic truncated-normal moments, not the inverse sampler.
        draws = 32768
        sampler = ContinuousDensitySampler((2, 2), 2, DensityConfig(inverse_iterations=60))
        logits = torch.tensor([[[.4, -.7], [1.1, -.2]]], dtype=torch.float64, requires_grad=True)
        w = logits.flatten(1).softmax(-1).reshape_as(logits)
        weights = w.expand(draws, -1, -1)
        noise = torch.quasirandom.SobolEngine(4, scramble=True, seed=71).draw(draws, dtype=torch.float64).reshape(draws, 2, 2)
        xy, _ = sampler(weights, noise)
        losses = xy[:, 0, 0]+xy[:, 1, 1]+.4*xy[:, 0, 0]*xy[:, 1, 0]
        logp = sampler.joint_log_prob(weights, xy, torch.ones(draws, 2, dtype=torch.bool))
        score = ((losses.detach()-.7)*logp).mean()
        centers = torch.tensor([.25, .75], dtype=torch.float64)
        sigma = .65/2
        alpha, beta = -centers/sigma, (1-centers)/sigma
        phi = lambda z: torch.exp(-z*z/2)/math.sqrt(2*math.pi)
        moments = centers+sigma*(phi(alpha)-phi(beta))/(torch.special.ndtr(beta)-torch.special.ndtr(alpha))
        ex = .001*.5+.999*(w.sum(-2)*moments).sum()
        ey = .001*.5+.999*(w.sum(-1)*moments).sum()
        exact = ex+ey+.4*ex*ex
        reference = torch.autograd.grad(exact, logits, retain_graph=True)[0]
        path_grad = torch.autograd.grad(losses.mean(), logits, retain_graph=True)[0]
        score_grad = torch.autograd.grad(score, logits)[0]
        torch.testing.assert_close(path_grad, reference, atol=3e-4, rtol=2e-3)
        torch.testing.assert_close(score_grad, reference, atol=3e-4, rtol=2e-3)

    def test_spatial_score_reaches_s1_reader_after_initial_update(self):
        model = self.model('density_score')
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        streams = SamplingGenerators('cpu', 203)
        seen = []
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            aux = model(self.images, return_aux=True, visible_indices=self.visible, **streams.kwargs())
            continuous_objective(aux, self.args, dict(value=.2))[0].backward()
            seen.append(sum(float(p.grad.abs().sum()) for p in model.intensity_reader.parameters() if p.grad is not None))
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
            optimizer.step()
        self.assertGreater(max(seen[1:]), 0)

    def test_fixed_maximum_and_invalid_dynamic_score(self):
        for mode in ('transport_score', 'density_score'):
            aux = self.forward(self.model(mode, 12))
            self.assertEqual(aux['positions'].shape, (3, 12, 2))
            self.assertTrue(aux['valid_gaussian_mask'].all())
        with self.assertRaises(ValueError):
            self.model('density_score', None)

    def test_dynamic_B_forward_and_gradients_unchanged_from_parent(self):
        package = types.ModuleType('ablation_parent_src')
        package.__path__ = [str(ROOT.parent/'s12_poisson_reparam_20261117/src')]
        sys.modules['ablation_parent_src'] = package
        original = importlib.import_module('ablation_parent_src.spatial_gmae').SpatialIntensityGMAE
        cfg = dict(image_size=(24,16), patch_size=8, encoder_dim=16, encoder_depth=1,
            encoder_heads=2, encoder_dim_head=8, decoder_dim=16, decoder_depth=1,
            decoder_heads=2, decoder_dim_head=8, masking_ratio=.65, dropout=0,
            intensity_grid=(2,2), initial_expected_count=5, max_gaussians=12,
            fourier_bands=2, reader_heads=2, reader_chunk_size=3,
            model_stage='dual_ca', poisson_mode='transport_score')
        actual = self.model('transport_score', None)
        torch.manual_seed(44)
        reference = original(**cfg)
        a = actual(self.images, return_aux=True, return_imgs=True, visible_indices=self.visible,
                   **SamplingGenerators('cpu',71).kwargs())
        b = reference(self.images, return_aux=True, return_imgs=True, visible_indices=self.visible,
                      **SamplingGenerators('cpu',71).kwargs())
        for key in b:
            if torch.is_tensor(b[key]): self.assertTrue(torch.equal(a[key], b[key]), key)
        args = types.SimpleNamespace(count_cost=.001, reference_budget=512.)
        continuous_objective(a, args, dict(value=.2))[0].backward()
        rec = b['reconstruction_loss_per_image']
        reward = rec.detach()
        baseline = (reward.sum()-reward)/(len(reward)-1)
        original_loss = rec.mean()+((reward-baseline)*b['total_log_prob']).mean()+.001*b['expected_count'].mean()/512
        original_loss.backward()
        for (name, p), (_, q) in zip(actual.named_parameters(), reference.named_parameters()):
            self.assertTrue(p.grad is None and q.grad is None or torch.equal(p.grad, q.grad), name)


if __name__ == '__main__':
    unittest.main(verbosity=2)
