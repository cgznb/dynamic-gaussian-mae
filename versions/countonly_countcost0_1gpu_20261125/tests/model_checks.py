#!/usr/bin/env python3
"""CPU mathematical/model oracles. The renderer is a differentiable fixture."""
from __future__ import annotations

from dataclasses import fields, replace
import json
from pathlib import Path
import sys
import types
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)


def mock_rasterization(means, quats, scales, opacities, colors, viewmats, Ks, width, height, **kwargs):
    signal = means.mean() + quats.mean() + scales.mean() + opacities.mean() + colors.mean()
    image = signal.sigmoid().expand(1, height, width, 3)
    return image, image.new_ones(1, height, width, 1), {}


mock_gsplat = types.ModuleType('gsplat')
mock_gsplat.rasterization = mock_rasterization
sys.modules['gsplat'] = mock_gsplat
from src.count_only_gmae import CountOnlyGMAE
from src.gmae import GMAE
from training import train_dynamic as trainer

BASE = dict(image_size=(24, 16), patch_size=8, encoder_dim=16, encoder_depth=1,
    encoder_heads=2, encoder_dim_head=8, decoder_dim=16, decoder_depth=1,
    decoder_heads=2, decoder_dim_head=8, masking_ratio=.65, dropout=0)


def tiny_model(maximum=12):
    return CountOnlyGMAE(**BASE, intensity_grid=(2, 2), initial_expected_count=5,
                         max_gaussians=maximum, fourier_bands=2, reader_heads=2, reader_chunk_size=3)


class ModelChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(44)

    def test_matched_initialization_and_no_spatial_modules(self):
        torch.manual_seed(44)
        small = tiny_model(6)
        small_rng = torch.get_rng_state()
        torch.manual_seed(44)
        large = tiny_model(12)
        self.assertTrue(torch.equal(small_rng, torch.get_rng_state()))
        for name, value in small.state_dict().items():
            other = large.state_dict()[name]
            self.assertTrue(torch.equal(value, other[:6] if name == 'gaussian_tokens' else other), name)
        for name in ('query_reader', 'dynamic_query', 'position_sampler', 'observed_pos_proj'):
            self.assertFalse(hasattr(large, name), name)

    def test_full_factory_capacities(self):
        states = []
        for maximum in (512, 1024):
            torch.manual_seed(44)
            args = trainer.arguments(['--image-dir', '/tmp', '--partition-file', '/tmp/unused',
                '--outdir', '/tmp/unused_run', '--max-gaussians', str(maximum)])
            model = trainer.build_model(args)
            self.assertEqual(tuple(model.gaussian_tokens.shape), (maximum, 384))
            self.assertEqual(model.model_stage, 'count_only')
            states.append(model.state_dict())
        for name, value in states[0].items():
            self.assertTrue(torch.equal(value, states[1][name][:512] if name == 'gaussian_tokens' else states[1][name]), name)

    def test_original_gmae_forward_equivalence_at_fixed_K(self):
        model = tiny_model().eval()
        baseline = GMAE(**BASE, num_gaussians=12).eval()
        baseline.load_state_dict({name: model.state_dict()[name] for name in baseline.state_dict()}, strict=True)
        images = torch.rand(2, 3, 24, 16)
        torch.manual_seed(333)
        expected = baseline(images, return_imgs=True, return_mask=True, loss_reduction='mean')
        torch.manual_seed(333)
        actual = model(images, return_imgs=True, return_mask=True,
                       forced_counts=torch.full((2,), 12, dtype=torch.long))
        for left, right in zip(expected, actual):
            torch.testing.assert_close(left, right, atol=2e-6, rtol=2e-6)

    def test_padding_zero_and_inactive_queries(self):
        model = tiny_model().eval()
        images = torch.rand(2, 3, 24, 16)
        visible = torch.tensor([[0, 5, 2], [4, 1, 3]])
        context = model.encode_visible(images, visible_indices=visible)
        for counts in (torch.tensor([0, 6]), torch.tensor([3, 6]), torch.tensor([0, 0])):
            result, active = model.decode_prefix(context, counts)
            self.assertTrue(torch.equal(active.sum(-1), counts))
            self.assertTrue(torch.isfinite(result.reconstructions).all())
            for b in range(2):
                one = replace(context, **{field.name: getattr(context, field.name)[b:b+1]
                    for field in fields(context) if torch.is_tensor(getattr(context, field.name))})
                expected, _ = model.decode_prefix(one, counts[b:b+1])
                torch.testing.assert_close(result.reconstructions[b:b+1], expected.reconstructions, atol=2e-6, rtol=2e-6)
                if counts[b]:
                    n = int(counts[b])
                    torch.testing.assert_close(result.gaussian_means[b, :n], result.raw_parameters[b, :n, :3].tanh())
                else:
                    self.assertTrue(torch.equal(result.reconstructions[b], torch.ones_like(images[b])))
        counts = torch.tensor([3, 3])
        initial, _ = model.decode_prefix(context, counts)
        initial.reconstructions.square().sum().backward()
        self.assertGreater(float(model.gaussian_tokens.grad[:3].abs().sum()), 0)
        self.assertEqual(float(model.gaussian_tokens.grad[3:].abs().sum()), 0)
        with torch.no_grad():
            model.gaussian_tokens[3:] += 1e5
        changed, _ = model.decode_prefix(context, counts)
        torch.testing.assert_close(initial.reconstructions, changed.reconstructions, atol=0, rtol=0)

    def test_only_total_rate_matters_and_score_is_exact(self):
        model = tiny_model()
        rates = torch.tensor([[1., 2., 3., 4.]], requires_grad=True)
        counts, logq, expected = model.sample_total(rates, 'sample', forced_counts=torch.tensor([4]))
        derivative = torch.autograd.grad(logq.sum(), rates)[0]
        oracle = ((counts - expected) / rates.sum(-1))[:, None].expand_as(rates)
        torch.testing.assert_close(derivative, oracle, atol=2e-6, rtol=2e-5)
        original = model.sample_total(rates.detach(), 'deterministic')
        permuted = model.sample_total(rates.detach().flip(-1), 'deterministic')
        for a, b in zip(original, permuted):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        support = torch.arange(13).float()
        oracle_logq = torch.distributions.Poisson(10.).log_prob(support)
        oracle_logq -= oracle_logq.logsumexp(0)
        torch.testing.assert_close(logq[0], oracle_logq[4], atol=2e-6, rtol=2e-5)

    def test_visible_only_and_no_spatial_sampler_called(self):
        model = tiny_model().eval()
        images = torch.rand(2, 3, 24, 16)
        visible = torch.tensor([[0, 5, 2], [4, 1, 3]])
        def forbidden(*args, **kwargs):
            raise AssertionError('A spatial allocation path was called')
        for name in ('sample_counts', 'make_base_placement', '_positions_from_counts',
                     'make_gaussian_queries', '_visible_feature_field'):
            setattr(model, name, forbidden)
        state = torch.get_rng_state().clone()
        a = model(images, visible_indices=visible, count_mode='deterministic', return_aux=True, return_imgs=True, return_mask=True)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        changed = torch.where(a['mask'], torch.rand_like(images) * 9, images)
        b = model(changed, visible_indices=visible, count_mode='deterministic', return_aux=True, return_imgs=True)
        for name in ('counts', 'intensity', 'reconstructions', 'gaussian_means'):
            torch.testing.assert_close(a[name], b[name], atol=0, rtol=0)
        self.assertNotIn('positions', a)
        self.assertNotIn('cell_counts', a)

    def test_training_gradients_and_zero_count_objective(self):
        model = tiny_model().train()
        images = torch.rand(2, 3, 24, 16)
        args = types.SimpleNamespace(count_cost=.001, reference_budget=512.)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        reader_seen = False
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            aux = model(images, forced_counts=torch.tensor([3, 5]), return_aux=True)
            direct = torch.autograd.grad(aux['reconstruction_loss_per_image'].mean(),
                tuple(model.intensity_head.parameters()), allow_unused=True, retain_graph=True)
            self.assertTrue(all(value is None for value in direct))
            objective, _ = trainer.count_objective(aux, args, dict(value=.2))
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf'), error_if_nonfinite=True)
            reader_seen |= trainer.parameter_gradient_norm(model, 'intensity_reader.') > 0
            self.assertGreater(trainer.parameter_gradient_norm(model, 'gaussian_tokens'), 0)
            self.assertGreater(trainer.parameter_gradient_norm(model, 'intensity_head.'), 0)
            optimizer.step()
        self.assertTrue(reader_seen)
        optimizer.zero_grad(set_to_none=True)
        zero = model(images, forced_counts=torch.zeros(2, dtype=torch.long), return_aux=True)
        loss, _ = trainer.count_objective(zero, args, dict(value=.2))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(trainer.parameter_gradient_norm(model, 'intensity_head.'), 0)

    def test_invalid_counts_and_old_modes_rejected(self):
        model = tiny_model()
        images = torch.rand(2, 3, 24, 16)
        for counts in (torch.tensor([13, 1]), torch.tensor([-1, 1]), torch.tensor([1., 2.]), torch.tensor([1])):
            with self.assertRaises(ValueError):
                model(images, forced_counts=counts)
        for kwargs in ({'fixed_gaussians': 5}, {'model_stage': 'dual_ca'}):
            with self.assertRaises(ValueError):
                CountOnlyGMAE(**BASE, initial_expected_count=5, max_gaussians=12, reader_heads=2, **kwargs)


if __name__ == '__main__':
    unittest.main(verbosity=2)
