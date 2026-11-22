#!/usr/bin/env python3
"""Real tiny S1/S2 models with a differentiable CPU mock renderer."""
import copy
from dataclasses import replace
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
from src.spatial_gmae import SpatialIntensityGMAE
from src.poisson_relaxation import TotalCountSample
from training.reparam_objectives import total_count_objective, rate_gradient_norms
from training.reparam_runtime import SamplingGenerators
from training.train_dynamic import count_objective


class TransportModelChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(44)
        self.images = torch.rand(3,3,24,16)
        self.visible = torch.tensor([[0,3],[1,4],[2,5]])
        self.args = types.SimpleNamespace(count_cost=.001, reference_budget=5.)

    def test_legacy_identical_to_parent_source(self):
        parent = ROOT.parent/'fixed_count_b_20261115/src'
        package = types.ModuleType('s12_reference_src')
        package.__path__ = [str(parent)]
        sys.modules['s12_reference_src'] = package
        original = importlib.import_module('s12_reference_src.spatial_gmae').SpatialIntensityGMAE
        torch.manual_seed(71)
        actual = tiny_model(model_stage='dual_ca')
        torch.manual_seed(71)
        reference = original(image_size=(24,16), patch_size=8, encoder_dim=16, encoder_depth=1,
            encoder_heads=2, encoder_dim_head=8, decoder_dim=16, decoder_depth=1,
            decoder_heads=2, decoder_dim_head=8, masking_ratio=.65, dropout=0,
            intensity_grid=(2,2), initial_expected_count=5, max_gaussians=12,
            fourier_bands=2, reader_heads=2, reader_chunk_size=3, model_stage='dual_ca')
        self.assertEqual(actual.state_dict().keys(),reference.state_dict().keys())
        for key,value in actual.state_dict().items(): self.assertTrue(torch.equal(value,reference.state_dict()[key]),key)
        torch.manual_seed(9)
        a = actual(self.images,return_aux=True,return_imgs=True,visible_indices=self.visible)
        torch.manual_seed(9)
        b = reference(self.images,return_aux=True,return_imgs=True,visible_indices=self.visible)
        for key in a:
            if torch.is_tensor(a[key]): self.assertTrue(torch.equal(a[key],b[key]),key)
        count_objective(a,self.args,dict(value=0))[0].backward()
        count_objective(b,self.args,dict(value=0))[0].backward()
        for (name,p),(_,q) in zip(actual.named_parameters(),reference.named_parameters()):
            self.assertTrue(p.grad is None and q.grad is None or torch.equal(p.grad,q.grad),name)

    def test_parameter_identity_and_visible_only_state(self):
        model = tiny_model(model_stage='dual_ca',poisson_mode='transport_score').eval()
        legacy = tiny_model(model_stage='dual_ca')
        self.assertEqual(model.state_dict().keys(),legacy.state_dict().keys())
        self.assertEqual(sum(p.numel() for p in model.parameters()),sum(p.numel() for p in legacy.parameters()))
        context = model.encode_visible(self.images,visible_indices=self.visible)
        changed = torch.where(context.visible_pixel_mask,self.images,self.images+13)
        a = model(self.images,return_aux=True,return_imgs=True,visible_indices=self.visible,
            count_mode='sample',**SamplingGenerators('cpu',17).kwargs())
        b = model(changed,return_aux=True,return_imgs=True,visible_indices=self.visible,
            count_mode='sample',**SamplingGenerators('cpu',17).kwargs())
        for key in ('rates','positions','counts','reconstructions'):
            self.assertTrue(torch.equal(a[key],b[key]),key)
        self.assertFalse(torch.equal(a['reconstruction_loss_per_image'],b['reconstruction_loss_per_image']))
        self.assertNotIn('cell_counts',a)
        self.assertNotIn('count_log_prob',a)

    def test_reconstruction_alone_trains_intensity_reader(self):
        model = tiny_model(model_stage='dual_ca',poisson_mode='transport_score')
        optimizer = torch.optim.AdamW(model.parameters(),lr=1e-3)
        streams = SamplingGenerators('cpu',19)
        reader_gradients = []
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            aux = model(self.images,return_aux=True,visible_indices=self.visible,
                        count_mode='sample',**streams.kwargs())
            gradients = rate_gradient_norms(aux,self.args,dict(value=0))
            self.assertGreater(gradients['position_rate_grad_norm'],0)
            # No score/cost is used here: this isolates the new spatial path.
            aux['reconstruction_loss_per_image'].mean().backward()
            reader_gradients.append(sum(float(p.grad.abs().sum()) for p in model.intensity_reader.parameters() if p.grad is not None))
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
            optimizer.step()
        self.assertGreater(max(reader_gradients[1:]),0)

    def test_zero_mixed_max_counts_and_nan_padding(self):
        model = tiny_model(model_stage='dual_ca',poisson_mode='transport_score').eval()
        context = model.encode_visible(self.images,visible_indices=self.visible)
        rates,_ = model.predict_intensity_from_context(context)
        total = torch.tensor([0,3,12])
        fixture = TotalCountSample(total, rates.sum(-1)*0, rates.sum(-1))
        with patch('src.spatial_gmae.sample_total_count',return_value=fixture):
            state = model.sample_continuous_placement(rates,'sample',**SamplingGenerators('cpu',18).kwargs())
        clean = model.decode_sampling_state(context,state)
        self.assertTrue(torch.equal(clean.reconstructions[0],torch.ones_like(clean.reconstructions[0])))
        dirty_positions = state.positions.detach().clone().masked_fill(~state.valid_mask[...,None],float('nan')).requires_grad_()
        dirty = model.decode_sampling_state(context,replace(state,positions=dirty_positions))
        self.assertTrue(torch.equal(clean.reconstructions,dirty.reconstructions))
        gradient = torch.autograd.grad(dirty.reconstructions.sum(),dirty_positions)[0]
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertEqual(float(gradient[~state.valid_mask].abs().sum()),0)
        zero_model = tiny_model(model_stage='dual_ca',poisson_mode='transport_score',max_gaussians=0)
        zero = zero_model(self.images,return_aux=True,return_imgs=True)
        self.assertEqual(zero['positions'].shape,(3,0,2))
        total_count_objective(zero,self.args,dict(value=0))[0].backward()

    def test_total_only_objective_and_rng_isolation(self):
        model = tiny_model(model_stage='dual_ca',poisson_mode='transport_score').eval()
        first = SamplingGenerators('cpu',18)
        snapshot = first.state_dict()
        a = model(self.images,return_aux=True,visible_indices=self.visible,count_mode='sample',**first.kwargs())
        restored = SamplingGenerators('cpu',99)
        restored.load_state_dict(snapshot)
        b = model(self.images,return_aux=True,visible_indices=self.visible,count_mode='sample',**restored.kwargs())
        self.assertTrue(torch.equal(a['positions'],b['positions']))
        poisoned = dict(a,count_log_prob=torch.full((3,),float('nan')))
        loss,_ = total_count_objective(poisoned,self.args,dict(value=0))
        self.assertTrue(torch.isfinite(loss))
        alternate = SamplingGenerators('cpu',18)
        alternate.position.manual_seed(22)
        c = model(self.images,return_aux=True,visible_indices=self.visible,count_mode='sample',**alternate.kwargs())
        self.assertTrue(torch.equal(a['counts'],c['counts']))
        self.assertFalse(torch.equal(a['positions'],c['positions']))


if __name__ == '__main__':
    unittest.main(verbosity=2)
