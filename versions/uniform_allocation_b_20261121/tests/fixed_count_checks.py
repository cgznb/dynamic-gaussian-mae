#!/usr/bin/env python3
"""CPU probability, gradient, model, resume and independent-GPU plan oracles."""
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
sys.path[:0] = [str(ROOT), str(ROOT / 'tests'), str(ROOT / 'scripts')]
torch.set_num_threads(1)
from spatial_model_checks import tiny_model, mock_rasterization
from src.intensity_gmae import fixed_total_counts
from training import train_dynamic as runner
from runner_checks import assert_equal
import src.gmae as gmae_module
import profile_spatial_training as profiler
import two_gpu_suite as suite
gmae_module.rasterization = mock_rasterization


class FixedCountChecks(unittest.TestCase):
    def test_exact_totals_and_reference_likelihood(self):
        rates = torch.tensor([[.1, 1., 2., 4.], [8., 2., .3, .2]], requires_grad=True)
        for total in (0, 1, 512, 1024):
            for mode in ('sample', 'deterministic'):
                counts, totals, logp, expected = fixed_total_counts(rates, total, mode,
                    torch.Generator().manual_seed(44))
                self.assertTrue(torch.equal(counts.sum(-1), torch.full((2,), total)))
                self.assertTrue(torch.equal(totals.float(), expected))
                self.assertFalse(expected.requires_grad)
                oracle = torch.distributions.Multinomial(total, probs=rates / rates.sum(-1, keepdim=True))
                self.assertTrue(torch.allclose(logp, oracle.log_prob(counts.float()), atol=.003, rtol=1e-5))
                ours = torch.autograd.grad(logp.sum(), rates, retain_graph=True)[0]
                reference = torch.autograd.grad(oracle.log_prob(counts.float()).sum(), rates)[0]
                self.assertTrue(torch.allclose(ours, reference, atol=.002, rtol=1e-4))

    def test_score_gradient_equals_exact_expected_loss_gradient(self):
        rates = torch.tensor([[.4, 1.3]], requires_grad=True)
        log_probabilities, losses = [], []
        for first in range(4):
            indices = torch.tensor([[0] * first + [1] * (3 - first)])
            with patch('torch.multinomial', return_value=indices):
                _, _, logp, _ = fixed_total_counts(rates, 3)
            log_probabilities.append(logp[0])
            losses.append(float((first - 1) ** 2))
        logp = torch.stack(log_probabilities)
        probability = logp.exp()
        loss = torch.tensor(losses)
        self.assertAlmostEqual(float(probability.sum()), 1., places=6)
        exact = torch.autograd.grad((probability * loss).sum(), rates, retain_graph=True)[0]
        score = torch.autograd.grad((probability.detach() * loss * logp).sum(), rates)[0]
        self.assertTrue(torch.allclose(exact, score, atol=1e-6))
        self.assertLess(abs(float((score * rates).sum())), 1e-6)
        self.assertGreater(float(score.abs().sum()), .01)

    def test_generator_scale_invariance_and_adaptive_allocation(self):
        rates = torch.tensor([[1., 9.], [9., 1.]])
        first = fixed_total_counts(rates, 512, generator=torch.Generator().manual_seed(17))
        second = fixed_total_counts(rates, 512, generator=torch.Generator().manual_seed(17))
        for a, b in zip(first, second):
            self.assertTrue(torch.equal(a, b))
        state = torch.get_rng_state().clone()
        counts, _, logp, _ = fixed_total_counts(rates, 512, 'deterministic')
        scaled = fixed_total_counts(rates * 7, 512, 'deterministic')
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        self.assertTrue(torch.equal(counts, scaled[0]))
        self.assertTrue(torch.allclose(logp, scaled[2], atol=.001))
        self.assertGreater(int(counts[0, 1]), 450)
        self.assertGreater(int(counts[1, 0]), 450)

    def test_joint_model_uses_no_poisson_and_trains_both_readers(self):
        torch.manual_seed(44)
        model = tiny_model(model_stage='dual_ca', fixed_gaussians=6)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
        initial = {name: value.clone() for name, value in model.named_parameters()}
        with patch('src.intensity_gmae.bounded_poisson_statistics', side_effect=AssertionError('Poisson called')), \
             patch('src.spatial_gmae.bounded_poisson_statistics', side_effect=AssertionError('Poisson called')):
            for _ in range(4):
                optimizer.zero_grad(set_to_none=True)
                aux = model(torch.rand(2, 3, 24, 16), return_aux=True)
                self.assertTrue(torch.equal(aux['counts'], torch.tensor([6, 6])))
                objective, diagnostics = runner.count_objective(aux,
                    type('Args', (), dict(count_cost=0., reference_budget=512.))(), dict(value=0., updates=0))
                self.assertEqual(float(diagnostics['cardinality_penalty']), 0.)
                objective.backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
                optimizer.step()
            model.eval()
            aux = model(torch.rand(2, 3, 24, 16), return_aux=True, count_mode='deterministic')
            self.assertTrue(torch.equal(aux['counts'], torch.tensor([6, 6])))
            context = model.encode_visible(torch.rand(2, 3, 24, 16))
            rates, _ = model.predict_intensity_from_context(context)
            self.assertTrue(torch.equal(model.sample_counts(rates, generator=torch.Generator().manual_seed(8))[1],
                torch.tensor([6, 6])))
            capacity_aux = profiler.count_aux(model, torch.rand(2, 3, 24, 16),
                context.visible_indices, model.max_gaussians)
            self.assertTrue(torch.equal(capacity_aux['counts'], torch.tensor([6, 6])))
            self.assertTrue(torch.equal(capacity_aux['expected_count'], torch.tensor([6., 6.])))
        for prefix in ('encoder.', 'intensity_reader.', 'query_reader.', 'intensity_head.'):
            self.assertTrue(any(not torch.equal(initial[name], value) for name, value in model.named_parameters()
                if name.startswith(prefix)), prefix)

    def test_identical_initial_parameters_across_budgets(self):
        states = []
        for total in (512, 1024):
            torch.manual_seed(44)
            states.append(tiny_model(model_stage='dual_ca', max_gaussians=1024,
                fixed_gaussians=total).state_dict())
        assert_equal(states[0], states[1])

    def test_two_independent_fresh_b_plans(self):
        with tempfile.TemporaryDirectory() as directory:
            args = suite.arguments(['--outdir', directory, '--check-only'])
            spec = dict(train_images=162770, image_dir='/images', partition_file='/partition')
            plans = [suite.build_plan(args, spec, dict(source_sha256={'source': 'sha'}),
                dict(index=i, uuid=f'GPU-{i}'), name) for i, name in enumerate(suite.NAMES)]
            for plan, total in zip(plans, (512, 1024)):
                self.assertEqual(plan['parent'], dict(kind='random', seed=44))
                self.assertTrue(plan['require_idle_gpu'])
                self.assertEqual(len(plan['stages']), 1)
                stage = plan['stages'][0]
                parsed = runner.arguments(stage['command'][2:])
                self.assertEqual(parsed.fixed_gaussians, total)
                self.assertEqual(parsed.count_cost, 0.)
                self.assertTrue(parsed.joint_s12_from_scratch)
                self.assertEqual(parsed.batch_size * parsed.gradient_accumulation, 32)
                self.assertEqual(parsed.lr, parsed.min_lr)
                self.assertEqual(stage['expected_steps'], 1017400)
                for name in ('init_from', 'resume', 'continue_from', 'transfer_from'):
                    self.assertIsNone(getattr(parsed, name))
                capacity = profiler.arguments(stage['profile_command'][2:])
                self.assertEqual(capacity.fixed_gaussians, total)
                self.assertEqual(profiler.model_arguments(capacity, 'dual_ca').fixed_gaussians, total)
            self.assertNotEqual(plans[0]['gpu'], plans[1]['gpu'])
            self.assertNotEqual(plans[0]['gpu_lock_path'], plans[1]['gpu_lock_path'])
            self.assertNotEqual(plans[0]['environment']['TORCH_EXTENSIONS_DIR'], plans[1]['environment']['TORCH_EXTENSIONS_DIR'])

    def test_fixed_config_rejects_old_initialization_and_cost(self):
        base = ['--image-dir', '/images', '--partition-file', '/partition', '--outdir', '/output',
            '--model-stage', 'dual_ca', '--joint-s12-from-scratch', '--fixed-gaussians', '512', '--count-cost', '0']
        for extra in (['--fixed-gaussians', '1025'], ['--fixed-gaussians', '0'],
                      ['--count-cost', '.001'], ['--init-from', '/old.pt'], ['--transfer-from', '/old.pt']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.arguments(base + extra)

    def test_real_tiny_model_resume_and_budget_mismatch(self):
        class TinyImages(torch.utils.data.Dataset):
            def __init__(self, image_dir, names):
                self.root, self.names = image_dir, names
            def __len__(self):
                return len(self.names)
            def __getitem__(self, index):
                with Image.open(self.root / self.names[index]) as image:
                    return torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 255.
        config = dict(image_size=(24, 16), patch_size=8, encoder_dim=16, encoder_depth=1,
            encoder_heads=2, encoder_dim_head=8, decoder_dim=16, decoder_depth=1, decoder_heads=2,
            decoder_dim_head=8, masking_ratio=.5, channels=3, dropout=0., emb_dropout=0.,
            num_gaussians=512, add_gauss_pos=False)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_dir = root / 'images'
            image_dir.mkdir()
            names = [f'{i:06d}.png' for i in range(7)]
            rng = np.random.default_rng(44)
            for name in names:
                Image.fromarray(rng.integers(0, 256, (24, 16, 3), dtype=np.uint8)).save(image_dir / name)
            partition = root / 'partition.txt'
            partition.write_text(''.join(f'{name} {0 if i < 5 else 1}\n' for i, name in enumerate(names)))
            def run(name, extra=()):
                out = root / name
                out.mkdir(exist_ok=True)
                (out / 'visualizations').mkdir(exist_ok=True)
                args = runner.arguments(['--image-dir', str(image_dir), '--partition-file', str(partition),
                    '--outdir', str(out), '--model-stage', 'dual_ca', '--joint-s12-from-scratch',
                    '--fixed-gaussians', '3', '--count-cost', '0', '--max-gaussians', '8',
                    '--initial-expected-count', '4', '--intensity-grid', '2', '2', '--reader-heads', '2',
                    '--device', 'cpu', '--precision', 'fp32', '--workers', '0', '--threads', '1',
                    '--batch-size', '2', '--gradient-accumulation', '2', '--epochs', '3',
                    '--warmup-epochs', '0', '--lr', '.001', '--min-lr', '.001',
                    '--val-every', '2', '--save-every', '1', '--val-samples', '2', '--vis-samples', '1',
                    *extra])
                with contextlib.redirect_stdout(io.StringIO()):
                    runner.train(args, out, lambda *args, **kwargs: None)
                return torch.load(out / 'last.pt', weights_only=False), out
            with patch.object(runner, 'MODEL_CONFIG', config), patch.object(runner, 'CelebA', TinyImages), \
                 patch.object(runner, 'parse_partitions', return_value={0:names[:5], 1:names[5:], 2:[]}):
                direct, _ = run('direct')
                _, resumed_path = run('resumed', ['--max-steps', '2'])
                resumed, _ = run('resumed', ['--resume', str(resumed_path / 'last.pt')])
                for key in ('model', 'optimizer', 'rng', 'count_baseline_state', 'lr_schedule'):
                    assert_equal(direct[key], resumed[key])
                receipt = json.loads((resumed_path / 'completion.json').read_text())
                self.assertEqual(receipt['fixed_gaussians'], 3)
                self.assertEqual(receipt['last_validation']['generated_count_min'], 3)
                self.assertEqual(receipt['last_validation']['generated_count_max'], 3)
                self.assertEqual(resumed['config']['intensity_model']['fixed_gaussians'], 3)
                with self.assertRaisesRegex(ValueError, 'fixed_gaussians'):
                    run('resumed', ['--resume', str(resumed_path / 'last.pt'), '--fixed-gaussians', '4'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
