#!/usr/bin/env python3
"""Joint training CPU oracle: actual tiny models, mock renderer, exact resume.

The mock rasterizer is differentiable and parameter-sensitive. This validates
training/state machinery and gradient connectivity, not image quality or GPU
capacity. CUDA visibility must be disabled for this CPU-only check.
"""
from __future__ import annotations

import copy
import csv
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)


def mock_rasterization(means, quats, scales, opacities, colors, viewmats, Ks,
                       width, height, **kwargs):
    signal = means[:, :2].mean() + quats.mean() + scales.mean() + opacities.mean() + colors.mean()
    image = signal.sigmoid().expand(1, height, width, 3)
    return image, image.new_ones(1, height, width, 1), {}


mock_gsplat = types.ModuleType('gsplat')
mock_gsplat.rasterization = mock_rasterization
sys.modules['gsplat'] = mock_gsplat
from training import train_joint as runner


def equal_nested(left, right):
    if torch.is_tensor(left):
        assert torch.equal(left, right), 'tensor state mismatch'
    elif isinstance(left, np.ndarray):
        assert np.array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            equal_nested(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            equal_nested(a, b)
    else:
        assert left == right, (left, right)


def expect_error(action, contains):
    try:
        action()
    except ValueError as error:
        assert contains.lower() in str(error).lower(), str(error)
    else:
        raise AssertionError('Expected error: ' + contains)


def main():
    originals = {key: getattr(runner, key) for key in ('MODEL_CONFIG', 'CelebA', 'parse_partitions', 'sha256', 'build_model')}
    runner.MODEL_CONFIG = dict(image_size=(16, 24), patch_size=8, encoder_dim=16,
        encoder_depth=1, encoder_heads=2, encoder_dim_head=8, decoder_dim=16,
        decoder_depth=1, decoder_heads=2, decoder_dim_head=8, masking_ratio=.5,
        channels=3, num_gaussians=4, dropout=.1, emb_dropout=0., add_gauss_pos=False)

    class TinyCelebA(originals['CelebA']):
        def __getitem__(self, index):
            image = super().__getitem__(index)
            return torch.nn.functional.interpolate(image[None], size=(16, 24), mode='bilinear', align_corners=False)[0]

    runner.CelebA = TinyCelebA
    # Model source may still be under parallel development during this check;
    # freeze this external input once, but exercise corrupted-source rejection.
    hashes = {str((ROOT / path).resolve()): originals['sha256'](ROOT / path) for path in runner.SOURCE_FILES}
    runner.sha256 = lambda path: hashes.get(str(Path(path).resolve())) or originals['sha256'](path)
    initial_states = []
    inject_nan_gradient = [False]

    def factory(args):
        model = originals['build_model'](args)
        initial_states.append(copy.deepcopy(model.state_dict()))
        if inject_nan_gradient[0]:
            model.gain_predictor.output_head[-1].bias.register_hook(lambda gradient: gradient * float("nan"))
        return model

    runner.build_model = factory
    try:
        with tempfile.TemporaryDirectory(prefix='gmae_joint_runner_') as temporary:
            directory = Path(temporary)
            image_dir = directory / 'images'
            image_dir.mkdir()
            names = [f'{index:06d}.jpg' for index in range(8)]
            for index, name in enumerate(names):
                rgb = np.array([20 + index * 11, 45 + index * 7, 70 + index * 5], dtype=np.uint8)
                Image.fromarray(np.broadcast_to(rgb, (218, 178, 3)).copy()).save(image_dir / name)
            partition = directory / 'partition.txt'
            partition.write_text('CPU fixture; official split parser replaced only in this test\n')
            runner.parse_partitions = lambda _: {0: names[:6], 1: names[6:], 2: []}

            def run(label, steps=None, resume=None, overrides=None):
                outdir = directory / label
                outdir.mkdir(exist_ok=True)
                (outdir / 'visualizations').mkdir(exist_ok=True)
                argv = ['--image-dir', str(image_dir), '--partition-file', str(partition),
                    '--outdir', str(outdir), '--device', 'cpu', '--precision', 'fp32',
                    '--epochs', '2', '--batch-size', '2', '--gradient-accumulation', '2',
                    '--workers', '0', '--threads', '1', '--reader-heads', '2',
                    '--reader-chunk-size', '3', '--intensity-grid', '2', '3',
                    '--initial-expected-count', '4', '--max-gaussians', '12',
                    '--gain-block-size', '2', '--gain-max-rounds', '2',
                    '--gain-candidates-per-state', '2', '--gain-scale', '.01',
                    '--val-samples', '2', '--vis-samples', '1', '--val-every', '2',
                    '--save-every', '1', '--log-every', '1']
                if steps is not None:
                    argv += ['--max-steps', str(steps)]
                if resume:
                    argv += ['--resume', str(resume)]
                argv += overrides or []
                args = runner.arguments(argv)
                events = []
                runner.train(args, outdir, lambda kind, **fields: events.append(dict(event=kind, **fields)))
                checkpoint = torch.load(outdir / 'last.pt', map_location='cpu', weights_only=False)
                return checkpoint, events, args

            first, first_events, _ = run('resumed', 1)
            receipt = json.loads((directory / 'resumed/completion.json').read_text())
            assert receipt['status'] == 'probe_completed' and receipt['training_completed'] is False
            assert (first['step'], first['epoch'], first['next_batch']) == (1, 0, 2)
            resumed, resumed_events, args = run('resumed', resume=directory / 'resumed/last.pt')
            direct, direct_events, _ = run('direct')
            direct_initial = initial_states[-1]
            for key in ('model', 'optimizer', 'scaler', 'rng', 'lr_schedule', 'sampler_state', 'count_baseline_state'):
                equal_nested(resumed[key], direct[key])
            assert (resumed['step'], resumed['epoch'], resumed['next_batch']) == (4, 2, 0)
            receipt = json.loads((directory / 'direct/completion.json').read_text())
            assert receipt['status'] == 'completed' and receipt['training_completed'] is True
            assert receipt['best_checkpoint_criterion'].startswith('validation final_mse')
            with (directory / 'direct/metrics.csv').open() as handle:
                validation_rows = [row for row in csv.DictReader(handle) if row['val_mse']]
            assert validation_rows
            for row in validation_rows:
                assert float(row['val_mse']) == float(row['val_final_mse'])
                expected_objective = float(row['val_final_mse']) + args.count_cost * float(row['val_generated_count_mean']) / args.reference_budget
                assert math.isclose(float(row['val_selection_objective']), expected_objective, rel_tol=2e-6, abs_tol=2e-8)
            assert direct['best_val_selection_objective'] == direct['best_val']
            assert direct['best_checkpoint_criterion'] == direct['config']['checkpoint_selection']
            bounded_full, _, _ = run('bounded_full', 4)
            bounded_receipt = json.loads((directory / 'bounded_full/completion.json').read_text())
            assert bounded_receipt['status'] == 'probe_completed' and bounded_receipt['training_completed'] is False
            assert bounded_receipt['full_epochs_completed'] == 2 and bounded_receipt['execution_kind'] == 'bounded_training_probe'
            assert resumed['lineage']['teacher_frozen'] is False
            assert resumed['manifest']['inference_target_access'] is False
            assert resumed['config']['warmup_epochs'] == 0
            rates = lambda events: [(entry['step'], entry['learning_rate']) for entry in events if entry['event'] == 'train']
            assert rates(first_events + resumed_events) == rates(direct_events)
            assert rates(direct_events)[-1][1] == 0
            assert [entry['optimizer_group_samples'] for entry in direct_events if entry['event'] == 'train'] == [4, 2, 4, 2]
            initial = direct_initial
            for prefix in ('backbone.encoder.', 'backbone.intensity_head.', 'backbone.intensity_reader.',
                           'backbone.query_reader.', 'gain_predictor.'):
                assert any(not torch.equal(value, initial[name]) for name, value in direct['model'].items()
                    if name.startswith(prefix)), 'No parameter update for ' + prefix
            assert all(entry['gain_predictor_grad_norm'] > 0 for entry in direct_events if entry['event'] == 'train')
            assert all(entry['query_reader_grad_norm'] > 0 for entry in direct_events if entry['event'] == 'train')
            expect_error(lambda: run('resumed', resume=directory / 'resumed/last.pt', overrides=['--gain-scale', '.02']), 'gain_scale')
            expect_error(lambda: run('resumed', resume=directory / 'resumed/last.pt', overrides=['--gradient-accumulation', '1']), 'manifest')
            broken = copy.deepcopy(first)
            broken['next_batch'] = broken['sampler_state']['next_batch'] = 1
            invalid = directory / 'partial_optimizer_group.pt'
            torch.save(broken, invalid)
            expect_error(lambda: run('invalid', resume=invalid), 'optimizer boundary')
            broken = copy.deepcopy(first)
            broken['config']['source_sha256']['src/joint_gmae.py'] = 'incorrect'
            torch.save(broken, invalid)
            expect_error(lambda: run('invalid', resume=invalid), 'source')
            model = factory(args).train()
            before = runner.rng_state()
            runner.validate(model, TinyCelebA(image_dir, names[6:]), args, directory / 'direct', 99)
            equal_nested(before, runner.rng_state())
            assert model.training and model.backbone.training and model.gain_predictor.training
            inject_nan_gradient[0] = True
            try:
                run('nan_gradient', 1)
            except RuntimeError as error:
                assert 'non-finite' in str(error).lower(), str(error)
            else:
                raise AssertionError('Nonfinite joint gradient was not rejected')
            finally:
                inject_nan_gradient[0] = False
            failed = json.loads((directory / 'nan_gradient/failure.json').read_text())
            assert failed['step'] == 0 and failed['status'] == 'failed'
            assert not (directory / 'nan_gradient/completion.json').exists()
            assert (directory / 'nan_gradient/last.pt').exists()
    finally:
        for key, value in originals.items():
            setattr(runner, key, value)
    print(json.dumps(dict(status='passed', real_tiny_joint_models=True,
        cpu_mock_renderer=True, exact_model_optimizer_rng_sampler_countEMA_schedule_resume=True,
        both_readers_encoder_intensity_and_gain_head_updated=True,
        actual_sample_accumulation_weights=True, validation_rng_and_mode_restored=True,
        wrong_gain_config_source_partial_optimizer_group_resume_rejected=True,
        csv_mse_separate_from_selection_objective=True, formal_completion_distinct_from_bounded_probe=True, nonfinite_gradients_fail_before_optimizer_step=True,
        boundary='CPU state/gradient contract only; no GPU capacity or quality claim'), indent=2))


if __name__ == '__main__':
    main()
