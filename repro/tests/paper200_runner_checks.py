#!/usr/bin/env python3
"""CPU mock-runner checks for the isolated 200-epoch recipe and exact resume.

Synthetic images and models verify optimizer/scheduler/RNG orchestration only;
they do not test real CUDA splatting or establish reconstruction quality.
"""
from __future__ import annotations

import argparse
import copy
import csv
import importlib.util
import json
import math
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
fake_gsplat = types.ModuleType('gsplat')
fake_gsplat.rasterization = lambda *args, **kwargs: None
sys.modules['gsplat'] = fake_gsplat

from repro.paper_schedule import WarmupCosineSchedule


def load_runner(relative, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MockBaseline(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.encoder = torch.nn.Linear(1, 3)
        self.to_gaussians = torch.nn.Linear(3, 3)

    def prediction(self, images, counts=None):
        rgb = self.to_gaussians(self.encoder(torch.ones(len(images), 1)))
        if counts is not None:
            rgb = rgb + counts[:, None].float() / 10
        rgb = torch.nn.functional.dropout(rgb, p=.1, training=self.training).sigmoid()
        return rgb[:, :, None, None].expand_as(images)

    def forward(self, images, *args, return_imgs=False, return_mask=False, **kwargs):
        prediction = self.prediction(images)
        loss = (prediction - images).square().mean()
        mask = (torch.rand(len(images), 1, 26, 22) < .75).repeat_interleave(8, 2).repeat_interleave(8, 3)
        output = loss, prediction, torch.zeros(len(images), 4, 3), torch.zeros(len(images), 4, 3)
        return (*output, mask) if return_imgs and return_mask else output if return_imgs else loss


class MockDynamic(MockBaseline):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.intensity_head = torch.nn.Linear(1, 1)

    def forward(self, images, *args, count_mode='sample', return_imgs=False,
                return_mask=False, **kwargs):
        batch = len(images)
        rates = torch.nn.functional.softplus(self.intensity_head(torch.ones(batch, 1)).squeeze(-1))
        support = torch.arange(3, dtype=rates.dtype)
        logits = support[None] * rates.log()[:, None] - torch.lgamma(support + 1)
        distribution = torch.distributions.Categorical(logits=logits)
        expected = (distribution.probs * support).sum(-1)
        counts = distribution.sample() if count_mode == 'sample' else expected.round().long()
        prediction = self.prediction(images, counts)
        auxiliary = dict(reconstruction_loss_per_image=(prediction - images).square().mean((1, 2, 3)),
            count_log_prob=distribution.log_prob(counts), expected_count=expected,
            raw_expected_count=rates, counts=counts, intensity=rates[:, None, None].expand(batch, 2, 2) / 4)
        mask = (torch.rand(batch, 1, 26, 22) < .75).repeat_interleave(8, 2).repeat_interleave(8, 3)
        if return_imgs:
            auxiliary['reconstructions'] = prediction
        if return_mask:
            auxiliary['mask'] = mask
        return auxiliary


def assert_equal(left, right, path='root'):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right), path
    elif isinstance(left, dict):
        assert set(left) == set(right), path
        for key in left:
            assert_equal(left[key], right[key], f'{path}.{key}')
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right), path
        for index, (a, b) in enumerate(zip(left, right)):
            assert_equal(a, b, f'{path}[{index}]')
    else:
        assert left == right, path


def schedule_checks():
    schedule = WarmupCosineSchedule(peak_lr=6e-4, min_lr=0, warmup_epochs=1,
                                   total_epochs=3, steps_per_epoch=2)
    rates = [schedule.lr_for_step(step) for step in range(7)]
    assert rates[0] == 3e-4 and rates[1] == 6e-4
    assert math.isclose(rates[2], 3e-4 * (1 + math.cos(math.pi / 4)), rel_tol=1e-15)
    assert math.isclose(rates[3], 3e-4, rel_tol=1e-15)
    assert rates[5] == rates[6] == 0
    state = schedule.state_dict(3)
    schedule.validate_state(state, 3)
    broken = copy.deepcopy(state)
    broken['completed_steps'] += 1
    try:
        schedule.validate_state(broken, 3)
    except ValueError:
        pass
    else:
        raise AssertionError('Corrupt scheduler state was accepted')
    return dict(status='passed', first_update_positive=True, warmup_peak_exact=True,
                cosine_boundary_and_midpoint=True, final_update_floor_exact=True,
                corrupt_resume_state_rejected=True, synthetic_lr_sequence=rates)


def runner_checks(module, dynamic):
    module.IntensityGMAE = MockDynamic
    module.GMAE = MockBaseline
    train_names = [f'{index:06d}.jpg' for index in range(1, 5)]
    val_names = ['162771.jpg', '162772.jpg']
    module.parse_partitions = lambda _: {0: train_names, 1: val_names, 2: []}
    with tempfile.TemporaryDirectory(prefix='paper200_runner_') as temporary:
        root = Path(temporary)
        image_dir = root / 'images'
        image_dir.mkdir()
        partition = root / 'partition.txt'
        partition.write_text('mocked official partition parser for isolated CPU orchestration checks\n')
        for index, name in enumerate(train_names + val_names):
            Image.fromarray(np.full((218, 178, 3), index * 20, dtype=np.uint8)).save(image_dir / name)
        torch.manual_seed(44)
        snapshot = root / 'untrained_shared.pt'
        torch.save(dict(model=MockBaseline().state_dict(), step=0, epoch=0), snapshot)

        def run(directory, max_steps, resume=None, epochs=3):
            directory.mkdir(exist_ok=True)
            (directory / 'visualizations').mkdir(exist_ok=True)
            args = argparse.Namespace(image_dir=image_dir, partition_file=partition, outdir=directory,
                epochs=epochs, batch_size=2, precision='fp32', device='cpu', memory_fraction=.7,
                threads=1, workers=0, seed=44, val_seed=1044, lr=6e-4, weight_decay=.05,
                optimizer_betas=[.9, .95], warmup_epochs=1., min_lr=0., max_steps=max_steps,
                train_limit=None, val_samples=2, vis_samples=2, log_every=1, val_every=2,
                save_every=2, resume=resume, init_from=None if resume else snapshot,
                intensity_grid=[2, 2], initial_expected_count=1., max_gaussians=2,
                fourier_bands=1, count_cost=.001, reference_budget=512., baseline_decay=.95)
            events = []
            module.train(args, directory, lambda kind, **fields: events.append(dict(event=kind, **fields)))
            return events

        first_events = run(root / 'resumed', 3)
        second_events = run(root / 'resumed', 6, root / 'resumed' / 'last.pt')
        direct_events = run(root / 'direct', 6)
        warmup_first = run(root / 'warmup_resumed', 1)
        warmup_second = run(root / 'warmup_resumed', 6, root / 'warmup_resumed' / 'last.pt')
        resumed = torch.load(root / 'resumed/last.pt', weights_only=False)
        direct = torch.load(root / 'direct/last.pt', weights_only=False)
        warmup_resumed = torch.load(root / 'warmup_resumed/last.pt', weights_only=False)
        assert (resumed['step'], resumed['epoch'], resumed['next_batch']) == (6, 3, 0)
        for key in ('model', 'optimizer', 'scaler', 'lr_schedule'):
            assert_equal(resumed[key], direct[key], key)
            assert_equal(warmup_resumed[key], direct[key], 'warmup_resume.' + key)
        assert_equal(resumed['rng']['torch'], direct['rng']['torch'], 'torch_rng')
        assert_equal(warmup_resumed['rng']['torch'], direct['rng']['torch'], 'warmup_torch_rng')
        assert resumed['lr_schedule']['completed_steps'] == 6
        assert resumed['optimizer']['param_groups'][0]['betas'] == (.9, .95)
        if dynamic:
            assert resumed['count_baseline_state'] == direct['count_baseline_state']
            assert warmup_resumed['count_baseline_state'] == direct['count_baseline_state']
        lr_events = lambda events: [(event['step'], event['learning_rate'])
                                    for event in events if event['event'] == 'train']
        assert lr_events(first_events + second_events) == lr_events(direct_events)
        assert lr_events(warmup_first + warmup_second) == lr_events(direct_events)
        assert len(lr_events(direct_events)) == 6
        assert lr_events(direct_events)[0] == (1, 3e-4)
        assert lr_events(direct_events)[1] == (2, 6e-4)
        assert lr_events(direct_events)[-1] == (6, 0)
        for event in direct_events:
            if event['event'] == 'validation':
                assert 'learning_rate' in event
        with (root / 'direct/metrics.csv').open(newline='') as handle:
            rows = list(csv.DictReader(handle))
        assert rows and all(row['learning_rate'] != '' for row in rows)
        lineage = json.loads((root / 'direct/lineage.json').read_text())
        assert lineage['initialization'] == 'random_shared_snapshot'
        assert not lineage['inherited_optimizer'] and not lineage['inherited_rng']
        assert lineage.get('parent_step', 0) == lineage.get('parent_epoch', 0) == 0
        try:
            run(root / 'resumed', 6, root / 'resumed/last.pt', epochs=4)
        except ValueError as error:
            assert 'epochs' in str(error)
        else:
            raise AssertionError('A changed cosine horizon was accepted during resume')
        trained = root / 'trained.pt'
        torch.save(dict(model=MockBaseline().state_dict(), step=1, epoch=0), trained)
        loader = module.warmstart if dynamic else module.load_fresh_initialization
        try:
            loader(MockDynamic() if dynamic else MockBaseline(), trained)
        except ValueError as error:
            assert 'untrained' in str(error)
        else:
            raise AssertionError('A trained parent was accepted for fresh initialization')
    return dict(status='passed', synthetic_steps=6, warmup_steps=2,
                resume_after_steps=[1, 3], resumed_model_optimizer_scaler_rng_exact=True,
                resumed_lr_sequence_exact=True, optimizer_betas_verified=True,
                actual_learning_rate_in_events_and_csv=True, shared_untrained_init_verified=True,
                changed_total_epochs_rejected=True, trained_initialization_rejected=True,
                dynamic_count_ema_resume_exact=True if dynamic else 'not_applicable')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    baseline = load_runner('repro/train_celeba_paper200.py', 'baseline_paper200_checks')
    dynamic = load_runner('repro/train_intensity_celeba_paper200.py', 'dynamic_paper200_checks')
    report = dict(status='passed', scheduler=schedule_checks(), baseline=runner_checks(baseline, False),
        dynamic=runner_checks(dynamic, True),
        boundary='CPU only, synthetic images, mocked partition parser and models; no CUDA rendering or efficacy claim')
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
