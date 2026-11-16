#!/usr/bin/env python3
"""CPU checks for schedule endpoints and an actual AdamW checkpoint resume."""
from __future__ import annotations

import argparse
import copy
import io
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from repro.paper_schedule import WarmupCosineSchedule


def expect_invalid(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('Invalid schedule/configuration was accepted')


def tensor_tree_equal(left, right):
    import torch
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(tensor_tree_equal(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(tensor_tree_equal(a, b) for a, b in zip(left, right))
    return left == right


def optimizer_resume_check(split):
    import torch
    torch.set_num_threads(1)

    def setup():
        torch.manual_seed(44)
        model = torch.nn.Linear(3, 2, dtype=torch.float64)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01, betas=(.9, .95), weight_decay=.05)
        schedule = WarmupCosineSchedule(.01, 0., 1, 5, 5)
        return model, optimizer, schedule

    def updates(model, optimizer, schedule, start, stop):
        rates, losses = [], []
        for step in range(start, stop):
            rate = schedule.apply(optimizer, step)
            features = torch.randn(4, 3, dtype=torch.float64)
            target = torch.stack((features[:, 0] + features[:, 1], features[:, 2] - features[:, 0]), dim=1)
            optimizer.zero_grad(set_to_none=True)
            loss = (model(features) - target).square().mean()
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            optimizer.step()
            rates.append(rate)
            losses.append(float(loss))
        return rates, losses

    reference, reference_opt, reference_schedule = setup()
    initial = copy.deepcopy(reference.state_dict())
    reference_history = updates(reference, reference_opt, reference_schedule, 0, 25)

    model, optimizer, schedule = setup()
    prefix = updates(model, optimizer, schedule, 0, split)
    memory = io.BytesIO()
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                    schedule=schedule.state_dict(split), step=split, rng=torch.get_rng_state()), memory)
    memory.seek(0)
    checkpoint = torch.load(memory, map_location='cpu', weights_only=False)
    resumed, resumed_opt, resumed_schedule = setup()
    resumed.load_state_dict(checkpoint['model'])
    resumed_opt.load_state_dict(checkpoint['optimizer'])
    resumed_schedule.validate_state(checkpoint['schedule'], checkpoint['step'])
    torch.set_rng_state(checkpoint['rng'])
    suffix = updates(resumed, resumed_opt, resumed_schedule, split, 25)
    resumed_history = tuple(a + b for a, b in zip(prefix, suffix))
    assert resumed_history == reference_history
    assert tensor_tree_equal(resumed.state_dict(), reference.state_dict())
    assert tensor_tree_equal(resumed_opt.state_dict(), reference_opt.state_dict())
    assert not tensor_tree_equal(initial, resumed.state_dict())
    assert resumed_history[0][-1] == 0.
    return dict(split_step=split, exact_parameters=True, exact_optimizer_state=True,
                exact_losses=True, exact_learning_rates=True, rng_restored=True)


def run_checks():
    schedule = WarmupCosineSchedule(1e-4, 0., 20, 200, 5087)
    assert schedule.total_steps == 1017400
    assert schedule.warmup_steps == 101740
    assert schedule.lr_for_step(0) == 1e-4 / 101740
    assert math.isclose(schedule.lr_for_step(101739), 1e-4, rel_tol=0, abs_tol=1e-19)
    assert math.isclose(schedule.lr_for_step(559569), 5e-5, rel_tol=0, abs_tol=1e-19)
    assert schedule.lr_for_step(1017399) == 0.
    assert schedule.lr_for_step(1017400) == schedule.lr_for_step(1017401) == 0.
    previous = -1.
    for step in range(schedule.warmup_steps):
        current = schedule.lr_for_step(step)
        assert previous < current <= schedule.peak_lr + 1e-19
        previous = current
    for step in range(schedule.warmup_steps, schedule.total_steps):
        current = schedule.lr_for_step(step)
        assert 0 <= current <= previous
        previous = current

    # Independent closed-form reference points with a nonzero minimum.
    small = WarmupCosineSchedule(.12, .02, 3, 7, 2)
    assert small.lr_for_step(0) == .02
    assert math.isclose(small.lr_for_step(5), .12, rel_tol=0, abs_tol=1e-15)
    assert math.isclose(small.lr_for_step(7), .02 + .05 * (1 + math.sqrt(.5)), abs_tol=1e-15)
    assert math.isclose(small.lr_for_step(9), .07, abs_tol=1e-15)
    assert small.lr_for_step(13) == .02
    no_warmup = WarmupCosineSchedule(.1, 0., 0, 1, 1)
    assert no_warmup.lr_for_step(0) == 0.

    valid = dict(peak_lr=1e-4, min_lr=0., warmup_epochs=20, total_epochs=200, steps_per_epoch=5087)
    invalid = [dict(peak_lr=0), dict(peak_lr=-1), dict(peak_lr=float('nan')),
               dict(min_lr=-1), dict(min_lr=.1), dict(min_lr=float('inf')),
               dict(warmup_epochs=-1), dict(warmup_epochs=200), dict(warmup_epochs=float('inf')),
               dict(total_epochs=0), dict(total_epochs=1.5), dict(steps_per_epoch=0),
               dict(steps_per_epoch=1.5), dict(warmup_epochs=.0001)]
    for replacement in invalid:
        expect_invalid(lambda replacement=replacement: WarmupCosineSchedule(**(valid | replacement)))
    for step in (-1, .5):
        expect_invalid(lambda step=step: schedule.lr_for_step(step))
    state = schedule.state_dict(101740)
    schedule.validate_state(state, 101740)
    expect_invalid(lambda: schedule.validate_state(state, 101741))
    for key in ('peak_lr', 'next_lr', 'total_steps', 'warmup_steps'):
        altered = state | {key: state[key] + 1}
        expect_invalid(lambda altered=altered: schedule.validate_state(altered, 101740))
    expect_invalid(lambda: schedule.state_dict(schedule.total_steps + 1))
    expect_invalid(lambda: schedule.state_dict(-1))

    resume = [optimizer_resume_check(split) for split in (4, 5, 7)]
    return dict(status='passed', all_checks_passed=True, device='cpu',
                actual_recipe=dict(peak_lr=schedule.peak_lr, min_lr=schedule.min_lr,
                                   warmup_epochs=schedule.warmup_epochs, total_epochs=schedule.total_epochs,
                                   steps_per_epoch=schedule.steps_per_epoch, total_steps=schedule.total_steps),
                full_schedule_monotonicity_updates_checked=schedule.total_steps,
                first_update_lr=schedule.lr_for_step(0), peak_update_index=101739,
                final_update_lr=schedule.lr_for_step(schedule.total_steps - 1),
                invalid_configurations_rejected=len(invalid), resume_checks=resume,
                notes=['Warmup first actual update is peak/warmup_steps, not exactly zero.',
                       'The last warmup update reaches peak; the final training update reaches min_lr.',
                       'Resume tests use real CPU autograd/AdamW and checkpoint serialization with stochastic inputs.'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--outdir', type=Path, default=Path('/projects/xts0030/public/cxx/gaussian_mae/experiments/paper_recipe_200ep_20261107'))
    args = parser.parse_args()
    report = run_checks()
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / 'schedule_checks.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
