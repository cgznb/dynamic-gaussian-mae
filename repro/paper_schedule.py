"""Explicit step-based warmup/cosine schedule used by the isolated 200-epoch runs.

The paper specifies twenty warmup epochs and cosine decay, but not the warmup
shape or batch scaling. We use linear warmup and an actual peak LR of 1e-4.
No dependency on torch is required to compute or validate the schedule.
"""
from __future__ import annotations

import math


class WarmupCosineSchedule:
    def __init__(self, peak_lr, min_lr, warmup_epochs, total_epochs, steps_per_epoch):
        if not all(math.isfinite(float(x)) for x in (peak_lr, min_lr, warmup_epochs)):
            raise ValueError('Learning-rate settings must be finite')
        if not 0 <= min_lr <= peak_lr or peak_lr <= 0:
            raise ValueError('Require 0 <= min_lr <= peak_lr and peak_lr > 0')
        if int(total_epochs) != total_epochs or total_epochs < 1:
            raise ValueError('total_epochs must be a positive integer')
        if int(steps_per_epoch) != steps_per_epoch or steps_per_epoch < 1:
            raise ValueError('steps_per_epoch must be a positive integer')
        if not 0 <= warmup_epochs < total_epochs:
            raise ValueError('Require 0 <= warmup_epochs < total_epochs')
        raw_warmup_steps = float(warmup_epochs) * steps_per_epoch
        if not math.isclose(raw_warmup_steps, round(raw_warmup_steps), abs_tol=1e-8):
            raise ValueError('warmup_epochs must correspond to an integer number of steps')
        self.peak_lr = float(peak_lr)
        self.min_lr = float(min_lr)
        self.warmup_epochs = float(warmup_epochs)
        self.total_epochs = int(total_epochs)
        self.steps_per_epoch = int(steps_per_epoch)
        self.total_steps = self.total_epochs * self.steps_per_epoch
        self.warmup_steps = int(round(raw_warmup_steps))

    def lr_for_step(self, completed_steps):
        """LR for the next update after ``completed_steps`` updates have run.

        Warmup update one uses peak/warmup_steps; its final update uses peak.
        The final scheduled training update uses min_lr. Values queried after
        training has finished remain at min_lr.
        """
        if int(completed_steps) != completed_steps or completed_steps < 0:
            raise ValueError('completed_steps must be a nonnegative integer')
        step = int(completed_steps)
        if step >= self.total_steps:
            return self.min_lr
        if step < self.warmup_steps:
            return self.peak_lr * (step + 1) / self.warmup_steps
        fraction = (step - self.warmup_steps + 1) / (self.total_steps - self.warmup_steps)
        return self.min_lr + .5 * (self.peak_lr - self.min_lr) * (1 + math.cos(math.pi * fraction))

    def apply(self, optimizer, completed_steps):
        rate = self.lr_for_step(completed_steps)
        for group in optimizer.param_groups:
            group['lr'] = rate
        return rate

    def state_dict(self, completed_steps):
        if not 0 <= completed_steps <= self.total_steps:
            raise ValueError('Schedule state is outside its planned training range')
        next_lr = self.lr_for_step(completed_steps)
        return dict(format_version=1, kind='linear_warmup_cosine',
                    peak_lr=self.peak_lr, min_lr=self.min_lr,
                    warmup_epochs=self.warmup_epochs, total_epochs=self.total_epochs,
                    steps_per_epoch=self.steps_per_epoch, total_steps=self.total_steps,
                    warmup_steps=self.warmup_steps, completed_steps=int(completed_steps),
                    next_lr=next_lr, update_index='zero_based_completed_steps',
                    warmup_shape='peak_lr * (completed_steps + 1) / warmup_steps',
                    cosine_shape='min_lr + 0.5*(peak_lr-min_lr)*(1+cos(pi*(completed_steps-warmup_steps+1)/(total_steps-warmup_steps)))')

    def validate_state(self, state, completed_steps):
        expected = self.state_dict(completed_steps)
        if state != expected:
            differing = sorted(key for key in set(state) | set(expected)
                               if state.get(key) != expected.get(key))
            raise ValueError(f'Learning-rate schedule resume mismatch: {differing}')
