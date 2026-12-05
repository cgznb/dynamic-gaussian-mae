"""Step-based linear warmup + cosine decay schedule for Paper-Exact v2 ImageNet GMAE."""
from __future__ import annotations

import math


class WarmupCosineSchedule:
    def __init__(
        self,
        peak_lr: float,
        min_lr: float,
        warmup_epochs: float,
        total_epochs: int,
        steps_per_epoch: int,
    ):
        if not all(math.isfinite(float(x)) for x in (peak_lr, min_lr, warmup_epochs)):
            raise ValueError("Learning-rate settings must be finite")
        if not 0.0 <= min_lr <= peak_lr or peak_lr <= 0.0:
            raise ValueError("Require 0 <= min_lr <= peak_lr and peak_lr > 0")
        if int(total_epochs) != total_epochs or total_epochs < 1:
            raise ValueError("total_epochs must be a positive integer")
        if int(steps_per_epoch) != steps_per_epoch or steps_per_epoch < 1:
            raise ValueError("steps_per_epoch must be a positive integer")
        if not 0.0 <= warmup_epochs < total_epochs:
            raise ValueError("Require 0 <= warmup_epochs < total_epochs")

        self.peak_lr = float(peak_lr)
        self.min_lr = float(min_lr)
        self.warmup_epochs = float(warmup_epochs)
        self.total_epochs = int(total_epochs)
        self.steps_per_epoch = int(steps_per_epoch)
        self.total_steps = self.total_epochs * self.steps_per_epoch
        self.warmup_steps = int(round(self.warmup_epochs * self.steps_per_epoch))

    def lr_for_step(self, completed_steps: int) -> float:
        if int(completed_steps) != completed_steps or completed_steps < 0:
            raise ValueError("completed_steps must be a nonnegative integer")
        step = int(completed_steps)
        if step >= self.total_steps:
            return self.min_lr
        if self.warmup_steps > 0 and step < self.warmup_steps:
            return self.peak_lr * (step + 1) / self.warmup_steps
        denom = max(1, self.total_steps - self.warmup_steps)
        fraction = (step - self.warmup_steps + 1) / denom
        return self.min_lr + 0.5 * (self.peak_lr - self.min_lr) * (
            1.0 + math.cos(math.pi * min(1.0, fraction))
        )

    def apply(self, optimizer, completed_steps: int) -> float:
        rate = self.lr_for_step(completed_steps)
        for group in optimizer.param_groups:
            lr_scale = float(group.get("lr_scale", 1.0))
            group["lr"] = rate * lr_scale
        return rate

    def state_dict(self, completed_steps: int) -> dict:
        if not 0 <= completed_steps <= self.total_steps:
            raise ValueError("Schedule state is outside its planned training range")
        return dict(
            format_version=1,
            kind="linear_warmup_cosine",
            peak_lr=self.peak_lr,
            min_lr=self.min_lr,
            warmup_epochs=self.warmup_epochs,
            total_epochs=self.total_epochs,
            steps_per_epoch=self.steps_per_epoch,
            total_steps=self.total_steps,
            warmup_steps=self.warmup_steps,
            completed_steps=int(completed_steps),
            next_lr=self.lr_for_step(completed_steps),
        )

    def validate_state(self, state: dict, completed_steps: int) -> None:
        expected = self.state_dict(completed_steps)
        if state != expected:
            differing = sorted(
                key for key in set(state) | set(expected) if state.get(key) != expected.get(key)
            )
            raise ValueError(f"Learning-rate schedule resume mismatch: {differing}")
