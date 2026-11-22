"""Serializable minimization patience measured in completed epochs.

Call ``observe`` exactly once at each epoch boundary with the minimum of the
validation metrics collected during that epoch. Step-zero validation may set
``initial_best`` but never consumes an epoch of patience.
"""
from __future__ import annotations

import math


class EpochEarlyStopping:
    def __init__(self, patience, min_delta=0.0, *, initial_best=None, state=None):
        if isinstance(patience, bool) or not isinstance(patience, int) or patience < 0:
            raise ValueError("Early-stop patience must be a nonnegative integer")
        if not math.isfinite(float(min_delta)) or min_delta < 0:
            raise ValueError("Early-stop min_delta must be finite and nonnegative")
        self.patience = patience
        self.min_delta = float(min_delta)
        self.best = math.inf if initial_best is None else float(initial_best)
        if initial_best is not None and not math.isfinite(self.best):
            raise ValueError("Initial early-stop metric must be finite")
        self.bad_epochs = 0
        self.best_epoch = self.last_epoch = None
        if state is not None:
            if (not isinstance(state, dict) or state.get("format_version") != 1 or
                    state.get("patience") != patience or state.get("min_delta") != self.min_delta):
                raise ValueError("Early-stop resume policy mismatch")
            self.best = math.inf if state["best"] is None else float(state["best"])
            self.bad_epochs = state["bad_epochs"]
            self.best_epoch, self.last_epoch = state["best_epoch"], state["last_epoch"]
            if (isinstance(self.bad_epochs, bool) or not isinstance(self.bad_epochs, int) or
                    self.bad_epochs < 0 or (state["best"] is not None and not math.isfinite(self.best))):
                raise ValueError("Malformed early-stop state")
            for name in ("best_epoch", "last_epoch"):
                value = getattr(self, name)
                if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
                    raise ValueError("Malformed early-stop epoch")
            if self.best_epoch is not None and (self.last_epoch is None or self.best_epoch > self.last_epoch):
                raise ValueError("Early-stop best epoch exceeds last observed epoch")
            if self.last_epoch is None and self.bad_epochs:
                raise ValueError("Early-stop bad epochs require an observed epoch")

    @property
    def should_stop(self):
        return bool(self.patience and self.bad_epochs >= self.patience)

    def observe(self, metric, epoch):
        if self.should_stop:
            raise ValueError("Cannot observe another epoch after early stopping")
        if (isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1 or
                (self.last_epoch is not None and epoch <= self.last_epoch)):
            raise ValueError("Early-stop observations require increasing completed epochs")
        metric = float(metric)
        if not math.isfinite(metric):
            raise FloatingPointError("Early-stop validation metric must be finite")
        if metric < self.best - self.min_delta:
            self.best, self.best_epoch, self.bad_epochs = metric, epoch, 0
        else:
            self.bad_epochs += 1
        self.last_epoch = epoch
        return self.should_stop

    def state_dict(self):
        return dict(format_version=1, patience=self.patience, min_delta=self.min_delta,
            best=self.best if math.isfinite(self.best) else None, bad_epochs=self.bad_epochs,
            best_epoch=self.best_epoch, last_epoch=self.last_epoch)
