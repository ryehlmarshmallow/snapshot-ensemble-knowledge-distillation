"""Learning-rate schedules used in the experiments.

Snapshot Ensembling updates the learning rate at every mini-batch iteration
(Huang et al., 2017, Eq. 2), so all schedules here are indexed by the global
iteration rather than by the epoch.
"""

from __future__ import annotations

import bisect
import math


def cycle_epoch_bounds(epochs: int, cycles: int) -> list[int]:
    """Split ``epochs`` into ``cycles`` nearly equal integer-length cycles.

    Returns ``cycles + 1`` cumulative boundaries starting at 0.  Any remainder
    is distributed over the earliest cycles, which keeps every cycle within one
    epoch of the nominal length ``epochs / cycles``.
    """
    if cycles < 1:
        raise ValueError("cycles must be >= 1")
    base, remainder = divmod(epochs, cycles)
    if base == 0:
        raise ValueError(f"cannot split {epochs} epochs into {cycles} non-empty cycles")
    lengths = [base + (1 if index < remainder else 0) for index in range(cycles)]
    bounds = [0]
    for length in lengths:
        bounds.append(bounds[-1] + length)
    return bounds


class CyclicCosine:
    """Iteration-level shifted cosine annealing with restarts (Eq. 2)."""

    def __init__(self, epochs: int, cycles: int, alpha0: float, steps_per_epoch: int) -> None:
        self.epochs = epochs
        self.cycles = cycles
        self.alpha0 = alpha0
        self.steps_per_epoch = steps_per_epoch
        self.bounds = cycle_epoch_bounds(epochs, cycles)
        self.total_steps = epochs * steps_per_epoch

    def lr(self, step: int) -> float:
        epoch = min(step // self.steps_per_epoch, self.epochs - 1)
        cycle = bisect.bisect_right(self.bounds, epoch) - 1
        cycle = min(cycle, self.cycles - 1)
        start_epoch = self.bounds[cycle]
        end_epoch = self.bounds[cycle + 1]
        cycle_steps = (end_epoch - start_epoch) * self.steps_per_epoch
        local_step = step - start_epoch * self.steps_per_epoch
        return 0.5 * self.alpha0 * (1.0 + math.cos(math.pi * local_step / cycle_steps))


class StepDecay:
    """Standard schedule: alpha0, then x0.1 at 50% and 75% of training."""

    def __init__(self, total_steps: int, alpha0: float, drops: tuple[float, ...] = (0.5, 0.75)) -> None:
        self.total_steps = total_steps
        self.alpha0 = alpha0
        self.drops = drops

    def lr(self, step: int) -> float:
        progress = step / max(1, self.total_steps)
        decay = sum(progress >= threshold for threshold in self.drops)
        return self.alpha0 * (0.1**decay)


class Constant:
    def __init__(self, alpha0: float) -> None:
        self.alpha0 = alpha0

    def lr(self, step: int) -> float:
        return self.alpha0


def lr_at(step: int, schedule: CyclicCosine | StepDecay | Constant) -> float:
    return schedule.lr(step)
