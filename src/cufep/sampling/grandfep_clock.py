"""Hui and de Groot, doi:10.1021/acs.jctc.6c00593, sections 2.1–2.2.

Water proposals replace exchanges in some 0.8 ps slots. The sampling and
checkpoint grid remains independent of this clock. All times below count
steps of ordinary MD, excluding the time spent switching waters.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from math import gcd

import numpy as np

SLOT_STEPS = 200  # at 4 fs


def check_clock(spec) -> None:
    """The last fragment before a sample can be shorter than an exchange slot."""
    if spec.timestep_fs != 4:
        raise ValueError("The GrandFEP water protocol requires 4 fs MD")
    steps = spec.steps_per_iteration
    if steps <= 0 or spec.grandfep_equilibration_steps < 0 or spec.grandfep_equilibration_steps % steps:
        raise ValueError("The GrandFEP equilibration boundary must fall on a full sample")
    if spec.grandfep_equilibration_steps % SLOT_STEPS:
        raise ValueError("The GrandFEP equilibration boundary must fall on a full 200-step water slot")
    spec.check_segment(gcd(steps, SLOT_STEPS), "the shortest MD segment between exchanges and samples")


@dataclass(frozen=True)
class Segment:
    """Advance replicas up to an exchange, a sample or both. At most one water move lies in this interval."""

    steps: int
    equilibration: bool
    water_at: int | None           # steps from the start of this segment to the water attempt
    exchange: int | None           # zero-based exchange sweep number (water slots don't count)
    sample: bool


def segments(iteration: int, steps_per_iteration: int, equilibration_steps: int, gc: bool) -> Iterator[Segment]:
    """Reconstruct the absolute schedule even when resuming midway through a water interval."""
    start = iteration * steps_per_iteration
    end = start + steps_per_iteration
    equilibration = start < equilibration_steps
    eq_period = 4 if gc else 2
    if equilibration:
        origin, period, previous = 0, eq_period, 0
    else:
        # Each phase starts its own water clock. Keep the even/odd RE sweeps alternating.
        slots = equilibration_steps // SLOT_STEPS
        origin, period, previous = equilibration_steps, 32, slots - (slots + eq_period - 1) // eq_period
    water_at = None
    for slot in range((start - origin) // SLOT_STEPS + 1, (end - origin) // SLOT_STEPS + 1):
        stop = origin + slot * SLOT_STEPS
        if (slot - 1) % period == 0:
            water_at = stop - start
        else:
            sweep = previous + slot - (slot + period - 1) // period - 1
            yield Segment(stop - start, equilibration, water_at, sweep, stop == end)
            start = stop
            water_at = None
    if start < end:
        yield Segment(end - start, equilibration, water_at, None, True)


def exchange_neighbours(energies, states, sweep, seed, swaps):
    """One disjoint even/odd Metropolis sweep. Pair neighbours in lambda order, not replica order."""
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, sweep, 0x5EED])
    replicas = np.argsort(states)
    new = states.copy()
    for a in range(sweep % 2, len(states) - 1, 2):
        b = a + 1
        i, j = replicas[a], replicas[b]
        log_ratio = energies[i, a] + energies[j, b] - energies[i, b] - energies[j, a]
        swaps[a, 0] += 1
        if log_ratio >= 0 or rng.random() < np.exp(log_ratio):
            new[i], new[j] = b, a
            swaps[a, 1] += 1
    return new
