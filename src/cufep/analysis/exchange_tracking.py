"""Where the ligand of each replica turned, and whether a turn reached the coupled window (issue #34, work 2B).

A leg that records the torsions of the ligand (``sampling.record_torsions``) holds, per iteration and lambda
window, the torsion angle about every rotatable bond in the configuration sampled there, and the window every
replica was in. A replica is one continuous trajectory: an exchange swaps the windows of two replicas, not their
coordinates. The angles of one replica, taken along the iterations, are therefore those of one ligand, and a turn
seen there is a turn of the molecule; a change of the angle in a window between two iterations may only be
another replica that came into the window, and is not counted here.

The key that follows a structure is the replica: the column of ``states`` in the samples, the same in every
row of a leg, whatever worker runs it and however often the leg is resumed. Every row of such a leg holds, by
replica, the state before the exchange (``states``, in which the configuration was sampled) and after it
(``states_after``), the cell of the configuration (``box``) and the worker that ran it (``workers``), and by
state the angles (``site``; :data:`cufep.sampling.storage.RECORD_ROWS`). The workers are no key of a structure:
which replicas a worker runs changes when the workers of a leg change, when one is restarted and when the leg
is resumed (:func:`worker_changes` tells where).

The numbers (per torsion; none of them is a verdict):

* ``crossings``: how often a replica went from one well of the torsion to another, in all and by the lambda
  window the replica was in when it arrived in the new well;
* ``arrivals``: of the crossings made in another window than the coupled one, how many were carried to the
  coupled window: the replica was in the coupled window afterwards, before it left the new well again;
* ``occupancy``: the share of each well in the coupled window, with the number of iterations and the number of
  independent ones among them (the statistical inefficiency of the well, pymbar's).

Wells: cuFEP's own rules of construction
    Issue #34 asks for wells whose borders are set from a preliminary trajectory and then kept. The rule:
    the angles are taken on the circle of the torsion (a whole turn divided by the number of times the
    torsion turns into itself, :func:`cufep.alchemy.representative.torsion_symmetries`); their histogram of
    ``BINS`` bins is smoothed around the circle by a running mean of three bins (weights ``SMOOTH``); a well
    is a maximum of it that reaches ``FLOOR`` of the highest one, with a valley on both sides: two maxima
    between which the histogram does not fall below ``VALLEY`` of the lower one are one well. The border
    between two neighbouring wells is the lowest bin between them. A torsion with one maximum has one well
    and no crossing.

    A configuration belongs to a well once it is in its core, the middle half of the well between its centre
    and each border, and stays there until it is in the core of another well: an angle that wanders over a
    border and back is no crossing.
"""
from __future__ import annotations

import numpy as np

#: bins of the histogram of a torsion on its circle
BINS = 36
#: the weights of the running mean around the circle: the bin before, the bin, the bin after
SMOOTH = (0.25, 0.5, 0.25)
#: a maximum is a well if it reaches this share of the highest one
FLOOR = 0.1
#: two neighbouring maxima are two wells if the lowest bin between them (both ways round the circle) is below
#: this share of the lower maximum; else they are one well
VALLEY = 0.5
#: the core of a well: within this share of the way from its centre to a border
CORE = 0.5


def replica_series(by_state: np.ndarray, states: np.ndarray) -> np.ndarray:
    """What every replica recorded, along the iterations: (iterations, replicas, ...) from the record by lambda
    window (iterations, windows, ...) and the window every replica was in (iterations, replicas)."""
    by_state, states = np.asarray(by_state), np.asarray(states, dtype=int)
    return by_state[np.arange(by_state.shape[0])[:, None], states]


def worker_changes(workers) -> list[dict]:
    """Where the replicas of a leg were given to other workers, from the worker of every replica in every row
    (``workers`` of the samples: rows x replicas x [start of the leg, number of the worker in that start]; -1: a
    row that does not record it). One entry per row in which a replica has another worker than in the row
    before it: the ``row``, the number of ``replicas`` that changed, and the ``start`` of the leg the row is of
    (a larger one than before: the leg was resumed there). A row next to one that is not recorded tells
    nothing and gives no entry."""
    w = np.asarray(workers, dtype=int)
    if w.ndim != 3 or w.shape[0] < 2:
        return []
    known = (w >= 0).all(axis=(1, 2))
    moved = (w[1:] != w[:-1]).any(axis=2) & (known[1:] & known[:-1])[:, None]
    return [{"row": int(t) + 1, "replicas": int(moved[t].sum()), "start": int(w[t + 1, 0, 0]),
             "resumed": bool(w[t + 1, 0, 0] != w[t, 0, 0])} for t in np.flatnonzero(moved.any(axis=1))]


def record_of_replicas(samples: dict) -> dict | None:
    """What the rows of the samples of a leg hold of every replica besides its angles (module docstring), in
    numbers: the ``rows`` of the samples, how many of them record the cell, the worker and the states before and
    after the exchange of every replica (``rows_recorded``; the rows of a part of the samples written before
    these were recorded do not), and where replicas were given to other workers (:func:`worker_changes`; rows
    of the samples). None for samples of which no row records them."""
    if any(name not in samples for name in ("box", "workers", "states_after")):
        return None
    workers = np.asarray(samples["workers"], dtype=int)
    recorded = ((workers >= 0).all(axis=(1, 2)) & (np.asarray(samples["states_after"]) >= 0).all(axis=1)
                & np.isfinite(np.asarray(samples["box"], dtype=float)).all(axis=(1, 2, 3)))
    return {"key": "replica", "rows": int(len(workers)), "rows_recorded": int(recorded.sum()),
            "worker_changes": worker_changes(workers)}


def _period(symmetry: int) -> float:
    return 2.0 * np.pi / max(1, int(symmetry))


def find_wells(angles, symmetry: int = 1) -> dict:
    """The wells of a torsion from angles of a preliminary trajectory (rad; module docstring): the circle of the
    torsion (``period``, rad), the centres of the wells and the borders between them, in ascending order on that
    circle. No angles: no well."""
    period = _period(symmetry)
    x = np.mod(np.asarray(angles, dtype=float).ravel(), period)
    x = x[np.isfinite(x)]
    wells = {"symmetry": int(symmetry), "period": period, "centres": [], "borders": []}
    if not len(x):
        return wells
    counts = np.histogram(x, bins=BINS, range=(0.0, period))[0].astype(float)
    smooth = sum(weight * np.roll(counts, shift) for shift, weight in zip((-1, 0, 1), SMOOTH, strict=True))
    left, right = np.roll(smooth, 1), np.roll(smooth, -1)
    # (a maximum is higher than the bin before it and not lower than the one after: two bins side by side are
    # never both one)
    peaks = [int(i) for i in np.flatnonzero((smooth > left) & (smooth >= right) & (smooth >= FLOOR * smooth.max()))]
    if not peaks:                                         # a flat histogram: one well, the whole circle
        peaks = [int(np.argmax(smooth))]

    def lowest_between(a: int, b: int) -> int:
        between = np.arange(a + 1, b if b > a else b + BINS) % BINS
        return int(between[np.argmin(smooth[between])])

    # two maxima with no valley between them are one well: the lower of the two goes, the shallowest pair first
    while len(peaks) > 1:
        pairs = list(zip(peaks, peaks[1:] + peaks[:1], strict=True))
        depth = [smooth[lowest_between(a, b)] / min(smooth[a], smooth[b]) for a, b in pairs]
        shallowest = int(np.argmax(depth))
        if depth[shallowest] < VALLEY:
            break
        a, b = pairs[shallowest]
        peaks.remove(a if smooth[a] < smooth[b] else b)
    width = period / BINS
    wells["centres"] = [(i + 0.5) * width for i in peaks]
    if len(peaks) > 1:
        wells["borders"] = sorted((lowest_between(a, b) + 0.5) * width
                                  for a, b in zip(peaks, peaks[1:] + peaks[:1], strict=True))
    return wells


def _circular(a, b, period: float):
    """The distance between two angles on a circle of length ``period``."""
    d = np.abs(np.mod(a - b, period))
    return np.minimum(d, period - d)


def wells_of_angles(angles, wells: dict) -> np.ndarray:
    """The well of every angle of one trajectory (the first axis is time; module docstring: a configuration is
    of a well from the time it is in its core until it is in the core of another one). Integers, the index of
    ``wells["centres"]``; all zero for a torsion with one well, -1 for one with none."""
    x = np.asarray(angles, dtype=float)
    centres, borders, period = np.asarray(wells["centres"]), np.asarray(wells["borders"]), float(wells["period"])
    if len(centres) <= 1:
        return np.full(x.shape, len(centres) - 1, dtype=int)
    x = np.mod(x, period)
    # the sector of the circle between two borders, and the well whose centre lies in each
    sector = np.searchsorted(borders, x, side="right") % len(borders)
    well_of_sector = np.empty(len(borders), dtype=int)
    well_of_sector[np.searchsorted(borders, centres, side="right") % len(borders)] = np.arange(len(centres))
    own = well_of_sector[sector]
    reach = np.array([CORE * _circular(c, borders, period).min() for c in centres])
    in_core = _circular(x, centres[own], period) <= reach[own]
    out = own.copy()
    for t in range(1, x.shape[0]):
        out[t] = np.where(in_core[t], own[t], out[t - 1])
    return out


def _independent(series: np.ndarray) -> float:
    """The number of independent samples of a series (its length over its statistical inefficiency); its length
    for a series that does not change."""
    series = np.asarray(series, dtype=float)
    if len(series) < 3 or np.all(series == series[0]):
        return float(len(series))
    from pymbar import timeseries

    return float(len(series) / timeseries.statistical_inefficiency(series))


def track(angles: np.ndarray, states: np.ndarray, wells: dict, coupled: int = 0) -> dict:
    """The numbers of one torsion (module docstring) from its angle in every replica along the iterations
    (iterations, replicas; :func:`replica_series`), the window every replica was in, and the wells of the
    torsion (:func:`find_wells`). ``coupled`` is the coupled window."""
    angles, states = np.asarray(angles, dtype=float), np.asarray(states, dtype=int)
    n_iterations, n_replicas = states.shape
    n_states = int(states.max()) + 1 if states.size else 0
    well = wells_of_angles(angles, wells)
    by_state = np.zeros(n_states, dtype=int)
    crossings = arrivals = elsewhere = 0
    turned = 0
    for r in range(n_replicas):
        moves = np.flatnonzero(well[1:, r] != well[:-1, r]) + 1
        turned += bool(len(moves))
        for n, t in enumerate(moves):
            crossings += 1
            by_state[states[t, r]] += 1
            if states[t, r] == coupled:
                continue
            elsewhere += 1
            until = moves[n + 1] if n + 1 < len(moves) else n_iterations
            arrivals += bool(np.any(states[t:until, r] == coupled))
    at_coupled = well[np.arange(n_iterations), np.argmax(states == coupled, axis=1)] if n_iterations else np.array([])
    n_wells = len(wells["centres"])
    shares = [float(np.mean(at_coupled == w)) for w in range(n_wells)] if n_iterations else []
    most = int(np.argmax(shares)) if shares else None
    return {"wells": n_wells, "crossings": int(crossings), "crossings_by_window": [int(v) for v in by_state],
            "crossings_outside_the_coupled_window": int(elsewhere), "arrivals": int(arrivals),
            "replicas_that_crossed": int(turned),
            "occupancy": {"shares": shares, "iterations": int(n_iterations),
                          "independent": None if most is None else _independent(at_coupled == most)}}


def torsion_angles(frames_nm, frame_atoms, quads, boxes_nm) -> np.ndarray:
    """(frames, torsions): the torsion angles (rad) of frames that hold the atoms ``frame_atoms`` of the System
    (frames x frame atoms x 3) in their cells (``boxes_nm``: frames x 3 x 3, or one cell of all frames);
    ``quads`` are the four atoms of the System of every torsion. The angles are those a leg records, by the same
    function (:func:`cufep.sampling.site.torsions_in_cell`): the three bonds of a torsion joined by the minimum
    image of the cell of the frame, in whatever periodic image each atom is written, and the same sign."""
    from cufep.sampling.site import torsions_in_cell

    frames = np.asarray(frames_nm, dtype=float)
    where = {int(a): i for i, a in enumerate(np.asarray(frame_atoms, dtype=int))}
    if not len(quads) or not frames.shape[0]:
        return np.zeros((frames.shape[0], len(quads)))
    q = np.array([[where[int(a)] for a in quad] for quad in quads], dtype=int)
    boxes = np.broadcast_to(np.asarray(boxes_nm, dtype=float), (frames.shape[0], 3, 3))
    return np.stack([torsions_in_cell(frame, box, q) for frame, box in zip(frames, boxes, strict=True)])


def track_torsions(site_by_state: np.ndarray, states: np.ndarray, wells: list[dict], coupled: int = 0) -> list[dict]:
    """:func:`track` for every torsion a leg recorded: ``site_by_state`` (iterations, lambda windows, torsions)
    holds the angle of the configuration sampled in each window, ``states`` the window of every replica."""
    states = np.asarray(states, dtype=int)
    by_replica = replica_series(np.asarray(site_by_state, dtype=float), states)
    return [track(by_replica[:, :, t], states, wells[t], coupled) for t in range(by_replica.shape[2])]
