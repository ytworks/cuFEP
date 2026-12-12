"""How far the six coordinates of the restraint between groups are from their centres, lambda window by lambda
window (issue #34, work 3B).

A complex leg with the restraint of ``restraints.type: lddm`` records, in every iteration and for the
configuration sampled in every lambda window, the six coordinates of that restraint: the row ``restraint`` of
its samples (iterations x lambda windows x 6), measured from the same six groups and in the same cell as the
force measures them (:func:`cufep.alchemy.lddm.coordinates_in_cell`). The order of the coordinates and their
units are those of :data:`cufep.alchemy.lddm.SPRINGS` and :data:`cufep.alchemy.lddm.UNITS`, and the samples say
them (the attribute ``restraint_coordinates``). A row is of an iteration (the row of ``u`` and ``states``), a
column of a lambda window in the order of the states of the leg (the order of ``schedule.yaml``), and the replica
that was there is the one whose entry of ``states`` in that row is the window.

The centres ``q0`` of the springs are stored with the restraint (``restraint.json``). The numbers here, per
lambda window, are of the difference q - q0 over the iterations of the production:

* the difference of the distance (nm) and of the two angles (rad) is the plain one; that of each of the three
  dihedral angles is atan2(sin d, cos d) of d = phi - phi0 (rad, in (-pi, pi]): they are angles on the circle;
* ``mean`` is the arithmetic mean of these differences and ``spread`` their standard deviation, over the
  iterations that record the window (``iterations``; they are correlated).

Issue #34 names the difference, its mean and its spread; that the mean of a dihedral angle is the mean of the
differences so wrapped, and the spread the standard deviation of the same numbers, is cuFEP's own reading. None
of the numbers is a verdict.
"""
from __future__ import annotations

import numpy as np

from cufep.alchemy.lddm import SPRINGS, UNITS

#: which of the six coordinates are angles on the whole circle
PERIODIC = np.array([periodic for _name, periodic in SPRINGS])
#: why a lambda window of samples written before the record has no numbers
NOT_STORED = ("the samples were written before the coordinates of every lambda window were recorded, and hold "
              "configurations of the coupled window alone")


def _on_the_circle(periodic) -> np.ndarray:
    """Which of the six coordinates are angles on the whole circle: ``periodic`` (six flags, of the scheme of the
    coordinates: :func:`cufep.alchemy.lddm.coordinate_record`), or those of the centres of groups."""
    return PERIODIC if periodic is None else np.asarray(periodic, dtype=bool)


def differences(values, centres, periodic=None) -> np.ndarray:
    """q - q0 for coordinates of shape (..., 6) and the six centres (module docstring): the angles on the whole
    circle (``periodic``; None: the three dihedral angles of the centres of groups) by atan2(sin d, cos d)."""
    circle = _on_the_circle(periodic)
    d = np.asarray(values, dtype=float) - np.asarray(centres, dtype=float)
    d[..., circle] = np.arctan2(np.sin(d[..., circle]), np.cos(d[..., circle]))
    return d


def window_numbers(values, centres, periodic=None) -> dict:
    """The numbers of one lambda window from its coordinates (iterations x 6; a row of NaN is an iteration that
    does not record them): how many ``iterations`` do, and the ``mean`` and the ``spread`` of q - q0 over them
    (lists of six; None without an iteration)."""
    values = np.asarray(values, dtype=float).reshape(-1, len(SPRINGS))
    d = differences(values[np.isfinite(values).all(axis=1)], centres, periodic)
    if not len(d):
        return {"iterations": 0, "mean": None, "spread": None}
    return {"iterations": int(len(d)), "mean": [float(x) for x in d.mean(axis=0)],
            "spread": [float(x) for x in d.std(axis=0)]}


def drift(values, centres, source: str, missing: dict[int, str] | None = None, named: dict | None = None) -> dict:
    """The record of the drift of a leg (what its result holds as ``restraint_drift``) from the coordinates by
    lambda window (iterations x lambda windows x 6; NaN where they are not recorded) and the six centres.
    ``source`` says where the coordinates come from; ``missing`` gives, by lambda window, why a window that has
    no numbers has none (a window without numbers and without an entry there says that no iteration of the
    production records it). ``named``: the names, units and periodic flags of the coordinates of another scheme
    than the centres of groups (:func:`cufep.alchemy.lddm.coordinate_record`)."""
    values = np.asarray(values, dtype=float)
    names = [name for name, _periodic in SPRINGS] if named is None else list(named["coordinates"])
    units = list(UNITS) if named is None else list(named["units"])
    periodic = None if named is None else named["periodic"]
    windows = []
    for k in range(values.shape[1]):
        numbers = window_numbers(values[:, k], centres, periodic)
        if not numbers["iterations"]:
            numbers["missing"] = (missing or {}).get(k, "no iteration of the production records the coordinates of "
                                                        "this lambda window")
        windows.append({"window": k, **numbers})
    return {"coordinates": names, "units": units, "periodic": [bool(p) for p in _on_the_circle(periodic)],
            "centres": [float(x) for x in centres],
            "difference": "q - q0; of the angles on the whole circle atan2(sin d, cos d) of d = phi - phi0",
            "mean_and_spread": "arithmetic mean and standard deviation of the difference over the iterations",
            "from": source, "windows": windows}


def difference_of_runs(normal: dict, reverse: dict) -> dict:
    """The mean of q - q0 of a run started from the decoupled end minus that of a run started as always, lambda
    window by lambda window, from the records of the two legs (:func:`drift`): per window the ``difference`` (six
    numbers, the dihedral angles on the circle again), or why there is none. The windows of the two runs are
    compared by their order: runs with other numbers of windows have no difference. ``same_centres`` says
    whether the two restraints have the same centres (a difference of drifts from two centres also holds the
    difference of the centres)."""
    a, b = normal["windows"], reverse["windows"]
    if len(a) != len(b):
        return {"missing": f"the two runs have other numbers of lambda windows ({len(a)} and {len(b)})"}
    windows = []
    for one, other in zip(a, b, strict=True):
        if one["mean"] is None or other["mean"] is None:
            lacking = one if one["mean"] is None else other
            windows.append({"window": one["window"], "difference": None, "missing": lacking.get("missing")})
            continue
        circle = _on_the_circle(normal.get("periodic"))
        d = np.asarray(other["mean"], dtype=float) - np.asarray(one["mean"], dtype=float)
        d[circle] = np.arctan2(np.sin(d[circle]), np.cos(d[circle]))
        windows.append({"window": one["window"], "difference": [float(x) for x in d]})
    return {"coordinates": list(normal["coordinates"]), "units": list(normal["units"]),
            "same_centres": bool(np.allclose(normal["centres"], reverse["centres"], rtol=0.0, atol=1e-12)),
            "windows": windows}
