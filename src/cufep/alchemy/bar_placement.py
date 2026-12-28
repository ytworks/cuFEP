"""Reallocate intervals with neighbouring BAR uncertainties before overlap refinement.

See Hui's GrandFEP, grandfep/mdrun/lambda_opt.py, _optimize_1step. cuFEP keeps
the candidate grid of each stage, skips redistribution if an error is undefined
or zero, and always applies the usual overlap criterion to the resulting grid.
"""
from __future__ import annotations

import numpy as np


def _errors(energies, windows):
    from cufep.analysis.mbar import _pymbar, bar_between_neighbours

    utils = _pymbar()[0].utils

    for i, (a, b) in enumerate(zip(windows, windows[1:])):
        x, y = energies[i:i + 2]
        data = np.concatenate((x[:, [a, b]], y[:, [a, b]])).T
        try:
            if not np.isfinite(data).all():
                yield None
                continue
            _, error = bar_between_neighbours(data, np.array([len(x), len(y)]))
        except (ValueError, ArithmeticError, RuntimeError, utils.BoundsError, utils.ConvergenceError,
                utils.ParameterError):
            yield None
        else:
            yield error if np.isfinite(error) else None


def bar_placement(energies, windows):
    """Return candidate indices and a record of the measured BAR errors in kT."""
    errors = list(_errors(energies, windows))
    record = {"indices": list(map(int, windows)), "errors_kT": errors}
    if any(e is None or e <= 0 for e in errors):
        return windows, {**record, "status": "no usable ratio"}
    ratio = float(max(errors) / np.mean(errors))
    record["max_over_mean"] = ratio
    if ratio <= 1.4:
        return windows, {**record, "status": "balanced"}

    top = windows[-1]
    x = np.array(windows) / top
    widths = np.diff(x)
    weights = widths * (min(errors) / np.array(errors))
    shift = 0.8 * (np.cumsum(weights)[:-1] / weights.sum() - x[1:-1])
    relative = shift / np.where(shift > 0, widths[1:], widths[:-1])
    shift /= max(1.0, abs(shift).max() / 0.08, abs(relative).max() / 0.8)
    # Take the nearest grid point within the same displacement limits. A collision
    # cannot silently delete a window or change the budget of a later stage.
    new = np.rint((x[1:-1] + shift) * top).astype(int)
    delta = new - np.array(windows[1:-1])
    room = np.where(delta > 0, widths[1:], widths[:-1])
    cap = np.floor(np.minimum(0.08, 0.8 * room) * top + 1e-10).astype(int)
    proposed = [0, *(np.array(windows[1:-1]) + np.clip(delta, -cap, cap)).tolist(), top]
    if proposed == windows or np.any(np.diff(proposed) <= 0):
        return windows, {**record, "status": "grid limited"}
    return proposed, {**record, "status": "redistributed", "new_indices": proposed}
