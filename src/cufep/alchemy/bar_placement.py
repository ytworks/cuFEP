"""Reallocate intervals with neighbouring BAR uncertainties on a fixed candidate grid.

See Hui's GrandFEP, grandfep/mdrun/lambda_opt.py, _optimize_1step. cuFEP keeps
the candidate grid of each stage. With overlap refinement, unusable errors
leave the grid to that rule. A pure BAR placement needs every error, including
those of the final sampled grid.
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
            yield float(error) if error is not None and np.isfinite(error) else None


def bar_placement(energies, windows, *, ratio_threshold=1.4, damping=0.8, max_shift=0.08, max_relative_shift=0.8):
    """Return indices and BAR errors in kT. Limit displacement in stage lambda and as a fraction of the gap."""
    errors = list(_errors(energies, windows))
    record = {"indices": list(map(int, windows)), "errors_kT": errors}
    if any(e is None or e <= 0 for e in errors):
        return windows, {**record, "status": "no usable ratio"}
    ratio = float(max(errors) / np.mean(errors))
    record["max_over_mean"] = ratio
    if ratio <= ratio_threshold:
        return windows, {**record, "status": "balanced"}
    if not max_shift or not max_relative_shift:
        return windows, {**record, "status": "grid limited"}

    top = windows[-1]
    x = np.array(windows) / top
    widths = np.diff(x)
    weights = widths * (min(errors) / np.array(errors))
    shift = damping * (np.cumsum(weights)[:-1] / weights.sum() - x[1:-1])
    relative = shift / np.where(shift > 0, widths[1:], widths[:-1])
    shift /= max(1.0, abs(shift).max() / max_shift, abs(relative).max() / max_relative_shift)
    # Take the nearest grid point within the same displacement limits. A collision
    # cannot silently delete a window or change the budget of a later stage.
    new = np.rint((x[1:-1] + shift) * top).astype(int)
    delta = new - np.array(windows[1:-1])
    room = np.where(delta > 0, widths[1:], widths[:-1])
    cap = np.floor(np.minimum(max_shift, max_relative_shift * room) * top + 1e-10).astype(int)
    proposed = [0, *(np.array(windows[1:-1]) + np.clip(delta, -cap, cap)).tolist(), top]
    if proposed == windows or np.any(np.diff(proposed) <= 0):
        return windows, {**record, "status": "grid limited"}
    return proposed, {**record, "status": "redistributed", "new_indices": proposed}


def bar_only_step(energies, windows, stage, remaining, **options):
    """Validate every interval, including the final measurement after the last allowed move."""
    proposed, detail = bar_placement(energies, windows, **options)
    if detail["status"] == "no usable ratio":
        bad = [(a, b) for a, b, e in zip(windows[:-1], windows[1:], detail["errors_kT"], strict=True)
               if e is None or e <= 0]
        raise ValueError(f"BAR placement in {stage}: undefined or non-positive uncertainty for candidate pairs "
                         f"{bad}. Increase window sampling or provide closer initial windows")
    if not remaining and proposed != windows:
        # The final calculation diagnoses the actual grid. An unmeasured proposal must never be published.
        detail.pop("new_indices")
        return windows, {**detail, "status": "iteration limit"}
    return proposed, detail
