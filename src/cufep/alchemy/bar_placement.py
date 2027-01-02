"""Continuous RBFE placement from GrandFEP 5e94f82, grandfep/mdrun/lambda_opt.py.

Use the full-precision energies and overlaps directly. The production estimator is separate.
"""
from __future__ import annotations

import warnings

import numpy as np

from cufep.analysis.mbar import KCAL, R_GAS, _pymbar

BAR_RATIO_THRESHOLD = 1.4


def _subsample(energies, timeseries):
    """Apply FreeEAnalysis.sub_sample independently to each sampled state's own energy."""
    kept, discarded = [], []
    for i, window in enumerate(energies):
        u = np.asarray(window, dtype=float)
        if u.ndim != 2 or u.shape[1] != len(energies) or not len(u):
            raise ValueError(f"BAR window {i} needs one row per sample and one column per window")
        if not np.isfinite(u).all():
            raise ValueError(f"BAR window {i} has non-finite reduced potentials")
        start, g, _ = timeseries.detect_equilibration(u[:, i])
        indices = timeseries.subsample_correlated_data(u[start:, i], g=g)
        kept.append(u[start:][indices])
        discarded.append(int(start))
    return kept, discarded


def _measure(samples, estimators):
    """BAR standard errors in kT and the associated pair overlaps."""
    errors, overlaps = [], []
    for i, (left, right) in enumerate(zip(samples, samples[1:])):
        forward = left[:, i + 1] - left[:, i]
        reverse = right[:, i] - right[:, i + 1]
        # GrandFEP fills NaN error estimates only. A failed BAR calculation must propagate.
        errors.append(float(estimators.bar(forward, reverse)["dDelta_f"]))
        try:
            overlap = estimators.bar_overlap(forward, reverse)
        except Exception as exc:  # noqa: BLE001  GrandFEP uses zero when the optional overlap fails.
            warnings.warn(f"BAR overlap unavailable for windows {i}, {i + 1}: {exc}", stacklevel=2)
            overlap = 0.0
        overlaps.append(float(overlap))
    return np.array(errors), np.array(overlaps)


def _fill_errors(errors, overlaps):
    """Fill missing errors in kcal/mol in the order used by _optimize_1step."""
    sources = ["bar"] * len(errors)
    missing = np.isnan(errors)
    if not missing.any():
        return sources
    # An unavailable overlap is recorded as zero. Such pairs provide no
    # measurement of error * overlap, even when the BAR error is finite.
    valid = np.isfinite(errors) & (errors > 0) & np.isfinite(overlaps) & (overlaps > 0)
    usable = missing & np.isfinite(overlaps) & (overlaps > 0)
    if usable.any() and valid.any():
        errors[usable] = np.median(errors[valid] * overlaps[valid]) / overlaps[usable]
        for i in np.flatnonzero(usable):
            sources[i] = "overlap"
    remaining = np.isnan(errors)
    if remaining.any():
        errors[remaining] = 1.0 if remaining.all() else 1.3 * np.nanmax(errors)
        for i in np.flatnonzero(remaining):
            sources[i] = "fallback"
    return sources


def _redistribute(x, errors, damping, max_shift, max_relative_shift):
    """Move all windows together, first limiting the fraction of a gap, then the absolute shift."""
    if np.any(errors == 0):
        raise ValueError("BAR cannot redistribute intervals with a zero uncertainty")
    gaps = np.diff(x)
    widths = gaps / errors
    target = np.concatenate(([0.], np.cumsum(widths / widths.sum())))
    target[-1] = 1.
    delta = damping * (target - x)
    relative = max(np.max(delta[:-1] / gaps), np.max(-delta[1:] / gaps))
    if relative > max_relative_shift:
        delta *= max_relative_shift / relative
    largest = np.max(np.abs(delta))
    if largest > max_shift:
        delta *= max_shift / largest
    proposed = x + delta
    if not np.all(np.diff(proposed) > 0):
        raise ValueError("BAR produced an invalid lambda schedule")
    return proposed.tolist()


def bar_placement(energies, windows, *, temperature_K, ratio_threshold=BAR_RATIO_THRESHOLD, damping=0.8,
                  max_shift=0.08, max_relative_shift=0.8):
    """Return (next lambda list, history record) for one full NPT replica-exchange iteration.

    For K strictly increasing continuous windows from 0 to 1, energies[i] has shape
    (n_frames_i, K). Row t contains the reduced potentials U_j(x_t)/kT of the
    configuration sampled at state i before exchange, ordered by time. No pV term.

    The record contains lambda (input), status (balanced or redistributed) and,
    on redistribution, new_lambda (output). Per window, equilibration_frames counts
    the discarded prefix and samples counts the frames retained after thinning.
    Per neighbouring pair, overlaps is the measured overlap, raw_errors_kT
    the measured error (None for NaN), error_sources the rule used (bar, overlap,
    fallback), and errors_kcal_mol and errors_kT the resulting errors. max_over_mean
    is their largest value divided by their mean. Update only above ratio_threshold.
    """
    if not np.isfinite(temperature_K) or temperature_K <= 0:
        raise ValueError("BAR needs a positive finite temperature in kelvin")
    x = np.asarray(windows, dtype=float)
    if x.ndim != 1 or x.size < 2 or x[0] != 0 or x[-1] != 1 or not np.all(np.diff(x) > 0):
        raise ValueError("BAR needs strictly increasing windows from 0 to 1")
    if len(energies) != len(x):
        raise ValueError("BAR needs samples from each window")
    pymbar, timeseries = _pymbar()
    samples, discarded = _subsample(energies, timeseries)
    raw, overlaps = _measure(samples, pymbar.other_estimators)
    return placement_from_measurements(x, raw, overlaps, discarded, list(map(len, samples)), temperature_K,
                                       ratio_threshold, damping, max_shift, max_relative_shift)


def placement_from_measurements(x, raw, overlaps, discarded, counts, temperature_K, ratio_threshold,
                                damping, max_shift, max_relative_shift):
    """Derive the proposal and diagnostics from raw measurements, also when checking a saved round."""
    kt = R_GAS * temperature_K / KCAL
    errors = raw * kt
    sources = _fill_errors(errors, overlaps)
    if not np.isfinite(errors).all() or errors.min() < 0 or errors.max() == 0:
        raise ValueError("BAR uncertainties do not define a finite maximum-to-mean ratio")
    ratio = float(errors.max() / errors.mean())
    record = {"lambda": x.tolist(), "equilibration_frames": discarded, "samples": counts,
              "overlaps": [float(v) if np.isfinite(v) else None for v in overlaps],
              "raw_errors_kT": [float(v) if np.isfinite(v) else None for v in raw], "error_sources": sources,
              "errors_kcal_mol": errors.tolist(), "errors_kT": (errors / kt).tolist(), "max_over_mean": ratio}
    if ratio <= ratio_threshold:
        return x.tolist(), {**record, "status": "balanced"}
    proposed = _redistribute(x, errors, damping, max_shift, max_relative_shift)
    return proposed, {**record, "status": "redistributed", "new_lambda": proposed}


def optimize_bar_schedule(windows, configs, sample_round, *, temperature_K, bar_iterations=5, **options):
    """Return the final windows, stopping reason and measurements in chronological order.

    sample_round(iteration, windows, configs) returns fresh reduced potentials at every
    window and the post-exchange configurations in window order for the next round.
    At the iteration limit the last proposal is used without measuring it again.
    """
    if type(bar_iterations) is not int or bar_iterations < 1:
        raise ValueError("BAR requires a positive integer bar_iterations")
    history = []
    for iteration in range(bar_iterations):
        energies, configs = sample_round(iteration, windows, configs)
        windows, detail = bar_placement(energies, windows, temperature_K=temperature_K, **options)
        del energies
        history.append({"iteration": iteration, **detail})
        if detail["status"] == "balanced":
            return windows, "balanced", history
    return windows, "iteration limit", history
