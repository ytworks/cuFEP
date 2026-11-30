"""Thermodynamic length along a stage, and lambda windows placed at equal steps of it with their number fixed.

The metric, its integration and the placement are those of Clark, Robb, Cole and Michel, J. Chem. Theory Comput.
2024, 20, 7806 (A3FE), as the source of that program computes them (``a3fe/analyse/process_grads.py``,
``get_integrated_error`` and ``calculate_optimal_lam_vals`` with ``er_type="root_var"`` and ``n_lam_vals``):

1. At each lambda value that was simulated, take the standard deviation of the gradient of the energy with
   respect to lambda over the samples of that value ("root variance of the gradients").
2. Integrate it over lambda with the trapezoidal rule: the integral from the start of the stage is the length up
   to there.
3. For a number of lambda values, take that many equally spaced values of the integral from zero to its total and
   map each back to lambda by linear interpolation between the simulated values (rounded to three decimals).

Where cuFEP differs, and what is its own:

- The gradient is a central difference of the reduced energies that a precalculation computes at the candidate
  lambda values of a stage, so a length here is in kT. With REST2 the scale of the hot region changes along the
  leg with lambda, and the difference of the candidate energies holds that change too.
- The source takes the variance of samples thinned by their statistical inefficiency; here it is taken of all
  samples of the window (the same quantity, estimated from correlated samples).
- The first and the last value of a stage stay what they are (its two end states), whatever the rounding.

The functions that measure decide nothing: these are numbers. A number that cannot be had from its input (an
energy difference that is not a number, a single sample) is NaN, never a value that looks like a measurement,
and windows are not placed by it.
"""
from __future__ import annotations

import numpy as np

__all__ = ["gradient_sd", "integrated_length", "equal_length_values"]

#: the decimals of a lambda value that is placed, as the source rounds them
PLACED_DECIMALS = 3


def gradient_sd(energies: np.ndarray, index: int, spacing: float) -> float:
    """Standard deviation over the samples of a window of the gradient of the reduced energy with respect to
    lambda, in kT.

    ``energies`` holds the samples of the window at all candidates of the stage, shape (samples, candidates),
    ``index`` is the candidate of the window and ``spacing`` the lambda between two candidates. The gradient is
    the central difference of the two candidates next to the window, and the one-sided difference at an end of
    the stage."""
    energies = np.asarray(energies, dtype=float)
    if energies.ndim != 2 or energies.shape[1] < 2:
        raise ValueError("a gradient needs the energies at two candidates or more, as (samples, candidates)")
    if not 0 <= index < energies.shape[1]:
        raise ValueError(f"candidate {index} is not one of the {energies.shape[1]} candidates")
    lo, hi = max(index - 1, 0), min(index + 1, energies.shape[1] - 1)
    return _sd((energies[:, hi] - energies[:, lo]) / ((hi - lo) * spacing))


def _sd(values: np.ndarray) -> float:
    """The standard deviation of samples; NaN for fewer than two or for one that is not finite."""
    values = np.asarray(values, dtype=float).ravel()
    if len(values) < 2 or not np.all(np.isfinite(values)):
        return float("nan")
    with np.errstate(over="ignore", invalid="ignore"):
        sd = float(np.std(values, ddof=1))
    return sd if np.isfinite(sd) else float("nan")       # values whose squares overflow have none


def integrated_length(lambdas, sds) -> np.ndarray:
    """The length from the first window to each window: the trapezoidal integral over lambda of the standard
    deviations of the gradient at the windows (0 at the first window)."""
    lambdas, sds = np.asarray(lambdas, dtype=float), np.asarray(sds, dtype=float)
    if lambdas.shape != sds.shape or lambdas.ndim != 1 or len(lambdas) < 2:
        raise ValueError("one standard deviation per window, for at least two windows")
    if np.any(np.diff(lambdas) <= 0.0):
        raise ValueError("the lambda values of the windows must increase")
    steps = 0.5 * (sds[1:] + sds[:-1]) * np.diff(lambdas)
    return np.concatenate([[0.0], np.cumsum(steps)])


def equal_length_values(lambdas, sds, n: int) -> list[float]:
    """``n`` lambda values of a stage at equal steps of its length: the lambda values at which the length from the
    first window (:func:`integrated_length` of the windows ``lambdas`` with the standard deviations ``sds`` of
    their gradients) is 0, 1/(n-1), ..., 1 of its total, by linear interpolation between the windows and rounded
    to three decimals; the first and the last are those of the windows. ValueError where there is no such
    placement: a standard deviation that is not a number, a stage without length, or values that the rounding
    makes equal."""
    lambdas = np.asarray(lambdas, dtype=float)
    if int(n) < 2:
        raise ValueError("a stage needs at least two lambda windows")
    if not np.all(np.isfinite(np.asarray(sds, dtype=float))):
        raise ValueError("the standard deviation of the gradient is not a number in a window of the stage")
    length = integrated_length(lambdas, sds)
    if not length[-1] > 0.0:
        raise ValueError("the stage has no length: the gradient does not vary in any of its windows")
    values = np.round(np.interp(np.linspace(0.0, length[-1], int(n)), length, lambdas), PLACED_DECIMALS)
    values[0], values[-1] = lambdas[0], lambdas[-1]
    if np.any(np.diff(values) <= 0.0):
        raise ValueError(f"{int(n)} lambda windows at equal steps of the length come out at the same value "
                         f"to {PLACED_DECIMALS} decimals")
    return [float(v) for v in values]
