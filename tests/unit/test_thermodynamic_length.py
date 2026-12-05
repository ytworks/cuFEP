"""Thermodynamic length of a stage and lambda windows at equal steps of it (cufep.alchemy.thermodynamic_length)."""
import numpy as np
import pytest

from cufep.alchemy.thermodynamic_length import equal_length_values, gradient_sd, integrated_length


def test_windows_at_equal_steps_of_the_length_by_the_rule_of_the_source():
    """The rule of A3FE's ``calculate_optimal_lam_vals`` with a number of values: the trapezoidal integral of the
    standard deviations over the simulated lambda values, that many equally spaced values of it, each mapped back
    by linear interpolation. Standard deviations 1, 1, 3 at lambda 0, 0.5, 1: lengths 0, 0.5, 1.5, and four values
    at 0, 0.5, 1.0 and 1.5 of it are lambda 0, 0.5, 0.75 and 1. A constant standard deviation leaves evenly
    spaced windows where they are; the two ends stay whatever the rounding to three decimals."""
    assert integrated_length([0.0, 0.5, 1.0], [1.0, 1.0, 3.0]).tolist() == [0.0, 0.5, 1.5]
    assert equal_length_values([0.0, 0.5, 1.0], [1.0, 1.0, 3.0], 4) == [0.0, 0.5, 0.75, 1.0]
    assert equal_length_values([0.0, 0.25, 0.5, 0.75, 1.0], [2.0] * 5, 5) == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert equal_length_values([0.0, 1.0], [1.0, 1.0], 4) == [0.0, 0.333, 0.667, 1.0]
    # no placement from a number that is none, from a stage without length, or where values come out the same
    with pytest.raises(ValueError, match="not a number"):
        equal_length_values([0.0, 0.5, 1.0], [1.0, float("nan"), 1.0], 3)
    with pytest.raises(ValueError, match="no length"):
        equal_length_values([0.0, 0.5, 1.0], [0.0, 0.0, 0.0], 3)
    with pytest.raises(ValueError, match="the same value"):
        equal_length_values([0.0, 0.999, 1.0], [0.0, 0.0, 1.0], 4)
    with pytest.raises(ValueError, match="at least two"):
        equal_length_values([0.0, 1.0], [1.0, 1.0], 1)


def test_the_placement_follows_a_length_that_is_known():
    """A harmonic well whose centre moves as lambda squared: u(x; lambda) = (x - 10 lambda^2)^2 / 2 in kT. The
    gradient with respect to lambda is -20 lambda (x - 10 lambda^2), its standard deviation in the samples of a
    window 20 lambda, and the length up to lambda 10 lambda^2: windows at equal steps of it are at the square
    roots of equal steps. From samples of eleven evenly spaced windows at 101 candidates, the gradient as the
    central difference of the candidate energies."""
    rng = np.random.default_rng(20261201)
    grid = np.linspace(0.0, 1.0, 101)
    windows = list(range(0, 101, 10))
    sds = []
    for index in windows:
        x = 10.0 * grid[index] ** 2 + rng.normal(size=4000)
        energies = 0.5 * (x[:, None] - 10.0 * grid[None, :] ** 2) ** 2
        sds.append(gradient_sd(energies, index, 0.01))
    lam = [grid[i] for i in windows]
    assert sds[0] == pytest.approx(0.1, abs=0.05)                 # the one-sided difference at the end: 10 x 0.01
    assert sds[1:] == pytest.approx([20.0 * v for v in lam[1:]], rel=0.05)
    assert integrated_length(lam, sds)[-1] == pytest.approx(10.0, rel=0.05)
    placed = equal_length_values(lam, sds, 6)
    assert placed == pytest.approx([np.sqrt(j / 5.0) for j in range(6)], abs=0.03)
    # a standard deviation needs two samples that are numbers
    assert np.isnan(gradient_sd(np.zeros((1, 3)), 1, 0.5))
    assert np.isnan(gradient_sd(np.array([[0.0, 1.0, np.inf], [0.0, 1.0, 2.0]]), 1, 0.5))
