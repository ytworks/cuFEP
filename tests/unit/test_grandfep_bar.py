"""GrandFEP's placement analysis on time-ordered samples from each lambda state."""
import json

import numpy as np
import pytest

from cufep.alchemy.bar_placement import bar_placement
from cufep.analysis.mbar import KCAL, R_GAS, _pymbar


def test_equilibration_thinning_and_neighbouring_errors_match_pymbar():
    pymbar, timeseries = _pymbar()
    centres = np.array([0., 0.25, 0.75, 1.5])
    rng = np.random.default_rng(675)
    energies, kept, starts = [], [], []
    for i, centre in enumerate(centres):
        # Unequal transient lengths and repeated observations distinguish thinning by the
        # occupied state's energy from thinning by a pair difference or a single global time.
        transient = i * 12
        x = np.repeat(rng.normal(centre, 1., 60), 3)
        u = 0.5 * (x[:, None] - centres)**2
        u[:transient] += 100
        energies.append(u)
        start, g, _ = timeseries.detect_equilibration(u[:, i])
        take = timeseries.subsample_correlated_data(u[start:, i], g=g)
        starts.append(start)
        kept.append(u[start:][take])

    _, record = bar_placement(energies, [0., 0.25, 0.5, 1.], temperature_K=298.15)
    assert record["equilibration_frames"] == starts
    assert record["samples"] == list(map(len, kept))
    for i in range(len(kept) - 1):
        forward = np.diff(kept[i][:, i:i + 2], axis=1).ravel()
        reverse = -np.diff(kept[i + 1][:, i:i + 2], axis=1).ravel()
        error = pymbar.other_estimators.bar(forward, reverse)["dDelta_f"]
        assert record["errors_kT"][i] == pytest.approx(error, rel=1e-12)
        assert record["errors_kcal_mol"][i] == pytest.approx(error * R_GAS * 298.15 / KCAL, rel=1e-12)
        assert record["overlaps"][i] == pytest.approx(pymbar.other_estimators.bar_overlap(forward, reverse), rel=1e-12)


def _place(monkeypatch, errors, overlaps=None, *, windows=None, temperature_K=300., **limits):
    estimators = _pymbar()[0].other_estimators
    k = len(errors) + 1
    errors = iter(errors)
    overlaps = iter(overlaps if overlaps is not None else [0.25] * (k - 1))
    monkeypatch.setattr(estimators, "bar", lambda *_: {"dDelta_f": next(errors)})
    monkeypatch.setattr(estimators, "bar_overlap", lambda *_: next(overlaps))
    if windows is None:
        windows = np.linspace(0, 1, k)
    return bar_placement(np.zeros((k, 12, k)), windows, temperature_K=temperature_K, **limits)


def test_threshold_is_strict_and_does_not_move_a_balanced_schedule(monkeypatch):
    x, record = _place(monkeypatch, [3., 7.], temperature_K=KCAL / R_GAS)
    assert record["max_over_mean"] == 1.4
    assert x == [0., 0.5, 1.] and record["status"] == "balanced"
    assert "new_lambda" not in record


@pytest.mark.parametrize("windows, errors, limits, expected", [
    # Target widths 1:1:5. The last interior point hits the absolute bound first.
    ([0., 0.1, 0.5, 1.], [1., 4., 1.], {}, [0., 0.116, 0.42, 1.]),
    # A 0.01 gap limits the whole move in either direction, without snapping onto a grid.
    ([0., 0.1, 0.11, 1.], [1., 1., 5.], {}, [0., 0.108, 0.1188, 1.]),
    ([0., 0.89, 0.9, 1.], [5., 1., 1.], {}, [0., 0.8812, 0.892, 1.]),
    ([0., 0.5, 1.], [1., 4.], {"damping": 0.1}, [0., 0.53, 1.]),
    ([0., 0.5, 1.], [4., 1.], {"max_relative_shift": 0.05}, [0., 0.475, 1.]),
    ([0., 0.5, 1.], [1., 4.], {"max_shift": 0.03}, [0., 0.53, 1.]),
])
def test_one_continuous_update(monkeypatch, windows, errors, limits, expected):
    proposed, record = _place(monkeypatch, errors, windows=windows, **limits)
    assert record["lambda"] == windows
    assert record["status"] == "redistributed" and record["new_lambda"] == proposed
    np.testing.assert_allclose(proposed, expected, atol=1e-14, rtol=0.)


def test_nan_uses_full_precision_overlap_then_maximum_including_the_estimate(monkeypatch):
    _, record = _place(monkeypatch, [1., np.nan, 3., np.nan], [0.334, 0.051, 0.226, 0.0])
    estimate = (0.334 + 3 * 0.226) / 2 / 0.051
    assert record["raw_errors_kT"] == [1., None, 3., None]
    assert record["errors_kT"] == pytest.approx([1., estimate, 3., 1.3 * estimate])
    assert record["error_sources"] == ["bar", "overlap", "bar", "fallback"]
    json.dumps(record, allow_nan=False)


@pytest.mark.parametrize("unavailable", [0., -0.1, np.inf, np.nan])
def test_missing_bar_error_uses_only_positive_finite_pairs(monkeypatch, unavailable):
    _, record = _place(monkeypatch, [0.5] * 4 + [np.nan], [unavailable] * 3 + [0.05, 0.01])
    assert record["errors_kT"][-1] == pytest.approx(2.5)
    assert record["max_over_mean"] == pytest.approx(25 / 9)
    assert record["status"] == "redistributed"


def test_no_available_overlap_uses_maximum_instead_of_inventing_zero_error(monkeypatch):
    _, record = _place(monkeypatch, [0.5, 0.5, np.nan], [0., 0., 0.01])
    assert record["errors_kT"][-1] == pytest.approx(0.65)
    assert record["error_sources"][-1] == "fallback"


@pytest.mark.parametrize("count", [10, 11, 12, 30])
def test_nan_estimation_also_works_with_two_digit_windows(monkeypatch, count):
    _, record = _place(monkeypatch, [np.nan] + [1.] * (count - 2), [0.1] + [0.25] * (count - 2))
    assert record["errors_kT"][0] == pytest.approx(2.5)


def test_all_nan_fallback_is_one_kcal_per_mole(monkeypatch):
    _, record = _place(monkeypatch, [np.nan, np.nan])
    assert record["errors_kcal_mol"] == [1., 1.]
    assert record["error_sources"] == ["fallback", "fallback"]
    assert record["status"] == "balanced"


def test_bar_exception_is_not_a_missing_uncertainty(monkeypatch):
    def fail(*args):
        raise RuntimeError("BAR solver failed")

    monkeypatch.setattr(_pymbar()[0].other_estimators, "bar", fail)
    with pytest.raises(RuntimeError, match="BAR solver failed"):
        bar_placement(np.zeros((2, 12, 2)), [0., 1.], temperature_K=300.)


def test_nonfinite_sampling_energy_cannot_be_filled_as_a_bar_error():
    u = np.zeros((2, 12, 2))
    u[1, 4, 0] = np.nan
    with pytest.raises(ValueError, match="window 1.*non-finite"):
        bar_placement(u, [0., 1.], temperature_K=300.)


@pytest.mark.parametrize("error", [0., -0.5, np.inf])
def test_no_schedule_is_published_when_width_over_error_is_undefined(monkeypatch, error):
    with pytest.raises(ValueError, match="BAR"):
        _place(monkeypatch, [1., error])
