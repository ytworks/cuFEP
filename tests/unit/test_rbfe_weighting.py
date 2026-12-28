"""Checks of the offline network weighting comparison (#45)."""
from pathlib import Path

import numpy as np
import pytest

from cufep.rbfe.network import Edge


@pytest.fixture
def p4(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "spikes"))
    import rbfe_weighting

    return rbfe_weighting


def test_signed_triangle_and_estimated_variance_do_not_depend_on_experiment(p4):
    # A→B + B→C − A→C = +6, variance 1+4+1. With v added, Q = 36 / (6 + 3v).
    edges = [Edge("a", "b", 2, 1), Edge("b", "c", 5, 2), Edge("a", "c", 1, 1)]
    result = p4.fit(dict(a=100, b=-200, c=100), edges)
    assert result["v"] == pytest.approx(10)
    assert abs(result["cycles"][0]["sum_kcal_mol"]) == 6
    assert result["cycles"][0]["se_kcal_mol"] == pytest.approx(np.sqrt(6))
    delta = {(r["arm"], r["id"]): r for r in result["ligands"]}
    for label, expected in (("inverse", 1), ("adjusted", 2 - 11 / 6), ("equal", 0)):
        assert delta[label, "b"]["prediction"] - delta[label, "a"]["prediction"] == pytest.approx(expected)
    assert delta["equal", "a"]["se"] is None
    assert delta["adjusted", "a"]["se"] > delta["inverse", "a"]["se"]
    changed = p4.fit(dict(a=1, b=2, c=3), edges)
    assert result["weights"] == changed["weights"]


def test_exact_cycle_tree_and_isolated_ligand(p4):
    tree = [Edge("a", "b", -1, 0.1), Edge("b", "c", 3, 0.1)]
    assert p4.extra_variance(list("abc"), tree + [Edge("c", "a", -2, 0.2)]) == 0
    assert p4.extra_variance(list("abc"), tree) is None
    with pytest.raises(ValueError, match="disconnect"):
        p4.extra_variance(list("abcd"), tree)
    with pytest.raises(ValueError, match="repeated"):
        p4.extra_variance(list("abc"), tree + [Edge("c", "b", -3, 0.1)])
    with pytest.raises(ValueError, match="finite SE"):
        p4.extra_variance(list("abc"), tree + [Edge("c", "a", -2, np.nan)])


def test_paired_draws_recentre_keep_ties_and_count_undefined_ranks(p4):
    from cufep.benchmarks.stats import kendall_tau

    x = np.array([[4., 4., 6., 8.], [1., 1., 1., 1.]])
    y = np.array([[2., 1., 2., 3.], [0., 0., 0., 0.]])
    draws = p4.draws(x, y, centre=True)
    assert draws["kendall_tau"][0] == pytest.approx(kendall_tau(x[0], y[0]))
    assert np.isnan(draws["kendall_tau"][1]) and draws["rmse"][1] == 0.
    scores = p4.compare(dict(first=x[0], second=x[0] + 5), y[0], centre=True)
    assert scores["second - first"]["rmse"]["ci95"] == pytest.approx([0, 0])
    assert scores["second - first"]["kendall_tau"]["undefined"] > 0
