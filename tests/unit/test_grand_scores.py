"""Compare complete pairs of relative calculations without selecting a protocol."""
from __future__ import annotations

import copy
import importlib.util
import math

import numpy as np
import pytest


@pytest.fixture(scope="module")
def score(repo):
    spec = importlib.util.spec_from_file_location("scores", repo / "spikes" / "rbfe_grand_scores.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.score


def _network(prediction, measured):
    names = list("abcd"[:len(measured)])
    exp = dict(zip(names, measured))
    values = {name: {"dg": dg, "se": 0.1} for name, dg in zip(names, prediction)}
    edges = [{"edge": f"{a}~{b}", "ligand_a": a, "ligand_b": b, "ddg": values[b]["dg"] - values[a]["dg"],
              "exp_ddg": exp[b] - exp[a], "se": 0.1, "not_reliable": [], "few_samples": [],
              "conditions": {"lrc_method": "none"}}
             for a, b in zip(names, names[1:])]
    return {"ligands": names, "experiment_kcal_mol": exp, "dg": {"values": values}, "edges": edges}


def test_each_target_has_equal_weight_and_flagged_edges_stay_in_the_error(score):
    small = _network([0, -1], [0, 1])
    small["edges"][0].update(not_reliable=["complex"], few_samples=["solvent"])
    large = _network([0, 1, 2, 3], [0, 1, 2, 3])
    large["edges"][0]["few_samples"] = ["complex"]
    # A cycle with raw errors +1, +1, -1. Its least-squares fitted dG have zero error.
    large["edges"].append(dict(large["edges"][0], edge="a~c", ligand_b="c", exp_ddg=2, ddg=1, few_samples=[]))
    for edge in large["edges"][:2]:
        edge["ddg"] += 1
    data = {"small": small, "large": large}
    got = score(data, data)
    assert got["tau"] == 0
    assert got["edge_rmse"] == pytest.approx((2 + math.sqrt(3 / 4)) / 2)
    assert got["centered_dg_rmse"] == pytest.approx(0.5)
    assert got["targets"]["small"]["centered_dg_rmse"] == 1
    assert got["spearman"] == pytest.approx(0)
    assert got["targets"]["small"]["diagnostics"]["water_attempted"] is None
    assert got["warnings"] == 2
    assert got["targets"]["small"]["warned_edges"] == ["a~b"]
    assert got["paired_bootstrap"]["delta_tau_ci95"] == [0, 0]


def test_paired_resampling_keeps_ties_and_drops_only_undefined_comparisons(score):
    # A has delta tau +2 whenever both compounds are drawn. In B the candidate breaks an experimental tie.
    control = {"a": _network([1, 0], [0, 1]), "b": _network([0, 0, 1], [0, 0, 1])}
    candidate = {"b": _network([0, 1, 2], [0, 0, 1]), "a": _network([0, 1], [0, 1])}
    candidate["b"]["ligands"].reverse()
    candidate["b"]["edges"].reverse()
    got = score(candidate, control)
    gap = math.sqrt(2 / 3) - 1
    assert got["delta_tau"] == pytest.approx((2 + gap) / 2)
    assert got["targets"]["b"]["delta_tau"] == pytest.approx(gap)
    assert got["targets"]["b"]["spearman"] == pytest.approx(math.sqrt(3) / 2)
    # All three compounds give the gap above. Two give 0 unless they tie, in which case tau is undefined.
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2, (2000, 2))
    b = rng.integers(0, 3, (2000, 3))
    valid = (np.ptp(a, axis=1) > 0) & (b == 2).any(axis=1) & (b != 2).any(axis=1)
    assert got["paired_bootstrap"]["defined"] == valid.sum()
    assert got["paired_bootstrap"]["delta_tau_ci95"] == pytest.approx([1 + gap / 2, 1])
    assert score(control, candidate)["paired_bootstrap"]["delta_tau_ci95"] == pytest.approx([-1, -1 - gap / 2])


@pytest.mark.needs("cinnabar", "networkx")
@pytest.mark.parametrize("mover", ["water_swap", "gcmc"])
def test_sampling_evidence_includes_zero_round_trips_and_separate_switching_cost(score, tmp_path, mover):
    from test_rbfe_network import _leg_result, _moves, _write_legs

    from cufep.rbfe.run import combine_network

    bound = dict(_leg_result(1), n_states=2, analysis={"swap_acceptance_neighbour": [0.4], "round_trips": 0},
                 md_ps={"lambda_windows": 100, "replica_exchange": 600, "total": 700},
                 ncmc={"switching_steps": [8, 12], "switching_steps_before_production": [0, 4]})
    if mover == "gcmc":
        bound.update(water_moves=dict(_moves(), ncmc={}),
                     gcmc={"insertions_attempted": [2, 3], "deletions_attempted": [4, 1],
                           "insertions_accepted": [1, 0], "deletions_accepted": [0, 1]})
    else:
        bound.update(water_moves={"enabled": False, "water_swap": {}},
                     water_swap={"attempted_into_the_sphere": [2, 3], "attempted_out_of_the_sphere": [4, 1],
                                 "accepted_into_the_sphere": [1, 0], "accepted_out_of_the_sphere": [0, 1]})
    free = dict(_leg_result(0, overlap=0.05), n_states=3, analysis={"swap_acceptance_neighbour": [None, 0.2],
                                                                 "round_trips": 7},
                md_ps={"lambda_windows": 80, "replica_exchange": 900, "total": 980})
    free["quality"]["overlap"]["used"] = {"lowest": 0.04}
    bound["quality"]["samples"]["counted"] = 58
    pairs = [("a", "b"), ("b", "c")]
    for a, b in pairs:
        _write_legs(tmp_path, f"{a}~{b}", 0, bound, free)
    data = {"t": combine_network(tmp_path, list("abc"), pairs, 1, {"a": -1, "b": 0, "c": 1})}
    d = score(data, data)["targets"]["t"]["diagnostics"]
    assert (d["lowest_overlap"], d["lowest_overlap_used"], d["fewest_independent_samples"]) == (0.05, 0.04, 58)
    assert d["windows"] == [2, 3] and d["min_round_trips"] == 0 and d["min_swap_acceptance_neighbour"] == 0.2
    assert (d["water_attempted"], d["water_accepted"]) == (20, 4)
    assert (d["switching_steps"], d["switching_steps_before_production"]) == (40, 8)
    assert d["md_ps"] == {"lambda_windows": 360, "replica_exchange": 3000, "total": 3360}
    assert d["md_ps_by_leg"]["solvent"]["total"] == 1960
    del data["t"]["edges"][0]["repeats"][0]["sampling_diagnostics"]["complex"]
    partial = score(data, data)["targets"]["t"]["diagnostics"]
    assert partial["md_ps"]["total"] is partial["water_attempted"] is partial["switching_steps"] is None


def test_incomplete_or_mismatched_networks_are_not_ranked(score):
    target = _network([1, 2, 3], [1, 2, 3])
    control = {"target": target}
    for change in (
        lambda t: t["edges"][0].pop("ddg"),
        lambda t: t["edges"][0].update(se=math.nan),
        lambda t: t["edges"][0]["conditions"].update(lrc_method="reweight"),
        lambda t: t["edges"][0].update(edge="b~a", ligand_a="b", ligand_b="a", exp_ddg=-1, ddg=-1),
        lambda t: t["edges"].append(t["edges"][0]),
        lambda t: t["edges"].pop(),
        lambda t: t["dg"]["values"].pop("a"),
        lambda t: t["dg"]["values"]["a"].update(dg=math.inf),
        lambda t: t.update(experiment_kcal_mol={"a": 4, "b": 5, "c": 6}),
        lambda t: t.update(dg=None),
    ):
        candidate = copy.deepcopy(target)
        change(candidate)
        with pytest.raises(ValueError, match="target"):
            score({"target": candidate}, control)
    with pytest.raises(ValueError):
        score({"target": _network([0, 0, 0], [1, 2, 3])}, control)
    with pytest.raises(ValueError):
        score({"other": target}, control)
