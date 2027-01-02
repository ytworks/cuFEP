"""Compare full RBFE networks, giving each target equal weight.

The dG values are the inverse-variance network estimates of combine_network.
The edge errors are of the individual transformations before the network fit.
Bootstrap draws pair each compound with both predictions within its target.
"""
from __future__ import annotations

import math

import networkx as nx
import numpy as np

from cufep.benchmarks.stats import metrics
from cufep.rbfe.config import RBFE_LRC_METHODS
from cufep.rbfe.prep import edge_name

DRAWS, SEED = 2000, 0


def _number(value, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{where} needs a finite value")
    return float(value)


def _total(values):
    """Do not report a partial count or duration as the cost of a whole target."""
    values = list(values)
    return sum(values) if values and None not in values else None


def _water_count(leg, kind):
    if leg.get("gcmc"):
        moves = leg["gcmc"]
        keys = [f"insertions_{kind}", f"deletions_{kind}"]
    elif leg.get("water_swap"):
        moves = leg["water_swap"]
        keys = [f"{kind}_into_the_sphere", f"{kind}_out_of_the_sphere"]
    else:
        return None
    return _total(_total(moves.get(key) or []) for key in keys)


def _diagnostics(edges):
    """Minima over the recorded legs and proposed neighbour pairs, without new cutoffs.

    Windows are the distinct final counts per leg. Trial counts are for analysed production only.
    MD in ps describes the samples represented, including reused samples. It excludes pre-equilibration
    and switching, whose integrated steps are reported separately before and during analysed production.
    """
    def minimum(key):
        return min((x for e in edges for x in (e.get(key) or {}).values() if x is not None), default=None)

    windows = {n for e in edges for counts in (e.get("windows") or {}).values() for n in counts}
    repeats = [r for e in edges for r in (e.get("repeats") or [{}])]
    legs = {name: [(r.get("sampling_diagnostics") or {}).get(name) or {} for r in repeats]
            for name in ("complex", "solvent")}
    both = legs["complex"] + legs["solvent"]
    swaps = (p for leg in both for p in leg.get("swap_acceptance_neighbour") or [] if p is not None)
    parts = ("lambda_windows", "replica_exchange", "total")
    md = {name: {key: _total((leg.get("md_ps") or {}).get(key) for leg in rows) for key in parts}
          for name, rows in legs.items()}
    switching = {key: _total(_total((leg.get("ncmc") or {}).get(key) or []) for leg in legs["complex"])
                 for key in ("switching_steps", "switching_steps_before_production")}
    return {"lowest_overlap": minimum("lowest_overlap"), "lowest_overlap_used": minimum("lowest_overlap_used"),
            "fewest_independent_samples": minimum("fewest_independent_samples"), "windows": sorted(windows) or None,
            "min_round_trips": min((leg["round_trips"] for leg in both if leg.get("round_trips") is not None),
                                   default=None),
            "min_swap_acceptance_neighbour": min(swaps, default=None),
            "water_attempted": _total(_water_count(leg, "attempted") for leg in legs["complex"]),
            "water_accepted": _total(_water_count(leg, "accepted") for leg in legs["complex"]), **switching,
            "md_ps_by_leg": md, "md_ps": {key: _total(row[key] for row in md.values()) for key in parts}}


def _target(summary):
    """Read a complete combine_network summary, preserving its directed map for comparison."""
    if summary.get("not_run") or summary.get("inconsistent_edges") or not summary.get("dg"):
        raise ValueError("incomplete or inconsistent network")
    ligands = sorted(summary["ligands"])
    observed, fitted = summary["experiment_kcal_mol"], summary["dg"]["values"]
    if len(ligands) != len(set(ligands)) or set(ligands) != set(observed) or set(ligands) != set(fitted):
        raise ValueError("ligands, experimental values and network estimates must cover the same compounds")
    exp = np.array([_number(observed[k], f"{k} experiment") for k in ligands])
    pred = np.array([_number(fitted[k]["dg"], f"{k} dG") for k in ligands])
    for k in ligands:
        if _number(fitted[k]["se"], f"{k} standard error") < 0:
            raise ValueError(f"negative standard error for {k}")
    ligand = metrics(pred, exp)
    tau = ligand["kendall_tau"]
    if tau is None:
        raise ValueError("Kendall tau-b is undefined for this network")
    graph = nx.Graph()
    graph.add_nodes_from(ligands)
    errors, warned = {}, []
    for edge in summary["edges"]:
        a, b = edge["ligand_a"], edge["ligand_b"]
        name = edge_name(a, b)
        if (a not in graph or b not in graph or a == b or graph.has_edge(a, b) or edge["edge"] != name):
            raise ValueError(f"invalid or duplicate edge {name}")
        if edge["conditions"]["lrc_method"] not in RBFE_LRC_METHODS:
            raise ValueError(f"{name} has an unsupported RBFE dispersion correction")
        graph.add_edge(a, b)
        if _number(edge["se"], f"{name} standard error") <= 0:
            raise ValueError(f"{name} needs a positive standard error")
        expected = observed[b] - observed[a]
        if edge["exp_ddg"] != expected:
            raise ValueError(f"{name} experiment differs from ligand B minus A")
        errors[name] = _number(edge["ddg"], f"{name} ddG") - expected
        # The two flags in the standard RBFE report. Count an edge once, even if both legs fail both checks.
        if not all(isinstance(edge[k], list) for k in ("not_reliable", "few_samples")):
            raise ValueError(f"{name} has no record of the quality checks")
        if edge["not_reliable"] or edge["few_samples"]:
            warned.append(name)
    if not nx.is_connected(graph):
        raise ValueError("the edges do not connect all ligands")
    rmse = math.hypot(*errors.values()) / math.sqrt(len(errors))
    stats = {"tau": tau, "edge_rmse": _number(rmse, "edge RMSE"), "ligands": len(ligands), "edges": len(errors),
             "centered_dg_rmse": _number(ligand["centred_rmse"], "centred dG RMSE"), "spearman": ligand["spearman"],
             "warnings": len(warned), "warned_edges": sorted(warned), "diagnostics": _diagnostics(summary["edges"])}
    return stats, errors.keys(), observed, exp, pred


def _paired_deltas(exp, pred, control, rng):
    """Vectorised Kendall tau-b. A tied pair contributes zero to the numerator and its own untied count."""
    n = len(exp)
    draw = rng.integers(0, n, (DRAWS, n))
    i, j = np.triu_indices(n, k=1)
    a, b = draw[:, i], draw[:, j]
    measured = np.sign(exp[a] - exp[b])

    def tau(values):
        predicted = np.sign(values[a] - values[b])
        denom = np.sqrt(np.count_nonzero(measured, axis=1) * np.count_nonzero(predicted, axis=1))
        return np.divide((predicted * measured).sum(axis=1), denom, where=denom > 0, out=np.full(DRAWS, np.nan))

    return tau(pred) - tau(control)


def _interval(deltas):
    """No imputation for a draw with undefined rank correlation on either side of the comparison."""
    defined = deltas[np.isfinite(deltas)]
    return {"seed": SEED, "draws": DRAWS, "defined": len(defined),
            "delta_tau_ci95": np.percentile(defined, [2.5, 97.5]).tolist() if len(defined) else None}


def score(summaries: dict[str, dict], control: dict[str, dict]) -> dict:
    """Score one protocol against the control. All differences are candidate minus control.

    Use the same ordered draws for every comparison. A macro draw needs a defined paired
    difference on every target, so a tied sample never changes the target weights.
    """
    if not summaries or summaries.keys() != control.keys():
        raise ValueError("candidate and control need the same nonempty set of targets")
    rng = np.random.default_rng(SEED)
    targets, draws = {}, []
    for name in sorted(summaries):
        try:
            candidate, edges, observed, exp, pred = _target(summaries[name])
            baseline, other_edges, other_observed, _, ref = _target(control[name])
            if edges != other_edges or observed != other_observed:
                raise ValueError("directed maps or experimental values differ")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{name} cannot be scored ({exc})") from exc
        delta = _paired_deltas(exp, pred, ref, rng)
        draws.append(delta)
        targets[name] = {**candidate, "delta_tau": candidate["tau"] - baseline["tau"],
                         "paired_bootstrap": _interval(delta)}
    measures = ("tau", "edge_rmse", "delta_tau", "centered_dg_rmse", "spearman")
    means = {k: math.fsum(t[k] for t in targets.values()) / len(targets) for k in measures}
    return {**means, "warnings": sum(t["warnings"] for t in targets.values()), "targets": targets,
            "paired_bootstrap": _interval(np.mean(draws, axis=0))}
