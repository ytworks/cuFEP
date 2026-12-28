"""P4 of #45, reanalyse just the saved 12-window calculations of #43.

    scripts/in_docker.sh python spikes/rbfe_weighting.py

No sampling or editing of the input runs. One edge estimate per independent
observation. Paule & Mandel (1982), section 8, eq. 8, doi:10.6028/jres.087.022.
Our design matrix is the oriented incidence matrix with one redundant column.
We find the nonnegative root by bracketing rather than the paper's iteration.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from dataclasses import replace
from pathlib import Path

import networkx as nx
import numpy as np
from gamd_report import BOOTSTRAPS, SEED, network_scores, reference
from rbfe_window_report import legs, published_comparison, read_arm, write_csv
from rbfe_windows import ORIGIN, ROOT
from scipy.optimize import brentq
from scipy.stats import rankdata

from cufep.benchmarks.relative import openfe_results, oriented
from cufep.benchmarks.runner import read_reference
from cufep.benchmarks.stats import centred, metrics
from cufep.files import publish, publish_text
from cufep.rbfe.network import Edge, cycle_closures, ligand_dg
from cufep.rbfe.run import edge_result
from cufep.workflow import record_digest

OUTPUT = Path("runs/rbfe_accuracy/weighting")
PILOT = {"tyk2": ("ejm_55~ejm_54", "ejm_49~ejm_50", "jmc_28~jmc_30", "ejm_50~ejm_48"),
         "a2a": ("4o~4e", "4d~4f", "4a~4o", "4b~4e")}


def connected(ligands, edges):
    graph = nx.Graph()
    graph.add_nodes_from(ligands)
    for edge in edges:
        a, b = edge.ligand_a, edge.ligand_b
        if a == b or a not in ligands or b not in ligands or graph.has_edge(a, b):
            raise ValueError(f"unknown, self or repeated edge {edge.name}")
        if not math.isfinite(edge.ddg) or not math.isfinite(edge.se) or edge.se <= 0:
            raise ValueError(f"{edge.name} needs a finite estimate and positive finite SE")
        graph.add_edge(a, b)
    return nx.is_connected(graph)


def adjust(edges, v):
    return [replace(e, se=math.sqrt(e.se**2 + v)) for e in edges]


def extra_variance(ligands, edges):
    """The fitted differences depend on v too. No experimental values enter Q."""
    if not connected(ligands, edges):
        raise ValueError("disconnected network")
    df = len(edges) - len(ligands) + 1
    if not df:
        return None

    def residual(v):
        weighted = adjust(edges, v)
        g = ligand_dg(ligands, weighted, {})["values"]
        return sum(((e.ddg - (g[e.ligand_b][0] - g[e.ligand_a][0])) / e.se)**2 for e in weighted) - df

    if residual(0) <= 0:
        return 0.0
    # With the all-zero candidate fit, Q(v) <= sum(ddg**2) / v.
    return brentq(residual, 0, sum(e.ddg**2 for e in edges) * 2 / df, xtol=np.finfo(float).tiny)


def fit(exp, edges):
    names = list(exp)
    v = extra_variance(names, edges)
    series = {"inverse": edges}
    if v is not None:
        series["adjusted"] = adjust(edges, v)
    series["equal"] = [replace(e, se=1.0) for e in edges]
    rows = []
    for label, weighted in series.items():
        values = ligand_dg(names, weighted, exp)["values"]
        ranks = rankdata([values[name][0] for name in names])
        for name, rank in zip(names, ranks):
            dg, se = values[name]
            rows.append(dict(arm=label, id=name, rank=float(rank), experiment=exp[name], prediction=dg,
                             error=dg - exp[name], se=None if label == "equal" else se))
    weights = {e.name: {k: 1 / arm[i].se**2 for k, arm in series.items()} for i, e in enumerate(edges)}
    return dict(df=len(edges) - len(names) + 1, v=v, weights=weights, ligands=rows,
                cycles=cycle_closures(edges))


def draws(x, y, centre):
    """Statistics by draw. Tau-b uses pair signs, with ties omitted from the respective norms."""
    error = x - y
    if centre:
        error -= error.mean(axis=1, keepdims=True)
    i, j = np.triu_indices(x.shape[1], 1)
    dx, dy = np.sign(x[:, i] - x[:, j]), np.sign(y[:, i] - y[:, j])
    a, b = x - x.mean(axis=1, keepdims=True), y - y.mean(axis=1, keepdims=True)

    def cosine(p, q):
        d = np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1)
        return np.divide((p * q).sum(axis=1), d, out=np.full(len(d), np.nan), where=d > 0)

    r = cosine(a, b)
    r[(np.ptp(x, axis=1) == 0) | (np.ptp(y, axis=1) == 0)] = np.nan
    return dict(rmse=np.sqrt(np.mean(error**2, axis=1)), mue=np.mean(abs(error), axis=1),
                mean_signed_error=error.mean(axis=1), max_abs_error=abs(error).max(axis=1),
                kendall_tau=cosine(dx, dy), pearson_r2=r**2)


def compare(predictions, truth, *, centre):
    """Same draw of ligands (or edges) in each arm. Re-centre in each ligand draw."""
    y = np.asarray(truth)
    idx = np.random.default_rng(SEED).integers(0, len(y), size=(BOOTSTRAPS, len(y)))
    series, points = {}, {}
    for key, values in predictions.items():
        x = centred(values, y) if centre else np.asarray(values)
        if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("unmatched or non-finite values")
        series[key] = draws(x[idx], y[idx], centre)
        points[key] = dict(metrics(x, y), max_abs_error=float(np.max(abs(x-y))))
    for a, b in itertools.combinations(predictions, 2):
        key = f"{b} - {a}"
        series[key] = {m: series[b][m] - series[a][m] for m in series[a]}
        points[key] = {m: None if None in (points[b][m], points[a][m]) else points[b][m] - points[a][m]
                       for m in series[a]}
    out = {}
    for label, stats in series.items():
        out[label] = {}
        for metric, samples in stats.items():
            valid = samples[np.isfinite(samples)]
            out[label][metric] = dict(value=points[label][metric], undefined=len(samples) - len(valid),
                                      ci95=np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None)
    return out


def evaluate(exp, rows, public=None):
    edges = [Edge(*r["id"].split("~"), r["prediction"], r["se"]) for r in rows]
    results = dict(edges=[e.name for e in edges],
                   ddg=compare({"w12": [e.ddg for e in edges]}, [r["experiment"] for r in rows], centre=False))
    if not connected(exp, edges):
        return dict(results, dg=None, reason="remaining edges do not connect the original ligand set")
    data = fit(exp, edges)
    values = {arm: [r["prediction"] for r in data["ligands"] if r["arm"] == arm]
              for arm in data["weights"][edges[0].name]}
    values.update(public or {})
    return dict(results, **data, dg=compare(values, list(exp.values()), centre=True))


def verify_sources(directory, row):
    name = row["id"]
    unit = directory / "edges" / name
    prep = json.loads((unit / "prep" / "prep.json").read_text())
    digest = record_digest(prep["made_from"])
    if not digest or name != f"{prep['ligand_a']}~{prep['ligand_b']}":
        raise ValueError(f"{name}: wrong preparation")
    current = edge_result(unit, *name.split("~"), repeats=1)
    if current["conditions"] != row["conditions"]:
        raise ValueError(f"{name}: stale conditions")
    for label, leg in row["legs"].items():
        result = json.loads((unit / "repeat_0" / label.split("/")[1] / "result.json").read_text())
        if result["prepared_systems_sha256"] != digest:
            raise ValueError(f"{name}: {label} from different preparation")
        leg["prepared_systems_sha256"] = digest
        leg["independent"] = result["analysis"]["window_effective_samples"]
        for method, prefix in (("gcmc", "insertions_"), ("gcmc", "deletions_"), ("terminal_flip", "")):
            counts = leg.get(method)
            if counts:
                counts[prefix + "rates"] = [n / d if d else None for n, d in
                                            zip(counts[prefix + "accepted"], counts[prefix + "attempted"], strict=True)]


def analyse(root, target):
    truth = reference("rbfe", target, "full")
    records = read_arm(root, target, "w12", truth, list(truth))
    rows = list(records.values())
    missing = [r["id"] for r in rows if not r["complete"]]
    if missing:
        raise ValueError(f"{target}: cannot reproduce #43, missing {missing}")
    for row in rows:
        verify_sources(root / "rbfe" / target / "w12", row)
    # Check the actual per-ligand identities, edge conditions and SE before reweighting.
    check = network_scores(target, rows, root, None)
    if check["centred_dg"] is None:
        raise ValueError(check.get("reason", "incomplete network"))
    ref = read_reference(target)
    exp = {k: r["exp"] for k, r in ref.items()}
    pub = {"published": [r["fepplus"] for r in ref.values()]}
    of, of_edges = openfe_results(target)
    if of:
        pub["openfe"] = [of[k]["dg"] for k in exp]
    main = evaluate(exp, rows, pub)
    matched = published_comparison(target, {"w12": records}, truth, list(truth))
    for r in rows:
        r.update(matched["edges"].get(r["id"], {}))
        if of_edges:
            a, b = r["id"].split("~")
            other = of_edges[frozenset((a, b))]
            r.update(openfe=oriented(other["ddg"], other, a, b), openfe_sd=other["error"])
    if of_edges:
        main["openfe_edges"] = compare({k: [r[f] for r in rows] for k, f in
                                       (("w12", "prediction"), ("openfe", "openfe"))}, list(truth.values()),
                                      centre=False)
    flagged = {r["id"] for r in rows if r["not_reliable"] or r["few_samples"]}
    sensitivity = {k: evaluate(exp, [r for r in rows if r["id"] not in excluded])
                   for k, excluded in (("without_flags", flagged), ("without_pilot", PILOT[target]))}
    return dict(target=target, rows=rows, main=main, published=matched, sensitivity=sensitivity)


def plot(path, groups):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(groups), 3, figsize=(12, 7), layout="constrained")
    for (left, middle, right), group in zip(axes, groups):
        main, rows = group["main"], group["rows"]
        left.scatter([r["experiment"] for r in rows], [r["prediction"] for r in rows], color="#225c8d")
        left.set_ylabel(f"{group['target'].upper()} prediction (kcal/mol)")
        for arm, color in zip(("inverse", "adjusted", "equal"), ("#234d73", "#c35316", "#008479")):
            points = [r for r in main["ligands"] if r["arm"] == arm]
            middle.scatter([r["experiment"] for r in points], [r["prediction"] for r in points],
                           facecolors="none", edgecolors=color, label=arm)
            if arm == "inverse":
                baseline = {r["id"]: abs(r["error"]) for r in points}
            else:
                right.plot([abs(r["error"]) - baseline[r["id"]] for r in points], "o", ms=4, color=color, label=arm)
        middle.legend(frameon=False, fontsize=8)
        right.axhline(0, color="0.5", lw=0.8)
        right.set(xlabel="Ligand index in reference table", title="Change in |ΔG error| (kcal/mol)")
        for ax, name in [(left, "ΔΔG"), (middle, "Mean-aligned ΔG")]:
            lo, hi = ax.get_xlim(), ax.get_ylim()
            limits = (min(lo[0], hi[0]), max(lo[1], hi[1]))
            ax.plot(limits, limits, "--", lw=0.8, color="0.5")
            ax.set(xlim=limits, ylim=limits, xlabel="Experiment (kcal/mol)", title=name)
    publish(path, lambda tmp: fig.savefig(tmp, format="png", dpi=150))
    plt.close(fig)


def markdown(groups):
    def interval(s):
        lo, hi = s["ci95"]
        return f"{s['value']:+.4f} [{lo:+.4f}, {hi:+.4f}]"

    lines = ["# P4 · Saved adaptive w12 runs of #43", "",
             f"One calculation per edge, 5 ns/window. Image of {ORIGIN['commit']}. "
             "All energies in kcal/mol. SE for adjusted ΔG is conditional on the fitted extra variance. "
             "Equal weighting supplies no SE. Each comparison uses 2,000 paired bootstrap draws "
             "(seed 0) of edges for ΔΔG or ligands for ΔG, refitting the offset in each ligand draw. "
             "Intervals describe composition sensitivity, not variation between runs. "
             "Published Bennett and cycle-corrected predictions use matched edges. "
             "The separate OpenFE comparison uses the published TYK2 means (11 windows, three runs).", "",
             "![Agreement and change in absolute error](weighting.png)", ""]
    for group in groups:
        m, pub = group["main"], group["published"]
        lines += [f"## {group['target'].upper()}", "",
                  f"{len(m['edges'])} edges, {m['df']} independent cycles, v = {m['v']:.7f} (kcal/mol)².",
                  f"Raw ΔΔG RMSE {interval(m['ddg']['w12']['rmse'])} for all three fits.",
                  f"Matched published edges ({len(pub['common'])}), RMSE " +
                  ", ".join(f"{k} {v['rmse']:.4f}" for k, v in pub["scores"].items()) + ".", "",
                  "| ΔG | RMSE [95%] | MAE | Kendall τ | Pearson r² |", "|---|---|---|---|---|"]
        for key in ("inverse", "adjusted", "equal", "adjusted - inverse", "equal - inverse", "published", "openfe"):
            if key in m["dg"]:
                s = m["dg"][key]
                lines.append(f"| {key} | {interval(s['rmse'])} | {s['mue']['value']:.4f} | "
                             f"{s['kendall_tau']['value']:.4f} | {s['pearson_r2']['value']:.4f} |")
        lines += [""]
        for key, sub in group["sensitivity"].items():
            dg = (f"adjusted − inverse ΔG RMSE {interval(sub['dg']['adjusted - inverse']['rmse'])}"
                  if sub["dg"] else sub["reason"])
            lines.append(f"- {key}, {len(sub['edges'])} edges, ΔΔG RMSE {interval(sub['ddg']['w12']['rmse'])}, {dg}.")
        lines.append("")
    return "\n".join(lines)


def report(root=ROOT, out=OUTPUT):
    origin = json.loads((root / "origin.json").read_text())
    if any(origin[k] != v for k, v in ORIGIN.items()):
        raise ValueError(f"{root}: unexpected origin of w12")
    groups = [analyse(root, t) for t in PILOT]
    out.mkdir(parents=True, exist_ok=True)
    data = dict(source=str(root), origin=origin, seed=SEED, draws=BOOTSTRAPS, groups=groups)
    publish_text(out / "weighting.json", json.dumps(data, indent=2, allow_nan=False))
    write_csv(out / "edges.csv", "target id experiment prediction error se not_reliable few_samples "
              "inverse adjusted equal bennett bennett_se ccc ccc_se reversed openfe openfe_sd",
              (dict(r, target=g["target"], **g["main"]["weights"][r["id"]]) for g in groups for r in g["rows"]))
    write_csv(out / "ligands.csv", "target id arm rank experiment prediction error se",
              (dict(r, target=g["target"]) for g in groups for r in g["main"]["ligands"]))
    write_csv(out / "legs.csv", "target id leg backend timestep_fs n_states initial_lambdas production_lambdas "
              "min_overlap min_overlap_used fewest_independent_samples min_swap swap_acceptance_neighbour "
              "round_trips independent gcmc terminal_flip notes prepared_systems_sha256",
              (row for g in groups for row in legs(g)))
    plot(out / "weighting.png", groups)
    publish_text(out / "weighting.md", markdown(groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report(args.root, args.out)
