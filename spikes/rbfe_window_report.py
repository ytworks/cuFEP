"""Read the REST2 initial-window comparison without launching calculations.

    scripts/in_docker.sh python spikes/rbfe_window_report.py [ROOT] [--scope full]

The pilot selects four directed edges, even when the full network has finished.
Only full reports fit ligand free energies, independently for each complete arm.
"""
from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
from pathlib import Path

import numpy as np
import yaml
from gamd_report import (
    BOOTSTRAPS,
    SEED,
    arm_dg,
    interval,
    network_scores,
    number,
    paired_scores,
    predictions,
    reference,
)
from rbfe_windows import PILOT, ROOT, baseline_dirs, check_config, check_origin, validate_legs

from cufep.benchmarks.relative import FEPPLUS_SETTINGS, oriented, published_edges
from cufep.benchmarks.runner import read_reference
from cufep.benchmarks.stats import centred, metrics
from cufep.engine.protocol import rest2_scale_along_leg
from cufep.files import publish_text
from cufep.workflow import KCAL

ARMS = {"w9": 9, "w12": 12, "w16": 16}


def leg_details(leg, schedule, result):
    p = schedule["provenance"]
    initial = p["initial_lambda"]["morph"]
    scales = [rest2_scale_along_leg(["morph"], "morph", x, schedule["rest2_scale"]) for x in initial]
    swaps = [x for x in leg["swap_acceptance_neighbour"] or [] if x is not None]
    gap = result["analysis"].get("forward_reverse_gap")
    leg.update(initial_windows=len(initial), initial_lambdas=initial, production_lambdas=schedule["windows"]["morph"],
               net_added=leg["n_states"] - len(initial), windows_simulated=p["windows_simulated"],
               initial_peak=max(scales), production_peak=max(result["run"]["rest2"]["scale_of_window"]),
               min_swap=min(swaps, default=None), forward_reverse_gap_kcal_mol=None if gap is None else gap / KCAL)


def read_arm(root, target, arm, truth, selected):
    """The 9-window pilot and remainder must have disjoint summaries, in their original directions."""
    n = ARMS[arm]
    previous = PILOT[target][0]
    sources = [(root, arm, "new", truth)]
    if n == 9:
        pilot, full = baseline_dirs(root)
        sources = [(pilot, "rest2", "pilot", {previous: truth[previous]}),
                   (full, "rest2", "full", {k: v for k, v in truth.items() if k != previous})]
    rows = {}
    for source, folder, origin, expected in sources:
        directory = source / "rbfe" / target / folder
        config = directory / "resolved_config.yaml"
        if config.is_file():
            check_config(yaml.safe_load(config.read_text()), target, n)
        # A restricted benchmark still writes rows for all the other edges in its network.
        for row in predictions(directory, "rbfe", "rest2", expected, full=True):
            name = row["id"]
            if name not in selected:
                continue
            row.update(arm=arm, source=origin, initial_windows=n)
            if row["complete"] and not row["failures"] and all(row["legs"].values()):
                for key, (schedule, result) in validate_legs(directory, name, n).items():
                    leg_details(row["legs"][f"0/{key}"], schedule, result)
            else:
                # A stale summary after an interrupted run must never contribute a prediction.
                row.update(complete=False, prediction=None, se=None, error=None,
                           failures=row["failures"] or "missing leg")
            rows[name] = row
    return {k: rows[k] for k in selected}


def paired(done, truth, ids, extra=None):
    values = {arm: [rows[k]["prediction"] for k in ids] for arm, rows in done.items()}
    values.update(extra or {})
    scores, differences = paired_scores(values, [truth[k] for k in ids]) if ids else ({}, {})
    for arm, s in scores.items():
        s["max_abs_error"] = max(abs(v - truth[k]) for k, v in zip(ids, values[arm]))
    return {"common": ids, "scores": scores, "differences": differences}


def published_comparison(target, done, truth, common):
    """Match the public map by record and orient both predictions to the benchmark B minus A."""
    edges = published_edges(target)
    matched = {}
    for name in truth:
        a, b = name.split("~")
        if edge := edges.get(frozenset((a, b))):
            matched[name] = {method: oriented(edge[method + "_ddg"], edge, a, b) for method in ("bennett", "ccc")}
            matched[name].update(bennett_se=edge["bennett_se"], ccc_se=edge["ccc_se"], reversed=edge["ligand_a"] != a)
    ids = [k for k in common if k in matched]
    extra = {method: [matched[k][method] for k in ids] for method in ("bennett", "ccc")}
    return {"edges": matched, **paired(done, truth, ids, extra)}


def ligand_results(root, target, done, truth):
    pilot, full = baseline_dirs(root)
    dg = {}
    for arm, rows in done.items():
        network = None
        if len(rows) == len(truth):
            folder = "rest2" if arm == "w9" else arm
            records = [dict(r, arm=folder) for r in rows.values()]
            network = network_scores(target, records, full if arm == "w9" else root, pilot, include_ligands=True)
        dg[arm] = arm_dg("rbfe", truth, rows, network)
        if network:
            dg[arm]["cycles"] = network["cycles"]
    ref = read_reference(target)
    exp = [r["exp"] for r in ref.values()]
    pub = centred([r["fepplus"] for r in ref.values()], exp)
    dg["fepplus"] = {"scores": metrics(pub, exp), "rows": [
        {"id": k, "experiment": y, "prediction": x, "error": x - y, "se": None, "sd": None}
        for k, x, y in zip(ref, pub, exp)]}
    # Refit the arbitrary offset on the ligands of each bootstrap draw.
    idx = np.random.default_rng(SEED).integers(0, len(exp), (BOOTSTRAPS, len(exp)))
    draws = {}
    for arm, result in dg.items():
        if result["scores"]:
            errors = {r["id"]: r["error"] for r in result["rows"]}
            rmse = np.std(np.array([errors[k] for k in ref])[idx], axis=1)
            draws[arm] = rmse
            result["scores"]["rmse_ci95"] = np.percentile(rmse, [2.5, 97.5]).tolist()
            result["scores"]["max_abs_error"] = max(map(abs, errors.values()))
    differences = {}
    for a, b in itertools.combinations(draws, 2):
        # Pair by ligand even if the two networks listed their compounds in a different order.
        before, after = ({r["id"]: abs(r["error"]) for r in dg[arm]["rows"]} for arm in (a, b))
        differences[f"{b} - {a}"] = {
            "rmse": dg[b]["scores"]["rmse"] - dg[a]["scores"]["rmse"],
            "rmse_ci95": np.percentile(draws[b] - draws[a], [2.5, 97.5]).tolist(),
            "absolute_error_change": {k: after[k] - before[k] for k in ref}}
    return dg, differences


def totals(rows):
    legs = [leg for row in rows for leg in row["legs"].values()]
    return {"n": len(rows), "not_reliable": sum(bool(r["not_reliable"]) for r in rows),
            "few_samples": sum(bool(r["few_samples"]) for r in rows),
            "production_windows": sum(leg["n_states"] for leg in legs),
            "net_added": sum(leg["net_added"] for leg in legs),
            "md_ns": {key: sum(leg["md_ns"][key] for leg in legs) for key in
                      ("production", "hrex_including_production", "setup", "adaptive", "total")}}


def compare(root, target, scope):
    # The original A2A pilot used unrounded experimental values. Use ligands.csv for every arm.
    full = reference("rbfe", target, "full")
    expected = list(PILOT[target] if scope == "pilot" else full)
    truth = {k: full[k] for k in expected}
    series = {arm: read_arm(root, target, arm, full, expected) for arm in ARMS}
    rows = [series[a][k] for k in expected for a in ARMS]
    done = {arm: {k: r for k, r in data.items() if r["complete"]} for arm, data in series.items()}
    common = [k for k in expected if all(k in data for data in done.values())]
    for row in rows:
        row["paired"] = row["id"] in common
    out = {"target": target, "expected": expected, "rows": rows, "coverage": {a: len(d) for a, d in done.items()},
           "totals": {a: totals(list(d.values())) for a, d in done.items()}, **paired(done, truth, common),
           "dg": {}, "sensitivity": {}, "fepplus": published_comparison(target, done, truth, common)}
    if scope == "full":
        out["baseline"] = paired({"w9": done["w9"]}, truth, list(done["w9"]))
        # A2A stopped with only the pilot at 16. Keep all 21 edges for the 9 vs 12 comparison.
        complete = {a: rows for a, rows in done.items() if len(rows) == len(expected)}
        if 1 < len(complete) < len(done):
            out["complete_arms"] = paired(complete, truth, expected)
        flagged = {r["id"] for r in rows if r["not_reliable"] or r["few_samples"]}
        out["sensitivity"] = {
            "without_flags": paired(done, truth, [k for k in common if k not in flagged]),
            "eight_gpus": paired(done, truth, [k for k in common if k != PILOT[target][0]])}
        out["dg"], out["dg_differences"] = ligand_results(root, target, done, truth)
        if len(common) == len(expected):
            # Refit every arm after removing the same edge, retaining all ligands.
            kept = out["sensitivity"]["eight_gpus"]["common"]
            reduced = {a: {k: rows[k] for k in kept} for a, rows in done.items()}
            fits, diffs = ligand_results(root, target, reduced, {k: truth[k] for k in kept})
            out["sensitivity"]["eight_gpus"].update(dg=fits, dg_differences=diffs)
    return out


def score_lines(title, data):
    lines = [f"### {title}", ""]
    for arm, s in data["scores"].items():
        lines.append(f"- {arm} (n={int(s['n'])}) RMSE {number(s['rmse'])}{interval(s.get('rmse_ci95'))}, "
                     f"MAE {number(s['mue'])}, mean signed error {number(s['mean_signed_error'])}, "
                     f"max |error| {number(s['max_abs_error'])}, τ {number(s['kendall_tau'])}, "
                     f"Pearson R² {number(s['pearson_r2'])}.")
    for label, d in data.get("differences", {}).items():
        text = f"- {label} ΔRMSE {number(d['rmse'])}{interval(d['rmse_ci95'])}."
        if "absolute_error_change" in d:
            change = d["absolute_error_change"]
            text += f" Smaller absolute error for {sum(x < 0 for x in change.values())}/{len(change)} ligands."
        lines.append(text)
    if not data["scores"]:
        lines.append("No common results.")
    return lines + [""]


def ligand_lines(title, results):
    scores = {a: d["scores"] for a, d in results["dg"].items() if d["scores"]}
    lines = score_lines(title, {"scores": scores, "differences": results["dg_differences"]})
    return lines + [f"- {a} has no network estimate. {d['reason']}."
                    for a, d in results["dg"].items() if not d["scores"]]


def legs(group):
    for r in group["rows"]:
        if r["complete"]:
            for key, leg in r["legs"].items():
                yield {"target": group["target"], "id": r["id"], "arm": r["arm"], "leg": key.split("/")[1],
                       **leg, "summed_production_ns": leg["md_ns"]["production"],
                       **{f"{k}_ns": v for k, v in leg["md_ns"].items() if k != "production"}}


def markdown(scope, groups):
    lines = [f"# REST2 initial windows · {scope}", "",
             "One run per directed edge. ΔΔG is B − A, error is prediction minus experiment (kcal/mol). "
             "SE is from one calculation. Paired scores include flagged edges complete in all three arms. "
             "MD totals cover completed edges including setup, adaptive sampling and replica exchange, "
             "excluding retries.", "",
             f"Comparison with {FEPPLUS_SETTINGS}. Bennett is the direct estimate and CCC is cycle corrected.", ""]
    if scope == "pilot":
        lines += ["The selected edges do not estimate accuracy on the full targets.", ""]
    else:
        lines += [f"95% intervals use {BOOTSTRAPS:,} draws (seed {SEED}), paired by edge for ΔΔG and by ligand "
                  "for ΔG. Ligands in the same network share edges. "
                  "Intervals describe the sample and do not quantify run-to-run variation. Ligand ΔG requires "
                  "a complete network per arm. Predictions are shifted to the experimental mean for each draw "
                  "of ligands. Network SE is relative to the mean.", ""]
    for g in groups:
        lines += [f"## {g['target'].upper()} · {len(g['common'])}/{len(g['expected'])} paired edges", ""]
        for arm, t in g["totals"].items():
            lines.append(f"- {arm} completed {t['n']} edges, {t['not_reliable']} NOT RELIABLE, "
                         f"{t['few_samples']} with few samples. {t['production_windows']} production windows "
                         f"({t['net_added']:+d} added), {t['md_ns']['production']:.2f} ns production, "
                         f"{t['md_ns']['total']:.2f} ns total MD.")
        lines += ["", "| Edge | Arm | Exp | ΔΔG | Error | SE | NOT RELIABLE | Few samples | Incomplete |",
                  "|---|---|---:|---:|---:|---:|---|---|---|"]
        for r in g["rows"]:
            values = " | ".join(number(r[k]) for k in ("experiment", "prediction", "error", "se"))
            lines.append(f"| {r['id']} | {r['arm']} | {values} | {', '.join(r['not_reliable'])} | "
                         f"{', '.join(r['few_samples'])} | {r['failures'] or ''} |")
        lines += ["", "| Edge | Arm | Leg | Windows | REST2 peak | Min overlap | Min used | Fewest samples | "
                  "Min swap | Round trips | MD (ns) |", "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
        for leg in legs(g):
            values = " | ".join(number(leg[k]) for k in ("min_overlap", "min_overlap_used",
                                "fewest_independent_samples", "min_swap", "round_trips", "total_ns"))
            lines.append(f"| {leg['id']} | {leg['arm']} | {leg['leg']} | {leg['initial_windows']} → "
                         f"{leg['n_states']} | {leg['initial_peak']:.2f} → {leg['production_peak']:.2f} | {values} |")
        if "complete_arms" in g:
            lines += ["", *score_lines("ΔΔG across all edges for completed arms", g["complete_arms"])]
        lines += ["", *score_lines("ΔΔG on edges shared by all three arms", g),
                  *score_lines("ΔΔG on common published edges", g["fepplus"])]
        if scope == "full":
            if g["baseline"]["common"] != g["common"]:
                lines += score_lines("Historical ΔΔG on all available 9-window edges", g["baseline"])
            lines += score_lines("Excluding edges flagged in any arm", g["sensitivity"]["without_flags"])
            lines += score_lines("Excluding the original seven-GPU edge", g["sensitivity"]["eight_gpus"])
            if "dg" in g["sensitivity"]["eight_gpus"]:
                lines += ligand_lines("ΔG refit without the historical seven-GPU edge", g["sensitivity"]["eight_gpus"])
            lines += ligand_lines("Mean-aligned ΔG", g)
            lines += ["", "| Ligand | Arm | Exp | ΔG | Error | SE |", "|---|---|---:|---:|---:|---:|"]
            for arm, d in g["dg"].items():
                for r in d["rows"]:
                    values = " | ".join(number(r[k]) for k in ("experiment", "prediction", "error", "se"))
                    lines.append(f"| {r['id']} | {arm} | {values} |")
            lines.append("")
    return "\n".join(lines)


def write_csv(path, columns, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=columns.split())
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                         for k, v in row.items() if k in writer.fieldnames})
    publish_text(path, stream.getvalue())


def report(root=ROOT, scope="pilot"):
    root = Path(root)
    if scope not in ("pilot", "full"):
        raise ValueError(f"Unknown scope {scope}")
    check_origin(root)
    groups = [compare(root, target, scope) for target in PILOT]
    data = {"scope": scope, "groups": groups, "seed": SEED, "bootstraps": BOOTSTRAPS if scope == "full" else 0}
    publish_text(root / f"{scope}.json", json.dumps(data, indent=2, allow_nan=False))
    common = "target id arm experiment prediction error se"
    write_csv(root / f"{scope}.csv", common + " source complete paired initial_windows not_reliable few_samples "
              "failures bennett bennett_se ccc ccc_se reversed",
              (dict(r, target=g["target"], **g["fepplus"]["edges"].get(r["id"], {}))
               for g in groups for r in g["rows"]))
    write_csv(root / f"{scope}_legs.csv", "target id arm leg backend timestep_fs initial_windows n_states net_added "
              "initial_lambdas production_lambdas initial_peak production_peak windows_simulated production_ns "
              "summed_production_ns hrex_including_production_ns setup_ns adaptive_ns total_ns "
              "min_overlap min_overlap_used fewest_independent_samples min_swap round_trips "
              "forward_reverse_gap_kcal_mol notes",
              (r for g in groups for r in legs(g)))
    if scope == "full":
        write_csv(root / "full_dg.csv", common,
                  (dict(r, target=g["target"], arm=a) for g in groups for a, d in g["dg"].items() for r in d["rows"]))
    publish_text(root / f"{scope}.md", markdown(scope, groups))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path, default=ROOT, nargs="?")
    parser.add_argument("--scope", choices=("pilot", "full"), default="pilot")
    args = parser.parse_args()
    report(args.root, args.scope)
