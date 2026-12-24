"""Compare existing GaMD pilot or full results. No simulations are launched.

    scripts/in_docker.sh python spikes/gamd_report.py runs/gamd_<sha12>
    scripts/in_docker.sh python spikes/gamd_report.py FULL --scope full --pilot-root PILOT
    scripts/in_docker.sh python spikes/gamd_report.py FULL --scope full --protocol rbfe --pilot-root PILOT

Both roots hold {abfe,rbfe}/{tyk2,a2a}/ARM. With --pilot-root the full runs must omit
the pilot compounds. Only their approved arms are read from the original pilot runs.
The full report also writes full_dg.csv with raw ABFE and mean-matched RBFE ligand estimates.
With --protocol rbfe only the RBFE results are read and all output names start with rbfe.
"""
from __future__ import annotations

import argparse
import csv
import io
import itertools
import json
import tempfile
from pathlib import Path

import numpy as np
import yaml
from gamd_pilot import ARMS, PILOT, REPEATS

from cufep.benchmarks.runner import data_root, read_reference
from cufep.benchmarks.stats import metrics
from cufep.files import publish, publish_text

BOOTSTRAPS = 2000
SEED = 0
DG_COLUMNS = ("id", "experiment", "prediction", "error", "se", "sd")
ARM_LABELS = {"no_rest2": "No REST2", "rest2": "REST2", "gamd": "GaMD"}


def reference(protocol, target, scope):
    exp = {k: r["exp"] for k, r in read_reference(target).items()}
    if protocol == "rbfe":
        mapping = data_root() / "benchmarks" / "results" / f"{target}_rbfe" / "network.json"
        exp = {f"{a}~{b}": exp[b] - exp[a] for a, b in json.loads(mapping.read_text())["edges"]}
    case = PILOT[protocol][target]
    return exp if scope == "full" else {case: exp[case]}


def md_ns(directory, result, config):
    """MD estimates for the benchmark defaults, in ns summed over all windows of this leg."""
    production = result["n_states"] * result["production_ns"]
    hrex = production * result["n_iterations_stored"] / result["analysis"]["n_iterations_used"]
    boost = result.get("gamd")
    calibration = boost["n_calibrated"] * boost["calibration_ps"] / 1000 if boost else 0
    out = {"production": production, "hrex_including_production": hrex, "calibration": calibration}
    schedule = directory / "schedule.yaml"
    if not config or not schedule.is_file():
        return out
    # Both protocols in the pilot use adaptive placement, with a walk at the first iteration.
    p = yaml.safe_load(schedule.read_text())["provenance"]
    if p.get("start_configurations") != "walk" or "windows_simulated" not in p:
        return out
    start = 1 + sum(n - 1 for n in p["initial_windows"].values())
    als = start * p["walk_ps"] + p["windows_simulated"] * (p["window_ps_integrated"] + p["equilibration_ps_integrated"])
    pre = config["sampling"]["pre_equilibration"][directory.name]
    # pre_equilibrate starts with 5,000 steps at 1 fs before the configured NVT.
    setup = 0.005 + pre["nvt_ns"] + pre["npt_ns"]
    if directory.name == "solvent":
        setup += pre["md_ns"]
    else:
        if config["membrane"]["enabled"]:
            # run_pre_equilibration doubles the NPT time for a newly built bilayer.
            setup += pre["npt_ns"] + config["membrane"]["equilibration_ns"]
        if "restraints" in config:
            selection = config["restraints"]["interactions"]
            setup += selection["trajectories"] * selection["length_ns"]
    return {**out, "adaptive": als / 1000, "setup": setup, "total": setup + als / 1000 + hrex + calibration}


def diagnostics(unit, repeat, leg, config):
    from cufep.workflow import leg_state

    directory = unit / f"repeat_{repeat}" / leg
    status, result = leg_state(directory)
    if status == "missing":
        return None
    if status == "failed":
        return {"failure": result.get("error", "interrupted")}
    analysis = result["analysis"]
    fields = ("n_states", "production_ns", "md_ps", "backend", "timestep_fs", "gamd", "gamd_boost", "pocket_chi1",
              "exchange_tracking", "terminal_flip", "gcmc", "notes")
    return {**{k: result.get(k) for k in fields}, "md_ns": md_ns(directory, result, config),
            **{k: analysis.get(k) for k in ("min_overlap", "min_overlap_used", "round_trips",
                                             "swap_acceptance_neighbour")},
            "fewest_independent_samples": result["quality"]["samples"].get("counted")}


def check_settings(config, original, directory):
    for section in ("sampling", "alchemy", "lambda_schedule", "dynamics", "forcefield", "membrane",
                    "restraints", "thermodynamics", "analysis", "mapping"):
        if original.get(section) != config.get(section):
            raise ValueError(f"{directory} differs from the comparison settings in {section}")


def predictions(directory, protocol, arm, exp, *, full=False, pilot_config=None):
    """Only the summary can supply a prediction. Never infer one from leftover leg files."""
    from cufep.workflow import units_not_run

    abfe = protocol == "abfe"
    key, value = ("ligand", "dg_bind") if abfe else ("edge", "ddg")
    summary = directory / "summary.json"
    records, config, data = {}, {}, {}
    frozen = directory.parents[2] / "configs" / f"{protocol}_{directory.parent.name}_{arm}.yaml"
    if (directory / "resolved_config.yaml").is_file():
        config = yaml.safe_load((directory / "resolved_config.yaml").read_text())
    if summary.is_file():
        sampling = config["sampling"]
        if frozen.is_file():
            check_settings(config, yaml.safe_load(frozen.read_text()), directory)
        if pilot_config is not None and pilot_config.is_file():
            check_settings(config, yaml.safe_load(pilot_config.read_text()), directory)
        if (sampling["rest2"]["scale"] != (1.5 if arm == "rest2" else 1.0)
                or sampling.get("gamd", {}).get("enabled", False) != (arm == "gamd")
                or sampling["repeats"] != REPEATS[protocol] or sampling["production_ns"] != 5.0):
            raise ValueError(f"{directory} has the wrong sampling settings for {protocol}/{arm}")
        data = json.loads(summary.read_text())
        for row in data if abfe else data["edges"]:
            name = row[key]
            if name not in exp or name in records or (not abfe and name != f"{row['ligand_a']}~{row['ligand_b']}"):
                raise ValueError(f"{directory} has an unexpected or duplicate {key} {name}")
            records[name] = row
    not_run = units_not_run(directory, data) if full else {}
    for name, truth in exp.items():
        row = records.get(name, {})
        stopped = (not_run.get(name) or row.get("not_run") or row.get("not_run_reason")) if full else None
        if stopped:
            row = {}
        expected = range(REPEATS[protocol])
        ids = [r["repeat"] for r in row.get("repeats", [])]
        if len(set(ids)) != len(ids) or any(r not in expected for r in ids):
            raise ValueError(f"{directory} has unexpected or duplicate repeat IDs for {name}")
        repeats = {r["repeat"]: r[value] for r in row.get("repeats", []) if r.get(value) is not None}
        unit = directory / name if abfe else directory / "edges" / name
        legs = {f"{r}/{leg}": diagnostics(unit, r, leg, config) for r in expected for leg in ("complex", "solvent")}
        pred = row.get(value)
        complete = pred is not None and len(repeats) == len(expected)
        if frozen.is_file() or unit.exists():
            complete = complete and all(d and d.get("production_ns") == 5 and bool(d["gamd"]) == (arm == "gamd")
                                        for d in legs.values())
        failure = stopped or row.get("failed_legs") or row.get("not_combined") or row.get("inconsistent_legs")
        if not complete and not failure:
            failure = (row.get("repeats") if not abfe else None) or "missing or incomplete result"
        network = {}
        if full and not abfe:
            network = {"conditions": row.get("conditions"), "inconsistent_edges": data.get("inconsistent_edges") or []}
        yield {"id": name, "arm": arm, "complete": complete, "n": len(repeats), "experiment": truth,
               "prediction": pred, "error": None if pred is None else pred - truth,
               "sd": row.get("dg_bind_std"), "se": row.get("dg_bind_error" if abfe else "se"),
               "not_reliable": row.get("not_reliable", []), "few_samples": row.get("few_samples", []),
               "failures": failure, "repeats": repeats, "legs": legs, **network}


def paired_scores(pred, exp):
    """The same compound or directed edge is drawn for all arms. Differences are second minus first."""
    scores = {arm: metrics(values, exp) for arm, values in pred.items()}
    draws = {}
    if len(exp) >= 4:  # same minimum size as cufep benchmark report
        idx = np.random.default_rng(SEED).integers(0, len(exp), (BOOTSTRAPS, len(exp)))
        for arm, values in pred.items():
            draws[arm] = np.sqrt(np.mean((np.subtract(values, exp)[idx]) ** 2, axis=1))
            scores[arm]["rmse_ci95"] = np.percentile(draws[arm], [2.5, 97.5]).tolist()
    differences = {}
    for a, b in itertools.combinations(pred, 2):
        differences[f"{b} - {a}"] = {
            "rmse": scores[b]["rmse"] - scores[a]["rmse"],
            "rmse_ci95": np.percentile(draws[b] - draws[a], [2.5, 97.5]).tolist() if draws else None}
    return scores, differences


def network_scores(target, rows, root, pilot_root, *, include_ligands=False):
    """Fit the selected edges after checking the joint network across both source directories."""
    import networkx as nx

    from cufep.rbfe.network import Edge, cycle_closures, ligand_dg
    from cufep.rbfe.run import network_differences

    issues = list(dict.fromkeys(message for r in rows for message in r["inconsistent_edges"]))
    # The ordinary network check reads prep/prep.json under a single root. Give it a temporary
    # view of the selected edges from both roots, including the pilot's molecule digests.
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "edges"
        folder.mkdir()
        records = []
        for r in rows:
            name = r["id"]
            source = pilot_root if r["source"] == "pilot" else root
            directory = source / "rbfe" / target / r["arm"] / "edges" / name
            (folder / name).symlink_to(directory.resolve(), target_is_directory=True)
            a, b = name.split("~")
            records.append({"edge": name, "ligand_a": a, "ligand_b": b, "ddg": r["prediction"],
                            "conditions": r["conditions"]})
            if r["se"] is None or r["se"] <= 0:
                issues.append(f"{name} has no positive standard error")
        issues.extend(network_differences(tmp, records))
    if issues:
        return {"cycles": [], "centred_dg": None, "reason": ". ".join(dict.fromkeys(issues))}

    exp = {name: r["exp"] for name, r in read_reference(target).items()}
    graph = nx.Graph()
    graph.add_nodes_from(exp)
    edges = [Edge(*r["id"].split("~"), r["prediction"], r["se"]) for r in rows]
    graph.add_edges_from((e.ligand_a, e.ligand_b) for e in edges)
    result = {"cycles": cycle_closures(edges), "centred_dg": None}
    if nx.is_connected(graph):
        values = ligand_dg(list(exp), edges, exp)["values"]
        result["centred_dg"] = metrics([values[name][0] for name in exp], list(exp.values()))
        if include_ligands:
            result["ligands"] = [{"id": name, "experiment": exp[name], "prediction": dg,
                                  "error": dg - exp[name], "se": se, "sd": None} for name, (dg, se) in values.items()]
    return result


def arm_dg(protocol, expected, done, network):
    """Absolute estimates are available per ligand. A relative estimate requires every edge."""
    abfe = protocol == "abfe"
    rows = [{k: r[k] for k in DG_COLUMNS} for r in done.values()] if abfe else []
    out = {"reference": "raw ABFE" if abfe else "mean of the experimental values", "rows": rows, "scores": None}
    if len(done) < len(expected):
        out["reason"] = f"{len(done)} of {len(expected)} {'ligands' if abfe else 'edges'} complete"
    elif abfe:
        out["scores"] = metrics([r["prediction"] for r in rows], [r["experiment"] for r in rows])
    elif network["centred_dg"] is None:
        out["reason"] = network.get("reason", "The edges do not connect all ligands")
    else:
        out.update(rows=network["ligands"], scores=network["centred_dg"])
    return out


def compare(root, protocol, target, scope, pilot_root=None):
    exp = reference(protocol, target, scope)
    arms = ARMS[protocol]
    if scope == "full":
        from gamd_full import FULL_ARMS

        arms = FULL_ARMS[protocol]
    sources = [(root, exp)]
    if pilot_root is not None:
        if scope != "full":
            raise ValueError("--pilot-root requires --scope full")
        case = PILOT[protocol][target]
        # The disjoint expected sets also reject a duplicate pilot result in the full directory.
        sources = [(root, {k: v for k, v in exp.items() if k != case}), (pilot_root, {case: exp[case]})]
    rows = []
    for arm in arms:
        by_id = {}
        for source, expected in sources:
            directory = source / protocol / target / arm
            pilot_config = None
            if pilot_root and source != pilot_root:
                pilot_config = pilot_root / protocol / target / arm / "resolved_config.yaml"
            for row in predictions(directory, protocol, arm, expected, full=scope == "full", pilot_config=pilot_config):
                if scope == "full":
                    row["source"] = "pilot" if source == pilot_root else "full"
                by_id[row["id"]] = row
        rows.extend(by_id[name] for name in exp)
    done = {arm: {r["id"]: r for r in rows if r["arm"] == arm and r["complete"]} for arm in arms}
    common = [name for name in exp if all(name in done[arm] for arm in arms)]
    pred = {arm: [done[arm][name]["prediction"] for name in common] for arm in arms}
    scores, delta = {}, {}
    if common and scope == "full":
        scores, delta = paired_scores(pred, [exp[name] for name in common])
    projected, details = {}, {}
    if scope == "pilot":
        for row in rows:
            totals = [(d or {}).get("md_ns", {}).get("total") for d in row["legs"].values()]
            if row["complete"] and None not in totals:
                projected[row["arm"]] = sum(totals) * len(reference(protocol, target, "full"))
    else:
        excluded = {}
        for row in rows:
            row["paired"] = row["id"] in common
            if not row["complete"]:
                excluded.setdefault(row["id"], {})[row["arm"]] = row["failures"]
        details["excluded"] = excluded
        details["dg"] = {}
        for arm, completed in done.items():
            network = None
            if protocol == "rbfe" and len(completed) == len(exp):
                network = network_scores(target, list(completed.values()), root, pilot_root, include_ligands=True)
            if protocol == "rbfe" and common:
                if len(common) == len(exp):
                    scores[arm]["network"] = {k: v for k, v in network.items() if k != "ligands"}
                else:
                    paired = [completed[name] for name in common]
                    scores[arm]["network"] = network_scores(target, paired, root, pilot_root)
            details["dg"][arm] = arm_dg(protocol, exp, completed, network)
    return {"protocol": protocol, "target": target, "expected": list(exp), "common": common, **details,
            "projected_full_md_ns": projected,
            "coverage": {a: len(done[a]) for a in arms}, "scores": scores, "differences": delta, "rows": rows}


def number(x):
    return "—" if x is None else f"{x:.3f}"


def interval(values):
    return "" if not values else f" [{number(values[0])}, {number(values[1])}]"


def leg_table(rows):
    lines = ["| Arm | Repeat/leg | Backend | Windows | HREX (ns) | Calibration (ns) | Min overlap | Min used | "
             "Fewest samples | Min swap acceptance | Round trips |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        for name, leg in row["legs"].items():
            if leg is None or "failure" in leg:
                continue
            swaps = [x for x in leg["swap_acceptance_neighbour"] or [] if x is not None]
            md = leg["md_ns"]
            lines.append(f"| {row['arm']} | {name} | {leg['backend']} | {leg['n_states']} | "
                         f"{number(md['hrex_including_production'])} | {number(md['calibration'])} | "
                         f"{number(leg['min_overlap'])} | {number(leg['min_overlap_used'])} | "
                         f"{number(leg['fewest_independent_samples'])} | {number(min(swaps, default=None))} | "
                         f"{leg['round_trips']} |")
    return lines + [""] if len(lines) > 2 else []


def dg_table(group, rbfe_only=False):
    lines = ["### Ligand ΔG by arm", ""]
    arm_label = ARM_LABELS.get if rbfe_only else str
    for arm, result in group["dg"].items():
        if s := result["scores"]:
            lines.append(f"- {arm_label(arm)} full-arm scores for {len(result['rows'])} ligands. "
                         f"RMSE {number(s['rmse'])}, MAE {number(s['mue'])}, τ {number(s['kendall_tau'])}, "
                         f"Pearson R² {number(s['pearson_r2'])}.")
        else:
            lines.append(f"- {arm_label(arm)} has no full-arm scores. {result['reason']}.")
    rows = [(arm, row) for arm, result in group["dg"].items() for row in result["rows"]]
    if rows:
        fields = ("experiment", "prediction", "error", "se") if rbfe_only else DG_COLUMNS[1:]
        lines += ["", "| Ligand | Arm | Exp | Prediction | Error | SE |" + ("" if rbfe_only else " SD |"),
                  "|---|---|" + "---:|" * len(fields)]
        for arm, row in rows:
            values = " | ".join(number(row[k]) for k in fields)
            lines.append(f"| {row['id']} | {arm_label(arm)} | {values} |")
    return lines + [""]


def markdown(scope, groups, *, rbfe_only=False):
    arm_label = ARM_LABELS.get if rbfe_only else str
    title = "# RBFE comparison (REST2 and GaMD)" if rbfe_only else f"# GaMD comparison ({scope})"
    abfe = "" if rbfe_only else ("ABFE uses the mean of three runs. SD measures their spread. "
                                 "ABFE SE is the RMS of the individual run standard errors. ")
    lines = [title, "",
             f"Energies in kcal/mol. Errors are prediction minus experiment. {abfe}"
             "RBFE uses raw B − A edges with one calculation and its SE per edge. Incomplete rows are excluded from "
             "paired scores. NOT RELIABLE results are included.", ""]
    if scope == "full":
        comparison = "" if rbfe_only else "ABFE compares REST2 with no REST2. "
        raw = "" if rbfe_only else "ABFE lists raw values for each complete ligand. "
        lines += [f"{comparison}RBFE compares GaMD with REST2. "
                  "Paired scores use IDs complete in both arms of a target. RMSE intervals use 2,000 paired "
                  "bootstrap draws (seed 0, 95%). Edges share ligands. These descriptive intervals do not estimate "
                  "run-to-run variation.", "",
                  "Ligand ΔG scores use all cases in each arm independently, even while the other arm is pending. "
                  f"{raw}RBFE requires all edges and shifts network "
                  "estimates to match the experimental mean. Its SE measures uncertainty relative to the network mean.",
                  ""]
    fields = ("experiment", "prediction", "error") + (("se",) if rbfe_only else ("sd", "se"))
    spread = "" if rbfe_only else " SD |"
    for group in groups:
        lines += [f"## {group['protocol'].upper()} · {group['target'].upper()}", "",
                  f"All arms completed {len(group['common'])} of {len(group['expected'])} cases.", "",
                  f"| ID | Arm | Runs | Exp | Prediction | Error |{spread} SE | NOT RELIABLE | Few samples |",
                  "|---|---|---:|" + "---:|" * len(fields) + "---|---|"]
        for r in group["rows"]:
            values = " | ".join(number(r[k]) for k in fields)
            runs = str(r["n"]) if r["complete"] else f"{r['n']} (incomplete)"
            lines.append(f"| {r['id']} | {arm_label(r['arm'])} | {runs} | {values} | "
                         f"{'yes' if r['not_reliable'] else ''} | {'yes' if r['few_samples'] else ''} |")
        lines.append("")
        if scope == "full":
            lines += ["### Paired scores", ""]
            if imported := {r["id"] for r in group["rows"] if r["source"] == "pilot"}:
                lines.append(f"- The pilot covers {', '.join(sorted(imported))}.")
            for name, reasons in group["excluded"].items():
                why = ", ".join(f"{arm_label(arm)} ({reason})" for arm, reason in reasons.items())
                lines.append(f"- Paired scores exclude {name} due to incomplete results for {why}.")
        if scope == "pilot":
            lines.extend(leg_table(group["rows"]))
            if projected := group["projected_full_md_ns"]:
                lines += ["Estimated MD for the full set including the pilot, assuming the same window counts, "
                          "setup, calibration and replica exchange per case. Retries are excluded.", ""]
                lines.extend(f"- {arm} {ns:,.1f} ns" for arm, ns in projected.items())
        for arm, s in group["scores"].items():
            lines.append(f"- {arm_label(arm)} RMSE {number(s['rmse'])}{interval(s.get('rmse_ci95'))}, "
                         f"MAE {number(s['mue'])}, "
                         f"mean signed error {number(s['mean_signed_error'])}, τ {number(s['kendall_tau'])}, "
                         f"R² {number(s['pearson_r2'])}.")
            if group["protocol"] == "abfe":
                lines.append(f"  Centred ΔG RMSE {number(s['centred_rmse'])}.")
            elif dg := s["network"]["centred_dg"]:
                lines.append(f"  Network ΔG RMSE {number(dg['rmse'])}, τ {number(dg['kendall_tau'])}, "
                             f"R² {number(dg['pearson_r2'])}.")
            elif reason := s["network"].get("reason"):
                lines.append(f"  No network estimate. {reason}.")
            else:
                lines.append("  The common edges do not connect all ligands.")
        for label, d in group["differences"].items():
            comparison = " - ".join(arm_label(a) for a in label.split(" - "))
            lines.append(f"- {comparison} ΔRMSE {number(d['rmse'])}{interval(d['rmse_ci95'])}.")
        lines.append("")
        if scope == "full":
            lines.extend(dg_table(group, rbfe_only))
    return "\n".join(lines)


def pilot_plot(groups, colours):
    """One signed-error scale for both targets of a protocol. SD and SE have different meanings."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), layout="constrained")
    fig.get_layout_engine().set(wspace=0.1, w_pad=0.16, h_pad=0.13)
    for ax, protocol in zip(axes, PILOT, strict=True):
        spread, description = (("sd", "SD across 3 runs") if protocol == "abfe" else ("se", "SE of 1 run"))
        ax.set_title(f"{protocol.upper()}   ·   error ± {description}", loc="left", weight="bold", pad=18)
        ax.set_xlabel("Prediction − experiment (kcal/mol)", labelpad=9)
        ax.axvline(0, color="#5a6975", lw=1.1)
        ax.grid(axis="x", color="#e2e7eb", lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        arms = ARMS[protocol]
        ticks, names = [], []
        for j, group in enumerate(g for g in groups if g["protocol"] == protocol):
            start = j * (len(arms) + 1.4)
            name, = group["expected"]
            ax.text(0, start, group["target"].upper() + "   " + name.replace("~", " → "),
                    transform=ax.get_yaxis_transform(), weight="bold", color="#243549", va="center",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
            for i, row in enumerate(group["rows"], 1):
                y = start + i
                ticks.append(y)
                names.append(ARM_LABELS[row["arm"]])
                if not row["complete"]:
                    ax.text(0.03, y, "Incomplete", va="center", color="#77828b", transform=ax.get_yaxis_transform())
                    continue
                ax.errorbar(row["error"], y, xerr=row[spread], color=colours[row["arm"]],
                            fmt="o", capsize=4, lw=2.1, ms=7)
                ax.text(1.02, y, f'{row["error"]:+.2f}', transform=ax.get_yaxis_transform(),
                        ha="left", va="center", weight="bold", color=colours[row["arm"]])
        ax.set_yticks(ticks, names)
        ax.set_ylim(max(ticks) + 0.65, -0.5)
        if not ax.containers:
            ax.set_xticks([])
        ax.margins(x=0.08)
    return fig


def plot(path, groups, scope, *, rbfe_only=False):
    import matplotlib.pyplot as plt

    colours = {"no_rest2": "#687381", "rest2": "#006fb4", "gamd": "#b54012"}
    if scope == "pilot":
        fig = pilot_plot(groups, colours)
        publish(path, lambda tmp: fig.savefig(tmp, format="png", dpi=150))
        plt.close(fig)
        return
    if rbfe_only:
        fig, axes = plt.subplots(1, 2, figsize=(13, 8.5), layout="constrained", sharex=True)
    else:
        height = 5 + 0.45 * max(len(g["expected"]) for g in groups)
        fig, axes = plt.subplots(2, 2, figsize=(12, height), layout="constrained")
    for ax, g in zip(axes.flat, groups, strict=True):
        if rbfe_only:
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e2e7eb", lw=0.6)
            ax.axvline(0, ymax=0.94, color="#777777", lw=0.7, zorder=0)
        else:
            ax.axvline(0, color="#777777", lw=0.7)
        arms = list(g["coverage"])
        spacing = 0.36 if rbfe_only else 0.2
        for i, arm in enumerate(arms):
            rows = [r for r in g["rows"] if r["arm"] == arm and r["paired"]]
            y = [g["expected"].index(r["id"]) + spacing * (i - (len(arms) - 1) / 2) for r in rows]
            ax.scatter([r["error"] for r in rows], y, color=colours[arm], label=ARM_LABELS[arm] if rbfe_only else arm)
        ticks = [name.replace("~", " → ") for name in g["expected"]] if rbfe_only else g["expected"]
        ax.set_yticks(range(len(ticks)), ticks)
        coverage = f"{len(g['common'])}/{len(ticks)} paired edges" if rbfe_only else f"{len(g['common'])} paired cases"
        ax.set_title(f"{g['protocol'].upper()} · {g['target'].upper()} · {coverage}")
        ax.set_xlabel("Prediction − experiment (kcal/mol)")
        ax.legend(loc="upper center", ncols=2, frameon=False)
        ax.set_ylim(len(g["expected"]) - 0.3, -2.2)
    publish(path, lambda tmp: fig.savefig(tmp, format="png", dpi=150))
    plt.close(fig)


def report(root, scope="pilot", pilot_root=None, *, protocol=None):
    if protocol is not None and (protocol != "rbfe" or scope != "full"):
        raise ValueError("--protocol rbfe requires --scope full")
    prefix = protocol or scope
    rbfe_only = protocol == "rbfe"
    origin = root / "origin.json"
    data = {"scope": scope, "origin": json.loads(origin.read_text()) if origin.is_file() else None,
            "units": "kcal/mol for predictions, errors and uncertainties"}
    if pilot_root is not None:
        if scope != "full" or pilot_root.resolve() == root.resolve():
            raise ValueError("--pilot-root needs --scope full and separate pilot and full directories")
        pilot = json.loads((pilot_root / "origin.json").read_text())
        for field in ("commit", "image"):
            if not pilot.get(field) or pilot[field] != (data["origin"] or {}).get(field):
                raise ValueError(f"Cannot combine results with missing or different {field}")
        data["pilot_origin"] = pilot
    if rbfe_only:
        data["protocol"] = protocol
    protocols = [protocol] if rbfe_only else PILOT
    groups = [compare(root, p, target, scope, pilot_root) for p in protocols for target in PILOT[p]]
    data["groups"] = groups
    stream = io.StringIO()
    columns = ("id", "arm", "complete", "n", "experiment", "prediction", "error", "sd", "se", "not_reliable",
               "few_samples", "failures", "repeats")
    if scope == "full":
        columns += ("source", "paired")
    writer = csv.DictWriter(stream, fieldnames=("protocol", "target", *columns))
    writer.writeheader()
    for g in groups:
        for row in g["rows"]:
            fields = {k: json.dumps(row[k]) if isinstance(row[k], (dict, list)) else row[k] for k in columns}
            writer.writerow(dict(fields, protocol=g["protocol"], target=g["target"]))
    publish_text(root / f"{prefix}.json", json.dumps(data, indent=2, allow_nan=False))
    publish_text(root / f"{prefix}.csv", stream.getvalue())
    if scope == "full":
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=("protocol", "target", "id", "arm", *DG_COLUMNS[1:]))
        writer.writeheader()
        for g in groups:
            for arm, result in g["dg"].items():
                for row in result["rows"]:
                    writer.writerow(dict(row, protocol=g["protocol"], target=g["target"], arm=arm))
        publish_text(root / f"{prefix}_dg.csv", stream.getvalue())
    publish_text(root / f"{prefix}.md", markdown(scope, groups, rbfe_only=rbfe_only))
    plot(root / f"{prefix}.png", groups, scope, rbfe_only=rbfe_only)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--scope", choices=["pilot", "full"], default="pilot", help="only read existing results")
    parser.add_argument("--protocol", choices=["rbfe"], help="with --scope full, write only RBFE reports")
    parser.add_argument("--pilot-root", type=Path, help="with --scope full, read the omitted cases from this pilot")
    args = parser.parse_args()
    report(args.root, args.scope, args.pilot_root, protocol=args.protocol)
