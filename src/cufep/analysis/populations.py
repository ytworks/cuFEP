"""Optional ordinary-run compound estimates. The raw state and edge estimates are preserved."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from cufep import jsonio
from cufep.benchmarks.populations import compounds, pair_populations
from cufep.config.schema import FixedPopulations
from cufep.files import publish_text, publish_with


def population_model(cfg, ligands):
    """Validate membership and pKa direction against the selected SDF records, before any MD."""
    groups = cfg.analysis.state_populations
    states = [name for group in groups for name in group.states()]
    charges = {lig.name: lig.formal_charge for lig in ligands}
    if len(set(states)) != len(states) or set(states) != set(charges):
        raise ValueError("analysis.state_populations must cover each selected state exactly once, "
                         f"missing {sorted(set(charges) - set(states))}, unknown {sorted(set(states) - set(charges))}")
    thermo = cfg.thermodynamics
    if not math.isfinite(thermo.ph) or not 0 < thermo.temperature_K < math.inf:
        raise ValueError("state_populations requires finite pH and finite positive temperature")
    table, logs = {}, {}
    for group in groups:
        for name in group.states():
            table[name] = {"parent": group.compound}
        if isinstance(group, FixedPopulations):
            logs.update({state: math.log(f) for state, f in group.fractions.items()})
        else:
            base, acid = group.states()
            if charges[acid] != charges[base] + 1:
                raise ValueError(f"state_populations for {group.compound} requires charge({acid}) = charge({base}) + 1")
            logs[base], logs[acid] = pair_populations(thermo.ph, group.pka)
    return table, logs


def _record(cfg, ligands, reference):
    table, logs = population_model(cfg, ligands)
    return {"complete": False, "units": "kcal/mol", "reference": reference,
            "temperature_K": cfg.thermodynamics.temperature_K, "ph": cfg.thermodynamics.ph,
            "state_populations": [group.model_dump(mode="json") for group in cfg.analysis.state_populations],
            "solution_fractions": {s: math.exp(x) for s, x in logs.items()}, "compounds": []}, table, logs


def _estimates(record, states, dg, covariance, table, logs):
    names, values, cov = compounds(states, dg, covariance, table, logs, record["temperature_K"],
                                    reference=record["reference"])
    rows = [{"compound": name, "dg_kcal_mol": float(d), "standard_error": math.sqrt(max(0, var))}
            for name, d, var in zip(names, values, np.diag(cov), strict=True)]
    return dict(record, complete=True, compounds=rows, covariance_order=names, covariance=cov.tolist())


def absolute_compounds(root: Path, cfg, ligands, summary: list[dict]) -> dict:
    """Use the means over all planned repeats. Independent states contribute diagonal variances."""
    from cufep.workflow import (
        combine_ligand,
        leg_state,
        ligand_directories,
        read_root_exclusions,
        unit_directory_problem,
        units_not_run,
    )

    record, table, logs = _record(cfg, ligands, "absolute")
    repeats = cfg.sampling.repeats
    rows = {row["ligand"]: row for row in summary}
    if (len(rows) != len(summary) or rows.keys() != table.keys() or units_not_run(root)
            or read_root_exclusions(root)):
        return dict(record, withheld="missing, failed or excluded states")
    values, variances = [], []
    for state, folder in ligand_directories(root, table).items():
        row = rows[state]
        if (row.get("failed_in_this_run") or row.get("n_repeats") != repeats
                or unit_directory_problem(root, folder, repeats)):
            return dict(record, withheld=f"{state} has incomplete repeats")
        current = combine_ligand(folder, state, repeats, cfg, publish=False)
        if (current["n_repeats"] != repeats or current["leg_digests"] != row.get("leg_digests")
                or current.get("dg_bind") != row.get("dg_bind")):
            return dict(record, withheld=f"{state} differs from its recorded legs")
        for i in range(repeats):
            for leg in ("complex", "solvent"):
                status, result = leg_state(folder / f"repeat_{i}" / leg)
                if (status != "finished" or result.get("temperature_K") != record["temperature_K"]
                        or (result.get("ligand"), result.get("leg"), result.get("repeat")) != (state, leg, i)):
                    return dict(record, withheld=f"{state} repeat {i} has a different {leg} identity or temperature")
        values.append(current["dg_bind"])
        error = current["dg_bind_std"] if repeats > 1 else current["dg_bind_error"]
        variances.append(error ** 2 / repeats)
    record["uncertainty"] = ("independent states, variance of the mean from independent repeats" if repeats > 1
                             else "independent states, reported standard error of each state")
    return _estimates(record, list(table), values, np.diag(variances), table, logs)


def relative_compounds(cfg, ligands, edges, summary: dict) -> dict:
    """Recompute MLE with the full covariance before referencing the compound mean."""
    from cufep.rbfe.network import Edge, mle

    record, table, logs = _record(cfg, ligands, "network")
    rows = summary["edges"]
    pairs = [(row["ligand_a"], row["ligand_b"]) for row in rows]
    if (not summary.get("dg") or summary.get("failed_in_this_run") or summary.get("not_run")
            or summary.get("inconsistent_edges") or set(summary["ligands"]) != table.keys()
            or len(rows) != len(set(pairs)) or pairs != list(edges)):
        return dict(record, withheld="the full connected state network is required")
    measured = []
    for (a, b), row in zip(pairs, rows, strict=True):
        done = [r["repeat"] for r in row["repeats"] if "ddg" in r]
        if (done != list(range(cfg.sampling.repeats)) or "ddg" not in row or not math.isfinite(row["ddg"])
                or not 0 < row["se"] < math.inf
                or row["conditions"].get("temperature_K") != record["temperature_K"]):
            return dict(record, withheld=f"{a} → {b} has incomplete or inconsistent repeats")
        measured.append(Edge(a, b, row["ddg"], row["se"]))
    states = list(summary["ligands"])
    values, covariance = mle(states, measured)
    record["uncertainty"] = "full covariance of the state network, referenced to the mean over compounds"
    return _estimates(record, states, values, covariance, table, logs)


def analyse_absolute_directory(root: Path) -> dict:
    """Revalidate all ABFE results without modifying any file in the run."""
    from cufep.config.schema import load_config
    from cufep.workflow import ligands_of_run

    cfg = load_config(root / "resolved_config.yaml")
    if not cfg.analysis.state_populations:
        raise ValueError("use a leg directory for an analysis without analysis.state_populations")
    return absolute_compounds(root, cfg, ligands_of_run(cfg), json.loads((root / "summary.json").read_text()))


def compound_lines(record):
    if not record["complete"]:
        return [f"Compound estimates withheld. {record['withheld']}"]
    heading = "absolute" if record["reference"] == "absolute" else "relative to the compound mean"
    return [f"Compound dG {row['compound']} = {row['dg_kcal_mol']:+.3f} ± {row['standard_error']:.3f} kcal/mol "
            f"({heading})" for row in record["compounds"]]


def write_compounds(root: Path, record: dict | None) -> None:
    """A partial run publishes a reason and no estimates, never a renormalized subset."""
    if record is None:
        # A rerun can turn populations off. Invalidate any previous estimates without
        # adding output files to a calculation that never requested them.
        if not any((root / name).exists() for name in ("compounds.json", "compounds.csv")):
            return
        record = {"complete": False, "withheld": "analysis.state_populations is disabled", "compounds": []}

    def table(fh):
        writer = csv.DictWriter(fh, fieldnames=["compound", "dg_kcal_mol", "standard_error", "reference"])
        writer.writeheader()
        writer.writerows(dict(row, reference=record["reference"]) for row in record["compounds"])

    publish_with(root / "compounds.csv", table, newline="")
    publish_text(root / "compounds.json", jsonio.dumps(record, indent=2) + "\n")
