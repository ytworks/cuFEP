"""Reports with a fixed denominator for published binding benchmarks."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import yaml

from cufep import jsonio
from cufep.benchmarks.populations import compounds, log_populations
from cufep.benchmarks.published import directed_map, files, fingerprints, state_table, validate_selection
from cufep.benchmarks.relative import (
    DG_STATISTICS,
    EDGE_STATISTICS,
    _statistics,
    _why_no_ddg,
    benchmark_rbfe_config,
    published_edges,
)
from cufep.benchmarks.runner import benchmark_entry
from cufep.benchmarks.stats import metrics
from cufep.files import publish_text, publish_with
from cufep.rbfe.config import RbfeConfig
from cufep.rbfe.network import Edge, cycle_closures, mle
from cufep.rbfe.prep import edge_name, prepared_edge
from cufep.rbfe.run import edge_result, finished_leg_result, ligands_of, network_differences
from cufep.sampling.storage import StorageError
from cufep.workflow import WorkflowError, analysis_record, planned_iterations, read_not_run_record, record_digest

LEGS = ("complex", "solvent")
RECORD_ERRORS = (OSError, ValueError, KeyError, TypeError, WorkflowError, StorageError, yaml.YAMLError)


def _published(entry: dict, name: str) -> tuple[dict, dict]:
    """Raw results by directed edge and corrected predictions by parent compound."""
    paths = files(entry)
    if "grandfep_dg" in entry:
        methods = ("GCMC", "WaterSwap")
        with paths["grandfep_dg"].open(newline="") as fh:
            dg = {row["compound"]: {m: float(row[f"dG_{m}_15ns"]) for m in methods} for row in csv.DictReader(fh)}
        with paths["grandfep_ddg"].open(newline="") as fh:
            edges = {(row["Ligand 1"], row["Ligand 2"]): {m: float(row[f"ddG_{m}_15ns"]) for m in methods}
                     for row in csv.DictReader(fh)}
        return edges, dg
    dg = {}
    for state, row in state_table(entry).items():
        key = row.get("parent", state)
        # CDK2 has two rounded pKa-corrected values for 39. Use the published
        # row for the predominant solution state. Keep both in the source CSV.
        if name == "cdk2_charge" and state == "39neu":
            continue
        value = {"FEP+": float(row["fepplus_dg_kcal_mol"])}
        if dg.setdefault(key, value) != value:
            raise ValueError(f"inconsistent published compound predictions for {key}")
    return {(r["ligand_a"], r["ligand_b"]): {"Bennett": r["bennett_ddg"], "CCC": r["ccc_ddg"]}
            for r in published_edges(name).values()}, dg


def _score(rows: list, methods: list[str], centred: bool) -> list[str]:
    exp = [r["experiment"] for r in rows]
    keys = DG_STATISTICS if centred else EDGE_STATISTICS
    stats = _statistics({m: [r[m] for r in rows] for m in methods}, exp, keys, centre=centred)
    lines = ["| metric | " + " | ".join(methods) + " |", "|---|" + "---|" * len(methods)]
    for k, label in keys:
        lines.append(f"| {label} | " + " | ".join(stats[m][k] for m in methods) + " |")
    return lines


def _table(path: Path, rows: list[dict]) -> None:
    def write(fh):
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    publish_with(path, write, newline="")


def _check_protocol(plan, actual) -> None:
    """Compare all protocol settings without resolving GPUs or requiring a plugin to read a report."""
    expected = plan.model_copy(deep=True)
    if expected.solvation.box_shape == "auto" and actual.solvation.box_shape != "auto":
        expected.solvation.box_shape = "cube" if plan.membrane.in_complex_leg else "dodecahedron"
    if expected.backend.name == "cupotential" and expected.backend.fallback == actual.backend.name == "openmm":
        expected.backend.name = "openmm"
    for key in type(plan).model_fields:
        if key not in {"resources", "output"} and getattr(expected, key) != getattr(actual, key):
            raise ValueError(f"resolved {key} differs from the benchmark configuration")


def full_configuration(run_dir: Path, index: dict) -> RbfeConfig:
    """Require the recorded plan and the configuration actually passed to the legs to agree."""
    if (index.get("protocol"), index.get("tier")) != ("rbfe", "full"):
        raise ValueError("accuracy requires a recorded full benchmark run")
    data = yaml.safe_load((run_dir / "resolved_config.yaml").read_text())
    # Do not fill missing evidence with today's schema defaults.
    for section, keys in (("thermodynamics", ("temperature_K", "ph")), ("sampling", ("repeats", "production_ns"))):
        if not isinstance(data[section], dict) or not set(keys) <= data[section].keys():
            raise ValueError(f"missing {section} in the record of the run")
    cfg = RbfeConfig.model_validate(data)
    if not (0 < cfg.thermodynamics.temperature_K < math.inf and math.isfinite(cfg.thermodynamics.ph)):
        raise ValueError("invalid temperature or pH")
    validate_selection(index, cfg)
    plan = RbfeConfig.model_validate(yaml.safe_load((run_dir / "configs/set.yaml").read_text()))
    _check_protocol(plan, cfg)
    reference = benchmark_rbfe_config(index["benchmark"], "full")
    if cfg.sampling.repeats != reference.sampling.repeats:
        raise ValueError("unexpected number of repeats for the published benchmark")
    for leg in LEGS:
        if cfg.sampling.production(leg) < reference.sampling.production(leg):
            raise ValueError(f"short {leg} production")
    return cfg


def check_duration(result: dict, cfg, leg: str, i: int) -> None:
    """Both protocols use the actual iteration length and account for any detected prefix."""
    sampling = cfg.sampling
    plan = planned_iterations(sampling.time_per_iteration_ps, result["timestep_fs"],
                              sampling.equilibration(leg), sampling.production(leg))
    detection = result.get("equilibration_detected")
    excluded = detection["iterations"] if cfg.analysis.detect_equilibration else 0
    used = plan.n_production - excluded
    if (not 0 < used <= plan.n_production or (detection is not None and not cfg.analysis.detect_equilibration)
            or result["n_equilibration_iterations"] != plan.n_equilibration
            or result["n_iterations_stored"] != plan.n_equilibration + plan.n_production
            or result.get("analysis", {}).get("n_iterations_used", used) != used
            or not math.isclose(result["production_ns"], used * plan.iteration_ps / 1000)):
        raise ValueError(f"repeat {i}, {leg}: production differs from the full run")


def absolute_exclusions(root: Path, summary: list[dict]) -> dict[str, str]:
    """A restart records outstanding ligands before replacing the previous summary or legs."""
    # The legacy summary fallback is RBFE-only. The absolute summary is a list.
    units, legs = read_not_run_record(root, {})
    for ligand in legs:
        units.setdefault(ligand, "unsettled legs after a restart")
    for row in summary:
        if (row.get("failed_in_this_run") or row.get("not_combined") or row.get("not_run_reason")
                or row.get("failed_legs") or row.get("inconsistent_legs") or row.get("not_part_of_this_run")):
            units.setdefault(row["ligand"], "failed, inconsistent or outstanding work in this run")
    return units


def check_absolute(name: str, root: Path, summary: list[dict], *, exclusions: dict[str, str] | None = None) -> dict:
    """Check the 11-by-3 calculation against both leg files of every repeat."""
    from cufep.benchmarks.configs import load_files, read_index
    from cufep.benchmarks.runner import benchmark_config
    from cufep.config.schema import Config

    if exclusions is None:
        exclusions = absolute_exclusions(root, summary)
    if exclusions:
        raise ValueError(f"outstanding absolute benchmark calculations for {', '.join(sorted(exclusions))}")
    index = read_index(root)
    if (index["benchmark"], index["protocol"], index["tier"]) != (name, "abfe", "full"):
        raise ValueError("accuracy requires a recorded full absolute benchmark")
    plan, _, unreadable = load_files(root, index)
    recorded = yaml.safe_load((root / "resolved_config.yaml").read_text())
    cfg = Config.model_validate(recorded)
    validate_selection(index, cfg)
    _check_protocol(plan, cfg)
    reference = benchmark_config(name, "full")
    if (unreadable or not {"production_ns", "repeats"} <= recorded["sampling"].keys()
            or cfg.system != reference.system or cfg.alchemy.charge_change != "counterion"
            or cfg.sampling.repeats != reference.sampling.repeats
            or cfg.forcefield.cofactor_chains != reference.forcefield.cofactor_chains
            or cfg.forcefield.cofactor_charges != reference.forcefield.cofactor_charges):
        raise ValueError("holo receptor, charge method or recorded protocol differs from the plan")
    if any(cfg.sampling.production(k) < reference.sampling.production(k) for k in LEGS):
        raise ValueError("short production in the absolute benchmark")
    return check_absolute_results(root, summary, cfg)


def check_absolute_results(root: Path, summary: list[dict], cfg) -> dict:
    """Validate every ligand and repeat and collect the sample counts of the estimates."""
    from cufep.workflow import (
        check_prepared,
        combine_ligand,
        leg_state,
        ligand_directories,
        ligands_of_run,
        refuse_links_on_the_way,
    )

    molecules = {lig.name: lig for lig in ligands_of_run(cfg)}
    if len(summary) != len(molecules) or {row["ligand"] for row in summary} != molecules.keys():
        raise ValueError("missing or duplicate compounds in the absolute benchmark")
    dirs = ligand_directories(root, molecules)
    refuse_links_on_the_way(root, dirs.values())
    counts = {}
    for row in summary:
        key = row["ligand"]
        folder = dirs[key]
        prep = check_prepared(cfg, molecules[key], folder, cfg.membrane.enabled, cfg.solvation.box_shape,
                              log=lambda msg: None)
        if not prep:
            raise ValueError(f"{key}: missing preparation")
        current = combine_ligand(folder, key, cfg.sampling.repeats, cfg, publish=False)
        current = json.loads(jsonio.dumps(current))
        if current["n_repeats"] != cfg.sampling.repeats or not math.isfinite(current["dg_bind"]):
            raise ValueError(f"{key}: missing or incomplete repeats")
        for field in ("dg_bind", "n_repeats", "dg_bind_std", "dg_bind_error", "repeats", "leg_digests"):
            if row[field] != current[field]:
                raise ValueError(f"{key}: {field} differs from the leg results")
        for i in range(cfg.sampling.repeats):
            for leg in LEGS:
                state, result = leg_state(folder / f"repeat_{i}" / leg)
                if (state != "finished" or (result["ligand"], result["repeat"], result["leg"]) != (key, i, leg)
                        or result["prepared_systems_sha256"] != record_digest(prep["made_from"])
                        or result["analysis_record"] != analysis_record(cfg)
                        or result["temperature_K"] != cfg.thermodynamics.temperature_K
                        or not math.isfinite(result["delta_g_decouple"])
                        or not 0 < result["delta_g_error"] < math.inf or not 0 < result["timestep_fs"] < math.inf
                        or not prep.get("charge", {}).get(leg)):
                    raise ValueError(f"{key} repeat {i}, {leg}: inconsistent charge, identity or analysis")
                check_duration(result, cfg, leg, i)
                counts.setdefault(key, []).append(result["quality"]["samples"]["counted"])
    return {key: min(values) for key, values in counts.items()}


def check_edge(root: Path, row: dict, cfg: RbfeConfig, ligands: dict) -> dict:
    """A summary can contain a mean of only the surviving repeats, or predate a resumed run."""
    a, b = row["ligand_a"], row["ligand_b"]
    edge = root / "edges" / edge_name(a, b)
    sampling = cfg.sampling
    current = edge_result(edge, a, b, sampling.repeats)
    if "ddg" not in current:
        raise ValueError(current.get("not_combined") or _why_no_ddg(current))
    prepared = prepared_edge(cfg, ligands[a], ligands[b], edge, cfg.solvation.box_shape)
    if not prepared:
        raise ValueError(f"{edge}: missing preparation record")
    digest = record_digest(prepared["made_from"])
    analysis = analysis_record(cfg)
    for i, repeat in enumerate(current["repeats"]):
        if "ddg" not in repeat:
            raise ValueError(f"repeat {i}: {_why_no_ddg({'repeats': [repeat]})}")
        for leg in LEGS:
            result = finished_leg_result(edge / f"repeat_{i}" / leg)
            if (not result or (result["edge"], result["repeat"], result["leg"]) != (edge.name, i, leg)
                    or result["prepared_systems_sha256"] != digest
                    or result["temperature_K"] != cfg.thermodynamics.temperature_K):
                raise ValueError(f"repeat {i}, {leg}: conflicting identity, preparation, backend or temperature")
            if (result["analysis_record"] != analysis or not math.isfinite(result["delta_g"])
                    or not 0 < result["delta_g_error"] < math.inf or not 0 < result["timestep_fs"] < math.inf):
                raise ValueError(f"repeat {i}, {leg}: invalid analysis, estimate or timestep")
            check_duration(result, cfg, leg, i)
    for key in ("edge", "conditions", "repeats", "ddg", "se", "not_reliable", "few_samples", "lowest_overlap",
                "lowest_overlap_used", "fewest_independent_samples", "backend"):
        if current[key] != row.get(key):
            raise ValueError(f"summary {key} differs from the results of the legs")
    return current


def map_report(name: str, run_dir: Path, summary: dict, write: bool) -> str:
    """Never report a partial map as a full comparison, even if its surviving edges connect all nodes."""
    entry = benchmark_entry(name, "rbfe")
    table, expected = state_table(entry), directed_map(entry)
    published, refs = _published(entry, name)
    parents = {r.get("parent", s): float(r["exp_dg_kcal_mol"]) for s, r in table.items()}
    if published.keys() != expected.keys() or refs.keys() != parents.keys():
        raise ValueError(f"{name}: published results do not match the directed map or its parent compounds")
    path = run_dir / "configs/benchmark.yaml"
    index = yaml.safe_load(path.read_text()) if path.exists() else {}
    if index and (index["benchmark"] != name or index.get("protocol") != "rbfe"
                  or index.get("input_sha256") != fingerprints(entry)):
        raise ValueError("benchmark identity or inputs differ from the run")
    actual = {(r["ligand_a"], r["ligand_b"]): r for r in summary["edges"]}
    if not actual.keys() <= expected.keys() or len(actual) != len(summary["edges"]):
        raise ValueError(f"{name}: summary contains reversed, unexpected or duplicate edges")
    if any(a not in summary["ligands"] or b not in summary["ligands"] for a, b in actual):
        raise ValueError(f"{name}: summary missing ligand names")
    problems = []
    if (summary.get("inconsistent_edges") or summary.get("failed_in_this_run") or summary.get("not_run")
            or any(read_not_run_record(run_dir, summary))):
        problems.append("inconsistent, failed or outstanding work in this run")
    cfg = None
    try:
        settings = full_configuration(run_dir, index)
        if not entry.get("pilot"):
            log_p = log_populations(table, files(entry).get("pka"), ph=settings.thermodynamics.ph)
        ligands = {lig.name: lig for lig in ligands_of(settings)}
        cfg = settings
    except RECORD_ERRORS as exc:
        problems.append(str(exc))
    edges, measured = [], []
    for (a, b), exp in expected.items():
        r = actual.get((a, b), {})
        value, se = r.get("ddg"), r.get("se")
        if value is not None and math.isfinite(value) and se is not None and math.isfinite(se) and se > 0:
            measured.append(Edge(a, b, value, se))
            reason = ""
            if cfg is not None:
                try:
                    check_edge(run_dir, r, cfg, ligands)
                except RECORD_ERRORS as exc:
                    reason = str(exc) or "unreadable leg records"
        else:
            reason = r.get("not_run") or r.get("not_combined") or (_why_no_ddg(r) if r else "not run")
            if value is not None:
                reason = "no finite estimate with a positive standard error"
        edges.append({"ligand_a": a, "ligand_b": b, "cuFEP": value, "standard_error": se,
                      "experiment": None if "pka" in entry else exp, **published[a, b],
                      "delta_q": int(table[b]["formal_charge"]) - int(table[a]["formal_charge"]),
                      "lowest_overlap": r.get("lowest_overlap"), "lowest_overlap_used": r.get("lowest_overlap_used"),
                      "fewest_independent_samples": r.get("fewest_independent_samples"), "backend": r.get("backend"),
                      "not_reliable": r.get("not_reliable", []), "few_samples": r.get("few_samples", []),
                      "missing": reason})
    if any(r["missing"] for r in edges):
        problems.append("missing or conflicting results in the directed edge table")
    if not problems:
        problems.extend(network_differences(run_dir, list(actual.values())))
    complete = not problems
    lines = [f"# {entry['title']}", "", f"Directed edges with an estimate and SE: {len(measured)}/{len(expected)}.",
             "All energies and standard errors are in kcal/mol. Intervals in brackets use 95% bootstrap resampling.",
             "", *summary.get("notes", [])]
    compounds_out = [{"compound": p, "experiment": exp, **refs[p], "cuFEP": None, "standard_error": None}
                     for p, exp in parents.items()]
    record = {"complete": complete, "edges": edges, "compounds": compounds_out, "tier": index.get("tier"),
              "benchmark": name, "input_sha256": fingerprints(entry), "comparison_withheld": problems,
              "cycles": cycle_closures(measured) if complete else summary.get("cycle_closures", [])}
    if "grandfep_dg" in entry:
        lines.append("Published GCMC and WaterSwap each used one 15 ns complex run per window. "
                     "They shared three 8 ns solvent runs per window.")
    if entry.get("pilot"):
        lines += ["", "Deprotonation pilot only. The experiment measures the parent compound. "
                  "The state transformation has no measured affinity difference."]
    if complete and not entry.get("pilot"):
        states = list(table)
        dg, cov = mle(states, measured)
        temperature = cfg.thermodynamics.temperature_K
        ph = cfg.thermodynamics.ph
        names, centred, compound_cov = compounds(states, dg, cov, table, log_p, temperature)
        production = {leg: cfg.sampling.production(leg) for leg in LEGS}
        record.update(temperature_K=temperature, ph=ph, production_ns=production, repeats=cfg.sampling.repeats,
                      solution_fractions={s: math.exp(x) for s, x in log_p.items()},
                      covariance_order=names, covariance=compound_cov.tolist())
        for r, value, variance in zip(compounds_out, centred, np.diag(compound_cov), strict=True):
            r.update(cuFEP=float(value), standard_error=math.sqrt(max(0, variance)))
        record["compound_metrics"] = metrics(centred, [r["experiment"] for r in compounds_out])
        lines += ["", f"cuFEP used {cfg.sampling.repeats} repeat(s) per edge at {temperature:g} K and pH {ph:g}. "
                  f"Production per window was set to {production['complex']:g} ns in complex and "
                  f"{production['solvent']:g} ns in solvent.", "", "## Compound affinities", "",
                  "The estimates are centred once per compound after solution weighting. "
                  "The uncertainty includes correlations from the network. The solution fractions are fixed.", "",
                  *_score(compounds_out, ["cuFEP", *next(iter(refs.values()))], True)]
        if "pka" not in entry:
            record["edge_metrics"] = metrics([r["cuFEP"] for r in edges], [r["experiment"] for r in edges])
            lines += ["", "## Directed edge errors", "", *_score(edges, ["cuFEP", *next(iter(published.values()))],
                                                                   False)]
        else:
            lines += ["", "State edges include protonation equilibria. Only parent affinities are scored "
                      "against experiment. Bennett and CCC are the published state-edge predictions."]
    elif not complete:
        lines += ["", "Diagnostics only. Full-map accuracy is withheld.", *[f"- {p}" for p in problems]]
    for heading, rows in (("Compounds", compounds_out), ("Directed edges", edges)):
        columns = list(rows[0])
        lines += ["", f"## {heading}", "", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
        for row in rows:
            lines.append("| " + " | ".join(_cell(row[k]) for k in columns) + " |")
    if record["cycles"]:
        lines += ["", "## Cycle closures", ""]
        for cycle in record["cycles"]:
            lines.append(f"- {' → '.join(cycle['ligands'])} {cycle['sum_kcal_mol']:+.3f} ± {cycle['se_kcal_mol']:.3f}")
    text = "\n".join(lines) + "\n"
    if write:
        payload = jsonio.dumps(record, indent=2)
        _table(run_dir / "rbfe_report_edges.csv", edges)
        _table(run_dir / "rbfe_report_ligands.csv", compounds_out)
        publish_text(run_dir / "rbfe_report.json", payload + "\n")
        publish_text(run_dir / "rbfe_report.md", text)
    return text


def _cell(value) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value).replace("|", "\\|").replace("\n", " ")
