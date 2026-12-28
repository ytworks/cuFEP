"""Score paired whole-map binding parameter trials. No simulation or change to defaults."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from functools import cache
from pathlib import Path

import numpy as np
import yaml

from cufep import jsonio
from cufep.benchmarks.populations import compounds, log_populations
from cufep.benchmarks.published import directed_map, files, inputs, state_table
from cufep.benchmarks.runner import data_root, read_reference
from cufep.benchmarks.stats import metrics
from cufep.rbfe.network import Edge, cycle_closures, mle
from cufep.sampling.storage import ConditionsError, StorageError
from cufep.workflow import WorkflowError

T, J, H = "thrombin_grandfep", "jnk1_charge", "thrombin_abfep_holo"
SINGLE = "jnk1_single"
COUNTS = {"rbfe": {"tyk2": 22, T: 21, "a2a": 21, J: 8}, "abfe": {"tyk2": 16, "a2a": 17, H: 11}}
ARMS = {"rbfe": [f"{m}-{w}" for m in "OBXL" for w in "GNWC"],
        "abfe": ["overlap", "bar", "bar_then_overlap", "thermodynamic_length"]}
LEGS = ("complex", "solvent")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def unique(pairs):
    mapping = dict(pairs)
    require(len(mapping) == len(pairs), "duplicate field in study JSON")
    return mapping


@cache
def reference(protocol, target):
    name = J if target == SINGLE else target
    n = COUNTS[protocol][name]
    entry = inputs(name, protocol)
    exp = {k: v["exp"] for k, v in read_reference(name).items()}
    if protocol == "abfe":
        require(len(exp) == n, "incomplete ligand table")
        return exp, {}, {}
    if name in (T, J):
        edges = directed_map(entry)
    else:
        network = data_root() / "benchmarks" / "results" / (name + "_rbfe") / "network.json"
        edges = {(a, b): exp[b] - exp[a] for a, b in json.loads(network.read_text())["edges"]}
    require(len(edges) == n and {s for pair in edges for s in pair} == set(exp), "incomplete network")
    return exp, edges, entry


def check_label(cfg, target, ab, label):
    """Validate the factors selected by screen/confirm against the resolved run."""
    schedule, s = cfg.lambda_schedule, cfg.sampling
    actual = schedule.adaptive.placement_method if schedule.mode == "adaptive" else schedule.mode
    method, water = (label, "N") if ab else (ARMS["abfe"]["OBXL".index(label[0])], label[-1])
    if not ab and target in ("a2a", J):
        water = "G" if target == "a2a" else "N"
    if target == SINGLE and cfg.alchemy.charge_change == "water_to_ion":
        water = "N"
    require(actual == method and not schedule.file
            and schedule.adaptive.bar_rounds == (2 if method.startswith("bar") else 0),
            f"{target}: placement differs from {label}")
    require(s.gcmc.enabled == (water in ("G", "C")) and bool(s.gcmc.ncmc) == (water == "C")
            and s.water_swap.enabled == (water == "W")
            and (water != "W" or s.water_swap.center_atom == "auto"),
            f"{target}: water method differs from {label}")
    if water == "G":
        require((s.gcmc.attempts, s.gcmc.batch_size, s.gcmc.interval_ps) == (2500, 1000, 4),
                "matched single-attempt GCMC is diagnostic only")
    if water == "C":
        require((s.gcmc.attempts, s.gcmc.batch_size, s.gcmc.interval_ps, s.gcmc.ncmc.stages,
                 s.gcmc.ncmc.steps_per_stage) == (1, 1, 4, 80, 40), "different GCNCMC switching protocol")
    if water == "W":
        swap = s.water_swap
        require((swap.radius_nm, swap.interval_ps, swap.stages, swap.steps_per_stage) == (.85, 25.6, 80, None),
                "different Water-Swap switching protocol")
    region = ("ligand" if target == H else "pocket") if ab else "perturbed"
    require(s.rest2.region == region and s.rest2.scale == 1.5 and not s.rest2.atoms and not s.rest2.residues,
            f"{target}: wrong REST2 selection")


@cache
def single_inputs(label, block):
    """Recreate the ordinary directed inputs, including any inactive edges shared with the control."""
    if __package__:
        from .binding_default_plans import single_edges
    else:
        from binding_default_plans import single_edges

    return single_edges(Path.cwd(), label, block)


def check_design(root, cfg, target, label, *, plan=None):
    """Compare with the intended arm, independently of the settings stored by the run itself."""
    from cufep.benchmarks.configs import compound_configurations, merged, set_configuration
    from cufep.benchmarks.map_report import _check_protocol
    from cufep.config.schema import Config, absolute_input_paths
    from cufep.rbfe.config import INPUT_PATHS, RbfeConfig
    from cufep.rbfe.run import resolve_single_edge

    if __package__:
        from . import binding_absolute_plans as ab
        from . import binding_default_plans as rb
    else:
        import binding_absolute_plans as ab
        import binding_default_plans as rb

    seed = cfg.sampling.seed
    block = seed // 100_000_000
    if target == SINGLE:
        group = "control" if label == "O-G" else "candidate"
        key = f"{group}-{'~'.join(cfg.network.edges[0])}.yaml"
        generated = single_inputs(label, block)
        key = json.loads(generated.get("shared.json", "{}")).get(key, key)
        data = absolute_input_paths(yaml.safe_load(generated[key]), INPUT_PATHS, Path.cwd())
        expected = resolve_single_edge(RbfeConfig.model_validate(data), log=None)
        _check_protocol(expected, cfg)
        return
    if isinstance(cfg, Config):
        protocol = "abfe"
        base = Config.model_validate(set_configuration(target, protocol, "full", root, {}))
        changes = {} if label == "overlap" else ab.protocol_contrasts(target, ab.initial_grid(base))[label][1]
        top = merged({"backend": {"name": "cupotential"}, "sampling": {"production_ns": 10.0, "seed": seed}},
                     changes)
    else:
        protocol = "rbfe"
        method, move = label.split("-")
        move = {J: "N", "a2a": "G"}.get(target, move)
        top = rb.settings(target, label, method, move, block)
    data = set_configuration(target, protocol, "full", root, top)
    whole, _, _ = compound_configurations(protocol, data)
    expected = type(cfg).model_validate(whole)
    require(expected.model_dump(exclude={"output"}) == plan.model_dump(exclude={"output"}),
            f"{root}: benchmark is not the planned {target} {label} arm")


def check_source(root, cfg, ab, target, ids, label):
    """Tie the run to its published inputs and, for a benchmark, its complete configuration set."""
    from cufep.benchmarks.configs import SET_FILE, load_files, read_index
    from cufep.benchmarks.map_report import _check_protocol
    from cufep.benchmarks.reuse import implementation_digest
    from cufep.workflow import refuse_links_on_the_way

    protocol = "abfe" if ab else "rbfe"
    paths = files(inputs(J if target == SINGLE else target, protocol))
    sdf = cfg.system.ligand if ab else cfg.system.ligands
    require(cfg.system.protein.resolve() == paths["protein"].resolve() and sdf.resolve() == paths["ligands"].resolve(),
            f"{root}: wrong receptor or ligand file")
    if target == SINGLE:
        require(len(ids) == 1 and list(cfg.network.edges or []) == [tuple(ids[0].split("~"))]
                and set(cfg.system.ligand_names or []) == set(ids[0].split("~"))
                and not (root / "configs/benchmark.yaml").exists(),
                f"{root}: expected one ordinary directed edge")
        if label:
            check_design(root, cfg, target, label)
        return None
    if not label and not (root / "configs/benchmark.yaml").exists():
        return None  # pair also supports ordinary calculations
    refuse_links_on_the_way(root, [root / "configs"])
    index = read_index(root)
    require((index["benchmark"], index["protocol"], index["tier"]) == (target, protocol, "full")
            and index["set"] == SET_FILE and all(x["file"] == x["name"] + ".yaml" and x["name"] in ids
                                                 for x in index["compounds"]), f"{root}: wrong benchmark")
    plan, members, unreadable = load_files(root, index)
    require(not unreadable and {k for k, _ in members} == set(ids), f"{root}: incomplete member configurations")
    _check_protocol(plan, cfg)
    if "input_sha256" in index:
        require(index["implementation_sha256"] == implementation_digest(),
                f"{root}: benchmark implementation differs from the scoring environment")
    if label:
        check_design(root, cfg, target, label, plan=plan)
    return index


def check_samples(cfg, folder, leg, prep, ab, *, placement):
    """Verify the checkpoint, schedule and recorded conditions using the ordinary resume checks."""
    from cufep.alchemy.schedule import Schedule
    from cufep.rbfe.leg import check_leg_reuse as check_relative_leg
    from cufep.sampling.storage import stored_attributes
    from cufep.workflow import check_leg_reuse, check_placement, leg_is_complete, leg_seed

    hrex = folder / "hrex"
    n, attrs = stored_attributes(hrex)
    conditions = attrs["conditions"]
    require((folder / "schedule.yaml").is_file() and n == leg["n_iterations_stored"] == attrs["n_planned_iterations"]
            and attrs["n_equilibration_iterations"] == leg["n_equilibration_iterations"]
            and attrs["analysis_record"] == leg["analysis_record"] and leg_is_complete(hrex, n)
            and conditions["backend"] == leg["backend"] and conditions["timestep_fs"] == leg["timestep_fs"],
            f"{folder}: incomplete or inconsistent samples")
    k, i = leg["leg"], leg["repeat"]
    if placement:
        # A regular resume may deliberately retain older windows for 'auto'.
        # A labelled comparison needs evidence of how the saved windows were placed.
        path = folder / "schedule.yaml"
        schedule = Schedule.load(path)
        require(schedule.mode == cfg.lambda_schedule.mode, f"{path}: wrong saved placement mode")
        if schedule.mode == "adaptive":
            explicit = cfg.model_copy(deep=True)
            explicit.lambda_schedule.adaptive.method = cfg.lambda_schedule.adaptive.placement_method
            check_placement(explicit, schedule, k, path)
    with np.load(folder / "equil.npz", allow_pickle=False) as equil:
        require(json.loads(str(equil["made_with"]))["seed"] == leg_seed(cfg, i, k), f"{folder}: wrong seed")
    if ab:
        check_leg_reuse(cfg, folder.parents[1], k, i, prep, cfg.sampling.production(k), log=lambda _: None)
    else:
        check_relative_leg(cfg, folder.parents[1], k, i)


def from_root(path, seed, ab, ids, target, label=None):
    """Recombine complete legs, checking the saved estimates and both overlap measurements."""
    from cufep.benchmarks.map_report import (
        _check_water_moves,
        _paired,
        check_absolute_results,
        check_duration,
        check_edge,
    )
    from cufep.config.schema import Config
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.prep import prepared_edge
    from cufep.rbfe.run import edge_result, finished_leg_result, ligands_of, network_differences
    from cufep.workflow import (
        analysis_record,
        check_prepared,
        combine_ligand,
        leg_quality,
        leg_state,
        ligand_directories,
        ligands_of_run,
        read_not_run_record,
        record_digest,
        refuse_links_on_the_way,
    )

    root = Path(path)
    cfg = yaml.safe_load((root / "resolved_config.yaml").read_text())
    s = cfg["sampling"]
    lengths = s["production_ns"]
    require(s["seed"] == seed and s["repeats"] == (3 if ab else 1)
            and all((lengths[k] if isinstance(lengths, dict) else lengths) == (10 if ab else 5) for k in LEGS),
            f"{root}: seed, duration or repeats differ")
    cfg = (Config if ab else RbfeConfig).model_validate(cfg)
    if target in (J, SINGLE):
        require((cfg.thermodynamics.ph, cfg.thermodynamics.temperature_K) == (7.2, 298.15),
                "JNK1 population model requires pH 7.2 and 298.15 K")
    index = check_source(root, cfg, ab, target, ids, label)
    if label:
        check_label(cfg, target, ab, label)
    data = json.loads((root / "summary.json").read_text(), object_pairs_hook=unique)
    require(not any(read_not_run_record(root, data)), f"{root}: outstanding work")
    ligands = {m.name: m for m in (ligands_of_run(cfg) if ab else ligands_of(cfg))}
    if ab:
        dirs = ligand_directories(root, ids)
        fields = ("dg_bind", "n_repeats", "dg_bind_std", "dg_bind_error", "repeats", "leg_digests")
        normal = all(r["backend_" + k] == cfg.backend.name for item in data for r in item["repeats"] for k in LEGS)
        if normal:
            check_absolute_results(root, data, cfg)
    else:
        network = json.loads((root / "network.json").read_text(), object_pairs_hook=unique)
        require(network["ligands"] == list(ligands)
                and (cfg.network.edges is None or network["edges"] == [list(e) for e in cfg.network.edges])
                and sorted("~".join(e) for e in network["edges"]) == sorted(ids),
                f"{root}: directed network or selected ligands differ")
        if target == SINGLE:
            a, b = cfg.network.edges[0]
            change = ligands[a].formal_charge != ligands[b].formal_charge
            require((cfg.alchemy.charge_change == "water_to_ion") == change and cfg.alchemy.topology == "hybrid",
                    f"{root}: wrong ordinary charge protocol")
        require(not any(data.get(k) for k in ("not_run", "inconsistent_edges", "failed_in_this_run"))
                and data.get("dg"), f"{root}: incomplete relative results")
        data = data["edges"]
        fields = ("edge", "conditions", "repeats", "ddg", "se", "not_reliable", "few_samples")
    rows, verified = [], {}
    for item in data:
        key = item["ligand"] if ab else item["ligand_a"] + "~" + item["ligand_b"]
        require(key in ids and not item.get("failed_in_this_run"), f"{key}: unexpected or failed result")
        directory = dirs[key] if ab else root / "edges" / key
        refuse_links_on_the_way(root, [directory])
        if ab:
            prep = check_prepared(cfg, ligands[key], directory, cfg.membrane.enabled, cfg.solvation.box_shape,
                                  log=lambda _: None)
            current = item if normal else combine_ligand(directory, key, 3, cfg, publish=False)
        else:
            a, b = item["ligand_a"], item["ligand_b"]
            normal = all(r["backend"][k] == cfg.backend.name for r in item["repeats"] for k in LEGS)
            prep = prepared_edge(cfg, ligands[a], ligands[b], directory, cfg.solvation.box_shape)
            current = check_edge(root, item, cfg, ligands) if normal else edge_result(directory, a, b, 1)
            verified[a, b] = current
        require(prep and prep.get("made_from"), f"{directory}: missing preparation")
        current = jsonio.clean(current)
        require(current.get("n_repeats") == 3 if ab else current.get("ddg") is not None,
                f"{key}: incomplete or inconsistent legs")
        for field in fields:
            require(field in current and current[field] == item[field], f"{key}: stale {field} in summary")
        for i, r in enumerate(current["repeats"]):
            require(i == r["repeat"], f"{key}: missing repeat {i}")
            counts, backends, connected, overlap, timesteps = [], [], [], [], []
            for k in LEGS:
                folder = directory / f"repeat_{i}" / k
                if ab:
                    status, leg = leg_state(folder)
                    require(status == "finished", f"{folder}: incomplete leg")
                else:
                    leg = finished_leg_result(folder)
                require(leg and (leg["ligand" if ab else "edge"], leg["repeat"], leg["leg"]) == (key, i, k)
                        and leg["analysis_record"] == analysis_record(cfg)
                        and leg["temperature_K"] == cfg.thermodynamics.temperature_K
                        and 0 < leg["timestep_fs"] < math.inf and 0 < leg["delta_g_error"] < math.inf,
                        f"{folder}: inconsistent identity, conditions or analysis")
                if not normal:
                    # The published-report helpers require a single backend. Hold a recovered
                    # leg to the same checks while allowing the requested OpenMM fallback.
                    require((leg["backend"] == cfg.backend.name or
                             cfg.backend.name == "cupotential" and cfg.backend.fallback == leg["backend"] == "openmm")
                            and leg["prepared_systems_sha256"] == record_digest(prep["made_from"])
                            and math.isfinite(leg["delta_g_decouple" if ab else "delta_g"]),
                            f"{folder}: invalid backend or preparation")
                    if ab:
                        ion = prep.get("counterion") or {}
                        require(bool(leg.get("counterion")) == bool(ion)
                                and all(leg["counterion"][f] == v for f, v in ion.get(k, {}).items()),
                                f"{folder}: different counterion")
                    plan, used = check_duration(leg, cfg, k, i)
                    _check_water_moves(folder, leg, cfg, plan, used)
                check_samples(cfg, folder, leg, prep, ab, placement=bool(label))
                a = leg["analysis"]
                connected.append(a["not_determined"] == "" and math.isfinite(a["delta_g"]))
                q = leg_quality(a, cfg)
                name = "min_overlap" if ab else "lowest_overlap"
                x, y = r[name][k], r[name + "_used"][k]
                require(0 <= x <= 1 and 0 <= y <= 1 and x == q["overlap"]["lowest"]
                        and y == q["overlap"]["used"]["lowest"] == a["min_overlap_used"],
                        f"{folder}: missing or inconsistent overlap")
                overlap.append(min(x, y))
                counts.append(q["samples"]["counted"])
                backends.append(leg["backend"])
                timesteps.append(leg["timestep_fs"])
            rows.append(dict(id=key, repeat=i, value=r["dg_bind" if ab else "ddg"], se=r["error" if ab else "se"],
                             overlap=overlap, independent=counts, connected=connected, backends=backends,
                             timestep_fs=timesteps, source=str(root.resolve())))
    if not ab:
        require(not network_differences(root, list(verified.values())), f"{root}: inconsistent edge conditions")
        source = root / "edges/solvent_source.json"
        if source.exists():
            require(index and target in (T, J), f"{root}: unsupported solvent source")
            _paired(root, index, json.loads(source.read_text(), object_pairs_hook=unique), verified)
    return rows


def score(protocol, target, seed, arm, label=None):
    exp, network, entry = reference(protocol, target)
    ab = protocol == "abfe"
    ids = list(exp) if ab else [f"{a}~{b}" for a, b in network]
    repeats = 3 if ab else 1
    declared = arm.get("seed", None if "rows" in arm else seed)
    require(type(declared) is int and declared == seed, "missing arm seed or different from the block")
    require(sum(k in arm for k in ("root", "roots", "rows")) == 1, "give exactly one of rows, root and roots")
    require(not label or "rows" not in arm, "supplied rows are diagnostic only. Use pair or provide run directories")
    if "root" in arm:
        require(target != SINGLE, "jnk1_single requires eight ordinary single-edge runs")
        rows = from_root(arm["root"], seed, ab, ids, target, label)
    elif "roots" in arm:
        require(target == SINGLE and set(arm["roots"]) == set(ids), "need eight ordinary JNK1 single-edge roots")
        rows = [r for key in ids for r in from_root(arm["roots"][key], seed, False, [key], target, label)]
    else:
        require(arm["production_ns"] == (10 if ab else 5), "shortened or unmatched production")
        rows = arm["rows"]
    by_id = {(r["id"], r["repeat"]): r for r in rows}
    expected = {(key, i) for key in ids for i in range(repeats)}
    require(len(rows) == len(by_id) and expected == set(by_id),
            f"{target}: {len(rows)}/{len(expected)} rows. Check duplicates, missing {sorted(expected - set(by_id))}, "
            f"unexpected {sorted(set(by_id) - expected)}")
    low, few = [], []
    for r in rows:
        key = r["id"]
        require(type(r["repeat"]) is int and type(r["value"]) in (int, float) and math.isfinite(r["value"])
                and type(r["se"]) in (int, float) and 0 < r["se"] < math.inf
                and len(r["connected"]) == 2 and all(c is True for c in r["connected"]), f"{key}: invalid result")
        used = r.get("overlap_used", r["overlap"])
        for leg, o, u, n in zip(LEGS, r["overlap"], used, r["independent"], strict=True):
            require(type(o) in (int, float) and type(u) in (int, float) and type(n) in (int, float)
                    and 0 <= o <= 1 and 0 <= u <= 1 and 0 < n < math.inf, f"{key} {leg}: invalid quality")
            if min(o, u) < .03:
                low.append([key, r["repeat"], leg])
            if n < 50:
                few.append([key, r["repeat"], leg])
    steps = arm["steps"]
    require(type(steps) is int and steps > 0, "need total integrated steps")
    out = {"steps": steps, "low_overlap": low, "few_samples": few, "units": "kcal/mol", "n_rows": len(rows)}
    out["evidence"] = "supplied_rows" if "rows" in arm else "verified_legs"
    out["estimate_sha256"] = digest([[float(by_id[idx][k]) for k in ("value", "se")] for idx in sorted(by_id)])
    out["backends"] = {f"{r['id']}/{r['repeat']}": r.get("backends") for r in rows}
    if "rows" not in arm:
        out["timestep_fs"] = {f"{r['id']}/{r['repeat']}": r["timestep_fs"] for r in rows}
    if target == SINGLE:
        # Isolated edges can have different water protocols. They cannot form one thermodynamic network.
        table = state_table(entry)
        out["single_edges"] = {}
        for (a, b), k in zip(network, ids, strict=True):
            r = by_id[k, 0]
            require(r.get("seed", seed) == seed, f"{k}: inconsistent single-edge seed")
            change = int(table[b]["formal_charge"]) - int(table[a]["formal_charge"])
            out["single_edges"][k] = dict(value=r["value"], se=r["se"], seed=seed, charge_change=change,
                                          overlap=r["overlap"], used=r.get("overlap_used", r["overlap"]),
                                          independent=r["independent"], source=r.get("source"))
        require(sum(bool(e["charge_change"]) for e in out["single_edges"].values()) == 5,
                "expected five charge-changing single edges")
        return out
    if ab:
        raw = np.array([[by_id[k, i]["value"] for i in range(repeats)] for k in ids])
        pred, observed = raw.mean(axis=1), np.array(list(exp.values()))
        out["repeat_sd"] = dict(zip(ids, raw.std(axis=1, ddof=1)))
        names = ids
    else:
        edges = [Edge(a, b, by_id[k, 0]["value"], by_id[k, 0]["se"]) for (a, b), k in zip(network, ids)]
        states = list(exp)
        f, cov = mle(states, edges)
        if target == J:
            table = state_table(entry)
            logs = log_populations(table, files(entry)["pka"], ph=7.2)
            names, pred, cov = compounds(states, f, cov, table, logs, 298.15)
            exp = {table[k]["parent"]: v for k, v in exp.items()}
        else:
            names = states
            p = np.eye(len(names)) - 1 / len(names)
            pred = p @ f + np.mean(list(exp.values()))
            cov = p @ cov @ p.T
            out["direct"] = metrics([e.ddg for e in edges], list(network.values()))
            out["edge_errors"] = {e.name: e.ddg - v for e, v in zip(edges, network.values())}
            out["incident_rmse"] = {s: float(np.sqrt(np.mean([out["edge_errors"][e.name] ** 2 for e in edges
                                                             if s in (e.ligand_a, e.ligand_b)]))) for s in states}
        observed = np.array([exp[k] for k in names])
        out.update(cycles=cycle_closures(edges), covariance_order=names, covariance=cov.tolist())
    out["compound"] = metrics(pred, observed)
    out["compound_errors"] = dict(zip(names, pred - observed))
    out["primary"] = out.get("direct", out["compound"])["rmse"]
    out["max_abs_error"] = max(map(abs, out.get("edge_errors", out["compound_errors"]).values()))
    return out


def rmse(x, centre):
    if centre:
        x = x - x.mean(axis=-1, keepdims=True)
    return np.sqrt(np.mean(x * x, axis=-1))


def compare_single(control, alternative, candidate):
    """Per-edge estimates only. A warning on one leg cannot cancel a warning on another."""
    paired, shared = {}, []
    for key, a in control["single_edges"].items():
        b = alternative["single_edges"][key]
        if candidate.startswith("O-") and a["charge_change"]:
            require(a == b, f"{key}: inactive charge-changing edge must reuse the control seed, value and SE")
            shared.append(key)
        paired[key] = b["value"] - a["value"]
    warnings = {}
    for field in ("low_overlap", "few_samples"):
        warnings[field] = [v for v in alternative[field] if v not in control[field]]
    return dict(paired_changes=paired, shared=shared, new_warnings=warnings,
                control=control, alternative=alternative)


def compare(protocol, target, control, alternative):
    a, b = control, alternative
    ab, jnk = protocol == "abfe", target == J
    field = "compound_errors" if ab or jnk else "edge_errors"
    keys = list(a[field])
    x, y = [np.array(list(arm[field].values())) for arm in (a, b)]
    loo = {key: float(rmse(np.delete(y, i), jnk) - rmse(np.delete(x, i), jnk)) for i, key in enumerate(keys)}
    guards = {"low_overlap": len(b["low_overlap"]) - len(a["low_overlap"]),
              "few_samples": len(b["few_samples"]) - len(a["few_samples"])}
    if not jnk:
        u, v = a["compound"], b["compound"]
        require(None not in (u["kendall_tau"], v["kendall_tau"]), "undefined Kendall tau")
        guards["tau_drop"] = u["kendall_tau"] - v["kendall_tau"]
        metric = "centred_rmse" if ab else "rmse"
        guards["compound_rmse"] = v[metric] - u[metric]
        if ab:
            guards["absolute_bias"] = abs(v["mean_signed_error"]) - abs(u["mean_signed_error"])
    boot = {}
    if not jnk:
        x, y = [np.array(list(arm["compound_errors"].values())) for arm in (a, b)]
        idx = np.random.default_rng(0).integers(len(x), size=(2000, len(x)))
        for centre in ([False, True] if ab else [True]):
            d = rmse(y[idx], centre) - rmse(x[idx], centre)
            boot["centred" if centre else "raw"] = np.quantile(d, [.025, .975]).tolist()
    return {"D": b["primary"] - a["primary"], "guards": guards, "leave_one_delta": loo,
            "paired_changes": {k: b[field][k] - a[field][k] for k in keys},
            "paired_compound_bootstrap_95": boot, "control": a, "alternative": b}


def screen(doc):
    protocol, arms = doc["protocol"], doc["arms"]
    ab = protocol == "abfe"
    target, seed = ("tyk2", 50_000_000) if ab else (T, 20261118)
    labels = ARMS[protocol]
    require(set(arms) == set(labels), f"screen needs {labels}")
    scored, failures = {}, {}
    for k, run in arms.items():
        if run.get("failure"):
            require(set(run) == {"failure"} and isinstance(run["failure"], str) and run["failure"].strip(),
                    f"{k}: give only the reason for a failed arm")
            failures[k] = run["failure"]
        else:
            require(run["seed"] == seed, f"{k}: wrong screening seed")
            scored[k] = score(protocol, target, seed, run, k)
    base = labels[0]
    require(base in scored, "control failed")
    comparisons = {k: compare(protocol, target, scored[base], v) for k, v in scored.items() if k != base}
    improved = [k for k, r in comparisons.items() if r["D"] < 0 and max(r["guards"].values()) <= 0]
    eligible = [k for k in improved if max(comparisons[k]["leave_one_delta"].values()) <= 0]

    def rank(k):
        return scored[k]["primary"], sum(a != b for a, b in zip(k, base)) if not ab else 1, scored[k]["steps"]

    report = dict(comparisons=comparisons, failures=failures, eligible=eligible, decision="retain")
    if improved and not eligible:
        report.update(decision="hold", reason="leave-one reversal")
    if eligible:
        winners = [k for k in eligible if rank(k) == min(map(rank, eligible))]
        if len(winners) != 1:
            report.update(decision="hold", reason="tied candidates")
        else:
            lock = dict(protocol=protocol, candidate=winners[0], screen_sha256=digest(doc))
            report.update(decision="freeze", lock=lock, locked_sha256=digest(lock))
    return report


def aggregate(results, target):
    if target == SINGLE:
        warnings = sum(len(items) for r in results for items in r["new_warnings"].values())
        status = "continue" if len(results) < 2 else "hold" if warnings else "checked"
        return dict(status=status, blocks=len(results), new_warnings=warnings)
    d = np.array([r["D"] for r in results])
    wins = int((d < 0).sum())
    guards = {k: float(np.mean([r["guards"][k] for r in results])) for k in results[0]["guards"]}
    loo = {k: float(np.mean([r["leave_one_delta"][k] for r in results])) for k in results[0]["leave_one_delta"]}
    status = "continue"
    if len(d) - wins >= 2:
        status = "retain"
    elif (len(d), wins) in ((5, 5), (9, 8)):
        status = "pass"
        if d.mean() >= 0 or max(guards.values()) > 0:
            status = "retain"
        elif target != J and max(loo.values()) > 0:
            status = "hold"
    return dict(status=status, wins=wins, blocks=len(d), mean=float(d.mean()), median=float(np.median(d)),
                range=[float(d.min()), float(d.max())], mean_guard_changes=guards, mean_leave_one=loo,
                delta_steps=sum(r["alternative"]["steps"] - r["control"]["steps"] for r in results))


def evaluate(mode, doc):
    if mode == "screen":
        return screen(doc)
    protocol, candidate = doc["protocol"], doc["candidate"]
    require(isinstance(candidate, str) and candidate, "one candidate required")
    paired = mode == "confirm"
    if paired:
        lock = doc["lock"]
        require(candidate in ARMS[protocol][1:] and lock["candidate"] == candidate and lock["protocol"] == protocol
                and re.fullmatch("[0-9a-f]{64}", lock["screen_sha256"])
                and doc["locked_sha256"] == digest(lock), "candidate differs from frozen screen")
    targets = list(COUNTS[protocol])
    if protocol == "rbfe":
        targets = (targets[:2] if candidate.startswith("O-") else targets) + [SINGLE]
    results, summary = {}, {}
    for pair in doc["pairs"]:
        target, block, seed = pair["target"], pair["block"], pair["seed"]
        require(pair["candidate"] == candidate, "candidate changed between pairs")
        require(type(seed) is int and type(block) is int, "invalid seed or block")
        block_results = results.setdefault(target, [])
        if paired:
            require(target in targets and block == len(block_results) + 1 and block <= (2 if target == SINGLE else 9),
                    f"{target}: unexpected target, block or order")
            require(pair["locked_sha256"] == doc["locked_sha256"], "pair belongs to another screen")
            offset = ({T: 0, J: 1, "tyk2": 2, "a2a": 3, SINGLE: 4}[target] if protocol == "rbfe"
                      else 5 + targets.index(target))
            expected = block * 100_000_000 + offset * 10_000_000
            if protocol == "abfe":
                expected += ARMS[protocol].index(candidate) * 200_000
            require(seed == expected, f"{target}: expected seed {expected}")
            require(not block_results or summary[target]["status"] == "continue", "extra trial after stopping")
        require((not paired and target != SINGLE) or ("second" not in pair and "combined" not in pair),
                "one candidate only for confirmation or ordinary single edges")
        labels = (ARMS[protocol][0], candidate) if paired else (None, None)
        scores = [score(protocol, target, seed, pair[k], lab) for k, lab in zip(("control", "alternative"), labels)]
        if paired:
            seen = {prev[k]["estimate_sha256"] for prev in block_results for k in ("control", "alternative")}
            require(not any(s["estimate_sha256"] in seen for s in scores),
                    f"{target}: a complete estimate and error vector was reused across independent blocks")
        result = compare_single(*scores, candidate) if target == SINGLE else compare(protocol, target, *scores)
        if "second" in pair or "combined" in pair:
            second, both = [score(protocol, target, seed, pair[k]) for k in ("second", "combined")]
            result["second"] = compare(protocol, target, scores[0], second)
            result["combined"] = compare(protocol, target, scores[0], both)
            result["interaction"] = result["combined"]["D"] - result["second"]["D"] - result["D"]
        result.update(block=block, seed=seed)
        block_results.append(result)
        summary[target] = aggregate(block_results, target)
    report = dict(protocol=protocol, candidate=candidate, results=results, summary=summary, decision="diagnostic")
    if not paired:
        require(len(doc["pairs"]) == 1, "pair takes one diagnostic comparison")
        return report
    pending = [t for t in targets if summary.get(t, {}).get("status") in (None, "continue")]
    checks = [k for k in ("gpu", "matched", "active", "default_inputs") if doc.get("checks", {}).get(k) is not True]
    statuses = {s["status"] for s in summary.values()}
    decision = ("hold" if "hold" in statuses or checks else "retain" if "retain" in statuses
                else "continue" if pending else "propose")
    report.update(decision=decision, pending=pending, unverified=checks)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pair", "screen", "confirm"])
    parser.add_argument("study", type=Path)
    args = parser.parse_args()
    try:
        report = evaluate(args.mode, json.loads(args.study.read_text(), object_pairs_hook=unique))
        print(json.dumps(report, allow_nan=False, indent=2))
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, WorkflowError, StorageError,
            ConditionsError, yaml.YAMLError) as exc:
        parser.exit(2, json.dumps({"decision": "hold", "reason": str(exc)}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
