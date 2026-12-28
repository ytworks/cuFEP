"""Driver of a relative run: configuration -> network -> prepared edges -> legs -> ddG and dG.

Output directory
    ``resolved_config.yaml``  the configuration of the run, auto settings resolved
    ``network.json``          the ligands and the edges (given or planned by LOMAP)
    ``edges/<A>~<B>/``        an edge: ``prep/`` (end states, mapping), ``repeat_<r>/{complex,solvent}/`` (legs)
    ``edges.csv``, ``ligands.csv``, ``summary.json``  the results; ``cufep.log``, ``timing.json``
"""
from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import yaml

from cufep import jsonio
from cufep.config.schema import config_yaml
from cufep.files import publish_text, publish_with
from cufep.rbfe.config import RbfeConfig, RbfeSampling
from cufep.rbfe.mapping import edge_config
from cufep.rbfe.network import Edge, cycle_closures, edge_ddg, ligand_dg
from cufep.rbfe.prep import edge_name, prep_record
from cufep.workflow import (
    KCAL,
    WATER_MOVES,
    WATER_RULE,
    WATER_VALUES,
    EndsOnASignal,
    NotRunRecord,
    RootRecordError,
    WorkflowError,
    _Log,
    any_water_moves_differ,
    begin_not_run_record,
    ended_unseen,
    ended_well,
    is_there,
    keep_out_the_legs_not_run,
    keep_record_of_units,
    left_out_by_the_set,
    leg_state,
    never_raising,
    read_root_exclusions,
    record_exclusions_at_root,
    refuse_links_on_the_way,
    select_ligands,
    split_at_a_stop,
    units_not_run,
    water_moves_of_leg,
    water_moves_text,
    water_values_recorded,
    without_records,
)


def ligands_of(rcfg: RbfeConfig) -> list:
    from cufep.prep.ligand import load_ligands

    records = load_ligands(rcfg.system.ligands)
    ligands = select_ligands(records, rcfg.system.ligand_names, "system.ligand_names")
    names = [lig.name for lig in ligands]
    unknown = set(rcfg.alchemy.septop_multiplicity) - {lig.name for lig in records}
    if unknown:
        raise WorkflowError(f"alchemy.septop_multiplicity names unknown ligands: {', '.join(sorted(unknown))}")
    if len(set(names)) != len(names):
        raise WorkflowError("ligand names in the SDF are not unique; give every record a distinct title line")
    if any("~" in name or "/" in name for name in names):
        raise WorkflowError("a ligand name has '~' or '/', which name the directories of the edges")
    if rcfg.analysis.state_populations:
        from cufep.analysis.populations import population_model

        population_model(rcfg, ligands)
    return ligands


def resolve_single_edge(rcfg: RbfeConfig, log=print, *, report=None) -> RbfeConfig:
    """Resolve only missing input-dependent choices across the full ordinary RBFE network.

    Capture explicit choices before rebuilding the nested models. Benchmarks retain
    their pinned protocols, including when they run one member of a larger map.
    """
    from cufep.config.auto import resolve_phosphorylation
    from cufep.rbfe.automatic import resolve_network

    def decision(key, value, reason):
        if log is not None:
            log(f"auto: {key} = {value} ({reason})")
        if report is not None:
            report.add(key, value, reason)

    explicit = rcfg.alchemy.model_fields_set
    gcmc_given = bool(rcfg.sampling.gcmc.model_fields_set)
    chosen = resolve_phosphorylation(rcfg, log=None)
    if chosen is not rcfg:
        decision("forcefield.phosphorylated", "true", "phosphorylated residues in the input PDB")
    # Rebuild nested models too, including lists mutated in place since YAML validation.
    raw = chosen.model_dump(mode="python")
    if not gcmc_given:
        # Reevaluate an implied value if a caller changed topology or water moves after loading.
        raw["sampling"].pop("gcmc", None)
    cfg = RbfeConfig.model_validate(raw)
    if cfg.implicit_gcmc_off:
        reason = "water swap" if cfg.sampling.water_swap.enabled else "separated topologies"
        decision("sampling.gcmc.enabled", "false", reason)
    ligands = ligands_of(cfg)
    if len(ligands) < 2:
        raise WorkflowError("a relative calculation requires at least two ligands")
    if cfg.network.edges is None and cfg.alchemy.topology == "hybrid":
        edges = None  # LOMAP can leave even two ligands disconnected
    else:
        edges, _ = edges_of(cfg, ligands, log=lambda _line: None)
    resolve_network(cfg, ligands, edges, explicit, gcmc_given, decision)
    return RbfeConfig.model_validate(cfg.model_dump(mode="python"))


def experiment_of(rcfg: RbfeConfig, ligands) -> dict[str, float]:
    """Experimental binding free energies (kcal/mol) of the ligands that have one: the CSV of
    ``system.experiment`` or the tags of the SDF records."""
    out: dict[str, float] = {}
    if rcfg.system.experiment is not None:
        from cufep.analysis.populations import read_experiment

        return read_experiment(rcfg.system.experiment, (lig.name for lig in ligands))
    if not rcfg.system.use_sdf_experiment or rcfg.analysis.state_populations:
        return {}
    for lig in ligands:
        for key in ("r_exp_dg", "exp_dg", "dG_exp"):
            if key in lig.properties:
                try:
                    out[lig.name] = float(lig.properties[key])
                    break
                except ValueError:
                    pass
    return out


def edges_of(rcfg: RbfeConfig, ligands, log=print) -> tuple[list[tuple[str, str]], str]:
    """The edges of the run and how they were obtained."""
    names = [lig.name for lig in ligands]
    if rcfg.network.edges is not None:
        edges = [(a, b) for a, b in rcfg.network.edges]
        unknown = sorted({n for e in edges for n in e} - set(names))
        if unknown:
            raise WorkflowError(f"network.edges names ligands that are not ligands of the run: {', '.join(unknown)}")
        how = "given (network.edges)"
    elif rcfg.alchemy.topology == "septop":
        if len(names) != 2:
            raise WorkflowError("give network.edges for a SepTop network with more than two ligands")
        edges, how = [(names[0], names[1])], "two separated ligands in SDF order"
    else:
        from cufep.rbfe.mapping import plan_network

        n = rcfg.network
        edges = plan_network(ligands, rcfg.mapping.settings(), n.distance_cutoff, n.max_path_length,
                             n.require_cycle_covering)
        how = "planned by LOMAP"
    import networkx as nx

    rcfg.sampling.terminal_flip.check_edges(edges)
    graph = nx.Graph(edges)
    graph.add_nodes_from(names)
    if not nx.is_connected(graph):
        raise WorkflowError("the edges do not connect all ligands of the run: "
                            + "; ".join(", ".join(sorted(c)) for c in nx.connected_components(graph)))
    log(f"{len(edges)} edge(s) ({how}): " + ", ".join(f"{a} -> {b}" for a, b in edges))
    return edges, how


def _check_flip_axes(cfg, a, b, mapping=None) -> None:
    """Validate explicit flips before preparation. The actual constraints are checked again per leg."""
    axes = cfg.sampling.terminal_flip.axes_for(a.name, b.name)
    if not axes:
        return
    from cufep.rbfe.mapping import edge_mapping
    from cufep.sampling.terminal_flip import mapped_flip_groups

    if mapping is None:
        mapping, _ = edge_mapping(cfg, a, b)
    try:
        mapped_flip_groups(a.to_rdkit(), b.to_rdkit(), mapping, axes=axes)
    except ValueError as exc:
        raise WorkflowError(f"{a.name} -> {b.name}: sampling.terminal_flip.axes: {exc}") from exc


def check_edge_selections(rcfg, ligands, edges, only_edges=None, only_legs=None):
    """Validate directed axes and physical endpoint inputs before a run or benchmark writes."""
    from cufep.rbfe.charge import check_edge_charge
    from cufep.rbfe.leg import check_schedule_inputs
    from cufep.rbfe.septop_md import check_interaction_ligands

    check_schedule_inputs(rcfg, ((edge_name(a, b), r, leg) for a, b in edges
                                 if not only_edges or edge_name(a, b) in only_edges
                                 for r in range(rcfg.sampling.repeats)
                                 for leg in (only_legs or ("complex", "solvent"))))
    by_name = {lig.name: lig for lig in ligands}
    for a, b in edges:
        if not only_edges or edge_name(a, b) in only_edges:
            cfg = edge_config(rcfg, a, b)
            check_edge_charge(cfg, by_name[a], by_name[b])
            _check_flip_axes(cfg, by_name[a], by_name[b])
            if not only_legs or "complex" in only_legs:
                check_interaction_ligands(cfg, [by_name[a], by_name[b]])


def mapped_edges(rcfg: RbfeConfig, ligands, edges) -> list[dict]:
    """The atom mapping of every edge as the preparation makes it (Kartograf with the settings of the run), its
    counts and its LOMAP score: what `cufep rbfe plan` and `cufep benchmark plan` show before anything runs."""
    from cufep.rbfe.charge import check_edge_charge
    from cufep.rbfe.leg import check_schedule_inputs
    from cufep.rbfe.mapping import edge_mapping
    from cufep.rbfe.septop_md import check_interaction_ligands
    from cufep.run import check_protein_selectors

    check_schedule_inputs(rcfg, ((edge_name(a, b), r, leg) for a, b in edges
                                 for r in range(rcfg.sampling.repeats) for leg in ("complex", "solvent")))
    check_protein_selectors(rcfg)
    by_name = {lig.name: lig for lig in ligands}
    out = []
    for a, b in edges:
        cfg = edge_config(rcfg, a, b)
        check_edge_charge(cfg, by_name[a], by_name[b])
        check_interaction_ligands(cfg, [by_name[a], by_name[b]])
        mapping, score = edge_mapping(cfg, by_name[a], by_name[b])
        _check_flip_axes(cfg, by_name[a], by_name[b], mapping)
        out.append({"ligand_a": a, "ligand_b": b, "mapped": len(mapping),
                    "unique_a": by_name[a].n_atoms - len(mapping), "unique_b": by_name[b].n_atoms - len(mapping),
                    "lomap_score": score})
    return out


def check_windows_of_the_solvent_leg(rcfg: RbfeConfig, out_dir: Path, edges, only_legs) -> None:
    """Refuses, before the edges are prepared and anything is set aside, a run of complex legs alone that take the
    windows of the solvent leg (`lambda_schedule.adaptive.legs: solvent`) where a solvent leg has none it can give: no
    leg of the run makes them, and the complex leg takes those there. They are looked at without following a link and
    read as a schedule of the solvent leg, of the REST2 scale of the run (review of 098f16a: windows the complex leg
    could not take were found by the leg, after its own had been set aside). The way to them is looked at from the
    output directory down, the solvent leg itself among it, whether or not its edge is left out (review of 8913d6d:
    with the directory of the solvent leg of an edge left out a link to another place, its windows were taken), and
    the solvent leg is read as the one reader of the state of a leg reads it: one that failed, or that says it is
    started again in a new process, is started by no run of complex legs alone (review of 8913d6d: the complex leg
    was set aside first, and then ended, or waited 89 looks for a start that never came)."""
    from cufep.alchemy.schedule import rest2_scale_differs, scale_named
    from cufep.rbfe.leg import STAGES, check_rest2_windows
    from cufep.workflow import _kind_of, _schedule_of_this_leg, check_placement, leg_state, link_on_the_way

    s = rcfg.lambda_schedule
    if (not only_legs or "solvent" in only_legs or s.mode != "adaptive" or s.adaptive.legs != "solvent"
            or getattr(s, "file", None) is not None):
        return
    rest2 = getattr(getattr(rcfg, "sampling", None), "rest2", None)
    scale = None if rest2 is None else (rest2.scale if rest2.scale > 1.0 else 1.0)
    problems = []
    for a, b in edges:
        for r in range(rcfg.sampling.repeats):
            solvent = out_dir / "edges" / edge_name(a, b) / f"repeat_{r}" / "solvent"
            link = next((p for p in (link_on_the_way(out_dir, solvent / name)
                                     for name in ("schedule.yaml", "start_configs.npz")) if p), None)
            if link is not None:
                problems.append(f"{edge_name(a, b)}/repeat_{r}: {link}")
                continue
            state, data = leg_state(solvent, root=False)
            if state == "failed" and not data.get("interrupted"):
                problems.append(f"{edge_name(a, b)}/repeat_{r}: its solvent leg failed "
                                f"({str(data.get('error'))[:200]})")
                continue
            kinds = [_kind_of(solvent / name) for name in ("schedule.yaml", "start_configs.npz")]
            if kinds != ["file", "file"]:
                problems.append(f"{edge_name(a, b)}/repeat_{r} has none yet" if "absent" in kinds else
                                f"{edge_name(a, b)}/repeat_{r} has them as a link or as files that cannot be looked at")
                continue
            try:
                from cufep.alchemy.gamd_schedule import check_config

                schedule = _schedule_of_this_leg(solvent / "schedule.yaml", "solvent", STAGES)
                check_rest2_windows(schedule, solvent / "schedule.yaml")
                check_placement(rcfg, schedule, "solvent", solvent / "schedule.yaml")
                if hasattr(getattr(rcfg, "sampling", None), "gamd"):
                    check_config(schedule, rcfg.sampling.gamd)
            except Exception as exc:  # noqa: BLE001  (what it cannot be read as is said)
                problems.append(f"{edge_name(a, b)}/repeat_{r}: {exc}")
                continue
            if scale is not None and rest2_scale_differs(schedule.rest2_scale, scale):
                problems.append(f"{edge_name(a, b)}/repeat_{r} has them for a REST2 scale of "
                                f"{scale_named(schedule.rest2_scale)}, and this run has {scale_named(scale)}")
    if problems:
        raise WorkflowError("--leg complex with lambda_schedule.adaptive.legs: solvent takes the windows of the "
                            f"solvent leg: {'; '.join(problems[:5])}. Nothing was changed: run the solvent leg too")


def check_legs_have_their_windows(out_dir: Path, edges, repeats: int, only_legs) -> None:
    """Before a run moves or writes anything: every leg it runs that has samples (or the checkpoint of their start)
    has the schedule of their windows (:func:`cufep.engine.leg.check_samples_have_their_windows`), so that a leg is
    not refused after its result was set aside (fifth review of PR #18, the class of the ABFE's)."""
    from cufep.engine.leg import check_samples_have_their_windows
    from cufep.rbfe.leg import check_rest2_windows
    from cufep.workflow import read_schedule

    for a, b in edges:
        for r in range(repeats):
            for leg in ("solvent", "complex"):
                if only_legs and leg not in only_legs:
                    continue
                leg_dir = out_dir / "edges" / edge_name(a, b) / f"repeat_{r}" / leg
                sched = leg_dir / "schedule.yaml"
                states = None
                if sched.exists():
                    schedule = read_schedule(sched, leg)
                    check_rest2_windows(schedule, sched)
                    states = [state.to_dict() for state in schedule.states]
                check_samples_have_their_windows(leg_dir, states)


def check_pre_equilibrations(rcfg: RbfeConfig, out_dir: Path, edges, infos: dict, only_legs) -> None:
    """Before a run moves or writes anything: the pre-equilibration that a leg it runs has is one this run can use
    (:func:`cufep.workflow.check_equil_file` and :func:`cufep.rbfe.leg.check_equil_terms`, the checks the leg makes
    when it begins). Review of PR #21: a
    directory of a version before the grand canonical moves of water, run again with the same YAML, was refused by
    its legs one by one, after the run had replaced ``resolved_config.yaml`` and every leg had set its result
    aside, and the edges that had a ddG had none. The refusal of such a directory says how it is continued as it
    was made."""
    from cufep.rbfe.leg import check_equil_terms
    from cufep.rbfe.septop_md import check_endpoints
    from cufep.workflow import check_equil_file, gcmc_in, leg_seed

    for a, b in edges:
        info = infos.get(edge_name(a, b))
        if info is None:
            continue                                        # not prepared yet: it has no legs
        cfg = edge_config(rcfg, a, b)
        edge_dir = out_dir / "edges" / edge_name(a, b)
        for r in range(rcfg.sampling.repeats):
            if cfg.alchemy.topology == "septop" and (not only_legs or "complex" in only_legs):
                check_endpoints(cfg, edge_dir, r)
            for leg in ("solvent", "complex"):
                equil_file = edge_dir / f"repeat_{r}" / leg / "equil.npz"
                if (only_legs and leg not in only_legs) or not equil_file.exists():
                    continue
                with np.load(equil_file) as eq:
                    stored = json.loads(str(eq["made_with"])) if "made_with" in eq.files else None
                    in_membrane = leg == "complex" and info["legs"][leg].get("barostat") == "membrane"
                    try:
                        check_equil_file(eq, equil_file, cfg, leg, in_membrane, leg_seed(cfg, r, leg),
                                         lambda _message: None)
                    except WorkflowError as exc:
                        if stored is not None and "gcmc" not in stored and gcmc_in(cfg, leg):
                            raise WorkflowError(
                                f"{exc} This leg was made without grand canonical moves of water, which a relative "
                                "calculation makes in its complex leg by default: with sampling.gcmc.enabled: false "
                                "the calculation is continued as it was made.") from exc
                        raise
                check_equil_terms(equil_file, cfg)


#: how many legs are checked at the same time before a run (:func:`check_legs_reuse`): the hybrid System of a leg
#: with samples is built for its checksum, which takes seconds for a complex leg (tens in a bilayer)
CHECK_WORKERS = 8


def check_legs_reuse(rcfg: RbfeConfig, out_dir: Path, edges, infos: dict, only_legs, log=print) -> None:
    """Before a run moves or writes anything: the lambda windows and the samples of every leg it runs are ones it
    can go on from (:func:`cufep.rbfe.leg.check_leg_reuse`: the settings, and the checksum of the System of this
    run). The legs that have windows are checked at the same time, in processes of their own; the first refusal,
    in the order of the legs, stops the run."""
    from cufep.rbfe.leg import leg_reuse_problem

    todo = [(str(out_dir / "edges" / edge_name(a, b)), leg, r)
            for a, b in edges if infos.get(edge_name(a, b)) is not None
            for r in range(rcfg.sampling.repeats) for leg in ("solvent", "complex")
            if (not only_legs or leg in only_legs)
            and (out_dir / "edges" / edge_name(a, b) / f"repeat_{r}" / leg / "schedule.yaml").exists()]
    if not todo:
        return
    config = rcfg.model_dump(mode="json")
    workers = min(len(todo), CHECK_WORKERS)
    if workers > 1:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor

        log(f"checking the lambda windows and samples that {len(todo)} leg(s) have before the run")
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            problems = list(pool.map(leg_reuse_problem, [config] * len(todo), *zip(*todo)))
    else:
        problems = [leg_reuse_problem(config, *item) for item in todo]
    for problem in problems:
        if problem:
            raise WorkflowError(problem)


def read_leg_result(file: Path) -> dict | None:
    """The result of a leg (``result.json``), or None for a leg without one. Raises WorkflowError, with the name
    of the file, for one that cannot be read (truncated, or not the record of a leg): the results of a directory
    are combined from every leg, and a file that fails there fails for all of them."""
    file = Path(file)
    if not file.exists():
        return None
    try:
        result = json.loads(file.read_text())
    except (OSError, ValueError) as exc:
        raise WorkflowError(f"{file} cannot be read ({type(exc).__name__}: {exc}); it is damaged. Put the file "
                            "back, or run the leg again") from exc
    problem = leg_result_problem(result)
    if problem:
        raise WorkflowError(f"{file} is not the result of a leg ({problem}); it is damaged. Put the file back, or "
                            "run the leg again")
    return result


def finished_leg_result(leg_dir: Path) -> dict | None:
    """The result of a leg as the one reader of the state of a leg gives it (:func:`cufep.workflow.leg_state`: a leg
    whose error is newer than its result failed, also where its run could not set an earlier result aside; review of
    cba59d4), held to what an edge is combined from (:func:`leg_result_problem`); None for a leg without one. A result
    that cannot be read, or is not the result of a leg, raises WorkflowError as :func:`read_leg_result` does."""
    from cufep.workflow import leg_state

    state, data = leg_state(Path(leg_dir))
    file = Path(leg_dir) / "result.json"
    if state == "finished":
        problem = leg_result_problem(data)
        if problem:
            raise WorkflowError(f"{file} is not the result of a leg ({problem}); it is damaged. Put the file back, or "
                                "run the leg again")
        return data
    if state == "failed" and data.get("unreadable") == "result.json":
        raise WorkflowError(f"{file} cannot be read ({data['error']}); it is damaged. Put the file back, or run the "
                            "leg again")
    return None


def leg_result_problem(result) -> str | None:
    """Why a value read from ``result.json`` is not the result of a leg as the results of an edge are combined
    from it (:func:`edge_result`), or None: its free energy and standard error are numbers (or not there: a leg
    without them is not combined), and a leg with both has its lambda windows and the two checks of its
    analysis. One place for what is read there (the review of 885fde5: a file that was a record and not such a
    result passed the check before a run, and the run failed when it combined the results)."""
    def number(x) -> bool:
        return isinstance(x, (int, float)) and not isinstance(x, bool)

    if not isinstance(result, dict):
        return "it is not a record"
    for key in ("delta_g", "delta_g_error"):
        if result.get(key) is not None and not number(result[key]):
            return f"{key} is not a number"
    if result.get("delta_g") is None or result.get("delta_g_error") is None:
        return None
    quality = result.get("quality") if isinstance(result.get("quality"), dict) else {}
    overlap, samples = quality.get("overlap"), quality.get("samples")
    if "n_states" not in result:
        return "it has no n_states"
    if not isinstance(overlap, dict) or "lowest" not in overlap or "ok" not in overlap:
        return "it has no quality.overlap with lowest and ok"
    if not isinstance(samples, dict):
        return "it has no quality.samples"
    return None


def read_summary(stored: Path) -> dict | None:
    """The summary a directory has, or None: there is none, or it cannot be read. A summary can be read if it is
    the record a run writes, as far as the checks of what is kept go by it: its edges have a name and a list of
    repeats, each with its number (the review of 885fde5: a record of another shape raised errors of its own in
    those checks, or switched one off without a word). One that cannot be read is no record, and the tables of
    the directory are held instead."""
    try:
        summary = json.loads(Path(stored).read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(summary, dict) or not isinstance(summary.get("edges"), list):
        return None
    for edge in summary["edges"]:
        if not isinstance(edge, dict) or not isinstance(edge.get("edge"), str) \
                or not isinstance(edge.get("repeats", []), list):
            return None
        for repeat in edge.get("repeats", []):
            number = repeat.get("repeat") if isinstance(repeat, dict) else None
            if not isinstance(number, int) or isinstance(number, bool):
                return None
    return summary


def stored_edges(summary: dict | None) -> list[dict]:
    """The edges of the summary a directory has (:func:`read_summary`) that were made from the results of their
    legs (:func:`made_from_results`)."""
    return [e for e in (summary or {}).get("edges", [])
            if isinstance(e, dict) and "edge" in e and made_from_results(e)]


#: what the grand canonical moves of water of a complex leg are named by where their record is gone
WATER_RECORD = "(the record of its samples, from which the summary has the grand canonical moves of water of the leg)"


def water_moves_lost(held, read) -> bool:
    """Whether what a summary holds of the grand canonical moves of water of a complex leg (``held``: a value of
    the water, the rule of the mover) is not given any more by what is read of the leg now (``read``)."""
    # (of a leg that is read as made with the moves: a leg read as made without them is another result, which
    # the comparison of the legs tells)
    return isinstance(held, dict) and isinstance(read, dict) and bool(read.get("enabled")) and any(
        held.get(key) is not None and read.get(key) is None for key in (*WATER_VALUES, WATER_RULE))


def water_moves_changed(held, read, keys=(*WATER_VALUES, WATER_RULE)) -> list[str]:
    """What a summary holds of the grand canonical moves of water of a complex leg (``held``) that what is read of the
    leg now (``read``) gives as another known value, of the values named (``keys``): ``name: held, read`` of each. A
    leg that is not run again does not change its water: one whose record of its samples was replaced under it is no
    correction, and the summary is not made again from it (review of 8913d6d: the manifest of a leg, replaced by one of
    another calculation, made the network of the other water). A run of the leg changes it."""
    if not (isinstance(held, dict) and isinstance(read, dict) and read.get("enabled")):
        return []
    return [f"{key}: {held.get(key)} held, {read.get(key)} read" for key in keys
            if held.get(key) is not None and read.get(key) is not None and held.get(key) != read.get(key)]


def water_of_the_samples(result: dict) -> tuple[str, ...]:
    """The values of the water of a complex leg that are read from the record of its samples, as
    :func:`cufep.workflow.water_moves_of_leg` reads them: every one where its result records none, the rule of the
    mover alone where the result records the values and not the rule (a version before the rule was recorded), none
    where the result records them all. Only those can change under a leg that is not run again: a result that records
    them is the leg's own record, and a leg run again writes a new one with its values (an independent review of
    bec134b: a summary not yet written again after the complex legs ran with a corrected value of the water refused
    the analysis and every later run; review of d3f7278: the rule of a result that records the values alone was taken
    from a record of the samples replaced under it)."""
    recorded = result.get("water_moves") if isinstance(result, dict) else None
    if not isinstance(recorded, dict):
        return (*WATER_VALUES, WATER_RULE)
    if recorded.get("enabled") and WATER_RULE not in recorded:
        return (WATER_RULE,)
    return ()


def water_held(edge: dict, repeats: int | None = None) -> dict[int, dict]:
    """What a summary holds of the grand canonical moves of water of the complex leg of each repeat of an edge with a
    ddG of its own, by repeat: the repeat's record of them; of a summary that holds them of the edge alone, not of its
    repeats, the edge's, which the repeats of its ddG agreed in, without the values of the water for a repeat the edge
    names among those that did not record them. One reader for the analysis that writes the summary again and for
    the run that combines the legs (an independent review of f65fcda: the two held a summary of the water of an edge
    alone otherwise, the one refused what the other combined, and a repeat without a ddG was held to it).

    ``repeats``: the repeats the directory combines now, as its configuration records them (the others are not read
    and are held to nothing, as :func:`files_gone` has it; the owner's review of 1d54b9a, P2: a directory whose
    ``sampling.repeats`` was lowered was combined by a run and refused by the analysis, for the water of a repeat
    that is left out)."""
    entries = [r for r in edge.get("repeats") or [] if isinstance(r, dict) and "ddg" in r and "repeat" in r
               and (repeats is None or (isinstance(r["repeat"], int) and 0 <= r["repeat"] < repeats))]
    if any(isinstance(r.get("water_moves"), dict) for r in edge.get("repeats") or [] if isinstance(r, dict)):
        return {r["repeat"]: r.get("water_moves") for r in entries}
    conditions = edge.get("conditions")
    of_edge = conditions.get("water_moves") if isinstance(conditions, dict) else None
    if not isinstance(of_edge, dict):
        return {}
    named = edge.get("water_values_not_recorded")
    # (the repeats as a summary writes them: a number, never True, which is an int in Python)
    unrecorded = ({n for n in named if isinstance(n, int) and not isinstance(n, bool)}
                  if isinstance(named, list) else set())
    without = {key: value for key, value in of_edge.items() if key not in WATER_VALUES}
    return {r["repeat"]: without if r["repeat"] in unrecorded else of_edge for r in entries}


def water_read_now(edge_dir: Path | None, repeat: int, of_made) -> tuple[dict | None, tuple[str, ...] | None]:
    """What the complex leg of a repeat gives of the grand canonical moves of water now, as the run that combines the
    legs reads it (:func:`cufep.workflow.water_moves_of_leg` of its result, from the directory of the edge), and which
    of those values come from the record of its samples (:func:`water_of_the_samples`; None where the result cannot be
    read to tell). A leg that is not finished gives nothing to compare: that its result is gone is refused by
    :func:`files_gone` before. Without a directory, what the edge made again holds of the repeat, with every value
    taken as one of the samples. One reader with the check before a run (an independent review of 22e8bc0: the
    analysis read the repeats of the edge made again, which hold the water only while they have a ddG, so a repeat
    whose solvent leg a stopped run had begun was not compared, and the next analysis took a record of the samples
    replaced under its complex leg)."""
    from cufep.workflow import leg_state, water_moves_of_leg

    if edge_dir is None:
        return of_made, (*WATER_VALUES, WATER_RULE)
    directory = Path(edge_dir) / f"repeat_{int(repeat)}" / "complex"
    state, result = leg_state(directory)
    if state == "failed" and result.get("unreadable") == "result.json":
        return of_made, None
    if state != "finished":
        return None, ()
    return water_moves_of_leg(result, directory), water_of_the_samples(result)


def water_record_changed(stored: dict, made: dict | None, edge_dir: Path | None = None,
                         repeats: int | None = None) -> list[str]:
    """Of an edge of the summary a directory has (``stored``) and the same edge made again from the results of its
    legs (``made``): its repeats whose values of the water the summary holds (:func:`water_held`) and that are read as
    other values now (:func:`water_moves_changed`) from the record of the samples of their complex leg
    (:func:`water_of_the_samples`; the legs in ``edge_dir``). Where a value is read as another and the result of the
    leg cannot be read to tell where it comes from, nothing is written (WorkflowError; review of d3f7278: one read of
    the result that failed took a record of the samples replaced under the leg for the leg's own, and the network of
    another water was written)."""
    again = {r["repeat"]: r for r in (made or {}).get("repeats") or [] if "repeat" in r}
    out = []
    for n, held in water_held(stored, repeats).items():
        read, keys = water_read_now(edge_dir, n, (again.get(n) or {}).get("water_moves"))
        changed = water_moves_changed(held, read, keys if keys is not None else (*WATER_VALUES, WATER_RULE))
        if changed and keys is None:
            directory = Path(edge_dir) / f"repeat_{int(n)}" / "complex"
            raise WorkflowError(f"the values of the water that the summary holds of {directory} are read as others now "
                                f"({'; '.join(changed)}), and whether they are those of its result or of the record of "
                                "its samples cannot be told (its result cannot be read). Nothing was written")
        if changed:
            out.append(f"repeat_{n}/complex/hrex ({'; '.join(changed)})")
    return out


def leg_being_run(leg_dir: Path) -> bool:
    """Whether a run began the leg and did not finish it: its marker of a started leg is there (the run was
    stopped), or the error of a leg that failed. Such a leg has no result, which is an ordinary state of a
    directory; ``result.previous.json`` does not say it, since it stays when the leg has finished again (sixth
    review of PR #21). Its records are looked at as every record, the copies of its error outside its directory
    among them (review of 4b61933)."""
    from cufep.workflow import STARTED_FILE, failure_records, is_there

    return any(is_there(path) for path in (Path(leg_dir) / STARTED_FILE, Path(leg_dir) / "error.json",
                                           *failure_records(leg_dir)))


def check_results_combined(out_dir: Path, edges, selected, only_legs, repeats: int,
                           left_out: dict[str, str] | None = None) -> None:
    """Before a run writes anything: the results it will combine at its end without sampling them must still be
    what the directory made them from. The run writes a summary of all edges when it ends, as `cufep rbfe analyze
    --write` does, and what is gone is not compared there: an edge whose repeats the summary refused a ddG for
    their other values of the water is combined once the record of the samples of one repeat, or the result of
    one, is moved away (fifth review of PR #21, found for --write; the same state through the run). Refused:

    - an edge with the result of a leg and without the record of its prepared systems (``prep/prep.json``): the
      prepared edges of a network are compared by that record, and an edge without it is left out;
    - a leg result that the summary of the directory read and that is gone, for a leg this run does not sample;
      not where a run began the leg and did not finish it (:func:`leg_being_run`), which is an ordinary state of
      a directory;
    - what the summary holds of the grand canonical moves of water of a complex leg this run does not sample and
      the result of that leg, with the record of its samples, gives no more (:func:`water_moves_lost`).

    Each leg is held to the summary by itself, whatever the other leg of its repeat has now, and only the repeats
    that this run combines (those of its ``sampling.repeats``). Sixth review of PR #21: with --leg solvent, a
    complex leg whose record was gone was not looked at while the solvent leg of its repeat had no result, and
    was combined when that leg had finished; a result moved away passed for the ``result.previous.json`` of an
    earlier, finished run of the leg; a repeat beyond those of the configuration was asked for. Seventh: a result
    that cannot be read (a truncated file) was looked at only for a complex leg of a repeat the summary read; the
    run sampled the other edge and failed when it combined the results. Where the summary
    cannot be read, the ddG that ``edges.csv`` holds of the edges this run does not run must be those their legs
    give (:func:`tables_changed`). The legs of an edge left out before the run (``left_out``) that it does not sample
    are not combined (they are kept out), and are not held to anything here (review of f73730c). Raises
    WorkflowError."""
    out_dir = Path(out_dir)
    kept = read_summary(out_dir / "summary.json")
    had = {e["edge"]: e for e in stored_edges(kept)}
    chosen = {edge_name(a, b) for a, b in selected}
    left_out = units_not_run(out_dir) if left_out is None else dict(left_out)   # (one reader of the record)

    def sampled(name: str, leg: str) -> bool:
        # (or not combined: a leg of an edge left out before that the run does not sample stays out)
        return (name in chosen and (not only_legs or leg in only_legs)) or name in left_out

    if kept is None:
        # no summary that can be read: the tables are the record of every edge with a leg this run does not
        # sample (the edges it does not run; with --leg, every edge). No repeat of them can be held to a record
        # of its own, so the legs as they are must give the ddG of the table, whatever the run samples of the
        # edge (the review of ba1f056: with --leg solvent a complex result moved away passed, the edge being one
        # the run runs)
        reused = [(a, b) for a, b in edges
                  if not all(sampled(edge_name(a, b), leg) for leg in ("complex", "solvent"))]
        changed = tables_changed(out_dir, [edge_result(out_dir / "edges" / edge_name(a, b), a, b, repeats)
                                           for a, b in reused], ligands=False,
                                 only={edge_name(a, b) for a, b in reused})
        if changed:
            shown = "; ".join(changed[:3]) + (" ..." if len(changed) > 3 else "")
            raise WorkflowError(
                f"{out_dir / 'summary.json'} cannot be read or is not there, and edges.csv holds {len(changed)} "
                f"value(s) of edges with a leg this run does not sample that the results of their legs do not "
                f"give ({shown}): the run would write them again from what is there. Nothing was changed. Put "
                "the files back; or make the summary again from the legs the tables were made from (cufep rbfe "
                "analyze DIRECTORY --write); or run those edges whole; or run the calculation in a new output.dir")

    gone = []
    for a, b in edges:
        name = edge_name(a, b)
        edge_dir, files = out_dir / "edges" / name, []
        if not is_there(edge_dir / "prep" / "prep.json") and list(edge_dir.glob("repeat_*/*/result.json")):
            files.append("prep/prep.json")
        held = had.get(name) or {}
        read = set(repeats_read(held))
        entries = {entry.get("repeat"): entry for entry in held.get("repeats") or [] if entry.get("repeat") in read}
        water = water_held(held, repeats)
        for repeat in range(repeats):                             # the repeats this run combines
            entry = entries.get(repeat)                           # what the summary read of the repeat, if it did
            for leg in ("complex", "solvent"):
                leg_dir = edge_dir / f"repeat_{repeat}" / leg
                if sampled(name, leg):
                    continue
                # each leg by the one reader of its state (leg_state), as the combination reads it: a leg that failed or
                # is kept out, by a record beside it, in it or at the root of the directory, is not combined, and an
                # earlier result its directory holds is not read (reviews of 5c7d93b and 97b74b9: the damaged result
                # of a leg kept out, and one kept out at the root alone, stopped a run of another edge); every result
                # the run will combine must be one it can read then, whatever the summary holds of it
                state, result = leg_state(leg_dir)
                if state == "failed" and result.get("unreadable") == "result.json":
                    files.append(f"repeat_{repeat}/{leg}/result.json (it cannot be read)")
                    continue
                if state == "failed":
                    continue
                if state != "finished":
                    if entry is not None and not leg_being_run(leg_dir):
                        files.append(f"repeat_{repeat}/{leg}/result.json")
                    continue
                problem = leg_result_problem(result)
                if problem:
                    files.append(f"repeat_{repeat}/{leg}/result.json (it is not the result of a leg: {problem})")
                    continue
                if leg == "complex" and entry is not None:
                    read = water_moves_of_leg(result, leg_dir)
                    if water_moves_lost(water.get(repeat), read):
                        files.append(f"repeat_{repeat}/complex/hrex {WATER_RECORD}")
                    changed = water_moves_changed(water.get(repeat), read, water_of_the_samples(result))
                    if changed:
                        files.append(f"repeat_{repeat}/complex/hrex (the values of the water the summary holds of "
                                     f"the leg are read other now: {'; '.join(changed)})")
        if files:
            gone.append((name, files))
    if gone:
        shown = "; ".join(f"{edge}: {', '.join(files)}" for edge, files in gone[:3]) + (" ..." if len(gone) > 3 else "")
        raise WorkflowError(
            f"{out_dir} holds the results of {len(gone)} edge(s) which this run would combine without sampling them, "
            f"made from files that are not in the directory or cannot be read ({shown}): combined again, they would "
            "not be compared as they were. Nothing was changed. Put the files back, or run the calculation in a "
            "new output.dir")


def run_rbfe(rcfg: RbfeConfig, reschedule: bool = False, log=None, only_edges=None, only_legs=None,
             experiment: dict[str, float] | None = None) -> dict:
    """Run the whole relative calculation. Safe to call again to resume. ``experiment`` (kcal/mol by ligand) takes
    the place of ``system.experiment`` and the tags of the SDF: a benchmark gives the values of its table."""
    from cufep.config.auto import AutoReport
    from cufep.run import check_protein_selectors, prepare_protein_and_settings
    from cufep.solvent_reuse import ordinary_run

    automatic = AutoReport()
    rcfg = resolve_single_edge(rcfg, log=None, report=automatic)
    flip = rcfg.sampling.terminal_flip
    separated = rcfg.alchemy.topology == "septop" or rcfg.alchemy.septop_edges
    if (rcfg.lambda_schedule.file is not None or flip.axes or flip.axes_by_edge
            or (separated and (not only_legs or "complex" in only_legs))):
        ligands = ligands_of(rcfg)
        edges, _ = edges_of(rcfg, ligands, lambda _line: None)
        check_edge_selections(rcfg, ligands, edges, only_edges, only_legs)
    receptor = check_protein_selectors(rcfg) if not only_legs or "complex" in only_legs else None
    if experiment is None and rcfg.system.experiment is not None:
        experiment = experiment_of(rcfg, ligands_of(rcfg))
    if rcfg.analysis.state_populations:
        if experiment:
            raise WorkflowError("state_populations cannot use state-level experiment values")
        ligands_of(rcfg)  # Check the selected states and their formal charges before writing.
    out_dir = Path(rcfg.output.dir)
    with ordinary_run(rcfg, reschedule, only_edges, only_legs) as only_legs:
        if receptor is not None or automatic.decisions:
            log = never_raising(log or _Log(out_dir / "cufep.log"))
            extra = {"protein": receptor} if receptor is not None else {}
            planned = prepare_protein_and_settings(rcfg, rcfg.system.protein, log, **extra)
            planned[1].decisions[:0] = automatic.decisions
            return _run(rcfg, out_dir, reschedule, log, only_edges, only_legs, experiment, planned=planned)
        return _run(rcfg, out_dir, reschedule, log or _Log(out_dir / "cufep.log"), only_edges, only_legs, experiment)


def check_before_writing(rcfg: RbfeConfig, out_dir: Path, ligands, edges, selected, only_legs, reschedule: bool,
                         log, left_out: dict[str, str] | None = None, left_legs: dict | None = None) -> None:
    """Before a run writes anything, for every edge of the network (``edges``) and those it runs (``selected``): what
    it is to write is no link (:func:`cufep.workflow.refuse_links_on_the_way`); every prepared edge, those it runs and
    those whose results it combines (second review of PR #17: an edge of another protein was combined), the
    pre-equilibrations, the windows and samples its legs would go on from, and the results it combines without
    sampling them. An edge left out before the run (``left_out``, else the record of the directory as it is) that the
    run does not run is neither combined nor held to it, and of one it runs only the legs it runs are (review of
    f73730c: a damaged result of an edge left out stopped a run of another). A refused run keeps the record of the run
    whose results the directory holds (review of PR #17). A benchmark set makes them for its whole network before its
    first edge runs (:mod:`cufep.benchmarks.configs`)."""
    from cufep.rbfe.prep import prepared_edge

    out_dir = Path(out_dir)
    repeats = rcfg.sampling.repeats
    left_out = units_not_run(out_dir) if left_out is None else left_out
    chosen = {edge_name(a, b) for a, b in selected}
    combined = [(a, b) for a, b in edges if edge_name(a, b) in chosen or edge_name(a, b) not in left_out]
    # what the run is to write, from the output directory down (edges/, the directory of each edge it runs, its
    # prepared systems, each repeat and leg it runs): no link, before anything is prepared or set aside (review of
    # f73730c); and what the combination reads of each edge it combines (_links_read_in_a_unit): of an edge it runs,
    # every leg of its repeats but the legs of one left out as a whole that this run does not run (kept out, never
    # read); of an edge it does not run, that is not left out and that the summary of the directory holds a ddG of, or
    # the repeats it read, the same, so that no table of the directory loses its ddG to a link after the run (review of
    # 098f16a: a link at a result of an edge the run did not run replaced its ddG in the tables with none; one at a
    # note, which no combination reads, is not looked at; an edge without a ddG is shown without one, as before)
    had = {e["edge"] for e in stored_edges(read_summary(out_dir / "summary.json"))
           if e.get("ddg") is not None or repeats_read(e)}
    ran = {(edge_name(a, b), r, leg) for a, b in selected for r in range(repeats)
           for leg in ("solvent", "complex") if not only_legs or leg in only_legs}
    every = {(r, leg) for r in range(repeats) for leg in ("solvent", "complex")}
    units = [(out_dir / "edges" / name, repeats,
              every - {(r, leg) for n, r, leg in ran if n == name}
              if name in left_out and name not in (left_legs or {}) else ())
             for name in (edge_name(a, b) for a, b in combined) if name in chosen or name in had]
    # (and the directory of the logs of the MPS daemon, which the run writes: the owner's review of 1e5f569)
    from cufep.mps import LOG_DIR
    from cufep.rbfe.leg import check_schedule_inputs

    refuse_links_on_the_way(out_dir, [*(out_dir / "edges" / edge_name(a, b) / "prep" for a, b in selected),
                                      *(out_dir / "edges" / name / f"repeat_{r}" / leg
                                        for name, r, leg in sorted(ran)),
                                      out_dir / LOG_DIR],
                            units=units, repeats=repeats)
    check_schedule_inputs(rcfg, sorted(ran), out_dir, reschedule)
    by_name = {lig.name: lig for lig in ligands}
    prepared = {edge_name(a, b): prepared_edge(rcfg, by_name[a], by_name[b], out_dir / "edges" / edge_name(a, b),
                                               rcfg.solvation.box_shape) for a, b in combined}
    check_pre_equilibrations(rcfg, out_dir, selected, prepared, only_legs)
    if not reschedule:
        # (with --reschedule the windows and samples of the legs are set aside: they start anew)
        check_legs_have_their_windows(out_dir, selected, rcfg.sampling.repeats, only_legs)
        check_legs_reuse(rcfg, out_dir, selected, prepared, only_legs, log)
    # (an edge a stopped run left with legs that this run settles is combined at its end, all its legs: they are held
    # to the summary as those of an edge not left out; review of 8913d6d)
    settled = {name for name, legs in (left_legs or {}).items()
               if legs <= {(r, leg) for n, r, leg in ran if n == name}}
    check_results_combined(out_dir, combined, selected, only_legs, rcfg.sampling.repeats,
                           left_out={k: v for k, v in left_out.items() if k not in settled})


def _run(rcfg: RbfeConfig, out_dir: Path, reschedule: bool, log, only_edges=None, only_legs=None,
         experiment: dict[str, float] | None = None, part_of_set: str | None = None, planned=None) -> dict:
    """:func:`_run_inside` ended by SIGTERM and SIGHUP as by Ctrl-C (a run of its own, :class:`EndsOnASignal`), so that
    what it leaves is settled as at every stop; an edge of a set, as the set ends."""
    if part_of_set is not None:
        return _run_inside(rcfg, out_dir, reschedule, log, only_edges, only_legs, experiment, part_of_set, planned)
    with EndsOnASignal():
        return _run_inside(rcfg, out_dir, reschedule, log, only_edges, only_legs, experiment, part_of_set, planned)


def _run_inside(rcfg: RbfeConfig, out_dir: Path, reschedule: bool, log, only_edges=None, only_legs=None,
                experiment: dict[str, float] | None = None, part_of_set: str | None = None,
                planned=None) -> dict:
    """The run inside the lock of its output directory. ``part_of_set``: the name of the edge when the run is one
    compound of a benchmark set (:mod:`cufep.benchmarks.configs`), whose process holds the lock and writes the records
    of the set (``resolved_config.yaml``, ``network.json``, ``summary.json``, ``timing.json``): this run writes its
    timing to ``timing/<edge>.json`` and nothing of the set. ``planned``: (``rcfg`` with its ``auto`` settings
    resolved, the report of them, the prepared protein) as the process of the set made them once for all its edges,
    so that an edge does not prepare the protein again between its preparation and its jobs."""
    log = never_raising(log)              # (no decision depends on a line of the log)
    from cufep.rbfe.leg import EdgeLegJob
    from cufep.rbfe.prep import prepare_edge
    from cufep.run import execute_jobs, prepare_protein_and_settings, write_timing

    t_run = time.time()
    ligands = ligands_of(rcfg)
    if len(ligands) < 2:
        raise WorkflowError("a relative calculation needs at least two ligands")
    # the edges left out before this run (the record of the units not run as the set found it for an edge of a set,
    # which writes the edge there ahead of its run; else as this run finds it, before it writes anything): only these
    # have the legs this run does not run kept out leg by leg (review of a75d8a3)
    left_out = left_out_by_the_set(planned)
    if left_out is None:
        # as this run finds it under its lock, kept from here on and never read again to decide what it writes
        # (cufep.workflow.NotRunRecord; review of 098f16a)
        base = NotRunRecord.read(out_dir)
        left_out = dict(base.units)
    else:
        base = NotRunRecord(left_out)
    resolved, report, protein = (planned if planned is not None
                                 else prepare_protein_and_settings(rcfg, rcfg.system.protein, log))
    names = [lig.name for lig in ligands]
    log(f"{len(ligands)} ligand(s): {', '.join(names[:8])}{' ...' if len(names) > 8 else ''}")
    rcfg = RbfeConfig.model_validate(resolved.model_dump(mode="python"))
    rcfg.output.dir = out_dir
    for key, value, reason in report.decisions:
        log(f"auto: {key} = {value} ({reason})")
    for w in report.warnings:
        log(f"WARNING: {w}")
    edges, how = edges_of(rcfg, ligands, log)
    names = [edge_name(a, b) for a, b in edges]
    selected = [e for e, name in zip(edges, names) if not only_edges or name in only_edges]
    unknown = sorted(set(only_edges or []) - set(names))
    if unknown:
        raise WorkflowError(f"--edge: {', '.join(unknown)} is not an edge of the run (edges: {', '.join(names)})")
    check_windows_of_the_solvent_leg(rcfg, out_dir, selected, only_legs)
    by_name = {lig.name: lig for lig in ligands}
    box_shape = rcfg.solvation.box_shape
    check_before_writing(rcfg, out_dir, ligands, edges, selected, only_legs, reschedule, log, left_out=left_out,
                         left_legs=base.legs)
    experiment = (experiment_of(rcfg, ligands) if experiment is None
                  else {lig.name: float(experiment[lig.name]) for lig in ligands if lig.name in experiment})
    if part_of_set is None:
        from cufep.solvent_reuse import record_inputs

        record_inputs(out_dir, rcfg)
        scoring = write_run_files(out_dir, rcfg, [lig.name for lig in ligands], edges, how, experiment)
        publish_text(out_dir / "auto_report.md", report.to_markdown())
        protein.write_pdb(out_dir / "protein_prepared.pdb")
    infos, configs = {}, {}
    for a, b in selected:
        cfg = edge_config(rcfg, a, b)
        edge_dir = out_dir / "edges" / edge_name(a, b)
        infos[edge_name(a, b)] = prepare_edge(cfg, by_name[a], by_name[b], protein, edge_dir, box_shape, log)
        if (cfg.alchemy.topology == "septop" and cfg.alchemy.septop_restraints.selection == "manual"
                and (not only_legs or "complex" in only_legs)):
            from cufep.rbfe.septop_md import check_endpoints

            # All repeats share both physical complexes. Validate the fresh indices before any solvent job.
            check_endpoints(cfg, edge_dir, 0)
        configs[a, b] = cfg.model_dump(mode="json")
    repeats = rcfg.sampling.repeats
    jobs = [EdgeLegJob(edge=edge_name(a, b), leg=leg, repeat=r, edge_dir=str(out_dir / "edges" / edge_name(a, b)),
                         devices=[], config=configs[a, b], production_ns=rcfg.sampling.production(leg),
                         reschedule=reschedule, n_atoms=int(infos[edge_name(a, b)]["legs"][leg]["n_atoms_a"]))
            for a, b in selected for r in range(repeats) for leg in ("solvent", "complex")
            if not only_legs or leg in only_legs]
    planned_legs = [(job.edge, job.repeat, job.leg) for job in jobs]     # (what this run is to change)
    t_prepared = time.time()
    log(f"{len(jobs)} job(s) of {len(selected)} edge(s) x 2 legs x {repeats} repeat(s); per lambda window "
        f"{rcfg.sampling.equilibration('complex'):g} ns equilibration and "
        f"{rcfg.sampling.production_text()} ns production")
    gpus = list(rcfg.resources.gpus) if rcfg.resources.gpus else [None]
    # the legs of this run that did not end well, settled as the batch returns, before anything that may fail (a line
    # of the log, the analysis): they go with an error raised later too (review of 499b243: a failed line of the log
    # lost them, and the ddG was made of this run's complex leg and an earlier solvent leg). A batch that does not
    # return is settled from the records of each of its legs (review of 4b61933)
    failed_now: list = []
    batches: list = []
    current: list = list(jobs)         # the batch being run, until it returns or is settled
    recorded_all = False               # what the batch left is all recorded (the record at the root written after it)
    kept_out = False                   # (the legs of a left-out edge that this run does not run are kept out)
    # (of the edges left out as a whole before that it runs: those whose legs it did not run it keeps out, released,
    # and those it could not, kept in; a stop after that is settled with them: an independent review of 830e8ff)
    kept_in: dict[str, str] = {}
    released: set[str] = set()
    if part_of_set is None:
        # the edges this run changes are written in the record of the units not run ahead of its first job, with the
        # legs it is to change, and taken out as the run settles them: a run stopped anywhere in between leaves them not
        # run with the legs it did not settle, also where no record can be read or written then; one that cannot be
        # written leaves the record as it was and stops the run before any leg changes (reviews of 97b74b9 and 098f16a;
        # a set writes its edge there ahead of its run, cufep.benchmarks.configs)
        begin_not_run_record(out_dir, base, base.ahead(planned_legs), log)
    try:
        try:
            results, monitor, mps_used = execute_jobs(jobs, gpus, rcfg.resources.oversubscription_factor, log,
                                                      out_dir)
        except RootRecordError as exc:
            # the record at the root stops the run: the jobs the scheduler decided before it count as a batch that
            # returned, the others are the batch being run (review of f73730c)
            decided, current = split_at_a_stop(exc, jobs)
            batches.append(decided)
            raise
        except BaseException as exc:
            # the jobs the scheduler decided before it was stopped (an interrupt) or failed count as a batch that
            # returned, and only the others are read from the records of their start (review of 97b74b9: a Ctrl-C
            # read again the legs that had ended well, and a read that failed set their results aside)
            decided, undecided = split_at_a_stop(exc, jobs)
            unseen = [ended_unseen(job, f"its batch did not return ({type(exc).__name__}: {exc})", log)
                      for job in undecided]
            batches.extend([decided, (undecided, unseen)])
            current = []
            failed_now = failed_jobs(decided[1] + unseen)
            raise
        batches.append((jobs, results))
        current = []
        failed_now = failed_jobs(results)
        # the failures that no record under their edge could hold go to the root of the directory, and the legs that
        # ended well in this run leave it (review of 14d4095)
        record_exclusions_at_root(out_dir, without_records(batches), ended_well(batches), log)
        recorded_all = True
        for line in failed_now:
            log(f"FAILED {line}")
        write_timing(out_dir, jobs, t_run, t_prepared, monitor, mps_used, log,
                     file_name="timing.json" if part_of_set is None else f"timing/{part_of_set}.json")
        # an edge of that record that this run runs leaves it (an edge of a set: as the set combines it), and each leg
        # of its directory that this run does not run keeps the exclusion, recorded beside it (review of 14d4095)
        # (one whose legs cannot all be looked at stays in that record as a whole; review of 537b7a5); an edge that was
        # not left out before this run (one a set wrote there ahead of its run) has nothing kept out (review of a75d8a3)
        # an edge that a run of its own stopped before left with the legs it did not settle keeps no leg out: it leaves
        # the record where this run settled them, and its other legs keep what they have (review of 098f16a)
        for name, why in left_out.items():
            if name in {edge_name(a, b) for a, b in selected} and name not in base.legs:
                ran = {(job.repeat, job.leg) for job in jobs if job.edge == name}
                unrecorded = keep_out_the_legs_not_run(out_dir / "edges" / name, ran, why, log, planned=repeats)
                if unrecorded is None:
                    kept_in[name] = why
                else:
                    record_exclusions_at_root(out_dir, unrecorded, [], log)
                    released.add(name)
        if kept_in and part_of_set is not None:
            # (the set keeps it in its record as it combines the edges: cufep.benchmarks.configs)
            error = WorkflowError(f"the legs of {', '.join(kept_in)} could not all be looked at: it stays not run")
            error.kept_not_run = kept_in
            raise error
        # (an edge of a set: the set carries the edges that did not run, as it combines them)
        not_run = (keep_record_of_units(out_dir, base.after(planned_legs, batches, kept=kept_in, released=released,
                                                            at_root=True), log).units
                   if part_of_set is None else {})
        kept_out = True                 # (after the record is written: a stop before it settles it; review of 830e8ff)
        # the legs of this run that failed are failed whatever their directories hold (review of 7703a82)
        summary = combine_network(out_dir, [lig.name for lig in ligands], edges, repeats, experiment,
                                  failures=failed_now, not_run=not_run)
        # what the exit code of `cufep rbfe run` says: whether a job of this run failed (review of PR #17)
        summary["failed_in_this_run"] = failed_now
        if part_of_set is None:
            if rcfg.analysis.state_populations:
                from cufep.analysis.populations import relative_compounds

                summary["state_populations"] = relative_compounds(scoring, ligands, edges, summary)
            write_results(out_dir, summary)
        for line in result_lines(summary):
            log(line)
        return summary
    except RootRecordError:
        # the record at the root stops the run: nothing more of it is settled, combined or written. Its edges are in
        # the record of the units not run, written ahead of its first job; where what its batch left is not all
        # recorded yet, those whose legs it began to change and did not settle stay there, and the others are taken
        # out (an edge of a set: the set has it there ahead of its run); where that cannot be written, all stay
        # (reviews of a75d8a3 and 97b74b9: the complex leg of an earlier run was combined with the solvent leg of this
        # run)
        if part_of_set is None and not kept_out:
            _settle_the_record(out_dir, base.after(planned_legs, batches, current, kept=kept_in, released=released,
                                                   at_root=recorded_all), log)
        raise
    except BaseException as exc:
        # what raises once the jobs have ended is no unit that did not run (cufep.benchmarks.configs: an
        # independent review of 4bdb3df: a compound whose timing could not be written was taken as not run), and the
        # legs of the run that did not end well go with it (review of 499b243)
        exc.jobs_ended = True
        exc.kept_out = kept_out           # (a set takes the edge out of its record only then: review of 7963da0)
        exc.failed_legs = list(failed_now)
        at_root = True
        try:
            record_exclusions_at_root(out_dir, without_records(batches), ended_well(batches), log)
        except Exception as error:  # noqa: BLE001  (the run raises already; its lines name the legs for the set)
            log(f"the record of the failures at the root could not be written ({type(error).__name__}: {error})")
            at_root = False
            # the edges whose failure no record could hold stay out as not run: the set keeps them in its record as
            # it combines its edges, a run of its own writes it here (where that fails too, no table; review of
            # 7d6831a)
            kept = {str(err.get("edge") or leg_dir.parents[1].name):
                    f"a failure of one of its legs could not be recorded: {err.get('error')}"[:300]
                    for leg_dir, err in without_records(batches).items()}
            exc.kept_not_run = {**(getattr(exc, "kept_not_run", None) or {}), **kept}
        if part_of_set is not None:
            # a set keeps an edge whose legs this run began and did not settle not run, with those legs (review of
            # 8913d6d: a set stopped after the solvent leg of an edge combined it with the complex leg of a run before)
            stopped = NotRunRecord().after(planned_legs, batches, at_root=at_root)
            exc.kept_not_run = {**stopped.units, **(getattr(exc, "kept_not_run", None) or {})}
            exc.kept_legs = {**(getattr(exc, "kept_legs", None) or {}), **stopped.legs}
        if part_of_set is None and not kept_out:
            # the edges of the run leave the record it wrote ahead of its first job where it settled them; those it
            # began to change keep the legs it did not settle, those it had not begun keep what they had, and those
            # whose failure no record could hold are kept as a whole (reviews of 97b74b9 and 098f16a)
            _settle_the_record(out_dir, base.after(planned_legs, batches,
                                                   kept={**kept_in, **(getattr(exc, "kept_not_run", None) or {})},
                                                   released=released, at_root=at_root), log)
        raise


def _settle_the_record(out_dir: Path, record: NotRunRecord, log) -> None:
    """The record of the units not run of a run of its own as a run that raises leaves it (``record``, from the record
    as the run read it under its lock: cufep.workflow.NotRunRecord.after). What fails of it is told to ``log``: the run
    raises already, and the record holds every edge of the run as it was written ahead of its first job."""
    try:
        keep_record_of_units(out_dir, record, log)
    except Exception as exc:  # noqa: BLE001  (the run raises already)
        log(f"the record of the units not run could not be written ({type(exc).__name__}: {exc}): every edge of the "
            "run stays not run")


def write_run_files(out_dir: Path, rcfg: RbfeConfig, ligands: list[str], edges, how: str,
                    experiment: dict[str, float]) -> RbfeConfig:
    """The record of a run that its results are made from again (:func:`analyse_directory`): the configuration
    and the network."""
    from cufep.analysis.populations import record_experiment

    rcfg = record_experiment(out_dir, rcfg, ligands)
    publish_text(out_dir / "resolved_config.yaml", yaml.safe_dump(rcfg.model_dump(mode="json"), sort_keys=False))
    publish_text(out_dir / "network.json", json.dumps({"ligands": list(ligands), "edges": [list(e) for e in edges],
                                                       "edges_from": how, "experiment_kcal_mol": experiment},
                                                      indent=1))
    return rcfg


#: how the treatment of the bonded terms of the dummies is named where it differs
DUMMY_TERMS = "bonded terms of the dummies (alchemy.dummy_bonded_terms)"


def has_dummies(result: dict, leg_dir: Path) -> bool | None:
    """Whether the hybrid of the edge of a leg has dummies, atoms of one ligand that the other does not have: by
    the unique atoms the result of the leg gives of its hybrid, else by the record of the prepared edge (the atoms
    of the two ligands against those the mapping of the leg maps); None if neither tells. Without dummies the
    hybrid is one System whatever ``alchemy.dummy_bonded_terms`` is."""
    hybrid = result.get("hybrid") if isinstance(result.get("hybrid"), dict) else {}
    counts = [hybrid.get("unique_old_atoms"), hybrid.get("unique_new_atoms")]
    if all(isinstance(n, int) and not isinstance(n, bool) for n in counts):
        return sum(counts) > 0
    leg_dir = Path(leg_dir)
    prep_dir = leg_dir.parents[1] / "prep"
    try:
        mapping = (prep_record(leg_dir.parents[1]) or {})["legs"][leg_dir.name]["mapping"]
        atoms = [len(json.loads((prep_dir / f"ligand_{end}.json").read_text())["atoms"]) for end in ("a", "b")]
    except (OSError, ValueError, KeyError, TypeError, WorkflowError):
        return None
    return atoms[0] + atoms[1] - 2 * len(mapping) > 0


def dummy_terms_of_leg(result: dict, leg_dir: Path) -> str | None:
    """How a leg treated the bonded terms of its dummies (``alchemy.dummy_bonded_terms``), or None for a leg of an
    edge without dummies (:func:`has_dummies`), whose hybrid is the same System with either treatment: such a leg
    differs from no other in it, whatever it records. Else: as its result records it; for a result of a version
    before that record, as the settings recorded with its samples do (:func:`cufep.rbfe.leg.dummy_terms_of`:
    samples of a version before the setting name none and kept every term); where neither tells (such a result
    whose samples are gone), by the junctions the result gives of its hybrid, which a hybrid with dummies has
    with separated terms and not with every term kept.

    Second review of PR #28 (P3): the junctions were asked before the dummies. A result of the versions that did
    not record the treatment, of an edge without dummies (TYK2 jmc_23 -> jmc_27) run with separated terms, has no
    junctions; without its samples it was read as every term kept, against the other leg of its edge, and the
    edge lost a ddG that both treatments give alike.

    Review of f3559f6 (P1): the free energy of a leg holds the contribution of its dummies, which the other leg
    of the edge cancels only if it treats them alike; a solvent leg finished with every term kept and a complex
    leg run afterwards with separated terms (``--leg complex`` in the same directory) were subtracted."""
    from cufep.rbfe.leg import DUMMY_TERMS_NOT_NAMED, dummy_terms_of
    from cufep.sampling.storage import recorded_conditions

    if has_dummies(result, leg_dir) is False:
        return None
    recorded = result.get("dummy_bonded_terms")
    if isinstance(recorded, str):
        return recorded
    of_samples = dummy_terms_of(recorded_conditions(Path(leg_dir) / "hrex"))
    if of_samples is not None:
        return of_samples
    hybrid = result.get("hybrid") if isinstance(result.get("hybrid"), dict) else {}
    return "separated" if hybrid.get("junctions") else DUMMY_TERMS_NOT_NAMED


def edge_result(edge_dir: Path, a: str, b: str, repeats: int, failed_now: dict | None = None) -> dict:
    """ddG of an edge from the results of its legs (kcal/mol); repeats are averaged, their standard deviation
    given (as the ABFE combines repeats).

    A repeat counts only with both legs and the standard error of both (a leg whose error could not be determined
    is named under ``no_standard_error``). The legs of all repeats that count must have been made under the same
    conditions (:func:`cufep.workflow.cycle_differences`, the check of the ABFE: temperature, pressure, prepared
    systems ...); if they were not, the edge gets no ddG and says what differs (``inconsistent_legs``) (review of
    PR #17: legs at 298 K and 310 K were subtracted). The free energies of the legs are the means over the same
    repeats as the ddG, which is their difference. The complex legs of the repeats must also have been sampled with
    the same grand canonical moves of water (:func:`water_moves_of_leg`: with or without them, the same chemical
    potential and standard volume of water), or the edge has no ddG (review of PR #21). So must every leg of
    every repeat have treated the bonded terms of its dummies in one way (:func:`dummy_terms_of_leg`; review of
    f3559f6): a repeat whose legs differ gives no ddG, and an edge whose repeats differ gives none. A leg that
    failed in the run that combines (``failed_now``: ``{(repeat, leg): why}``) gives nothing, whatever its directory
    holds: an earlier result its process could not set aside is not used (review of 7703a82)."""
    from cufep.workflow import cycle_differences, unit_directory_problem

    failed_now = dict(failed_now or {})
    # an edge whose directory, or edges/ above it, is a link (or no directory, or cannot be looked at) gives nothing:
    # what it holds is not its own (review of 5c7d93b, for a ligand of a set: the dG of another was shown for it)
    edge_dir = Path(edge_dir)
    problem = (unit_directory_problem(edge_dir.parents[1], edge_dir, repeats) if edge_dir.parent.name == "edges"
               else None)
    if problem is not None:
        return {"edge": edge_name(a, b), "ligand_a": a, "ligand_b": b, "repeats": [], "not_combined": problem}

    out = {"edge": edge_name(a, b), "ligand_a": a, "ligand_b": b, "repeats": []}
    prepared = prep_record(edge_dir)
    if prepared is not None:
        # the LOMAP score of the mapping the edge was prepared with: in the summary, so that a report made again from
        # the summary alone has it (review of PR #21)
        score = prepared.get("lomap_score")
        out["lomap_score"] = None if score is None else float(score)
    complete = []
    for r in range(repeats):
        legs = {}
        for leg in ("complex", "solvent"):
            legs[leg] = None if (r, leg) in failed_now else finished_leg_result(Path(edge_dir) / f"repeat_{r}" / leg)
        if not all(legs.values()) or any(legs[leg].get("delta_g") is None for leg in legs):
            out["repeats"].append({"repeat": r, "missing": [leg for leg in legs if not legs[leg]
                                                             or legs[leg].get("delta_g") is None]})
            continue
        no_error = [leg for leg in legs if legs[leg].get("delta_g_error") is None]
        if no_error:
            out["repeats"].append({"repeat": r, "no_standard_error": no_error})
            continue
        c, s = legs["complex"], legs["solvent"]
        # the two legs of the repeat are compared before they are subtracted (second review of PR #17)
        pair = [(f"{leg} leg of repeat {r}", legs[leg]) for leg in legs]
        differ, _ = cycle_differences(pair)
        terms = {leg: dummy_terms_of_leg(legs[leg], Path(edge_dir) / f"repeat_{r}" / leg) for leg in legs}
        if None not in terms.values() and terms["complex"] != terms["solvent"]:
            differ = [*differ, f"{DUMMY_TERMS}: " + ", ".join(f"{leg} leg of repeat {r} {terms[leg]}"
                                                               for leg in legs)]
        if differ:
            out["repeats"].append({"repeat": r, "inconsistent_legs": differ, "complex_dg": c["delta_g"] / KCAL,
                                   "solvent_dg": s["delta_g"] / KCAL})
            continue
        complete += pair
        ddg, se = edge_ddg(c["delta_g"], c["delta_g_error"], s["delta_g"], s["delta_g_error"])
        out["repeats"].append({
            "repeat": r, "ddg": ddg / KCAL, "se": se / KCAL, "complex_dg": c["delta_g"] / KCAL,
            "complex_se": c["delta_g_error"] / KCAL, "solvent_dg": s["delta_g"] / KCAL,
            "solvent_se": s["delta_g_error"] / KCAL,
            "windows": {leg: legs[leg]["n_states"] for leg in legs},
            "lowest_overlap": {leg: legs[leg]["quality"]["overlap"]["lowest"] for leg in legs},
            # the overlap among the samples MBAR estimates from, the other check behind NOT RELIABLE
            "lowest_overlap_used": {leg: (legs[leg]["quality"]["overlap"].get("used") or {}).get("lowest")
                                    for leg in legs},
            "not_reliable": [leg for leg in legs if not legs[leg]["quality"]["overlap"]["ok"]],
            "fewest_independent_samples": {leg: legs[leg]["quality"]["samples"].get("counted") for leg in legs},
            # the legs with a window below the level of independent samples of the analysis (Mey et al. 2020)
            "few_samples": [leg for leg in legs if legs[leg]["quality"]["samples"].get("ok") is False],
            "water_moves": water_moves_of_leg(c, Path(edge_dir) / f"repeat_{r}" / "complex"),
            # None: an edge without dummies, which either treatment leaves the same
            "dummy_bonded_terms": terms["complex"] if terms["complex"] is not None else terms["solvent"],
            "backend": {leg: legs[leg].get("backend") for leg in legs},
            "warnings": [f"{leg}: {n}" for leg in legs for n in legs[leg].get("notes", [])]})
    inconsistent, not_compared = cycle_differences(complete)
    inconsistent += [item for r in out["repeats"] for item in r.get("inconsistent_legs", [])
                     if item not in inconsistent]
    moves = [(r["repeat"], r["water_moves"]) for r in out["repeats"] if "ddg" in r]
    if any_water_moves_differ([value for _repeat, value in moves]):
        inconsistent.append(f"{WATER_MOVES}: " + ", ".join(f"repeat {repeat} {water_moves_text(value)}"
                                                         for repeat, value in moves))
    treated = [(r["repeat"], r["dummy_bonded_terms"]) for r in out["repeats"]
               if "ddg" in r and r["dummy_bonded_terms"] is not None]
    if len({value for _repeat, value in treated}) > 1:
        inconsistent.append(f"{DUMMY_TERMS}: " + ", ".join(f"repeat {repeat} {value}" for repeat, value in treated))
    if inconsistent:
        out["inconsistent_legs"] = inconsistent
    if not_compared:
        out["not_compared"] = not_compared
    done = [r for r in out["repeats"] if "ddg" in r] if not inconsistent else []
    if done:
        values = [r["ddg"] for r in done]
        out["ddg"] = sum(values) / len(values)
        out["complex_dg"] = sum(r["complex_dg"] for r in done) / len(done)
        out["solvent_dg"] = sum(r["solvent_dg"] for r in done) / len(done)
        if len(done) > 1:
            mean = out["ddg"]
            out["ddg_std"] = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
            out["se"] = out["ddg_std"] / math.sqrt(len(values))
        else:
            out["se"] = done[0]["se"]
        out["not_reliable"] = sorted({leg for r in done for leg in r["not_reliable"]})
        out["few_samples"] = sorted({leg for r in done for leg in r["few_samples"]})
        out["fewest_independent_samples"] = {
            leg: min((r["fewest_independent_samples"][leg] for r in done
                      if r["fewest_independent_samples"][leg] is not None), default=None)
            for leg in ("complex", "solvent")}
        # what the table gives of the legs: over the repeats of the ddG (second review of PR #17: the first only)
        out["lowest_overlap"] = {leg: min(r["lowest_overlap"][leg] for r in done) for leg in ("complex", "solvent")}
        out["lowest_overlap_used"] = {leg: min((r["lowest_overlap_used"][leg] for r in done
                                                if r["lowest_overlap_used"][leg] is not None), default=None)
                                      for leg in ("complex", "solvent")}
        out["windows"] = {leg: sorted({r["windows"][leg] for r in done}) for leg in ("complex", "solvent")}
        out["backend"] = {leg: sorted({str(r["backend"][leg]) for r in done}) for leg in ("complex", "solvent")}
        # the conditions of the legs, which the edges of one network must share (combine_network)
        out["conditions"] = {key: complete[0][1].get(key) for key, _ in NETWORK_CONDITIONS}
        # of the complex legs alone (the solvent leg never makes the moves): what the repeats of the ddG agree in,
        # with the values of the water from a repeat that records them; and the repeats that do not, which stay
        # named whatever the others record
        merged = {"enabled": bool(moves[0][1].get("enabled"))}
        for option in ("water_swap", "ncmc"):
            if option in moves[0][1]:
                merged[option] = moves[0][1][option]
        for key in WATER_VALUES:
            recorded = [value[key] for _repeat, value in moves if value.get(key) is not None]
            if recorded and merged["enabled"]:
                merged[key] = recorded[0]
        if merged["enabled"]:
            # the rule of the mover for the velocities of an inserted water, where all repeats of the ddG record one
            # rule (None: none recorded, or not one rule; the repeats say which, and those without one are named)
            rules = {value.get(WATER_RULE) for _repeat, value in moves}
            merged[WATER_RULE] = rules.pop() if len(rules) == 1 else None
        out["conditions"]["water_moves"] = merged
        out["conditions"]["dummy_bonded_terms"] = treated[0][1] if treated else None
        out["water_values_not_recorded"] = [repeat for repeat, value in moves
                                            if not water_values_recorded(value)]
        out["water_rule_not_recorded"] = [repeat for repeat, value in moves
                                          if value.get("enabled") and value.get(WATER_RULE) is None]
    return out


def water_rules(results: list[dict]) -> dict[str | None, list[str]]:
    """The rules of the mover for the velocities of an inserted water under which the complex legs of the edges
    with a ddG made their grand canonical moves (None: a leg that records none), each with its edges; an edge
    whose repeats are not of one rule is named with the repeats of each. Edges without the moves have none."""
    out: dict[str | None, list[str]] = {}
    for r in results:
        by_rule: dict[str | None, list[int]] = {}
        for repeat in r["repeats"] if "ddg" in r else []:
            moves = repeat.get("water_moves") if "ddg" in repeat else None
            if isinstance(moves, dict) and moves.get("enabled"):
                by_rule.setdefault(moves.get(WATER_RULE), []).append(repeat["repeat"])
        for rule, repeats in by_rule.items():
            out.setdefault(rule, []).append(r["edge"] if len(by_rule) == 1 else
                                            f"{r['edge']} (repeat {', '.join(str(n) for n in repeats)})")
    return out


#: what the edges combined into one network must share, as their legs record it: the thermodynamic state and the
#: treatment of the dispersion tail. (The prepared systems differ from edge to edge; what they are made from besides
#: the ligands is compared by network_differences.)
NETWORK_CONDITIONS = (("temperature_K", "temperature (K)"), ("pressure_bar", "pressure (bar)"),
                      ("lrc_method", "correction for the dispersion tail"))
#: what the prepared systems of all edges of one network must have been made from alike (rbfe.prep.edge_made_from)
SHARED_PREPARATION = ("protein_sha256", "forcefield", "membrane", "solvation", "box_shape", "backend",
                      "thermodynamics", "dynamics")


def network_differences(out_dir: Path, results: list[dict]) -> list[str]:
    """What differs among the edges with a ddG that would be combined into one network: the conditions of their
    legs (:data:`NETWORK_CONDITIONS`), and what their prepared systems were made from besides the two ligands
    (:data:`SHARED_PREPARATION`: protein, force field, pH ...), and that a ligand of one name is one molecule in all
    of them (the digests of their records). Second review of PR #17: an edge run at 298 K and one at 310 K, or with
    another protein, gave one set of dG; third: two molecules under one name were one node. Review of PR #21: so
    did edges whose complex legs were sampled with other grand canonical moves of water (another chemical potential
    after a change of the YAML between two runs of --edge, or with and without the moves)."""
    from cufep.sampling.storage import _same

    out = []
    done = [r for r in results if "ddg" in r]
    for key, name in NETWORK_CONDITIONS:
        values = [(r["edge"], (r.get("conditions") or {}).get(key)) for r in done]
        known = [(edge, value) for edge, value in values if value is not None]
        if any(not _same(value, known[0][1]) for _edge, value in known[1:]):
            out.append(f"{name}: " + ", ".join(f"{edge} {value}" for edge, value in known))
    # the complex legs: with or without the moves is known of every edge, the values of the water of most
    moves = [(r["edge"], (r.get("conditions") or {}).get("water_moves")) for r in done]
    moves = [(edge, value) for edge, value in moves if isinstance(value, dict)]
    if any_water_moves_differ([value for _edge, value in moves]):
        out.append(f"{WATER_MOVES}: " + ", ".join(f"{edge} {water_moves_text(value)}" for edge, value in moves))
    # one treatment of the bonded terms of the dummies in all edges (an edge without dummies, and an edge of a
    # summary before the treatment was recorded there, say nothing and are not compared)
    treated = [(r["edge"], (r.get("conditions") or {}).get("dummy_bonded_terms")) for r in done]
    treated = [(edge, value) for edge, value in treated if value is not None]
    if len({value for _edge, value in treated}) > 1:
        out.append(f"{DUMMY_TERMS}: " + ", ".join(f"{edge} {value}" for edge, value in treated))
    made, molecules, multiplicities = [], {}, {}
    for r in done:
        record = (prep_record(Path(out_dir) / "edges" / r["edge"]) or {}).get("made_from")
        if record is not None:
            made.append((r["edge"], {key: record.get(key) for key in SHARED_PREPARATION}))
            # the molecule (digest of its record) that each end of the edge is (third review of PR #17)
            for i, end in enumerate(("ligand_a", "ligand_b")):
                molecules.setdefault(r[end], {}).setdefault(record.get(end), []).append(r["edge"])
                count = record["septop"]["multiplicity"][i] if "septop" in record else 1
                multiplicities.setdefault(r[end], set()).add(count)
    for name, counts in multiplicities.items():
        if len(counts) > 1:
            out.append(f"ligand {name} has different binding pose multiplicities: {sorted(counts)}")
    for name, digests in molecules.items():
        if len(digests) > 1:
            out.append(f"ligand {name} is another molecule in " + " than in ".join(
                ", ".join(edges) for edges in digests.values()))
    for key in SHARED_PREPARATION:
        if any(not _same(m[key], made[0][1][key]) for _edge, m in made[1:]):
            out.append(f"the prepared systems ({key}): " + ", ".join(
                edge for edge, m in made if not _same(m[key], made[0][1][key])) + f" differ from {made[0][0]}")
    return out


def combine_network(out_dir: Path, ligands: list[str], edges: list[tuple[str, str]], repeats: int,
                    experiment: dict[str, float], failures=None, not_run: dict[str, str] | None = None) -> dict:
    """:func:`_network`, with the edges that did not run (``not_run``) in what it returns on every way it returns:
    they are the record of the run with its results, which an analysis of the directory again follows (reviews of
    cba59d4 and 498d0eb: `cufep rbfe analyze --write` gave the ddG of an earlier run of such an edge again, also
    where the network ended early for legs of other conditions)."""
    not_run = dict(not_run or {})
    summary = _network(out_dir, ligands, edges, repeats, experiment, failures, not_run)
    if not_run:
        summary["not_run"] = not_run
    return summary


def _network(out_dir: Path, ligands: list[str], edges: list[tuple[str, str]], repeats: int,
             experiment: dict[str, float], failures=None, not_run: dict[str, str] | None = None) -> dict:
    """The results of the edges, the cycle closures and the dG of every ligand from the edges alone
    (:func:`cufep.rbfe.network.ligand_dg`). ``failures``: the lines of the legs that failed in this run
    (:class:`cufep.workflow.FailedLeg` among them), which give nothing whatever their directories hold. ``not_run``:
    the edges of this run that did not run, and why (a set of compounds: a file that could not be read, a
    preparation that failed); such an edge gives no ddG, whatever its directory holds, and says why (review of
    32bf6ba: the ddG of an earlier run of an edge that did not run joined the network of this one)."""
    from cufep.workflow import failed_in_this_run

    not_run = dict(not_run or {})
    results = [{"edge": edge_name(a, b), "ligand_a": a, "ligand_b": b, "repeats": [],
                "not_run": f"not run in this run: {not_run[edge_name(a, b)]}"} if edge_name(a, b) in not_run
               else edge_result(out_dir / "edges" / edge_name(a, b), a, b, repeats,
                                failed_in_this_run(failures, edge_name(a, b))) for a, b in edges]
    for r in results:
        if experiment.get(r["ligand_a"]) is not None and experiment.get(r["ligand_b"]) is not None:
            r["exp_ddg"] = experiment[r["ligand_b"]] - experiment[r["ligand_a"]]
    # what could not be compared is said whatever comes of the comparison
    unknown = [f"{r['edge']} (repeat {', '.join(str(n) for n in r['water_values_not_recorded'])})"
               for r in results if "ddg" in r and r.get("water_values_not_recorded")]
    water_notes = [] if not unknown else [
        f"{WATER_MOVES}: made, and the excess chemical potential and the standard volume of the water not "
        f"recorded, for {', '.join(unknown)} (results of an earlier version whose samples are not there); those "
        "values were not compared for them"]
    # edges whose movers were not of one rule, or of which that cannot be told, give their ddG to one network, and
    # which are of which is said (third review of PR #21: an edge finished by the mover before 2026-11-28 and one
    # added by this version gave one set of dG, and nothing told them apart); so is a network none of whose edges
    # records a rule
    rules = water_rules(results)
    # (what is known of a leg without a rule: nothing but that; said with what the movers did until the rule)
    earlier = "(until 2026-11-28 the mover left those velocities as they were)"
    known = {rule: edges for rule, edges in rules.items() if rule is not None}
    unrecorded = rules.get(None, [])
    if len(known) > 1:
        # rules that are known to differ (fourth review of PR #21: an edge without a recorded rule was said to
        # be of another rule; it is one of which the rule cannot be told)
        water_notes.append(
            f"{WATER_MOVES}: the edges with a ddG were not sampled under one rule for the velocities of an inserted "
            "water: " + "; ".join(f"{rule} for {', '.join(edges)}" for rule, edges in known.items())
            + (f"; no rule recorded {earlier} for {', '.join(unrecorded)}" if unrecorded else ""))
    elif known and unrecorded:
        ((rule, edges),) = known.items()
        water_notes.append(
            f"{WATER_MOVES}: no rule for the velocities of an inserted water is recorded for "
            f"{', '.join(unrecorded)} {earlier}; whether every edge with a ddG was sampled under one rule cannot be "
            f"told ({rule} for {', '.join(edges)})")
    elif unrecorded:
        water_notes.append(
            f"{WATER_MOVES}: no rule for the velocities of an inserted water is recorded for any of the "
            f"{len(unrecorded)} edge(s) with a ddG whose complex legs made the moves {earlier}")
    differing = network_differences(out_dir, results)
    if differing:
        # each edge gives its ddG; no dG and no cycle closure is made from edges of other conditions
        return {"ligands": ligands, "edges": results, "experiment_kcal_mol": experiment, "cycle_closures": [],
                "dg": None, "inconsistent_edges": differing,
                "notes": ["NO NETWORK: the edges with a ddG were not made under the same conditions ("
                          + "; ".join(differing) + "); their ddG are given one by one, without cycle closures "
                          "and without dG", *water_notes]}
    measured = [Edge(r["ligand_a"], r["ligand_b"], r["ddg"], r["se"]) for r in results if "ddg" in r]
    summary = {"ligands": ligands, "edges": results, "experiment_kcal_mol": experiment,
               "cycle_closures": cycle_closures(measured), "dg": None, "notes": list(water_notes)}
    import networkx as nx

    graph = nx.Graph([(e.ligand_a, e.ligand_b) for e in measured])
    graph.add_nodes_from(ligands)
    if not measured or not nx.is_connected(graph):
        summary["notes"].append("the edges with a ddG do not connect all ligands: no dG")
        return summary
    try:
        dg = ligand_dg(ligands, measured, experiment)
    except ValueError as exc:
        # the edges are the results of the run whatever the estimate of the network can make of them (review of
        # cba59d4: repeats with one ddG gave an edge no standard error, and the estimate stopped the whole output)
        summary["notes"].append(f"no dG of the ligands: the estimate of the network could not be made ({exc})")
        return summary
    summary["dg"] = {"reference": dg["reference"], "reference_ligands": dg["reference_ligands"],
                     "values": {name: {"dg": v, "se": e} for name, (v, e) in dg["values"].items()}}
    if dg["reference"] == "mean of the network":
        summary["notes"].append("no ligand has an experimental value: the dG are relative to the mean of the network")
    return summary


def refuse_tables_that_lose_edges(out_dir: Path, summary: dict, stored: dict | None = None) -> None:
    """The one guard of every writer of the tables of a relative run (a run, a set, `cufep rbfe analyze --write`): an
    edge the summary the directory has (``stored``, else read) holds a ddG of, or the repeats it read, that the new
    summary cannot give because what its combination reads is a link or cannot be looked at (``not_combined``) is no
    reason to write the tables again without it: nothing is written, and the tables stay as they are (reviews of
    97b74b9 and 098f16a: the summary and both tables were written again without the edge, by `cufep rbfe analyze` and
    by a run of another edge)."""
    path = Path(out_dir) / "summary.json"
    had = stored_edges(stored if stored is not None else read_summary(path))
    made = {e.get("edge"): e for e in summary.get("edges") or [] if isinstance(e, dict)}
    refused = [(e["edge"], made[e["edge"]]["not_combined"]) for e in had
               if (made.get(e["edge"]) or {}).get("not_combined") and (e.get("ddg") is not None or repeats_read(e))]
    if refused:
        shown = "; ".join(f"{edge}: {why}" for edge, why in refused[:3]) + (" ..." if len(refused) > 3 else "")
        raise WorkflowError(f"{path} holds the results of {len(refused)} edge(s) that their directories cannot give "
                            f"again ({shown}). Nothing was written. Put the directories back as they were")


def write_results(out_dir: Path, summary: dict) -> None:
    from cufep.analysis.populations import write_compounds

    refuse_tables_that_lose_edges(out_dir, summary)        # (before the first file is replaced: review of 098f16a)
    fmt = table_number                 # (the one rounding of the tables, which a table read again is held to)

    def edges_table(fh) -> None:
        w = csv.writer(fh)
        w.writerow(["edge", "ligand_a", "ligand_b", "ddg_kcal_mol", "standard_error", "exp_ddg_kcal_mol",
                    "complex_dg", "solvent_dg", "windows_complex", "windows_solvent", "lowest_overlap_complex",
                    "lowest_overlap_solvent", "lowest_overlap_used_complex", "lowest_overlap_used_solvent",
                    "not_reliable", "backend_complex", "backend_solvent", "fewest_independent_samples_complex",
                    "fewest_independent_samples_solvent", "few_independent_samples", "lomap_score"])
        def joined(values) -> str:
            return "/".join(str(v) for v in values or [])

        for e in summary["edges"]:
            windows, overlap, backend = e.get("windows") or {}, e.get("lowest_overlap") or {}, e.get("backend") or {}
            used = e.get("lowest_overlap_used") or {}
            fewest = e.get("fewest_independent_samples") or {}
            w.writerow([e["edge"], e["ligand_a"], e["ligand_b"], fmt(e.get("ddg")), fmt(e.get("se")),
                        fmt(e.get("exp_ddg")), fmt(e.get("complex_dg")), fmt(e.get("solvent_dg")),
                        joined(windows.get("complex")), joined(windows.get("solvent")),
                        fmt(overlap.get("complex")), fmt(overlap.get("solvent")), fmt(used.get("complex")),
                        fmt(used.get("solvent")), "; ".join(e.get("not_reliable", [])),
                        joined(backend.get("complex")), joined(backend.get("solvent")),
                        fmt(fewest.get("complex")), fmt(fewest.get("solvent")), "; ".join(e.get("few_samples", [])),
                        fmt(e.get("lomap_score"))])

    def ligands_table(fh) -> None:
        w = csv.writer(fh)
        w.writerow(["ligand", "dg_kcal_mol", "standard_error", "exp_dg_kcal_mol", "reference"])
        dg = summary.get("dg") or {"values": {}, "reference": ""}
        for name in summary["ligands"]:
            v = dg["values"].get(name, {})
            w.writerow([name, fmt(v.get("dg")), fmt(v.get("se")), fmt(summary["experiment_kcal_mol"].get(name)),
                        dg["reference"]])

    publish_with(out_dir / "edges.csv", edges_table, newline="")
    publish_with(out_dir / "ligands.csv", ligands_table, newline="")
    publish_text(out_dir / "summary.json", jsonio.dumps(summary, indent=1))
    write_compounds(out_dir, summary.get("state_populations"))


def result_lines(summary: dict) -> list[str]:
    lines = []
    for e in summary["edges"]:
        if "ddg" in e:
            exp = f" (experiment {e['exp_ddg']:+.2f})" if e.get("exp_ddg") is not None else ""
            flag = f"; NOT RELIABLE ({', '.join(e['not_reliable'])} leg)" if e.get("not_reliable") else ""
            if e.get("few_samples"):
                flag += f"; few independent samples ({', '.join(e['few_samples'])} leg)"
            lines.append(f"RESULT {e['edge']}: ddG = {e['ddg']:+.2f} ± {e['se']:.2f} kcal/mol{exp}{flag}")
        elif e.get("inconsistent_legs"):
            lines.append(f"RESULT {e['edge']}: no ddG; its legs were not made under the same conditions "
                         f"({'; '.join(e['inconsistent_legs'])})")
        elif e.get("not_run"):
            lines.append(f"RESULT {e['edge']}: no ddG; {e['not_run']}")
        elif any(r.get("no_standard_error") for r in e["repeats"]):
            legs = sorted({leg for r in e["repeats"] for leg in r.get("no_standard_error", [])})
            lines.append(f"RESULT {e['edge']}: no ddG; the standard error of the {' and '.join(legs)} leg could not "
                         "be determined")
        else:
            lines.append(f"RESULT {e['edge']}: no ddG")
    for c in summary["cycle_closures"]:
        lines.append(f"cycle {' -> '.join(c['ligands'])}: sum of ddG {c['sum_kcal_mol']:+.2f} ± {c['se_kcal_mol']:.2f}")
    if summary.get("dg"):
        for name, v in summary["dg"]["values"].items():
            exp = summary["experiment_kcal_mol"].get(name)
            lines.append(f"dG {name}: {v['dg']:.2f} ± {v['se']:.2f} kcal/mol (relative to the "
                         f"{summary['dg']['reference']})" + (f"; experiment {exp:.2f}" if exp is not None else ""))
    if "state_populations" in summary:
        from cufep.analysis.populations import compound_lines

        lines += compound_lines(summary["state_populations"])
    lines += [f"note: {n}" for n in summary["notes"]]
    return lines


def failed_jobs(results: list[dict]) -> list[str]:
    """The legs of this run that failed: an error, or no finite free energy (windows that the samples do not connect;
    second review of PR #17: such a leg ended the run with 0). What the exit code of `cufep rbfe run` says."""
    from cufep.workflow import FailedLeg

    failed = []
    for r in results:
        unit = r.get("edge", r.get("ligand"))
        tag = f"{unit}/r{r.get('repeat')}/{r.get('leg')}"
        # lines that name their leg: the combination leaves it out whatever its directory holds (review of 7703a82)
        if "error" in r:
            failed.append(FailedLeg(f"{tag}: {r['error']}", unit, r.get("repeat"), r.get("leg")))
        elif r.get("delta_g") is None or not math.isfinite(float(r["delta_g"])):
            failed.append(FailedLeg(f"{tag}: no free energy", unit, r.get("repeat"), r.get("leg")))
    return failed


def failed_edges(summary: dict) -> list[str]:
    return [e["edge"] for e in summary["edges"] if "ddg" not in e]


def repeats_read(edge: dict) -> list[int]:
    """The repeats of an edge of a summary of which the results of both legs were read: those with a ddG of their
    own, and those whose legs gave none together (made under other conditions, or without a standard error).
    What the summary says of the edge was made from them, whether the edge has a ddG or was refused one (the
    repeats of an edge that were sampled with other moves of water each have their ddG, and the edge none)."""
    return [r["repeat"] for r in edge.get("repeats") or []
            if "repeat" in r and any(key in r for key in ("ddg", "inconsistent_legs", "no_standard_error"))]


def made_from_results(edge: dict) -> bool:
    """Whether a summary holds something of an edge that was made from the results of its legs: a ddG, or
    repeats that were read (:func:`repeats_read`)."""
    return edge.get("ddg") is not None or bool(repeats_read(edge))


def files_gone(out_dir: Path, edge: dict, combined: int | None = None) -> list[str]:
    """Of an edge of the summary a directory has that was made from the results of its legs
    (:func:`made_from_results`): the files which its ddG, or the refusal of one, and what the summary holds of
    the edge were made from and which the directory does not have, by their path in the directory of the edge.
    They are the result of both legs of every repeat that was read, and the record of the prepared edge (its
    LOMAP score is read there, and the edges of a network are compared by it: an edge without it would be left
    out of that comparison). For a summary that does not name the repeats of its ddG: any result of a leg.
    ``combined``: the number of repeats the directory combines now (``sampling.repeats`` of its record); a
    repeat beyond them is not read again and its files are not asked for. Nor is the result of a leg that a run
    began and did not finish (:func:`leg_being_run`): its repeat is not combined, by the run and by
    `cufep rbfe analyze --write` alike."""
    edge_dir = Path(out_dir) / "edges" / edge["edge"]
    repeats = [r for r in repeats_read(edge) if combined is None or r < combined]
    # (a leg that a run began and did not finish has no result: the state of the directory, as for a run)
    missing = [f"repeat_{r}/{leg}/result.json" for r in repeats for leg in ("complex", "solvent")
               if not is_there(edge_dir / f"repeat_{r}" / leg / "result.json")
               and not leg_being_run(edge_dir / f"repeat_{r}" / leg)]
    if not is_there(edge_dir / "prep" / "prep.json"):
        missing.append("prep/prep.json")
    if not repeats and not list(edge_dir.glob("repeat_*/*/result.json")):
        missing.insert(0, "repeat_*/*/result.json")
    return missing


def not_made_again(stored: Path, gone: list[tuple[str, list[str]]]) -> str:
    """The refusal of :func:`rewrite_results`: the edges of the summary ``stored`` with the files that are gone."""
    shown = "; ".join(f"{edge}: {', '.join(files)}" for edge, files in gone[:3]) + (" ..." if len(gone) > 3 else "")
    return (f"{stored} holds the results of {len(gone)} edge(s) made from files that are not in the directory "
            f"({shown}): made again from what is there, such an edge would have no ddG, or another one, or one that "
            "it was refused, or not all the summary holds of it. Nothing was written. A report of the summary as it "
            "is: cufep benchmark report NAME DIRECTORY --protocol rbfe")


def water_record_gone(stored: dict, made: dict | None, edge_dir: Path | None = None,
                      repeats: int | None = None) -> list[str]:
    """Of an edge of the summary a directory has (``stored``; with a ddG, or refused one for its repeats) and the
    same edge made again from the results of its legs (``made``): the repeats of whose complex leg the summary
    holds something of the grand
    canonical moves of water (a value of the water, the rule of the mover) that is not read any more. A result
    that does not record it itself has it from the record of its samples (:func:`water_moves_of_leg`), so that
    record is gone; named by its path in the directory of the edge. (The review of 7f4a1e6: with the samples of
    such a leg moved away the values of its water were not recorded and not compared any more, and a summary
    without a network, for other values of the water, was replaced by one with a network. Fifth review of PR #21,
    P1: the same for the repeats of one edge, which the summary had refused a ddG for their other values of the
    water; that edge was not looked at, having no ddG, and got the mean of the two repeats.) Each repeat is held to
    what the summary holds of it (:func:`water_held`, also of a summary that holds them of the edge alone)."""
    again = {r["repeat"]: r for r in (made or {}).get("repeats") or [] if "repeat" in r}
    return [f"repeat_{n}/complex/hrex {WATER_RECORD}" for n, held in water_held(stored, repeats).items()
            if water_moves_lost(held, water_read_now(edge_dir, n, (again.get(n) or {}).get("water_moves"))[0])]


def table_number(x) -> str:
    """A number as the tables of a run give it (three decimals; empty for none)."""
    return "" if x is None else f"{x:.3f}"


def table_values(out_dir: Path, name: str, key: str, value: str) -> dict[str, tuple[str, str]]:
    """``(value, standard error)`` as text, by ``key``, of the rows of a table of a directory (``edges.csv``,
    ``ligands.csv``); empty where the table is not there or cannot be read."""
    try:
        with open(Path(out_dir) / name, newline="") as fh:
            return {row[key]: ((row.get(value) or "").strip(), (row.get("standard_error") or "").strip())
                    for row in csv.DictReader(fh) if row.get(key)}
    except (OSError, csv.Error, ValueError):                # (ValueError: bytes that are not text)
        return {}


def tables_changed(out_dir: Path, results: list[dict], dg: dict | None = None, ligands: bool = True,
                   only: set[str] | None = None) -> list[str]:
    """What the tables of a directory hold and the results of its legs, made again (``results``: edges as
    :func:`edge_result` gives them; ``dg``: the dG of a summary), would give otherwise: the ddG of an edge of
    ``edges.csv`` and, with ``ligands``, the dG of a ligand of ``ligands.csv``, each with its standard error, as
    the tables write them. ``only``: the edges that are compared (a run: those it does not run; the others it
    samples again, whatever the table holds of them. Eighth review of PR #21: every row of the table was read,
    and an edge the run was to run again, with a ddG in the table, stopped the run). For a directory whose
    summary cannot be read (or is not there): the tables are then the record of what it had, and they are made
    again only from legs that give the same. Sixth review of PR
    #21: a truncated summary.json in a copy of benchmarks/results/tyk2_rbfe let `cufep rbfe analyze --write`
    empty the ddG of 22 edges and the dG of 16 compounds; and its review: so would a table whose edge had the
    mean of two repeats, with one of them moved away, get the value of the other."""
    def said(pair: tuple[str, str]) -> str:
        return "none" if not pair[0] else f"{pair[0]} ± {pair[1]}" if pair[1] else pair[0]

    out = []
    made = {e["edge"]: (table_number(e.get("ddg")), table_number(e.get("se"))) for e in results}
    for name, held in table_values(out_dir, "edges.csv", "edge", "ddg_kcal_mol").items():
        if only is not None and name not in only:
            continue
        if name in made and made[name] != held or name not in made and held[0]:
            out.append(f"the ddG of {name}: {said(held)} in edges.csv, {said(made.get(name, ('', '')))} from the legs")
    if ligands:
        values = (dg or {}).get("values") or {}
        for name, held in table_values(out_dir, "ligands.csv", "ligand", "dg_kcal_mol").items():
            now = (table_number((values.get(name) or {}).get("dg")), table_number((values.get(name) or {}).get("se")))
            if now != held:
                out.append(f"the dG of {name}: {said(held)} in ligands.csv, {said(now)} from the legs")
    return out


def rewrite_results(out_dir: Path) -> dict:
    """`cufep rbfe analyze --write`: the tables and the summary of a run made again from the results its legs have
    (:func:`analyse_directory`), as the run writes them. Under the lock of the directory from before the legs are
    read until the files are written, as a run holds it: a run in the directory could else finish a leg between the
    two, and its new summary be replaced by one that does not have the leg. Refused, with nothing written, where
    the summary the directory has holds the ddG of an edge, or the repeats for which it refused one, and the
    directory not every file that was made from (:func:`files_gone`, :func:`water_record_gone`): written again,
    such an edge would have no ddG, that of the repeats that are left, one it was refused, or conditions that are
    compared no more.
    (Second review of PR #21: a copy of the results without the directories of the edges,
    ``benchmarks/results/``; third: one leg of a repeat set aside, which left the other leg and passed.) The
    network and the number of repeats are those the directory records now (``network.json``,
    ``resolved_config.yaml``), as for the run."""
    from cufep.run import lock_output_directory
    from cufep.sampling.storage import one_read_of_the_records

    out_dir = Path(out_dir)
    lock = lock_output_directory(out_dir)
    try:
        stored = out_dir / "summary.json"
        kept = read_summary(stored)
        had = stored_edges(kept)
        repeats = recorded_repeats(out_dir)
        gone = [(e["edge"], files_gone(out_dir, e, repeats)) for e in had]
        gone = [(edge, files) for edge, files in gone if files]
        if gone:
            raise WorkflowError(not_made_again(stored, gone))
        # the record of the samples of a leg is read once here: the summary is written from the same read its
        # checks hold it to (the owner's review of 1d54b9a, P1)
        with one_read_of_the_records():
            summary = analyse_directory(out_dir, summary=kept)   # (its record of the edges not run, as read above)
            made = {e["edge"]: e for e in summary["edges"]}
            gone = [(e["edge"], water_record_gone(e, made.get(e["edge"]), out_dir / "edges" / e["edge"], repeats))
                    for e in had]
            gone = [(edge, files) for edge, files in gone if files]
            if gone:
                raise WorkflowError(not_made_again(stored, gone))
            # values of the water that the summary holds and that are read as other values now, the legs not run
            # again: a record replaced under a leg, which no analysis makes the summary from (review of 8913d6d)
            changed = [(e["edge"], water_record_changed(e, made.get(e["edge"]), out_dir / "edges" / e["edge"],
                                                        repeats)) for e in had]
        changed = [(edge, what) for edge, what in changed if what]
        if changed:
            shown = "; ".join(f"{edge}: {', '.join(what)}" for edge, what in changed[:3])
            raise WorkflowError(f"{stored} holds values of the water of {len(changed)} edge(s) that their legs, not "
                                f"run again, now give as others ({shown}). Nothing was written: run the legs again to "
                                "change them, or put the records of their samples back")
        refuse_tables_that_lose_edges(out_dir, summary, kept)
        if kept is None:
            # no summary that can be read: the tables say what the directory had
            changed = tables_changed(out_dir, summary["edges"], summary.get("dg"))
            if changed:
                shown = "; ".join(changed[:3]) + (" ..." if len(changed) > 3 else "")
                raise WorkflowError(
                    f"{stored} cannot be read or is not there, and the tables of the directory hold {len(changed)} "
                    f"value(s) that the results of the legs in it do not give ({shown}): no record says what they "
                    "were made from. Nothing was written. With the legs they were made from, the summary is made "
                    "again; to make the results from the legs as they are, move edges.csv and ligands.csv away.")
        write_results(out_dir, summary)
        return summary
    finally:
        lock.close()


def recorded_repeats(out_dir: Path) -> int:
    """The number of repeats that the record of a run directory gives (``sampling.repeats`` of
    ``resolved_config.yaml``): those its results are combined from."""
    stored = config_yaml(Path(out_dir) / "resolved_config.yaml")
    return _repeat_count(out_dir, stored)


def _repeat_count(out_dir, stored):
    repeats = (stored.get("sampling") or {}).get("repeats", RbfeSampling.model_fields["repeats"].default)
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
        raise WorkflowError(f"{Path(out_dir) / 'resolved_config.yaml'}: sampling.repeats is {repeats!r}, not a "
                            "number of repeats")
    return repeats


def analyse_directory(out_dir: Path, failures=None, not_run: dict[str, str] | None = None,
                      summary: dict | None = None) -> dict:
    """The results of a relative run from the results its legs have, as the run makes
    them; writes nothing. For an ordinary network only the repeat count is read from the configuration so that
    a directory written by an earlier version can still be analysed (review of PR #18). With state populations
    also verify the entire planned map before combining the states."""
    out_dir = Path(out_dir)
    # the record of the failures at the root checked first, also where nothing is written (`cufep rbfe analyze`): one
    # that cannot be read or is no such record stops the analysis (review of d32b816: every edge was given no ddG)
    read_root_exclusions(out_dir)
    if not_run is None:
        # the edges the runs of the directory could not run (from ``summary``, as read already, in a directory of the
        # versions that kept them there)
        not_run = units_not_run(out_dir, summary=summary)
    stored = config_yaml(out_dir / "resolved_config.yaml")
    repeats = _repeat_count(out_dir, stored)
    network = json.loads((out_dir / "network.json").read_text())
    edges = [tuple(e) for e in network["edges"]]
    experiment = {k: float(v) for k, v in network.get("experiment_kcal_mol", {}).items()}
    populations = (stored.get("analysis") or {}).get("state_populations")
    if populations and experiment:
        raise WorkflowError("state_populations cannot use state-level experiment values")
    result = combine_network(out_dir, network["ligands"], edges, repeats, experiment, failures, not_run)
    if populations:
        from cufep.analysis.populations import relative_compounds

        cfg = RbfeConfig.model_validate(stored)
        ligands = ligands_of(cfg)
        planned, _ = edges_of(cfg, ligands, log=lambda msg: None)
        result["state_populations"] = relative_compounds(cfg, ligands, planned, result)
    return result
