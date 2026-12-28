"""`cufep validate`: do the two backends give the same alchemical energies for *this* system?

Prepares the first ligand of the configuration (or the one named with ``--ligand``; or reuses a
finished preparation), relaxes each leg briefly on stock OpenMM, and evaluates every state of a
test schedule on stock OpenMM (mixed and double precision) and on cuPotential for the same
configurations. What matters for the free energy are differences between states, so those are
compared.

The alchemical System is the one a run samples (:func:`cufep.workflow.alchemical_leg`: soft-core,
REST2 with its region, the tail record), without the restraint, which is the same force on both
backends; the test schedule carries the REST2 scale of the run, so the windows in the middle of a
leg compare the scaled terms (review of PR 1: the comparison used a System without REST2 while
runs use it by default). A leg whose comparison cannot be made makes the validation fail, with
the reason (review of PR 1: two skipped legs returned success).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def validation_system(cfg, system, prep: dict, box_nm, leg: str):
    """The alchemical System and the test schedule of the validation of one leg: the System a run
    samples (without its restraint), and evenly spaced discharge and vanish windows with the REST2
    scale of the run along them."""
    import dataclasses

    from cufep.alchemy.schedule import fixed_schedule
    from cufep.sampling.states import STAGES_SOLVENT
    from cufep.workflow import alchemical_leg

    built = alchemical_leg(cfg, system, prep, np.asarray(box_nm, dtype=float), None, leg == "complex")
    scale = cfg.sampling.rest2.scale if built.rest2_on else 1.0
    schedule = fixed_schedule(list(STAGES_SOLVENT), {"discharge": 4, "vanish": 6}, scale)
    # The windows are those two stages without a restraint, as this diagnostic always compared them; what a leg
    # whose rotatable torsions are softened scales them by along its own path is taken from that path, state by
    # state, so the backends are compared on the System the run samples (the owner's reviews of e0fe611 and
    # cf59499: the schedule had no path at all, and then the path of a solvent leg for both legs, while the
    # softening follows the reference table of each leg). `torsion_softening: off` leaves every coefficient at 1.
    if built.path.softened:
        states = [dataclasses.replace(state, lambda_torsions=built.path.state(stage, lam, scale).lambda_torsions)
                  for state, stage, lam in zip(schedule.states, (schedule.stages[k] for k in
                                                                 schedule.stage_of_state), schedule.stage_lambda,
                                               strict=True)]
        schedule = dataclasses.replace(schedule, states=states)
    return built, schedule


def gamd_probe(context, states: list, sigma0_kcal_per_mol: float) -> list:
    """Backend comparison only. Use the same nonzero probe on every backend.

    At the relaxed structure set E - V = sigma0, so the unweighted boost
    is sigma0/4 and the force from this region is halved. No statistics
    or production coefficients are estimated by the validation command.
    """
    from dataclasses import replace

    from cufep.alchemy.gamd import basis_values, region_energies

    basis = basis_values(context)
    gap = 4.184 * sigma0_kcal_per_mol
    result = list(states)
    for i in range(1, len(states) - 1):
        values = region_energies(basis, states[i])
        result[i] = replace(states[i], gamd=tuple((float(v + gap), 0.5 / gap) for v in values))
    return result


def between_state_differences(reference_rows, rows, own_states) -> dict:
    """How far the reduced potentials ``rows`` (configuration x state) of a backend are from
    ``reference_rows`` in what matters for the free energy: the differences between the states, each
    taken from the state the configuration was sampled in (``own_states``). Numbers without a verdict
    and without a selection of the pairs (earlier versions compared the pairs below 60 kT and judged
    0.15 kT and 1e-4, levels of cuFEP's own: removed by the owner's order of 2026-11-20).

    A pair is a configuration and a state other than its own: the difference of a state to itself
    is zero by definition and compares nothing (review of 7b49066: a backend whose other states were
    all not finite would otherwise have been compared over the configurations' own states).

    Returns ``worst`` (kT; over the pairs that are finite on both backends), the largest relative
    difference of the energies themselves (``relative``), the number of pairs compared and the
    number that are finite on one backend only (``one_sided``)."""
    ref, x = np.asarray(reference_rows, dtype=float), np.asarray(rows, dtype=float)
    n = np.arange(ref.shape[0])
    own = np.asarray(own_states, dtype=int)
    ref_d, d = ref - ref[n, own][:, None], x - x[n, own][:, None]
    other = np.ones(ref.shape, dtype=bool)
    other[n, own] = False
    both = np.isfinite(ref_d) & np.isfinite(d) & other
    one_sided = int(((np.isfinite(ref_d) != np.isfinite(d)) & other).sum())
    if not both.any():
        return {"worst": None, "relative": None, "compared": 0, "one_sided": one_sided}
    worst = float(np.abs(d - ref_d)[both].max())
    scale = np.abs(ref[both])
    relative = float(np.abs(x - ref)[both].max() / scale.max()) if scale.max() > 0 else None
    return {"worst": worst, "relative": relative, "compared": int(both.sum()), "one_sided": one_sided}


def not_compared_reason(compared: dict[str, dict]) -> str | None:
    """Why a leg was not compared although its energies were evaluated: a backend of which no pair of
    states is finite on both sides (:func:`between_state_differences` with ``compared`` 0), or None.
    A comparison needs at least one pair; how large the differences are decides nothing (review of
    7b49066: 18 pairs finite on one backend only were shown as "max none over 0 pairs" and the leg
    counted as compared)."""
    empty = [f"{name} ({c['one_sided']} pair(s) finite on one backend only)" for name, c in compared.items()
             if not c["compared"]]
    return ("no pair of states has finite energies on both backends for " + ", ".join(empty)) if empty else None


def verdict(results: dict[str, bool | None]) -> bool:
    """Whether the comparison was made for every leg it was asked for (None: not compared, for example
    because cuPotential cannot run the system). It is no verdict on the numbers, which have none; a
    validation that compared nothing has not been made."""
    return bool(results) and all(value is True for value in results.values())


def validate(cfg, ligand_name: str | None = None, device: int = 0, echo=print) -> bool:
    from cufep import run as driver
    from cufep.backends.cupotential import CuPotentialBackend
    from cufep.workflow import check_ligand, ligand_directories, ligands_of_run, select_ligands

    ok_plugin, why = CuPotentialBackend.available()
    if not ok_plugin:
        echo(f"cuPotential is not available ({why}); nothing to compare.")
        return False
    # the first ligand only when none is named; a name that is not there is an error, before anything is prepared
    ligands = ligands_of_run(cfg, [ligand_name] if ligand_name else [])
    ligand = select_ligands(ligands, [ligand_name], "--ligand")[0] if ligand_name else ligands[0]
    if getattr(ligand, "formal_charge", 0):
        cfg = driver._automatic_absolute(cfg, [ligand], echo)
        check_ligand(ligand, cfg)
    resolved, _report, protein, _ = driver.plan(cfg, echo, [ligand])
    out_dir = Path(resolved.output.dir)
    lig_dir = ligand_directories(out_dir, [ligand.name])[ligand.name]
    # the prepared systems are those of `cufep run` in the same directory: the lock of the directory
    # keeps the two from making them at the same time (review of PR 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = driver.lock_output_directory(out_dir)
    try:
        return _compare(resolved, ligand, protein, lig_dir, device, echo)
    finally:
        lock.close()


def _compare(resolved, ligand, protein, lig_dir, device: int, echo) -> bool:
    import openmm as mm
    import openmm.unit as u

    from cufep.backends import get_backend
    from cufep.backends.cupotential import CuPotentialBackend
    from cufep.sampling.states import StateEnergyEvaluator
    from cufep.workflow import leg_system, load_prepared, prepare_ligand

    prepare_ligand(
        resolved, ligand, protein, lig_dir, bool(resolved.membrane.enabled), resolved.solvation.box_shape, echo
    )
    info = json.loads((lig_dir / "prep" / "prep.json").read_text())
    T = resolved.thermodynamics.temperature_K
    results: dict[str, bool | None] = {}
    not_compared: dict[str, str] = {}
    for leg in ("complex", "solvent"):
        results[leg] = None
        prep = load_prepared(lig_dir / "prep", leg)
        # the System of the leg as a run makes its MD and its alchemical System of it (with
        # sampling.gcmc: the ghost waters of the start switched off)
        system, _moves = leg_system(resolved, prep, leg)
        stock = get_backend("openmm")
        barostat = info["complex_barostat"] if leg == "complex" else "isotropic"
        # brief relaxation on stock OpenMM, then a few frames at three states
        prepared = stock.prepare_system(system)
        # the time step of the run is the upper limit of every MD of the validation (review of PR 1:
        # with constraints none and 1 fs the fixed 4 fs gave NaN)
        dt_run = float(resolved.dynamics.timestep_fs)
        integ = stock.make_integrator(T * u.kelvin, 1 / u.picosecond, min(2.0, dt_run) * u.femtoseconds, seed=1)
        ctx = stock.make_context(prepared, integ, device)
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in prep["box"]])
        ctx.setPositions(prep["positions"])
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 2000)
        ctx.setVelocitiesToTemperature(T * u.kelvin, 1)
        integ.step(5000)
        st = ctx.getState(getPositions=True)
        pos0, box0 = st.getPositions(asNumpy=True), st.getPeriodicBoxVectors()
        del ctx
        box_nm = np.array([[float(v) for v in vec.value_in_unit(u.nanometer)] for vec in box0])
        built, schedule = validation_system(resolved, system, prep, box_nm, leg)
        alch = built.alch
        try:
            CuPotentialBackend.check_system(alch.system, device_index=device)
        except Exception as exc:  # noqa: BLE001
            not_compared[leg] = f"cuPotential cannot run this system ({exc}); cuFEP would use stock OpenMM for this leg"
            echo(f"{leg}: NOT COMPARED: {not_compared[leg]}")
            continue
        contexts = {}
        states = schedule.states
        for name, backend in (("stock mixed", stock), ("stock double", get_backend("openmm", precision="double")),
                              ("cuPotential", get_backend("cupotential"))):
            integ = backend.make_integrator(T * u.kelvin, 1 / u.picosecond, min(4.0, dt_run) * u.femtoseconds, seed=2)
            c = backend.make_context(backend.prepare_system(alch.system, device), integ, device)
            if resolved.sampling.gamd.enabled and not contexts:
                c.setPeriodicBoxVectors(*box0)
                c.setPositions(pos0)
                states = gamd_probe(c, states, resolved.sampling.gamd.sigma0_kcal_per_mol)
                echo(f"{leg}: GaMD backend probe at the relaxed structure (no production calibration)")
            contexts[name] = (c, integ, StateEnergyEvaluator(c, states, T, None))
        frames = []
        c, integ, _ = contexts["stock mixed"]
        c.setPeriodicBoxVectors(*box0)
        c.setPositions(pos0)
        c.setVelocitiesToTemperature(T * u.kelvin, 3)
        from cufep.sampling.states import set_state
        for state in (states[0], states[len(states) // 2], states[-1]):
            set_state(c, state)
            integ.step(1500)
            for _ in range(3):
                integ.step(500)
                s = c.getState(getPositions=True)
                frames.append((state, s.getPositions(asNumpy=True), s.getPeriodicBoxVectors()))
        rows = {name: [] for name in contexts}
        for _state, p, b in frames:
            for name, (c, _i, ev) in contexts.items():
                c.setPeriodicBoxVectors(*b)
                c.setPositions(p)
                rows[name].append(ev.reduced_potentials()[0])
        own = [states.index(f[0]) for f in frames]
        compared = {name: between_state_differences(rows["stock double"], rows[name], own)
                    for name in ("stock mixed", "cuPotential")}
        # compared if every backend has a pair to compare; the numbers below are no verdict
        reason = not_compared_reason(compared)
        if reason:
            not_compared[leg] = reason
        else:
            results[leg] = True
        region = (f"REST2 scale {schedule.rest2_scale:g}, {len(built.hot_atoms)} protein atoms hot"
                  if built.rest2_on else "no REST2")

        def shown(c: dict) -> str:
            worst = "none" if c["worst"] is None else f"{c['worst']:.3f} kT"
            one = f", {c['one_sided']} pair(s) finite on one backend only" if c["one_sided"] else ""
            return f"max {worst} over {c['compared']} pairs{one}"

        rel = compared["cuPotential"]["relative"]
        echo(
            f"{leg} ({alch.system.getNumParticles()} atoms, barostat {barostat}, {region}): "
            "between-state energy differences vs "
            f"stock double precision: cuPotential {shown(compared['cuPotential'])}; stock mixed "
            f"{shown(compared['stock mixed'])}; relative total-energy difference of cuPotential "
            f"{'none' if rel is None else f'{rel:.1e}'}"
        )
        for c, _i, _e in contexts.values():
            del c
    echo("The two backends approximate Ewald sums differently; cuFEP never mixes samples from both backends in one "
         "estimate. The numbers are given without a verdict.")
    if not_compared:
        echo("FAILED: the comparison asked for was not made for " + "; ".join(f"the {leg} leg ({why})"
                                                                              for leg, why in not_compared.items()))
    return verdict(results)


def _hybrid_states(cfg, edge, leg):
    """Validation uses the requested fixed grid, or the grid before a precalculation."""
    from cufep.alchemy.schedule import first_iteration_states, schedule_from_windows
    from cufep.rbfe.leg import STAGES, external_windows

    ls = cfg.lambda_schedule
    if ls.file is not None:
        return external_windows(cfg, edge, leg, 0).states
    peak = cfg.sampling.rest2.scale
    if ls.mode == "adaptive":
        a = ls.adaptive
        return first_iteration_states(STAGES, {"morph": a.initial_windows}, a.candidates, peak)
    values = ls.length_start(leg) if ls.placed_legs() else ls.windows_of(leg)
    return schedule_from_windows(STAGES, {"morph": values}, {"morph": values}, peak).states


def _hybrid_comparison(cfg, built, states, device, stock_only):
    """On identical positions compare each state's direct energy, re-evaluation and atomic forces.

    Process a single state at a time so retaining all forces never costs a states-by-atoms array.
    """
    import openmm as mm
    import openmm.unit as u

    from cufep.backends import get_backend
    from cufep.backends.base import backend_precision
    from cufep.rbfe.states import HybridEnergyEvaluator
    from cufep.sampling.states import R_GAS, set_state

    temperature = cfg.thermodynamics.temperature_K
    system = built.hybrid.system
    platform = cfg.backend.platform if stock_only else "CUDA"
    precision = backend_precision("cupotential", cfg.backend.precision)
    ref = "OpenMM " + platform + (" double" if platform in {"CUDA", "OpenCL"} else "")
    backends = {ref: get_backend("openmm", precision="double", platform=platform,
                                 cpu_threads=cfg.resources.cpu_threads_per_worker)}
    if not stock_only:
        backends["OpenMM " + precision] = get_backend("openmm", precision=precision)
        backends["cuPotential " + precision] = get_backend("cupotential", precision=precision)
    contexts = {}
    for name, backend in backends.items():
        integ = backend.make_integrator(temperature * u.kelvin, 1 / u.picosecond,
                                        min(2.0, cfg.dynamics.timestep_fs) * u.femtoseconds, seed=1)
        ctx = backend.make_context(backend.prepare_system(system, device), integ, device)
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in built.prep["box"]])
        contexts[name] = ctx

    stock = contexts[ref]
    stock.setPositions(built.prep["positions"])
    set_state(stock, states[0])
    mm.LocalEnergyMinimizer.minimize(stock, 10.0, 2000)
    if cfg.sampling.gamd.enabled:
        states = gamd_probe(stock, states, cfg.sampling.gamd.sigma0_kcal_per_mol)
    evaluators = {name: HybridEnergyEvaluator(ctx, states, temperature, None) for name, ctx in contexts.items()}
    direct = {name: [] for name in contexts}
    fast = {name: [] for name in contexts}
    forces = {name: 0.0 for name in contexts if name != ref}
    own = sorted({0, len(states) // 2, len(states) - 1})
    for i in own:
        set_state(stock, states[i])
        if i:
            mm.LocalEnergyMinimizer.minimize(stock, 10.0, 2000)
        positions = stock.getState(getPositions=True).getPositions(asNumpy=True)
        for name, ctx in contexts.items():
            ctx.setPositions(positions)
            fast[name].append(evaluators[name].reduced_potentials()[0])
            direct[name].append([])
        for state in states:
            for name, ctx in contexts.items():
                set_state(ctx, state)
                s = ctx.getState(getEnergy=True, getForces=True)
                value = s.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) / (R_GAS * temperature)
                f = s.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
                if not np.isfinite(value) or not np.isfinite(f).all():
                    raise ValueError(f"{name}: non-finite energy or force at lambda {state.lambda_hybrid}")
                direct[name][-1].append(float(value))
                if name == ref:
                    reference_force = f
                else:
                    forces[name] = max(forces[name], float(np.linalg.norm(f - reference_force, axis=1).max()))
    compared = {name: between_state_differences(direct[ref], rows, own)
                for name, rows in direct.items() if name != ref}
    fast_error = {name: between_state_differences(direct[name], rows, own) for name, rows in fast.items()}
    pairs = len(own) * (len(states) - 1)
    if any(v["compared"] != pairs for v in [*compared.values(), *fast_error.values()]):
        raise ValueError("could not compare every pair of hybrid states")
    return {"reference": ref, "states": [s.to_dict() for s in states], "minimized_at": own,
            "direct_vs_reference_kT": compared, "fast_vs_direct_kT": fast_error,
            "largest_force_difference_kJ_mol_nm": forces}


def validate_rbfe(cfg, edge=None, device=0, echo=print, *, stock_only=False):
    """Prepare a directed edge in isolation, including both physical searches for automatic SepTop."""
    from tempfile import mkdtemp

    import yaml

    from cufep.backends.cupotential import CuPotentialBackend
    from cufep.engine.leg import open_leg
    from cufep.files import publish_text
    from cufep.rbfe.leg import EdgeLegJob, build_leg, hybrid_gcmc
    from cufep.rbfe.mapping import edge_config
    from cufep.rbfe.prep import edge_name, prepare_edge
    from cufep.rbfe.run import check_edge_selections, edges_of, ligands_of, resolve_single_edge
    from cufep.rbfe.septop_md import enabled, run_endpoints
    from cufep.run import check_protein_selectors, prepare_protein_and_settings

    if not stock_only:
        ok, why = CuPotentialBackend.available()
        if not ok:
            echo(f"cuPotential is not available ({why}). No backend comparison was made.")
            return False
    else:
        echo("Stock OpenMM only. No cuPotential or force comparison requested.")
    cfg = cfg.model_copy(deep=True)
    if stock_only and "platform" not in cfg.backend.model_fields_set:
        cfg.backend.platform = "CPU"
    cfg = resolve_single_edge(cfg, echo)
    ligands = ligands_of(cfg)
    edges, _ = edges_of(cfg, ligands, echo)
    names = {edge_name(a, b): (a, b) for a, b in edges}
    if edge is None and names:
        edge = next(iter(names))
    if edge not in names:
        raise ValueError(f"--edge: {edge} is not a directed edge of this run. Choose from {', '.join(names)}")
    a, b = names[edge]
    check_edge_selections(cfg, ligands, [(a, b)])
    if not stock_only:
        cfg.backend.platform = "CUDA"
    cfg.resources.gpus = [device] if cfg.backend.platform in ("CUDA", "OpenCL") else []
    if stock_only:
        cfg.backend.name = "openmm"
    resolved, _, protein = prepare_protein_and_settings(cfg, cfg.system.protein, echo)
    check_protein_selectors(resolved, protein)
    root = Path(resolved.output.dir)
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(mkdtemp(prefix="rbfe-validation-", dir=root))
    echo(f"{edge} repeat 0: writing diagnostics under {folder}")
    if resolved.sampling.gamd.enabled:
        echo("GaMD uses a synthetic probe at the relaxed structure without production calibration.")
    resolved.output.dir = folder
    publish_text(folder / "resolved_config.yaml", yaml.safe_dump(resolved.model_dump(mode="json"), sort_keys=False))
    cfg = edge_config(resolved, a, b)
    by_name = {lig.name: lig for lig in ligands}
    edge_dir = folder / "edges" / edge
    prepare_edge(cfg, by_name[a], by_name[b], protein, edge_dir, cfg.solvation.box_shape, echo)
    results = {}
    for leg in ("complex", "solvent"):
        selections = None
        if enabled(cfg, leg):
            job = EdgeLegJob(edge=edge, leg=leg, repeat=0, edge_dir=str(edge_dir),
                             devices=cfg.resources.gpus or [None], inline=True,
                             config=cfg.model_dump(mode="json"), production_ns=cfg.sampling.production(leg))
            selections = run_endpoints(cfg, edge_dir, 0, open_leg(job, cfg))
        built = build_leg(cfg, edge_dir, leg, echo, selections=selections)
        hybrid_gcmc(cfg, built, leg, echo)
        states = _hybrid_states(cfg, edge, leg)
        echo(f"{edge} {leg}: comparing {len(states)} morph states at the initial or supplied windows")
        results[leg] = _hybrid_comparison(cfg, built, states, device, stock_only)
        echo(json.dumps({k: v for k, v in results[leg].items() if k != "states"}, allow_nan=False))
    report = {"edge": edge, "repeat": 0, "stock_only": stock_only,
              "gamd_probe": bool(cfg.sampling.gamd.enabled), "legs": results}
    publish_text(folder / "comparison.json", json.dumps(report, indent=2, allow_nan=False))
    echo("The differences are reported without a numerical verdict.")
    return True
