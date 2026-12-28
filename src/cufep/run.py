"""Top-level driver: configuration -> prepared systems -> legs -> binding free energies."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

from cufep import jsonio, mps
from cufep.analysis.plots import plot_interactions, plot_repeat
from cufep.benchmarks.runner import LEG_FLAGS, flags_of
from cufep.config.auto import AutoReport, resolve
from cufep.config.schema import CommonConfig, Config, check_configuration, dump_config, read_settings
from cufep.files import publish_text, publish_with
from cufep.receptor_cycle import check_before_a_run, prepare_apo, receptor_jobs, receptor_leg_problem, receptor_legs_of
from cufep.scheduler import GpuMonitor, run_jobs
from cufep.workflow import (
    KCAL,
    SETTINGS_ADDED,
    EndsOnASignal,
    LegJob,
    NotRunRecord,
    RootRecordError,
    WorkflowError,
    _kind_of,
    _Log,
    as_diagnostic,
    atom_count,
    begin_not_run_record,
    check_before_jobs,
    check_given_schedule,
    check_interaction_inputs,
    check_leg_reuse,
    check_ligand,
    check_partner_legs,
    check_prepared,
    check_solvent_start_of_the_representative_frame,
    combine_ligand,
    ended_unseen,
    ended_well,
    keep_out_the_legs_not_run,
    keep_record_of_units,
    left_out_by_the_set,
    leg_gives_no_free_energy,
    leg_state,
    legs_that_did_not_end_well,
    legs_with_a_result,
    ligand_directories,
    ligands_of_run,
    never_raising,
    prepare_ligand,
    prepared_record,
    record_exclusions_at_root,
    record_not_run,
    refresh_leg_result,
    refuse_links_on_the_way,
    repeats_a_stored_result_reads,
    select_names,
    settings_differences,
    settled_with,
    split_at_a_stop,
    stored_ligand_result,
    unit_directory_problem,
    units_not_run,
    without_records,
)


def _automatic_absolute(cfg: Config, ligands, log=print, *, report=None) -> Config:
    """Resolve previously unsupported inputs before a dump loses the omitted/explicit distinction."""
    from cufep.config.auto import resolve_phosphorylation

    def decision(key, value, reason):
        if log is not None:
            log(f"auto: {key} = {value} ({reason})")
        if report is not None:
            report.add(key, value, reason)

    original = cfg
    cfg = resolve_phosphorylation(cfg, log=None)
    if cfg is not original:
        decision("forcefield.phosphorylated", "true", "phosphorylated residues in the input PDB")
    if not any(getattr(lig, "formal_charge", 0) for lig in ligands):
        return cfg
    if "charge_change" in cfg.alchemy.model_fields_set and cfg.alchemy.charge_change == "reject":
        return cfg
    chosen = cfg.model_copy(deep=True)
    if "charge_change" not in cfg.alchemy.model_fields_set:
        chosen.alchemy.charge_change = "counterion"
        decision("alchemy.charge_change", "counterion", "charged ligand")
    hot = chosen.sampling.rest2
    if hot.scale > 1 and "region" not in hot.model_fields_set:
        hot.region = "ligand"
        decision("sampling.rest2.region", "ligand", "preserve PME charge with counterions")
    check_configuration(chosen)
    return chosen


def plan(cfg: Config, log=print, ligands=None) -> tuple[Config, AutoReport, object, list]:
    """Static part of a run: prepare the protein, read the ligands, resolve ``auto`` settings."""
    check_configuration(cfg)
    preview = ligands is None
    automatic = AutoReport()
    if ligands is None:
        # the ligands first: what they are called decides where anything is written
        ligands = ligands_of_run(cfg)
        cfg = _automatic_absolute(cfg, ligands, log, report=automatic)
        for ligand in ligands:
            check_ligand(ligand, cfg)
        # what restraints.selection: interactions needs, before any MD: a plan is of every complex leg.
        # A run gives its ligands and has checked those whose complex leg it runs (:func:`run`)
        check_interaction_inputs(cfg, ligands)
    names = [lig.name for lig in ligands]
    resolved, report, protein = prepare_protein_and_settings(cfg, cfg.system.protein, log)
    report.decisions[:0] = automatic.decisions
    if preview:
        check_protein_selectors(cfg, protein)
    log(f"{len(ligands)} ligand(s): {', '.join(names[:8])}{' ...' if len(names) > 8 else ''}")
    return resolved, report, protein, ligands


def _prepare_receptor(cfg: CommonConfig, protein_pdb):
    from cufep.prep.cofactors import add_cofactors, load_cofactors
    from cufep.prep.forcefield import ForceFieldSpec, make_forcefield
    from cufep.prep.protein import prepare_protein

    ff = make_forcefield(ForceFieldSpec.from_config(cfg.forcefield))
    cofactors = load_cofactors(cfg.system)
    protein = prepare_protein(protein_pdb, forcefield=ff, ph=cfg.thermodynamics.ph,
                              cofactor_chains=cfg.system.cofactor_chains)
    add_cofactors(protein, cofactors, cfg, ff)
    return protein


def check_protein_selectors(cfg: CommonConfig, protein=None):
    """Check explicit selectors on the prepared receptor, without a solvent box or GPU.

    Return the receptor for reuse by a run. Ordinary relative plans skip preparation.
    """
    from cufep.workflow import _solute_of, named_protein_atom, named_rest2_residues

    swap = cfg.sampling.water_swap
    rest2 = cfg.sampling.rest2
    residues = rest2.residues if rest2.scale > 1 else []
    selectors = [("sampling.rest2.atoms", spec) for spec in rest2.atoms]
    if swap.enabled and swap.center_atom != "auto":
        selectors.append(("sampling.water_swap.center_atom", swap.center_atom))
    if not selectors and not residues:
        return None
    if protein is None:
        from cufep.config.auto import resolve_phosphorylation

        cfg = resolve_phosphorylation(cfg, log=None)
        protein = _prepare_receptor(cfg, cfg.system.protein)
    atoms = list(protein.topology.atoms())
    members = _solute_of(protein.topology, [])["protein"]
    if residues:
        named_rest2_residues(residues, {atoms[i].residue.index: atoms[i].residue for i in members},
                             protein.input_chains)
    for option, spec in selectors:
        named_protein_atom(spec, atoms, members, protein.input_chains, option)
    return protein


def prepare_protein_and_settings(cfg: CommonConfig, protein_pdb, log=print, *, protein=None):
    """Prepare a receptor once, then resolve the ABFE or RBFE settings and report."""
    from cufep.config.auto import resolve_phosphorylation

    cfg = resolve_phosphorylation(cfg, log)
    if protein is None:
        protein = _prepare_receptor(cfg, protein_pdb)
    for line in protein.report.lines():
        log(f"protein: {line}")
    resolved, report = resolve(cfg, protein)
    report.warnings += protein.report.warnings
    if protein.report.protonation_assigned:
        report.warnings.append("protonation states were assigned automatically (no hydrogens in the PDB): "
                               + ", ".join(protein.report.protonation_assigned[:40]))
    return resolved, report, protein


def lock_output_directory(out_dir: Path):
    """Take the lock of an output directory, or stop if another run holds it.

    Two runs writing into one directory overwrite each other's files and fail later with an
    unrelated message about a file that cannot be opened. The lock is released when the
    returned file is closed or the process ends.
    """
    import fcntl
    import os
    import stat

    from cufep.processes import legs_still_running

    # opened without following a link and without being emptied, and held only where it is a file of the directory
    # (review of 97b74b9: a lock file that was a link emptied the file it led to)
    path = Path(out_dir) / ".cufep.lock"
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    except OSError as exc:
        raise WorkflowError(f"{path} cannot be opened as the lock of the directory ({exc}): it is a link, or cannot "
                            "be made; remove it and run again") from None
    if not stat.S_ISREG(os.fstat(fd).st_mode):
        os.close(fd)
        raise WorkflowError(f"{path} is no file: remove it and run again")
    handle = os.fdopen(fd, "r+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise WorkflowError(f"another cufep run is using the output directory {out_dir}; wait for it to end, "
                            "or give this run another directory (output.dir or -o)") from None
    # a job of an earlier run whose scheduler ended without stopping it may still be writing
    running = legs_still_running(out_dir)
    if running:
        handle.close()
        raise WorkflowError(f"a job of an earlier run is still running in {', '.join(running)} of {out_dir}; it "
                            "stops by itself now that its run has ended. Wait for it, then run again")
    # the record of the failures kept at the root is checked before anything is set aside or combined: one that cannot
    # be read, or is no such record, stops the command here (review of 7d6831a)
    from cufep.workflow import read_root_exclusions

    try:
        read_root_exclusions(out_dir)
    except WorkflowError:
        handle.close()
        raise
    return handle


def select_jobs(names: list[str], repeats: int, only_ligands=None, only_legs=None) -> list[tuple[str, int, str]]:
    """(ligand, repeat, leg) of the jobs of a run, restricted to the given ligands and legs."""
    only_ligands, only_legs = list(only_ligands or []), list(only_legs or [])
    select_names(names, only_ligands, "--ligand")
    wrong = [leg for leg in only_legs if leg not in ("complex", "solvent")]
    if wrong:
        raise WorkflowError(f"--leg: {', '.join(wrong)} is neither complex nor solvent")
    return [(name, r, leg) for name in names if not only_ligands or name in only_ligands
            for r in range(repeats) for leg in ("complex", "solvent") if not only_legs or leg in only_legs]


def run(cfg: Config, reschedule: bool = False, log=None, only_ligands=None, only_legs=None) -> list[dict]:
    """Run the whole calculation for every ligand in the SDF. Safe to call again to resume.

    Called again in the same output directory, a leg goes on from where it stopped: an
    unfinished leg resumes, and a finished leg runs on if ``sampling.production_ns`` is now
    longer. With ``reschedule`` a leg starts anew with windows determined again; what it had is
    moved to ``previous_<n>/`` in its directory. ``only_ligands`` and ``only_legs`` restrict
    this to some legs; the binding free energies are then put together again with the results
    the other legs already have.
    """
    check_configuration(cfg)                     # before the output directory is made
    ligands = ligands_of_run(cfg, only_ligands)  # so are the names of the ligands
    # and what restraints.selection: interactions needs, of the ligands whose complex leg this run runs:
    # a ligand that is left out (--ligand), or of which only the solvent leg is run (--leg), needs no restraint
    selected = select_jobs([lig.name for lig in ligands], 1, only_ligands, only_legs)
    # Both legs need charge compensation. An unselected record in a mixed SDF never does.
    names = {name for name, _, _ in selected}
    automatic = AutoReport()
    cfg = _automatic_absolute(cfg, [lig for lig in ligands if lig.name in names], log=None, report=automatic)
    for ligand in ligands:
        if ligand.name in names:
            check_ligand(ligand, cfg)
    with_complex_leg = {name for name, _, leg in selected if leg == "complex"}
    check_interaction_inputs(cfg, [lig for lig in ligands if lig.name in with_complex_leg])
    receptor = check_protein_selectors(cfg) if with_complex_leg else None
    from cufep.solvent_reuse import ordinary_run

    out_dir = Path(cfg.output.dir)
    with ordinary_run(cfg, reschedule, only_ligands, only_legs) as only_legs:
        if receptor is not None or automatic.decisions:
            log = never_raising(log or _Log(out_dir / "cufep.log"))
            extra = {"protein": receptor} if receptor is not None else {}
            planned = (*prepare_protein_and_settings(cfg, cfg.system.protein, log, **extra), ligands)
            planned[1].decisions[:0] = automatic.decisions
            return _run(cfg, out_dir, reschedule, log, only_ligands, only_legs, ligands, planned=planned)
        return _run(cfg, out_dir, reschedule, log, only_ligands, only_legs, ligands)


def check_before_writing(resolved: Config, ligands, selected, out_dir: Path, reschedule: bool, log,
                         left_out: dict[str, str] | None = None, left_legs: dict | None = None) -> None:
    """Before anything is written or sampled, for all legs of a run (``selected``: (ligand, repeat, leg)): what the
    output directory holds must be usable under this configuration, and the finished legs that are not part of the
    run must be legs of the same calculation. A run that is refused here leaves the directory, and its record of the
    configuration that made its results, as they were. A benchmark set makes them for all its compounds before its
    first compound runs (:mod:`cufep.benchmarks.configs`). ``left_out``: the ligands left out before the run, as the
    run read them, else the record of the directory as it is; ``left_legs``: of those a stopped run of its own left,
    the legs it did not settle (:class:`cufep.workflow.NotRunRecord`)."""
    membrane = bool(resolved.membrane.enabled)
    lig_dirs = ligand_directories(out_dir, [lig.name for lig in ligands])
    to_run = {name for name, _, _ in selected}
    repeats = resolved.sampling.repeats
    try:
        # a ligand left out (the record of the units not run) combines none of the legs a run before left: they are
        # not held to this run (the prepared systems and what this run uses still are; review of 3a6c3ed: a solvent
        # leg at 298.15 K was refused because of a complex leg at 315 K that was never to be combined)
        left_out = units_not_run(out_dir) if left_out is None else left_out
        # a ligand a stopped run left with legs that this run settles is combined at its end, all its legs: those it
        # does not run are held to this run and analysed again as those of a ligand not left out (review of 8913d6d: a
        # complex leg at 315 K was combined with this run's solvent leg at 298.15 K)
        planned_here = {(name, int(r), leg) for name, r, leg in [*selected, *receptor_legs_of(resolved, selected)]}
        settled = {name for name, legs in (left_legs or {}).items()
                   if legs <= {(r, leg) for n, r, leg in planned_here if n == name}}
        left_out = {k: v for k, v in left_out.items() if k not in settled}
        # what the run is to write, from the output directory down, and all it holds (the directory of each ligand it
        # runs, its prepared systems, each repeat and leg it runs, those that confine the receptor among them, and the
        # legs of those ligands it analyses again: all but those of a ligand left out that it does not run): no link,
        # before anything is prepared or set aside (reviews of f73730c and 5c7d93b)
        ran = {(name, int(r), leg) for name, r, leg in [*selected, *receptor_legs_of(resolved, selected)]}
        again = {(name, r, leg) for name in to_run if name not in left_out
                 for r in range(repeats) for leg in legs_with_a_result(lig_dirs[name], r)}
        # and what each ligand that is combined reads (_links_read_in_a_unit): of a ligand it runs, every leg of its
        # repeats, but the legs of one left out as a whole that this run does not run (kept out, never read; review of
        # 098f16a: a link at such a leg refused the run of its other leg); of a ligand it does not run and that is not
        # left out and that the tables of the directory give a free energy, the repeats its stored result reads (review
        # of 098f16a: a link that the combination reads would replace its free energy in the tables with none; one it
        # does not read, at a note or a repeat outside its plan, is not looked at; one without a free energy is shown
        # without one, as before: review of 97b74b9)
        from cufep.receptor_cycle import LEGS as RECEPTOR_LEGS

        whole = {name for name in to_run if name in left_out and name not in (left_legs or {})}
        every = {(r, leg) for r in range(repeats) for leg in ("complex", "solvent", *RECEPTOR_LEGS)}
        units = [(lig_dirs[name], repeats,
                  every - {(r, leg) for n, r, leg in ran if n == name} if name in whole else ())
                 for name in sorted(to_run)]
        had = ligands_with_a_value(out_dir)
        for lig in ligands:
            if lig.name not in to_run and lig.name not in left_out and (had is None or lig.name in had):
                numbers = repeats_a_stored_result_reads(lig_dirs[lig.name])
                if numbers is not None:
                    units.append((lig_dirs[lig.name], numbers, ()))
        # (and the directory of the logs of the MPS daemon, which the run writes: the owner's review of 1e5f569)
        refuse_links_on_the_way(out_dir, [*(lig_dirs[name] / "prep" for name in sorted(to_run)),
                                          *(lig_dirs[name] / f"repeat_{r}" / leg
                                            for name, r, leg in sorted(ran | again)),
                                          out_dir / mps.LOG_DIR],
                                units=units, repeats=repeats)
        for lig in ligands:
            if lig.name not in to_run:
                continue
            mine = {(r, leg) for name, r, leg in selected if name == lig.name}
            info = check_prepared(resolved, lig, lig_dirs[lig.name], membrane, resolved.solvation.box_shape,
                                  lambda message: None)
            if lig.name not in left_out:
                check_partner_legs(lig_dirs[lig.name], lig.name, mine, repeats, resolved, info)
            check_before_a_run(resolved, lig, lig_dirs[lig.name], sorted({r for r, leg in mine if leg == "complex"}),
                               membrane, resolved.solvation.box_shape, reschedule)
            if info is not None:
                check_before_jobs(resolved, lig_dirs[lig.name], mine)
            for r, leg in sorted(mine):
                # a schedule the leg is to be given: also for a ligand that has no prepared systems yet
                check_given_schedule(resolved, lig_dirs[lig.name], leg, r, reschedule)
                # also for a ligand that has no prepared systems yet: a solvent leg started from the representative
                # frame of MD 0 needs its complex leg to have run that MD (review of 1c2ce58)
                check_solvent_start_of_the_representative_frame(resolved, lig_dirs[lig.name], leg, r, reschedule, info)
                if info is not None:
                    check_leg_reuse(resolved, lig_dirs[lig.name], leg, r, info, resolved.sampling.production(leg),
                                    reschedule, log)
    except Exception as exc:
        dump_config(resolved, out_dir / "resolved_config.refused.yaml")
        log(f"refused: {exc}")
        log("the configuration of this attempt is in resolved_config.refused.yaml; resolved_config.yaml and the "
            "results are unchanged")
        raise


def _run(cfg: Config, out_dir: Path, reschedule: bool, log, only_ligands=None, only_legs=None,
         ligands=None, part_of_set: str | None = None, planned=None) -> list[dict]:
    """:func:`_run_inside` ended by SIGTERM and SIGHUP as by Ctrl-C (a run of its own, :class:`EndsOnASignal`), so that
    what it leaves is settled as at every stop; a compound of a set, as the set ends."""
    if part_of_set is not None:
        return _run_inside(cfg, out_dir, reschedule, log, only_ligands, only_legs, ligands, part_of_set, planned)
    with EndsOnASignal():
        return _run_inside(cfg, out_dir, reschedule, log, only_ligands, only_legs, ligands, part_of_set, planned)


def _run_inside(cfg: Config, out_dir: Path, reschedule: bool, log, only_ligands=None, only_legs=None,
                ligands=None, part_of_set: str | None = None, planned=None) -> list[dict]:
    """The run inside the lock of its output directory. ``part_of_set``: the name of the compound when the run is
    one compound of a benchmark set (:mod:`cufep.benchmarks.configs`), whose process holds the lock and writes the
    records of the set (``resolved_config.yaml``, ``summary.json``, ``timing.json``): this run writes its timing to
    ``timing/<compound>.json`` and nothing of the set. ``planned``: (``cfg`` with its ``auto`` settings resolved, the
    report of them, the prepared protein, the ligands) as the process of the set made them once for all its compounds
    (:func:`plan`), so that a compound does not prepare the protein again between its preparation and its jobs."""
    log = never_raising(log or _Log(out_dir / "cufep.log"))   # (no decision depends on a line of the log)
    t_run = time.time()
    # the ligands left out before this run: those of the record of the units not run as the set found it, for a
    # compound of a set (which writes the compound there ahead of its run), else as this run finds it, read by the
    # checks before it writes; only these have the legs this run does not run kept out leg by leg (review of a75d8a3)
    left_out = left_out_by_the_set(planned)
    resolved, report, protein, ligands = planned if planned is not None else plan(cfg, log, ligands)
    selected = select_jobs([lig.name for lig in ligands], resolved.sampling.repeats, only_ligands, only_legs)
    partial = bool(only_ligands or only_legs)
    if partial:
        log("only " + ", ".join(sorted({f"{name}/{leg}" for name, _, leg in selected}))
            + " is run; the other legs keep the results they have")
    resolved.output.dir = out_dir
    for key, value, reason in report.decisions:
        log(f"auto: {key} = {value} ({reason})")
    for w in report.warnings:
        log(f"WARNING: {w}")
    membrane = bool(resolved.membrane.enabled)
    gpus = list(resolved.resources.gpus) if resolved.resources.gpus else [None]
    cfg_dict = resolved.model_dump(mode="json")

    lig_dirs = ligand_directories(out_dir, [lig.name for lig in ligands])
    to_run = {name for name, _, _ in selected}
    repeats = resolved.sampling.repeats
    confine = resolved.receptor_reorganization.mode != "off"
    if left_out is None:
        # as this run finds it under its lock, before it writes anything, and kept from here on: never read again to
        # decide what it writes (cufep.workflow.NotRunRecord; review of 098f16a)
        base = NotRunRecord.read(out_dir)
        left_out = dict(base.units)
    else:
        base = NotRunRecord(left_out)
    check_before_writing(resolved, ligands, selected, out_dir, reschedule, log, left_out=left_out,
                         left_legs=base.legs)
    if part_of_set is None:
        from cufep.analysis.populations import record_experiment
        from cufep.solvent_reuse import record_inputs

        record_inputs(out_dir, resolved)
        resolved = record_experiment(out_dir, resolved, lig_dirs)
        write_run_record(out_dir, resolved, report, protein, log)
    apo_sizes: dict[str, object] = {}
    for lig in ligands:
        if lig.name in to_run:
            prepare_ligand(resolved, lig, protein, lig_dirs[lig.name], membrane, resolved.solvation.box_shape, log)
            if confine:
                # the receptor without the ligand, for the leg that confines it there (cufep.receptor_cycle); its size,
                # as prepared, gives the jobs that confine it their share of the GPUs (review of 14d4095)
                info = prepare_apo(resolved, lig, protein, lig_dirs[lig.name], membrane, resolved.solvation.box_shape,
                                   log)
                apo_sizes[lig.name] = (info or {}).get("n_atoms") if isinstance(info, dict) else None
            check_before_jobs(resolved, lig_dirs[lig.name],             # before any job starts
                              {(r, leg) for name, r, leg in selected if name == lig.name})

    t_prepared = time.time()
    sizes = {name: prepared_record(lig_dirs[name]) for name in to_run}
    # (a size that is not recorded as a number of atoms is no small system: cufep.scheduler.oversubscription_for;
    # reviews of 4b61933 and 14d4095)
    jobs = [LegJob(ligand=name, leg=leg, repeat=r, lig_dir=str(lig_dirs[name]), devices=[], config=cfg_dict,
                   production_ns=resolved.sampling.production(leg), reschedule=reschedule,
                   n_atoms=atom_count(sizes[name].get(f"n_atoms_{leg}")))
            for name, r, leg in selected]
    log(f"{len(jobs)} job(s): {len(ligands)} ligand(s) x 2 legs x {repeats} repeat(s); per lambda window "
        f"{resolved.sampling.equilibration('complex'):g} ns equilibration and "
        f"{resolved.sampling.production('complex'):g} ns production (complex leg)")
    # what this run is to run: its legs, and the legs that confine the receptor of every repeat whose complex leg it
    # runs (receptor_reorganization.mode: confine_release; their batch comes after the complex legs, which make the
    # restraint they switch on, cufep.receptor_cycle). What of it did not end well is settled as each batch returns,
    # before anything that may fail (review of 499b243); a batch that does not return is settled from the records of
    # each of its legs (review of 4b61933: the legs that had finished in it were recorded as not run)
    planned = [*selected, *receptor_legs_of(resolved, selected)]
    # (a ligand a stopped run left with legs that this run settles: all its legs are analysed again and combined at the
    # end, as those of a ligand not left out; review of 8913d6d)
    settled_here = {name for name, legs in base.legs.items()
                    if legs <= {(int(r), leg) for n, r, leg in planned if n == name}}
    batches: list[tuple[list, list]] = []
    current: list = []                 # the batch being run, until it returns or is settled
    recorded: set = set()              # the legs not run that are recorded so beside them
    recorded_all = False               # all the batches left is recorded (the record at the root written after them)
    kept_out = False                   # (the legs of a left-out ligand that this run does not run are kept out)
    # (of the ligands left out as a whole before that it runs: those whose legs it did not run it keeps out, released,
    # and those it could not, kept in; a stop after that is settled with them: an independent review of 830e8ff)
    kept_in: dict[str, str] = {}
    released: set[str] = set()

    def not_ended_well() -> list[tuple[str, int, str, str]]:
        return legs_that_did_not_end_well(planned, [j for js, _ in batches for j in js],
                                          [r for _, rs in batches for r in rs])

    def run_batch(batch: list) -> tuple[list, object, bool]:
        current[:] = list(batch)
        try:
            out = execute_jobs(batch, gpus, resolved.resources.oversubscription_factor, log, out_dir)
        except RootRecordError as exc:
            # the record at the root stops the run: the jobs of the batch the scheduler decided before it count as a
            # batch that returned, the others are the batch being run (review of f73730c)
            decided, current[:] = split_at_a_stop(exc, batch)
            batches.append(decided)
            raise
        except BaseException as exc:
            # the jobs the scheduler decided before it was stopped (an interrupt) or failed count as a batch that
            # returned, and only the others are read from the records of their start (review of 97b74b9: a Ctrl-C
            # read again the legs that had ended well, and a read that failed set their results aside)
            decided, undecided = split_at_a_stop(exc, batch)
            batches.append(decided)
            batches.append((undecided, [ended_unseen(job, f"its batch did not return ({type(exc).__name__}: {exc})",
                                                     log) for job in undecided]))
            current.clear()
            raise
        batches.append((list(batch), list(out[0])))
        current.clear()
        return out

    if part_of_set is None:
        # the ligands this run changes are written in the record of the units not run ahead of its first job, with the
        # legs it is to change, and taken out as the run settles them: a run stopped anywhere in between leaves them
        # not run with the legs it did not settle, also where no record can be read or written then; one that cannot be
        # written leaves the record as it was and stops the run before any leg changes (reviews of 97b74b9 and 098f16a;
        # a set writes its compound there ahead of its run, cufep.benchmarks.configs)
        begin_not_run_record(out_dir, base, base.ahead(planned), log)
    try:
        results, monitor, mps_used = run_batch(jobs)
        confining = receptor_jobs(resolved, selected, lig_dirs, cfg_dict, reschedule, apo_sizes=apo_sizes)
        if confining:
            log(f"{len(confining)} job(s) that confine the receptor, with and without the ligand: "
                f"{resolved.receptor_reorganization.windows} lambda windows each")
            more, _monitor, more_mps = run_batch(confining)
            results, jobs, mps_used = results + more, jobs + confining, mps_used or more_mps
        # the legs this command was to run, the legs that confine the receptor among them
        ran = list(planned)
        failed_now: dict[str, list[str]] = {}
        # the legs of this run that did not end well, by ligand: failed whatever their directories hold (an earlier
        # result their process could not set aside is not combined; review of 7703a82), and those it did not run are
        # recorded so beside them (review of 499b243)
        failed_ids: dict[str, dict] = {}
        unrecorded: dict = {}
        # (a ligand none of whose legs began keeps what it has: nothing is written in its legs; review of 098f16a, an
        # independent review of 830e8ff)
        begun = {str(job.name) for js, rs in batches for job, result in zip(js, rs) if not result.get("not_begun")}
        for name, r, leg, why in not_ended_well():
            failed_now.setdefault(name, []).append(f"{leg} leg" + (f" of repeat {r}" if repeats > 1 else ""))
            failed_ids.setdefault(name, {})[(int(r), leg)] = why
            if why.startswith("not run in this run") and name in begun:
                err = record_not_run(lig_dirs[name], r, leg, why, log)
                if err is not None:
                    unrecorded[Path(lig_dirs[name]) / f"repeat_{int(r)}" / leg] = err
                else:
                    recorded.add((name, int(r), leg))
            log(f"FAILED {name}/r{r}/{leg}: {why}")
        # the failures that no record under their ligand could hold go to the root of the directory, and the legs that
        # ended well in this run leave it (review of 14d4095)
        record_exclusions_at_root(out_dir, {**unrecorded, **without_records(batches)}, ended_well(batches), log)
        recorded_all = True
        # a run of some legs only leaves the timing of the whole run in place; a compound of a set leaves its own
        write_timing(out_dir, jobs, t_run, t_prepared, monitor, mps_used, log,
                     file_name=(f"timing/{part_of_set}.json" if part_of_set is not None
                                else "timing_rerun.json" if partial else "timing.json"))

        # legs of the ligands of this run that this run did not sample keep the result of an earlier run:
        # where that is of another analysis (version of the method, settings), it is made again from the
        # samples. Ligands that are not part of this run (--ligand) are not touched at all: they keep the
        # result they have, combined with the repeats and the settings of the run that made it (review of
        # PR 1: a run of one ligand with one repeat recombined another ligand of three repeats as one)
        # A ligand left out (the record of the units not run, before this run) has only the legs this run ran made
        # again: the others stay out, and nothing of them is written (review of d32b816: a leg of it this run did not
        # run, a link to another place, had its result replaced there)
        for lig in ligands:
            if lig.name not in to_run:
                continue
            ran_here = {(r, leg) for n, r, leg in planned if n == lig.name}
            for r in range(repeats):
                for leg in legs_with_a_result(lig_dirs[lig.name], r):
                    if lig.name in left_out and lig.name not in settled_here and (r, leg) not in ran_here:
                        continue
                    refresh_leg_result(lig_dirs[lig.name] / f"repeat_{r}" / leg, resolved, log)
        # a ligand a run of the set did not run and this run did not run either gives no result (the record of the
        # directory, carried until a run runs it; review of d78e2a8: its earlier result came back in a run of another)
        # (a compound of a set: the set carries the compounds that did not run, as it combines them)
        # a ligand of that record that this run runs leaves it (a compound of a set: as the set combines it), and each
        # leg of its directory that this run does not run keeps the exclusion, recorded beside it (review of 14d4095: a
        # run of one repeat or one leg took it out, and its other repeats of a run before were combined with the new)
        # one whose legs cannot all be looked at stays in that record as a whole (review of 537b7a5); a ligand that was
        # not left out before this run (one a set wrote there ahead of its run) has nothing kept out (review of a75d8a3)
        # a ligand that a run of its own stopped before left with the legs it did not settle keeps no leg out: it leaves
        # the record where this run settled them, and its other legs keep what they have (review of 098f16a: a run of
        # the legs the stopped run had been given did not bring the ligand back)
        for name, why in left_out.items():
            if name in to_run and name not in base.legs:
                unrecorded = keep_out_the_legs_not_run(lig_dirs[name], {(r, leg) for n, r, leg in planned if n == name},
                                                       why, log, planned=repeats)
                if unrecorded is None:
                    kept_in[name] = why
                else:
                    record_exclusions_at_root(out_dir, unrecorded, [], log)
                    released.add(name)
        if kept_in and part_of_set is not None:
            # (the set keeps it in its record as it combines the compounds: cufep.benchmarks.configs)
            error = WorkflowError(f"the legs of {', '.join(kept_in)} could not all be looked at: it stays not run")
            error.kept_not_run = kept_in
            raise error
        not_run = (keep_record_of_units(out_dir, base.after(planned, batches, recorded=recorded, kept=kept_in,
                                                            released=released, at_root=True), log).units
                   if part_of_set is None else {})
        kept_out = True                 # (after the record is written: a stop before it settles it; review of 830e8ff)

        def legs_ran_that_failed(name: str) -> list[list]:
            # the legs of this run of a ligand that stays left out: those that failed, and those that gave no free
            # energy (the check of a combination), decide how the run ends, without a combined value (review of
            # 7d6831a: such a leg ended the run with 0)
            ids = set(failed_ids.get(name, {}))
            for n, r, leg in planned:
                if n == name and (r, leg) not in ids:
                    state, data = leg_state(lig_dirs[name] / f"repeat_{r}" / leg)
                    if state != "finished" or leg_gives_no_free_energy(leg, data):
                        ids.add((r, leg))
                    elif leg.startswith("receptor_"):
                        # (and by the restraint of the complex leg of its repeat: review of 3a6c3ed)
                        c_state, c_data = leg_state(lig_dirs[name] / f"repeat_{r}" / "complex")
                        wanted = c_data.get("receptor_restraint_sha256") if c_state == "finished" else None
                        if wanted is not None and receptor_leg_problem(data, wanted) is not None:
                            ids.add((r, leg))
            return sorted([int(r), leg] for r, leg in ids)

        def not_of_this_run(name: str) -> dict:
            # a ligand this run does not run, as its legs give it; one whose directory is a link (or no directory, or
            # cannot be looked at) gives nothing: what it holds is not its own (review of 5c7d93b)
            # (in the repeats its stored result reads: review of 098f16a)
            problem = unit_directory_problem(out_dir, lig_dirs[name], repeats_a_stored_result_reads(lig_dirs[name]))
            if problem is not None:
                return {"ligand": name, "units": "kcal/mol", "n_repeats": 0, "not_part_of_this_run": True,
                        "repeats_planned": 0, "warnings": [f"not part of this run; {problem}"], "not_combined": problem}
            return stored_ligand_result(lig_dirs[name], name)

        summary = [combine_ligand(lig_dirs[lig.name], lig.name, repeats, resolved, failed_now=failed_ids.get(lig.name))
                   if lig.name in to_run and lig.name not in not_run
                   else {"ligand": lig.name, "n_repeats": 0, "warnings": [],
                         "not_part_of_this_run": lig.name not in to_run, "not_run_reason": not_run[lig.name],
                         "failed_legs": [f"not run in this run: {not_run[lig.name]}"],
                         "failed_leg_ids": legs_ran_that_failed(lig.name) if lig.name in to_run else []}
                   if lig.name in not_run
                   else not_of_this_run(lig.name) for lig in ligands]
        for s in summary:
            # legs that this run was to do and that failed; the command ends with an error because of them
            s["failed_in_this_run"] = failed_now.get(s["ligand"], [])
            # the legs this command ran, which decide how it ends (failed_legs)
            s["selected_legs"] = sorted([r, leg] for name, r, leg in ran if name == s["ligand"])
            # a ligand that is not part of this run keeps the repeats of the run that combined it
            s["n_repeats_planned"] = repeats if s["ligand"] in to_run else int(s.get("repeats_planned") or 0)
        if part_of_set is None:
            use_tags = resolved.system.use_sdf_experiment and not resolved.analysis.state_populations
            record = None
            if resolved.analysis.state_populations:
                from cufep.analysis.populations import absolute_compounds, compound_lines

                record = absolute_compounds(out_dir, resolved, ligands, summary)
            write_summary(out_dir, summary, ligands, use_sdf_experiment=use_tags, compounds=record,
                          experiment=resolved.system.experiment)
            if record is not None:
                for line in compound_lines(record):
                    log(line)
        for lig in ligands:
            # (a ligand that stays left out gets no figure; of one left out before, a leg this run did not run gets
            # none; nothing is written or removed through a link: review of 3a6c3ed)
            if lig.name not in to_run or lig.name in not_run:
                continue
            ran_here = {(r, leg) for n, r, leg in planned if n == lig.name}
            for r in range(repeats):
                repeat_dir = lig_dirs[lig.name] / f"repeat_{r}"
                try:
                    # (looked at as every record, without following a link: one that cannot be told is no directory;
                    # review of 97b74b9)
                    if _kind_of(repeat_dir) != "directory":
                        continue
                    plot_repeat(repeat_dir)
                    # what a restraint chosen from interactions rests on (no figure for another selection)
                    if _kind_of(repeat_dir / "complex") == "directory" and (
                            lig.name not in left_out or lig.name in settled_here or (r, "complex") in ran_here):
                        plot_interactions(repeat_dir / "complex")
                except Exception as exc:  # noqa: BLE001  a figure never fails a run
                    log(f"WARNING: no analysis figure for {lig.name}, repeat {r}: {type(exc).__name__}: {exc}")
        for s in summary:
            log(result_line(s))
            for w in s.get("warnings", []):
                log(f"  warning: {w}")
        return summary
    except RootRecordError:
        # the record at the root stops the run: nothing more of it is settled, combined or written. Its ligands are in
        # the record of the units not run, written ahead of its first job; where what its batches left is not all
        # recorded yet, those whose legs it began to change and did not settle stay there, and the others are taken
        # out (a compound of a set: the set has it there ahead of its run); where that cannot be written, all stay
        # (reviews of a75d8a3 and 97b74b9: the complex leg of this run was combined with the solvent leg of a run
        # before)
        if part_of_set is None and not kept_out:
            _settle_the_record(out_dir, base.after(planned, batches, current, recorded, kept=kept_in, released=released,
                                                   at_root=recorded_all), log)
        raise
    except BaseException as exc:
        # what raises once the jobs have ended is no unit that did not run (cufep.benchmarks.configs: an
        # independent review of 4bdb3df: a compound whose timing could not be written was taken as not run), and the
        # legs of the run that did not end well go with it, settled before (review of 499b243)
        exc.jobs_ended = True
        # whether the legs of a left-out ligand that this run did not run were kept out before it raised: a set takes
        # the compound out of its record only then (an independent review of 7963da0)
        exc.kept_out = kept_out
        exc.failed_legs, kept = _failed_lines(not_ended_well(), lig_dirs, log, out_dir, batches, part_of_set,
                                              recorded)
        # (the ligands whose failure no record could hold stay out as not run: review of 7d6831a)
        exc.kept_not_run = {**(getattr(exc, "kept_not_run", None) or {}), **kept}
        if part_of_set is not None:
            # a set keeps a ligand whose legs this run began and did not settle not run, with those legs (review of
            # 8913d6d: a set stopped between the legs of a unit combined the leg of this run with one of a run before)
            stopped = NotRunRecord().after(planned, batches, recorded=recorded, at_root=not kept)
            exc.kept_not_run = {**stopped.units, **exc.kept_not_run}
            exc.kept_legs = {**(getattr(exc, "kept_legs", None) or {}), **stopped.legs}
        if part_of_set is None and not kept_out:
            # the ligands of the run leave the record it wrote ahead of its first job where it settled them; those it
            # began to change keep the legs it did not settle, those it had not begun keep what they had, and those
            # whose failure no record could hold are kept as a whole (reviews of 97b74b9 and 098f16a)
            _settle_the_record(out_dir, base.after(planned, batches, recorded=recorded,
                                                   kept={**kept_in, **exc.kept_not_run}, released=released,
                                                   at_root=not kept), log)
        raise


def _settle_the_record(out_dir: Path, record: NotRunRecord, log) -> None:
    """The record of the units not run of a run of its own as a run that raises leaves it (``record``, from the record
    as the run read it under its lock: cufep.workflow.NotRunRecord.after). What fails of it is told to ``log``: the run
    raises already, and the record holds every unit of the run as it was written ahead of its first job."""
    try:
        keep_record_of_units(out_dir, record, log)
    except Exception as exc:  # noqa: BLE001  (the run raises already)
        log(f"the record of the units not run could not be written ({type(exc).__name__}: {exc}): every unit of the "
            "run stays not run")


def execute_jobs(jobs: list, gpus: list, factor, log, out_dir: Path) -> tuple[list, object, bool]:
    """Run the jobs on the GPUs, with cuFEP's MPS daemon where several workers share a GPU and a monitor of the
    GPUs: (results, monitor, whether MPS was used). One function for `cufep run` and `cufep rbfe run`. The logs of
    the daemon are kept in the output directory of the run (:data:`cufep.mps.LOG_DIR`)."""
    real_gpus = [g for g in gpus if g is not None]
    monitor = GpuMonitor(real_gpus)              # maps the run's devices to nvidia-smi's before MPS starts
    daemon = mps.start(log, out_dir) if real_gpus and factor != 1 else None
    monitor.start()
    results = None
    try:
        results = run_jobs(jobs, gpus, log, oversubscription=factor, mps=daemon is not None)
    finally:
        try:
            try:
                monitor.stop()
            finally:
                if daemon is not None:
                    daemon.stop()
        except BaseException as exc:
            if results is None:
                # the scheduler raises already: what it raises goes on, with what it decided of the jobs
                never_raising(log)(f"the monitor of the GPUs or the MPS daemon could not be stopped "
                                   f"({type(exc).__name__}: {exc})")
            else:
                # the jobs returned: their results go with what stops the run, and are not read again (review of
                # 97b74b9)
                settled_with(exc, list(zip(jobs, results)))
                raise
    return results, monitor, daemon is not None


def result_line(s: dict) -> str:
    """The line of the log that gives a ligand's binding free energy and everything its result
    says about its legs (:data:`cufep.benchmarks.runner.LEG_FLAGS`)."""
    flags = flags_of(s)
    warnings = f"; {len(s['warnings'])} warning(s):" if s.get("warnings") else ""
    if "dg_bind" not in s:
        return (f"RESULT {s['ligand']}: no binding free energy" + "".join(f"; {flag}" for flag in flags)
                + ("" if flags else "; no complete repeat") + warnings)
    if s.get("dg_bind_std") is not None:
        err = f" ± {s['dg_bind_std']:.2f} kcal/mol (standard deviation over {s['n_repeats']} repeats)"
    elif s.get("dg_bind_error") is not None:
        # of the one calculation: from time blocks of its two legs, or MBAR's own where a leg is
        # too short for blocks (that leg carries a note)
        how = "standard error from time blocks" if s.get("dg_bind_error_from_time_blocks") else "standard error"
        err = f" ± {s['dg_bind_error']:.2f} kcal/mol ({how}, 1 repeat)"
    elif s.get("dg_bind_mbar_error") is not None:  # a result of before the standard error from time blocks
        err = f" ± {s['dg_bind_mbar_error']:.2f} kcal/mol (MBAR uncertainty, 1 repeat)"
    else:
        err = " (no standard error)"
    # a pair of neighbouring windows without overlap leaves the free energy undefined, whatever the
    # standard error says; say so next to the number
    lowest = [v for v in (s.get("min_overlap"), s.get("min_overlap_used")) if v is not None]
    if s.get("not_reliable") and lowest:
        flags = [f"{flag} (neighbouring lambda windows overlap by only {min(lowest):.3f})"
                 if flag.startswith("NOT RELIABLE") else flag for flag in flags]
    return (
        f"RESULT {s['ligand']}: dG_bind = {s['dg_bind']:.2f}{err}" + "".join(f"; {flag}" for flag in flags) + warnings
    )


def write_run_record(out_dir: Path, resolved: Config, report, protein, log=print) -> None:
    """Write the configuration of this run (``resolved_config.yaml``), the report of the automatic
    choices and the prepared protein, after the run has been found usable for the directory.

    If the directory holds the configuration of an earlier run that differs in more than the
    resources and the output directory, that file is kept as ``resolved_config.previous_<n>.yaml``:
    results of the earlier run may still be there (legs this run does not sample). A setting that
    was added after the earlier record was written is read in it with the value that gives what
    the version without it did (``SETTINGS_ADDED``): the same YAML run again by a later version
    is then the same calculation (reviews of dd075d6 and 3897311: it was said to differ by
    ``alchemy.softcore_b``, ``alchemy.annihilate_electrostatics`` and
    ``analysis.detect_equilibration`` at their defaults). A setting the earlier record lacks and
    that is not in that table is a difference: its default now need not be what the earlier
    version did (``lambda_schedule.adaptive.start_configurations``: a leg of an earlier version
    started its windows by the number of workers it had).
    """
    path = out_dir / "resolved_config.yaml"
    new = resolved.model_dump(mode="json")
    earlier = read_settings(path) if path.exists() else None

    def calculation(data: dict) -> dict:
        # which ligands of the SDF a run runs (system.ligand_names) is no more a part of the calculation than
        # --ligand is: the files of a benchmark run its ligands one at a time into one directory
        # (cufep.benchmarks.configs)
        out = {key: value for key, value in data.items() if key not in ("resources", "output")}
        if isinstance(out.get("system"), dict):
            out["system"] = {key: value for key, value in out["system"].items() if key != "ligand_names"}
        return out

    if earlier is not None:
        earlier = dict(earlier, **{section: {**added, **earlier[section]} for section, added in SETTINGS_ADDED.items()
                                   if isinstance(earlier.get(section), dict)})
    if earlier is not None and "receptor_reorganization" not in earlier \
            and new["receptor_reorganization"]["mode"] == "off":
        # a section that was added later: off is what every version without it did, and nothing else of it acts
        earlier = dict(earlier, receptor_reorganization=new["receptor_reorganization"])
    if earlier is not None and settings_differences(calculation(earlier), calculation(new)):
        n = 1
        while (out_dir / f"resolved_config.previous_{n}.yaml").exists():
            n += 1
        path.replace(out_dir / f"resolved_config.previous_{n}.yaml")
        log(f"the configuration differs from the one of the earlier run in this directory, which is kept as "
            f"resolved_config.previous_{n}.yaml")
    dump_config(resolved, path)
    (out_dir / "resolved_config.refused.yaml").unlink(missing_ok=True)
    publish_text(out_dir / "auto_report.md", report.to_markdown())
    protein.write_pdb(out_dir / "protein_prepared.pdb")


def _failed_lines(legs, lig_dirs: dict, log, out_dir: Path, batches, part_of_set,
                  recorded: set | None = None) -> tuple[list, dict[str, str]]:
    """The legs that did not end well (:func:`cufep.workflow.legs_that_did_not_end_well`) as the lines of a run that
    name their legs (:class:`cufep.workflow.FailedLeg`), those not run of a ligand whose legs the run began recorded so
    beside them (added to ``recorded``; a ligand none of whose legs began keeps what it has: review of 098f16a), and
    those that no record under their ligand could hold at the root of the directory; for a run that raises after its
    jobs (cufep.benchmarks.configs). Where that record cannot be written either, the ligands of those legs are returned
    (ligand -> why) to be kept in the record of the units not run (the set does, as it combines its compounds; a run
    of its own, as it settles its record), and where that cannot be written either, no table is made (review of
    7d6831a: a failure no record could hold came back in a later analysis)."""
    from cufep.workflow import (
        FailedLeg,
        ended_well,
        record_exclusions_at_root,
        record_not_run,
        without_records,
    )

    begun = {str(job.name) for jobs, results in batches for job, result in zip(jobs, results)
             if not result.get("not_begun")}
    lines, unrecorded, owners = [], {}, {}
    for name, repeat, leg, why in legs:
        if why.startswith("not run in this run") and name in lig_dirs and name in begun:
            err = record_not_run(lig_dirs[name], repeat, leg, why, log)
            if err is not None:
                unrecorded[Path(lig_dirs[name]) / f"repeat_{int(repeat)}" / leg] = err
                owners[name] = err["error"]
            elif recorded is not None:
                recorded.add((name, int(repeat), leg))
        lines.append(FailedLeg(f"{name}: {leg} leg of repeat {repeat}: {why[:300]}", name, repeat, leg))
    for leg_dir, err in without_records(batches).items():
        owners[str(err.get("ligand") or leg_dir.parents[1].name)] = str(err.get("error"))
    try:
        record_exclusions_at_root(out_dir, {**unrecorded, **without_records(batches)}, ended_well(batches), log)
        return lines, {}
    except Exception as exc:  # noqa: BLE001  (the run raises already; the lines name the legs for the set)
        log(f"the record of the failures at the root could not be written ({type(exc).__name__}: {exc})")
    return lines, {name: f"a failure of one of its legs could not be recorded: {why}"[:300]
                   for name, why in owners.items()}


def failed_legs(summary: list[dict]) -> list[str]:
    """Why the command ends with an error, as "ligand: ..." (empty if it does not): every leg this
    command ran that failed or has no free energy, and every ligand of such a leg whose legs were
    made under different conditions. What other ligands or other legs gave does not decide it
    (review of PR 1: a leg of this run without a free energy ended with 0 because another ligand
    had a result, and a solvent leg run alone in a new directory ended with 1 because its complex
    leg was not there yet). One rule for `cufep run` and `cufep benchmark run`."""
    from cufep.workflow import FailedLeg

    out = []
    for s in summary:
        ran = {(int(r), leg) for r, leg in s.get("selected_legs", [])}
        if not ran:
            continue
        failed = [(int(r), leg) for r, leg in s.get("failed_leg_ids", [])]
        for r, leg in sorted(set(failed) & ran):
            # a line that names its leg: a set of compounds combines the ligand without it (review of 7703a82)
            out.append(FailedLeg(f"{s['ligand']}: {leg} leg" + (f" of repeat {r}" if s.get("n_repeats_planned", 1) > 1
                                                                 else "") + " failed or has no free energy",
                                 s["ligand"], r, leg))
        if s.get("inconsistent_legs"):
            out.append(f"{s['ligand']}: legs made under different conditions ({'; '.join(s['inconsistent_legs'])})")
    return out


def waiting_for_partner(summary: list[dict]) -> list[str]:
    """Ligands whose legs of this command all have a result but no binding free energy yet, because a
    leg that this command did not run is not there: not an error, a note."""
    out = []
    for s in summary:
        ran = {(int(r), leg) for r, leg in s.get("selected_legs", [])}
        failed = {(int(r), leg) for r, leg in s.get("failed_leg_ids", [])}
        # (a ligand left out as not run waits for no other leg: review of 7d6831a)
        if ran and not (ran & failed) and s.get("dg_bind") is None and not s.get("inconsistent_legs") \
                and not s.get("not_run_reason"):
            missing = sorted({leg for leg in ("complex", "solvent")} - {leg for _r, leg in ran})
            out.append(f"{s['ligand']}: the legs of this run have a result; the binding free energy needs the "
                       f"{' and '.join(missing) or 'other'} leg as well")
    return out


def write_summary(out_dir: Path, summary: list[dict], ligands, *, use_sdf_experiment=True, compounds=None,
                  experiment=None) -> None:
    from cufep.analysis.populations import read_experiment, write_compounds

    refuse_tables_that_lose_ligands(out_dir, summary)      # (before the first file is replaced: review of 830e8ff)
    exp = read_experiment(experiment, [lig.name for lig in ligands]) if experiment is not None else {}
    for lig in ligands if use_sdf_experiment and experiment is None else ():
        for key in ("r_exp_dg", "exp_dg", "dG_exp"):
            if key in lig.properties:
                try:
                    exp[lig.name] = float(lig.properties[key])
                except ValueError:
                    pass
    def table(fh) -> None:
        w = csv.writer(fh)
        # one column for each thing a ligand's result can say about its legs (LEG_FLAGS)
        w.writerow(["ligand", "dg_bind_kcal_mol", "std_over_repeats", "standard_error", "mbar_error", "n_repeats",
                    "exp_dg_kcal_mol",
                    "lowest_overlap", "lowest_overlap_of_the_samples_used"] + [key for key, _name in LEG_FLAGS]
                   + ["warnings"])
        for s in summary:
            w.writerow([s["ligand"], _fmt(s.get("dg_bind")), _fmt(s.get("dg_bind_std")), _fmt(s.get("dg_bind_error")),
                        _fmt(s.get("dg_bind_mbar_error")), s.get("n_repeats", 0), _fmt(exp.get(s["ligand"])),
                        _fmt(s.get("min_overlap")), _fmt(s.get("min_overlap_used"))]
                       + ["; ".join(str(item) for item in s.get(key) or []) for key, _name in LEG_FLAGS]
                       + [len(s.get("warnings", []))])

    publish_with(out_dir / "summary.csv", table, newline="")
    publish_text(out_dir / "summary.json", jsonio.dumps(summary, indent=1))
    write_compounds(out_dir, compounds)


def write_timing(out_dir: Path, jobs, t_run: float, t_prepared: float, monitor, mps_used: bool, log,
                 file_name: str = "timing.json") -> None:
    """Where the time went: per phase and per job, and how busy the GPUs were (``file_name``). A record of where the
    time went and nothing more: one that cannot be made is told to ``log`` and fails no run (the test policy: timing
    decides nothing; an independent review of 4bdb3df: one write that failed made a finished compound not run)."""
    # (whatever it raises: review of 4b61933, a timing of a leg with no phases raised an AttributeError past it)
    as_diagnostic(lambda: _write_timing(out_dir, jobs, t_run, t_prepared, monitor, mps_used, log, file_name),
                  "timing", log)


def _write_timing(out_dir: Path, jobs, t_run: float, t_prepared: float, monitor, mps_used: bool, log,
                  file_name: str) -> None:
    # (nothing written through a link: review of 5c7d93b, a link of timing/ had a file where it led written over; what
    # fails of it is a line of the log: write_timing)
    refuse_links_on_the_way(out_dir, [(out_dir / file_name).parent], inside=False)
    (out_dir / file_name).parent.mkdir(parents=True, exist_ok=True)     # (timing/ of a compound of a set)
    legs, tags = [], []
    for job in jobs:
        f = job.leg_dir / "timing.json"
        if f.exists():
            legs.append(json.loads(f.read_text()))
            tags.append(job.tag)                 # what the leg is of, whatever its kind of job
    now = time.time()
    phases: dict[str, float] = {}
    for leg in legs:
        for name, seconds in leg["phases"].items():
            phases[name] = phases.get(name, 0.0) + seconds
    # GPU utilization over the periods in which at least one job was sampling
    intervals = [(leg["finished"] - leg["phases"].get("analysis", 0.0) - leg["phases"].get("sampling", 0.0),
                  leg["finished"] - leg["phases"].get("analysis", 0.0)) for leg in legs if "finished" in leg]
    data = {"wall_seconds": now - t_run, "preparation_seconds": t_prepared - t_run,
            "jobs_seconds": now - t_prepared, "mps": mps_used, "gpus": list(monitor.gpus),
            "gpu_utilization_percent": {"whole_run": monitor.mean(), "while_sampling": monitor.mean_over(intervals)},
            "phase_seconds_summed_over_jobs": phases, "jobs": legs}
    publish_text(out_dir / file_name, json.dumps(data, indent=1))
    log(
        f"timing: {data['wall_seconds'] / 60:.1f} min in total; "
        f"preparation {data['preparation_seconds'] / 60:.1f} min; "
        + "; ".join(f"{name} {seconds / 60:.1f} min" for name, seconds in phases.items())
        + " (summed over jobs)"
    )
    util = data["gpu_utilization_percent"]["while_sampling"]
    if util and all(v is not None for v in util.values()):
        log("timing: GPU utilization while sampling: " + ", ".join(f"GPU {g} {v:.0f}%" for g, v in util.items()))
    for tag, leg in zip(tags, legs):
        smp = leg.get("sampling")
        if smp and smp.get("iterations"):
            busy = smp.get("worker_busy_fraction")
            log(f"timing: {tag}: {smp['lambda_windows']} lambda windows, "
                f"{smp['seconds_per_iteration']:.3f} s per iteration, workers busy "
                f"{100 * busy:.0f}%" if busy is not None else "")


def _fmt(x) -> str:
    return "" if x is None else f"{x:.3f}"


__all__ = ["plan", "run", "failed_legs", "waiting_for_partner", "KCAL"]


def ligands_with_a_value(out_dir: Path) -> set[str] | None:
    """The ligands that the tables of a directory give a binding free energy: ``summary.json`` and ``summary.csv`` as a
    run writes them, one after the other (a stop between the two leaves them of two runs, and one may be gone: review
    of 8913d6d, a free energy that the table held and the summary did not was lost), each read as every record is,
    absent only where three looks find none, read again a second apart while it is there and cannot be read; the
    ligands of either. None where one is there and cannot be read, or is no table (then every ligand is taken to have
    one: an independent review of 830e8ff, one failed read let a link take a ligand out of the tables). A run refuses,
    before it writes anything, a link in what the combination of such a ligand reads that the run does not run, and
    the writer of the tables refuses to write them without it (review of 098f16a)."""
    import csv
    import io
    import json

    from cufep.workflow import READ_ATTEMPTS, _kind_of

    def text_of(name: str) -> str | None:
        path = Path(out_dir) / name
        kind = _kind_of(path)
        if kind == "absent":
            return ""
        if kind != "file":
            return None
        for attempt in range(READ_ATTEMPTS):
            try:
                return path.read_text()
            except (OSError, ValueError):
                if attempt == READ_ATTEMPTS - 1:
                    return None
                time.sleep(1.0)
        return None

    found: set[str] = set()
    text = text_of("summary.json")
    if text is None:
        return None
    if text:
        try:
            rows = json.loads(text)
        except ValueError:
            return None
        if not isinstance(rows, list):
            return None
        found |= {str(row["ligand"]) for row in rows if isinstance(row, dict) and "ligand" in row
                  and row.get("dg_bind") is not None}
    text = text_of("summary.csv")
    if text is None:
        return None
    if text:
        try:
            found |= {row["ligand"] for row in csv.DictReader(io.StringIO(text))
                      if row.get("ligand") and (row.get("dg_bind_kcal_mol") or "").strip()}
        except (csv.Error, KeyError):
            return None
    return found


def refuse_tables_that_lose_ligands(out_dir: Path, summary: list[dict]) -> None:
    """The guard of every writer of the tables of an ABFE run (a run, a set): a ligand that the summary of the directory
    gives a binding free energy (:func:`ligands_with_a_value`; every one, where it cannot be read), and that the new
    summary cannot give because what its combination reads is a link or cannot be looked at (``not_combined``), is no
    reason to write the tables again without it: nothing is written, and the tables stay as they are (an independent
    review of 830e8ff; :func:`cufep.rbfe.run.refuse_tables_that_lose_edges` for a relative run)."""
    had = ligands_with_a_value(out_dir)
    lost = [(s["ligand"], s["not_combined"]) for s in summary
            if s.get("not_combined") and (had is None or s["ligand"] in had)]
    if lost:
        shown = "; ".join(f"{name}: {why}" for name, why in lost[:3]) + (" ..." if len(lost) > 3 else "")
        raise WorkflowError(f"{Path(out_dir) / 'summary.json'} gives a binding free energy of {len(lost)} ligand(s) "
                            f"that their directories cannot give again ({shown}). Nothing was written. Put the "
                            "directories back as they were")
