"""Confine and release in a calculation (``receptor_reorganization.mode: confine_release``; issue #34, work 4).

    dG_bind = dG_bind(confined) + C_apo - C_holo

* The complex leg of every repeat is run with the receptor confined: the restraint W on the region of the
  receptor (:mod:`cufep.alchemy.receptor_restraint`) is made from the unrestrained MD of the complex that
  ``restraints.selection: interactions`` runs for that leg, written to ``receptor_restraint.json`` of the leg,
  and is on in every lambda window (:func:`cufep.workflow.alchemical_leg`).
* Two more legs of the repeat switch the same W on, its coefficient from 0 to 1
  (:mod:`cufep.sampling.confine`): ``receptor_holo`` in the prepared complex, the ligand fully interacting and
  without a restraint on its pose, from the end of the pre-equilibration of the complex leg; ``receptor_apo`` in
  the receptor without the ligand, prepared as the complex is (:func:`prepare_apo`) and pre-equilibrated by the
  settings of the complex leg. Their free energies are C_holo and C_apo.
* :func:`receptor_terms` gives the two terms of a repeat to the combination of the ligand
  (:func:`cufep.workflow.combine_ligand`).

The two legs are legs of the engine (:mod:`cufep.engine.leg`): windows, replica exchange, restart and analysis
are those of every leg.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np

from cufep.engine.jobs import Job

HOLO, APO = "receptor_holo", "receptor_apo"
LEGS = (HOLO, APO)
#: the restraint on the receptor of a repeat, in the directory of its complex leg
RESTRAINT_FILE = "receptor_restraint.json"
#: the prepared receptor without the ligand, among the prepared systems of a ligand
APO_SYSTEM = "apo"
STAGES = ("confine",)


@dataclass(kw_only=True)
class ReceptorLegJob(Job):
    """A leg that confines the receptor, of a repeat of a ligand of the ABFE."""

    ligand: str
    lig_dir: str

    unit_key: ClassVar[str] = "ligand"

    @property
    def name(self) -> str:
        return self.ligand

    @property
    def unit_dir(self) -> Path:
        return Path(self.lig_dir)

    def runner(self):
        return run_receptor_leg_safe


def run_receptor_leg_safe(job: ReceptorLegJob) -> dict:
    """``run_receptor_leg`` that records failures instead of raising (:func:`cufep.workflow.run_safely`)."""
    from cufep.workflow import run_safely

    return run_safely(job, run_receptor_leg)


# ---------------------------------------------------------------------------------- the restraint of a repeat
def restraint_made_with(cfg) -> dict:
    """What the restraint on the receptor of a complex leg is made from: the settings of its region and the
    frames of the MD of the complex that are analysed."""
    from cufep.workflow import receptor_region_settings

    ri = cfg.restraints.interactions
    return {"receptor_reorganization": receptor_region_settings(cfg), "trajectories": int(ri.trajectories),
            "discard_ns": float(ri.discard_ns), "temperature_K": float(cfg.thermodynamics.temperature_K)}


def restraint_digest(stored: dict) -> str:
    """What tells one restraint on the receptor from another: the checksum of its definition."""
    return hashlib.sha256(json.dumps(stored["restraint"], sort_keys=True).encode()).hexdigest()


def stored_restraint(complex_dir: Path):
    """``(the restraint on the receptor of a complex leg, what its file holds)``; WorkflowError without it."""
    from cufep.alchemy.receptor_restraint import ReceptorRestraint
    from cufep.workflow import WorkflowError

    path = Path(complex_dir) / RESTRAINT_FILE
    if not path.exists():
        raise WorkflowError(f"{path} is not there: the complex leg of this repeat has not made the restraint on "
                            "the receptor yet (it is made after the MD from which its restraint is chosen)")
    stored = json.loads(path.read_text())
    return ReceptorRestraint.from_dict(stored["restraint"]), stored


def check_stored_restraint(cfg, leg_dir: Path, log=print):
    """The restraint on the receptor that a complex leg has, if this run can use it: WorkflowError if it was
    made with other settings. One check for the run of the leg and for the check before a run writes anything
    (:func:`cufep.workflow.check_leg_reuse`)."""
    from cufep.workflow import check_made_from

    restraint, stored = stored_restraint(leg_dir)
    check_made_from("the restraint on the receptor of this leg", Path(leg_dir) / RESTRAINT_FILE,
                    stored.get("made_with"), restraint_made_with(cfg), log)
    return restraint


def receptor_restraint_of_leg(cfg, leg_dir: Path, prep: dict, log=print):
    """The restraint on the receptor of a complex leg (module docstring): the one its directory holds, checked
    against the settings of this run, or made from the trajectories of the leg and written there."""
    from cufep.alchemy.receptor_restraint import restraint_from_frames
    from cufep.alchemy.restraints import RestraintError
    from cufep.files import publish_text
    from cufep.sampling.restraint_md import TrajectoryError, read_trajectories
    from cufep.workflow import WorkflowError, residue_names

    path = Path(leg_dir) / RESTRAINT_FILE
    made_with = restraint_made_with(cfg)
    if path.exists():
        return check_stored_restraint(cfg, leg_dir, log)
    r, ri = cfg.receptor_reorganization, cfg.restraints.interactions
    try:
        analysed = read_trajectories(leg_dir, ri.trajectories).after(ri.discard_ns)
    except (OSError, TrajectoryError) as exc:
        raise WorkflowError(f"receptor_reorganization.mode: {r.mode}: the MD of the complex from which the region "
                            f"of the receptor is taken cannot be read in {leg_dir}: {exc}") from exc
    names = residue_names(prep["topology"], prep.get("input_chains"))
    try:
        restraint, record = restraint_from_frames(
            prep["topology"], prep["positions"], prep["ligand"], prep["protein"], analysed.frames,
            analysed.frame_atoms, analysed.boxes, cfg.thermodynamics.temperature_K, cutoff_nm=r.region_cutoff_nm,
            boundary_percentile=r.boundary_percentile, variance_floor=r.variance_floor,
            scale_nm=r.distance_scale_nm, residue_name=names.get)
    except RestraintError as exc:
        raise WorkflowError(f"receptor_reorganization.mode: {r.mode}: no restraint on the receptor can be made: "
                            f"{exc}. Nothing was sampled") from exc
    publish_text(path, json.dumps({"restraint": restraint.to_dict(), "record": record, "made_with": made_with},
                                  indent=1))
    log(f"restraint on the receptor: {len(record['residues'])} residues within {r.region_cutoff_nm:g} nm of the "
        f"ligand ({' '.join(record['residues'])}), {record['c_alpha_pairs']} C-alpha distances and "
        f"{len(record['side_chain_angles'])} side-chain angles; reference frame {record['reference_frame']} of "
        f"{record['frames']}, boundary R {restraint.boundary:.3f}, k {restraint.k:.1f} kJ/mol")
    return restraint


# ------------------------------------------------------------------------------- the receptor without the ligand
def apo_made_from(cfg, ligand, membrane: bool, box_shape: str) -> dict:
    """The input and the settings from which the receptor without the ligand is prepared: those of the prepared
    systems of the ligand, without the ligand."""
    from cufep.workflow import prep_made_from

    return {key: value for key, value in prep_made_from(cfg, ligand, membrane, box_shape).items() if key != "ligand"}


def check_apo(cfg, ligand, lig_dir: Path, membrane: bool, box_shape: str, log=print) -> dict | None:
    """The record of the prepared receptor without the ligand, if it is there and this run can use it (None:
    not prepared yet); WorkflowError if it was made from other input or settings."""
    from cufep.workflow import check_made_from

    done = Path(lig_dir) / "prep" / "apo.json"
    if not done.exists():
        return None
    info = json.loads(done.read_text())
    check_made_from("the prepared receptor without the ligand", done, info.get("made_from"),
                    apo_made_from(cfg, ligand, membrane, box_shape), log)
    return info


def prepare_apo(cfg, ligand, protein, lig_dir: Path, membrane: bool, box_shape: str, log=print) -> dict:
    """Build and save the receptor without the ligand (``prep/apo*``), in the bilayer or the water the complex of
    the leg is in; the site the ligand leaves is filled with water as every other place is. Returns its record
    (``prep/apo.json``); a system that is there is checked against this run and kept."""
    from cufep.files import publish_text
    from cufep.workflow import _write_system, receptor_in_its_environment

    prep_dir = Path(lig_dir) / "prep"
    done = prep_dir / "apo.json"
    made_from = apo_made_from(cfg, ligand, membrane, box_shape)
    info = check_apo(cfg, ligand, lig_dir, membrane, box_shape, log)
    if info is not None:
        return info
    built = receptor_in_its_environment(cfg, protein, None, bool(membrane), bool(membrane), box_shape, log,
                                        name=f"{ligand.name}: the receptor without the ligand")
    _write_system(prep_dir, APO_SYSTEM, built["modeller"], built["system"], [])
    info = {"n_atoms": built["system"].getNumParticles(), "barostat": built["barostat"],
            "membrane_info": built["membrane_info"], "notes": built["notes"], "made_from": made_from}
    publish_text(done, json.dumps(info, indent=1))
    log(f"{ligand.name}: receptor without the ligand {info['n_atoms']} atoms")
    return info


def receptor_atom_map(complex_prep: dict, apo_prep: dict) -> dict[int, int]:
    """The atoms of the protein in the prepared complex and in the prepared receptor without the ligand: the
    same atoms in the same order, each checked by its residue and its name."""
    from cufep.workflow import WorkflowError

    def described(prep: dict) -> list[tuple]:
        atoms = list(prep["topology"].atoms())
        return [(atoms[i].residue.name, atoms[i].residue.id, atoms[i].name) for i in prep["protein"]]

    one, other = described(complex_prep), described(apo_prep)
    if one != other:
        raise WorkflowError("the protein of the prepared complex and that of the prepared receptor without the "
                            "ligand are not the same atoms in the same order: the restraint on the receptor of one "
                            "cannot be used in the other")
    return dict(zip(complex_prep["protein"], apo_prep["protein"], strict=True))


# --------------------------------------------------------------------------------------------------- a leg
def leg_settings(cfg, stored: dict) -> dict:
    """The settings the windows and the samples of a leg that confines the receptor depend on beyond its System:
    the region of the receptor, the restraint itself and the length of an iteration. Not the number of lambda
    windows (``receptor_reorganization.windows``): a leg that has its windows keeps them, as every leg does."""
    from cufep.workflow import receptor_region_settings

    return {"receptor_region": receptor_region_settings(cfg), "receptor_restraint_sha256": restraint_digest(stored),
            "time_per_iteration_ps": float(cfg.sampling.time_per_iteration_ps)}


def analysis_of_leg(analysis, leg: str | None):
    """The settings with which the result of a leg is made (:func:`cufep.workflow.analysis_settings`): those
    given, and for a leg that confines the receptor without the tail correction (the leg changes no
    Lennard-Jones interaction and records no tail energies). One rule for the run of such a leg, for a result
    that is made again, for ``cufep analyze`` and for the combination of a ligand."""
    from types import SimpleNamespace

    from cufep.workflow import analysis_settings

    settings = analysis_settings(analysis)
    if leg not in LEGS or settings.analysis.lrc == "none":
        return settings
    return SimpleNamespace(analysis=settings.analysis.model_copy(update={"lrc": "none"}))


def check_before_a_run(cfg, ligand, lig_dir: Path, repeats, membrane: bool, box_shape: str,
                       reschedule: bool) -> None:
    """Before a run with ``receptor_reorganization.mode: confine_release`` writes anything, for the repeats of a
    ligand whose complex leg it runs: the prepared receptor without the ligand, and the windows and samples the
    two legs that confine the receptor have, must be usable by it (WorkflowError otherwise). With
    ``reschedule`` the windows and samples are set aside and are not asked about."""
    from cufep.sampling.storage import stored_conditions
    from cufep.workflow import (
        WorkflowError,
        check_equil_file,
        check_missing_equilibration,
        leg_seed,
        settings_differences,
        stored_windows,
    )

    if cfg.receptor_reorganization.mode == "off":
        return
    quiet = lambda message: None                                    # noqa: E731
    apo = check_apo(cfg, ligand, lig_dir, membrane, box_shape, quiet)
    for repeat in repeats:
        complex_dir = Path(lig_dir) / f"repeat_{repeat}" / "complex"
        apo_dir = complex_dir.parent / APO
        equil = apo_dir / "equil.npz"
        if equil.exists():
            in_membrane = apo["barostat"] == "membrane" if apo is not None else membrane
            with np.load(equil) as eq:
                check_equil_file(eq, equil, cfg, "complex", in_membrane, leg_seed(cfg, repeat, APO), quiet)
        elif not reschedule:
            check_missing_equilibration(cfg, apo_dir)
        if not reschedule and not (complex_dir / "equil.npz").exists():
            check_missing_equilibration(cfg, complex_dir.parent / HOLO, equil_file=complex_dir / "equil.npz")
        if reschedule or not (complex_dir / RESTRAINT_FILE).exists():
            continue                    # (the restraint itself is held to the run by cufep.workflow.check_leg_reuse)
        settings = leg_settings(cfg, stored_restraint(complex_dir)[1])
        for leg in LEGS:
            leg_dir = Path(lig_dir) / f"repeat_{repeat}" / leg
            stored_windows(leg_dir, leg, STAGES, settings, quiet)
            _n, conditions = stored_conditions(leg_dir / "hrex")
            recorded = (conditions or {}).get("settings")
            differing = settings_differences(recorded, settings) if isinstance(recorded, dict) else []
            if differing:
                raise WorkflowError(
                    f"the samples in {leg_dir / 'hrex'} cannot be continued: they were made with another restraint "
                    f"on the receptor or other settings than this run gives ({'; '.join(differing[:6])}). Nothing "
                    "was changed. A calculation with other settings needs a new output.dir (or --reschedule, "
                    "which starts the legs of the repeat anew)")


def run_receptor_leg(job: ReceptorLegJob) -> dict:
    """Run (or resume) a leg that switches the restraint on the receptor on, and return its result."""
    import openmm as mm

    from cufep.alchemy.receptor_restraint import RECEPTOR_GROUP
    from cufep.alchemy.schedule import schedule_from_windows
    from cufep.config.schema import Config
    from cufep.engine.leg import (
        check_kept_windows,
        chosen_backend,
        finish_leg,
        goes_on_from_its_samples,
        kept_start_record,
        open_leg,
        record_of_kept_windows,
        refuse_samples_without_windows,
    )
    from cufep.engine.protocol import CONFINE
    from cufep.mps import thread_percentage
    from cufep.sampling.worker import LegSpec
    from cufep.workflow import (
        WorkflowError,
        _precision,
        _schedule_of_this_leg,
        check_equil_file,
        check_missing_equilibration,
        leg_seed,
        load_prepared,
        planned_iterations,
        publish_windows,
        record_digest,
        run_pre_equilibration,
        sample_leg,
        stored_windows,
    )

    cfg = Config.model_validate(job.config)
    run = open_leg(job, cfg)
    leg_dir, log, seed = run.leg_dir, run.log, run.seed
    lig_dir = Path(job.lig_dir)
    holo = job.leg == HOLO
    complex_dir = lig_dir / f"repeat_{job.repeat}" / "complex"
    restraint, stored = stored_restraint(complex_dir)
    prep_info = json.loads((lig_dir / "prep" / "prep.json").read_text())
    complex_prep = load_prepared(lig_dir / "prep", "complex")

    # ---- 1. the system and where it starts -------------------------------------------------------
    if holo:
        prep, barostat = complex_prep, prep_info["complex_barostat"]
        equil_file = complex_dir / "equil.npz"
        if not equil_file.exists():
            raise WorkflowError(f"{equil_file} is not there: this leg starts from the end of the pre-equilibration "
                                "of the complex leg of its repeat")
        equil_seed = leg_seed(cfg, job.repeat, "complex")
    else:
        apo_info = json.loads((lig_dir / "prep" / "apo.json").read_text())
        prep, barostat = load_prepared(lig_dir / "prep", APO_SYSTEM), apo_info["barostat"]
        restraint = restraint.in_system(receptor_atom_map(complex_prep, prep))
        equil_file = leg_dir / "equil.npz"
        if not equil_file.exists():
            check_missing_equilibration(cfg, leg_dir)
            t0 = time.perf_counter()
            run_pre_equilibration(cfg, "complex", prep, None, barostat, apo_info.get("membrane_info") or {}, seed,
                                  equil_file, run.device0, log,
                                  what="pre-equilibration of the receptor without the ligand")
            run.timed("pre_equilibration", t0)
        equil_seed = seed
    eq = np.load(equil_file)
    check_equil_file(eq, equil_file, cfg, "complex", barostat == "membrane", equil_seed, log)
    system = mm.XmlSerializer.deserialize(prep["system_xml"])
    system.setDefaultPeriodicBoxVectors(*[mm.Vec3(*row) for row in np.asarray(eq["box"], dtype=float)])
    system.addForce(restraint.create_force(group=RECEPTOR_GROUP))
    xml = mm.XmlSerializer.serialize(system)
    n_atoms = system.getNumParticles()
    timestep_fs = float(eq["timestep_fs"])
    start = (np.asarray(eq["positions"]), np.asarray(eq["box"]), np.asarray(eq["velocities"]))
    log(f"{'complex, the ligand fully interacting' if holo else 'receptor without the ligand'}: {n_atoms} atoms; the "
        f"restraint on the receptor (R {restraint.boundary:.3f}, k {restraint.k:.1f} kJ/mol) is switched on in "
        f"{cfg.receptor_reorganization.windows} lambda windows")

    # ---- 2. backend, lengths ---------------------------------------------------------------------
    backend_name = chosen_backend(run, system)
    iteration_ps = cfg.sampling.time_per_iteration_ps
    plan = planned_iterations(iteration_ps, timestep_fs, cfg.sampling.equilibration("complex"), job.production_ns)
    ckpt_stride = max(1, int(round(cfg.sampling.checkpoint_interval_ps / iteration_ps)))
    settings = leg_settings(cfg, stored)
    atoms = list(prep["topology"].atoms())
    frame_atoms = list(prep["solute"])
    where = {a: i for i, a in enumerate(frame_atoms)}
    frame_ligand = [where[i] for i in prep["ligand"] if atoms[i].element is not None and atoms[i].element.symbol != "H"]
    frame_ca = [where[i] for i in prep["protein"] if atoms[i].name == "CA"]

    def spec_of(states: list[dict], backend: str, **more) -> LegSpec:
        return LegSpec(name=job.tag, system_xml=xml, states=states, n_atoms=n_atoms, protocol=CONFINE,
                       backend=backend, precision=_precision(cfg, backend), platform=cfg.backend.platform,
                       temperature_K=cfg.thermodynamics.temperature_K, pressure_bar=cfg.thermodynamics.pressure_bar,
                       barostat=barostat, barostat_frequency=cfg.dynamics.barostat_frequency,
                       exchange=cfg.sampling.exchange, friction_per_ps=cfg.dynamics.friction_per_ps,
                       timestep_fs=timestep_fs, steps_per_iteration=plan.steps_per_iteration,
                       cpu_threads=cfg.resources.cpu_threads_per_worker,
                       box_safety=1.3 if barostat == "membrane" else None, settings=settings,
                       mps_thread_percentage=thread_percentage(job.oversubscription), **more)

    #: every window starts from the configuration the leg starts from: the windows differ by the strength of a
    #: restraint that is zero in the region the receptor is in, and each is equilibrated in the replica exchange
    starting = {"start_configurations": "pre_equilibration", "windows": "given"}

    def run_with(backend: str):
        # ---- 3. lambda windows -------------------------------------------------------------------
        found = stored_windows(leg_dir, job.leg, STAGES, settings, log)
        if found is not None:
            schedule, configs, _made = found
            log(f"lambda schedule: the {len(schedule.states)} windows this leg already has")
        else:
            if (leg_dir / "schedule.yaml").exists():
                # the windows this leg has, without start configurations of them: the windows are kept
                schedule = _schedule_of_this_leg(leg_dir / "schedule.yaml", job.leg, STAGES)
                kept = spec_of([st.to_dict() for st in schedule.states], backend, seed=seed + 17,
                               frame_atoms=frame_atoms, frame_ligand=frame_ligand, frame_ca=frame_ca)
                check_kept_windows(leg_dir, schedule, kept.conditions())
                record_of_kept_windows(leg_dir, schedule, settings, log)
                how = kept_start_record(leg_dir, schedule, settings, {**starting, "windows": "those this leg had"},
                                        log)
            else:
                if goes_on_from_its_samples(leg_dir):
                    refuse_samples_without_windows(leg_dir)
                n = int(cfg.receptor_reorganization.windows)
                schedule = schedule_from_windows(STAGES, {"confine": n}, {"confine": n}, 1.0)
                how = dict(starting)
            record = {**how, "settings": settings, "states": [s.to_dict() for s in schedule.states]}
            configs = publish_windows(leg_dir, schedule, [start for _state in schedule.states], record, leg=job.leg,
                                      ligand=job.ligand, repeat=job.repeat, seed=seed, backend=backend)
            log(f"lambda schedule: {len(schedule.states)} windows, the coefficient of the restraint from 0 to 1")
        # ---- 4. replica exchange ----------------------------------------------------------------
        spec = spec_of([s.to_dict() for s in schedule.states], backend, seed=seed + 17, frame_atoms=frame_atoms,
                       frame_ligand=frame_ligand, frame_ca=frame_ca)
        # (the settings of the analysis that the samples record before the run begins are those of this leg:
        # without the tail correction, analysis_of_leg)
        return sample_leg(spec, leg_dir / "hrex", job, configs, plan.n_equilibration,
                          plan.n_equilibration + plan.n_production,
                          cfg.model_copy(update={"analysis": analysis_of_leg(cfg, job.leg).analysis}), log,
                          run.timing, run.timed, ckpt_stride), schedule

    samples, schedule = run_with(backend_name)      # a failure is not repeated on stock OpenMM (owner, 2026-12-15)

    # ---- 5. analysis -----------------------------------------------------------------------------
    t_analysis = time.perf_counter()
    run_record = {"ligand": job.ligand, "leg": job.leg, "repeat": job.repeat, "backend": backend_name,
                  "timestep_fs": timestep_fs, "notes": list(run.notes), "origin_not_recorded": [],
                  "prepared_systems_sha256": record_digest(prep_info.get("made_from")),
                  "receptor_restraint_sha256": restraint_digest(stored)}
    result = receptor_leg_result(leg_dir, cfg, run_record, samples=samples, schedule=schedule)
    run.timed("analysis", t_analysis)
    finish_leg(run, result, backend_name, n_atoms, {"ligand": job.ligand})
    a = result["analysis"]
    log(f"C ({'with' if holo else 'without'} the ligand) = {result['delta_g'] / 4.184:.2f} ± "
        f"{result['delta_g_error'] / 4.184:.2f} kcal/mol; min overlap {a['min_overlap']:.3f}, fewest independent "
        f"samples in a window {a['effective_samples_per_state']:.0f}")
    return result


def receptor_leg_result(leg_dir: Path, analysis, run_record: dict, samples=None, schedule=None,
                        n_equilibration: int | None = None) -> dict:
    """The result of a leg that confines the receptor from the samples in its directory: their analysis
    (:func:`cufep.engine.leg.path_result`), whose free energy along the path (``delta_g``, kJ/mol) is
    C = F(W) - F(0), without a tail correction (:func:`analysis_of_leg`), and the restraint the samples were made
    with, as they record it. One function for a leg that has just been sampled, a result that is made again and
    ``cufep analyze`` (:func:`cufep.workflow.result_from_samples`)."""
    from cufep.engine.leg import path_result

    result, of = path_result(leg_dir, analysis_of_leg(analysis, run_record.get("leg") or Path(leg_dir).name),
                             run_record, {"ligand": run_record.get("ligand")}, samples=samples, schedule=schedule,
                             n_equilibration=n_equilibration)
    settings = (of["conditions"] or {}).get("settings")
    recorded = settings.get("receptor_restraint_sha256") if isinstance(settings, dict) else None
    result["receptor_restraint_sha256"] = recorded or run_record.get("receptor_restraint_sha256")
    return result


# --------------------------------------------------------------------------------------- the terms of a repeat
def receptor_leg_problem(data: dict, wanted=None) -> str | None:
    """Why the result of a finished leg that confines the receptor gives no term: "no free energy" (its free energy
    or its standard error is no finite number), "another restraint" (``wanted``: the restraint of the complex leg it
    is combined with, where one is), else None. The one check of these legs, in a combination and at the end of a run
    that ran them (review of d32b816: a leg without a standard error ended a run with 0 where the repeat could not be
    combined)."""
    value, error = data.get("delta_g"), data.get("delta_g_error")
    if not all(isinstance(x, int | float) and not isinstance(x, bool) and np.isfinite(x) for x in (value, error)):
        return "no free energy"
    if wanted is not None and data.get("receptor_restraint_sha256") != wanted:
        return "another restraint"
    return None


def receptor_terms(lig_dir: Path, repeat: int, complex_result: dict,
                   state_of=None) -> tuple[dict | None, list[tuple[str, str]]]:
    """The two terms that a confined complex leg needs for a binding free energy, from the results of the two
    legs of its repeat: ``({"c_apo", "c_holo" and their errors in kJ/mol, "results": the result of each leg},
    [])``, or ``(None, [(leg, why it gives no term)])``: ``failed``, ``no result`` (the leg has not run),
    ``no free energy`` (its analysis gave none) or ``another restraint`` (the leg confined the receptor by
    another restraint than this complex leg)."""
    from cufep.workflow import leg_state

    wanted = complex_result.get("receptor_restraint_sha256")
    out: dict = {}
    problems: list[tuple[str, str]] = []
    for leg, key in ((APO, "c_apo"), (HOLO, "c_holo")):
        # (as the combination read it, where it gives its reads: cufep.workflow.combine_ligand)
        state, data = (state_of(leg) if state_of is not None else None) or \
            leg_state(Path(lig_dir) / f"repeat_{repeat}" / leg)
        if state != "finished":
            problems.append((leg, "failed" if state == "failed" else "no result"))
            continue
        problem = receptor_leg_problem(data, wanted)
        if problem is not None:
            problems.append((leg, problem))
            continue
        out[key], out[f"{key}_error"] = float(data["delta_g"]), float(data["delta_g_error"])
        out.setdefault("results", {})[leg] = data
    return (None, problems) if problems else (out, [])


# ------------------------------------------------------------------------------------------- the jobs of a run
def receptor_legs_of(cfg, selected) -> list[tuple[str, int, str]]:
    """The legs that confine the receptor that a run plans with ``receptor_reorganization.mode: confine_release``: the
    two of every repeat whose complex leg it runs (``selected``: (ligand, repeat, leg)), whatever becomes of their
    batch (:func:`receptor_jobs`; review of 499b243: where it was not made they were combined from an earlier run)."""
    if cfg.receptor_reorganization.mode == "off":
        return []
    return [(name, int(repeat), which) for name, repeat, leg in selected if leg == "complex" for which in LEGS]


def receptor_jobs(cfg, selected, lig_dirs: dict, cfg_dict: dict, reschedule: bool,
                  apo_sizes: dict | None = None) -> list[ReceptorLegJob]:
    """The jobs of the legs that confine the receptor in a run with ``receptor_reorganization.mode:
    confine_release``: the two legs of every repeat of a ligand whose complex leg the run runs (``selected``:
    (ligand, repeat, leg)) and has made the restraint on the receptor. They are run after the complex legs, which
    make that restraint; a repeat whose complex leg did not get that far has none."""
    if cfg.receptor_reorganization.mode == "off":
        return []
    from cufep.workflow import _confirmed_look, atom_count, is_there

    def size(path: Path, key: str) -> int | None:
        # (the number of atoms gives the jobs their share of the GPUs: read as every record; None where not known)
        state, data = _confirmed_look(path)
        return atom_count((data or {}).get(key)) if state == "read" else None

    jobs = []
    for name, repeat, leg in selected:
        lig_dir = Path(lig_dirs[name])
        # (looked at as every record: a restraint missed once left the repeat out without a word; review of 499b243)
        if leg != "complex" or not is_there(lig_dir / f"repeat_{repeat}" / "complex" / RESTRAINT_FILE):
            continue
        # the size of the receptor without the ligand as the run prepared it (``apo_sizes``), else as its record gives
        # it; one that is not known is no small system and gets the share of the largest systems
        # (cufep.scheduler.oversubscription_for; reviews of 4b61933 and 14d4095: read as 0, or taken from the receptor
        # with the ligand across a bound of the share, it got the workers of smaller systems)
        apo = atom_count((apo_sizes or {}).get(name))
        sizes = {HOLO: size(lig_dir / "prep" / "prep.json", "n_atoms_complex"),
                 APO: apo if apo is not None else size(lig_dir / "prep" / "apo.json", "n_atoms")}
        jobs += [ReceptorLegJob(ligand=name, leg=which, repeat=repeat, lig_dir=str(lig_dir), devices=[],
                                config=cfg_dict, production_ns=cfg.sampling.production("complex"),
                                reschedule=reschedule, n_atoms=sizes[which]) for which in LEGS]
    return jobs
