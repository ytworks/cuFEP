"""One leg of an edge: the hybrid System of its end states, sampled by Hamiltonian replica exchange.

A leg of the protocol ``hybrid`` (:mod:`cufep.engine.protocol`) on the engine of a leg (:mod:`cufep.engine.leg`):
the pre-equilibration of the hybrid System at lambda 0 (ligand A, the unique atoms of B dummies), the lambda
windows, the replica exchange (:func:`cufep.workflow.sample_leg`), the fallback to stock OpenMM, and the analysis
of the samples (:func:`cufep.engine.leg.path_result`): the free energy of transforming A into B in the leg.

The lambda windows (``lambda_schedule``)
    adaptive, ``legs: each`` (default): each leg runs its own precalculation of adaptive lambda scheduling, the
        windows of an iteration at the same time on the GPUs it is granted (as the ABFE).
    adaptive, ``legs: solvent``: the solvent leg runs the precalculation and the complex leg takes its windows, as
        Midgley et al. 2025 decide the windows of a relative transformation from the ligand in solution.
    fixed: the windows of ``windows``.
    Windows that a leg does not choose itself start, all of them, from the end of its pre-equilibration, minimised in
    their own state (OpenFE minimises every replica, 5000 steps) and 10 ps of MD in it, all windows at the same time
    on the GPUs of the leg; the equilibration of the replica exchange then relaxes them further.

Grand canonical moves of water (``sampling.gcmc``, on by default in the complex leg)
    As in the ABFE (:mod:`cufep.sampling.gcmc`): the waters farthest from the ligand are ghosts from the start, the
    pre-equilibration with its barostat settles the cell without them, and the windows and the replica exchange keep
    the cell of its last configuration, without a barostat, with the moves in a sphere around the heavy atoms of the
    hybrid ligand (those of A and of B). The optional GrandFEP protocol instead starts fully wet. Its
    restrained NPT windows determine one common cell and a water mask per window before exchange.
"""
from __future__ import annotations

import time
import zlib
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import ClassVar
from zipfile import BadZipFile

import numpy as np

from cufep.engine.jobs import Job
from cufep.workflow import DUMMY_TERMS_BEFORE_THE_SETTING, KCAL, WorkflowError

#: the stage of the one coordinate of a relative transformation
STAGES = ["morph"]
#: how long the complex leg waits between two looks for the windows of the solvent leg
WAIT_SECONDS = 20.0
#: how many looks in a row the error of the solvent leg may be there and not readable before the complex leg fails:
#: a file that is published whole (a new process of the leg removes it) is not read half; one that stays unreadable
#: is damaged (review of 502b183: the complex leg waited for ever)
UNREADABLE_LOOKS = 3
#: how many looks the error of the solvent leg may say that the leg is started again in a new process (new_process)
#: before the complex leg fails: the scheduler starts it at once, or says it does not (cufep.workflow.error_for_good);
#: a record that could not be written so is not waited for longer (review of 2f195c1). cuFEP's own number: 30 min
RESTART_LOOKS = 90
#: how the windows that a leg does not choose itself get the configurations of their replicas: from the end of the
#: pre-equilibration, minimised in their own state (OpenFE's 5000 steps of minimisation) and a short MD in it
PRE_EQUILIBRATION_START = "the end of the pre-equilibration, minimised in each window"
MINIMIZE_STEPS = 5000
START_MD_PS = 10.0
#: and with lambda_schedule.start_configurations: precalculation, as a precalculation of adaptive lambda scheduling
#: starts the windows of its first iteration (cufep.alchemy.schedule.precalculation_starts): the start and its
#: record are those of the engine (cufep.engine.leg.PRECALCULATION_START, precalculation_start_record), which
#: the legs of an absolute calculation use too
#: how the result of a leg tells the user to run it again
RBFE_COMMAND = "cufep rbfe run CONFIG --edge NAME"


@dataclass(kw_only=True)
class EdgeLegJob(Job):
    """A leg of an edge: ``edge_dir`` is the directory of the edge, ``config`` the configuration of the relative
    run."""

    edge: str
    edge_dir: str

    unit_key: ClassVar[str] = "edge"

    @property
    def name(self) -> str:
        return self.edge

    @property
    def unit_dir(self) -> Path:
        return Path(self.edge_dir)

    def runner(self):
        return run_hybrid_leg_safe


def run_hybrid_leg_safe(job: EdgeLegJob) -> dict:
    """:func:`run_hybrid_leg` that records a failure instead of raising (:func:`cufep.workflow.run_safely`)."""
    from cufep.workflow import run_safely

    return run_safely(job, run_hybrid_leg)


def hybrid_topology(top_a, top_b, unique_b: list[int]):
    """The topology of the hybrid System: that of A, and the unique atoms of B in a residue LIG of a chain of their
    own (their bonds among themselves; those to the core are terms of the System)."""
    import openmm.app as app

    out = app.Topology()
    out.setPeriodicBoxVectors(top_a.getPeriodicBoxVectors())
    atoms = {}
    for chain in top_a.chains():
        c = out.addChain(chain.id)
        for res in chain.residues():
            r = out.addResidue(res.name, c, res.id, res.insertionCode)
            for atom in res.atoms():
                atoms[("a", atom.index)] = out.addAtom(atom.name, atom.element, r, atom.id)
    for bond in top_a.bonds():
        out.addBond(atoms[("a", bond[0].index)], atoms[("a", bond[1].index)])
    if unique_b:
        b_atoms = list(top_b.atoms())
        r = out.addResidue("LIG", out.addChain("X"))
        for j in unique_b:
            atoms[("b", j)] = out.addAtom(b_atoms[j].name + "B", b_atoms[j].element, r)
        wanted = set(unique_b)
        for bond in top_b.bonds():
            i, j = bond[0].index, bond[1].index
            if i in wanted and j in wanted:
                out.addBond(atoms[("b", i)], atoms[("b", j)])
    return out


@dataclass
class HybridLeg:
    hybrid: object                # cufep.rbfe.hybrid.HybridSystem
    xml: str
    prep: dict                    # what the shared functions read of a prepared system (cufep.workflow.load_prepared)
    hot_atoms: list
    hot_residues: list
    barostat: str
    membrane_info: dict
    info: dict
    #: the atoms of ligand A and of ligand B in their end-state Systems, in the order of the atoms of the ligands
    ligand_a: list = field(default_factory=list)
    ligand_b: list = field(default_factory=list)
    #: the directory of the edge the leg is of, and its terminal flip moves (a FlipSpec of
    #: cufep.sampling.terminal_flip; None: none)
    edge_dir: Path | None = None
    flip: object | None = None
    #: the regions and checksum of the dihedral boost force, when enabled
    gamd: dict | None = None


def build_leg(rcfg, edge_dir: Path, leg: str, log=None) -> HybridLeg:
    """The hybrid System of a leg from its prepared end states, and a prepared system of it; with
    ``sampling.terminal_flip`` also the terminal flip moves of the leg (``log``: where to say which groups they
    turn)."""
    import openmm as mm

    from cufep.rbfe.hybrid import make_hybrid_system
    from cufep.rbfe.prep import load_end_states
    from cufep.workflow import rest2_region

    end = load_end_states(edge_dir, leg)
    a, b, info = end["a"], end["b"], end["info"]
    charge = info["legs"][leg].get("charge", {})
    waters = charge.get("alchemical_waters", ())
    rest2 = rcfg.sampling.rest2
    rest2_on = rest2.scale > 1.0
    hot_atoms, hot_residues = [], []
    if rest2_on and leg == "complex":
        hot_atoms, hot_residues = rest2_region(rest2, a["topology"], a["positions"], a["ligand"], a["protein"],
                                               info.get("input_chains"))
    hybrid = make_hybrid_system(mm.XmlSerializer.deserialize(a["system_xml"]), a["positions"], a["ligand"],
                                mm.XmlSerializer.deserialize(b["system_xml"]), b["positions"], b["ligand"],
                                end["core_map"], softcore_alpha=rcfg.alchemy.softcore_alpha, rest2=rest2_on,
                                alchemical_waters=waters, balance_atoms=() if waters else charge.get("atoms", ()),
                                rest2_atoms=hot_atoms, dummy_bonded_terms=rcfg.alchemy.dummy_bonded_terms,
                                boundary_torsions=rest2.boundary_torsions, ligand_lj_lrc=rcfg.alchemy.ligand_lj_lrc,
                                rest2_region="perturbed" if rest2.region == "perturbed" else "ligand")
    unique_b = sorted(j for j in b["ligand"] if j not in set(end["core_map"].values()))
    topology = hybrid_topology(a["topology"], b["topology"], unique_b)
    gamd = None
    if rcfg.sampling.gamd.enabled:
        from cufep.alchemy.gamd import install_gamd

        # Only the hybrid bond graph includes all links of both ligands to the core.
        gamd = install_gamd(hybrid.system, hybrid.ligand_atoms, (), hybrid.bonds, hybrid=True)
    xml = mm.XmlSerializer.serialize(hybrid.system)
    prep = {"input_chains": info.get("input_chains"), "system_xml": xml, "topology": topology,
            "positions": hybrid.positions, "box": a["box"], "ligand": list(hybrid.ligand_atoms),
            "solute": sorted(set(a["solute"]) | set(hybrid.unique_new)), "protein": list(a["protein"])}
    if waters:
        prep["alchemical_waters"] = waters
    leg_info = info["legs"][leg]
    built = HybridLeg(hybrid=hybrid, xml=xml, prep=prep, hot_atoms=hot_atoms, hot_residues=hot_residues,
                     barostat=leg_info["barostat"], membrane_info=leg_info.get("membrane_info") or {}, info=info,
                     ligand_a=[int(i) for i in a["ligand"]], ligand_b=[int(j) for j in b["ligand"]],
                     edge_dir=Path(edge_dir), gamd=gamd)
    built.flip = hybrid_flip_spec(rcfg, Path(edge_dir), built, leg, log or (lambda _line: None))
    return built


def edge_ligands(edge_dir: Path, leg: str) -> tuple:
    """The two ligands of a prepared edge as RDKit molecules with their hydrogens, and the atom mapping of ``leg``
    (atom of A -> atom of B)."""
    from openff.toolkit import Molecule

    from cufep.rbfe.prep import prep_record

    prep_dir = Path(edge_dir) / "prep"
    mol_a = Molecule.from_json((prep_dir / "ligand_a.json").read_text()).to_rdkit()
    mol_b = Molecule.from_json((prep_dir / "ligand_b.json").read_text()).to_rdkit()
    mapping = {int(i): int(j) for i, j in prep_record(edge_dir)["legs"][leg]["mapping"].items()}
    return mol_a, mol_b, mapping


def ligand_flip_groups(edge_dir: Path, leg: str, opposite_substituent_stays: bool = False) -> tuple[list, list]:
    """The terminal groups that terminal flip moves turn in a leg of a prepared edge, from its two ligands and its
    atom mapping alone (no System is built): ``(groups, record)`` of
    :func:`cufep.sampling.terminal_flip.hybrid_flip_groups` on the graph of the two ligands
    (:func:`cufep.sampling.terminal_flip.ligand_graph`; the bonds to hydrogen are the constraints). Whether a leg
    has such groups is asked before its System is built (:func:`hybrid_settings`); the groups the moves turn are
    those of the System (:func:`hybrid_flips`), which a leg holds against these."""
    from cufep.sampling.terminal_flip import hybrid_flip_groups, ligand_graph

    mol_a, mol_b, mapping = edge_ligands(edge_dir, leg)
    to_a, to_b, bonds, with_hydrogen = ligand_graph(mol_a, mol_b, mapping)
    return hybrid_flip_groups(mol_a, mol_b, mapping, to_a, to_b, bonds, with_hydrogen, opposite_substituent_stays)


def hybrid_flips(edge_dir: Path, built: HybridLeg, leg: str,
                 opposite_substituent_stays: bool = False) -> tuple[list, list]:
    """The terminal groups of the hybrid ligand of a leg that terminal flip moves turn
    (:class:`cufep.sampling.terminal_flip.FlipGroup`, atoms of the hybrid System), and the record of every terminal
    group of either ligand with what was decided of it (:func:`cufep.sampling.terminal_flip.hybrid_flip_groups`):
    from the two ligands as they were prepared, the atom mapping of the leg, and the bonds and constraints of the
    hybrid System."""
    from cufep.sampling.terminal_flip import hybrid_flip_groups

    mol_a, mol_b, mapping = edge_ligands(edge_dir, leg)
    hybrid = built.hybrid
    to_a = {k: hybrid.a_to_hybrid[i] for k, i in enumerate(built.ligand_a)}
    to_b = {k: hybrid.b_to_hybrid[j] for k, j in enumerate(built.ligand_b)}
    ligand = set(hybrid.ligand_atoms)
    system = hybrid.system
    constraints = [(i, j) for i, j, _d in (system.getConstraintParameters(k) for k in range(system.getNumConstraints()))
                   if i in ligand or j in ligand]
    bonds = [(i, j) for i, j in hybrid.bonds if i in ligand and j in ligand]
    return hybrid_flip_groups(mol_a, mol_b, mapping, to_a, to_b, bonds, constraints, opposite_substituent_stays)


def flip_settings(rcfg, edge_dir: Path | None, leg: str | None) -> dict | None:
    """What the settings of the samples of a leg say of terminal flip moves (``sampling.terminal_flip``): the rule
    and the interval, where the moves are on and the hybrid ligand of the leg has a group they turn; None where
    they are off or there is no such group. A leg without a group is sampled as without the setting, so its samples
    are those of a calculation without it and are kept as such."""
    from cufep.sampling.terminal_flip import rule_of

    flip = rcfg.sampling.terminal_flip
    if not flip.enabled or edge_dir is None or leg is None:
        return None
    groups = ligand_flip_groups(edge_dir, leg, flip.opposite_substituent_stays)[0]
    if not groups:
        return None
    # the groups in the numbers of the ligands: the atoms of A as its record has them, the unique atoms of B after them
    # (with sampling.terminal_flip.opposite_substituent_stays a group that has the second move is there twice, and
    # the rule is named with it: a leg in which no group has it is sampled, and recorded, as without the setting)
    return {"rule": rule_of(groups), "interval_ps": float(flip.interval_ps), "groups": [g.to_dict() for g in groups]}


def hybrid_flip_spec(rcfg, edge_dir: Path, built: HybridLeg, leg: str, log=print):
    """The terminal flip moves of a leg (:class:`cufep.sampling.terminal_flip.FlipSpec`, atoms of its hybrid
    System), or None for a leg without them: the setting is off, or the hybrid ligand has no group that the moves
    turn (the log says which terminal groups it has and why they are left)."""
    from cufep.sampling.terminal_flip import FlipSpec

    if not rcfg.sampling.terminal_flip.enabled:
        return None
    stays = rcfg.sampling.terminal_flip.opposite_substituent_stays
    groups, record = hybrid_flips(edge_dir, built, leg, stays)
    if len(groups) != len(ligand_flip_groups(edge_dir, leg, stays)[0]):
        raise WorkflowError("the terminal groups of the hybrid System are not those of the two ligands (a constraint "
                            "of the System holds an atom of a group to one that does not turn with it); "
                            "sampling.terminal_flip cannot be used with this edge")
    left = sorted({r["why_not"] for r in record if not r["used"]})
    if not groups:
        log("terminal flip moves: no terminal aromatic group of the hybrid ligand is turned"
            + (f" ({'; '.join(left)})" if left else " (it has none)") + "; the leg is sampled without the moves")
        return None
    plain = [g for g in groups if not g.second]
    log(f"terminal flip moves: {len(plain)} group(s) of {[len(g.mobile) for g in plain]} atoms, half a turn about "
        f"the bond of atoms {[(g.anchor, g.pivot) for g in plain]}, one attempt per replica every "
        f"{rcfg.sampling.terminal_flip.interval_ps:g} ps"
        + (f"; {len(groups) - len(plain)} of them also with the substituent opposite the pivot left where it is "
           f"({[len(g.second) for g in groups if g.second]} atoms beyond the bond of atoms "
           f"{[g.second_axis for g in groups if g.second]})" if len(groups) > len(plain) else "")
        + (f"; left: {'; '.join(left)}" if left else ""))
    return FlipSpec(groups=groups, temperature_K=rcfg.thermodynamics.temperature_K,
                    interval_ps=rcfg.sampling.terminal_flip.interval_ps)


def hybrid_settings(rcfg, leg: str | None = None, edge_dir: Path | None = None) -> dict:
    """The settings of a relative run that the samples of a leg depend on beyond its System; for the leg that makes
    grand canonical moves of water (the complex leg) also those of the moves, as the ABFE records them
    (:func:`cufep.workflow.gcmc_record`; the pressure of the samples is that of the cell they are fixed in), and
    for a leg of ``edge_dir`` with terminal flip moves those (:func:`flip_settings`). Settings that came after the
    first records are in the record only where they change the samples, so that the samples made before them are
    those of their defaults."""
    from cufep.workflow import gcmc_in, gcmc_record, switching_record

    # Per-edge charge choices live with the actual sites. A neutral member of a
    # mixed map has no transformation of solvent particles.
    alchemy = rcfg.alchemy.model_dump(mode="json", exclude={"charge_change", "same_charge_balance",
                                                           "ion_min_distance_nm"})
    if alchemy.get("lambda_path") == "openfe":
        del alchemy["lambda_path"]
    if not alchemy.get("ligand_lj_lrc"):
        alchemy.pop("ligand_lj_lrc", None)
    if alchemy.get("dummy_bonded_terms") == DUMMY_TERMS_NOT_NAMED:
        del alchemy["dummy_bonded_terms"]               # what the records before the setting are of (not named)
    settings = {"rbfe": {"alchemy": alchemy,
                         "mapping": rcfg.mapping.model_dump(mode="json")},
                "sampling.rest2": rcfg.sampling.rest2.model_dump(mode="json")}
    if settings["sampling.rest2"].get("schedule") == "lambda_linear":
        del settings["sampling.rest2"]["schedule"]
    if not settings["sampling.rest2"].get("boundary_torsions"):
        settings["sampling.rest2"].pop("boundary_torsions", None)
    if rcfg.sampling.gamd.enabled:
        settings["sampling.gamd"] = rcfg.sampling.gamd.model_dump(mode="json")
    if gcmc_in(rcfg, leg):
        settings["gcmc"] = gcmc_record(rcfg)
    if leg == "complex" and rcfg.sampling.water_swap.enabled:
        settings["water_swap"] = switching_record(rcfg.sampling.water_swap)
    flips = flip_settings(rcfg, edge_dir, leg)
    if flips is not None:
        settings["terminal_flip"] = flips
    if edge_dir is not None and leg is not None:
        from cufep.rbfe.prep import prep_record

        record = (prep_record(edge_dir) or {}).get("legs", {}).get(leg, {}).get("charge")
        if record:
            settings["charge"] = record
    return settings


def _window_settings(cfg, leg, edge_dir):
    settings = hybrid_settings(cfg, leg, edge_dir)
    settings.pop("terminal_flip", None)
    return settings


def _grandfep(rcfg, leg: str) -> bool:
    switch = getattr(rcfg.sampling, "water_switch", None)
    return leg == "complex" and switch is not None


def hybrid_gcmc(rcfg, built: HybridLeg, leg: str, log=print):
    """The grand canonical moves of water of a leg (:class:`cufep.sampling.gcmc.GcmcSpec`), or None for a leg
    without them. By default switch off the initial ghosts in the System of ``built``, its XML and its prepared
    system, before pre-equilibration. GrandFEP leaves every water active here. Its masks are determined from
    the volume change of each lambda window in :mod:`cufep.rbfe.water_start`."""
    import openmm as mm

    from cufep.config.schema import AlchemyConfig
    from cufep.sampling.gcmc import GcmcError, gcmc_spec, ghosts_off, hybrid_parameters
    from cufep.workflow import gcmc_in, gcmc_water_values

    if not gcmc_in(rcfg, leg):
        return None
    g, prep, stand_in = rcfg.sampling.gcmc, built.prep, AlchemyConfig()
    grand = _grandfep(rcfg, leg)
    mu, volume = gcmc_water_values(rcfg)
    try:
        spec = gcmc_spec(built.hybrid.system, prep["topology"], prep["positions"], np.asarray(prep["box"], dtype=float),
                         prep["ligand"], rcfg.dynamics.cutoff_nm, stand_in.softcore_alpha, stand_in.softcore_b,
                         rcfg.thermodynamics.temperature_K, g.interval_ps, g.attempts, g.batch_size,
                         g.radius_margin_nm, mu, volume, None if g.ghost_waters == "auto" else int(g.ghost_waters),
                         ncmc_radius_nm=g.ncmc.radius_nm if grand else None,
                         excluded_waters=prep.get("alchemical_waters", ()))
    except GcmcError as exc:
        raise WorkflowError(f"sampling.gcmc cannot be used with this system: {exc}") from exc
    spec.hybrid = hybrid_parameters(built.hybrid, spec.ligand)
    if built.info["legs"][leg].get("charge"):
        from cufep.alchemy.charge import install_dispersion

        install_dispersion(built.hybrid.system, prep.get("alchemical_waters", ()), mobile=spec)
        built.xml = mm.XmlSerializer.serialize(built.hybrid.system)
        built.prep["system_xml"] = built.xml
    spec.ncmc = g.ncmc.model_dump() if g.ncmc is not None else None
    if grand:
        from cufep.sampling.swap_spec import grandfep_centre

        spec.centre = grandfep_centre(prep, built.ligand_a, core=built.hybrid.core,
                                      ligand_atom=g.ncmc.ligand_atom)
        log(f"GrandFEP GC: {spec.radius_nm:g} nm sphere about atom {spec.centre} and the full cell. "
            f"All {len(spec.waters)} waters remain active through the restrained NPT of the lambda windows.")
        return spec
    ghosts_off(built.hybrid.system, spec.waters[spec.ghosts].reshape(-1))
    built.xml = mm.XmlSerializer.serialize(built.hybrid.system)
    built.prep = {**prep, "system_xml": built.xml}
    log(f"grand canonical moves of water: sphere of {10 * spec.radius_nm:.1f} A around the heavy atoms of the hybrid "
        f"ligand, Adams value B = {spec.adams:.3f} (excess chemical potential "
        f"{spec.excess_chemical_potential_kj_per_mol / KCAL:.3f} kcal/mol, standard volume "
        f"{1000 * spec.standard_volume_nm3:.3f} A^3), {len(spec.ghosts)} of the {len(spec.waters)} waters are ghosts "
        "at the start (those farthest from the ligand); the windows and the replica exchange have no barostat")
    return spec


def _require_water_starts(hrex: Path) -> None:
    """Neither an empty samples file nor a checkpoint describes the restrained NPT starts."""
    if any((hrex / name).exists() for name in ("checkpoint.npz", "samples.h5")):
        raise WorkflowError(f"Missing restrained GrandFEP window starts for {hrex.parent}. "
                            "Restore start_configs.npz or use --reschedule")


@contextmanager
def _reading_window_file(path):
    """Keep archive and NumPy read errors inside the workflow's refusal-before-writing path."""
    try:
        yield
    except (OSError, EOFError, BadZipFile, zlib.error, ValueError, TypeError, KeyError, IndexError) as exc:
        raise WorkflowError(f"{path}: cannot read the saved window data ({exc}). "
                            "Restore the original file or use --reschedule") from exc


def _check_fixed_cell(leg_dir: Path, box: np.ndarray | None, *, common_cell=False) -> None:
    """The live correction must use the cell of the checkpoint or the retained window starts."""
    from cufep.alchemy.schedule import Schedule
    from cufep.workflow import has_starts_of

    path = leg_dir / "hrex" / "checkpoint.npz"
    schedule_file = leg_dir / "schedule.yaml"
    schedule = Schedule.load(schedule_file) if schedule_file.exists() else None
    if not path.exists():
        # GCNCMC starts, including all boxes and masks, were already verified by check_starts.
        if common_cell or schedule is None:
            return
        path = leg_dir / "start_configs.npz"
        with _reading_window_file(path):
            if not has_starts_of(leg_dir, schedule):
                return
    with _reading_window_file(path), np.load(path, allow_pickle=False) as data:
        cells = data["boxes"]
        if (cells.ndim == 3 and cells.shape[1:] == (3, 3) and len(cells)
                and (schedule is None or len(cells) == len(schedule.states))
                and box is not None and np.shape(box) == (3, 3) and np.isfinite(cells).all()
                and np.allclose(cells, box, atol=1e-6, rtol=0)):
            return
    if common_cell:
        raise WorkflowError(f"{path}: saved fixed cell differs from the GCNCMC common cell. "
                            "Restore matching start_configs.npz and checkpoint.npz or use --reschedule")
    reason = "has no matching pre-equilibration" if box is None else "differs from the pre-equilibration"
    raise WorkflowError(f"{path}: saved fixed cell {reason} for the dispersion correction. "
                        "Restore the matching equil.npz or use --reschedule")


def fixed_box_system(rcfg, built, gcmc, box, leg_dir=None):
    if gcmc is not None and rcfg.alchemy.ligand_lj_lrc:
        import openmm as mm

        from cufep.rbfe.dispersion import fixed_cell_correction

        if leg_dir is not None:
            _check_fixed_cell(leg_dir, box, common_cell=getattr(gcmc, "ncmc", None) is not None)
        fixed_cell_correction(built.hybrid, gcmc, box)
        built.xml = mm.XmlSerializer.serialize(built.hybrid.system)


def _trajectory_spec(rcfg, built: HybridLeg, gcmc):
    """The same atom order and stride for HREX and its restart check. Window preparation records no frames."""
    if rcfg.sampling.trajectory_interval_ps is None:
        return None
    from cufep.sampling.trajectory import TrajectorySpec

    stride = round(rcfg.sampling.trajectory_interval_ps / rcfg.sampling.time_per_iteration_ps)
    return TrajectorySpec.from_topology(stride, built.prep["topology"], gcmc, built.hybrid.bonds)


def hybrid_leg_spec(rcfg, built: HybridLeg, gcmc, leg: str, name: str, states: list[dict], backend: str,
                    timestep_fs: float, steps_per_iteration: int, *, preparing_windows=False, **more):
    """What the workers of a relative leg are given (:class:`cufep.sampling.worker.LegSpec`), from the configuration
    and the hybrid System of the leg (``built``). GrandFEP prepares windows with every water active
    under NPT. Its water moves and any fixed cell first apply in replica exchange. Its
    ``conditions()`` are what the samples record, so the run of a leg and the check before a run
    (:func:`check_leg_reuse`) make it here, in one place. ``timestep_fs`` is the time step of the pre-equilibration,
    ``more`` what only a run needs (seed, frame atoms, the share of the GPU)."""
    from cufep.engine.protocol import HYBRID
    from cufep.sampling.worker import LegSpec
    from cufep.workflow import _precision

    grand = _grandfep(rcfg, leg)
    wet = grand and preparing_windows
    if wet:
        gcmc = None
    barostat = built.barostat
    swap = None
    if leg == "complex" and rcfg.sampling.water_swap.enabled and not wet:
        from cufep.sampling.swap_spec import water_swap_spec

        swap = water_swap_spec(rcfg.sampling.water_swap, built.prep, ligand=built.ligand_a,
                               core=built.hybrid.core)
    if grand and not wet:
        from cufep.workflow import planned_iterations

        s = rcfg.sampling
        plan = planned_iterations(s.time_per_iteration_ps, timestep_fs, s.equilibration(leg), s.production(leg))
        more["grandfep_equilibration_steps"] = plan.n_equilibration * plan.steps_per_iteration
    settings = hybrid_settings(rcfg, leg, built.edge_dir)
    if "charge" in settings:
        from cufep.alchemy.charge import heavy_solute, total_charges
        from cufep.rbfe.states import PROTOCOL

        more["charge_totals"] = total_charges(built.hybrid.system, [PROTOCOL.state_from_dict(s) for s in states])
        if settings["charge"]["method"] != "mapped_core":
            more["charge_solute"] = heavy_solute(built.prep["topology"], built.prep["solute"])
    return LegSpec(name=name, system_xml=built.xml, states=states, n_atoms=built.hybrid.system.getNumParticles(),
                   protocol=HYBRID, backend=backend, precision=_precision(rcfg, backend),
                   platform=rcfg.backend.platform, temperature_K=rcfg.thermodynamics.temperature_K,
                   pressure_bar=None if gcmc is not None else rcfg.thermodynamics.pressure_bar,
                   barostat="none" if gcmc is not None else barostat,
                   barostat_frequency=rcfg.dynamics.barostat_frequency, exchange=rcfg.sampling.exchange,
                   friction_per_ps=rcfg.dynamics.friction_per_ps, timestep_fs=timestep_fs,
                   steps_per_iteration=steps_per_iteration, cpu_threads=rcfg.resources.cpu_threads_per_worker,
                   box_safety=1.3 if barostat == "membrane" and gcmc is None else None,
                   settings=settings, gcmc=gcmc, relocation=swap, flip=built.flip,
                   **more)


def check_rest2_windows(schedule, source) -> None:
    """The peak in the settings alone does not imply that any replica is heated."""
    from cufep.engine.protocol import HYBRID

    if schedule.protocol != HYBRID:
        return  # The leg checks the protocol separately.
    try:
        schedule.check_arrays()
    except ValueError as exc:
        raise WorkflowError(f"Invalid lambda schedule for {source}: {exc}. Use --reschedule") from exc
    if schedule.rest2_scale > 1 and not any(
            0 < s.lambda_hybrid < 1 and s.rest2_scale > 1 for s in schedule.states[1:-1]):
        raise WorkflowError(f"REST2 is enabled for {source} but no intermediate window has a scale above 1. "
                            "Use --reschedule with at least 3 windows including the two endpoints")


def check_hybrid_path(rcfg, schedule, source) -> None:
    """Check the saved path and ladder before using either a leg's own or its solvent leg's windows."""
    from cufep.engine.protocol import HYBRID
    from cufep.rbfe.states import hybrid_states_from_lambdas

    if schedule.protocol != HYBRID:
        return  # The leg checks the protocol separately.
    path = getattr(getattr(rcfg, "alchemy", None), "lambda_path", "openfe")
    rest2 = getattr(getattr(rcfg, "sampling", None), "rest2", None)
    ladder = getattr(rest2, "schedule", "lambda_linear")
    saved = schedule.provenance
    if (saved.get("lambda_path", "openfe") != path or saved.get("rest2_schedule", "lambda_linear") != ladder
            or any(st.three_stage != (path == "grandfep") for st in schedule.states)):
        raise WorkflowError(f"{source}: different RBFE lambda path or REST2 schedule. Use --reschedule")
    if path == "openfe" and ladder == "lambda_linear" and saved.get("placement") != "als_then_bar":
        return  # Keep support for older user-supplied windows with individual scales.
    try:
        expected = hybrid_states_from_lambdas(schedule.stage_lambda, schedule.rest2_scale,
                                              lambda_path=path, rest2_schedule=ladder)
    except ValueError as exc:
        raise WorkflowError(f"{source}: invalid RBFE ladder: {exc}. Use --reschedule") from exc
    if any(st.lambda_hybrid != ref.lambda_hybrid or st.rest2_scale != ref.rest2_scale
           for st, ref in zip(schedule.states, expected, strict=True)):
        raise WorkflowError(f"{source}: states differ from the saved RBFE lambda path or REST2 schedule. "
                            "Use --reschedule")


def check_bar_placement(rcfg, schedule, source, leg: str) -> None:
    """Check the placement inputs and the measured-to-final lambda history, including copied schedules."""
    adaptive = getattr(getattr(rcfg, "lambda_schedule", None), "adaptive", None)
    requested = getattr(adaptive, "uses_bar", False)
    saved = schedule.provenance
    if not requested and saved.get("method") != "bar" and saved.get("placement") != "als_then_bar":
        return  # existing non-BAR schedules are retained as before
    if requested and schedule.mode == "adaptive":
        from cufep.rbfe.bar_sampling import als_history_matches, bar_settings

        expected = bar_settings(rcfg, leg)
        try:
            if (all(saved.get(key) == value for key, value in expected.items())
                    and als_history_matches(rcfg, saved, inherited=leg != saved["bar_source_leg"])
                    and _bar_history_matches(schedule, rcfg)):
                return
        except (TypeError, ValueError, ArithmeticError):
            pass  # malformed values in the saved measurements
    raise WorkflowError(f"{source}: saved and requested BAR placement differ. Use --reschedule to replace the windows")


def _bar_history_matches(schedule, rcfg):
    """A final unevaluated proposal and an early stop have different last records."""
    temperature_K = rcfg.thermodynamics.temperature_K
    saved = schedule.provenance
    history = saved.get("bar_history")
    if not isinstance(history, list) or not 1 <= len(history) <= saved["bar_iterations"]:
        return False
    windows = saved["initial_lambda"]["morph"]
    from cufep.alchemy.bar_placement import placement_from_measurements

    n = len(windows)
    frames = round(saved["bar_window_ps"] / saved["bar_exchange_ps"])
    if saved.get("initial_windows") != {"morph": n} or saved.get("windows_simulated") != n * len(history):
        return False
    if "als" in saved:
        from cufep.steps import md_steps
        from cufep.workflow import gcmc_in

        # Only an independent all-water preparation can recover at a shorter step than ALS.
        dt = saved.get("bar_timestep_fs")
        source, als_dt = saved["bar_source_leg"], saved["als"]["timestep_fs"]
        independent = gcmc_in(rcfg, source) and rcfg.sampling.water_switch is None
        if type(dt) not in (float, int) or not 0 < dt <= als_dt or (not independent and dt != als_dt):
            return False
        frames, steps = rcfg.lambda_schedule.adaptive.bar_steps(source, dt,
                                                               barostat_frequency=rcfg.dynamics.barostat_frequency)
        if (saved.get("window_ps_integrated") != frames * steps * dt / 1000.
                or saved.get("equilibration_ps_integrated") != 0.
                or saved.get("bar_start_ps") != md_steps(START_MD_PS, dt) * dt / 1000.):
            return False
    for i, record in enumerate(history):
        if not isinstance(record, dict) or record.get("iteration") != i or record.get("lambda") != windows:
            return False
        counts, discarded = record.get("samples"), record.get("equilibration_frames")
        if any(not isinstance(v, list) or len(v) != n for v in (counts, discarded)):
            return False
        if any(type(c) is not int or type(d) is not int or c < 1 or d < 0 or c + d > frames
               for c, d in zip(counts, discarded, strict=True)):
            return False
        raw, overlaps = record.get("raw_errors_kT"), record.get("overlaps")
        if any(not isinstance(v, list) or len(v) != n - 1 for v in (raw, overlaps)):
            return False
        if any(x is not None and type(x) not in (int, float) for x in raw + overlaps):
            return False
        try:
            _, expected = placement_from_measurements(np.asarray(windows, dtype=float), np.asarray(raw, dtype=float),
                                                       np.asarray(overlaps, dtype=float), discarded, counts,
                                                       temperature_K, **saved["bar_options"])
        except (TypeError, ValueError, ArithmeticError):
            return False
        if any(record.get(key) != value for key, value in expected.items()):
            return False
        if record.get("status") == "balanced":
            if i != len(history) - 1 or "new_lambda" in record or saved.get("status") != "balanced":
                return False
            break
        if record.get("status") != "redistributed":
            return False
        windows = record.get("new_lambda")
        if (not isinstance(windows, list) or len(windows) != n
                or not all(type(x) in (int, float) and 0 <= x <= 1 for x in windows)
                or not all(a < b for a, b in zip(windows, windows[1:]))):
            return False
    else:
        if len(history) != saved["bar_iterations"] or saved.get("status") != "iteration limit":
            return False
    return windows == schedule.stage_lambda == [s.lambda_hybrid for s in schedule.states]


def check_switching_step(rcfg, leg: str, timestep_fs: float) -> None:
    """Check the effective step after pre-equilibration and recovery, including saved starts."""
    if _grandfep(rcfg, leg) and timestep_fs != 4:
        raise WorkflowError("GrandFEP requires a 4 fs step after pre-equilibration")


def check_leg_reuse(rcfg, edge_dir: Path, leg: str, repeat: int) -> None:
    """Before a run writes or samples anything: the lambda windows and the samples (or the checkpoint of their
    start) that the directory of a leg holds must be ones this run can go on from. The checks the leg makes where
    it uses the files (:func:`run_hybrid_leg`: the settings its windows were chosen with, and every condition of
    its samples with the checksum of the System, for which the hybrid System of this run is built), made first
    from the files alone, so that a run that will be refused leaves the directory, its record of the configuration
    and the results of its legs as they were. Second review of PR #21: a finished edge run again with another
    chemical potential of water, or a run of an earlier version of the hybrid continued, was refused by its legs
    after the run had replaced ``resolved_config.yaml`` and the legs had set their results aside. Raises
    WorkflowError or ConditionsError."""
    from cufep.engine.leg import check_kept_windows, start_conditions
    from cufep.sampling.storage import other_conditions, stored_conditions
    from cufep.workflow import (
        _choose_backend,
        _schedule_of_this_leg,
        check_no_unfinished_archive,
        check_windows_settings,
        gcmc_in,
        has_starts_of,
        kept_time_step,
        planned_iterations,
        settings_differences,
        start_record_of,
        starts_are_of,
    )

    leg_dir = Path(edge_dir) / f"repeat_{repeat}" / leg
    # (before the windows are looked for: an archive begun and not completed holds them; review of 97b74b9)
    check_no_unfinished_archive(leg_dir, leg, repeat, False, "--edge and --leg restrict a run to it")
    sched_file, start_file, hrex = leg_dir / "schedule.yaml", leg_dir / "start_configs.npz", leg_dir / "hrex"
    if not sched_file.exists():
        return                 # no windows yet (samples without their windows: check_samples_have_their_windows)
    quiet = lambda _message: None                                    # noqa: E731  the leg logs it when it runs
    settings = hybrid_settings(rcfg, leg, edge_dir)
    from cufep.alchemy.gamd_schedule import check_config

    schedule = _schedule_of_this_leg(sched_file, leg, STAGES)
    try:
        check_config(schedule, rcfg.sampling.gamd)
    except ValueError as exc:
        raise WorkflowError(f"{sched_file}: {exc}. Nothing was changed. Use --reschedule") from exc
    rest2_scale = rcfg.sampling.rest2.scale if rcfg.sampling.rest2.scale > 1.0 else 1.0
    from cufep.alchemy.schedule import rest2_scale_differs, scale_named

    if rest2_scale_differs(schedule.rest2_scale, rest2_scale):
        raise WorkflowError(f"the lambda schedule in {sched_file} was made with a REST2 scale of "
                            f"{scale_named(schedule.rest2_scale)} but sampling.rest2.scale is "
                            f"{scale_named(rcfg.sampling.rest2.scale)}. Nothing was changed. Use the same value, or "
                            "start the leg anew with --reschedule.")
    check_rest2_windows(schedule, sched_file)
    check_hybrid_path(rcfg, schedule, sched_file)
    check_bar_placement(rcfg, schedule, sched_file, leg)
    n_stored, conditions = stored_conditions(hrex)
    if settings.get("charge") and (hrex / "checkpoint.npz").exists():
        from cufep.alchemy.charge import check_charge_checkpoint
        from cufep.sampling.storage import recorded_conditions

        saved = conditions or recorded_conditions(hrex) or {}
        if (saved.get("settings") or {}).get("charge") != settings["charge"]:
            raise WorkflowError(f"{hrex}: charge treatment of the checkpoint changed")
        check_charge_checkpoint(hrex, saved)

    def backend_of_leg(built=None):
        # As in chosen_backend, keep the backend of existing samples. A retained set of starts
        # without samples must match the effective choice, including fallback, before any write.
        if n_stored:
            return str((conditions or {}).get("backend") or rcfg.backend.name)
        if rcfg.backend.name == "openmm":
            return "openmm"
        if built is None:
            built = build_leg(rcfg, Path(edge_dir), leg)
        # The leg has no GPU yet. Ask the plugin on the first GPU of the run (review of 5ba5c8a).
        gpus = rcfg.resources.gpus
        return _choose_backend(rcfg, built.hybrid.system, quiet,
                               int(gpus[0]) if isinstance(gpus, list) and gpus else None)[0]

    grand = _grandfep(rcfg, leg)
    if grand:
        from cufep.rbfe.water_start import check_starts
        from cufep.workflow import stored_windows

        with _reading_window_file(start_file):
            stored = stored_windows(leg_dir, leg, STAGES, _window_settings(rcfg, leg, edge_dir), quiet)
        if stored is not None:
            check_starts(stored[1], stored[2], gcmc_in(rcfg, leg), backend_of_leg())
            if rcfg.alchemy.ligand_lj_lrc and gcmc_in(rcfg, leg):
                _check_fixed_cell(leg_dir, stored[1][1][0], common_cell=True)
        else:
            _require_water_starts(hrex)
    if "gamd" in schedule.provenance or settings.get("charge"):
        with _reading_window_file(start_file):
            has_starts_of(leg_dir, schedule)
    if start_file.exists():
        with _reading_window_file(start_file):
            made = start_record_of(start_file)
        if starts_are_of(made, schedule):                  # start configurations of other windows are made again
            # (the windows and their start configurations are made without terminal flip moves: their record
            # holds the settings without them)
            check_windows_settings(made, _window_settings(rcfg, leg, edge_dir), start_file, quiet)
    equil_file = leg_dir / "equil.npz"
    if n_stored == 0:
        # check_pre_equilibrations checks an existing file. Without one, even a checkpoint
        # with start configurations can require the lower step for the new pre-equilibration.
        if leg == "complex" and rcfg.sampling.water_switch is not None and not equil_file.exists():
            check_switching_step(rcfg, leg, kept_time_step(rcfg, leg_dir))
        # Window starts alone already fix the volume used by the dispersion correction.
        # A new NPT pre-equilibration would not reconstruct a missing one at that volume.
        if rcfg.alchemy.ligand_lj_lrc and gcmc_in(rcfg, leg) and not grand:
            box = None
            if equil_file.exists():
                with np.load(equil_file) as eq:
                    box = eq["box"]
            _check_fixed_cell(leg_dir, box)
        # no samples. A leg stopped at the checkpoint of the start of its replica exchange, whose start
        # configurations are made again, holds the conditions recorded with that checkpoint against those of this
        # run (check_kept_windows in run_hybrid_leg), as it does those of samples: they are compared here too
        # (third review of PR #21: such a leg of a System this version builds otherwise was refused after the run
        # had replaced resolved_config.yaml). With its start configurations the replica exchange takes the
        # conditions of this run for a leg without samples (LegStorage.check_conditions)
        with _reading_window_file(start_file):
            if not (hrex / "checkpoint.npz").exists():
                return
            if not settings.get("charge") and has_starts_of(leg_dir, schedule):
                return
        conditions = start_conditions(leg_dir)
    if conditions is None:
        raise WorkflowError(f"the samples in {hrex} do not record their conditions; nothing was changed")
    # the settings first: no System has to be built to compare them
    if isinstance(conditions.get("settings"), dict):
        differing = settings_differences(conditions["settings"], settings)
        if differing:
            raise other_conditions(n_stored, hrex, differing)
    # then every condition, with the checksum of the System this run would sample: the hybrid System is built
    if equil_file.exists():
        with np.load(equil_file) as eq:
            timestep_fs = float(eq["timestep_fs"])
    elif n_stored:
        raise WorkflowError(f"{hrex} holds samples of this leg but {equil_file}, which they started from, is not "
                            "there. Nothing was changed; run the calculation in a new output.dir")
    else:
        # a leg without samples makes its pre-equilibration again, at the time step of the configuration or at
        # the lowered one its start checkpoint was made with (cufep.workflow.kept_time_step)
        timestep_fs = kept_time_step(rcfg, leg_dir)
    built = build_leg(rcfg, Path(edge_dir), leg)
    gcmc = hybrid_gcmc(rcfg, built, leg, quiet)
    if gcmc is not None and rcfg.alchemy.ligand_lj_lrc:
        if grand and stored is not None:
            fixed_box_system(rcfg, built, gcmc, stored[1][1][0], leg_dir)
        elif not grand and equil_file.exists():
            with np.load(equil_file) as eq:
                fixed_box_system(rcfg, built, gcmc, eq["box"], leg_dir)
    plan = planned_iterations(rcfg.sampling.time_per_iteration_ps, timestep_fs, rcfg.sampling.equilibration(leg),
                              rcfg.sampling.production(leg))
    backend = backend_of_leg(built)
    spec = hybrid_leg_spec(rcfg, built, gcmc, leg, f"{Path(edge_dir).name}/r{repeat}/{leg}",
                           [state.to_dict() for state in schedule.states], backend, timestep_fs,
                           plan.steps_per_iteration, trajectory=_trajectory_spec(rcfg, built, gcmc))
    check_kept_windows(leg_dir, schedule, spec.conditions())


def leg_reuse_problem(config: dict, edge_dir: str, leg: str, repeat: int) -> str | None:
    """:func:`check_leg_reuse` for a process of its own (the legs of a run are checked at the same time): the
    refusal as text, or None."""
    from cufep.rbfe.config import RbfeConfig
    from cufep.sampling.storage import ConditionsError

    try:
        check_leg_reuse(RbfeConfig.model_validate(config), Path(edge_dir), leg, repeat)
    except (WorkflowError, ConditionsError) as exc:
        return str(exc)
    return None


class SolventLegEnded(WorkflowError):
    """The solvent leg of an edge, whose windows the complex leg waits for, ended for good without them. It stops the
    complex leg and does not start it again in a new process, whatever the error of the solvent leg it names (review
    of 00ed004: the text of a fault of the solvent leg, 719 or 807, started the complex leg again three times)."""

    stops_the_leg = True


def _windows_there(solvent: Path) -> bool:
    """Whether the solvent leg has windows to give: both their files there. Windows that a run determines again are set
    aside as their leg is begun, before its process starts (:mod:`cufep.scheduler`), so that what is there is of this
    run, or of a solvent leg that goes on from it (review of 97b74b9: a rule of the times of the files took the windows
    of this run, written before the solvent leg was started again in a new process, for windows of a run before)."""
    try:
        return all(path.stat() is not None for path in (solvent / "schedule.yaml", solvent / "start_configs.npz"))
    except OSError:
        return False


def _schedule_from_solvent(rcfg, edge_dir: Path, repeat: int, log, control=None):
    """The windows of the solvent leg of the edge, when it has them; waits for them. The solvent leg is read by the one
    reader of the state of a leg (:func:`cufep.workflow.leg_state`, its own records: its error and the copies of it
    outside its directory), before any window is taken: one that failed for good ends this leg, whatever windows its
    directory holds (review of 97b74b9: the windows of a run before were taken; a failure whose error.json could not be
    written, recorded in its copies, kept this leg waiting). No windows come from a solvent leg that the scheduler does
    not run in this run (:meth:`cufep.workflow.JobControl.leg_of_this_run`), and this leg ends at once. On the CPU the
    legs run one after the other, the solvent leg of the repeat before this one: windows that are not there after
    UNREADABLE_LOOKS looks will not come, and this leg ends (review of 97b74b9: it waited for ever)."""
    from cufep.alchemy.schedule import Schedule
    from cufep.workflow import leg_state, link_on_the_way

    solvent = Path(edge_dir) / f"repeat_{repeat}" / "solvent"
    root = Path(edge_dir).parents[1] if Path(edge_dir).parent.name == "edges" else Path(edge_dir)
    told, unreadable, restarting, idle = False, 0, 0, 0
    while True:
        # the scheduler tells the end of a leg it does not start again, also where its files could not say it
        # (review of 16f5af5: an error that could not be written left this leg waiting for ever)
        ended_for_good = control.leg_ended(solvent) if control is not None else None
        if ended_for_good is not None:
            raise SolventLegEnded("the solvent leg of this edge failed before it had its windows, and is not started "
                                f"again (the scheduler: {ended_for_good[:300]})")
        # the way to its windows, from the output directory down, before anything of them is read (review of
        # 8913d6d: the windows of a solvent leg whose directory was a link to another place were taken)
        link = next((p for p in (link_on_the_way(root, solvent / name)
                                 for name in ("schedule.yaml", "start_configs.npz")) if p), None)
        if link is not None:
            raise SolventLegEnded(f"the windows of the solvent leg of this edge are not of this output directory: "
                                  f"{link}")
        state, data = leg_state(solvent, root=False)
        # a solvent leg the scheduler does not run in this run gives what it has now, and nothing later: no start of it
        # is waited for (review of 8913d6d: a complex leg waited 89 looks for a start that never came)
        of_this_run = getattr(control, "leg_of_this_run", None)
        alone = of_this_run is not None and of_this_run(solvent) is False
        if alone and state == "failed" and not data.get("interrupted"):
            raise SolventLegEnded(f"the solvent leg of this edge failed and is not run in this run ({solvent}: "
                                f"{str(data.get('error'))[:300]}): run it too")
        if state == "failed" and not data.get("interrupted"):
            if data.get("unreadable"):
                unreadable += 1
                if unreadable >= UNREADABLE_LOOKS:
                    raise SolventLegEnded(f"the records of the solvent leg of this edge ({solvent}) cannot be read in "
                                        f"{unreadable} looks {WAIT_SECONDS:g} s apart: whether that leg goes on in a "
                                        "new process is not known")
            elif data.get("new_process") and control is not None:
                # a solvent leg that the scheduler starts again in a new process goes on: its error says so
                # (new_process, cufep.workflow.write_leg_error); only one that failed for good ends this leg (review of
                # 7da8871: a solvent leg started again after a fatal GPU error ended the complex leg that waited)
                restarting += 1
                if restarting >= RESTART_LOOKS:
                    raise SolventLegEnded(f"the solvent leg of this edge says it is started again in a new process "
                                        f"({solvent}), and no new process began in {restarting} looks "
                                        f"{WAIT_SECONDS:g} s apart")
            else:
                raise SolventLegEnded(f"the solvent leg of this edge failed before it had its windows ({solvent}: "
                                    f"{str(data.get('error'))[:300]})")
        else:
            unreadable = restarting = 0
            if _windows_there(solvent):
                schedule = Schedule.load(solvent / "schedule.yaml")
                check_rest2_windows(schedule, solvent / "schedule.yaml")
                check_hybrid_path(rcfg, schedule, solvent / "schedule.yaml")
                check_bar_placement(rcfg, schedule, solvent / "schedule.yaml", "solvent")
                schedule.notes.append("the windows of the solvent leg (lambda_schedule.adaptive.legs: solvent)")
                return schedule
            if alone:
                raise SolventLegEnded(f"the solvent leg of this edge ({solvent}) has no windows and is not run in this "
                                    "run: run it too (lambda_schedule.adaptive.legs: solvent)")
            if control is None or state == "finished":
                # nothing makes them now: on the CPU the solvent leg ran before this one, and one that finished
                # without its windows gives none
                idle += 1
                if idle >= UNREADABLE_LOOKS:
                    raise SolventLegEnded(f"the solvent leg of this edge ({solvent}) ended without its windows")
        if not told:
            log("waiting for the lambda windows of the solvent leg (lambda_schedule.adaptive.legs: solvent)")
            told = True
            if control is not None:
                control.serial()
        time.sleep(WAIT_SECONDS)


def relaxed_starts(run, spec, schedule, start, system):
    """Minimise each window before running its short MD on the backend of the leg.

    A very large force can make LocalEnergyMinimizer use the CPU platform, where
    the plugin has no kernels. Only this zero-MD pass requires stock OpenMM.
    A stock leg can minimise and run MD in the same Context. Otherwise carry each
    window's positions, cell, velocities and any water mask into the second pass,
    for both BAR placement and production starts.
    """
    from cufep.engine.leg import starts_from
    from cufep.workflow import _precision

    run.log(f"{len(schedule.states)} windows: minimisation on openmm, "
            f"then {START_MD_PS:g} ps per window on {spec.backend}")
    if spec.backend == "openmm":
        return starts_from(run, spec, schedule, start, system, spec.n_atoms, MINIMIZE_STEPS, START_MD_PS)
    stock = replace(spec, backend="openmm", precision=_precision(run.cfg, "openmm"))
    minimized = starts_from(run, stock, schedule, start, system, spec.n_atoms, MINIMIZE_STEPS, 0.)
    return starts_from(run, spec, schedule, minimized, system, spec.n_atoms, 0, START_MD_PS)


def run_hybrid_leg(job: EdgeLegJob) -> dict:
    """Run (or resume, or extend) one leg of an edge and return its result."""
    from cufep.alchemy.schedule import AlsSettings, schedule_from_windows
    from cufep.engine.leg import (
        adaptive_windows,
        check_kept_windows,
        chosen_backend,
        finish_leg,
        goes_on_from_its_samples,
        kept_start_record,
        leg_context,
        open_leg,
        pre_equilibrated,
        precalculation_start_record,
        record_of_kept_windows,
        refuse_samples_without_windows,
        start_of_the_process,
        starts_as_a_precalculation,
    )
    from cufep.mps import thread_percentage
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.states import hybrid_states_from_lambdas
    from cufep.workflow import (
        _schedule_of_this_leg,
        planned_iterations,
        publish_windows,
        sample_leg,
        stored_windows,
    )

    rcfg = RbfeConfig.model_validate(job.config)
    # the pre-equilibration the leg has, before the leg sets anything aside (--reschedule): the check of the run
    # before it wrote anything, made again here with the same records (check_equil_terms)
    check_equil_terms(Path(job.leg_dir) / "equil.npz", rcfg)
    run = open_leg(job, rcfg)
    leg_dir, log, seed = run.leg_dir, run.log, run.seed
    edge_dir = Path(job.edge_dir)
    built = build_leg(rcfg, edge_dir, job.leg, log)
    run.gamd = built.gamd
    gcmc = hybrid_gcmc(rcfg, built, job.leg, log)
    hybrid, prep, barostat = built.hybrid, built.prep, built.barostat
    n_atoms = hybrid.system.getNumParticles()
    is_complex = job.leg == "complex"
    rest2 = rcfg.sampling.rest2
    rest2_scale = rest2.scale if rest2.scale > 1.0 else 1.0
    log(f"hybrid: {len(hybrid.core)} core atoms, {len(hybrid.unique_old)} unique to "
        f"{built.info['ligand_a']}, {len(hybrid.unique_new)} unique to {built.info['ligand_b']}; "
        + ("REST2 off" if rest2_scale <= 1.0 else
           (f"REST2 on the {len(hybrid.rest2_ligand_atoms)} of the {len(hybrid.ligand_atoms)} atoms of the ligand "
            "that the transformation changes" if rest2.region == "perturbed" else
            f"REST2 on the ligand and {len(built.hot_atoms)} atoms of {len(built.hot_residues)} residues "
            f"({' '.join(built.hot_residues)})") + f", {rest2_scale:g} times the temperature in the middle"))

    # ---- 1. pre-equilibration of the hybrid System at lambda 0 ---------------------------------
    eq, _recorded = pre_equilibrated(run, prep, hybrid.system, barostat, built.membrane_info)
    timestep_fs = float(eq["timestep_fs"])
    check_switching_step(rcfg, job.leg, timestep_fs)
    start = (np.asarray(eq["positions"]), np.asarray(eq["box"]), np.asarray(eq["velocities"]))
    grand = _grandfep(rcfg, job.leg)
    if not grand:
        # Conventional GC fixes the cell here. GrandFEP GC fixes it after restrained NPT in every window.
        fixed_box_system(rcfg, built, gcmc, start[1], leg_dir)

    # ---- 2. backend -------------------------------------------------------------------------------
    backend_name = chosen_backend(run, hybrid.system)
    iteration_ps = rcfg.sampling.time_per_iteration_ps
    plan = planned_iterations(iteration_ps, timestep_fs, rcfg.sampling.equilibration(job.leg), job.production_ns)
    n_equil, n_prod = plan.n_equilibration, plan.n_production
    ckpt_stride = max(1, int(round(rcfg.sampling.checkpoint_interval_ps / iteration_ps)))
    atoms = list(prep["topology"].atoms())
    frame_atoms = prep["solute"] if is_complex else list(hybrid.ligand_atoms)
    where = {a: i for i, a in enumerate(frame_atoms)}
    frame_ligand = [where[i] for i in hybrid.atoms_a if atoms[i].element is not None and atoms[i].element.symbol != "H"]
    frame_ca = [where[i] for i in prep["protein"] if atoms[i].name == "CA" and i in where] if is_complex else []
    # the settings the samples and the windows of the leg depend on beyond its System
    # (the terminal flip moves are not among them: the windows and their start configurations are made without
    # the moves, and a leg keeps them when the setting changes; the samples record the moves, hybrid_leg_spec)
    settings = _window_settings(rcfg, job.leg, built.edge_dir)
    path_options = {"lambda_path": rcfg.alchemy.lambda_path, "rest2_schedule": rest2.schedule}
    ends = [st.to_dict() for st in hybrid_states_from_lambdas([0.0, 1.0], 1.0, **path_options)]
    trajectory = None

    def spec_of(states: list[dict], backend: str, *, production=False, **more):
        return hybrid_leg_spec(rcfg, built, gcmc, job.leg, job.tag, states, backend, timestep_fs,
                               plan.steps_per_iteration, preparing_windows=not production,
                               mps_thread_percentage=thread_percentage(job.oversubscription), **more)

    def production_spec(schedule, backend):
        nonlocal trajectory
        if trajectory is None:
            trajectory = _trajectory_spec(rcfg, built, gcmc)
        return spec_of([st.to_dict() for st in schedule.states], backend, production=True, seed=seed + 17,
                       frame_atoms=frame_atoms, frame_ligand=frame_ligand, frame_ca=frame_ca, trajectory=trajectory)

    def als_of_leg() -> AlsSettings:
        """The settings of a precalculation of this leg (``lambda_schedule.adaptive``)."""
        a = rcfg.lambda_schedule.adaptive
        return AlsSettings(overlap_threshold=a.overlap_threshold, overlap_matrix=a.overlap_matrix,
                           candidates=a.candidates, initial_windows={"morph": a.initial_windows},
                           window_ps=a.window(job.leg), equilibration_ps=a.equilibration(job.leg),
                           sample_interval_ps=a.sample_interval_ps, start_configurations=a.start_configurations,
                           walk_ps=a.walk_ps, max_windows=a.max_windows, rest2_scale=float(rest2_scale),
                           retain_overlap=a.placement == "als_then_bar", **path_options)

    def starts_of_given_windows(schedule, backend: str) -> tuple[list, dict]:
        """The start configurations of windows that the leg does not choose itself, and how they were made
        (``lambda_schedule.start_configurations``): from the end of the pre-equilibration
        (:func:`relaxed_starts`), or as a precalculation of adaptive lambda scheduling starts the windows
        of its first iteration (:func:`cufep.engine.leg.starts_as_a_precalculation`: on the backend of the leg,
        without a minimisation, as the precalculation), so that such windows and windows the precalculation chose
        differ in their lambda values alone."""
        if rcfg.lambda_schedule.start_configurations == "pre_equilibration":
            # Water can overlap atoms unique to B, which do not interact at lambda 0.
            spec = spec_of(ends, backend, seed=seed + 29)
            cfgs = relaxed_starts(run, spec, schedule, start, hybrid.system)
            return cfgs, {"start_configurations": PRE_EQUILIBRATION_START, "start_md_ps": START_MD_PS,
                          "minimize_steps": MINIMIZE_STEPS, "start_backend": spec.backend}
        als = als_of_leg()
        pool_spec = spec_of(ends, backend, seed=seed + 23)
        ctx, integ = leg_context(pool_spec, hybrid.system, start[1], start[0], start[2], run.device0, seed,
                                 start=start_of_the_process(run.job), log=log)
        cfgs = starts_as_a_precalculation(run, pool_spec, ctx, integ, schedule, als, n_atoms)
        del ctx, integ
        return cfgs, precalculation_start_record(als, timestep_fs)

    def check_scale(schedule) -> None:
        from cufep.alchemy.schedule import rest2_scale_differs, scale_named

        if rest2_scale_differs(schedule.rest2_scale, rest2_scale):
            raise WorkflowError("the lambda schedule of this leg was made with a REST2 scale of "
                                f"{scale_named(schedule.rest2_scale)} but sampling.rest2.scale is "
                                f"{scale_named(rest2.scale)}")
        check_rest2_windows(schedule, job.leg)
        check_hybrid_path(rcfg, schedule, leg_dir / "schedule.yaml")
        check_bar_placement(rcfg, schedule, leg_dir / "schedule.yaml", job.leg)

    def run_with(backend: str):
        from cufep.alchemy.gamd_schedule import check_reuse, without_calibration
        from cufep.engine.leg import calibrate_given

        ls = rcfg.lambda_schedule
        # ---- 3. lambda windows ---------------------------------------------------------------
        with _reading_window_file(leg_dir / "start_configs.npz"):
            stored = stored_windows(leg_dir, job.leg, STAGES, settings, log)
        if stored is not None:
            schedule, configs, _made = stored
            check_scale(schedule)
            check_reuse(run, schedule, timestep_fs)
            if grand:
                from cufep.rbfe.water_start import check_starts

                check_starts(configs, _made, gcmc is not None, backend)
            log(f"lambda schedule ({schedule.mode}): the {len(schedule.states)} windows this leg already has")
        else:
            if grand:
                _require_water_starts(leg_dir / "hrex")
            t0 = time.perf_counter()
            a = ls.adaptive
            if (leg_dir / "schedule.yaml").exists():
                # the windows this leg has, without start configurations of them (none, or of other windows): its
                # samples are of these windows, so they are kept and only their start configurations are made
                # again, whatever lambda_schedule asks now (review of PR #18). A schedule that is not one of this
                # leg stops the run here, before anything of the leg is written
                schedule = _schedule_of_this_leg(leg_dir / "schedule.yaml", job.leg, STAGES)
                check_scale(schedule)
                check_reuse(run, schedule, timestep_fs)
                production = production_spec(schedule, backend)
                check_kept_windows(leg_dir, schedule, production.conditions())
                record_of_kept_windows(leg_dir, schedule, settings, log)   # the settings the windows were chosen with
                log(f"lambda schedule ({schedule.mode}): the {len(schedule.states)} windows this leg has, without "
                    "the start configurations of them; they are made again for these windows (the windows are "
                    "kept whatever lambda_schedule asks now; cufep rbfe run --reschedule determines the windows "
                    "again)")
                cfgs, made = starts_of_given_windows(schedule, backend)
                # samples taken up as they were made keep their start (unknown without a record of these windows),
                # and how the file was made now is said apart; samples started anew start from these (reviews of
                # PR #18)
                how = kept_start_record(leg_dir, schedule, settings, {**made, "windows": "those this leg had"},
                                        log)
            elif goes_on_from_its_samples(leg_dir):
                refuse_samples_without_windows(leg_dir)
            elif ls.mode == "fixed":
                values = ls.windows_of(job.leg)
                schedule = schedule_from_windows(STAGES, {"morph": values},
                                                 {"morph": values if isinstance(values, int) else len(values)},
                                                 rest2_scale, **path_options)
                cfgs, made = starts_of_given_windows(schedule, backend)
                how = {**made, "windows": "given"}
            elif a.legs == "each" or job.leg == "solvent":
                schedule = None
                has_ghosts = gcmc is not None and not grand
                if a.uses_als and a.uses_bar:
                    from cufep.rbfe.bar_sampling import check_bar_step

                    # A restarted worker can see a lower step than the preflight of the original run.
                    check_bar_step(rcfg, job.leg, leg_dir, timestep_fs, seed,
                                   is_complex and rcfg.membrane.enabled, has_ghosts)
                if a.uses_als:
                    als = als_of_leg()
                    pool_spec = spec_of(ends, backend, seed=seed + 23)
                    ctx, integ = leg_context(pool_spec, hybrid.system, start[1], start[0], start[2], run.device0, seed,
                                             start=start_of_the_process(run.job), log=log)
                    schedule, cfgs = adaptive_windows(run, pool_spec, ctx, integ, STAGES, als, n_atoms)
                    del ctx, integ
                    if a.uses_bar:
                        from cufep.backends.base import release_runtime_contexts

                        del cfgs  # BAR starts in its own all-water NPT ensemble.
                        release_runtime_contexts(run.log)  # The BAR round can switch to a worker pool (issue #37).
                        if job.control is not None:
                            job.control.serial()  # Return pinned ALS workers before single-device wet NPT.
                if a.uses_bar:
                    from cufep.rbfe.bar_sampling import bar_windows

                    schedule = bar_windows(run, built, backend, start, timestep_fs,
                                           has_ghosts=has_ghosts, als_schedule=schedule)
                    # The last proposal need not have been sampled, and production can use a different cell.
                    cfgs, made = starts_of_given_windows(schedule, backend)
                else:
                    made = {"start_configurations": als.start_configurations,
                            **({"walk_ps": float(als.walk_ps)} if als.start_configurations == "walk" else {})}
                how = {**made, "windows": "chosen by this precalculation"}
            else:
                placement = _schedule_from_solvent(rcfg, edge_dir, job.repeat, log, job.control)
                schedule = without_calibration(placement)
                cfgs, made = starts_of_given_windows(schedule, backend)
                how = {**made, "windows": "those of the solvent leg"}
            check_scale(schedule)
            if rcfg.sampling.gamd.enabled and "gamd" not in schedule.provenance:
                pool_spec = spec_of(ends, backend, seed=seed + 31)
                cfgs = calibrate_given(run, pool_spec, hybrid.system, schedule, cfgs)
            if grand:
                from cufep.rbfe.water_start import prepare_starts

                wet = spec_of([st.to_dict() for st in schedule.states], backend, seed=seed + 41)
                cfgs, how["grandfep_npt"] = prepare_starts(run, built, wet, schedule, cfgs, gcmc)
            record = {**how, "settings": settings, "states": [s.to_dict() for s in schedule.states]}
            configs = publish_windows(leg_dir, schedule, cfgs, record, leg=job.leg, edge=job.edge,
                                      repeat=job.repeat, seed=seed, backend=backend)
            run.timed("lambda_schedule", t0)
            log(f"lambda schedule ({schedule.mode}): {len(schedule.states)} windows in {time.perf_counter() - t0:.0f} s"
                f" ({how['windows']})")
        # ---- 4. replica exchange ----------------------------------------------------------------
        if grand:
            fixed_box_system(rcfg, built, gcmc, configs[1][0], leg_dir)
        spec = production_spec(schedule, backend)
        return sample_leg(spec, leg_dir / "hrex", job, configs, n_equil, n_equil + n_prod, rcfg, log, run.timing,
                          run.timed, ckpt_stride), schedule

    samples, schedule = run_with(backend_name)      # a failure is not repeated on stock OpenMM (owner, 2026-12-15)

    # ---- 5. analysis ---------------------------------------------------------------------------------
    t_analysis = time.perf_counter()
    from cufep.workflow import record_digest

    run_record = {"edge": job.edge, "leg": job.leg, "repeat": job.repeat, "backend": backend_name,
                  "timestep_fs": timestep_fs, "notes": list(run.notes), "origin_not_recorded": [],
                  # the prepared systems of the edge, which the legs of one ddG must share (edge_result)
                  "prepared_systems_sha256": record_digest(built.info.get("made_from")),
                  "rest2": {"scale": float(rest2_scale), "hot_protein_atoms": len(built.hot_atoms),
                            "hot_residues": built.hot_residues, "torsion_terms_scaled": hybrid.rest2_torsions,
                            "boundary_torsions_scaled": hybrid.boundary_terms,
                            "scale_of_window": [float(st.rest2_scale) for st in schedule.states],
                            **rest2_ligand_record(hybrid)}}
    result = hybrid_leg_result(leg_dir, rcfg, run_record, built, samples=samples, schedule=schedule)
    run.timed("analysis", t_analysis)
    finish_leg(run, result, backend_name, n_atoms, {"edge": job.edge})
    a = result["analysis"]
    log(f"dG(A -> B, {job.leg}) = {result['delta_g'] / KCAL:.2f} ± {result['delta_g_error'] / KCAL:.2f} kcal/mol; "
        f"min overlap {a['min_overlap']:.3f}, fewest independent samples in a window "
        f"{a['effective_samples_per_state']:.0f}, round trips {a['round_trips']}")
    return result


def rest2_ligand_record(hybrid) -> dict:
    """With the perturbed region of REST2, the hot atoms of the ligand of a leg as numbers: how many of its atoms
    are hot, which core atoms (atoms of the hybrid System), and the largest difference of the charge of a cold atom
    between the two ligands (the charge does not decide which atoms are hot, cufep.rbfe.hybrid.perturbed_atoms)."""
    if not hybrid.rest2 or hybrid.rest2_region != "perturbed":
        return {}
    hot = set(hybrid.rest2_ligand_atoms)
    return {"region": "perturbed", "hot_ligand_atoms": len(hot), "ligand_atoms": len(hybrid.ligand_atoms),
            "hot_core_atoms": sorted(int(i) for i in hot & set(hybrid.core)),
            "largest_charge_change_of_a_cold_atom_e": float(hybrid.rest2_cold_charge_change)}


#: how a leg treated the bonded terms of its dummies where the settings recorded with its samples do not name it:
#: every version before ``alchemy.dummy_bonded_terms`` kept every term, and "all" is not named (hybrid_settings; the
#: record of a pre-equilibration likewise, cufep.workflow.equil_made_with)
DUMMY_TERMS_NOT_NAMED = DUMMY_TERMS_BEFORE_THE_SETTING


def dummy_terms_of(conditions: dict | None) -> str | None:
    """``alchemy.dummy_bonded_terms`` of a leg as the conditions recorded with its samples hold it: the value their
    settings name, every term kept where they name none (:data:`DUMMY_TERMS_NOT_NAMED`); None for conditions
    without recorded settings. The free energy of a leg holds the contribution of its dummies at both ends, which
    is another one with each treatment: only legs of one treatment are subtracted (cufep.rbfe.run)."""
    settings = (conditions or {}).get("settings")
    if not isinstance(settings, dict):
        return None
    alchemy = (settings.get("rbfe") or {}).get("alchemy")
    return str((alchemy if isinstance(alchemy, dict) else {}).get("dummy_bonded_terms", DUMMY_TERMS_NOT_NAMED))


def same_bytes(one: Path, other: Path) -> bool:
    """Whether two files hold the same bytes; False if either cannot be read."""
    try:
        if Path(one).stat().st_size != Path(other).stat().st_size:
            return False
        with open(one, "rb") as a, open(other, "rb") as b:
            while True:
                x, y = a.read(1 << 20), b.read(1 << 20)
                if x != y:
                    return False
                if not x:
                    return True
    except OSError:
        return False


def records_of_the_equil(leg_dir: Path) -> list[tuple[str, str]]:
    """Every record that was made from the pre-equilibration of a leg (``equil.npz`` in ``leg_dir``) and tells how
    the bonded terms of the dummies were treated, as ``(the record, the treatment)``.

    A record is the settings recorded with lambda windows (``start_configs.npz``) or with a replica exchange (its
    samples, or the checkpoint of its start; :func:`dummy_terms_of`: none named, every term kept). The records
    made from the file are wherever cuFEP has put them:

    * in the leg directory: its windows and its replica exchange, and those of a cuPotential run that failed,
      which versions before 2026-12-15 kept in ``hrex_failed_cupotential*/`` when they repeated the leg on stock
      OpenMM (:data:`cufep.workflow.FAILED_BACKEND_DIR`);
    * the same in every archive of the leg (``previous_<n>/``, and ``.previous_<n>.partial/`` of a set-aside that
      was interrupted) that holds a copy of the pre-equilibration identical to the file, byte for byte:
      ``--reschedule`` copies the file into the archive before it moves the records there
      (:func:`cufep.workflow.archive_leg`).

    Both set-asides move a record and never copy or delete one, so the records are the same ones before a
    set-aside, after it, and after an interruption at any step of it; only where they lie changes. An archive
    without such a copy (of an earlier version, or of another pre-equilibration) is not known to be of this file
    and tells nothing. A record that cannot be read tells nothing either: a damaged file of windows is one a leg
    can set aside and make again."""
    from cufep.sampling.storage import recorded_conditions
    from cufep.workflow import FAILED_BACKEND_DIR, start_record_of

    leg_dir = Path(leg_dir)
    equil = leg_dir / "equil.npz"
    archives = sorted(path for pattern in ("previous_*", ".previous_*.partial") for path in leg_dir.glob(pattern)
                      if path.is_dir() and same_bytes(equil, path / "equil.npz"))
    out = []

    def told_in(windows: Path, exchange: Path, where: str) -> None:
        for what, read in (("the lambda windows", lambda: start_record_of(windows) if windows.exists() else None),
                           ("the replica exchange", lambda: recorded_conditions(exchange))):
            try:
                told = dummy_terms_of(read())
            except Exception:  # noqa: BLE001  whatever is wrong with a record, it tells nothing
                told = None
            if told is not None:
                out.append((f"{what} {where}", told))

    for directory in (leg_dir, *archives):
        told_in(directory / "start_configs.npz", directory / "hrex",
                "of the leg" if directory == leg_dir else f"in {directory.name}")
        for failed in sorted(path for path in directory.glob(f"{FAILED_BACKEND_DIR}*") if path.is_dir()):
            told_in(failed / "start_configs.npz", failed, f"in {failed.relative_to(leg_dir)}")
    return out


def check_equil_terms(equil_file: Path, rcfg) -> None:
    """Refuse the pre-equilibration of a leg (``equil.npz``) whose record does not name how the bonded terms of the
    dummies were treated, unless every record made from the file tells that it was made as this run treats them.
    Reads only; a leg without the file has nothing to check.

    A record of this version names the treatment and is held against this run with its other settings
    (:func:`cufep.workflow.check_equil_file`); nothing else is read for such a file. One without the name is of a
    version that did not record it: every version before ``alchemy.dummy_bonded_terms`` kept every term, and the
    versions between the setting and the record ran either. What such a file was made with is told by the records
    that were made from it (:func:`records_of_the_equil`). If none tells it, or one tells another treatment than
    that of this run, the file is not used. The check of the run before it writes anything and the check of the leg
    before it sets anything aside read the same records, and so does a run after an interruption.

    Second review of PR #28: a complex leg stopped after its pre-equilibration with separated terms, by a version
    that did not name them, was continued by a run with every term kept, in the cell of that pre-equilibration.
    Third: the configuration kept in the directory told it for a leg without records, and was that of a run of
    another edge. Fourth: what the records told was handed to the leg by the run, so a leg interrupted after
    ``--reschedule`` had set its windows aside could not be run again (its records were in ``previous_<n>/``, and
    nothing read them there), and the run read the windows of every leg for it, also of a leg whose file names the
    treatment, and stopped at windows that were damaged and to be set aside."""
    import json

    equil_file = Path(equil_file)
    if not equil_file.exists():
        return
    with np.load(equil_file) as eq:
        stored = json.loads(str(eq["made_with"])) if "made_with" in eq.files else None
    if isinstance(stored, dict) and "dummy_bonded_terms" in stored:
        return
    told = records_of_the_equil(equil_file.parent)
    now = str(rcfg.alchemy.dummy_bonded_terms)
    what = (f"the pre-equilibration of this leg in {equil_file} cannot be used again: the file is of a version that "
            "did not record how the bonded terms of the dummies were treated (alchemy.dummy_bonded_terms)")
    if not told:
        raise WorkflowError(
            f"{what}, and no lambda windows or samples that were made from it tell it (those of the leg, or of an "
            "archive previous_<n>/ of the leg that holds this file). Nothing was changed. Remove the file to have "
            "the leg pre-equilibrated again, or run the calculation in a new output.dir.")
    treatments = {treatment for _record, treatment in told}
    records = "; ".join(f"{record}: {treatment}" for record, treatment in told)
    if len(treatments) > 1:
        # (a leg with samples is pre-equilibrated again only when it is started anew: check_leg_reuse)
        raise WorkflowError(
            f"{what}, and the records that were made from it do not tell one treatment ({records}). Nothing was "
            "changed. Remove the file and start the leg anew (--reschedule) to have it pre-equilibrated again, or "
            "run the calculation in a new output.dir.")
    if treatments != {now}:
        raise WorkflowError(
            f"{what}; of the records made from it, {records}, and this run gives {now}. Nothing was changed. A "
            "calculation with other settings needs a new output.dir.")


def flip_numbers(samples: dict, start: int, conditions: dict | None = None) -> dict | None:
    """The terminal flip moves of the iterations from ``start`` on, by lambda window, as numbers without a verdict:
    attempted and accepted, with the rule, the interval and the groups the samples record. None for samples of a
    leg without the moves."""
    if "flips" not in samples:
        return None
    data = np.asarray(samples["flips"][int(start):], dtype=np.int64)
    recorded = ((conditions or {}).get("settings") or {}).get("terminal_flip")
    return {**(dict(recorded) if isinstance(recorded, dict) else {}),
            "attempted": [int(n) for n in data[:, :, 0].sum(axis=0)],
            "accepted": [int(n) for n in data[:, :, 1].sum(axis=0)]}


def md_of_leg(leg_dir: Path, schedule, samples: dict) -> dict:
    """The MD of a leg after its pre-equilibration, as its files record it, in ps as integrated (numbers, no
    verdict): the lambda windows (what the record of the start configurations says made them and their starts: the
    precalculation that chose the windows, with its walk, and the start of windows the leg did not choose or whose
    start configurations were made again), the replica exchange (every window, equilibration and production, as
    stored) and their sum. A part that the files do not record is None, and so is the sum then: the windows of a
    leg that kept windows it had (their record says how the start configurations were made again, not what made
    the windows before). With it a calculation with given windows can be given the MD of one whose precalculation
    chose them (``sampling.production_ns`` of each leg); nothing is derived from it."""
    from cufep.steps import md_steps
    from cufep.workflow import start_record_of

    def recorded(read):
        try:
            return read()
        except (OSError, EOFError, BadZipFile, zlib.error, ValueError, KeyError, TypeError, AttributeError):
            return None

    def windows():
        file = Path(leg_dir) / "start_configs.npz"
        made = start_record_of(file) if file.exists() else {}
        n = len(schedule.states)
        if made.get("windows") == "those this leg had" or "start_configurations_made_again" in made:
            return None
        ps = 0.0
        if "grandfep_npt" in made:
            ps += n * made["grandfep_npt"]["ps_per_window"]
        if "gamd" in schedule.provenance:
            boost = schedule.provenance["gamd"]
            ps += boost["n_calibrated"] * boost["calibration_ps"]
        if made.get("windows") == "chosen by this precalculation":
            placement = schedule.provenance
            if "gamd" in placement.get("als", {}):
                boost = placement["als"]["gamd"]
                ps += boost["n_calibrated"] * boost["calibration_ps"]
            for p in ([placement["als"], placement] if "als" in placement else [placement]):
                first = sum(int(v) for v in p["initial_windows"].values()) - (len(p["initial_windows"]) - 1)
                if p.get("method") == "bar" and "bar_start_ps" in p:
                    ps += first * float(p["bar_start_ps"])
                if p.get("start_configurations") == "walk":
                    dt = float(p["timestep_fs"] if "timestep_fs" in p
                               else samples["attrs"]["conditions"]["timestep_fs"])
                    ps += first * md_steps(float(p["walk_ps"]), dt) * dt / 1000.0
                ps += int(p["windows_simulated"]) * (float(p["window_ps_integrated"])
                                                     + float(p["equilibration_ps_integrated"]))
        # the start of windows the leg did not choose, or start configurations made again for the windows it chose
        # (the record then holds how they were made, cufep.engine.leg.record_the_start_used)
        if "window_md_ps" in made:
            ps += n * (float(made["walk_ps"]) + float(made["window_md_ps"]))
        elif "start_md_ps" in made:
            # the record holds the length that was asked for; each window got whole MD steps of it
            # (cufep.engine.leg.starts_from; review of f3559f6: 10 ps at 3 fs are 3333 steps, 9.999 ps)
            dt = float(samples["attrs"]["conditions"]["timestep_fs"])
            ps += n * md_steps(float(made["start_md_ps"]), dt) * dt / 1000.0
        elif made.get("windows") != "chosen by this precalculation":
            return None
        return float(ps)

    def replica_exchange():
        u = samples["u"]
        return float(u.shape[0] * u.shape[1] * float(samples["attrs"]["iteration_ps"]))

    parts = {"lambda_windows": recorded(windows), "replica_exchange": recorded(replica_exchange)}
    known = all(v is not None for v in parts.values())
    return {**parts, "total": float(sum(parts.values())) if known else None}


def hybrid_leg_result(leg_dir: Path, analysis, run_record: dict, built: HybridLeg | None = None, samples=None,
                      schedule=None, n_equilibration: int | None = None) -> dict:
    """The result of a leg of an edge: the analysis of its samples (:func:`cufep.engine.leg.path_result`), whose
    free energy along the path (``delta_g``) is that of transforming A into B in the leg, and what the hybrid
    topology is made of."""
    from cufep.engine.leg import path_result
    from cufep.workflow import gcmc_numbers, water_moves_of

    result, of = path_result(leg_dir, analysis, run_record, {"edge": run_record.get("edge")}, samples=samples,
                             schedule=schedule, command=RBFE_COMMAND, n_equilibration=n_equilibration)
    # Decoupling diagnostics from the common analysis do not apply to a hybrid leg.
    for fields in (result, result["analysis"]):
        for name in ("lrc_reweight", "lrc_isotropic", "lrc_long_cutoff_nm"):
            fields.pop(name, None)
    alchemy = ((of["conditions"] or {}).get("settings") or {}).get("rbfe", {}).get("alchemy", {})
    if alchemy.get("ligand_lj_lrc"):
        result["lrc_method"] = "hamiltonian"
    conditions = of["conditions"] or {}
    charge = (conditions.get("settings") or {}).get("charge")
    if not charge and ("charge_totals_e" in conditions or "ion_distances" in of["samples"]):
        raise WorkflowError("the charge protocol is missing from the hybrid samples")
    if charge:
        from cufep.alchemy.charge import distance_statistics
        from cufep.rbfe.charge import charge_windows

        windows = charge_windows(conditions)
        distances = distance_statistics(of["samples"], of["first"])
        if charge["method"] != "mapped_core" and (
                not distances or len(distances) != len(windows)
                or any(len(row) != len(charge["atoms"]) for row in distances)):
            raise WorkflowError("missing or inconsistent hybrid ion distances")
        result["charge"] = {"sites": charge, "windows": windows, "distances": distances}
    # the grand canonical moves of water of the production that is analysed, by lambda window (None: none)
    result["gcmc"] = gcmc_numbers(of["samples"], of["first"])
    if "gcmc_site" in (of["conditions"] or {}):
        result["gcmc_site"] = of["conditions"]["gcmc_site"]
    if any((of["conditions"] or {}).get(k) for k in ("gcmc_site", "water_swap_site")):
        from cufep.workflow import start_record_of

        start_file = Path(leg_dir) / "start_configs.npz"
        with _reading_window_file(start_file):
            metadata = start_record_of(start_file).get("grandfep_npt") if start_file.exists() else None
        if metadata is not None:
            if not isinstance(metadata, dict):
                raise WorkflowError(f"{start_file}: invalid grandfep_npt record")
            result["grandfep_npt"] = metadata
    if "water_swap" in (of["conditions"] or {}).get("settings", {}):
        from cufep.workflow import relocation_numbers

        result["water_swap"] = relocation_numbers(of["samples"], of["first"])
        result["water_swap_site"] = of["conditions"].get("water_swap_site")
    if "ncmc" in of["samples"]:
        from cufep.sampling.swap_spec import trial_summary

        result["ncmc"] = trial_summary(of["samples"], of["first"])
    # and what the samples were made with: whether the leg made the moves, and with which chemical potential and
    # standard volume of water. The complex legs of one network must agree in it (cufep.rbfe.run)
    result["water_moves"] = water_moves_of(of["attrs"].get("conditions"))
    # the MD of the leg after its pre-equilibration, as its files record it (None: not recorded)
    if schedule is None and (leg_dir / "schedule.yaml").exists():
        from cufep.alchemy.schedule import Schedule

        schedule = Schedule.load(leg_dir / "schedule.yaml")
    result["md_ps"] = md_of_leg(leg_dir, schedule, of["samples"])
    # the terminal flip moves of the production that is analysed, by lambda window, and what the samples record of
    # the moves (None: the leg made none)
    result["terminal_flip"] = flip_numbers(of["samples"], of["first"], of["conditions"])
    # how the samples treated the bonded terms of the dummies: the two legs of an edge must agree in it before they
    # are subtracted (cufep.rbfe.run.edge_result; review of f3559f6)
    result["dummy_bonded_terms"] = dummy_terms_of(of["conditions"])
    if built is not None:
        h = built.hybrid
        result["hybrid"] = {"ligand_a": built.info["ligand_a"], "ligand_b": built.info["ligand_b"],
                            "core_atoms": len(h.core), "unique_old_atoms": len(h.unique_old),
                            "unique_new_atoms": len(h.unique_new), "lomap_score": built.info.get("lomap_score"),
                            # with alchemy.dummy_bonded_terms: separated, the junctions, the torsion and angle
                            # terms that go to zero at an end and the dihedrals added there
                            # (cufep.rbfe.junctions)
                            "junctions": list(h.junctions), "torsions_off_at_an_end": h.torsions_off_at_an_end,
                            "angles_off_at_an_end": h.angles_off_at_an_end,
                            "torsions_added_at_an_end": h.torsions_added_at_an_end}
    return result
