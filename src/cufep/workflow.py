"""The ABFE workflow: system preparation, one leg of the cycle, and the final combination.

Directory layout under ``output.dir``::

    resolved_config.yaml, auto_report.md
    <ligand>/prep/                    prepared, solvated systems shared by all repeats
    <ligand>/repeat_<n>/<leg>/        equil.npz, restraint.json, schedule.yaml, hrex/, result.json
    <ligand>/result.json              binding free energy over the repeats

Thermodynamic cycle (double decoupling)::

    dG_bind = dG_decouple(solvent) - dG_decouple(complex, incl. restraint on) - dG_release

where ``dG_release`` (negative) is the free energy of releasing the Boresch restraint on
the decoupled ligand into the standard-state volume.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np

from cufep import jsonio
from cufep.config.schema import CommonConfig, Config, GamdConfig, WindowsConfig
from cufep.engine.jobs import Job
from cufep.files import publish, publish_new, publish_npz, publish_text, publish_with

KCAL = 4.184
R_GAS = 8.31446261815324e-3


class WorkflowError(RuntimeError):
    """A step of the workflow cannot continue; the message says what to change."""


class _Log:
    """The log of a run: printed and appended to its file. A record of what happened and nothing more: a line that
    cannot be printed or written is passed over and never raises, so that no decision of a run (a start again, a
    result, the legs of the run that failed) depends on it (review of 499b243: a line that could not be written
    lost the start of a leg again, and the failed legs of a run)."""

    def __init__(self, path: Path | None, prefix: str = "") -> None:
        self.path, self.prefix = path, prefix
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass

    def __call__(self, message: str) -> None:
        try:
            message = str(message)
            if self.prefix and message.startswith(self.prefix):
                message = message[len(self.prefix):]
            line = f"{time.strftime('%H:%M:%S')} {self.prefix}{message}"
        except Exception:  # noqa: BLE001  a line of the log never raises
            return
        try:
            print(line, flush=True)
        except Exception:  # noqa: BLE001
            pass
        if self.path is not None:
            try:
                # appended without following a link, and only to a file of its own: a log that is a link is not
                # written (review of 97b74b9: the lines of the log were appended to the file it led to)
                import stat

                fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o644)
                try:
                    if stat.S_ISREG(os.fstat(fd).st_mode):
                        os.write(fd, (line + "\n").encode())
                finally:
                    os.close(fd)
            except Exception:  # noqa: BLE001
                pass


def never_raising(log):
    """``log`` as a call that never raises: a line of a log is a record, and no decision may depend on it (review of
    499b243). The one wrapper of the logs that the scheduler, the runs and the sets are given."""
    if getattr(log, "never_raises", False):
        return log

    def say(line) -> None:
        try:
            log(line)
        except Exception:  # noqa: BLE001
            pass

    say.never_raises = True
    return say


#: a line printed as a log, which never raises: no decision depends on it (an independent review of 4b61933: the line
#: of a failed leg that could not be printed stopped every leg after it on the CPU)
say = never_raising(lambda line: print(line, flush=True))


def safe_name(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name.strip()) or "ligand"


#: what cuFEP itself writes directly under ``output.dir``; no ligand directory may take one of
#: these names (a source scan in the tests keeps the list complete)
OUTPUT_ROOT_NAMES = frozenset({
    "cache", "cufep.log", "resolved_config.yaml", "resolved_config.refused.yaml", "auto_report.md",
    "protein_prepared.pdb", "summary.json", "summary.csv", "timing.json", "timing_rerun.json",
    "benchmark_report.md", "benchmark_report.csv", "benchmark_report.png", "benchmark_report_ligands.png",
    "frozen_schedules", ".cufep.lock",
    # the records of the units not run and of the failures kept at the root (review of 7d6831a: a ligand could take
    # their names)
    "not_run.json", "excluded_legs.json",
    # the output of a relative run (cufep.rbfe.run) and of its benchmark report (cufep.benchmarks.relative)
    "edges", "network.json", "edges.csv", "ligands.csv", "rbfe_report.md", "rbfe_report.png", "rbfe_report.json",
    "rbfe_report_edges.csv", "rbfe_report_edges.png", "rbfe_report_ligands.csv",
    # a benchmark set as configuration files (cufep.benchmarks.configs): its files and the timing of its compounds
    "configs", "timing",
    # the logs of the MPS daemons of the runs (cufep.mps.LOG_DIR; the owner's review of 1e5f569)
    "mps_log"})


def ligand_dir_name(name: str) -> str:
    """The name of the directory of a ligand under ``output.dir``: its SDF title with every
    character other than letters, digits, ``-``, ``_`` and ``.`` replaced by ``_``. A name that
    would not be a directory of its own there (``.``, ``..``, a hidden name, a name cuFEP uses at
    the root of the output) is refused: ``.`` wrote the ligand's files into the output root and
    ``..`` into its parent (review of PR 1)."""
    safe = safe_name(name)
    if safe in ("", ".", "..") or safe.startswith(".") or safe in OUTPUT_ROOT_NAMES:
        raise WorkflowError(f"the ligand {name!r} cannot have a directory of its own under output.dir (its name "
                            f"would be {safe!r}); give its SDF record another title line")
    return safe


def ligand_directories(out_dir: Path | str, names) -> dict[str, Path]:
    """The directory of every ligand under ``out_dir`` (:func:`ligand_dir_name`). Two ligands
    whose names give the same directory are refused, before anything is written."""
    seen: dict[str, str] = {}
    out: dict[str, Path] = {}
    for name in names:
        d = ligand_dir_name(name)
        if d in seen:
            raise WorkflowError(f"the ligands {seen[d]!r} and {name!r} would share the directory {d}/ under "
                                "output.dir; give every SDF record a title line of its own")
        seen[d] = name
        out[name] = Path(out_dir) / d
    return out


def select_names(available, wanted, source: str) -> list[str]:
    """The ``wanted`` names in the order of ``available``; all of ``available`` if none is wanted.
    A wanted name that is not available is an error that names ``source`` (the setting or the
    option it came from). One rule for every command that picks ligands."""
    available = list(available)
    wanted = list(wanted or [])
    if not wanted:
        return available
    missing = [n for n in wanted if n not in available]
    if missing:
        raise WorkflowError(f"{source}: not among the ligands of this calculation: {', '.join(missing)} "
                            f"(there are {', '.join(available[:12])}{' ...' if len(available) > 12 else ''})")
    return [n for n in available if n in set(wanted)]


def select_ligands(ligands, wanted, source: str) -> list:
    """The ligands whose names are ``wanted`` (:func:`select_names`), in the order of the SDF."""
    keep = set(select_names([lig.name for lig in ligands], wanted, source))
    return [lig for lig in ligands if lig.name in keep]


def restraint_anchor_problems(host_atoms, guest_atoms, prep: dict) -> list[str]:
    """Why Boresch anchors cannot restrain the ligand to the protein in the prepared complex
    ``prep`` (:func:`load_prepared`): the host atoms must be atoms of the protein and the guest
    atoms atoms of the ligand. With six protein atoms the restraint does not move when the
    ligand does, and its release would still be added to the binding free energy (review of
    PR 1)."""
    out = []
    for key, atoms, members, what in (("host_atoms", host_atoms, prep["protein"], "the protein"),
                                      ("guest_atoms", guest_atoms, prep["ligand"], "the ligand")):
        atoms = [int(i) for i in (atoms or [])]
        if len(atoms) != 3 or len(set(atoms)) != 3:
            out.append(f"restraints.{key} must be three distinct atoms, not {atoms}")
        outside = [i for i in atoms if i not in set(int(m) for m in members)]
        if outside:
            out.append(f"restraints.{key}: {outside} are not atoms of {what} in the prepared complex (atoms are "
                       "numbered from 0 as in prep/complex.pdb)")
    return out


def restraint_members_problems(restraint, prep: dict) -> list[str]:
    """Why a stored restraint of either type cannot restrain the ligand to the protein in the prepared complex
    ``prep``: a Boresch restraint by :func:`restraint_anchor_problems`; a restraint between the centres of
    groups (``restraints.type: lddm``) must have three groups of protein atoms and three groups of ligand
    atoms."""
    from cufep.alchemy.lddm import GroupRestraint, SphericalEulerRestraint, restraint_atoms

    if isinstance(restraint, SphericalEulerRestraint):
        # the coordinates spherical_euler: atoms of the receptor and of the ligand, whose reference positions are
        # those of the prepared complex
        out = []
        positions = np.asarray(prep["positions"], dtype=float)
        for what, atoms, reference, members in (
                ("receptor", restraint.host_atoms, restraint.host_reference, prep["protein"]),
                ("ligand", restraint.guest_atoms, restraint.guest_reference, prep["ligand"])):
            outside = [i for i in atoms if i not in set(int(m) for m in members)]
            if outside:
                out.append(f"the atoms {outside[:5]} of the restraint are not atoms of the {what} in the prepared "
                           "complex")
            elif not np.allclose(positions[list(atoms)], np.asarray(reference), rtol=0.0, atol=1.0e-6):
                out.append(f"the reference positions of the {what} atoms of the restraint are not those of the "
                           "prepared complex")
        return out
    if not isinstance(restraint, GroupRestraint):
        return restraint_anchor_problems(restraint.host_atoms, restraint.guest_atoms, prep)
    out = []
    host, guest = restraint_atoms(restraint)
    for what, groups, atoms, members in (("receptor", restraint.host_groups, host, prep["protein"]),
                                         ("ligand", restraint.guest_groups, guest, prep["ligand"])):
        if len(groups) != 3 or not all(len(group) for group in groups):
            out.append(f"the restraint must have three groups of {what} atoms, each with an atom")
        outside = [i for i in atoms if i not in set(int(m) for m in members)]
        if outside:
            out.append(f"the atoms {outside[:5]} of the groups of the restraint are not atoms of the {what} in the "
                       "prepared complex")
    return out


def solute_correspondence(prep_from: dict, prep_to: dict) -> dict[int, int]:
    """For two prepared systems of one complex (``topology``, ``solute``, ``protein`` and
    ``ligand`` as :func:`load_prepared` gives them): the atom of ``prep_to`` for every atom of the
    solute of ``prep_from``, protein and ligand.

    The two are built from the same pose, and a builder only removes or appends molecules, so the
    atoms of the solute come in the same order in both; their numbers need not be the same (only
    the build of a bilayer can remove a crystal water or an ion, which come before the ligand).
    Raises WorkflowError where the solutes are not the same atoms with the same bonds: name,
    element, residue (name, number, insertion code), chain and whether protein or ligand, atom by
    atom (the chain: two chains of one sequence and numbering differ in nothing else, and the
    builders of OpenMM keep the names of the chains they are given). Exact; nothing is compared
    within a tolerance."""
    def of(prep):
        atoms = list(prep["topology"].atoms())
        solute = [int(i) for i in prep["solute"]]
        protein, ligand = set(int(i) for i in prep["protein"]), set(int(i) for i in prep["ligand"])
        rank = {i: r for r, i in enumerate(solute)}
        described = [(atoms[i].name, None if atoms[i].element is None else atoms[i].element.symbol,
                      atoms[i].residue.name, str(atoms[i].residue.id),
                      (getattr(atoms[i].residue, "insertionCode", "") or "").strip(), i in protein, i in ligand,
                      str(atoms[i].residue.chain.id))
                     for i in solute]
        bonds = {tuple(sorted((rank[a.index], rank[b.index]))) for a, b in prep["topology"].bonds()
                 if a.index in rank and b.index in rank}
        return solute, described, bonds

    (solute_a, atoms_a, bonds_a), (solute_b, atoms_b, bonds_b) = of(prep_from), of(prep_to)
    problem = None
    if len(solute_a) != len(solute_b):
        problem = f"{len(solute_a)} atoms of protein and ligand in one and {len(solute_b)} in the other"
    else:
        other = next((r for r, (a, b) in enumerate(zip(atoms_a, atoms_b)) if a != b), None)
        if other is not None:
            name = lambda d: f"{d[2]}{d[3]}{d[4]}:{d[0]} of chain {d[7]}"                   # noqa: E731
            problem = (f"atom {other} of protein and ligand is {name(atoms_a[other])} in one and "
                       f"{name(atoms_b[other])} in the other")
        elif bonds_a != bonds_b:
            first = sorted(bonds_a ^ bonds_b)[0]
            problem = f"the bond between atoms {first[0]} and {first[1]} of protein and ligand is in one of them only"
    if problem:
        raise WorkflowError("the two prepared systems of the complex are not of the same protein and ligand: "
                            f"{problem}. A restraint chosen in one cannot be used in the other; nothing was written")
    return dict(zip(solute_a, solute_b))


def restraint_in_system(restraint, atom_map: dict[int, int]):
    """A Boresch restraint with its six anchors as another prepared system of the same solute
    numbers them (``atom_map`` of :func:`solute_correspondence`). The reference values and force
    constants are those of the atoms and do not change."""
    from dataclasses import replace

    return replace(restraint, host_atoms=tuple(atom_map[int(i)] for i in restraint.host_atoms),
                   guest_atoms=tuple(atom_map[int(i)] for i in restraint.guest_atoms))


def check_before_jobs(cfg: Config, lig_dir: Path, legs) -> None:
    """Refuse, before any job starts and before an earlier result of a leg is set aside, what the job
    of a complex leg would refuse from the prepared systems and the files of its leg: manual restraint
    anchors that are not atoms of the protein and the ligand (:func:`check_manual_anchors`), REST2
    residues that a preparation of an earlier version cannot name (:func:`rest2_region`), and a
    manual restraint that would be measured from a pre-equilibration without the boxes of its frames
    (:func:`manual_boresch_restraint`). ``legs`` are the (repeat, leg) of this run. Review of PR 1:
    these were refused only inside each job, after its result had been set aside and its
    pre-equilibration run."""
    complex_repeats = sorted(int(r) for r, leg in legs if leg == "complex")
    if not complex_repeats:
        return
    check_manual_anchors(cfg, lig_dir)
    stored = all((Path(lig_dir) / f"repeat_{r}" / "complex" / "restraint.json").exists() for r in complex_repeats)
    if cfg.restraints.selection == "manual" and not stored:
        # anchors whose theta_A or theta_B is within 10 kT of a straight line already in the prepared pose,
        # from which the pre-equilibration starts, are refused before it (OpenFE's check_angle_not_flat, a
        # rule of every frame). The rule of a trajectory (on a line in every frame) and the reference frame
        # are checked when the restraint is made from the frames of the pre-equilibration (review of
        # 7b49066). A run whose legs all have their restraint is not checked here (review of PR 1)
        from cufep.alchemy.restraints import (
            K_ANGLE_DEFAULT,
            BoreschRestraint,
            anchor_geometry_problem,
            as_the_force_measures,
            flat_margin_of,
        )

        prep = load_prepared(Path(lig_dir) / "prep", "complex")
        rc = cfg.restraints
        host, guest = tuple(int(i) for i in rc.host_atoms), tuple(int(i) for i in rc.guest_atoms)
        # the six anchors as the force of the restraint sees them
        pose = as_the_force_measures(np.asarray(prep["positions"], dtype=float)[[*reversed(host), *guest]][None],
                                     np.asarray(prep["box"], dtype=float))
        # with force constants from the fluctuations the constant is not known yet: a pose that breaks the rule
        # with the strongest one it can get breaks it with every one; the leg asks again with the one it gets
        k_angle = 4.0 * K_ANGLE_DEFAULT if rc.force_constants == "auto" else rc.k_angle_kcal_per_rad2 * KCAL
        problem = anchor_geometry_problem(BoreschRestraint((2, 1, 0), (3, 4, 5), 0, 0, 0, 0, 0, 0), pose,
                                          flat_margin_of(k_angle, cfg.thermodynamics.temperature_K),
                                          trajectory=False)
        if problem:
            raise WorkflowError(f"restraints.host_atoms {list(host)} / guest_atoms {list(guest)} in the prepared pose: "
                                f"{problem}. Choose other anchors; nothing was changed")
    rest2 = cfg.sampling.rest2
    if rest2.scale > 1.0 and rest2.residues:
        prep = load_prepared(Path(lig_dir) / "prep", "complex")
        rest2_region(
            rest2, prep["topology"], prep["positions"], prep["ligand"], prep["protein"], prep.get("input_chains")
        )
    if cfg.restraints.selection == "manual":
        for r in complex_repeats:
            leg_dir = Path(lig_dir) / f"repeat_{r}" / "complex"
            equil = leg_dir / "equil.npz"
            if equil.exists() and not (leg_dir / "restraint.json").exists():
                with np.load(equil) as eq:
                    if "frame_boxes" not in eq:
                        raise WorkflowError(f"{equil} holds no boxes of its frames (an earlier version wrote it): the "
                                            "reference values of a manual restraint cannot be measured across the "
                                            "periodic boundary. Nothing was changed; run the calculation in a new "
                                            "output.dir")


def ligands_of_run(cfg: Config, only_ligands=()) -> list:
    """The ligands of a calculation, read from the SDF and checked before anything is written: those
    of ``system.ligand_names`` (all if none), with distinct titles, each with a directory of its own
    under ``output.dir`` (:func:`ligand_directories`), and the names of ``--ligand`` among them."""
    from cufep.prep.ligand import load_ligands

    ligands = select_ligands(load_ligands(cfg.system.ligand), cfg.system.ligand_names, "system.ligand_names")
    names = [lig.name for lig in ligands]
    if len(set(names)) != len(names):
        raise WorkflowError("ligand names in the SDF are not unique; give every record a distinct title line")
    ligand_directories(cfg.output.dir, names)
    select_names(names, only_ligands, "--ligand")
    return ligands


def check_manual_anchors(cfg: Config, lig_dir: Path) -> None:
    """Refuse a manual restraint whose anchors are not atoms of the protein and the ligand of
    this ligand's prepared complex. Called before any MD: after the preparation, by the run
    before it starts its jobs and by the job of the complex leg."""
    rc = cfg.restraints
    if rc.selection != "manual":
        return
    problems = restraint_anchor_problems(
        rc.host_atoms, rc.guest_atoms, load_prepared(Path(lig_dir) / "prep", "complex")
    )
    if problems:
        raise WorkflowError("; ".join(problems))


# =============================================================================== preparation
#: crystal waters that overlap the ligand are removed (a rule of building the system, not a verdict)
WATER_CLASH_NM = 0.22


def check_ligand(ligand, cfg: Config | None = None) -> None:
    """An absolute calculation of a charged ligand needs an explicit charge path.

    Earlier versions also stopped on a ligand with less than half of its heavy atoms near the protein,
    one closer than 0.2 nm to a protein atom or 0.3 nm to a metal ion, and warned of a metal ion within
    0.6 nm: levels of cuFEP's own, removed by the owner's order of 2026-11-20 (no criterion of its own).
    """
    from cufep.prep.ligand import LigandError

    if getattr(ligand, "formal_charge", 0) and (cfg is None or cfg.alchemy.charge_change != "counterion"):
        raise LigandError(
            f"ligand '{ligand.name}' has formal charge {ligand.formal_charge:+d}. "
            "Use alchemy.charge_change: counterion for charged ligands.")


def _remove_clashing_waters(modeller, ligand_xyz_nm: np.ndarray) -> int:
    import openmm.unit as unit

    from cufep.prep.protein import WATER

    pos = np.asarray(modeller.positions.value_in_unit(unit.nanometer))
    doomed = []
    for res in modeller.topology.residues():
        if res.name not in WATER:
            continue
        o = next((a for a in res.atoms() if a.element is not None and a.element.symbol == "O"), None)
        if o is not None and np.linalg.norm(ligand_xyz_nm - pos[o.index], axis=1).min() < WATER_CLASH_NM:
            doomed.append(res)
    if doomed:
        modeller.delete(doomed)
    return len(doomed)


def _solute_of(topology, ligand_atoms) -> dict:
    """The atoms of the protein, of the ligand and of both (the solute) in a topology, as a
    prepared system records them (:func:`_write_system`, :func:`load_prepared`)."""
    from cufep.prep.protein import AMINO_ACIDS, CAPS

    protein = [a.index for a in topology.atoms() if a.residue.name in AMINO_ACIDS or a.residue.name in CAPS
               or (a.residue.name.startswith("X") and a.residue.name[1:].isdigit())]
    ligand = [int(i) for i in ligand_atoms]
    return {"topology": topology, "protein": protein, "ligand": ligand, "solute": sorted(set(protein) | set(ligand))}


def _write_system(prep_dir: Path, name: str, modeller, system, ligand_atoms: list[int]) -> None:
    import openmm as mm
    import openmm.app as app
    import openmm.unit as unit

    from cufep.prep.ligand import LIGAND_RESNAME
    from cufep.prep.topology_io import topology_to_dict

    top = modeller.topology
    pos = np.asarray(modeller.positions.value_in_unit(unit.nanometer), dtype=float)
    box = np.array([[float(v) for v in vec.value_in_unit(unit.nanometer)] for vec in top.getPeriodicBoxVectors()])
    members = _solute_of(top, ligand_atoms)
    protein, solute = members["protein"], members["solute"]
    publish_text(prep_dir / f"{name}_system.xml", mm.XmlSerializer.serialize(system))
    publish_text(prep_dir / f"{name}_topology.json", json.dumps(topology_to_dict(top)))
    publish_npz(prep_dir / f"{name}.npz", positions=pos, box=box, ligand=np.array(ligand_atoms, dtype=int),
                solute=np.array(solute, dtype=int), protein=np.array(protein, dtype=int))
    publish_with(prep_dir / f"{name}.pdb", lambda fh: app.PDBFile.writeFile(top, modeller.positions, fh, keepIds=True))
    _ = LIGAND_RESNAME


def load_prepared(prep_dir: Path, name: str) -> dict:
    from cufep.prep.topology_io import topology_from_dict

    data = np.load(prep_dir / f"{name}.npz")
    info_file = Path(prep_dir) / "prep.json"
    info = json.loads(info_file.read_text()) if info_file.exists() else {}
    return {"input_chains": info.get("input_chains"),       # None for a preparation of an earlier version
            **({"charge": info["charge"][name]} if name in info.get("charge", {}) else {}),
            "ligand_json": Path(prep_dir) / "ligand.json",   # the prepared ligand, where it is (softened_axes_of)
            "system_xml": (prep_dir / f"{name}_system.xml").read_text(),
            "topology": topology_from_dict(json.loads((prep_dir / f"{name}_topology.json").read_text())),
            "positions": data["positions"], "box": data["box"], "ligand": [int(i) for i in data["ligand"]],
            "solute": [int(i) for i in data["solute"]], "protein": [int(i) for i in data["protein"]]}


def settings_differences(stored, current, prefix: str = "") -> list[str]:
    """Where two nested records of settings differ, as ``"a.b: old -> new"``."""
    if isinstance(stored, dict) and isinstance(current, dict):
        out: list[str] = []
        for key in sorted(set(stored) | set(current)):
            name = f"{prefix}.{key}" if prefix else str(key)
            if key not in stored or key not in current:
                out.append(f"{name}: {stored.get(key, 'not recorded')} -> {current.get(key, 'not given')}")
            else:
                out += settings_differences(stored[key], current[key], name)
        return out
    return [] if _the_same_setting(stored, current) else [f"{prefix}: {stored} -> {current}"]


def _the_same_setting(a, b) -> bool:
    """Whether two values of a record of settings are the same: numbers exactly. A setting is read
    from the YAML and written to the record as it is, so the same setting is the same number; and
    two settings that differ in the tenth digit can give another restraint (a threshold of 319 or
    320 frames, a rank that turns over at ``stable_structure_fraction``, a frame every 2500 or
    2501 steps; reviews of eb6f89f and 877ab88: with a tolerance of 1e-9 such records were one).
    The conditions of stored samples, which are computed, keep their tolerance
    (:func:`cufep.sampling.storage._same`)."""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_the_same_setting(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_the_same_setting(a[k], b[k]) for k in a)
    return a == b


def check_made_from(what: str, where: Path, stored: dict | None, current: dict, log=print,
                    contradictions: list[str] | tuple = ()) -> bool:
    """Refuse to reuse a file of an earlier run that was made from other input or settings.

    cuFEP keeps what it has computed (the prepared systems, the pre-equilibration, the
    restraint) and uses it again when a calculation is run again in its output directory. That
    is only right while the input and the settings it came from are the same.

    ``stored`` is the record in the file of what it was made from. A file of a version that kept
    no such record (None) is refused if what it does hold contradicts this run
    (``contradictions``, as ``"item: in the file -> in this run"``); otherwise it is used and
    False is returned, so that the result can say that its origin could not be checked.
    """
    if stored is None:
        if contradictions:
            raise WorkflowError(
                f"{what} in {where} cannot be used again: the file is of a version that did not record what it "
                f"was made from, and what it does hold is not what this run asks for ({'; '.join(contradictions)}). "
                "Nothing was changed. A calculation with other input or settings needs a new output.dir.")
        log(f"{what}: {where} was written by a version that did not record what it was made from; nothing it "
            "holds contradicts this run and it is used as it is")
        return False
    differing = settings_differences(stored, current)
    if differing:
        raise WorkflowError(
            f"{what} in {where} cannot be used again: this run gives other input or settings than the ones "
            f"that went into it ({'; '.join(differing[:8])}{' ...' if len(differing) > 8 else ''}). Nothing was "
            "changed. A calculation with other input or settings needs a new output.dir.")
    return True


def prep_contradictions(info: dict, ligand_name: str, membrane: bool, box_shape: str,
                        complex_leg: str = "bilayer") -> list[str]:
    """Where a ``prep.json`` without a record of its origin says something else than this run.
    ``complex_leg`` is ``membrane.complex_leg``: with a bilayer, what the complex of the alchemical
    run is in (a file without a record of its origin has the bilayer complex alone)."""
    in_leg = bool(membrane) and complex_leg == "bilayer"
    expected = {"ligand": ligand_name, "membrane": bool(membrane),
                "complex_barostat": "membrane" if in_leg else "isotropic", "box_shape": box_shape}
    return [f"{key}: {info[key]} -> {value}" for key, value in expected.items() if key in info and info[key] != value]


def pre_equilibration_parts(cfg: CommonConfig, leg: str, in_membrane: bool) -> tuple[float, bool]:
    """``(the MD in ns that follows NVT and NPT in the pre-equilibration of a leg, whether the solute
    is held by position restraints through all of it)``.

    The MD is ``sampling.pre_equilibration.<leg>.md_ns``, and for a bilayer at least
    ``membrane.equilibration_ns``; nothing is held in it. A leg whose configuration holds its solute
    (:meth:`cufep.config.schema.CommonConfig.holds_solute`) is different: the heavy atoms of protein
    and ligand are held through NVT and NPT while the solvent and the box settle, and no free MD
    follows. In the ABFE that is a complex leg whose restraint is chosen from interactions
    (``restraints.selection: interactions``): its trajectories start from the pose that was given, as
    in the method of Ding et al., which starts them from the minimised input, and are that MD; in a
    relative calculation the complex leg, as OpenFE starts its relative legs from the minimised input
    pose. A bilayer that was just built still needs ``membrane.equilibration_ns`` to close around the
    protein, and the solute is held through it (the owner's decision of 2026-11-21, after two runs
    of the A2A example chose their restraints from two different states the ligand had reached in
    10 ns of free MD)."""
    pre = cfg.sampling.pre_equilibration.complex if leg == "complex" else cfg.sampling.pre_equilibration.solvent
    if cfg.holds_solute(leg):
        return (float(cfg.membrane.equilibration_ns) if in_membrane else 0.0), True
    return float(max(pre.md_ns, cfg.membrane.equilibration_ns) if in_membrane else pre.md_ns), False


def equil_lengths(eq, cfg: Config, leg: str, in_membrane: bool) -> tuple[float, float, float]:
    """(asked, integrated, tolerance) in ns of the unrestrained MD of a stored pre-equilibration:
    the length this run asks for, the MD the file holds, and half an MD step. A file of a version
    before revision 15 records the length that was asked for, of which only whole frame intervals
    were integrated (review of PR 1: 40 ps of 50 ps)."""
    from cufep.sampling.equilibrate import EquilibrationSettings
    from cufep.steps import integrated_before_revision_15_ps

    asked = pre_equilibration_parts(cfg, leg, in_membrane)[0]
    files = set(eq.files)
    done = float(eq["simulated_ns"])
    dt = float(eq["timestep_fs"]) if "timestep_fs" in files else float(cfg.dynamics.timestep_fs)
    if "simulated_ns_is_integrated" not in files:
        done = integrated_before_revision_15_ps(done * 1000.0, EquilibrationSettings.frame_interval_ps, dt) / 1000.0
    return float(asked), done, 0.5 * dt * 1.0e-6


def check_missing_equilibration(cfg, leg_dir: Path, *, equil_file: Path | None = None,
                                reschedule: bool = False) -> None:
    """A new equilibration cannot establish the backend of retained restraints, windows or samples."""
    from cufep.sampling.storage import stored_conditions

    if cfg.backend.name != "cupotential":
        return
    # --reschedule keeps the restraint, including auto/manual restraints that
    # carry no digest of the configuration used to choose them.
    if (leg_dir / "restraint.json").exists():
        raise WorkflowError(f"Missing {leg_dir / 'equil.npz'}: the MD backend of the retained restraint "
                            "cannot be verified. Restore the file or use a new output.dir.")
    if reschedule:
        return
    starts = (leg_dir / "schedule.yaml").exists() or (leg_dir / "start_configs.npz").exists()
    hrex = leg_dir / "hrex"
    if starts or (hrex / "checkpoint.npz").exists() or stored_conditions(hrex)[0]:
        raise WorkflowError(f"Missing {equil_file or leg_dir / 'equil.npz'}: the MD backend of the retained start "
                            "cannot be verified. Restore the file or use --reschedule to start anew.")


def check_equil_file(eq, equil_file: Path, cfg: Config, leg: str, in_membrane: bool, seed: int, log=print) -> bool:
    """Refuse a stored pre-equilibration this run cannot use (:func:`check_made_from` with its record
    or, for a file without one, :func:`equil_contradictions`), and one that holds less MD than it was
    made for, whatever its record says (:func:`equil_lengths`). Returns whether its origin is recorded."""
    stored = json.loads(str(eq["made_with"])) if "made_with" in eq.files else None
    current = equil_made_with(cfg, leg, in_membrane, seed)
    # Until PR #102 even a file that says backend=cupotential began on stock.
    # --reschedule keeps equil.npz, so it cannot change those first MD steps.
    if "initial_md_backend" in current and (stored is None or (
            stored.get("backend") != "openmm" and "initial_md_backend" not in stored)):
        raise WorkflowError(f"The pre-equilibration in {equil_file} predates backend selection for warming, "
                            "NVT and NPT. Nothing was changed. Use a new output.dir to equilibrate again "
                            "(--reschedule keeps the pre-equilibration).")
    if stored is not None and "platform" not in stored:
        current.pop("platform")                  # a file of a version that did not record its platform
        log(f"the pre-equilibration in {equil_file} was written by a version that did not record its platform: "
            f"whether it ran on {cfg.backend.platform} is not known, and it is used as it is")
    if stored is not None and stored.get("solute_held") and current.get("solute_held"):
        # the first two commits that held the solute (720cdb1, 48213b7) recorded md_ns, the free MD such a
        # pre-equilibration does not have (equil_made_with): their files are of this pre-equilibration (the
        # fifth pass of Codex: the two example runs of 720cdb1 were refused for "md_ns: 5.0 -> not given")
        stored = {**stored, "pre_equilibration": {key: value for key, value in stored["pre_equilibration"].items()
                                                  if key != "md_ns"}}
    if stored is not None and "dummy_bonded_terms" not in stored:
        # a file of a version that did not name how the bonded terms of the dummies were treated: the relative
        # calculation tells it by the records that were made from the file (cufep.rbfe.leg.check_equil_terms);
        # here the other settings are held against this run
        current.pop("dummy_bonded_terms", None)
    recorded = check_made_from("the pre-equilibration of this leg", equil_file, stored, current, log,
                               contradictions=equil_contradictions(eq, cfg, leg, in_membrane))
    if "simulated_ns" in eq.files:
        asked, done, tolerance = equil_lengths(eq, cfg, leg, in_membrane)
        if done < asked - tolerance:
            raise WorkflowError(
                f"the pre-equilibration of this leg in {equil_file} cannot be used again: it holds {done * 1000:g} ps "
                f"of unrestrained MD where {asked * 1000:g} ps were asked for (versions before revision 15 integrated "
                "whole frame intervals of 20 ps only). Nothing was changed; run the calculation in a new output.dir")
    return recorded


def equil_in_membrane(eq) -> bool | None:
    """Whether a stored pre-equilibration was one of a system in a bilayer; None if the file does not tell.

    The water molecules near the ligand are counted only for a bilayer system. The area of the
    box is recorded for every system and says nothing.
    """
    if "pocket_waters" not in eq.files:
        return None
    return bool(np.asarray(eq["pocket_waters"]).size > 0)


def equil_contradictions(eq, cfg: Config, leg: str, in_membrane: bool) -> list[str]:
    """Where an ``equil.npz`` without a record of its origin says something else than this run.

    The time step in the file is the one that was used, which is smaller than the configured
    one after the automatic fall-back to 2 fs: only a larger one is a contradiction. The MD of a
    bilayer system could be extended by earlier versions, so there only a shorter one is.
    """
    out = []
    files = set(eq.files)
    if "timestep_fs" in files and float(eq["timestep_fs"]) > float(cfg.dynamics.timestep_fs) + 1e-9:
        out.append(f"time step: {float(eq['timestep_fs']):g} fs -> {float(cfg.dynamics.timestep_fs):g} fs")
    if "simulated_ns" in files:
        asked, done, tolerance = equil_lengths(eq, cfg, leg, in_membrane)
        if done < asked - tolerance or (not in_membrane and done > asked + tolerance):
            out.append(f"length of the MD: {done:g} ns -> {asked:g} ns")
    has_bilayer = equil_in_membrane(eq)
    if has_bilayer is not None and has_bilayer != bool(in_membrane):
        out.append(f"bilayer: {'yes' if has_bilayer else 'no'} -> {'yes' if in_membrane else 'no'}")
    if pre_equilibration_parts(cfg, leg, in_membrane)[1]:
        # a file without a record is of a version before the solute was ever held: its MD was free, also the
        # 10 ns of a bilayer, whose length is the one that is asked for now (the fourth pass of Codex)
        out.append("the solute during the pre-equilibration: free -> held (restraints.selection: interactions)")
    return out


def manual_constants_of_an_earlier_version(stored: dict, cfg: Config) -> bool:
    """Whether a stored restraint is one of manual anchors made by a version that ignored
    ``restraints.force_constants: auto`` for them, while this run asks for auto: it holds the
    configured constants, not constants from the fluctuations. Such a file records no
    ``force_constants`` in its info (versions before revision 14); its record of origin, if it has
    one, says auto all the same."""
    rc, info = cfg.restraints, stored.get("info") or {}
    return (rc.selection == "manual" and rc.force_constants == "auto" and info.get("selection") == "manual"
            and "force_constants" not in info)


#: what the info of a restraint says of how its anchors were held to OpenFE's check_angle_not_flat: with the
#: force constants the restraint has, of the frames, the start and its own reference angles. A restraint with
#: constants from fluctuations that does not say so was held to the rule with the configured constants
FLAT_ANGLE_RULE = "with the force constants of the restraint"


def check_restraint_file(stored: dict, rfile: Path, cfg: Config, log=print) -> bool:
    """Refuse a stored restraint this run cannot use (:func:`check_made_from` with its record or, for a
    file without one, :func:`restraint_contradictions`), and a manual restraint of a version that
    ignored ``force_constants: auto`` when auto is asked, whatever its record says
    (:func:`manual_constants_of_an_earlier_version`; review of PR 1: such files had a record and were
    used, with the configured constants under a run that records auto). One rule for the check
    before any job and for the leg. Returns whether its origin is recorded."""
    recorded = check_made_from(
        "the restraint of this leg",
        rfile,
        stored.get("made_with"),
        restraint_made_with(cfg),
        log,
        contradictions=restraint_contradictions(stored, cfg),
    )
    info = stored.get("info") or {}
    if info.get("force_constants") == "auto" and info.get("flat_angle_rule") != FLAT_ANGLE_RULE:
        raise WorkflowError(
            f"the restraint of this leg in {rfile} cannot be used again: its force constants come from the "
            "fluctuations of the anchors (restraints.force_constants: auto) and it was made by a version that held "
            "the anchors to OpenFE's rule of the flat angle with the configured constants, not with those. Nothing "
            "was changed; run the calculation in a new output.dir")
    if recorded and manual_constants_of_an_earlier_version(stored, cfg):
        raise WorkflowError(
            f"the restraint of this leg in {rfile} cannot be used again: "
            "it is a manual restraint of a version that used "
            "the configured force constants where restraints.force_constants: auto asks for constants from the "
            "fluctuations of the anchors. Nothing was changed; run the calculation in a new output.dir"
        )
    return recorded


def restraint_contradictions(stored: dict, cfg: Config) -> list[str]:
    """Where a ``restraint.json`` without a record of its origin says something else than this run."""
    rc, info, restraint = cfg.restraints, stored.get("info") or {}, stored.get("restraint") or {}
    out = []
    if "selection" in info and info["selection"] != rc.selection:
        out.append(f"restraints.selection: {info['selection']} -> {rc.selection}")
    if "force_constants" in info and info["force_constants"] != rc.force_constants:
        out.append(f"restraints.force_constants: {info['force_constants']} -> {rc.force_constants}")
    elif manual_constants_of_an_earlier_version(stored, cfg):
        # a manual restraint of a version that ignored force_constants: auto holds the configured constants
        out.append("restraints.force_constants: the configured constants (a manual restraint of an earlier version) "
                   "-> auto")
    if rc.selection == "manual":
        for key, asked in (("host_atoms", rc.host_atoms), ("guest_atoms", rc.guest_atoms)):
            if asked and key in restraint and list(restraint[key]) != list(asked):
                out.append(f"restraints.{key}: {list(restraint[key])} -> {list(asked)}")
    # the six force constants, where the run sets them (not taken from the fluctuations, for chosen
    # and for manual anchors alike): the file holds them in kJ/mol/nm^2 and kJ/mol/rad^2
    if rc.force_constants not in ("auto", "fitted"):
        from cufep.sampling.storage import _same
        if "k_r" in restraint and not _same(float(restraint["k_r"]), rc.k_r_kcal_per_A2 * KCAL * 100.0):
            out.append(
                f"restraints.k_r_kcal_per_A2: {float(restraint['k_r']) / (KCAL * 100.0):g} -> {rc.k_r_kcal_per_A2:g}"
            )
        angles = {
            key: float(restraint[key]) / KCAL
            for key in ("k_theta_a", "k_theta_b", "k_phi_a", "k_phi_b", "k_phi_c")
            if key in restraint
        }
        other = {key: value for key, value in angles.items() if not _same(value, float(rc.k_angle_kcal_per_rad2))}
        if other:
            out.append(
                "restraints.k_angle_kcal_per_rad2: "
                + ", ".join(f"{key} {value:g}" for key, value in other.items())
                + f" -> {rc.k_angle_kcal_per_rad2:g}"
            )
    return out


def iterations_for(ns: float, iteration_ps: float, least: int) -> int:
    """The number of iterations a run makes for ``ns`` per lambda window with iterations of
    ``iteration_ps`` (the length the configuration asks for): the one rule of :func:`run_leg`."""
    return max(int(least), int(round(float(ns) * 1000.0 / float(iteration_ps))))


def planned_iterations(iteration_ps: float, timestep_fs: float, equilibration_ns: float, production_ns: float):
    """What a run of a leg plans: MD steps per iteration (whole steps of ``timestep_fs``), the
    length of an iteration that gives (2.5 ps at 3 fs are 833 steps, 2.499 ps), and the numbers of
    equilibration and production iterations. Used by the run of a leg and by every check of
    stored samples against a run, so that the two cannot round differently."""
    from types import SimpleNamespace

    from cufep.steps import md_steps

    steps = md_steps(iteration_ps, timestep_fs)
    return SimpleNamespace(steps_per_iteration=steps, iteration_ps=steps * float(timestep_fs) * 1e-3,
                           n_equilibration=iterations_for(equilibration_ns, iteration_ps, 1),
                           n_production=iterations_for(production_ns, iteration_ps, 4))


def leg_seed(cfg: Config, repeat: int, leg: str) -> int:
    """The seed of a leg: every repeat and each of its legs has its own (the complex and the solvent leg, and
    the two legs that confine the receptor, :mod:`cufep.receptor_cycle`)."""
    return int(cfg.sampling.seed) + 7919 * int(repeat) + {"complex": 0, "receptor_holo": 1299709,
                                                          "receptor_apo": 2750159}.get(leg, 104729)


#: settings of ``alchemy`` that were added after samples were first recorded, with the value that
#: gives the System those samples were made with. A setting at that value is not written to the
#: conditions of the samples, so that the samples of every earlier run are still continued and
#: analysed (recorded whole, the alchemy section would differ from theirs by a key, and every
#: stored leg would be refused); at another value it is written, and differs from samples that
#: do not have it.
ALCHEMY_SETTINGS_ADDED = {"softcore_b": 1, "annihilate_electrostatics": False, "charge_change": "none",
                          # the path of a leg (cufep.alchemy.paths): that of the first versions
                          "restraint_schedule": "sequential", "torsion_softening": "off"}


def path_of(cfg: Config, leg: str):
    """The path of a leg of this run (:class:`cufep.alchemy.paths.LegPath`): how the coefficients of its states
    depend on the stage and its lambda (``alchemy.restraint_schedule``, ``alchemy.torsion_softening``)."""
    from cufep.alchemy.paths import LegPath

    return LegPath(leg, cfg.alchemy.restraint_schedule, cfg.alchemy.torsion_softening)


def configured_schedule(cfg: Config, leg: str):
    """The lambda schedule the configuration gives a leg without a precalculation, on the path of the leg: the
    windows of ``lambda_schedule.windows`` (mode fixed) or the rows of the reference table of the path (mode
    reference_table); None in every other mode. The one place where it is made, for the run of a leg and for the
    checks before a run."""
    from cufep.alchemy.schedule import schedule_from_table, schedule_from_windows

    ls, leg_path = cfg.lambda_schedule, path_of(cfg, leg)
    rest2_scale = cfg.sampling.rest2.scale if cfg.sampling.rest2.scale > 1.0 else 1.0
    if ls.mode_of(leg) == "reference_table":
        return schedule_from_table(leg_path, rest2_scale)
    if ls.mode_of(leg) == "fixed":
        return schedule_from_windows(list(leg_path.stages), ls.windows.for_leg(leg), WindowsConfig().for_leg(leg),
                                     rest2_scale, path=leg_path)
    return None


def window_record(cfg: Config, prep: dict, is_complex: bool) -> tuple[dict | None, dict | None]:
    """What every replica of a leg records in the state it is simulated in, and what is written beside the samples
    about it (``site_record.json``): the numbers of the binding site of the complex leg
    (``sampling.record_every_window``, :func:`cufep.sampling.site.site_spec`) and the torsions of the rotatable
    bonds of the ligand in both legs (``sampling.record_torsions``, :func:`cufep.sampling.site.torsion_spec`).
    Returns (what the workers are given, the record); (None, None) for a leg that records neither."""
    from cufep.sampling.site import site_spec, torsion_spec, with_torsions

    site, record = None, {}
    if is_complex and cfg.sampling.record_every_window:
        site = site_spec(prep["topology"], prep["positions"], prep["ligand"], prep["protein"])
        record = {"pocket": site["pocket"], "water_nm": site["water_nm"], "protein_nm": site["protein_nm"],
                  "chi1_nearest_ligand_nm": site["chi1_nearest_ligand_nm"],
                  "pocket_nm": site["pocket_nm"], "ligand_heavy_atoms": len(site["ligand"]),
                  "pocket_heavy_atoms": len(site["protein"]), "water_molecules": len(site["waters"])}
    if cfg.sampling.record_torsions:
        source = prep.get("ligand_json")
        if source is None or not Path(source).exists():
            raise WorkflowError("sampling.record_torsions needs the prepared ligand (prep/ligand.json), from which "
                                "the rotatable bonds are chosen; it is not there")
        from openff.toolkit import Molecule

        torsions = torsion_spec(Molecule.from_json(Path(source).read_text()).to_rdkit(), prep["ligand"])
        site = with_torsions(site, torsions)
        # by the atom numbers of the prepared ligand, the same in both legs
        # (and by the atoms of the System of this leg, from which the wells are taken: exchange_tracking_of)
        record["ligand_torsions"] = {"atoms": torsions["torsion_ligand_atoms"], "system_atoms": torsions["torsions"],
                                     "symmetry": torsions["torsion_symmetry"]}
    if site is None:
        return None, None
    return site, {"columns": site["columns"], **record}


def preliminary_torsion_angles(leg_dir: Path, quads) -> tuple[np.ndarray | None, str]:
    """The torsion angles of the ligand in the preliminary trajectory of a leg, from which the wells of its
    torsions are taken (``quads``: the four atoms of the System of every torsion), and what that trajectory is:
    the frames of the MD for the restraint of a complex leg after their discarded part, where the leg has that MD
    (``restraints.selection: interactions``), else the frames of its pre-equilibration. Every angle is taken in
    the cell of its frame, as the leg records its own (:func:`cufep.sampling.site.torsions_in_cell`). (None, why)
    for a leg that has neither, and for a pre-equilibration of an earlier version, which holds no cells of its
    frames."""
    from cufep.analysis.exchange_tracking import torsion_angles
    from cufep.sampling.restraint_md import read_trajectories, trajectory_file

    leg_dir = Path(leg_dir)
    files = leg_files(leg_dir)
    stored = _read_json(files["restraint.json"]) if files["restraint.json"] is not None else None
    interactions = ((stored or {}).get("made_with") or {}).get("interactions") or {}
    home = files["restraint.json"].parent if files["restraint.json"] is not None else leg_dir
    n = 0
    while trajectory_file(home, n).exists():
        n += 1
    if n and (stored or {}).get("info", {}).get("selection") == "interactions" and "discard_ns" in interactions:
        md = read_trajectories(home, n).after(float(interactions["discard_ns"]))
        return torsion_angles(md.frames, md.frame_atoms, quads, md.boxes), "MD for the restraint"
    if files["equil.npz"] is not None:
        with np.load(files["equil.npz"]) as eq:
            if "frames" in eq.files and len(eq["frames"]):
                if "frame_boxes" not in eq.files:
                    return None, "the pre-equilibration of the leg holds no cells of its frames"
                return (torsion_angles(np.asarray(eq["frames"]), eq["frame_atoms"], quads, eq["frame_boxes"]),
                        "pre-equilibration")
    return None, "the leg has no preliminary trajectory"


def exchange_tracking_of(leg_dir: Path, samples: dict, first: int) -> dict | None:
    """What the replicas of a leg did with the torsions of the ligand (``sampling.record_torsions``): for every
    torsion the numbers of :mod:`cufep.analysis.exchange_tracking` over the production (from iteration
    ``first``): the wells, the crossings between them that one replica made, those made outside the coupled
    window and how many of them were carried to it, and the shares of the wells in the coupled window with the
    number of independent iterations. Numbers without a verdict.

    The wells of a torsion are those of the physical end of the leg itself: of its preliminary trajectory
    (:func:`preliminary_torsion_angles`) and of the configurations of the coupled window of its production. (The
    preliminary trajectory alone is too little for a solvent leg, a few tens of frames of its pre-equilibration:
    the two wells of a torsion of ejm_49 in water, each with half of the coupled window, were one well by them.)

    A structure is followed by its replica, the column of ``states``. ``record_of_replicas`` says what the rows of
    the samples hold of every replica besides its angles (its cell, its worker, its states before and after the
    exchange) and where replicas were given to other workers
    (:func:`cufep.analysis.exchange_tracking.record_of_replicas`); None for samples written before that was
    recorded.

    None for a leg that did not record the torsions, for one with boosted replicas (their windows are not of the
    path), and for a record that does not name the atoms of the System (the first version of the setting)."""
    from cufep.analysis.exchange_tracking import find_wells, record_of_replicas, track_torsions
    from cufep.sampling.site import TORSION_COLUMN

    record = _read_json(Path(leg_dir) / SITE_RECORD) if (Path(leg_dir) / SITE_RECORD).exists() else None
    torsions = (record or {}).get("ligand_torsions")
    if not torsions or "system_atoms" not in torsions or "site" not in samples or "replica_states" in samples:
        return None
    columns = [i for i, name in enumerate(record["columns"]) if name.startswith(TORSION_COLUMN)]
    site = np.asarray(samples["site"])
    if not columns or site.ndim != 3 or site.shape[2] != len(record["columns"]):
        return None
    production = site[first:][:, :, columns].astype(float)
    preliminary, source = preliminary_torsion_angles(leg_dir, torsions["system_atoms"])
    coupled = production[:, 0, :]                          # the configurations of the coupled window
    angles = coupled if preliminary is None else np.concatenate([preliminary, coupled])
    wells = [find_wells(angles[:, t], n) for t, n in enumerate(torsions["symmetry"])]
    numbers = track_torsions(production, np.asarray(samples["states"])[first:], wells)
    return {"wells_from": ("" if preliminary is None else f"{source} and ") + "the coupled window of the production",
            "preliminary_frames": 0 if preliminary is None else int(preliminary.shape[0]),
            "record_of_replicas": record_of_replicas(samples),
            "torsions": [{"ligand_atoms": [int(i) for i in quad], "symmetry": int(n),
                          "wells_deg": [float(np.degrees(c)) for c in well["centres"]],
                          "borders_deg": [float(np.degrees(b)) for b in well["borders"]], **tracked}
                         for quad, n, well, tracked in zip(torsions["atoms"], torsions["symmetry"], wells, numbers,
                                                           strict=True)]}


def recorded_restraint(restraint) -> dict | None:
    """What the workers of a complex leg are given to record the six coordinates of its restraint in every lambda
    window: the restraint of ``restraints.type: lddm`` (of either scheme of its coordinates) as its file holds it;
    None for a restraint between six atoms and for a leg without one, which record none."""
    from cufep.alchemy.lddm import GroupRestraint, SphericalEulerRestraint

    return restraint.to_dict() if isinstance(restraint, (GroupRestraint, SphericalEulerRestraint)) else None


def restraint_drift_of(leg_dir: Path, samples: dict, first: int) -> dict | None:
    """How far the six coordinates of the restraint between groups of a complex leg (``restraints.type: lddm``)
    are from the centres of its springs, lambda window by lambda window over the production (from iteration
    ``first``): the record of :func:`cufep.analysis.restraint_drift.drift`, numbers without a verdict. None for a
    leg without such a restraint.

    The coordinates are those every replica recorded (the row ``restraint`` of the samples). Samples written
    before they were recorded hold configurations of the coupled window alone, the frames stored of it: the
    coordinates of that window are made from them, by the function that measured the frames the restraint was
    fitted to (:func:`cufep.alchemy.lddm.coordinates_of_frames`), where the frames hold the atoms of the groups;
    which atoms of the System the frames hold is not in the samples, they are those of the pre-equilibration of
    the leg (``equil.npz``). Every lambda window without numbers says why. The coordinates of the scheme
    ``spherical_euler`` were recorded from the first leg that had them: of such a leg only the record is read."""
    from cufep.alchemy.lddm import GroupRestraint, coordinate_record, coordinates_of_frames, restraint_from_dict
    from cufep.alchemy.restraints import RestraintError
    from cufep.analysis.restraint_drift import NOT_STORED, drift

    files = leg_files(Path(leg_dir))
    stored = _read_json(files["restraint.json"]) if files["restraint.json"] is not None else None
    if ((stored or {}).get("restraint") or {}).get("type") != "lddm":
        return None
    restraint = restraint_from_dict(stored["restraint"])
    record = coordinate_record(restraint)
    centres = record["centres"]
    named = None if isinstance(restraint, GroupRestraint) else record
    if "restraint" in samples:
        return drift(np.asarray(samples["restraint"], dtype=float)[first:], centres,
                     "the record of every lambda window", named=named)
    n_windows = int(np.asarray(samples["states"]).shape[1])
    missing = dict.fromkeys(range(n_windows), NOT_STORED)
    values, why = None, None
    if named is not None:
        why = "these samples hold no record of the coordinates of the lambda windows"
    elif any(name not in samples for name in ("frames", "frame_box", "frame_iter")) or not len(samples["frames"]):
        why = "these samples hold no frames of it"
    else:
        frames, atoms = np.asarray(samples["frames"], dtype=float), None
        if files["equil.npz"] is not None:
            with np.load(files["equil.npz"]) as eq:
                if "frame_atoms" in eq.files and len(eq["frame_atoms"]) == frames.shape[1]:
                    atoms = np.asarray(eq["frame_atoms"], dtype=int)
        if atoms is None:
            why = ("the atoms of the frames stored of the coupled window are not known: they are those of the "
                   "pre-equilibration of the leg (equil.npz), which is not there or holds other atoms")
        else:
            try:
                values = coordinates_of_frames(restraint.host_groups, restraint.guest_groups, frames, atoms,
                                               samples["frame_box"])
            except RestraintError as exc:
                why = str(exc)
    by_window = np.full((0 if values is None else len(values), n_windows, 6), np.nan)
    if values is None:
        missing[0] = f"{NOT_STORED}; {why}"
        return drift(by_window, centres, "nothing", missing, named=named)
    by_window[:, 0] = values
    return drift(by_window[np.asarray(samples["frame_iter"]) >= first], centres,
                 "the frames stored of the coupled window", missing)


#: what a leg on another path than that of the first versions writes beside its samples: the path, and the
#: rotatable bonds of the ligand whose torsions it softens
PATH_RECORD = "path.json"
#: what ``path.json`` holds. 1 (a file that names no version): the path, the rotatable bonds and the number of
#: softened torsion terms about each. 2: also every softened term, the coefficients of the decoupled end of the
#: leg and the atoms of the ligand (:func:`path_record`)
PATH_RECORD_VERSION = 2
#: the units of a softened torsion term in ``path.json``
SOFTENED_TERM_UNITS = {"phase": "rad", "k": "kJ/mol"}
#: the coefficients of a state that say what is left of the ligand at the decoupled end of a leg: they must be
#: the same in the complex and in the solvent leg. The coefficients of the restraint are of the complex leg
#: alone, whose restraint is released analytically, and the REST2 scale is 1 at both ends of every leg
DECOUPLED_END_COEFFICIENTS = ("lambda_electrostatics", "lambda_sterics", "lambda_torsions")


def softened_term_record(atoms, periodicity: int, phase: float, k: float) -> dict:
    """A softened torsion term as ``path.json`` holds it, written one way whatever the System gives: the four
    atoms with the lower atom of the bond second (i-j-k-l and l-k-j-i are one torsion), the phase in radians in
    [0, 2 pi), the force constant in kJ/mol (:data:`SOFTENED_TERM_UNITS`)."""
    atoms = [int(a) for a in atoms]
    if atoms[1] > atoms[2]:
        atoms = atoms[::-1]
    phase = math.fmod(float(phase), 2.0 * math.pi)
    if phase < 0.0:
        phase += 2.0 * math.pi
    if 2.0 * math.pi - phase < 1e-12:                      # (a phase of -0 or of a whole turn)
        phase = 0.0
    return {"ligand_atoms": atoms, "periodicity": int(periodicity), "phase": phase, "k": float(k)}


def _term_order(term: dict) -> tuple:
    return (*term["ligand_atoms"], term["periodicity"], term["phase"], term["k"])


def path_record(built, prep: dict) -> dict:
    """The path of a leg and the force-field terms it scales, as the leg writes them (``path.json``): the path
    with the version of its rule, its stages and the number of rows of its reference table, whether the restraint
    is in parts, and every coefficient of the decoupled end of the leg. For softened torsions also the two
    patterns, every rotatable bond in the atom numbers of the prepared ligand and in those of the System of this
    leg with the number of torsion terms about it that are scaled, every such term (:func:`softened_term_record`,
    in the atom numbers of the prepared ligand and in ascending order, so that the records of the two legs of a
    ligand can be compared: :func:`decoupled_end_differences`), and the atoms of the ligand
    (:func:`ligand_atom_maps`). ``built``: :func:`alchemical_leg`."""
    from cufep.alchemy.factory import softened_terms
    from cufep.alchemy.torsions import AMIDE, ROTOR

    leg_path = built.path
    record = {"record_version": PATH_RECORD_VERSION, "path": leg_path.to_dict(), "stages": list(leg_path.stages),
              "reference_rows": leg_path.rows, "restraint_in_parts": leg_path.restraint_in_parts,
              "decoupled_end": {"coefficients": leg_path.ends()[1].coefficients()}}
    if built.ligand_axes is not None:
        maps = ligand_atom_maps(prep)
        local = {atom: i for i, atom in enumerate(maps["ligand_to_system"])}
        terms = sorted((softened_term_record([local[a] for a in atoms], periodicity, phase, k)
                        for atoms, periodicity, phase, k in softened_terms(built.alch.system)), key=_term_order)
        about: dict[tuple[int, int], int] = {}
        for term in terms:
            bond = tuple(term["ligand_atoms"][1:3])
            about[bond] = about.get(bond, 0) + 1
        axes = []
        for i, j in built.ligand_axes:
            a, b = sorted((prep["ligand"][i], prep["ligand"][j]))
            axes.append({"ligand_atoms": [int(i), int(j)], "system_atoms": [int(a), int(b)],
                         "torsion_terms": int(about.get((min(i, j), max(i, j)), 0))})
        record["softened_torsions"] = {"rotor_pattern": ROTOR, "amide_pattern": AMIDE, "bonds": axes,
                                       "torsion_terms": int(built.alch.softened_torsions),
                                       "terms": terms, "terms_units": dict(SOFTENED_TERM_UNITS)}
        record["atom_maps"] = maps
    return record


def prepared_ligand_molecule(prep: dict):
    """The prepared ligand of both legs (``prep/ligand.json``) as an RDKit molecule with its hydrogens. Its atoms
    are in the order of the prepared ligand, which is that of ``prep["ligand"]``, the atoms of the ligand in the
    System of a leg."""
    source = prep.get("ligand_json")
    if source is None or not Path(source).exists():
        raise WorkflowError("alchemy.torsion_softening: rotatable needs the prepared ligand (prep/ligand.json), "
                            "from which the rotatable bonds are chosen; it is not there")
    from openff.toolkit import Molecule

    return Molecule.from_json(Path(source).read_text()).to_rdkit()


def softened_axes_of(prep: dict) -> list[tuple[int, int]]:
    """The rotatable axes of the prepared ligand (:func:`cufep.alchemy.torsions.rotatable_axes`), as pairs of
    its own atom numbers (:func:`prepared_ligand_molecule`). Chosen from the one prepared ligand of both legs."""
    from cufep.alchemy.torsions import rotatable_axes

    return [tuple(axis) for axis in rotatable_axes(prepared_ligand_molecule(prep))]


def ligand_atom_maps(prep: dict) -> dict:
    """How the atoms on which the rotatable bonds of a ligand are chosen are numbered, from the molecule the
    patterns are matched on to the System of a leg (the part ``atom_maps`` of ``path.json``; each leg writes the
    atoms of its own System):

    * ``rdkit_without_hydrogens_to_rdkit``: for every atom of the RDKit molecule after its hydrogens are removed
      (:func:`cufep.alchemy.torsions.without_hydrogens`), its number in the molecule before;
    * ``rdkit_to_ligand``: for every atom of the RDKit molecule with its hydrogens, its number in the prepared
      ligand (the same order: :func:`prepared_ligand_molecule`);
    * ``ligand_to_system``: for every atom of the prepared ligand, its atom in the System of this leg."""
    from cufep.alchemy.torsions import without_hydrogens

    molecule = prepared_ligand_molecule(prep)
    system_atoms = [int(a) for a in prep["ligand"]]
    if molecule.GetNumAtoms() != len(system_atoms):
        raise WorkflowError(f"the prepared ligand (prep/ligand.json) has {molecule.GetNumAtoms()} atoms and the "
                            f"System of this leg {len(system_atoms)} ligand atoms: the rotatable bonds chosen on "
                            "the one cannot be named in the other")
    return {"rdkit_without_hydrogens_to_rdkit": [int(i) for i in without_hydrogens(molecule)[1]],
            "rdkit_to_ligand": list(range(len(system_atoms))), "ligand_to_system": system_atoms}

#: settings of ``analysis`` that were added after results were first recorded, with the value that
#: gives the analysis those results were made with: at that value a setting is not written to the
#: record of an analysis (:func:`analysis_record`)
ANALYSIS_SETTINGS_ADDED = {"detect_equilibration": False}

#: settings of ``membrane`` that were added after preparations were first recorded, with the value
#: that gives the prepared systems those were: at that value a setting is not written to the record
#: of a preparation (:func:`prep_made_from`)
MEMBRANE_SETTINGS_ADDED = {"complex_leg": "bilayer", "water": None}

#: settings of ``lambda_schedule`` that were added after start configurations were first recorded, with the
#: value that gives what a leg did before it: given windows were started by the walk through them
#: (``fixed_walk_ps``), and every walk began at the end of the pre-equilibration. At another value the record of
#: the start configurations says how they were made (:func:`given_windows_record`, :func:`start_at_restraint_md`)
LAMBDA_SCHEDULE_SETTINGS_ADDED = {"start_configurations": "walk", "start_from": "pre_equilibration",
                                  # (no well was named for the representative frame)
                                  "start_well": None,
                                  # (every window started from the walk of its leg)
                                  "decoupled_end_start": {"enabled": False, "sterics_at_most": 0.25,
                                                          "end_md_ps": "pooled"}}

#: settings of ``restraints`` that were added after restraints were first recorded, with the value that gives
#: what a restraint was before: at that value a setting is not written to the record of what a restraint was
#: made with (:func:`restraint_made_with`)
RESTRAINT_SETTINGS_ADDED = {"coordinates": "group_centres"}

#: the settings added later, by section of the configuration: a record of a configuration that an
#: earlier version wrote is read with these values where it lacks them (``write_run_record``)
SETTINGS_ADDED = {"alchemy": ALCHEMY_SETTINGS_ADDED, "analysis": ANALYSIS_SETTINGS_ADDED,
                  "membrane": MEMBRANE_SETTINGS_ADDED, "lambda_schedule": LAMBDA_SCHEDULE_SETTINGS_ADDED,
                  "restraints": RESTRAINT_SETTINGS_ADDED,
                  # no water relocation moves and no grand canonical moves of water: the sections as
                  # they are by default
                  "sampling": {"relocation_mc": {"enabled": False, "interval_ps": 4.0, "trial_poses": 16384,
                                                 "inner_fraction": "uniform", "radius_margin_nm": 0.3},
                               "gcmc": {"enabled": False, "interval_ps": 4.0, "attempts": 2500, "batch_size": 1000,
                                        "radius_margin_nm": 0.3, "ghost_waters": "auto",
                                        "excess_chemical_potential_kcal_per_mol": "auto",
                                        "standard_volume_nm3": "auto"},
                               "gamd": GamdConfig().model_dump(mode="json"),
                               # (no record of the binding site in every lambda window)
                               "record_every_window": False,
                               # (no record of the torsions of the ligand in every lambda window)
                               "record_torsions": False,
                               # (no boosted replicas at the end states)
                               "boosted_end_replicas": 0,
                               # (MD 0 for the restraint stored the frames of the solute alone)
                               "record_whole_system_frames": False}}

#: the file beside the samples of a complex leg that says what the columns of the record of its binding site are
#: (``sampling.record_every_window``, :mod:`cufep.sampling.site`)
SITE_RECORD = "site_record.json"


def gcmc_in(cfg: Config, leg: str | None) -> bool:
    """Whether the leg makes grand canonical moves of water (``sampling.gcmc``): the complex leg, if
    they are enabled. Such a leg has ghost waters from its pre-equilibration on and no barostat in
    its alchemical run. The one rule, which the check of a configuration reads too
    (:func:`cufep.config.schema.makes_water_moves`)."""
    from cufep.config.schema import makes_water_moves

    return makes_water_moves(cfg, leg)


def gcmc_water_values(cfg: Config) -> tuple[float, float]:
    """(excess chemical potential of water in kcal/mol, standard volume in nm^3) of the moves: the
    numbers of the configuration, or with ``auto`` those of the water model
    (:func:`cufep.prep.water.bulk_water_values`; a model without them is refused when the
    configuration is read)."""
    from cufep.prep.water import bulk_water_values

    g = cfg.sampling.gcmc
    known = bulk_water_values(cfg.forcefield.water) or (None, None)
    mu = known[0] if g.excess_chemical_potential_kcal_per_mol == "auto" else g.excess_chemical_potential_kcal_per_mol
    volume = known[1] if g.standard_volume_nm3 == "auto" else g.standard_volume_nm3
    return float(mu), float(volume)


def switching_record(switch) -> dict:
    """Identify the propagation and work convention even for identical input YAML.

    Earlier LFMiddle records omitted the velocity conversions or made them
    only at the ends of the path. Water-Swap also lacked the bulk correction
    in the first version. Blocks v1 ran trials on the live backend. Keep
    those records unmodified on analysis, including the absent backend key.
    """
    from cufep.backends.openmm_stock import StockBackend

    return {**switch.model_dump(mode="json"), "protocol": "lfmiddle-blocks-v2", "trial_backend": StockBackend.name}


def gcmc_record(cfg: Config) -> dict:
    """What of ``sampling.gcmc`` the files of a leg with the moves depend on, the two numbers of the
    water as they are used (``auto`` resolved), and the rule of the mover where versions differ in it
    (:data:`cufep.sampling.gcmc.INSERTED_WATER_VELOCITIES`): samples that record another rule, or none,
    are not continued by this version."""
    from cufep.sampling.gcmc import INSERTED_WATER_VELOCITIES

    mu, volume = gcmc_water_values(cfg)
    switch = getattr(cfg.sampling.gcmc, "ncmc", None)
    moves = cfg.sampling.gcmc.model_dump(mode="json")
    if switch is not None:
        moves["ncmc"] = switching_record(switch)
    return {**moves, "excess_chemical_potential_kcal_per_mol": mu,
            # the pressure at which the cell the leg is fixed in was equilibrated
            "cell_pressure_bar": float(cfg.thermodynamics.pressure_bar),
            "standard_volume_nm3": volume,
            WATER_RULE: ("reverse before NCMC, propagate momenta"
                         if switch is not None
                         else INSERTED_WATER_VELOCITIES)}


def leg_system(cfg: Config, prep: dict, leg: str):
    """(System, specification of the grand canonical moves of water or None) of a leg: the prepared
    System as every MD of the leg and its alchemical System are made of it.

    With the moves (:func:`gcmc_in`) the waters that are ghosts at the start have no nonbonded
    interactions in it (:func:`cufep.sampling.gcmc.ghosts_off`): the pre-equilibration, which has a
    barostat, settles the cell without them, and the alchemical run, which has none, starts with
    the waters it then has. One function for the run of a leg and the check before a run."""
    import openmm as mm

    system = mm.XmlSerializer.deserialize(prep["system_xml"])
    if not gcmc_in(cfg, leg):
        return system, None
    from cufep.sampling.gcmc import GcmcError, gcmc_spec, ghosts_off

    g = cfg.sampling.gcmc
    mu, volume = gcmc_water_values(cfg)
    try:
        spec = gcmc_spec(system, prep["topology"], prep["positions"], np.asarray(prep["box"], dtype=float),
                         prep["ligand"], cfg.dynamics.cutoff_nm, cfg.alchemy.softcore_alpha, cfg.alchemy.softcore_b,
                         cfg.thermodynamics.temperature_K, g.interval_ps, g.attempts, g.batch_size,
                         g.radius_margin_nm, mu, volume, None if g.ghost_waters == "auto" else int(g.ghost_waters))
    except GcmcError as exc:
        raise WorkflowError(f"sampling.gcmc cannot be used with this system: {exc}") from exc
    ghosts_off(system, spec.waters[spec.ghosts].reshape(-1))
    return system, spec


def alchemy_record(cfg: Config, leg: str | None = None, charge: dict | None = None) -> dict:
    """The ``alchemy`` section as the conditions of samples record it (ALCHEMY_SETTINGS_ADDED). For the solvent
    ``leg`` without ``restraint_schedule``: that leg has no restraint, so its System, its states and its samples
    are the same whatever the setting is, and its record does not name it."""
    record = cfg.alchemy.model_dump(mode="json")
    if charge is None:  # a neutral ligand in a file of both kinds uses the ordinary System
        record.pop("charge_change", None)
    if leg == "solvent":
        record.pop("restraint_schedule", None)
    return {key: value for key, value in record.items()
            if key not in ALCHEMY_SETTINGS_ADDED or value != ALCHEMY_SETTINGS_ADDED[key]}


def electrostatics_annihilated(conditions: dict | None) -> bool:
    """Whether samples with these recorded conditions were made with the electrostatics inside
    the ligand annihilated (``alchemy.annihilate_electrostatics``); samples that do not say so
    were made with them kept, the only treatment there was."""
    settings = (conditions or {}).get("settings")
    alchemy = settings.get("alchemy") if isinstance(settings, dict) else None
    return bool(alchemy.get("annihilate_electrostatics", False)) if isinstance(alchemy, dict) else False


def torsion_softening_of(conditions: dict | None) -> str:
    """How samples with these recorded conditions treated the proper torsions about the rotatable bonds of the
    ligand (``alchemy.torsion_softening``): ``rotatable`` if they were scaled to zero along the leg, so that the
    ligand ends without them; samples that do not say so kept them (``off``), the only treatment there was."""
    settings = (conditions or {}).get("settings")
    alchemy = settings.get("alchemy") if isinstance(settings, dict) else None
    return str(alchemy.get("torsion_softening", "off")) if isinstance(alchemy, dict) else "off"


def alchemical_box(eq, gcmc=None, leg_dir: Path | None = None) -> np.ndarray:
    """The cell in which the alchemical run of a leg starts, from its pre-equilibration (the arrays
    of ``equil.npz``): the cell of its last configuration, which a leg with grand canonical moves of
    water (``gcmc``), without a barostat after that, keeps (grand's examples go on from the last frame
    of an MD at constant pressure). Before 2026-11-28 such a leg was fixed in the mean cell of the second
    half of the pre-equilibration, every molecule of the last configuration shifted whole into it: in a
    bilayer whose cell still drifted the molecules then overlapped (A2A 4b~4m, the mean cell 2.3 % shorter in
    z than the last one: a CUDA failure on the plugin, NaN on stock OpenMM).

    A leg with the moves that has run already (``leg_dir``) stays in the cell it has run in
    (:func:`fixed_cell_of`): its System, whose checksum its samples record, has that cell, and a leg of
    the earlier rule is continued in its mean cell (review of PR #21: with the last cell its samples were
    refused as made with another System)."""
    if gcmc is not None and leg_dir is not None:
        kept = fixed_cell_of(leg_dir)
        if kept is not None:
            return kept
    return np.asarray(eq["box"], dtype=float)


def positions_in_cell(positions, box, new_box, molecules) -> np.ndarray:
    """A configuration moved into another cell as a barostat moves it: every molecule is shifted as
    a whole, so that its centre keeps its fractional coordinates. No distance within a molecule
    changes (constraints, virtual sites). For a cell that differs little from that of the configuration:
    a leg of the earlier rule of :func:`alchemical_box` whose start configurations are made again in
    the cell it has run in, and the check of the values of bulk water (``spikes/m35_bulk_water_gcmc.py``).
    Between cells that differ by percent the molecules of a dense system overlap afterwards."""
    x = np.array(positions, dtype=float)
    transform = np.linalg.inv(np.asarray(box, dtype=float)) @ np.asarray(new_box, dtype=float)
    for atoms in molecules:
        index = np.fromiter(atoms, dtype=np.int64)
        centre = x[index].mean(axis=0)
        x[index] += centre @ transform - centre
    return x


def fixed_cell_of(leg_dir: Path) -> np.ndarray | None:
    """The cell a leg without a barostat has run in so far (all replicas of such a leg have one cell): that of
    the checkpoint of its replica exchange, which is where the leg goes on from; for a leg without one, that of
    the start configurations of its lambda windows, if they are those of its windows (start configurations of
    other windows are made again, :func:`stored_windows`, and their cell is not the leg's: second review of PR
    #21, such a file was taken before the checkpoint and the leg could not be continued). None for a leg that
    has neither."""
    from cufep.alchemy.schedule import Schedule

    def cell(path: Path) -> np.ndarray | None:
        with np.load(path, allow_pickle=False) as stored:
            if "boxes" in stored.files and len(stored["boxes"]):
                return np.asarray(stored["boxes"][0], dtype=float)
        return None

    leg_dir = Path(leg_dir)
    checkpoint = leg_dir / "hrex" / "checkpoint.npz"
    if checkpoint.exists():
        found = cell(checkpoint)
        if found is not None:
            return found
    start_file, sched_file = leg_dir / "start_configs.npz", leg_dir / "schedule.yaml"
    if sched_file.exists() and has_starts_of(leg_dir, Schedule.load(sched_file)):
        return cell(start_file)
    return None


def samples_settings(cfg: Config, leg: str | None = None, charge: dict | None = None) -> dict:
    """The settings that the samples of a leg depend on and that their other recorded conditions
    (states, temperature, pressure, dynamics, System checksum) do not name in the words of the
    configuration: the soft-core and the electrostatics inside the ligand, REST2, the length of an
    iteration and the tail correction; and, for the ``leg`` that has them (the complex leg), the
    water relocation moves. The moves are written only where they are made, so that the samples
    of every leg without them, also those of earlier versions, have the record they had."""
    settings = {"alchemy": alchemy_record(cfg, leg, charge), "rest2": cfg.sampling.rest2.model_dump(mode="json"),
                "time_per_iteration_ps": float(cfg.sampling.time_per_iteration_ps),
                "tail": None if cfg.analysis.lrc == "none" else {"cutoff_nm": float(cfg.analysis.lrc_cutoff_nm)}}
    if charge is not None:
        settings["charge"] = charge
    if cfg.sampling.gamd.enabled:
        settings["gamd"] = cfg.sampling.gamd.model_dump(mode="json")
    if leg == "complex" and cfg.sampling.relocation_mc.enabled:
        settings["relocation_mc"] = cfg.sampling.relocation_mc.model_dump(mode="json")
    if gcmc_in(cfg, leg):
        settings["gcmc"] = gcmc_record(cfg)
    if boosted_end_replicas(cfg, leg):
        settings["boosted_end_replicas"] = boosted_end_replicas(cfg, leg)
    if leg is not None and not path_of(cfg, leg).is_first_path:
        # the path of the leg with the version of its rule; samples of the path of the first versions name none
        settings["path"] = path_of(cfg, leg).to_dict()
    if receptor_confined(cfg, leg):
        settings["receptor_reorganization"] = receptor_region_settings(cfg)
    return settings


def receptor_confined(cfg: Config, leg: str | None) -> bool:
    """Whether the leg is run with the receptor confined (``receptor_reorganization.mode: confine_release``):
    the complex leg."""
    return leg == "complex" and cfg.receptor_reorganization.mode != "off"


def receptor_region_settings(cfg: Config) -> dict:
    """The settings the restraint on the receptor is made with (``receptor_reorganization`` without the number
    of lambda windows of the legs that switch it on)."""
    data = cfg.receptor_reorganization.model_dump(mode="json")
    data.pop("windows", None)
    return data


def boosted_end_replicas(cfg: Config, leg: str | None) -> int:
    """How many boosted replicas each end state of ``leg`` has (``sampling.boosted_end_replicas``, the complex leg
    alone); 0 for every other leg."""
    return int(cfg.sampling.boosted_end_replicas) if leg == "complex" else 0


def boosted_scales(start: float, peak: float, n: int) -> list[float]:
    """The REST2 scales of ``n`` boosted replicas attached to a window whose scale is ``start``, from it outwards:
    the inverse temperature of the hot region falls linearly from that of the window to that of ``peak`` (Jiang,
    Thirman, Jo and Roux, J. Phys. Chem. B 2018, 122, 9435: "linearly increasing biasing strengths", the rescaling
    0.8125 to 0.25 in four steps from an unbiased end; the largest scale here is ``sampling.rest2.scale``, cuFEP's
    own: a stronger one isomerises amide bonds, docs/configuration.md)."""
    first, last = 1.0 / float(start), 1.0 / float(peak)
    return [1.0 / (first - (i + 1) * (first - last) / int(n)) for i in range(int(n))]


def boosted_windows(states: list) -> tuple[int, int]:
    """The windows of the complex leg to which boosted replicas are attached: its decoupled end (the last window) and
    its restrained coupled state, the first window with the restraint on (the end of the restrain stage). These are
    the two ends of the replica exchange of the paper, whose holo end is restrained ("U(lambda_LJ=1, lambda_elec=1,
    lambda_rstr=1)"; the restraint is released in a stage of its own): a boosted replica of the unrestrained first
    window would let a heated ligand leave the site (review of 110b246)."""
    from cufep.sampling.states import restraint_coefficients

    holo = next(i for i, s in enumerate(states) if min(restraint_coefficients(s)) >= 1.0 - 1e-9)
    return len(states) - 1, holo


def boosted_replicas(cfg: Config, leg: str, schedule) -> list[tuple[int, object]]:
    """The boosted replicas of a leg (``sampling.boosted_end_replicas``; none without the setting), in the order of
    the states of its replica exchange: those of its decoupled end, then those of its restrained coupled state
    (:func:`boosted_windows`), each as ``(the place of the window it is made from, its state)``: a copy of that
    window with the REST2 scales of :func:`boosted_scales` from the scale of the window outwards. The one place
    where they are made: their states, the window each is made from and their start configurations follow from it."""
    from dataclasses import replace

    n = boosted_end_replicas(cfg, leg)
    if not n:
        return []
    peak = cfg.sampling.rest2.scale
    return [(index, replace(schedule.states[index], rest2_scale=s))
            for index in boosted_windows(list(schedule.states))
            for s in boosted_scales(schedule.states[index].rest2_scale, peak, n)]


def replica_states(cfg: Config, leg: str, schedule) -> list[dict]:
    """The states of the replica exchange of a leg: its lambda windows, then with ``sampling.boosted_end_replicas``
    the boosted replicas of its decoupled end and those of its restrained coupled state (:func:`boosted_replicas`).
    The one list for the run of a leg, the conditions it is held to before a run, and its analysis (the samples
    record how many are boosted, :func:`cufep.sampling.storage.path_samples`)."""
    return [state.to_dict() for state in [*schedule.states, *(state for _index, state in
                                                               boosted_replicas(cfg, leg, schedule))]]


def replica_state_table(cfg: Config, leg: str, schedule) -> list[dict]:
    """One row per state of the replica exchange of a leg, in the order of :func:`replica_states`, with what says
    which state it is: its persistent ID (``state_id``), the ID of the window it was made from
    (``parent_state_id``: None for a lambda window of the schedule), its progress on the path of the leg (``t``) and
    every coefficient by its name (:meth:`cufep.alchemy.schedule.Schedule.state_table`, whose rows those of the
    windows are). A boosted replica is an auxiliary window: it is not on the alchemical path, its ID is a new one
    (:func:`cufep.alchemy.schedule.new_state_id`, numbered on from the IDs of the schedule), its parent is the
    window it is a copy of, named when it is made and not found again by its lambda values, and its ``t`` and
    lambda values are those of that window."""
    from cufep.alchemy.schedule import new_state_id

    rows = schedule.state_table()
    first = new_state_id(schedule.state_ids)
    for j, (index, state) in enumerate(boosted_replicas(cfg, leg, schedule)):
        rows.append({**rows[index], **state.coefficients(), "state_id": first + j,
                     "parent_state_id": schedule.state_ids[index]})
    return rows


def replica_state_ids(cfg: Config, leg: str, schedule) -> dict:
    """What the samples of a leg record of the identity of the states of :func:`replica_states`, as
    :func:`leg_spec` is given it: ``state_ids`` and ``parent_state_ids`` in the order of the states
    (:func:`replica_state_table`), and ``stage_state_ids``, the stages of the path by the IDs of their first and
    last window (:meth:`cufep.alchemy.schedule.Schedule.stage_state_ids`). The one record for the run of a leg and
    for the conditions it is held to before a run; the analysis reads it from the samples."""
    table = replica_state_table(cfg, leg, schedule)
    return {"state_ids": [row["state_id"] for row in table],
            "parent_state_ids": [row["parent_state_id"] for row in table],
            "stage_state_ids": schedule.stage_state_ids()}


def with_boosted_starts(cfg: Config, leg: str, schedule, configs: tuple) -> tuple:
    """The start configurations of the replicas of :func:`replica_states`: those of the windows, then for every
    boosted replica the one of the window it is made from."""
    rows = [index for index, _state in boosted_replicas(cfg, leg, schedule)]
    if not rows:
        return configs
    return tuple(np.concatenate([np.asarray(a), np.asarray(a)[rows]]) for a in configs)


def windows_settings(cfg: Config, leg: str | None = None, charge: dict | None = None) -> dict:
    """The settings of the System that the start configurations of the lambda windows of a leg
    were made with, and its windows too where the same precalculation chose them: the soft-core
    and the electrostatics inside the ligand, and REST2. (What else the System depends on is
    recorded and checked where it is made: the prepared systems, the pre-equilibration, the
    restraint.) The settings of ``lambda_schedule`` are not among them: a leg that has its windows
    keeps them, and its log says so every time. With the receptor confined
    (``receptor_reorganization.mode: confine_release``, the complex leg) the settings of its region
    are among them, and only then."""
    settings = {"alchemy": alchemy_record(cfg, leg, charge), "rest2": cfg.sampling.rest2.model_dump(mode="json")}
    if charge is not None:
        settings["charge"] = charge
    if cfg.sampling.gamd.enabled:
        settings["gamd"] = cfg.sampling.gamd.model_dump(mode="json")
    if receptor_confined(cfg, leg):
        settings["receptor_reorganization"] = receptor_region_settings(cfg)
    return settings


def start_record(cfg: Config, schedule, how: dict, leg: str | None = None, charge: dict | None = None) -> dict:
    """What is written with the start configurations of the lambda windows of a leg (``made_with``
    of ``start_configs.npz``): how they were made (``how``: the way, and whether this
    precalculation chose the windows or they were given), the settings of the System they were
    made with (:func:`windows_settings`) and the windows they are of."""
    return {**how, "settings": windows_settings(cfg, leg, charge),
            "states": [state.to_dict() for state in schedule.states]}


def start_record_of(start_file: Path) -> dict:
    """The record written with the start configurations in ``start_file`` (:func:`start_record`);
    empty for a file of a version that wrote none."""
    with np.load(start_file) as data:
        made = json.loads(str(data["made_with"])) if "made_with" in data.files else {}
    return made if isinstance(made, dict) else {}


def starts_are_of(made: dict, schedule) -> bool:
    """Whether start configurations with the record ``made`` are those of the windows of
    ``schedule``. A record that does not name its windows (an earlier version) does not say they
    are others."""
    return made.get("states") is None or made["states"] == [state.to_dict() for state in schedule.states]


def _starts_exist(start_file: Path, schedule) -> bool:
    if start_file.exists():
        return True
    # publish_windows writes the starts first. Regenerating only them would put a new
    # set of configurations under the old calibration and give it a valid checksum.
    if "gamd" in schedule.provenance:
        raise WorkflowError(f"{start_file} is missing for the saved GaMD calibration. "
                            "Restore the original file or use --reschedule to make new windows")
    return False


def has_starts_of(leg_dir: Path, schedule) -> bool:
    """Whether a leg has the start configurations of the lambda windows of ``schedule``: the file is there, its
    record does not name other windows (:func:`starts_are_of`) and it holds one configuration per window. A leg
    without them remakes them unless they belong to a frozen GaMD calibration. The one rule of the run
    of a leg, of the cell a leg has run in (:func:`fixed_cell_of`) and of the checks before a run."""
    start_file = Path(leg_dir) / "start_configs.npz"
    if not _starts_exist(start_file, schedule):
        return False
    made = start_record_of(start_file)
    with np.load(start_file) as start:
        n_configs = len(start["positions"]) if "positions" in start.files else 0
        if (made.get("settings") or {}).get("charge") or "charge_start_sha256" in made:
            from cufep.alchemy.charge import start_identity

            keys = ["positions", "boxes", "velocities"] + (["water_on"] if "water_on" in start.files else [])
            if (not (made.get("settings") or {}).get("charge") or not made.get("states")
                    or not set(keys).issubset(start.files) or n_configs != len(made["states"])
                    or made.get("charge_start_sha256") != start_identity(made, {k: start[k] for k in keys})):
                raise WorkflowError(f"{start_file}: charged start configurations changed. "
                                    "Restore the original file or use --reschedule to make new windows")
        if "gamd" in schedule.provenance:
            from cufep.alchemy.gamd_schedule import start_digest

            keys = ["positions", "boxes", "velocities"] + (["water_on"] if "water_on" in start.files else [])
            if (not set(keys).issubset(start.files) or n_configs != len(schedule.states)
                    or made.get("states") != [s.to_dict() for s in schedule.states]
                    or made.get("gamd_start_sha256") != start_digest(schedule, (start[k] for k in keys))):
                raise WorkflowError(f"{start_file} does not match the GaMD calibration of these windows. "
                                    "Nothing was changed. Use --reschedule to make new windows")
    return starts_are_of(made, schedule) and n_configs == len(schedule.states)


def check_windows_settings(made: dict, settings: dict, where: Path, log=print) -> bool:
    """Refuse lambda windows and start configurations that were made with another System than this
    run gives (review of dd075d6: a leg that had its windows and no samples yet took them over
    after ``alchemy.annihilate_electrostatics`` was changed, and its result described windows that
    adaptive lambda scheduling had chosen with the other System). Files of a version that did not
    record the settings are used as they are, and False is returned: a run that samples such
    windows for the first time says in its result that their origin could not be checked. The
    one check for the check before a run and for the run of a leg. ``settings``: those of this run
    (:func:`windows_settings` for the ABFE; a relative leg has its own)."""
    stored = made.get("settings")
    if stored is None:
        if "charge" in settings:
            raise WorkflowError(f"{where}: no record of the requested charge protocol. Use --reschedule.")
        if "water_swap" in settings or (settings.get("gcmc") or {}).get("ncmc"):
            raise WorkflowError(f"{where}: no record of the requested water protocol. Use --reschedule.")
        log(f"the lambda windows of this leg and their start configurations: {where} was written by a version that "
            "did not record the settings they were made with; they are used as they are")
        return False
    differing = settings_differences(stored, settings)
    if differing:
        raise WorkflowError(
            f"the lambda windows of this leg and their start configurations ({where}) were made with other settings "
            f"than this run gives ({'; '.join(differing[:8])}{' ...' if len(differing) > 8 else ''}). Nothing was "
            "changed. Use the same settings, or start the leg anew with --reschedule.")
    return True


def alchemical_leg(cfg: Config, system, prep: dict, box, restraint, is_complex: bool, gcmc=None, receptor=None):
    """The alchemical System of a leg as its samples are made with it, and what belongs to it.

    One function for the run of a leg (:func:`run_leg`) and for the check before a run
    (:func:`check_leg_reuse`), so that both get the same System to the byte of its XML, which is
    what the checksum in the conditions of the samples is taken of. The order is part of that:
    the equilibrated ``box`` is set on the prepared ``system`` of the leg (which is changed), the
    alchemical System is made from it, the force of the ``restraint`` (None for the solvent leg)
    is added, then that of the restraint on the receptor (``receptor``, with
    ``receptor_reorganization.mode: confine_release`` in the complex leg), and the result is
    serialised. Needs no GPU. ``system`` and ``gcmc`` are those of
    :func:`leg_system`: with grand canonical moves of water the System has its ghosts switched off,
    and ``box`` is the cell the leg is fixed in (:func:`alchemical_box`).

    Returns a namespace: ``alch`` (:func:`cufep.alchemy.factory.make_alchemical_system`), ``xml``,
    ``tail`` (the record of the tail correction, None with ``analysis.lrc: none``), ``rest2_on``,
    ``hot_atoms`` and ``hot_residues`` (the protein part of the REST2 region), and ``gamd``
    (the regions and checksum of the dihedral boost force, or None).
    """
    from types import SimpleNamespace

    import openmm as mm

    from cufep.alchemy.factory import make_alchemical_system
    from cufep.alchemy.lrc import TailEnergy

    system.setDefaultPeriodicBoxVectors(*[mm.Vec3(*row) for row in box])      # the equilibrated box
    rest2 = cfg.sampling.rest2
    rest2_on = rest2.scale > 1.0
    hot_atoms, hot_residues = ([], [])
    if rest2_on and is_complex:
        hot_atoms, hot_residues = rest2_region(rest2, prep["topology"], prep["positions"], prep["ligand"],
                                               prep["protein"], prep.get("input_chains"))
    # the path of the leg: on that of the first versions nothing below differs from what it always was
    leg_path = path_of(cfg, "complex" if is_complex else "solvent")
    ligand_axes = softened_axes_of(prep) if leg_path.softened else None
    bonds = [(b[0].index, b[1].index) for b in prep["topology"].bonds()]
    alch = make_alchemical_system(system, prep["ligand"], cfg.alchemy.softcore_alpha, rest2=rest2_on,
                                  rest2_atoms=hot_atoms, bonds=bonds,
                                  annihilate_electrostatics=cfg.alchemy.annihilate_electrostatics,
                                  softcore_b=cfg.alchemy.softcore_b,
                                  softened_axes=None if ligand_axes is None else
                                  [(prep["ligand"][i], prep["ligand"][j]) for i, j in ligand_axes])
    charge = prep.get("charge")
    charge_solute = []
    if charge is not None:
        from cufep.alchemy.charge import charge_solute as distance_reference
        from cufep.alchemy.counterion import install, select_ions

        if cfg.alchemy.charge_change != "counterion":
            raise WorkflowError("the prepared system requires alchemy.charge_change: counterion")
        actual = select_ions(system, prep["topology"], prep["positions"], prep["box"], prep["ligand"],
                             charge["formal_charge_e"], cfg.forcefield.water)
        if actual != charge:
            raise WorkflowError("the prepared counterions differ from the solvated system")
        charge_solute = distance_reference(prep["topology"], prep["ligand"])
        install(alch, charge, gcmc)
    elif cfg.alchemy.charge_change == "counterion":
        from cufep.alchemy.charge import require_charge

        require_charge(math.fsum(p[0] for p in alch.ligand_parameters), what="ligand without a counterion")
    if restraint is not None:
        from cufep.alchemy.lddm import SphericalEulerRestraint

        # (the forces of a least-squares rotation hold a reference position for every particle of the System)
        every = {"particles": alch.system.getNumParticles()} if isinstance(restraint, SphericalEulerRestraint) else {}
        alch.system.addForce(restraint.create_force(parts=leg_path.restraint_in_parts, **every))
    if receptor is not None:
        # receptor_reorganization.mode: confine_release: the restraint on the receptor's region, the same in every
        # lambda window of the complex leg (cufep.alchemy.receptor_restraint); it is in the group of the forces
        # that no lambda scales
        alch.system.addForce(receptor.create_force())
    gamd = None
    if cfg.sampling.gamd.enabled:
        from cufep.alchemy.gamd import install_gamd
        from cufep.config.schema import Rest2Config

        pocket = []
        if is_complex:
            # Use the same whole-residue selection, independent of the disabled REST2 settings.
            cutoff = cfg.sampling.gamd.pocket_cutoff_nm
            selection = Rest2Config(region="pocket", pocket_cutoff_nm=cutoff)
            pocket, _ = rest2_region(selection, prep["topology"], prep["positions"], prep["ligand"], prep["protein"])
            if not pocket:
                raise WorkflowError(f"sampling.gamd.pocket_cutoff_nm = {cutoff:g} selects no protein residues "
                                    "for the GaMD boost of the complex leg")
        gamd = install_gamd(alch.system, prep["ligand"], pocket, bonds, hybrid=False)
    xml = mm.XmlSerializer.serialize(alch.system)
    tail = None
    if cfg.analysis.lrc in ("reweight", "isotropic"):
        every_water = system
        if gcmc is not None:
            # the tail correction counts the waters of each configuration that interact (the worker
            # tells it which do not): it is set up with all of them
            from cufep.sampling.gcmc import every_water_on

            every_water = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
            every_water_on(every_water, gcmc)
        tail = TailEnergy.from_system(every_water, prep["ligand"], alch.ligand_parameters, cfg.dynamics.cutoff_nm,
                                      cfg.analysis.lrc_cutoff_nm).to_dict()
    # water relocation moves (the complex leg): what a mover needs of the fully interacting system
    relocation = None
    moves = cfg.sampling.relocation_mc
    if is_complex and moves.enabled:
        from cufep.sampling.relocation_mc import RelocationError, relocation_spec

        try:
            relocation = relocation_spec(
                system, prep["topology"], prep["positions"], np.asarray(box, dtype=float), prep["ligand"],
                cfg.dynamics.cutoff_nm, cfg.alchemy.softcore_alpha, cfg.alchemy.softcore_b,
                cfg.thermodynamics.temperature_K, moves.trial_poses,
                None if moves.inner_fraction == "uniform" else float(moves.inner_fraction), moves.interval_ps,
                moves.radius_margin_nm)
        except RelocationError as exc:
            raise WorkflowError(f"sampling.relocation_mc cannot be used with this system: {exc}") from exc
    return SimpleNamespace(alch=alch, xml=xml, tail=tail, rest2_on=rest2_on, hot_atoms=hot_atoms,
                           charge=charge, charge_solute=charge_solute,
                           hot_residues=hot_residues, relocation=relocation, gcmc=gcmc, gamd=gamd,
                           leg="complex" if is_complex else "solvent", path=leg_path, ligand_axes=ligand_axes)


def leg_spec(cfg: Config, built, states: list[dict], barostat: str, timestep_fs: float, backend_name: str, seed: int,
             **more):
    """What the workers of a leg are given (:class:`cufep.sampling.worker.LegSpec`), from the
    configuration and the alchemical System of the leg (:func:`alchemical_leg`).

    Its ``conditions()`` are what the samples record, so the run of a leg and the check before a
    run make it here, in one place. ``timestep_fs`` is the time step that was used in the
    pre-equilibration, ``more`` what only a run needs (name, frame atoms, MPS share) and the IDs of
    ``states`` (:func:`replica_state_ids`, which are among the conditions).
    """
    from cufep.sampling.worker import LegSpec

    iteration_ps = cfg.sampling.time_per_iteration_ps
    # a leg with grand canonical moves of water has no barostat: its cell is fixed (alchemical_box)
    fixed_cell = getattr(built, "gcmc", None) is not None
    charge = getattr(built, "charge", None)
    settings = samples_settings(cfg, getattr(built, "leg", None), charge)
    if charge:
        from cufep.alchemy.charge import total_charges
        from cufep.engine.protocol import state_from_dict

        more["charge_totals"] = total_charges(built.alch.system, [state_from_dict(s) for s in states])
        more["charge_solute"] = built.charge_solute
    return LegSpec(
        name=more.pop("name", "leg"),
        system_xml=built.xml,
        states=states,
        # the boosted replicas at the end states are the last states (replica_states)
        boosted_states=2 * boosted_end_replicas(cfg, getattr(built, "leg", None)),
        n_atoms=built.alch.system.getNumParticles(),
        backend=backend_name,
        precision=_precision(cfg, backend_name),
        platform=cfg.backend.platform,
        temperature_K=cfg.thermodynamics.temperature_K,
        pressure_bar=None if fixed_cell else cfg.thermodynamics.pressure_bar,
        barostat="none" if fixed_cell else barostat,
        barostat_frequency=cfg.dynamics.barostat_frequency,
        exchange=cfg.sampling.exchange,
        friction_per_ps=cfg.dynamics.friction_per_ps,
        timestep_fs=timestep_fs,
        steps_per_iteration=planned_iterations(iteration_ps, timestep_fs, 0.0, 0.0).steps_per_iteration,
        seed=seed,
        cpu_threads=cfg.resources.cpu_threads_per_worker,
        lrc=built.tail,
        settings=settings,
        relocation=getattr(built, "relocation", None),
        gcmc=getattr(built, "gcmc", None),
        box_safety=1.3 if barostat == "membrane" and not fixed_cell else None,
        **more,
    )


def conditions_of_this_run(cfg: Config, lig_dir: Path, leg: str, repeat: int, prep_info: dict, backend_name: str,
                           n_stored: int) -> dict:
    """The conditions under which this run would sample a leg that has files, made from those
    files as :func:`run_leg` makes them, without a GPU and without writing anything.

    For samples that record their conditions and not the settings behind them (one version of
    cuFEP wrote such): nothing but the checksum of the System says what soft-core, restraint or
    REST2 region they were made with, so the System of this run is built to compare it. Raises
    ConditionsError if a file that is needed for that is not there.
    """

    from cufep.alchemy.lddm import restraint_from_dict
    from cufep.alchemy.schedule import Schedule
    from cufep.sampling.storage import ConditionsError

    leg_dir = lig_dir / f"repeat_{repeat}" / leg
    is_complex = leg == "complex"
    needed = {"the prepared system": lig_dir / "prep" / f"{leg}_system.xml",
              "the pre-equilibration": leg_dir / "equil.npz", "the lambda schedule": leg_dir / "schedule.yaml"}
    if is_complex:
        needed["the restraint"] = leg_dir / "restraint.json"
    missing = [f"{name} ({path.name})" for name, path in needed.items() if not path.exists()]
    if missing:
        raise ConditionsError(
            f"the {n_stored} iterations of samples in {leg_dir / 'hrex'} were written by a version of cuFEP that "
            "recorded a checksum of their System and not the settings behind it. To see whether this run would "
            f"continue them under the same conditions the System has to be built again, and {', '.join(missing)} "
            "of this leg is not there. Nothing was changed. The samples can be analysed (cufep analyze); to sample "
            "the leg anew, use --reschedule.")
    prep = load_prepared(lig_dir / "prep", leg)
    eq = np.load(leg_dir / "equil.npz")
    restraint = restraint_from_dict(json.loads((leg_dir / "restraint.json").read_text())["restraint"]) \
        if is_complex else None
    system, gcmc = leg_system(cfg, prep, leg)
    receptor = None
    if receptor_confined(cfg, leg):
        from cufep.receptor_cycle import check_stored_restraint

        receptor = check_stored_restraint(cfg, leg_dir, lambda _line: None)
    built = alchemical_leg(
        cfg, system, prep, alchemical_box(eq, gcmc, leg_dir), restraint, is_complex, gcmc, receptor=receptor
    )
    schedule = Schedule.load(leg_dir / "schedule.yaml")
    barostat = prep_info["complex_barostat"] if is_complex else "isotropic"
    return leg_spec(cfg, built, replica_states(cfg, leg, schedule), barostat, float(eq["timestep_fs"]), backend_name,
                    0, **replica_state_ids(cfg, leg, schedule)).conditions()


def leg_is_complete(leg_hrex: Path, total: int) -> bool:
    """Whether the samples in ``leg_hrex`` are complete as they are: their checkpoint names ``total``
    or more rows (those it records, or for a checkpoint of an earlier version, which did not record
    them, its iteration) and the stored samples are exactly those. Samples that hold rows their
    checkpoint does not name are not complete: they are resumed, and the resume cuts them to the
    checkpoint. The one rule of run_leg and of the check before a run."""
    from cufep.sampling.storage import stored_attributes

    path = Path(leg_hrex) / "checkpoint.npz"
    if not path.exists():
        return False
    with np.load(path, allow_pickle=False) as data:
        extra = json.loads(str(data["extra"])) if "extra" in data.files else {}
        iteration = int(data["iteration"])
    stored, attrs = stored_attributes(leg_hrex)
    if "rows" in extra:
        return int(extra["rows"]) >= total and stored == int(extra["rows"])
    # a checkpoint of an earlier version does not say which rows are its own: after a warm-up that was
    # not stored, its iteration and the rows stored after it can add up to the same number (review of
    # PR 1). Such a leg is complete only if the result of its finished run was made from exactly the
    # rows it holds (result.previous.json once a run of the leg has begun)
    for name in ("result.json", "result.previous.json"):
        result_path = Path(leg_hrex).parent / name
        if result_path.exists():
            try:
                data = json.loads(result_path.read_text())
            except ValueError:
                return False
            used = data.get("n_iterations_stored")
            production = (data.get("analysis") or {}).get("n_iterations_used")
            if used is None and isinstance(production, int):
                used = production + int(attrs.get("n_equilibration_iterations", 0))
            return used == stored == iteration and iteration >= total
    return False


def take_complete_leg(storage, n_equilibration: int, total: int, cfg, log=print) -> None:
    """A leg that holds all its iterations (:func:`leg_is_complete`) is analysed as it is, with the
    boundary of the equilibration of this run, which can differ from that of the run that made its
    samples (review of PR 1: 20 + 100 iterations asked for as 40 + 80 were analysed with 20). The
    plan of this run is recorded with the samples, so that a later analysis takes the same."""
    log(f"the leg holds all its {total} iterations; its samples are analysed as they are")
    before = storage.attributes().get("n_equilibration_iterations")
    if before is not None and int(before) != int(n_equilibration):
        log(f"the first {n_equilibration} of its iterations are equilibration in this run ({before} in the run that "
            "made them)")
    storage.set_plan(n_equilibration, total, analysis_record(cfg))


def old_checkpoint_refusal(leg_hrex: Path) -> str | None:
    """Why the checkpoint in ``leg_hrex`` cannot be continued from, or None: one of an earlier
    version does not record how many of its iterations were stored, and iterations that were run
    without being stored (a warm-up) cannot be told apart from stored ones (review of PR 1)."""
    path = Path(leg_hrex) / "checkpoint.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        extra = json.loads(str(data["extra"])) if "extra" in data.files else {}
    if "rows" in extra:
        return None
    return (f"its checkpoint ({path}) was written by an earlier version of cuFEP and does not record how many of "
            "its iterations were stored; iterations run without being stored cannot be told from stored ones, so "
            "the leg is not continued from it. Nothing was changed. Its samples can be analysed as they are "
            "(cufep analyze); --reschedule starts the leg anew and keeps them in previous_<n>/")


def check_leg_reuse(cfg: Config, lig_dir: Path, leg: str, repeat: int, prep_info: dict, production_ns: float,
                    reschedule: bool = False, log=print) -> None:
    """Before a run writes or samples anything: what the leg directory holds must be usable by it.

    The same checks are made again where the files are used (:func:`run_leg`); here they are made
    for all legs of a run first, from the files alone, so that a run that will be refused leaves
    the output directory, and its record of the configuration, as they were. Raises WorkflowError
    or ConditionsError.
    """
    from cufep.alchemy.schedule import Schedule
    from cufep.sampling.storage import (
        CONDITIONS_OF_EARLIER_VERSIONS,
        ConditionsError,
        _same,
        conditions_differences,
        other_conditions,
        stored_conditions,
    )

    leg_dir = lig_dir / f"repeat_{repeat}" / leg
    is_complex = leg == "complex"
    in_membrane = is_complex and prep_info.get("complex_barostat") == "membrane"
    quiet = lambda message: None                                    # noqa: E731  run_leg logs it when it uses the file
    check_no_unfinished_archive(leg_dir, leg, repeat, reschedule, "--ligand and --leg restrict a run to it")
    # the schedule the leg is to be given, if it will take one (lambda_schedule.file)
    check_given_schedule(cfg, lig_dir, leg, repeat, reschedule)
    check_solvent_start_of_the_representative_frame(cfg, lig_dir, leg, repeat, reschedule, prep_info)
    # and, of the windows this run would start from the decoupled end, enough on that side
    check_decoupled_side(cfg, lig_dir, leg, repeat, reschedule)
    equil_file = leg_dir / "equil.npz"
    if equil_file.exists():
        eq = np.load(equil_file)
        check_equil_file(eq, equil_file, cfg, leg, in_membrane, leg_seed(cfg, repeat, leg), quiet)
    # the system on which the MD for a restraint is made and the pre-equilibration it starts from: those of
    # the leg, or the complex in the bilayer of a leg whose alchemical run is in water (restraint_system)
    stage = restraint_system(prep_info) if is_complex else None
    md_equil, md_in_membrane = equil_file, in_membrane
    if stage is not None:
        md_equil, md_in_membrane = leg_dir / RESTRAINT_EQUIL, stage.get("barostat") == "membrane"
        check_restraint_equil(cfg, leg_dir, prep_info, leg_seed(cfg, repeat, leg), quiet)
    rfile = leg_dir / "restraint.json"
    if is_complex and rfile.exists():
        check_restraint_file(_read_json(rfile) or {}, rfile, cfg, quiet)
        check_restraint_of_leg(_read_json(rfile) or {}, rfile, leg_dir)
    elif is_complex and cfg.restraints.selection == "interactions":
        # the trajectories from which the restraint is still to be chosen: those the leg has must be
        # ones of this run (the same settings, and the pre-equilibration they started from)
        from cufep.sampling.restraint_md import trajectory_file

        stored = [k for k in range(int(cfg.restraints.interactions.trajectories))
                  if trajectory_file(leg_dir, k).exists()]
        if stored and not md_equil.exists():
            raise WorkflowError(f"{trajectory_file(leg_dir, stored[0]).parent} holds MD for the restraint of this leg "
                                f"but {md_equil}, which it started from, is not there. Nothing was changed; run the "
                                "calculation in a new output.dir")
        if stored:
            made_with = restraint_md_made_with(cfg, leg_seed(cfg, repeat, leg), md_in_membrane, np.load(md_equil))
            for k in stored:
                check_restraint_md_file(trajectory_file(leg_dir, k), k, made_with, quiet)
    if receptor_confined(cfg, leg):
        # receptor_reorganization.mode: confine_release: the restraint on the receptor the leg has, if it has one,
        # is one of this run (the leg keeps it, also when its windows are determined again)
        from cufep.receptor_cycle import RESTRAINT_FILE, check_stored_restraint

        if (leg_dir / RESTRAINT_FILE).exists():
            check_stored_restraint(cfg, leg_dir, quiet)
    if starts_from_restraint_md(cfg, leg):
        # the trajectory whose end the lambda windows start from: once the leg has its restraint, or that
        # trajectory, it is the one this run would read (a leg without either makes it, with its end)
        from cufep.sampling.restraint_md import trajectory_file

        # (lambda_schedule.start_well reads every trajectory, the other starts the first one)
        read = range(int(cfg.restraints.interactions.trajectories)) if cfg.lambda_schedule.start_well is not None \
            else [START_TRAJECTORY]
        if rfile.exists() or any(trajectory_file(leg_dir, k).exists() for k in read):
            if not md_equil.exists():
                raise WorkflowError(f"{leg_dir} holds the restraint of this leg or MD for it but {md_equil}, which "
                                    "that MD started from, is not there. Nothing was changed; run the calculation "
                                    "in a new output.dir")
            md_made_with = restraint_md_made_with(cfg, leg_seed(cfg, repeat, leg), md_in_membrane, np.load(md_equil))
            if cfg.lambda_schedule.start_well is not None:
                # the frame of a well: the trajectories, the bond and its wells (a trajectory without the frames of
                # the whole system is run again with them, and not refused)
                from openff.toolkit import Molecule

                with np.load(lig_dir / "prep" / "complex.npz") as prepared:
                    ligand = [int(i) for i in prepared["ligand"]]
                check_start_well(cfg, leg_dir, md_made_with,
                                 Molecule.from_json((lig_dir / "prep" / "ligand.json").read_text()).to_rdkit(), ligand,
                                 rfile.exists(), quiet)
            else:
                check_start_trajectory(leg_dir, md_made_with, quiet, cfg.lambda_schedule.start_from,
                                       float(cfg.restraints.interactions.discard_ns) * 1000)
    if not equil_file.exists():
        check_missing_equilibration(cfg, leg_dir, reschedule=reschedule)
    if reschedule:
        return                           # the windows and samples the leg has are set aside; it starts anew
    rest2_scale = cfg.sampling.rest2.scale if cfg.sampling.rest2.scale > 1.0 else 1.0
    sched_file = leg_dir / "schedule.yaml"
    # samples (or the checkpoint of their start) need the windows they are of: the leg's schedule, or the one it is
    # given; checked here, before begin_leg sets the result of the leg aside (fifth review of PR #18), after the
    # checks of the samples below, whose refusals say more of them (the windows of samples that are refused for
    # their conditions do not matter)
    from cufep.engine.leg import check_samples_have_their_windows, start_conditions

    src = given_schedule_file(cfg, lig_dir.name, leg, repeat)
    windows = sched_file if sched_file.exists() else (src if src is not None and src.exists() else None)

    def samples_have_their_windows() -> None:
        # the windows the leg has, read as the run reads them, with the path they are of (independent review of
        # 1e5f569: windows of the first version of the path staged passed here and were refused by run_leg after
        # the leg had begun and its path.json had been written). Last of the checks of the leg, so that a refusal
        # of its samples or start configurations, which says more of them, comes first (both before the run writes)
        if sched_file.exists():
            leg_path = path_of(cfg, leg)
            try:
                _schedule_of_this_leg(sched_file, leg, list(leg_path.stages), leg_path)
            except WorkflowError as exc:
                raise WorkflowError(f"{exc}. Nothing was changed; start the leg anew with --reschedule") from exc
        # (the states of the replica exchange: with boosted replicas more than the windows, review of 110b246;
        # and their IDs, which samples that record them are held to)
        used = None if windows is None else read_schedule(windows, leg, own=windows == sched_file)
        check_samples_have_their_windows(leg_dir, None if used is None else replica_states(cfg, leg, used),
                                         None if used is None else replica_state_ids(cfg, leg, used))

    has_starts = False                               # the start configurations of the windows of the leg
    if sched_file.exists():
        try:
            # what the file holds per state, before anything reads it (the owner's review of 2728474); its reading too,
            # whose refusal names the file and what to do (review of 97bd6a7: a state with a coefficient above 1 was
            # refused by Schedule.load without either)
            from cufep.alchemy.gamd_schedule import check_config

            schedule = Schedule.load(sched_file)
            schedule.check_arrays()
            check_config(schedule, cfg.sampling.gamd)
        except ValueError as exc:
            raise WorkflowError(f"the lambda schedule {sched_file} cannot be used for the {leg} leg: {exc}. Nothing "
                                "was changed; start the leg anew with --reschedule") from exc
        from cufep.alchemy.schedule import rest2_scale_differs, scale_named

        if rest2_scale_differs(schedule.rest2_scale, rest2_scale):
            raise WorkflowError(
                f"the lambda schedule in {sched_file} was made with a REST2 scale of "
                f"{scale_named(schedule.rest2_scale)} but sampling.rest2.scale is {scale_named(rest2_scale)}. Nothing "
                "was changed. Use the same value, or start the leg anew with --reschedule.")
        start_file = leg_dir / "start_configs.npz"
        if start_file.exists():
            made = start_record_of(start_file)
            if starts_are_of(made, schedule):         # start configurations of other windows are made again
                charge = (prep_info.get("charge") or {}).get(leg)
                check_windows_settings(made, windows_settings(cfg, leg, charge), start_file, quiet)
        has_starts = has_starts_of(leg_dir, schedule)
    n_stored, conditions = stored_conditions(leg_dir / "hrex")
    if n_stored == 0:
        # a checkpoint of the start without samples. Where the start configurations of the windows are made
        # again the leg holds the conditions recorded with that checkpoint against those of this run
        # (cufep.engine.leg.check_kept_windows), after the run has written its record: they are compared here,
        # as those of samples are (third review of PR #21, the class of the relative leg's)
        needs_check = prep_info.get("charge") or (not has_starts and windows is not None)
        conditions = start_conditions(leg_dir) if needs_check else None
        if conditions is None and prep_info.get("charge") and (leg_dir / "hrex" / "checkpoint.npz").exists():
            raise ConditionsError(f"{leg_dir}: counterion checkpoint without sampling conditions")
        if conditions is None:
            samples_have_their_windows()
            return
    # a leg that is to be continued from a checkpoint of an earlier version (run_leg analyses a leg
    # that has all its iterations as it is, without its checkpoint)
    used_timestep = (
        float(np.load(equil_file)["timestep_fs"]) if equil_file.exists() else kept_time_step(cfg, leg_dir)
    )
    plan = planned_iterations(cfg.sampling.time_per_iteration_ps, used_timestep, cfg.sampling.equilibration(leg),
                              production_ns)
    refusal = old_checkpoint_refusal(leg_dir / "hrex")
    if refusal and conditions is not None and not leg_is_complete(leg_dir / "hrex",
                                                                  plan.n_equilibration + plan.n_production):
        raise ConditionsError(f"the {leg} leg of repeat {repeat}: {refusal}")
    if conditions is None:
        from cufep.sampling.storage import stored_attributes

        if prep_info.get("charge"):
            raise ConditionsError(f"{leg_dir}: counterion samples without sampling conditions")
        used_timestep = (
            float(np.load(equil_file)["timestep_fs"]) if equil_file.exists() else float(cfg.dynamics.timestep_fs)
        )
        # the windows the leg will use: its own, or those it is given (sixth review of PR #18)
        states = None if windows is None else replica_states(cfg, leg, read_schedule(windows, leg,
                                                                                     own=windows == sched_file))
        problems = unrecorded_samples_problems(stored_attributes(leg_dir / "hrex")[1], n_stored, leg_dir, cfg, leg,
                                               production_ns, states, used_timestep)
        if problems:
            refuse_unrecorded_samples(leg_dir, n_stored, problems)
        samples_have_their_windows()
        return
    # the conditions that follow from the configuration alone, as the leg gives them to its samples (leg_spec):
    # compared here without building the System (the independent review of e28e6e6: another sampling.exchange
    # was refused by the leg only, after the run had written its record)
    current = {"temperature_K": float(cfg.thermodynamics.temperature_K),
               "pressure_bar": None if gcmc_in(cfg, leg) else float(cfg.thermodynamics.pressure_bar),
               "friction_per_ps": float(cfg.dynamics.friction_per_ps),
               "exchange": str(cfg.sampling.exchange),
               "barostat_frequency": int(cfg.dynamics.barostat_frequency),
               # (the samples of a leg stay on the backend they were made with)
               "precision": _precision(cfg, str(conditions.get("backend") or cfg.backend.name)),
               # the time step of the pre-equilibration the leg has, or will make again (kept_time_step), and the
               # steps of an iteration at it (the review of 7f4a1e6: without equil.npz, which holds a run to the
               # time step it was made for, another dynamics.timestep_fs was refused by the leg only)
               "timestep_fs": float(used_timestep),
               "steps_per_iteration": int(planned_iterations(cfg.sampling.time_per_iteration_ps, used_timestep,
                                                             0.0, 0.0).steps_per_iteration)}
    # what versions before a condition was recorded always had (conditions_differences)
    recorded = {**{key: value for key, value in CONDITIONS_OF_EARLIER_VERSIONS.items() if key in current},
                **conditions}
    differing = [f"{key}: {recorded[key]} -> {value}" for key, value in current.items()
                 if key in recorded and not _same(recorded[key], value)]
    if prep_info.get("charge"):
        from cufep.alchemy.charge import check_charge_checkpoint

        # Both the atom numbers in the record and the actual PME offsets in the System must agree.
        check_charge_checkpoint(leg_dir / "hrex", conditions)
        current = conditions_of_this_run(cfg, lig_dir, leg, repeat, prep_info,
                                         str(conditions.get("backend") or cfg.backend.name), n_stored)
        if (not (conditions.get("settings") or {}).get("charge") or not conditions.get("system_sha256")
                or not conditions.get("charge_totals_e")):
            raise ConditionsError(f"{leg_dir}: missing counterion conditions")
        differing += conditions_differences(conditions, current)
    elif isinstance(conditions.get("settings"), dict):
        differing += settings_differences(conditions["settings"], samples_settings(cfg, leg))
    elif not differing:
        # samples that record their conditions without the settings behind them: all their conditions,
        # with the checksum of the System, against those this run would sample under
        current = conditions_of_this_run(cfg, lig_dir, leg, repeat, prep_info,
                                         str(conditions.get("backend") or cfg.backend.name), n_stored)
        differing = conditions_differences(conditions, current)
    if differing:
        raise other_conditions(n_stored, leg_dir / "hrex", differing)
    samples_have_their_windows()


def check_prepared(cfg: Config, ligand, lig_dir: Path, membrane: bool, box_shape: str, log=print) -> dict | None:
    """The record of the prepared systems of a ligand if they exist and this run can use them (None
    if there are none yet); raises WorkflowError if they were made from other input or settings."""
    check_ligand(ligand, cfg)
    done = lig_dir / "prep" / "prep.json"
    if not done.exists():
        return None
    info = json.loads(done.read_text())
    check_made_from(f"the prepared systems of {ligand.name}", lig_dir / "prep", info.get("made_from"),
                    prep_made_from(cfg, ligand, membrane, box_shape), log,
                    contradictions=prep_contradictions(info, ligand.name, membrane, box_shape,
                                                       cfg.membrane.complex_leg))
    from cufep.prep.solvate import box_height_problem

    if getattr(ligand, "formal_charge", 0) or "charge" in info:
        import openmm as mm

        from cufep.alchemy.counterion import cycle_identity, prep_digest, select_ions

        records = info.get("charge") or {}
        if (not info.get("made_from") or not getattr(ligand, "formal_charge", 0)
                or set(records) != {"complex", "solvent"}):
            raise WorkflowError(f"{ligand.name}: missing or inconsistent counterion preparation")
        try:
            if cycle_identity(records["complex"]) != cycle_identity(records["solvent"]):
                raise WorkflowError(f"{ligand.name}: incompatible counterions in the two prepared systems")
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkflowError(f"{ligand.name}: invalid counterion preparation ({exc})") from exc
        if info.get("charge_sha256") != prep_digest(done.parent, info):
            raise WorkflowError(f"{ligand.name}: charged endpoint or counterion preparation changed")
        for leg, record in records.items():
            prepared = load_prepared(done.parent, leg)
            actual = select_ions(mm.XmlSerializer.deserialize(prepared["system_xml"]), prepared["topology"],
                                 prepared["positions"], prepared["box"], prepared["ligand"],
                                 ligand.formal_charge, cfg.forcefield.water)
            if actual != record:
                raise WorkflowError(f"{ligand.name}: the {leg} counterions differ from the prepared system")

    # a box an earlier version made too small for the cutoff: refused before any MD
    for leg in ("complex", "solvent", BILAYER_COMPLEX):
        stored = lig_dir / "prep" / f"{leg}.npz"
        if stored.exists():
            problem = box_height_problem(np.load(stored)["box"], cfg.dynamics.cutoff_nm)
            if problem:
                raise WorkflowError(f"the prepared {leg} system of {ligand.name} ({stored}) cannot be used: {problem}. "
                                    "Nothing was changed; prepare it again in a new output.dir with a larger padding")
    return info


def equil_notes(eq) -> list[str]:
    """The notes of a stored pre-equilibration, without the verdicts that earlier versions wrote into
    them with levels of cuFEP's own (whether the bilayer had settled: :data:`_ANALYSIS_NOTES`). How
    the bilayer changed is a number of the result (:func:`bilayer_numbers`)."""
    notes = json.loads(str(eq["notes"])) if "notes" in eq.files else []
    return [n for n in notes if not str(n).startswith(_ANALYSIS_NOTES)]


def bilayer_numbers(eq) -> dict | None:
    """How the bilayer of a stored pre-equilibration changed between the last two quarters of its
    equilibration (:func:`cufep.sampling.equilibrate.membrane_drift`), as numbers without a verdict;
    None for a system without a bilayer."""
    from cufep.sampling.equilibrate import membrane_drift

    if not equil_in_membrane(eq) or "area_nm2" not in eq.files:
        return None
    waters = np.asarray(eq["pocket_waters"]) if "pocket_waters" in eq.files else np.zeros(0)
    return membrane_drift(np.asarray(eq["area_nm2"]), waters)


def restraint_notes(stored: dict) -> list[str]:
    """The notes of a stored restraint, without the verdicts that earlier versions wrote into them
    with levels of cuFEP's own (whether the ligand had left its pose: :data:`_ANALYSIS_NOTES`). The
    distance of the ligand from its input pose is a number of the result (``ligand_rmsd_from_input_A``)."""
    info = stored.get("info") or {}
    return [n for n in info.get("notes", []) if not str(n).startswith(_ANALYSIS_NOTES)]


def prep_made_from(cfg: Config, ligand, membrane: bool, box_shape: str) -> dict:
    """The input and the settings from which the prepared systems of a ligand are built."""
    import hashlib

    data = cfg.model_dump(mode="json")
    protein = Path(cfg.system.protein)
    return {
        "protein_sha256": hashlib.sha256(protein.read_bytes()).hexdigest() if protein.exists() else "file not found",
        "ligand": ligand.digest(),                      # chemistry and coordinates of the SDF record
        **({"charge": {"method": cfg.alchemy.charge_change, "formal_charge_e": ligand.formal_charge}}
           if getattr(ligand, "formal_charge", 0) else {}),
        "cofactors": data["system"]["cofactors"],
        "forcefield": data["forcefield"],
        "dynamics": {k: data["dynamics"][k] for k in ("cutoff_nm", "hmr_mass_amu", "constraints")},
        "solvation": dict(data["solvation"], box_shape=box_shape),
        "thermodynamics": {k: data["thermodynamics"][k] for k in ("ionic_strength_M", "ph")},
        # membrane.complex_leg and membrane.water were added later: bilayer, and a bilayer in forcefield.water,
        # are what every preparation before them did and are not recorded, so that those preparations are
        # still used; a second prepared complex (water) and a water model of the bilayer's own are
        "membrane": dict({k: data["membrane"][k] for k in ("orientation", "lipid", "padding_nm")} if membrane else {},
                         enabled=bool(membrane),
                         **({"complex_leg": data["membrane"]["complex_leg"]}
                            if membrane and data["membrane"]["complex_leg"] != MEMBRANE_SETTINGS_ADDED["complex_leg"]
                            else {}),
                         **({"water": cfg.bilayer_water}
                            if membrane and cfg.bilayer_water != cfg.forcefield.water else {})),
    }


def equil_made_with(cfg: Config, leg: str, in_membrane: bool, seed: int) -> dict:
    """The settings that the pre-equilibration of a leg depends on."""
    pre = cfg.sampling.pre_equilibration.complex if leg == "complex" else cfg.sampling.pre_equilibration.solvent
    out = {"temperature_K": cfg.thermodynamics.temperature_K, "pressure_bar": cfg.thermodynamics.pressure_bar,
           "friction_per_ps": cfg.dynamics.friction_per_ps, "timestep_fs": float(cfg.dynamics.timestep_fs),
           "pre_equilibration": pre.model_dump(mode="json"),
           "membrane_equilibration_ns": cfg.membrane.equilibration_ns if in_membrane else None,
           "backend": cfg.backend.name, "precision": cfg.backend.precision, "seed": int(seed)}
    if cfg.backend.name != "openmm":
        out["initial_md_backend"] = cfg.backend.name
    # every version before dynamics.barostat_frequency existed used 25 steps and recorded nothing:
    # a record without the key was made with 25, so only another value is recorded
    if int(cfg.dynamics.barostat_frequency) != BAROSTAT_FREQUENCY_BEFORE_THE_SETTING:
        out["barostat_frequency"] = int(cfg.dynamics.barostat_frequency)
    # backend.fallback decides whether this MD may be repeated on stock OpenMM. Every version before that
    # repeated it there whatever the setting said and recorded nothing: a record without the key was made
    # with the fallback, so only another value is recorded (review of f5a77ce: a pre-equilibration made with
    # the fallback was used again by a run with backend.fallback: none)
    if cfg.backend.fallback != FALLBACK_BEFORE_IT_DECIDED_PLAIN_MD:
        out["fallback"] = cfg.backend.fallback
    # the precision the plain MD runs in, where earlier versions ran it in another one and recorded the one
    # asked: "single" ran in mixed precision, and "double" asked of the plugin, which has none, ran on stock
    # OpenMM in double precision (the plugin runs it in mixed precision now). A record of such a setting
    # without this key is of an MD in the other precision, not of this run's
    from cufep.backends.base import backend_precision

    runs_in = backend_precision(cfg.backend.name, cfg.backend.precision)
    if cfg.backend.precision == "single" or runs_in != cfg.backend.precision:
        out["plain_md_precision"] = runs_in
    # the platform, as the trajectories for a restraint record it. Earlier versions recorded none: of such a
    # file the platform is not known, and it is used as it was before (check_equil_file)
    out["platform"] = cfg.backend.platform
    # a pre-equilibration that holds the solute in the pose that was given (pre_equilibration_parts) is another
    # one than the free MD of the other selections and of every earlier version, whose records have no such key
    if pre_equilibration_parts(cfg, leg, in_membrane)[1]:
        out["solute_held"] = True
        # md_ns is the free MD of the other selections, which this pre-equilibration does not have: a change of
        # it is no other pre-equilibration (the fourth pass of Codex: the run was refused for it)
        out["pre_equilibration"] = {key: value for key, value in out["pre_equilibration"].items() if key != "md_ns"}
    # a leg with grand canonical moves of water is pre-equilibrated with its ghost waters switched off (they are
    # chosen from the prepared pose by these settings): a record without the key is of the system with every water
    # GrandFEP introduces its ghosts only after restrained NPT in the individual windows.
    if gcmc_in(cfg, leg) and getattr(cfg.sampling.gcmc, "ncmc", None) is None:
        moves = gcmc_record(cfg)
        out["gcmc"] = {key: moves[key] for key in ("ghost_waters", "radius_margin_nm", "standard_volume_nm3")}
    # a leg of a relative calculation is pre-equilibrated in its hybrid System at lambda 0, where the atoms unique
    # to B are dummies: with alchemy.dummy_bonded_terms: separated their bonded terms are other ones there than
    # with every term kept (review of f3559f6: a pre-equilibration made with all, of a leg stopped before it had
    # its windows, was used again by a run with separated, which in a complex leg with grand canonical moves of
    # water also keeps its cell). The treatment is named in every record, also "all". A record without the key is
    # of a version that did not name it: every version before the setting kept every term, and the versions
    # between the setting and this record did not say which they used, so what such a file was made with is told
    # by the records that were made from it, or the file is not used
    # (cufep.rbfe.leg.check_equil_terms; second review: a record without the key counted as "all", and a
    # pre-equilibration made with separated terms by such a version was used again by a run with all)
    terms = getattr(getattr(cfg, "alchemy", None), "dummy_bonded_terms", None)
    if getattr(getattr(cfg, "alchemy", None), "ligand_lj_lrc", False):
        out["ligand_lj_lrc"] = True
    if terms is not None:
        out["dummy_bonded_terms"] = str(terms)
    return out


#: the barostat frequency of every version before ``dynamics.barostat_frequency``
BAROSTAT_FREQUENCY_BEFORE_THE_SETTING = 25
#: what every version did before ``backend.fallback`` decided the plain MD of a leg
FALLBACK_BEFORE_IT_DECIDED_PLAIN_MD = "openmm"
#: the bonded terms of the dummies of a relative leg in every version before ``alchemy.dummy_bonded_terms``
DUMMY_TERMS_BEFORE_THE_SETTING = "all"


def manual_boresch_restraint(host_atoms, guest_atoms, ligand_atoms, eq, n_atoms: int, k_r: float, k_angle: float,
                             where: Path | str = "equil.npz", force_constants: str = "openfe",
                             temperature_K: float = 298.15, input_pose=None, input_box=None):
    """The Boresch restraint of ``restraints.selection: manual`` and the fluctuations of its six
    coordinates: the given anchors, with the reference values of the last frame of the
    pre-equilibration.

    The anchors are measured by :func:`cufep.alchemy.restraints.measure_anchors`, as anchors chosen
    from interactions are: every frame with the ligand in the periodic image nearest to the host
    anchors (from the raw coordinates a ligand one cell away gave r0 = 5.4 nm in a 5 nm cell, and
    the restraint held the reference configuration with 52,300 kJ/mol, review of PR 1), and the
    anchors must define the six coordinates in every frame
    (:func:`cufep.alchemy.restraints.anchor_geometry_problem`, the rule of the search). With
    ``force_constants: auto`` the constants come from the fluctuations of the six coordinates over
    the frames, as for anchors the search chose (review of PR 1: they were ignored for manual
    anchors). ``n_atoms`` is not read any more. Returns (restraint, fluctuations).
    """
    from cufep.alchemy.restraints import (
        BoreschRestraint,
        constants_from_fluctuations,
        coordinate_fluctuations,
        flat_rule_problem,
        measure_anchors,
    )

    if "frame_boxes" not in eq:
        raise WorkflowError(f"{where} holds no boxes of its frames (an earlier version wrote it): the reference "
                            "values of a manual restraint cannot be measured across the periodic boundary. Nothing "
                            "was changed; run the calculation in a new output.dir")
    frame_atoms = np.asarray(eq["frame_atoms"], dtype=int)
    missing = sorted(set(int(i) for i in (*host_atoms, *guest_atoms)) - set(frame_atoms.tolist()))
    if missing:
        raise WorkflowError(
            f"restraints.host_atoms / guest_atoms {missing} are not among the atoms whose positions the "
            f"pre-equilibration kept ({where}); the anchors must be atoms of the protein and the ligand"
        )
    host, guest = tuple(int(i) for i in host_atoms), tuple(int(i) for i in guest_atoms)
    # the positions the alchemical run starts from, of which the last frame is a copy in single precision
    has_start = "positions" in eq and "box" in eq
    measured = measure_anchors(host, guest, ligand_atoms, eq["frames"], frame_atoms, eq["frame_boxes"], None,
                               start=eq["positions"] if has_start else None,
                               start_box=eq["box"] if has_start else None)
    fluctuations = coordinate_fluctuations(measured.values)
    restraint = BoreschRestraint(host, guest, *[float(x) for x in measured.values[-1]], k_r, k_angle, k_angle,
                                 k_angle, k_angle, k_angle)
    how = ""
    if force_constants == "auto":
        restraint, _flat = constants_from_fluctuations(restraint, measured.values, measured.held_theta, temperature_K)
        how = " with the force constants of their fluctuations (restraints.force_constants: auto)"
    # OpenFE's rule of the flat angle, asked once: with the force constants the restraint has, of every frame
    # (the last one gives the reference values) and of the pose the pre-equilibration started from
    theta = measured.held_theta
    if input_pose is not None and input_box is not None:
        pose = measure_anchors(host, guest, ligand_atoms, np.asarray(input_pose, dtype=float)[None],
                               np.arange(len(input_pose)), np.asarray(input_box, dtype=float)[None], None)
        theta = np.concatenate([theta, pose.held_theta])
    problem = flat_rule_problem(restraint.k_theta_a, restraint.k_theta_b, theta, temperature_K) or measured.problem
    if problem:
        raise WorkflowError(f"restraints.host_atoms {list(host)} / guest_atoms {list(guest)}{how}: {problem}. "
                            "Choose other anchors; nothing was sampled")
    return restraint, fluctuations


def restraint_made_with(cfg: Config) -> dict:
    """The settings that the choice of the Boresch restraint depends on: the section ``restraints``.
    Its part ``interactions`` belongs to ``selection: interactions`` alone and is recorded only
    then: a restraint of another selection was made without it, and the record of one made by a
    version before that selection existed does not have it and stays usable."""
    data = cfg.restraints.model_dump(mode="json")
    if cfg.restraints.selection != "interactions":
        data.pop("interactions", None)
    # the coordinates of type lddm were added later: those of the centres of groups, which a restraint of that
    # type had before, are not written, so that the record of such a restraint stays the one it was
    if data.get("coordinates") == RESTRAINT_SETTINGS_ADDED["coordinates"]:
        data.pop("coordinates")
    return data


def residue_names(topology, input_chains: dict | None = None) -> dict[int, str]:
    """What the log and the results call every residue, by its index in the topology: name, number
    and insertion code as the input has them (``VAL981``). Where two residues of the protein would
    share that name (the two chains of a dimer with one numbering), each is followed by its chain
    (``VAL981.B``, as ProLIF writes a residue): the chain of the input, which ``input_chains``
    gives for a chain of the prepared topology (the preparation makes a chain of every piece
    between chain breaks and names them anew: the two pieces of one chain of the A2A example were
    named ``ALA59.A`` and ``HIS278.B``, review of eb6f89f); where that does not tell them apart
    either, also the number of the prepared chain among those of the protein (``VAL981.X#2``)."""
    from cufep.prep.protein import AMINO_ACIDS, CAPS

    chains, plain = [], {}
    for residue in topology.residues():
        plain[residue.index] = f"{residue.name}{residue.id}{str(getattr(residue, 'insertionCode', '') or '').strip()}"
        if (residue.name in AMINO_ACIDS or residue.name in CAPS) and residue.chain not in chains:
            chains.append(residue.chain)
    number = {chain.index: k + 1 for k, chain in enumerate(chains)}
    given = {chain.index: str((input_chains or {}).get(chain.id, chain.id) or "").strip() for chain in chains}
    names = dict(plain)
    for behind in (given, number):
        shared: dict[str, set[int]] = {}
        for residue in topology.residues():
            if residue.chain.index in number:
                shared.setdefault(names[residue.index], set()).add(residue.index)
        for residue in topology.residues():
            index = residue.index
            if residue.chain.index in number and len(shared[names[index]]) > 1 and behind[residue.chain.index]:
                # the chain of the input behind a dot; the number of the piece behind a "#", which no chain id is
                # read as (three pieces named X, X and 1 would otherwise be VAL981.1, VAL981.2 and VAL981.1)
                chain = residue.chain.index
                names[index] += f".{given[chain]}" if behind is given else f"#{number[chain]}"
    return names


def atom_label(atoms: list, index: int, residues: dict[int, str]) -> str:
    """An atom of the System as the log and the results name it: its residue (:func:`residue_names`)
    and its name."""
    atom = atoms[int(index)]
    return f"{residues[atom.residue.index]}:{atom.name}"


def check_interaction_inputs(cfg: Config, ligands) -> None:
    """Refuse, before anything is written, a run with ``restraints.selection: interactions`` that
    cannot choose a restraint: ProLIF or MDAnalysis cannot be imported, or a ligand has no three
    bonded heavy atoms that can be guest anchors (L1 with two heavy atoms bonded to it, L2 and L3
    no chain ends), which neither the interactions nor the distance method can do without and
    which the SDF tells before any MD is run. ``ligands`` are those whose complex leg is to run:
    without one there is no restraint to choose and nothing is asked."""
    if cfg.restraints.selection != "interactions" or not ligands:
        return
    from cufep.alchemy.interaction_anchors import LigandGraph
    from cufep.analysis.interactions import packages_problem, with_rdkit_aromaticity

    problem = packages_problem()
    if problem:
        raise WorkflowError(problem)
    without = [lig.name for lig in ligands
               if not LigandGraph.from_rdkit(with_rdkit_aromaticity(lig.to_rdkit())).has_guest_anchors()]
    if without:
        raise WorkflowError(
            f"restraints.selection: interactions cannot give {', '.join(without)} a restraint: the ligand has no "
            "atom with two heavy atoms bonded to it from which two more bonded heavy atoms that are no chain ends "
            "lead on (L1-L2-L3). Give the anchors (restraints.selection: manual) or use restraints.selection: auto")


def check_restraint_start(stored: dict, rfile: Path, eq, name: str = "equil.npz") -> None:
    """Refuse a restraint chosen from interactions that is not of this leg. Its record holds the
    configuration its trajectories started from, the end of the pre-equilibration ``eq`` (the file
    ``name`` of the leg), as every trajectory does (``start``). The settings alone do not tell the
    restraint of another repeat, or of a pre-equilibration that was made again, from this leg's
    (review of eb6f89f). A restraint of another selection has no such record. The legs ask through
    :func:`check_restraint_of_leg`, which knows which pre-equilibration the MD started from."""
    from cufep.sampling.restraint_md import start_digest

    recorded = (stored.get("info") or {}).get("start")
    if recorded is not None and recorded != start_digest(eq["positions"], eq["velocities"], eq["box"]):
        raise WorkflowError(
            f"the restraint in {rfile} cannot be used again: it was chosen from MD that started from another "
            f"configuration than the pre-equilibration of this leg ends in ({name}). Nothing was changed. A "
            "calculation with other input or settings needs a new output.dir.")


def restraint_md_made_with(cfg: Config, seed: int, in_membrane: bool, eq) -> dict:
    """What a trajectory for the restraint of a leg is made from: its length and frame interval,
    the settings of every plain MD of the leg, the seed of the leg and the configuration it starts
    from (the end of the pre-equilibration ``eq``). Not the number of trajectories (more of them
    use those that are there) and not ``restraints.interactions.discard_ns``, which only the
    analysis reads."""
    from cufep.sampling.restraint_md import start_digest

    ri = cfg.restraints.interactions
    return {"length_ns": float(ri.length_ns), "frame_interval_ps": float(ri.frame_interval_ps),
            "temperature_K": float(cfg.thermodynamics.temperature_K),
            "pressure_bar": float(cfg.thermodynamics.pressure_bar),
            "friction_per_ps": float(cfg.dynamics.friction_per_ps),
            "barostat_frequency": int(cfg.dynamics.barostat_frequency),
            "barostat": "membrane" if in_membrane else "isotropic", "timestep_fs": float(eq["timestep_fs"]),
            "backend": cfg.backend.name, "fallback": cfg.backend.fallback, "precision": cfg.backend.precision,
            "platform": cfg.backend.platform, "seed": int(seed),
            "start": start_digest(eq["positions"], eq["velocities"], eq["box"])}


def check_restraint_md_file(path: Path, index: int, made_with: dict, log=print) -> None:
    """Refuse a stored trajectory for the restraint that this run cannot use: one made from other
    settings or another start (:func:`check_made_from`), and one that holds less MD than asked."""
    with np.load(path) as data:
        stored = json.loads(str(data["made_with"])) if "made_with" in data.files else None
        done = float(data["simulated_ns"]) if "simulated_ns" in data.files else 0.0
        timestep = float(data["timestep_fs"]) if "timestep_fs" in data.files else float(made_with["timestep_fs"])
    check_made_from(f"MD {index} for the restraint of this leg", path, stored, dict(made_with, trajectory=int(index)),
                    log, contradictions=["what it was made from: not recorded -> " + json.dumps(made_with)[:80]])
    from cufep.steps import md_steps

    # in whole steps, as the MD counts them: a length that is half a step more than a whole number of steps is
    # rounded by one rule (0.400002 ns at 4 fs is 100000 steps, which a comparison of the two times refused)
    if md_steps(done * 1000.0, timestep) < md_steps(float(made_with["length_ns"]) * 1000.0, timestep):
        raise WorkflowError(f"MD {index} for the restraint of this leg in {path} cannot be used again: it holds "
                            f"{done * 1000:g} ps where {float(made_with['length_ns']) * 1000:g} ps are asked for. "
                            "Nothing was changed; run the calculation in a new output.dir")


#: the trajectory whose last configuration the lambda windows of a complex leg start from with
#: ``lambda_schedule.start_from: restraint_md``: the first one, in every leg. None is chosen by what it holds
START_TRAJECTORY = 0


def starts_from_restraint_md(cfg: Config, leg: str) -> bool:
    """Whether the lambda windows of a leg are started from a configuration of an MD for its restraint
    (``lambda_schedule.start_from: restraint_md`` or ``representative_frame``): the complex leg, the one that has
    such MD."""
    return leg == "complex" and cfg.lambda_schedule.start_from in ("restraint_md", "representative_frame")


def solvent_starts_with_the_frame(cfg: Config) -> bool:
    """Whether the solvent leg starts with the ligand of the frame its complex leg starts from:
    ``lambda_schedule.start_from: representative_frame`` without a named well. ``lambda_schedule.start_well`` is a
    start of the complex leg alone, as ``restraint_md`` is: its wells are those of the bound ligand, and the solvent
    leg then starts from its pre-equilibration, as in the calculation it is compared with."""
    return cfg.lambda_schedule.start_from == "representative_frame" and cfg.lambda_schedule.start_well is None


def check_solvent_start_of_the_representative_frame(cfg: Config, lig_dir: Path, leg: str, repeat: int,
                                                    reschedule: bool = False, prep_info: dict | None = None) -> None:
    """Before a run writes anything: a solvent leg that would make the start configurations of its windows with
    ``lambda_schedule.start_from: representative_frame`` takes the ligand of a frame of MD ``START_TRAJECTORY`` of
    the complex leg of its repeat, which must be there with the whole system (the complex leg runs it first; a run
    of both legs at once that has no such MD yet is refused). A solvent leg that keeps its start configurations
    starts nothing."""
    from cufep.sampling.restraint_md import trajectory_file

    if leg != "solvent" or not solvent_starts_with_the_frame(cfg):
        return
    leg_dir = Path(lig_dir) / f"repeat_{repeat}" / leg
    complex_dir = Path(lig_dir) / f"repeat_{repeat}" / "complex"
    own = leg_dir / "schedule.yaml"
    if own.exists() and not reschedule and has_starts_of(leg_dir, read_schedule(own, leg)):
        # starts the solvent leg keeps: of the frame its complex leg started from, where both say (review of
        # 1c2ce58: a complex leg run again with a new MD 0 left the solvent leg with the ligand of another frame)
        mine = windows_start_of(leg_dir) or {}
        theirs = windows_start_of(complex_dir) or {}
        if mine.get("digest") and theirs.get("digest") and mine["digest"] != theirs["digest"]:
            raise WorkflowError(
                f"the solvent leg of repeat {repeat} was started with the ligand of another frame than the one its "
                "complex leg was started from (the two records name different configurations). Nothing was changed. "
                "Start the solvent leg anew (--reschedule --leg solvent)")
        return
    md0 = trajectory_file(complex_dir, START_TRAJECTORY)
    if not md0.exists() or not (complex_dir / "equil.npz").exists():
        raise WorkflowError(
            f"lambda_schedule.start_from: representative_frame starts the solvent leg of repeat {repeat} with the "
            f"ligand of a frame of MD {START_TRAJECTORY} for the restraint of its complex leg, and {md0} is not there. "
            "Nothing was changed. Run the complex leg first (--leg complex), then the solvent leg")
    # MD 0 of this run (review of 1c2ce58: one of other settings was read), with the frames of the whole system that
    # the analysis of this run reads
    in_membrane = (prep_info or {}).get("complex_barostat") == "membrane"       # as check_leg_reuse has it
    check_start_trajectory(complex_dir, restraint_md_made_with(cfg, leg_seed(cfg, repeat, "complex"), in_membrane,
                                                               np.load(complex_dir / "equil.npz")),
                           lambda line: None, "representative_frame",
                           float(cfg.restraints.interactions.discard_ns) * 1000.0)


def representative_of_md0(complex_dir: Path, rdmol, ligand: list[int]) -> tuple[dict, dict]:
    """The representative frame of MD ``START_TRAJECTORY`` for the restraint of a complex leg (``complex_dir``)
    by the rule of Chen et al. (:mod:`cufep.alchemy.representative`), among the frames of the whole system it
    stores (``sampling.record_whole_system_frames``), with ``ligand`` the indices of the ligand in that system in
    the order of the atoms of ``rdmol``: the whole system there (positions, velocities, cell) and what the record
    of a start says of it. The one choice for the complex and the solvent leg."""
    from cufep.alchemy.representative import representative_frame, rotatable_torsions, torsion_symmetries
    from cufep.sampling.restraint_md import start_digest, trajectory_file, whole_frames

    frames = whole_frames(complex_dir, START_TRAJECTORY)
    if frames is None:
        raise WorkflowError(f"lambda_schedule.start_from: representative_frame starts the legs from a frame of MD "
                            f"{START_TRAJECTORY} for the restraint, and "
                            f"{trajectory_file(complex_dir, START_TRAJECTORY)} "
                            "holds no frames of the whole system (sampling.record_whole_system_frames was off when it "
                            "was made, or it is not there); the leg is not run further")
    torsions = rotatable_torsions(rdmol)
    chosen = representative_frame(frames["positions"][:, ligand], torsions, torsion_symmetries(rdmol, torsions))
    i = chosen["index"]
    state = {"positions": np.asarray(frames["positions"][i], dtype=float),
             "velocities": np.asarray(frames["velocities"][i], dtype=float),
             "box": np.asarray(frames["boxes"][i], dtype=float)}
    record = {"configuration": f"the frame of MD {START_TRAJECTORY} for the restraint whose ligand torsions are "
                               "nearest their means", "trajectory": START_TRAJECTORY,
              "frame_time_ps": float(frames["time_ps"][i]), "frames_compared": int(len(frames["time_ps"])),
              "rotatable_torsions": int(chosen["torsions"]), "torsion_symmetries": chosen.get("symmetries", []),
              "rms_from_the_means_deg": round(chosen["distance_deg"], 3),
              "digest": start_digest(state["positions"], state["velocities"], state["box"])}
    return state, record


def start_at_representative_frame(leg_dir: Path, made_with: dict, restraint, rdmol, ligand: list[int],
                                  log=print, discard_ps: float | None = None) -> tuple[dict, dict]:
    """The configuration the lambda windows of a complex leg start from with ``lambda_schedule.start_from:
    representative_frame`` (:func:`representative_of_md0`) and the record of it, with the energy of the restraint
    of the leg there as a number. MD ``START_TRAJECTORY`` is held to :func:`check_start_trajectory` first."""
    from cufep.alchemy.lddm import energy_in_cell

    check_start_trajectory(leg_dir, made_with, log, "representative_frame", discard_ps)
    state, record = representative_of_md0(leg_dir, rdmol, ligand)
    energy = energy_in_cell(restraint, state["positions"], state["box"])
    record["restraint_energy_kJ_per_mol"] = float(energy)
    log(f"lambda windows: started from {record['configuration']} ({record['frame_time_ps']:g} ps of "
        f"{record['frames_compared']} frames, {record['rotatable_torsions']} torsions, "
        f"{record['rms_from_the_means_deg']:g} degrees from their means; energy of the restraint there "
        f"{energy / KCAL:.2f} kcal/mol)")
    return state, record


#: what the seed of a leg is raised by for the velocities that are drawn for a start configuration stored without
#: them (``lambda_schedule.start_well``), so that they share no random stream with anything else of the leg
START_VELOCITY_SEED = 43


def restraint_md_torsions(leg_dir: Path, quads, trajectories: int, discard_ns: float):
    """The torsion angles (rad; frames x torsions) of ``quads`` (the four atoms of the System of every torsion) in
    the frames of the MD for the restraint of a complex leg after their discarded part, one trajectory after the
    other, and those frames (:class:`cufep.sampling.restraint_md.Trajectories`: the trajectory and the time of
    each). The sign is that of the angles a leg records (``sampling.record_torsions``)."""
    from cufep.analysis.exchange_tracking import torsion_angles
    from cufep.sampling.restraint_md import read_trajectories

    md = read_trajectories(leg_dir, int(trajectories)).after(float(discard_ns))
    return torsion_angles(md.frames, md.frame_atoms, quads, md.boxes), md


def wells_of_restraint_md(leg_dir: Path, rdmol, ligand: list[int], trajectories: int, discard_ns: float) -> list[dict]:
    """What the MD for the restraint of a complex leg (``leg_dir``; its frames after the discarded part, all
    trajectories together) shows of every rotatable bond of the ligand (:func:`cufep.sampling.site.torsion_spec`:
    the bonds and torsions a leg records with ``sampling.record_torsions``; ``ligand``: the atoms of the ligand in
    the System, in the order of ``rdmol``). Per bond: its two atoms and the four of its torsion (numbers of the
    prepared ligand), how often the torsion turns into itself, the number of its wells with their centres and
    borders (degrees; :func:`cufep.alchemy.representative.wells_of_frames`), the number of frames, the frames in
    each well in all and by trajectory, their shares, and the representative frame of each well among these
    frames (its trajectory, its time and its angle; :func:`cufep.alchemy.representative.representative_frame_among`).
    Numbers without a verdict: what ``lambda_schedule.start_well`` can name, and what there is to record of a
    ligand whose MD shows no second well."""
    from cufep.alchemy.representative import (
        representative_frame_among,
        rotatable_torsions,
        torsion_symmetries,
        wells_of_frames,
    )
    from cufep.sampling.site import torsion_spec

    spec = torsion_spec(rdmol, ligand)
    angles, md = restraint_md_torsions(leg_dir, spec["torsions"], trajectories, discard_ns)
    row = {int(a): i for i, a in enumerate(md.frame_atoms)}
    of_ligand = md.frames[:, [row[int(i)] for i in ligand]]
    torsions = rotatable_torsions(rdmol)
    symmetries = torsion_symmetries(rdmol, torsions)
    out = []
    for t, quad in enumerate(spec["torsion_ligand_atoms"]):
        seen = wells_of_frames(angles[:, t], spec["torsion_symmetry"][t])
        member = seen.pop("member")
        del seen["found"]
        representative = []
        for w in range(seen["wells"]):
            i = representative_frame_among(of_ligand, torsions, symmetries, member == w)["index"]
            representative.append({"trajectory": int(md.trajectory[i]), "frame_time_ps": float(md.time_ps[i]),
                                   "angle_deg": float(np.degrees(angles[i, t]) % seen["period_deg"])})
        out.append({"axis": [int(quad[1]), int(quad[2])], "ligand_atoms": [int(i) for i in quad], **seen,
                    "frames_in_wells_by_trajectory": [[int(((member == w) & (md.trajectory == k)).sum())
                                                       for w in range(seen["wells"])]
                                                      for k in range(int(trajectories))],
                    "representative_frames": representative})
    return out


def named_well(cfg: Config, leg_dir: Path, rdmol, ligand: list[int]) -> dict:
    """The well that ``lambda_schedule.start_well`` names, in the MD for the restraint of a complex leg: the torsion
    of the bond (``ligand_atoms``, numbers of the prepared ligand) with how often it turns into itself, its wells
    in the frames of that MD after their discarded part (``found``,
    :func:`cufep.analysis.exchange_tracking.find_wells`; centres, borders and frames in each as numbers) and the one
    the named angle lies in (``well``). Refused: a bond that is no rotatable bond of the ligand
    (:func:`cufep.sampling.site.torsion_spec`), and a torsion with one well in that MD, which shows no other
    conformation to start from."""
    from cufep.alchemy.representative import frames_in_wells, wells_of_frames
    from cufep.sampling.site import torsion_spec

    well, ri = cfg.lambda_schedule.start_well, cfg.restraints.interactions
    spec = torsion_spec(rdmol, ligand)
    bonds = [tuple(sorted(quad[1:3])) for quad in spec["torsion_ligand_atoms"]]
    name = f"{well.axis[0]}-{well.axis[1]}"
    if tuple(sorted(well.axis)) not in bonds:
        raise WorkflowError(
            f"lambda_schedule.start_well: {name} is no rotatable bond of the ligand (atom numbers of the prepared "
            "ligand, from 0, hydrogens counted); its rotatable bonds are "
            + (", ".join(f"{j}-{k}" for j, k in bonds) or "none") + ". Nothing of the windows of the leg was written")
    t = bonds.index(tuple(sorted(well.axis)))
    quad = [int(i) for i in spec["torsion_ligand_atoms"][t]]
    angles, _md = restraint_md_torsions(leg_dir, [spec["torsions"][t]], int(ri.trajectories), float(ri.discard_ns))
    seen = wells_of_frames(angles[:, 0], spec["torsion_symmetry"][t])
    if seen["wells"] < 2:
        raise WorkflowError(
            f"lambda_schedule.start_well: the torsion about the bond {name} of the ligand (atoms "
            f"{'-'.join(map(str, quad))}) has {seen['wells']} well(s) in the MD for the restraint of this leg ("
            + ", ".join(f"at {c:.0f} degrees" for c in seen["wells_deg"])
            + f"; {seen['frames']} frames of {int(ri.trajectories)} trajectories after {ri.discard_ns:g} ns, the "
            f"torsion on a circle of {seen['period_deg']:g} degrees): that MD shows no other conformation to start "
            "from. Nothing of the windows of the leg was written")
    return {"axis": [int(well.axis[0]), int(well.axis[1])], "ligand_atoms": quad, "symmetry": seen["symmetry"],
            "angle_deg": float(well.angle_deg),
            "well": int(frames_in_wells([np.radians(float(well.angle_deg))], seen["found"])[0]),
            "wells_deg": seen["wells_deg"], "borders_deg": seen["borders_deg"], "frames": seen["frames"],
            "frames_in_wells": seen["frames_in_wells"], "found": seen["found"]}


def whole_system_sources(cfg: Config, leg_dir: Path, made_with: dict, log=print) -> dict:
    """For every trajectory of the MD for the restraint of a complex leg, the file that holds the whole system at
    its frames after the discarded part of this run (``lambda_schedule.start_well``): the trajectory file itself
    where it stores them (``sampling.record_whole_system_frames`` when it was made), else the file of the trajectory
    obtained again (:func:`cufep.sampling.restraint_md.whole_system_file`) if the leg has it, else None. A file
    of a trajectory obtained again must be one of this run (:func:`check_restraint_md_file`, ``made_with`` from
    :func:`restraint_md_made_with`) with its frames stored after that time; another one is refused, never run over."""
    from cufep.sampling.restraint_md import trajectory_file, whole_system_after_ps, whole_system_file

    discard_ps = float(cfg.restraints.interactions.discard_ns) * 1000.0
    sources = {}
    for k in range(int(cfg.restraints.interactions.trajectories)):
        own, again = trajectory_file(leg_dir, k), whole_system_file(leg_dir, k)
        after = whole_system_after_ps(own)
        if after is not None and abs(after - discard_ps) <= 1e-6:
            sources[k] = own
        elif again.exists():
            check_restraint_md_file(again, k, made_with, log)
            after = whole_system_after_ps(again)
            if after is None or abs(after - discard_ps) > 1e-6:
                raise WorkflowError(
                    f"lambda_schedule.start_well reads the whole system at the frames of MD {k} for the restraint "
                    f"from {again}, which holds " + ("no such frames" if after is None else
                                                     f"them after {after:g} ps")
                    + f" where restraints.interactions.discard_ns leaves out {discard_ps:g} ps. Nothing was changed. "
                    "Run the calculation in a new output.dir, or remove that file to have the trajectory run again")
            sources[k] = again
        else:
            sources[k] = None
    return sources


def check_start_well(cfg: Config, leg_dir: Path, made_with: dict, rdmol, ligand: list[int],
                     restraint_chosen: bool, log=print) -> None:
    """Refuse a complex leg whose lambda windows are to start from the frame of a well
    (``lambda_schedule.start_well``) when the files it has cannot give it. The trajectories of the MD for its
    restraint that are there are ones of this run (:func:`check_restraint_md_file`), and so are the files of
    trajectories obtained again with the whole system (:func:`whole_system_sources`); a leg that has its restraint
    (``restraint_chosen``) has every trajectory, since none is run for it any more; and once all are there, the bond
    is a rotatable bond of the ligand whose torsion has two wells in them (:func:`named_well`). A trajectory
    without the frames of the whole system is not refused: it is run again with them
    (:func:`obtain_whole_system_frames`). The one check, before a run and where the start is made."""
    from cufep.sampling.restraint_md import trajectory_file

    files = [trajectory_file(leg_dir, k) for k in range(int(cfg.restraints.interactions.trajectories))]
    missing = [file for file in files if not file.exists()]
    if missing and restraint_chosen:
        raise WorkflowError(
            "lambda_schedule.start_well starts the lambda windows of this leg from a frame of the MD for its "
            f"restraint, and {missing[0]} is not there (the leg has its restraint, so no trajectory is run for it "
            "any more). Nothing was changed. Run the calculation in a new output.dir, or with "
            "lambda_schedule.start_from: pre_equilibration")
    for k, file in enumerate(files):
        if file.exists():
            check_restraint_md_file(file, k, made_with, log)
    whole_system_sources(cfg, leg_dir, made_with, log)
    if not missing:
        named_well(cfg, leg_dir, rdmol, ligand)


def obtain_whole_system_frames(cfg: Config, job: "LegJob", leg_dir: Path, prep: dict, eq, in_membrane: bool,
                               seed: int, log=print) -> dict:
    """``lambda_schedule.start_well``: the whole system at the frames of every trajectory of the MD for the
    restraint of a complex leg (:func:`whole_system_sources`). A trajectory whose file holds the frames of the
    solute alone is obtained again: the same MD (the start, the seeds and the settings of that trajectory) with the
    whole system stored at its frames after the discarded part, written to a file of its own; the trajectory files
    and the restraint that was chosen from them are left as they are. On a platform that gives the same numbers in
    every run it is the same trajectory; on a GPU it is another one of the same start and ensemble, which is why
    the frame is then chosen among the frames of the MD obtained again (:func:`frame_of_the_well`). Returns the
    file of every trajectory. As :func:`restraint_trajectories`, the job asks for GPUs only if a trajectory is to
    be run, and goes on with the first of them (``job.devices``)."""
    from cufep.sampling.restraint_md import whole_system_file

    made_with = restraint_md_made_with(cfg, seed, in_membrane, eq)
    sources = whole_system_sources(cfg, leg_dir, made_with, log)
    again = [k for k, source in sources.items() if source is None]
    if again:
        log(f"lambda_schedule.start_well: MD {', '.join(map(str, again))} for the restraint: stored with the frames of "
            "the solute alone; run again with the whole system at the frames (the same start, seeds and settings)")
        run_restraint_md(cfg, job, prep, eq, in_membrane, seed, {k: whole_system_file(leg_dir, k) for k in again},
                         again, log)
        sources = whole_system_sources(cfg, leg_dir, made_with, log)
    return sources


def frame_of_the_well(rdmol, ligand: list[int], well: dict, sources: dict, temperature_K: float,
                      seed: int) -> tuple[dict, dict]:
    """The representative frame of the well ``well`` (:func:`named_well`) among the frames of the whole system of
    the MD for the restraint of a complex leg (``sources``: the file of every trajectory,
    :func:`whole_system_sources`): the frames whose angle lies between the borders of the well, and of them the one
    whose ligand torsions are nearest their means there (:func:`cufep.alchemy.representative.representative_frame`,
    the rule of ``start_from: representative_frame``). Returns the whole system there (positions, cell, and its
    velocities or None) and what the record of a start says of it: the file, trajectory, number and time of the
    frame, the time step, backend and notes of that trajectory, the bond and the well with the numbers of the MD
    the wells were made from and of the frames compared.
    Velocities that were not stored are drawn at ``temperature_K`` with the seed of the leg (``seed``, one per
    repeat) raised by ``START_VELOCITY_SEED``, which the record says; with them stored it says that. Refused when
    no frame of the whole system lies in the well."""
    from cufep.alchemy.representative import (
        frames_in_wells,
        representative_frame_among,
        rotatable_torsions,
        torsion_symmetries,
    )
    from cufep.analysis.exchange_tracking import torsion_angles
    from cufep.sampling.restraint_md import start_digest, whole_system_frame, whole_system_frames

    of_ligand, cells, where = [], [], []       # the ligand and the cell in every frame; (trajectory, frame, time)
    for k in sorted(sources):
        frames = whole_system_frames(sources[k], ligand)
        of_ligand.append(frames["positions"])
        cells.append(frames["boxes"])
        where += [(k, i, float(t)) for i, t in enumerate(frames["time_ps"])]
    of_ligand, cells = np.concatenate(of_ligand), np.concatenate(cells)
    # the atoms of the ligand are in the order of the prepared ligand, by which the torsion is named; the angle is
    # taken in the cell of its frame, as a leg records it
    angles = torsion_angles(of_ligand, np.arange(len(ligand)), [well["ligand_atoms"]], cells)[:, 0]
    member = frames_in_wells(angles, well["found"])
    counts = [int((member == w).sum()) for w in range(len(well["wells_deg"]))]
    bond, centre = "-".join(map(str, well["axis"])), well["wells_deg"][well["well"]]
    if not counts[well["well"]]:
        raise WorkflowError(
            f"lambda_schedule.start_well: none of the {len(member)} frames of the whole system of the MD for the "
            f"restraint of this leg is in the well at {centre:.0f} degrees of the torsion about the bond {bond} of "
            f"the ligand (frames in its wells: {', '.join(map(str, counts))}; in the trajectories the wells were "
            f"made from: {', '.join(map(str, well['frames_in_wells']))}). Nothing of the windows of the leg was "
            "written")
    torsions = rotatable_torsions(rdmol)
    chosen = representative_frame_among(of_ligand, torsions, torsion_symmetries(rdmol, torsions),
                                        member == well["well"])
    k, i, time_ps = where[chosen["index"]]
    state = whole_system_frame(sources[k], i)
    period = 360.0 / well["symmetry"]
    record = {"configuration": f"the frame of the MD for the restraint in the well at {centre:.0f} degrees of the "
                               f"torsion about the bond {bond} of the ligand whose ligand torsions are nearest "
                               "their means there",
              "trajectory": int(k), "frame": int(i), "frame_time_ps": time_ps,
              "file": f"{Path(sources[k]).parent.name}/{Path(sources[k]).name}",
              # the time step and the backend that trajectory ended with, and what happened to it (a repeat at
              # 2 fs or on stock OpenMM): a recovery is in the record of what was started from it
              "timestep_fs": state["timestep_fs"], "backend": state["backend"], "notes": state["notes"],
              "frames_compared": int(chosen["frames_compared"]), "rotatable_torsions": int(chosen["torsions"]),
              "torsion_symmetries": chosen.get("symmetries", []),
              "rms_from_the_means_deg": round(chosen["distance_deg"], 3),
              "well": {**{key: value for key, value in well.items() if key != "found"},
                       "whole_system_frames": int(len(member)), "whole_system_frames_in_wells": counts,
                       "angle_of_the_frame_deg": float(np.degrees(angles[chosen["index"]]) % period)},
              "velocities": "of the frame" if state["velocities"] is not None else
              {"drawn_at_K": float(temperature_K), "seed": int(seed) + START_VELOCITY_SEED},
              "digest": start_digest(state["positions"], np.zeros(0) if state["velocities"] is None
                                     else state["velocities"], state["box"])}
    return state, record


def start_at_the_frame_of_a_well(cfg: Config, job: "LegJob", leg_dir: Path, prep: dict, eq, in_membrane: bool,
                                 seed: int, restraint, rdmol, log=print) -> tuple[dict, dict]:
    """The configuration the lambda windows of a complex leg start from with ``lambda_schedule.start_from:
    representative_frame`` and a named well (``lambda_schedule.start_well``), and the record of it with the energy
    of the restraint of the leg there as a number: the files are held to :func:`check_start_well`, the whole system
    is obtained where the trajectories do not hold it (:func:`obtain_whole_system_frames`, which may run MD and
    leave the job on another GPU), and the frame is chosen (:func:`frame_of_the_well`)."""
    from cufep.alchemy.lddm import energy_in_cell

    check_start_well(cfg, leg_dir, restraint_md_made_with(cfg, seed, in_membrane, eq), rdmol, prep["ligand"], True,
                     log)
    well = named_well(cfg, leg_dir, rdmol, prep["ligand"])
    sources = obtain_whole_system_frames(cfg, job, leg_dir, prep, eq, in_membrane, seed, log)
    state, record = frame_of_the_well(rdmol, prep["ligand"], well, sources,
                                      float(cfg.thermodynamics.temperature_K), seed)
    energy = energy_in_cell(restraint, state["positions"], state["box"])
    record["restraint_energy_kJ_per_mol"] = float(energy)
    drawn = record["velocities"]
    log(f"lambda windows: started from {record['configuration']} (frame {record['frame']} of {record['file']}, "
        f"{record['frame_time_ps']:g} ps; {record['frames_compared']} frames of the well compared, "
        f"{record['rms_from_the_means_deg']:g} degrees from their means; "
        + ("with its velocities" if drawn == "of the frame" else
           f"velocities drawn at {drawn['drawn_at_K']:g} K with seed {drawn['seed']}")
        + f"; energy of the restraint there {energy / KCAL:.2f} kcal/mol)")
    return state, record


def leg_context_at(spec, system, begin: dict, started_from: dict, device, seed: int, start: int = 0, log=None):
    """The Context of a leg (:func:`cufep.engine.leg.leg_context`, which tells ``log`` of a Context the MPS server
    did not take yet) at a configuration of an MD for its restraint
    (``begin``: positions, cell, velocities). A configuration that was stored without velocities
    (:func:`frame_of_the_well`) gets them drawn as its record says (``started_from["velocities"]``: the temperature
    and the seed, that of the leg raised by ``START_VELOCITY_SEED``), the constraints of the System kept: every
    calculation of one seed and repeat draws by the same rule."""
    from cufep.engine.leg import leg_context

    stored = begin["velocities"] is not None
    ctx, integ = leg_context(spec, system, begin["box"], begin["positions"],
                             begin["velocities"] if stored else np.zeros_like(begin["positions"]), device, seed,
                             start=start, log=log)
    if not stored:
        import openmm.unit as unit

        drawn = started_from["velocities"]
        ctx.setVelocitiesToTemperature(float(drawn["drawn_at_K"]) * unit.kelvin, int(drawn["seed"]))
    return ctx, integ


def superposed(moving: np.ndarray, onto: np.ndarray) -> tuple[np.ndarray, float]:
    """``moving`` (atoms x 3) turned and moved onto ``onto`` by the least squares over all atoms (Kabsch, no
    reflection), and the RMSD that is left."""
    a, b = moving - moving.mean(axis=0), onto - onto.mean(axis=0)
    u_, _s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u_ @ vt))
    placed = a @ (u_ @ np.diag([1.0, 1.0, d]) @ vt) + onto.mean(axis=0)
    return placed, float(np.sqrt(((placed - onto) ** 2).sum(axis=1).mean()))


def place_ligand(ctx, system, stages: list[str], conformation: np.ndarray, ligand: list[int]) -> float:
    """Put the ligand ``conformation`` (atoms x 3, nm, in the order of ``ligand``) in place of the ligand of
    ``ctx``, superposed on it over all its atoms (:func:`superposed`), and minimise in a Context of stock OpenMM on
    the processor (``system``: the alchemical System of the leg) with the ligand's interactions switched on in
    stages (the last stage of ``stages`` from its end to its start, then the first stage to its start: decoupled,
    its Lennard-Jones at half and whole through the soft-core, then its charges); the minimised configuration is
    given to ``ctx`` (its velocities are kept). Returns the RMSD of the superposition (nm)."""
    import openmm as mm
    import openmm.unit as unit

    from cufep.engine.protocol import stage_state
    from cufep.sampling.states import set_state

    now = np.asarray(ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    placed, rmsd = superposed(np.asarray(conformation, dtype=float), now[ligand])
    now[ligand] = placed
    plain = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CPU"))
    plain.setPeriodicBoxVectors(*ctx.getState().getPeriodicBoxVectors())
    plain.setPositions(now)
    last = stages[-1]
    for state in (stage_state(last, 1.0, stages), stage_state(last, 0.5, stages), stage_state(last, 0.0, stages),
                  stage_state(stages[0], 0.0, stages)):
        set_state(plain, state)
        mm.LocalEnergyMinimizer.minimize(plain, 10.0, 2000)
    ctx.setPositions(plain.getState(getPositions=True).getPositions())
    return rmsd


def ligand_of_the_representative_frame(ctx, system, stages: list[str], lig_dir: Path, repeat: int, rdmol,
                                       solvent_ligand: list[int], log=print) -> dict:
    """``lambda_schedule.start_from: representative_frame`` in the solvent leg: the ligand of the representative
    frame of MD ``START_TRAJECTORY`` of the complex leg of the same repeat (:func:`representative_of_md0`) put in
    place of the ligand of ``ctx`` (superposed on it, all its atoms). The paper takes the ligand of that frame and
    solvates it anew; cuFEP puts it into the pre-equilibrated box of the solvent leg (cuFEP's own), where waters
    may overlap its moved atoms: the box is minimised in a Context of stock OpenMM on the processor (the solvent
    leg is small) with the ligand's interactions switched on in stages (decoupled, its Lennard-Jones at half and
    whole through the soft-core, then its charges), as the windows of the leg switch them, and the minimised
    configuration is given to ``ctx`` (on the plugin a kernel failed with the overlaps, 2026-12-02). ``system`` is
    the alchemical System of the leg, ``stages`` its stages. The complex leg must have that MD: its files are
    read, so a solvent leg started so needs the complex leg of its repeat to have run its MD for the restraint
    first. Returns the record of the start."""


    complex_dir = Path(lig_dir) / f"repeat_{int(repeat)}" / "complex"
    complex_ligand = load_prepared(Path(lig_dir) / "prep", "complex")["ligand"]
    state, record = representative_of_md0(complex_dir, rdmol, complex_ligand)
    rmsd = place_ligand(ctx, system, stages, state["positions"][complex_ligand], solvent_ligand)
    out = {"configuration": f"the ligand of {record['configuration']} of the complex leg",
           "trajectory": START_TRAJECTORY,
           "frame_time_ps": record["frame_time_ps"], "rotatable_torsions": record["rotatable_torsions"],
           "rmsd_from_the_pre_equilibration_nm": round(rmsd, 4), "digest": record["digest"]}
    log(f"lambda windows: the ligand of the frame at {out['frame_time_ps']:g} ps of MD {START_TRAJECTORY} of the "
        f"complex leg put in place of the ligand of the pre-equilibration (RMSD {10 * rmsd:.2f} A after "
        "superposition), "
        "then the system minimised")
    return out


def check_start_trajectory(leg_dir: Path, made_with: dict, log=print, start_from: str = "restraint_md",
                           discard_ps: float | None = None) -> None:
    """Refuse a complex leg whose lambda windows are to start from the end of MD ``START_TRAJECTORY`` for its
    restraint (``lambda_schedule.start_from: restraint_md``) when that trajectory cannot give it: the file is not
    there, is not one of this leg and run (:func:`check_restraint_md_file`, ``made_with`` from
    :func:`restraint_md_made_with`), or was written by a version that stored the frames of the solute alone.
    The end of the pre-equilibration is never taken in its place. The one check, before a run and where the
    configuration is read."""
    from cufep.sampling.restraint_md import end_state, trajectory_file

    path = trajectory_file(leg_dir, START_TRAJECTORY)
    what = (f"lambda_schedule.start_from: restraint_md starts the lambda windows of this leg from the last "
            f"configuration of MD {START_TRAJECTORY} for its restraint")
    advice = ("Nothing was changed. Run the calculation in a new output.dir, or with lambda_schedule.start_from: "
              "pre_equilibration")
    if start_from == "representative_frame":
        what = (f"lambda_schedule.start_from: representative_frame starts the lambda windows of this leg from a frame "
                f"of MD {START_TRAJECTORY} for its restraint")
    if not path.exists():
        raise WorkflowError(f"{what}, and {path} is not there. {advice}")
    check_restraint_md_file(path, START_TRAJECTORY, made_with, log)
    if start_from == "representative_frame":
        from cufep.sampling.restraint_md import has_whole_frames

        after = has_whole_frames(leg_dir, START_TRAJECTORY)
        if after is None:
            raise WorkflowError(f"{what}, and {path} holds no frames of the whole system (it was made with "
                                f"sampling.record_whole_system_frames off). {advice}")
        if discard_ps is not None and abs(after - float(discard_ps)) > 1e-6:
            # the frames compared are the frames the analysis reads (review of 1c2ce58: discard_ns is not part of
            # what the trajectory is made with)
            raise WorkflowError(f"{what}, and {path} holds the whole system after {after:g} ps where "
                                f"restraints.interactions.discard_ns leaves out {float(discard_ps):g} ps. {advice}")
        return
    if end_state(leg_dir, START_TRAJECTORY) is None:
        raise WorkflowError(f"{what}, and {path} was written by a version that stored the frames of protein and "
                            f"ligand alone: it does not hold that configuration. {advice}")


def start_at_restraint_md(leg_dir: Path, made_with: dict, restraint, log=print) -> tuple[dict, dict]:
    """The configuration the lambda windows of a complex leg start from with ``lambda_schedule.start_from:
    restraint_md``, and what the record of their start configurations says of it (``start_from``): the last
    configuration of MD ``START_TRAJECTORY`` for the restraint (the whole system: positions, velocities, cell;
    :func:`cufep.sampling.restraint_md.end_state`), its digest, the time step and the backend that trajectory
    ended with, and the energy of the restraint of the leg in it, as a number (kJ/mol, at full strength; no
    verdict). The trajectory is held to :func:`check_start_trajectory` first."""
    from cufep.alchemy.lddm import energy_in_cell
    from cufep.sampling.restraint_md import end_state, start_digest

    check_start_trajectory(leg_dir, made_with, log)
    end = end_state(leg_dir, START_TRAJECTORY)
    energy = energy_in_cell(restraint, end["positions"], end["box"])
    record = {"configuration": f"the last configuration of MD {START_TRAJECTORY} for the restraint",
              "trajectory": START_TRAJECTORY,
              "digest": start_digest(end["positions"], end["velocities"], end["box"]),
              "timestep_fs": float(end["timestep_fs"]), "backend": str(end["backend"]),
              "restraint_energy_kJ_per_mol": float(energy)}
    log(f"lambda windows: started from {record['configuration']} (the whole system with its velocities and its "
        f"cell; energy of the restraint there {energy / KCAL:.2f} kcal/mol)")
    return end, record


def windows_start_of(leg_dir: Path, key: str = "start_from") -> dict | None:
    """What the record written with the start configurations of a leg says of the configuration its lambda
    windows were started from (``start_from``, :func:`start_at_restraint_md`); None for windows started from the
    end of the pre-equilibration, which is what a record without it means. With ``key`` ``decoupled_end_start``:
    of the windows that were started from MD at the decoupled end (:func:`decoupled_end_of`), None where every
    window was started from the walk of the leg."""
    file = Path(leg_dir) / "start_configs.npz"
    if not file.exists():
        return None
    try:
        begun = start_record_of(file).get(key)
    except (OSError, ValueError, KeyError):
        return None
    return begun if isinstance(begun, dict) else None


def decoupled_end_of(cfg: Config, leg: str, schedule=None) -> dict | None:
    """What the windows of a leg are started with for ``lambda_schedule.decoupled_end_start``: the line of its
    decoupled side (``sterics_at_most``) and the MD at its decoupled end (``end_md_ps``; None: ``pooled``), which
    is what a precalculation is told (:func:`cufep.alchemy.schedule.adaptive_schedule`); with given windows
    (``schedule``) also how many of its last windows are on that side (``windows``,
    :func:`cufep.alchemy.schedule.decoupled_side`), which is what
    :func:`cufep.alchemy.schedule.precalculation_starts` is told. None for the solvent leg and where the setting is
    off. Windows of which fewer than two are on the decoupled side cannot be started so (one is the end itself):
    refused, since the setting would be on and do nothing (the windows a precalculation starts with are held to
    that by the configuration)."""
    from cufep.alchemy.schedule import decoupled_side

    end = cfg.lambda_schedule.decoupled_end_start
    if leg != "complex" or not end.enabled:
        return None
    setting = {"sterics_at_most": float(end.sterics_at_most),
               "end_md_ps": None if end.end_md_ps == "pooled" else float(end.end_md_ps)}
    if schedule is None:
        return setting
    n = decoupled_side(schedule.states, end.sterics_at_most)
    if n < 2:
        raise WorkflowError(
            f"lambda_schedule.decoupled_end_start: {n} of the {len(schedule.states)} lambda windows of this leg "
            f"have the electrostatics off and lambda_sterics at most {end.sterics_at_most:g}; at least two are "
            "needed (the last window and one that starts from the walk back). Nothing of the windows of the leg "
            "was written. Give a larger sterics_at_most, or windows with more of them there")
    return {**setting, "windows": n}


def refuse_a_walk_for_the_decoupled_end(cfg: Config, leg: str) -> None:
    """Windows of a leg that are there already (the leg keeps them and has no start configurations of them) get
    their start configurations by ``lambda_schedule.start_configurations``. With ``walk`` no window would start
    from the decoupled end, and ``lambda_schedule.decoupled_end_start`` would be on and do nothing: refused. (A
    configuration whose windows are given, ``file`` or mode fixed, cannot have the two together; this is a leg
    whose windows a precalculation chose.) The one refusal of the check before a run and of the run of a leg."""
    if decoupled_end_of(cfg, leg) is not None and cfg.lambda_schedule.start_configurations != "precalculation":
        raise WorkflowError(
            f"lambda_schedule.decoupled_end_start: the {leg} leg keeps its lambda windows and has no start "
            "configurations of them; they would be made by a walk through the windows "
            "(lambda_schedule.start_configurations: walk), which starts no window from the decoupled end. Nothing "
            "of the windows of the leg was written. Set lambda_schedule.start_configurations: precalculation, or "
            "start the leg anew with --reschedule")


def check_decoupled_side(cfg: Config, lig_dir: Path, leg: str, repeat: int, reschedule: bool = False) -> None:
    """Before a run writes anything: the lambda windows whose start configurations this run would make from the
    decoupled end (``lambda_schedule.decoupled_end_start``) have at least two windows on that side
    (:func:`decoupled_end_of`). Those windows are the ones the leg has (unless it is started anew), else the ones
    it is given (``lambda_schedule.file``), else those of mode fixed; a leg that keeps its windows with their
    start configurations starts nothing, and the setting is not applied to it. Windows a leg keeps without start
    configurations are started so only as a precalculation starts given windows
    (:func:`refuse_a_walk_for_the_decoupled_end`). The windows a precalculation of this run starts with are held
    to the rule by the configuration."""
    if decoupled_end_of(cfg, leg) is None:
        return
    leg_dir = Path(lig_dir) / f"repeat_{repeat}" / leg
    own, given = leg_dir / "schedule.yaml", given_schedule_file(cfg, Path(lig_dir).name, leg, repeat)
    if own.exists() and not reschedule:
        schedule = read_schedule(own, leg)
        if has_starts_of(leg_dir, schedule):
            return
        refuse_a_walk_for_the_decoupled_end(cfg, leg)
    elif given is not None and given.exists():
        schedule = read_schedule(given, leg, own=False)
    else:
        # the windows of the configuration (mode fixed, or the rows of the reference table), on the path of the leg
        schedule = configured_schedule(cfg, leg)
        if schedule is None:
            return
    decoupled_end_of(cfg, leg, schedule)


def restraint_trajectories(cfg: Config, job: "LegJob", leg_dir: Path, prep: dict, eq, in_membrane: bool, seed: int,
                           log=print):
    """The trajectories from which the restraint of a complex leg is chosen
    (:mod:`cufep.sampling.restraint_md`): those the leg has are checked and kept, the others are
    run, at the same time on the GPUs the scheduler grants. Returns them as the analysis reads them.

    The job asks for GPUs only if a trajectory is missing. When they are done it goes on with the
    first GPU of the grant, which is the one the scheduler leaves it when it says that it needs one
    worker again: ``job.devices`` is set to it, and the caller must use it from then on.
    """
    from cufep.sampling.restraint_md import read_trajectories, trajectory_file

    ri = cfg.restraints.interactions
    made_with = restraint_md_made_with(cfg, seed, in_membrane, eq)
    missing = []
    for k in range(int(ri.trajectories)):
        if trajectory_file(leg_dir, k).exists():
            check_restraint_md_file(trajectory_file(leg_dir, k), k, made_with, log)
        else:
            missing.append(k)
    if missing:
        # sampling.record_whole_system_frames: MD 0 also stores the whole system at the frames it is analysed by
        # (after discard_ns), what lambda_schedule.start_from: representative_frame starts from; with
        # lambda_schedule.start_well every trajectory does, since the frame of a well can be of any of them
        whole = [k for k in missing if cfg.sampling.record_whole_system_frames
                 and (k == START_TRAJECTORY or cfg.lambda_schedule.start_well is not None)]
        run_restraint_md(cfg, job, prep, eq, in_membrane, seed, {k: trajectory_file(leg_dir, k) for k in missing},
                         whole, log)
    return read_trajectories(leg_dir, int(ri.trajectories))


def run_restraint_md(cfg: Config, job: "LegJob", prep: dict, eq, in_membrane: bool, seed: int, files: dict,
                     whole: list[int], log=print) -> None:
    """Run trajectories of the MD for the restraint of a complex leg (:mod:`cufep.sampling.restraint_md`):
    ``files`` gives the file of every trajectory to run by its number, and the trajectories ``whole`` also store
    the whole system at their frames after ``restraints.interactions.discard_ns``. Every trajectory is the one of
    its number: the start (the end of the pre-equilibration ``eq``), the seeds and the settings are the same
    whatever file it is written to. They run at the same time on the GPUs the scheduler grants; the job is serial
    again afterwards, on the first GPU of the grant (``job.devices``)."""
    from dataclasses import replace

    from cufep.mps import thread_percentage
    from cufep.sampling.restraint_md import TrajectoryTask, run_trajectories

    ri = cfg.restraints.interactions
    made_with = restraint_md_made_with(cfg, seed, in_membrane, eq)
    missing = sorted(files)
    settings = plain_md_settings(cfg, float(eq["timestep_fs"]), "membrane" if in_membrane else "isotropic", seed,
                                 production_ns=float(ri.length_ns), frame_interval_ps=float(ri.frame_interval_ps),
                                 bilayer_report=False)
    with_whole = replace(settings, whole_frames_after_ps=float(ri.discard_ns) * 1000.0)
    devices = list(job.devices)
    granted = None
    if job.control is not None and not job.inline and len(missing) > 1:
        work = md_work(ri.length_ns * 1000.0, len(prep["positions"]), cfg.sampling.time_per_iteration_ps)
        granted = job.control.request_devices(
            len(missing), len(missing) * work / max(1, job.oversubscription), pinned=True,
            what=f"{len(missing)} trajectories for the restraint")
        devices = granted or devices
    tasks = [TrajectoryTask(index=k, path=str(files[k]), system_xml=prep["system_xml"],
                            positions=np.asarray(eq["positions"]), velocities=np.asarray(eq["velocities"]),
                            box=np.asarray(eq["box"]), frame_atoms=[int(i) for i in prep["solute"]],
                            settings=with_whole if k in whole else settings, timestep_fs=float(eq["timestep_fs"]),
                            made_with=dict(made_with, trajectory=k),
                            cpu_threads=int(cfg.resources.cpu_threads_per_worker),
                            mps_thread_percentage=thread_percentage(job.oversubscription))
             for k in missing]
    on_gpus = [str(d) for d in devices if d is not None]             # a run without GPUs has the device None
    log(f"MD for the restraint: {len(missing)} of {ri.trajectories} trajectories of {ri.length_ns:g} ns to run "
        f"on {len(devices)} worker(s)" + (f" (GPU {', '.join(on_gpus)})" if on_gpus else ""))
    try:
        for done in run_trajectories(tasks, devices, log, inline=job.inline):
            log(f"MD {done['index']} for the restraint: {done['frames']} frames on {done['backend']} "
                f"(time step {done['timestep_fs']:g} fs)" + "".join(f"; {note}" for note in done["notes"]))
    finally:
        if granted:
            # the job is serial again and stays on the first GPU of the grant, the one the scheduler keeps for it
            job.devices = [granted[0]]
            job.control.serial()


def interaction_restraint(cfg: Config, prep: dict, rdmol, eq, trajectories, temperature_K: float, start=None):
    """The Boresch restraint of ``restraints.selection: interactions`` from the trajectories of the
    leg: ``(restraint, info, report)``. ``info`` is what ``restraint.json`` records of the choice,
    ``report`` the numbers of the analysis for ``interactions.json``.

    ``start`` is the configuration the alchemical run starts from, as ``(positions of the atoms of
    prep, box)``, where that is not the end of the pre-equilibration ``eq`` from which the
    trajectories started (``membrane.complex_leg: water``: the trajectories are of the complex in
    the bilayer, the alchemical run of the complex in water). Every candidate is held to the rules
    there, as it is at the start in every other case.

    The frames later than ``discard_ns`` are analysed with the ligand in the periodic image
    nearest to the protein. ProLIF gives the interactions of every frame
    (:mod:`cufep.analysis.interactions`), the rule ranks the candidates
    (:mod:`cufep.alchemy.interaction_anchors`), and the first of them that passes the rules every
    restraint of cuFEP is held to is taken (:func:`cufep.alchemy.restraints.measure_anchors`, with
    the configuration the alchemical run starts from among the frames). The reference values are
    those of the histograms (:func:`cufep.alchemy.restraints.reference_values_from_histograms`).
    """
    from cufep.alchemy import interaction_anchors as rule
    from cufep.alchemy.restraints import (
        COORDINATES,
        BoreschRestraint,
        RestraintError,
        backbone_hosts,
        constants_from_fluctuations,
        coordinate_fluctuations,
        flat_rule_problem,
        ligand_next_to_protein,
        measure_anchors,
        reference_values_from_histograms,
        reference_values_problem,
        stable_structure_fractions,
    )
    from cufep.analysis.interactions import (
        interactions_of_frames,
        occupancies,
        protein_atoms_of,
        versions,
        with_rdkit_aromaticity,
    )

    rc, ri = cfg.restraints, cfg.restraints.interactions
    analysed = trajectories.after(ri.discard_ns)
    n = int(analysed.frames.shape[0])
    if n == 0:
        raise WorkflowError(f"no frame of the MD for the restraint is later than restraints.interactions.discard_ns = "
                            f"{ri.discard_ns:g} ns: there is nothing to choose a restraint from")
    topology = prep["topology"]
    atoms = list(topology.atoms())
    frame_atoms = np.asarray(analysed.frame_atoms, dtype=int)
    row = {int(a): i for i, a in enumerate(frame_atoms)}
    ligand = [int(i) for i in prep["ligand"]]
    absent = [i for i in ligand if i not in row]
    if absent:
        raise WorkflowError(f"the MD for the restraint kept no positions of the ligand atoms {absent[:5]}")
    # the residues that can hold host anchors, among the atoms of the frames
    hosts = {r: trio for r, trio in backbone_hosts(topology).items() if all(a in row for a in trio)}
    if not hosts:
        raise WorkflowError("the frames of the MD for the restraint hold no protein backbone")
    # a threshold of no frame is refused when the configuration is read; an MD that was repeated at 2 fs can keep
    # fewer frames than were planned, and the same holds for the frames there are (review of 877ab88)
    for name, fraction in (("min_frame_fraction", ri.min_frame_fraction),
                           ("fallback_frame_fraction", ri.fallback_frame_fraction)):
        if rule.frames_needed(n, fraction) < 1:
            raise WorkflowError(f"restraints.interactions: {n} frame(s) are analysed and {name} = {fraction:g} of "
                                "them is less than one frame: an interaction in no frame would be kept. Nothing was "
                                "sampled; run longer trajectories or keep frames more often")
    # whole molecules with the ligand in the image next to the protein: ProLIF and the angles of the rule know no
    # box. Next to its nearest protein atom, whatever atom that is: with the C-alpha atoms alone, a ligand held by a
    # side chain at the edge of a tight cell was nearer to a C-alpha of the image behind it (review of 877ab88)
    protein_rows = np.array([row[int(i)] for i in protein_atoms_of(topology, among=row)], dtype=int)
    xyz = ligand_next_to_protein(analysed.frames, np.array([row[i] for i in ligand], dtype=int), protein_rows,
                                 np.asarray(analysed.boxes, dtype=float))
    records = interactions_of_frames(topology, xyz, frame_atoms, ligand, rdmol)
    stable = stable_structure_fractions(topology, xyz, frame_atoms)
    # the backbone atoms of the protein residues that are no hosts (caps), which the distance method looks at too
    from cufep.prep.protein import AMINO_ACIDS, CAPS

    others: dict[int, tuple[int, ...]] = {}
    for atom in atoms:
        residue = atom.residue
        if (residue.index not in hosts and (residue.name in AMINO_ACIDS or residue.name in CAPS)
                and atom.name in ("N", "CA", "C") and atom.index in row):
            others[residue.index] = (*others.get(residue.index, ()), atom.index)
    frames = rule.Frames(xyz=xyz, atoms=frame_atoms, ligand=ligand, hosts=hosts, stable_fraction=stable,
                         boxes=np.asarray(analysed.boxes, dtype=float), trajectory=analysed.trajectory,
                         other_backbone=others)
    graph = rule.LigandGraph.from_rdkit(with_rdkit_aromaticity(rdmol))
    settings = rule.InteractionSettings(
        min_frame_fraction=ri.min_frame_fraction, angle_range_deg=tuple(ri.angle_range_deg),
        stable_structure_fraction=ri.stable_structure_fraction, second_interaction_ratio=ri.second_interaction_ratio,
        fallback_frame_fraction=ri.fallback_frame_fraction, fallback_cutoff_nm=ri.fallback_cutoff_nm)
    k_r, k_a = rc.k_r_kcal_per_A2 * KCAL * 100.0, rc.k_angle_kcal_per_rad2 * KCAL

    begin, begin_box = (eq["positions"], eq["box"]) if start is None else start

    def measured(host, guest):
        return measure_anchors(host, guest, ligand, analysed.frames, frame_atoms, analysed.boxes, None,
                               start=begin, start_box=begin_box, start_among_frames=True)

    def restraint_of(host, guest):
        """``(restraint, measurement, why it cannot be used or None)`` for a candidate: the restraint it
        would be, with reference values from the histograms and the force constants of the configuration
        (or of its fluctuations), held to the rules every restraint of cuFEP is held to. OpenFE's rule of
        the flat angle is asked once, with those force constants, of the frames, of the configuration the
        run starts from and of the reference angles themselves (the centre of a bin is not an angle of a
        frame)."""
        m = measured(host, guest)
        problem = m.problem or reference_values_problem(m.values, ri.angle_range_deg)
        if problem:
            return None, m, problem
        reference = reference_values_from_histograms(m.values, ri.angle_range_deg)
        made = BoreschRestraint(tuple(int(i) for i in host), tuple(int(i) for i in guest),
                                *[float(x) for x in reference], k_r, k_a, k_a, k_a, k_a, k_a)
        if rc.force_constants == "auto":
            made, _flat = constants_from_fluctuations(made, m.values, m.held_theta, temperature_K)
        theta = np.concatenate([m.held_theta, [[made.theta_a0, made.theta_b0]]])
        return made, m, flat_rule_problem(made.k_theta_a, made.k_theta_b, theta, temperature_K)

    try:
        choice = rule.choose_anchors(frames, graph, records, settings,
                                     lambda host, guest: restraint_of(host, guest)[2])
        restraint, values, _none = restraint_of(choice.host, choice.guest)
    except RestraintError as exc:
        raise WorkflowError(f"{exc}. Nothing was sampled") from exc
    reference = [restraint.r0, restraint.theta_a0, restraint.theta_b0, restraint.phi_a0, restraint.phi_b0,
                 restraint.phi_c0]
    fluctuations = coordinate_fluctuations(values.values)

    names = residue_names(topology, prep.get("input_chains"))

    def residue_label(index: int) -> str:
        return names[int(index)]

    def described(candidate) -> dict:
        out = candidate.to_dict()
        out.update(host=[atom_label(atoms, i, names) for i in candidate.host],
                   guest=[atom_label(atoms, i, names) for i in candidate.guest],
                   host_atoms=[int(i) for i in candidate.host], guest_atoms=[int(i) for i in candidate.guest],
                   residue=residue_label(candidate.residue), residue_index=int(candidate.residue))
        return out

    chosen = choice.chosen
    refused = [described(c) for ranked in choice.ranked.values() for c in ranked if c.refused]
    # the interactions the chosen anchors rest on: every kept type of their ligand atom and residue. The
    # candidate holds the frames with any of them and is named after the type of most weight, whose own
    # frames can be fewer (review of eb6f89f: "Anionic in 400 of 500 frames" for an Anionic of 200)
    # A contact of the distance method is no interaction of ProLIF: it has its frames and no types
    l1 = ligand.index(int(choice.guest[0]))
    by_interaction = choice.method == "interactions"
    kept_types = {kind: int(len(choice.table.frames_of[(atom, residue, kind)]))
                  for atom, residue, kind in choice.table.kept
                  if atom == l1 and residue == chosen.residue} if by_interaction else None
    of_type = kept_types.get(chosen.interaction, int(chosen.n_frames)) if by_interaction else int(chosen.n_frames)
    in_degrees = lambda v: [float(v[0]), *[float(np.degrees(x)) for x in v[1:]]]             # noqa: E731
    info = {
        "selection": "interactions", "force_constants": rc.force_constants, "fluctuations": fluctuations,
        "flat_angle_rule": FLAT_ANGLE_RULE,
        "method": choice.method,
        "anchors": {"host": [atom_label(atoms, i, names) for i in choice.host],
                    "guest": [atom_label(atoms, i, names) for i in choice.guest]},
        "interaction": {"residue": residue_label(chosen.residue), "type": chosen.interaction,
                        "frames": of_type, "of_frames": n,
                        "frames_with_any_kept_type": int(chosen.n_frames) if by_interaction else None,
                        "kept_types": kept_types},
        # tested: held to the rules, in the order of the ranking, until one passed; ranked: all there were
        "score": chosen.score, "candidates_tested": len(refused) + 1,
        "candidates_ranked": sum(len(v) for v in choice.ranked.values()), "candidates_refused": len(refused),
        "start_values": dict(zip(COORDINATES, in_degrees(values.start_values))),
        "start_values_units": {"r": "nm", "angles": "degrees"},          # the restraint itself is in nm and radians
        "md": {"trajectories": int(ri.trajectories), "frames_analysed": n, "backends": list(trajectories.backends),
               "timesteps_fs": [float(x) for x in trajectories.timesteps_fs]},
        "versions": versions(), "notes": list(trajectories.notes)}
    rows = choice.table.rows(frames)
    for entry in rows:
        entry.update(ligand_atom_name=atom_label(atoms, entry["ligand_atom"], names),
                     residue_name=residue_label(entry["residue"]))
    by_residue = occupancies(records)
    for entry in by_residue:
        entry["residue_name"] = residue_label(entry["residue"])
    series = np.asarray(values.values, dtype=float)
    report = {
        "frames_analysed": n, "frames_needed": int(choice.table.needed),
        "frames_needed_distance": rule.frames_needed(n, ri.fallback_frame_fraction),
        "trajectory_of_frame": [int(k) for k in analysed.trajectory],
        "interactions": rows, "residues": by_residue,
        # by the index of the residue: two residues can have one name
        "stable_structure_fraction": [{"residue": int(r), "residue_name": residue_label(r), "fraction": float(x)}
                                      for r, x in sorted(stable.items())
                                      if r in {c.residue for ranked in choice.ranked.values() for c in ranked}
                                      | {int(entry["residue"]) for entry in (*rows, *by_residue)}],
        "method": choice.method,
        "candidates": {method: [described(c) for c in ranked[:200]] for method, ranked in choice.ranked.items()},
        "candidates_in_all": {method: len(ranked) for method, ranked in choice.ranked.items()},
        "refused_candidates": refused,           # every one that was ranked before the chosen one and passed over
        "chosen": described(chosen),
        "reference_values": dict(zip(COORDINATES, in_degrees(reference))),
        "coordinates": {name: [float(x) for x in (series[:, i] if i == 0 else np.degrees(series[:, i]))]
                        for i, name in enumerate(COORDINATES)},
        "units": {"r": "nm", "angles": "degrees"},
        "md": info["md"], "versions": info["versions"]}
    return restraint, info, report


def group_restraint(cfg: Config, prep: dict, eq, trajectories, temperature_K: float) -> tuple:
    """The restraint of ``restraints.type: lddm`` from the trajectories of the leg (the unrestrained MD of the
    complex that ``restraints.selection: interactions`` runs): ``(restraint, info)``, ``info`` what
    ``restraint.json`` records of it.

    The groups are chosen in the prepared pose (:func:`cufep.alchemy.lddm.choose_groups`); the six coordinates
    of the frames later than ``discard_ns`` are measured as the force measures them, and a spring is fitted to
    each (:func:`cufep.alchemy.lddm.fitted_restraint`; with ``restraints.force_constants`` other than ``fitted``
    the centres are the fitted ones and the force constants the two that are given). The restraint is held to
    the rules every restraint of cuFEP is held to (:func:`cufep.alchemy.restraints.anchor_geometry_problem`,
    :func:`cufep.alchemy.restraints.flat_rule_problem`), of its six centres: not on a line in every frame, the
    dihedral angles defined where the alchemical run starts, and theta_A and theta_B 10 kT from a straight line
    in every frame, at that start and at their reference values, by the force constants the restraint has."""
    from cufep.alchemy.lddm import POINTS, centres_of_frames, choose_groups, fitted_restraint
    from cufep.alchemy.restraints import (
        COORDINATES,
        RestraintError,
        anchor_geometry_problem,
        coordinate_fluctuations,
        flat_rule_problem,
    )

    rc, ri = cfg.restraints, cfg.restraints.interactions
    analysed = trajectories.after(ri.discard_ns)
    n = int(analysed.frames.shape[0])
    if n == 0:
        raise WorkflowError(f"no frame of the MD for the restraint is later than restraints.interactions.discard_ns = "
                            f"{ri.discard_ns:g} ns: there is nothing to fit a restraint to")
    fixed = None if rc.force_constants == "fitted" else (rc.k_r_kcal_per_A2 * KCAL * 100.0,
                                                         rc.k_angle_kcal_per_rad2 * KCAL)
    try:
        host, guest, groups = choose_groups(prep["topology"], prep["positions"], prep["ligand"], prep["protein"])
        centres = centres_of_frames(host, guest, analysed.frames, analysed.frame_atoms, analysed.boxes)
        values = POINTS.values(centres)
        restraint, fits = fitted_restraint(host, guest, values, temperature_K, fixed)
    except RestraintError as exc:
        raise WorkflowError(f"restraints.type: lddm: no restraint can be fitted to the MD of the complex: {exc}. "
                            "Nothing was sampled") from exc
    positions = np.asarray(eq["positions"], dtype=float)
    start = centres_of_frames(host, guest, positions[None], np.arange(len(positions)),
                              np.asarray(eq["box"], dtype=float)[None])
    held = np.concatenate([values[:, 1:3], POINTS.values(start)[:, 1:3],
                           [[restraint.theta_a0, restraint.theta_b0]]])
    problem = anchor_geometry_problem(POINTS, centres, None, reference_copies=[start[0]],
                                      last_frame_is_reference=False) \
        or flat_rule_problem(restraint.k_theta_a, restraint.k_theta_b, held, temperature_K)
    if problem:
        raise WorkflowError(f"restraints.type: lddm: the restraint between the centres of the groups cannot be "
                            f"used: {problem}. Nothing was sampled")
    in_degrees = lambda v: [float(v[0]), *[float(np.degrees(x)) for x in v[1:]]]             # noqa: E731
    info = {"selection": "interactions", "type": "lddm", "method": "lddm", "force_constants": rc.force_constants,
            "flat_angle_rule": FLAT_ANGLE_RULE, "frames": n, "groups": groups, "fits": fits,
            "fluctuations": coordinate_fluctuations(values),
            "start_values": dict(zip(COORDINATES, in_degrees(POINTS.values(start)[0]))),
            "start_values_units": {"r": "nm", "angles": "degrees"},          # the restraint itself is in nm and radians
            "md": {"trajectories": int(ri.trajectories), "frames_analysed": n, "backends": list(trajectories.backends),
                   "timesteps_fs": [float(x) for x in trajectories.timesteps_fs]},
            "notes": list(trajectories.notes)}
    return restraint, info


def spherical_euler_restraint(cfg: Config, prep: dict, eq, trajectories, temperature_K: float) -> tuple:
    """The restraint of ``restraints.type: lddm`` in the coordinates ``restraints.coordinates: spherical_euler``,
    from the trajectories of the leg (the unrestrained MD of the complex that ``restraints.selection:
    interactions`` runs): ``(restraint, info)``, ``info`` what ``restraint.json`` records of it.

    The atoms, their weights (the masses of the prepared System) and their reference positions (the prepared
    complex) by :func:`cufep.alchemy.lddm.choose_reference_atoms`; the six coordinates of the frames later than
    ``discard_ns``, the ligand in the image next to the receptor atoms; a spring fitted to each at its highest
    peak, with the fit of every trajectory alone (:func:`cufep.alchemy.lddm.fitted_euler_restraint`; with
    ``restraints.force_constants`` other than ``fitted`` the centres are the fitted ones and the force constants
    the two that are given). The calculation stops where an angle is not determined in a frame or where the
    alchemical run starts (:func:`cufep.alchemy.lddm.not_unique_by`). How near the frames come to those places is
    recorded as numbers, without a verdict: the lowest of the numbers that are zero there, and how many kT the
    spring of each of the two angles with poles has at its nearest pole from its reference value."""
    import hashlib

    import openmm as mm
    import openmm.unit as unit

    from cufep.alchemy.lddm import (
        COORDINATE_VERSIONS,
        EULER_COORDINATES,
        SPHERICAL_EULER,
        VECTOR_OFFSET,
        choose_reference_atoms,
        euler_coordinates_and_uniqueness_of_frames,
        fitted_euler_restraint,
        not_unique_by,
        vector_room,
    )
    from cufep.alchemy.restraints import R_GAS, RestraintError

    rc, ri = cfg.restraints, cfg.restraints.interactions
    what = f"restraints.type: lddm, coordinates: {SPHERICAL_EULER}"
    analysed = trajectories.after(ri.discard_ns)
    n = int(analysed.frames.shape[0])
    if n == 0:
        raise WorkflowError(f"no frame of the MD for the restraint is later than restraints.interactions.discard_ns = "
                            f"{ri.discard_ns:g} ns: there is nothing to fit a restraint to")
    system = mm.XmlSerializer.deserialize(prep["system_xml"])
    masses = [system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(system.getNumParticles())]
    fixed = None if rc.force_constants == "fitted" else (rc.k_r_kcal_per_A2 * KCAL * 100.0,
                                                         rc.k_angle_kcal_per_rad2 * KCAL)
    try:
        probe, atoms = choose_reference_atoms(prep["topology"], prep["positions"], prep["ligand"], prep["protein"],
                                              masses)
        values, numbers = euler_coordinates_and_uniqueness_of_frames(probe, analysed.frames, analysed.frame_atoms,
                                                                     analysed.boxes)
        positions = np.asarray(eq["positions"], dtype=float)
        start, at_start = euler_coordinates_and_uniqueness_of_frames(
            probe, positions[None], np.arange(len(positions)), np.asarray(eq["box"], dtype=float)[None])
        undefined = not_unique_by({key: np.concatenate([numbers[key], at_start[key]]) for key in numbers})
        if undefined:
            raise RestraintError("; ".join(f"{', '.join(case['angles'])} in {case['configurations']} of the {n} "
                                           f"frames and the start: {case['reason']}" for case in undefined))
        # the force measures the vector between the centres of mass with periodic distances: in a cell that is
        # not rectangular it must be shorter than half the cell by the offset of that measurement
        cells = np.concatenate([np.asarray(analysed.boxes, dtype=float).reshape(-1, 3, 3),
                                np.asarray(eq["box"], dtype=float)[None]])
        room = vector_room(np.concatenate([values[:, 0], start[:, 0]]), cells)
        skewed = np.abs(cells[:, [1, 2, 2], [0, 0, 1]]).max(axis=1) > 0.0
        if np.any(skewed & ~(room > 0.0)):
            raise RestraintError(
                f"the vector between the centres of mass of the receptor atoms and the ligand comes within "
                f"{VECTOR_OFFSET:g} nm of half the cell ({float(room[skewed].min()) + VECTOR_OFFSET:.2f} nm from it): "
                "in a cell that is not rectangular the force of these coordinates cannot measure it there")
        restraint, fits = fitted_euler_restraint(probe, values, temperature_K, analysed.trajectory, fixed)
    except RestraintError as exc:
        raise WorkflowError(f"{what}: no restraint can be fitted to the MD of the complex: {exc}. "
                            "Nothing was sampled") from exc
    kt = R_GAS * temperature_K
    poles = {}
    for name, k, centre, places in (("polar_theta", restraint.k_polar_theta, restraint.polar_theta0, (0.0, np.pi)),
                                    ("euler_theta", restraint.k_euler_theta, restraint.euler_theta0,
                                     (-0.5 * np.pi, 0.5 * np.pi))):
        poles[name] = {"kT_at_the_nearest_pole": float(0.5 * k * min(abs(centre - p) for p in places) ** 2 / kt)}
    reference = np.concatenate([np.asarray(restraint.host_reference), np.asarray(restraint.guest_reference)])
    in_degrees = lambda v: [float(v[0]), *[float(np.degrees(x)) for x in v[1:]]]             # noqa: E731
    info = {"selection": "interactions", "type": "lddm", "coordinates": SPHERICAL_EULER,
            "version": COORDINATE_VERSIONS[SPHERICAL_EULER], "method": "lddm", "force_constants": rc.force_constants,
            "frames": n, "atoms": atoms,
            # of the reference positions as the restraint holds them (nm, float64, receptor atoms then ligand atoms)
            "reference_sha256": hashlib.sha256(np.ascontiguousarray(reference, dtype="<f8").tobytes()).hexdigest(),
            "fits": fits,
            "uniqueness": {key: {"lowest_of_frames": float(np.min(numbers[key])), "start": float(at_start[key][0])}
                           for key in numbers},
            "poles": poles,
            # how much shorter than half the cell the vector between the centres of mass is, less the offset of
            # its measurement by the force (nm): the lowest of the frames and the start
            "vector_room_nm": float(room.min()),
            # the six coordinates of every analysed frame, what the springs were fitted to (nm, rad)
            "observed": {"order": list(EULER_COORDINATES), "units": {"r": "nm", "angles": "rad"},
                         "trajectory": [int(t) for t in analysed.trajectory],
                         "values": [[float(v) for v in row] for row in values]},
            "start_values": dict(zip(EULER_COORDINATES, in_degrees(start[0]), strict=True)),
            "start_values_units": {"r": "nm", "angles": "degrees"},          # the restraint itself is in nm and radians
            "md": {"trajectories": int(ri.trajectories), "frames_analysed": n, "backends": list(trajectories.backends),
                   "timesteps_fs": [float(x) for x in trajectories.timesteps_fs]},
            "notes": list(trajectories.notes)}
    return restraint, info


def restraint_from_interactions(cfg: Config, job: "LegJob", leg_dir: Path, prep: dict, rdmol, eq, in_membrane: bool,
                                seed: int, n_atoms: int, log=print, start=None):
    """The restraint stage of a complex leg with ``restraints.selection: interactions``:
    ``(restraint, info, seconds of the MD)``.

    The trajectories the leg does not have are run (:func:`restraint_trajectories`), their
    interactions are analysed and the restraint is chosen (:func:`interaction_restraint`), and
    the numbers of the analysis are written to ``interactions.json`` and ``interactions.csv`` in
    the directory of the leg. The caller writes ``restraint.json``, which is what says that the
    stage is done: a leg that stopped before that runs the stage again, with the trajectories it
    has, and gets the same restraint. ``n_atoms`` is the number of particles of the System.
    ``start`` is passed on to :func:`interaction_restraint`.
    """
    from cufep.alchemy.restraints import ligand_pose_rmsd
    from cufep.analysis.interactions import packages_problem

    between_groups = cfg.restraints.type == "lddm"
    problem = None if between_groups else packages_problem()
    if problem:
        raise WorkflowError(problem)
    t_md = time.perf_counter()
    trajectories = restraint_trajectories(cfg, job, leg_dir, prep, eq, in_membrane, seed, log)
    md_seconds = time.perf_counter() - t_md
    if between_groups and cfg.restraints.coordinates == "spherical_euler":
        # restraints.type: lddm in the coordinates of its paper: the same MD, the six springs fitted to it
        restraint, info = spherical_euler_restraint(cfg, prep, eq, trajectories, cfg.thermodynamics.temperature_K)
        report = None
    elif between_groups:
        # restraints.type: lddm: the same MD, the restraint between the centres of groups fitted to it
        restraint, info = group_restraint(cfg, prep, eq, trajectories, cfg.thermodynamics.temperature_K)
        report = None
    else:
        restraint, info, report = interaction_restraint(cfg, prep, rdmol, eq, trajectories,
                                                        cfg.thermodynamics.temperature_K, start=start)
    # how far the ligand moved from the pose it was given, measured as for every selection, over the free MD
    # of this one: the analysed frames of the trajectories (at most 200 of them, evenly spaced, as whole systems)
    analysed = trajectories.after(cfg.restraints.interactions.discard_ns)
    some = np.unique(np.linspace(0, analysed.frames.shape[0] - 1, min(200, analysed.frames.shape[0])).astype(int))
    full = np.zeros((len(some), int(n_atoms), 3), dtype=np.float32)
    full[:, np.asarray(analysed.frame_atoms, dtype=int), :] = analysed.frames[some]
    rmsd = ligand_pose_rmsd(prep["topology"], full, prep["ligand"], rdmol, prep["positions"],
                            frame_boxes_nm=np.asarray(analysed.boxes)[some], input_box_nm=prep["box"],
                            host_max_distance_nm=cfg.restraints.host_max_distance_nm, second_half=False)
    del full
    from cufep.sampling.restraint_md import start_digest

    info.update(ligand_rmsd_A=10 * rmsd, ligand_rmsd_reference="input pose",
                start=start_digest(eq["positions"], eq["velocities"], eq["box"]))
    if report is None and info.get("coordinates") == "spherical_euler":
        springs = ", ".join(f"{fit['coordinate']} {fit['centre']:.3f} / {k:.0f}" for fit, k in zip(
            info["fits"], restraint.springs(), strict=True))
        log(f"restraint (lddm, spherical coordinates and Euler angles: {info['atoms']['receptor_heavy_atoms']} heavy "
            f"atoms of chain {info['atoms']['chain']} and {info['atoms']['ligand_heavy_atoms']} of the ligand; force "
            f"constants {info['force_constants']}) from {info['frames']} frames: centre / force constant (nm, rad; "
            f"kJ/mol per square of them) {springs} | ligand RMSD {10 * rmsd:.2f} A")
        return restraint, info, md_seconds
    if report is None:
        springs = ", ".join(f"{fit['coordinate']} {fit['centre']:.3f} / {k:.0f}" for fit, k in zip(
            info["fits"], restraint.between_points().parameters()[0::2], strict=True))
        log(f"restraint (lddm, between the centres of groups: {info['groups']['c_alpha_atoms']} C-alpha atoms of "
            f"chain {info['groups']['chain']} and {info['groups']['ligand_heavy_atoms']} heavy atoms of the ligand; "
            f"force constants {info['force_constants']}) from {info['frames']} frames: centre / force constant "
            f"(nm, rad; kJ/mol per square of them) {springs} | ligand RMSD {10 * rmsd:.2f} A")
        return restraint, info, md_seconds
    report["made_with"] = restraint_made_with(cfg)
    report["start"] = info["start"]              # with the anchors, what ties this analysis to the restraint of the leg
    publish_text(leg_dir / "interactions.json", json.dumps(report, indent=1))
    publish_text(leg_dir / "interactions.csv", interactions_csv(report))
    kept = sum(1 for row in report["interactions"] if row["kept"])
    log(f"interactions over {report['frames_analysed']} frames: {len(report['interactions'])} of ligand atoms with "
        f"residues, {kept} of them in {report['frames_needed']} frames or more")
    several = info["interaction"]["frames_with_any_kept_type"] not in (None, info["interaction"]["frames"])
    log(f"restraint ({info['method']}: {info['interaction']['type']} with {info['interaction']['residue']} in "
        f"{info['interaction']['frames']} of {info['interaction']['of_frames']} frames"
        + (f", {info['interaction']['frames_with_any_kept_type']} with the other kept interactions of that atom and "
           "residue" if several else "") + "): host "
        + ", ".join(info["anchors"]["host"]) + " | guest " + ", ".join(info["anchors"]["guest"])
        + f" | r0 {10 * restraint.r0:.2f} A, ligand RMSD {10 * rmsd:.2f} A"
        + (f"; {info['candidates_refused']} candidate(s) ranked before it were refused"
           if info["candidates_refused"] else ""))
    return restraint, info, md_seconds


def restraint_from_the_bilayer(cfg: Config, job: "LegJob", leg_dir: Path, prep: dict, eq, stage: dict, rdmol,
                               seed: int, device, log=print):
    """The restraint of a complex leg whose alchemical run is made in water, chosen in the bilayer
    (``membrane.complex_leg: water``): ``(restraint, info, seconds of the MD, seconds of the
    pre-equilibration in the bilayer)``.

    ``prep`` and ``eq`` are the prepared complex in water and its pre-equilibration, from whose end
    the alchemical run starts; ``stage`` is the record of the complex in the bilayer
    (:func:`restraint_system`). That complex is pre-equilibrated as the bilayer system of a leg is
    (:func:`run_pre_equilibration`, to :data:`RESTRAINT_EQUIL`), the trajectories start from there
    and the restraint is chosen in it (:func:`restraint_from_interactions`), every candidate held
    to the rules at the start of the alchemical run too. The anchors are then named as the system
    of the leg numbers them (:func:`solute_correspondence`, :func:`restraint_in_system`), and the
    record keeps them as they were chosen (``md_system``) and the start of the alchemical run
    (``alchemical_start``): :func:`check_restraint_of_leg` holds the restraint to both
    pre-equilibrations. The caller writes ``restraint.json``.
    """
    from cufep.sampling.restraint_md import start_digest

    bilayer = load_prepared(Path(job.lig_dir) / "prep", stage["name"])
    atom_map = solute_correspondence(bilayer, prep)
    equil_file = leg_dir / RESTRAINT_EQUIL
    in_membrane = stage.get("barostat") == "membrane"
    seconds = 0.0
    if not equil_file.exists():
        t0 = time.perf_counter()
        run_pre_equilibration(cfg, "complex", bilayer, None, stage["barostat"], stage.get("membrane_info") or {},
                              seed, equil_file, device, log,
                              what="pre-equilibration of the complex in the bilayer, for the restraint,")
        seconds = time.perf_counter() - t0
    eq_bilayer = np.load(equil_file)
    check_equil_file(eq_bilayer, equil_file, cfg, "complex", in_membrane, seed, log)
    # the configuration the alchemical run starts from, as the system of the bilayer numbers its atoms: the
    # solute where the complex in water has it (the anchors are atoms of the solute; no other row is read)
    begin = np.full((len(bilayer["positions"]), 3), np.nan)
    begin[list(atom_map)] = np.asarray(eq["positions"], dtype=float)[list(atom_map.values())]
    restraint, info, md_seconds = restraint_from_interactions(
        cfg, job, leg_dir, bilayer, rdmol, eq_bilayer, in_membrane, seed, len(bilayer["positions"]), log,
        start=(begin, np.asarray(eq["box"], dtype=float)))
    info["md_system"] = {"name": stage["name"], "host_atoms": [int(i) for i in restraint.host_atoms],
                         "guest_atoms": [int(i) for i in restraint.guest_atoms]}
    info["alchemical_start"] = start_digest(eq["positions"], eq["velocities"], eq["box"])
    log("the restraint was chosen from MD of the complex in the bilayer; the alchemical run is made on the complex "
        "in water (membrane.complex_leg: water)")
    return restraint_in_system(restraint, atom_map), info, md_seconds, seconds


def interactions_csv(report: dict) -> str:
    """The interactions of ``interactions.json`` as a table: one line per ligand atom, residue and type."""
    trajectories = sorted({k for row in report["interactions"] for k in row.get("frames_of_trajectory", {})})
    lines = [",".join(["ligand_atom", "residue", "interaction", "frames", "fraction", "kept",
                       *[f"frames_of_trajectory_{k}" for k in trajectories]])]
    for row in report["interactions"]:
        lines.append(",".join([row["ligand_atom_name"], row["residue_name"], row["interaction"], str(row["frames"]),
                               f"{row['fraction']:.4f}", "yes" if row["kept"] else "no",
                               *[str(row.get("frames_of_trajectory", {}).get(k, 0)) for k in trajectories]]))
    return "\n".join(lines) + "\n"


def _check_box(modeller, cutoff_nm: float, what: str) -> None:
    """WorkflowError if no backend could run the system that ``modeller`` holds with this cutoff
    (:func:`cufep.prep.solvate.box_height_problem`), before it is written."""
    import openmm.unit as unit

    from cufep.prep.solvate import box_height_problem

    box = [[float(v) for v in vec.value_in_unit(unit.nanometer)] for vec in modeller.topology.getPeriodicBoxVectors()]
    problem = box_height_problem(box, cutoff_nm)
    if problem:
        raise WorkflowError(f"{what}: {problem}. Give a larger padding or a smaller dynamics.cutoff_nm")


def receptor_in_its_environment(cfg: Config, protein, ligand, bilayer: bool, membrane: bool, box_shape: str,
                                log=print, name: str | None = None, forcefield=None) -> dict:
    """The receptor with the ligand in the pose that was given (``ligand`` None: the receptor alone), in a
    bilayer or in water: the Modeller, the System, the ligand atoms, the barostat it runs under and the numbers
    of its bilayer. ``membrane``: whether the run has a bilayer (``bilayer``: whether this system is in it);
    ``forcefield``: the force field of the run, if the caller has made it (with the lipid file where the run has
    a bilayer); ``name``: what a message about the box calls the system. One function for the complex of a
    ligand (:func:`prepare_ligand`) and for the receptor without it (:func:`cufep.receptor_cycle.prepare_apo`)."""
    from cufep.prep.forcefield import ForceFieldSpec, SystemSpec, create_system, make_forcefield
    from cufep.prep.solvate import SolvationSpec, combine, ligand_atom_indices, min_box_height_nm, solvate

    ligands = ([] if ligand is None else [ligand]) + list(getattr(protein, "cofactors", ()))
    ffspec = ForceFieldSpec.from_config(cfg.forcefield)
    if forcefield is None:
        forcefield = make_forcefield(ffspec, ligands, include_lipid=membrane)
    sysspec = SystemSpec(cutoff_nm=cfg.dynamics.cutoff_nm, hydrogen_mass_amu=cfg.dynamics.hmr_mass_amu,
                         constraints="hbonds" if cfg.dynamics.constraints in ("auto", "hbonds") else "none")
    modeller = combine((protein.topology, protein.positions), ligand)
    notes: list[str] = []
    if ligand is not None:
        n_removed = _remove_clashing_waters(modeller, ligand.positions_nm()[ligand.heavy_atom_indices()])
        notes = [f"{n_removed} water(s) overlapping the ligand were removed"] if n_removed else []
    numbers: dict = {}
    if bilayer:
        from dataclasses import replace

        from cufep.prep.membrane import add_membrane

        # the water of the bilayer system: forcefield.water, or membrane.water where the bilayer is the
        # system of the MD of the restraint alone. A bilayer is built with a 3-site water whatever the
        # model: add_membrane asks for that force field when the model has more sites
        water = cfg.bilayer_water
        field = forcefield if water == cfg.forcefield.water else make_forcefield(
            replace(ffspec, water=water), ligands, include_lipid=True)
        numbers = add_membrane(
            modeller, field, cfg, log, water=water,
            forcefield_with_water=lambda file: make_forcefield(replace(ffspec, water=file), ligands,
                                                               include_lipid=True))
        notes += [f"membrane: {w}" for w in numbers.pop("warnings", [])]
    else:
        # a complex in water is built without the lipid file, as a run without a bilayer builds it
        field = forcefield if not membrane else make_forcefield(ffspec, ligands, include_lipid=False)
        solvate(modeller, field, SolvationSpec(padding_nm=cfg.solvation.padding_complex_nm, box_shape=box_shape,
                                               water=cfg.forcefield.water,
                                               ionic_strength_M=cfg.thermodynamics.ionic_strength_M,
                                               min_edge_nm=min_box_height_nm(cfg.dynamics.cutoff_nm,
                                                                             cfg.backend.name)))
    _check_box(modeller, cfg.dynamics.cutoff_nm, name or f"{ligand.name}: the solvated complex")
    return {"modeller": modeller, "system": create_system(field, modeller.topology, sysspec),
            "ligand": ligand_atom_indices(modeller.topology), "barostat": "membrane" if bilayer else "isotropic",
            "membrane_info": numbers, "notes": notes}


def prepare_ligand(cfg: Config, ligand, protein, lig_dir: Path, membrane: bool, box_shape: str, log=print) -> dict:
    """Build and save the solvated complex and the solvated ligand for one ligand."""
    from cufep.prep.forcefield import ForceFieldSpec, SystemSpec, create_system, make_forcefield
    from cufep.prep.ligand import assign_partial_charges
    from cufep.prep.solvate import SolvationSpec, combine, ligand_atom_indices, min_box_height_nm, solvate

    prep_dir = lig_dir / "prep"
    done = prep_dir / "prep.json"
    made_from = prep_made_from(cfg, ligand, membrane, box_shape)
    info = check_prepared(cfg, ligand, lig_dir, membrane, box_shape, log)
    if info is not None:
        return info
    if not ligand.formal_charge:
        prep_dir.mkdir(parents=True, exist_ok=True)
    warnings: list[str] = []
    t0 = time.perf_counter()
    assign_partial_charges(ligand, cfg.forcefield.ligand_charges, cache_dir=cfg.output.dir / "cache")
    log(f"{ligand.name}: partial charges ({cfg.forcefield.ligand_charges}) in {time.perf_counter() - t0:.0f} s")
    ffspec = ForceFieldSpec.from_config(cfg.forcefield)
    forcefield = make_forcefield(ffspec, [ligand, *getattr(protein, "cofactors", ())], include_lipid=membrane)
    sysspec = SystemSpec(cutoff_nm=cfg.dynamics.cutoff_nm, hydrogen_mass_amu=cfg.dynamics.hmr_mass_amu,
                         constraints="hbonds" if cfg.dynamics.constraints in ("auto", "hbonds") else "none")
    # Every box height is at least 3 x cutoff for the cuPotential plugin and 2 x cutoff for stock
    # OpenMM, also after the box has relaxed under NPT: an 8 % margin over either rule
    plugin = cfg.backend.name == "cupotential"
    min_edge = min_box_height_nm(cfg.dynamics.cutoff_nm, cfg.backend.name)
    # For the small ligand-only box that rule decides the size, and a cube is then the
    # smallest valid box (a dodecahedron's shortest height is only 71 % of its edge).
    solvent_shape = "cube" if plugin else box_shape
    ionic = cfg.thermodynamics.ionic_strength_M

    # ---- complex ------------------------------------------------------------------------
    def complex_in(bilayer: bool) -> dict:
        """The complex of the pose that was given, in a bilayer or in water."""
        return receptor_in_its_environment(cfg, protein, ligand, bilayer, membrane, box_shape, log,
                                           forcefield=forcefield)

    # With membrane.complex_leg: water the bilayer is the system of the MD from which the restraint is chosen
    # and the alchemical run is made on the complex in water: two systems of the same pose. The bilayer is
    # built first (its orientation can stop the run), and nothing is written unless the two are of the same
    # protein and ligand, atom by atom
    in_leg = membrane and cfg.membrane.complex_leg == "bilayer"
    for_restraint = complex_in(True) if membrane and not in_leg else None
    built = complex_in(in_leg)
    restraint_record = None
    if for_restraint is not None:
        solute_correspondence(_solute_of(for_restraint["modeller"].topology, for_restraint["ligand"]),
                              _solute_of(built["modeller"].topology, built["ligand"]))
        restraint_record = {"name": BILAYER_COMPLEX, "barostat": for_restraint["barostat"],
                            "n_atoms": for_restraint["system"].getNumParticles(),
                            "membrane_info": for_restraint["membrane_info"]}
        warnings += [note for note in for_restraint["notes"] if note.startswith("membrane: ")]
    warnings += built["notes"]
    barostat, membrane_info = built["barostat"], built["membrane_info"]
    n_complex = built["system"].getNumParticles()

    # ---- ligand in solvent -----------------------------------------------------------------
    modeller = combine(None, ligand)
    solvate(modeller, forcefield, SolvationSpec(padding_nm=cfg.solvation.padding_solvent_nm, box_shape=solvent_shape,
                                                water=cfg.forcefield.water,
                                                ionic_strength_M=ionic, min_edge_nm=min_edge))
    _check_box(modeller, cfg.dynamics.cutoff_nm, f"{ligand.name}: the solvated ligand")
    system = create_system(forcefield, modeller.topology, sysspec)
    solvent_ligand = ligand_atom_indices(modeller.topology)
    charge = {}
    if ligand.formal_charge:
        import openmm.unit as unit

        from cufep.alchemy.counterion import cycle_identity, prep_digest, select_ions

        def selection(m, physical, atoms, water):
            return select_ions(physical, m.topology, np.asarray(m.positions.value_in_unit(unit.nanometer)),
                               np.asarray(m.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer)),
                               atoms, ligand.formal_charge, water)

        charge = {"complex": selection(built["modeller"], built["system"], built["ligand"],
                                       cfg.bilayer_water if in_leg else cfg.forcefield.water),
                  "solvent": selection(modeller, system, solvent_ligand, cfg.forcefield.water)}
        if cycle_identity(charge["complex"]) != cycle_identity(charge["solvent"]):
            raise WorkflowError("the two legs require the same ligand parameters, water model and matching counterions")
        prep_dir.mkdir(parents=True, exist_ok=True)

    if for_restraint is not None:
        _write_system(prep_dir, BILAYER_COMPLEX, for_restraint["modeller"], for_restraint["system"],
                      for_restraint["ligand"])
    _write_system(prep_dir, "complex", built["modeller"], built["system"], built["ligand"])
    _write_system(prep_dir, "solvent", modeller, system, solvent_ligand)
    publish_text(prep_dir / "ligand.json", ligand.offmol.to_json())
    info = {"ligand": ligand.name, "n_atoms_complex": n_complex, "n_atoms_solvent": system.getNumParticles(),
            "complex_barostat": barostat, "membrane": membrane, "box_shape": box_shape,
            "solvent_box_shape": solvent_shape, "membrane_info": membrane_info, "warnings": warnings,
            # the cuPotential plugin needs a larger box; a system built for it also runs on stock OpenMM
            "box_built_for_backend": cfg.backend.name, "made_from": made_from,
            # the chain of the input PDB of every chain of the prepared protein
            "input_chains": dict(protein.input_chains)}
    if restraint_record is not None:
        # the system of the MD from which the restraint is chosen, where it is not the one of the alchemical run
        info["restraint_system"] = restraint_record
    if charge:
        info["charge"] = charge
        info["charge_sha256"] = prep_digest(prep_dir, info)
    publish_text(done, json.dumps(info, indent=1))       # last: the mark that the preparation is complete
    log(f"{ligand.name}: complex {n_complex} atoms, solvent leg {system.getNumParticles()} atoms"
        + (f"; complex in the bilayer, for the MD of the restraint, {restraint_record['n_atoms']} atoms"
           if restraint_record is not None else "")
        + (f"; warnings: {'; '.join(warnings)}" if warnings else ""))
    return info


# =============================================================================== one leg
class JobControl:
    """A job's end of the pipe to the scheduler (cufep.scheduler.run_jobs). The scheduler sends device lists, and
    answers a leg that waits for another whether the scheduler has ended that one for good (:meth:`leg_ended`; review
    of 16f5af5: a solvent leg whose end could not be written was waited for for ever). It sends nothing that was not
    asked for but device lists (review of 00ed004: ends sent to every job filled the pipes of jobs that did not read
    them, and the scheduler waited on a send)."""

    def __init__(self, conn) -> None:
        self.conn = conn
        self._devices: list | None = None          # a device list read while the pipe was read for something else
        self._answers: dict[str, str | None] = {}  # leg directory -> its error if ended for good, as answered
        self._of_this_run: dict[str, bool] = {}     # leg directory -> whether the scheduler runs it, as answered

    def _send(self, message: dict) -> None:
        try:
            self.conn.send(message)
        except (BrokenPipeError, OSError):
            pass

    def _take(self, message) -> list | None:
        """Keep what a message of the scheduler says of an ended leg; returns its device list, if it has one."""
        if not isinstance(message, dict):
            return None
        ended = message.get("ended")
        if isinstance(ended, dict) and ended.get("leg_dir"):
            error, key = ended.get("error"), os.path.realpath(str(ended["leg_dir"]))
            self._answers[key] = None if error is None else str(error)
            if isinstance(ended.get("of_this_run"), bool):
                self._of_this_run[key] = ended["of_this_run"]
        return message.get("devices")

    def _drain(self) -> None:
        try:
            while self.conn.poll():
                devices = self._take(self.conn.recv())
                if devices is not None:
                    self._devices = devices
        except (EOFError, OSError):
            pass

    def request_devices(self, replicas: int, work: float, timeout: float = 300.0, pinned: bool = False,
                        what: str | None = None) -> list | None:
        """Tell the scheduler that sampling starts; returns the GPU of every worker to use. With
        ``pinned`` the job keeps these GPUs until it asks again or goes back to serial work: it cannot
        move its workers (the precalculation of adaptive lambda scheduling, the trajectories for a
        restraint), so the scheduler must not count them as moved (review of PR 1). ``work`` is what
        the workers still have to do (:func:`md_work`); ``what`` is what the log of the scheduler
        calls it, where it is not the replica exchange of ``replicas`` lambda windows."""
        self._send({"event": "sampling", "replicas": int(replicas), "work": float(work), "pinned": bool(pinned),
                    "what": what})
        if self._devices is not None:              # read before, as the first list of the pipe was taken before
            latest, self._devices = self._devices, None
            return list(latest)
        deadline = time.monotonic() + timeout
        try:
            while self.conn.poll(max(0.0, deadline - time.monotonic())):
                devices = self._take(self.conn.recv())
                if devices is not None:
                    return list(devices)
        except (EOFError, OSError):
            pass
        return None

    def poll_devices(self) -> list | None:
        """A new device list, if the scheduler has sent one since the last call."""
        self._drain()
        latest, self._devices = self._devices, None
        return list(latest) if latest else None

    def leg_ended(self, leg_dir, timeout: float = 60.0) -> str | None:
        """The error of the leg in ``leg_dir`` if the scheduler has ended it for good (not started again), else
        None (also where the scheduler does not answer within ``timeout`` seconds): what the files of that leg say
        may not have been written. The scheduler is asked, and answers this job alone."""
        key = os.path.realpath(str(leg_dir))
        self._answers.pop(key, None)
        self._send({"event": "ended?", "leg_dir": key})
        deadline = time.monotonic() + timeout
        try:
            while key not in self._answers and self.conn.poll(max(0.0, deadline - time.monotonic())):
                devices = self._take(self.conn.recv())
                if devices is not None:
                    self._devices = devices
        except (EOFError, OSError):
            pass
        return self._answers.pop(key, None)

    def leg_of_this_run(self, leg_dir) -> bool | None:
        """Whether the scheduler runs the leg in ``leg_dir`` in this run, as it answered the last :meth:`leg_ended` of
        it; None where it has not answered. A leg it does not run makes nothing that another leg waits for (review of
        97b74b9: the complex leg of an edge waited for ever for the windows of a solvent leg that the run did not
        run)."""
        return self._of_this_run.get(os.path.realpath(str(leg_dir)))

    def progress(self, work: float) -> None:
        self._send({"event": "progress", "work": float(work)})

    def serial(self) -> None:
        """The part that used several workers is over: the job needs a single worker at most from now on."""
        self._send({"event": "serial"})


@dataclass(kw_only=True)
class LegJob(Job):
    """A leg of a ligand of the ABFE: ``lig_dir`` is the directory of the ligand."""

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
        return run_leg_safe


#: what a leg directory holds of its lambda windows and its replica-exchange run ("failures": what workers that failed
#: were given, cufep.sampling.hrex.FAILURES_DIR)
LEG_RUN_FILES = ("schedule.yaml", "start_configs.npz", "hrex", "hrex_failed_cupotential", "result.json", "error.json",
                 "result.previous.json", "timing.json", "failures")


#: where earlier versions kept the samples of a cuPotential run that failed, before they repeated the leg on stock
#: OpenMM (no longer: a failure during a calculation is recovered on its backend, the owner's decision of 2026-12-15);
#: a leg directory of such a version holds them under this name or this name with _<n>
FAILED_BACKEND_DIR = "hrex_failed_cupotential"


#: the prepared complex in the bilayer of a ligand whose complex leg has its alchemical run in water
#: (``membrane.complex_leg: water``): the system of the MD from which the restraint is chosen
BILAYER_COMPLEX = "complex_bilayer"
#: the pre-equilibration of that system in the directory of the leg: where the MD for the restraint starts
RESTRAINT_EQUIL = "restraint_equil.npz"
#: the files of a leg that its samples were made from and that a new set of lambda windows uses again
LEG_INPUT_FILES = ("equil.npz", "restraint.json", RESTRAINT_EQUIL, "receptor_restraint.json")


def restraint_system(prep_info: dict) -> dict | None:
    """The record of the prepared system in which the restraint of a complex leg is chosen where
    that is another one than the system of its alchemical run (``membrane.complex_leg: water``:
    name of the prepared system, barostat, atoms, numbers of the bilayer); None where the two are
    one system, as in every preparation without that setting."""
    record = prep_info.get("restraint_system")
    return record if isinstance(record, dict) and record.get("name") else None


def check_restraint_equil(cfg: Config, leg_dir: Path, prep_info: dict, seed: int, log=print) -> None:
    """Refuse the pre-equilibration of the system in which the restraint of a complex leg is chosen
    (:data:`RESTRAINT_EQUIL`, where that is another system than the one of the alchemical run) if
    this run cannot use it: made with other settings, or holding less MD than asked
    (:func:`check_equil_file`). One rule for the check before any job and for the leg, whether the
    leg has its restraint or not: a leg with a restraint used the file unasked when its prepared
    systems were made again, so that no check before the jobs was made (review of the first
    version of this setting: a restraint from a bilayer equilibrated for another
    ``membrane.equilibration_ns`` than the run records). Nothing to ask where there is no such
    system or no such file yet."""
    stage = restraint_system(prep_info)
    equil = Path(leg_dir) / RESTRAINT_EQUIL
    if stage is not None and equil.exists():
        check_equil_file(np.load(equil), equil, cfg, "complex", stage.get("barostat") == "membrane", seed, log)


def check_restraint_of_leg(stored: dict, rfile: Path, sample_dir: Path) -> None:
    """Refuse a restraint chosen from interactions that is not the one of the leg whose files are in
    ``sample_dir`` (a leg directory, or a ``previous_<n>/`` in it): one rule for the run of a leg,
    for the check before any job and for every reading of its samples (review of 877ab88: ``cufep
    analyze`` gave the release of the restraint of another repeat).

    The record of the restraint holds the configuration its MD started from (``start``,
    :func:`check_restraint_start`): the pre-equilibration of the leg, or, where the MD was made in
    another system than the alchemical run (``md_system``), the pre-equilibration of that system
    (:data:`RESTRAINT_EQUIL`). In that case it also holds the configuration the alchemical run
    starts from (``alchemical_start``), to which the anchors were held. A file that is needed for
    the comparison and is not there is a refusal too: a pre-equilibration that is made again is
    another start. A restraint of another selection has no such record."""
    from cufep.sampling.restraint_md import start_digest

    info = stored.get("info") or {}
    files = leg_files(sample_dir)

    def needed(name: str):
        if files[name] is None:
            raise WorkflowError(
                f"the restraint in {rfile} was chosen from MD that started from the pre-equilibration of its leg, "
                f"and {name} is not there: that the restraint is the one of this leg cannot be checked (a "
                "pre-equilibration that is made again is another start). Nothing was changed; run the calculation "
                "in a new output.dir")
        return np.load(files[name])

    if info.get("start") is not None:
        name = RESTRAINT_EQUIL if info.get("md_system") else "equil.npz"
        check_restraint_start(stored, rfile, needed(name), name)
    if info.get("alchemical_start") is not None:
        eq = needed("equil.npz")
        if info["alchemical_start"] != start_digest(eq["positions"], eq["velocities"], eq["box"]):
            raise WorkflowError(
                f"the restraint in {rfile} cannot be used again: its anchors were held to the rules at another "
                "configuration than the pre-equilibration of this leg ends in (equil.npz), from which the "
                "alchemical run starts. Nothing was changed. A calculation with other input or settings needs a "
                "new output.dir.")


def leg_files(sample_dir: Path) -> dict[str, Path | None]:
    """The pre-equilibration and the restraint (:data:`LEG_INPUT_FILES`) that belong to the samples
    of ``sample_dir``: a leg directory, or a ``previous_<n>/`` in it. Such an archive holds copies
    of them since this version; one of an earlier version has them in the leg directory above it,
    which the leg used again. None for a file that is not there."""
    out = {}
    for name in LEG_INPUT_FILES:
        candidates = [sample_dir / name] + (
            [sample_dir.parent / name] if sample_dir.name.startswith("previous_") else []
        )
        out[name] = next((f for f in candidates if f.exists()), None)
    return out


def check_no_unfinished_archive(leg_dir: Path, leg: str, repeat: int, reschedule: bool, restrict: str) -> None:
    """A leg whose archive (--reschedule, :func:`archive_leg`) was begun and not completed is not run as it is: part of
    what it had is set aside, the rest is still in place, and a run that went on would make files of the names the
    archive holds, which the archive would then take for its own (review of 2861b93: a run without --reschedule made
    new start configurations and analysed the samples that were left, with the record of the new ones; review of
    97b74b9: the check of a relative calculation found no windows and passed, and the next archive replaced the
    windows and start configurations of the first with the new ones). The one check of both protocols, made before
    any other check of the leg; ``restrict`` says how a run is restricted to the leg."""
    unfinished = sorted(Path(leg_dir).glob(".previous_*.partial"))
    if unfinished and not reschedule:
        raise WorkflowError(
            f"the {leg} leg of repeat {repeat} was being started anew (--reschedule) when a run stopped: "
            f"{unfinished[0]} holds a part of what the leg had. Nothing was changed. Run this leg with "
            f"--reschedule again to complete that ({restrict}).")


def archive_leg(leg_dir: Path) -> Path | None:
    """Move the lambda windows, samples and result of a leg into ``previous_<n>/`` in its directory.

    The leg then starts anew from its pre-equilibration and restraint, which stay where they
    are. Nothing is deleted. Returns the new directory, or None if the leg had none of these.
    An archive that an interrupted call began is completed; where the leg holds again a file of a
    name that archive holds, it was made after the archive began (a run of another generation),
    and nothing is moved (WorkflowError).
    """

    def there() -> list[Path]:
        # each looked at as every record is (absent only in three looks): a file not seen once is no file not there
        # (review of 8913d6d: one look that missed schedule.yaml set the windows aside in two archives, and the old
        # windows were read in between)
        found = [leg_dir / name for name in LEG_RUN_FILES if _kind_of(leg_dir / name) != "absent"]
        listed = _names_listed(leg_dir) or []
        return found + sorted(leg_dir / name for name in listed if name.startswith(f"{FAILED_BACKEND_DIR}_")
                              and _kind_of(leg_dir / name) == "directory")

    present = there()
    # an archive that an interrupted call began is completed, not begun a second time
    staging = sorted(leg_dir.glob(".previous_*.partial"))
    if not present and not staging:
        return None
    if staging:
        stage = staging[0]
        n = int(stage.name.split("_")[1].split(".")[0])
    else:
        n = 1
        while (leg_dir / f"previous_{n}").exists():
            n += 1
        stage = leg_dir / f".previous_{n}.partial"
        stage.mkdir()
    dest = leg_dir / f"previous_{n}"
    # every name is looked at before anything moves: one the begun archive holds already, and the leg holds again, is
    # of two generations, and neither is written over (review of 97b74b9: the windows and start configurations of a
    # later run replaced those of the archive, and its samples stayed behind, ENOTEMPTY)
    clashes = [f.name for f in present if os.path.lexists(stage / f.name)]
    if clashes:
        raise WorkflowError(
            f"{stage} holds {', '.join(clashes)} of the run whose set-aside (--reschedule) was interrupted, and "
            f"{leg_dir} holds them again, of a later run: nothing was moved. Keep one of the two by hand, then run "
            "this leg with --reschedule again to complete the set-aside.")
    # the files these samples were made from stay with the leg, which uses them again; the archive
    # gets copies (leg_files), each written whole under another name first
    for name in LEG_INPUT_FILES:
        if (leg_dir / name).exists() and not (stage / name).exists():
            publish(stage / name, lambda tmp, source=leg_dir / name: shutil.copy2(source, tmp))
    for f in present:
        f.rename(stage / f.name)
    # nothing of the run is left beside the archive: what is there again is looked at once more and moved into the same
    # archive before it is completed, never into a second one (review of 8913d6d)
    for f in [f for f in there() if not os.path.lexists(stage / f.name)]:
        f.rename(stage / f.name)
    if there():
        raise WorkflowError(f"{leg_dir} holds files of the run again as they are set aside into {stage}: the "
                            "set-aside is left as it is, and completed by --reschedule again")
    # a leg that is being run again has had its result set aside by begin_leg: in the archive
    # it is the result of those windows and samples again
    if (stage / "result.previous.json").exists() and not (stage / "result.json").exists():
        (stage / "result.previous.json").rename(stage / "result.json")
    stage.rename(dest)                                  # the archive appears complete, in one step
    return dest


#: written when a leg starts and removed when it has written its result or its error: a leg that
#: holds only this file was interrupted (the process was killed, the machine stopped, Ctrl-C)
STARTED_FILE = "started.json"


def _write_json(path: Path, data: dict) -> None:
    """Write a file in one step, so that a process that dies while writing leaves no half of it."""
    publish_text(path, jsonio.dumps(data, indent=1))


def _read_json(path: Path) -> dict | None:
    """A record as a dict, or None for one that is not there or cannot be read: damaged JSON and bytes that are no
    UTF-8 alike (review of 32bf6ba: a UnicodeDecodeError of one damaged result stopped every job of the run)."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_json_if_absent(path: Path, data: dict) -> bool:
    """Write a record in one step where there is none; False, and nothing changed, where there is one
    (:func:`cufep.files.publish_new`; review of 32bf6ba: the error a process left, not seen for a moment, was
    replaced with 'ended without a result')."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return publish_new(path, jsonio.dumps(data, indent=1))


def _leg_identity(leg_dir: Path, job=None) -> dict:
    """What a leg is of, its leg and its repeat: those of its job (:meth:`cufep.engine.jobs.Job.identity`), else
    those of a leg directory ``<ligand>/repeat_<n>/<leg>`` of the ABFE."""
    if job is not None:
        return job.identity()
    repeat = leg_dir.parent.name.removeprefix("repeat_")
    return {"ligand": leg_dir.parent.parent.name, "leg": leg_dir.name, "repeat": int(repeat) if repeat.isdigit() else 0}


def begin_leg(leg_dir: Path, job=None, start_id: str | None = None) -> None:
    """Called before a leg runs (again): from here on it has a result only if this run finishes.

    The result the leg had is kept as ``result.previous.json``: what it gave before this run,
    for instance at 10 ns when it is continued to 20 ns. It is a record and is never used for
    a binding free energy: if this run fails, the leg counts as failed. A marker says that the
    leg has started; it goes when the leg has written its result or its error.
    """
    import uuid

    # the record at the root of the directory is read and checked first, in the process of the run (which alone writes
    # it), before anything of the leg is touched: one that cannot be read stops the run (RootRecordError), and is never
    # a failure of this leg (review of 3a6c3ed: the start was recorded as failed after its result had been set aside)
    in_the_run = getattr(job, "control", None) is None or getattr(job, "inline", False)
    root = output_root_of(leg_dir) if in_the_run and len(Path(leg_dir).parents) >= 3 else None
    # (the record as it was read and checked here is the one its key is removed from: never read again after the
    # earlier result is set aside; review of a75d8a3: a read that failed then left the leg without its records)
    root_legs = read_root_exclusions(root) if root is not None else {}
    key = Path(leg_dir).relative_to(root).as_posix() if root is not None else None
    # every operation of a start is tried as every record is, each once at this level (review of 4b61933: the making
    # of the directory and the removal of the record of an earlier failure were not, and one fault in them ended a leg
    # that was to start again)
    tried(lambda: leg_dir.mkdir(parents=True, exist_ok=True), "the making of the directory of the leg",
          lambda line: None)
    result = leg_dir / "result.json"

    def set_aside() -> None:
        try:
            result.replace(leg_dir / "result.previous.json")
        except FileNotFoundError:
            # none, or one not seen for a moment: only none goes on (review of 4bdb3df: a result not seen once was
            # left, and the run wrote over it or, failing, deleted it)
            if _confirmed_look(result)[0] != "absent":
                raise OSError(f"{result} is there and could not be set aside") from None

    # tried as every record is; a result that cannot be set aside keeps the leg from starting, and stays (the start
    # that fails is recorded with the result where it is: the scheduler, run_safely)
    tried(set_aside, f"the setting aside of {result}", lambda line: None)
    tried(lambda: (leg_dir / "error.json").unlink(missing_ok=True), "the removal of the error", lambda line: None)
    # the records of a failure before go with the earlier result: set aside above, or this raised and they stay; the
    # one at the root of the directory too, in the process of the run, which alone writes it (review of 537b7a5)
    for record in failure_records(leg_dir):
        _remove(record)
    if key is not None and key in root_legs:        # (its key alone, once the earlier result is set aside)
        del root_legs[key]
        tried(lambda: _write_json(root / ROOT_EXCLUSIONS, {"legs": root_legs}), f"the write of {ROOT_EXCLUSIONS}",
              lambda line: None)
    # the id of this start: the error and the record of a failure it writes name it, so that the end of its job is
    # never read from those of a start before (review of d78e2a8). One id for one start: the scheduler gives it as it
    # begins the leg, and the job process it starts, which begins the leg again, keeps it (``start_id``; review of
    # 180eaec: the job process gave another, and its error of a fault was taken for one of a start before)
    start_id = start_id or uuid.uuid4().hex
    if job is not None:
        job.start_id = start_id
    marker = dict(_leg_identity(leg_dir, job), started=time.strftime("%Y-%m-%d %H:%M:%S"), start_id=start_id)
    tried(lambda: _write_json(leg_dir / STARTED_FILE, marker), "the write of the marker of the start",
          lambda line: None)


def write_leg_result(leg_dir: Path, result: dict) -> None:
    """The result of a leg that has finished. The record of a failure of the leg (:func:`failure_record`) goes
    once the result is written: the leg is finished again. A record that cannot be removed is raised, and the leg
    ends with that error: it is never taken as finished while its record says it failed."""
    # the result names the start it is of (the marker of the start, begin_leg): a result of another start does not
    # count while a start is in its directory (leg_state; review of 180eaec: an earlier result left by a start that
    # did not see it was taken as finished)
    state, started = _confirmed_look(leg_dir / STARTED_FILE)
    start_id = (started or {}).get("start_id") if state == "read" else None
    tried(lambda: _write_json(leg_dir / "result.json", dict(result, start_id=start_id) if start_id else result),
          "the write of the result", lambda line: None)       # (as every record: an independent review of 499b243)
    _unlink_as_it_can(leg_dir / STARTED_FILE)   # (the result names this start: the marker left is no failure)
    for record in failure_records(leg_dir):     # (each tried there: one level of attempts)
        _remove(record)


def presence(path: Path) -> tuple[str, str | None]:
    """Whether a file or a directory is there, looked at as every record is read (:func:`_confirmed_look`):
    ``("there", None)``; ``("absent", None)`` only where READ_ATTEMPTS looks find nothing; ``("unknown", why)`` where
    no look in READ_ATTEMPTS attempts a second apart could tell (an I/O error, a path through a file, no permission).
    A reader that counts or decides by it stops where it cannot tell and says why (review of 4b61933: a path through
    a file, taken as there, made the count of the repeats of a ligand go on for ever)."""
    absent, failed, why = 0, 0, None
    while True:
        try:
            Path(path).stat()
            return "there", None
        except FileNotFoundError:
            absent += 1
            if absent >= READ_ATTEMPTS:
                return "absent", None
        except OSError as exc:
            failed, why = failed + 1, f"{type(exc).__name__}: {exc}"
            if failed >= READ_ATTEMPTS:
                return "unknown", why
            time.sleep(1.0)


def is_there(path: Path) -> bool:
    """Whether a file or a directory is there (:func:`presence`): not there only where READ_ATTEMPTS looks find
    nothing; one that cannot be looked at in any attempt is taken as there, and its reader says what it finds (review
    of 499b243: a single look that missed a directory or a restraint left a leg or a repeat out without a word)."""
    return presence(path)[0] != "absent"


def atom_count(value) -> int | None:
    """A number of atoms as a record gives it: a positive whole number (an int, or a text or a float of one); None
    where it is not one (not known: review of 14d4095, a text of a number made the share of the GPUs raise)."""
    if isinstance(value, bool):
        return None
    try:
        number = int(str(value).strip()) if isinstance(value, str) else int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if number > 0 and (not isinstance(value, float) or value == number) else None


def prepared_record(lig_dir: Path) -> dict:
    """``prep/prep.json`` of a ligand, read as every record is (:func:`_confirmed_look`); one that cannot be read in
    READ_ATTEMPTS attempts raises WorkflowError, before any job of the run starts."""
    path = Path(lig_dir) / "prep" / "prep.json"
    state, data = _confirmed_look(path)
    if state != "read":
        raise WorkflowError(f"{path} could not be read ({state}) in {READ_ATTEMPTS} attempts")
    return data


def as_diagnostic(action, what: str, log=print):
    """``action()``, a record of where the time went or of how a run went, which decides nothing: one that fails is
    told to ``log`` and returns None, and never fails a run (the test policy; review of 499b243: a timing that could
    not be written or read lost the result of a leg, and stopped a set)."""
    try:
        return action()
    except Exception as exc:  # noqa: BLE001
        try:
            log(f"{what}: not made ({type(exc).__name__}: {exc})")
        except Exception:  # noqa: BLE001
            pass
        return None


def _confirmed_look(path: Path) -> tuple[str, dict | None]:
    """A record read as :func:`leg_state` reads each: directly; a read that fails tried again a second apart; and
    not there only where READ_ATTEMPTS looks in all find no file (one look that does not see it is not its
    absence: reviews of d78e2a8 to 180eaec)."""
    absent, failed = 0, 0
    while True:
        state, data = _look_at(path)
        if state == "read":
            return state, data
        if state == "absent":
            absent += 1
            if absent >= READ_ATTEMPTS:
                return state, None
            continue
        failed += 1
        if failed >= READ_ATTEMPTS:
            return state, None
        time.sleep(1.0)


def _remove(path: Path) -> None:
    """Remove a record and see that it is gone, as every record is handled: an unlink that fails, or that leaves the
    file there (one that reported no file while it was there), is tried again a second apart, READ_ATTEMPTS times in
    all; it is gone only where READ_ATTEMPTS looks find no file (:func:`_confirmed_look`). Raises OSError where it is
    still there after the last attempt (review of 4b61933: one failed unlink of the record of an earlier failure
    kept a leg from starting again)."""
    def once() -> None:
        path.unlink(missing_ok=True)
        if _confirmed_look(path)[0] != "absent":
            raise OSError(f"{path} is still there after it was removed")

    tried(once, f"the removal of {path.name}", lambda line: None)


def failure_record(leg_dir: Path) -> Path:
    """The record that a leg failed, beside its directory (``repeat_<n>/<leg>.excluded.json``): written with its
    error (:func:`write_leg_error`), also where the directory of the leg cannot be written, and read first by
    :func:`leg_state`, whatever else the directory holds; it goes with a new result of the leg
    (:func:`write_leg_result`) or a new start of it (:func:`begin_leg`). It is a copy of the error of the leg (with
    the id of its start and ``new_process``); the records of the left-out legs of the versions 5448010 to cba59d4,
    of the same name, are read as records of a failure (reviews of 498d0eb and d78e2a8)."""
    return Path(leg_dir).with_name(Path(leg_dir).name + ".excluded.json")


#: the record, at the root of an output directory, of the failures of legs that no record under the directory of their
#: ligand or edge could hold: written by the process of a run (under the lock of the directory), read by
#: :func:`leg_state` as the records of a failure are, and a leg leaves it when a run ends it well (review of 14d4095:
#: with every record under the directory of a ligand refused, a later analysis combined the earlier result again)
ROOT_EXCLUSIONS = "excluded_legs.json"


class RootRecordError(WorkflowError):
    """The record at the root of an output directory cannot be read, or is no record of failures: it stops the
    command or the run, before anything more is set aside, combined or written, and is never a failure of one leg
    (reviews of 7d6831a, d32b816 and 3a6c3ed)."""


def output_root_of(leg_dir: Path) -> Path:
    """The one output directory a leg directory is in: ``<root>/edges/<a>~<b>/repeat_<n>/<leg>`` of `cufep rbfe run`
    (the directory of an edge is the only one named with "~": that of a ligand has safe characters only,
    :func:`safe_name`), else ``<root>/<ligand>/repeat_<n>/<leg>`` of `cufep run`. The record at the root is read and
    written there alone, never in the directory above it (review of 7d6831a: both layouts were looked at, and the
    record of the directory above, outside the lock of the run, was read and written)."""
    leg_dir = Path(leg_dir)
    if len(leg_dir.parents) > 3 and leg_dir.parents[2].name == "edges" and "~" in leg_dir.parents[1].name:
        return leg_dir.parents[3]
    return leg_dir.parents[2]


def read_root_exclusions(root: Path) -> dict[str, dict]:
    """The record at the root of an output directory (:data:`ROOT_EXCLUSIONS`), read as every record and checked: {}
    only where it is not there in READ_ATTEMPTS looks. One that cannot be read, or that is no record of failures
    (``legs``: a mapping of the path of each leg to its error, a mapping with a text ``error``), raises WorkflowError,
    before anything is set aside or combined (review of 7d6831a: a damaged record dropped every leg, or none, from the
    tables, and one of another shape stopped a start)."""
    path = Path(root) / ROOT_EXCLUSIONS
    state, data = _confirmed_look(path)
    if state == "absent":
        return {}
    legs = data.get("legs") if state == "read" else None
    if not isinstance(legs, dict) or not all(
            isinstance(key, str) and isinstance(entry, dict) and isinstance(entry.get("error"), str)
            and entry["error"].strip() for key, entry in legs.items()):
        raise RootRecordError(f"{path} cannot be read, or is no record of the failures of legs: the legs it records "
                            "would be combined from what their directories hold. Put it back as it was, or run those "
                            "legs again")
    return dict(legs)


def _root_exclusion(leg_dir: Path, strict: bool = False) -> tuple[str, dict | None]:
    """The failure of ``leg_dir`` in the record at the root of its output directory (:func:`read_root_exclusions`):
    ("read", the error), ("absent", None), or ("unreadable", None) for a record that cannot be read or checked
    (``strict``: RootRecordError instead)."""
    leg_dir = Path(leg_dir)
    if len(leg_dir.parents) < 3:
        return "absent", None
    root = output_root_of(leg_dir)
    try:
        entry = read_root_exclusions(root).get(leg_dir.relative_to(root).as_posix())
    except RootRecordError:
        if strict:
            raise
        return "unreadable", None
    return ("read", entry) if entry is not None else ("absent", None)


def record_exclusions_at_root(out_dir: Path, failed: dict, ended_well, log=print) -> None:
    """The record at the root of ``out_dir`` (:data:`ROOT_EXCLUSIONS`): the legs whose failure no record of their own
    holds are added (``failed``: leg directory -> error), the legs a run has ended well are removed (``ended_well``);
    written where it changes, tried as every record. One that cannot be read, checked or written raises (the run makes
    no table without it)."""
    log = never_raising(log)
    path = Path(out_dir) / ROOT_EXCLUSIONS
    legs = read_root_exclusions(out_dir)
    before = dict(legs)
    for leg_dir in ended_well:
        legs.pop(Path(leg_dir).relative_to(out_dir).as_posix(), None)
    for leg_dir, err in failed.items():
        entry = {k: v for k, v in dict(err).items() if k != "traceback"}
        entry["error"] = str(entry.get("error") or "").strip() or "the leg failed"
        legs[Path(leg_dir).relative_to(out_dir).as_posix()] = entry
    if legs != before:
        tried(lambda: _write_json(path, {"legs": legs}), f"the write of {ROOT_EXCLUSIONS}", log)


def without_records(batches) -> dict:
    """The legs of the batches of a run (``batches``: (jobs, their results)) that failed with no record of the failure
    written (``not_written``): leg directory -> error, for the record at the root
    (:func:`record_exclusions_at_root`)."""
    return {Path(job.leg_dir): result for jobs, results in batches for job, result in zip(jobs, results)
            if "error" in result and result.get("not_written")}


def ended_well(batches) -> list[Path]:
    """The legs of the batches of a run that ended with a result: they leave the record at the root."""
    return [Path(job.leg_dir) for jobs, results in batches for job, result in zip(jobs, results)
            if "error" not in result]


def split_at_a_stop(exc, batch) -> tuple[tuple[list, list], list]:
    """What the scheduler decided of the jobs of ``batch`` before the record at the root stopped it (``settled`` of the
    RootRecordError, :mod:`cufep.scheduler`), as a batch that returned ((jobs, results)), and the jobs of it it did not
    decide (the batch being run, for :func:`units_a_stop_leaves_mixed`; review of f73730c)."""
    settled = [(job, result) for job, result in (getattr(exc, "settled", None) or [])
               if any(job is b for b in batch)]
    done = [job for job, _result in settled]
    return (done, [result for _job, result in settled]), [job for job in batch if not any(job is d for d in done)]


def settled_with(exc: BaseException, pairs) -> None:
    """``exc`` carries what was decided of the jobs before it stopped their run, (job, result) pairs
    (:func:`split_at_a_stop`): the record at the root, an interrupt, a failure of the scheduler. The first decision
    stands; an exception that takes no attribute carries nothing, and its jobs are read from the records of their
    start."""
    if getattr(exc, "settled", None) is None:
        try:
            exc.settled = list(pairs)
        except (AttributeError, TypeError):
            pass


#: why a run of its own keeps a unit not run that it began to change and did not settle: written ahead of its first
#: job with the legs of the unit it is to change, and taken out as it settles them (review of 97b74b9: with the record
#: at the root unreadable and this record unwritable as the run stopped, the legs of two runs were combined); what a
#: run stopped in between leaves keeps the legs it did not settle, which a later run that settles them takes out
#: (review of 098f16a)
RUN_NOT_ENDED = "its run began and did not end (the run was stopped)"


class NotRunRecord:
    """The record of the units not run of an output directory (:data:`NOT_RUN_FILE`) as the process that holds the lock
    of the directory keeps it: read once under the lock, then written whole from what that process knows and never read
    again to decide what to write (review of 098f16a: a read that gave an earlier copy as a run took its units out kept
    units that had run, or lost those left out before). ``units``: unit -> why it gives no free energy; ``legs``: of a
    unit that a run of its own began to change and did not settle, the (repeat, leg) it did not settle; its other legs
    keep what they have. A unit without them is left out as a whole."""

    def __init__(self, units=None, legs=None) -> None:
        self.units = {str(unit): str(why) for unit, why in (units or {}).items()}
        self.legs = {str(unit): {(int(r), str(leg)) for r, leg in these}
                     for unit, these in (legs or {}).items() if these and str(unit) in self.units}

    @classmethod
    def read(cls, out_dir: Path, summary: dict | None = None) -> NotRunRecord:
        return cls(*read_not_run_record(out_dir, summary))

    def copy(self) -> NotRunRecord:
        return NotRunRecord(self.units, self.legs)

    def __eq__(self, other) -> bool:
        return isinstance(other, NotRunRecord) and (self.units, self.legs) == (other.units, other.legs)

    def write(self, out_dir: Path, log=print) -> None:
        """Written whole, tried as every record; one that cannot be written raises."""
        data: dict = {"units": dict(self.units)}
        legs = {unit: sorted([r, leg] for r, leg in these) for unit, these in self.legs.items() if unit in self.units}
        if legs:
            data["legs"] = legs
        tried(lambda: _write_json(Path(out_dir) / NOT_RUN_FILE, data), f"the write of {NOT_RUN_FILE}",
              never_raising(log))

    def ahead(self, planned) -> NotRunRecord:
        """The record a run of its own writes ahead of its first job: each unit it is to change (``planned``: (unit,
        repeat, leg)) kept not run with the legs it is to change, added to those a stopped run left; one left out as a
        whole before keeps its reason, and is settled as the run ends."""
        out = self.copy()
        for unit, repeat, leg in planned:
            unit = str(unit)
            if unit in out.units and unit not in out.legs:
                continue
            out.units.setdefault(unit, RUN_NOT_ENDED)
            out.legs.setdefault(unit, set()).add((int(repeat), str(leg)))
        return out

    def after(self, planned, batches, current=(), recorded=(), kept=None, released=(),
              at_root: bool = False) -> NotRunRecord:
        """The record as a run of its own leaves it, from the record as it read it under its lock (this one): a unit it
        began to change (a job of it begun: ``start_id``) keeps the legs it was to change (``planned``, and those a run
        stopped before left) that neither a batch that returned (``batches``: (jobs, results)) nor a record of the run
        (``recorded``: legs recorded not run beside them) settled, the batch being run (``current``) settling nothing,
        and leaves the record where none is left; a unit none of whose legs began keeps what it had (review of 098f16a:
        a run stopped before them, or after a unit had ended, kept units it had not changed or had settled out); a unit
        with a failure no record holds (``not_written``; settled where the record at the root holds it, ``at_root``),
        and each of ``kept``, is kept as a whole; a unit left out as a whole before is taken out where it is in
        ``released`` (its legs this run did not run are kept out beside them) and else keeps its reason."""
        out = self.copy()
        begun = {str(job.name) for job in current if getattr(job, "start_id", None)}
        settled: set[tuple[str, int, str]] = {(str(u), int(r), str(leg)) for u, r, leg in recorded}
        whole: dict[str, str] = {}
        for jobs, results in batches:
            for job, result in zip(jobs, results):
                if result.get("not_begun"):
                    continue                    # (never begun: its leg holds what it held before the run)
                begun.add(str(job.name))        # (a batch that returned, or a job read as it ended: it began)
                if "error" in result and result.get("not_written") and not at_root:
                    whole[str(job.name)] = f"a failure of one of its legs could not be recorded: {result.get('error')}"
                else:
                    settled.add((str(job.name), int(job.repeat), str(job.leg)))
        to_change: dict[str, set[tuple[int, str]]] = {}
        for unit, repeat, leg in planned:
            to_change.setdefault(str(unit), set()).add((int(repeat), str(leg)))
        for unit, legs in to_change.items():
            if unit in self.units and unit not in self.legs:
                if unit in released:
                    out.units.pop(unit, None)
                continue
            if unit not in begun:
                continue
            left = (self.legs.get(unit, set()) | legs) - {(r, leg) for u, r, leg in settled if u == unit}
            if left:
                out.units[unit] = self.units.get(unit, RUN_NOT_ENDED)
                out.legs[unit] = left
            else:
                out.units.pop(unit, None)
                out.legs.pop(unit, None)
        for unit, why in {**whole, **(kept or {})}.items():
            out.units[str(unit)] = str(why)[:300]
            out.legs.pop(str(unit), None)
        return out


class EndsOnASignal:
    """SIGTERM and SIGHUP end a run of its own as Ctrl-C does (SystemExit, 128 + the signal), from its start to its last
    record, so that what it leaves is settled as at every stop (:meth:`NotRunRecord.after`); the handlers before are
    put back as it ends (reviews of 97b74b9 and 098f16a: a SIGTERM after one leg left every unit of the run not run,
    those it had not touched and those it had ended among them). In the main thread only; the scheduler sets its own
    while its job processes run, and puts this one back."""

    def __enter__(self) -> EndsOnASignal:
        import signal
        import threading

        self.previous: dict = {}
        if threading.current_thread() is threading.main_thread():
            def stop(signum, frame):            # noqa: ARG001
                raise SystemExit(128 + signum)

            for sig in (signal.SIGTERM, signal.SIGHUP):
                self.previous[sig] = signal.signal(sig, stop)
        return self

    def __exit__(self, *exc) -> None:
        import signal

        for sig, handler in self.previous.items():
            signal.signal(sig, handler)


def units_a_stop_leaves_mixed(planned, batches, current=(), recorded=()) -> dict[str, str]:
    """The units (ligands, edges) that a stop of a run keeps not run (unit -> why), the record as the run found it set
    aside: each it began to change and did not settle, and each with a failure no record holds
    (:meth:`NotRunRecord.after`; reviews of a75d8a3 and f73730c). A unit none of whose legs began keeps what it has."""
    return NotRunRecord().after(planned, batches, current, recorded).units


def begin_not_run_record(out_dir: Path, before: NotRunRecord, ahead: NotRunRecord, log=print) -> None:
    """The record a run of its own writes ahead of its first job (:meth:`NotRunRecord.ahead`). A write that fails or is
    interrupted, also after the file was put in place, leaves the record as the run read it under its lock (``before``),
    written back, and the run stops before any leg changes: no unit is left out by a run that ran nothing (review of
    098f16a: three failed writes, or an interrupt, kept every unit of the run out). Where that cannot be written back
    either, the record may hold the units of the run, and that is said."""
    log = never_raising(log)
    try:
        ahead.write(out_dir, log)
    except BaseException:
        try:
            before.write(out_dir, log)
        except BaseException as again:
            log(f"the record of the units not run could not be written back as it was ({type(again).__name__}: "
                f"{again}): it may hold the units of this run as not run, which a run of them takes out")
        raise


def keep_record_of_units(out_dir: Path, record: NotRunRecord, log=print) -> NotRunRecord:
    """The record as a run, or a set, leaves it (``record``: what the process that holds the lock knows), written whole;
    an interruption as it is written writes it all the same before it goes on: one rule for the release of a set and of
    a run of its own (an independent review of 7963da0; reviews of 97b74b9 and 098f16a: an interruption as a run took
    out what it had ended left it not run, and a read of an earlier copy decided what was written)."""
    try:
        record.write(out_dir, log)
    except BaseException:
        record.write(out_dir, log)
        raise
    return record


def failure_records(leg_dir: Path) -> tuple[Path, Path]:
    """The copies of the error of a leg outside its directory: beside it (:func:`failure_record`), and one directory
    higher, in the directory of its ligand or edge (``repeat_<n>.<leg>.excluded.json``). Each is written with the
    error, read first by :func:`leg_state` and removed with the other by a new start or a new result of the leg; one
    stands for the failure of the leg where the others cannot be written (review of 4b61933: with the error and the
    copy beside the leg refused, the failure lived in the memory of the run alone, and a later analysis combined the
    earlier result of the leg again)."""
    leg_dir = Path(leg_dir)
    return failure_record(leg_dir), leg_dir.parent.with_name(f"{leg_dir.parent.name}.{leg_dir.name}.excluded.json")


def write_leg_error(leg_dir: Path, message: str, job=None, trace: str | None = None, exc=None,
                    keep_result: bool = False, drop_result: bool = True, only_if_absent: bool = False) -> dict:
    """Record that a leg has failed; returns what was written to ``error.json``. With the exception ``exc``, the
    record says whether the leg is started again in a new process (``new_process``): where the error calls for it
    (:func:`cufep.backends.base.starts_the_leg_again`, decided from the exception and those it was raised from), a
    scheduler runs the leg (``job.control``) and the leg has starts left (``cufep.scheduler.JOB_ATTEMPTS``). The
    scheduler starts it again exactly then, and a leg that waits for this one (the complex leg of an edge for the
    windows of its solvent leg) waits on while it says so: true is a leg that goes on, false a failure for good
    (review of 7da8871). Where it is false, ``not_started_again`` says which of the three it was, decided here
    (review of 2f195c1: a leg at its last start was recorded as one whose error does not call for it). A
    ``result.json`` that is there and could not be read is kept as ``result.unreadable.json`` (``keep_result``),
    not deleted (review of 2f195c1); without ``drop_result`` a ``result.json`` is left where it is (one that was
    never read: review of 7703a82)."""
    from cufep.backends.base import starts_the_leg_again

    # nothing that may fail before the two records stops them (an independent review of 4bdb3df: one failed unlink of
    # the result left neither, and the leg was not started again); what failed of it is said in the record
    not_done: dict[str, str] = {}
    try:
        leg_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        not_done["mkdir"] = str(error)[:300]
    err = dict(_leg_identity(leg_dir, job), error=message)
    if getattr(job, "start_id", None):
        err["start_id"] = job.start_id                  # the start this error is of (begin_leg)
    if exc is not None:
        from cufep.scheduler import JOB_ATTEMPTS

        scheduled = job is not None and getattr(job, "control", None) is not None and not getattr(job, "inline", False)
        starts_left = len(getattr(job, "recoveries", None) or []) < JOB_ATTEMPTS - 1
        if not starts_the_leg_again(exc):
            why = "its error does not call for a new process"
        elif not scheduled:
            why = "no scheduler runs the leg"
        elif not starts_left:
            why = "no start of the leg is left"
        else:
            why = None
        err["new_process"] = why is None
        if why is not None:
            err["not_started_again"] = why
    if trace:
        err["traceback"] = trace
    before = _read_json(leg_dir / "result.previous.json")
    if before is not None:
        err["previous_result"] = {"file": "result.previous.json", "production_ns": before.get("production_ns"),
                                  "delta_g_decouple_kJ_mol": before.get("delta_g_decouple")}
    if keep_result:
        try:
            (leg_dir / "result.json").replace(leg_dir / "result.unreadable.json")
        except FileNotFoundError:
            pass                                       # (moved by an attempt before, or not there)
        except OSError as error:
            not_done["result.json kept aside"] = str(error)[:300]
        if _look_at(leg_dir / "result.unreadable.json")[0] != "absent":
            err["result_kept_as"] = "result.unreadable.json"
    if drop_result:
        # no result of a run that failed: one of this start (it wrote its result and then failed) goes; one of another
        # start is never removed here (review of 4bdb3df: a result of a start before was deleted)
        mine = getattr(job, "start_id", None)
        state, there = _look_at(leg_dir / "result.json")
        if state == "read" and (mine is None or there.get("start_id") == mine):
            try:
                (leg_dir / "result.json").unlink(missing_ok=True)
            except OSError as error:
                not_done["result.json removed"] = str(error)[:300]   # (the records below say the leg failed)
        elif state != "absent":
            not_done["result.json removed"] = "not of this start, or not read: left where it is"
    if not_done:
        err["not_done"] = not_done
    # both records of the failure: the error in the directory of the leg and its copy beside it, which holds where the
    # directory cannot be written (review of 498d0eb). Each write is tried READ_ATTEMPTS times a second apart; one
    # that still fails is said in what is returned, and the other stands for it; only where neither could be written
    # is the failure raised (reviews of d78e2a8 and 180eaec: a record that could not be written stopped the legs
    # after it on the CPU; one write of the error that failed once was not tried again)
    not_written: dict[str, str] = {}
    quiet = lambda line: None                          # noqa: E731  (what failed is in the record returned)
    if only_if_absent:
        try:
            created = tried(lambda: _write_json_if_absent(leg_dir / "error.json", err), "the write of the error",
                            quiet)
        except OSError as error:
            created, not_written["error.json"] = True, str(error)[:300]
        if not created:
            # an error the process wrote is there: it is the record of the leg, and its copy is the process's own
            there = _read_json(leg_dir / "error.json")
            _unlink_as_it_can(leg_dir / STARTED_FILE)
            return dict(_leg_identity(leg_dir, job), **there) if there is not None else \
                dict(err, error=f"{message}; an error.json is there and could not be read")
    else:
        try:
            tried(lambda: _write_json(leg_dir / "error.json", err), "the write of the error", quiet)
        except OSError as error:
            not_written["error.json"] = str(error)[:300]
    for record in failure_records(leg_dir):
        try:
            tried(lambda record=record: _write_json(record, err), "the write of a copy of the error", quiet)
        except OSError as error:
            not_written[record.name] = str(error)[:300]
    if len(not_written) == 1 + len(failure_records(leg_dir)):
        raise OSError(f"no record of the failure of {leg_dir} could be written ({not_written})")
    if not_written:
        err = dict(err, records_not_written=not_written)
    _unlink_as_it_can(leg_dir / STARTED_FILE)
    return err


def _unlink_as_it_can(path: Path) -> None:
    """Remove a marker that the records of a leg make needless (the start of a leg that ended): one that cannot be
    removed is no failure, the records saying how the leg ended (leg_state)."""
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


def leg_state(leg_dir: Path, expect_record: bool = False, root: bool = True) -> tuple[str, dict | None]:
    """What a leg directory holds: ("finished", result), ("failed", error) or ("missing", None). The one reader of
    the state of a leg: the end of its job (:func:`record_ended_job`), the combinations of ABFE and RBFE, the digests
    of a stored result, the analysis again of a stored result, the figures and the checks before a run all read it
    here (review of cba59d4: readers with rules of their own gave other states of one directory).

    Its records are read directly, not looked for first: ``result.json``, ``error.json`` and the records of a failure
    outside the directory (:func:`failure_records`). What is read of each is kept; one that is there and cannot be read
    (an I/O error, damaged JSON, bytes that are no UTF-8) is read again, :data:`READ_ATTEMPTS` times in all a second
    apart, and so are all, at the end of a job (``expect_record``), while none could be read. Each counts as it was
    last seen: read, not there, or there and not read; a read that failed and a later one that found no file is a
    file not there (review of d78e2a8: one failed read of a record that was not there failed a leg that had ended
    well). A record of a failure that is not seen where a result is is looked for again: its absence would let the
    result count (review of d78e2a8: a record not seen once gave the result of an earlier run).

    The record of a failure comes first: the leg failed, whatever its directory holds, until a new start of the leg
    or a new result removes it; the error of the leg is its full record, and the copy stands for it where it cannot
    be read. Without a record, of a result and an error the later counts (directories of earlier versions). A record
    there that cannot be read is a failed leg that says so (``unreadable``). A leg that has started and written
    nothing was interrupted and is "failed"."""
    leg_dir = Path(leg_dir)
    beside, higher = failure_records(leg_dir)
    files = {"result": leg_dir / "result.json", "error": leg_dir / "error.json", "record": beside,
             "record_higher": higher, "started": leg_dir / STARTED_FILE}
    records = ("record", "record_higher")            # the copies of the error outside the directory of the leg
    ending = ("result", "error", *records)
    read: dict[str, dict | None] = dict.fromkeys(files)
    last = dict.fromkeys(files, "absent")
    for key, path in files.items():
        # each read as every record is read (_confirmed_look): a file not seen once is no absence, and a read that
        # failed once is no file that cannot be read (reviews of d78e2a8 to 180eaec: one look gave a finished repeat as
        # missing, and a damaged record as one not there)
        last[key], read[key] = _confirmed_look(path)
    if expect_record and not any(read[key] is not None for key in ending):
        for _attempt in range(READ_ATTEMPTS - 1):       # a job that has just ended: its record may come late
            time.sleep(1.0)
            for key in ending:
                if read[key] is None:
                    last[key], read[key] = _confirmed_look(files[key])
            if any(read[key] is not None for key in ending):
                break
    # a result of another start than the one in the directory (a start that did not set it aside, and was stopped)
    # does not count (begin_leg, write_leg_result; review of 180eaec)
    start_id = (read["started"] or {}).get("start_id")
    if read["result"] is not None and start_id is not None and read["result"].get("start_id") != start_id:
        read["result"], last["result"] = None, "of another start"
    identity = _leg_identity(leg_dir)

    def cannot_be_read(name: str) -> dict:
        return dict(identity, error=f"{name} of this leg could not be read in {READ_ATTEMPTS} attempts",
                    unreadable=name)

    there = [key for key in records if read[key] is not None or last[key] == "unreadable"]
    # the record at the root of the output directory, of a failure no record under the ligand or edge could hold. A
    # record there that cannot be read, or is no record of failures, stops the reader (WorkflowError), never a leg
    # taken as failed (review of d32b816: every edge lost its ddG to one record not read); the end of a job reads the
    # records of its own start alone (``root``: False; review of d32b816: a finished leg was failed when the record
    # at the root could not be read)
    at_root, rooted = _root_exclusion(leg_dir) if root else ("absent", None)
    if at_root == "unreadable":
        raise RootRecordError(f"{output_root_of(leg_dir) / ROOT_EXCLUSIONS} cannot be read, or is no record of the "
                            "failures of legs: the legs it records would be combined from what their directories hold")
    if there or at_root != "absent":
        if read["error"] is not None:
            return "failed", read["error"]
        for copy in [read[key] for key in there if read[key] is not None] + [rooted or None]:
            if copy is not None:
                copy = {k: v for k, v in copy.items() if k != "result_sha256"}
                return "failed", dict(identity, **{**copy, "error": copy.get("error") or "the leg failed"},
                                      failed_by_record=True)
        return "failed", dict(cannot_be_read(files[there[0]].name if there else ROOT_EXCLUSIONS),
                              failed_by_record=True)
    result, error = read["result"], read["error"]
    if result is not None and error is not None:
        # both: the later counts, an error of the start of the result coming after it; of the same time, or of times
        # that cannot be read, the leg is not taken as finished (review of 97b74b9: an earlier result its run could
        # not set aside, of the same time as the error, or whose time could not be read once, came back)
        same_start = error.get("start_id") is not None and error.get("start_id") == result.get("start_id")
        later = None if same_start else _later(files["result"], files["error"])
        if later == "result":
            return "finished", result
        if same_start or later == "error":
            return "failed", error
        return "failed", dict(error, error=f"{error.get('error') or 'the leg failed'} (its result.json is there too, "
                                           "of the same time, or of a time that could not be read: it is not taken "
                                           "as finished)")
    if result is not None:
        # an error that is there and was never read counts where the result is not the later of the two
        return ("failed", cannot_be_read("error.json")) \
            if last["error"] == "unreadable" and _later(files["result"], files["error"]) != "result" \
            else ("finished", result)
    if error is not None:                             # (a result there that was never read stays where it is)
        return "failed", error
    if last["error"] == "unreadable":
        return "failed", cannot_be_read("error.json")
    if last["result"] == "unreadable":
        return "failed", cannot_be_read("result.json")
    if read["started"] is not None or last["started"] == "unreadable":
        started = read["started"] or {}
        when = "" if not started.get("started") else f" (it had started at {started['started']})"
        return "failed", dict(identity, interrupted=True,
                              error=f"the run of this leg was interrupted before it wrote a result{when}")
    return "missing", None


def window_stage(lambda_windows: dict, k: int) -> tuple[str, float, float] | None:
    """Stage and the two lambda values of the pair of windows ``k`` and ``k + 1`` of a leg.

    ``lambda_windows`` maps the stages, in order, to their lambda values; the last window of a
    stage is the first of the next.
    """
    first = 0
    for stage, values in lambda_windows.items():
        if first <= k < first + len(values) - 1:
            return stage, float(values[k - first]), float(values[k - first + 1])
        first += len(values) - 1
    return None


def read_result(job: LegJob) -> dict:
    """The result of a finished job, or its error."""
    state, data = leg_state(job.leg_dir, root=False)        # (the end of a job: its own records)
    if data is not None:
        return dict(_leg_identity(job.leg_dir, job), **data) if state == "failed" else data
    return {**job.identity(), "error": "the job process ended without writing a result (killed?)"}


#: how often the record of a leg whose process has ended is read before it counts as unreadable, a second apart
#: (review of 2f195c1: one read that failed for a moment made a finished leg's result be deleted); and how often a
#: record of the scheduler is written before the write counts as failed (review of 16f5af5)
READ_ATTEMPTS = 3


def tried(action, what: str, log):
    """``action()``, tried :data:`READ_ATTEMPTS` times a second apart while it fails with an OSError; the last
    failure is raised. What it tells ``log`` never raises."""
    log = never_raising(log)
    for attempt in range(1, READ_ATTEMPTS + 1):
        try:
            return action()
        except OSError as exc:
            if attempt == READ_ATTEMPTS:
                raise
            log(f"{what} failed ({exc}); it is tried again in 1 s (attempt {attempt + 1} of {READ_ATTEMPTS})")
            time.sleep(1.0)
    raise AssertionError("the last attempt returns or raises")


def _look_at(path: Path) -> tuple[str, dict | None]:
    """A record of a leg read directly: ``("read", its dict)``, ``("absent", None)`` (no such file) or
    ``("unreadable", None)`` (there, and it could not be read or holds no record)."""
    try:
        text = path.read_text()
    except FileNotFoundError:
        return "absent", None
    except (OSError, ValueError):       # ValueError: bytes that are no UTF-8 (review of 32bf6ba)
        return "unreadable", None
    try:
        data = json.loads(text)
    except ValueError:
        return "unreadable", None
    return ("read", data) if isinstance(data, dict) else ("unreadable", None)


def _later(result: Path, error: Path) -> str | None:
    """Which of the result and the error of a leg was written later ("result" or "error"), by their times to the
    nanosecond, each read as every record (READ_ATTEMPTS attempts a second apart); None where they are of the same
    time or a time cannot be read (as :func:`leg_state` decides: then the leg is not taken as finished; review of
    97b74b9: a time that could not be read once, and two of the same second, gave the result)."""
    times = []
    for path in (result, error):
        for attempt in range(READ_ATTEMPTS):
            try:
                times.append(path.stat().st_mtime_ns)
                break
            except OSError:
                if attempt + 1 < READ_ATTEMPTS:
                    time.sleep(1.0)
        else:
            return None
    if times[0] == times[1]:
        return None
    return "result" if times[0] > times[1] else "error"


def record_ended_job(job: LegJob, exit_code: int | None, log=print, message: str | None = None) -> dict:
    """What a job process that has ended left behind, read once for the decision of the scheduler (review of
    a0b838d: a second read that failed made the scheduler skip a start the first read had called for), by the one
    reader of the state of a leg (:func:`leg_state`, expecting a record). If the process left neither a result nor an
    error, that it died is written to ``error.json`` (with its exit code), so that the files of the leg say the same
    as the scheduler that saw it; a result that could not be read in every attempt is kept as
    ``result.unreadable.json``, one that was never read is neither set aside nor deleted, and an error that is there
    is never written over (:func:`write_leg_error` with ``only_if_absent``). The write is tried :data:`READ_ATTEMPTS`
    times; one that fails is told to ``log`` and the error is returned as decided: it stops no other leg (review of
    2f195c1), and a leg that waits for this one asks the scheduler (:meth:`JobControl.leg_ended`). ``message``: what
    is written where nothing of this start is there (by default that its process ended without a result)."""
    log = never_raising(log)            # (no decision depends on a line of the log)
    state, data = leg_state(job.leg_dir, expect_record=True, root=False)    # (its own records: review of d32b816)
    if state == "finished":
        return data
    # an error, or its copy beside the leg, of this start (begin_leg gives it its id) is the end of this job; one of
    # a start before, or none, says that this process left nothing, which is written (review of d78e2a8: a copy of
    # the error of a fault was taken for one of a start before, and the leg was not started again)
    mine = getattr(job, "start_id", None)
    seen = data or {}
    # (a record there that could not be read in any attempt is returned as it is: what could not be read is never
    # written as a failure of the leg; review of 180eaec)
    of_this_start = mine is None or seen.get("start_id") == mine \
        or seen.get("unreadable") in ("error.json", *(record.name for record in failure_records(job.leg_dir)))
    if state == "failed" and of_this_start and not data.get("interrupted") \
            and data.get("unreadable") != "result.json":
        if not isinstance(data.get("error"), str) or not data["error"].strip():
            # an error that says nothing is said to be one (review of 4bdb3df: an error of null stopped every job)
            data = dict(data, error=f"error.json of this leg holds no error ({str(data.get('error'))[:200]})")
        return dict(_leg_identity(job.leg_dir, job), **data)
    # (an error read and of a start before is written over; one that was not seen is never: only_if_absent)
    stale = state == "failed" and not of_this_start and "start_id" in seen
    data = data or {}                   # nothing of this start (missing, interrupted, of a start before), or no result
    tag = getattr(job, "tag", job.leg_dir)
    if data.get("unreadable") == "result.json":
        message, keep = f"{data['error']}; it is kept as result.unreadable.json", True
    else:
        signal = "" if exit_code is None or exit_code >= 0 else f", killed by signal {-exit_code}"
        message, keep = message or f"the job process ended without a result (exit code {exit_code}{signal})", False
    try:
        # (each write tried READ_ATTEMPTS times there)
        return write_leg_error(job.leg_dir, message, job, keep_result=keep, drop_result=False, only_if_absent=not stale)
    except OSError as exc:
        log(f"{tag}: its error could not be written ({exc})")
        return dict(_leg_identity(job.leg_dir, job), error=message, not_written=str(exc)[:300])


#: the record of the units of a directory (ligands, edges) that a run was to run and did not: a set of compounds
#: whose file could not be read, whose preparation failed or whose run raised (cufep.benchmarks.configs)
NOT_RUN_FILE = "not_run.json"


class SetPlan(tuple):
    """``planned`` of the run of a compound of a set (:func:`cufep.run._run`, :func:`cufep.rbfe.run._run`): what the
    process of the set made once for all its compounds, and the record of the units not run as the set found it before
    it wrote in it (``left_out``, :func:`units_not_run`). A run takes out of that record, leg by leg, only the units
    left out before: one the set wrote there ahead of its run is not (review of a75d8a3: it was taken for one, and the
    other repeats of a compound that ran in full were kept out)."""

    left_out: dict[str, str]

    def __new__(cls, items, left_out: dict[str, str] | None = None):
        plan = super().__new__(cls, items)
        plan.left_out = dict(left_out or {})
        return plan


def left_out_by_the_set(planned) -> dict[str, str] | None:
    """The units of a directory left out before the run of a compound of a set, as the set found them
    (:class:`SetPlan`); None for a run of its own, which reads the record of the units not run as it finds it
    (:func:`units_not_run`) before it writes anything."""
    return dict(planned.left_out) if isinstance(planned, SetPlan) else None


def units_not_run(out_dir: Path, summary: dict | None = None) -> dict[str, str]:
    """The units of a directory that a run was to run and did not (:data:`NOT_RUN_FILE`), and why: those combinations
    give no free energy for, whatever their directories hold. Read as the records of a leg are (:func:`leg_state`):
    again while it is there and cannot be read, three times in all; one that cannot be read raises WorkflowError, and
    no table is made without it (review of d78e2a8: a read that failed once gave the ddG of an earlier run again).
    The record of the summary of a relative run of the versions ef80fd7 and d78e2a8 is read where there is none, as
    the reader read it (``summary``), or read as this record is (review of 180eaec: a second read of it that failed
    gave the ddG of an earlier run again)."""
    return read_not_run_record(out_dir, summary)[0]


def read_not_run_record(out_dir: Path, summary: dict | None = None) -> tuple[dict[str, str], dict[str, set]]:
    """:func:`units_not_run` with the legs a run of its own that was stopped did not settle (:class:`NotRunRecord`):
    ``(units, legs)``; legs that are no list of (repeat, leg) make the unit one left out as a whole."""
    path = Path(out_dir) / NOT_RUN_FILE
    # read as every record is (_confirmed_look; review of 4bdb3df: a failed read and then one look that did not see it
    # were taken for no record)
    state, data = _confirmed_look(path)
    if state == "read":
        units = data.get("units")
        if not isinstance(units, dict):
            raise WorkflowError(f"{path} is no record of the units that did not run")
        legs: dict[str, set] = {}
        for unit, these in (data.get("legs") if isinstance(data.get("legs"), dict) else {}).items():
            try:
                legs[str(unit)] = {(int(r), str(leg)) for r, leg in these}
            except (TypeError, ValueError):
                continue                        # (one that is no list of them: the unit is left out as a whole)
        return {str(unit): str(why) for unit, why in units.items()}, legs
    if state == "absent":
        if summary is None:
            # read as every record is; one that cannot be read is no record (the tables of the directory hold,
            # cufep.rbfe.run.read_summary)
            summary = _record_of_the_directory(Path(out_dir) / "summary.json")
        earlier = summary.get("not_run") if isinstance(summary, dict) else None
        return ({str(u): str(w) for u, w in earlier.items()} if isinstance(earlier, dict) else {}), {}
    raise WorkflowError(f"{path} cannot be read: the units it records as not run would be combined from what their "
                        "directories hold. Put the file back, or run them again")


def _record_of_the_directory(path: Path) -> dict | None:
    """A record of a run directory read as the records of a leg are (:func:`_confirmed_look`): again a second apart
    while it is there and cannot be read, not there only in three looks; None where it is not there or cannot be
    read."""
    state, data = _confirmed_look(path)
    return data if state == "read" else None


def record_units_not_run(out_dir: Path, ran, now: dict[str, str] | None, log=print, write: bool = True,
                         record: NotRunRecord | None = None, legs: dict | None = None) -> dict:
    """The units of a directory that did not run after this run: those of this run (``now``, each left out as a
    whole), and those the record holds of the runs before that this run did not run either (``ran``: the units this
    run was to run); a unit this run ran is no longer one (reviews of cba59d4 to d78e2a8: a run of other units dropped
    them, and their earlier free energies came back). ``record``: the record as the process that holds the lock knows
    it, updated in place and written whole without reading the file again (review of 098f16a); without it the file is
    read once. Written where it changes (``write``), always where a record is given; one that cannot be written raises,
    and the run makes no table without it."""
    log = never_raising(log)            # (no decision depends on a line of the log)
    known = record if record is not None else NotRunRecord.read(out_dir)
    before = known.copy()
    ran = {str(unit) for unit in (ran or [])}
    for unit in ran:
        known.units.pop(unit, None)
        known.legs.pop(unit, None)
    for unit, why in (now or {}).items():
        known.units[str(unit)] = str(why)
        # (with the legs a stopped run did not settle where they are given: ``legs``; else as a whole)
        these = (legs or {}).get(str(unit))
        if these:
            known.legs[str(unit)] = {(int(r), str(leg)) for r, leg in these}
        else:
            known.legs.pop(str(unit), None)
    if write and (record is not None or known != before):
        known.write(out_dir, log)
    return dict(known.units)


def error_for_good(job: LegJob, ended: dict, why: str, log=print) -> dict:
    """The error of a leg that the scheduler does not start again although the record it read (``ended``) says it
    would be (``new_process`` true; :mod:`cufep.scheduler`): written again from that record, with ``new_process``
    false and the reason, so that a leg that waits for this one (the complex leg of an edge) ends instead of waiting
    for a start that does not come (review of a0b838d). Nothing is read again, and a record that says false already
    is not written (review of 2f195c1: a read that failed replaced the error with 'could not be read'). The write is
    tried :data:`READ_ATTEMPTS` times; one that fails is told to ``log`` and returns the record as it was decided: it
    stops no other leg (review of 2f195c1: it stopped every job of the run), and the scheduler tells the end of the
    leg to the legs that wait for it (review of 16f5af5)."""
    log = never_raising(log)            # (no decision depends on a line of the log)
    err = dict(ended)
    if not err.get("new_process"):
        return err
    err["new_process"] = False
    err["not_started_again"] = why

    def both() -> None:
        # the error and its copies outside the leg say the same (failure_records)
        failed = None
        for path in (job.leg_dir / "error.json", *failure_records(job.leg_dir)):
            try:
                _write_json(path, err)
            except OSError as exc:
                failed = exc
        if failed is not None:
            raise failed

    try:
        tried(both, f"{getattr(job, 'tag', job.leg_dir)}: the write of its error", log)
    except OSError as exc:
        log(f"{getattr(job, 'tag', job.leg_dir)}: its error could not be written again ({exc}); the scheduler tells "
            "its end to the legs that wait for it")
    return err


def _choose_backend(cfg: Config, system, log, device: int | None = None) -> tuple[str, list[str]]:
    """Backend for a leg: the configured one if it can run this System, else the fallback. ``device`` is the GPU of
    the leg: what the plugin has to be asked about the System, it is asked there."""
    notes: list[str] = []
    name = cfg.backend.name
    if name == "cupotential":
        from cufep.backends.cupotential import CuPotentialBackend
        ok, why = CuPotentialBackend.available() if cfg.backend.platform == "CUDA" else (False, "platform is not CUDA")
        if ok:
            try:
                CuPotentialBackend.check_system(system, device_index=device)
            except Exception as exc:  # noqa: BLE001
                ok, why = False, str(exc)
        if not ok:
            if cfg.backend.fallback == "none":
                raise WorkflowError(f"the cuPotential backend cannot run this leg ({why}) and no fallback is allowed")
            notes.append(f"cuPotential not used: {why}; running on stock OpenMM")
            log(notes[-1])
            name = "openmm"
    return name, notes


def plain_md_settings(cfg: Config, timestep_fs: float, barostat: str, seed: int, **parts):
    """The settings of a plain MD of the fully interacting system as the configuration gives them:
    temperature and pressure (``thermodynamics``), friction and the frequency of the barostat
    (``dynamics``), the backend, its fallback, platform and precision (``backend``), the threads of a
    Context of the CPU platform (``resources.cpu_threads_per_worker``). ``timestep_fs`` is the
    time step to begin with, ``barostat`` that of the leg (isotropic | membrane); ``parts`` are the
    lengths and the atoms that only one kind of MD has. The pre-equilibration and the MD from which
    a restraint is chosen take their settings here, so that neither can differ from the YAML.

    The precision is the one of the YAML, single too (the owner's decision of 2026-11-21). Earlier
    versions ran plain MD in mixed precision where single was asked, a rule of their own without a
    source that the log did not say (:func:`equil_made_with` tells their files apart)."""
    from cufep.sampling.equilibrate import EquilibrationSettings

    return EquilibrationSettings(
        temperature_K=cfg.thermodynamics.temperature_K, pressure_bar=cfg.thermodynamics.pressure_bar,
        friction_per_ps=cfg.dynamics.friction_per_ps, timestep_fs=timestep_fs, barostat=barostat,
        barostat_frequency=cfg.dynamics.barostat_frequency, platform=cfg.backend.platform,
        precision=cfg.backend.precision, seed=seed,
        md_backend=cfg.backend.name, fallback=cfg.backend.fallback,
        cpu_threads=int(cfg.resources.cpu_threads_per_worker), **parts)


def md_work(ps: float, n_atoms: int, iteration_ps: float) -> float:
    """The work of ``ps`` of MD of a system of ``n_atoms`` on one worker, as a job tells it to the
    scheduler: a guess of its seconds, the one replica exchange starts from before its iterations
    (of ``iteration_ps`` each) are timed. Every part of a leg that asks for GPUs tells its work in
    it, so that the shares of the jobs are in proportion to the MD they still have to run (review
    of f5a77ce: the trajectories for a restraint and the precalculation of the lambda schedule told
    picoseconds, replica exchange seconds). Only ratios matter, and no result depends on it."""
    return float(ps) / float(iteration_ps) * 0.05 * (1.0 + int(n_atoms) / 50000.0)


def _precision(cfg: Config, backend: str) -> str:
    from cufep.backends.base import backend_precision

    return backend_precision(backend, cfg.backend.precision)


def precision_that_ran(cfg: Config, backend: str) -> str:
    """The precision a plain MD of a leg ran in on ``backend``, as ``equil.npz`` records it: the one of
    :func:`_precision` where the platform takes a precision (CUDA, OpenCL). The Reference and the CPU
    platform have their own whatever is asked, and the record says that instead (the fourth pass of
    Codex: a run on the Reference platform, which is double, was recorded as mixed)."""
    if cfg.backend.platform in ("CUDA", "OpenCL"):
        return _precision(cfg, backend)
    return f"that of the {cfg.backend.platform} platform"


def kept_time_step(cfg: Config, leg_dir: Path) -> float:
    """The time step (fs) at which the pre-equilibration of a leg is made when it is made again: that of the
    configuration; or the one an unstable pre-equilibration is lowered to
    (:data:`cufep.sampling.equilibrate.LOWERED_TIMESTEP_FS`), where the replica exchange of the leg goes on from
    samples, or from the checkpoint of its start, that record it. Such a leg can only go on at the time step of
    its samples: its pre-equilibration is not tried at the higher one again (it was made at the lowered one after
    an unstable run, as far as its files say: none of them records the time step that was asked for once
    ``equil.npz`` is gone). The one rule of the leg (:func:`cufep.engine.leg.pre_equilibrated`) and
    of the checks before a run (fourth review of PR #21: the check took the time step of the YAML for a leg whose
    start checkpoint records 2 fs, and refused a leg the same YAML had made)."""
    from cufep.engine.leg import goes_on_from_its_samples
    from cufep.sampling.equilibrate import LOWERED_TIMESTEP_FS
    from cufep.sampling.storage import recorded_conditions

    asked = float(cfg.dynamics.timestep_fs)
    if asked <= LOWERED_TIMESTEP_FS or not goes_on_from_its_samples(leg_dir):
        return asked
    recorded = (recorded_conditions(Path(leg_dir) / "hrex") or {}).get("timestep_fs")
    if isinstance(recorded, (int, float)) and abs(float(recorded) - LOWERED_TIMESTEP_FS) < 1e-9:
        return LOWERED_TIMESTEP_FS
    return asked


def fatal_gpu_error_record(equil_file: Path) -> Path:
    """Where a pre-equilibration whose process met an error after which it could not use the GPU again records the
    time step it is made again at, in a new process (:func:`run_pre_equilibration`): beside its file."""
    return Path(equil_file).with_name(Path(equil_file).stem + ".fatal_gpu_error.json")


def recovery_time_step(record: Path, made_with: dict, first: float) -> float:
    """Carry a reduced step across processes only for the same pre-equilibration and initial step."""
    lowered = _read_json(record) if record.exists() else None
    if (lowered is not None and lowered.get("made_with") == made_with
            and float(lowered.get("asked_fs", -1.0)) == first
            and float(lowered.get("timestep_fs", first)) < first):
        return float(lowered["timestep_fs"])
    return first


def run_pre_equilibration(cfg: Config, leg: str, prep: dict, system, barostat: str, membrane_info: dict, seed: int,
                          equil_file: Path, device, log=print, what: str = "pre-equilibration",
                          timestep_fs: float | None = None, *, recovery_record: Path | None = None) -> None:
    """Make the pre-equilibration of a prepared system (:func:`load_prepared`) and write it to
    ``equil_file``: plain MD of the fully interacting system, by the settings of ``leg``
    (:func:`pre_equilibration_parts`, :func:`equil_made_with`).

    One function for the system of a leg and for the complex in the bilayer in which the restraint
    of a leg in water is chosen (``membrane.complex_leg: water``): ``barostat`` says which the
    system is (``membrane`` for a bilayer), ``membrane_info`` holds the numbers of its bilayer,
    and ``what`` is how the log names the MD. ``system`` None reads the System of ``prep``.
    ``timestep_fs`` is the time step it begins with where that is not the one of the configuration
    (:func:`kept_time_step`); the log and the notes of the file say so."""
    from cufep.sampling.equilibrate import pre_equilibrate
    from cufep.steps import frames_of

    if system is None:
        import openmm as mm

        system = mm.XmlSerializer.deserialize(prep["system_xml"])

    in_membrane = leg == "complex" and barostat == "membrane"
    pre = cfg.sampling.pre_equilibration.complex if leg == "complex" else cfg.sampling.pre_equilibration.solvent
    production, held = pre_equilibration_parts(cfg, leg, in_membrane)
    atoms = list(prep["topology"].atoms())
    heavy_solute = [i for i in prep["solute"] if atoms[i].element is not None and atoms[i].element.symbol != "H"]
    # A freshly built bilayer needs longer: the heavy atoms of protein and ligand are held while the lipids and
    # the water settle (NVT, NPT), then it runs for membrane.equilibration_ns (free, or with the solute still
    # held: pre_equilibration_parts)
    restrained = heavy_solute if held or in_membrane else []
    wall_atoms: list[int] = []
    wall_half = 0.0
    if in_membrane:
        # While the trimmed bilayer closes up, bulk water is kept out of the hydrophobic core.
        plane = float((membrane_info or {}).get("phosphate_plane_nm", 0.0))
        wall_half = max(0.0, plane - 0.6)
        if wall_half > 0:
            from scipy.spatial import cKDTree
            tree = cKDTree(prep["positions"][heavy_solute])
            for a_ in atoms:
                if a_.residue.name == "HOH" and a_.element is not None and a_.element.symbol == "O":
                    xyz = prep["positions"][a_.index]
                    if abs(xyz[2]) > wall_half and tree.query(xyz)[0] > 0.6:
                        wall_atoms.append(a_.index)
    asked = float(cfg.dynamics.timestep_fs)
    first = asked if timestep_fs is None else float(timestep_fs)
    # a pre-equilibration whose process met an error after which it could not use the GPU again is made in this new
    # process at the time step it was lowered to (review of b5f706b: it was repeated at 2 fs in the broken process);
    # the record holds for the same MD alone: the settings and seed it was made from (equil_made_with) and the time
    # step it began with, and it goes when that MD has been made (review of 8309f92: it changed the time step of an
    # MD of other settings)
    # Temporary coordinates (the BAR preparation with no ghosts) need a
    # recovery record outside the temporary directory to survive a restart.
    record = fatal_gpu_error_record(equil_file) if recovery_record is None else recovery_record
    made_with = json.loads(json.dumps(equil_made_with(cfg, leg, in_membrane, seed)))
    asked_first = first
    first = recovery_time_step(record, made_with, asked_first)
    settings = plain_md_settings(
        cfg, first, barostat, seed,
        nvt_ns=pre.nvt_ns, npt_ns=2.0 * pre.npt_ns if in_membrane else pre.npt_ns, production_ns=production,
        hold_solute=held, restrained_atoms=restrained, wall_atoms=wall_atoms, wall_half_width_nm=wall_half,
        wall_centre_nm=0.0,
        ligand_atoms=prep["ligand"] if in_membrane else [],
        water_oxygens=[a.index for a in atoms
                       if a.residue.name == "HOH" and a.element is not None and a.element.symbol == "O"]
        if in_membrane else [])
    t0 = time.perf_counter()
    from cufep.sampling.equilibrate import NewProcessNeeded

    def keep_lowered(dt: float, why) -> None:
        # for a new process of the leg (cufep.scheduler.execute_jobs): the time step it begins with. A time step
        # lowered after an unstable run (or after the fault, which is how a blow-up shows on the plugin) stays
        # lowered whatever ends this process later, a refusal of the MPS server included (reviews of a0b838d and
        # 2f195c1: it is kept as it is lowered); a refusal at the time step asked lowers nothing
        if float(dt) < asked_first:
            _write_json(record, {"what": what, "made_with": made_with, "asked_fs": asked_first,
                                 "timestep_fs": float(dt), "error": str(why)[:1000]})

    try:
        eq = pre_equilibrate(system, prep["positions"], prep["box"], prep["solute"], settings, device, log,
                             on_lowered=keep_lowered)
    except NewProcessNeeded as exc:
        # a fault lowers the time step for the new process without a run at it in this one
        keep_lowered(exc.timestep_fs, exc)
        raise
    if first < asked_first:
        eq.notes.append(f"{what} made at {first:g} fs in a new process: the process before ended with an error after "
                        f"which it could not use the GPU again at {asked_first:g} fs ({record.name})")
        log(eq.notes[-1])
    elif abs(first - asked) > 1e-9:
        # what is known: the record of the samples and the setting (a file that said what was asked is gone)
        eq.notes.append(f"{what} made again at {first:g} fs, the time step that the samples of this leg (or the "
                        f"checkpoint of their start) record; dynamics.timestep_fs is {asked:g} fs, and a {what} "
                        f"that is unstable at it is made at {first:g} fs")
        log(eq.notes[-1])
    # the restraint search uses the last pre_equilibration md_ns of the trajectory
    n_keep = max(2, frames_of(pre.md_ns * 1000.0, settings.frame_interval_ps, eq.timestep_fs))
    # simulated_ns is the MD integrated (simulated_ns_is_integrated): earlier versions recorded the
    # length asked for and integrated whole frame intervals of it (equil_contradictions)
    publish_npz(equil_file, positions=eq.positions, velocities=eq.velocities, box=eq.box,
                frames=eq.frames[-n_keep:], frame_boxes=eq.frame_boxes[-n_keep:],
                frame_atoms=np.array(eq.frame_atoms), timestep_fs=eq.timestep_fs, notes=json.dumps(eq.notes),
                simulated_ns=eq.simulated_ns, simulated_ns_is_integrated=True,
                # Last MD backend. The notes record any fallback, including a change after NPT.
                backend=eq.backend,
                backend_precision=precision_that_ran(cfg, eq.backend),
                pocket_waters=eq.pocket_waters, area_nm2=eq.area_nm2,
                made_with=json.dumps(equil_made_with(cfg, leg, in_membrane, seed)),
                membrane_drift=json.dumps(eq.drift),
                # the mean cell of the second half of the MD: the cell a leg without a barostat is fixed in
                # (alchemical_box)
                **({} if eq.mean_box is None else {"mean_box": np.asarray(eq.mean_box, dtype=float)}))
    log(f"{what} done in {time.perf_counter() - t0:.0f} s (time step {eq.timestep_fs:g} fs, "
        f"warming, NVT, NPT and any subsequent MD on {eq.backend}/{settings.platform}, "
        f"{precision_that_ran(cfg, eq.backend)} precision)")
    # the record of a lowered time step of this MD (of a process before, or kept in this one as it was lowered) has
    # done its work: the file made now says how it was made; a record of an MD of other settings is left as it is
    kept = _read_json(record) if record.exists() else None
    if kept is not None and kept.get("made_with") == made_with and float(kept.get("asked_fs", -1.0)) == asked_first:
        record.unlink(missing_ok=True)


def sample_leg(spec, hrex_dir: Path, job, configs, n_equil: int, total: int, cfg, log, timing: dict, timed,
               ckpt_stride: int, unrecorded=None, *, failures_dir: Path | None = None) -> dict:
    """The replica exchange of a leg (step 5 of :func:`run_leg`, and of the legs of a relative calculation,
    :mod:`cufep.rbfe.leg`): continue the samples in ``hrex_dir`` or start them from ``configs``, until ``total``
    iterations of which the first ``n_equil`` are the equilibration, on the GPUs the scheduler grants; return
    the samples. ``unrecorded`` is called with the sampler for samples of an earlier version that does not record
    their conditions (they are analysed as they are); without it such samples are refused."""
    from cufep.sampling.hrex import ReplicaExchangeSampler
    from cufep.sampling.storage import read_samples

    n_windows = len(spec.states)
    control = job.control
    # seconds one replica needs per iteration: a guess until the first iterations were timed
    iteration_ps = cfg.sampling.time_per_iteration_ps
    interval_ps = iteration_ps
    if getattr(spec, "bar_precalculation", False):
        interval_ps = spec.steps_per_iteration * spec.timestep_fs / 1000.
    replica_seconds = [md_work(interval_ps, spec.n_atoms, iteration_ps)]

    def remaining_work(done: int) -> float:
        return n_windows * max(0, total - done) * replica_seconds[0] / max(1, job.oversubscription)

    t_sampling = time.perf_counter()
    # the process of the leg does no GPU work while its workers sample: it holds no context of the CUDA runtime that
    # would keep a GPU from new clients after a fatal GPU error there (issue #37)
    from cufep.backends.base import release_runtime_contexts

    release_runtime_contexts(log)
    # the method of exchange is the one of the spec (leg_spec: sampling.exchange)
    with ReplicaExchangeSampler(spec, hrex_dir, devices=job.devices, inline=job.inline, log=log,
                                failures_dir=failures_dir) as sampler:
        if sampler.unrecorded:
            if unrecorded is None:
                raise WorkflowError(f"the samples in {hrex_dir} do not record their conditions")
            unrecorded(sampler)
            timed("sampling", t_sampling)
            return read_samples(hrex_dir)
        if not sampler.storage.n_iterations - sampler.storage.n_stored and leg_is_complete(hrex_dir, total):
            # the leg has all its iterations: nothing to continue, its samples are analysed as they are
            # (whatever version wrote its checkpoint)
            take_complete_leg(sampler.storage, n_equil, total, cfg, log)
            timed("sampling", t_sampling)
            return read_samples(hrex_dir)
        if not sampler.restore():
            # the samples start from these configurations: their record says how they were made. After the
            # replica exchange accepted the leg (a refusal keeps the start of earlier samples, sixth review of
            # PR #18), after the samples it had were emptied (a failure there keeps them and their start, eighth
            # review), and before the checkpoint of the start is written, from which a retry restores without
            # coming here again (seventh review)
            from cufep.engine.leg import record_the_start_used

            sampler.initialize(*configs, on_start=lambda: record_the_start_used(Path(hrex_dir).parent))
        else:
            log(f"resumed at iteration {sampler.iteration}")
        # before the first iteration: what an analysis of an interrupted run needs to know
        sampler.storage.set_plan(n_equil, total, analysis_record(cfg))
        if control is not None and total > sampler.iteration:
            devices = control.request_devices(n_windows, remaining_work(sampler.iteration))
            if devices:
                sampler.set_devices(devices)

        def on_iteration(smp, stats) -> None:
            if control is None:
                return
            per_worker = stats.all_workers / max(1, len(smp.workers))
            per_replica = per_worker / max(1.0, n_windows / max(1, len(smp.workers)))
            replica_seconds[0] = 0.8 * replica_seconds[0] + 0.2 * per_replica if smp.iteration > 3 else per_replica
            devices = control.poll_devices()
            # no worker is started or moved after the last iteration: its checkpoint and the end of the sampling come
            # first (review of 97b74b9: workers were started on the last iteration, before its checkpoint)
            if devices and smp.iteration < total:
                smp.set_devices(devices)
            if smp.iteration % 25 == 0:
                control.progress(remaining_work(smp.iteration))

        remaining = total - sampler.iteration
        first = sampler.iteration
        if remaining > 0:
            sampler.run(remaining, checkpoint_stride=ckpt_stride, progress_every=max(1, total // 20),
                        on_iteration=on_iteration)
        # the result is for the length that was asked for, and every iteration is stored once
        if sampler.storage.n_iterations != sampler.iteration or sampler.iteration < total:
            raise WorkflowError(
                f"the leg holds {sampler.storage.n_iterations} iterations of samples after {sampler.iteration} "
                f"iterations were run and {total} were asked for; its samples are left as they are")
        timing["sampling"] = {
            "lambda_windows": n_windows, "iterations": sampler.iteration - first,
            "seconds_per_iteration": (time.perf_counter() - t_sampling) / max(1, sampler.iteration - first),
            "worker_busy_fraction": sampler.busy_seconds / sampler.worker_seconds_available
            if sampler.worker_seconds_available > 0 else None,
            "workers": [[it, list(devs)] for it, devs in sampler.device_history],
            "oversubscription_factor": job.oversubscription}
    if control is not None:
        control.serial()
    timed("sampling", t_sampling)
    return read_samples(hrex_dir)


def run_leg(job: LegJob) -> dict:
    """Run (or resume, or extend) one leg and return its result dictionary."""
    import openmm as mm

    from cufep.alchemy.lddm import restraint_from_dict
    from cufep.alchemy.restraints import (
        RestraintSearchSettings,
        find_boresch_restraint,
        ligand_symmetry_number,
        with_force_constants_from_fluctuations,
    )
    from cufep.alchemy.schedule import Schedule
    from cufep.engine.leg import (
        adaptive_windows,
        check_kept_windows,
        chosen_backend,
        finish_leg,
        kept_start_record,
        leg_context,
        open_leg,
        pre_equilibrated,
        precalculation_start_record,
        refuse_samples_without_windows,
        start_of_the_process,
        starts_as_a_precalculation,
    )
    from cufep.mps import thread_percentage
    from cufep.sampling.storage import stored_conditions
    from cufep.sampling.worker import LegSpec

    cfg = Config.model_validate(job.config)
    run = open_leg(job, cfg)
    leg_dir, log, seed, notes, timing, timed = run.leg_dir, run.log, run.seed, run.notes, run.timing, run.timed
    is_complex = job.leg == "complex"
    lig_dir = Path(job.lig_dir)
    prep_info = json.loads((lig_dir / "prep" / "prep.json").read_text())
    prep = load_prepared(lig_dir / "prep", job.leg)
    if is_complex:
        check_manual_anchors(cfg, lig_dir)
    system, gcmc = leg_system(cfg, prep, job.leg)
    if gcmc is not None:
        # every MD of this leg is of the system with the ghosts of the start switched off
        prep = {**prep, "system_xml": mm.XmlSerializer.serialize(system)}
        log(f"grand canonical moves of water: sphere of {10 * gcmc.radius_nm:.1f} A around the ligand, Adams value "
            f"B = {gcmc.adams:.3f} (excess chemical potential {gcmc.excess_chemical_potential_kj_per_mol / KCAL:.3f} "
            f"kcal/mol, standard volume {1000 * gcmc.standard_volume_nm3:.3f} A^3), {len(gcmc.ghosts)} of the "
            f"{len(gcmc.waters)} waters are ghosts at the start (those farthest from the ligand); the alchemical "
            "run has no barostat")
    T = cfg.thermodynamics.temperature_K
    device0 = run.device0
    barostat = prep_info["complex_barostat"] if is_complex else "isotropic"

    # ---- 1. pre-equilibration: plain MD of the fully interacting system -------------------
    equil_file = leg_dir / "equil.npz"
    in_membrane = is_complex and barostat == "membrane"
    eq, equil_recorded = pre_equilibrated(run, prep, system, barostat, prep_info.get("membrane_info", {}))
    # files of this leg that an earlier version wrote without a record of what they were made from
    origin_not_recorded: list[str] = [] if prep_info.get("made_from") is not None else ["the prepared systems"]
    if not equil_recorded:
        origin_not_recorded.append("the pre-equilibration")
    elif "platform" not in json.loads(str(eq["made_with"])):
        origin_not_recorded.append("the platform of the pre-equilibration")
    timestep_fs = float(eq["timestep_fs"])
    # the notes of the pre-equilibration and of the restraint are made from their files when the
    # result is made (notes_of_leg_files), with the levels of the run that makes it

    # ---- 2. restraint (complex only) --------------------------------------------------------
    t_restraint = time.perf_counter()
    md_seconds = 0.0                       # of the MD from which the restraint is chosen: a phase of its own
    restraint = None
    symmetry = 1
    if is_complex:
        from openff.toolkit import Molecule
        rdmol = Molecule.from_json((lig_dir / "prep" / "ligand.json").read_text()).to_rdkit()
        symmetry = ligand_symmetry_number(rdmol)
        rfile = leg_dir / "restraint.json"
        restraint_from = restraint_made_with(cfg)
        # the pre-equilibration of another system in which the restraint is chosen, if the leg has one
        check_restraint_equil(cfg, leg_dir, prep_info, seed, log)
        if rfile.exists():
            stored = json.loads(rfile.read_text())
            if not check_restraint_file(stored, rfile, cfg, log):
                origin_not_recorded.append("the restraint")
            check_restraint_of_leg(stored, rfile, leg_dir)
            restraint = restraint_from_dict(stored["restraint"])
            problems = restraint_members_problems(restraint, prep)
            if problems:
                raise WorkflowError(f"the restraint in {rfile} cannot be used: " + "; ".join(problems))
        else:
            rc = cfg.restraints
            k_r, k_a = rc.k_r_kcal_per_A2 * KCAL * 100.0, rc.k_angle_kcal_per_rad2 * KCAL
            if rc.selection == "manual":
                if not (rc.host_atoms and rc.guest_atoms):
                    raise WorkflowError("restraints.selection is 'manual' but host_atoms/guest_atoms are not given")
                restraint, fluctuations = manual_boresch_restraint(
                    rc.host_atoms, rc.guest_atoms, prep["ligand"], eq, system.getNumParticles(), k_r, k_a, equil_file,
                    force_constants=rc.force_constants, temperature_K=T, input_pose=prep["positions"],
                    input_box=prep["box"])
                # how far the ligand moved from the pose it was given, measured as for anchors the search
                # chooses (review of PR 1: with manual anchors a ligand that left the site gave no warning)
                from cufep.alchemy.restraints import ligand_pose_rmsd

                full = np.zeros((eq["frames"].shape[0], system.getNumParticles(), 3))
                full[:, eq["frame_atoms"], :] = eq["frames"]
                rmsd = ligand_pose_rmsd(prep["topology"], full, prep["ligand"], rdmol, prep["positions"],
                                        frame_boxes_nm=eq["frame_boxes"], input_box_nm=prep["box"],
                                        host_max_distance_nm=rc.host_max_distance_nm)
                info = {"selection": "manual", "force_constants": rc.force_constants, "fluctuations": fluctuations,
                        "flat_angle_rule": FLAT_ANGLE_RULE,
                        "ligand_rmsd_A": 10 * rmsd, "ligand_rmsd_reference": "input pose", "notes": []}
                log(f"restraint (manual anchors): r0 {10 * restraint.r0:.2f} A, ligand RMSD {10 * rmsd:.2f} A")
            elif rc.selection == "interactions":
                stage = restraint_system(prep_info)
                if stage is None:
                    restraint, info, md_seconds = restraint_from_interactions(
                        cfg, job, leg_dir, prep, rdmol, eq, in_membrane, seed, system.getNumParticles(), log)
                else:
                    # the MD for the restraint is made on another prepared system than the alchemical run (the
                    # complex in the bilayer, membrane.complex_leg: water), which is pre-equilibrated first
                    restraint, info, md_seconds, equil_seconds = restraint_from_the_bilayer(
                        cfg, job, leg_dir, prep, eq, stage, rdmol, seed, device0, log)
                    timing["phases"]["restraint_equilibration"] = \
                        timing["phases"].get("restraint_equilibration", 0.0) + equil_seconds
                device0 = job.devices[0] if job.devices else None       # the GPU the job goes on with
                timing["phases"]["restraint_md"] = timing["phases"].get("restraint_md", 0.0) + md_seconds
                if stage is not None:
                    md_seconds += equil_seconds          # the phase "restraint" is the choice without any MD
            elif rc.selection == "auto":
                full = np.zeros((eq["frames"].shape[0], system.getNumParticles(), 3))
                full[:, eq["frame_atoms"], :] = eq["frames"]
                settings = RestraintSearchSettings(k_r=k_r, k_angle=k_a, rmsf_cutoff_nm=rc.rmsf_cutoff_nm,
                                                   host_min_distance_nm=rc.host_min_distance_nm,
                                                   host_max_distance_nm=rc.host_max_distance_nm,
                                                   dssp_filter=rc.dssp_filter,
                                                   constants_from_fluctuations=rc.force_constants == "auto")
                # the pose is compared with the prepared input: the frames kept for the search begin
                # only after the first part of the pre-equilibration
                found = find_boresch_restraint(
                    prep["topology"],
                    full,
                    prep["ligand"],
                    rdmol,
                    T,
                    settings,
                    input_pose_nm=prep["positions"],
                    frame_boxes_nm=eq["frame_boxes"],
                    input_box_nm=prep["box"],
                    start_nm=eq["positions"],
                    start_box_nm=eq["box"],
                )
                restraint = found.restraint
                if rc.force_constants == "auto":
                    restraint = with_force_constants_from_fluctuations(restraint, found.fluctuations, T)
                info = {"selection": "auto", "force_constants": rc.force_constants, "score": found.score,
                        "flat_angle_rule": FLAT_ANGLE_RULE,
                        "fluctuations": found.fluctuations,
                        "ligand_rmsd_A": 10 * found.ligand_rmsd_nm, "ligand_rmsd_reference": "input pose",
                        "candidates_tested": found.n_candidates, "notes": found.notes}
                atoms = list(prep["topology"].atoms())
                label = lambda i: f"{atoms[i].residue.name}{atoms[i].residue.id}:{atoms[i].name}"   # noqa: E731
                log("restraint: host " + ", ".join(label(i) for i in restraint.host_atoms) + " | guest "
                    + ", ".join(label(i) for i in restraint.guest_atoms)
                    + f" | r0 {10 * restraint.r0:.2f} A, ligand RMSD {10 * found.ligand_rmsd_nm:.2f} A")
            else:
                raise WorkflowError(f"restraints.selection: {rc.selection} is not a selection this version knows")
            publish_text(rfile, json.dumps({"restraint": restraint.to_dict(), "info": info,
                                            "ligand_symmetry_number": symmetry, "made_with": restraint_from}, indent=1))
        if symmetry > 1:
            notes.append(f"the ligand has {symmetry} heavy-atom graph symmetries; no symmetry correction is applied")

    # the restraint without the MD it was chosen from, which is the phase restraint_md
    timing["phases"]["restraint"] = timing["phases"].get("restraint", 0.0) \
        + (time.perf_counter() - t_restraint) - md_seconds

    # receptor_reorganization.mode: confine_release: the restraint on the receptor of this complex leg, from the MD
    # its restraint was chosen from (cufep.receptor_cycle)
    receptor = None
    if receptor_confined(cfg, job.leg):
        from cufep.receptor_cycle import receptor_restraint_of_leg

        receptor = receptor_restraint_of_leg(cfg, leg_dir, prep, log)

    # ---- 3. alchemical System ------------------------------------------------------------------
    built = alchemical_leg(cfg, system, prep, alchemical_box(eq, gcmc, leg_dir), restraint, is_complex, gcmc,
                           receptor=receptor)
    run.gamd = built.gamd
    alch, alch_xml = built.alch, built.xml
    rest2 = cfg.sampling.rest2
    rest2_on, hot_atoms, hot_residues = built.rest2_on, built.hot_atoms, built.hot_residues
    if rest2_on:
        log(
            f"REST2: hot region = ligand ({len(prep['ligand'])} atoms)"
            + (
                f" and {len(hot_atoms)} atoms of {len(hot_residues)} protein residues ({' '.join(hot_residues)})"
                if hot_atoms
                else ""
            )
            + f"; {alch.rest2_torsions} torsion terms scaled; "
            f"{rest2.scale:g} times the temperature in the middle of the leg"
        )
    # samples of two backends are never mixed: a leg that has samples goes on with their backend
    backend_name = chosen_backend(run, alch.system)
    leg_path = built.path
    stages = list(leg_path.stages)
    if not leg_path.is_first_path:
        publish_text(leg_dir / PATH_RECORD, json.dumps(path_record(built, prep), indent=1))
        log(f"path of the leg: restraint_schedule {leg_path.restraint_schedule}, torsion_softening "
            f"{leg_path.torsion_softening}; stages {', '.join(stages)}"
            + (f"; {alch.softened_torsions} torsion terms about {len(alch.softened_axes)} rotatable bonds of the "
               "ligand are scaled by lambda_torsions" if leg_path.softened else ""))
    pressure = cfg.thermodynamics.pressure_bar
    iteration_ps = cfg.sampling.time_per_iteration_ps
    plan = planned_iterations(iteration_ps, timestep_fs, cfg.sampling.equilibration(job.leg), job.production_ns)
    steps_per_iteration, n_equil, n_prod = plan.steps_per_iteration, plan.n_equilibration, plan.n_production
    ckpt_stride = max(1, int(round(cfg.sampling.checkpoint_interval_ps / iteration_ps)))

    frame_atoms = prep["solute"] if is_complex else prep["ligand"]
    where = {a: i for i, a in enumerate(frame_atoms)}
    top_atoms = list(prep["topology"].atoms())
    frame_ligand = [where[i] for i in prep["ligand"] if top_atoms[i].element is not None
                    and top_atoms[i].element.symbol != "H"]
    frame_ca = [where[i] for i in prep["protein"] if top_atoms[i].name == "CA" and i in where] if is_complex else []
    # sampling.record_every_window: every replica of the complex leg records the numbers of the binding site in the
    # state it is simulated in; what the columns of that record are is written beside the samples
    # sampling.record_torsions: every replica of both legs records the torsions of the rotatable bonds of the ligand
    site, site_record = window_record(cfg, prep, is_complex)
    if site is not None:
        record_file = leg_dir / SITE_RECORD
        if record_file.exists() and stored_conditions(leg_dir / "hrex")[0]:
            # the samples of a leg hold one record: its columns cannot change while the leg has samples
            had = (_read_json(record_file) or {}).get("columns")
            if had is not None and list(had) != list(site["columns"]):
                raise WorkflowError(
                    f"the samples in {leg_dir / 'hrex'} hold a record of every lambda window with other columns "
                    f"({len(had)}) than this run would record ({len(site['columns'])}): "
                    "sampling.record_every_window or sampling.record_torsions was changed. Nothing was changed. "
                    "Use the settings the samples were made with, or start the leg anew with --reschedule")
        publish_text(record_file, json.dumps(site_record, indent=1))
        log(f"record of every lambda window: {len(site['columns'])} numbers per configuration"
            + (f" (waters and atoms of the pocket at the ligand, {len(site['ca_pairs'])} C-alpha distances and "
               f"{len(site['chi1'])} chi1 angles of {len(site['pocket'])} residues)" if "waters" in site else "")
            + (f"; {len(site['torsions'])} torsions of the ligand" if site.get("torsions") else ""))

    def run_with(backend_name: str) -> tuple[dict, Schedule]:
        nonlocal device0                           # (lambda_schedule.start_well can run MD on granted GPUs)
        hrex_dir = leg_dir / "hrex"
        sched_file = leg_dir / "schedule.yaml"

        def check_scale(schedule) -> None:
            from cufep.alchemy.schedule import rest2_scale_differs, scale_named

            if rest2_scale_differs(schedule.rest2_scale, rest2.scale if rest2_on else 1.0):
                raise WorkflowError(
                    f"the lambda schedule of this leg was made with a REST2 scale of "
                    f"{scale_named(schedule.rest2_scale)} but sampling.rest2.scale is {scale_named(rest2.scale)}; use "
                    f"the same value, or remove {sched_file} to make a new one")

        # ---- 4. lambda schedule ----------------------------------------------------------------
        ls = cfg.lambda_schedule
        from cufep.alchemy.gamd_schedule import check_reuse

        found_in_leg = sched_file.exists()             # windows the leg had before this run
        given = None                                   # windows the leg is given by a file, if it has none
        if ls.file is not None and not found_in_leg:
            src = given_schedule_file(cfg, ligand_dir_name(job.ligand), job.leg, job.repeat)
            if not src.exists():
                raise WorkflowError(f"lambda_schedule.file is set but there is no schedule at {src}")
            given = given_schedule(src, job.leg, stages, rest2.scale if rest2_on else 1.0, leg_path=leg_path)
            _check_external_gamd(given, cfg.sampling.gamd.enabled)
        charge = getattr(built, "charge", None)
        settings = windows_settings(cfg, job.leg, charge)
        stored = stored_windows(leg_dir, job.leg, stages, settings, log, leg_path=built.path)
        if stored is not None:
            schedule, configs, made = stored
            check_reuse(run, schedule, timestep_fs)
            # windows without a record of their settings and without samples are sampled by this run
            # as they are: they get its record, which says that their origin is not known. With
            # samples the leg goes on in the states its samples were made in, under the settings
            # they record, which this run was held to (check_leg_reuse)
            if "settings" not in made and not stored_conditions(hrex_dir)[0]:
                made = adopt_windows(leg_dir, schedule, configs, cfg, made, job.leg)
            windows_origin = made.get("origin_not_recorded")
            # said every time: a change of lambda_schedule in the YAML does not reach a leg that has its windows
            log(f"lambda schedule ({schedule.mode}): the {len(schedule.states)} windows this leg already has "
                "(schedule.yaml); the settings of lambda_schedule are not applied to them, "
                "cufep run --reschedule determines the windows again")
        else:
            # what a Context of this leg is made with, for the workers of the precalculation and for
            # the Context of this process, which walks through the windows and runs them itself
            # when the leg has no workers for that
            pool_spec = LegSpec(
                name=job.tag,
                system_xml=alch_xml,
                states=[end.to_dict() for end in leg_path.ends()],
                n_atoms=alch.system.getNumParticles(),
                backend=backend_name,
                precision=_precision(cfg, backend_name),
                platform=cfg.backend.platform,
                temperature_K=T,
                pressure_bar=None if gcmc is not None else pressure,
                barostat="none" if gcmc is not None else barostat,
                barostat_frequency=cfg.dynamics.barostat_frequency,
                friction_per_ps=cfg.dynamics.friction_per_ps,
                timestep_fs=timestep_fs,
                steps_per_iteration=steps_per_iteration,
                seed=seed + 23,
                cpu_threads=cfg.resources.cpu_threads_per_worker,
                box_safety=1.3 if barostat == "membrane" and gcmc is None else None,
                mps_thread_percentage=thread_percentage(job.oversubscription),
                relocation=built.relocation,
                gcmc=built.gcmc,
            )
            # (with grand canonical moves the cell is fixed, alchemical_box, and the spec has no barostat)
            # (a leg that has run in another cell than the last one of its pre-equilibration, the mean cell of the
            # earlier rule, has its start configurations made in that cell, the configuration moved into it)
            start_box = alchemical_box(eq, gcmc, leg_dir)
            started_from = None                         # what the record says of another start than this one
            if starts_from_restraint_md(cfg, job.leg):
                # lambda_schedule.start_from: restraint_md. The windows start from the end of an MD for the
                # restraint, in the cell of that configuration; the System keeps the cell of the
                # pre-equilibration as its default (alchemical_leg), so it is the System of a leg started
                # from there, and so are the conditions of its samples
                md_made_with = restraint_md_made_with(cfg, seed, in_membrane, eq)
                if cfg.lambda_schedule.start_from == "representative_frame" \
                        and cfg.lambda_schedule.start_well is not None:
                    # the representative frame of one well of a torsion of the ligand (issue #34: the start from
                    # the other bound conformation). Trajectories that hold the frames of the solute alone are run
                    # again with the whole system first, after which the job goes on with the GPU it is left
                    t_md = time.perf_counter()
                    begin, started_from = start_at_the_frame_of_a_well(
                        cfg, job, leg_dir, prep, eq, in_membrane, seed, restraint, rdmol, log)
                    device0 = job.devices[0] if job.devices else None
                    timing["phases"]["restraint_md"] = timing["phases"].get("restraint_md", 0.0) \
                        + time.perf_counter() - t_md
                elif cfg.lambda_schedule.start_from == "representative_frame":
                    # the frame of MD 0 whose ligand torsions are nearest their means (Chen et al. 2023)
                    begin, started_from = start_at_representative_frame(
                        leg_dir, md_made_with, restraint, rdmol, prep["ligand"], log,
                        float(cfg.restraints.interactions.discard_ns) * 1000.0)
                else:
                    begin, started_from = start_at_restraint_md(leg_dir, md_made_with, restraint, log)
                # (a frame that was stored without velocities gets them drawn, as its record says)
                ctx, integ = leg_context_at(pool_spec, alch.system, begin, started_from, device0, seed,
                                            start=start_of_the_process(job), log=log)
            else:
                ctx, integ = leg_context(
                    pool_spec, alch.system, start_box,
                    eq["positions"] if np.array_equal(start_box, np.asarray(eq["box"], dtype=float)) else
                    (lambda c: positions_in_cell(eq["positions"], eq["box"], start_box, c.getMolecules())),
                    eq["velocities"], device0, seed, start=start_of_the_process(job), log=log)
                if job.leg == "solvent" and solvent_starts_with_the_frame(cfg):
                    # the solvent leg starts with the ligand of the representative frame of the complex leg
                    from openff.toolkit import Molecule

                    started_from = ligand_of_the_representative_frame(
                        ctx, alch.system, stages, lig_dir, job.repeat,
                        Molecule.from_json((lig_dir / "prep" / "ligand.json").read_text()).to_rdkit(), prep["ligand"],
                        log)
            t0 = time.perf_counter()
            # a replica exchange that goes on from samples (or the checkpoint of their start) keeps their windows:
            # checked before anything is written, as the replica exchange would refuse them only afterwards
            # (reviews of PR #18, the class of the relative leg's)
            def production_conditions(windows) -> dict:
                return leg_spec(cfg, built, replica_states(cfg, job.leg, windows), barostat, timestep_fs,
                                backend_name, seed + 17, name=job.tag, frame_atoms=frame_atoms,
                                frame_ligand=frame_ligand, frame_ca=frame_ca,
                                **replica_state_ids(cfg, job.leg, windows)).conditions()

            if given is None and not sched_file.exists():
                refuse_samples_without_windows(leg_dir)
            keeps = False                               # the leg keeps windows of samples it may have
            if given is not None or sched_file.exists() or ls.mode_of(job.leg) in ("fixed", "reference_table"):
                # the windows are given: only make a start configuration for each of them
                if given is not None:
                    schedule = given
                    check_kept_windows(leg_dir, schedule, production_conditions(schedule), refuse_unrecorded=False)
                    keeps = True
                elif sched_file.exists():
                    kept = _schedule_of_this_leg(sched_file, job.leg, stages, leg_path=leg_path)
                    check_scale(kept)
                    check_reuse(run, kept, timestep_fs)
                    check_kept_windows(leg_dir, kept, production_conditions(kept), refuse_unrecorded=False)
                    # lambda_schedule.decoupled_end_start: refused before own_schedule writes the file again
                    # (review of 7d9b4eb: the refusal said nothing was written)
                    refuse_a_walk_for_the_decoupled_end(cfg, job.leg)
                    if ls.start_configurations == "precalculation":
                        decoupled_end_of(cfg, job.leg, kept)
                    schedule = own_schedule(leg_dir, job.leg, stages, leg_path=leg_path, ligand=job.ligand,
                                            repeat=job.repeat, seed=seed, backend=backend_name)
                    keeps = True
                else:
                    # the windows of the configuration, or the rows of the reference table of the path
                    schedule = configured_schedule(cfg, job.leg)
                check_scale(schedule)                      # before anything is written for these windows
                if ls.start_configurations == "precalculation":
                    # as a precalculation starts the windows of its first iteration (the walk, then the MD of
                    # a window of the precalculation), on the backend of the leg and the GPUs it is granted:
                    # given windows and windows a precalculation chose then differ in their lambda values alone
                    als = als_settings(cfg, job.leg, rest2.scale)
                    # lambda_schedule.decoupled_end_start: the decoupled-side windows of the complex leg from MD
                    # at its decoupled end (held to the windows before anything is made for them)
                    from_the_end = decoupled_end_of(cfg, job.leg, schedule)
                    cfgs = starts_as_a_precalculation(run, pool_spec, ctx, integ, schedule, als,
                                                      alch.system.getNumParticles(), decoupled_end=from_the_end)
                    made_with = given_windows_record(ls.fixed_walk_ps, schedule, found_in_leg,
                                                     precalculation_start_record(als, timestep_fs))
                    if from_the_end is not None:
                        from cufep.alchemy.schedule import decoupled_end_md_ps

                        made_with["decoupled_end_start"] = {
                            "sterics_at_most": from_the_end["sterics_at_most"],
                            **decoupled_end_md_ps(als, timestep_fs, from_the_end["windows"],
                                                  from_the_end["end_md_ps"])}
                        log("lambda windows: the last {windows} (electrostatics off, lambda_sterics at most "
                            "{sterics_at_most:g}) started from {end_md_ps:g} ps of MD at the decoupled end and a "
                            "walk back from it".format(**made_with["decoupled_end_start"]))
                else:
                    cfgs = _walk_schedule(ctx, integ, schedule, ls.fixed_walk_ps, timestep_fs)
                    made_with = given_windows_record(ls.fixed_walk_ps, schedule, found_in_leg)
                if started_from is not None:
                    made_with["start_from"] = started_from
                if keeps:
                    # samples taken up as they were made keep their start (unknown without a record of these
                    # windows); how the file was made now is said apart (reviews of PR #18)
                    made_with = kept_start_record(leg_dir, schedule, settings, made_with, log)
            elif ls.mode_of(job.leg) == "thermodynamic_length":
                # the windows of the configuration, as many per stage, placed at equal steps of the thermodynamic
                # length that a first placement at their given values measures (cufep.alchemy.thermodynamic_length)
                from cufep.alchemy.schedule import stage_values
                from cufep.engine.leg import length_windows

                als = als_settings(cfg, job.leg, rest2.scale)
                recommended = WindowsConfig().for_leg(job.leg)
                # only the stages the leg runs (`stages` below; the owner's review of 063b8b5: a complex leg on
                # a path other than `sequential` was given the windows of a restrain stage it does not run)
                first = {name: stage_values(spec, recommended[name])
                         for name, spec in ls.windows.for_leg(job.leg).items() if name in stages}
                schedule, cfgs = length_windows(run, pool_spec, ctx, integ, stages, als, first,
                                                alch.system.getNumParticles())
                made_with = {"start_configurations": "walk", "walk_ps": float(als.walk_ps),
                             **({} if started_from is None else {"start_from": started_from}),
                             "windows": "placed by thermodynamic length in this precalculation"}
            else:
                als = als_settings(cfg, job.leg, rest2.scale)

                # the windows of an iteration run at the same time on the GPUs the scheduler grants (in this
                # process, with the water moves of the leg made on its Context, where it has no workers for them).
                # lambda_schedule.decoupled_end_start: the decoupled-side windows of its first iteration start
                # from MD at the decoupled end of the complex leg, and the record of the schedule says which
                from_the_end = decoupled_end_of(cfg, job.leg)
                schedule, cfgs = adaptive_windows(run, pool_spec, ctx, integ, stages, als,
                                                  alch.system.getNumParticles(), decoupled_end=from_the_end)
                made_with = {"start_configurations": als.start_configurations,
                             **({"walk_ps": float(als.walk_ps)} if als.start_configurations == "walk" else {}),
                             **({} if started_from is None else {"start_from": started_from}),
                             **({} if from_the_end is None else
                                {"decoupled_end_start": dict(schedule.provenance["decoupled_end_start"])}),
                             "windows": "chosen by this precalculation"}
            del ctx, integ
            if cfg.sampling.gamd.enabled and "gamd" not in schedule.provenance:
                from cufep.engine.leg import calibrate_given

                cfgs = calibrate_given(run, pool_spec, alch.system, schedule, cfgs)
            configs = publish_windows(leg_dir, schedule, cfgs, start_record(cfg, schedule, made_with, job.leg, charge),
                                      leg=job.leg, ligand=job.ligand, repeat=job.repeat, seed=seed,
                                      backend=backend_name)
            windows_origin = made_with.get("origin_not_recorded")
            # how the file was made now (fifth review of PR #18: KeyError for samples whose start is not known)
            made_now = made_with.get("start_configurations_made_again") or made_with
            timed("lambda_schedule", t0)
            log(
                f"lambda schedule ({schedule.mode}): {len(schedule.states)} windows "
                f"in {time.perf_counter() - t0:.0f} s: "
                + "; ".join(f"{name} {len(v)}" for name, v in schedule.windows().items())
                + f"; start configurations: {made_now['start_configurations']}"
                + (f" ({made_now['walk_ps']:g} ps in each window)" if "walk_ps" in made_now else "")
            )
        # what of the windows has no record of its origin, as their files say it now (not what an
        # attempt on another backend found before its windows were set aside)
        origin_not_recorded[:] = [item for item in origin_not_recorded if item not in WINDOWS_ORIGINS]
        if windows_origin:
            origin_not_recorded.append(windows_origin)
        check_scale(schedule)

        # ---- 5. replica exchange -----------------------------------------------------------------
        spec = leg_spec(cfg, built, replica_states(cfg, job.leg, schedule), barostat, timestep_fs, backend_name,
                        seed + 17, name=job.tag, frame_atoms=frame_atoms, frame_ligand=frame_ligand, frame_ca=frame_ca,
                        mps_thread_percentage=thread_percentage(job.oversubscription), site=site,
                        group_restraint=recorded_restraint(restraint),
                        **replica_state_ids(cfg, job.leg, schedule))

        def unrecorded(sampler) -> None:
            # samples of an earlier version, whose conditions are not recorded: a leg that has
            # all its iterations is analysed as it is; nothing is added to such samples
            problems = unrecorded_samples_problems(
                sampler.storage.attributes(), sampler.storage.n_iterations, leg_dir, cfg, job.leg,
                job.production_ns, replica_states(cfg, job.leg, schedule), timestep_fs)
            if problems:
                refuse_unrecorded_samples(leg_dir, sampler.storage.n_iterations, problems)
            log(f"the {sampler.storage.n_iterations} iterations of samples of this leg were written by a "
                "version that did not record their conditions; they are analysed as they are")
            if "the samples" not in origin_not_recorded:
                origin_not_recorded.append("the samples")

        samples = sample_leg(spec, hrex_dir, job, with_boosted_starts(cfg, job.leg, schedule, configs), n_equil,
                             n_equil + n_prod, cfg, log, timing, timed, ckpt_stride, unrecorded)
        # what the record of the start configurations says now (the replica exchange may have started from start
        # configurations made again, whose start is known: seventh review of PR #18)
        origin_not_recorded[:] = [item for item in origin_not_recorded if item not in WINDOWS_ORIGINS]
        if windows_origin_of(leg_dir):
            origin_not_recorded.append(windows_origin_of(leg_dir))
        return samples, schedule

    samples, schedule = run_with(backend_name)      # a failure is not repeated on stock OpenMM (owner, 2026-12-15)

    # ---- 6. analysis ------------------------------------------------------------------------------
    t_analysis = time.perf_counter()
    run_record = {
        "ligand": job.ligand, "leg": job.leg, "repeat": job.repeat, "backend": backend_name, "timestep_fs": timestep_fs,
        "ligand_symmetry_number": symmetry, "notes": list(notes), "origin_not_recorded": list(origin_not_recorded),
        "prepared_systems_sha256": record_digest(prep_info.get("made_from")),
        "rest2": {"scale": float(rest2.scale) if rest2_on else 1.0, "hot_protein_atoms": len(hot_atoms),
                  "hot_residues": hot_residues, "torsion_terms_scaled": alch.rest2_torsions,
                  "scale_of_window": [float(st.rest2_scale) for st in schedule.states],
                  # sampling.boosted_end_replicas: the replicas at each end state and their scales, outwards
                  **({"boosted_end_replicas": {
                      "per_end": boosted_end_replicas(cfg, job.leg),
                      "attached_to_windows": list(boosted_windows(list(schedule.states))),
                      "scales": [s["rest2_scale"] for s in replica_states(cfg, job.leg, schedule)
                                 [len(schedule.states):]]}} if boosted_end_replicas(cfg, job.leg) else {})}}
    result = leg_result_from_samples(leg_dir, cfg, run_record, samples=samples, schedule=schedule)
    analysis_dict, correction, total = result["analysis"], result["lrc"], result["delta_g_decouple"]
    timed("analysis", t_analysis)
    finish_leg(run, result, backend_name, alch.system.getNumParticles(), {"ligand": job.ligand})

    def number(value, digits: int = 2, scale: float = 1.0) -> str:
        return "none" if value is None else f"{value / scale:.{digits}f}"

    slowest = analysis_dict["slowest_window"]
    blocks = analysis_dict.get("delta_g_error_n_blocks")
    error_from = (f"from {blocks} time blocks" if analysis_dict.get("delta_g_error_from") == "time blocks"
                  else analysis_dict.get("delta_g_error_from") or "analytical")
    log(f"dG(decouple) = {number(total, 2, KCAL)} ± {number(analysis_dict['delta_g_error'], 2, KCAL)} kcal/mol "
        f"(standard error {error_from}; MBAR {number(analysis_dict['delta_g_mbar'], 2, KCAL)} ± "
        f"{number(analysis_dict['delta_g_mbar_error'], 2, KCAL)}, tail {number(-correction, 2, KCAL)}); "
        f"min overlap {number(analysis_dict['min_overlap'], 3)} (among the samples of the estimate "
        f"{number(analysis_dict['min_overlap_used'], 3)}), round trips {analysis_dict['round_trips']}, fewest "
        f"independent samples in a window {analysis_dict['effective_samples_per_state']:.0f}, of which MBAR gets "
        f"{analysis_dict['window_kept_samples'][slowest]} (window {slowest})")
    return result


def rest2_region(rest2, topology, positions_nm, ligand, protein,
                 input_chains: dict[str, str] | None = None) -> tuple[list[int], list[str]]:
    """Protein atoms of the REST2 hot region (whole residues) and the names of their residues.

    ``region: pocket`` takes the residues with a heavy atom within ``pocket_cutoff_nm`` of a
    heavy atom of the ligand in the prepared structure; ``residues`` adds residues named as in
    the input PDB: ``"960"``, ``"B:960"`` or with an insertion code ``"B:898A"``. The
    preparation gives every peptide segment a chain of its own, named A, B, ... in order, so the
    chain of the input is found through ``input_chains`` (prepared chain -> input chain, recorded
    in prep.json); a number without a chain must name one residue of the input. A preparation of
    an earlier version recorded no such map, and residues are then refused rather than guessed
    (review of PR 1: with only chain B in the input, "B:960" found nothing, and with several
    chains it could take a residue of another chain).
    """
    import re

    atoms = list(topology.atoms())
    protein = set(int(i) for i in protein)
    positions = np.asarray(positions_nm)

    def heavy(i: int) -> bool:
        return atoms[i].element is not None and atoms[i].element.symbol != "H"

    chosen: set[int] = set()
    if rest2.region == "pocket":
        ligand_heavy = positions[[i for i in ligand if heavy(i)]]
        for i in sorted(protein):
            if heavy(i) and atoms[i].residue.index not in chosen:
                if np.min(np.linalg.norm(ligand_heavy - positions[i], axis=1)) < rest2.pocket_cutoff_nm:
                    chosen.add(atoms[i].residue.index)
    protein_residues = {atoms[i].residue.index: atoms[i].residue for i in protein}
    if rest2.residues and input_chains is None:
        raise WorkflowError("sampling.rest2.residues names residues of the input PDB, and the prepared systems of this "
                            "ligand were made by an earlier version that did not record the chains of the input. "
                            "Nothing was changed; run the calculation in a new output.dir")
    for spec in rest2.residues:
        chain, _, number = str(spec).strip().rpartition(":")
        m = re.fullmatch(r"(-?\d+)([A-Za-z]?)", number.strip())
        if m is None:
            raise WorkflowError(f"sampling.rest2.residues: '{spec}' is not a residue number of the input PDB "
                                "(\"960\", \"B:960\" or \"B:898A\")")
        found = {}
        for r in protein_residues.values():
            source = input_chains.get(r.chain.id)
            code = (getattr(r, "insertionCode", "") or "").strip()
            if str(r.id).strip() == m[1] and code == m[2] and (not chain or source == chain.strip()):
                found[r.index] = source
        if not found:
            raise WorkflowError(f"sampling.rest2.residues: no protein residue '{spec}' in the input PDB")
        if len(set(found.values())) > 1:
            raise WorkflowError(f"sampling.rest2.residues: '{spec}' is a residue of the chains "
                                f"{', '.join(sorted(set(found.values())))} of the input PDB; give the chain, e.g. "
                                f"'{sorted(set(found.values()))[0]}:{number.strip()}'")
        chosen.update(found)
    hot = sorted(i for i in protein if atoms[i].residue.index in chosen)
    names = [f"{protein_residues[k].name}{protein_residues[k].id}"
             f"{(getattr(protein_residues[k], 'insertionCode', '') or '').strip()}" for k in sorted(chosen)]
    return hot, names


def als_settings(cfg, leg: str, rest2_scale: float = 1.0):
    """The settings of the precalculation of adaptive lambda scheduling for one leg, from
    ``lambda_schedule.adaptive``: a setting that is given per leg is taken for this leg. The one
    place where the configuration becomes what the precalculation is run with."""
    from cufep.alchemy.schedule import AlsSettings

    a = cfg.lambda_schedule.adaptive
    return AlsSettings(overlap_threshold=a.threshold(leg), overlap_matrix=a.matrix(leg),
                       candidates=a.candidates_of(leg), initial_windows=a.initial_windows.for_leg(leg),
                       window_ps=a.window(leg), equilibration_ps=a.equilibration(leg),
                       sample_interval_ps=a.sample_interval_ps,
                       start_configurations=a.start_configurations, walk_ps=a.walk_ps,
                       max_windows=int(getattr(a.max_windows, leg)), rest2_scale=float(rest2_scale),
                       # the windows and the candidates of a precalculation are states of the path of the leg
                       path=None if path_of(cfg, leg).is_first_path else path_of(cfg, leg).to_dict())


def read_schedule(path: Path, leg: str, own: bool = True):
    """The lambda schedule in ``path`` as a check before a run reads it: a file that cannot be read is refused with what
    to do, before the run writes anything (:meth:`Schedule.load` names the file and the reason). ``own``: the windows
    of the leg, which --reschedule sets aside; else a file it is given (``lambda_schedule.file``). The one reader of
    those checks (the owner's review of 97bd6a7 and the independent review of 39076f5: the checks of the decoupled
    side and of the start of a solvent leg read the windows of a leg without either)."""
    from cufep.alchemy.schedule import Schedule

    try:
        return Schedule.load(path)
    except ValueError as exc:
        remedy = "start the leg anew with --reschedule" if own else "give a schedule that can be read"
        raise WorkflowError(f"the lambda schedule {path} cannot be read for the {leg} leg: {exc}. Nothing was "
                            f"changed; {remedy}") from exc


def _schedule_of_this_leg(path: Path, leg: str, stages: list[str], leg_path=None):
    """Load a lambda schedule and make sure it is one of this leg (see ``Schedule.check_leg``)."""
    from cufep.alchemy.schedule import Schedule

    try:
        schedule = Schedule.load(path)
        schedule.check_leg(leg, stages, leg_path)
    except ValueError as exc:
        raise WorkflowError(f"the lambda schedule {path} cannot be used for the {leg} leg: {exc}") from exc
    return schedule


def given_schedule_file(cfg: Config, ligand_dir: str, leg: str, repeat: int) -> Path | None:
    """The file from which a leg is given its lambda windows (``lambda_schedule.file``: one file
    for every leg, or a directory of frozen schedules, ``<ligand>/<leg>_r<repeat>.yaml``); None if
    the configuration names none."""
    if cfg.lambda_schedule.file is None:
        return None
    src = Path(cfg.lambda_schedule.file)
    return src / ligand_dir / f"{leg}_r{repeat}.yaml" if src.is_dir() else src


def check_given_schedule_scale(src: Path, rest2_scale: float) -> None:
    """Refuse a given lambda schedule whose REST2 scale is not that of the run, before the leg
    takes it over (review of 2861b93: it was refused after its windows and their start
    configurations had been written with the settings of the run, and the run with the scale
    corrected to that of the schedule was then refused for those start configurations)."""
    from cufep.alchemy.schedule import Schedule, rest2_scale_differs, scale_named

    try:
        given = float(Schedule.load(src).rest2_scale)
    except ValueError as exc:
        raise WorkflowError(f"the lambda schedule {src} cannot be read: {exc}") from exc
    if rest2_scale_differs(given, rest2_scale):
        raise WorkflowError(
            f"the lambda schedule {src} (lambda_schedule.file) was made with a REST2 scale of {scale_named(given)} "
            f"but this leg runs with {scale_named(rest2_scale)} (sampling.rest2.scale). Nothing of the windows of the "
            "leg was written. Use the same value, or a schedule made with it.")


def check_given_schedule(cfg: Config, lig_dir: Path, leg: str, repeat: int, reschedule: bool = False) -> None:
    """Before a run writes or samples anything: the lambda schedule a leg is to be given
    (``lambda_schedule.file``) must be there, one of this leg (its stages and its two end states)
    and of the REST2 scale of the run. A leg takes a given schedule when it has no windows, or
    when it is started anew (``--reschedule``); for a leg that keeps its windows nothing is
    checked. From the configuration and the files alone, also for a ligand that has no prepared
    systems yet (review of 3897311: the scale was checked for legs with prepared systems and
    without ``--reschedule`` only, the leg not at all; a leg started anew with a schedule it could
    not take had its samples set aside and then failed). Raises WorkflowError;
    :func:`given_schedule` checks again when the leg takes the schedule."""

    given = given_schedule_file(cfg, Path(lig_dir).name, leg, repeat)
    leg_dir = Path(lig_dir) / f"repeat_{repeat}" / leg
    if given is None or ((leg_dir / "schedule.yaml").exists() and not reschedule):
        return
    inside = given.resolve().relative_to(leg_dir.resolve()).parts \
        if given.resolve().is_relative_to(leg_dir.resolve()) else ()
    moved = inside and (inside[0] in LEG_RUN_FILES or inside[0].startswith(FAILED_BACKEND_DIR)
                        or (inside[0].startswith(".previous_") and inside[0].endswith(".partial")))
    if reschedule and moved:
        # what archive_leg moves or renames, not an archive that is complete (previous_<n>/).
        # (Reviews of 8dc042e, 6b1a609 and 93d42ee: the schedule of the leg itself passed the check,
        # was set aside with the leg and was gone when the leg came to take it, after its samples
        # and its result had been set aside too; the first form of this refusal also refused the
        # schedule in previous_1/, which stays where it is; and a file in an archive that was begun
        # and not completed is renamed with it)
        raise WorkflowError(f"lambda_schedule.file names {given}, a file of the leg that --reschedule sets aside. "
                            "Nothing was changed. Give a copy of it, or the one in an archive of the leg "
                            "(previous_<n>/).")
    if not given.exists():
        raise WorkflowError(f"lambda_schedule.file is set but there is no schedule at {given}")
    leg_path = path_of(cfg, leg)
    schedule = _schedule_of_this_leg(given, leg, list(leg_path.stages), leg_path)
    _check_external_gamd(schedule, cfg.sampling.gamd.enabled)
    check_given_schedule_scale(given, cfg.sampling.rest2.scale if cfg.sampling.rest2.scale > 1.0 else 1.0)


def _check_external_gamd(schedule, enabled: bool) -> None:
    from cufep.alchemy.gamd_schedule import progress

    if "gamd" in schedule.provenance:
        raise WorkflowError("lambda_schedule.file must give windows without a GaMD calibration. "
                            "Each leg calibrates its own windows")
    if enabled:
        try:
            progress(schedule)
        except ValueError as exc:
            raise WorkflowError(f"lambda_schedule.file cannot be used for GaMD: {exc}") from exc


def given_schedule(src: Path, leg: str, stages: list[str], rest2_scale: float, leg_path=None):
    """The lambda schedule in ``src`` (``lambda_schedule.file``) for a leg that has no windows, if
    it is one of this leg and of the REST2 scale the leg runs with; raises WorkflowError if not.

    Nothing is written: the leg walks through the given windows and publishes its start
    configurations and then its ``schedule.yaml`` together (:func:`publish_windows`), as it does
    for windows of its own. So a leg has a schedule only with the start configurations made for
    it, wherever a run of given windows is stopped, and its ``schedule.yaml`` names this leg.
    (Reviews of b9e7be2, 8dc042e and 6b1a609: while the file was copied into the leg first, start
    configurations of a stopped precalculation were taken for given windows of the same values;
    a run stopped during the walk left windows that a later run could not tell from those of an
    earlier version; and one stopped between the two writes kept the record of the leg the file
    came from.)"""
    schedule = _schedule_of_this_leg(src, leg, stages, leg_path)
    check_given_schedule_scale(src, rest2_scale)
    return schedule


#: what the result of a leg names when the origin of its lambda windows is not recorded
#: (``origin_not_recorded``): windows and start configurations of a version that wrote no record,
#: sampled for the first time by a later one; windows that adaptive lambda scheduling chose in an
#: earlier run which left no start configurations with them
WINDOWS_ORIGINS = ("the lambda windows and their start configurations", "the lambda windows")


def own_schedule(leg_dir: Path, leg: str, stages: list[str], leg_path=None, **origin):
    """The schedule a leg has without start configurations, with the record of this leg written
    to it before the walk through its windows (``origin``: ligand, repeat, seed, backend).

    Such a schedule can be the copy of a given one that an earlier version put into the leg
    before its walk: it names the leg it came from. The record is set here, before the start
    configurations are published, so that the leg cannot end with start configurations of its
    own under a schedule that names another ligand (review of 93d42ee: a run stopped between the
    two writes of :func:`publish_windows` left that, and the next run took both files)."""
    schedule = _schedule_of_this_leg(Path(leg_dir) / "schedule.yaml", leg, stages, leg_path)
    schedule.save(Path(leg_dir) / "schedule.yaml", leg=leg, **origin)
    return schedule


def given_windows_record(walk_ps: float, schedule, found_in_leg: bool, start: dict | None = None) -> dict:
    """How start configurations were made for windows that the precalculation of this run did not
    choose (:func:`start_record`): the windows of the configuration (mode fixed), a schedule this
    run took from ``lambda_schedule.file``, or a schedule the leg had before the run without start
    configurations (``found_in_leg``). By the walk through them with ``walk_ps`` in each, or as
    ``start`` says (``lambda_schedule.start_configurations: precalculation``,
    :func:`cufep.engine.leg.precalculation_start_record`).

    Windows of the last kind that adaptive lambda scheduling chose come from an earlier run of
    the leg which left no start configurations with them, a version that wrote the schedule
    first: the settings they were chosen with are not recorded, and the record says so, whatever
    ``lambda_schedule.file`` names now (review of 8dc042e: with a file named, which a leg that has
    windows does not take, the note was left out)."""
    how = start if start is not None else {"start_configurations": "walk of the given windows",
                                           "walk_ps": float(walk_ps)}
    record = {**how, "windows": "given"}
    if found_in_leg and schedule.mode == "adaptive":
        record["origin_not_recorded"] = WINDOWS_ORIGINS[1]
    return record


def windows_origin_of(leg_dir: Path) -> str | None:
    """What the record written with the start configurations of a leg says is not recorded of the
    origin of its windows (one of :data:`WINDOWS_ORIGINS`), or None."""
    file = Path(leg_dir) / "start_configs.npz"
    if not file.exists():
        return None
    try:
        origin = start_record_of(file).get("origin_not_recorded")
    except (OSError, ValueError, KeyError):
        return None
    return origin if origin in WINDOWS_ORIGINS else None


def adopt_windows(leg_dir: Path, schedule, configs: tuple, cfg: Config, made: dict, leg: str | None = None) -> dict:
    """Give start configurations that an earlier version wrote without a record of their settings
    the record of the run that samples them first: its settings, the windows, what the file said
    of how they were made, and that their origin is not recorded. Returns the record.

    The result of the leg then says so in this run and in every later one (review of 2861b93: it
    was said until the first checkpoint, after which the leg had samples and went on without the
    note), and a run with other settings is refused as for any leg that has its windows."""
    how = {key: made[key] for key in ("start_configurations", "walk_ps") if key in made}
    record = dict(start_record(cfg, schedule, how, leg), origin_not_recorded=WINDOWS_ORIGINS[0])
    publish_npz(Path(leg_dir) / "start_configs.npz", positions=configs[0], boxes=configs[1], velocities=configs[2],
                made_with=json.dumps(record), **({"water_on": configs[3]} if len(configs) > 3 else {}))
    return record


def stored_windows(leg_dir: Path, leg: str, stages: list[str], settings: dict, log=print, leg_path=None):
    """The lambda windows a leg has with the start configurations of their replicas, if this run
    can go on from them: ``(schedule, (positions, boxes, velocities), the record written with the
    start configurations)``, the record empty for files of a version that wrote none. None if the
    leg does not have both files, or has start configurations that are not those of its windows
    (other states, or another number of them): they are made again for the windows the leg has.
    Raises WorkflowError if the files were made with another System
    (:func:`check_windows_settings`) or a GaMD calibration lacks its matching starts."""
    sched_file, start_file = Path(leg_dir) / "schedule.yaml", Path(leg_dir) / "start_configs.npz"
    if not sched_file.exists():
        return None
    schedule = _schedule_of_this_leg(sched_file, leg, stages, leg_path)
    if not _starts_exist(start_file, schedule):
        return None
    made = start_record_of(start_file)
    with np.load(start_file) as start:
        configs = (start["positions"], start["boxes"], start["velocities"],
                   *((start["water_on"],) if "water_on" in start.files else ()))
    if not has_starts_of(leg_dir, schedule):
        log(f"the start configurations in {start_file} are not those of the lambda windows in {sched_file} "
            f"({len(configs[0])} configurations, {len(schedule.states)} windows): they are made again for these "
            "windows")
        return None
    check_windows_settings(made, settings, start_file, log)
    return schedule, configs, made


def publish_windows(leg_dir: Path, schedule, cfgs: list, record: dict, **origin) -> tuple:
    """Write the start configurations of the lambda windows of a leg (``cfgs``: positions, box and
    velocities per window) with their record (:func:`start_record`), then its schedule, and return
    the configurations as three arrays.

    The start configurations first: a leg that has a schedule of its own then has the start
    configurations that were made with it. (Written the other way round, a leg that was stopped
    between the two had its windows and made their start configurations anew by the walk of given
    windows, under a schedule that recorded another way.) ``origin`` is what the schedule records
    of the leg it is of (:meth:`cufep.alchemy.schedule.Schedule.save`)."""
    configs = (np.array([c[0] for c in cfgs]), np.array([c[1] for c in cfgs]), np.array([c[2] for c in cfgs]))
    # with grand canonical moves of water: which waters interact in each (cufep.sampling.gcmc)
    if cfgs and all(len(c) > 3 for c in cfgs):
        configs += (np.array([c[3] for c in cfgs], dtype=bool),)
    if "gamd" in schedule.provenance:
        from cufep.alchemy.gamd_schedule import start_digest

        record = {**record, "states": [s.to_dict() for s in schedule.states],
                  "gamd_start_sha256": start_digest(schedule, configs)}
    if (record.get("settings") or {}).get("charge"):
        from cufep.alchemy.charge import start_identity

        arrays = dict(zip(("positions", "boxes", "velocities", "water_on"), configs))
        record = {**record, "states": [s.to_dict() for s in schedule.states]}
        record["charge_start_sha256"] = start_identity(record, arrays)
    publish_npz(Path(leg_dir) / "start_configs.npz", positions=configs[0], boxes=configs[1], velocities=configs[2],
                made_with=json.dumps(record), **({"water_on": configs[3]} if len(configs) > 3 else {}))
    schedule.save(Path(leg_dir) / "schedule.yaml", **origin)
    return configs


def _walk_schedule(context, integrator, schedule, window_ps: float, timestep_fs: float) -> list:
    """Start configurations for given windows: a short run in each window, in order."""
    import openmm.unit as u

    from cufep.sampling.states import set_state
    from cufep.steps import md_steps

    steps = md_steps(window_ps, timestep_fs)
    out = []
    for state in schedule.states:
        set_state(context, state)
        integrator.step(steps)
        st = context.getState(getPositions=True, getVelocities=True)
        out.append((st.getPositions(asNumpy=True).value_in_unit(u.nanometer),
                    st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer),
                    st.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)))
    return out


def leg_quality(analysis: dict, cfg) -> dict:
    """The checks of :func:`cufep.analysis.mbar.quality_checks` with the levels of the configuration
    (the whole configuration or its ``analysis`` section)."""
    from cufep.analysis.mbar import quality_checks

    a = getattr(cfg, "analysis", cfg)
    return quality_checks(analysis, a.min_overlap, a.min_effective_samples)


def analysis_settings(source):
    """The settings with which the result of a leg is made from its samples and files.

    They are the ``analysis`` section: the run of a leg, a result that is made again and ``cufep
    analyze`` use the same ones. ``source`` is a whole configuration (returned as it is), an object
    with an ``analysis`` section, or an ``analysis`` section alone. (Earlier versions added levels of
    cuFEP's own for notes on the bilayer and the pose; they are gone, the owner 2026-11-20.)
    """
    if hasattr(source, "analysis"):
        return source
    settings = analysis_settings_of(None)
    settings.analysis = source
    return settings


#: the version of the structure numbers of a result (:func:`cufep.analysis.structure.structural_analysis`).
#: 2: the ligand is taken in the image of its nearest protein atom; before (no version recorded) in the image
#: nearest to the centre of the C-alpha atoms, which is another one for a ligand farther from that centre than
#: half a cell. A result of an earlier version is made again from its samples (review of eb6f89f: its numbers
#: stayed as "current"). The free energies are those of ANALYSIS_VERSION and do not change with it.
STRUCTURE_VERSION = 2


def analysis_record(cfg) -> dict:
    """The settings the result of a leg is made with (:func:`analysis_settings`) and the version of
    the method, as the result records them."""
    from cufep.analysis.mbar import ANALYSIS_VERSION

    settings = analysis_settings(cfg)
    a = settings.analysis
    record = {"version": ANALYSIS_VERSION, "structure": STRUCTURE_VERSION, "lrc": a.lrc,
              "lrc_cutoff_nm": float(a.lrc_cutoff_nm),
              "min_overlap": float(a.min_overlap),
              "min_effective_samples": float(a.min_effective_samples),
              "convergence_points": int(a.convergence_points), "convergence_blocks": int(a.convergence_blocks),
              "error_blocks": [int(count) for count in a.error_blocks], "part_error_blocks": int(a.part_error_blocks)}
    # a setting that was added later is recorded only away from the value that gives what the
    # versions before it did: a result made that way has the record every earlier result has, and
    # is not made again for a key
    record.update({key: getattr(a, key) for key, value in ANALYSIS_SETTINGS_ADDED.items() if getattr(a, key) != value})
    return record


def production_start(samples: dict, n_equilibration: int, analysis) -> tuple[int, dict | None]:
    """Where the analysis of stored samples begins, and what automatic equilibration detection
    found (None with ``analysis.detect_equilibration`` off): the end of the equilibration of the
    run, ``n_equilibration``, and with the detection the iterations it leaves out after that
    (:func:`cufep.analysis.mbar.detect_equilibration`, on the iterations from the end of the
    equilibration on). The one place for the result of a leg and for the check of what an
    analysis needs, so that both take the same production."""
    from cufep.analysis.mbar import detect_equilibration

    a = getattr(analysis, "analysis", analysis)
    if not a.detect_equilibration:
        return int(n_equilibration), None
    found = detect_equilibration(samples["u"][n_equilibration:], samples["states"][n_equilibration:])
    if found is None:                      # too few iterations, or an energy that does not change
        return int(n_equilibration), {"iterations": 0, "statistical_inefficiency": None, "effective_samples": None}
    return int(n_equilibration) + int(found["iterations"]), found


def _sample_protocol(samples: dict):
    conditions = samples["attrs"].get("conditions")
    return conditions.get("protocol") if isinstance(conditions, dict) else None


def analyse_leg_directory(directory, config=None, equilibration_ns: float | None = None,
                          equilibration_iterations: int | None = None) -> dict:
    """The result of the samples in a leg directory (or its hrex/, or an archive previous_<n>/), as
    ``cufep analyze`` gives it and with the settings it uses: those of ``config`` (a whole
    configuration, or a loader taking the protocol of the stored samples) if given, else those
    the leg's result records, else those its run stored with
    the samples before it began, else those of the result the leg had before, else the defaults.
    Returns {"result", "samples", "n_equilibration", "source", "directory"}. Raises WorkflowError
    (and NoProduction, NoCorrection through it) with the reason. The one way for every tool that
    analyses a leg directory, so that they cannot differ in settings or in the equilibration."""
    from cufep.analysis.mbar import NoProduction
    from cufep.engine.protocol import HYBRID
    from cufep.sampling.storage import equilibration_boundary, read_samples

    if equilibration_ns is not None and equilibration_iterations is not None:
        raise WorkflowError("give the equilibration either as a length or as a number of iterations, not both")
    if equilibration_ns is not None and not (np.isfinite(equilibration_ns) and equilibration_ns >= 0):
        raise WorkflowError(f"the length of the equilibration must be a number of nanoseconds of 0 or more, not "
                            f"{equilibration_ns}")
    if equilibration_iterations is not None and int(equilibration_iterations) < 0:
        raise WorkflowError(f"the number of equilibration iterations must be 0 or more, not {equilibration_iterations}")
    d = Path(directory)
    if d.name == "hrex" and (d / "samples.h5").exists():
        d = d.parent
    hrex = d / "hrex"
    if not (hrex / "samples.h5").exists():
        raise WorkflowError(f"{d}: no samples (hrex/samples.h5) in this directory")
    from cufep.sampling.storage import StorageError

    try:
        samples = read_samples(hrex)
    except StorageError as exc:                    # a damaged leg is said as such, not as a traceback
        raise WorkflowError(f"{d}: the samples cannot be read: {exc}") from exc
    attrs = samples["attrs"]
    if equilibration_iterations is not None:
        n_equilibration = int(equilibration_iterations)            # as given, exactly
    elif equilibration_ns is not None:
        # the rule of the run (iterations_for), with the length of an iteration its configuration asked
        # for where the samples record it, else the length an iteration had (which can differ from the
        # one asked for by a fraction of a step: then --equilibration-iterations gives the boundary
        # exactly); an equilibration of 0 is none
        recorded = ((attrs.get("conditions") or {}).get("settings") or {}).get("time_per_iteration_ps") \
            if isinstance(attrs.get("conditions"), dict) else None
        if recorded is None and "iteration_ps" not in attrs:
            raise WorkflowError(f"{hrex}: the samples do not record the length of an iteration")
        n_equilibration = iterations_for(equilibration_ns, float(recorded or attrs["iteration_ps"]),
                                         1 if equilibration_ns > 0 else 0)
    else:
        n_equilibration = equilibration_boundary(attrs, d)
        if n_equilibration is None:
            raise WorkflowError(
                f"{hrex}: these samples are of a run that did not finish and that was made by a version of cuFEP "
                "which recorded the end of the equilibration only then. Give the length of the equilibration per "
                "lambda window with --equilibration-ns (sampling.equilibration_ns of that run; the default was 1).")
    results = {}
    for name in ("result.json", "result.previous.json"):
        if (d / name).exists():
            try:
                results[name] = json.loads((d / name).read_text())
            except json.JSONDecodeError:
                continue
    earlier = results.get("result.json") or results.get("result.previous.json")
    of_the_run = attrs.get("analysis_record") if isinstance(attrs.get("analysis_record"), dict) else None
    if callable(config):
        config = config(_sample_protocol(samples))
    if config is not None:
        settings, source = config, "the configuration given"
    elif (results.get("result.json") or {}).get("analysis_record"):
        settings = analysis_settings_of(results["result.json"]["analysis_record"], attrs)
        source = "the settings the leg's result records"
    elif of_the_run:
        settings = analysis_settings_of(of_the_run, attrs)
        source = "the settings of the run that made the samples, which has no result (yet)"
    elif (results.get("result.previous.json") or {}).get("analysis_record"):
        settings = analysis_settings_of(results["result.previous.json"]["analysis_record"], attrs)
        source = "the settings the result records that the leg had before"
    else:
        tail = "none"
        if _sample_protocol(samples) != HYBRID:
            tail = "reweight" if "lrc_s6" in attrs else "none"
            if earlier is not None and earlier.get("lrc_method") in ("reweight", "isotropic", "none"):
                tail = earlier["lrc_method"]
        # the defaults, with the outer radius the samples recorded their tail energies to
        settings = analysis_settings_of({"lrc": tail}, attrs)
        source = "the defaults: the leg has no record of the settings it was analysed with"
    try:
        result = result_from_samples(d, settings, run_record_of(earlier, d), samples=samples,
                                     n_equilibration=n_equilibration)
    except NoProduction as exc:
        raise WorkflowError(f"{hrex}: no production yet: {exc}") from exc
    return {"result": result, "samples": samples, "n_equilibration": n_equilibration, "source": source,
            "directory": d}


def recorded_tail_radius(attrs: dict) -> float | None:
    """The outer radius (nm) to which the samples with these attributes recorded their tail
    energies, or None if they do not say."""
    conditions = attrs.get("conditions") if isinstance(attrs.get("conditions"), dict) else {}
    tail = conditions.get("lrc") if isinstance(conditions.get("lrc"), dict) else {}
    radius = tail.get("long_cutoff_nm")
    return None if radius is None else float(radius)


def analysis_problems(attrs: dict, analysis) -> list[str]:
    """What the samples with these attributes lack for the analysis that ``analysis`` asks for
    (empty if nothing): the data of the tail correction, and for the correction by reweighting
    the outer radius the tail energies were recorded to, which cannot be changed afterwards.

    The one check of this for every way to a result: :func:`leg_result_from_samples` (the run of
    a leg, the refresh of a leg that a run does not sample, ``cufep analyze`` with and without
    ``--config``) and the check before a run of the finished legs it will be combined with.
    """
    from cufep.sampling.storage import _same

    a = getattr(analysis, "analysis", analysis)
    problems = []
    if a.lrc in ("reweight", "isotropic") and "lrc_s6" not in attrs:
        problems.append(f"they hold no data for the tail correction (they were made with analysis.lrc: none) and "
                        f"analysis.lrc is {a.lrc}")
    radius = recorded_tail_radius(attrs)
    if a.lrc == "reweight" and radius is not None and not _same(radius, float(a.lrc_cutoff_nm)):
        problems.append(f"their tail energies were recorded to an outer radius of {radius:g} nm and "
                        f"analysis.lrc_cutoff_nm is {float(a.lrc_cutoff_nm):g} (the radius cannot be changed after the "
                        "sampling)")
    return problems


def analysis_settings_of(record: dict | None, attrs: dict | None = None):
    """The settings that a stored :func:`analysis_record` describes (:func:`analysis_settings`;
    defaults for what it lacks, except the outer radius of the tail correction, which a record of
    an earlier version lacks and the samples ``attrs`` hold)."""
    from types import SimpleNamespace

    from cufep.config.schema import AnalysisConfig, renamed_settings

    record, _renamed = renamed_settings("analysis", dict(record or {}))
    if "lrc_cutoff_nm" not in record and attrs is not None and recorded_tail_radius(attrs) is not None:
        record["lrc_cutoff_nm"] = recorded_tail_radius(attrs)
    return SimpleNamespace(
        analysis=AnalysisConfig(**{key: value for key, value in record.items() if key in AnalysisConfig.model_fields}))


def notes_of_leg_files(leg_dir: Path) -> tuple[list[str], dict]:
    """The notes that the pre-equilibration and the restraint of a leg carry, from the files of the
    leg, without verdicts of cuFEP's own (:func:`equil_notes`, :func:`restraint_notes`), and what
    those files say as numbers: how the bilayer changed at the end of its equilibration (``bilayer``),
    how far the ligand was from its input pose (``ligand_rmsd_from_input_A``) and what a restraint
    chosen from interactions rests on (``restraint_choice``, :func:`restraint_choice`). A file that
    is not there gives no notes and no number.
    """
    notes: list[str] = []
    numbers: dict = {"bilayer": None, "ligand_rmsd_from_input_A": None, "restraint_choice": None}
    files = leg_files(leg_dir)
    equil_file, restraint_file = files["equil.npz"], files["restraint.json"]
    if equil_file is not None:
        eq = np.load(equil_file)
        notes += equil_notes(eq)
        numbers["bilayer"] = bilayer_numbers(eq)
    if files[RESTRAINT_EQUIL] is not None:
        # a leg whose alchemical run is made in water and whose restraint was chosen in the bilayer: the bilayer
        # is the one of that MD, and what its pre-equilibration notes (a recovery) is said of it
        eq_md = np.load(files[RESTRAINT_EQUIL])
        notes += [note for note in (f"pre-equilibration of the complex in the bilayer, for the restraint: {n}"
                                    for n in equil_notes(eq_md)) if note not in notes]
        if numbers["bilayer"] is None:
            numbers["bilayer"] = bilayer_numbers(eq_md)
    stored = _read_json(restraint_file) if restraint_file is not None else None
    if stored:
        notes += [n for n in restraint_notes(stored) if n not in notes]
        info = stored.get("info") or {}
        if info.get("ligand_rmsd_reference") == "input pose" and info.get("ligand_rmsd_A") is not None:
            numbers["ligand_rmsd_from_input_A"] = float(info["ligand_rmsd_A"])
        numbers["restraint_choice"] = restraint_choice(info)
    return notes, numbers


def restraint_choice(info: dict) -> dict | None:
    """What a restraint chosen from interactions (``restraints.selection: interactions``) rests on,
    as its file records it: the method (interactions, or the distance method), the anchors, the
    interaction with its residue and in how many of the analysed frames it is there, and the MD
    (trajectories, analysed frames, the backend that ran each). Numbers, without a verdict. None
    for a restraint of another selection."""
    if info.get("selection") != "interactions":
        return None
    choice = {key: info.get(key) for key in ("method", "anchors", "interaction", "score", "candidates_tested",
                                             "candidates_refused", "md")}
    if info.get("md_system"):
        # the MD was made on another prepared system than the alchemical run (membrane.complex_leg: water: the
        # complex in the bilayer); said only then, so that every other result stays as it was
        choice["md_system"] = info["md_system"]["name"]
    if info.get("type") == "lddm":
        # the restraint between the centres of groups (restraints.type: lddm): its groups and the fit of every
        # spring, said only then
        choice.update(type="lddm", groups=info.get("groups"), fits=info.get("fits"), frames=info.get("frames"))
        if info.get("coordinates") == "spherical_euler":
            # the coordinates of the paper: named, with their atoms and how near the frames came to the places
            # where an angle is not determined; said only then
            del choice["groups"]
            choice.update({key: info.get(key) for key in ("coordinates", "version", "atoms", "reference_sha256",
                                                          "uniqueness", "poles")})
    return choice


#: how the notes begin that the analysis of a leg writes; a result that is made again from its
#: samples gets them anew
_ANALYSIS_NOTES = (
    "NOT RELIABLE",
    "NO FREE ENERGY",
    "NOT CONVERGED",
    "convergence not assessed",
    "few independent samples",
    "the standard error of this leg is the one MBAR gives",
    "the standard error of this leg is the analytical one",
    "parts of the production without an estimate",
    "parts of the production whose lambda windows overlap below",
    "the comparison of the two halves",
    "the two halves of the production",
    "half of the production does not",
    "BAR between neighbouring lambda windows",
    "written by an earlier version of cuFEP without a record",
    # verdicts of earlier versions with levels of cuFEP's own, no longer made (the owner, 2026-11-20)
    "the bilayer had not settled after",
    "the ligand moved away from its",
    "the distance of the ligand from its input pose was measured by an earlier version",
    "the ligand moved ",
    "the ligand's centre of mass drifted",
    "bilayer area or pocket hydration still drifting",
)
#: what the run of a leg knows and its samples do not hold
_RUN_KEYS = ("ligand", "leg", "repeat", "backend", "timestep_fs", "ligand_symmetry_number", "rest2",
             "origin_not_recorded", "prepared_systems_sha256")


def restraint_release_of(leg_dir: Path, attrs: dict, temperature_K: float) -> tuple[float, float]:
    """Free energy of releasing the Boresch restraint of a leg (numerical, analytical; kJ/mol), from
    its ``restraint.json`` at the given temperature; (0, 0) for a leg without a restrain stage.

    It is computed where the result is made and at the temperature of the samples, so that it
    cannot be taken at another temperature than the free energy it is added to. A leg whose
    stored states have a restrain stage must have the file.
    """
    from cufep.alchemy.lddm import restraint_from_dict
    from cufep.sampling.states import restraint_coefficients

    states = attrs.get("states") if isinstance(attrs.get("states"), list) else []
    restrained = any(min(restraint_coefficients(state)) < 1.0 for state in states)
    found = leg_files(leg_dir)["restraint.json"]
    if found is None:
        if restrained:
            raise WorkflowError(f"the samples in {leg_dir} are of a leg with a restrained ligand, but its "
                                "restraint.json is not there: the release of the restraint cannot be computed")
        return 0.0, 0.0
    if not restrained and states:
        return 0.0, 0.0
    if states:
        # the release is that of the whole restraint: every part of it must be on at the decoupled end
        if min(restraint_coefficients(states[-1])) < 1.0 - 1e-9:
            raise WorkflowError(f"the last lambda window of the samples in {leg_dir} does not have the whole "
                                "restraint on: the release of the restraint cannot be computed")
    stored = _read_json(found) or {}
    # a restraint chosen from interactions belongs to the pre-equilibration its MD started from: the run of a
    # leg refuses another one, and so does every reading of its samples
    check_restraint_of_leg(stored, found, leg_dir)
    restraint = restraint_from_dict(stored.get("restraint") or {})
    return (float(restraint.release_free_energy(temperature_K, "numerical")),
            float(restraint.release_free_energy(temperature_K, "analytical")))


def unrecorded_samples_problems(attrs: dict, n_stored: int, leg_dir: Path, cfg: Config, leg: str, production_ns: float,
                                states: list[dict] | None, timestep_fs: float) -> list[str]:
    """Why samples whose conditions an earlier version did not record cannot stand for what this
    run asks for; empty if they can.

    Such samples are never added to, so they must be what the run asks for as they are: what
    their file does hold (temperature, lambda states, length of an iteration, where the
    production begins) must agree with the run, and the production they hold, counted with their
    own iteration length from their own boundary, must be as long as the one asked for.
    ``states`` are those of the leg's lambda schedule (None if there is none), ``timestep_fs``
    the time step the leg uses.
    """
    from cufep.engine.protocol import state_from_dict
    from cufep.sampling.storage import _same, equilibration_boundary

    def normal(sequence):
        return [state_from_dict(state).to_dict() for state in sequence]

    problems = []
    if "temperature_K" in attrs and not _same(float(attrs["temperature_K"]), float(cfg.thermodynamics.temperature_K)):
        problems.append(
            f"temperature: {float(attrs['temperature_K']):g} K -> {float(cfg.thermodynamics.temperature_K):g} K"
        )
    # a setting of alchemy that came after such samples: they were made with the one treatment
    # their version had (review of 2861b93: complete samples of that kind were given back for a run
    # that asked for annihilated electrostatics or the squared soft-core)
    for key, value in ALCHEMY_SETTINGS_ADDED.items():
        # how the restraint comes on is a setting of the complex leg: the solvent leg has none, and its path and
        # its record do not carry it either (the owner's review of e0fe611: samples of a solvent leg were refused
        # for a run whose complex leg is on another path, which cannot change the solvent leg's own states)
        if leg == "solvent" and key == "restraint_schedule":
            continue
        if getattr(cfg.alchemy, key) != value:
            problems.append(f"alchemy.{key}: {value} (all the version that made the samples had) -> "
                            f"{getattr(cfg.alchemy, key)}")
    if (
        states is not None
        and isinstance(attrs.get("states"), list)
        and not _same(normal(attrs["states"]), normal(states))
    ):
        problems.append("the lambda states")
    if "iteration_ps" not in attrs:
        return problems + ["the file does not record the length of an iteration"]
    stored_ps = float(attrs["iteration_ps"])
    # the run's own plan (planned_iterations): iterations of whole steps, and numbers of iterations
    plan = planned_iterations(cfg.sampling.time_per_iteration_ps, timestep_fs, cfg.sampling.equilibration(leg),
                              production_ns)
    same_length = abs(stored_ps - plan.iteration_ps) <= 1e-6
    if not same_length:
        problems.append(f"length of an iteration: {stored_ps:g} ps -> {plan.iteration_ps:g} ps")
    boundary = equilibration_boundary(attrs, leg_dir)
    if boundary is None:
        return problems + ["the file does not record where its production begins (the run that wrote it did not "
                           "finish); cufep analyze --equilibration-ns reads such samples"]
    # counted in the iterations of the samples: those of this run where the length is the same (the
    # run's own plan), else iterations of their own length by the same rule
    asked_equil = cfg.sampling.equilibration(leg)
    n_equil = plan.n_equilibration if same_length else iterations_for(asked_equil, stored_ps, 1)
    n_prod = plan.n_production if same_length else iterations_for(production_ns, stored_ps, 4)
    if boundary != n_equil:
        problems.append(
            f"equilibration per lambda window: {boundary} iterations ({boundary * stored_ps / 1000.0:g} ns) "
            f"-> {n_equil} ({asked_equil:g} ns)"
        )
    held = max(0, n_stored - boundary)
    if held < n_prod:
        problems.append(
            f"production per lambda window: the samples hold {held} iterations ({held * stored_ps / 1000.0:g} "
            f"ns) and {production_ns:g} ns are {n_prod} iterations (samples of unrecorded conditions are "
            "not added to)"
        )
    return problems


def refuse_unrecorded_samples(leg_dir: Path, n_stored: int, problems: list[str]) -> None:
    from cufep.sampling.storage import ConditionsError

    raise ConditionsError(
        f"the {n_stored} iterations of samples in {leg_dir / 'hrex'} were written by a version of cuFEP that did not "
        f"record the conditions they were made under, and they are not what this run asks for ({'; '.join(problems)}). "
        "They are left as they are and can be analysed (cufep analyze). With these settings the leg has to be "
        "started anew with --reschedule (the samples it has are kept in previous_<n>/), or the calculation needs a "
        "new output.dir.")


def run_record_of(result: dict | None, leg_dir: Path | None = None) -> dict:
    """The record of the run in a leg's result; for a result of a version that kept none, what its
    fields give (its notes without those of the analysis); for no result, what the path gives."""
    if result and isinstance(result.get("run"), dict):
        return result["run"]
    record = dict(_leg_identity(leg_dir)) if leg_dir is not None else {}
    if result:
        structure = set((result.get("structure") or {}).get("warnings", []))
        record.update({key: result[key] for key in _RUN_KEYS if key in result})
        record["notes"] = [
            n for n in result.get("notes", []) if not n.startswith(_ANALYSIS_NOTES) and n not in structure
        ]
    return record


def result_from_samples(leg_dir: Path, analysis, run: dict, samples: dict | None = None, schedule=None,
                        n_equilibration: int | None = None) -> dict:
    """The result of a leg from the samples in its directory, whatever the leg is: a hybrid transformation
    (:func:`cufep.rbfe.leg.hybrid_leg_result`), a leg of the ABFE (:func:`leg_result_from_samples`), or
    one that confines the receptor
    (:func:`cufep.receptor_cycle.receptor_leg_result`; the record of its run, or its directory, names it). The
    one way for a result that is made again and for ``cufep analyze`` (review of 8266aef: both took every leg
    for a leg of the ABFE)."""
    from cufep.engine.protocol import HYBRID
    from cufep.receptor_cycle import LEGS, receptor_leg_result
    from cufep.sampling.storage import read_samples

    if samples is None:
        samples = read_samples(leg_dir / "hrex")
    if _sample_protocol(samples) == HYBRID:
        from cufep.rbfe.leg import hybrid_leg_result

        # Before a first result use Job.tag from the samples. This also identifies an archived leg.
        if "edge" not in run:
            import re

            run = dict(run)
            run["edge"] = run.pop("ligand", None)
            tag = re.fullmatch(r"(.+)/r(\d+)/(solvent|complex)", str(samples["attrs"].get("leg", "")))
            if tag:
                run.update(edge=tag[1], repeat=int(tag[2]), leg=tag[3])
        made = hybrid_leg_result
    else:
        name = run.get("leg") or Path(leg_dir).name
        made = receptor_leg_result if name in LEGS else leg_result_from_samples
    return made(leg_dir, analysis, run, samples=samples, schedule=schedule, n_equilibration=n_equilibration)


def leg_result_from_samples(leg_dir: Path, analysis, run: dict, samples: dict | None = None, schedule=None,
                            n_equilibration: int | None = None) -> dict:
    """The result of a leg of the ABFE from the samples in its directory. Needs no GPU.

    The analysis of the samples is that of every leg (:func:`cufep.engine.leg.path_result`): the free energy
    along the path of the leg, here the free energy of decoupling (``delta_g_decouple``), with its checks.
    ``analysis`` gives the settings of :func:`analysis_settings` (a whole configuration, or its ``analysis``
    section alone) and nothing else of a configuration enters; ``run`` holds what only the run of the leg knows
    (:data:`_RUN_KEYS` and its notes). The notes of the pre-equilibration and of the restraint are made from the
    files of the leg (:func:`notes_of_leg_files`). The ABFE adds what its restraint and its moves of water give:
    the release of the restraint, the end the ligand is decoupled to, the symmetry number, the numbers of the
    moves and what the grand canonical moves were made with (:func:`water_moves_of`). The same function serves
    a leg that has just been sampled, ``cufep analyze``, and a result that is made again because the method or
    the settings of the analysis have changed.
    """
    from cufep.engine.leg import path_result

    path, of = path_result(leg_dir, analysis, run, {"ligand": run.get("ligand")}, samples=samples,
                           schedule=schedule, n_equilibration=n_equilibration, files=notes_of_leg_files)
    release, release_analytical = restraint_release_of(leg_dir, of["attrs"], of["temperature"])
    result = {}
    for key, value in path.items():
        # the free energy along the path of a leg of the ABFE: decoupling with the full LJ range
        result["delta_g_decouple" if key == "delta_g" else key] = value
        if key == "restraint_choice":
            result.update({
                "restraint_release": release, "restraint_release_analytical": release_analytical,
                # the end the ligand is decoupled to: with the electrostatics inside it kept, or annihilated
                "annihilate_electrostatics": electrostatics_annihilated(of["conditions"]),
                # ... and with the proper torsions about its rotatable bonds kept (off), or scaled to zero
                "torsion_softening": torsion_softening_of(of["conditions"]),
                "ligand_symmetry_number": run.get("ligand_symmetry_number", 1)})
        elif key == "start_configurations":
            # the water relocation moves and the grand canonical moves of water of the production that is
            # analysed, by lambda window (None: none)
            result["relocation_mc"] = relocation_numbers(of["samples"], of["first"])
            result["gcmc"] = gcmc_numbers(of["samples"], of["first"])
            # and what the samples were made with: whether the leg made the grand canonical moves, and with which
            # excess chemical potential and standard volume of water. The complex legs of the repeats of a ligand
            # must agree in it before they are combined (water_moves_differences; issue #20)
            result["water_moves"] = water_moves_of(of["attrs"].get("conditions"))
    charge = _counterions_of_samples(leg_dir, of["conditions"])
    if charge or "ion_distances" in of["samples"]:
        from cufep.alchemy.charge import distance_statistics

        distances = distance_statistics(of["samples"], of["first"])
        if not charge:
            raise WorkflowError(f"{leg_dir}: missing counterion records")
        result["charge"] = dict(charge, distances=distances)
        check_charged_windows(leg_dir, result)
    confined = receptor_restraint_of_samples(leg_dir, of["conditions"])
    if confined is not None:
        # a complex leg whose samples were made with the receptor confined: the restraint it was confined by.
        # Its free energy is a binding free energy only with the two terms of the legs that switch that
        # restraint on (cufep.receptor_cycle.receptor_terms); every other result has no such key
        result["receptor_restraint_sha256"] = confined
    tracking = exchange_tracking_of(leg_dir, of["samples"], of["first"])
    if tracking is not None:
        # a leg that recorded the torsions of the ligand (sampling.record_torsions): what its replicas did with
        # them, as numbers (cufep.analysis.exchange_tracking); every other result has no such key
        result["exchange_tracking"] = tracking
    if "site" in of["samples"] and (Path(leg_dir) / SITE_RECORD).exists():
        from cufep.analysis.gamd import pocket_chi1

        chi1 = pocket_chi1(of["samples"], of["first"], _read_json(Path(leg_dir) / SITE_RECORD) or {})
        if chi1 is not None:
            result["pocket_chi1"] = chi1
    drifted = restraint_drift_of(leg_dir, of["samples"], of["first"])
    if drifted is not None:
        # a complex leg with a restraint between groups (restraints.type: lddm): how far its six coordinates
        # are from the centres of the springs in every lambda window, as numbers
        # (cufep.analysis.restraint_drift); every other result has no such key
        result["restraint_drift"] = drifted
    return result


def receptor_restraint_of_samples(leg_dir: Path, conditions: dict | None) -> str | None:
    """The checksum of the restraint on the receptor that the samples of a leg were made with
    (``receptor_reorganization.mode: confine_release``), from the file of the leg; None for samples that were
    made without one. Samples that record the setting need the file."""
    settings = (conditions or {}).get("settings")
    if not (isinstance(settings, dict) and settings.get("receptor_reorganization")):
        return None
    from cufep.receptor_cycle import RESTRAINT_FILE, restraint_digest

    found = leg_files(leg_dir)[RESTRAINT_FILE]
    if found is None:
        raise WorkflowError(f"the samples in {leg_dir} were made with the receptor confined, but {RESTRAINT_FILE} "
                            "of the leg is not there: its result cannot say which restraint that was")
    return restraint_digest(_read_json(found) or {})


def start_configurations_of(leg_dir: Path) -> str | None:
    """How the lambda windows of a leg got the configurations its replicas started from, as the
    record says that is written with the start configurations (``start_configs.npz``). None for a
    leg of an earlier version, whose files do not say it: the record of an adaptive schedule
    tells whether its precalculation had workers (one: every window from the end of the one
    before it; several: a walk), but not whether the start configurations the leg has were made
    by that precalculation. A schedule that was given (``lambda_schedule.file``, also one frozen
    from another run, which keeps the record of that run) got them from a walk through its
    windows (review of dd075d6: such a leg was said to be "walk" or "sequential")."""
    file = Path(leg_dir) / "start_configs.npz"
    if file.exists():
        try:
            made = start_record_of(file)
            if "start_configurations" in made:
                walk = f", {made['walk_ps']:g} ps in each window" if "walk_ps" in made else ""
                # windows started as a precalculation starts them: the MD each window then had
                more = f", then {made['window_md_ps']:g} ps in each window" if "window_md_ps" in made else ""
                # another configuration than the end of the pre-equilibration (lambda_schedule.start_from)
                begun = made.get("start_from")
                where = f", from {begun['configuration']}" if isinstance(begun, dict) and "configuration" in begun \
                    else ""
                # windows started from MD at the decoupled end (lambda_schedule.decoupled_end_start)
                end = made.get("decoupled_end_start")
                # (of a precalculation: those of the windows it started with)
                last = (f"; the last {end['windows']} windows"
                        + (f" of {end['windows_of']}" if "windows_of" in end else "")
                        + f" from {end['end_md_ps']:g} ps of MD at the decoupled end and a walk back, then "
                        f"{end['window_md_ps']:g} ps in each"
                        if isinstance(end, dict) and "windows" in end else "")
                return f"{made['start_configurations']}{walk}{more}{where}{last}"
        except (OSError, ValueError, KeyError):
            pass
    return None


def overlap_below_level(result: dict, cfg) -> list[dict]:
    """Where the overlap of neighbouring lambda windows of a leg is below ``analysis.min_overlap``,
    the check behind NOT RELIABLE (:func:`leg_quality`): for all iterations and for the samples the
    free energy is estimated from (``of``, as the check's ``below`` names them), the overlap, the
    pair of windows with the lowest one, its stage and its two lambda values. Empty if the leg
    meets the level. The summary of a ligand keeps it, so that the benchmark report can say where."""
    ov = leg_quality(result["analysis"], cfg)["overlap"]
    used = ov.get("used")
    checks = [("all iterations", ov, not ov.get("all_ok", ov["ok"])),
              ("the samples of the estimate", used, bool(used) and used["ok"] is False)]
    windows = result.get("lambda_windows") or {}
    out = []
    for of, check, below in checks:
        if not below:
            continue
        pair = check.get("windows")
        where = None if not pair else window_stage(windows, pair[0])
        out.append({"of": of, "overlap": check["lowest"], "windows": pair,
                    "stage": None if where is None else where[0],
                    "lambda": None if where is None else [where[1], where[2]]})
    return out


def quality_warnings(result: dict, cfg, command: str = "cufep run CONFIG --ligand NAME") -> list[str]:
    """Warnings about a finished leg, from its checks. None of them changes what is run.

    The verdicts are the two checks of :func:`cufep.analysis.mbar.quality_checks`, made again from
    the numbers of the analysis with the levels of this run, whatever version wrote the result:
    the overlap of neighbouring lambda windows comes first (below the level, the free energy is
    NOT RELIABLE), then the number of uncorrelated samples. The other messages are notes on the
    analysis, not verdicts.
    """
    cfg = getattr(cfg, "analysis", cfg)            # the whole configuration or its analysis section
    a = result["analysis"]
    q = leg_quality(a, cfg)
    leg = result.get("leg", "LEG")
    windows = result.get("lambda_windows") or {}
    longer = f"{command} --leg {leg} --production-ns NS (or sampling.production_ns)"

    def place(k: int) -> str:
        where = window_stage(windows, min(k, max(0, a.get("n_states", k + 2) - 2)))
        return "" if where is None else f" ({where[0]} stage)"

    def pair(k: int) -> str:
        where = window_stage(windows, k)
        return "" if where is None else f" ({where[0]} stage, lambda {where[1]:g} and {where[2]:g})"

    out = []
    if a.get("not_determined"):
        # the leg has no free energy; the ligand counts it as failed (combine_ligand)
        out.append(f"NO FREE ENERGY: {a['not_determined']}. Give the lambda windows more overlap and run this "
                   f"leg again: {command} --leg {leg} --reschedule")
    ov = q["overlap"]
    all_ok = ov.get("all_ok", ov["ok"])            # the matrix of all iterations, equal numbers per window
    more_windows = (f"lambda_schedule.adaptive.initial_windows, or lambda_schedule.windows with mode: fixed) "
                    f"and run this leg again: {command} --leg {leg} --reschedule")
    if not all_ok:
        lowest = "not defined" if ov["lowest"] is None else f"{ov['lowest']:.3f}"
        if ov.get("windows"):
            k = ov["windows"][0]
            between = f"between lambda windows {k} and {k + 1}{pair(k)}"
        else:                                      # a result that records the lowest overlap only
            between = "between two neighbouring lambda windows"
        out.append(f"NOT RELIABLE: the overlap {between} is {lowest}, below {cfg.min_overlap:g}. Give that stage "
                   f"more lambda windows ({more_windows}")
    used = ov.get("used")
    if used and used["ok"] is False and not (not all_ok and used["windows"] == ov["windows"]):
        k = used["windows"][0]
        counts = "" if not used.get("samples") else (f"; window {k} gives it {used['samples'][0]} samples and window "
                                                     f"{k + 1} gives {used['samples'][1]}")
        out.append(f"NOT RELIABLE: among the samples the free energy is estimated from, the overlap between lambda "
                   f"windows {k} and {k + 1}{pair(k)} is {used['lowest']:.3f}, below {cfg.min_overlap:g}"
                   f"{counts}. A longer production gives a slow window more samples: {longer}. More lambda windows "
                   f"in that stage also raise it: change lambda_schedule and run the leg again with --reschedule")
    smp = q["samples"]
    if smp["ok"] is False:
        towards = {-1: "previous", 1: "next"}.get(smp.get("neighbour"), "next")
        kept = "" if smp.get("kept") is None else f" and gives MBAR {smp['kept']} samples"
        out.append(f"few independent samples: lambda window {smp['window']}{place(smp['window'])} has "
                   f"{smp['fewest']:.0f}{kept} (its energy difference to the {towards} window is correlated over "
                   f"{smp['statistical_inefficiency']:.0f} iterations); {smp['threshold']:g} are recommended for MBAR "
                   f"(Mey et al. 2020). The free energy and its uncertainty rest on these samples. A longer production "
                   f"gives more: {longer}")
    if a.get("delta_g_error_note"):
        out.append("the standard error of this leg is the analytical one of MBAR and the tail correction, which takes "
                   f"the samples as independent of each other ({a['delta_g_error_note']}). A longer production allows "
                   f"the error from time blocks: {longer}")
    if a.get("parts_not_determined"):
        shown = a["parts_not_determined"]
        out.append(f"parts of the production without an estimate ({len(shown)}; they are not shown in analysis.png): "
                   + "; ".join(shown[:3]) + ("; ..." if len(shown) > 3 else ""))
    if a.get("parts_below_level"):
        shown = a["parts_below_level"]
        out.append(f"parts of the production whose lambda windows overlap below the level of a reliable estimate "
                   f"({len(shown)}; their estimates are shown in analysis.png and rest on too little overlap): "
                   + "; ".join(shown[:3]) + ("; ..." if len(shown) > 3 else ""))
    return out


def run_leg_safe(job: LegJob) -> dict:
    """``run_leg`` that records failures instead of raising (:func:`run_safely`)."""
    return run_safely(job, run_leg)


def run_safely(job, run) -> dict:
    """``run(job)`` for any leg, ABFE, relative or of the receptor, begun (:func:`begin_leg`) and with its failure
    recorded instead of raised (for the job processes, and the legs run one after the other on the CPU): a record
    that cannot be written is said in what is returned, and the legs after it run (review of d78e2a8: one stopped the
    legs after it). The one runner of every kind of leg. A leg the scheduler began keeps the id of that start
    (:func:`begin_leg`); a start that fails leaves an earlier result where it is, as the scheduler does (review of
    180eaec: it was deleted as the result of a run that failed)."""
    scheduled = getattr(job, "control", None) is not None and not getattr(job, "inline", False)
    keep = getattr(job, "start_id", None) if scheduled else None
    try:
        # (each of its operations tried three times there: an independent review of 4bdb3df, review of 499b243)
        begin_leg(job.leg_dir, job, start_id=keep)
    except RootRecordError:
        raise                           # (the record at the root stops the run, never a failure of this leg)
    except Exception as exc:  # noqa: BLE001
        return _failed(job, f"the start of this leg could not be recorded ({type(exc).__name__}: {exc}); it was not "
                            "started", None, drop_result=False)
    try:
        return run(job)
    except Exception as exc:  # noqa: BLE001
        return _failed(job, f"{type(exc).__name__}: {exc}", exc, drop_result=True)


def _failed(job, message: str, exc, drop_result: bool) -> dict:
    """The error of a leg recorded (:func:`write_leg_error`) and returned; one that cannot be written is returned."""
    trace = traceback.format_exc(limit=12)
    try:
        err = write_leg_error(job.leg_dir, message, job, trace, exc=exc, drop_result=drop_result)
    except OSError as again:
        err = dict(job.identity(), error=message, traceback=trace, not_written=str(again)[:300])
    say(f"[{job.tag}] FAILED: {err['error']}")        # (a line that cannot be printed changes nothing)
    return err


# =============================================================================== combination
#: What the legs of a binding free energy must have in common: the key in a leg's result and how
#: a message names it. A complex and a solvent leg, and the repeats of a ligand, are legs of one
#: thermodynamic cycle only under the same temperature and with the same correction for the
#: dispersion tail, and only if the ligand they decouple ends as the same molecule: with the
#: electrostatics inside it kept in both, or annihilated in both. Backend, time step, number of
#: lambda windows, lengths, REST2, the soft-core (which acts between the ends only) and the kind
#: of barostat may differ between the legs and are not listed. The grand canonical moves of water,
#: which the complex leg alone makes, are compared among the complex legs
#: (:func:`water_moves_differences`).
CYCLE_CONDITIONS = (("temperature_K", "temperature (K)"), ("pressure_bar", "pressure (bar)"),
                    ("prepared_systems_sha256", "prepared systems (input, force field, solvation)"),
                    ("lrc_method", "correction for the dispersion tail"),
                    ("lrc_long_cutoff_nm", "outer radius of the tail correction (nm)"),
                    ("annihilate_electrostatics", "electrostatics inside the ligand annihilated"),
                    ("torsion_softening", "proper torsions about the rotatable bonds of the ligand at its "
                                          "decoupled end (off: kept, rotatable: scaled to zero)"))
#: what a result that does not record a condition was made with: the only treatment there was
#: before the condition existed. Such a result is compared by it, not left uncompared (a leg
#: with annihilated electrostatics and an earlier result of the other leg would else be combined
#: with a warning)
CYCLE_CONDITION_DEFAULTS = {"annihilate_electrostatics": False, "torsion_softening": "off"}
#: conditions that count only for some legs: the outer radius enters the correction by
#: reweighting alone (the isotropic correction and no correction do not depend on it)
CYCLE_CONDITION_APPLIES = {"lrc_long_cutoff_nm": lambda result: result.get("lrc_method") == "reweight"}


def record_digest(record: dict | None) -> str | None:
    """A short digest of a record of settings (None for none), to compare two of them."""
    import hashlib

    if record is None:
        return None
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()[:16]


def refresh_leg_result(leg_dir: Path, analysis, log=print) -> str:
    """Make the result of a finished leg again from its samples if it was analysed otherwise than
    this run analyses: by another version of the method or with other settings.

    A leg that this run did not sample keeps the result of an earlier run, and that must not be
    combined with a leg analysed in another way. Returns "current", "reanalysed", "stale" (the
    result could not be made again; it is left as it is and :func:`combine_ligand` says so) or
    "not finished". The result that is replaced is kept as ``result.replaced.json``.
    """
    from cufep.receptor_cycle import analysis_of_leg

    log = never_raising(log)            # (no decision depends on a line of the log)
    state, data = leg_state(leg_dir)
    if state != "finished":
        return "not finished"
    # (the settings of the analysis of this leg: for a leg that confines the receptor without the tail correction)
    analysis = analysis_of_leg(analysis, data.get("leg") or leg_dir.name)
    if data.get("analysis_record") == analysis_record(analysis):
        return "current"
    where = "/".join(leg_dir.parts[-3:])
    try:
        # (looked at as every record: a look that missed them once is no absence; review of 4b61933)
        if not is_there(leg_dir / "hrex" / "samples.h5"):
            raise WorkflowError("its samples are not there")
        result = result_from_samples(leg_dir, analysis, run_record_of(data, leg_dir))
    except Exception as exc:  # noqa: BLE001  whatever keeps the samples from being analysed
        log(f"{where}: the result of this leg is of another analysis ({analysis_differences(data, analysis)}) and "
            f"could not be made again from its samples: {type(exc).__name__}: {exc}")
        return "stale"
    # the result in place stays valid until the new one is complete: it is copied aside, and the new
    # one replaces it in one step (review of PR 1: moved aside first, a failed write left the leg with
    # no result, and the next run read it as not finished)
    # the result made again is of the start the result it replaces is of (an independent review of 4bdb3df: without
    # it, a marker of that start left beside it made the leg one interrupted). Both writes are tried as every record
    # (review of 4b61933); one that still fails is raised, and the result in place stays (review of PR 1)
    made = dict(result, start_id=data["start_id"]) if data.get("start_id") else result
    tried(lambda: publish(leg_dir / "result.replaced.json", lambda tmp: shutil.copy2(leg_dir / "result.json", tmp)),
          "the copy of the result it replaces", lambda line: None)
    tried(lambda: _write_json(leg_dir / "result.json", made), "the write of the result made again", lambda line: None)
    log(f"{where}: the result of this leg was of another analysis ({analysis_differences(data, analysis)}); it has "
        "been made again from the samples, and the one it replaces is kept as result.replaced.json")
    return "reanalysed"


def analysis_differences(result: dict, analysis) -> str:
    """How the analysis behind a leg's result differs from the one of this run, in words ("" if not)."""
    return record_differences(result.get("analysis_record"), analysis_record(analysis))


def record_differences(stored: dict | None, current: dict) -> str:
    """How the analysis record ``stored`` of a leg's result differs from ``current``, the record of
    the run that combines it, in words ("" if not)."""
    if stored == current:
        return ""
    if not stored:
        return f"made before the version of the analysis was recorded; this run uses version {current.get('version')}"
    if stored.get("version") != current.get("version"):
        return f"version {stored.get('version')} of the analysis; this run uses version {current['version']}"
    return "; ".join(settings_differences({k: v for k, v in stored.items() if k != "version"},
                                          {k: v for k, v in current.items() if k != "version"}))


def samples_analysis_problems(leg_dir: Path, analysis) -> list[str]:
    """Why the samples of a leg directory cannot give a result with the settings ``analysis``,
    found by the functions of the analysis itself (:func:`analysis_problems`, then the production
    from the stored boundary to the stored end and the tail correction of it) without solving
    MBAR; empty if they can."""
    from cufep.analysis.mbar import MIN_INDEPENDENT_SAMPLES, NoCorrection, tail_series
    from cufep.sampling.storage import equilibration_boundary, read_samples

    samples = read_samples(leg_dir / "hrex")
    attrs = samples["attrs"]
    problems = analysis_problems(attrs, analysis)
    if problems:
        return problems
    boundary = equilibration_boundary(attrs, leg_dir)
    if boundary is None:
        return ["they do not record where their production begins"]
    boundary = production_start(samples, boundary, analysis)[0]
    n = int(samples["u"].shape[0]) - boundary
    if n < MIN_INDEPENDENT_SAMPLES:
        return [f"they hold {max(0, n)} iterations of production"]
    a = getattr(analysis, "analysis", analysis)
    try:
        series = tail_series(samples, a.lrc, boundary, n, float(attrs.get("temperature_K", 298.15)))
    except NoCorrection as exc:
        return [str(exc)]
    why = series.estimate(np.ones(series.values.size, dtype=bool))[3]
    return [f"the tail correction of their production cannot be estimated: {why}"] if why else []


def check_charged_windows(leg_dir: Path, result: dict) -> None:
    """Even without the sample files, a charged result must cover all sampled states and sites."""
    from cufep.alchemy.charge import require_charge

    try:
        record = result["charge"]
        sites, windows = record["sites"], record["windows"]
        counterion = sites["method"] == "counterion"
        boosted = record.get("boosted_states", 0) if counterion else 0
        if not windows or len(windows) != result["n_states"] + boosted:
            raise ValueError("inconsistent window count")
        if sites["method"] == "none":
            from cufep.rbfe.charge import check_uncompensated_windows

            if "edge" not in result or record.get("distances") is not None:
                raise ValueError("only an uncompensated RBFE edge may omit compensation")
            check_uncompensated_windows(sites, windows)
            return
        for window in windows:
            require_charge(window["total_charge_e"])
            fields = ("lambda_electrostatics", "ligand_charge_e") if counterion else ("lambda",)
            if not all(math.isfinite(window[k]) for k in (*fields, "rest2_scale")):
                raise ValueError("invalid state")
        if sites["method"] == "mapped_core":
            return
        distances = record["distances"]
        if (not sites["atoms"] or len(distances) != len(windows)
                or any(len(row) != len(sites["atoms"]) for row in distances)):
            raise ValueError("inconsistent ion distance records")
        for row in distances:
            for site in row:
                for measurement in (site["separation_nm"], site["z_nm"]):
                    if measurement["count"] != result["analysis"]["n_iterations_used"] or not all(
                            math.isfinite(measurement[k]) for k in ("min", "mean", "max")):
                        raise ValueError("invalid ion distance statistics")
    except (KeyError, TypeError, ValueError) as exc:
        raise WorkflowError(f"{leg_dir}: missing or inconsistent charged windows ({exc})") from exc


def _check_prepared_counterions(leg_dir: Path, charge: dict | None) -> None:
    """In a run directory each repeat must refer to the same prepared ions. Archives stand alone."""
    leg_dir = Path(leg_dir)
    if leg_dir.name not in ("complex", "solvent") or not leg_dir.parent.name.startswith("repeat_"):
        return
    prep = _read_json(leg_dir.parent.parent / "prep" / "prep.json")
    if prep is not None and ((prep.get("charge") or {}).get(leg_dir.name) != (charge or {}).get("sites")):
        raise WorkflowError(f"{leg_dir}: the counterions differ from the prepared system")


def _counterions_of_samples(leg_dir: Path, conditions: dict) -> dict | None:
    charge = None
    settings = conditions.get("settings") or {}
    if ("charge_totals_e" in conditions or "charge" in settings
            or (settings.get("alchemy") or {}).get("charge_change") == "counterion"):
        from cufep.alchemy.counterion import from_conditions

        try:
            charge = from_conditions(conditions)
            if charge and conditions.get("boosted_states"):
                charge["boosted_states"] = conditions["boosted_states"]
        except (KeyError, ValueError, TypeError) as exc:
            raise WorkflowError(f"{leg_dir}: invalid counterion samples ({exc})") from exc
    _check_prepared_counterions(leg_dir, charge)
    return charge


def with_cycle_conditions(leg_dir: Path, data: dict) -> dict:
    """The result ``data`` of a leg with the condition of the cycle that it lacks and that its
    samples record: whether the electrostatics inside the ligand were annihilated.

    A result has the key since the setting exists; one written without it is of a version that
    had only the electrostatics kept, unless that version analysed again the samples of a later
    one (review of 2861b93: such a result of annihilated samples was read as "kept", and combined
    with a leg that had kept them). So the samples are asked where the result does not say, by
    the check before a run and by the combination alike; a leg whose samples are gone, or record
    no conditions, was made with the electrostatics kept (:data:`CYCLE_CONDITION_DEFAULTS`)."""
    from cufep.sampling.storage import StorageError, recorded_conditions

    _check_prepared_counterions(leg_dir, data.get("charge"))
    if "charge" in data:
        check_charged_windows(leg_dir, data)
    try:
        conditions = recorded_conditions(Path(leg_dir) / "hrex", require_if_present="charge" in data)
    except StorageError as exc:
        raise WorkflowError(f"{leg_dir}: cannot check counterion conditions ({exc})") from exc
    if conditions is None:
        return data
    # A complete record of the other cycle conditions does not imply a neutral leg.
    expected = _counterions_of_samples(leg_dir, conditions)
    recorded = {k: v for k, v in data["charge"].items() if k != "distances"} if "charge" in data else None
    if expected != recorded:
        raise WorkflowError(f"{leg_dir}: the counterions in the result differ from those in the samples")
    # (the same for the torsions about the rotatable bonds of the ligand, a condition since they can be softened)
    lacking = {"annihilate_electrostatics": electrostatics_annihilated(conditions),
               "torsion_softening": torsion_softening_of(conditions)}
    return dict(data, **{key: value for key, value in lacking.items() if data.get(key) is None})


def combined_record(leg_dir: Path, data: dict, cfg: Config) -> tuple[dict, list[str]]:
    """What a finished leg that a run does not sample will be combined with at the end of that run,
    and why it could not be: its result as it is, if it was analysed as this run analyses or its
    samples are gone; else the result its samples will give when they are analysed again
    (:func:`refresh_leg_result`): temperature and pressure of the samples, the correction of this
    run, the outer radius the samples recorded, the grand canonical moves of water they were made with."""
    from cufep.sampling.storage import stored_attributes

    n_stored, attrs = stored_attributes(leg_dir / "hrex")
    if data.get("analysis_record") == analysis_record(cfg) or n_stored == 0:
        return with_cycle_conditions(leg_dir, data), []
    conditions = attrs.get("conditions") if isinstance(attrs.get("conditions"), dict) else {}
    record = {key: data.get(key) for key, _name in CYCLE_CONDITIONS}
    record["charge"] = _counterions_of_samples(leg_dir, conditions)
    record.update(temperature_K=attrs.get("temperature_K"), pressure_bar=pressure_of_samples(conditions),
                  lrc_method=cfg.analysis.lrc, lrc_long_cutoff_nm=recorded_tail_radius(attrs),
                  annihilate_electrostatics=electrostatics_annihilated(conditions),
                  torsion_softening=torsion_softening_of(conditions),
                  # (as leg_result_from_samples records them)
                  water_moves=water_moves_of(attrs.get("conditions")))
    return record, samples_analysis_problems(leg_dir, cfg)


def check_partner_legs(lig_dir: Path, ligand_name: str, selected: set, repeats: int, cfg: Config,
                       prep_info: dict | None = None) -> None:
    """Before a leg is sampled: the finished legs it will be combined with and that this run does
    not sample must be legs of the same thermodynamic cycle as the ones this run makes.

    Each of them is taken as it will be combined (:func:`combined_record`: its result, or what its
    samples give when they are analysed again), and compared with what the legs of this run will
    record by the rule of the combination itself (:func:`cycle_differences`, and for the complex
    legs :func:`water_moves_differences`: the complex legs this run samples make the grand
    canonical moves of water of its configuration, or none); samples that cannot be analysed with
    the settings of this run are named too. ``selected`` holds the (repeat, leg) of this ligand
    that the run samples, ``prep_info`` the record of its prepared systems if they exist. Raises
    WorkflowError with what differs, before any time is spent on a leg whose result could not be
    used.
    """
    own = {
        "charge": {"sites": prep_info["charge"]["complex"]} if (prep_info or {}).get("charge") else None,
        "temperature_K": float(cfg.thermodynamics.temperature_K),
        "pressure_bar": float(cfg.thermodynamics.pressure_bar),
        "prepared_systems_sha256": record_digest((prep_info or {}).get("made_from")),
        "lrc_method": cfg.analysis.lrc,
        "lrc_long_cutoff_nm": float(cfg.analysis.lrc_cutoff_nm),
        "annihilate_electrostatics": bool(cfg.alchemy.annihilate_electrostatics),
        "torsion_softening": str(cfg.alchemy.torsion_softening),
    }
    legs, differing = [("the legs this run samples", own)], []
    complex_legs = []                          # (name, grand canonical moves of water) of the complex legs alone
    if any(leg == "complex" for _r, leg in selected):
        # what the samples of a complex leg of this run will record of the moves (samples_settings)
        complex_legs.append(("the complex legs this run samples", water_moves_of(
            {"settings": {"gcmc": gcmc_record(cfg)} if gcmc_in(cfg, "complex") else {}})))
    for r in range(repeats):
        for leg in ("complex", "solvent"):
            if (r, leg) in selected:
                continue
            leg_dir = lig_dir / f"repeat_{r}" / leg
            state, data = leg_state(leg_dir)
            if state != "finished":
                continue
            where = f"the {leg} leg of repeat {r} (finished, not part of this run)"
            record, problems = combined_record(leg_dir, data, cfg)
            if own["charge"] is not None:
                actual = (record.get("charge") or {}).get("sites")
                if actual != prep_info["charge"][leg]:
                    differing.append(f"{where}: counterions differ from the prepared system")
            legs.append((where, record))
            if leg == "complex":
                complex_legs.append((where, water_moves_of_leg(record, leg_dir)))
            differing += [f"{where} has samples that cannot be analysed with the settings of this run: {problem}"
                          for problem in problems]
    differing = cycle_differences(legs)[0] + water_moves_differences(complex_legs)[0] + differing
    if differing and selected and len(legs) > 1:
        raise WorkflowError(
            f"{ligand_name}: the legs this run would sample could not be combined with the legs the ligand already "
            f"has ({'; '.join(differing)}). Nothing was run. Use the settings of the finished legs, or run all "
            "legs of the ligand under the new ones in a new output.dir.")


def error_from_time_blocks(result: dict) -> bool:
    """Whether the standard error of a leg's result is the one from time blocks."""
    a = result.get("analysis") or {}
    if "delta_g_error_from" in a:
        return a["delta_g_error_from"] == "time blocks"
    return isinstance(result.get("delta_g_error"), (int, float)) and bool(a.get("delta_g_error_n_blocks"))  # version 4


def cycle_differences(legs: list[tuple[str, dict]]) -> tuple[list[str], list[str]]:
    """What differs among leg results that are to be combined, and what could not be compared.

    ``legs`` holds (name of the leg in a message, its result). Returns two lists of sentences;
    the second names conditions that a result of an earlier version does not record. A condition
    of :data:`CYCLE_CONDITION_APPLIES` is compared among the legs it counts for.
    """
    from cufep.sampling.storage import _same

    differing, not_compared = [], []
    if any(result.get("charge") is not None for _, result in legs):
        from cufep.alchemy.counterion import cycle_identity

        def identity(result):
            record = result.get("charge")
            if record is None:
                return None
            sites = record["sites"]
            if "edge" not in result:
                return cycle_identity(sites)
            # RBFE checks each leg's site indices against its own preparation before combining.
            return {k: sites.get(k) for k in ("method", "formal_charges_e", "water", "ion", "sigma_nm_epsilon_kj_mol")}

        try:
            ions = [(where, identity(result)) for where, result in legs]
            if any(value != ions[0][1] for _, value in ions[1:]):
                differing.append("counterion: " + ", ".join(f"{where} {value}" for where, value in ions))
        except (KeyError, ValueError, TypeError) as exc:
            differing.append(f"invalid counterion record ({exc})")
    for key, name in CYCLE_CONDITIONS:
        applies = CYCLE_CONDITION_APPLIES.get(key, lambda _result: True)
        concerned = [(where, result) for where, result in legs if applies(result)]
        values = [(where, result.get(key) if result.get(key) is not None else CYCLE_CONDITION_DEFAULTS.get(key))
                  for where, result in concerned]
        known = [(where, value) for where, value in values if value is not None]
        missing = [where for where, value in values if value is None]
        if any(not _same(value, known[0][1]) for _where, value in known[1:]):
            differing.append(f"{name}: " + ", ".join(f"{where} {value}" for where, value in known))
        if missing:
            not_compared.append(f"{name}: not recorded for the {', the '.join(missing)}")
    return differing, not_compared


#: the unit of the free energies in the result of a leg, which every version of cuFEP has written there
#: (``units``); the combination of a ligand converts from it to kcal/mol (:data:`KCAL`)
LEG_RESULT_UNITS = "kJ/mol"
#: what the combination of a ligand compares among its legs beyond :data:`CYCLE_CONDITIONS`, by the names its
#: result records with them (``cycle_conditions``): the end the ligand is decoupled to
#: (:func:`decoupled_end_differences`), the unit of the results (:func:`units_differences`) and the grand
#: canonical moves of water of the complex legs (:func:`water_moves_differences`)
COMBINATION_CHECKS = ("decoupled_end", "units", "water_moves")


def compared_in_a_combination() -> list[str]:
    """What this version compares among the legs it combines, as the result of a ligand records it."""
    return [key for key, _name in CYCLE_CONDITIONS] + list(COMBINATION_CHECKS)


def units_differences(legs: list[tuple[str, dict]]) -> list[str]:
    """Why leg results cannot be combined for the unit of their free energies (empty if they can): a result that
    names no unit, or another one than cuFEP writes, has free energies of an unknown unit, and results in
    different units are not terms of one sum. ``legs`` as for :func:`cycle_differences`; the sentence names
    every leg with what its result says."""
    units = [(where, result.get("units")) for where, result in legs]
    if all(unit == LEG_RESULT_UNITS for _where, unit in units):
        return []
    said = ", ".join(f"{where} {unit if isinstance(unit, str) and unit else 'not recorded'}" for where, unit in units)
    return [f"unit of the free energies of a leg ({LEG_RESULT_UNITS} in every result cuFEP writes, from which the "
            f"combination converts): {said}"]


def recorded_decoupled_end(leg_dir: Path) -> dict:
    """What a leg that softens torsions records of the end its ligand is decoupled to (``path.json``,
    :func:`path_record`), for the comparison of the legs of a ligand: ``record`` (the version of the record;
    None: the directory has no record of a path with softened torsions), ``terms`` (every softened torsion term;
    None in a record of version 1), ``bonds`` ((the two ligand atoms of a rotatable bond, the number of softened
    terms about it)) and ``coefficients`` (:data:`DECOUPLED_END_COEFFICIENTS`; None in a record of version 1)."""
    file = Path(leg_dir) / PATH_RECORD
    record = _read_json(file) if file.exists() else None
    softened = record.get("softened_torsions") if isinstance(record, dict) else None
    if not isinstance(softened, dict) or (record.get("path") or {}).get("torsion_softening") != "rotatable":
        return {"record": None}
    version = int(record.get("record_version", 1))
    bonds = sorted((int(b["ligand_atoms"][0]), int(b["ligand_atoms"][1]), int(b["torsion_terms"]))
                   for b in softened.get("bonds", []))
    recorded = (record.get("decoupled_end") or {}).get("coefficients")
    if version < 2 or not isinstance(recorded, dict) or "terms" not in softened:
        return {"record": 1, "terms": None, "bonds": bonds, "coefficients": None}
    return {"record": version, "terms": list(softened["terms"]), "bonds": bonds,
            "coefficients": {name: float(recorded[name]) for name in DECOUPLED_END_COEFFICIENTS}}


#: the two ways the ends of the legs of a ligand are compared, as its result names them
#: (``decoupled_end_compared``): by a record of version 2 of every leg, or by what a record of version 1 holds
DECOUPLED_END_COMPARED = {
    "terms": "every softened torsion term (the four ligand atoms, periodicity, phase, force constant) and the "
             "coefficients of the decoupled end (" + ", ".join(DECOUPLED_END_COEFFICIENTS) + ")",
    "bonds": "the rotatable bonds and the number of softened torsion terms about each"}
#: how many softened terms that differ a message names
_TERMS_NAMED = 3


def _same_term_values(one: list, other: list) -> bool:
    """Whether two lists of (phase, force constant) are the same terms: the force constants as stored numbers
    are compared everywhere, the phases on the circle."""
    from cufep.sampling.storage import _same

    return len(one) == len(other) and all(
        _same(a[1], b[1]) and abs(math.remainder(a[0] - b[0], 2.0 * math.pi)) <= 1e-9
        for a, b in zip(one, other, strict=True))


def decoupled_end_differences(legs: list[tuple[str, Path, dict]]) -> tuple[list[str], list[str], dict | None]:
    """Whether the legs of a ligand decouple it to the same end, by what each recorded of its own System in the
    atom numbers of the prepared ligand (:func:`recorded_decoupled_end`; the atom numbers of a System are not read).

    ``legs`` holds (name of the leg in a message, its directory, its result with its conditions). Returns what
    differs (sentences that name the term or the coefficient, with what every leg has), what could not be
    compared, and how the ends were compared. Legs with a record of version 2 are compared term by term and in
    the coefficients of the end; if a leg has a record of version 1, all are compared by what that holds, the
    rotatable bonds and the number of terms about each, and the returned record says so.

    Nothing is compared, and the third value is None, unless every leg softens torsions. Legs that do not
    agree in that are named by :data:`CYCLE_CONDITIONS`. A leg that softens none has no softened term and ends
    where every such path ends (charges and Lennard-Jones interactions gone, every torsion kept), and its
    directory is not asked: a leg on the path of the first versions writes no record and can keep the one of
    samples it had before on another path."""
    from cufep.sampling.storage import _same

    softening = {result.get("torsion_softening") or CYCLE_CONDITION_DEFAULTS["torsion_softening"]
                 for _where, _leg_dir, result in legs}
    if softening != {"rotatable"}:
        return [], [], None
    ends = [(where, recorded_decoupled_end(leg_dir)) for where, leg_dir, _result in legs]
    missing = [where for where, end in ends if end["record"] is None]
    not_compared = ([f"softened torsions of the ligand at its decoupled end: not recorded for the "
                     f"{', the '.join(missing)} ({PATH_RECORD} of the leg is not there, or is not of its samples)"]
                    if missing else [])
    known = [(where, end) for where, end in ends if end["record"] is not None]
    by = "terms" if all(end["record"] >= 2 for _where, end in known) else "bonds"
    compared = {"by": by, "compared": DECOUPLED_END_COMPARED[by],
                "record_versions": {where: end["record"] for where, end in ends}}
    differing: list[str] = []
    if len(known) < 2:
        return differing, not_compared, compared
    if by == "bonds":
        bonds = sorted({bond[:2] for _where, end in known for bond in end["bonds"]})
        for i, j in bonds:
            counts = [(where, next((n for a, b, n in end["bonds"] if (a, b) == (i, j)), None)) for where, end in known]
            if len({n for _where, n in counts}) > 1:
                differing.append(f"softened torsion terms about the rotatable bond between the ligand atoms {i}-{j}: "
                                 + ", ".join(f"{where} {'no such bond' if n is None else n}" for where, n in counts))
        return differing, not_compared, compared
    for name in DECOUPLED_END_COEFFICIENTS:
        values = [(where, end["coefficients"][name]) for where, end in known]
        if any(not _same(value, values[0][1]) for _where, value in values[1:]):
            differing.append(f"coefficient {name} of the decoupled end: "
                             + ", ".join(f"{where} {value:g}" for where, value in values))
    # the terms of every leg by the torsion and its periodicity (a torsion can have several terms of one)
    by_term: list[dict[tuple, list]] = []
    for _where, end in known:
        grouped: dict[tuple, list] = {}
        for term in end["terms"]:
            grouped.setdefault((*term["ligand_atoms"], term["periodicity"]), []).append((term["phase"], term["k"]))
        by_term.append({key: sorted(values) for key, values in grouped.items()})
    unequal = [key for key in sorted({key for grouped in by_term for key in grouped})
               if any(not _same_term_values(grouped.get(key, []), by_term[0].get(key, [])) for grouped in by_term[1:])]

    def said(values: list) -> str:
        return " and ".join(f"(phase {phase:.6g} rad, force constant {k:.6g} kJ/mol)"
                            for phase, k in values) or "(no such term)"

    for *atoms, periodicity in unequal[:_TERMS_NAMED]:
        differing.append(
            f"softened torsion term about the ligand atoms {'-'.join(str(a) for a in atoms)} with periodicity "
            f"{periodicity}: " + ", ".join(f"{where} {said(grouped.get((*atoms, periodicity), []))}"
                                           for (where, _end), grouped in zip(known, by_term, strict=True)))
    if len(unequal) > _TERMS_NAMED:
        differing.append(f"{len(unequal) - _TERMS_NAMED} more softened torsion terms differ between the legs")
    return differing, not_compared, compared


def legs_with_a_result(lig_dir: Path, repeat: int) -> tuple[str, ...]:
    """The legs of a repeat that the combination of a ligand reads: the complex and the solvent leg, and the legs
    that confine the receptor where the repeat has their directories (:mod:`cufep.receptor_cycle`)."""
    from cufep.receptor_cycle import LEGS

    # (looked at as every record: a directory missed once is no leg gone; review of 499b243)
    return ("complex", "solvent", *(leg for leg in LEGS if is_there(Path(lig_dir) / f"repeat_{repeat}" / leg)))


def leg_digest(leg_dir: Path) -> str | None:
    """A digest of what a leg directory holds for the combination (:func:`leg_state`): the state of
    the leg and its result or error. Two digests differ whenever the leg would be combined otherwise."""
    state, data = leg_state(Path(leg_dir))
    return record_digest({"state": state, "data": data})


class FailedLeg(str):
    """The line that says a leg of this run failed, and which leg it is: ``unit`` (the ligand, or the edge),
    ``repeat`` and ``leg``. A plain string where a line is read; where results are combined, the leg it names counts
    as failed whatever its directory holds (:func:`failed_in_this_run`): its process may have been unable to set the
    result of an earlier run aside (review of 7703a82: an old result of a leg whose start could not be recorded was
    combined, and the run ended with 0)."""

    def __new__(cls, text: str, unit: str, repeat: int, leg: str):
        line = super().__new__(cls, text)
        line.unit, line.repeat, line.leg = str(unit), int(repeat), str(leg)
        return line


def legs_that_did_not_end_well(planned, jobs, results) -> list[tuple[str, int, str, str]]:
    """The legs a run was to run (``planned``: (unit, repeat, leg), the ligand or the edge) that did not end well in
    the batches that returned (``jobs`` and their ``results``, in order): ``(unit, repeat, leg, why)``, the error of
    one that failed, or that it did not run (a later batch that was not made or did not run). Settled as the batches
    return, before anything that may fail (a line of the log, a later batch, the analysis): every such leg is a
    failed leg of the run, in the combination of the run and of a set, also where the run raises later (review of
    499b243: the legs that confine the receptor, never run, and a leg whose error was lost to a failed line of the
    log, were combined from an earlier run)."""
    seen = {}
    for job, result in zip(jobs, results):
        key = (str(job.name), int(job.repeat), str(job.leg))
        seen[key] = None if "error" not in result else str(result.get("error"))
    out = []
    for unit, repeat, leg in planned:
        key = (str(unit), int(repeat), str(leg))
        if key not in seen:
            out.append((*key, "not run in this run (a batch of the legs of the run was not made or not run)"))
        elif seen[key] is not None:
            out.append((*key, seen[key]))
    return out


def record_not_run(lig_dir: Path, repeat: int, leg: str, why: str, log=print) -> dict | None:
    """Record a leg that a run was to run and did not run as failed, beside its directory and in it
    (:func:`write_leg_error`): what it holds of an earlier run is never combined with the legs of this run (review of
    499b243); its earlier result stays where it is. Returns the error where no record of it could be written (told to
    ``log``), for the record at the root (:func:`record_exclusions_at_root`), else None."""
    log = never_raising(log)            # (no decision depends on a line of the log)
    leg_dir = Path(lig_dir) / f"repeat_{int(repeat)}" / leg
    message = why if why.startswith("not run") else f"not run in this run: {why}"
    try:
        write_leg_error(leg_dir, message, drop_result=False)
        return None
    except Exception as exc:  # noqa: BLE001
        log(f"{leg_dir}: that it did not run could not be recorded ({type(exc).__name__}: {exc})")
        return {"leg": leg, "repeat": int(repeat), "error": message, "not_written": str(exc)[:300]}


def _kind_of(path: Path) -> str:
    """What is at ``path``, looked at as every record (:func:`presence`) without following a link: "directory",
    "file" or "link" at the first look that sees it; "absent" only where READ_ATTEMPTS looks find nothing
    (FileNotFoundError); "unknown" where READ_ATTEMPTS looks fail otherwise, a second apart (review of 7d6831a: an I/O
    error twice and then FileNotFoundError was taken for nothing there; an independent review of 9dca64f: one I/O
    error on a path that is not there was taken for one that cannot be told, and a ligand that ran in full stayed
    out)."""
    import stat

    absent, failed = 0, 0
    while True:
        try:
            mode = os.lstat(path).st_mode
        except FileNotFoundError:
            absent += 1
            if absent >= READ_ATTEMPTS:
                return "absent"
            continue
        except OSError:
            failed += 1
            if failed >= READ_ATTEMPTS:
                return "unknown"
            time.sleep(1.0)
            continue
        return "link" if stat.S_ISLNK(mode) else "directory" if stat.S_ISDIR(mode) else "file"




def _names_listed(path: Path) -> list[str] | None:
    """The names in a directory, listed as every record is looked at (:func:`presence`): [] only where READ_ATTEMPTS
    listings find no directory, None where READ_ATTEMPTS listings fail otherwise, a second apart."""
    absent, failed = 0, 0
    while True:
        try:
            return os.listdir(path)
        except FileNotFoundError:
            absent += 1
            if absent >= READ_ATTEMPTS:
                return []
        except OSError:
            failed += 1
            if failed >= READ_ATTEMPTS:
                return None
            time.sleep(1.0)


def repeat_numbers_listed(unit_dir: Path) -> set[int] | None:
    """The numbers of the repeats ``repeat_<n>`` the directory of a unit lists, in READ_ATTEMPTS listings taken
    together (each listed as every record is looked at): a repeat that one listing misses is in another (review of
    3a6c3ed). None where a listing cannot be made."""
    numbers: set[int] = set()
    for _listing in range(READ_ATTEMPTS):
        names = _names_listed(unit_dir)
        if names is None:
            return None
        numbers |= {int(name[len("repeat_"):]) for name in names
                    if name.startswith("repeat_") and name[len("repeat_"):].isdigit()}
    return numbers


def refuse_links_on_the_way(out_dir: Path, paths, inside: bool = True, units=(), repeats: int | None = None) -> None:
    """Every directory from the output directory down to each of ``paths`` (what a run is to write: the directory of a
    unit, its prepared systems, each repeat and leg it runs or analyses again), looked at as every record without
    following a link (:func:`_kind_of`), and with ``inside`` everything in each of them that is there (its samples
    among them, :func:`_links_inside`): one that is a link, no directory, or that cannot be told stops the run before
    anything is prepared or set aside (WorkflowError); one that is not there is made by the run. cuFEP makes no link.
    Reviews of f73730c and 5c7d93b: with the solvent leg of a ligand, a complex leg analysed again or the samples of a
    leg (hrex/) a link to another place, the run set aside, replaced or wrote what was there."""
    out_dir = Path(out_dir)
    looked: dict[Path, str] = {}
    walked: set[Path] = set()
    refused: list[str] = []
    for path in paths:
        here, reached = out_dir, True
        for part in Path(path).relative_to(out_dir).parts:
            here = here / part
            if here not in looked:
                looked[here] = _kind_of(here)
                if looked[here] not in ("directory", "absent"):
                    refused.append(f"{here} ({looked[here]})")
            if looked[here] != "directory":
                reached = False                     # (nothing below one that is not there, or refused)
                break
        if reached and inside and here not in walked:
            walked.add(here)
            refused += _links_inside(here)
    # and of each unit the run works on or combines (``units``: its directory, or (directory, repeats, legs not read)),
    # what its combination reads (_links_read_in_a_unit; reviews of 97b74b9 and 098f16a)
    for unit in units:
        where, numbers, skip = unit if isinstance(unit, tuple) else (unit, repeats, ())
        problem = unit_directory_problem(out_dir, where, numbers, skip)
        if problem is not None:
            refused.append(problem)
    if refused:
        raise WorkflowError("a directory the run is to write, or what it holds, is a link, no directory, or cannot be "
                            "looked at: " + "; ".join(refused[:5]) + (" ..." if len(refused) > 5 else "")
                            + ". Nothing was written: the run writes nothing through a link; make it a directory of "
                            "this output directory, or run in a new output.dir")


def _links_inside(directory: Path) -> list[str]:
    """What in ``directory``, at any depth, is a link or cannot be told: every entry listed (:func:`_names_listed`) and
    looked at as every record without following a link (:func:`_kind_of`, READ_ATTEMPTS looks), and only a directory
    gone into; [] where nothing is (review of 97b74b9: a look that failed once was taken for no link, and the samples
    were written where the link led)."""
    found: list[str] = []
    waiting = [Path(directory)]
    while waiting:
        here = waiting.pop()
        names = _names_listed(here)
        if names is None:
            found.append(f"{here} (cannot be listed)")
            continue
        for name in sorted(names):
            kind = _kind_of(here / name)
            if kind == "directory":
                waiting.append(here / name)
            elif kind in ("link", "unknown"):
                found.append(f"{here / name} ({kind})")
    return found


def unit_directory_problem(out_dir: Path, unit_dir: Path, repeats=None, skip=()) -> str | None:
    """Why what the directory of a unit (a ligand, an edge) holds is not that unit's: it, or a directory above it under
    the output directory (``edges/``), is a link, no directory, or cannot be looked at (:func:`_kind_of`); or what a
    combination of it reads is a link or cannot be looked at: its records, each ``repeat_<n>`` it reads (0 to
    ``repeats`` - 1, or every one there), each leg in it, and the records of each leg (:func:`_links_read_in_a_unit`).
    None where none is, or the unit is not there. Such a unit is neither combined nor written to (reviews of 5c7d93b
    and 97b74b9: the result of a set wrote a result where the link of an unselected ligand, or of its repeats, legs or
    results, led, and showed the dG of another for it); a repeat it does not read is not looked at (review of
    a75d8a3: a link at a repeat outside the plan is no reason to leave the unit out)."""
    here = Path(out_dir)
    for part in Path(unit_dir).relative_to(out_dir).parts:
        here = here / part
        kind = _kind_of(here)
        if kind == "absent":
            return None
        if kind == "unknown":
            # (one that cannot be told is a read that failed, not a link: the reader stops, and writes nothing;
            # review of 97b74b9, a path that could not be looked at had the tables of the directory written again)
            raise WorkflowError(f"{here} cannot be looked at in {READ_ATTEMPTS} attempts: no table is made without it")
        if kind != "directory":
            what = {"link": "a link"}.get(kind, "no directory")
            return f"{here} is {what}: what it holds is not of this unit, and is neither combined nor written to"
    found = _links_read_in_a_unit(here, repeats, skip)
    unknown = [item for item in found if not item.endswith("(link)")]
    if unknown:
        raise WorkflowError(f"{'; '.join(unknown[:3])} in {here}: what cannot be looked at in {READ_ATTEMPTS} attempts "
                            "stops the reader, and no table is made without it")
    if found:
        return (f"{here} holds a link where its legs are read (" + "; ".join(found[:3])
                + (" ..." if len(found) > 3 else "") + "): what it holds is not of this unit, and is neither combined "
                "nor written to")
    return None


def link_on_the_way(root: Path, path: Path) -> str | None:
    """What makes ``path`` not one of ``root``: a directory below ``root`` on the way to it, or it itself, that is a
    link or cannot be looked at (:func:`_kind_of`, without following a link), or one on the way that is no
    directory; None where none is, or where it is not there. Read before anything is read from ``path`` (review of
    8913d6d: the windows of a solvent leg whose directory was a link to another place were taken)."""
    here = Path(root)
    parts = Path(path).relative_to(root).parts
    for k, part in enumerate(parts):
        here = here / part
        kind = _kind_of(here)
        if kind == "absent":
            return None
        if kind in ("link", "unknown"):
            return f"{here} is {'a link' if kind == 'link' else 'a path that cannot be looked at'}"
        if kind != "directory" and k < len(parts) - 1:
            return f"{here} is no directory"
    return None


def _repeat_numbers(repeats) -> set[int] | None:
    """The numbers of the repeats a combination reads: ``repeats`` repeats (0 to n - 1), or the numbers themselves; None
    for every one there."""
    if repeats is None:
        return None
    if isinstance(repeats, int):
        return set(range(int(repeats)))
    return {int(n) for n in repeats}


def _links_read_in_a_unit(unit_dir: Path, repeats=None, skip=()) -> list[str]:
    """What a combination of a unit reads that is a link or cannot be told (:func:`_kind_of`, without following a
    link): its prepared systems (``prep/``, all they hold), its stored result (``result.json``), each ``repeat_<n>`` it
    reads (:func:`_repeat_numbers` of ``repeats``) with the copies of the records of its legs beside it, and in each
    the legs (complex, solvent, the legs that confine the receptor), all they hold (their samples, the manifest of the
    samples among them) and the records beside them, but those of ``skip`` ((repeat, leg) that the combination does
    not read: kept out). What no combination reads (a note, a repeat outside the plan, a name of no leg) is not looked
    at (review of 098f16a: a link at a note of an edge kept the edge out, and one at the manifest of the samples of a
    leg gave the network the water of another calculation)."""
    import re

    from cufep.receptor_cycle import LEGS as RECEPTOR_LEGS

    legs = ("complex", "solvent", *RECEPTOR_LEGS)
    unit_dir = Path(unit_dir)
    numbers = _repeat_numbers(repeats)
    skip = {(int(r), str(leg)) for r, leg in skip}
    found: list[str] = []
    walk: list[Path] = []

    def look(path: Path) -> str:
        kind = _kind_of(path)
        if kind in ("link", "unknown"):
            found.append(f"{path} ({kind})")
        return kind

    def listed(path: Path) -> set[str]:
        names = _names_listed(path)
        if names is None:
            found.append(f"{path} (cannot be listed)")
        return names or set()

    top = sorted(listed(unit_dir))
    # a leg kept out (the record of its failure beside it, or in the directory of the unit) is read for its records
    # alone: what it holds is not looked into, as no combination reads it (an independent review of 830e8ff: the run of
    # the other leg of an edge left out as a whole passed its checks, and the combination then refused the edge for a
    # link inside the leg it had kept out)
    kept_out = {(int(m.group(1)), m.group(2)) for m in
                (re.fullmatch(r"repeat_(0|[1-9][0-9]*)\.(\w+)\.excluded\.json", name) for name in top) if m}
    for name in top:
        match = re.fullmatch(r"repeat_(0|[1-9][0-9]*)(?:\.(\w+)\.excluded\.json)?", name)
        if name == "prep":
            if look(unit_dir / name) == "directory":
                walk.append(unit_dir / name)
        elif name == "result.json":
            look(unit_dir / name)
        elif match is not None and (numbers is None or int(match.group(1)) in numbers):
            n, beside = int(match.group(1)), match.group(2)
            if beside is not None:
                if beside in legs and (n, beside) not in skip:
                    look(unit_dir / name)                   # (the copy of the error of one of its legs)
                continue
            if look(unit_dir / name) != "directory":
                continue
            entries = sorted(listed(unit_dir / name))
            out_here = {entry.removesuffix(".excluded.json") for entry in entries if entry.endswith(".excluded.json")}
            for entry in entries:
                leg = entry.removesuffix(".excluded.json")
                if leg in legs and (n, leg) not in skip and look(unit_dir / name / entry) == "directory" \
                        and entry == leg and leg not in out_here and (n, leg) not in kept_out:
                    walk.append(unit_dir / name / entry)
    for directory in walk:
        found += _links_inside(directory)
    # and every path a combination opens, built from the numbers of its repeats and looked at directly, whatever a
    # listing gave: one listing that left out a repeat, or the files of the samples, is no sign of no link (review of
    # 8913d6d: a link at the manifest of the samples was not seen where one listing of hrex/ came back empty, or one
    # of the edge without repeat_0, and the network was made with the water of another calculation)
    direct = [unit_dir / "prep", unit_dir / "prep" / "prep.json", unit_dir / "prep" / "ligand_a.json",
              unit_dir / "prep" / "ligand_b.json", unit_dir / "result.json"]
    for n in sorted(numbers or ()):
        repeat = unit_dir / f"repeat_{n}"
        direct.append(repeat)
        for leg in legs:
            if (n, leg) in skip:
                continue
            records = [unit_dir / f"repeat_{n}.{leg}.excluded.json", repeat / f"{leg}.excluded.json"]
            direct += [*records, repeat / leg]
            if any(_kind_of(record) == "file" for record in records):
                continue                                    # (kept out: read for its records alone)
            direct += [repeat / leg / name for name in ("result.json", "error.json", "started.json", "hrex")]
            direct += [repeat / leg / "hrex" / name for name in ("manifest.json", "samples.h5")]
    for path in direct:
        look(path)
    return list(dict.fromkeys(found))


def repeats_a_stored_result_reads(lig_dir: Path) -> set[int] | None:
    """The repeats of a ligand that a run does not run that :func:`stored_ligand_result` reads: those its result was
    combined from, those a result of an earlier version names, else those its directory lists; None where that cannot be
    told (its result cannot be read, its directory cannot be listed). The links of a ligand are looked for in these
    (review of 098f16a: a link at a repeat outside its plan, or at a note, kept the free energy of the ligand out)."""
    lig_dir = Path(lig_dir)
    state, stored = _confirmed_look(lig_dir / "result.json")
    if state == "unreadable":
        return None
    if stored is not None:
        if isinstance(stored.get("repeats_planned"), int) and isinstance(stored.get("leg_digests"), dict):
            return set(range(int(stored["repeats_planned"])))
        named = _repeats_named(stored)
        if named is not None:
            return set(named)
    listed = repeat_numbers_listed(lig_dir)
    return None if listed is None else set(listed)


def keep_out_the_legs_not_run(unit_dir: Path, ran, why: str, log=print, planned: int = 0) -> dict | None:
    """A unit (a ligand, an edge) that leaves the record of the units not run because a run runs some of its legs:
    each of its legs that this run does not run (``ran``: (repeat, leg)) keeps the exclusion, recorded beside it
    (:func:`record_not_run`): an earlier result of it is never combined with the legs of this run (review of 14d4095:
    a run of one repeat, or of one leg, took the unit out of the record, and its other repeats of a run before were
    combined with the new one). The repeats looked at are those this run ran, those of ``planned``, and every
    ``repeat_<n>`` its directory lists, whatever numbers are missing between them (review of d32b816: the look stopped
    at the first number missing, and a repeat beyond it was combined); in each, only the legs of the unit (complex and
    solvent, and for a ligand the legs that confine the receptor), each at its own path; no other directory is written
    in (review of 7d6831a). Where one cannot be told, or is a link, or the directory cannot be listed, or a directory
    above the legs (that of the unit, and edges/ above an edge) is a link or cannot be told, None is returned and the
    unit stays in the record as a whole; else the legs whose exclusion could not be recorded beside them (leg
    directory -> error), for the record at the root."""
    from cufep.receptor_cycle import LEGS as RECEPTOR_LEGS

    unit_dir = Path(unit_dir)
    edge = unit_dir.parent.name == "edges" and "~" in unit_dir.name
    names = ("complex", "solvent") if edge else ("complex", "solvent", *RECEPTOR_LEGS)
    ran = {(int(r), str(leg)) for r, leg in ran}
    # the directories from the output directory down to the unit, before anything of it is listed or written: one that
    # is a link, no directory, or one that cannot be told keeps the unit out as a whole, and nothing is written through
    # it (review of a75d8a3: with the directory of the ligand, of the edge or edges/ a link, the records of the legs
    # were written where it led); a unit without a directory has nothing to keep out
    for above in ((unit_dir.parent, unit_dir) if edge else (unit_dir,)):
        kind = _kind_of(above)
        if kind == "absent":
            return {}
        if kind != "directory":
            return None
    listed = repeat_numbers_listed(unit_dir)
    if listed is None:
        return None
    # the repeats of the plan of the result the unit has (a ligand), of this run and listed (review of 3a6c3ed: a repeat
    # missing once from the one listing was left to be combined)
    state, stored = _confirmed_look(unit_dir / "result.json")
    if state == "read" and isinstance(stored.get("repeats_planned"), int):
        planned = max(int(planned or 0), stored["repeats_planned"])
    repeats = {r for r, _ in ran} | set(range(int(planned or 0))) | listed
    unrecorded = {}
    for repeat in sorted(repeats):
        kind = _kind_of(unit_dir / f"repeat_{repeat}")
        if kind == "absent":
            continue
        if kind != "directory":
            return None
        for leg in names:
            if (repeat, leg) in ran:
                continue
            leg_dir = unit_dir / f"repeat_{repeat}" / leg
            seen = _kind_of(leg_dir)
            if seen == "absent":
                continue
            if seen != "directory":
                return None
            err = record_not_run(unit_dir, repeat, leg,
                                 f"not run since a run did not run its {'edge' if edge else 'ligand'}: {why}", log)
            if err is not None:
                unrecorded[leg_dir] = err
    return unrecorded


def leg_gives_no_free_energy(leg: str, data: dict) -> bool:
    """Whether a finished leg of any kind gives no free energy: a complex or a solvent leg by
    :func:`leg_without_a_free_energy`, a leg that confines the receptor by
    :func:`cufep.receptor_cycle.receptor_leg_problem` (review of d32b816)."""
    from cufep.receptor_cycle import LEGS as RECEPTOR_LEGS
    from cufep.receptor_cycle import receptor_leg_problem

    if leg in RECEPTOR_LEGS:
        return receptor_leg_problem(data) == "no free energy"
    return leg_without_a_free_energy(data)


def leg_without_a_free_energy(data: dict) -> bool:
    """Whether a finished complex or solvent leg gives no free energy: no finite number, or no standard error of the
    number it reports (version 5 on: delta_g_error). Such a leg is failed in a combination (:func:`combine_ligand`)
    and in the end of a run that ran it, also where its ligand is left out (review of 7d6831a: there a leg that gave
    no free energy ended the run with 0)."""
    needed = ("delta_g_decouple", "delta_g_error") if "delta_g_error" in data else \
        ("delta_g_decouple", "delta_g_mbar_error")
    return not all(isinstance(data.get(key), int | float) and not isinstance(data.get(key), bool)
                   and np.isfinite(data[key]) for key in needed)


def ended_unseen(job, why: str, log=print) -> dict:
    """What a job whose end its runner did not see left: an exception left the runner in this process, or the batch
    of the job did not return (its scheduler raised, or the run was interrupted). Read from the records of its start
    as the end of a job process is (:func:`record_ended_job`): a leg that finished in it counts, one that failed or
    ended without a result is failed and so recorded (review of 4b61933: the legs of a batch that did not return were
    all recorded as not run, those that had finished in it among them; an exception that left the runner on the CPU
    stopped every job after it). A job that was never begun did not run and changed nothing: its leg keeps what it
    held, nothing is written in it (``not_begun``), and a unit of it whose other legs began is kept not run with the
    legs it did not settle (:meth:`NotRunRecord.after`; review of 098f16a: a stop recorded the legs it had not begun as
    not run, and a unit it had not touched lost its free energy)."""
    log = never_raising(log)
    try:
        if getattr(job, "start_id", None):
            return dict(job.identity(), **record_ended_job(job, None, log,
                                                           message=f"its run ended without a result: {why}"))
        return {**job.identity(), "error": f"not run in this run: {why}", "not_begun": True}
    except Exception as exc:  # noqa: BLE001  what cannot be read of it is its error
        return {**job.identity(), "error": f"{why}; what it left could not be read ({type(exc).__name__}: {exc})"}


def failed_in_this_run(failures, unit: str) -> dict[tuple[int, str], str]:
    """The legs of ``unit`` (a ligand, an edge) that ``failures`` (lines, :class:`FailedLeg` among them) name as failed
    in this run: ``{(repeat, leg): line}``."""
    return {(f.repeat, f.leg): str(f) for f in failures or [] if isinstance(f, FailedLeg) and f.unit == str(unit)}


def combine_ligand(lig_dir: Path, ligand_name: str, repeats: int, analysis=None, publish: bool = True,
                   record: dict | None = None, failed_now: dict | None = None,
                   repeat_numbers=None) -> dict:
    """Binding free energy from the finished legs of one ligand.

    The legs of all complete repeats must have been made under the same conditions
    (:data:`CYCLE_CONDITIONS`), and their complex legs with the same grand canonical moves of water
    (:func:`water_moves_differences`); if they were not, the ligand gets no binding free energy and
    the result says what differs. ``analysis`` is the ``analysis`` section of the run: a leg whose
    result is of another analysis (:func:`refresh_leg_result` could not make it again) is combined
    as it is and named under ``old_analysis`` with the checks its result does not hold. ``record``
    is an analysis record (:func:`analysis_record`) in place of ``analysis``: the one of the run
    that combined a ligand before (:func:`stored_ligand_result`).

    The result records what it was made of: the repeats it covers (``repeats_planned``), the
    analysis record of the run that combined it, and a digest of every leg (:func:`leg_digest`),
    so that a later run can see whether the legs are still the ones it was combined from. It is
    written to ``<ligand>/result.json`` unless ``publish`` is False (a ligand that is not part of
    a run is combined again without being written to). ``failed_now``: the legs that failed in the run that
    combines (``{(repeat, leg): why}``, :func:`failed_in_this_run`), failed whatever their directories hold.
    ``repeat_numbers``: the repeats combined, by their own numbers, in place of 0 to ``repeats`` - 1 (those the
    directory of a ligand not part of a run holds, :func:`stored_ligand_result`); such a combination is never written,
    since a written result records its repeats as a count.
    """
    if repeat_numbers is not None and publish:
        raise ValueError("a combination over the numbers a directory holds is not written (publish=False)")
    failed_now = dict(failed_now or {})
    # the repeats combined: 0 to repeats - 1, or the numbers given (those a directory holds, kept as they are: review of
    # a75d8a3, where the repeats 0 and 2 were counted as three, and 0 and 1000 read every number between)
    numbers = sorted({int(r) for r in repeat_numbers}) if repeat_numbers is not None else list(range(int(repeats)))
    labelled = numbers != [0]                   # a leg is named with its repeat unless repeat 0 is the only one
    run_record = record if record is not None else (analysis_record(analysis) if analysis is not None else None)
    # every leg read once: what is combined and the digests the result records are of the same reads (review of
    # 180eaec: a read that did not see a result dropped its repeat while the digest, of another read, said it was
    # there, and the wrong result stayed)
    seen = {(r, leg): leg_state(lig_dir / f"repeat_{r}" / leg)
            for r in numbers for leg in legs_with_a_result(lig_dir, r)}
    digests = {f"{r}/{leg}": record_digest({"state": state, "data": data}) for (r, leg), (state, data) in seen.items()}
    per_repeat = []
    complete: list[tuple[str, dict]] = []      # the legs of the complete repeats
    complete_dirs: list[Path] = []             # ... and their directories, in the same order
    confining_legs: list[tuple[str, dict]] = []    # and the legs that confine the receptor, where a repeat has them
    warnings: list[str] = []
    # legs whose analysis does not meet a level of cufep.analysis.mbar.quality_checks; the checks and their
    # messages are made again from the numbers of every leg with the levels of the run that combines, so that
    # a verdict of an earlier version (of a check that is no longer made) never reaches the result
    from cufep.analysis.mbar import QUALITY_CHECKS
    from cufep.receptor_cycle import receptor_leg_problem

    levels = analysis_settings_of(run_record) if run_record is not None else analysis_settings_of(None)
    flagged: dict[str, list[str]] = {check: [] for check in QUALITY_CHECKS}
    overlap_places: list[dict] = []            # where the legs flagged NOT RELIABLE are below the level
    failed_legs: list[str] = []
    failed_leg_ids: list[list] = []        # [repeat, leg] of every failed leg and every leg without a free energy
    for r in numbers:
        states = {leg: seen[(r, leg)] if (r, leg) not in failed_now
                  else ("failed", {"error": f"failed in this run ({failed_now[(r, leg)][:300]}); what its directory "
                                            "holds is not used"})
                  for leg in ("complex", "solvent")}
        for leg, (state, data) in states.items():
            if state == "failed":
                where = f"{leg} leg" + (f" of repeat {r}" if labelled else "")
                failed_legs.append(where)
                failed_leg_ids.append([r, leg])
                kept = " The result this leg had before is kept in result.previous.json and is not used." \
                    if data.get("previous_result") else ""
                warnings.append(f"repeat {r} {leg}: FAILED: {str(data.get('error', ''))[:300]}.{kept}")
        # every other leg of the repeat that failed in this run (a leg that confines the receptor, added to the run
        # by itself) is a failed leg whether or not the repeat can be combined (review of 32bf6ba: with the solvent
        # leg not yet there it was not counted, and the run ended with 0)
        for (n, leg), why in sorted(failed_now.items()):
            if n == r and leg not in states:
                failed_legs.append(f"{leg} leg" + (f" of repeat {r}" if labelled else ""))
                failed_leg_ids.append([r, leg])
                warnings.append(f"repeat {r} {leg}: FAILED: failed in this run ({why[:300]})")
        for leg, (state, data) in states.items():
            if state != "finished":
                continue
            # a finished leg whose analysis gave no number (windows without any overlap), or no standard
            # error of the number it reports (version 5 on: delta_g_error)
            if leg_without_a_free_energy(data):
                where = f"{leg} leg" + (f" of repeat {r}" if labelled else "")
                failed_legs.append(where)
                failed_leg_ids.append([r, leg])
                warnings.append(f"repeat {r} {leg}: FAILED: the analysis gave no free energy for this leg")
                states[leg] = ("failed", data)
        # a leg that confines the receptor, where the complex leg of its repeat confined it and so needs it, is a
        # failed leg where it gave no free energy or confined it by another restraint, whether or not its repeat can
        # be combined (reviews of d32b816 and 3a6c3ed: with the solvent leg not there, a run of the complex leg ended
        # with 0; and a leg of an earlier run that no complex leg needs was given as failed)
        # (a repeat that is complete has them checked with its terms below, as before)
        if not all(state == "finished" for state, _ in states.values()):
            wanted = states["complex"][1].get("receptor_restraint_sha256") \
                if states["complex"][0] == "finished" else None
            for (n, leg), (state, data) in sorted(seen.items()):
                if n == r and leg not in states and wanted is not None and state == "finished" \
                        and receptor_leg_problem(data, wanted) is not None and [r, leg] not in failed_leg_ids:
                    failed_legs.append(f"{leg} leg" + (f" of repeat {r}" if labelled else ""))
                    failed_leg_ids.append([r, leg])
            warnings.append(f"repeat {r} is incomplete")
            continue
        c, s = states["complex"][1], states["solvent"][1]
        # a complex leg that was run with the receptor confined (receptor_reorganization.mode: confine_release)
        # gives a binding free energy only with the two terms of confine and release, of the legs of its repeat
        # that switch the same restraint on (cufep.receptor_cycle): dG = dG(confined) + C_apo - C_holo
        receptor = None
        if c.get("receptor_restraint_sha256") is not None:
            from cufep.receptor_cycle import receptor_terms

            receptor, why = receptor_terms(lig_dir, r, c, state_of=lambda leg, r=r: seen.get((r, leg)))
            # a leg that confines the receptor and failed in this run gives no term, whatever its directory holds
            failed_here = [(leg, "failed") for (n, leg) in failed_now if n == r and leg.startswith("receptor_")]
            if failed_here:
                receptor, why = None, [*[w for w in (why or []) if w[0] not in dict(failed_here)], *failed_here]
            if receptor is None:
                said = {"failed": "failed", "no result": "has no result", "no free energy": "gave no free energy",
                        "another restraint": "confined the receptor by another restraint than the complex leg"}
                warnings.append(f"repeat {r} is incomplete: its complex leg was run with the receptor confined, and "
                                + "; ".join(f"the leg {leg} {said[what]}" for leg, what in why))
                for leg, what in why:
                    if what != "no result" and [r, leg] not in failed_leg_ids:
                        # a leg that ran and gives no term is a failed leg, as a complex or a solvent leg without
                        # a free energy is: the command that ran it ends with an error (review of 8266aef)
                        failed_legs.append(f"{leg} leg" + (f" of repeat {r}" if labelled else ""))
                        failed_leg_ids.append([r, leg])
                continue
        complete += [(f"{leg} leg" + (f" of repeat {r}" if labelled else ""),
                      with_cycle_conditions(lig_dir / f"repeat_{r}" / leg, states[leg][1]))
                     for leg in ("complex", "solvent")]
        complete_dirs += [lig_dir / f"repeat_{r}" / leg for leg in ("complex", "solvent")]
        dg = s["delta_g_decouple"] - c["delta_g_decouple"] - c["restraint_release"]
        # the standard error of a leg (from time blocks since version 4 of the analysis; a result of
        # an earlier version holds MBAR's alone) and the one MBAR gives
        reported = [
            leg["delta_g_error"] if isinstance(leg.get("delta_g_error"), (int, float)) else leg["delta_g_mbar_error"]
            for leg in (c, s)
        ]
        # MBAR's own error is shown next to the reported one; a leg without it (pymbar gave none) is
        # combined all the same, and the ligand has none (review of PR 1: np.hypot(None, ...) stopped it)
        own = [leg.get("delta_g_mbar_error") for leg in (c, s)]
        own = [float(x) if isinstance(x, (int, float)) and np.isfinite(x) else None for x in own]
        per_repeat.append(
            {
                "repeat": r,
                "dg_bind": dg,
                "error": float(np.hypot(*reported)),
                "mbar_error": float(np.hypot(*own)) if None not in own else None,
                "error_from_time_blocks": all(error_from_time_blocks(leg) for leg in (c, s)),
                "dg_complex": c["delta_g_decouple"],
                "dg_solvent": s["delta_g_decouple"],
                "restraint_release": c["restraint_release"],
                # what a restraint chosen from interactions rests on (None for another selection, and
                # for the result of a leg that an earlier version made)
                "restraint_choice": c.get("restraint_choice"),
                "lrc_complex": c["lrc"],
                "lrc_solvent": s["lrc"],
                "backend_complex": c["backend"],
                "backend_solvent": s["backend"],
                "stage_complex": c["analysis"]["stage_delta_g"],
                "stage_solvent": s["analysis"]["stage_delta_g"],
                "lambda_windows": {"complex": c["n_states"], "solvent": s["n_states"]},
                "lambda_windows_added": {
                    "complex": c.get("lambda_windows_added"),
                    "solvent": s.get("lambda_windows_added"),
                },
                "min_overlap": {"complex": c["analysis"]["min_overlap"], "solvent": s["analysis"]["min_overlap"]},
                # among the samples the free energy is estimated from (None in results that lack it)
                "min_overlap_used": {
                    "complex": c["analysis"].get("min_overlap_used"),
                    "solvent": s["analysis"].get("min_overlap_used"),
                },
                "production_ns": {"complex": c["production_ns"], "solvent": s["production_ns"]},
            }
        )
        confining = []
        if receptor is not None:
            confining = [receptor["results"][leg] for leg in sorted(receptor["results"])]
            confining_legs += [(f"{leg['leg']} leg" + (f" of repeat {r}" if labelled else ""), leg)
                               for leg in confining]
            entry = per_repeat[-1]
            entry.update(
                dg_bind_confined=dg, dg_bind=dg + receptor["c_apo"] - receptor["c_holo"],
                error=float(np.sqrt(entry["error"] ** 2 + receptor["c_apo_error"] ** 2
                                    + receptor["c_holo_error"] ** 2)),
                mbar_error=None,                      # (of the complex and the solvent leg alone: not given)
                error_from_time_blocks=entry["error_from_time_blocks"] and all(
                    error_from_time_blocks(leg) for leg in confining),
                c_apo=receptor["c_apo"], c_apo_error=receptor["c_apo_error"],
                c_holo=receptor["c_holo"], c_holo_error=receptor["c_holo_error"])
            for leg in confining:
                entry["lambda_windows"][leg["leg"]] = leg["n_states"]
                entry["min_overlap"][leg["leg"]] = leg["analysis"]["min_overlap"]
                entry["min_overlap_used"][leg["leg"]] = leg["analysis"].get("min_overlap_used")
                entry["production_ns"][leg["leg"]] = leg["production_ns"]
        for leg_result in (c, s, *confining):
            notes = [n for n in leg_result.get("notes", []) if not str(n).startswith(_ANALYSIS_NOTES)]
            notes += quality_warnings(leg_result, levels)
            warnings += [f"repeat {r} {leg_result['leg']}: {n}" for n in notes]
            where = f"{leg_result['leg']} leg" + (f" of repeat {r}" if labelled else "")
            quality = leg_quality(leg_result["analysis"], levels)
            for check, legs in flagged.items():
                if (quality.get(check) or {}).get("ok") is False:
                    legs.append(where)
            overlap_places += [dict(leg=where, **place) for place in overlap_below_level(leg_result, levels)]
    inconsistent, not_compared = cycle_differences(complete)
    # the complex legs of the repeats must have been sampled with the same grand canonical moves of water
    # (sampling.gcmc): with or without them, and with one excess chemical potential and standard volume of water
    # (issue #20: repeats of two chemical potentials were averaged into one binding free energy)
    moves_differ, moves_not_compared = water_moves_differences(
        [(where, water_moves_of_leg(result, leg_dir))
         for (where, result), leg_dir in zip(complete, complete_dirs, strict=True) if leg_dir.name == "complex"])
    inconsistent, not_compared = inconsistent + moves_differ, not_compared + moves_not_compared
    if inconsistent:
        # these legs are not legs of one thermodynamic cycle: no number is made from them
        warnings.insert(0, "NO BINDING FREE ENERGY: the legs were not made under the same conditions ("
                        + "; ".join(inconsistent) + "). Run the legs that differ again under the conditions of "
                        "the others, in a new output.dir if their samples are to be kept")
        per_repeat = []
    # the legs must decouple the ligand to the same end: where torsions are softened, the terms that each leg
    # scaled in its own System and the coefficients of its last window (path.json, in the atom numbers of the
    # prepared ligand)
    ends_differ, ends_not_compared, ends_compared = decoupled_end_differences(
        [(where, leg_dir, result) for (where, result), leg_dir in zip(complete, complete_dirs, strict=True)])
    if ends_differ:
        warnings.insert(0, "NO BINDING FREE ENERGY: the legs do not decouple the ligand to the same end ("
                        + "; ".join(ends_differ) + "). The softened torsions of a ligand are those of its prepared "
                        "systems, the same in every leg; run the legs that differ again, in a new output.dir if "
                        "their samples are to be kept")
        per_repeat = []
    if ends_compared is not None and ends_compared["by"] == "bonds":
        old = [where for where, version in ends_compared["record_versions"].items() if version == 1]
        warnings.append("the ends the legs decouple the ligand to were compared by "
                        f"{ends_compared['compared']} alone: {PATH_RECORD} of the {', the '.join(old)} is of a "
                        "version that recorded no more (the softened terms themselves and the coefficients of the "
                        "decoupled end are recorded since version 2 of that file)")
    # the free energies of every leg that is combined, also of the legs that confine the receptor, are read as
    # kJ/mol: with a result that says otherwise, or nothing, no number is made
    other_units = units_differences([*complete, *confining_legs])
    if other_units:
        warnings.insert(0, "NO BINDING FREE ENERGY: the results of the legs do not all give their free energies in "
                        f"{LEG_RESULT_UNITS} ({'; '.join(other_units)}). cuFEP writes the result of a leg in "
                        f"{LEG_RESULT_UNITS} and names the unit in it; a result that says otherwise, or nothing, is "
                        "not converted. Put the result of the leg back as it was written, or run the leg again in "
                        "a new output.dir")
        per_repeat = []
    inconsistent = other_units + inconsistent + ends_differ
    not_compared = not_compared + ends_not_compared
    warnings += [f"could not be compared between the legs: {item}" for item in not_compared]
    # legs that used files of an earlier version whose origin is not recorded
    unrecorded = [f"{where}: {', '.join(result['origin_not_recorded'])}" for where, result in complete
                  if result.get("origin_not_recorded")]
    # legs whose result is of another analysis than this run's and could not be made again
    old_analysis = []
    if run_record is not None:
        # (a leg that confines the receptor is analysed without the tail correction: its record says none,
        # cufep.receptor_cycle.analysis_of_leg)
        for where, result in (*complete, *confining_legs):
            wanted = dict(run_record, lrc="none") if (where, result) in confining_legs else run_record
            differs = record_differences(result.get("analysis_record"), wanted)
            if differs:
                # what the numbers of such a result cannot decide (it lacks those of the samples)
                quality = leg_quality(result["analysis"], levels)
                not_made = [] if quality["samples"]["ok"] is not None else ["independent samples"]
                old_analysis.append(
                    f"{where}: {differs}" + (f"; not checked: {', '.join(not_made)}" if not_made else "")
                )
        warnings += [
            f"the result of the {item}. Its free energy and uncertainty are combined as they are"
            for item in old_analysis
        ]
    # the version of the analysis behind every leg that is combined (None: not recorded)
    versions = sorted({(result.get("analysis_record") or {}).get("version")
                       for _where, result in (*complete, *confining_legs)}, key=lambda v: -1 if v is None else v)
    out: dict = {
        "ligand": ligand_name,
        "units": "kcal/mol",
        "n_repeats": len(per_repeat),
        "warnings": warnings,
        "analysis_versions": versions,
        "failed_legs": failed_legs,
        "failed_leg_ids": failed_leg_ids,
        "inconsistent_legs": inconsistent,
        "not_compared": not_compared,
        "origin_not_recorded": unrecorded,
        "old_analysis": old_analysis,
        "not_reliable": flagged["overlap"],
        "overlap_below_level": overlap_places,
        "few_samples": flagged["samples"],
        "repeats_planned": len(numbers),
        "analysis_record": run_record,
        "leg_digests": digests,
        # the conditions of the cycle that this combination compared among its legs, and what else it compared
        "cycle_conditions": compared_in_a_combination(),
    }
    if ends_compared is not None:
        # legs that soften torsions: how the ends they decouple the ligand to were compared, with the version
        # of the record of every leg (a result of legs that soften none has no such key)
        out["decoupled_end_compared"] = ends_compared
    if per_repeat:
        vals = np.array([p["dg_bind"] for p in per_repeat]) / KCAL
        out["dg_bind"] = float(vals.mean())
        out["dg_bind_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else None
        # the standard error of one calculation (root mean square over the repeats, if there are several),
        # and whether it is from time blocks in every leg
        out["dg_bind_error"] = float(np.sqrt(np.mean([(p["error"] / KCAL) ** 2 for p in per_repeat])))
        out["dg_bind_error_from_time_blocks"] = all(p["error_from_time_blocks"] for p in per_repeat)
        out["dg_bind_mbar_error"] = (float(np.sqrt(np.mean([(p["mbar_error"] / KCAL) ** 2 for p in per_repeat])))
                                     if all(p["mbar_error"] is not None for p in per_repeat) else None)
        out["min_overlap"] = float(min(min(p["min_overlap"].values()) for p in per_repeat))
        used = [v for p in per_repeat for v in p["min_overlap_used"].values() if v is not None]
        out["min_overlap_used"] = float(min(used)) if used else None
        energy_keys = ("dg_bind", "error", "mbar_error", "dg_complex", "dg_solvent", "restraint_release", "lrc_complex",
                       "lrc_solvent")
        # with the receptor confined (receptor_reorganization.mode: confine_release) in every repeat: the terms
        receptor_keys = ("dg_bind_confined", "c_apo", "c_apo_error", "c_holo", "c_holo_error")
        if all("c_apo" in p for p in per_repeat):
            for key in ("dg_bind_confined", "c_apo", "c_holo"):
                out[key] = float(np.mean([p[key] for p in per_repeat]) / KCAL)
        converted = []
        for p in per_repeat:
            q = dict(p)
            for k in energy_keys + tuple(key for key in receptor_keys if key in p):
                q[k] = None if p[k] is None else p[k] / KCAL
            for k in ("stage_complex", "stage_solvent"):
                q[k] = {name: value / KCAL for name, value in p[k].items()}
            converted.append(q)
        out["repeats"] = converted
    if publish:
        publish_text(lig_dir / "result.json", jsonio.dumps(out, indent=1))
    return out


def stored_ligand_result(lig_dir: Path, name: str) -> dict:
    """The result of a ligand that is not part of this run (``--ligand``), as its own legs give it.

    The ligand keeps the repeats and the analysis settings of the run that combined it: a run of
    one ligand with one repeat must not combine another ligand of three repeats as one (review of
    PR 1). Its ``result.json`` is used as it is while the legs it was made from are unchanged. A
    leg can change afterwards (interrupted, run again, analysed again) without the ligand being
    combined again; then the ligand is combined again here, read-only, over its own repeats and
    with the analysis record of the run that combined it, and the result says so (review of PR 1:
    the mean of three repeats and success were shown after the last complex leg had been
    interrupted). Nothing in the ligand's directory is written. A result of an earlier version
    records neither its repeats nor its legs: the repeats are those it names, and it is combined
    again and kept if that gives the same numbers.

    The verdicts of a stored result are those of the version of the analysis that combined it;
    of another version (one that judged the halves or BAR, for example) it is combined again too,
    read-only, with its repeats and analysis settings, so that only the checks of this version
    reach the summary (review of 7b49066: a ligand combined by analysis version 8 kept its
    verdicts on the halves and BAR in a run of another ligand).
    """
    from cufep.analysis.mbar import ANALYSIS_VERSION

    def verdicts_current(result: dict) -> bool:
        # of this version of the analysis, and combined under the conditions of the cycle this
        # version compares (review of 2861b93: a ligand that a version before
        # annihilate_electrostatics had combined from legs that differ in it was shown again as it was)
        return ((result.get("analysis_record") or {}).get("version") == ANALYSIS_VERSION
                and result.get("cycle_conditions") == compared_in_a_combination())

    lig_dir = Path(lig_dir)
    path = lig_dir / "result.json"
    # read as every record is (review of 499b243: one failed read combined the ligand over every repeat it has)
    state, stored = _confirmed_look(path)

    def repeats_there() -> tuple[list[int], str | None]:
        # the repeats its directory holds, taken only where the result does not name them: the numbers of every
        # repeat_<n> its listings give, as they are (review of 3a6c3ed: the count stopped at the first number missing,
        # and a repeat beyond it was left out; review of a75d8a3: the repeats 0 and 2 were shown as three, and of 0 and
        # 1000 every number between was read), each looked at as every record; a directory that cannot be listed, or a
        # repeat that cannot be looked at, gives no result (review of 4b61933: a path through a file was taken as there
        # for every number, and the count never ended)
        listed = repeat_numbers_listed(lig_dir)
        if listed is None:
            return [], "its directory could not be listed"
        there = []
        for n in sorted(listed):
            kind = _kind_of(lig_dir / f"repeat_{n}")
            if kind == "directory":
                there.append(n)
            elif kind != "absent":
                return [], f"repeat_{n} of its directory could not be looked at ({kind})"
        return there, None

    def numbered(numbers: list[int]) -> str:
        return f"{len(numbers)} repeat(s) ({', '.join(f'repeat_{n}' for n in numbers)})"

    def cannot_be_told(why: str) -> dict:
        return {"ligand": name, "units": "kcal/mol", "n_repeats": 0, "not_part_of_this_run": True,
                "repeats_planned": 0,
                "warnings": [f"not part of this run; its result.json "
                             f"{'cannot be read' if state == 'unreadable' else 'is not there'}, and {why}: no result "
                             "is shown"]}

    if stored is None:
        present, why = repeats_there()
        if why is not None:
            return cannot_be_told(why)
        if not present:
            return {"ligand": name, "units": "kcal/mol", "n_repeats": 0, "not_part_of_this_run": True,
                    "repeats_planned": 0,
                    "warnings": ["not part of this run, and no result of an earlier run"]}
        why = ("its result.json cannot be read" if state == "unreadable" else
               "the run that made its legs did not combine them (no result.json of the ligand)")
        out = combine_ligand(lig_dir, name, len(present), publish=False, repeat_numbers=present)
        out["warnings"].insert(0, f"not part of this run; {why}: shown as its legs give it now, over the "
                                  f"{numbered(present)} it has")
        return dict(out, not_part_of_this_run=True, combined_again_from_legs=True)
    if isinstance(stored.get("repeats_planned"), int) and isinstance(stored.get("leg_digests"), dict):
        repeats, recorded = int(stored["repeats_planned"]), stored["leg_digests"]
        # the legs it was combined from and the legs there now: a leg set aside with its directory is a change too
        # (review of 4bdb3df: the legs of the receptor, gone, were not looked at)
        now = {(r, leg) for r in range(repeats) for leg in legs_with_a_result(lig_dir, r)}
        before = set()
        for key in recorded:
            r, _, leg = str(key).partition("/")
            if r.isdigit() and int(r) < repeats and leg:
                before.add((int(r), leg))
        changed = [(r, leg) for r, leg in sorted(now | before)
                   if recorded.get(f"{r}/{leg}") != leg_digest(lig_dir / f"repeat_{r}" / leg)]
        if not changed and verdicts_current(stored):
            return dict(stored, not_part_of_this_run=True)
        out = combine_ligand(lig_dir, name, repeats, publish=False, record=stored.get("analysis_record"))
        if not changed:                         # the same legs; the verdicts of this version
            return dict(out, not_part_of_this_run=True)
        legs = ", ".join(f"the {leg} leg of repeat {r}" for r, leg in changed)
        out["warnings"].insert(0, f"not part of this run; its legs changed after its result was combined ({legs}): "
                                  "shown as its legs give it now, with the repeats and the analysis settings of the "
                                  "run that combined it; its result.json is unchanged")
        return dict(out, not_part_of_this_run=True, combined_again_from_legs=True)
    # a result of an earlier version: its repeats are those it names, by their numbers (review of f73730c: of repeats 0
    # and 1000 every number between was made), else those its directory holds
    named = _repeats_named(stored)
    if named is not None:
        numbers, whose = named, "its result names"
    else:
        numbers, why = repeats_there()
        if why is not None:
            return cannot_be_told(why)
        whose = "its directory holds"
    out = combine_ligand(lig_dir, name, len(numbers), publish=False, repeat_numbers=numbers)
    if _same_combination(stored, out):
        # the same numbers: the stored result, unless its verdicts are of another version
        return dict(stored if verdicts_current(stored) else out, not_part_of_this_run=True,
                    repeats_planned=len(numbers))
    out["warnings"].insert(0, f"not part of this run; its legs no longer give the result it has (made by an earlier "
                              f"version of cuFEP): shown as its legs give it now, over the {numbered(numbers)} "
                              f"{whose}; its result.json is unchanged")
    return dict(out, not_part_of_this_run=True, combined_again_from_legs=True)


def _repeats_named(stored: dict) -> list[int] | None:
    """The repeats a ligand result of an earlier version covers: the numbers it names (in its repeats, its failed legs
    or its warnings), each once, as they are; None if it names none."""
    import re

    named = [int(p["repeat"]) for p in stored.get("repeats") or [] if isinstance(p, dict) and "repeat" in p]
    named += [int(item[0]) for item in stored.get("failed_leg_ids") or [] if isinstance(item, (list, tuple)) and item]
    for warning in stored.get("warnings") or []:
        match = re.match(r"repeat (\d+) ", str(warning))
        if match:
            named.append(int(match.group(1)))
    return sorted(set(named)) if named else None


def _same_combination(stored: dict, again: dict) -> bool:
    """Whether a ligand result of an earlier version says what its legs give now: the number of
    complete repeats, the binding free energy, the free energies of every repeat, and the failed
    and inconsistent legs where it records them."""
    def rounded(x):
        if isinstance(x, float):
            return None if not np.isfinite(x) else float(f"{x:.9g}")
        return x

    def core(result: dict, keys) -> dict:
        out = {"n_repeats": result.get("n_repeats"), "dg_bind": rounded(result.get("dg_bind")),
               "repeats": [tuple(rounded(p.get(k)) for k in ("repeat", "dg_bind", "dg_complex", "dg_solvent",
                                                             "restraint_release"))
                           for p in result.get("repeats") or []]}
        if "failed_leg_ids" in keys:
            out["failed_leg_ids"] = sorted([int(r), str(leg)] for r, leg in result.get("failed_leg_ids") or [])
        if "inconsistent_legs" in keys:
            out["inconsistent_legs"] = list(result.get("inconsistent_legs") or [])
        return out

    keys = set(stored)
    return core(stored, keys) == core(again, keys)


def pressure_of_samples(conditions: dict) -> float | None:
    """The pressure of the samples of a leg, from their recorded conditions: the pressure of its
    barostat, or, for a leg without one because it makes grand canonical moves of water, the
    pressure at which the cell it is fixed in was equilibrated. None if they do not say."""
    pressure = conditions.get("pressure_bar")
    settings = conditions.get("settings") if isinstance(conditions.get("settings"), dict) else {}
    if pressure is None and isinstance(settings.get("gcmc"), dict):
        pressure = settings["gcmc"].get("cell_pressure_bar")
    return pressure


#: the rule of the mover that the samples of a leg with grand canonical moves of water record (gcmc_record)
WATER_RULE = "velocities_of_an_inserted_water"


def water_moves_of(conditions: dict | None) -> dict | None:
    """The grand canonical moves of water that samples with these recorded conditions were made with:
    ``{"enabled": False}`` for samples without the moves, else the excess chemical potential of water and
    its standard volume as they were used, which with the temperature are the activity of the water the leg
    was in equilibrium with, and the rule of the mover for the velocities of an inserted water
    (:data:`cufep.sampling.gcmc.INSERTED_WATER_VELOCITIES`; None for samples that record none: a version
    before the record, 2026-11-28, whose earlier movers left those velocities as they were). None if the
    conditions are not recorded. Free energies of legs made with other values of the water are not of one
    thermodynamic state of the water and are not combined (:func:`combine_ligand`,
    :func:`cufep.rbfe.run.edge_result`, :func:`cufep.rbfe.run.combine_network`); legs of another rule of
    the mover are named by the relative calculation. The one record of the moves in the result of a leg
    (``water_moves``), of the absolute and of the relative calculation."""
    if not isinstance(conditions, dict):
        return None
    settings = conditions.get("settings") if isinstance(conditions.get("settings"), dict) else {}
    # Keep the stored protocol from switching_record verbatim. Never assign
    # today's version to old samples. BAOAB has its own velocity convention.
    # The nv and stock LFMiddle implementations share the same velocity convention.
    clock = {"integrator": "baoab"} if conditions.get("integrator") == "baoab" else {}
    if isinstance(settings.get("water_swap"), dict):
        return {"enabled": False, "water_swap": {**settings["water_swap"], **clock}}
    moves = settings.get("gcmc")
    if not isinstance(moves, dict):
        return {"enabled": False}
    return {"enabled": True,
            "excess_chemical_potential_kcal_per_mol": float(moves["excess_chemical_potential_kcal_per_mol"]),
            "standard_volume_nm3": float(moves["standard_volume_nm3"]),
            **({"ncmc": {**moves["ncmc"], **clock, "interval_ps": moves["interval_ps"],
                         "radius_margin_nm": moves["radius_margin_nm"]}} if moves.get("ncmc") else {}),
            WATER_RULE: moves.get(WATER_RULE)}


#: the two numbers of the water that grand canonical moves are made with
WATER_VALUES = ("excess_chemical_potential_kcal_per_mol", "standard_volume_nm3")
#: how the grand canonical moves of water of the complex legs are named where they differ
WATER_MOVES = "grand canonical moves of water in the complex leg"


def water_of_the_samples_of(samples_dir: Path) -> dict | None:
    """What the record of the samples of a leg says of the grand canonical moves of water
    (:func:`water_moves_of` of :func:`cufep.sampling.storage.recorded_conditions`; None where nothing records
    them or the record cannot be read), read once within
    :func:`cufep.sampling.storage.one_read_of_the_records`."""
    from cufep.sampling.storage import recorded_conditions

    return water_moves_of(recorded_conditions(samples_dir))


def water_moves_of_leg(result: dict, leg_dir: Path) -> dict:
    """The grand canonical moves of water a complex leg was sampled with (:func:`water_moves_of`): as its
    result records them; for a result that does not (a version before the record), as its samples do. A
    result of a version before a leg could make the moves (it has no ``gcmc`` at all), and one without the
    counts of the moves, was made without them. A result with the counts of the moves whose samples are not
    there was made with them, and with which values of the water is not recorded: ``{"enabled": True}`` alone.
    Whether the moves were made is so known for every leg, apart from the values (second review of PR #21: such
    a leg was not compared at all and went into one network with legs without the moves). The rule of the mover
    for the velocities of an inserted water (:data:`WATER_RULE`) is that of the result, or for a result of a
    version before it was recorded there, that of its samples; None (or no such key) where neither records one
    (third review of PR #21: the rule did not reach the result of a leg, and the results did not tell the edges
    of the earlier mover). Whether the moves were made is the result's alone: the record of the samples gives the
    values of the water and the rule, never that (an independent review of f65fcda: a record of samples without
    the moves, put in the place of that of a leg whose result has their counts, made it a leg without them, and a
    network of one water was written in place of a summary that gave none). One reader for the absolute and the
    relative calculation; within :func:`one_read_of_the_water`, the record of the samples of a leg is read once."""
    recorded = result.get("water_moves")
    if isinstance(recorded, dict) and (not recorded.get("enabled") or WATER_RULE in recorded):
        return recorded
    if not isinstance(recorded, dict) and ("gcmc" not in result or result["gcmc"] is None):
        return {"enabled": False}
    # from the record of the samples alone: a result is combined also where the parts of its samples were set
    # aside, which a reader of the samples refuses (fourth review of PR #21)
    of_samples = water_of_the_samples_of(Path(leg_dir) / "hrex")
    of_samples = of_samples if isinstance(of_samples, dict) and of_samples.get("enabled") else {}
    if isinstance(recorded, dict):
        # a result of a version that recorded the values of the water and not yet the rule of the mover
        return {**recorded, WATER_RULE: of_samples.get(WATER_RULE)}
    # the counts of the moves: the leg made them, whatever the record of its samples says
    return {**of_samples, "enabled": True}


def water_values_recorded(moves: dict) -> bool:
    """Whether the values of the water of the moves are known: of a leg without the moves there are none to know."""
    return not moves.get("enabled") or all(moves.get(key) is not None for key in WATER_VALUES)


def water_moves_differ(a: dict, b: dict) -> bool:
    """Whether two complex legs were sampled with other grand canonical moves of water, as far as it is known:
    one with and one without them, or with another value of the water where both record it."""
    from cufep.sampling.storage import _same

    if bool(a.get("enabled")) != bool(b.get("enabled")):
        return True
    if any(not _same(a.get(k), b.get(k)) for k in ("water_swap", "ncmc")):
        return True
    return any(a.get(key) is not None and b.get(key) is not None and not _same(a[key], b[key])
               for key in WATER_VALUES)


def any_water_moves_differ(moves: list[dict]) -> bool:
    return any(water_moves_differ(a, b) for i, a in enumerate(moves) for b in moves[i + 1:])


def water_moves_text(moves: dict) -> str:
    if "water_swap" in moves:
        return f"Water-Swap {moves['water_swap']}"
    if not moves.get("enabled"):
        return "none"
    if not water_values_recorded(moves):
        return "made, the values of the water not recorded"
    prefix = f"GCNCMC {moves['ncmc']}, " if "ncmc" in moves else ""
    return (prefix + f"excess chemical potential {moves['excess_chemical_potential_kcal_per_mol']:g} kcal/mol, "
            f"standard volume {moves['standard_volume_nm3']:g} nm3")


def water_moves_differences(legs: list[tuple[str, dict]]) -> tuple[list[str], list[str]]:
    """What differs in the grand canonical moves of water (``sampling.gcmc``) among the complex legs of a
    ligand that are to be combined, and what could not be compared: two lists of sentences, as
    :func:`cycle_differences` gives them. ``legs`` holds (name of the leg in a message, its moves as
    :func:`water_moves_of_leg` reads them) of the complex legs alone; a solvent leg never makes the moves
    and is not asked.

    Complex legs with and without the moves, or with another excess chemical potential or standard volume of
    water, were not in equilibrium with one water and are not repeats of one calculation (issue #20: a repeat
    at -6 and one at -4 kcal/mol were averaged into one binding free energy). A leg that made the moves with
    values that are not recorded (a result of an earlier version with the counts of the moves, whose samples
    are not there) is compared by the moves alone and named in the second list."""
    differing, not_compared = [], []
    if any_water_moves_differ([moves for _where, moves in legs]):
        differing.append(f"{WATER_MOVES}: " + ", ".join(f"{where} {water_moves_text(moves)}"
                                                         for where, moves in legs))
    missing = [where for where, moves in legs if not water_values_recorded(moves)]
    if missing and len(legs) > 1:
        not_compared.append(f"{WATER_MOVES} (excess chemical potential and standard volume of the water): not "
                            f"recorded for the {', the '.join(missing)}")
    return differing, not_compared


def gcmc_numbers(samples: dict, start: int) -> dict | None:
    """The grand canonical moves of water of the iterations from ``start`` on, by lambda window, as
    numbers without a verdict: the trials of an insertion and of a deletion and how many were made,
    and the number of waters in the sphere after the moves (its mean, lowest and highest value over
    the iterations that had a move). None for samples of a leg without the moves."""
    if "gcmc" not in samples:
        return None
    from cufep.sampling.gcmc import COUNTS

    data = np.asarray(samples["gcmc"][int(start):], dtype=np.int64)
    out = {name: [int(n) for n in data[:, :, column].sum(axis=0)] for column, name in enumerate(COUNTS[:4])}
    waters = np.where(data[:, :, 4] >= 0, data[:, :, 4], -1).astype(float)
    waters[waters < 0] = np.nan
    moved = np.isfinite(waters).any(axis=0)

    def per_window(function) -> list:
        return [float(function(waters[:, k][np.isfinite(waters[:, k])])) if moved[k] else None
                for k in range(waters.shape[1])]

    out[COUNTS[4]] = {"mean": per_window(np.mean), "lowest": per_window(np.min), "highest": per_window(np.max)}
    return out


def relocation_numbers(samples: dict, start: int) -> dict | None:
    """The water relocation moves of the iterations from ``start`` on, by lambda window, as numbers
    without a verdict: attempted and accepted, into the sphere and out of it. None for samples of
    a leg without the moves."""
    if "relocations" not in samples:
        return None
    counts = np.asarray(samples["relocations"][int(start):], dtype=np.int64).sum(axis=0)
    names = ("attempted_into_the_sphere", "accepted_into_the_sphere", "attempted_out_of_the_sphere",
             "accepted_out_of_the_sphere")
    return {name: [int(n) for n in counts[:, column]] for column, name in enumerate(names)}
