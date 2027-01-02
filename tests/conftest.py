"""Shared fixtures. Unit tests run on the CPU with stock OpenMM (no GPU, no plugin)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]

#: the packages of the preparation of proteins and ligands; a test that uses them is marked
#: ``@pytest.mark.needs(*PREPARATION)`` (or with the ones it uses)
PREPARATION = ("openff.toolkit", "rdkit", "pdbfixer")


def record_equilibration(leg_dir, cfg):
    """Give a retained test schedule its original MD settings for repeat zero."""
    import json

    from cufep.workflow import equil_made_with, leg_seed

    made = equil_made_with(cfg, leg_dir.name, False, leg_seed(cfg, 0, leg_dir.name))
    np.savez(leg_dir / "equil.npz", made_with=json.dumps(made))


def _missing(packages) -> list[str]:
    import importlib.util

    out = []
    for name in packages:
        try:
            found = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            out.append(name)
    return out


def pytest_configure(config):
    config.addinivalue_line("markers", "needs(*packages): the test needs these packages")


def pytest_collection_modifyitems(config, items):
    """A test whose packages are not installed is skipped and says which ones; under CI (the variable
    CI is set) a missing package stops the run instead, so that no test is skipped there unseen
    (review of PR 1: without OpenFF, PDBFixer and RDKit 21 tests failed or errored locally)."""
    import os

    for item in items:
        for mark in item.iter_markers("needs"):
            missing = _missing(mark.args)
            if not missing:
                continue
            if os.environ.get("CI"):
                raise pytest.UsageError(f"{item.nodeid} needs {', '.join(missing)}, which this CI does not have")
            item.add_marker(pytest.mark.skip(reason=f"needs {', '.join(missing)}"))


@pytest.fixture(scope="session")
def repo() -> Path:
    return REPO


def lj_particles(n: int = 8, edge: float = 3.0):
    """``n`` Lennard-Jones particles in a periodic box: (System, positions, box), nm. Small enough
    for MD on the Reference platform in a unit test."""
    import openmm as mm

    system = mm.System()
    system.setDefaultPeriodicBoxVectors(mm.Vec3(edge, 0, 0), mm.Vec3(0, edge, 0), mm.Vec3(0, 0, edge))
    nonbonded = mm.NonbondedForce()
    nonbonded.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nonbonded.setCutoffDistance(1.0)
    for _ in range(n):
        system.addParticle(40.0)
        nonbonded.addParticle(0.0, 0.3, 0.5)
    system.addForce(nonbonded)
    positions = np.array([[0.7 * (i % 2), 0.7 * ((i // 2) % 2), 0.7 * (i // 4)] for i in range(n)]) + 0.5
    return system, positions, edge * np.eye(3)


@pytest.fixture
def other_backend(monkeypatch):
    """A second backend for the plain MD of a leg, in the place of the cuPotential plugin: stock
    OpenMM underneath, so that it runs without a GPU. The fixture gives its class: set ``refuse``
    (it cannot run the System) or ``fail`` (it stops when it makes a Context), read ``contexts``
    (the Contexts it made), ``precisions`` (the precision of each instance) and ``asked`` (every
    name the plain MD asked a backend for)."""
    import openmm as mm

    from cufep.backends.base import BackendError
    from cufep.backends.openmm_stock import StockBackend
    from cufep.sampling import equilibrate

    class OtherBackend(StockBackend):
        name = "cupotential"
        refuse = False
        fail = False
        contexts = 0
        precisions: list = []
        asked: list = []

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            type(self).precisions.append(self.precision)

        def check_system(self, system, integrator="nv", device_index=None):
            if type(self).refuse:
                raise BackendError("this System is not for the plugin")

        def make_context(self, system, integrator, device_index=None):
            if type(self).fail:
                raise mm.OpenMMException("the plugin stopped")
            type(self).contexts += 1
            return super().make_context(system, integrator, device_index)

    made = equilibrate.get_backend

    def get(name, **kwargs):
        OtherBackend.asked.append(name)
        if name == "cupotential":
            return OtherBackend(**kwargs)
        return made(name, **kwargs)

    monkeypatch.setattr(equilibrate, "get_backend", get)
    return OtherBackend


@pytest.fixture(scope="session")
def water_ligand_system():
    """A small TIP3P box in which one water molecule plays the role of the ligand.

    Returns (system, positions_nm, box_nm, ligand_atom_indices). Dispersion correction is
    off so that energies of the alchemical and the original System can be compared exactly.
    """
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u

    ff = app.ForceField("amber14/tip3p.xml")
    mod = app.Modeller(app.Topology(), [])
    mod.addSolvent(ff, boxSize=mm.Vec3(2.0, 2.0, 2.0) * u.nanometer)
    system = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                             constraints=app.HBonds, rigidWater=True, ewaldErrorTolerance=5e-4)
    for f in system.getForces():
        if isinstance(f, mm.NonbondedForce):
            f.setUseDispersionCorrection(False)
    # relax a little so that energies are ordinary numbers
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(1)
    # one thread and deterministic forces: the same configuration in every run. With the threads of the
    # machine it was another one each time, and a test of the water relocation moves whose proposal makes
    # discrete choices from it (which water, which pose) failed once in many runs (2026-11-25)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CPU"),
                     {"Threads": "1", "DeterministicForces": "true"})
    ctx.setPositions(mod.positions)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 1)
    integ.step(200)
    st = ctx.getState(getPositions=True)
    pos = np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer))
    box = np.asarray(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
    del ctx
    ligand = [a.index for a in list(mod.topology.residues())[10].atoms()]
    return system, pos, box, ligand


_DIPEPTIDE_HEAVY = [("ACE", "CH3", "C", (0.00, 0.00, 0.0)), ("ACE", "C", "C", (1.25, 0.85, 0.0)),
                    ("ACE", "O", "O", (1.25, 2.08, 0.0)), ("ALA", "N", "N", (2.45, 0.20, 0.0)),
                    ("ALA", "CA", "C", (3.70, 0.95, 0.0)), ("ALA", "CB", "C", (3.70, 1.75, 1.30)),
                    ("ALA", "C", "C", (4.95, 0.10, 0.0)), ("ALA", "O", "O", (4.95, -1.13, 0.0)),
                    ("NME", "N", "N", (6.15, 0.75, 0.0)), ("NME", "C", "C", (7.40, 0.00, 0.0))]
_DIPEPTIDE_BONDS = {"ACE": [("CH3", "C"), ("C", "O")], "ALA": [("N", "CA"), ("CA", "CB"), ("CA", "C"), ("C", "O")],
                    "NME": [("N", "C")]}


@pytest.fixture(scope="session")
def dipeptides_in_water():
    return build_dipeptides_in_water()


def build_dipeptides_in_water(box_nm: float = 2.4, dispersion_correction: bool = False,
                              water: str = "amber14/tip3p.xml"):
    """Two alanine dipeptides in a small box of water (TIP3P unless ``water`` names another file
    of ``cufep.prep.water``): molecules with torsions and 1-4 pairs.

    Returns (system, topology, positions_nm, box_nm, atoms of the second peptide, atoms of the
    first). The second peptide plays the ligand, the first one the environment that can be hot.
    Dispersion correction is off by default, as in ``water_ligand_system``.
    """
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u

    from cufep.prep.water import water_model_of

    top, pos = app.Topology(), []
    for shift in ((0.4, 0.6, 0.6), (0.4, 1.5, 1.4)):
        chain, previous_c = top.addChain(), None
        for res_name in ("ACE", "ALA", "NME"):
            res, local = top.addResidue(res_name, chain), {}
            for rn, name, element, xyz in _DIPEPTIDE_HEAVY:
                if rn == res_name:
                    local[name] = top.addAtom(name, app.Element.getBySymbol(element), res)
                    pos.append(mm.Vec3(*(0.1 * np.array(xyz) + np.array(shift))))
            for a, b in _DIPEPTIDE_BONDS[res_name]:
                top.addBond(local[a], local[b])
            if previous_c is not None:
                top.addBond(previous_c, local["N"])
            previous_c = local["C"] if res_name != "NME" else None
    ff = app.ForceField("amber14/protein.ff14SB.xml", water)
    mod = app.Modeller(top, pos * u.nanometer)
    # the same configuration in every run and on every machine. OpenMM puts a new hydrogen at a random place
    # next to its atom (Python's random) and minimises: with a fixed seed and the Reference platform that is
    # one geometry, and the MD below runs on one thread with deterministic forces. Without these every build
    # was another configuration, with another number of waters, and the GPU test that holds the two backends
    # to 0.1 kT on it met 0.007 to 0.054 kT in six builds and 0.141 in a seventh
    import random

    state = random.getstate()
    random.seed(20261121)
    try:
        mod.addHydrogens(ff, platform=mm.Platform.getPlatformByName("Reference"))
        mod.addSolvent(ff, model=water_model_of(water).box, boxSize=mm.Vec3(box_nm, box_nm, box_nm) * u.nanometer)
    finally:
        random.setstate(state)
    system = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                             constraints=app.HBonds, rigidWater=True, ewaldErrorTolerance=5e-4)
    for f in system.getForces():
        if isinstance(f, mm.NonbondedForce):
            f.setUseDispersionCorrection(dispersion_correction)
    integ = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(1)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CPU"),
                     {"Threads": "1", "DeterministicForces": "true"})
    ctx.setPositions(mod.positions)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 300)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 1)
    integ.step(300)
    st = ctx.getState(getPositions=True)
    positions = np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer))
    box = np.asarray(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
    del ctx
    chains = list(mod.topology.chains())
    return (system, mod.topology, positions, box, [a.index for a in chains[1].atoms()],
            [a.index for a in chains[0].atoms()])


def reference_context(system, pos, box, platform="Reference"):
    import openmm as mm
    import openmm.unit as u

    integ = mm.VerletIntegrator(0.001 * u.picoseconds)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName(platform))
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in box])
    ctx.setPositions(pos)
    return ctx


def potential(ctx, groups=None) -> float:
    import openmm.unit as u

    kwargs = {} if groups is None else {"groups": groups}
    return ctx.getState(getEnergy=True, **kwargs).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)


def waters_swapped_across_the_cutoff(system, pos, box, ligand, cutoff_nm: float):
    """``pos`` with two waters of the environment in each other's place, for a System of 3-site waters whose
    ligand is one of them: the water within the cutoff of the first ligand atom whose oxygen has the largest
    Lennard-Jones energy with it, and the water whose oxygen is farthest from it (0.3 nm or more beyond the
    cutoff). Both are the same molecule, so the configuration is the one it was with other atom numbers, and
    every energy is what it was; but every pair of the ligand with the first water has left the cutoff and every
    pair with the second one has entered it. Returns (the positions, the Lennard-Jones energy in kJ/mol of the
    ligand atom with the oxygen that came next to it)."""
    import openmm as mm
    import openmm.unit as u

    from cufep.alchemy.lrc import minimum_image

    pos = np.asarray(pos, dtype=float)
    nonbonded = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    molecules = [sorted(m) for m in mm.Context(system, mm.VerletIntegrator(0.001),
                                               mm.Platform.getPlatformByName("Reference")).getMolecules()]
    waters = [m for m in molecules if len(m) == 3 and not set(m) & set(ligand)]
    oxygens = np.array([m[0] for m in waters])
    distance = np.linalg.norm(minimum_image(pos[oxygens] - pos[ligand[0]], np.asarray(box, dtype=float)), axis=1)
    _q, sigma, epsilon = nonbonded.getParticleParameters(int(oxygens[0]))
    x = (sigma.value_in_unit(u.nanometer) / distance) ** 6
    pair = 4.0 * epsilon.value_in_unit(u.kilojoule_per_mole) * (x * x - x)
    near = int(np.argmax(np.where(distance < cutoff_nm, np.abs(pair), -1.0)))
    far = int(np.argmax(distance))
    assert distance[far] > cutoff_nm + 0.3, "no water far enough beyond the cutoff"
    swapped = pos.copy()
    swapped[waters[near]], swapped[waters[far]] = pos[waters[far]], pos[waters[near]]
    return swapped, float(pair[near])


#: the test matrix of the states of a path (issue #34, work 1): REST2 off and on; the two coefficients of the
#: restraint equal in every window (the whole restraint comes on with the progress of the leg) and different
#: (its dihedral terms first); and what is softened in the ligand
PATH_CHECK_SOFTENED = {
    "no_axis": "no rotatable bond: the force of the softened torsions has no term",
    "one_axis": "the CA-C bond of the alanine: several Fourier terms of one torsion",
    "impropers": "the N-CA and CA-C bonds of the alanine: an improper torsion of the force field has the N-CA "
                 "bond as its two middle atoms and is not softened",
}
PATH_CHECK_CASES = [(rest2, coefficients, softened) for rest2 in (False, True)
                    for coefficients in ("equal", "different") for softened in PATH_CHECK_SOFTENED]


def path_check_case(dipeptides, rest2: bool, coefficients: str, softened: str) -> dict:
    """One cell of the test matrix as the arguments of :func:`cufep.alchemy.path_check.path_state_record` (all
    but the platform): the two dipeptides of :func:`build_dipeptides_in_water` (``dipeptides``), the second one
    the ligand, restrained to the first by a Boresch restraint whose reference values are 0.05 away from the
    configuration. Six states: the ends and the middle of discharge, and two windows inside vanish."""
    import openmm as mm
    import openmm.unit as u

    from cufep.alchemy.factory import bonded_pairs, make_alchemical_system
    from cufep.alchemy.paths import LegPath
    from cufep.alchemy.restraints import BoreschRestraint
    from cufep.alchemy.schedule import schedule_from_windows

    system, top, pos, box, ligand, other = dipeptides
    names = {(a.residue.chain.index, a.residue.name, a.name): a.index for a in top.atoms()}
    host = tuple(names[0, "ALA", n] for n in ("CA", "N", "C"))
    guest = tuple(names[1, "ALA", n] for n in ("CA", "N", "C"))
    here = BoreschRestraint(host, guest, 0, 0, 0, 0, 0, 0).values(pos)
    restraint = BoreschRestraint(host, guest, *(float(v) + 0.05 for v in here))
    n_ca, ca_c = (names[1, "ALA", "N"], names[1, "ALA", "CA"]), (names[1, "ALA", "CA"], names[1, "ALA", "C"])
    axes = {"no_axis": [], "one_axis": [ca_c], "impropers": [n_ca, ca_c]}[softened]
    hot = other[:12] if rest2 else ()
    alch = make_alchemical_system(system, ligand, rest2=rest2, rest2_atoms=hot, softened_axes=axes)
    alch.system.addForce(restraint.create_force(parts=True))
    first = make_alchemical_system(system, ligand, rest2=rest2, rest2_atoms=hot)
    first.system.addForce(restraint.create_force())
    path = LegPath("complex", {"equal": "synchronous", "different": "staged"}[coefficients], "rotatable")
    windows = {"discharge": [0.0, 0.5, 1.0], "vanish": [0.0, 0.4, 0.8, 1.0]}
    schedule = schedule_from_windows(list(path.stages), windows, windows, rest2_scale=2.0 if rest2 else 1.0, path=path)
    # the impropers of the force field whose two middle atoms are a softened bond
    bonds, wanted = bonded_pairs(system), {(min(i, j), max(i, j)) for i, j in axes}
    impropers = 0
    for force in system.getForces():
        if type(force) is mm.PeriodicTorsionForce:
            for t in range(force.getNumTorsions()):
                i, j, k, l, _n, _phase, kval = force.getTorsionParameters(t)
                proper = all((min(a, b), max(a, b)) in bonds for a, b in ((i, j), (j, k), (k, l)))
                impropers += (not proper and (min(j, k), max(j, k)) in wanted
                              and kval.value_in_unit(u.kilojoule_per_mole) != 0.0)
    return {"system": alch.system, "first_path_system": first.system, "states": schedule.states, "positions": pos,
            "box": box, "ligand": ligand,
            "description": {"molecules": "two alanine dipeptides in water, the second one the ligand",
                            "rest2": bool(rest2), "restraint_coefficients": coefficients, "softened": softened,
                            "softened_bonds": len(axes), "what_is_softened": PATH_CHECK_SOFTENED[softened],
                            "impropers_about_the_softened_bonds": int(impropers)}}


def as_earlier_version(hrex_dir, counts: bool = True) -> Path:
    """Rewrite the samples of a leg as the versions before the manifest wrote them: one samples.h5 that
    holds everything, with extendable datasets (frames in compressed chunks of 8), its attributes as HDF5
    attributes (dicts and lists as JSON text), and the counts dataset of the previous version (``counts``)
    or none (the versions before it). The manifest and the segments are removed, and the record of the start
    numbers, which versions before 2026-12-15 did not write. Returns samples.h5."""
    import json

    import h5py
    import numpy as np

    from cufep.sampling.storage import read_samples

    d = Path(hrex_dir)
    data = read_samples(d)
    attrs = data.pop("attrs")
    for path in [*d.glob("segment_*"), d / "manifest.json", d / "samples.h5", d / "starts.json"]:
        if path.exists():
            path.unlink()
    n, k, s = data["u"].shape
    with h5py.File(d / "samples.h5", "w") as h5:
        h5.create_dataset("u", data=data["u"], maxshape=(None, k, s), chunks=(16, k, s))
        h5.create_dataset("states", data=np.asarray(data["states"], dtype="i4"), maxshape=(None, k), chunks=(256, k))
        h5.create_dataset("volume", data=data["volume"], maxshape=(None, k), chunks=(256, k))
        for name, chunk in (("lrc_iter", 1024), ("lrc_du", 1024), ("frame_iter", 256)):
            h5.create_dataset(name, data=data[name], maxshape=(None,), chunks=(chunk,))
        if "frames" in data:
            a = data["frames"].shape[1]
            h5.create_dataset("frames", data=data["frames"], maxshape=(None, a, 3), chunks=(8, a, 3),
                              compression="gzip", compression_opts=1)
            h5.create_dataset("frame_box", data=data["frame_box"], maxshape=(None, 3, 3))
        for key, value in attrs.items():
            if value is not None:
                h5.attrs[key] = json.dumps(value) if isinstance(value, (dict, list)) else value
        if counts:
            h5.create_dataset("committed_counts", data=np.array([n, len(data["lrc_iter"]), len(data["frame_iter"])],
                                                                dtype="i8"))
    return d / "samples.h5"


def edit_attributes(hrex_dir, set: dict | None = None, remove=()) -> None:
    """Change the recorded attributes of the samples of a leg of this version (in its manifest)."""
    from cufep.sampling.storage import _write_manifest, read_manifest

    manifest = read_manifest(hrex_dir)
    assert manifest is not None, f"{hrex_dir} has no manifest"
    attrs = dict(manifest.get("attrs") or {})
    attrs.update(set or {})
    for key in remove:
        attrs.pop(key, None)
    manifest["attrs"] = attrs
    _write_manifest(Path(hrex_dir), manifest)


# ---- a relative transformation (cufep.rbfe), for the unit and the GPU tests ------------------------------
TOLUENE, PHENOL = "Cc1ccccc1", "Oc1ccccc1"
#: atoms of toluene -> phenol with explicit hydrogens (RDKit's AddHs order): the six ring carbons and the
#: five ring hydrogens; the methyl carbon and its hydrogens (0, 7, 8, 9) and the oxygen and its hydrogen (0, 7)
#: are unique
RING_MAP = {**{i: i for i in range(1, 7)}, **{10 + k: 8 + k for k in range(5)}}


class _Ligand:
    def __init__(self, offmol):
        self.offmol = offmol


def _molecules(smiles_b: str = PHENOL, core_b: dict | None = None):
    """Two molecules with a 3D pose each, B placed onto A on the mapped atoms, and Gasteiger charges."""
    from openff.toolkit import Molecule
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolAlign
    from rdkit.Geometry import Point3D

    core_b = RING_MAP if core_b is None else core_b
    a = Chem.AddHs(Chem.MolFromSmiles(TOLUENE))
    AllChem.EmbedMolecule(a, randomSeed=11)
    b = Chem.AddHs(Chem.MolFromSmiles(smiles_b))
    xyz_a = a.GetConformer().GetPositions()
    AllChem.EmbedMolecule(b, randomSeed=11, coordMap={j: Point3D(*xyz_a[i]) for i, j in core_b.items()
                                                      if b.GetAtomWithIdx(j).GetAtomicNum() > 1})
    rdMolAlign.AlignMol(b, a, atomMap=[(j, i) for i, j in core_b.items()])
    out = []
    for name, mol in (("A", a), ("B", b)):
        mol.SetProp("_Name", name)
        off = Molecule.from_rdkit(mol, allow_undefined_stereo=True)
        off.assign_partial_charges("gasteiger")
        out.append(_Ligand(off))
    return out


def build_hybrid_edge(smiles_b: str = PHENOL, core_b: dict | None = None, box_nm: float = 2.4,
                      with_topologies: bool = False):
    """A relative transformation for the tests: toluene (A) into phenol (B, or ``smiles_b``) in a box of water,
    Systems A and B with the same water, the ligand of A first and that of B last (as an edge is built).
    Returns (system A, positions A, ligand A, system B, positions B, ligand B, core map, box), indices of the
    Systems, positions in nm; with ``with_topologies`` also (topology A, topology B) at the end."""
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u

    from cufep.prep.forcefield import ForceFieldSpec, SystemSpec, create_system, make_forcefield

    lig_a, lig_b = _molecules(smiles_b, core_b)
    # each end state with its own ligand alone, as cufep.rbfe.prep builds them
    field = make_forcefield(ForceFieldSpec(), [lig_a])
    field_b = make_forcefield(ForceFieldSpec(), [lig_b])
    top_a = lig_a.offmol.to_topology().to_openmm()
    pos_a = lig_a.offmol.conformers[0].m_as("nanometer") + 1.0
    modeller = app.Modeller(top_a, pos_a * u.nanometer)
    modeller.addSolvent(field, boxSize=mm.Vec3(box_nm, box_nm, box_nm) * u.nanometer)
    spec = SystemSpec(cutoff_nm=0.9)
    system_a = create_system(field, modeller.topology, spec)
    n_a = lig_a.offmol.n_atoms
    modeller_b = app.Modeller(modeller.topology, modeller.positions)
    modeller_b.delete([next(modeller_b.topology.residues())])
    top_b = lig_b.offmol.to_topology().to_openmm()
    modeller_b.add(top_b, (lig_b.offmol.conformers[0].m_as("nanometer") + 1.0) * u.nanometer)
    system_b = create_system(field_b, modeller_b.topology, spec)
    for system in (system_a, system_b):
        for f in system.getForces():
            if isinstance(f, mm.NonbondedForce):
                f.setUseDispersionCorrection(False)
    pos_a = np.asarray(modeller.positions.value_in_unit(u.nanometer))
    pos_b = np.asarray(modeller_b.positions.value_in_unit(u.nanometer))
    n_b_total = system_b.getNumParticles()
    n_b = lig_b.offmol.n_atoms
    ligand_a = list(range(n_a))
    ligand_b = list(range(n_b_total - n_b, n_b_total))
    core = {i: n_b_total - n_b + j for i, j in (RING_MAP if core_b is None else core_b).items()}
    box = np.asarray(modeller.topology.getPeriodicBoxVectors().value_in_unit(u.nanometer))
    if with_topologies:
        return system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core, box, (modeller.topology,
                                                                               modeller_b.topology)
    return system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core, box


def check_hot_protein_and_tail(make_context, tolerance):
    """Seven protein sites, two waters and a ligand with a changing LJ well.

    Compare the fixed-cell correction and all-state evaluator with a separate,
    static System per mask using OpenMM's native ligand tail. The ordered
    protein chains have 4, 3, 2 and 1 hot atoms. The fifth torsion is improper.
    """
    from types import SimpleNamespace

    import openmm as mm
    import openmm.unit as u

    from cufep.alchemy.schedule import fixed_schedule
    from cufep.rbfe.dispersion import fixed_cell_correction
    from cufep.rbfe.hybrid import make_hybrid_system
    from cufep.rbfe.states import HybridEnergyEvaluator
    from cufep.sampling.gcmc import WaterSwitch, ghosts_off
    from cufep.sampling.states import set_state

    box = np.eye(3) * 3.2
    xyz = [[.3 + i * .35, .7 + .12 * (i % 2), .6 + .07 * (i % 3)] for i in range(7)]
    for x in (.6, 1.7):
        xyz.extend([[x, 1.6, .6], [x+.09, 1.6, .6], [x, 1.69, .6]])
    xyz = np.array([*xyz, [1., 1.2, .55]])
    waters = np.arange(7, 13).reshape(2, 3)
    epsilon = np.array([.27] * 7 + [.62, 0., 0.] * 2 + [.45])
    spec = SimpleNamespace(waters=waters, sigma=np.full(14, .31), epsilon=epsilon, charge=np.zeros(14),
                           cutoff_nm=.9, initial_on=lambda: np.ones(2, dtype=bool))

    def end(depth):
        system = mm.System()
        system.setDefaultPeriodicBoxVectors(*box)
        nb = mm.NonbondedForce()
        nb.setNonbondedMethod(mm.NonbondedForce.PME)
        nb.setUseDispersionCorrection(False)
        nb.setCutoffDistance(.9)
        bonds, terms = mm.HarmonicBondForce(), mm.PeriodicTorsionForce()
        for i, eps in enumerate(epsilon):
            system.addParticle(12.)
            nb.addParticle(0., .31, depth if i == 13 else eps)
        for i in range(6):
            bonds.addBond(i, i+1, .36, 50.)
        for i in range(4):
            terms.addTorsion(i, i+1, i+2, i+3, 3, .4, 5.)
        terms.addTorsion(0, 2, 1, 3, 2, .2, 7.)
        for force in (nb, bonds, terms):
            system.addForce(force)
        return system

    hybrid = make_hybrid_system(end(.45), xyz, [13], end(.21), xyz, [13], {13: 13}, rest2=True,
                                rest2_atoms=range(4), boundary_torsions=True, ligand_lj_lrc=True)
    assert (hybrid.rest2_torsions, hybrid.boundary_terms) == (4, 3)
    native = mm.XmlSerializer.clone(hybrid.system)
    fixed_cell_correction(hybrid, spec, box)
    ctx = make_context(hybrid.system, xyz, box)
    switch = WaterSwitch(ctx, spec)
    states = fixed_schedule(["morph"], {"morph": 6}, rest2_scale=2.).states
    evaluator = HybridEnergyEvaluator(ctx, states, 300., None)
    for mask in ([True, False], [True, True]):
        switch.apply(mask)
        reference = mm.XmlSerializer.clone(native)
        ghosts_off(reference, waters[~np.array(mask)].ravel())
        other = make_context(reference, xyz, box)
        reduced, _ = evaluator.reduced_potentials()
        for state, value in zip(states, reduced, strict=True):
            set_state(ctx, state)
            set_state(other, state)
            assert value == pytest.approx(evaluator.beta * potential(other), abs=tolerance)
            forces = [c.getState(getForces=True).getForces(asNumpy=True).value_in_unit_system(u.md_unit_system)
                      for c in (ctx, other)]
            np.testing.assert_allclose(*forces, rtol=0., atol=tolerance)
        del other


def check_ncmc_round_trip(backend, *, position_tol, velocity_tol, work_tol):
    """Displace a harmonic bond (reduced mass 3 Da) at all 80 water perturbations.

    The water is ideal so the only force changing with lambda is the bond. With
    zero friction and a fixed cell we can reverse the entire interacting path.
    """
    import openmm as mm
    import openmm.unit as u

    from cufep.sampling.gcncmc import _WaterPath

    box = np.eye(3) * 3.2
    system = mm.System()
    system.setDefaultPeriodicBoxVectors(*box)
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(nb.PME if backend.name == "cupotential" else nb.CutoffPeriodic)
    nb.setEwaldErrorTolerance(5e-4)
    nb.setCutoffDistance(.9)
    nb.setUseDispersionCorrection(False)
    x = np.array([[.5, .5, .5], [1.04, .5, .5], [2., 2., 2.], [2.096, 2., 2.], [2., 2.096, 2.]])
    v = np.zeros_like(x)
    v[:2, 0] = [-.25, .25]
    for mass in (6., 6., 16., 1., 1.):
        system.addParticle(mass)
        nb.addParticle(0., .3, 0.)
    for i, j in ((2, 3), (2, 4), (3, 4)):
        system.addConstraint(i, j, np.linalg.norm(x[i] - x[j]))
        nb.addException(i, j, 0., 1., 0.)
    system.addForce(nb)
    md = backend.make_integrator(300 * u.kelvin, 0 / u.picosecond, 4 * u.femtosecond, seed=3)
    live = backend.make_context(backend.prepare_system(system, 0), md, 0)
    # A period close to 40 steps makes missed half kicks accumulate coherently.
    spring = mm.CustomBondForce("0.5*4650*(r-0.5-0.12*(ws_old_lj+ws_old_q))^2")
    spring.addGlobalParameter("ws_old_lj", 1.)
    spring.addGlobalParameter("ws_old_q", 1.)
    spring.addBond(0, 1, [])
    system.addForce(spring)
    path = _WaterPath(live, [[2, 3, 4]], 0, 300., 7, grand=True, friction_per_ps=0.,
                      trial_source=system, trial_backend=backend, device=0)

    def run(positions, velocities, insert):
        path._start(box, positions, velocities, insert)  # reverses on-step velocities
        steps, work = path._protocol_work()
        assert steps == 3160
        state = path.trial.getState(getPositions=True, getVelocities=True)
        return (state.getPositions(asNumpy=True).value_in_unit(u.nanometer),
                state.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond), work)

    y, end, forward = run(x, -v, True)
    returned, reversed_v, reverse = run(y, end, False)
    assert abs(forward) > 0.1
    # With kicks only at the two path endpoints, Reference missed the start
    # by 0.0121 nm and 0.425 nm/ps and the two works summed to -7.05 kJ/mol.
    print(f"NCMC round trip: {np.max(abs(returned[:2] - x[:2])):.3g} nm, "
          f"{np.max(abs(reversed_v[:2] + v[:2])):.3g} nm/ps, {forward + reverse:.3g} kJ/mol")
    np.testing.assert_allclose(returned[:2], x[:2], rtol=0., atol=position_tol)
    np.testing.assert_allclose(reversed_v[:2], -v[:2], rtol=0., atol=velocity_tol)
    assert forward + reverse == pytest.approx(0., abs=work_tol)
