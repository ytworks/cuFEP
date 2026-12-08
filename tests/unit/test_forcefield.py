"""The force field of the ligand (``forcefield.ligand``): a GAFF version or a SMIRNOFF force field, the charges cuFEP
assigned, and the refusal of a name that is neither."""
from __future__ import annotations

import os

import numpy as np
import pytest


def _toluene_with_charges(smiles: str | None = None):
    """Toluene (or ``smiles``) with a pose and charges that no charge method of a template generator gives
    (Gasteiger, shifted between two atoms): a generator that computed charges of its own would not reproduce them."""
    from conftest import TOLUENE
    from openff.toolkit import Molecule
    from openff.units import unit

    mol = Molecule.from_smiles(smiles or TOLUENE)
    mol.generate_conformers(n_conformers=1)
    mol.assign_partial_charges("gasteiger")
    charges = mol.partial_charges.m_as(unit.elementary_charge).copy()
    charges[0] += 0.05
    charges[-1] -= 0.05
    mol.partial_charges = charges * unit.elementary_charge

    class Ligand:
        offmol = mol
    return Ligand(), charges


def _energies(system, positions) -> dict[str, float]:
    """kJ/mol of every force of ``system`` (each in a group of its own) on the CPU platform."""
    import openmm as mm
    import openmm.unit as u

    for k, force in enumerate(system.getForces()):
        force.setForceGroup(k)
    ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(positions)
    return {type(f).__name__: ctx.getState(getEnergy=True, groups={k}).getPotentialEnergy()
            .value_in_unit(u.kilojoule_per_mole) for k, f in enumerate(system.getForces())}


@pytest.mark.needs("openff.toolkit", "openmmforcefields", "rdkit")
def test_a_gaff_ligand_has_the_terms_of_gaff_and_the_charges_cufep_gave_it():
    """``forcefield.ligand: gaff-2.11``: the System of the ligand is the one openmmforcefields makes with GAFF 2.11
    (antechamber's atom types) for the same molecule and charges, term by term, and its charges are those cuFEP
    assigned; the SMIRNOFF force field of the default gives other terms."""
    import openmm.app as app
    import openmm.unit as u
    from openmmforcefields.generators import SystemGenerator

    from cufep.prep.forcefield import ForceFieldSpec, make_forcefield

    ligand, charges = _toluene_with_charges()
    top = ligand.offmol.to_topology().to_openmm()
    pos = ligand.offmol.conformers[0].m_as("nanometer") * u.nanometer
    kwargs = dict(nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False, removeCMMotion=False)

    gaff = make_forcefield(ForceFieldSpec(ligand="gaff-2.11"), [ligand]).createSystem(top, **kwargs)
    nb = next(f for f in gaff.getForces() if type(f).__name__ == "NonbondedForce")
    given = np.array([nb.getParticleParameters(i)[0].value_in_unit(u.elementary_charge)
                      for i in range(nb.getNumParticles())])
    assert np.abs(given - charges).max() < 1e-12

    reference = SystemGenerator(small_molecule_forcefield="gaff-2.11", molecules=[ligand.offmol],
                                forcefield_kwargs=dict(constraints=None, rigidWater=False, removeCMMotion=False),
                                nonperiodic_forcefield_kwargs=dict(nonbondedMethod=app.NoCutoff)).create_system(top)
    ours, theirs = _energies(gaff, pos), _energies(reference, pos)
    assert ours.keys() == theirs.keys()
    for name in ours:
        assert ours[name] == pytest.approx(theirs[name], abs=1e-6), name

    sage = _energies(make_forcefield(ForceFieldSpec(), [ligand]).createSystem(top, **kwargs), pos)
    assert max(abs(sage[name] - ours[name]) for name in ours) > 1.0     # kJ/mol


def _terms(system, topology) -> dict:
    """The parameters of ``system`` in a form that does not depend on the order the terms were made in: bonds and
    angles by their atoms, proper torsions by their atoms in either direction, improper torsions by their central
    atom (the one bonded to the three others) and the set of the others, each with (periodicity, phase, k)."""
    import openmm as mm

    bonded = {frozenset((a.index, b.index)) for a, b in topology.bonds()}
    out = {"bonds": {}, "angles": {}, "propers": {}, "impropers": {}}
    for force in system.getForces():
        if isinstance(force, mm.HarmonicBondForce):
            for k in range(force.getNumBonds()):
                i, j, r, kb = force.getBondParameters(k)
                out["bonds"][frozenset((i, j))] = (r._value, kb._value)
        elif isinstance(force, mm.HarmonicAngleForce):
            for k in range(force.getNumAngles()):
                i, j, m, th, ka = force.getAngleParameters(k)
                out["angles"][(min(i, m), j, max(i, m))] = (th._value, ka._value)
        elif isinstance(force, mm.PeriodicTorsionForce):
            for k in range(force.getNumTorsions()):
                i, j, m, n, per, phase, kt = force.getTorsionParameters(k)
                term = (per, round(phase._value, 4), round(kt._value, 4))
                if kt._value == 0.0:
                    continue
                if {frozenset((i, j)), frozenset((j, m)), frozenset((m, n))} <= bonded:
                    key = (i, j, m, n) if (i, j, m, n) < (n, m, j, i) else (n, m, j, i)
                    out["propers"].setdefault(key, set()).add(term)
                else:
                    quad = (i, j, m, n)
                    centre = next(a for a in quad if sum(frozenset((a, b)) in bonded for b in quad if b != a) == 3)
                    key = (centre, frozenset(a for a in quad if a != centre))
                    out["impropers"].setdefault(key, set()).add(term)
    return out


@pytest.mark.needs("openff.toolkit", "openmmforcefields", "rdkit")
def test_gaff2_2_30_gives_a_ligand_the_terms_ambertools_26_gives_it(tmp_path):
    """``forcefield.ligand: gaff-2.2.30`` (GAFF2 2.30, AmberTools 26.0): the System of a ligand has, term by term, the
    parameters that AmberTools 26.0 itself gives it (its antechamber, its parmchk2 with its gaff2.dat, its tleap), with
    the same charges, and the same energies of bonds, angles and nonbonded interactions. The molecule
    (N-(pyridin-2-yl)benzamide, the amide between two aromatic rings of the TYK2 ligands) has two impropers that 2.30
    changed (``ca-nb-ca-ns``, ``ca-h4-ca-nb``: 1.1 kcal/mol with 2.2.20, 10.5 with 2.30), and one (``c -ca-ca-ca``, the
    ring carbon that holds the amide carbon) that the parmchk2 of AmberTools 24.8 matches, given the same gaff2.dat,
    to the general term ``X -X -cc-X`` of 2.30 (10.5) while that of 26.0 gives it 1.1 (the review of e7fc6e3): the
    System has the value of 26.0, so the programs of 26.0 made it."""
    import subprocess

    import openmm.app as app
    import openmm.unit as u

    from cufep.prep.forcefield import ForceFieldSpec, ambertools_environment, gaff_parameter_file, make_forcefield

    ligand, charges = _toluene_with_charges("O=C(Nc1ccccn1)c1ccccc1")
    mol = ligand.offmol
    top = mol.to_topology().to_openmm()
    pos = mol.conformers[0].m_as("nanometer") * u.nanometer
    kwargs = dict(nonbondedMethod=app.NoCutoff, constraints=None, rigidWater=False, removeCMMotion=False)
    ours = make_forcefield(ForceFieldSpec(ligand="gaff-2.2.30"), [ligand]).createSystem(top, **kwargs)
    older = make_forcefield(ForceFieldSpec(ligand="gaff-2.2.20"), [ligand]).createSystem(top, **kwargs)

    # AmberTools 26.0's own route: its antechamber's GAFF2 types, the charges cuFEP gave, its parmchk2 with its
    # gaff2.dat, its tleap
    dat = gaff_parameter_file("gaff-2.2.30")
    mol.to_file(str(tmp_path / "l.sdf"), file_format="sdf")
    path = f"{ambertools_environment('gaff-2.2.30') / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"
    run = dict(cwd=tmp_path, check=True, capture_output=True, env=dict(os.environ, PATH=path))
    subprocess.run(["antechamber", "-i", "l.sdf", "-fi", "sdf", "-o", "t.mol2", "-fo", "mol2", "-at", "gaff2",
                    "-dr", "no"], **run)
    lines, k, atoms = (tmp_path / "t.mol2").read_text().splitlines(), 0, False
    for n, line in enumerate(lines):
        if line.startswith("@<TRIPOS>"):
            atoms = line.startswith("@<TRIPOS>ATOM")
        elif atoms and line.strip():
            fields = line.split()
            lines[n] = " ".join(fields[:8] + [f"{charges[k]:.10f}"])
            k += 1
    assert k == mol.n_atoms
    (tmp_path / "q.mol2").write_text("\n".join(lines) + "\n")
    subprocess.run(["parmchk2", "-i", "q.mol2", "-f", "mol2", "-p", str(dat), "-o", "l.frcmod", "-s", "2", "-a", "Y"],
                   **run)
    (tmp_path / "leap.in").write_text(f"loadamberparams {dat}\nloadamberparams l.frcmod\nm = loadmol2 q.mol2\n"
                                      "saveamberparm m l.prmtop l.inpcrd\nquit\n")
    subprocess.run(["tleap", "-f", "leap.in"], **run)
    reference = app.AmberPrmtopFile(str(tmp_path / "l.prmtop")).createSystem(**kwargs)

    mine, theirs = _terms(ours, top), _terms(reference, top)
    for kind in ("bonds", "angles"):           # a prmtop keeps 8 significant digits (angles in radians)
        assert mine[kind].keys() == theirs[kind].keys(), kind
        for key, value in mine[kind].items():
            assert value == pytest.approx(theirs[kind][key], rel=1e-6), (kind, key)
    for kind in ("propers", "impropers"):
        assert mine[kind] == theirs[kind], kind
    a, b = _energies(ours, pos), _energies(reference, pos)
    for name in ("HarmonicBondForce", "HarmonicAngleForce", "NonbondedForce"):
        assert a[name] == pytest.approx(b[name], abs=1e-4), name
    before = _terms(older, top)["impropers"]
    changed = [key for key, terms in mine["impropers"].items() if terms != before.get(key)]
    assert len(changed) == 2
    for key in changed:                         # kJ/mol of 10.5 and 1.1 kcal/mol, periodicity 2, phase 180 degrees
        assert mine["impropers"][key] == {(2, 3.1416, 43.932)} and before[key] == {(2, 3.1416, 4.6024)}, key
    # atoms 0-14 are the heavy atoms in the order of the SMILES: 1 the amide carbon, 9 the ring carbon that holds it
    assert mine["impropers"][(9, frozenset({1, 10, 14}))] == {(2, 3.1416, 4.6024)}


@pytest.mark.needs("openff.toolkit", "openmmforcefields", "rdkit")
def test_the_working_directory_stays_when_a_gaff_template_fails(tmp_path, monkeypatch):
    """openmmforcefields runs antechamber and parmchk2 after it has changed the working directory of the process
    (os.chdir), and an error of parmchk2 leaves the process there; cuFEP keeps its own, where the outputs of a run
    are written."""
    import openmm.app as app
    from openmmforcefields.generators import GAFFTemplateGenerator

    from cufep.prep.forcefield import ForceFieldSpec, make_forcefield

    def fails_elsewhere(self, forcefield, residue):
        os.chdir(tmp_path)
        raise RuntimeError("parmchk2 failed")

    monkeypatch.setattr(GAFFTemplateGenerator, "generator", fails_elsewhere)
    ligand, _ = _toluene_with_charges()
    field = make_forcefield(ForceFieldSpec(ligand="gaff-2.11"), [ligand])
    here = os.getcwd()
    with pytest.raises(RuntimeError, match="parmchk2 failed"):
        field.createSystem(ligand.offmol.to_topology().to_openmm(), nonbondedMethod=app.NoCutoff)
    assert os.getcwd() == here


def test_an_added_gaff_version_without_its_ambertools_is_refused_when_the_configuration_is_read(tmp_path,
                                                                                                     monkeypatch):
    """``gaff-2.2.30`` where the AmberTools 26.0 environment is missing: refused before anything is written, with the
    environment it needs."""
    from cufep.config.schema import Config
    from cufep.prep import forcefield

    monkeypatch.setattr(forcefield, "ambertools_environment", lambda version: tmp_path / "ambertools26")
    with pytest.raises(ValueError, match=r"'gaff-2.2.30' needs the AmberTools environment .*ambertools26"):
        Config.model_validate({"system": {"protein": "p.pdb", "ligand": "l.sdf"},
                               "forcefield": {"ligand": "gaff-2.2.30"}})


@pytest.mark.parametrize("name, message", [
    ("gaff-9.99", r"'gaff-9.99' is not a GAFF version cuFEP has; use one of .*gaff-2.11.*gaff-2.2.30"),
    ("openff-0.0.1", "forcefield.ligand = 'openff-0.0.1' is neither a GAFF version"),
    ("gaff2.11", "forcefield.ligand = 'gaff2.11' is neither a GAFF version"),
])
def test_a_ligand_force_field_cufep_cannot_build_is_refused_when_the_configuration_is_read(name, message):
    """Before anything is written: the absolute and the relative configuration refuse to exist with it (until now the
    name reached the template generator in the middle of the preparation, after the charges were written)."""
    from cufep.config.schema import Config
    from cufep.rbfe.config import RbfeConfig

    with pytest.raises(ValueError, match=message):
        Config.model_validate({"system": {"protein": "p.pdb", "ligand": "l.sdf"}, "forcefield": {"ligand": name}})
    with pytest.raises(ValueError, match=message):
        RbfeConfig.model_validate({"system": {"protein": "p.pdb", "ligands": "l.sdf"}, "forcefield": {"ligand": name}})
    for known in ("gaff-2.11", "gaff-2.2.30", "openff-2.2.1", "openff-2.2.1.offxml", "openff-2.3.0"):
        assert Config.model_validate({"system": {"protein": "p.pdb", "ligand": "l.sdf"},
                                      "forcefield": {"ligand": known}}).forcefield.ligand == known
