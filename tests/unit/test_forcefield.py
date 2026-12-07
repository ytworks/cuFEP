"""The force field of the ligand (``forcefield.ligand``): a GAFF version or a SMIRNOFF force field, the charges cuFEP
assigned, and the refusal of a name that is neither."""
from __future__ import annotations

import os

import numpy as np
import pytest


def _toluene_with_charges():
    """Toluene with a pose and charges that no charge method of a template generator gives (Gasteiger, shifted
    between two atoms): a generator that computed charges of its own would not reproduce them."""
    from conftest import TOLUENE
    from openff.toolkit import Molecule
    from openff.units import unit

    mol = Molecule.from_smiles(TOLUENE)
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


@pytest.mark.parametrize("name, message", [
    ("gaff-9.99", r"'gaff-9.99' is not a GAFF version openmmforcefields has; use one of .*gaff-2.11"),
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
    for known in ("gaff-2.11", "openff-2.2.1", "openff-2.2.1.offxml"):
        assert Config.model_validate({"system": {"protein": "p.pdb", "ligand": "l.sdf"},
                                      "forcefield": {"ligand": known}}).forcefield.ligand == known
