"""The constraints the integrator of the cuPotential plugin cannot solve are found before a run.

The ``LangevinMiddleIntegrator`` of plugin 0.3.5 solves only SETTLE and SHAKE clusters and refuses, when its
Context is created, a System with a constraint that needs CCMA. ``CuPotentialBackend.check_system`` counts those
constraints by the plugin's rule, so that a leg goes to its fallback before the run (review of b5f706b: four
particles chained by three equal constraints passed the check, and cuPotential was chosen for them)."""
from __future__ import annotations

import openmm as mm
import openmm.app as app
import openmm.unit as u
import pytest

from cufep.backends.base import BackendError
from cufep.backends.cupotential import (
    MIN_BOX_CUTOFF_RATIO,
    REQUIRED_EWALD_TOLERANCE,
    CuPotentialBackend,
    constraints_needing_ccma,
)

C, H, D, O = 12.011, 1.008, 2.014, 15.999
CH, OH, HH = 0.109, 0.09572, 0.15139


def pme_system(masses, constraints, cutoff_nm: float = 1.0) -> mm.System:
    """Particles with ``masses`` and ``constraints`` (atom, atom, nm) in a PME System the plugin takes otherwise."""
    system = mm.System()
    nonbonded = mm.NonbondedForce()
    nonbonded.setNonbondedMethod(mm.NonbondedForce.PME)
    nonbonded.setCutoffDistance(cutoff_nm)
    nonbonded.setEwaldErrorTolerance(REQUIRED_EWALD_TOLERANCE)
    for m in masses:
        system.addParticle(m)
        nonbonded.addParticle(0.0, 0.3, 0.0)
    for a, b, length in constraints:
        system.addConstraint(a, b, length)
    system.addForce(nonbonded)
    edge = MIN_BOX_CUTOFF_RATIO * cutoff_nm + 0.2
    system.setDefaultPeriodicBoxVectors(mm.Vec3(edge, 0, 0), mm.Vec3(0, edge, 0), mm.Vec3(0, 0, edge))
    return system


CASES = {
    # the reviewer's System: a chain is no SETTLE triangle and no star
    "chain of four atoms, three equal constraints": ([C] * 4, [(0, 1, 0.15), (1, 2, 0.15), (2, 3, 0.15)], 3),
    "methyl, equal lengths and masses (SHAKE)": ([C, H, H, H], [(0, 1, CH), (0, 2, CH), (0, 3, CH)], 0),
    "methyl, lengths 1e-9 apart (SHAKE)": ([C, H, H, H], [(0, 1, CH), (0, 2, CH), (0, 3, CH * (1 + 1e-9))], 0),
    "methyl, lengths 1e-7 apart": ([C, H, H, H], [(0, 1, CH), (0, 2, CH), (0, 3, CH * (1 + 1e-7))], 3),
    "methyl with one deuterium": ([C, H, H, D], [(0, 1, CH), (0, 2, CH), (0, 3, CH)], 3),
    "four outer atoms": ([C, H, H, H, H], [(0, 1, CH), (0, 2, CH), (0, 3, CH), (0, 4, CH)], 4),
    "rigid water (SETTLE)": ([O, H, H], [(0, 1, OH), (0, 2, OH), (1, 2, HH)], 0),
    "triangle with three lengths": ([O, H, H], [(0, 1, OH), (0, 2, OH * 1.01), (1, 2, HH)], 3),
}


@pytest.mark.parametrize("name", list(CASES))
def test_the_constraints_that_need_ccma_are_counted_and_refused_by_the_rule_of_the_plugin(name):
    masses, constraints, expected = CASES[name]
    system = pme_system(masses, constraints)
    assert constraints_needing_ccma(system) == expected
    if expected:
        with pytest.raises(BackendError, match=f"{expected} constraint.*CCMA"):
            CuPotentialBackend.check_system(system)
    else:
        CuPotentialBackend.check_system(system)


def test_the_stock_integrator_of_the_comparisons_is_not_refused_for_constraints_that_need_ccma(monkeypatch):
    """Review of 8309f92 (P2): the backend refused constraints that need CCMA whatever its integrator; its stock
    integrator, which the comparisons of the backends use, solves them. The nonbonded force and the box are still
    checked for both; the constraints only for the integrator of the plugin, which a configuration runs."""
    import cufep.backends.cupotential as cupotential

    chain = pme_system([C] * 4, [(0, 1, 0.15), (1, 2, 0.15), (2, 3, 0.15)])
    CuPotentialBackend.check_system(chain, "stock")
    with pytest.raises(BackendError, match="3 constraint.*CCMA"):
        CuPotentialBackend.check_system(chain, "nv")
    seen = []

    def check(system, integrator="nv"):
        seen.append(integrator)
        raise BackendError("checked")

    monkeypatch.setattr(cupotential, "_load", lambda: object())
    monkeypatch.setattr(CuPotentialBackend, "check_system", staticmethod(check))
    for kind in ("nv", "stock"):
        backend = CuPotentialBackend.__new__(CuPotentialBackend)
        backend.integrator_kind, backend.box_safety = kind, None
        with pytest.raises(BackendError, match="checked"):
            backend.prepare_system(chain)
    assert seen == ["nv", "stock"]


def test_a_leg_whose_constraints_need_ccma_goes_to_the_fallback_before_the_run(monkeypatch):
    """The reviewer's case through ``_choose_backend``: stock OpenMM with ``backend.fallback: openmm``, a stop with
    the reason with ``none``."""
    from cufep.config.schema import Config
    from cufep.workflow import WorkflowError, _choose_backend

    monkeypatch.setattr(CuPotentialBackend, "available", staticmethod(lambda: (True, "")))
    system = pme_system([C] * 4, [(0, 1, 0.15), (1, 2, 0.15), (2, 3, 0.15)])
    inputs = {"system": {"protein": "p.pdb", "ligand": "l.sdf"}}
    name, notes = _choose_backend(Config.model_validate(inputs), system, lambda m: None)
    assert name == "openmm" and "3 constraint" in notes[0] and "CCMA" in notes[0]
    with pytest.raises(WorkflowError, match="CCMA"):
        _choose_backend(Config.model_validate({**inputs, "backend": {"fallback": "none"}}), system, lambda m: None)


def test_rigid_tip3p_water_is_settle():
    forcefield = app.ForceField("amber14/tip3p.xml")
    modeller = app.Modeller(app.Topology(), [])
    modeller.addSolvent(forcefield, boxSize=mm.Vec3(3.2, 3.2, 3.2) * u.nanometer)
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.PME, nonbondedCutoff=1.0 * u.nanometer,
                                     constraints=app.HBonds, rigidWater=True,
                                     ewaldErrorTolerance=REQUIRED_EWALD_TOLERANCE)
    assert system.getNumConstraints() == 3 * modeller.topology.getNumResidues() > 0
    assert constraints_needing_ccma(system) == 0
    CuPotentialBackend.check_system(system)


def test_bonds_to_hydrogen_of_a_peptide_are_shake_and_all_bonds_need_ccma(dipeptides_in_water):
    """Two alanine dipeptides in TIP3P, made as cuFEP makes a System (hydrogen mass 3 amu): with
    ``constraints: hbonds`` (the default) every constraint is a SETTLE or SHAKE cluster, with ``allbonds`` the
    bonded heavy atoms need CCMA."""
    from cufep.prep.forcefield import SystemSpec, create_system

    topology = dipeptides_in_water[1]
    forcefield = app.ForceField("amber14/protein.ff14SB.xml", "amber14/tip3p.xml")
    cutoff = topology.getUnitCellDimensions()[0].value_in_unit(u.nanometer) / MIN_BOX_CUTOFF_RATIO - 0.05
    hbonds = create_system(forcefield, topology, SystemSpec(cutoff_nm=cutoff, constraints="hbonds"))
    assert constraints_needing_ccma(hbonds) == 0
    CuPotentialBackend.check_system(hbonds)
    allbonds = create_system(forcefield, topology, SystemSpec(cutoff_nm=cutoff, constraints="allbonds"))
    count = constraints_needing_ccma(allbonds)
    assert count > 0
    with pytest.raises(BackendError, match=f"{count} constraint.*CCMA"):
        CuPotentialBackend.check_system(allbonds)
