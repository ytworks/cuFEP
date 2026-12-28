"""Counterion and water-to-ion offsets must survive conversion of the PME force to cuPotential."""
from __future__ import annotations

import random

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import pytest
from test_gpu import assert_backends_give_the_energies_of_a_tight_ewald_sum, needs_plugin

from cufep.alchemy.counterion import select_ions
from cufep.alchemy.schedule import fixed_schedule
from cufep.backends import get_backend
from cufep.config.schema import Config
from cufep.engine.protocol import make_state_evaluator
from cufep.sampling.states import set_state
from cufep.workflow import alchemical_leg

pytestmark = [pytest.mark.gpu, pytest.mark.cupotential, needs_plugin]


def _charged_system(formal):
    """A single monovalent ion as the guest. Solvation supplies its partner."""
    ff = app.ForceField("amber14/tip3p.xml")
    topology = app.Topology()
    element = app.element.sodium if formal == 1 else app.element.chlorine
    name = element.symbol.upper()
    topology.addAtom(name, element, topology.addResidue(name, topology.addChain()))
    model = app.Modeller(topology, [mm.Vec3(1.6, 1.6, 1.6)] * u.nanometer)
    before = random.getstate()
    try:
        random.seed(20261229)
        model.addSolvent(ff, boxSize=mm.Vec3(3.2, 3.2, 3.2) * u.nanometer)
    finally:
        random.setstate(before)
    system = ff.createSystem(model.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                             constraints=app.HBonds, rigidWater=True, ewaldErrorTolerance=5e-4)
    # Every backend gets the same configuration, relaxed on one deterministic CPU thread.
    ctx = mm.Context(system, mm.VerletIntegrator(0.002), mm.Platform.getPlatformByName("CPU"),
                     {"Threads": "1", "DeterministicForces": "true"})
    ctx.setPositions(model.positions)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 300)
    state = ctx.getState(getPositions=True)
    pos = np.asarray(state.getPositions(asNumpy=True).value_in_unit(u.nanometer))
    box = np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
    del ctx
    cfg = Config.model_validate({"system": {"protein": "protein.pdb", "ligand": "ligand.sdf"},
                                 "alchemy": {"charge_change": "counterion", "torsion_softening": "off"},
                                 "sampling": {"rest2": {"region": "ligand"}}})
    prep = {"ligand": [0], "positions": pos, "box": box, "topology": model.topology,
            "counterion": select_ions(system, model.topology, pos, box, [0], formal)}
    built = alchemical_leg(cfg, system, prep, box, None, False)
    states = fixed_schedule(["discharge", "vanish"], {"discharge": 5, "vanish": 4}, rest2_scale=1.5).states
    return built.alch.system, states, pos, box


@pytest.mark.parametrize("formal", [-1, 1])
def test_counterion_energies_and_forces_on_both_backends(formal):
    _check_backends(*_charged_system(formal))


def _charged_hybrid(separated):
    """Toluene to phenolate. The compensating Na+ carries the sum of all ligand charge offsets."""
    from conftest import build_hybrid_edge

    from cufep.rbfe.charge import prepare_charge
    from cufep.rbfe.hybrid import make_hybrid_system
    from cufep.rbfe.leg import hybrid_topology
    from cufep.rbfe.septop import install

    ring = {**{i: i for i in range(1, 7)}, **{10 + k: 7 + k for k in range(5)}}
    sa, pa, a, sb, pb, b, core, box, (ta, tb) = build_hybrid_edge("[O-]c1ccccc1", ring, box_nm=3.2,
                                                                   with_topologies=True)
    charge = prepare_charge(app.Modeller(ta, pa * u.nanometer), sa, a, 0, app.Modeller(tb, pb * u.nanometer),
                            sb, b, -1, app.ForceField("amber14/tip3p.xml"))
    hybrid = make_hybrid_system(sa, pa, a, sb, pb, b, {} if separated else core, rest2=True,
                                rest2_region="ligand" if separated else "perturbed",
                                alchemical_waters=charge["alchemical_waters"], septop=separated)
    if separated:
        install(hybrid, hybrid_topology(ta, tb, b), box, "solvent", {})
    states = fixed_schedule(["morph"], {"morph": 15}, rest2_scale=1.5).states
    return hybrid.system, states, hybrid.positions, box


@pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields")
@pytest.mark.parametrize("separated", [False, True], ids=["mapped", "septop"])
def test_water_to_ion_energies_and_forces_on_both_backends(separated):
    _check_backends(*_charged_hybrid(separated))


def _check_backends(system, states, pos, box):
    assert_backends_give_the_energies_of_a_tight_ewald_sum(system, states, pos, box)
    for name in ("openmm", "cupotential"):
        backend = get_backend(name)
        integrator = backend.make_integrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds)
        ctx = backend.make_context(backend.prepare_system(system), integrator, 0)
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in box])
        ctx.setPositions(pos)
        evaluator = make_state_evaluator(ctx, states, 300.0, None)
        fast, _ = evaluator.reduced_potentials()
        direct = []
        for state in states:
            set_state(ctx, state)
            direct.append(evaluator.beta * ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(
                u.kilojoule_per_mole))
        error = (fast - fast[0]) - (np.asarray(direct) - direct[0])
        assert np.max(np.abs(error)) < 0.02, (name, error)
        del evaluator, ctx
