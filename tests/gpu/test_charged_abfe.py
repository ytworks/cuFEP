"""Compensated PME energies and forces at each state and two periodic volumes."""
from __future__ import annotations

import random

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import pytest
from test_gpu import EWALD_LEVEL_KT, GPU_PATH_TOLERANCES, PLUGIN_ENERGY_LEVEL, PLUGIN_FORCE_LEVEL, needs_plugin

from cufep.alchemy.charge import total_charges
from cufep.alchemy.counterion import install, select_ions
from cufep.alchemy.factory import make_alchemical_system
from cufep.alchemy.schedule import fixed_schedule
from cufep.backends import get_backend
from cufep.engine.protocol import make_state_evaluator
from cufep.sampling.states import set_state

pytestmark = [pytest.mark.gpu, pytest.mark.cupotential, needs_plugin]


def check_backends(system, states, pos, box):
    """Use the tight double PME reference, units and tolerances of test_gpu at every point."""
    total_charges(system, states)
    atoms = [i for i in range(system.getNumParticles()) if not system.isVirtualSite(i)]
    results = {}
    for name in ("reference", "openmm", "cupotential"):
        backend = get_backend("openmm", precision="double") if name == "reference" else get_backend(name)
        prepared = backend.prepare_system(system)
        if name == "reference":
            next(f for f in prepared.getForces() if isinstance(f, mm.NonbondedForce)).setEwaldErrorTolerance(1e-6)
        integ = backend.make_integrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds)
        ctx = backend.make_context(prepared, integ, 0)
        for factor in (1., 1.02):
            ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in np.asarray(box) * factor])
            ctx.setPositions(pos)
            ctx.computeVirtualSites()
            evaluator = make_state_evaluator(ctx, states, 300., None)
            fast, _ = evaluator.reduced_potentials()
            energies, forces = [], []
            for state in states:
                set_state(ctx, state)
                point = ctx.getState(getEnergy=True, getForces=True)
                energies.append(point.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) * evaluator.beta)
                force = point.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
                forces.append(force[atoms])
            direct = np.asarray(energies)
            error = (fast - fast[0]) - (direct - direct[0])
            assert np.max(np.abs(error)) < GPU_PATH_TOLERANCES["evaluator_vs_context"], (name, factor, error)
            results[name, factor] = direct, np.asarray(forces)
            del evaluator
        del ctx
    for factor in (1., 1.02):
        reference, forces = results["reference", factor]
        for name, level in EWALD_LEVEL_KT.items():
            energy, force = results[name, factor]
            error = (energy - energy[0]) - (reference - reference[0])
            assert np.max(np.abs(error)) < level, (name, factor, error)
            relative = np.abs((energy - reference) / reference)
            force_error = np.linalg.norm(force - forces, axis=(1, 2)) / np.linalg.norm(forces, axis=(1, 2))
            assert relative.max() < PLUGIN_ENERGY_LEVEL, (name, factor, relative)
            assert force_error.max() < PLUGIN_FORCE_LEVEL, (name, factor, force_error)


def ion_box(formal, hot):
    """One monovalent guest, optionally with one more ion as a charged REST2 region."""
    water = "amber14/opc.xml" if hot else "amber14/tip3p.xml"
    ff = app.ForceField(water)
    topology = app.Topology()
    element = app.element.sodium if formal == 1 else app.element.chlorine
    name = element.symbol.upper()
    positions = [mm.Vec3(1.6, 1.6, 1.6)]
    if hot:
        positions.insert(0, mm.Vec3(.6, 1.6, 1.6))
    for _ in positions:
        topology.addAtom(name, element, topology.addResidue(name, topology.addChain()))
    ligand = [len(positions) - 1]
    model = app.Modeller(topology, positions * u.nanometer)
    before = random.getstate()
    try:
        random.seed(20270102)
        model.addSolvent(ff, model="tip4pew" if hot else "tip3p", boxSize=mm.Vec3(3.2, 3.2, 3.2) * u.nanometer)
    finally:
        random.setstate(before)
    system = ff.createSystem(model.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                             constraints=app.HBonds, rigidWater=True, ewaldErrorTolerance=5e-4)
    # A deterministic thermal configuration for the relative force comparison.
    integ = get_backend("openmm", platform="CPU").make_integrator(300 * u.kelvin, 1 / u.picosecond,
                                                                  2 * u.femtoseconds, seed=1)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("CPU"),
                     {"Threads": "1", "DeterministicForces": "true"})
    ctx.setPositions(model.positions)
    mm.LocalEnergyMinimizer.minimize(ctx, 10., 300)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 1)
    integ.step(100)
    point = ctx.getState(getPositions=True)
    pos = np.asarray(point.getPositions(asNumpy=True).value_in_unit(u.nanometer))
    box = np.asarray(point.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
    del ctx
    return system, model, ff, ligand, pos, box, water


def _charged_system(formal, hot):
    system, model, _ff, ligand, pos, box, water = ion_box(formal, hot)
    record = select_ions(system, model.topology, pos, box, ligand, formal, water)
    alch = make_alchemical_system(system, ligand, rest2=True, rest2_atoms=[0] if hot else [])
    install(alch, record)
    states = fixed_schedule(["discharge", "vanish"], {"discharge": 4, "vanish": 4}, rest2_scale=1.5).states
    return alch.system, states, pos, box


@pytest.mark.parametrize("formal,hot", [(-1, False), (1, True)])
def test_counterion_energies_and_forces_on_both_backends(formal, hot):
    check_backends(*_charged_system(formal, hot))
