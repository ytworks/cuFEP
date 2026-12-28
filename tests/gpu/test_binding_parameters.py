"""The energy used in sampling, with active binding parameters on each production backend."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest
from conftest import potential
from test_gpu import EWALD_LEVEL_KT, GPU_PATH_TOLERANCES, PLUGIN_FORCE_LEVEL, needs_cuda, needs_plugin
from test_gpu import big_dipeptides as big_dipeptides
from test_gpu import hybrid_gcmc_leg as hybrid_gcmc_leg

from cufep.alchemy.restraints import R_GAS, BoreschRestraint, energy_as_the_force_measures
from cufep.alchemy.schedule import fixed_schedule
from cufep.backends import get_backend
from cufep.backends.base import clone_system
from cufep.config.schema import Config
from cufep.engine.protocol import make_state_evaluator
from cufep.rbfe.hybrid import make_hybrid_system
from cufep.rbfe.leg import hybrid_topology
from cufep.rbfe.septop import install
from cufep.sampling.states import set_state
from cufep.validate import validation_system

pytestmark = [pytest.mark.gpu, needs_cuda]
KT = R_GAS * 300


@pytest.fixture(params=["openmm", pytest.param("cupotential", marks=[needs_plugin, pytest.mark.cupotential])])
def backend(request):
    return get_backend(request.param)


def _context(backend, system, pos, box, *, tight=False):
    if tight:
        backend = get_backend("openmm", platform=backend.platform_name, precision="double")
        system = clone_system(system)
        for force in system.getForces():
            if isinstance(force, mm.NonbondedForce):
                force.setEwaldErrorTolerance(1e-6)
    integ = backend.make_integrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds, seed=3)
    ctx = backend.make_context(backend.prepare_system(system), integ, 0)
    ctx.setPeriodicBoxVectors(*box)
    ctx.setPositions(pos)
    return ctx


def _check_states(backend, system, states, pos, box):
    """Tight PME and actual state switches are independent of the polynomial evaluator."""
    ctx = _context(backend, system, pos, box)
    ref = _context(backend, system, pos, box, tight=True)
    fast, _ = make_state_evaluator(ctx, states, 300, None).reduced_potentials()
    direct, tight = [], []
    for state in states:
        set_state(ctx, state)
        set_state(ref, state)
        direct.append(potential(ctx) / KT)
        tight.append(potential(ref) / KT)
        if backend.name == "cupotential":
            f, g = [c.getState(getForces=True).getForces(asNumpy=True).value_in_unit(
                u.kilojoule_per_mole / u.nanometer) for c in (ctx, ref)]
            assert np.linalg.norm(f - g) / np.linalg.norm(g) < PLUGIN_FORCE_LEVEL, state
    for row, tol in ((direct, GPU_PATH_TOLERANCES["evaluator_vs_context"]), (tight, EWALD_LEVEL_KT[backend.name])):
        error = (fast - fast[0]) - (np.asarray(row) - row[0])
        assert np.max(np.abs(error)) < tol, error
    return np.asarray(direct) * KT


def test_septop_complex_both_springs_and_release_offset(big_dipeptides, backend):
    """Compare the full Hamiltonian to a bare hybrid plus the two physical endpoint restraints.

    The same ligand is represented twice. Two different reference distances give a nonzero
    release difference and exercise both springs. B must act on the appended copy.
    """
    system, top, pos, box, ligand, protein = big_dipeptides
    other = pos.copy()
    other[ligand] += [0.012, 0.0, 0.0]
    hybrid = make_hybrid_system(system, pos, ligand, system, other, ligand, {}, septop=True, rest2=True)
    bare = clone_system(hybrid.system)
    atoms = list(top.atoms())

    def ala(indices, names):
        return tuple(next(i for i in indices if atoms[i].residue.name == "ALA" and atoms[i].name == name)
                     for name in names)

    host = ala(protein, ("N", "CA", "C"))
    guest = (*ala(ligand, ("CA", "N")), next(i for i in ligand if atoms[i].residue.name == "ACE"
                                            and atoms[i].name == "C"))
    template = BoreschRestraint(host, guest, 0, 0, 0, 0, 0, 0)
    r, *angles = map(float, template.values(pos))
    a, b = [BoreschRestraint(host, guest, r + shift, *angles, 15 * 418.4, *([100 * 4.184] * 5))
            for shift in (-0.045, 0.065)]
    selections = {side: {"info": {"selection": "manual"}, "restraint": restraint.to_dict()}
                  for side, restraint in (("a", a), ("b", b))}
    install(hybrid, hybrid_topology(top, top, ligand), box, "complex", {"temperature_K": 300, "multiplicity": [1, 2]},
            selections=selections, protein=protein)
    ea, eb = energy_as_the_force_measures(a, pos, box), energy_as_the_force_measures(b, other, box)
    release = a.release_free_energy(300) - b.release_free_energy(300)
    assert min(ea, eb) > KT and abs(release) > GPU_PATH_TOLERANCES["restraint_energy"]
    states = fixed_schedule(["morph"], {"morph": 20}, rest2_scale=1.5).states
    full = _check_states(backend, hybrid.system, states, hybrid.positions, box)
    ctx = _context(backend, bare, hybrid.positions, box)
    for state, value in zip(states, full, strict=True):
        set_state(ctx, state)
        x = state.lambda_hybrid
        expected = ea * min(10 * x, 1)**2 + eb * min(10 * (1 - x), 1)**2 + x * (release - KT * np.log(2))
        assert abs(value - potential(ctx) - expected) < GPU_PATH_TOLERANCES["restraint_energy"], state


def _absolute(data, region, atoms=()):
    system, top, pos, box, ligand, protein = data
    prep = {"topology": top, "positions": pos, "ligand": ligand, "protein": protein,
            "input_chains": {next(top.chains()).id: "P"}}
    cfg = Config.model_validate({"system": {"protein": "p.pdb", "ligand": "l.sdf"}, "analysis": {"lrc": "none"},
                                 "alchemy": {"restraint_schedule": "sequential", "torsion_softening": "off"},
                                 "sampling": {"rest2": {"scale": 1.5, "region": region, "atoms": list(atoms),
                                                        "pocket_cutoff_nm": 5.0}}})
    return validation_system(cfg, clone_system(system), prep, box, "complex")


@pytest.mark.parametrize("region", ["sidechains", "protein", "named"])
def test_rest2_protein_selection_changes_only_scaled_windows(big_dipeptides, backend, region):
    """Heat a partial residue, whole protein or just the named CA. Compare with the ligand-only leg."""
    _, top, pos, box, _, protein = big_dipeptides
    atoms = list(top.atoms())
    if region == "named":
        expected = [i for i in protein if atoms[i].name == "CA"]
        built, schedule = _absolute(big_dipeptides, "ligand", ["P:2:CA"])
    else:
        side = {"ACE": {"CH3", "H1", "H2", "H3"}, "ALA": {"CB", "HB1", "HB2", "HB3"}, "NME": set()}
        expected = (protein if region == "protein" else
                    [i for i in protein if atoms[i].name in side[atoms[i].residue.name]])
        built, schedule = _absolute(big_dipeptides, region)
    assert built.hot_atoms == expected
    full = _check_states(backend, built.alch.system, schedule.states, pos, box)
    control, _ = _absolute(big_dipeptides, "ligand")
    ctx = _context(backend, control.alch.system, pos, box)
    changes = []
    for state, value in zip(schedule.states, full, strict=True):
        set_state(ctx, state)
        changes.append(value - potential(ctx))
    assert max(abs(changes[0]), abs(changes[-1])) < GPU_PATH_TOLERANCES["physical_end_energy"]
    assert np.max(np.abs(changes[1:-1])) > GPU_PATH_TOLERANCES["physical_end_energy"]


@pytest.mark.needs("rdkit")
def test_signed_flips_at_a_scaled_hybrid_state(big_dipeptides, backend):
    """The real ACE and ALA methyl groups turn by 60 and 120 degrees. Check each inverse too."""
    from rdkit import Chem
    from scipy.spatial.transform import Rotation

    from cufep.sampling.terminal_flip import FlipMover, FlipSpec, hybrid_flip_groups

    system, top, pos, box, ligand, _ = big_dipeptides
    hybrid = make_hybrid_system(system, pos, ligand, system, pos, ligand, {i: i for i in ligand}, rest2=True)
    state = fixed_schedule(["morph"], {"morph": 4}, rest2_scale=1.5).states[2]
    ctx = _context(backend, hybrid.system, pos, box)
    ref = _context(backend, hybrid.system, pos, box, tight=True)
    set_state(ctx, state)
    set_state(ref, state)
    v = np.random.default_rng(19).normal(size=pos.shape)
    # Heavy atoms in the order of the peptide in the fixture. The hybrid supplies all H bonds.
    mol = Chem.MolFromSmiles("CC(=O)N[C@@H](C)C(=O)NC")
    heavy = [a.index for a in top.atoms() if a.index in ligand and a.element.atomic_number > 1]
    indices = dict(enumerate(heavy))
    constraints = [hybrid.system.getConstraintParameters(k)[:2] for k in range(hybrid.system.getNumConstraints())]
    groups, _ = hybrid_flip_groups(mol, mol, {i: i for i in indices}, indices, indices, hybrid.bonds,
                                   constraints, axes=[("A", 1, 0), ("A", 4, 5)])
    for group, degrees in zip(groups, (60, 120), strict=True):
        mobile = list(group.mobile)
        origin = pos[group.pivot]
        axis = origin - pos[group.anchor]
        rotation = Rotation.from_rotvec(np.deg2rad(degrees) * axis / np.linalg.norm(axis))
        y = pos.copy()
        y[mobile] = origin + rotation.apply(pos[mobile] - origin)
        ref.setPositions(pos)
        initial = potential(ref)
        ref.setPositions(y)
        log_ratio = (initial - potential(ref)) / KT
        # Seeds select opposite signs. At least the downhill proposal must move.
        accepted = []
        trials = ((11, pos, y, rotation, log_ratio), (5, y, pos, rotation.inv(), -log_ratio))
        for seed, start, end, turn, expected in trials:
            ctx.setPositions(start)
            ctx.setVelocities(v)
            move = FlipMover(FlipSpec([group], 300, 1), ctx, seed).attempt(state)
            assert abs(move["log_r"] - expected) < 0.05, (degrees, seed, move, expected)
            accepted.append(move["accepted"])
            after = ctx.getState(getPositions=True, getVelocities=True)
            xyz = after.getPositions(asNumpy=True).value_in_unit(u.nanometer)
            vel = after.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
            np.testing.assert_allclose(xyz, end if move["accepted"] else start, atol=2e-6)
            wanted = v.copy()
            if move["accepted"]:
                wanted[mobile] = turn.apply(v[mobile])
            np.testing.assert_allclose(vel, wanted, atol=1e-5)
        assert any(accepted)


@pytest.fixture(scope="module")
def relaxed_water_leg(hybrid_gcmc_leg):
    """Remove contacts and satisfy the water constraints before measuring the short switching path."""
    hybrid, every, schedule, box, moves = hybrid_gcmc_leg
    ctx = mm.Context(every, mm.VerletIntegrator(0.002), mm.Platform.getPlatformByName("CPU"),
                     {"Threads": "1", "DeterministicForces": "true"})
    ctx.setPositions(hybrid.positions)
    set_state(ctx, schedule.states[2])
    mm.LocalEnergyMinimizer.minimize(ctx, 10, 100)
    ctx.applyConstraints(1e-8)
    x = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    return hybrid.system, every, schedule.states[2], box, moves, x


@pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields")
@pytest.mark.parametrize("grand", [False, True], ids=["water-swap", "gcncmc"])
def test_switching_work_is_the_full_hamiltonian_change(relaxed_water_leg, backend, grand, monkeypatch):
    """Measure the two simultaneous kinetic energies and rebuild the physical endpoint separately."""
    from cufep.sampling.gcmc import ghosts_off
    from cufep.sampling.gcncmc import GrandCanonicalMover
    from cufep.sampling.water_swap import WaterSwapMover

    ghosts, every, state, box, moves, x = relaxed_water_leg
    system = ghosts if grand else every
    ctx = _context(backend, system, x, box)
    set_state(ctx, state)
    initial = potential(ctx)
    settings = {"stages": 4, "steps_per_stage": 2}
    if grand:
        spec = replace(moves, attempts=1, batch_size=1, ncmc=settings)
        mover = GrandCanonicalMover(spec, ctx, 83, mm.XmlSerializer.serialize(system), 2.0)
        path = mover.path
    else:
        path = WaterSwapMover(ctx, moves.waters, int(moves.ligand_heavy[0]), 300, 7, timestep_fs=2,
                              trial_source=system, radius_nm=0.75, **settings)
    trial = path.trial
    masses = np.array([trial.getSystem().getParticleMass(i).value_in_unit(u.dalton)
                       for i in range(trial.getSystem().getNumParticles())])

    def kinetic():
        v = trial.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
        return 0.5 * np.sum(masses * np.sum(v * v, axis=1))

    propagate = path._propagate
    boundary = []

    def measured():
        boundary.append(kinetic())
        result = propagate()
        boundary.append(kinetic())
        return result

    monkeypatch.setattr(path, "_propagate", measured)
    if grand:
        water = mover.in_sphere(x, box)[0]
        proposal = mover._proposal(x, box, water, False)
        assert proposal is not None
        y, on, work, _ = proposal
        assert np.array_equal(np.flatnonzero(on != moves.initial_on()), [water])
        endpoint = clone_system(every)
        ghosts_off(endpoint, moves.waters[~on].reshape(-1))
    else:
        result = path.attempt()
        assert result.work_kj_mol is not None, result
        work = result.work_kj_mol
        # All waters are identical. Keep the trial labelling and substitute the new water for the old.
        xyz = trial.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
        y = xyz[:-3].copy()
        y[moves.waters[0]] = xyz[-3:]
        endpoint = every
    assert trial.getStepCount() == settings["stages"] * settings["steps_per_stage"]
    other = _context(backend, endpoint, y, box)
    set_state(other, state)
    delta_k = boundary[1] - boundary[0]
    assert abs(delta_k) > GPU_PATH_TOLERANCES["physical_end_energy"]
    expected = potential(other) - initial + delta_k
    assert abs(work - expected) < GPU_PATH_TOLERANCES["physical_end_energy"], (work, expected)
