"""Water-swap proposals in a private stock OpenMM Context, without a production worker."""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest
from conftest import build_hybrid_edge, reference_context
from test_relocation_mc import ideal_waters, nonbonded

from cufep.sampling.relocation_mc import KB_KJ_PER_MOL_K, ONE_4PI_EPS0
from cufep.sampling.water_swap import WaterSwapMover


def test_membrane_protocol_follows_one_input_protein_atom_in_the_periodic_complex():
    from types import SimpleNamespace

    import openmm.app as app

    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.leg import HybridLeg, hybrid_leg_spec
    from cufep.sampling.swap_spec import water_swap_spec
    from cufep.workflow import WorkflowError

    top = app.Topology()
    chain = top.addChain("X")
    top.addAtom("CA", app.element.carbon, top.addResidue("ALA", chain, "1"))
    top.addAtom("CA", app.element.carbon, top.addResidue("GLY", chain, "2", "A"))
    lig = top.addResidue("LIG", chain)
    for name in ("C", "C2"):
        top.addAtom(name, app.element.carbon, lig)
    water = top.addResidue("HOH", chain)
    for name in ("H1", "O", "H2"):
        top.addAtom(name, app.element.oxygen if name == "O" else app.element.hydrogen, water)
    # A is nearest the first CA through the periodic boundary. The dummy of B
    # must play no part in this decision.
    pos = np.zeros((7, 3))
    pos[:4, 0] = [0.1, 2.2, 2.9, 2.2]
    prep = {"topology": top, "protein": [0, 1], "positions": pos, "ligand": [2, 3],
            "input_chains": {"X": "B"}, "box": np.eye(3) * 3}
    cfg = RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"},
                                    "sampling": {"water_swap": {"enabled": True, "switching_timestep_fs": 1}},
                                    "membrane": {"enabled": True}})
    system = mm.System()
    for _ in pos:
        system.addParticle(12.)
    built = HybridLeg(SimpleNamespace(system=system), mm.XmlSerializer.serialize(system), prep,
                      [], [], "membrane", {}, {}, ligand_a=[2])
    spec = hybrid_leg_spec(cfg, built, None, "complex", "test", [], "openmm", 4., 625)
    assert spec.has_barostat and spec.barostat == "membrane" and spec.gcmc is None
    assert spec.relocation.centre == 0
    assert spec.relocation.switching_timestep_fs == 1 and spec.timestep_fs == 4
    assert spec.conditions()["water_swap_site"] == {"center_atom_index": 0,
                                                   "reference_volume_nm3": pytest.approx(27.)}
    np.testing.assert_array_equal(spec.relocation.waters, [[5, 4, 6]])
    selection = cfg.sampling.water_swap
    selection.center_atom = "B:2A:CA"
    assert water_swap_spec(selection, prep).centre == 1
    selection.center_atom = "X:2A:CA"
    with pytest.raises(WorkflowError, match="input protein"):
        water_swap_spec(selection, prep)
    solvent = hybrid_leg_spec(cfg, built, None, "solvent", "test", [], "openmm", 4., 625)
    assert solvent.relocation is None


def _small(n=4, interactions=False, seed=3, **options):
    system, x, box = ideal_waters(n, 2.0, 0, 0.75, seed=13)
    waters = np.arange(1, 3 * n + 1).reshape(-1, 3)
    nb = system.getForce(0)
    nb.setUseDispersionCorrection(False)
    if interactions:
        nb.setParticleParameters(0, -0.0001, 0.30, 0.000001)
    for row in waters.tolist():
        for i, j in combinations(row, 2):
            system.addConstraint(i, j, round(float(np.linalg.norm(x[i] - x[j])), 12))
            nb.addException(i, j, 0, 1, 0)
        for k, i in enumerate(row):
            system.setParticleMass(i, (12, 3, 3)[k])
            if interactions:
                nb.setParticleParameters(i, (-0.834, 0.417, 0.417)[k], 0.315, 0.63 if k == 0 else 0)
    system.addForce(mm.MonteCarloBarostat(1.0, 300, 1))
    ctx = reference_context(system, x, box)
    ctx.setVelocitiesToTemperature(300, 123)
    return WaterSwapMover(ctx, waters, 0, 300, seed, radius_nm=0.75, **options), x, box


def _snapshot(ctx):
    state = ctx.getState(getPositions=True, getVelocities=True, getParameters=True)
    return (state.getPositions(asNumpy=True).value_in_unit(u.nanometer),
            state.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond),
            state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer),
            dict(state.getParameters()), state.getStepCount())


@pytest.mark.parametrize("grand", [False, True])
def test_rotation_of_a_water_split_across_the_cell(monkeypatch, grand):
    from test_gcncmc import _ideal_mover

    mover = _ideal_mover() if grand else _small()[0]
    path = mover.path if grand else mover
    x, _, box, *_ = _snapshot(mover.context)
    waters = mover.waters
    expect = np.linalg.norm(x[waters[0]] - x[waters[0, 0]], axis=1)
    x[waters[:, 1]] += box[0]
    x[waters[:, 2]] -= box[1]
    seen = []

    def inspect(box, coords, radius, insert):
        sites = coords[waters[0]] if grand else coords[-3:]
        np.testing.assert_allclose(np.linalg.norm(sites - sites[0], axis=1), expect, atol=1e-9)
        seen.append(True)

    monkeypatch.setattr(path, "_start", inspect)
    monkeypatch.setattr(path, "_propagate", lambda: (0, math.nan))
    if grand:
        mover._proposal(x, box, 0, True)
    else:
        mover.context.setPositions(x)
        for _ in range(10):
            mover.attempt()
            if seen:
                break
    assert seen


def _forces(ctx):
    state = ctx.getState(getEnergy=True, getForces=True)
    return (state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
            state.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))


def test_nan_reported_by_the_trial_monitor_rejects_only_the_proposal(monkeypatch):
    mover, _, _ = _small(stages=2, steps_per_stage=2)
    read = mover.trial.getState
    errors = iter(["Particle coordinate is NaN", "different error"])

    def delayed_error(*args, **kwargs):
        if kwargs.get("getParameterDerivatives"):
            raise mm.OpenMMException(next(errors))
        return read(*args, **kwargs)

    monkeypatch.setattr(mover.trial, "getState", delayed_error)
    before = _snapshot(mover.context)
    for _ in range(10):
        result = mover.attempt()
        if result.reason != "empty source":
            break
    assert not result.accepted and result.reason == "nonfinite work"
    for initial, final in zip(before[:3], _snapshot(mover.context)[:3]):
        np.testing.assert_array_equal(initial, final)
    with pytest.raises(mm.OpenMMException, match="different error"):
        for _ in range(10):
            mover.attempt()


def test_fixed_particle_number_and_unchanged_live_state_on_rejection():
    mover, x, box = _small(stages=4, steps_per_stage=2)
    accepted, rejected = set(), set()
    for _ in range(50):
        before = _snapshot(mover.context)
        result = mover.attempt()
        after = _snapshot(mover.context)
        assert after[0].shape == x.shape
        np.testing.assert_array_equal(after[2], box)
        assert before[3:] == after[3:]
        if result.accepted:
            assert not np.array_equal(before[0], after[0])
            assert not np.array_equal(before[1], after[1])
            accepted.add(result.into_site)
        else:
            for initial, final in zip(before[:2], after[:2]):
                np.testing.assert_array_equal(initial, final)
            rejected.add(result.reason)
    assert accepted == {True, False}
    assert {"Metropolis", "empty source"} <= rejected
    mover.context.getIntegrator().step(1)
    assert _snapshot(mover.context)[-1] == 1


@pytest.mark.parametrize("timestep, expected_steps", [(4.0, 3200), (2.0, 6400), (1.0, 12800)])
def test_full_schedule_is_reversible_and_work_includes_the_shadow_work(timestep, expected_steps):
    mover, x, box = _small(n=1, interactions=True, timestep_fs=timestep)
    # A low-speed trajectory so both switching waters stay in their assigned regions.
    slot = mover.waters[0]
    x[slot] += np.array([0.12, 0.87, 1.0]) - x[slot[0]]
    new = x[slot] - x[slot[0]] + [1.49, 1.09, 1.0]
    start = np.vstack((x, new))
    mover._start(box, start, mover.radius, True)
    mover.trial.setVelocities(np.zeros_like(start))
    initial = mover._energy()
    steps, work = mover._propagate()
    assert steps == expected_steps and work is not None
    y, v = _snapshot(mover.trial)[:2]
    mover.context.setPositions(np.vstack((y[0], y[-3:])))
    reference = _forces(mover.context)[0] + 0.5 * np.sum(mover.mass * v**2)
    assert work == pytest.approx(reference - initial, abs=1e-9)
    assert abs(work) > 1e-4
    # The reverse trial deletes the inserted molecule and inserts the deleted one.
    order = np.r_[0, 4:7, 1:4]
    mover._start(box, y[order], mover.radius, False)
    mover.trial.setVelocities(-v[order])
    steps_back, reverse = mover._propagate()
    assert steps_back == steps
    assert reverse == pytest.approx(-work, abs=2e-7)
    np.testing.assert_allclose(_snapshot(mover.trial)[0][order], start, atol=1e-6)


def test_every_perturbation_matches_pair_energies_and_forces_with_a_steric_clash():
    """Direct reaction field and soft-core LJ at a fixed pose, including an O only 0.12 nm away."""
    mover, x, box = _small(n=1, interactions=True)
    shape = x[1:] - x[1]
    y = np.vstack((x[0], x[0] + [0.78, 0, 0] + shape, x[0] + [0.12, 0, 0] + shape))
    mover._start(box, y, mover.radius, True)
    params = nonbonded(mover.context.getSystem())
    q, sigma, eps = params[0]
    nb = mover.context.getSystem().getForce(0)
    cutoff = nb.getCutoffDistance().value_in_unit(u.nanometer)
    dielectric = nb.getReactionFieldDielectric()
    krf = (dielectric - 1) / (2 * dielectric + 1) / cutoff**3
    crf = 3 * dielectric / (2 * dielectric + 1) / cutoff
    for k in range(81):
        mover._switch(k)
        actual, forces = _forces(mover.trial)
        expected, pair_forces = 0, np.zeros_like(y)
        for first, t in ((1, (80 - k) / 40), (4, k / 40)):
            lj, charge = min(1, t), max(0, t - 1)
            for i, (qi, sigi, ei) in enumerate(params[1:], start=first):
                dr = y[i] - y[0]
                r = float(np.linalg.norm(dr))
                if r >= cutoff:
                    continue
                qq = ONE_4PI_EPS0 * q * qi * charge
                epsilon = math.sqrt(eps * ei) * lj
                s6 = (0.5 * (sigma + sigi))**6
                z = 1 / (r**6 / s6 + 0.5 * (1 - lj)**2)
                expected += qq * (1 / r + krf * r**2 - crf) + 4 * epsilon * z * (z - 1)
                force = qq * (1 / r**2 - 2 * krf * r) + 24 * epsilon * z**2 * (2 * z - 1) * r**5 / s6
                pair_forces[i] = force * dr / r
        pair_forces[0] = -pair_forces[1:].sum(axis=0)
        assert actual == pytest.approx(expected, rel=1e-10, abs=1e-10)
        np.testing.assert_allclose(forces, pair_forces, rtol=1e-10, atol=1e-10)


def test_ideal_rigid_waters_fill_the_sphere_with_the_binomial_distribution():
    mover, _, box = _small(n=4, stages=2, steps_per_stage=2, timestep_fs=2)
    counts = []
    for _ in range(1600):
        mover.attempt()
        positions = _snapshot(mover.context)[0]
        counts.append(mover._inside(positions, box, mover.radius).sum())
    p = (4 * math.pi / 3 * mover.radius**3) / np.linalg.det(box)
    # With seeds 1 through 5 the largest deviations were 0.063 (mean) and 0.086 (variance).
    assert np.mean(counts) == pytest.approx(4 * p, abs=0.10)
    assert np.var(counts) == pytest.approx(4 * p * (1 - p), abs=0.10)


@pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields")
def test_hybrid_endpoint_forces_and_energies_at_each_lambda():
    from test_rbfe_gcmc import _hybrid, _set, _spec

    edge = build_hybrid_edge(with_topologies=True)
    hybrid, topology = _hybrid(edge, rest2=True)
    spec = _spec(edge, hybrid, topology)
    box = edge[-2]
    ctx = reference_context(hybrid.system, hybrid.positions, box)
    ctx.applyConstraints(1e-8)
    x = _snapshot(ctx)[0]
    centre = int(spec.ligand_heavy[0])
    dist = np.linalg.norm(x[spec.waters[:, 0]] - x[centre], axis=1)
    waters = spec.waters[np.argsort(dist)]
    mover = WaterSwapMover(ctx, waters, centre, 298.15, 3, timestep_fs=2)
    for lam, scale in ((0, 1), (0.37, 0.6), (0.71, 0.65), (1, 1)):
        _set(ctx, lam, scale)
        _compare_physical_endpoints(mover, x, box)


def _compare_physical_endpoints(mover, x, box):
    old = mover.waters[0]
    new = x[old] + [0.012, -0.026, 0.036]
    mover._start(box, np.vstack((x, new)), mover.radius, True)
    for stage in (0, mover.stages):
        reference = x.copy()
        reference[old] = new if stage else x[old]
        mover.context.setPositions(reference)
        expected, f = _forces(mover.context)
        mover._switch(stage)
        got, g = _forces(mover.trial)
        assert got == pytest.approx(expected, abs=2e-6)
        ghost = old if stage else np.arange(len(x), len(x) + 3)
        np.testing.assert_allclose(g[ghost], 0, atol=1e-8)
        if stage:
            g[old] = g[-3:]
        np.testing.assert_allclose(g[:-3], f, atol=1e-5)


def test_absolute_endpoints_with_boresch_and_a_hot_pocket(dipeptides_in_water):
    from cufep.alchemy.factory import make_alchemical_system
    from cufep.alchemy.restraints import BoreschRestraint
    from cufep.sampling.states import AlchemicalState, set_state

    system, top, x, box, ligand, other = dipeptides_in_water
    alch = make_alchemical_system(system, ligand, softcore_b=2, rest2=True, rest2_atoms=other)
    restraint = BoreschRestraint(tuple(other[:3]), tuple(ligand[:3]), 0.8, 1.6, 1.6, 0, 2, 1)
    alch.system.addForce(restraint.create_force())
    waters = np.array([[a.index for a in residue.atoms()] for residue in top.residues() if residue.name == "HOH"])
    nearest = np.argsort(np.linalg.norm(x[waters[:, 0]] - x[other[0]], axis=1))
    ctx = reference_context(alch.system, x, box)
    mover = WaterSwapMover(ctx, waters[nearest], ligand[0], 300, 5, timestep_fs=2)
    for le, ls, scale in ((1, 1, 1), (0.5, 1, 1.3), (0, 0.7, 1.4), (0, 0, 1.0)):
        set_state(ctx, AlchemicalState(0.7, le, ls, rest2_scale=scale))
        _compare_physical_endpoints(mover, x, box)


def test_region_crossing_even_between_perturbations_terminates_the_proposal():
    mover, x, box = _small(n=1)
    new = x[1:] - x[1] + x[0] + [mover.radius - 0.001, 0, 0]
    start = np.vstack((x, new))
    mover._start(box, start, mover.radius, True)
    velocity = np.zeros_like(start)
    velocity[-3:, 0] = 1
    mover.trial.setVelocities(velocity)
    assert mover._propagate() == (1, None)
    np.testing.assert_array_equal(_snapshot(mover.context)[0], x)


def test_reverse_selection_counts_other_waters_that_diffuse_during_switching(monkeypatch):
    mover, _, box = _small(n=4)

    def with_another_water_entering():
        y = _snapshot(mover.trial)[0]
        other = mover.waters[1]
        y[other] += y[0] + [0.5, 0, 0] - y[other[0]]
        mover.trial.setPositions(y)
        return 3200, 1.5 * KB_KJ_PER_MOL_K * mover.temperature

    monkeypatch.setattr(mover, "_propagate", with_another_water_entering)
    result = mover.attempt()
    vol = 4 * math.pi * mover.radius**3 / 3
    assert result.into_site
    assert result.log_ratio == pytest.approx(math.log(4 * vol / (2 * (np.linalg.det(box) - vol))) - 1.5)


def test_failed_velocity_refresh_rolls_back_an_accepted_transfer(monkeypatch):
    mover, _, _ = _small(stages=4, steps_per_stage=2)
    before = _snapshot(mover.context)

    def fail(*_):
        assert not np.array_equal(_snapshot(mover.context)[0], before[0])
        raise RuntimeError("velocity refresh failed")

    monkeypatch.setattr(mover.context, "setVelocitiesToTemperature", fail)
    with pytest.raises(RuntimeError, match="velocity refresh"):
        mover.attempt()
    after = _snapshot(mover.context)
    for initial, final in zip(before[:3], after[:3]):
        np.testing.assert_array_equal(initial, final)
    assert after[3:] == before[3:]


def test_cpu_settings_and_prepared_volume_follow_a_restart_in_a_rescaled_triclinic_box():
    reference, x, original = _small()
    system = reference.context.getSystem()
    cpu = mm.Platform.getPlatformByName("CPU")
    properties = {"Threads": "1", "DeterministicForces": "true"}
    ctx = mm.Context(system, mm.VerletIntegrator(0.002), cpu, properties)
    box = 1.1 * original
    box[1, 0] = 0.2
    ctx.setPeriodicBoxVectors(*box)
    ctx.setPositions(1.1 * x)
    ctx.applyConstraints(1e-8)
    mover = WaterSwapMover(ctx, reference.waters, 0, 300, 3, reference_volume_nm3=float(np.linalg.det(original)),
                           radius_nm=0.75, timestep_fs=2, stages=2, steps_per_stage=2)
    for name in properties:
        assert cpu.getPropertyValue(mover.trial, name) == cpu.getPropertyValue(ctx, name)
    assert mover.attempt().accepted
    assert mover.trial.getParameter("ws_radius") == pytest.approx(0.825)
    np.testing.assert_allclose(_snapshot(ctx)[2], box)
    np.testing.assert_allclose(_snapshot(mover.trial)[2], box)


def test_a_water_tied_to_the_ligand_or_perturbed_by_the_replica_cannot_be_swapped():
    mover, x, box = _small()
    system = mm.XmlSerializer.clone(mover.context.getSystem())
    force = mm.CustomExternalForce("x*x")
    force.addParticle(1, [])
    system.addForce(force)
    with pytest.raises(ValueError, match="acts on a water"):
        WaterSwapMover(reference_context(system, x, box), mover.waters, 0, 300, 1)
    system.removeForce(system.getNumForces() - 1)
    nb = system.getForce(0)
    nb.addGlobalParameter("charge", 0)
    nb.addParticleParameterOffset("charge", 1, 1, 0, 0)
    with pytest.raises(ValueError, match="outside the waters"):
        WaterSwapMover(reference_context(system, x, box), mover.waters, 0, 300, 1)
