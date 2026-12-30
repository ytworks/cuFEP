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

from cufep.sampling.grandfep import SWAP_PATH
from cufep.sampling.relocation_mc import KB_KJ_PER_MOL_K, ONE_4PI_EPS0, RelocationError
from cufep.sampling.water_swap import WaterSwapMover


def test_membrane_protocol_follows_the_shared_ligand_atom_in_the_periodic_complex():
    from types import SimpleNamespace

    import openmm.app as app

    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.leg import HybridLeg, hybrid_leg_spec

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
    # Neither protein atom nor the dummy of B may serve as the switching centre.
    pos = np.zeros((7, 3))
    pos[:4, 0] = [0.1, 2.2, 2.9, 2.2]
    prep = {"topology": top, "protein": [0, 1], "positions": pos, "ligand": [2, 3],
            "input_chains": {"X": "B"}, "box": np.eye(3) * 3}
    cfg = RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"},
                                    "sampling": {"water_swap": {"enabled": True}},
                                    "membrane": {"enabled": True}})
    system = mm.System()
    for _ in pos:
        system.addParticle(12.)
    built = HybridLeg(SimpleNamespace(system=system, core=[2]), mm.XmlSerializer.serialize(system), prep,
                      [], [], "membrane", {}, {}, ligand_a=[2])
    spec = hybrid_leg_spec(cfg, built, None, "complex", "test", [], "openmm", 4., 625)
    assert spec.has_barostat and spec.barostat == "membrane" and spec.gcmc is None
    assert spec.relocation.centre == 2
    assert spec.relocation.radius_nm == 0.85 and spec.timestep_fs == 4
    assert spec.conditions()["water_swap_site"] == {"center_atom_index": 2,
                                                   "reference_volume_nm3": pytest.approx(27.)}
    np.testing.assert_array_equal(spec.relocation.waters, [[5, 4, 6]])
    solvent = hybrid_leg_spec(cfg, built, None, "solvent", "test", [], "openmm", 4., 625)
    assert solvent.relocation is None


def _lf_context(system, x, box):
    md = mm.LangevinMiddleIntegrator(300., 1., 4 * u.femtosecond)
    md.setConstraintTolerance(1e-6)
    md.setRandomNumberSeed(808)
    ctx = mm.Context(system, md, mm.Platform.getPlatformByName("Reference"))
    ctx.setPeriodicBoxVectors(*box)
    ctx.setPositions(x)
    return ctx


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
    system.addForce(mm.MonteCarloBarostat(1.0, 300, 200))
    ctx = _lf_context(system, x, box)
    ctx.setVelocitiesToTemperature(300, 123)
    ctx.applyVelocityConstraints(1e-6)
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

    def inspect(box, coords, velocities, insert):
        sites = coords[waters[0]] if grand else coords[-3:]
        np.testing.assert_allclose(np.linalg.norm(sites - sites[0], axis=1), expect, atol=1e-9)
        seen.append(True)

    monkeypatch.setattr(path, "_start", inspect)
    monkeypatch.setattr(path, "_protocol_work", lambda: (0, math.nan))
    if grand:
        mover._proposal(x, np.zeros_like(x), box, 0, True)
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


def test_nan_in_the_trial_energy_rejects_only_the_proposal(monkeypatch):
    mover, _, _ = _small()
    read = mover.trial.getState
    errors = iter(["Particle coordinate is NaN", "different error", "CUDA_ERROR_LAUNCH_FAILED: coordinate is NaN"])

    def delayed_error(*args, **kwargs):
        if kwargs.get("getEnergy"):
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
    for message in ("different error", "CUDA_ERROR_LAUNCH_FAILED"):
        with pytest.raises(mm.OpenMMException, match=message):
            for _ in range(10):
                mover.attempt()


def test_fixed_particle_number_and_unchanged_live_state_on_rejection(monkeypatch):
    mover, x, box = _small()
    monkeypatch.setattr(mover, "_protocol_work", lambda: (3160, 0.))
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


def test_npt_switch_propagates_only_between_the_eighty_jumps(monkeypatch):
    mover, x, box = _small(n=1)
    start = np.vstack((x, x[1:] - x[1] + [1.49, 1.09, 1.0]))
    v = np.vstack((_snapshot(mover.context)[1], np.zeros((3, 3))))
    mover._start(box, start, v, True)
    np.testing.assert_allclose(_snapshot(mover.trial)[1][:-3], -v[:-3], atol=1e-12)
    step_numbers = []
    switch = mover._switch

    def record(k):
        step_numbers.append(mover.trial.getStepCount())
        switch(k)

    monkeypatch.setattr(mover, "_switch", record)
    steps, work = mover._protocol_work()
    assert step_numbers == list(range(0, 3200, 40))
    assert steps == mover.trial.getStepCount() == 3160
    assert work == pytest.approx(0.)
    assert not np.array_equal(_snapshot(mover.trial)[2], box)


def test_every_perturbation_matches_pair_energies_and_forces_with_a_steric_clash():
    """Direct reaction field and soft-core LJ at a fixed pose, including an O only 0.12 nm away."""
    mover, x, box = _small(n=1, interactions=True)
    shape = x[1:] - x[1]
    y = np.vstack((x[0], x[0] + [-0.88, -0.84, 0] + shape, x[0] + [0.12, 0, 0] + shape))
    mover._start(box, y, np.zeros_like(y), True)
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
        for first, (lj, charge) in ((1, SWAP_PATH[80 - k]), (4, SWAP_PATH[k])):
            for i, (qi, sigi, ei) in enumerate(params[1:], start=first):
                dr = y[i] - y[0]
                r = float(np.linalg.norm(dr))
                if r >= cutoff:
                    continue
                qq = ONE_4PI_EPS0 * q * qi * charge
                epsilon = math.sqrt(eps * ei) * lj
                s6 = (0.5 * (sigma + sigi))**6
                z = 1 / (r**6 / s6 + 0.5 * (1 - lj))
                expected += qq * (1 / r + krf * r**2 - crf) + 4 * epsilon * z * (z - 1)
                force = qq * (1 / r**2 - 2 * krf * r) + 24 * epsilon * z**2 * (2 * z - 1) * r**5 / s6
                pair_forces[i] = force * dr / r
        pair_forces[0] = -pair_forces[1:].sum(axis=0)
        assert actual == pytest.approx(expected, rel=1e-10, abs=1e-10)
        np.testing.assert_allclose(forces, pair_forces, rtol=1e-10, atol=1e-10)


class _Direction:
    """Choose the last source water and accept every proposal with nonzero probability."""

    def __init__(self, into_site):
        self.draw = iter([0. if into_site else 0.75, 0.])
        self.normal = np.random.default_rng(7).normal

    def random(self):
        return next(self.draw)

    def choice(self, values):
        return values[-1]


@pytest.mark.parametrize("membrane", [False, True])
def test_swap_barostat_retains_bulk_dispersion_and_corrects_only_the_endpoint_difference(monkeypatch, membrane):
    """Keep all pairs beyond the cutoff. The only energy change is the dispersion tail at each volume."""
    template, x, _ = _small(n=2)
    system = mm.XmlSerializer.clone(template.context.getSystem())
    system.removeForce(system.getNumForces() - 1)
    box = 3. * np.eye(3)
    system.setDefaultPeriodicBoxVectors(*box)
    nb = system.getForce(0)
    nb.setUseDispersionCorrection(True)
    # Isolate the barostat from diffusion relative to the molecule centres.
    for i in range(len(x)):
        system.setParticleMass(i, 1e10)
    for sites, anchor in zip(template.waters, [[1., 2.35, 1.], [2.35, 1., 1.]]):
        x[sites] += anchor - x[sites[0]]
        nb.setParticleParameters(int(sites[0]), 0., 0.315, 0.63)
    bar = mm.MonteCarloMembraneBarostat
    control = (bar(1., 0., 300., bar.XYIsotropic, bar.ZFree, 200) if membrane
               else mm.MonteCarloBarostat(1., 300., 200))
    system.addForce(control)
    ctx = _lf_context(system, x, box)
    mover = WaterSwapMover(ctx, template.waters, 0, 300, 5, radius_nm=0.75)
    mover.rng = _Direction(True)
    monkeypatch.setattr(mover, "_anchor", lambda b, c, r, into: c + [0.2, 0, 0])
    start = _forces(ctx)[0]
    assert start < 0.
    trial = []
    propagate = mover._protocol_work

    def observed():
        trial.append(_forces(mover.trial)[0])
        result = propagate()
        trial.append(_forces(mover.trial)[0])
        return result

    monkeypatch.setattr(mover, "_protocol_work", observed)
    result = mover.attempt()
    assert result.accepted and result.steps == 3160
    volume_ratio = np.linalg.det(box) / np.linalg.det(_snapshot(ctx)[2])
    assert abs(volume_ratio - 1.) > 1e-6
    assert trial[0] < 0.  # the spectator still contributes during pressure moves
    assert trial[1] == pytest.approx(trial[0] * volume_ratio, abs=1e-10)
    assert _forces(ctx)[0] == pytest.approx(start * volume_ratio, abs=1e-10)
    expected = (start - trial[0]) * (volume_ratio - 1.)
    assert abs(expected) > 1e-10
    assert result.work_kj_mol == pytest.approx(expected, abs=1e-10)


def test_direct_swap_includes_volume_change_of_the_ligand_tail_alone(monkeypatch):
    from cufep.alchemy.factory import SOFTCORE_FORCE_NAME, softcore_energy

    old, x, box = _small(n=1)
    system = mm.XmlSerializer.clone(old.context.getSystem())
    lj = mm.CustomNonbondedForce(softcore_energy())
    lj.setName(SOFTCORE_FORCE_NAME)
    lj.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    lj.setCutoffDistance(0.6)
    lj.setUseLongRangeCorrection(True)
    lj.addGlobalParameter("lambda_sterics", 1.)
    lj.addGlobalParameter("softcore_alpha", 0.5)
    lj.addPerParticleParameter("sigma")
    lj.addPerParticleParameter("epsilon")
    for epsilon in (0.5, 0.63, 0., 0.):
        lj.addParticle([0.315, epsilon])
    lj.addInteractionGroup({0}, {1, 2, 3})
    system.addForce(lj)
    ctx = _lf_context(system, x, box)
    path = WaterSwapMover(ctx, old.waters, 0, 300., 12, radius_nm=0.75)
    start = _forces(ctx)[0]
    assert start < 0.

    def change_volume():
        path.trial.setPeriodicBoxVectors(*(box * 1.04))
        path._switch(80)
        return 3160, 0.

    path.rng = _Direction(True)
    monkeypatch.setattr(path, "_anchor", lambda b, c, r, into: c + [0.69, 0., 0.])
    monkeypatch.setattr(path, "_protocol_work", change_volume)
    result = path.attempt()
    assert result.accepted
    assert result.work_kj_mol == pytest.approx(start * (1.04**-3 - 1.), abs=1e-10)


def test_invalid_trial_cell_rejects_only_the_proposal_but_invalid_live_cell_stops(monkeypatch):
    mover, _, _ = _small()
    before = _snapshot(mover.context)
    mover.rng = _Direction(True)
    # Still tall enough for a 0.9 nm cutoff, too short for the rescaled site.
    contracted = np.diag([3., 3., 1.83])
    monkeypatch.setattr(mover, "_anchor", lambda b, c, r, into: c + [0.2, 0, 0])

    def shrink():
        mover.trial.setPeriodicBoxVectors(*contracted)
        return 3160, 0.

    monkeypatch.setattr(mover, "_protocol_work", shrink)
    assert mover.attempt().reason == "region crossing"
    for old, live in zip(before[:3], _snapshot(mover.context)[:3]):
        np.testing.assert_array_equal(live, old)
    mover.context.setPeriodicBoxVectors(*contracted)
    with pytest.raises(RelocationError, match="smallest height"):
        mover.attempt()


def test_cmap_checks_all_eight_torsion_sites():
    template, x, box = _small(n=1)
    system = mm.XmlSerializer.clone(template.context.getSystem())
    # Two non-consecutive torsions with no protein atom in common.
    for _ in range(7):
        system.addParticle(12.)
        system.getForce(0).addParticle(0., 0.3, 0.)
    x = np.vstack((x, np.random.default_rng(47).random((7, 3))))
    cmap = mm.CMAPTorsionForce()
    cmap.addMap(2, [0.1, 0.2, 0.3, 0.4])
    cmap.addTorsion(0, 0, 4, 5, 6, 7, 8, 9, 10)
    system.addForce(cmap)
    path = WaterSwapMover(reference_context(system, x, box), template.waters, 0, 300, 5)
    _compare_physical_endpoints(path, x, box)
    cmap.setTorsionParameters(0, 0, 0, 4, 5, 6, 7, 8, 9, 3)
    with pytest.raises(ValueError, match="acts on a water"):
        WaterSwapMover(reference_context(system, x, box), template.waters, 0, 300, 5)


def test_ideal_rigid_waters_obey_binomial_detailed_balance(monkeypatch):
    mover, _, box = _small(n=4)
    p = (4 * math.pi / 3 * mover.radius**3) / np.linalg.det(box)
    mass = [math.comb(4, n) * p**n * (1-p)**(4-n) for n in range(5)]
    monkeypatch.setattr(mover, "_protocol_work", lambda: (3160, 0.))
    # Coincident oxygens have undefined forces even at zero coupling. Give
    # each proposal a distinct site, keeping its membership deterministic.
    offsets = iter(np.linspace(-.55, .55, 12))
    monkeypatch.setattr(mover, "_anchor", lambda b, c, r, into: c + [0.2 if into else 0.9, next(offsets), 0])

    def move(into):
        mover.rng = _Direction(into)
        result = mover.attempt()
        assert result.accepted and result.into_site == into
        return math.exp(min(result.log_ratio, 0.))

    for n in range(4):
        forward = move(True)
        reverse = move(False)
        assert mass[n] * forward == pytest.approx(mass[n+1] * reverse)
        move(True)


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
    mover = WaterSwapMover(ctx, waters, centre, 298.15, 3)
    for lam, scale in ((0, 1), (0.37, 0.6), (0.71, 0.65), (1, 1)):
        _set(ctx, lam, scale)
        _compare_physical_endpoints(mover, x, box)


def _compare_physical_endpoints(mover, x, box):
    old = mover.waters[0]
    new = x[old] + [0.012, -0.026, 0.036]
    start = np.vstack((x, new))
    mover._start(box, start, np.zeros_like(start), True)
    for stage in (0, 80):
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
    mover = WaterSwapMover(ctx, waters[nearest], ligand[0], 300, 5)
    for le, ls, scale in ((1, 1, 1), (0.5, 1, 1.3), (0, 0.7, 1.4), (0, 0, 1.0)):
        set_state(ctx, AlchemicalState(0.7, le, ls, rest2_scale=scale))
        _compare_physical_endpoints(mover, x, box)


@pytest.mark.parametrize("crossing", [None, "old", "new"])
def test_swap_checks_both_waters_only_at_the_endpoint_and_commits_the_npt_state(monkeypatch, crossing):
    mover, x, box = _small()
    before = _snapshot(mover.context)
    mover.rng = _Direction(True)
    monkeypatch.setattr(mover, "_anchor", lambda b, c, r, into: c + [0.2, 0, 0])
    end_box = 1.02 * box
    propagated = np.arange((len(x)+3)*3, dtype=float).reshape(-1, 3) / 10.
    propagated[1:] = np.repeat(propagated[1::3], 3, axis=0)  # a different rigid translation per water

    def propagate():
        y, velocities, *_ = _snapshot(mover.trial)
        # Reprojecting the two relabelled waters changes the velocity components
        # by at most 1.19e-12 nm/ps on Reference.
        np.testing.assert_allclose(velocities[1:4], -before[1][-3:], rtol=0, atol=2e-12)
        np.testing.assert_allclose(velocities[-6:-3], -before[1][1:4], rtol=0, atol=2e-12)
        np.testing.assert_array_equal(velocities[0], -before[1][0])
        y[-3:] += y[0] + [0.9, 0., 0.] - y[-3]
        mover.trial.setPositions(y)  # transient crossing
        if crossing != "new":
            # Outside the initial radius, inside the final radius.
            y[-3:] += y[0] + [0.76, 0., 0.] - y[-3]
        if crossing == "old":
            y[1:4] += y[0] + [0.2, 0., 0.] - y[1]
        mover.trial.setPositions(y)
        mover.trial.setVelocities(propagated)
        mover.trial.setPeriodicBoxVectors(*end_box)
        return 3160, 0.

    monkeypatch.setattr(mover, "_protocol_work", propagate)
    result = mover.attempt()
    after = _snapshot(mover.context)
    if crossing:
        assert result.reason == "region crossing" and result.steps == 3160
        for initial, final in zip(before[:3], after[:3]):
            np.testing.assert_array_equal(initial, final)
    else:
        assert result.accepted
        np.testing.assert_array_equal(after[2], end_box)
        expected = -propagated[:-3].copy()
        expected[1:4] = -propagated[-6:-3]
        expected[-3:] = -propagated[-3:]
        np.testing.assert_array_equal(after[1], expected)
        assert after[0][-3, 0] == pytest.approx(x[0, 0] + 0.76)
        site = 4 * math.pi * mover.radius**3 / 3
        assert result.log_ratio == pytest.approx(math.log(4 * site / ((8. - site) * 1.02**3)))


def test_endpoint_energy_uses_both_boxes_and_restores_the_live_state():
    from cufep.sampling.water_swap import endpoint_difference

    mover, x, box = _small(n=1, interactions=True)
    x[1:] += x[0] + [1.6, 0., 0.] - x[1]
    ctx = mover.context
    ctx.setPositions(x)
    before = _forces(ctx)[0]
    end = box * 1.1
    ctx.setPeriodicBoxVectors(*end)
    after = _forces(ctx)[0]
    assert abs(after - before) > 1e-7
    ctx.setPeriodicBoxVectors(*box)
    assert endpoint_difference(ctx, x, box, x, end) == pytest.approx(after - before)
    np.testing.assert_array_equal(_snapshot(ctx)[2], box)
    assert _forces(ctx)[0] == pytest.approx(before)


def test_reverse_selection_counts_other_waters_that_diffuse_during_switching(monkeypatch):
    mover, _, box = _small(n=4)

    def with_another_water_entering():
        y = _snapshot(mover.trial)[0]
        other = mover.waters[1]
        y[other] += y[0] + [0.5, 0, 0] - y[other[0]]
        mover.trial.setPositions(y)
        return 3160, 1.5 * KB_KJ_PER_MOL_K * mover.temperature

    monkeypatch.setattr(mover, "_protocol_work", with_another_water_entering)
    result = mover.attempt()
    vol = 4 * math.pi * mover.radius**3 / 3
    assert result.into_site
    assert result.log_ratio == pytest.approx(math.log(4 * vol / (2 * (np.linalg.det(box) - vol))) - 1.5)


def test_failed_velocity_update_rolls_back_an_accepted_transfer(monkeypatch):
    mover, _, _ = _small()
    before = _snapshot(mover.context)

    mover.rng = _Direction(True)
    monkeypatch.setattr(mover, "_anchor", lambda b, c, r, into: c + [0.2, 0, 0])
    monkeypatch.setattr(mover, "_protocol_work", lambda: (3160, 0.))
    set_velocities = mover.context.setVelocities

    def fail_once(*args):
        monkeypatch.setattr(mover.context, "setVelocities", set_velocities)
        assert not np.array_equal(_snapshot(mover.context)[0], before[0])
        raise RuntimeError("velocity update failed")

    monkeypatch.setattr(mover.context, "setVelocities", fail_once)
    with pytest.raises(RuntimeError, match="velocity update"):
        mover.attempt()
    after = _snapshot(mover.context)
    for initial, final in zip(before[:3], after[:3]):
        np.testing.assert_array_equal(initial, final)
    assert after[3:] == before[3:]


def test_cpu_settings_and_prepared_volume_follow_a_restart_in_a_rescaled_triclinic_box(monkeypatch):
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
                           radius_nm=0.75)
    for name in properties:
        assert cpu.getPropertyValue(mover.trial, name) == cpu.getPropertyValue(ctx, name)
    def place(cell, centre, radius, into):
        assert radius == pytest.approx(0.825)
        return centre + [0.2, 0, 0]

    mover.rng = _Direction(True)
    monkeypatch.setattr(mover, "_anchor", place)
    monkeypatch.setattr(mover, "_protocol_work", lambda: (3160, 0.))
    assert mover.attempt().accepted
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
