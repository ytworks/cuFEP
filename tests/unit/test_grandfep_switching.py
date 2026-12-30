"""Water trials with a moving ligand centre and both GrandFEP proposal volumes."""

import numpy as np
import openmm as mm
import pytest
from conftest import reference_context
from test_gcmc import ideal_spec
from test_water_swap import _compare_physical_endpoints, _forces, _lf_context, _small, _snapshot

from cufep.sampling.gcncmc import GrandCanonicalMover
from cufep.sampling.grandfep import GC_PATH, SWAP_PATH
from cufep.sampling.water_swap import REASONS, WaterSwapMover


def test_plugin_integrator_uses_the_leapfrog_clock():
    from types import SimpleNamespace

    from cufep.sampling.water_swap import _constraint_tolerance, _leapfrog

    class LangevinMiddleIntegrator:  # independent plugin class
        pass

    assert _leapfrog(SimpleNamespace(getIntegrator=LangevinMiddleIntegrator))
    assert _constraint_tolerance(LangevinMiddleIntegrator()) == 1e-6


def test_all_eighty_interacting_perturbations_are_reversible_at_zero_friction():
    from conftest import check_ncmc_round_trip

    from cufep.backends import get_backend

    check_ncmc_round_trip(get_backend("openmm", platform="Reference"),
                          position_tol=1e-12, velocity_tol=1e-11, work_tol=1e-10)


@pytest.mark.parametrize("bad_knot,sign", [(1, -1), (37, -1), (37, 1), (79, 1)])
def test_nonfinite_half_kick_rejects_before_the_next_block(monkeypatch, bad_knot, sign):
    from cufep.sampling import water_swap

    path, x, box = _small(n=1)
    start = np.vstack((x, x[1:] - x[1] + [1.49, 1.09, 1.0]))
    path._start(box, start, np.zeros_like(start), True)
    switch = path._switch
    last = []

    def record(k):
        switch(k)
        last.append(k)

    shift = water_swap._half_kick

    def inject(velocities, forces, mass, dt):
        if last[-1] == bad_knot and np.sign(dt) == sign:
            velocities = np.full_like(start, np.nan)
        return shift(velocities, forces, mass, dt)

    monkeypatch.setattr(path, "_switch", record)
    monkeypatch.setattr(water_swap, "_half_kick", inject)
    steps, work = path._protocol_work()
    expected_steps = 40 * (bad_knot - (sign < 0))
    assert steps == expected_steps and np.isnan(work)
    assert last[-1] == bad_knot


@pytest.mark.parametrize("grand", [False, True])
def test_direct_leapfrog_clocks_use_live_forces_before_and_after_water_transfer(monkeypatch, grand):
    """The second kick must use the new water site and, for insertion, the new active mask."""
    from test_gcncmc import _Draws
    from test_water_swap import _Direction

    from cufep.sampling.gcmc import ghosts_off

    old, x, box = _small(n=2)
    system = mm.XmlSerializer.clone(old.context.getSystem())
    system.removeForce(system.getNumForces() - 1)
    for index in (0, 1, 4):
        system.getForce(0).setParticleParameters(index, 0., 0.32, 0.7)
    x[1:4] += x[0] + [0., 0.6, 0.] - x[1]
    x[4:] += x[0] + [0.85, 0., 0.] - x[4]
    if grand:
        spec = ideal_spec(system, 2, 3, 0.75, 1., attempts=1, batch_size=1, centre=0,
                          ghosts=np.array([1]), ncmc={})
        ghosts_off(system, spec.waters[1])
    dt = 0.002 if grand else 0.001
    integrator = mm.LangevinMiddleIntegrator(300., 1., dt) if grand else mm.VerletIntegrator(dt)
    ctx = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    ctx.setPeriodicBoxVectors(*box)
    ctx.setPositions(x)
    ctx.setVelocities(np.full_like(x, 0.75))
    initial = _forces(ctx)[1][0]
    assert np.linalg.norm(initial) > 0.1
    if grand:
        mover = GrandCanonicalMover(spec, ctx, 47, mm.XmlSerializer.serialize(system), 4.)
        mover.rng = _Draws(True, True)
        path = mover.path
    else:
        path = WaterSwapMover(ctx, old.waters, 0, 300, 47, radius_nm=0.75)
        path.rng = _Direction(True)
        monkeypatch.setattr(path, "_anchor", lambda b, c, r, into: c + [0.4, 0, 0])

    def propagate():
        y, v, *_ = _snapshot(path.trial)
        np.testing.assert_allclose(v[0], -(0.75 + 0.5 * dt * initial / 12.), atol=1e-12)
        if grand:
            y[1:4] += y[0] + [0.4, 0., 0.] - y[1]
            path.trial.setPositions(y)
        path.trial.setVelocities(np.full_like(y, 0.6))
        return 3160, 0.

    monkeypatch.setattr(path, "_protocol_work", propagate)
    if grand:
        assert mover.attempt(None)["insertions_accepted"] == 1
    else:
        assert path.attempt().accepted
    final = _forces(ctx)[1][0]
    assert np.linalg.norm(final - initial) > 0.1
    # Swap reverses once more at acceptance while GC retains the final trial velocity.
    np.testing.assert_allclose(_snapshot(ctx)[1][0], (0.6 if grand else -0.6) - 0.5 * dt * final / 12., atol=1e-12)


def test_swap_water_pair_soft_core_and_physical_limits():
    """The switching waters can be neighbors even though they are on opposite sides."""
    mover, x, box = _small(n=1, interactions=True)
    _compare_physical_endpoints(mover, x, box)
    assert len(GC_PATH) == len(SWAP_PATH) == 81
    assert SWAP_PATH[37] == (0.99, 0.) and GC_PATH[37] == (0.999, 0.)
    # Isolate the water pair beyond the ligand cutoff. Inspect the LJ part by itself.
    r = 0.33
    a = x[1:] - x[1] + x[0] + [0.9, 0.9, 0.]
    coords = np.vstack((x[0], a, a + [0., 0., r]))
    mover._start(box, coords, np.zeros_like(coords), True)
    for k in range(81):
        mover._switch(k)
        mover.trial.setParameter("ws_old_q", 0.)
        mover.trial.setParameter("ws_new_q", 0.)
        energy, force = _forces(mover.trial)
        old, new = SWAP_PATH[80-k][0], SWAP_PATH[k][0]
        scale = 0.63 * old * new
        z = 1 / ((r/0.315)**6 + 0.25 * (2 - old - new))
        assert energy == pytest.approx(4 * scale * z * (z-1), abs=1e-9)
        expected = 24 * scale * z**2 * (2*z-1) * r**5 / 0.315**6
        assert force[4, 2] == pytest.approx(expected, abs=1e-8)
        np.testing.assert_allclose(force[1], -force[4], atol=1e-8)


def test_gc_perturbation_work_with_real_water_and_live_dispersion(monkeypatch):
    """Independent sum of all fixed-position jumps, including both live/trial transitions."""
    old, x, box = _small(n=1, interactions=True)
    system = mm.XmlSerializer.clone(old.context.getSystem())
    system.removeForce(system.getNumForces() - 1)
    system.getForce(0).setUseDispersionCorrection(True)
    x[1:] += x[0] + [0.4, 0., 0.] - x[1]
    spec = ideal_spec(system, 1, 3, 0.75, 1., attempts=1, batch_size=1, centre=0,
                      ghosts=np.array([], dtype=int), ncmc={})
    ctx = reference_context(system, x, box)
    mover = GrandCanonicalMover(spec, ctx, 3, mm.XmlSerializer.serialize(system), 4)
    path = mover.path
    switch = path._switch
    jumps = []

    def record(k):
        before = _forces(path.trial)[0] if k else None
        switch(k)
        lj, q = GC_PATH[80-k]
        assert path.trial.getParameter("ws_old_lj") == lj
        assert path.trial.getParameter("ws_old_q") == q
        if k:
            jumps.append(_forces(path.trial)[0] - before)

    path._start(box, x, np.zeros_like(x), False)
    correction = _forces(path.trial)[0] - _forces(ctx)[0]
    assert abs(correction) > 1e-5
    monkeypatch.setattr(path, "_switch", record)
    y, _, proposed, work, _ = mover._proposal(x, np.zeros_like(x), box, 0, False, full_box=True)
    np.testing.assert_array_equal(_snapshot(ctx)[0], x)
    assert mover.switch.on[0] and mover.on[0] and not proposed[0]
    mover.set_on(proposed)
    ctx.setPositions(y)
    assert len(jumps) == 80
    correction += _forces(ctx)[0] - _forces(path.trial)[0]
    assert work == pytest.approx(sum(jumps) + correction, abs=1e-8)


def _ideal_gc(mean=0.25):
    old, x, box = _small()
    system = mm.XmlSerializer.clone(old.context.getSystem())
    system.removeForce(system.getNumForces() - 1)
    moves = ideal_spec(system, 4, 3, 0.75, mean, attempts=1, batch_size=1, centre=0,
                       ghosts=np.array([1]), ncmc={"ligand_atom": 0})
    return GrandCanonicalMover(moves, reference_context(system, x, box), 15, mm.XmlSerializer.serialize(system), 4)


def test_fixed_cell_trial_uses_only_the_79_interior_propagations():
    """With no interactions the work is zero even though heat flows to the thermal bath."""
    mover = _ideal_gc()
    x, _, box, *_ = _snapshot(mover.context)
    for index, insert in ((1, True), (2, False)):
        _, _, mask, work, count = mover._proposal(x, np.zeros_like(x), box, index, insert, full_box=True)
        assert work == pytest.approx(0., abs=1e-9)
        assert mover.trial_steps == 3160
        assert mask[index] == insert and mover.on[index] != insert
        if insert:
            assert count == 4
    np.testing.assert_array_equal(_snapshot(mover.context)[0], x)


@pytest.mark.parametrize("insert", [True, False])
def test_only_a_final_crossing_invalidates_a_sphere_proposal(monkeypatch, insert):
    mover = _ideal_gc()
    x, v, box, *_ = _snapshot(mover.context)
    index = 1 if insert else 2
    water = mover.waters[index]
    x[water] += x[0] + [0.2, 0., 0.] - x[water[0]]
    mover.context.setPositions(x)

    def crossing():
        path = mover.path
        y = _snapshot(path.trial)[0]
        slot = mover.waters[0]
        y[slot] += y[0] + [0.9, 0., 0.] - y[slot[0]]
        path.trial.setPositions(y)
        if returns:
            y[slot, 0] -= 0.5
            path.trial.setPositions(y)
        return 3160, 0.

    monkeypatch.setattr(mover.path, "_protocol_work", crossing)
    for returns in (True, False):
        proposal = mover._proposal(x, v, box, index, insert)
        assert (proposal is not None) == returns
        assert mover.trial_steps == 3160
        if not returns:
            assert mover.reason == "region crossing"


@pytest.mark.parametrize("insert", [True, False])
def test_region_draw_controls_both_the_water_count_and_the_adams_volume(monkeypatch, insert):
    # One active water inside, two outside, one ghost. The same random number gives a
    # whole-box trial in production and a sphere trial during equilibration.
    mover = _ideal_gc(mean=0.25 if insert else 8.)
    x, _, box, *_ = _snapshot(mover.context)
    x[1:4] += x[0] + [0.2, 0, 0] - x[1]
    mover.context.setPositions(x)
    original = mover.on
    volume = 4*np.pi*mover.spec.radius_nm**3/3
    monkeypatch.setattr(mover.path, "_protocol_work", lambda: (3160, 0.))

    class Draws:
        def __init__(self):
            self.rng = np.random.default_rng(5)
            self.draws = iter((0.4, 0.5, 0.99999) if insert else (0.4, 0.99999))

        def random(self, size=None):
            return next(self.draws) if size is None else self.rng.random(size)

        def integers(self, high):
            return int(insert)

        def choice(self, values):
            return values[0]

        def normal(self, size):
            return self.rng.normal(size=size)

    for equilibration in (True, False):
        mover.rng = Draws()
        trial = mover.attempt(None, equilibration=equilibration)["trial"]
        assert trial[6] == int(not equilibration)
        assert REASONS[trial[7]] == "Metropolis"
        mean = (volume if equilibration else np.linalg.det(box)) / mover.spec.standard_volume_nm3
        n = 1 if equilibration else 3
        assert trial[3] == pytest.approx(mean/(n+1) if insert else n/mean)
        assert trial[4] == 1
        np.testing.assert_array_equal(mover.on, original)
        np.testing.assert_array_equal(_snapshot(mover.context)[0], x)


@pytest.mark.parametrize("legacy, steps", [(True, 3200), (False, 3160)])
def test_summary_uses_the_protocol_of_the_stored_trials(legacy, steps):
    from cufep.sampling.swap_spec import trial_summary

    settings = {"water_swap": {"grandfep": True}} if legacy else {"gcmc": {"ncmc": {"radius_nm": 0.85}}}
    trials = np.zeros((2, 1, 1, 8))
    trials[:, 0, 0, 5] = [steps, steps - 40]
    summary = trial_summary({"attrs": {"conditions": {"settings": settings}}, "ncmc": trials}, 0)
    assert summary["by_phase"]["production"][0]["complete"] == 1
    assert ("no ghost" in summary["reason_codes"]) == legacy


@pytest.mark.parametrize("into,seed", [(True, 8), (False, 10)])
def test_single_water_binomial_ratio_in_a_changing_cell(monkeypatch, into, seed):
    """For N=1 no spectator can change sides. Separate the ideal binomial odds from V(0)/V(T)."""
    from test_water_swap import _Direction

    # Keep the same live start after a crossing. The first path with a defined
    # reverse move depends on the propagator's random stream.
    mover, x, box = _small(n=1, seed=seed)
    if not into:
        x[1:] += x[0] + [.2, 0, 0] - x[1]
        mover.context.setPositions(x)
    monkeypatch.setattr(mover, "_anchor", lambda b, c, r, d: c + [.2 if d else .9, 0., 0.])
    for _ in range(64):
        mover.rng = _Direction(into)
        result = mover.attempt()
        if result.accepted:
            break
        assert result.reason == "region crossing" and result.steps == 3160
        np.testing.assert_array_equal(_snapshot(mover.context)[0], x)
    assert result.accepted and result.steps == 3160 and result.work_kj_mol == pytest.approx(0.)
    _, trial_v, trial_box, *_ = _snapshot(mover.trial)
    assert not np.array_equal(box, trial_box)
    p = 4 * np.pi * mover.radius**3 / (3 * np.linalg.det(box))
    odds = p / (1 - p) if into else (1 - p) / p
    assert np.exp(result.log_ratio) == pytest.approx(odds * np.linalg.det(box) / np.linalg.det(trial_box))
    _, live_v, live_box, *_ = _snapshot(mover.context)
    np.testing.assert_array_equal(live_box, trial_box)
    np.testing.assert_allclose(live_v[1:], -trial_v[-3:], atol=1e-12)


def test_ideal_whole_cell_poisson_balance_after_full_switches():
    from test_gcncmc import _Draws, _ideal_mover

    mover = _ideal_mover()
    box = _snapshot(mover.context)[2]
    mean = np.linalg.det(box) / mover.spec.standard_volume_nm3
    ratios = []
    for insert in (True, False):
        mover.rng = _Draws(insert, True)
        trial = mover.attempt(None)["trial"]
        assert trial[1] == 1 and trial[5] == 3160 and trial[6] == 1
        assert trial[2] == pytest.approx(0.)
        np.testing.assert_array_equal(_snapshot(mover.context)[1][0], _snapshot(mover.path.trial)[1][0])
        ratios.append(trial[3])
    assert ratios[0] / ratios[1] == pytest.approx(mean)  # P(1)/P(0)


@pytest.mark.parametrize("grand", [False, True])
def test_ideal_site_occupancy_with_interleaved_md_and_full_water_moves(grand):
    """Diagnostic of the combined chain, not just the ratio at an isolated proposal."""
    n = 8 if grand else 4
    old, x, box = _small(n=n)
    system = mm.XmlSerializer.clone(old.context.getSystem())
    system.removeForce(system.getNumForces() - 1)
    ctx = _lf_context(system, x, box)
    ctx.setVelocitiesToTemperature(300., 715)
    radius = 0.75
    p = 4*np.pi*radius**3 / (3*np.linalg.det(box))
    if grand:
        # One initially active water, seven available for insertion.
        mean = p
        spec = ideal_spec(system, n, 3, radius, mean, attempts=1, batch_size=1, centre=0,
                          ghosts=np.arange(1, n), ncmc={})
        gc = GrandCanonicalMover(spec, ctx, 31, mm.XmlSerializer.serialize(system), 4.)
    else:
        mean = n*p
        swap = WaterSwapMover(ctx, old.waters, 0, 300., 31, radius_nm=radius)
    counts = []
    accepted = 0
    for _ in range(96):
        ctx.getIntegrator().step(800 if grand else 400)
        if grand:
            result = gc.attempt(None, equilibration=True)
            accepted += result["insertions_accepted"] + result["deletions_accepted"]
            counts.append(result["waters_in_the_sphere"])
        else:
            accepted += swap.attempt().accepted
            counts.append(int(swap._inside(_snapshot(ctx)[0], box, radius).sum()))
    batches = np.mean(np.reshape(counts, (12, 8)), axis=1)
    error = np.std(batches, ddof=1) / np.sqrt(len(batches))
    print(f"Ideal {'GCNCMC' if grand else 'Water-Swap'} site occupancy {np.mean(counts):.4f} ± {error:.4f}, "
          f"expected {mean:.4f}, {accepted}/{len(counts)} accepted")
    assert accepted > 0 and error > 0
    assert abs(np.mean(counts) - mean) < 4*error
