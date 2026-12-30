"""Water trials with a moving ligand centre and both GrandFEP proposal volumes."""

import numpy as np
import openmm as mm
import pytest
from conftest import reference_context
from test_gcmc import ideal_spec
from test_water_swap import _compare_physical_endpoints, _forces, _small, _snapshot

from cufep.sampling.gcncmc import GrandCanonicalMover
from cufep.sampling.grandfep import GC_PATH, SWAP_PATH
from cufep.sampling.water_swap import REASONS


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

    # Use a known non-crossing path in each direction on the Reference platform.
    mover, x, box = _small(n=1, seed=seed)
    if not into:
        x[1:] += x[0] + [.2, 0, 0] - x[1]
        mover.context.setPositions(x)
    mover.rng = _Direction(into)
    monkeypatch.setattr(mover, "_anchor", lambda b, c, r, d: c + [.2 if d else .9, 0., 0.])
    result = mover.attempt()
    assert result.accepted and result.steps == 3160 and result.work_kj_mol == pytest.approx(0.)
    _, trial_v, trial_box, *_ = _snapshot(mover.trial)
    assert not np.array_equal(box, trial_box)
    p = 4 * np.pi * mover.radius**3 / (3 * np.linalg.det(box))
    odds = p / (1 - p) if into else (1 - p) / p
    assert np.exp(result.log_ratio) == pytest.approx(odds * np.linalg.det(box) / np.linalg.det(trial_box))
    _, live_v, live_box, *_ = _snapshot(mover.context)
    np.testing.assert_array_equal(live_box, trial_box)
    np.testing.assert_array_equal(live_v[1:], -trial_v[-3:])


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
