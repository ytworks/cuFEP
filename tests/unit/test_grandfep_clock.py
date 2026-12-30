"""Timing of the water attempts relative to the samples, exchanges, flips and restarts."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import openmm as mm
import pytest

from cufep.sampling.grandfep_clock import exchange_neighbours, segments
from cufep.sampling.hrex import ReplicaExchangeSampler, SamplerError
from cufep.sampling.storage import ConditionsError, LegStorage, read_samples
from cufep.sampling.swap_spec import WaterSwapSpec
from cufep.sampling.worker import LegSpec


@pytest.mark.parametrize("gc", [False, True])
@pytest.mark.parametrize("row_ps,eq_ns,production_ns", [(2.5, 1., 5.), (2., 0.614, 15.)])
def test_full_schedule_with_pr_and_paper_durations(row_ps, eq_ns, production_ns, gc):
    from cufep.workflow import planned_iterations

    plan = planned_iterations(row_ps, 4., eq_ns, production_ns)
    eq, prod = int(eq_ns * 250000), int(production_ns * 250000)
    assert plan.n_equilibration * plan.steps_per_iteration == eq
    assert plan.n_production * plan.steps_per_iteration == prod
    step = sweep = 0
    events = []
    for row in range(plan.n_equilibration + plan.n_production):
        for segment in segments(row, plan.steps_per_iteration, eq, gc):
            assert segment.equilibration == (step < eq)
            if segment.water_at is not None:
                assert 0 < segment.water_at <= segment.steps
                events.append((step + segment.water_at, "water"))
            step += segment.steps
            assert segment.sample == (step == (row + 1) * plan.steps_per_iteration)
            if segment.exchange is not None:
                assert segment.exchange == sweep
                sweep += 1
                events.append((step, "exchange"))
    assert step == eq + prod
    # The paper's 614 ps ends halfway through an MD block. Production starts at 614 ps.
    expected = []
    for origin, length, stride in [(0, eq, 800 if gc else 400), (eq, prod, 6400)]:
        expected.extend((origin + t, "water" if t % stride == 0 else "exchange") for t in range(200, length + 1, 200))
    assert events == expected


def test_sweeps_use_neighbours_in_state_space_and_the_metropolis_sign():
    # In replica order 2 and 3 are separated, yet must be paired on the first sweep.
    states = np.array([2, 0, 3, 1])
    swaps = np.zeros((3, 2), dtype=int)
    u = np.zeros((4, 4))
    u[0, 2], u[1, 1] = 1000, 1000
    states = exchange_neighbours(u, states, 0, 7, swaps)
    assert states.tolist() == [3, 0, 2, 1]
    states = exchange_neighbours(u, states, 1, 7, swaps)
    assert states.tolist() == [3, 0, 1, 2]
    assert swaps.tolist() == [[1, 0], [1, 1], [1, 1]]


def test_old_samples_have_no_invented_water_counts(tmp_path):
    storage = LegStorage(tmp_path, 2, 2)
    args = np.zeros((2, 2)), np.arange(2), np.ones(2)
    storage.append(*args)
    storage.flush()
    assert "active_waters" not in read_samples(tmp_path)
    storage.append(*args, active_waters=[60, 61])
    storage.close()
    assert read_samples(tmp_path)["active_waters"].tolist() == [[-1, -1], [60, 61]]


@pytest.mark.parametrize("gc", [False, True])
def test_spawned_workers_record_trials_by_state_and_preserve_masks(tmp_path, gc):
    # Small ideal waters let both processes run the full protocol and real hybrid
    # state evaluator on Reference. All hybrid lambdas have identical energies.
    from test_gcmc import ideal_spec
    from test_water_swap import _small

    from cufep.engine.protocol import HYBRID
    from cufep.rbfe.states import HybridState
    from cufep.sampling.swap_spec import trial_summary

    old, x, box = _small(n=8)
    system = mm.XmlSerializer.clone(old.context.getSystem())
    system.removeForce(system.getNumForces() - 1)
    for name, value in HybridState(0.).as_parameters().items():
        system.getForce(0).addGlobalParameter(name, value)
    waters = old.waters
    del old
    on = None
    if gc:
        grand = ideal_spec(system, len(waters), 3, 0.85, 1.5, attempts=1, batch_size=1, centre=0,
                           interval_ps=25.6, ghosts=np.array([], dtype=int), ncmc={"grandfep": True})
        on = np.array([np.arange(len(waters)) % 2 == r for r in range(2)])
        settings = dict(gcmc=grand, pressure_bar=None, barostat="none")
    else:
        swap = WaterSwapSpec(waters, 0, 0.85, 25.6, float(np.linalg.det(box)), grandfep=True)
        settings = dict(relocation=swap, barostat="membrane")
    spec = LegSpec("complex", mm.XmlSerializer.serialize(system), [HybridState(lam).to_dict() for lam in (0., 1.)],
                   len(x), protocol=HYBRID, backend="openmm", platform="Reference", seed=11,
                   grandfep_equilibration_steps=1250, steps_per_iteration=625, **settings)
    with ReplicaExchangeSampler(spec, tmp_path, devices=[None, None]) as sampler:
        sampler.initialize(x, box, water_on=on)
        sampler.run(2, record_stride=1)
        assert len(sampler.workers) == 2
        if gc:
            masks = sampler.arrays.won[sampler.cur].copy()
            assert (np.count_nonzero(masks != on, axis=1) <= 1).all()
    data = read_samples(tmp_path)
    trials = data["ncmc"]
    assert trials.shape == (2, 2, 1 if gc else 2, 8)
    counts = data["gcmc" if gc else "relocations"]
    assert np.isfinite(data["u"]).all()
    np.testing.assert_allclose(np.linalg.det(data["box"].astype(float)), data["volume"], rtol=1e-5)
    assert data["workers"][:, :, 1].tolist() == [[0, 1], [0, 1]]
    if gc:
        np.testing.assert_array_equal(data["active_waters"][0], on.sum(axis=1))
        np.testing.assert_array_equal(data["active_waters"][1], masks.sum(axis=1))
    else:
        assert (data["active_waters"] == len(waters)).all()
    for k, flag in enumerate((1, 0)):
        valid = trials[..., 0] == flag
        np.testing.assert_array_equal(counts[..., 2*k], valid.sum(axis=2))
        np.testing.assert_array_equal(counts[..., 2*k+1], (valid & (trials[..., 1] == 1)).sum(axis=2))
    assert sum(row["attempts"] for row in trial_summary(data, 2)["by_phase"]["equilibration"]) == (2 if gc else 6)
    if gc:
        np.testing.assert_array_equal(counts[1, :, 4], trials[1, :, 0, 4])
        with ReplicaExchangeSampler(spec, tmp_path, inline=True) as sampler:
            assert sampler.restore()
            np.testing.assert_array_equal(sampler.arrays.won[sampler.cur], masks)


@pytest.mark.parametrize("gc", [False, True])
def test_water_trials_follow_md_and_replace_exchange_across_a_checkpoint(tmp_path, monkeypatch, gc):
    # The live integrator advances free particles. Probe its step counter at each proposal.
    # Two replicas share the Context. The two 2.5 ps sample rows of equilibration end
    # part-way through the 0.8 ps cycle, so production needs a new clock.
    system = mm.System()
    system.addParticle(12.)
    waters = np.array([[0]])
    swap = WaterSwapSpec(waters, 0, 0.85, 25.6, 1., grandfep=True)
    grand = SimpleNamespace(waters=waters, ncmc={"grandfep": True}, centre=0, radius_nm=0.85,
                            initial_on=lambda: np.ones(1, dtype=bool))
    spec = LegSpec("clock", mm.XmlSerializer.serialize(system), [{}, {}], 1,
                   platform="Reference", backend="openmm", barostat="none", pressure_bar=None,
                   relocation=None if gc else swap, gcmc=grand if gc else None,
                   grandfep_equilibration_steps=1250, steps_per_iteration=625, timestep_fs=4., seed=1)
    events = []
    flips = []
    monkeypatch.setattr(LegSpec, "lambda_states", lambda s: [0, 1])
    monkeypatch.setattr("cufep.sampling.states.set_state", lambda ctx, state: None)
    monkeypatch.setattr("cufep.engine.protocol.make_state_evaluator",
                        lambda *args: SimpleNamespace(reduced_potentials=lambda: (np.zeros(2), 8.)))

    def mocks(s, context, *args):
        from cufep.sampling.gcmc import COUNTS

        def attempt(state, *, equilibration=False):
            events.append((context.getStepCount(), equilibration))
            return dict.fromkeys(COUNTS, 0) | {"trial": (1, 0, 0., 0., 1, 12800, 0, 0),
                                               "accepted": False, "direction": "in"}

        mover = SimpleNamespace(attempt=attempt, engine="probe", set_on=lambda on: None,
                                on=np.ones(1, dtype=bool), waters=waters)
        return (None, 0, mover, 6400) if gc else (mover, 6400, None, 0)

    def flip(s, context, *args):
        def attempt(state):
            flips.append(context.getStepCount())
            return {"group": 0, "accepted": True}

        return SimpleNamespace(attempt=attempt), 625

    monkeypatch.setattr("cufep.sampling.worker.water_movers", mocks)
    monkeypatch.setattr("cufep.sampling.worker.flip_mover", flip)
    with ReplicaExchangeSampler(spec, tmp_path, inline=True) as sampler:
        sampler.initialize(np.zeros((1, 3)), 2. * np.eye(3))
        sampler.run(1)
    # First move at step 400 occurs after both replicas ran 200 MD steps and
    # the first ran another 200. At step 625 the first replica flips at 1225.
    assert events[:1] == ([] if gc else [(600, True)])
    assert flips == [1225, 1250]
    with ReplicaExchangeSampler(spec, tmp_path, inline=True) as sampler:
        assert sampler.restore()
        sampler.run(12)
        previous = sampler.current_configurations()
        advance = sampler._advance

        def interrupt(record, segment):
            if segment.sample:
                raise RuntimeError("lost the final segment")
            return advance(record, segment)

        monkeypatch.setattr(sampler, "_advance", interrupt)
        with pytest.raises(RuntimeError, match="lost the final segment"):
            sampler.run(1)
        with pytest.raises(SamplerError, match="Interrupted"):
            sampler.checkpoint()
    with ReplicaExchangeSampler(spec, tmp_path, inline=True) as sampler:
        assert sampler.restore() and sampler.iteration == 13
        for saved, restored in zip(previous, sampler.current_configurations(), strict=True):
            np.testing.assert_allclose(saved, restored)
    assert [eq for _, eq in events] == [True] * (2 if gc else 6) + [False, False]
    assert len(flips) == 26
    data = read_samples(tmp_path)
    assert data["u"].shape == (13, 2, 2)
    trials = np.isfinite(data["ncmc"][..., 0]).sum(axis=(1, 2))
    assert trials.tolist() == ([0, 2] if gc else [2, 4]) + [0] * 10 + [2]
    # 6 equilibration slots and 34 production slots, of which 1/3 and 1
    # respectively were water attempts. With two replicas, only alternate
    # even/odd sweeps have a pair. Equal energies make every swap succeed.
    exchanges = 6 - (1 if gc else 3) + 34 - 1
    assert data["swaps"].sum(axis=(0, 1)).tolist() == [exchanges // 2] * 2
    with pytest.raises(ConditionsError):
        ReplicaExchangeSampler(replace(spec, grandfep_equilibration_steps=625), tmp_path, inline=True)
    with pytest.raises(ValueError, match="GrandFEP"):
        ReplicaExchangeSampler(replace(spec, grandfep_equilibration_steps=None), tmp_path, inline=True)
