"""Grand canonical switching proposals and the conditions of their samples."""
from __future__ import annotations

import json

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest
from conftest import reference_context
from pydantic import ValidationError
from test_gcmc import ideal_spec, spec_of
from test_water_swap import _small, _snapshot

from cufep.alchemy.factory import make_alchemical_system
from cufep.rbfe.config import RbfeConfig
from cufep.sampling.gcmc import ghosts_off
from cufep.sampling.gcncmc import GrandCanonicalMover
from cufep.sampling.worker import LegSpec, water_movers
from cufep.workflow import WorkflowError, gcmc_record, water_moves_of


def _ideal_mover():
    old, x, box = _small(n=16)
    system = mm.XmlSerializer.clone(old.context.getSystem())
    system.removeForce(system.getNumForces() - 1)
    moves = ideal_spec(system, 16, 3, 0.75, 1.5, attempts=1, batch_size=1,
                       ncmc={"stages": 2, "steps_per_stage": 2})
    ctx = reference_context(system, x, box)
    ctx.setVelocitiesToTemperature(300.0, 15)
    spec = LegSpec("complex", mm.XmlSerializer.serialize(system), [], len(x), gcmc=moves,
                   backend="openmm", timestep_fs=2.0)
    return water_movers(spec, ctx)[2]


@pytest.mark.parametrize("grand", [False, True])
@pytest.mark.parametrize("live", [2, 4])
@pytest.mark.parametrize("step", [None, 1, 2, 4])
def test_private_step_preserves_trial_duration_and_production_interval(grand, live, step):
    from cufep.rbfe.config import NcmcConfig
    from cufep.sampling.swap_spec import WaterSwapSpec

    old, x, box = _small()
    system = mm.XmlSerializer.clone(old.context.getSystem())
    system.removeForce(system.getNumForces() - 1)
    settings = NcmcConfig(switching_timestep_fs=step).model_dump()
    kwargs = {}
    if grand:
        kwargs["gcmc"] = ideal_spec(system, 4, 3, 0.75, 1.5, attempts=1, batch_size=1,
                                     interval_ps=25.6, ncmc=settings)
    else:
        kwargs["relocation"] = WaterSwapSpec(old.waters, 0, 0.75, 25.6, np.linalg.det(box), **settings)
    spec = LegSpec("complex", mm.XmlSerializer.serialize(system), [], len(x), backend="openmm",
                   timestep_fs=live, **kwargs)
    if step is not None and step > live:
        with pytest.raises(ValueError, match="switching_timestep_fs"):
            water_movers(spec, reference_context(system, x, box))
        return
    swap, w_steps, gc, c_steps = water_movers(spec, reference_context(system, x, box))
    path, period = (gc.path, c_steps) if grand else (swap.mover, w_steps)
    dt = path.md.getStepSize().value_in_unit(u.femtosecond)
    assert dt == pytest.approx(step or live)
    assert dt * path.steps_per_stage * path.stages == pytest.approx(12800.)
    assert period * spec.timestep_fs == 25600.


@pytest.mark.parametrize("grand", [False, True])
@pytest.mark.parametrize("step,dynamics,reason", [
    (4, {"timestep_fs": 2, "hmr_mass_amu": 1}, "switching_timestep_fs"),
    (4, {"hmr_mass_amu": 1}, "hmr_mass_amu"),
    (None, {"constraints": "none"}, "constraints"),
])
def test_switching_rejects_unsupported_four_fs_trials(grand, step, dynamics, reason):
    trial = {"switching_timestep_fs": step}
    sampling = {"gcmc": {"ncmc": trial}} if grand else {"water_swap": {"enabled": True, **trial}}
    with pytest.raises(ValidationError, match=reason):
        RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"}, "dynamics": dynamics,
                                   "sampling": sampling})


def test_explicit_switch_cannot_override_lowered_step_on_restart(tmp_path):
    from cufep.alchemy.schedule import fixed_schedule
    from cufep.rbfe.leg import check_leg_reuse
    from cufep.rbfe.run import check_pre_equilibrations
    from cufep.workflow import equil_made_with, fatal_gpu_error_record, leg_seed

    cfg = RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"},
                                     "sampling": {"terminal_flip": {"enabled": False},
                                                  "gcmc": {"ncmc": {"switching_timestep_fs": 4}}}})
    edge = tmp_path / "edges" / "a~b"
    leg = edge / "repeat_0" / "complex"
    leg.mkdir(parents=True)
    made = equil_made_with(cfg, "complex", False, leg_seed(cfg, 0, "complex"))
    np.savez(leg / "equil.npz", timestep_fs=2., made_with=json.dumps(made))
    infos = {"a~b": {"legs": {"complex": {"barostat": "isotropic"}}}}
    with pytest.raises(WorkflowError, match="switching_timestep_fs"):
        check_pre_equilibrations(cfg, tmp_path, [("a", "b")], infos, ["complex"])

    (leg / "equil.npz").unlink()
    # A previous pre-equilibration can have lowered the step and asked for a new process
    # before it produced equilibrated coordinates or lambda windows.
    record = fatal_gpu_error_record(leg / "equil.npz")
    record.write_text(json.dumps({"made_with": made, "asked_fs": 4., "timestep_fs": 2.}))
    for prepared in (infos, {"a~b": None}):
        with pytest.raises(WorkflowError, match="switching_timestep_fs"):
            check_pre_equilibrations(cfg, tmp_path, [("a", "b")], prepared, ["complex"])
    record.write_text(json.dumps({"made_with": {}, "asked_fs": 4., "timestep_fs": 2.}))
    check_pre_equilibrations(cfg, tmp_path, [("a", "b")], infos, ["complex"])

    # The start checkpoint also keeps the lower step if equil.npz needs to be made again.
    fixed_schedule(["morph"], {"morph": 2}, rest2_scale=1.5).save(leg / "schedule.yaml")
    hrex = leg / "hrex"
    hrex.mkdir()
    (hrex / "checkpoint.npz").touch()
    (hrex / "manifest.json").write_text(json.dumps({"parts": [], "attrs": {"conditions": {"timestep_fs": 2.}}}))
    with pytest.raises(WorkflowError, match="switching_timestep_fs"):
        check_leg_reuse(cfg, edge, "complex", 0)


def test_gcncmc_replaces_failed_trial_positions_before_updating_ghosts(monkeypatch):
    """CUDA can check positions while updating nonbonded parameters for the next proposal."""
    mover = _ideal_mover()
    trial = mover.path.trial
    x, _, box, *_ = _snapshot(mover.context)
    active = mover.on
    active[0] = True  # swap a live water out of the switching slot on each insertion
    mover.set_on(active)
    water = int(np.flatnonzero(~mover.on)[0])
    before = mover.on.copy()

    def failed_step():
        trial.setPositions(np.full_like(x, np.nan))
        return 1, np.nan

    with monkeypatch.context() as patch:
        patch.setattr(mover.path, "_propagate", failed_step)
        assert mover._proposal(x, box, water, True) is None

    apply = mover.trial_switch.apply

    def check_and_apply(mask):
        # The Reference platform tolerates stale NaNs at this point. CUDA does not.
        assert np.isfinite(_snapshot(trial)[0]).all()
        changed = apply(mask)
        assert changed > 0
        return changed

    monkeypatch.setattr(mover.trial_switch, "apply", check_and_apply)
    assert mover._proposal(x, box, water + 1, True) is not None
    np.testing.assert_array_equal(mover.on, before)
    np.testing.assert_array_equal(_snapshot(mover.context)[0], x)


def test_gcncmc_ideal_gas_has_the_adams_occupancy():
    """The switched path must sample the same Poisson law as an instantaneous move."""
    mover = _ideal_mover()
    counts = [mover.attempt(None)["waters_in_the_sphere"] for _ in range(4200)][200:]
    expected = np.exp(mover.spec.adams)
    # Six streams of 4,000 observations on Reference gave SDs of 0.09 and
    # 0.13 for mean and variance. Allow about three times the measured scatter.
    assert np.mean(counts) == pytest.approx(expected, abs=0.27)
    assert np.var(counts) == pytest.approx(expected, abs=0.40)


def test_insertion_and_reverse_deletion_have_opposite_work():
    from cufep.sampling.water_swap import endpoint_difference

    old, x, box = _small(n=1, interactions=True)
    system = mm.XmlSerializer.clone(old.context.getSystem())
    system.removeForce(system.getNumForces() - 1)
    spec = ideal_spec(system, 1, 3, 0.75, 1.5, attempts=1, batch_size=1,
                      ncmc={"stages": 8, "steps_per_stage": 4})
    ghosts_off(system, spec.waters.ravel())
    x[1:] += np.array([1.45, 1.0, 1.0]) - x[1]
    ctx = reference_context(system, x, box)
    mover = GrandCanonicalMover(spec, ctx, 1, mm.XmlSerializer.serialize(system), 2.0)
    path = mover.path

    def trial(start, velocity, insert):
        path._start(box, start, spec.radius_nm, insert)
        path.trial.setVelocities(velocity)
        _, kinetic = path._propagate()
        end, v = _snapshot(path.trial)[:2]
        work = kinetic + endpoint_difference(ctx, start, end, switch=mover.switch, proposed=np.array([insert]))
        mover.set_on(np.array([insert]))
        ctx.setPositions(end)
        return end, v, work

    y, velocity, forward = trial(x, np.zeros_like(x), True)
    z, _, reverse = trial(y, -velocity, False)
    assert abs(forward) > 1e-4
    assert reverse == pytest.approx(-forward, abs=2e-7)
    np.testing.assert_allclose(z, x, atol=1e-6)


def test_ideal_gc_trials_rejected_moves_and_ghost_masks():
    mover = _ideal_mover()
    assert isinstance(mover, GrandCanonicalMover)
    accepted = set()
    for _ in range(60):
        x, v, _, _, step = _snapshot(mover.context)
        on = mover.on
        report = mover.attempt(None)
        y, w, _, _, end = _snapshot(mover.context)
        assert end == step
        assert report["insertions_attempted"] + report["deletions_attempted"] == 1
        delta = report["insertions_accepted"] - report["deletions_accepted"]
        accepted.add(delta)
        assert sum(mover.on) == sum(on) + delta
        np.testing.assert_array_equal(mover.switch.on, mover.on)
        if delta == 0:
            np.testing.assert_array_equal(y, x)
            np.testing.assert_array_equal(w, v)
    assert accepted == {-1, 0, 1}


def test_real_water_endpoints_include_the_live_dispersion_correction(dipeptides_in_water):
    source, top, x, box, ligand, _ = dipeptides_in_water
    system = mm.XmlSerializer.clone(source)
    spec = spec_of(system, top, x, box, ligand, 3)
    spec.batch_size = spec.attempts = 1
    spec.ncmc = {"stages": 4, "steps_per_stage": 2}
    ghosts_off(system, spec.waters[spec.ghosts].ravel())
    live = make_alchemical_system(system, ligand, rest2=True).system
    ctx = reference_context(live, x, box)
    mover = GrandCanonicalMover(spec, ctx, 2, mm.XmlSerializer.serialize(live), 2.0)
    old = mover.on
    selected = mover.in_sphere(x, box)[-1]
    before = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    kin = []
    energy = mover.path._energy

    def kinetic():
        kin.append(energy())
        return kin[-1]

    mover.path._energy = kinetic
    y, proposed, work, _ = mover._proposal(x, box, selected, False)
    np.testing.assert_array_equal(_snapshot(ctx)[0], x)
    np.testing.assert_array_equal(mover.switch.on, old)
    mover.set_on(proposed)
    ctx.setPositions(y)
    after = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    assert work == pytest.approx(after - before + kin[1] - kin[0], abs=1e-7)


@pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields")
def test_relative_switching_trial_obeys_the_current_hybrid_state():
    from conftest import build_hybrid_edge
    from test_rbfe_gcmc import _hybrid, _spec

    from cufep.rbfe.states import HybridState
    from cufep.sampling.states import set_state

    edge = build_hybrid_edge(with_topologies=True)
    hybrid, top = _hybrid(edge, rest2=True)
    spec = _spec(edge, hybrid, top)
    spec.batch_size = spec.attempts = 1
    spec.ncmc = {"stages": 4, "steps_per_stage": 2}
    ghosts_off(hybrid.system, spec.waters[spec.ghosts].ravel())
    x, box = hybrid.positions, edge[-2]
    ctx = reference_context(hybrid.system, x, box)
    mover = GrandCanonicalMover(spec, ctx, 14, mm.XmlSerializer.serialize(hybrid.system), 2.0)
    for lam in (0.0, 0.51, 1.0):
        set_state(ctx, HybridState(lam, rest2_scale=1.3))
        selected = mover.in_sphere(x, box)[0]
        y, proposed, work, _ = mover._proposal(x, box, selected, False)
        assert not proposed[selected] and np.isfinite(work) and mover.on[selected]
        for key, val in ctx.getParameters().items():
            assert mover.path.trial.getParameter(key) == val
        np.testing.assert_array_equal(_snapshot(ctx)[0], x)
        assert np.isfinite(y).all()


def test_switching_protocol_is_distinct_on_resume_and_across_repeats():
    from cufep.benchmarks.configs import merged, settings_differences
    from cufep.sampling.storage import conditions_differences
    from cufep.workflow import water_moves_differ

    plain = RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"}})
    data = merged(plain.model_dump(), {"sampling": {"gcmc": {"ncmc": {}}}})
    switched = RbfeConfig.model_validate(data)
    a, b = [{"settings": {"gcmc": gcmc_record(cfg)}} for cfg in (plain, switched)]
    assert b["settings"]["gcmc"]["attempts"] == 1
    assert conditions_differences({}, b) and conditions_differences(a, b)
    assert water_moves_differ(water_moves_of(a), water_moves_of(b))
    assert settings_differences({}, {"sampling": {"gcmc": {"ncmc": {}}}})
    assert settings_differences({"sampling": {"gcmc": {"ncmc": None}}}, {})


@pytest.mark.parametrize("swap", [False, True])
def test_switching_protocol_is_specific_to_compatible_complex_starts(tmp_path, swap):
    from cufep.benchmarks.configs import merged
    from cufep.rbfe.leg import hybrid_settings
    from cufep.workflow import check_windows_settings, water_moves_differ

    base = {"system": {"protein": "p", "ligands": "l"}, "membrane": {"enabled": True}}
    sampling = {"water_swap": {"enabled": True}} if swap else {"gcmc": {"ncmc": {}}}
    ordinary = RbfeConfig.model_validate({**base, "sampling": {"gcmc": {"enabled": not swap}}})
    new = RbfeConfig.model_validate({**base, "sampling": sampling})
    assert new == RbfeConfig.model_validate(merged(RbfeConfig.model_validate(base).model_dump(),
                                                 {"sampling": sampling}))
    assert new == RbfeConfig.model_validate(new.model_dump(mode="json"))
    assert hybrid_settings(new, "solvent") == hybrid_settings(ordinary, "solvent")
    for a, b in ((new, ordinary), (ordinary, new)):
        one, two = ({"settings": hybrid_settings(cfg, "complex")} for cfg in (a, b))
        assert water_moves_differ(water_moves_of(one), water_moves_of(two))
        with pytest.raises(WorkflowError, match="reschedule"):
            check_windows_settings(one, two["settings"], tmp_path)
    with pytest.raises(WorkflowError, match="reschedule"):
        check_windows_settings({}, hybrid_settings(new, "complex"), tmp_path)
    with pytest.raises(ValidationError, match="tip3p"):
        RbfeConfig.model_validate({**base, "sampling": sampling, "forcefield": {"water": "amber14/opc.xml"}})
    invalid = {"enabled": True} if swap else {"ncmc": {}, "attempts": 2500}
    with pytest.raises(ValidationError, match="gcmc"):
        RbfeConfig.model_validate({**base, "sampling": {**sampling, "gcmc": invalid}})
    switch = sampling["water_swap"] if swap else sampling["gcmc"]["ncmc"]
    switch["switching_timestep_fs"] = 1
    shorter = RbfeConfig.model_validate({**base, "sampling": sampling})
    with pytest.raises(WorkflowError, match="reschedule"):
        check_windows_settings({"settings": hybrid_settings(new, "complex")},
                               hybrid_settings(shorter, "complex"), tmp_path)
    switch["switching_timestep_fs"] = 3
    with pytest.raises(ValidationError, match="switching_timestep_fs"):
        RbfeConfig.model_validate({**base, "sampling": sampling})


@pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields")
@pytest.mark.parametrize("grand", [False, True])
def test_trial_records_follow_each_hybrid_state_through_a_restart(tmp_path, grand):
    import openmm.app as app
    from conftest import build_hybrid_edge
    from test_rbfe_gcmc import _hybrid, _spec

    from cufep.engine.protocol import HYBRID
    from cufep.rbfe.states import HybridState
    from cufep.sampling.gcmc import hybrid_lj_force
    from cufep.sampling.hrex import ReplicaExchangeSampler
    from cufep.sampling.storage import read_samples
    from cufep.sampling.swap_spec import WaterSwapSpec, trial_summary
    from cufep.sampling.trajectory import TrajectorySpec, export_trajectory

    edge = build_hybrid_edge(with_topologies=True)
    hybrid, top = _hybrid(edge, rest2=True)
    x, box = hybrid.positions, edge[-2]
    hybrid_lj_force(hybrid.system)[0].setUseLongRangeCorrection(True)
    moves = _spec(edge, hybrid, top)
    moves.interval_ps = 0.016
    switch = {"stages": 2, "steps_per_stage": 2}
    swap = None
    if grand:
        moves.attempts = moves.batch_size = 1
        moves.ncmc = switch
        ghosts_off(hybrid.system, moves.waters[moves.ghosts].ravel())
    else:
        swap = WaterSwapSpec(moves.waters, int(moves.ligand_heavy[0]), moves.radius_nm,
                              moves.interval_ps, float(np.linalg.det(box)), **switch)
    states = [HybridState(lam).to_dict() for lam in (0., 1.)]
    spec = LegSpec("complex", mm.XmlSerializer.serialize(hybrid.system), states, len(x), protocol=HYBRID,
                   backend="openmm", platform="Reference", pressure_bar=None if grand else 1.,
                   barostat="none" if grand else "membrane", barostat_frequency=2, timestep_fs=2.,
                   steps_per_iteration=4, seed=51, gcmc=moves if grand else None, relocation=swap,
                   trajectory=TrajectorySpec.from_topology(2, top, moves if grand else None, hybrid.bonds))
    masks = None
    for restore in (False, True):
        with ReplicaExchangeSampler(spec, tmp_path / "hrex", inline=True, log=lambda _: None) as sampler:
            if restore:
                assert sampler.restore()
                assert sampler.iteration == 2
                if grand:
                    np.testing.assert_array_equal(sampler.arrays.won[sampler.cur], masks)
            else:
                sampler.initialize(x, box)
                sampler.storage.set_plan(2, 4)
            sampler.run(2, record_stride=1, checkpoint_stride=2)
            if grand and not restore:
                masks = sampler.arrays.won[sampler.cur].copy()
    samples = read_samples(tmp_path / "hrex")
    out = tmp_path / "windows"
    assert export_trajectory(tmp_path, out) == (2, 2)
    assert app.PDBxFile(str(out / "topology.cif")).topology.getNumAtoms() == len(x)
    for state in range(len(states)):
        frame, second = map(json.loads, (out / f"window_{state:03d}.jsonl").read_text().splitlines())
        assert frame["equilibration"] and not second["equilibration"]
        replica = frame["replica"]
        assert samples["states"][1, replica] == state
        expected = moves.waters[masks[replica] < 0.5].tolist() if grand else []
        assert frame["ghost_water_atoms"] == expected
    trials = samples["ncmc"]
    assert trials.shape == (4, 2, 1, 6) and np.isnan(trials[::2]).all()
    used = trials[1::2, :, 0]
    assert np.isin(used[..., :2], (0, 1)).all()
    assert ((used[..., 3] >= 0) & (used[..., 3] <= 1)).all()
    counts = samples["gcmc" if grand else "relocations"][1::2]
    np.testing.assert_array_equal(used[..., 0], counts[..., 0])
    np.testing.assert_array_equal(used[..., 1], counts[..., 1] + counts[..., 3])
    np.testing.assert_array_equal(used[1, :, 4], trial_summary(samples, 2)["waters_in_the_sphere"])
    np.testing.assert_array_equal(used[1, :, 5], trial_summary(samples, 2)["switching_steps"])
    np.testing.assert_array_equal(used[0, :, 5], trial_summary(samples, 2)["switching_steps_before_production"])
    if grand:
        np.testing.assert_array_equal(used[..., 4], counts[..., 4])
