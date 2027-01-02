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
from test_water_swap import _lf_context, _small, _snapshot

from cufep.rbfe.config import RbfeConfig
from cufep.sampling.gcmc import GcmcError, ghosts_off
from cufep.sampling.gcncmc import GrandCanonicalMover
from cufep.sampling.worker import LegSpec, water_movers
from cufep.workflow import WorkflowError, gcmc_record, water_moves_of


def _ideal_mover():
    old, x, box = _small(n=16)
    system = mm.XmlSerializer.clone(old.context.getSystem())
    system.removeForce(system.getNumForces() - 1)
    moves = ideal_spec(system, 16, 3, 0.75, 1.5, attempts=1, batch_size=1,
                       centre=0, interval_ps=25.6, ncmc={})
    ctx = _lf_context(system, x, box)
    ctx.setVelocitiesToTemperature(300.0, 15)
    spec = LegSpec("complex", mm.XmlSerializer.serialize(system), [], len(x), gcmc=moves,
                   backend="openmm", platform="Reference", timestep_fs=4., barostat="none", pressure_bar=None)
    return water_movers(spec, ctx)[2]


@pytest.mark.parametrize("barostat", ["isotropic", "membrane", "none"])
def test_trial_context_follows_the_worker_ensemble_and_friction(barostat):
    from unittest.mock import Mock

    from cufep.backends import get_backend
    from cufep.sampling.swap_spec import WaterSwapSpec

    old, x, box = _small()
    system = mm.XmlSerializer.clone(old.context.getSystem())
    system.removeForce(system.getNumForces() - 1)
    system.addForce(mm.CMMotionRemover())
    kwargs = {}
    grand = barostat == "none"
    if grand:
        kwargs["gcmc"] = ideal_spec(system, 4, 3, 0.75, 1.5, attempts=1, batch_size=1,
                                    centre=0, interval_ps=25.6, ncmc={})
    else:
        kwargs["relocation"] = WaterSwapSpec(old.waters, 0, 0.75, 25.6, np.linalg.det(box))
    spec = LegSpec("complex", mm.XmlSerializer.serialize(system), [], len(x), backend="openmm", platform="Reference",
                   pressure_bar=None if grand else 1.4, barostat=barostat, barostat_frequency=30,
                   timestep_fs=4., friction_per_ps=2.1, **kwargs)
    backend = Mock(wraps=get_backend("openmm", platform="Reference"))
    backend.name = "openmm"
    swap, w_steps, gc, c_steps = water_movers(spec, reference_context(system, x, box), backend=backend, device=2)
    path, period = (gc.path, c_steps) if grand else (swap.mover, w_steps)
    backend.prepare_system.assert_called_once_with(path._system, 2)
    backend.make_integrator.assert_called_once()
    backend.make_context.assert_called_once()
    assert backend.make_context.call_args.args[1:] == (path.md, 2)
    assert backend.make_isotropic_barostat.call_count == int(barostat == "isotropic")
    assert backend.make_membrane_barostat.call_count == int(barostat == "membrane")
    assert isinstance(path.md, mm.LangevinMiddleIntegrator)
    assert path.md.getFriction().value_in_unit(u.picosecond**-1) == pytest.approx(2.1)
    assert path.md.getStepSize().value_in_unit(u.femtosecond) == pytest.approx(4.)
    assert path.md.getConstraintTolerance() == pytest.approx(1e-6)
    assert path.md.getRandomNumberSeed() != 0
    assert period * spec.timestep_fs == 25600.
    forces = path.trial.getSystem().getForces()
    assert not any(isinstance(f, mm.CMMotionRemover) for f in forces)
    controls = [f for f in forces if isinstance(f, (mm.MonteCarloBarostat, mm.MonteCarloMembraneBarostat))]
    if grand:
        assert not controls
    else:
        assert len(controls) == 1
        control = controls[0]
        cls = mm.MonteCarloBarostat if barostat == "isotropic" else mm.MonteCarloMembraneBarostat
        assert isinstance(control, cls)
        assert control.getRandomNumberSeed() != 0
        assert control.getDefaultPressure().value_in_unit(u.bar) == pytest.approx(1.4)
        assert control.getFrequency() == spec.barostat_frequency


@pytest.mark.parametrize("grand", [False, True])
@pytest.mark.parametrize("dynamics,reason", [
    ({"timestep_fs": 2, "hmr_mass_amu": 1}, "4 fs"),
    ({"hmr_mass_amu": 1}, "hmr_mass_amu"),
    ({"constraints": "none"}, "constraints"),
])
def test_switching_rejects_unsupported_four_fs_trials(grand, dynamics, reason):
    sampling = {"gcmc": {"ncmc": {}}} if grand else {"water_swap": {"enabled": True}}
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
                                                  "gcmc": {"ncmc": {}}}})
    edge = tmp_path / "edges" / "a~b"
    leg = edge / "repeat_0" / "complex"
    leg.mkdir(parents=True)
    made = equil_made_with(cfg, "complex", False, leg_seed(cfg, 0, "complex"))
    np.savez(leg / "equil.npz", timestep_fs=2., made_with=json.dumps(made))
    infos = {"a~b": {"legs": {"complex": {"barostat": "isotropic"}}}}
    with pytest.raises(WorkflowError, match="4 fs"):
        check_pre_equilibrations(cfg, tmp_path, [("a", "b")], infos, ["complex"])

    (leg / "equil.npz").unlink()
    # A previous pre-equilibration can have lowered the step and asked for a new process
    # before it produced equilibrated coordinates or lambda windows.
    record = fatal_gpu_error_record(leg / "equil.npz")
    record.write_text(json.dumps({"made_with": made, "asked_fs": 4., "timestep_fs": 2.}))
    for prepared in (infos, {"a~b": None}):
        with pytest.raises(WorkflowError, match="4 fs"):
            check_pre_equilibrations(cfg, tmp_path, [("a", "b")], prepared, ["complex"])
    record.write_text(json.dumps({"made_with": {}, "asked_fs": 4., "timestep_fs": 2.}))
    check_pre_equilibrations(cfg, tmp_path, [("a", "b")], infos, ["complex"])

    # The start checkpoint also keeps the lower step if equil.npz needs to be made again.
    fixed_schedule(["morph"], {"morph": 2}, rest2_scale=1.5).save(leg / "schedule.yaml")
    hrex = leg / "hrex"
    hrex.mkdir()
    (hrex / "checkpoint.npz").touch()
    (hrex / "manifest.json").write_text(json.dumps({"parts": [], "attrs": {"conditions": {"timestep_fs": 2.}}}))
    with pytest.raises(WorkflowError, match="Missing restrained GrandFEP window starts"):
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
        patch.setattr(mover.path, "_protocol_work", failed_step)
        assert mover._proposal(x, np.zeros_like(x), box, water, True, full_box=True) is None

    apply = mover.trial_switch.apply

    def check_and_apply(mask):
        # The Reference platform tolerates stale NaNs at this point. CUDA does not.
        assert np.isfinite(_snapshot(trial)[0]).all()
        changed = apply(mask)
        assert changed > 0
        return changed

    monkeypatch.setattr(mover.trial_switch, "apply", check_and_apply)
    assert mover._proposal(x, np.zeros_like(x), box, water + 1, True, full_box=True) is not None
    np.testing.assert_array_equal(mover.on, before)
    np.testing.assert_array_equal(_snapshot(mover.context)[0], x)


class _Draws:
    """Force the selected direction. Keep insertion orientations and positions stochastic."""

    def __init__(self, insert, whole, seed=42):
        self.draws = iter([0.9 if whole else 0., 0.2, 0.] if insert and not whole else [0.9 if whole else 0., 0.])
        self.insert = insert
        self.rng = np.random.default_rng(seed)

    def random(self, size=None):
        return next(self.draws) if size is None else self.rng.random(size)

    def integers(self, high):
        return int(self.insert)

    def choice(self, values):
        return values[-1]

    def normal(self, size):
        return self.rng.normal(size=size)


@pytest.mark.parametrize("whole", [True, False])
def test_gc_detailed_balance_and_transferred_velocities(monkeypatch, whole):
    mover = _ideal_mover()
    x, _, box, *_ = _snapshot(mover.context)
    # Rigid translations survive projection even when the inserted molecule is rotated.
    velocity = np.arange(len(x) * 3, dtype=float).reshape(-1, 3) / 100.
    velocity[mover.waters] = velocity[mover.waters[:, :1]]
    mover.context.setVelocities(velocity)
    propagated = velocity + 1.
    v_trial = []

    def propagate():
        v_trial.append(_snapshot(mover.path.trial)[1])
        mover.path.trial.setVelocities(propagated)
        return 3160, 0.

    monkeypatch.setattr(mover.path, "_protocol_work", propagate)
    mean = (np.linalg.det(box) / mover.spec.standard_volume_nm3 if whole else np.exp(mover.spec.adams))

    def move(insert):
        mover.rng = _Draws(insert, whole, 42 + len(v_trial))
        trial = mover.attempt(None)["trial"]
        assert trial[1] == 1 and trial[6] == int(whole)
        return trial[3]

    for n in range(9):
        v0 = _snapshot(mover.context)[1]
        forward = move(True)
        chosen = mover.waters[-1 - n]
        np.testing.assert_array_equal(v_trial[-1][0], -v0[0])
        np.testing.assert_array_equal(v_trial[-1][chosen], -v0[mover.waters[0]])
        live = _snapshot(mover.context)[1]
        np.testing.assert_array_equal(live[chosen], propagated[mover.waters[0]])
        np.testing.assert_array_equal(live[0], propagated[0])
        reverse = move(False)
        assert forward / reverse == pytest.approx(mean / (n+1))
        move(True)


def test_no_ghost_message_describes_the_common_cell():
    mover = _ideal_mover()
    mover.set_on(np.ones(len(mover.waters), dtype=bool))
    mover.rng = _Draws(True, True)
    with pytest.raises(GcmcError, match="common-cell") as error:
        mover.attempt(None)
    assert "ghost_waters" not in str(error.value)


def test_ideal_gc_trials_rejected_moves_and_ghost_masks(monkeypatch):
    mover = _ideal_mover()
    monkeypatch.setattr(mover.path, "_protocol_work", lambda: (3160, 0.))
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


def test_gc_uses_the_fixed_sphere_for_the_cell_check():
    import openmm.app as app

    mover, x, box = _small()
    top = app.Topology()
    chain = top.addChain()
    top.addAtom("C", app.element.carbon, top.addResidue("LIG", chain))
    for _ in mover.waters:
        residue = top.addResidue("HOH", chain)
        for name, element in (("O", app.element.oxygen), ("H1", app.element.hydrogen), ("H2", app.element.hydrogen)):
            top.addAtom(name, element, residue)
    args = mover.context.getSystem(), top, x, box, [0], None
    spec = spec_of(*args, radius_margin_nm=1.5, ncmc_radius_nm=0.85)
    assert spec.radius_nm == 0.85 and not len(spec.ghosts)
    with pytest.raises(GcmcError, match="radius 1.01"):
        spec_of(*args, radius_margin_nm=0.3, ncmc_radius_nm=1.01)


@pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields")
def test_relative_switching_trial_obeys_the_current_hybrid_state(monkeypatch):
    from conftest import build_hybrid_edge
    from test_rbfe_gcmc import _hybrid, _spec

    from cufep.rbfe.states import HybridState
    from cufep.sampling.states import set_state

    edge = build_hybrid_edge(with_topologies=True)
    hybrid, top = _hybrid(edge, rest2=True)
    spec = _spec(edge, hybrid, top)
    spec.batch_size = spec.attempts = 1
    spec.ncmc = {}
    spec.centre = int(spec.ligand_heavy[0])
    ghosts_off(hybrid.system, spec.waters[spec.ghosts].ravel())
    x, box = hybrid.positions, edge[-2]
    ctx = reference_context(hybrid.system, x, box)
    mover = GrandCanonicalMover(spec, ctx, 14, mm.XmlSerializer.serialize(hybrid.system), 4.)
    monkeypatch.setattr(mover.path, "_protocol_work", lambda: (3160, 0.))
    for lam in (0.0, 0.51, 1.0):
        set_state(ctx, HybridState(lam, rest2_scale=1.3))
        selected = np.flatnonzero(mover.on)[0]
        y, _, proposed, work, _ = mover._proposal(x, np.zeros_like(x), box, selected, False, full_box=True)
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
    # Both current backends use the same velocity convention. Historical
    # BAOAB runs keep their own protocol even with identical input YAML.
    settings = hybrid_settings(new, "complex")
    old = water_moves_of({"settings": settings, "integrator": "baoab"})
    current = water_moves_of({"settings": settings, "integrator": "nv"})
    assert water_moves_differ(old, current)
    assert current == water_moves_of({"settings": settings, "integrator": "stock"})
    assert current == water_moves_of({"settings": settings})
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
    switch["radius_nm"] = 0.7
    shorter = RbfeConfig.model_validate({**base, "sampling": sampling})
    with pytest.raises(WorkflowError, match="reschedule"):
        check_windows_settings({"settings": hybrid_settings(new, "complex")},
                               hybrid_settings(shorter, "complex"), tmp_path)
    switch["switching_timestep_fs"] = 3
    with pytest.raises(ValidationError, match="switching_timestep_fs"):
        RbfeConfig.model_validate({**base, "sampling": sampling})


@pytest.mark.parametrize("grand", [False, True])
def test_trial_records_follow_each_hybrid_state_through_a_restart(tmp_path, grand):
    import openmm.app as app

    from cufep.engine.protocol import HYBRID
    from cufep.rbfe.states import HybridState
    from cufep.sampling.hrex import ReplicaExchangeSampler
    from cufep.sampling.storage import read_samples
    from cufep.sampling.swap_spec import WaterSwapSpec, trial_summary
    from cufep.sampling.trajectory import TrajectorySpec, export_trajectory

    old, x, box = _small(n=8)
    system = mm.XmlSerializer.clone(old.context.getSystem())
    system.removeForce(system.getNumForces() - 1)
    for name, value in HybridState(0.).as_parameters().items():
        system.getForce(0).addGlobalParameter(name, value)
    top = app.Topology()
    chain = top.addChain()
    top.addAtom("C", app.element.carbon, top.addResidue("LIG", chain))
    for _ in old.waters:
        residue = top.addResidue("HOH", chain)
        for name, element in (("O", app.element.oxygen), ("H1", app.element.hydrogen), ("H2", app.element.hydrogen)):
            top.addAtom(name, element, residue)
    moves = swap = None
    if grand:
        moves = ideal_spec(system, len(old.waters), 3, 0.85, 1.5, attempts=1, batch_size=1, interval_ps=25.6,
                           centre=0, ncmc={}, ghosts=np.arange(4))
    else:
        swap = WaterSwapSpec(old.waters, 0, 0.85, 25.6, float(np.linalg.det(box)))
    del old
    states = [HybridState(lam).to_dict() for lam in (0., 1.)]
    spec = LegSpec("complex", mm.XmlSerializer.serialize(system), states, len(x), protocol=HYBRID,
                   backend="openmm", platform="Reference", pressure_bar=None if grand else 1.,
                   barostat="none" if grand else "membrane", barostat_frequency=200, timestep_fs=4.,
                   steps_per_iteration=200, seed=51, gcmc=moves, relocation=swap, grandfep_equilibration_steps=400,
                   trajectory=TrajectorySpec.from_topology(2, top, moves))
    masks = None
    for restore in (False, True):
        log = []
        with ReplicaExchangeSampler(spec, tmp_path / "hrex", inline=True, log=log.append) as sampler:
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
        engine = "openmm NCMC GCNCMC" if grand else "openmm NCMC Water-Swap"
        assert any("openmm/Reference" in line and engine in line for line in log)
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
    assert trials.shape == (4, 2, 1, 8) and np.isnan(trials[1::2]).all()
    used = trials[::2, :, 0]
    assert np.isin(used[..., :2], (0, 1)).all()
    assert ((used[..., 3] >= 0) & (used[..., 3] <= 1)).all()
    counts = samples["gcmc" if grand else "relocations"][::2]
    np.testing.assert_array_equal(used[..., 0], counts[..., 0])
    np.testing.assert_array_equal(used[..., 1], counts[..., 1] + counts[..., 3])
    np.testing.assert_array_equal(used[1, :, 4], trial_summary(samples, 2)["waters_in_the_sphere"])
    np.testing.assert_array_equal(used[1, :, 5], trial_summary(samples, 2)["switching_steps"])
    np.testing.assert_array_equal(used[0, :, 5], trial_summary(samples, 2)["switching_steps_before_production"])
    if grand:
        np.testing.assert_array_equal(used[..., 4], counts[..., 4])
