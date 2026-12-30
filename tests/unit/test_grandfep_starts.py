"""All-water NPT, per-window masks and retained starts of the GrandFEP protocols."""
import weakref
from types import SimpleNamespace

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import pytest

from cufep.alchemy.schedule import fixed_schedule, run_window
from cufep.rbfe import water_start as ws
from cufep.rbfe.config import RbfeConfig
from cufep.rbfe.leg import STAGES, hybrid_leg_spec
from cufep.rbfe.states import HybridState
from cufep.sampling.worker import LegSpec
from cufep.workflow import WorkflowError, publish_windows, stored_windows


@pytest.mark.parametrize("gc", [False, True])
def test_movers_first_apply_at_exchange_and_only_in_the_complex(gc):
    sampling = ({"gcmc": {"ncmc": {}}} if gc else
                {"water_swap": {"enabled": True}})
    sampling.update(terminal_flip={"enabled": False}, equilibration_ns=1., production_ns=5.)
    cfg = RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"}, "sampling": sampling})
    top = app.Topology()
    chain = top.addChain()
    top.addAtom("C", app.element.carbon, top.addResidue("LIG", chain))
    water = top.addResidue("HOH", chain)
    for name, element in (("O", app.element.oxygen), ("H1", app.element.hydrogen), ("H2", app.element.hydrogen)):
        top.addAtom(name, element, water)
    prep = dict(topology=top, protein=[], positions=np.zeros((4, 3)), box=np.eye(3) * 4)
    hybrid = SimpleNamespace(core=[0], system=SimpleNamespace(getNumParticles=lambda: 4))
    built = SimpleNamespace(barostat="membrane", prep=prep, hybrid=hybrid, ligand_a=[0], xml="system",
                            edge_dir=None, flip=None)
    moves = SimpleNamespace(centre=0, radius_nm=0.85) if gc else None
    args = (cfg, built, moves, "complex", "example", [HybridState(0.).to_dict()], "openmm", 4, 625)
    wet = hybrid_leg_spec(*args, preparing_windows=True)
    assert wet.barostat == "membrane" and wet.has_barostat
    assert wet.grandfep_equilibration_steps is wet.gcmc is wet.relocation is None
    actual = hybrid_leg_spec(*args)
    assert actual.conditions()["integrator"] == "nv"
    assert wet.integrator == "nv"  # unrelated placement and starts precede the restrained NPT
    assert actual.grandfep_equilibration_steps == 250000
    assert actual.has_barostat == (not gc)
    assert actual.conditions()["gcmc_site" if gc else "water_swap_site"]["center_atom_index"] == 0
    built.barostat = "isotropic"
    solvent = hybrid_leg_spec(cfg, built, None, "solvent", *args[4:])
    assert solvent.integrator == "nv"
    assert solvent.has_barostat and solvent.barostat == "isotropic"
    assert solvent.grandfep_equilibration_steps is solvent.gcmc is solvent.relocation is None


def test_worker_restraints_use_the_reference_of_each_window():
    system = mm.System()
    system.addParticle(12.)
    system.addParticle(1.)
    force = mm.CustomExternalForce("x")
    force.addParticle(0, [])
    system.addForce(force)
    ws.add_restraints(system, [0])
    integ = mm.VerletIntegrator(0.004)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    for first in (0.7, 0.5):
        pos = np.array([[first, 0., 0.], [0., 0., 0.]])
        state = HybridState(0.)
        vel = np.full_like(pos, 0.25)
        result = run_window(ctx, integ, {"state": state.to_dict(), "protocol": state.protocol,
                                         "grandfep_reference": True, "stages": [], "candidates": 2,
                                         "config": (pos, np.eye(3) * 2, vel), "equilibration_steps": 0,
                                         "n_samples": 0})
        np.testing.assert_array_equal(result["config"][2], vel)  # no half kick between two leapfrog runs
        ctx.setPositions(pos + 0.1 * np.array([[1., 0., 0.], [0., 7., 0.]]))
        energy = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        assert energy == pytest.approx(first + 0.1 + 0.5 * 1000 * 0.1**2)


def test_common_cell_retains_xy_and_z_and_removes_the_volume_difference():
    boxes = np.array([np.diag([4., 4., 6.]), np.diag([4.008, 4.008, 6.01])])
    cell, masks = ws.common_cell(boxes, 3000, 0.030345, seed=11)
    np.testing.assert_allclose(cell, np.diag([4.004, 4.004, 6.005]) * 0.996)
    np.testing.assert_array_equal(masks, ws.common_cell(boxes, 3000, 0.030345, seed=11)[1])
    ghost = (~masks).sum(axis=1)
    assert 0 < ghost[0] < ghost[1] < 3000
    np.testing.assert_allclose(ghost * 0.030345, np.linalg.det(boxes) - np.linalg.det(cell), atol=0.030345 / 2)
    with pytest.raises(WorkflowError, match="cannot provide"):
        ws.common_cell([np.eye(3) * 4, np.eye(3) * 6], 3000, 0.030345, seed=11)


def _toy():
    # A periodic system of non-interacting single sites is sufficient for testing starts.
    system = mm.System()
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(0.8)
    for _ in range(15):
        system.addParticle(12)
        nb.addParticle(0., 0.3, 0.)
    system.addForce(nb)
    system.addForce(mm.CMMotionRemover())
    atoms = [SimpleNamespace(index=i, element=SimpleNamespace(atomic_number=z)) for i, z in enumerate([6, 1, 7])]
    top = SimpleNamespace(atoms=lambda: iter(atoms), residues=lambda: iter([SimpleNamespace(name="HOH")] * 12))
    built = SimpleNamespace(prep={"topology": top, "protein": [0, 1], "ligand": [2]})
    run = SimpleNamespace(job=SimpleNamespace(inline=True, devices=[None], control=None), device0=None,
                          cfg=SimpleNamespace(sampling=SimpleNamespace(time_per_iteration_ps=2.5)), log=lambda _: None)
    schedule = fixed_schedule(STAGES, {"morph": 1})
    wet = LegSpec("toy", mm.XmlSerializer.serialize(system), [s.to_dict() for s in schedule.states], 15,
                  protocol=HybridState.protocol, backend="openmm", platform="Reference", seed=54)
    pos = np.random.default_rng(77).uniform(0.05, 1.95, (15, 3))
    configs = [(pos, np.eye(3) * side, np.zeros_like(pos)) for side in (2., 2.004)]
    return run, built, wet, schedule, configs


def test_minimisation_alone_requests_work_and_releases_the_single_grant(tmp_path, monkeypatch):
    from cufep.engine.leg import LegRun, leg_context, leg_seeds, starts_from

    toy, _, wet, schedule, configs = _toy()
    run = LegRun(toy.job, toy.cfg, tmp_path, toy.log, wet.seed - 29)
    run.job.inline = False
    run.job.devices = [1]
    run.job.oversubscription = 1
    work, seeds, released, used = [], [], [], []
    run.job.control = SimpleNamespace(request_devices=lambda n, w, **kw: work.append(w) or [0])
    contexts = []

    def context(spec, system, box, positions, velocities, device, *args, **kwargs):
        used.append(device)
        return leg_context(spec, system, box, positions, velocities, None, *args, **kwargs)

    def minimise(ctx, *args):
        contexts.append(weakref.ref(ctx))
        seeds.append(ctx.getIntegrator().getRandomNumberSeed())

    def release(log):
        assert all(c() is None for c in contexts)
        released.append(log)

    monkeypatch.setattr("cufep.engine.leg.leg_context", context)
    monkeypatch.setattr(mm.LocalEnergyMinimizer, "minimize", minimise)
    monkeypatch.setattr("cufep.backends.base.release_runtime_contexts", release)
    starts_from(run, wet, schedule, configs, mm.XmlSerializer.deserialize(wet.system_xml), wet.n_atoms, 100, 0.)
    assert (work[0] > 0, seeds, released) == (True, [leg_seeds(wet.seed)[0]] * len(configs), [run.log])
    assert used == [0] and run.device0 == 0


def test_each_final_window_gets_200_ps_on_a_disposable_npt_system(monkeypatch):
    run, built, wet, schedule, configs = _toy()
    tasks = []

    def capture(ctx, integ, task):
        assert isinstance(integ, mm.LangevinMiddleIntegrator)
        forces = ctx.getSystem().getForces()
        assert any(isinstance(f, mm.MonteCarloBarostat) for f in forces)
        assert not any(isinstance(f, mm.CMMotionRemover) for f in forces)
        force = next(f for f in forces if f.getName() == ws.RESTRAINT)
        assert [force.getParticleParameters(i)[0] for i in range(force.getNumParticles())] == [0, 2]
        tasks.append(task)
        return {"config": task["config"]}

    released = []
    monkeypatch.setattr("cufep.backends.base.release_runtime_contexts", released.append)
    monkeypatch.setattr("cufep.alchemy.schedule.run_window", capture)
    _, n_heavy = ws._restrained_npt(run, built, wet, schedule, configs)
    assert released == [run.log]
    assert n_heavy == 2
    assert [task["state"] for task in tasks] == [s.to_dict() for s in schedule.states]
    assert all(t["grandfep_reference"] and t["equilibration_steps"] == 50000 for t in tasks)
    assert ws.RESTRAINT not in wet.system_xml
    with pytest.raises(WorkflowError, match="every water interacting"):
        ws._restrained_npt(run, built, wet, schedule, [(*c, np.ones(12, dtype=bool)) for c in configs])


@pytest.mark.parametrize("gc", [False, True])
def test_swap_keeps_npt_starts_gc_relaxes_and_restarts_with_its_own_masks(tmp_path, monkeypatch, gc):
    run, built, wet, schedule, configs = _toy()
    monkeypatch.setattr(ws, "_restrained_npt", lambda *args: (configs, 2))
    gcmc = SimpleNamespace(centre=0, radius_nm=0.85, waters=np.arange(3, 15)[:, None], standard_volume_nm3=0.030345,
                           cutoff_nm=0.8, charge=np.zeros(15), sigma=np.full(15, 0.3), epsilon=np.zeros(15),
                           initial_on=lambda: np.ones(12, dtype=bool))
    boxes = []
    contexts, released = [], []
    minimise = mm.LocalEnergyMinimizer.minimize

    def capture(ctx, *args):
        contexts.append(weakref.ref(ctx))
        boxes.append(ctx.getState().getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
        minimise(ctx, *args)

    def release(log):
        assert all(c() is None for c in contexts)
        released.append(log)

    monkeypatch.setattr("cufep.backends.base.release_runtime_contexts", release)
    monkeypatch.setattr(mm.LocalEnergyMinimizer, "minimize", capture)
    if gc:
        gcmc.radius_nm = .999  # fits both NPT cells, but not the compressed cell
        with pytest.raises(WorkflowError, match="smallest height"):
            ws.prepare_starts(run, built, wet, schedule, configs, gcmc)
        assert not boxes
        gcmc.radius_nm = .85
    out, meta = ws.prepare_starts(run, built, wet, schedule, configs, gcmc if gc else None)
    assert (meta["integrator"], meta["backend"]) == ("lfmiddle", wet.backend)
    assert meta["restraints_released"] and meta["npt_active_waters"] == 12
    if gc:
        assert released == [run.log]
        assert len(out[0]) == 4
        assert len(boxes) == 5 * len(out)
        for i, (_, final_cell, v, _) in enumerate(out):
            np.testing.assert_allclose(boxes[i*5:i*5+5], np.linspace(configs[i][1], final_cell, 5))
            assert np.isfinite(v).all() and np.any(v)
        assert not np.array_equal(out[0][2], out[1][2])
        np.testing.assert_allclose(out[0][1], out[1][1])
        assert meta["ghost_waters"][0] < meta["ghost_waters"][1]
        assert [int(c[3].sum()) for c in out] == meta["active_waters"]
    else:
        assert not boxes and out is configs
        assert meta["ghost_waters"] == [0, 0]
    record = {"grandfep_npt": meta, "settings": {}, "states": [s.to_dict() for s in schedule.states]}
    publish_windows(tmp_path, schedule, out, record, leg="complex")
    _, saved, made = stored_windows(tmp_path, "complex", STAGES, {})
    ws.check_starts(saved, made, gc, wet.backend)
    with pytest.raises(WorkflowError, match="backend"):
        ws.check_starts(saved, made, gc, "cupotential")
    old = {k: v for k, v in meta.items() if k != "integrator"}
    for previous in (old, dict(meta, integrator="baoab")):
        with pytest.raises(WorkflowError, match="reschedule"):
            ws.check_starts(saved, {"grandfep_npt": previous}, gc, wet.backend)
    with pytest.raises(WorkflowError, match="reschedule"):
        ws.check_starts(saved, {"grandfep_npt": ["bad record"]}, gc, wet.backend)
    if gc:
        saved[3][1, 2] = not saved[3][1, 2]
    else:
        saved[1][0, 1, 1] *= 1.01
    with pytest.raises(WorkflowError, match="reschedule"):
        ws.check_starts(saved, made, gc, wet.backend)


@pytest.mark.parametrize("gc", [False, True])
@pytest.mark.parametrize("legacy", ["starts", "samples"])
def test_switching_trial_backend_change_refuses_restart_before_writing(tmp_path, gc, legacy):
    from cufep.rbfe.leg import check_leg_reuse, hybrid_settings
    from cufep.sampling.storage import ConditionsError, LegStorage

    sampling = {"gcmc": {"ncmc": {}}} if gc else {"water_swap": {"enabled": True}}
    sampling["terminal_flip"] = {"enabled": False}
    cfg = RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"}, "sampling": sampling})
    current = hybrid_settings(cfg, "complex")
    previous = hybrid_settings(cfg, "complex")
    switch = previous["gcmc"]["ncmc"] if gc else previous["water_swap"]
    switch.pop("trial_backend", None)
    switch["protocol"] = "lfmiddle-blocks-v1"

    leg = tmp_path / "repeat_0" / "complex"
    leg.mkdir(parents=True)
    schedule = fixed_schedule(STAGES, {"morph": 2}, rest2_scale=cfg.sampling.rest2.scale)
    xyz, box = np.zeros((1, 3)), np.eye(3) * 3.2
    configs = [(xyz, box, xyz, np.array([True, False])) if gc else (xyz, box, xyz)] * 3
    # A newer set of starts alone cannot make older samples resumable.
    starts = previous if legacy == "starts" else current
    npt = dict(integrator="lfmiddle", backend="cupotential", ps_per_window=ws.NPT_PS,
               spring_kj_mol_nm2=ws.SPRING_K, box_scale=ws.BOX_SCALE,
               starts_sha256=ws._digest(np.stack(c) for c in zip(*configs, strict=True)))
    record = {"settings": starts, "states": [s.to_dict() for s in schedule.states], "grandfep_npt": npt}
    positions, boxes, velocities, *masks = publish_windows(leg, schedule, configs, record, leg="complex")
    store = LegStorage(leg / "hrex", 3, 3)
    store.check_conditions({"backend": "cupotential", "settings": previous})
    store.append(np.zeros((3, 3)), np.arange(3), np.ones(3))
    store.write_checkpoint(positions, velocities, boxes, np.arange(3), 1, water_on=masks[0] if gc else None)
    store.close()
    before = {p: p.read_bytes() for p in leg.rglob("*") if p.is_file()}
    with pytest.raises(WorkflowError if legacy == "starts" else ConditionsError, match="lfmiddle-blocks-v1"):
        check_leg_reuse(cfg, tmp_path, "complex", 0)
    assert before == {p: p.read_bytes() for p in leg.rglob("*") if p.is_file()}


def test_trial_half_kicks_prevent_first_step_heating_and_reverse_the_oscillator():
    """Two independent responses of a 12 Da oscillator with omega*dt=1.2 and no friction."""
    from test_water_swap import _lf_context, _small, _snapshot

    from cufep.sampling.water_swap import WaterSwapMover

    old, x, box = _small(n=1)
    system = mm.XmlSerializer.clone(old.context.getSystem())
    system.removeForce(system.getNumForces() - 1)  # no barostat
    potential = mm.CustomExternalForce("0.5*12*90000*(x*x+y*y)")
    potential.addParticle(0, [])
    system.addForce(potential)
    x[0] = [1. / 300., 0., 0.]
    path = WaterSwapMover(_lf_context(system, x, box), old.waters, 0, 300., 17, grand=True, friction_per_ps=0.)
    assert isinstance(path.md, mm.LangevinMiddleIntegrator)
    v = np.zeros_like(x)
    v[0, 1] = .8
    path._start(box, x, -v, True)

    def step():
        assert path._shift_trial_velocities(-1.)
        path.md.step(1)
        assert path._shift_trial_velocities(1.)
        return _snapshot(path.trial)[:2]

    y, end = step()
    # Variance of the first half-step velocity, in kT/m. Omitting the
    # initial half kick gives 1.2**2 + .8**2 = 2.08 instead of 1.
    assert np.sum(((y[0] - x[0]) / .004)**2) == pytest.approx(1., abs=1e-12)
    assert np.sum(end[0]**2) == pytest.approx(1 - 1.2**2 / 4, abs=1e-12)
    path.trial.setVelocities(-end)
    returned, reversed_v = step()
    np.testing.assert_allclose(returned[0], x[0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(reversed_v[0], -v[0], rtol=0, atol=1e-12)


def test_switching_integrator_has_the_requested_temperature_and_mass_dependence():
    from cufep.sampling.grandfep import switching_integrator

    system = mm.System()
    masses = np.array([1., 16.])
    xyz = np.zeros((8192, 3))
    for i in range(len(xyz)):
        system.addParticle(float(masses[i % 2]))
    md = switching_integrator(310., 2.1, 72)
    assert isinstance(md, mm.LangevinMiddleIntegrator)
    assert md.getStepSize().value_in_unit(u.femtosecond) == pytest.approx(4.)
    assert md.getConstraintTolerance() == pytest.approx(1e-6)
    assert md.getRandomNumberSeed() == 72
    ctx = mm.Context(system, md, mm.Platform.getPlatformByName("Reference"))
    ctx.setPositions(xyz)
    ctx.setVelocities(xyz)
    md.step(1)
    v = ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
    expected = 8.31446261815324e-3 * 310. * (1. - np.exp(-2 * 2.1 * .004))
    # For each mass the relative standard error of the variance of 12288
    # independent normal components is sqrt(2/12287), about 1.28%.
    measured = masses * np.var(v.reshape(-1, 2, 3), axis=(0, 2))
    np.testing.assert_allclose(measured, expected, rtol=.06)
