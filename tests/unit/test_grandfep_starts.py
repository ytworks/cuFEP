"""All-water NPT, per-window masks and retained starts of the GrandFEP protocols."""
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
    assert actual.grandfep_equilibration_steps == 250000
    assert actual.has_barostat == (not gc)
    assert actual.conditions()["gcmc_site" if gc else "water_swap_site"]["center_atom_index"] == 0
    built.barostat = "isotropic"
    solvent = hybrid_leg_spec(cfg, built, None, "solvent", *args[4:])
    assert solvent.has_barostat and solvent.barostat == "isotropic"
    assert solvent.grandfep_equilibration_steps is solvent.gcmc is solvent.relocation is None


def test_worker_restraints_use_the_reference_of_each_window():
    system = mm.System()
    system.addParticle(12.)
    system.addParticle(1.)
    ws.add_restraints(system, [0])
    integ = mm.VerletIntegrator(0.004)
    ctx = mm.Context(system, integ, mm.Platform.getPlatformByName("Reference"))
    for first in (0.7, 0.5):
        pos = np.array([[first, 0., 0.], [0., 0., 0.]])
        state = HybridState(0.)
        run_window(ctx, integ, {"state": state.to_dict(), "protocol": state.protocol, "grandfep_reference": True,
                                "stages": [], "candidates": 2, "config": (pos, np.eye(3) * 2, np.zeros_like(pos)),
                                "equilibration_steps": 0, "n_samples": 0})
        ctx.setPositions(pos + 0.1 * np.array([[1., 0., 0.], [0., 7., 0.]]))
        energy = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        assert energy == pytest.approx(0.5 * 1000 * 0.1**2)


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


def test_each_final_window_gets_200_ps_on_a_disposable_npt_system(monkeypatch):
    run, built, wet, schedule, configs = _toy()
    tasks = []

    def capture(ctx, integ, task):
        forces = ctx.getSystem().getForces()
        assert any(isinstance(f, mm.MonteCarloBarostat) for f in forces)
        assert not any(isinstance(f, mm.CMMotionRemover) for f in forces)
        force = next(f for f in forces if f.getName() == ws.RESTRAINT)
        assert [force.getParticleParameters(i)[0] for i in range(force.getNumParticles())] == [0, 2]
        tasks.append(task)
        return {"config": task["config"]}

    monkeypatch.setattr("cufep.alchemy.schedule.run_window", capture)
    _, n_heavy = ws._restrained_npt(run, built, wet, schedule, configs)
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
    minimise = mm.LocalEnergyMinimizer.minimize

    def capture(ctx, *args):
        boxes.append(ctx.getState().getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
        minimise(ctx, *args)

    monkeypatch.setattr(mm.LocalEnergyMinimizer, "minimize", capture)
    if gc:
        gcmc.radius_nm = .999  # fits both NPT cells, but not the compressed cell
        with pytest.raises(WorkflowError, match="smallest height"):
            ws.prepare_starts(run, built, wet, schedule, configs, gcmc)
        assert not boxes
        gcmc.radius_nm = .85
    out, meta = ws.prepare_starts(run, built, wet, schedule, configs, gcmc if gc else None)
    assert meta["restraints_released"] and meta["npt_active_waters"] == 12
    if gc:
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
    ws.check_starts(saved, made, gc)
    if gc:
        saved[3][1, 2] = not saved[3][1, 2]
    else:
        saved[1][0, 1, 1] *= 1.01
    with pytest.raises(WorkflowError, match="reschedule"):
        ws.check_starts(saved, made, gc)
