"""The BAR optimizer sees pre-exchange energies and inherits post-exchange window starts."""
import json
from types import SimpleNamespace

import numpy as np
import openmm as mm
import openmm.app as app
import pytest

from cufep.alchemy import bar_placement
from cufep.alchemy.schedule import Schedule
from cufep.engine.leg import LegRun
from cufep.engine.protocol import HYBRID
from cufep.rbfe import bar_sampling, leg
from cufep.rbfe.bar_sampling import sample_bar_round
from cufep.rbfe.config import RbfeConfig
from cufep.rbfe.states import HybridState, hybrid_states_from_lambdas
from cufep.sampling.hrex import ReplicaExchangeSampler, keep_failure
from cufep.sampling.states import R_GAS
from cufep.sampling.worker import LegSpec
from cufep.workflow import WorkflowError, equil_made_with, leg_seed, md_work


def test_bar_round_preserves_worker_failure_and_requests_its_own_md_length(tmp_path, monkeypatch):
    requests = []
    control = SimpleNamespace(request_devices=lambda n, work: requests.append(work))
    job = SimpleNamespace(devices=[None], inline=True, control=control, oversubscription=1)
    cfg = RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"}})
    run = LegRun(job, cfg, tmp_path, lambda _: None, 73)
    states = hybrid_states_from_lambdas([0., 1.], 1.)
    spec = LegSpec("edge", "system", [s.to_dict() for s in states], 1, protocol=HYBRID)
    configs = [(np.ones((1, 3)), 3. * np.eye(3), np.zeros((1, 3)))] * 2

    def fail(sampler, *args, **kwargs):
        keep_failure(sampler.failures_dir, "failed", {}, *configs[0])
        raise RuntimeError("mock worker failure")

    monkeypatch.setattr(ReplicaExchangeSampler, "run", fail)
    with pytest.raises(RuntimeError, match="mock worker failure"):
        sample_bar_round(run, spec, configs, iteration=1, n_samples=3, steps_per_sample=200)
    with np.load(tmp_path / "failures" / "failed.npz") as record:
        np.testing.assert_array_equal(record["positions"], configs[0][0])
    assert list(tmp_path.iterdir()) == [tmp_path / "failures"]
    assert requests == pytest.approx([2 * 3 * md_work(0.8, 1, cfg.sampling.time_per_iteration_ps)])


def _one_particle_system():
    """U = x + lambda in kJ/mol gives unit acceptance for every proposed swap."""
    system = mm.System()
    system.addParticle(12.)
    nb = mm.NonbondedForce()
    nb.addParticle(0., 0.3, 0.)
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(0.5)
    system.addForce(nb)
    force = mm.CustomExternalForce("x + lambda_electrostatics_core")
    for name, value in HybridState().as_parameters().items():
        force.addGlobalParameter(name, value)
    force.addParticle(0, [])
    system.addForce(force)
    return system


@pytest.mark.parametrize("barostat", ["isotropic", "membrane"])
def test_round_samples_all_windows_at_pressure_and_exchanges_neighbours_in_alternation(tmp_path, barostat):
    # Different starting x and volumes label the three replicas through two short sweeps.
    system = _one_particle_system()
    states = hybrid_states_from_lambdas([0., 0.4, 1.], 1., lambda_path="grandfep")
    spec = LegSpec("BAR", mm.XmlSerializer.serialize(system), [s.to_dict() for s in states], 1,
                   protocol=HYBRID, platform="Reference", backend="openmm", timestep_fs=1.,
                   barostat=barostat, barostat_frequency=1)
    job = SimpleNamespace(devices=[None], inline=True, control=None, oversubscription=1)
    cfg = RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"}})
    run = LegRun(job, cfg, tmp_path, lambda _: None, 73)
    configs = [(np.array([[x, 0., 0.]]), b * np.eye(3), np.zeros((1, 3)))
               for x, b in [(0.25, 2.), (0.85, 2.5), (1.45, 3.)]]
    u, final = sample_bar_round(run, spec, configs, iteration=0, n_samples=2, steps_per_sample=2)
    assert u.shape == (3, 2, 3)
    # Replica indices by window are [0,1,2] -> [1,0,2] -> [1,2,0].
    kt = R_GAS * spec.temperature_K
    np.testing.assert_allclose(u[:, 0, 0] * kt, [0.25, 0.85, 1.45], atol=0.1)
    x = np.array([positions[0, 0] for positions, _, _ in final])
    np.testing.assert_allclose(x, [0.85, 1.45, 0.25], atol=0.1)
    # The last sample came just before exchanging windows 1 and 2. There is no pV in U.
    np.testing.assert_allclose(u[:, 1] * kt, x[[0, 2, 1], None] + [0., 0.4, 1.], atol=1.e-10, rtol=0)
    volumes = np.array([np.linalg.det(box) for _, box, _ in final])
    initial = np.array([2.5, 3., 2.]) ** 3
    np.testing.assert_allclose(volumes, initial, rtol=0.1)
    assert not np.allclose(volumes, initial)
    assert not list(tmp_path.iterdir())


def _short_config(path="openfe", timestep_fs=4., **options):
    return RbfeConfig.model_validate({
        "system": {"protein": "p", "ligands": "l"},
        "backend": {"name": "openmm", "platform": "Reference"},
        "dynamics": {"timestep_fs": timestep_fs},
        "alchemy": {"lambda_path": path},
        "sampling": {"terminal_flip": {"enabled": False}, "rest2": {"boundary_torsions": path == "grandfep"}},
        "lambda_schedule": {"adaptive": {"placement": "als_then_bar", "walk_ps": .1, "window_ps": .2,
                                         "sample_interval_ps": .1, "equilibration_ps": 0.,
                                         "bar_window_ps": 1.2, "bar_exchange_ps": .1, **options}}})


def _leg_job(tmp_path, monkeypatch, cfg, source="solvent", step=4.):
    job = leg.EdgeLegJob(edge="a~b", leg=source, repeat=0, edge_dir=str(tmp_path), devices=[None], inline=True,
                         config=cfg.model_dump(mode="json"), production_ns=.01)
    top = app.Topology()
    top.addAtom("C", app.element.carbon, top.addResidue("LIG", top.addChain()))
    system = _one_particle_system()
    hybrid = SimpleNamespace(system=system, core=[0], unique_old=[], unique_new=[], ligand_atoms=[0],
                             rest2_ligand_atoms=[0], atoms_a=[0])
    prep = {"topology": top, "solute": [0], "protein": []}
    built = leg.HybridLeg(hybrid, mm.XmlSerializer.serialize(system), prep, [], [], "isotropic",
                          {}, {"ligand_a": "a", "ligand_b": "b"}, edge_dir=tmp_path)
    start = dict(positions=np.zeros((1, 3)), velocities=np.zeros((1, 3)), box=3. * np.eye(3), timestep_fs=step)
    monkeypatch.setattr(leg, "build_leg", lambda *_: built)
    monkeypatch.setattr("cufep.engine.leg.pre_equilibrated", lambda *_: (start, None))
    if source == "complex":
        # Model the conventional GCMC leg's fixed cell without adding waters to the one-particle system.
        monkeypatch.setattr(leg, "hybrid_gcmc", lambda *_: object())
        monkeypatch.setattr("cufep.sampling.worker.window_mover_on", lambda *args, **kwargs: (None, 0))
    monkeypatch.setattr(leg, "MINIMIZE_STEPS", 0)
    monkeypatch.setattr(leg, "START_MD_PS", .1)
    return job


def _through_production_start(job, monkeypatch):
    class ProductionReached(Exception):
        pass

    def production(spec, directory, job, configs, *args):
        assert len(configs[0]) == spec.n_states
        raise ProductionReached(spec.states)

    monkeypatch.setattr("cufep.workflow.sample_leg", production)
    with pytest.raises(ProductionReached) as reached:
        leg.run_hybrid_leg(job)
    result = Schedule.load(job.leg_dir / "schedule.yaml")
    assert reached.value.args[0] == [s.to_dict() for s in result.states]
    return result


@pytest.mark.parametrize("path,first_overlap,k,grid", [
    ("openfe", 0.040001, 12, 100), ("grandfep", 0.04, 13, 100), ("openfe", 0.04, 12, 12)])
def test_als_then_bar_through_production_start_and_restart(tmp_path, monkeypatch, path, first_overlap, k, grid):
    """Run short Reference MD. Control the two measured statistics to exercise both sides of the ALS threshold."""
    cfg = _short_config(path, candidates=grid, bar_iterations=1)
    job = _leg_job(tmp_path, monkeypatch, cfg)
    expected = [i / 11 for i in range(12)]
    if k == 13:
        expected.insert(1, 4 / 99)
    rounds = []

    def overlap(energies, indices):
        values = np.full(len(indices) - 1, .1)
        if len(indices) == 12:
            values[0] = first_overlap
        return values

    def sample(run, spec, *args):
        rounds.append(spec.states)
        return sample_bar_round(run, spec, *args)

    monkeypatch.setattr("cufep.alchemy.schedule.stage_overlap", overlap)
    monkeypatch.setattr(bar_sampling, "sample_bar_round", sample)
    monkeypatch.setattr(bar_placement, "_measure", lambda *_: (np.r_[9., np.ones(k - 2)], np.full(k - 1, .1)))
    for _ in range(2):
        result = _through_production_start(job, monkeypatch)
    states = hybrid_states_from_lambdas(expected, cfg.sampling.rest2.scale, lambda_path=path)
    assert rounds == [[s.to_dict() for s in states]]
    p = result.provenance
    assert p["method"] == "bar" and p["placement"] == "als_then_bar"
    assert p["als"]["initial_windows"] == {"morph": 12} and p["initial_windows"] == {"morph": k}
    assert p["als"]["final_lambda"] == p["initial_lambda"] == {"morph": expected}
    assert p["bar_history"][0]["lambda"] == expected
    assert result.stage_lambda == p["bar_history"][0]["new_lambda"] != expected
    if grid == 12:
        assert p["als"]["iterations"][-1]["status"] == "saturated"
        assert any("one candidate apart" in note for note in result.notes)
    shared = cfg.model_copy(deep=True)
    shared.lambda_schedule.adaptive.legs = "solvent"
    inherited = leg._schedule_from_solvent(shared, tmp_path, 0, lambda _: None)
    assert inherited.provenance == p
    leg.check_bar_placement(shared, inherited, "copied", "complex")
    # ALS walk and sampling, BAR start and sampling, then fresh production starts.
    samples = {"u": np.zeros((3, k, k)), "attrs": {"conditions": {"timestep_fs": 4.}, "iteration_ps": 2.5}}
    md = leg.md_of_leg(job.leg_dir, result, samples)
    assert md["lambda_windows"] == pytest.approx(12 * .1 + k * (.2 + .1 + 1.2 + .1))
    assert md["total"] == pytest.approx(md["lambda_windows"] + 3 * k * 2.5)
    for key, changed in (("placement", "bar"), ("overlap_threshold", .05), ("max_windows", 25)):
        other = cfg.model_copy(deep=True)
        setattr(other.lambda_schedule.adaptive, key, changed)
        with pytest.raises(WorkflowError, match="--reschedule"):
            leg.check_leg_reuse(other, tmp_path, "solvent", 0)
    # Both measured values display as 0.0400. Reversing the decision must invalidate the saved schedule.
    p["als"]["iterations"][0]["decision_overlap"][0] = .04 if first_overlap > .04 else .040001
    with pytest.raises(WorkflowError, match="--reschedule"):
        leg.check_bar_placement(cfg, result, "bad ALS history", "solvent")


@pytest.mark.parametrize("recovery", ["production", "bar_npt"])
def test_recovered_bar_step_is_checked_before_als(tmp_path, monkeypatch, recovery):
    """A worker can recover without going through the pre-run checks again."""
    cfg = _short_config(timestep_fs=3., bar_exchange_ps=.075, bar_window_ps=.15)
    job = _leg_job(tmp_path, monkeypatch, cfg, "complex", step=2. if recovery == "production" else 3.)
    if recovery == "bar_npt":
        wet = cfg.model_copy(deep=True)
        wet.sampling.gcmc.enabled = False
        made = equil_made_with(wet, "complex", False, leg_seed(cfg, 0, "complex"))
        job.leg_dir.mkdir(parents=True)
        (job.leg_dir / "bar_npt.fatal_gpu_error.json").write_text(
            json.dumps({"made_with": made, "asked_fs": 3., "timestep_fs": 2.}))

    def unexpected(*_):
        pytest.fail("ALS started with an impossible BAR exchange interval")

    monkeypatch.setattr("cufep.engine.leg.adaptive_windows", unexpected)
    with pytest.raises(WorkflowError, match="bar_exchange_ps.*2 fs"):
        leg.run_hybrid_leg(job)
    assert not (job.leg_dir / "schedule.yaml").exists()


def test_als_releases_pinned_devices_before_independent_wet_npt_and_retains_its_step(tmp_path, monkeypatch):
    cfg = _short_config(initial_windows=3, candidates=5)
    job = _leg_job(tmp_path, monkeypatch, cfg, "complex")
    events = []

    def devices(n, work, *, pinned, what):
        assert pinned
        events.append("pinned")
        return [None, None]

    def wet(run, *args, **kwargs):
        assert not run.cfg.sampling.gcmc.enabled
        assert events[-2:] == ["pinned", "serial"]
        events.append("wet")
        path = run.leg_dir / "equil.npz"
        np.savez(path, positions=np.zeros((1, 3)), box=3. * np.eye(3), velocities=np.zeros((1, 3)), timestep_fs=2.)
        return np.load(path), None

    def sample(run, spec, current, iteration, n_samples, steps):
        assert spec.gcmc is None and spec.has_barostat
        assert (spec.timestep_fs, n_samples, steps) == (2., 12, 50)
        events.append("bar")
        return np.zeros((3, n_samples, 3)), current

    job.control = SimpleNamespace(request_devices=devices, serial=lambda: events.append("serial"))
    monkeypatch.setattr("cufep.alchemy.schedule.stage_overlap", lambda *_: [.2, .2])
    monkeypatch.setattr(bar_sampling, "pre_equilibrated", wet)
    monkeypatch.setattr(bar_sampling, "sample_bar_round", sample)
    monkeypatch.setattr(bar_placement, "_measure", lambda *_: (np.ones(2), np.full(2, .1)))
    result = _through_production_start(job, monkeypatch)
    assert _through_production_start(job, monkeypatch).provenance == result.provenance
    assert events.count("wet") == events.count("bar") == 1
    p = result.provenance
    assert p["status"] == "balanced" and p["bar_timestep_fs"] == 2. and p["als"]["timestep_fs"] == 4.
    md = leg.md_of_leg(job.leg_dir, result, {"attrs": {"conditions": {"timestep_fs": 4.}}})
    assert md["lambda_windows"] == pytest.approx(3 * (.1 + .2 + .1 + 1.2 + .1))
    cfg.sampling.gcmc.enabled = False
    with pytest.raises(WorkflowError, match="--reschedule"):
        leg.check_bar_placement(cfg, result, "no independent wet preparation", "complex")


@pytest.fixture
def indexed_solvent(tmp_path, monkeypatch):
    """A deficient pair persists at the cap. Index-based tempering resamples the entire ladder."""
    cfg = _short_config(initial_windows=3, candidates=5, max_windows=4, overlap_matrix="pair",
                        start_configurations="sequential", legs="solvent")
    cfg.sampling.rest2.schedule = "index_square_h"
    job = _leg_job(tmp_path, monkeypatch, cfg)
    monkeypatch.setattr("cufep.alchemy.schedule.stage_overlap", lambda _, ix: np.full(len(ix) - 1, .2))
    monkeypatch.setattr("cufep.alchemy.schedule.pair_overlap", lambda _, ix: [.039999] + [.1] * (len(ix) - 2))
    monkeypatch.setattr(bar_placement, "_measure", lambda *_: (np.ones(3), np.full(3, .1)))
    return cfg, _through_production_start(job, monkeypatch)


def test_pair_overlap_and_indexed_rest2_at_the_limit_before_balanced_bar(tmp_path, indexed_solvent):
    cfg, result = indexed_solvent
    p = result.provenance
    als = p["als"]
    assert [r["status"] for r in als["iterations"]] == ["inserted", "max_windows"]
    assert any("limit of 4 windows" in note for note in result.notes)
    assert "walk_ps" not in als and als["windows_simulated"] == 3 + 4
    assert p["status"] == "balanced" and len(p["bar_history"]) == 1
    assert result.stage_lambda == [0., .25, .5, 1.]
    samples = {"attrs": {"conditions": {"timestep_fs": 4.}}}
    md = leg.md_of_leg(tmp_path / "repeat_0" / "solvent", result, samples)
    assert md["lambda_windows"] == pytest.approx(7 * .2 + 4 * (.1 + 1.2 + .1))
    inherited = leg._schedule_from_solvent(cfg, tmp_path, 0, lambda _: None)
    leg.check_bar_placement(cfg, inherited, "copied", "complex")
    als["iterations"][0]["pair_overlap"][0] = .2
    with pytest.raises(WorkflowError, match="--reschedule"):
        leg.check_bar_placement(cfg, result, "wrong pair overlap", "solvent")


@pytest.mark.parametrize("damage", ["requested_step", "wet_step", "runs", "positive_inf", "negative_inf"])
def test_copied_als_windows_reject_impossible_steps_counts_and_overlaps(indexed_solvent, damage):
    cfg, result = indexed_solvent
    p = result.provenance
    if damage == "requested_step":
        cfg.dynamics.timestep_fs = 2.
    elif damage == "wet_step":
        # This complex leg uses GCMC, but the solvent leg that chose its windows had no separate wet NPT.
        p["bar_timestep_fs"] = 2.
    elif damage == "runs":
        p["als"]["windows_simulated"] = 4
    else:
        # Preserve both the printed measurement and the comparison to the threshold.
        index, value = (1, np.inf) if damage == "positive_inf" else (0, -np.inf)
        first = p["als"]["iterations"][0]
        first["decision_overlap"][index] = first["pair_overlap"][index] = value
    with pytest.raises(WorkflowError, match="--reschedule"):
        leg.check_bar_placement(cfg, result, damage, "complex")
