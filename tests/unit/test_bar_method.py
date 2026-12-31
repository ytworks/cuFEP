"""Continuous BAR through the RBFE leg, including the settings required for safe restart."""
import json
from types import SimpleNamespace

import numpy as np
import openmm.app as app
import pytest

from cufep.alchemy import bar_placement
from cufep.alchemy.schedule import Schedule
from cufep.engine.leg import LegRun
from cufep.rbfe import bar_sampling, leg
from cufep.rbfe.config import RbfeConfig
from cufep.rbfe.run import check_pre_equilibrations
from cufep.rbfe.states import hybrid_states_from_lambdas
from cufep.sampling import equilibrate
from cufep.workflow import WorkflowError, equil_made_with, leg_seed

FIRST = [0., 0.432123456789, 1.]


def _config(*, timestep_fs=4., **adaptive):
    return RbfeConfig.model_validate({"system": {"protein": "p.pdb", "ligands": "l.sdf"},
                                      "dynamics": {"timestep_fs": timestep_fs},
                                      "lambda_schedule": {"adaptive": {"placement": "bar", **adaptive}},
                                      "sampling": {"terminal_flip": {"enabled": False}}})


def test_continuous_initial_windows_ignore_the_candidate_grid():
    a = _config(candidates=3).lambda_schedule.adaptive
    assert a.bar_initial_lambda() == [i / 11 for i in range(12)]
    assert (a.bar_iterations, a.bar_exchange_ps, a.bar_window("complex")) == (5, 0.8, 1000.)
    assert _config(candidates=3, initial_windows=FIRST).lambda_schedule.adaptive.bar_initial_lambda() == FIRST
    assert _config(max_windows=4).lambda_schedule.adaptive.bar_initial_lambda() == [0., 1 / 3, 2 / 3, 1.]
    assert _config(placement="als_then_bar", candidates=3).lambda_schedule.adaptive.initial_windows == 3


@pytest.mark.parametrize("options", [
    {"bar_window_ps": 0.8}, {"bar_window_ps": 2.01}, {"bar_exchange_ps": .801, "bar_window_ps": 8.01},
    {"bar_iterations": 0}, {"bar_iterations": True}, {"bar_exchange_ps": 0.}, {"bar_exchange_ps": np.nan},
    {"bar_exchange_ps": 0.001}, {"bar_window_ps": np.inf}, {"bar_window_ps": {"solvent": 1., "complex": 0.}},
    {"initial_windows": [0., 0.1, 0.1, 1.]}, {"initial_windows": [0.1, 1.]}, {"initial_windows": [0., 0.9]},
    {"initial_windows": 4, "max_windows": 3}, {"placement": "overlap", "bar_iterations": 2},
    {"placement": "overlap", "bar_options": {"damping": 0.1}},
    {"placement": "als_then_bar", "initial_windows": FIRST},
    {"placement": "als_then_bar", "initial_windows": 4, "candidates": 3},
    {"placement": "als_then_bar", "bar_window_ps": 2.01},
])
def test_invalid_bar_inputs_are_refused_before_sampling(options):
    with pytest.raises(ValueError):
        _config(**options)


def test_actual_step_is_checked_before_bar_sampling():
    a = _config(initial_windows=FIRST).lambda_schedule.adaptive
    assert a.bar_steps("complex", 2.) == (1250, 400)
    with pytest.raises(ValueError, match="bar_exchange_ps"):
        a.bar_steps("complex", 3.)


def test_als_window_must_allow_a_barostat_move_only_when_performed():
    short = dict(window_ps=.04, sample_interval_ps=.004, equilibration_ps=0.)
    _config(placement="bar", **short)
    with pytest.raises(ValueError, match="barostat_frequency"):
        _config(placement="als_then_bar", **short)


def _sample(tmp_path, monkeypatch, cfg, *, source="solvent", errors=None):
    """Observe the actual per-round windows, while avoiding long MD in the driver test."""
    job = SimpleNamespace(leg=source, tag="edge", devices=[None], oversubscription=1, control=None, inline=True)
    run = LegRun(job, cfg, tmp_path, lambda _: None, 73)
    system = SimpleNamespace(getNumParticles=lambda: 1)
    wet = SimpleNamespace(xml="wet", hybrid=SimpleNamespace(system=system), edge_dir=tmp_path, flip=None,
                          barostat="isotropic", membrane_info=None, prep={})
    start = (np.zeros((1, 3)), np.eye(3), np.ones((1, 3)))
    starts, rounds, last = [], [], []
    minimized = [tuple(x + i + 1 for x in start) for i in range(len(FIRST))]
    ghosts = source == "complex" and cfg.sampling.gcmc.enabled
    if ghosts:
        def build(config, edge, name, log):
            assert name == "complex" and edge == tmp_path
            assert not config.sampling.gcmc.enabled
            return wet

        def equilibrate(wet_run, prep, sys, barostat, membrane, **kwargs):
            assert wet_run.leg_dir != tmp_path and wet_run.leg_dir.parent == tmp_path
            assert sys is system and not wet_run.cfg.sampling.gcmc.enabled
            path = wet_run.leg_dir / "equil.npz"
            np.savez(path, positions=start[0], box=start[1], velocities=start[2], timestep_fs=4.)
            return np.load(path), None

        monkeypatch.setattr(leg, "build_leg", build)
        monkeypatch.setattr(bar_sampling, "pre_equilibrated", equilibrate)

    def context(spec, sys, box, positions, velocities, device, seed, **kwargs):
        assert sys is system and spec.system_xml == "wet"
        assert spec.barostat == "isotropic" and spec.seed == seed
        assert spec.gcmc is spec.relocation is spec.flip is None
        starts.append((spec.backend, seed))
        return spec, None

    def window(spec, integ, task, *args):
        i = FIRST.index(task["state"]["lambda_hybrid"])
        if spec.backend == "openmm":
            assert task["minimize_steps"] == leg.MINIMIZE_STEPS and task["equilibration_steps"] == 0
            for a, b in zip(start, task["config"], strict=True):
                np.testing.assert_array_equal(a, b)
            return {"config": minimized[i]}
        assert task["minimize_steps"] == 0 and task["equilibration_steps"] == 2500
        assert task["config"] is minimized[i]
        last.append(tuple(x + 10 for x in minimized[i]))
        return {"config": last[-1]}

    def sample(leg_run, spec, current, iteration, n_samples, steps):
        nonlocal last
        assert spec.backend == "cupotential" and iteration == len(rounds)
        assert len(current) == len(FIRST) and all(a is b for a, b in zip(current, last, strict=True))
        assert spec.bar_precalculation and (not ghosts or not leg_run.cfg.sampling.gcmc.enabled)
        assert spec.barostat == "isotropic" and spec.pressure_bar is not None
        assert spec.exchange == "hrex" and spec.gcmc is spec.relocation is spec.flip is None
        assert spec.system_xml == "wet" and spec.n_states == 3
        rounds.append((spec.states, n_samples, steps))
        last = [tuple(x + iteration + 1 for x in start) for _ in range(3)]
        return np.zeros((3, 12, 3)), last

    def measure(*_):
        return np.array([1., 9.] if errors is None else next(errors)), np.array([0.1, 0.2])

    monkeypatch.setattr("cufep.engine.leg.leg_context", context)
    monkeypatch.setattr("cufep.alchemy.schedule.run_window", window)
    monkeypatch.setattr(bar_sampling, "sample_bar_round", sample)
    monkeypatch.setattr(bar_placement, "_measure", measure)
    built = SimpleNamespace(edge_dir=tmp_path) if ghosts else wet
    result = bar_sampling.bar_windows(run, built, "cupotential", None if ghosts else start, 4., has_ghosts=ghosts)
    assert starts == [("openmm", starts[0][1]), ("cupotential", starts[0][1])]
    assert result.provenance["bar_start_backend"] == "cupotential"
    return result, rounds


def test_iteration_limit_uses_fifth_update_without_a_sixth_evaluation(tmp_path, monkeypatch):
    cfg = _config(initial_windows=FIRST, candidates=3)
    cfg.alchemy.lambda_path = "grandfep"
    cfg.sampling.rest2.schedule = "index_square_h"
    schedule, rounds = _sample(tmp_path, monkeypatch, cfg)
    p = schedule.provenance
    assert p["status"] == "iteration limit" and p["method"] == "bar"
    assert len(rounds) == len(p["bar_history"]) == 5
    assert p["windows_simulated"] == 15 and p["window_ps_integrated"] == 1000.
    assert p["initial_lambda"] == {"morph": FIRST}
    assert p["lambda_path"] == "grandfep" and p["rest2_schedule"] == "index_square_h"
    windows = FIRST
    for (states, n, steps), record in zip(rounds, p["bar_history"], strict=True):
        assert (n, steps) == (1250, 200)
        expected = hybrid_states_from_lambdas(windows, cfg.sampling.rest2.scale,
                                               lambda_path="grandfep", rest2_schedule="index_square_h")
        assert states == [state.to_dict() for state in expected]
        assert record["lambda"] == windows and record["status"] == "redistributed"
        windows = record["new_lambda"]
    assert schedule.windows()["morph"] == windows != p["bar_history"][-1]["lambda"]
    leg.check_bar_placement(cfg, schedule, "result", "solvent")
    file = tmp_path / "schedule.yaml"
    schedule.save(file)
    assert Schedule.load(file).to_dict() == schedule.to_dict()


def test_balanced_exit_after_two_rounds_and_override_of_threshold(tmp_path, monkeypatch):
    cfg = _config(initial_windows=FIRST, bar_options={"ratio_threshold": 1.7, "max_shift": 0.02})
    schedule, rounds = _sample(tmp_path, monkeypatch, cfg, errors=iter(([1., 9.], [1., 4.])))
    assert schedule.provenance["status"] == "balanced" and len(rounds) == 2
    assert schedule.provenance["bar_history"][-1]["status"] == "balanced"
    assert schedule.stage_lambda[1] == pytest.approx(FIRST[1] + 0.02)
    leg.check_bar_placement(cfg, schedule, "result", "solvent")


def test_conventional_gcmc_uses_an_independent_all_water_start_and_leg_lengths(tmp_path, monkeypatch):
    cfg = _config(initial_windows=FIRST, bar_window_ps={"solvent": 4., "complex": 6.},
                  bar_exchange_ps=0.4, bar_iterations=1)
    cfg.sampling.gcmc.enabled = True
    schedule, rounds = _sample(tmp_path, monkeypatch, cfg, source="complex")
    assert cfg.sampling.gcmc.enabled
    assert schedule.provenance["bar_source_leg"] == "complex"
    assert len(rounds) == 1 and rounds[0][1:] == (15, 100)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("initial", [4., 2.])
def test_bar_wet_npt_inherits_lowered_step_and_recovers_in_a_new_process(tmp_path, monkeypatch, initial):
    cfg = _config()
    job = SimpleNamespace(leg="complex", devices=[None])
    run = LegRun(job, cfg, tmp_path, lambda _: None, 73)
    run.timing["phases"]["pre_equilibration"] = 5.
    topology = app.Topology()
    topology.addAtom("C", app.element.carbon, topology.addResidue("LIG", topology.addChain()))
    prep = {"topology": topology, "positions": np.zeros((1, 3)), "box": np.eye(3), "solute": [0]}
    built = SimpleNamespace(edge_dir=tmp_path, prep=prep, barostat="isotropic", membrane_info={},
                            hybrid=SimpleNamespace(system=object()))
    monkeypatch.setattr(leg, "build_leg", lambda *_: built)
    attempts = []

    def pre_equilibrate(system, positions, box, solute, settings, *args, **kwargs):
        attempts.append(settings.timestep_fs)
        if initial == 4. and len(attempts) == 1:
            raise equilibrate.NewProcessNeeded("CUDA_ERROR_LAUNCH_FAILED", 2.)
        return equilibrate.EquilibrationResult(
            positions, np.zeros_like(positions), box, positions[None], box[None], solute,
            settings.timestep_fs, [], pocket_waters=np.array([]), area_nm2=np.array([]))

    monkeypatch.setattr(equilibrate, "pre_equilibrate", pre_equilibrate)
    # The wet preparation must neither read nor overwrite production coordinates.
    equil = tmp_path / "equil.npz"
    equil.write_bytes(b"production")
    if initial == 4.:
        with pytest.raises(equilibrate.NewProcessNeeded):
            bar_sampling._all_water_start(run, built, None, initial, True)
    *_, dt = bar_sampling._all_water_start(run, built, None, initial, True)
    assert attempts == ([4., 2.] if initial == 4. else [2.])
    assert dt == 2. and run.timing["phases"] == {"pre_equilibration": 5.}
    if initial == 4.:
        assert any("BAR" in note and "bar_npt.fatal_gpu_error.json" in note for note in run.notes)
    assert list(tmp_path.iterdir()) == [equil] and equil.read_bytes() == b"production"


@pytest.mark.parametrize("placement", ["bar", "als_then_bar"])
@pytest.mark.parametrize("source", ["equil", "fatal", "bar_npt", "checkpoint"])
def test_bar_rejects_a_fractional_exchange_at_the_recovered_step_before_writing(tmp_path, source, placement):
    # 0.075 ps means 25 steps at 3 fs but 37.5 at 2 fs.
    cfg = _config(timestep_fs=3., placement=placement, bar_exchange_ps=0.075, bar_window_ps=0.15)
    path = tmp_path / "edges" / "a~b" / "repeat_0" / "complex"
    path.mkdir(parents=True)
    seed = leg_seed(cfg, 0, "complex")
    made = equil_made_with(cfg, "complex", False, seed)
    if source in ("equil", "bar_npt"):
        np.savez(path / "equil.npz", timestep_fs=2. if source == "equil" else 3., made_with=json.dumps(made))
    if source in ("fatal", "bar_npt"):
        if source == "bar_npt":
            made.pop("gcmc")
        record = "equil" if source == "fatal" else source
        (path / f"{record}.fatal_gpu_error.json").write_text(
            json.dumps({"made_with": made, "asked_fs": 3., "timestep_fs": 2.}))
    if source == "checkpoint":
        hrex = path / "hrex"
        hrex.mkdir()
        (hrex / "checkpoint.npz").touch()
        (hrex / "manifest.json").write_text(json.dumps({"parts": [], "attrs": {"conditions": {"timestep_fs": 2.}}}))
    infos = {"a~b": {"legs": {"complex": {"barostat": "isotropic"}}}}
    if source == "checkpoint":
        with pytest.raises(WorkflowError, match="equil.npz"):
            check_pre_equilibrations(cfg, tmp_path, [("a", "b")], infos, ["complex"])
        cfg.backend.name = "openmm"  # permits the missing equilibration, still checks the retained step
    with pytest.raises(WorkflowError, match="bar_exchange_ps.*2 fs"):
        check_pre_equilibrations(cfg, tmp_path, [("a", "b")], infos, ["complex"])
    cfg.lambda_schedule.adaptive.legs = "solvent"
    check_pre_equilibrations(cfg, tmp_path, [("a", "b")], infos, ["complex"])


def test_bar_restart_checks_source_and_continuous_settings_before_writing(tmp_path, monkeypatch):
    cfg = _config(initial_windows=FIRST)
    result, _ = _sample(tmp_path, monkeypatch, cfg)
    path = tmp_path / "repeat_0" / "solvent" / "schedule.yaml"
    path.parent.mkdir(parents=True)
    result.save(path, leg="solvent")
    before = path.read_bytes()
    leg.check_leg_reuse(cfg, tmp_path, "solvent", 0)
    # ALS-only changes cannot change the BAR trajectory.
    leg.check_leg_reuse(_config(initial_windows=FIRST, candidates=3, window_ps=9.), tmp_path, "solvent", 0)
    for other in ({"placement": "overlap", "initial_windows": 3}, {"bar_iterations": 1}, {"initial_windows": 3},
                  {"bar_window_ps": 500.}, {"bar_exchange_ps": 0.4}, {"bar_options": {"damping": 0.3}}):
        with pytest.raises(WorkflowError, match="BAR placement.*--reschedule"):
            leg.check_leg_reuse(_config(**{"initial_windows": FIRST, **other}), tmp_path, "solvent", 0)
    assert path.read_bytes() == before
    target = path.parent.parent / "complex" / path.name
    target.parent.mkdir()
    copied = _config(initial_windows=FIRST, legs="solvent", bar_window_ps={"solvent": 1000., "complex": 12.})
    np.savez(path.parent / "start_configs.npz", positions=np.zeros((3, 1, 3)))
    inherited = leg._schedule_from_solvent(copied, tmp_path, 0, lambda _: None)
    assert inherited.windows() == result.windows() and inherited.provenance == result.provenance
    inherited.save(target, leg="complex")
    leg.check_leg_reuse(copied, tmp_path, "complex", 0)
    with pytest.raises(WorkflowError, match="BAR placement.*--reschedule"):
        leg.check_leg_reuse(cfg, tmp_path, "complex", 0)
    copied.lambda_schedule.adaptive.bar_window_ps = 12.
    with pytest.raises(WorkflowError, match="BAR placement.*--reschedule"):
        leg._schedule_from_solvent(copied, tmp_path, 0, lambda _: None)
    with pytest.raises(WorkflowError, match="BAR placement.*--reschedule"):
        leg.check_leg_reuse(copied, tmp_path, "complex", 0)


def test_incomplete_or_inconsistent_bar_measurements_are_not_reused(tmp_path, monkeypatch):
    cfg = _config(initial_windows=FIRST, bar_iterations=1)
    schedule, _ = _sample(tmp_path, monkeypatch, cfg)
    history = schedule.provenance["bar_history"]
    original = history[0]
    for key, value in (("max_over_mean", 1.), ("errors_kT", [1.]), ("overlaps", []), ("samples", [1, 1, 0]),
                       ("raw_errors_kT", [5., 5.]), ("new_lambda", [0., np.nan, 1.]), ("status", "balanced")):
        history[0] = {**original, key: value}
        with pytest.raises(WorkflowError, match="--reschedule"):
            leg.check_bar_placement(cfg, schedule, "bad history", "solvent")
        history[0].pop(key)
        with pytest.raises(WorkflowError, match="--reschedule"):
            leg.check_bar_placement(cfg, schedule, "incomplete history", "solvent")


@pytest.mark.parametrize("key", ["lambda_path", "rest2_schedule", "bar_source_leg", "initial_lambda", "bar_history"])
def test_incomplete_or_grid_bar_provenance_cannot_be_reused(tmp_path, monkeypatch, key):
    cfg = _config(initial_windows=FIRST, bar_iterations=1)
    schedule, _ = _sample(tmp_path, monkeypatch, cfg)
    schedule.provenance.pop(key)
    with pytest.raises(WorkflowError, match="BAR placement.*--reschedule"):
        leg.check_bar_placement(cfg, schedule, "old result", "solvent")
