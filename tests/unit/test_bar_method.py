"""Pure BAR uses neighbouring uncertainties only."""
from types import SimpleNamespace

import numpy as np
import pytest

from cufep.alchemy import bar_placement, schedule
from cufep.alchemy.schedule import AlsSettings, Schedule, adaptive_schedule
from cufep.engine.protocol import stage_parameter


def _run(monkeypatch, *, stage="vanish", windows=5, method="bar", moves=1, candidates=101, options=None):
    """Real BAR on harmonic oscillators with a nonlinear separation. A configuration marks its sampling task."""
    tasks_run = []

    class Pool:
        def run(self, tasks):
            out = []
            for task in tasks:
                state = task["state"]
                lam = state["lambda_hybrid"] if stage == "morph" else 1 - state["lambda_sterics"]
                grid = np.linspace(0.0, 1.0, task["candidates"])
                x = np.random.default_rng(9).normal(4 * lam**2, 1.0, task["n_samples"])
                tasks_run.append(round(lam, 6))
                out.append({"energies": {stage: 0.5 * (x[:, None] - 4 * grid**2)**2},
                            "config": (round(lam, 6), len(tasks_run))})
            return out

    monkeypatch.setattr(schedule, "_snapshot", lambda *_: None)
    context = SimpleNamespace(getParameters=lambda: {stage_parameter(stage): 0.0})
    settings = AlsSettings(initial_windows={stage: windows}, placement=method, bar_iterations=moves,
                           candidates=candidates, overlap_threshold=0.03, window_ps=4.0, sample_interval_ps=0.002,
                           start_configurations="sequential", bar_options=options)
    result, configs = adaptive_schedule(context, None, [stage], 300.0, 2.0, settings, lambda _: None, pool=Pool())
    return result, configs, tasks_run


@pytest.fixture
def no_overlap(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("BAR placement invoked overlap refinement")

    for name in ("als_step", "stage_overlap", "pair_overlap"):
        monkeypatch.setattr(schedule, name, unexpected)


@pytest.mark.parametrize("stage", ["vanish", "morph"])
def test_bar_samples_and_measures_the_final_grid_without_adding_windows(stage, tmp_path, monkeypatch, no_overlap):
    result, configs, sampled = _run(monkeypatch, stage=stage)
    p = result.provenance
    assert p["method"] == "bar" and "overlap_threshold" not in p and "overlap_matrix" not in p
    first, last = p["bar_history"]
    assert first["status"] == "redistributed"
    assert first["new_indices"] == last["indices"]
    assert "new_indices" not in last and len(last["errors_kT"]) == 4
    assert last["status"] == p["iterations"][-1]["status"]
    assert p["windows_simulated"] == len(sampled) > 5
    assert len(configs) == len(set(result.state_ids)) == 5
    expected = [i / 100 for i in last["indices"]]
    assert result.windows()[stage] == expected == [x for x, _ in configs]
    assert set(expected) <= set(sampled)
    path = tmp_path / "schedule.yaml"
    result.save(path)
    assert Schedule.load(path).to_dict() == result.to_dict()


def test_bar_samples_a_returning_window_and_preserves_its_id(monkeypatch, no_overlap):
    errors = iter(([1, 8], [8, 1], [1, 1]))
    monkeypatch.setattr(bar_placement, "_errors", lambda *_: next(errors))
    result, configs, sampled = _run(monkeypatch, windows=3, moves=2)
    assert sampled == [0, 0.5, 1, 0.58, 0.5]
    assert configs[1] == (0.5, 5)
    assert result.state_ids == [0, 1, 2]
    assert result.provenance["windows_simulated"] == 5
    assert result.provenance["bar_history"][-1]["status"] == "balanced" and not result.notes


@pytest.mark.parametrize("error", [None, 0, -1, np.nan, np.inf])
def test_bar_refuses_an_invalid_uncertainty_even_after_the_last_move(monkeypatch, no_overlap, error):
    from cufep.analysis import mbar

    errors = iter((1, 8, 1, error))
    monkeypatch.setattr(mbar, "bar_between_neighbours", lambda *_: (0, next(errors)))
    with pytest.raises(ValueError, match="BAR.*vanish.*58, 100"):
        _run(monkeypatch, windows=3)


def test_bar_stops_on_a_coarse_grid_without_claiming_balance(monkeypatch, no_overlap):
    monkeypatch.setattr(bar_placement, "_errors", lambda *_: [1, 8])
    result, _, sampled = _run(monkeypatch, windows=3, candidates=11)
    assert sampled == [0, 0.5, 1]
    assert result.provenance["iterations"][-1]["status"] == "grid limited"
    assert "grid limited" in result.notes[0]


def test_bar_diagnoses_a_two_window_stage_too(monkeypatch, no_overlap):
    monkeypatch.setattr(bar_placement, "_errors", lambda *_: [None])
    with pytest.raises(ValueError, match="BAR.*vanish.*0, 100"):
        _run(monkeypatch, windows=2)


@pytest.mark.parametrize("options, target", [({"ratio_threshold": 1.9}, 0.5), ({"damping": 0.1}, 0.54),
                                             ({"max_shift": 0.02}, 0.52), ({"max_relative_shift": 0.06}, 0.53)])
def test_bar_placement_controls_are_applied_and_recorded(monkeypatch, options, target):
    monkeypatch.setattr(bar_placement, "_errors", lambda *_: [1, 8])
    result, _, sampled = _run(monkeypatch, windows=3, options=options)
    assert result.provenance["bar_options"] == options
    assert result.windows()["vanish"] == [0, target, 1]
    assert target in sampled
    if target != 0.5:
        final = result.provenance["bar_history"][-1]
        assert final["status"] == "iteration limit" and "new_indices" not in final
        assert "iteration limit" in result.notes[0]


def test_overlap_alone_refuses_unused_bar_controls(monkeypatch):
    with pytest.raises(ValueError, match="bar_options"):
        _run(monkeypatch, method="overlap", moves=0, options={"damping": 0.1})


@pytest.mark.parametrize("method, moves", [("bar", 0), ("bar", -1), ("bar", True), ("overlap", 1), ("unknown", 1)])
def test_invalid_bar_settings_stop_before_sampling(monkeypatch, method, moves):
    with pytest.raises(ValueError, match="bar_iterations|method"):
        _run(monkeypatch, method=method, moves=moves)


def test_bar_restart_requires_same_placement_before_writing(tmp_path, monkeypatch):
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.leg import check_leg_reuse
    from cufep.workflow import WorkflowError

    def config(**adaptive):
        adaptive = {"window_ps": 4., "equilibration_ps": 0., "sample_interval_ps": 0.002,
                    "start_configurations": "sequential", **adaptive}
        return RbfeConfig.model_validate({"system": {"protein": "p.pdb", "ligands": "l.sdf"},
                                          "lambda_schedule": {"adaptive": adaptive},
                                          "sampling": {"rest2": {"scale": 1}, "terminal_flip": {"enabled": False}}})

    original = config(placement="bar", initial_windows=5, bar_iterations=1)
    path = tmp_path / "repeat_0" / "solvent" / "schedule.yaml"
    path.parent.mkdir(parents=True)
    options = original.lambda_schedule.adaptive.bar_options.model_dump()
    result, _, _ = _run(monkeypatch, stage="morph", options=options)
    result.provenance["bar_source_leg"] = "solvent"
    result.save(path, leg="solvent")
    content = path.read_bytes()
    check_leg_reuse(original, tmp_path, "solvent", 0)
    for other in (config(), config(placement="bar", initial_windows=5), config(placement="bar", bar_iterations=1),
                  config(placement="bar", initial_windows=5, bar_iterations=1, window_ps=9.),
                  config(placement="bar", initial_windows=5, bar_iterations=1, start_configurations="walk"),
                  config(placement="bar", initial_windows=5, bar_iterations=1, bar_options={"damping": 0.3})):
        with pytest.raises(WorkflowError, match="BAR placement.*--reschedule"):
            check_leg_reuse(other, tmp_path, "solvent", 0)
    complex_path = path.parent.parent / "complex" / "schedule.yaml"
    complex_path.parent.mkdir()
    result.save(complex_path, leg="complex")
    copied = config(placement="bar", initial_windows=5, bar_iterations=1, legs="solvent")
    check_leg_reuse(copied, tmp_path, "complex", 0)
    with pytest.raises(WorkflowError, match="BAR placement.*--reschedule"):
        check_leg_reuse(original, tmp_path, "complex", 0)
    result.provenance = {"method": "adaptive lambda scheduling"}
    assert path.read_bytes() == content
    result.save(path, leg="solvent")
    with pytest.raises(WorkflowError, match="BAR placement.*--reschedule"):
        check_leg_reuse(original, tmp_path, "solvent", 0)
