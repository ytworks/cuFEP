"""Queue and resume the initial-window comparison without launching MD."""
import json
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "spikes"))
    import rbfe_windows

    return rbfe_windows


def test_dry_run_then_all_new_edges_once_after_pilot(runner, monkeypatch, tmp_path):
    root = tmp_path / runner.ROOT.name
    for i, source in enumerate(runner.baseline_dirs(root)):
        source.mkdir()
        origin = dict(runner.ORIGIN, host_gpus=list(range(1 - i, 8)))
        (source / "origin.json").write_text(json.dumps(origin))
    calls = []
    monkeypatch.setattr(runner, "ROOT", root)
    monkeypatch.setattr(runner, "baseline", lambda root: None)
    monkeypatch.setattr(runner, "batch", lambda path, t, n, names: calls.extend((t, n, k) for k in names))
    reports = []
    monkeypatch.setattr(runner, "write_report", lambda root, scope: reports.append((scope, len(calls))))
    monkeypatch.setattr("sys.argv", ["rbfe_windows.py", runner.IMAGE])
    runner.main()
    assert not root.exists() and not calls
    monkeypatch.setattr("sys.argv", ["rbfe_windows.py", runner.IMAGE, "--run"])
    runner.main()
    assert set(calls[:8]) == {(t, n, name) for t, names in runner.PILOT.items() for n in (12, 16) for name in names}
    assert reports[0] == ("pilot", 8) and reports[-1] == ("full", 86)
    assert len(calls) == len(set(calls)) == 86
    assert set(calls) == {(t, n, name) for t in ("tyk2", "a2a") for n in (12, 16) for name in runner.edges(t)}
    (root / "origin.json").write_text(json.dumps(dict(runner.ORIGIN, host_gpus=list(range(1, 8)))))
    calls.clear()
    with pytest.raises(ValueError, match="GPUs"):
        runner.main()
    assert not calls


@pytest.mark.parametrize("frozen", [False, True])
def test_resume_checks_both_set_and_compound_before_submitting_missing_edges(runner, tmp_path, monkeypatch, frozen):
    target = "tyk2"
    names = runner.edges(target)
    runner.write_files(target, "rbfe", "full", tmp_path, settings=runner.settings(names, 12))
    folder = runner.config_dir(tmp_path)
    if frozen:
        # The frozen image wrote the unused fixed grid of its day into every adaptive configuration.
        for path in folder.glob("*.yaml"):
            if path.name != runner.INDEX:
                data = yaml.safe_load(path.read_text())
                data["lambda_schedule"]["windows"] = 11
                path.write_text(json.dumps(data))
    cfg = yaml.safe_load((folder / runner.SET_FILE).read_text())
    cfg["solvation"]["box_shape"] = "dodecahedron"
    cfg["resources"]["gpus"] = list(range(8))
    (tmp_path / "resolved_config.yaml").write_text(json.dumps(cfg))
    done, pending = runner.PILOT[target]
    rows = [{"edge": done, "ddg": 0.0}, {"edge": pending, "repeats": []}]
    (tmp_path / "summary.json").write_text(json.dumps({"edges": rows}))
    calls = []
    monkeypatch.setattr(runner.subprocess, "run", lambda cmd, check: calls.append(cmd))
    monkeypatch.setattr(runner, "validate_legs", lambda *args: None)
    runner.batch(tmp_path, target, 12, [done, pending])
    assert calls.pop() == ["cufep", "benchmark", "run", target, "--tier", "full", "--protocol", "rbfe",
                           "--output", str(tmp_path), "--edge", pending]
    with pytest.raises(ValueError, match="benchmark configuration"):
        runner.batch(tmp_path, target, 16, [pending])
    path = folder / f"{pending}.yaml"
    wrong = yaml.safe_load(path.read_text())
    wrong["sampling"]["rest2"]["scale"] = 1.0
    path.write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match="edge configuration"):
        runner.batch(tmp_path, target, 12, [pending])
    assert not calls


@pytest.mark.parametrize("redistribute", [False, True])
def test_schedule_with_an_inserted_window_is_not_a_different_initial_grid(runner, redistribute):
    start = [i / 100 for i in runner.initial_indices(12)]
    values = sorted([*start, 0.5])
    if redistribute:
        values = [0, 0.06, 0.12, *start[2:]]
    states = [{"lambda_hybrid": x, "rest2_scale": runner.rest2_scale_along_leg(["morph"], "morph", x, 1.5)}
              for x in values]
    schedule = dict(mode="adaptive", edge="a~b", leg="complex", seed=20261118, repeat=0, rest2_scale=1.5,
                    windows={"morph": values}, states=states,
                    provenance=dict(initial_windows={"morph": 12}, initial_lambda={"morph": start},
                                    overlap_threshold=0.04, overlap_matrix="stage", candidates=101))
    schedule["provenance"]["iterations"] = [{"lambda": start}, {"lambda": values}]
    assert runner.check_schedule(schedule, "a~b", "complex", 12) == [s["rest2_scale"] for s in states]
    schedule["provenance"]["iterations"][-1]["lambda"] = start
    with pytest.raises(ValueError, match="schedule"):
        runner.check_schedule(schedule, "a~b", "complex", 12)
    schedule["provenance"]["iterations"][-1]["lambda"] = values
    with pytest.raises(ValueError, match="schedule"):
        runner.check_schedule(schedule, "a~b", "complex", 16)
    schedule["provenance"]["initial_lambda"]["morph"][1] = 0.08
    with pytest.raises(ValueError, match="schedule"):
        runner.check_schedule(schedule, "a~b", "complex", 12)


def test_stale_estimate_cannot_pass_as_a_completed_edge(runner, tmp_path, monkeypatch):
    row = {"edge": "a~b", "ddg": 1.25, "se": 0.25}
    (tmp_path / "summary.json").write_text(json.dumps({"edges": [row]}))
    monkeypatch.setattr(runner, "edge_result", lambda *args, **kw: dict(row, ddg=-1.25))
    with pytest.raises(ValueError, match="summary differs"):
        runner.validate_legs(tmp_path, "a~b", 12)


def test_every_new_compound_pins_devices_even_if_gpu_auto_selection_would_shrink(runner, tmp_path):
    selected = runner.settings(runner.edges("tyk2"), 12)
    directory = runner.write_files("tyk2", "rbfe", "full", tmp_path, settings=selected)
    for path in directory.glob("*.yaml"):
        if path.name != runner.INDEX:
            assert yaml.safe_load(path.read_text())["resources"]["gpus"] == list(range(8))


def test_interrupted_run_cannot_overwrite_a_conflicting_record(runner, tmp_path, monkeypatch):
    names = runner.edges("tyk2")
    folder = runner.write_files("tyk2", "rbfe", "full", tmp_path, settings=runner.settings(names, 12))
    wrong = yaml.safe_load((folder / runner.SET_FILE).read_text())
    wrong["sampling"]["production_ns"] = 10
    wrong["solvation"]["box_shape"] = "dodecahedron"
    wrong["resources"]["gpus"] = list(range(8))
    (tmp_path / "resolved_config.yaml").write_text(json.dumps(wrong))
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **kw: pytest.fail("launched before checking"))
    with pytest.raises(ValueError, match="sampling"):
        runner.batch(tmp_path, "tyk2", 12, names)


def test_gamd_in_actual_result_blocks_rest2_comparison(runner, tmp_path, monkeypatch):
    row = {"edge": "a~b", "ddg": 1.25, "se": 0.25}
    (tmp_path / "summary.json").write_text(json.dumps({"edges": [row]}))
    monkeypatch.setattr(runner, "edge_result", lambda *args, **kw: row)
    monkeypatch.setattr(runner, "check_schedule", lambda *args: [1, 1.5, 1])
    for leg in ("complex", "solvent"):
        folder = tmp_path / "edges/a~b/repeat_0" / leg
        folder.mkdir(parents=True)
        (folder / "schedule.yaml").write_text('{"windows": {"morph": [0, 0.5, 1]}}')
        result = dict(edge="a~b", leg=leg, repeat=0, backend="cupotential", production_ns=5,
                      n_equilibration_iterations=400, n_iterations_stored=2400, analysis_record={"version": 10},
                      lambda_windows={"morph": [0, 0.5, 1]}, n_states=3,
                      run={"rest2": {"scale_of_window": [1, 1.5, 1]}}, gamd={"enabled": True})
        (folder / "result.json").write_text(json.dumps(result))
    with pytest.raises(ValueError, match="result differs"):
        runner.validate_legs(tmp_path, "a~b", 12)
