"""Selection, restart and publication of the four-target RBFE study, without MD."""
from collections import Counter
from dataclasses import asdict
from itertools import product

import pytest
from test_grand_scores import _network
from test_rbfe_network import _leg_result, _write_legs


@pytest.fixture
def study(repo, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(repo / "spikes"))
    import rbfe_grand_study

    monkeypatch.setattr(rbfe_grand_study, "ROOT", tmp_path)
    return rbfe_grand_study


def test_selection_excludes_control_then_breaks_ties_by_edge_error_and_fewest_changes(study):
    simple, other = study.Arm("swap"), study.Arm("gcncmc", "bar")
    scores = {study.CONTROL: {"tau": 1, "edge_rmse": 0}, other: {"tau": 0.5, "edge_rmse": 0.3},
              simple: {"tau": 0.5, "edge_rmse": 0.4}}
    assert study.choose(scores) == other
    scores[simple]["edge_rmse"] = 0.3
    assert study.choose(scores) == simple


def test_mean_gain_cannot_hide_regression_on_membrane_or_new_targets_or_more_warnings(study):
    control, candidate = study.CONTROL, study.Arm("swap")
    screen = {control: {"tau": 0}, candidate: {"tau": 0.2}}
    baseline = {name: {"tau": 0} for name in study.SETS}
    for worse in study.SETS:
        targets = {name: {"tau": -0.1 if name == worse else 0.3} for name in study.SETS}
        confirmation = {control: {"tau": 0, "warnings": 2, "targets": baseline},
                        candidate: {"tau": 0.2, "warnings": 2, "targets": targets}}
        assert study.eligible(screen, confirmation, candidate) == (worse == "tyk2")
        assert not study.eligible({control: {"tau": 0.2}, candidate: {"tau": 0.2}}, confirmation, candidate)
        confirmation[candidate]["warnings"] += 1
        assert not study.eligible(screen, confirmation, candidate)


def test_screen_restart_and_confirmation_use_the_original_evidence_and_one_frozen_candidate(study, monkeypatch):
    root = study.ROOT
    for target, (_, count) in study.SETS.items():
        folder = root / "inputs" / target
        folder.mkdir(parents=True)
        study.save(folder / "inputs.json", {str(i): {"minima": {"complex": {}, "solvent": {}}} for i in range(count)})
    monkeypatch.setattr(study, "check_smoke", lambda target: None)
    best, winner = study.Arm("swap"), study.Arm("swap", boundary=True, correction="reweight")
    predictions = {best: [0, 2, 1], winner: [0, 1, 2]}
    calls, stop = [], True

    def run(stage, arm, target):
        if stop and arm.boundary:
            raise InterruptedError
        calls.append((stage, arm, target))
        summary = _network(predictions.get(arm, [2, 1, 0]), [0, 1, 2])
        out = root / stage / arm.name / target
        out.mkdir(parents=True, exist_ok=True)
        study.save(out / "summary.json", summary)
        return summary

    monkeypatch.setattr(study, "full_run", run)
    with pytest.raises(InterruptedError):
        study.screen()
    stop = False
    predictions[study.Arm("npt")] = [0, 1, 2]
    with pytest.raises(ValueError, match="factorial.json"):
        study.screen()
    frozen = root / "candidate.json"
    assert not frozen.exists()
    del predictions[study.Arm("npt")]
    study.screen()
    assert {target for _, _, target in calls} == {"tyk2", "a2a"}
    calls.clear()
    with pytest.raises(ValueError, match="frozen"):
        study.screen()
    original = study.read(frozen)
    assert original["arm"] == asdict(winner)
    study.save(frozen, dict(original, arm=asdict(best)))
    with pytest.raises(ValueError, match="changed"):
        study.confirm()
    study.save(frozen, original)
    for path in (root / "inputs/hsp90_kung/inputs.json", root / "screen.json"):
        data = study.read(path)
        study.save(path, dict(data, extra={}))
        with pytest.raises(ValueError, match="changed"):
            study.confirm()
        study.save(path, data)
    assert not calls
    study.confirm()
    with pytest.raises(ValueError, match="completed"):
        study.confirm()
    assert Counter(calls) == Counter(product(["confirm"], [study.CONTROL, winner], study.SETS))
    decision = study.read(root / "decision.json")
    assert decision["accuracy_criteria_met"] and decision["requires_physical_review"]
    assert not decision["defaults_changed"]
    frozen.unlink()
    with pytest.raises(ValueError, match="frozen"):
        study.screen()


def test_a_restart_refuses_a_changed_map_protocol_or_prepared_system(study):
    target, out = "brd41_ash106", study.ROOT / "arm"
    settings = study.CONTROL.settings("confirm")
    edges = study.configs.set_configuration(target, "rbfe", "full", out, settings)["network"]["edges"]
    names = [study.edge_name(a, b) for a, b in edges]
    study.full_config(target, out, settings, names)
    with pytest.raises(ValueError, match="differs"):
        study.full_config(target, out, settings, names[1:])
    with pytest.raises(ValueError, match="differs"):
        study.full_config(target, out, study.Arm("swap").settings("confirm"), names)
    relative = f"edges/{names[0]}/prep"
    prep = study.ROOT / "inputs" / target / relative
    prep.mkdir(parents=True)
    original = prep / "mapping.json"
    study.save(original, {"core": [1, 2]})
    record = {names[0]: {"inputs": study.digests(prep)}}
    study.copy_inputs(target, out, record)
    (out / relative / original.name).write_text("{}")
    with pytest.raises(ValueError, match="systems changed"):
        study.copy_inputs(target, out, record)
    assert study.read(original) == {"core": [1, 2]}


def test_only_a_matching_solvent_leg_is_reused_with_identical_starts(study, monkeypatch):
    target, control = "tyk2", study.CONTROL
    other = study.Arm("swap")
    source = study.ROOT / "screen" / control.name / target
    out = study.ROOT / "screen" / other.name / target
    edge = source / "edges/a~b"
    prep = edge / "prep"
    prep.mkdir(parents=True)
    study.save(prep / "data.json", {"charges": [0.1, -0.1]})
    rows = {"a~b": {"inputs": study.digests(prep)}}
    study.save(source / "summary.json", {})
    monkeypatch.setattr(study, "full_config", lambda *args: None)
    _write_legs(source, "a~b", 0, _leg_result(0), _leg_result(1))
    solvent = edge / "repeat_0/solvent"
    (solvent / "hrex").mkdir(exist_ok=True)
    study.save(solvent / "hrex/manifest.json", {"parts": [{"file": "segment_000001.h5"}]})
    study.save(solvent / "hrex/segment_000001.h5", [42])
    for name in ("equil.npz", "start_configs.npz", "schedule.yaml"):
        study.save(solvent / name, [1, 2, 3])
    study.reuse_solvent("screen", other, target, out, rows)
    assert not (out / "edges/a~b/repeat_0/complex").exists()
    copy = out / "edges/a~b/repeat_0/solvent/start_configs.npz"
    assert study.read(copy) == [1, 2, 3]
    assert study.solvent_source("confirm", study.Arm("swap", "bar")) is None
    assert study.solvent_source("confirm", study.Arm("swap", correction="hamiltonian")) is None
    assert study.solvent_source("confirm", study.Arm("swap", correction="reweight")) == control
    study.save(copy, [9])
    with pytest.raises(ValueError, match="different starts"):
        study.reuse_solvent("screen", other, target, out, rows)
    study.save(copy, [1, 2, 3])
    study.save(copy.parent / "hrex/segment_000001.h5", [17])
    with pytest.raises(ValueError, match="different samples"):
        study.reuse_solvent("screen", other, target, out, rows)


def test_smoke_needs_a_network_and_actual_switching_and_all_windows_even_with_a_report(study, monkeypatch):
    from cufep.sampling import trajectory

    out = study.ROOT / "smoke/tyk2"
    method = study.SMOKE["tyk2"]
    study.configs.write_files("tyk2", "rbfe", "smoke", out, settings=method.settings("smoke"))
    study.save(out / "rbfe_report.json", {})
    summary = _network([0, 1], [0, 1])
    study.save(out / "summary.json", dict(summary, dg=None))
    with pytest.raises(ValueError, match="incomplete"):
        study.check_smoke("tyk2")
    study.save(out / "summary.json", summary)
    leg = dict(_leg_result(0), lrc_method=method.correction, ncmc={"switching_steps": [0]})
    _write_legs(out, "a~b", 0, leg, leg)
    windows = leg["n_states"]
    monkeypatch.setattr(trajectory, "export_trajectory", lambda leg, path: (1, windows))
    with pytest.raises(ValueError, match="switching"):
        study.check_smoke("tyk2")
    leg["ncmc"]["switching_steps"] = [200]
    study.save(out / "edges/a~b/repeat_0/complex/result.json", leg)
    windows -= 1
    with pytest.raises(ValueError, match="trajectory"):
        study.check_smoke("tyk2")
    windows += 1
    study.check_smoke("tyk2")


@pytest.mark.needs("cinnabar", "networkx")
def test_reweight_checks_samples_and_publishes_a_separate_standard_report(study, monkeypatch):
    from cufep.benchmarks.relative import benchmark_rbfe_config
    from cufep.rbfe import leg, run
    from cufep.rbfe.config import load_rbfe_config

    source, out = study.ROOT / "raw", study.ROOT / "corrected"
    source.mkdir()
    target = "hsp90_kung"
    cfg = benchmark_rbfe_config(target, "smoke", source)
    cfg.sampling.record_lrc = True
    cfg.solvation.box_shape = "cube"
    (a, b), = cfg.network.edges
    run.write_run_files(source, cfg, [a, b], [(a, b)], "given", study.experiment(target))
    raw = dict(_leg_result(0), run={}, n_iterations_stored=100, delta_g_mbar=0.0)
    _write_legs(source, f"{a}~{b}", 0, raw, raw)
    settings = study.Arm(correction="reweight").settings("screen")
    study.configs.write_files(target, "rbfe", "smoke", out, settings=settings)
    cfg = load_rbfe_config(out / "configs/set.yaml")
    samples = 99

    def reanalyse(path, config, record):
        return dict(raw, n_iterations_stored=samples, lrc_method=config.analysis.lrc, lrc_long_cutoff_nm=2.0,
                    delta_g=4.184 if path.name == "complex" else 0.0)

    monkeypatch.setattr(leg, "hybrid_leg_result", reanalyse)
    with pytest.raises(ValueError, match="samples"):
        study.reweight(source, out, cfg)
    assert not (out / "summary.json").exists()
    samples = 100
    study.reweight(source, out, cfg)
    assert study.read(source / f"edges/{a}~{b}/repeat_0/complex/result.json") == raw
    assert load_rbfe_config(out / "resolved_config.yaml").solvation.box_shape == "cube"
    assert study.read(out / "rbfe_report.json")["edges"][0]["cufep_ddg"] == pytest.approx(1)
