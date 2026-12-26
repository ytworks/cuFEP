"""Score only complete new calculations. Never turn reference-only results into a difference."""

import hashlib
import json

import pytest
import yaml


@pytest.mark.parametrize("case", ["rbfe/a2a", "abfe/tyk2"])
def test_full_coverage_required_for_an_accuracy_result(repo, tmp_path, monkeypatch, case):
    monkeypatch.syspath_prepend(str(repo / "spikes"))
    monkeypatch.setenv("CUFEP_DATA", str(repo))
    monkeypatch.setattr("cufep.scheduler.detect_gpus", lambda: [0, 1])
    import rest2_gamd_report as report
    from rest2_gamd_jobs import snapshot

    relative = case.startswith("rbfe/")
    saved = {"rmse": 1.556, "problems": []}
    origin = {"B": snapshot(tmp_path, True), "history": {case: saved}}
    path = tmp_path / case
    path.mkdir(parents=True)
    (path / "resolved_config.yaml").write_text(yaml.safe_dump(origin["B"][case]["resolved"]))
    monkeypatch.setattr(report, "leg_record", lambda *_: {})
    rows = []
    for name, value in report.reference(*case.split("/"), "full").items():
        # A common shift of two must count in the raw RMSE of both sets.
        if relative:
            a, b = name.split("~")
            rows.append(dict(edge=name, ligand_a=a, ligand_b=b, ddg=value + 2,
                             repeats=[dict(repeat=0, ddg=value + 2)]))
        else:
            rows.append(dict(ligand=name, dg_bind=value + 2,
                             repeats=[dict(repeat=i, dg_bind=value + 1 + i) for i in range(3)]))

    def compare():
        data = json.dumps({"edges": rows} if relative else rows).encode()
        (path / "summary.json").write_bytes(data)
        (path / "remaining.done").write_text(hashlib.sha256(data).hexdigest())
        return report.group(tmp_path, case, origin)

    result = compare()
    assert not result["problems"] and result["rmse"] == pytest.approx(2)
    if relative:
        assert result["difference"] == pytest.approx(2 - saved["rmse"])
        saved["problems"].append("condition changed")
        assert compare()["difference"] is None
        rows[-1]["ligand_b"] = rows[-1]["ligand_a"]
    else:
        assert result["difference"] is None
        rows[-1]["repeats"].pop()
    assert compare()["rmse"] is None
    rows.pop()
    assert compare()["rmse"] is None


def test_owner_table_publishes_saved_scores_intervals_and_holds(repo, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(repo / "spikes"))
    import rest2_gamd_report as report

    # Synthetic published scores only. Historical rows are intentionally absent.
    history = dict(source="old/full.json", field="scores.w12", rmse=1.25, problems=[])
    rbfe = dict(case="rbfe/tyk2", source="new/rbfe/tyk2", history=history, expected=2, problems=[],
                rows=[dict(prediction=1.0), dict(prediction=2.0)], rmse=1.0, ci95=[0.7, 1.1], difference=-0.25)
    held = dict(rbfe, case="rbfe/a2a", source="new/rbfe/a2a", difference=None,
                history=dict(history, field="complete_arms.scores.w12", problems=["backend changed"]))
    abfe = dict(rbfe, case="abfe/tyk2", source="new/abfe/tyk2", difference=None,
                history=dict(source="old/benchmark_report.md", rmse=None, reference_only=1.18, problems=["5 ns"]))
    missing = dict(abfe, case="abfe/a2a", source="new/abfe/a2a", problems=["failed leg"],
                   rows=[dict(prediction=None), dict(prediction=1.0)], rmse=None)
    groups = [rbfe, held, abfe, missing]
    origin = dict(main=report.MAIN, inputs=report.INPUTS, M={}, A={}, B={})
    (tmp_path / "origin.json").write_text(json.dumps(origin))
    monkeypatch.setattr(report, "check_inputs", lambda: None)
    monkeypatch.setattr(report, "audit", lambda *_: None)
    monkeypatch.setattr(report, "group", lambda _, case, __: next(g for g in groups if g["case"] == case))
    monkeypatch.setattr("sys.argv", ["report", str(tmp_path)])
    report.main()
    assert json.loads((tmp_path / "comparison.json").read_text()) == groups
    table = (tmp_path / "comparison.md").read_text()
    assert "2 / 2 辺 | 1.250 | 1.000 | 0.700–1.100 | -0.250" in table
    assert "1.18（参考） | 1.000 | 0.700–1.100 | 比較不可" in table
    assert "1 / 2 化合物 | 1.18（参考） | — | — | 比較不可" in table
    for text in ("kcal/mol", "ΔΔG", "3 反復", "未中心化", "併用−過去", "95%", "保留", "backend changed",
                 "5 ns/窓", "10 ns/窓", "failed leg", "old/full.json", "complete_arms.scores.w12",
                 "new/rbfe/a2a/summary.json", "old/benchmark_report.md"):
        assert text in table
