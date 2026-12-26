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
