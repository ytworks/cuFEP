"""The final #43 score stays local. Only match it to the intended new run."""

import copy

import pytest


def test_local_comparison_keeps_the_complete_saved_score_and_rejects_another_run(repo, monkeypatch):
    monkeypatch.syspath_prepend(str(repo / "spikes"))
    from rest2_gamd_local import CASES, compare

    local, remote, cases, groups = {}, {}, {}, []
    for case in CASES:
        path = f"/work/runs/new/{case}"
        cases[case] = dict(names=["a~b"], resolved={"output": {"dir": path}})
        rows = [dict(id="a~b", experiment=0.0, prediction=1.5)]
        if case.startswith("rbfe/"):
            local[case] = dict(rmse=2.0, problems=[], rows=[dict(experiment=0.0)])
            remote[case] = dict(rmse=None, problems=["no complete_arms"])
        groups.append(dict(case=case, source=path, history=remote.get(case, {}), expected=1,
                           rows=rows, problems=[], rmse=1.5, difference=None))
    frozen = dict(preflight=dict(B=cases), image="combined", history=local)
    origin = dict(B=cases, image="combined", history=remote)
    groups[0]["problems"].append("failed leg")
    result = compare(frozen, origin, copy.deepcopy(groups))
    assert [g["difference"] for g in result] == [None, -0.5, None, None]
    with pytest.raises(ValueError, match="image"):
        compare(frozen, dict(origin, image="other"), copy.deepcopy(groups))
    groups[1]["rows"][0]["id"] = "b~a"
    with pytest.raises(ValueError, match="rbfe/a2a"):
        compare(frozen, origin, copy.deepcopy(groups))
    groups[1]["source"] = "/work/runs/other/rbfe/a2a"
    with pytest.raises(ValueError, match="output"):
        compare(frozen, origin, groups)
