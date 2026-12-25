"""Run the approved selection through the benchmark writer without launching any MD."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml


def test_full_benchmark_uses_remaining_compounds_once_and_relative_sets_first(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "spikes"))
    import gamd_full
    import gamd_pilot

    from cufep.benchmarks.configs import read_index

    monkeypatch.chdir(tmp_path)
    pilot = tmp_path / "runs/gamd_test"
    (pilot / "configs").mkdir(parents=True)
    (pilot / "origin.json").write_text(json.dumps({"commit": "test", "image": "image"}))
    for _, cfg, path, _ in gamd_pilot.jobs(pilot):
        path.write_text(yaml.safe_dump(cfg))

    calls = []

    def check_call(command, check):
        out = Path(command[-1])
        protocol, target, arm = out.parts[-3:]
        assert command == ["cufep", "benchmark", "run", target, "--protocol", protocol,
                           "--tier", "full", "--output", str(out)]
        entries = read_index(out)["compounds"]
        names = {e["name"] for e in entries}
        assert len(names) == len(entries)
        assert gamd_pilot.PILOT[protocol][target] not in names
        sampling = yaml.safe_load((out / "configs" / entries[0]["file"]).read_text())["sampling"]
        assert sampling["gamd"]["enabled"] == (arm == "gamd")
        assert sampling["rest2"]["scale"] == (1.5 if arm == "rest2" else 1)
        calls.append((protocol, target, arm, names, len(names) * sampling["repeats"]))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(gamd_full, "subprocess", SimpleNamespace(run=check_call))
    monkeypatch.setattr(sys, "argv", ["gamd_full.py", "test", "image", "--run"])
    with monkeypatch.context() as changed:
        changed.setitem(gamd_pilot.PILOT["abfe"], "tyk2", "ejm_31")
        with pytest.raises(SystemExit, match="2"):
            gamd_full.main()
        assert not calls and not (tmp_path / "runs/gamd_full_test").exists()
    gamd_full.main()
    assert [p for p, *_ in calls] == ["rbfe"] * 4 + ["abfe"] * 4
    assert sum(n for *_, n in calls) == 268
    for i in range(0, len(calls), 2):
        protocol, target, arm, names, _ = calls[i]
        other_protocol, other_target, other_arm, other_names, _ = calls[i + 1]
        assert (other_protocol, other_target, other_names) == (protocol, target, names)
        assert (arm, other_arm) == (("rest2", "gamd") if protocol == "rbfe" else ("no_rest2", "rest2"))
