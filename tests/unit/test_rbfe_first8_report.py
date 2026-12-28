"""The initial eight legs have two different w12 controls and four one-legged diagnostics."""
import json
from pathlib import Path

import pytest


def _save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _complex(edge, arm, trips):
    spacing = dict(edge=edge, arm=arm if arm.startswith("p2") else "w12", leg="complex", net_added=0,
                   min_swap=.15, round_trips=trips, window_effective_samples=[70., 48., 99.], final_lambda=[0, .5, 1])
    rest = dict(hot_ligand_atoms=10, scale=2.5 if arm == "p1_linear25" else 1.5,
                normalize_improper_order=arm.startswith("p1"))
    return dict(spacing=spacing, seed=1, backend="openmm", rest2=rest, peak=1.5, amides=[])


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "spikes"))
    import rbfe_first8_report as report

    history = tmp_path / "history"
    saved = tmp_path / report.CONTROL["commit"][:12]
    root = tmp_path / "first8"
    _save(history / "origin.json", report.ORIGIN)
    _save(saved / "origin.json", report.CONTROL)
    _save(root / "p3_nagl/origin.json", report.ORIGIN)
    _save(root / "mechanism/origin.json", report.CONTROL)
    for target, names in report.PILOT.items():
        if target == "tyk2":
            names += report.P2_EXTRA
        old = [dict(edge=name, ddg=-1, se=.2, not_reliable=[], few_samples=[], repeats=[{"repeat": 0}],
                    complex_dg=1, solvent_dg=2) for name in reversed(names)]
        _save(history / "rbfe" / target / "w12/summary.json", {"edges": old})
        new = {name: dict(edge=name, ddg=-2-i, se=.3, not_reliable=[], few_samples=["complex"],
                          legs={"complex": _complex(name, "w12", 5), "solvent": {}}) for i, name in enumerate(names)}
        _save(saved / target / "w12/r0/verified.json", new)
        _save(saved / target / "w12/r1/verified.json", {})
        edge = report.CHARGES[target]
        legs = {leg: {"dg": value * report.KCAL, "se": .2} for leg, value in [("complex", 5), ("solvent", 3)]}
        trial = dict(edge=edge, ddg=2, se=.1, not_reliable=[], few_samples=[], legs=legs)
        _save(root / "p3_nagl" / target / "verified.json", {edge: trial})
    for i, (target, name, arm) in enumerate(report.MECHANISMS):
        row = dict(edge=name, legs={"complex": _complex(name, arm, 8 + 2*i)}, not_reliable=[], few_samples=[])
        _save(root / "mechanism" / target / arm / "r0/verified.json", {name: row})
    monkeypatch.setattr(report, "reference", lambda _, t, scope: {report.CHARGES[t]: 1})
    return report, tmp_path, history, root


def test_relative_to_same_image_per_comparison(pilot):
    report, base, history, root = pilot
    report.report(base, history)
    folder = root / "report"
    data = json.loads((folder / "first8.json").read_text())
    for row in data["charges"]:
        assert row["shift"] == 3 and row["abs_error_change"] == -1
        assert row["complex_shift"] == 4 and row["solvent_shift"] == 1
    assert len(data["mechanisms"]) == 7  # Shared control for the two spacing changes
    assert all("ddg" not in leg and "se" not in leg for leg in data["mechanisms"])
    changes = {(r["arm"], r["relative_to"]): r for r in data["contrasts"]}
    assert changes["p2_1ps", "w12"]["round_trips"] == 9
    assert changes["p2_1ps", "p2_pair20"]["round_trips"] == 2
    assert (folder / "first8.png").read_bytes().startswith(b"\x89PNG")


def test_controls_only_needs_no_trials_and_ignores_old_r1(pilot):
    report, base, history, root = pilot
    root.rename(base / "absent")
    report.report(base, history, controls_only=True)
    data = json.loads((root / "report/controls.json").read_text())
    assert data["absolute_shifts"][-1] == dict(target="all", count=11, median=3, low=1, high=7)
    assert data["control_shifts"][-1]["shift"] == -4
    assert data["control_shifts"][-1]["few_samples"] == ["complex"]


def test_refuse_an_estimate_from_a_partial_edge(pilot):
    report, base, history, root = pilot
    path = root / "mechanism/tyk2/p2_1ps/r0/verified.json"
    rows = json.loads(path.read_text())
    rows["ejm_49~ejm_50"]["ddg"] = 1.5
    _save(path, rows)
    with pytest.raises(ValueError, match="single leg"):
        report.report(base, history)
    assert not (root / "report/first8.json").exists()


def test_refuse_nagl_from_the_other_image(pilot):
    report, base, history, root = pilot
    _save(root / "p3_nagl/origin.json", report.CONTROL)
    with pytest.raises(ValueError, match="wrong image"):
        report.report(base, history)
    assert not (root / "report/first8.json").exists()
