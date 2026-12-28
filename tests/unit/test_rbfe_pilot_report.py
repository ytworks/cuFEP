"""Report exactly the three independent repeats and matched controls summarized by the pilot runner."""
import csv
import json
from pathlib import Path

import pytest


@pytest.fixture
def pilot(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "spikes"))
    import rbfe_accuracy as runner
    import rbfe_pilot_report as report

    target = "a2a"
    arm, control = "p1_geometric25", "p1_linear25"
    names = runner.PILOT[target]
    monkeypatch.setattr(runner, "reference", lambda *args: {k: i for i, k in enumerate(names)})
    monkeypatch.setattr(report, "reference", runner.reference)
    for label, values in (("w12", (3, 4, 5)), (control, (-2, -1, 0)), (arm, (0, 2, 4))):
        for r, ddg in enumerate(values):
            folder = tmp_path / target / label / f"r{r}"
            folder.mkdir(parents=True)
            rows = {}
            for edge in names:
                legs = {}
                for leg in ("complex", "solvent"):
                    spacing = dict(arm="w12", edge=edge, leg=leg, final_lambda=[0, .5, 1], min_swap=None)
                    rest = dict(hot_ligand_atoms=10, scale_of_window=[1, 2.5, 1])
                    legs[leg] = dict(spacing=spacing, rest2=rest, peak=2.5, amides=[], backend="openmm", seed=10+r)
                rows[edge] = dict(edge=edge, ddg=ddg, se=.03, legs=legs, not_reliable=[],
                                  few_samples=["complex"] if label == control and r == 2 else [])
            (folder / "verified.json").write_text(json.dumps(rows))
    runner.summarize(tmp_path, target, "w12")
    runner.summarize(tmp_path, target, arm)
    runner.summarize(tmp_path, target, arm, control)
    return report, tmp_path, target, arm


def test_pilot_report_keeps_controls_and_distinguishes_absolute_error_from_shift(pilot):
    report, root, target, arm = pilot
    report.write_report(root, target, "w12")
    assert "ΔΔG shift" not in (root / target / "w12" / "pilot.md").read_text()
    report.write_report(root, target, arm)
    folder = root / target / arm
    assert "| -2.000 ± 1.291 | -2.000 |" in (folder / "pilot.md").read_text()
    text = (folder / "against_p1_linear25.md").read_text()
    assert "| +3.000 ± 1.291 | +1.000 |" in text
    assert "No remaining edges" in text and "2,000 undefined draws" in text
    assert (folder / "against_p1_linear25.png").read_bytes().startswith(b"\x89PNG")
    with (folder / "against_p1_linear25_legs.csv").open() as file:
        legs = list(csv.DictReader(file))
    assert len(legs) == 4 * 2 * 3 * 2
    assert {row["arm"] for row in legs} == {"p1_linear25", arm}
    flagged = [row for row in legs if row["few_samples"] == "True"]
    assert len(flagged) == 4 and all(row["leg"] == "complex" and row["repeat"] == "2" for row in flagged)
    assert json.loads(legs[0]["final_lambda"]) == [0, .5, 1] and legs[0]["min_swap"] == ""


def test_missing_repeat_withholds_stale_metrics_and_changed_result_is_refused(pilot):
    report, root, target, arm = pilot
    folder = root / target / arm
    file = folder / "r1" / "verified.json"
    rows = json.loads(file.read_text())
    edge = next(iter(rows))
    rows[edge]["ddg"] += .1
    file.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="differs from verified"):
        report.write_report(root, target, arm)
    del rows[edge]
    file.write_text(json.dumps(rows))
    report.write_report(root, target, arm)
    text = (folder / "pilot.md").read_text()
    assert "3 complete directed edges" in text and f"{edge} · {arm} r1" in text
    assert "RMSE" not in text


def test_stale_derived_values_are_refused_even_if_every_individual_run_matches(pilot):
    report, root, target, arm = pilot
    path = root / target / arm / "pilot.json"
    summary = json.loads(path.read_text())
    row = summary["rows"][1]
    for key in ("experiment", "mean", "sd", "error", "r0_minus_mean", "change", "change_se"):
        previous = row[key]
        row[key] += .1
        path.write_text(json.dumps(summary))
        with pytest.raises(ValueError, match="inconsistent"):
            report.write_report(root, target, arm)
        row[key] = previous
