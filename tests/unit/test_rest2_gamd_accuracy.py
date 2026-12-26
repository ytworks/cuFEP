"""Accuracy reporting compares only matching observations and never estimates an archived score."""
import copy
import csv
import json

import numpy as np
import pytest


@pytest.fixture
def report(repo, monkeypatch):
    monkeypatch.syspath_prepend(str(repo / "spikes"))
    monkeypatch.setenv("CUFEP_DATA", str(repo))
    import rest2_gamd_accuracy as accuracy

    monkeypatch.setattr(accuracy, "BOOTSTRAPS", 40)
    return accuracy


def test_common_map_uses_the_selected_record_and_orients_energies_only(report):
    common = report.common_edges("a2a", report.reference("rbfe", "a2a", "full"))
    assert len(common) == 10 and len(report.common_edges("tyk2", report.reference("rbfe", "tyk2", "full"))) == 11
    edge = common["4b~4e"]
    assert edge["reversed"]
    assert edge["bennett"] == pytest.approx(-1.034524977)
    assert edge["ccc"] == pytest.approx(-1.019999981)
    assert edge["bennett_se"] == pytest.approx(0.084922545)
    assert edge["ccc_se"] == pytest.approx(0.079999998)


def test_report_keeps_the_stored_tau_and_never_uses_a_short_common_set(report, monkeypatch):
    exp = {"a~b": 1.0, "a~c": 0.0, "c~b": -1.0}
    matched = {k: dict(bennett=v, ccc=-v, bennett_se=0.1, ccc_se=0.2) for k, v in exp.items()}
    monkeypatch.setattr(report, "common_edges", lambda *_: matched)
    # The intentionally unrelated stored scalar and tau must survive unchanged.
    score = dict(n=3.0, rmse=4.5, mue=2.5, kendall_tau=-0.4)
    record = dict(complete_arms=dict(scores={"w12": score}),
                  fepplus=dict(edges=matched, common=list(exp)[:2], scores={"w12": {"n": 2}}))
    rows = [dict(id=k, prediction=y + 2, experiment=y, se=0.1) for k, y in exp.items()]
    saved = dict(problems=[], rows=rows, rmse=4.5)
    new = report.checked(dict(problems=[], rmse=2.0, rows=rows, expected=3), exp)
    all_edges, common = report.edge_panels("a2a", exp, record, saved, new)
    m = all_edges["series"][1]["metrics"]
    assert m["mae"] == 2.5 and m["kendall_tau"] == -0.4 and m["rmse"] == 4.5
    assert all_edges["deltas"][0]["rmse"] == -2.5 and all_edges["deltas"][0]["rmse_ci95"] is None
    assert [s["role"] for s in common["series"]] == ["combined", "fepplus", "ccc"]
    assert common["deltas"][0]["rmse"] == 2
    assert common["deltas"][0]["rmse_ci95"] == [2, 2]
    assert common["deltas"][1]["kendall_tau"] == 2
    assert len(common["series"][0]["metrics"]["tau_ci95"]) == 2


def test_import_rejects_a_subset_reordered_rows_or_another_experiment(report):
    truth = {"x": 1.0, "y": 2.0}
    group = dict(problems=[], expected=2, rmse=1.0,
                 rows=[dict(id=name, prediction=exp + 1, experiment=exp) for name, exp in truth.items()])
    assert report.checked(dict(group, problems=["failed leg"]), truth) is None
    with pytest.raises(ValueError, match="published combined RMSE"):
        report.checked(dict(group, rmse=2.0), truth)
    for rows in (group["rows"][:1], group["rows"][::-1], [dict(group["rows"][0], experiment=3.0), group["rows"][1]]):
        with pytest.raises(ValueError):
            report.checked(dict(group, rows=rows), truth)


def test_ligand_comparison_keeps_the_saved_fit_and_paired_interval_without_rescoring(report, tmp_path):
    ref = {"a": dict(exp=-5.0, fepplus=-9.0), "b": dict(exp=-3.0, fepplus=-7.0)}
    rows = [dict(id=k, experiment=v["exp"], prediction=v["exp"], se=0.1) for k, v in ref.items()]
    # Distinctive stored values would be lost if a new fit or scoring replaced the archive.
    saved = dict(reference="mean of the experimental values", rows=rows,
                 scores=dict(n=2.0, rmse=1.25, mue=1.0, kendall_tau=0.5))
    archive = dict(dg=dict(w12=saved, fepplus=dict(rows=copy.deepcopy(rows))),
                   dg_differences={"fepplus - w12": dict(rmse=-1.25, rmse_ci95=[-1.75, 0.2])})
    p, = report.ligand_panels("a2a", ref, None, None, archive)
    assert p["ids"] == ["a", "b"] and p["quantity"] == "ΔG"
    assert [s["role"] for s in p["series"]] == ["past", "fepplus"]
    prior, public = p["series"]
    assert prior["values"] == public["values"] == [-5.0, -3.0]
    assert prior["metrics"]["rmse"] == 1.25 and prior["metrics"]["kendall_tau"] == 0.5
    assert not p["deltas"] and "-1.750" in p["note"] and "0.200" in p["note"]
    output = dict(run_id="toy", status="waiting", intro=[], panels=[p], sources=[], notes=[], holds=["missing SE"])
    report.export(tmp_path, output)
    with (tmp_path / "metrics.csv").open() as f:
        saved_row, public_row = csv.DictReader(f)
    assert saved_row["panel"] == "a2a_rbfe_ligands" and saved_row["kendall_tau"] == "0.5"
    assert public_row["rmse"] == "0.0"
    table = (tmp_path / "ligands.md").read_text()
    assert "missing SE" in table
    assert "| a | -5.000 | -5.000 ± 0.100 | +0.000 | -5.000 | +0.000 |" in table
    page = (tmp_path / "accuracy.html").read_text()
    assert "<details>" not in page and "-5.000 ± 0.100" in page
    for arm, key, changed in (("w12", "id", "b"), ("w12", "experiment", -7.0), ("fepplus", "prediction", 0.0)):
        mismatch = copy.deepcopy(archive)
        mismatch["dg"][arm]["rows"][0][key] = changed
        with pytest.raises(ValueError):
            list(report.ligand_panels("a2a", ref, None, None, mismatch))


def test_absolute_offset_is_kept_for_primary_result_and_removed_for_relative_comparison(report, tmp_path):
    exp = {"a": -5.0, "b": -4.0, "c": -2.0}
    ref = {k: dict(exp=y, fepplus=y - 8) for k, y in exp.items()}
    rows = {k: dict(prediction=y + 3, se=0.2, sd=0.4) for k, y in exp.items()}
    primary, relative = report.ligand_panels("test", ref, None, rows)
    assert primary["series"][0]["metrics"]["rmse"] == 3.0 and not primary["deltas"]
    assert relative["series"][0]["metrics"]["rmse"] == pytest.approx(0)
    assert relative["deltas"][0]["rmse_ci95"] == pytest.approx([0.0, 0.0])
    assert relative["series"][0]["metrics"]["kendall_tau"] == 1.0
    output = dict(run_id="toy", status="done", intro=["<escaped>"], panels=[primary, relative],
                  sources=[], notes=[], holds=[])
    report.export(tmp_path, copy.deepcopy(output))
    page = (tmp_path / "accuracy.html").read_text()
    assert "&lt;escaped&gt;" in page and page.count("data:image/png;base64,") == 2
    assert "SD 0.400" in page and "Kendall τ" in page
    assert json.loads((tmp_path / "accuracy.json").read_text())["panels"][0]["series"][0]["metrics"]["rmse"] == 3
    with (tmp_path / "predictions.csv").open() as f:
        records = list(csv.DictReader(f))
    assert len(records) == 9 and float(records[0]["prediction_minus_experiment"]) == 3
    assert records[0]["SD"] == "0.4" and not records[-1]["SD"]


def test_historical_rank_table_uses_existing_centred_statistics_without_predictions(report, tmp_path):
    scores = dict(rmse=4.18, centred_rmse=1.65, centred_rmse_ci95=[1.04, 2.07], pairwise_rmse=2.41,
                  kendall_tau=0.32, tau_ci95=[-0.02, 0.63], spearman=0.49, pearson_r=0.39, pearson_r2=0.15)
    legacy = dict(label="Saved", metrics=scores, published=dict(scores, centred_rmse=1.08))
    table = report.historical("a2a", legacy, ["x", "y"])
    assert [s["metrics"]["rmse"] for s in table["series"]] == [1.65, 1.08]
    assert "mae" not in table["series"][0]["metrics"]
    assert scores["rmse"] == 4.18
    output = dict(run_id="toy", status="done", intro=[], panels=[], historical=[table], sources=[], notes=[], holds=[])
    report.export(tmp_path, output)
    page = (tmp_path / "accuracy.html").read_text()
    assert page.count("<svg ") == 4 and "1.650" in page and "1.080" in page and "4.180" not in page


@pytest.mark.needs("cinnabar")
def test_combined_network_fit_uses_se_and_ligand_order(report):
    ref = {k: dict(exp=y, fepplus=y) for k, y in zip("cba", (-1.0, -2.0, -4.0))}
    rows = {"a~b": dict(prediction=2.0, se=0.1), "b~c": dict(prediction=1.0, se=0.2)}
    p, = report.ligand_panels("test", ref, rows, None)
    assert p["ids"] == list("cba")
    np.testing.assert_allclose(p["series"][0]["values"], [-1.0, -2.0, -4.0])
    assert p["series"][0]["metrics"]["pairwise_rmse"] == pytest.approx(0)
