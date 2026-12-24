"""The GaMD pilot and the two full comparisons. No simulation is run."""
import csv
import json
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "spikes"))
    import gamd_report

    return gamd_report


def test_pilot_scopes_the_commands_and_each_input_file_to_the_same_single_case(report, tmp_path):
    from gamd_pilot import jobs

    from cufep.config.schema import Config
    from cufep.rbfe.config import RbfeConfig

    commands = list(jobs(tmp_path))
    assert len({path for _, _, path, _ in commands}) == len(commands) == 10
    assert sum(cfg["sampling"]["repeats"] for _, cfg, _, _ in commands) == 22
    for case, data, path, command in commands:
        protocol, target, _ = case.split("/")
        name, = report.reference(protocol, target, "pilot")
        assert data["system"]["ligand_names"] == name.split("~")
        if protocol == "abfe":
            assert command == ["cufep", "run", str(path), "--ligand", name]
            assert Config.model_validate(data).sampling.record_torsions
        else:
            assert command == ["cufep", "rbfe", "run", str(path), "--edge", name]
            assert RbfeConfig.model_validate(data).network.edges == [tuple(name.split("~"))]


def write_arm(root, protocol, arm, data):
    directory = root / protocol / "tyk2" / arm
    directory.mkdir(parents=True)
    cfg = {"sampling": {"production_ns": 5, "repeats": 3 if protocol == "abfe" else 1,
                        "rest2": {"scale": 1.5 if arm == "rest2" else 1}, "gamd": {"enabled": arm == "gamd"}}}
    (directory / "resolved_config.yaml").write_text(yaml.safe_dump(cfg))
    (directory / "summary.json").write_text(json.dumps(data))


def split_edges(exp):
    edges = [{"edge": name, "ligand_a": name.split("~")[0], "ligand_b": name.split("~")[1],
              "ddg": y, "se": 0.2, "conditions": {"temperature_K": 298.15},
              "repeats": [{"repeat": 0, "ddg": y}]} for name, y in exp.items()]
    held, = [e for e in edges if e["edge"] == "ejm_55~ejm_54"]
    return held, [e for e in edges if e is not held]


def test_scores_match_ids_keep_flagged_predictions_and_resample_the_same_pairs(report, tmp_path):
    # Opposite errors of varying sizes have equal RMSE on *every paired resample*, even with shuffled records.
    exp = list(report.reference("abfe", "tyk2", "full").items())[:5]
    for arm, sign in [("rest2", 1), ("no_rest2", -1)]:
        rows = []
        for i, (name, value) in enumerate(exp):
            n = 2 if i == 4 and arm == "no_rest2" else 3
            pred = value + sign * i
            rows.append({"ligand": name, "dg_bind": pred, "not_reliable": ["complex"] if i == 3 else [],
                         "repeats": [{"repeat": r, "dg_bind": pred} for r in range(n)]})
        write_arm(tmp_path, "abfe", arm, rows[::-1] if arm == "no_rest2" else rows)
    result = report.compare(tmp_path, "abfe", "tyk2", "full")
    assert result["coverage"] == {"rest2": 5, "no_rest2": 4}
    assert result["common"] == [name for name, _ in exp[:4]]
    assert result["scores"]["no_rest2"]["rmse"] == pytest.approx((14 / 4) ** 0.5)
    assert result["differences"]["rest2 - no_rest2"]["rmse_ci95"] == pytest.approx([0, 0])


def test_full_report_imports_only_the_matching_pilot_rows_once(report, tmp_path):
    pilot, full = tmp_path / "pilot", tmp_path / "full"
    origin = {"commit": "123", "image": "sha256:test"}
    for root, start in ((pilot, 1), (full, 0)):
        root.mkdir()
        (root / "origin.json").write_text(json.dumps(dict(origin, host_gpus=list(range(start, 8)))))
    for arm in ("no_rest2", "rest2"):
        for root, name in ((pilot, "ejm_49"), (full, "jmc_23")):
            write_arm(root, "abfe", arm, [{"ligand": name, "dg_bind": -8, "dg_bind_std": 1.0,
                                           "dg_bind_error": 0.2,
                                           "repeats": [{"repeat": i, "dg_bind": -9 + i} for i in range(3)]}])
    # A prior result for an interrupted unit must not reappear in the paired scores.
    (full / "abfe/tyk2/rest2/not_run.json").write_text(json.dumps({"units": {"jmc_23": "stopped"}}))
    write_arm(pilot, "abfe", "gamd", [{"ligand": "excluded from full"}])
    exp = report.reference("rbfe", "tyk2", "full")
    held, edges = split_edges(exp)
    for arm in ("rest2", "gamd"):
        write_arm(pilot, "rbfe", arm, {"edges": [held]})
        write_arm(full, "rbfe", arm, {"edges": edges})
    report.report(full, "full", pilot_root=pilot)
    result = json.loads((full / "full.json").read_text())
    groups = {g["protocol"]: g for g in result["groups"] if g["target"] == "tyk2"}
    assert groups["abfe"]["common"] == ["ejm_49"]
    assert groups["abfe"]["excluded"]["jmc_23"] == {"rest2": "stopped"}
    assert groups["rbfe"]["common"] == list(exp)
    assert groups["rbfe"]["scores"]["gamd"]["network"]["centred_dg"]["rmse"] == pytest.approx(0)
    assert groups["rbfe"]["dg"]["gamd"]["scores"] == groups["rbfe"]["scores"]["gamd"]["network"]["centred_dg"]
    assert groups["rbfe"]["differences"]["gamd - rest2"]["rmse_ci95"] == [0, 0]
    rows = list(csv.DictReader((full / "full.csv").open()))
    assert len(rows) == 2 * (16 + 17 + 22 + 21)
    assert all(row["arm"] != "gamd" for row in rows if row["protocol"] == "abfe")
    assert sum(row["source"] == "pilot" for row in rows) == 8
    with (full / "full_dg.csv").open() as f:
        dg = list(csv.DictReader(f))
    assert list(dg[0]) == ["protocol", "target", "id", "arm", "experiment", "prediction", "error", "se", "sd"]
    assert all(r["sd"] == "" for r in dg if r["protocol"] == "rbfe")
    assert all((r["se"], r["sd"]) == ("0.2", "1.0") for r in dg if r["protocol"] == "abfe")
    assert len([r for r in dg if r["protocol"] == "rbfe"]) == 2 * 16
    assert [(r["id"], r["prediction"]) for r in dg if r["protocol"] == "abfe" and r["arm"] == "rest2"] == [
        ("ejm_49", "-8")]
    assert "stopped" in (full / "full.md").read_text() and (full / "full.png").is_file()
    assert not (pilot / "full.json").exists()
    # The held-out directed edge cannot also be in the remainder.
    (full / "rbfe/tyk2/gamd/summary.json").write_text(json.dumps({"edges": [*edges, held]}))
    with pytest.raises(ValueError, match="ejm_55~ejm_54"):
        report.report(full, "full", pilot_root=pilot)
    (pilot / "origin.json").write_text(json.dumps(dict(origin, image="other")))
    with pytest.raises(ValueError, match="image"):
        report.report(full, "full", pilot_root=pilot)


def test_rbfe_only_reads_both_targets_and_leaves_combined_and_pilot_reports_alone(report, tmp_path):
    pilot, full = tmp_path / "pilot", tmp_path / "full"
    for root in (pilot, full):
        # Even a broken ABFE input must not affect this report.
        write_arm(root, "abfe", "rest2", [{"ligand": "invalid"}])
        (root / "origin.json").write_text(json.dumps({"commit": "123", "image": "test"}))
    (full / "full.csv").write_text("existing")
    held, edges = split_edges(report.reference("rbfe", "tyk2", "full"))
    for arm in ("rest2", "gamd"):
        write_arm(pilot, "rbfe", arm, {"edges": [held]})
        write_arm(full, "rbfe", arm, {"edges": edges})
    with pytest.raises(ValueError, match="--scope full"):
        report.report(full, protocol="rbfe")
    report.report(full, "full", pilot_root=pilot, protocol="rbfe")
    groups = json.loads((full / "rbfe.json").read_text())["groups"]
    assert {(g["protocol"], g["target"]) for g in groups} == {("rbfe", "tyk2"), ("rbfe", "a2a")}
    for filename, count in (("rbfe.csv", 2 * (22 + 21)), ("rbfe_dg.csv", 2 * 16)):
        with (full / filename).open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == count and all(r["protocol"] == "rbfe" for r in rows)
    text = (full / "rbfe.md").read_text()
    assert "ABFE" not in text and "GaMD - REST2" in text
    assert (full / "rbfe.png").read_bytes().startswith(b"\x89PNG")
    assert (full / "full.csv").read_text() == "existing" and not (full / "full.json").exists()
    assert not (pilot / "rbfe.json").exists() and not (full / "pilot.json").exists()


def test_full_arm_ligand_dg_includes_pilot_while_other_arm_is_pending(report, tmp_path):
    # A +1.6 kcal/mol offset on one ligand becomes +1.5 after matching the mean over 16 ligands.
    pilot, full = tmp_path / "pilot", tmp_path / "full"
    exp = report.reference("rbfe", "tyk2", "full")
    offset = {"ejm_55": 1.6}
    for name in exp:
        a, b = name.split("~")
        exp[name] += offset.get(b, 0) - offset.get(a, 0)
    held, edges = split_edges(exp)
    write_arm(pilot, "rbfe", "rest2", {"edges": [held]})
    for arm in ("rest2", "gamd"):
        write_arm(full, "rbfe", arm, {"edges": edges})
    result = report.compare(full, "rbfe", "tyk2", "full", pilot)
    # Common edges still connect every ligand. Only REST2 has the entire network.
    assert result["scores"]["gamd"]["network"]["centred_dg"] is not None
    assert not result["dg"]["gamd"]["rows"] and result["dg"]["gamd"]["scores"] is None
    dg = result["dg"]["rest2"]
    assert dg["scores"]["rmse"] == pytest.approx(0.15 ** 0.5)
    assert dg["scores"]["mue"] == pytest.approx(3.0 / 16)
    assert len(dg["rows"]) == 16
    for row in dg["rows"]:
        assert row["se"] > 0
        assert row["error"] == pytest.approx(offset.get(row["id"], 0) - 0.1)
        assert row["prediction"] == pytest.approx(row["experiment"] + row["error"])
    assert "ejm_55 | rest2 | -9.210 | -7.710 | 1.500" in report.markdown("full", [result])


@pytest.mark.parametrize("problem", ["inconsistent_edges", "temperature", "zero_se"])
def test_incompatible_network_keeps_the_raw_edge_comparison(report, tmp_path, problem):
    pilot, full = tmp_path / "pilot", tmp_path / "full"
    exp = report.reference("rbfe", "tyk2", "full")
    held, edges = split_edges(exp)
    summary = {"edges": edges}
    if problem == "inconsistent_edges":
        summary["inconsistent_edges"] = ["different protein input"]
    elif problem == "temperature":
        held["conditions"]["temperature_K"] = 310
    else:
        held["se"] = 0
    for arm in ("rest2", "gamd"):
        write_arm(pilot, "rbfe", arm, {"edges": [held]})
        write_arm(full, "rbfe", arm, summary)
    group = report.compare(full, "rbfe", "tyk2", "full", pilot)
    assert len(group["scores"]) == 2
    assert all(not dg["rows"] and dg["reason"] for dg in group["dg"].values())
    for score in group["scores"].values():
        assert score["rmse"] == 0 and score["n"] == len(exp)
        assert score["network"]["centred_dg"] is None
        assert not score["network"]["cycles"] and score["network"]["reason"]


def test_pilot_and_remaining_edges_must_identify_the_same_molecule(report, tmp_path):
    rows = []
    for source, edge in [("pilot", "ejm_55~ejm_54"), ("full", "ejm_42~ejm_54")]:
        prep = tmp_path / source / "rbfe/tyk2/rest2/edges" / edge / "prep"
        prep.mkdir(parents=True)
        (prep / "prep.json").write_text(json.dumps({"made_from": {"ligand_b": f"digest-{source}"}}))
        rows.append({"id": edge, "arm": "rest2", "prediction": 1, "se": 0.2, "source": source,
                     "inconsistent_edges": [], "conditions": {}})
    network = report.network_scores("tyk2", rows, tmp_path / "full", tmp_path / "pilot")
    assert "ligand ejm_54" in network["reason"]


def test_pilot_report_uses_raw_directed_edges_and_shows_missing_arms(report, tmp_path):
    name = "ejm_55~ejm_54"
    edge = {"edge": name, "ligand_a": "ejm_55", "ligand_b": "ejm_54", "ddg": 1.25, "se": 0.2,
            "repeats": [{"repeat": 0, "ddg": 1.25}]}
    write_arm(tmp_path, "rbfe", "rest2", {"edges": [edge]})
    report.report(tmp_path)
    with (tmp_path / "pilot.csv").open() as f:
        rest2, gamd = [row for row in csv.DictReader(f) if row["id"] == name]
    assert float(rest2["error"]) == pytest.approx(1.25 - (-1.32))
    assert gamd["complete"] == "False" and gamd["prediction"] == ""
    group = json.loads((tmp_path / "pilot.json").read_text())["groups"][2]
    assert not group["common"] and not group["scores"]
    assert "dg" not in group and not (tmp_path / "pilot_dg.csv").exists()
    assert name in (tmp_path / "pilot.md").read_text()
    assert (tmp_path / "pilot.png").read_bytes().startswith(b"\x89PNG")


def test_interrupted_arm_keeps_diagnostics_and_counts_each_part_of_the_md_once(report, tmp_path):
    from gamd_pilot import jobs

    _, data, _, _ = next(j for j in jobs(tmp_path) if j[0] == "abfe/a2a/gamd")
    run = tmp_path / "abfe" / "a2a" / "gamd"
    path = run / "4k" / "repeat_0" / "complex"
    path.mkdir(parents=True)
    (run / "resolved_config.yaml").write_text(yaml.safe_dump(data))
    result = {"production_ns": 5, "n_states": 5, "n_iterations_stored": 2400,
              "analysis": {"n_iterations_used": 2000, "round_trips": 3}, "quality": {"samples": {"counted": 43}},
              "gamd": {"calibration_ps": 1000, "n_calibrated": 3}}
    provenance = {"start_configurations": "walk", "initial_windows": {"discharge": 2, "vanish": 2},
                  "walk_ps": 10, "windows_simulated": 5, "window_ps_integrated": 100, "equilibration_ps_integrated": 50}
    (path / "result.json").write_text(json.dumps(result))
    (path / "schedule.yaml").write_text(yaml.safe_dump({"provenance": provenance}))
    group = report.compare(tmp_path, "abfe", "a2a", "pilot")
    assert not group["common"] and not group["projected_full_md_ns"]
    row, = [r for r in group["rows"] if r["arm"] == "gamd"]
    assert row["prediction"] is None
    leg = row["legs"]["0/complex"]
    assert leg["round_trips"] == 3
    md = leg["md_ns"]
    assert md["production"] == 25 and md["hrex_including_production"] == 30
    assert md["setup"] == pytest.approx(0.005 + 0.25 + 2 * 0.5 + 10 + 4 * 3)
    assert md["total"] == pytest.approx(md["setup"] + 30 + 3 + 0.78)
    assert "30.000 | 3.000" in report.markdown("pilot", [group])
