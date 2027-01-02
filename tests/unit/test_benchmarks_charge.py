"""End-to-end checks of the public, state-resolved map without MD."""
from __future__ import annotations

import csv
import json
import shutil

import numpy as np
import pytest
import yaml

from cufep.analysis.mbar import KCAL, R_GAS
from cufep.benchmarks import configs, relative, runner
from cufep.benchmarks.audit import audit
from cufep.benchmarks.populations import compounds, log_populations
from cufep.benchmarks.published import directed_map, files, state_table
from cufep.benchmarks.runner import benchmark_entry
from cufep.rbfe.charge import prep_digest
from cufep.rbfe.prep import edge_made_from, edge_name
from cufep.rbfe.run import edge_result, experiment_of, ligands_of
from cufep.workflow import WorkflowError, analysis_record, planned_iterations, record_digest

NAME = "jnk1_charge"
pytestmark = pytest.mark.needs("openff.toolkit", "rdkit")


@pytest.mark.parametrize("name", [NAME, "cdk2_charge", "a2a_charge_4o", "a2a_charge_4f", "a2a_charge_4e"])
def test_assays_stay_out_of_state_estimates(name):
    cfg = relative.benchmark_rbfe_config(name, "full")
    assert not relative.experiment(name) and not experiment_of(cfg, ligands_of(cfg))
    assert cfg.network.edges == [(e["ligand_a"], e["ligand_b"]) for e in relative.published_edges(name).values()]
    if name.startswith("a2a"):
        a, b = cfg.network.edges[0]
        assert cfg.membrane.in_complex_leg and b.endswith("deprotonated")
        charges = {lig.name: lig.formal_charge for lig in ligands_of(cfg)}
        assert (charges[a], charges[b]) == (0, -1)


def test_directed_public_map_and_resume(tmp_path):
    entry = benchmark_entry(NAME, "rbfe")
    cfg = relative.benchmark_rbfe_config(NAME, "full")
    edges = list(directed_map(entry))
    assert cfg.network.edges == edges
    assert cfg.network.edges[-1] == ("19b_charg", "19a_charg")
    assert relative.experiment(NAME) == {}  # state affinities are not experimental observables
    folder = configs.write_files(NAME, "rbfe", "full", tmp_path)
    index = configs.read_index(tmp_path)
    _, parts, errors = configs.load_files(tmp_path, index)
    assert not errors
    assert [cfg.network.edges[0] for _, cfg in parts] == edges
    assert all(cfg.system.ligand_names == list(cfg.network.edges[0]) for _, cfg in parts)
    with pytest.raises(ValueError, match="inputs changed"):
        configs.load_files(tmp_path, {**index, "input_sha256": {}})
    with pytest.raises(ValueError, match="conflicts with run pH"):
        configs.set_configuration(NAME, "rbfe", "full", tmp_path, {"thermodynamics": {"ph": 8.0}})
    whole = yaml.safe_load((folder / "set.yaml").read_text())
    whole["network"]["edges"][0].reverse()
    (folder / "set.yaml").write_text(yaml.safe_dump(whole))
    with pytest.raises(ValueError, match="complete directed"):
        configs.load_files(tmp_path, index)
    with pytest.raises(ValueError, match="fixed by"):
        configs.set_configuration(NAME, "rbfe", "full", tmp_path, {"network": {"edges": None}})


def test_static_audit_and_bad_edge(tmp_path):
    folder = tmp_path / "charge_annhil"
    folder.mkdir()
    entry = benchmark_entry(NAME, "rbfe")
    for key in ("protein", "original_sdf", "rbfe_edges"):
        shutil.copy(files(entry)[key], folder)
    result = audit(tmp_path)
    assert result["totals"]["charge_change"] == 5
    assert result["maps"]["charge_annhil/jnk1"]["edges"][-1]["delta_q"] == 2
    path = folder / "jnk1_edges.csv"
    path.write_text(path.read_text().replace("19a_neu", "unlisted"))
    with pytest.raises(ValueError, match="absent from the SDF"):
        audit(tmp_path)


def test_published_receptor_settings_and_absolute_coverage(tmp_path):
    directory = tmp_path / "thrombin"
    configs.write_files("thrombin_core", "abfe", "full", directory)
    cfg, parts, errors = configs.load_files(directory, configs.read_index(directory))
    assert not errors and len(parts) == 11
    assert cfg.forcefield.cofactor_chains == ["I"] and cfg.forcefield.cofactor_charges == "am1bcc-nagl"
    assert cfg.alchemy.charge_change == "counterion" and cfg.sampling.repeats == 3
    assert all(cfg.sampling.production(leg) == 10 for leg in ("complex", "solvent"))
    (directory / "summary.json").write_text(json.dumps([{"ligand": "6a", "n_repeats": 0}]))
    assert "Accuracy comparison withheld" in runner.report("thrombin_core", directory)
    with pytest.raises(ValueError, match="phosphorylation"):
        configs.set_configuration("cdk2_charge", "rbfe", "full", tmp_path, {"forcefield": {"phosphorylated": False}})
    with pytest.raises(ValueError, match="membrane"):
        configs.set_configuration("a2a_charge_4e", "rbfe", "full", tmp_path, {"membrane": {"enabled": False}})


def test_protonation_populations_and_full_covariance(tmp_path):
    entry = benchmark_entry(NAME, "rbfe")
    t = state_table(entry)
    lp = log_populations(t, files(entry)["pka"])
    assert np.exp(lp["19a_charg"]) == pytest.approx(1 / (1 + 10**(7.2 - 9.46)))
    assert np.exp(lp["19b_charg"]) == pytest.approx(1 / (1 + 10**(2.13 - 7.2)))
    assert lp["6a"] == 0
    with pytest.raises(ValueError, match="missing population"):
        log_populations(t, None)

    # A 1:1 solution mixture with association constants 1 and 3 has K=2.
    kt = R_GAS * 300 / KCAL
    t = {s: {"parent": s[0], "exp_dg_kcal_mol": 0} for s in ("a1", "a2", "b1")}
    lp = {"a1": -np.log(2), "a2": -np.log(2), "b1": 0}
    f = np.array([0, -kt * np.log(3), 0])
    cov = np.array([[2, 1, 0], [1, 4, 1], [0, 1, 3]])
    labels, values, out = compounds(list(t), f, cov, t, lp, 300)
    assert labels == ["a", "b"]
    np.testing.assert_allclose(values, kt * np.log(2) * np.array([-0.5, 0.5]))
    gradient = np.array([0.25, 0.75, -1]) / 2
    np.testing.assert_allclose(out, (gradient @ cov @ gradient) * np.array([[1, -1], [-1, 1]]))
    _, shifted, shifted_cov = compounds(list(t), f + 1e3, cov + 2, t, lp, 300)
    np.testing.assert_allclose(shifted, values)
    np.testing.assert_allclose(shifted_cov, out)


def _results(tmp_path, **settings):
    """A synthetic run with the public map, the same preparation record and the normal leg combiner."""
    entry = benchmark_entry(NAME, "rbfe")
    table = state_table(entry)
    exp = {s: float(row["exp_dg_kcal_mol"]) for s, row in table.items()}
    configs.write_files(NAME, "rbfe", "full", tmp_path, settings=settings)
    cfg, _, _ = configs.load_files(tmp_path, configs.read_index(tmp_path))
    (tmp_path / "resolved_config.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    samples = cfg.sampling
    ligands = {lig.name: lig for lig in ligands_of(cfg)}
    rows = []
    for a, b in directed_map(entry):
        name = edge_name(a, b)
        edge = tmp_path / "edges" / name
        (edge / "prep").mkdir(parents=True)
        made = edge_made_from(cfg, ligands[a], ligands[b], cfg.solvation.box_shape)
        prepared = {"made_from": made, "legs": {}}
        if "charge" in made:
            for leg in ("complex", "solvent"):
                for end in ("a", "b"):
                    for suffix in ("_system.xml", "_topology.json", ".npz"):
                        (edge / "prep" / f"{leg}_{end}{suffix}").write_bytes(b"synthetic")
                qa, qb = made["charge"]["formal_charges_e"]
                atoms = [] if made["charge"]["method"] == "none" else list(range(abs(qb - qa) if qa != qb else abs(qa)))
                item = {"charge": dict(made["charge"], atoms=atoms), "mapping": {}}
                item["charge_sha256"] = prep_digest(edge / "prep", leg, item)
                prepared["legs"][leg] = item
        (edge / "prep/prep.json").write_text(json.dumps(prepared))
        for repeat in range(samples.repeats):
            for leg in ("complex", "solvent"):
                component = edge / f"repeat_{repeat}" / leg
                component.mkdir(parents=True)
                steps = planned_iterations(samples.time_per_iteration_ps, 2, samples.equilibration(leg),
                                           samples.production(leg))
                dg = exp[b] - exp[a] + 0.1 * repeat if leg == "complex" else 0
                excluded = 10 if cfg.analysis.detect_equilibration else 0
                used = steps.n_production - excluded
                result = {"edge": name, "repeat": repeat, "leg": leg, "backend": cfg.backend.name,
                          "temperature_K": cfg.thermodynamics.temperature_K,
                          "prepared_systems_sha256": record_digest(made), "analysis_record": analysis_record(cfg),
                          "analysis": {"n_iterations_used": used},
                          "equilibration_detected": {"iterations": excluded} if excluded else None,
                          "timestep_fs": 2, "production_ns": used * steps.iteration_ps / 1000,
                          "n_iterations_stored": steps.n_production + steps.n_equilibration,
                          "n_equilibration_iterations": steps.n_equilibration, "n_states": 12,
                          "quality": {"overlap": {"ok": True, "lowest": 0.1}, "samples": {"ok": True, "counted": 80}},
                          "dummy_bonded_terms": "separated", "water_moves": {"enabled": False},
                          "delta_g": dg * KCAL, "delta_g_error": 0.1 * KCAL}
                if "charge" in made:
                    sites = prepared["legs"][leg]["charge"]
                    metric = {"min": 1., "mean": 1., "max": 1., "count": used}
                    row = [{"separation_nm": metric, "z_nm": metric} for _ in sites["atoms"]]
                    windows = [{"lambda": i / 11, "rest2_scale": 1., "total_charge_e": 0.} for i in range(12)]
                    result["charge"] = {"sites": sites, "windows": windows, "distances": [row] * 12 if row else None}
                (component / "result.json").write_text(json.dumps(result))
        rows.append(edge_result(edge, a, b, samples.repeats))
    summary = {"ligands": list(table), "edges": rows}
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    return summary


def test_no_combination_of_damaged_charged_results_without_samples(tmp_path):
    summary = _results(tmp_path)
    row = next(r for r in summary["edges"]
               if r["repeats"][0]["sampling_diagnostics"]["complex"].get("charge", {}).get("distances"))
    edge = tmp_path / "edges" / row["edge"]
    file = edge / "repeat_0/complex/result.json"
    original = file.read_text()
    for field, value in (("total_charge_e", .5), ("total_charge_e", None), ("distances", []), ("windows", [])):
        result = json.loads(original)
        if field == "total_charge_e":
            result["charge"]["windows"][4][field] = value
        else:
            result["charge"][field] = value
        file.write_text(json.dumps(result))
        with pytest.raises(WorkflowError, match="charged"):
            edge_result(edge, row["ligand_a"], row["ligand_b"], len(row["repeats"]))


def test_map_report_aggregates_exact_network_and_withholds_incomplete(tmp_path):
    summary = _results(tmp_path, thermodynamics={"temperature_K": 306.0}, analysis={"detect_equilibration": True})
    relative.report(NAME, tmp_path)
    result = json.loads((tmp_path / "rbfe_report.json").read_text())
    assert result["complete"] and len(result["compounds"]) == 3, result["comparison_withheld"]
    assert result["temperature_K"] == 306 and result["ph"] == 7.2
    for row in result["compounds"]:
        assert row["cuFEP"] == pytest.approx(row["experiment"])
    assert all(row["experiment"] is None for row in result["edges"])
    assert result["compound_metrics"]["rmse"] == pytest.approx(0)
    assert len(result["cycles"]) == 4
    assert all(c["sum_kcal_mol"] == pytest.approx(0) for c in result["cycles"])
    # One missing edge still leaves this graph connected.
    summary["edges"].pop()
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    assert "7/8" in relative.report(NAME, tmp_path)
    with (tmp_path / "rbfe_report_edges.csv").open() as fh:
        retained = list(csv.DictReader(fh))
    assert len(retained) == 8 and retained[-1]["missing"]
    assert not json.loads((tmp_path / "rbfe_report.json").read_text())["complete"]


def test_absolute_report_excludes_stale_results_after_restart(tmp_path, monkeypatch):
    from cufep.benchmarks import map_report

    name = "thrombin_core"
    folder = configs.write_files(name, "abfe", "full", tmp_path)
    shutil.copy(folder / "set.yaml", tmp_path / "resolved_config.yaml")
    summary = [{"ligand": lig, "n_repeats": 3, "dg_bind": ref["exp"] + 0.75}
               for lig, ref in runner.read_reference(name).items()]
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    # The previously finished legs and preparation still agree with the previous summary.
    counts = {row["ligand"]: 75 for row in summary}
    monkeypatch.setattr(map_report, "check_absolute_results", lambda root, summary, cfg: counts)
    assert map_report.check_absolute(name, tmp_path, summary) == counts
    (tmp_path / "benchmark_report.png").write_bytes(b"previous plot")
    record = tmp_path / "not_run.json"
    record.write_text(json.dumps({"units": {"6a": "its run began and did not end"}}))
    with pytest.raises(ValueError, match="6a"):
        map_report.check_absolute(name, tmp_path, summary)
    text = runner.report(name, tmp_path)
    assert "Accuracy comparison withheld" in text and "10/11" in text and "did not end" in text
    assert "Agreement with experiment" not in text and not (tmp_path / "benchmark_report.png").exists()
    with (tmp_path / "benchmark_report.csv").open() as fh:
        rows = {row["ligand"]: row for row in csv.DictReader(fh)}
    assert not rows["6a"]["cufep"] and rows["6b"]["cufep"]
    record.write_text(json.dumps({"units": []}))
    text = runner.report(name, tmp_path, write=False)
    assert "Accuracy comparison withheld" in text and "0/11" in text and "not_run.json" in text
    record.write_text(json.dumps({"units": {}}))
    assert map_report.check_absolute(name, tmp_path, summary) == counts
    summary[0]["failed_in_this_run"] = ["leg failed"]
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    assert "Accuracy comparison withheld" in runner.report(name, tmp_path, write=False)
