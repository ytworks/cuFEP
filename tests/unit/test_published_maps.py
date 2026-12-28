"""End-to-end checks of the public, state-resolved map without MD."""
from __future__ import annotations

import csv
import json
import shutil

import numpy as np
import pytest
import yaml

from cufep.analysis.mbar import KCAL, R_GAS
from cufep.benchmarks import configs, relative, reuse
from cufep.benchmarks.audit import audit
from cufep.benchmarks.populations import compounds, log_populations
from cufep.benchmarks.published import directed_map, files, inputs, state_table
from cufep.rbfe.prep import edge_made_from, edge_name
from cufep.rbfe.run import edge_result, ligands_of
from cufep.workflow import analysis_record, planned_iterations, record_digest

NAME = "jnk1_charge"


def test_preview_uses_settings_for_absolute_and_relative_without_creating_a_run(tmp_path, monkeypatch):
    from click.testing import CliRunner

    from cufep.cli import main

    monkeypatch.chdir(tmp_path)
    extra = tmp_path / "production.yaml"
    extra.write_text("sampling: {production_ns: 8.5}\n")
    for name, protocol, tier, size in (("tyk2", "abfe", "subset", "5 ligand(s)"),
                                       (NAME, "rbfe", "full", "8 edge(s)")):
        result = CliRunner().invoke(main, ["benchmark", "plan", name, "--tier", tier, "--protocol", protocol,
                                           "--settings", str(extra)])
        assert result.exit_code == 0, result.output
        assert size in result.output and "complex 8.5 ns, solvent 8.5 ns" in result.output
    assert list(tmp_path.iterdir()) == [extra]


def test_full_absolute_summary_must_match_each_leg(tmp_path, monkeypatch):
    """Exercise the report without downloading or redistributing the third-party holo structures."""
    from types import SimpleNamespace

    from test_workflow import _leg_result

    from cufep import workflow
    from cufep.benchmarks import map_report, runner
    from cufep.config.schema import Config

    name = "thrombin_abfep_holo"
    cfg = Config.model_validate({"system": {"protein": "p", "ligand": "l", "cofactor_chains": ["I"]},
                                 "forcefield": {"cofactor_charges": "am1bcc-nagl"},
                                 "alchemy": {"charge_change": "counterion"}, "backend": {"name": "openmm"},
                                 "sampling": {"rest2": {"region": "ligand"}, "production_ns": 5.0}})
    (tmp_path / "resolved_config.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    index = {"benchmark": name, "protocol": "abfe", "tier": "full"}
    monkeypatch.setattr(configs, "read_index", lambda _: index)
    monkeypatch.setattr(configs, "load_files", lambda *_: (cfg, [], []))
    monkeypatch.setattr(map_report, "validate_selection", lambda *_: None)
    monkeypatch.setattr(runner, "benchmark_config", lambda *_: cfg)
    monkeypatch.setattr(workflow, "ligands_of_run", lambda _: [SimpleNamespace(name="L")])
    ion = {"formal_charge_e": 1, "ion": "Cl", "sigma_nm_epsilon_kj_mol": [0.4, 0.1]}
    prep = {"made_from": {"L": 1}, "counterion": {"complex": ion, "solvent": ion}}
    monkeypatch.setattr(workflow, "check_prepared", lambda *_, **kw: prep)
    folder = workflow.ligand_directories(tmp_path, ["L"])["L"]
    for repeat in range(3):
        for leg in ("complex", "solvent"):
            steps = planned_iterations(cfg.sampling.time_per_iteration_ps, 2, cfg.sampling.equilibration(leg), 5.0)
            result = _leg_result(40 + repeat if leg == "complex" else 20, leg=leg)
            result.update(ligand="L", repeat=repeat, counterion=ion, timestep_fs=2,
                          temperature_K=cfg.thermodynamics.temperature_K, analysis_record=analysis_record(cfg),
                          prepared_systems_sha256=record_digest(prep["made_from"]), delta_g_error=0.4,
                          n_iterations_stored=steps.n_equilibration + steps.n_production,
                          n_equilibration_iterations=steps.n_equilibration, water_moves={"enabled": False})
            path = folder / f"repeat_{repeat}" / leg / "result.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(result))

    def rows():
        return [workflow.combine_ligand(folder, "L", 3, cfg, publish=False)]

    original = rows()
    map_report.check_absolute(name, tmp_path, original)
    from cufep import solvent_reuse
    from cufep.benchmarks import reuse

    (tmp_path / "summary.json").write_text(json.dumps(original))
    (folder / "prep").mkdir()
    (folder / "prep/prep.json").write_text(json.dumps(prep))
    monkeypatch.setattr(reuse, "_validated_samples", lambda unit, cfg, data, **kw: data)
    paired = solvent_reuse._absolute_control(tmp_path, cfg)
    assert paired[0]["solvent_dg"] == pytest.approx(20 / 4.184)
    assert paired[0]["complex_dg"] == pytest.approx(-40 / 4.184)
    result["production_ns"] = 0.01
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match="differs from the leg results"):
        map_report.check_absolute(name, tmp_path, original)
    with pytest.raises(ValueError, match="production differs"):
        map_report.check_absolute(name, tmp_path, rows())
    path.unlink()
    with pytest.raises(ValueError, match="incomplete repeats"):
        map_report.check_absolute(name, tmp_path, original)


def test_directed_public_map_and_resume(tmp_path):
    entry = inputs(NAME, "rbfe")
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
    entry = inputs(NAME, "rbfe")
    for key in ("protein", "ligands", "published_edges"):
        shutil.copy(files(entry)[key], folder)
    result = audit(tmp_path)
    assert result["totals"]["charge_change"] == 5
    assert result["maps"]["charge_annhil/jnk1"]["edges"][-1]["delta_q"] == 2
    path = folder / "jnk1_edges.csv"
    path.write_text(path.read_text().replace("19a_neu", "unlisted"))
    with pytest.raises(ValueError, match="absent from the SDF"):
        audit(tmp_path)


def test_changed_code_refuses_published_run_before_preparation(tmp_path, monkeypatch):
    configs.write_files(NAME, "rbfe", "full", tmp_path)
    monkeypatch.setattr(reuse, "implementation_digest", lambda: "new build")
    with pytest.raises(configs.BenchmarkFilesError, match="implementation changed"):
        configs.run_files(tmp_path)
    assert not (tmp_path / "edges").exists()


def test_protonation_populations_and_full_covariance(tmp_path):
    entry = inputs(NAME, "rbfe")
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
    entry = inputs(NAME, "rbfe")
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
        (edge / "prep/prep.json").write_text(json.dumps({"made_from": made}))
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
                          "quality": {"overlap": {"ok": True, "lowest": 0.1}, "samples": {"ok": True}},
                          "dummy_bonded_terms": "separated", "water_moves": {"enabled": False},
                          "delta_g": dg * KCAL, "delta_g_error": 0.1 * KCAL}
                (component / "result.json").write_text(json.dumps(result))
        rows.append(edge_result(edge, a, b, samples.repeats))
    summary = {"ligands": list(table), "edges": rows}
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    return summary


def test_map_report_aggregates_exact_network_and_withholds_incomplete(tmp_path):
    summary = _results(tmp_path, thermodynamics={"temperature_K": 306.0}, analysis={"detect_equilibration": True})
    relative.report(NAME, tmp_path)
    result = json.loads((tmp_path / "rbfe_report.json").read_text())
    assert result["complete"] and len(result["compounds"]) == 3
    assert result["temperature_K"] == 306 and result["ph"] == 7.2
    for row in result["compounds"]:
        assert row["cuFEP"] == pytest.approx(row["experiment"])
    assert all(row["experiment"] is None for row in result["edges"])
    # One missing edge still leaves this graph connected.
    summary["edges"].pop()
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    assert "7/8" in relative.report(NAME, tmp_path)
    with (tmp_path / "rbfe_report_edges.csv").open() as fh:
        retained = list(csv.DictReader(fh))
    assert len(retained) == 8 and retained[-1]["missing"]
    assert not json.loads((tmp_path / "rbfe_report.json").read_text())["complete"]


def test_missing_repeat_despite_every_edge_having_an_estimate(tmp_path):
    summary = _results(tmp_path, sampling={"repeats": 2})
    first = summary["edges"][0]
    edge = tmp_path / "edges" / first["edge"]
    (edge / "repeat_1/solvent/result.json").unlink()
    summary["edges"][0] = edge_result(edge, first["ligand_a"], first["ligand_b"], 2)
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    text = relative.report(NAME, tmp_path)
    assert "8/8" in text and "withheld" in text and "RMSE" not in text
    result = json.loads((tmp_path / "rbfe_report.json").read_text())
    assert not result["complete"] and "repeat" in result["edges"][0]["missing"]


@pytest.mark.parametrize("change", ["smoke", "short_protocol", "short_result", "pka", "temperature", "stale_summary",
                                    "unexpected_water_swap", "unexpected_gcncmc", "altered_plan"])
def test_complete_map_does_not_certify_its_protocol(tmp_path, change):
    settings = {}
    if change == "short_protocol":
        settings["sampling"] = {"production_ns": {"complex": 5.0, "solvent": 0.01}}
    if change == "pka":
        settings["thermodynamics"] = {"ph": 7.0}
    summary = _results(tmp_path, **settings)
    first = summary["edges"][0]
    if change == "altered_plan":
        path = tmp_path / "configs/set.yaml"
        data = yaml.safe_load(path.read_text())
        data["alchemy"]["topology"] = "septop"
        data["lambda_schedule"]["adaptive"]["bar_iterations"] = 2
        path.write_text(yaml.safe_dump(data))
    if change == "unexpected_gcncmc":
        for i, edge in enumerate(summary["edges"]):
            folder = tmp_path / "edges" / edge["edge"]
            path = folder / "repeat_0/complex/result.json"
            leg = json.loads(path.read_text())
            leg["water_moves"] = {"enabled": True, "ncmc": {"stages": 40, "steps_per_stage": 4},
                                  "excess_chemical_potential_kcal_per_mol": -6.09, "standard_volume_nm3": 0.030345}
            path.write_text(json.dumps(leg))
            summary["edges"][i] = edge_result(folder, edge["ligand_a"], edge["ligand_b"], 1)
        (tmp_path / "summary.json").write_text(json.dumps(summary))
    if change == "smoke":
        index = configs.read_index(tmp_path)
        (tmp_path / "configs/benchmark.yaml").write_text(yaml.safe_dump(dict(index, tier="smoke")))
    if change in {"temperature", "short_result", "unexpected_water_swap"}:
        result = tmp_path / "edges" / first["edge"] / "repeat_0/complex/result.json"
        data = json.loads(result.read_text())
        if change == "temperature":
            data["temperature_K"] += 2
        elif change == "unexpected_water_swap":
            data["water_swap"] = {"attempted_into_the_sphere": [3] * 12}
        else:
            data["production_ns"] = 0.01
        result.write_text(json.dumps(data))
    if change == "stale_summary":
        first["ddg"] += 0.5
        (tmp_path / "summary.json").write_text(json.dumps(summary))
    text = relative.report(NAME, tmp_path)
    assert "8/8" in text and "withheld" in text and "RMSE" not in text
    record = json.loads((tmp_path / "rbfe_report.json").read_text())
    assert not record["complete"] and all(row["cuFEP"] is None for row in record["compounds"])


@pytest.mark.parametrize("repeats", [1, 2])
def test_paired_difference_cancels_verified_shared_solvent(tmp_path, monkeypatch, repeats):
    summary = _results(tmp_path, sampling={"repeats": repeats})
    index = configs.read_index(tmp_path)
    provenance = {k: index[k] for k in ("benchmark", "input_sha256", "implementation_sha256")}
    records = []
    for edge in summary["edges"]:
        for i, row in enumerate(edge["repeats"]):
            records.append({"edge": edge["edge"], "repeat": i, "samples_sha256": "same",
                            "solvent_dg_kcal_mol": row["solvent_dg"], "solvent_se_kcal_mol": row["solvent_se"],
                            "complex_dg_kcal_mol": row["complex_dg"] - (2 + i), "complex_se_kcal_mol": 0.2})
    path = tmp_path / "edges/solvent_source.json"
    path.write_text(json.dumps({**provenance, "source": "/control", "shared_solvent": records}))
    monkeypatch.setattr(reuse, "samples_digest", lambda hrex: "same")
    assert "/control" in relative.report(NAME, tmp_path)
    result = json.loads((tmp_path / "rbfe_report.json").read_text())
    assert result["shared_solvent"]["verified"]
    pair = result["edges"][0]
    assert pair["difference_from_control"] == pytest.approx(2 if repeats == 1 else 2.5)
    if repeats == 1:
        assert pair["difference_se"] is None
    else:
        assert pair["difference_se"] == pytest.approx(0.5)
    assert pair["shared_solvent_variance"] == pytest.approx(0.1 ** 2 / repeats)

    # The metadata still lists a shared leg, but its samples have since changed.
    monkeypatch.setattr(reuse, "samples_digest", lambda hrex: "different")
    assert "Paired differences are withheld" in relative.report(NAME, tmp_path)
    result = json.loads((tmp_path / "rbfe_report.json").read_text())
    assert not result["shared_solvent"]["verified"]
    assert all("difference_from_control" not in edge for edge in result["edges"])


def test_modified_residue_not_stripped(tmp_path):
    from cufep.prep.protein import ProteinError, prepare_protein

    pdb = tmp_path / "mod.pdb"
    pdb.write_text("HETATM    1  CA  TYS I  63       1.200   0.000   0.000  1.00  0.00           C\nEND\n")
    with pytest.raises(ProteinError, match="TYS I:63"):
        prepare_protein(pdb)


def test_swap_attempts_use_the_production_boundaries(tmp_path, monkeypatch):
    from cufep.benchmarks.map_report import _check_water_moves
    from cufep.config.schema import Config
    from cufep.sampling import storage

    cfg = Config.model_validate({"system": {"protein": "p", "ligand": "l"},
                                 "sampling": {"water_swap": {"enabled": True}}})
    moves = {"water_swap": cfg.sampling.water_swap.model_dump()}
    plan = planned_iterations(2.5, 4, 1, 5)
    n = plan.n_equilibration + plan.n_production
    monkeypatch.setattr(storage, "stored_conditions", lambda _: (n, {"settings": moves}))
    # The first ten production iterations were discarded. Proposals keep their original phase.
    result = {"water_moves": {"enabled": False, **moves}, "timestep_fs": 4, "leg": "complex", "n_iterations_stored": n,
              "n_states": 2, "water_swap": {"attempted_into_the_sphere": [94, 90],
                                              "attempted_out_of_the_sphere": [100, 104]}}
    _check_water_moves(tmp_path, result, cfg, plan, plan.n_production - 10)
    result["water_swap"]["attempted_out_of_the_sphere"][1] -= 1
    with pytest.raises(ValueError, match="attempts"):
        _check_water_moves(tmp_path, result, cfg, plan, plan.n_production - 10)


@pytest.mark.parametrize("path", [None, {"stages": 40, "steps_per_stage": 4}])
def test_gcmc_report_checks_full_trial_counts_and_sample_settings(tmp_path, monkeypatch, path):
    from cufep.benchmarks.map_report import _check_water_moves
    from cufep.config.schema import Config
    from cufep.sampling import storage
    from cufep.workflow import water_move_settings, water_moves_of

    cfg = Config.model_validate({"system": {"protein": "p", "ligand": "l"}, "sampling": {
        "gcmc": {"enabled": True, "ncmc": path, "interval_ps": 5.0, "attempts": 3, "batch_size": 1}}})
    conditions = {"settings": water_move_settings(cfg, "complex")}
    plan = planned_iterations(2.5, 4, 1, 5)
    n = plan.n_equilibration + plan.n_production
    monkeypatch.setattr(storage, "stored_conditions", lambda _: (n, conditions))
    data = {"water_moves": water_moves_of(conditions), "timestep_fs": 4, "leg": "complex",
            "n_iterations_stored": n, "n_states": 2,
            "gcmc": {"insertions_attempted": [1490, 1500], "deletions_attempted": [1495, 1485]}}
    _check_water_moves(tmp_path, data, cfg, plan, plan.n_production - 10)
    data["gcmc"]["insertions_attempted"][0] -= 1
    with pytest.raises(ValueError, match="attempts"):
        _check_water_moves(tmp_path, data, cfg, plan, plan.n_production - 10)
    conditions["settings"]["gcmc"]["attempts"] = 1
    with pytest.raises(ValueError, match="sample conditions"):
        _check_water_moves(tmp_path, data, cfg, plan, plan.n_production - 10)
