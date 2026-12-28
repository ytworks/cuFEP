"""Ordinary calculations of multiple binding states of the same compound."""
import csv
import json

import numpy as np
import pytest
from click.testing import CliRunner
from pydantic import ValidationError

from cufep.analysis.mbar import KCAL, R_GAS
from cufep.analysis.populations import absolute_compounds
from cufep.benchmarks import configs
from cufep.cli import main
from cufep.config.schema import Config, dump_config, load_config
from cufep.rbfe.config import RbfeConfig, load_rbfe_config
from cufep.rbfe.run import analyse_directory, experiment_of, ligands_of, run_rbfe, write_run_files
from cufep.run import run, write_summary
from cufep.workflow import analysis_record, combine_ligand, ligands_of_run


@pytest.mark.needs("openff.toolkit", "rdkit")
def test_jnk1_one_edge_does_not_use_parent_measurements_as_state_measurements(repo, tmp_path):
    path = repo / "examples/rbfe_jnk1/one_edge_charge.yaml"
    result = CliRunner().invoke(main, ["rbfe", "plan", str(path)])
    assert result.exit_code == 0, result.output
    assert "19a_charg" in result.output
    assert "experiment" not in result.output
    assert "mean of the network" in result.output
    configs.write_files("jnk1_charge", "rbfe", "full", tmp_path)
    whole, files, unreadable = configs.load_files(tmp_path, configs.read_index(tmp_path))
    assert len(files) == 8 and not unreadable
    assert all(experiment_of(cfg, ligands_of(cfg)) == {} for cfg in [whole, *(cfg for _, cfg in files)])
    tyk = load_rbfe_config(repo / "examples/rbfe_tyk2/one_edge.yaml")
    assert len(experiment_of(tyk, ligands_of(tyk))) == 2


@pytest.mark.parametrize("groups", [
    [{"compound": "A", "fractions": {"a": 0.9}}],
    [{"compound": "A", "fractions": {"a": -0.1, "b": 1.1}}],
    [{"compound": "A", "fractions": {"a": 1}}, {"compound": "A", "fractions": {"b": 1}}],
    [{"compound": "A", "fractions": {"a": 1}}, {"compound": "B", "fractions": {"a": 1}}],
    [{"compound": "A", "deprotonated": "a", "protonated": "a", "pka": 7}],
    [{"compound": "A", "deprotonated": "a", "protonated": "b", "pka": float("nan")}],
])
def test_ambiguous_or_invalid_weighting_is_rejected(groups):
    with pytest.raises(ValidationError, match="state_populations"):
        Config.model_validate({"system": {"protein": "p", "ligand": "l"}, "analysis": {"state_populations": groups}})


@pytest.mark.parametrize("key, loader", [("ligand", load_config), ("ligands", load_rbfe_config)])
def test_yaml_does_not_silently_replace_a_duplicate_fraction(tmp_path, key, loader):
    path = tmp_path / "duplicate.yaml"
    path.write_text(f"system: {{protein: p, {key}: l}}\n" + """
analysis:
  state_populations:
    - compound: A
      fractions: {a1: 0.1, a2: 0.6, a1: 0.4}
    - compound: B
      fractions: {b: 1}
""")
    with pytest.raises(ValueError, match="duplicate.*a1"):
        loader(path)


@pytest.mark.needs("openff.toolkit", "rdkit")
@pytest.mark.parametrize("relative", [False, True])
def test_missing_states_and_reversed_protonation_are_refused_before_writing(repo, tmp_path, relative):
    section, load, cls, execute = (("rbfe", load_rbfe_config, RbfeConfig, run_rbfe) if relative
                                   else ("kinase", load_config, Config, run))
    cfg = load(repo / f"examples/{section}_jnk1/state_populations.yaml")
    cfg.output.dir = tmp_path / "new"
    data = cfg.model_dump(mode="json")
    pair = data["analysis"]["state_populations"][-1]
    pair["protonated"], pair["deprotonated"] = pair["deprotonated"], pair["protonated"]
    with pytest.raises(ValueError, match="charge"):
        execute(cls.model_validate(data))
    pair["protonated"] = "unknown"
    with pytest.raises(ValueError, match="unknown"):
        execute(cls.model_validate(data))
    assert not cfg.output.dir.exists()


@pytest.mark.needs("openff.toolkit", "rdkit")
@pytest.mark.parametrize("repeats", [1, 3])
def test_absolute_compounds_and_read_only_reanalysis(repo, tmp_path, repeats):
    from test_workflow import _leg_result

    cfg = load_config(repo / "examples/kinase_jnk1/state_populations.yaml")
    cfg.thermodynamics.ph = 9.46
    cfg.sampling.repeats = repeats
    cfg.output.dir = tmp_path
    dump_config(cfg, tmp_path / "resolved_config.yaml")
    ligands = ligands_of_run(cfg)
    kt = R_GAS * cfg.thermodynamics.temperature_K / KCAL
    summary = []
    for lig in ligands:
        folder = tmp_path / lig.name
        dg = -5.0 if lig.formal_charge == 0 else -5.0 - kt * np.log(3)
        for r in range(repeats):
            for leg in ("complex", "solvent"):
                result = _leg_result(-(dg + r) * KCAL if leg == "complex" else 0.0, leg=leg)
                result.update(ligand=lig.name, repeat=r, temperature_K=cfg.thermodynamics.temperature_K,
                              delta_g_error=0.4, analysis_record=analysis_record(cfg))
                path = folder / f"repeat_{r}" / leg / "result.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(result))
        summary.append(combine_ligand(folder, lig.name, repeats, cfg))
    write_summary(tmp_path, summary, ligands, use_sdf_experiment=False)
    assert not any(tmp_path.glob("compounds.*"))
    with (tmp_path / "summary.csv").open() as fh:
        assert all(not row["exp_dg_kcal_mol"] for row in csv.DictReader(fh))
    record = absolute_compounds(tmp_path, cfg, ligands, summary)
    write_summary(tmp_path, summary, ligands, use_sdf_experiment=False, compounds=record)
    assert record["complete"]
    calc = record["compounds"][0]
    assert calc["dg_kcal_mol"] == pytest.approx(-5.0 + (repeats - 1) / 2 - kt * np.log(2))
    state_variance = 2 * (0.4 / KCAL) ** 2 if repeats == 1 else 1 / 3
    assert calc["standard_error"] ** 2 == pytest.approx((0.25 ** 2 + 0.75 ** 2) * state_variance)
    path_exp = tmp_path / "experiment.csv"
    path_exp.write_text("compound,dg\n19a,-10.0\n")
    comparison = cfg.model_copy(deep=True)
    comparison.analysis.compound_experiment = path_exp
    scored = absolute_compounds(tmp_path, comparison, ligands, summary)
    assert scored["reference"] == "absolute"
    assert scored["compounds"][0]["dg_kcal_mol"] == calc["dg_kcal_mol"]
    assert scored["comparison"]["rmse"] == pytest.approx(abs(calc["dg_kcal_mol"] + 10.0))
    runner = CliRunner()
    out = runner.invoke(main, ["analyze", str(tmp_path)])
    assert out.exit_code == 0, out.output
    assert json.loads(out.output) == record
    path.unlink()
    out = runner.invoke(main, ["analyze", str(tmp_path)])
    assert not json.loads(out.output)["complete"]
    assert json.loads((tmp_path / "compounds.json").read_text()) == record
    write_summary(tmp_path, summary, ligands, use_sdf_experiment=False)
    _assert_disabled(tmp_path)


def _assert_disabled(root):
    record = json.loads((root / "compounds.json").read_text())
    assert not record["complete"] and not record["compounds"] and "disabled" in record["withheld"]
    with (root / "compounds.csv").open() as fh:
        assert not list(csv.DictReader(fh))


@pytest.mark.needs("openff.toolkit", "rdkit", "cinnabar")
@pytest.mark.parametrize("automatic", [False, True])
def test_relative_compounds_with_all_edges_and_full_covariance(repo, tmp_path, monkeypatch, automatic):
    from test_published_maps import _results

    _results(tmp_path)
    cfg = load_rbfe_config(repo / "examples/rbfe_jnk1/state_populations.yaml")
    cfg.output.dir = tmp_path
    ligands = ligands_of(cfg)
    plan = cfg.network.edges
    if automatic:
        cfg.network.edges = None
        monkeypatch.setattr("cufep.rbfe.mapping.plan_network", lambda *_: plan)
    assert not experiment_of(cfg, ligands)
    write_run_files(tmp_path, cfg, [lig.name for lig in ligands], plan, "LOMAP" if automatic else "given", {})
    runner = CliRunner()
    out = runner.invoke(main, ["rbfe", "analyze", str(tmp_path)])
    assert out.exit_code == 0, out.output
    assert "Compound dG 19a" in out.output and not (tmp_path / "compounds.json").exists()
    out = runner.invoke(main, ["rbfe", "analyze", str(tmp_path), "--write"])
    assert out.exit_code == 0, out.output
    record = json.loads((tmp_path / "compounds.json").read_text())
    expected = np.array([-8.41, -6.86, -7.30])
    assert record["complete"] and record["covariance_order"] == ["6a", "19a", "19b"]
    np.testing.assert_allclose([r["dg_kcal_mol"] for r in record["compounds"]], expected - expected.mean(), atol=1e-6)
    np.testing.assert_allclose(np.sum(record["covariance"], axis=1), 0, atol=1e-14)
    assert record["covariance"][0][1] < 0
    assert record["solution_fractions"]["19b_charg"] > .999
    assert record["solution_fractions"]["19a_charg"] > .99
    with (tmp_path / "compounds.csv").open() as fh:
        assert [r["compound"] for r in csv.DictReader(fh)] == record["covariance_order"]
    with (tmp_path / "edges.csv").open() as fh:
        assert all(not r["exp_ddg_kcal_mol"] for r in csv.DictReader(fh))
    network = json.loads((tmp_path / "network.json").read_text())
    network["edges"].pop()
    (tmp_path / "network.json").write_text(json.dumps(network))
    result = analyse_directory(tmp_path)
    assert result["dg"] and not result["state_populations"]["complete"]
    cfg.analysis.state_populations = []
    write_run_files(tmp_path, cfg, [lig.name for lig in ligands], plan, "LOMAP" if automatic else "given", {})
    out = runner.invoke(main, ["rbfe", "analyze", str(tmp_path), "--write"])
    assert out.exit_code == 0, out.output
    _assert_disabled(tmp_path)
