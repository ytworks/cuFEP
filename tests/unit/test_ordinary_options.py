"""Ordinary and public YAML paths share the same automatic selections."""
import csv
import json

import pytest
import yaml

from cufep.config.schema import Config
from cufep.rbfe.config import RbfeConfig


def test_hybrid_benchmark_refuses_endpoint_filters_even_when_selection_is_implicit(tmp_path):
    from cufep.benchmarks.configs import BenchmarkFilesError, set_configuration

    with pytest.raises(BenchmarkFilesError, match="septop_restraints"):
        set_configuration("tyk2", "rbfe", "smoke", tmp_path,
                          {"alchemy": {"septop_restraints": {"dssp_filter": False}}})


def test_absolute_auto_gcmc_reports_its_fixed_default():
    with pytest.warns(UserWarning, match="ABFE sampling.gcmc.enabled: auto uses false"):
        cfg = Config(system={"protein": "p", "ligand": "l"}, sampling={"gcmc": {"enabled": "auto"}})
    assert not cfg.sampling.gcmc.enabled


def test_relative_rest2_auto_resolves_from_the_requested_atoms_and_residues():
    system = {"protein": "p", "ligands": "l"}
    for value in ({"atoms": ["H:189:CG"]}, {"residues": ["H:189"]}):
        for extra in ({}, {"region": "auto"}):
            cfg = RbfeConfig(system=system, sampling={"rest2": {**value, **extra}})
            assert cfg.sampling.rest2.region == "ligand"
            assert RbfeConfig.model_validate(cfg.model_dump()) == cfg
        with pytest.raises(ValueError, match="rest2"):
            RbfeConfig(system=system, sampling={"rest2": {**value, "region": "perturbed"}})


@pytest.mark.needs("openff.toolkit", "lomap", "kartograf")
def test_benchmark_auto_gcmc_resolved_for_the_whole_map_before_splitting(tmp_path):
    from cufep.benchmarks.configs import compound_configurations, set_configuration

    def resolve(name, gcmc):
        return set_configuration(name, "rbfe", "full", tmp_path, {"alchemy": {"charge_change": "water_to_ion"},
                                                                 "sampling": {"gcmc": gcmc}})

    data = resolve("jnk1_charge", {"enabled": "auto"})
    assert not data["sampling"]["gcmc"]["enabled"]
    _, members, _ = compound_configurations("rbfe", data)
    assert len(members) == 8 and all(not row["sampling"]["gcmc"]["enabled"] for _, row in members)
    assert resolve("tyk2", {"enabled": "auto"})["sampling"]["gcmc"]["enabled"]
    for given in ({"enabled": True}, {"enabled": "auto", "attempts": 5000}):
        with pytest.raises((ValueError, RuntimeError), match="gcmc"):
            compound_configurations("rbfe", resolve("jnk1_charge", given))


@pytest.mark.needs("rdkit")
def test_opt_in_axes_add_the_suggested_moves_to_aromatic_moves(monkeypatch, tmp_path):
    from test_terminal_flip import _mol

    from cufep.rbfe import leg
    from cufep.sampling.terminal_flip import mapped_flip_groups, suggested_axes

    mol = _mol("O=C(NCCCCC(C)(C)C)c1cccc(Cl)c1")
    core = {i: i for i in range(mol.GetNumAtoms())}
    monkeypatch.setattr(leg, "edge_ligands", lambda *_: (mol, mol, core))
    cfg = RbfeConfig(system={"protein": "p", "ligands": "l"}, sampling={"terminal_flip": {"axes": "auto"}})
    normal, _ = mapped_flip_groups(mol, mol, core, True)
    choices = suggested_axes(mol, mol, core)
    assert normal and choices
    for side in ("complex", "solvent"):
        groups = leg.flip_settings(cfg, tmp_path, side)["groups"]
        assert groups[:len(normal)] == [g.to_dict() for g in normal]
        assert [g["degrees"] for g in groups[len(normal):]] == [d for _, d in choices]
    with pytest.raises(ValueError, match="only one"):
        RbfeConfig(system=cfg.system, sampling={"terminal_flip": {"axes": "auto", "axes_by_edge": [
            {"edge": ["X", "Y"], "axes": [["A", 1, 2]]}]}})


@pytest.mark.needs("openff.toolkit", "rdkit")
def test_absolute_experiment_csv_precedes_sdf_and_validates_before_output(tmp_path, repo):
    from cufep.analysis.populations import record_experiment
    from cufep.config.schema import load_config
    from cufep.run import write_summary
    from cufep.workflow import ligands_of_run

    target = repo / "examples/kinase_tyk2"
    data = {"system": {"protein": str(target / "protein.pdb"), "ligand": str(target / "ligand.sdf"),
                       "experiment": "values.csv"}}
    path = tmp_path / "in.yaml"
    path.write_text(yaml.safe_dump(data))
    table = tmp_path / "values.csv"
    table.write_text("ligand,dg\nejm_31,-4.21\n")
    cfg = load_config(path)
    ligands = ligands_of_run(cfg)
    recorded = record_experiment(tmp_path, cfg, [ligands[0].name])
    assert record_experiment(tmp_path, cfg, [ligands[0].name]) == recorded
    table.unlink()
    assert cfg.system.experiment == table
    write_summary(tmp_path, [{"ligand": ligands[0].name}], ligands, experiment=recorded.system.experiment)
    with (tmp_path / "summary.csv").open() as stream:
        assert float(next(csv.DictReader(stream))["exp_dg_kcal_mol"]) == -4.21
    for bad in ("ejm_31,NaN", "ejm_31,1\nejm_31,2", "other,1"):
        table.write_text("ligand,dg\n" + bad + "\n")
        with pytest.raises(ValueError, match="experiment"):
            ligands_of_run(cfg)


@pytest.mark.needs("openff.toolkit", "rdkit")
def test_control_compares_the_saved_values_to_the_original_experiment(tmp_path, repo, monkeypatch):
    from cufep import solvent_reuse
    from cufep.analysis.populations import record_experiment
    from cufep.workflow import WorkflowError

    source = tmp_path / "control"
    source.mkdir()
    table = tmp_path / "measurements.csv"
    table.write_text("ligand,dg\nejm_31,-9.54\n")
    example = repo / "examples/kinase_tyk2"
    cfg = Config(system={"protein": example / "protein.pdb", "ligand": example / "ligand.sdf", "experiment": table})
    solvent_reuse.record_inputs(source, cfg)
    saved = record_experiment(source / ".." / source.name, cfg, ["ejm_31"])
    (source / "resolved_config.yaml").write_text(yaml.safe_dump(saved.model_dump(mode="json")))
    monkeypatch.setattr(solvent_reuse, "_absolute_control", lambda _, stored: stored.system.experiment)
    assert solvent_reuse._control(source, cfg, solvent_reuse._inputs(cfg)) == saved.system.experiment
    original = table.read_text()
    table.write_text("ligand,dg\nejm_31,-8.54\n")
    with pytest.raises(WorkflowError, match="input files"):
        solvent_reuse._control(source, cfg, solvent_reuse._inputs(cfg))
    table.write_text(original)
    saved.system.experiment.write_text("ligand,dg\nejm_31,1\n")
    with pytest.raises((ValueError, WorkflowError), match="experiment"):
        solvent_reuse._control(source, cfg, solvent_reuse._inputs(cfg))


@pytest.mark.needs("openff.toolkit", "rdkit", "cinnabar")
def test_parent_experiment_uses_only_integrated_estimates(tmp_path, repo):
    from test_published_maps import _results

    from cufep.analysis.populations import write_compounds
    from cufep.rbfe.config import load_rbfe_config
    from cufep.rbfe.run import analyse_directory, ligands_of, write_run_files

    _results(tmp_path)
    cfg = load_rbfe_config(repo / "examples/rbfe_jnk1/state_populations.yaml")
    cfg.output.dir = tmp_path
    table = tmp_path / "parents.csv"
    cfg.analysis.compound_experiment = table
    for bad in ("6a,0\n19a,1", "6a,1\n6a,2\n19a,1\n19b,2", "6a,0\n19a,1\n19b,inf", "6a,1\n19a,1\n19b_neu,2"):
        table.write_text("compound,dg\n" + bad + "\n")
        with pytest.raises(ValueError, match="experiment"):
            ligands_of(cfg)
    table.write_text("compound,dg\n6a,-7.41\n19a,-5.86\n19b,-6.30\n")
    ligands = ligands_of(cfg)
    write_run_files(tmp_path, cfg, [lig.name for lig in ligands], cfg.network.edges, "given", {})
    # An edit to the source table must not change the reference of previously sampled data.
    table.write_text("compound,dg\n6a,-6.41\n19a,-4.86\n19b,-5.30\n")
    summary = analyse_directory(tmp_path)
    record = summary["state_populations"]
    assert not summary["experiment_kcal_mol"] and record["reference"] == "experiment"
    assert record["comparison"]["rmse"] == pytest.approx(0, abs=1e-6)
    assert next(r for r in record["compounds"] if r["compound"] == "6a")["dg_kcal_mol"] == pytest.approx(-7.41)
    write_compounds(tmp_path, record)
    with (tmp_path / "compounds.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3 and all(abs(float(row["error_kcal_mol"])) < 1e-6 for row in rows)
    assert json.loads((tmp_path / "compounds.json").read_text())["complete"]
    saved = load_rbfe_config(tmp_path / "resolved_config.yaml")
    saved.analysis.compound_experiment.write_text(table.read_text())
    with pytest.raises(ValueError, match="recorded experiment table"):
        analyse_directory(tmp_path)
    with pytest.raises(ValueError, match="state_populations"):
        Config(system={"protein": "p", "ligand": "l"}, analysis={"compound_experiment": table})


@pytest.mark.needs("openff.toolkit", "rdkit")
def test_relative_experiment_refused_before_solvent_reuse(monkeypatch, tmp_path, repo):
    from cufep import solvent_reuse
    from cufep.rbfe.config import load_rbfe_config
    from cufep.rbfe.run import run_rbfe

    cfg = load_rbfe_config(repo / "examples/rbfe_tyk2/config.yaml")
    cfg.output.dir = tmp_path / "out"
    cfg.system.experiment = tmp_path / "table.csv"
    cfg.system.experiment.write_text("ligand,dg\nejm_31,NaN\n")
    monkeypatch.setattr(solvent_reuse, "ordinary_run", lambda *_: pytest.fail("opened the run before validation"))
    with pytest.raises(ValueError, match="system.experiment"):
        run_rbfe(cfg, only_legs=["solvent"])
    assert not cfg.output.dir.exists()
