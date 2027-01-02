"""Planning a mixed network and executing a subset use different charge checks."""
import pytest


@pytest.mark.needs("openff.toolkit", "rdkit", "kartograf", "lomap")
def test_plan_shows_charge_changes_without_enabling_them(tmp_path):
    from click.testing import CliRunner

    from cufep import cli
    from cufep.benchmarks.relative import benchmark_rbfe_config

    cfg = benchmark_rbfe_config("jnk1_charge", "full", tmp_path / "out")
    cfg.alchemy.charge_change = "none"
    path = tmp_path / "config.yaml"
    path.write_text(cfg.model_dump_json())
    result = CliRunner().invoke(cli.main, ["rbfe", "plan", str(path)])
    assert result.exit_code == 0, result.output
    assert "charge -1 e" in result.output and "charge +1 e" in result.output
    assert "edge 19b_charg -> 19a_charg" in result.output
    assert not cfg.output.dir.exists()


@pytest.mark.parametrize("enable", [False, True])
def test_mixed_network_planned_once_and_only_selected_edges_need_a_protocol(tmp_path, monkeypatch, enable):
    from test_recovery_review_5c7d93b import _two_edges

    from cufep.rbfe import mapping
    from cufep.rbfe.run import edges_of
    from cufep.workflow import WorkflowError

    driver, cfg, done = _two_edges(tmp_path, monkeypatch)
    monkeypatch.setattr(driver, "edges_of", edges_of)
    driver.ligands_of(cfg)[2].formal_charge = 1
    cfg.alchemy.charge_change = "water_to_ion" if enable else "none"
    planned = []

    def plan(ligands, *args):
        planned.append([lig.name for lig in ligands])
        return [("a", "b"), ("b", "c")]

    monkeypatch.setattr(mapping, "plan_network", plan)
    driver.run_rbfe(cfg, only_edges=["a~b"], experiment={})
    assert planned == [["a", "b", "c"]]
    assert set(done) == {("a~b", "complex"), ("a~b", "solvent")}
    if not enable:
        done.clear()
        with pytest.raises(WorkflowError, match="water_to_ion"):
            driver.run_rbfe(cfg, only_edges=["b~c"], experiment={})
        assert not done
