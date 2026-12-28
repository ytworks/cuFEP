"""Explicit selectors have one meaning in a preview, a one-edge file and a resumed run."""
import openmm.app as app
import pytest
import yaml
from click.testing import CliRunner
from pydantic import ValidationError

from cufep import run
from cufep.benchmarks import configs
from cufep.cli import main
from cufep.config.schema import load_config
from cufep.prep.protein import PreparedProtein, ProteinReport
from cufep.rbfe import run as relative
from cufep.rbfe.config import RbfeConfig, load_rbfe_config
from cufep.workflow import WorkflowError


def test_in_place_override_gets_checked_before_mkdir(tmp_path, repo):
    cfg = load_rbfe_config(repo / "examples/rbfe_tyk2/one_edge.yaml")
    cfg.output.dir = tmp_path / "new"
    cfg.sampling.terminal_flip.axes.append(("B", 1, 1))
    with pytest.raises(ValidationError, match="terminal_flip.axes"):
        relative.run_rbfe(cfg)
    assert not cfg.output.dir.exists()


@pytest.fixture
def receptor(monkeypatch):
    top = app.Topology()
    chain = top.addChain("X")
    top.addAtom("CA", app.element.carbon, top.addResidue("ALA", chain, "17", "B"))
    protein = PreparedProtein(top, None, ProteinReport(), {"X": "R"})
    monkeypatch.setattr(run, "_prepare_receptor", lambda *_: protein)
    return protein


@pytest.mark.needs("openff.toolkit", "rdkit")
@pytest.mark.parametrize("rbfe", [False, True])
@pytest.mark.parametrize("option", ["water_swap", "rest2"])
def test_named_atoms_rejected_by_preview_and_run_before_writing(repo, receptor, tmp_path, rbfe, option):
    cfg = (load_rbfe_config(repo / "examples/rbfe_tyk2/one_edge_water_swap.yaml") if rbfe
           else load_config(repo / "examples/kinase_tyk2/config_water_swap.yaml"))
    cfg.output.dir = tmp_path / "new"
    cfg.sampling.rest2.region = "ligand"
    cfg.sampling.rest2.atoms = ["R:17B:CA"]
    cfg.sampling.water_swap.center_atom = "R:17B:CA"
    assert run.check_protein_selectors(cfg) is receptor
    if option == "water_swap":
        cfg.sampling.water_swap.center_atom = "X:17B:CA"  # Internal chain, not the PDB chain.
    else:
        cfg.sampling.rest2.atoms = ["R:17:CA"]  # Missing insertion code.
    path = tmp_path / "in.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    for action in ("plan", "run"):
        args = (["rbfe"] if rbfe else []) + [action, str(path)]
        result = CliRunner().invoke(main, args)
        assert result.exit_code and option in result.output and "matches 0" in result.output, result.output
        assert not cfg.output.dir.exists()


def test_ambiguous_original_chain_atom_is_rejected(repo, receptor):
    top = receptor.topology
    top.addAtom("CA", app.element.carbon, top.addResidue("ALA", top.addChain("Y"), "17", "B"))
    receptor.input_chains["Y"] = "R"
    cfg = load_config(repo / "examples/kinase_tyk2/config_water_swap.yaml")
    cfg.sampling.water_swap.center_atom = "R:17B:CA"
    with pytest.raises(WorkflowError, match="matches 2"):
        run.check_protein_selectors(cfg)


@pytest.mark.needs("openff.toolkit", "rdkit", "kartograf")
def test_rest2_residues_checked_before_planning_and_rescheduling(repo, receptor, tmp_path):
    data = load_rbfe_config(repo / "examples/rbfe_tyk2/one_edge.yaml").model_dump(mode="json")
    out = tmp_path / "new"
    data["output"]["dir"] = str(out)
    hot = data["sampling"]["rest2"] = {"region": "auto", "residues": ["R:17B"]}
    assert run.check_protein_selectors(RbfeConfig.model_validate(data)) is receptor
    hot["residues"] = ["R:17"]  # Missing the input PDB insertion code.
    path = tmp_path / "in.yaml"
    path.write_text(yaml.safe_dump(data))
    for action in (["plan"], ["run", "--reschedule"]):
        result = CliRunner().invoke(main, ["rbfe", *action, str(path)])
        assert result.exit_code and "no protein residue 'R:17'" in result.output, result.output
        assert not out.exists()
    hot["scale"] = 1
    assert run.check_protein_selectors(RbfeConfig.model_validate(data)) is None


@pytest.mark.parametrize("override,why", [
    ({"axes": [["A", 0, 1]]}, "only one"),
    ({"enabled": False}, "enabled"),
    ({"axes_by_edge": [{"edge": ["b", "a"], "axes": [["B", 0, 1]]}]}, "reversed"),
    ({"axes_by_edge": [{"edge": ["a", "c"], "axes": [["A", 0, 1]]}]}, "unknown"),
    ({"axes_by_edge": [{"edge": ["a", "b"], "axes": [["B", 0, 1]]}] * 2}, "twice"),
])
def test_per_edge_axes_require_unambiguous_direction(override, why):
    flip = {"axes_by_edge": [{"edge": ["a", "b"], "axes": [["B", 1, 2]]}], **override}
    with pytest.raises(ValidationError, match=why):
        RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"}, "network": {"edges": [["a", "b"]]},
                                   "sampling": {"terminal_flip": flip}})


@pytest.mark.needs("openff.toolkit", "rdkit", "kartograf")
def test_invalid_axis_never_reaches_preparation(tmp_path, repo):
    cfg = load_rbfe_config(repo / "examples/rbfe_tyk2/one_edge.yaml")
    cfg.output.dir = tmp_path / "new"
    cfg.sampling.terminal_flip.axes = [("B", 10000, 10001)]
    path = tmp_path / "in.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    for action in ("plan", "run"):
        result = CliRunner().invoke(main, ["rbfe", action, str(path)])
        assert result.exit_code and "ejm_31 -> ejm_46" in result.output
        assert "outside ligand B" in result.output
        assert not cfg.output.dir.exists()


@pytest.mark.needs("openff.toolkit", "rdkit", "kartograf")
def test_full_map_projects_only_matching_axes_and_checks_each_file(tmp_path):
    override = {"edge": ["6a", "19a_neu"], "axes": [["A", 2, 1]]}
    settings = {"sampling": {"terminal_flip": {"axes_by_edge": [override]}}}
    folder = configs.write_files("jnk1_charge", "rbfe", "full", tmp_path, settings=settings)
    index = configs.read_index(tmp_path)
    whole, files, unreadable = configs.load_files(tmp_path, index)
    assert not unreadable and len(files) == 8
    for name, cfg in files:
        expected = [("A", 2, 1)] if name == "6a~19a_neu" else []
        assert cfg.sampling.terminal_flip.axes == expected
        assert not cfg.sampling.terminal_flip.axes_by_edge
        assert configs.for_compound("rbfe", whole, cfg) == cfg
    path = folder / "6a~19a_neu.yaml"
    data = yaml.safe_load(path.read_text())
    del data["sampling"]["terminal_flip"]["axes"]
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(configs.BenchmarkFilesError, match="terminal_flip.axes"):
        configs.load_files(tmp_path, index)


@pytest.mark.needs("openff.toolkit", "rdkit", "kartograf")
@pytest.mark.parametrize("protocol", ["abfe", "rbfe"])
def test_benchmark_previews_validate_receptor_selectors(tmp_path, receptor, protocol):
    settings = tmp_path / "settings.yaml"
    settings.write_text('sampling: {rest2: {region: ligand, atoms: ["R:99:CA"]}}')
    args = ["benchmark", "plan", "tyk2", "--protocol", protocol, "--tier", "smoke", "--settings", str(settings)]
    result = CliRunner().invoke(main, args)
    assert result.exit_code and "matches 0" in result.output, result.output
    settings.write_text('sampling: {rest2: {residues: ["X:17B"]}}')
    result = CliRunner().invoke(main, args)
    assert result.exit_code and "no protein residue 'X:17B'" in result.output, result.output


def _pair_yaml(tmp_path, repo, *, no_core=False):
    from rdkit import Chem

    # Preserve the supplied poses and charge states. For the no-map test alone, separate
    # them far enough that Kartograf cannot find even one common atom.
    cfg = load_rbfe_config(repo / "examples/rbfe_jnk1/one_edge_charge.yaml")
    with Chem.SDWriter(str(tmp_path / "two.sdf")) as writer:
        for mol in Chem.SDMolSupplier(str(cfg.system.ligands), removeHs=False):
            name = mol.GetProp("_Name")
            if name in cfg.system.ligand_names:
                if no_core and name == "19a_charg":
                    conf = mol.GetConformer()
                    for i, pos in enumerate(conf.GetPositions()):
                        conf.SetAtomPosition(i, (pos + 20).tolist())
                writer.write(mol)
    path = tmp_path / "pair.yaml"
    path.write_text(f"system: {{protein: {cfg.system.protein}, ligands: two.sdf}}\n")
    return path


@pytest.mark.needs("openff.toolkit", "rdkit", "kartograf", "lomap")
@pytest.mark.parametrize("no_core", [False, pytest.param(True, marks=pytest.mark.needs("prolif", "MDAnalysis"))])
def test_two_poses_plan_run_and_resume_with_the_same_protocol(tmp_path, repo, monkeypatch, no_core):
    from cufep.rbfe import mapping, prep
    from cufep.rbfe.leg import hybrid_settings

    path = _pair_yaml(tmp_path, repo)
    if no_core:
        # Simulate an empty mapping while keeping both physical poses in the JNK1 site.
        def unmapped(*_):
            raise mapping.NoAtomMapping("empty mapping")

        monkeypatch.setattr(mapping, "kartograf_mapping", unmapped)
    preview = CliRunner().invoke(main, ["rbfe", "plan", str(path)])
    assert preview.exit_code == 0, preview.output
    assert "water_to_ion" in preview.output and "sampling.gcmc.enabled = false" in preview.output
    assert ("SepTop" in preview.output) == no_core
    out = tmp_path / "out"
    seen = []

    def stop_before_solvation(cfg, a, b, *args):
        seen.append((prep.edge_made_from(cfg, a, b, cfg.solvation.box_shape), hybrid_settings(cfg, "complex")))
        raise WorkflowError("stopped before solvation")

    monkeypatch.setattr(prep, "prepare_edge", stop_before_solvation)
    for config in (path, out / "resolved_config.yaml"):
        result = CliRunner().invoke(main, ["rbfe", "run", str(config), "-o", str(out)])
        assert result.exit_code and "stopped before solvation" in result.output, result.output
        if config == path:
            assert "water_to_ion" in (out / "auto_report.md").read_text()
        resolved = load_rbfe_config(out / "resolved_config.yaml")
        assert resolved.alchemy.charge_change == "water_to_ion"
        assert resolved.alchemy.topology == ("septop" if no_core else "hybrid")
        assert not resolved.sampling.gcmc.enabled
    assert len(seen) == 2 and seen[0] == seen[1]


@pytest.mark.needs("openff.toolkit", "rdkit", "kartograf")
@pytest.mark.parametrize("extra,why", [
    ("alchemy: {charge_change: reject}", "changes the net charge"),
    ("sampling: {gcmc: {enabled: true}}", "gcmc"),
    ("alchemy: {topology: hybrid}", "maps no atom"),
    ("sampling: {rest2: {region: protein}}", "REST2"),
])
def test_two_pose_auto_choices_never_override_explicit_conflicts(tmp_path, repo, extra, why):
    path = _pair_yaml(tmp_path, repo, no_core="hybrid" in extra)
    path.write_text(path.read_text() + extra + "\n")
    out = tmp_path / "out"
    for command in (["plan"], ["run", "-o", str(out)]):
        result = CliRunner().invoke(main, ["rbfe", *command, str(path)])
        assert result.exit_code and why in result.output, result.output
        assert not out.exists()


@pytest.mark.needs("openff.toolkit", "rdkit", "kartograf")
def test_only_an_empty_mapping_allows_automatic_septop(monkeypatch, repo):
    from cufep.rbfe import mapping

    cfg = load_rbfe_config(repo / "examples/rbfe_tyk2/one_edge.yaml")
    assert relative.resolve_single_edge(cfg) == cfg

    def reject(*_):
        raise mapping.MappingError("unrelated mapping failure")

    monkeypatch.setattr(mapping, "kartograf_mapping", reject)
    with pytest.raises(mapping.MappingError, match="unrelated"):
        relative.resolve_single_edge(cfg)


@pytest.mark.needs("openff.toolkit", "rdkit", "kartograf", "lomap")
def test_displaced_ligand_is_not_a_septop_edge(tmp_path, repo):
    path = _pair_yaml(tmp_path, repo, no_core=True)
    out = tmp_path / "new"
    for command in (["plan"], ["run", "-o", str(out)]):
        result = CliRunner().invoke(main, ["rbfe", *command, str(path)])
        assert result.exit_code and "coordinate frame" in result.output, result.output
        assert not out.exists()
