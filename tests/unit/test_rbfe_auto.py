"""Resolve an ordinary relative network once, even when --edge runs only a portion."""
from __future__ import annotations

import json

import pytest
import yaml
from click.testing import CliRunner

from cufep.cli import main
from cufep.rbfe import run
from cufep.rbfe.config import RbfeConfig, load_rbfe_config
from cufep.workflow import WorkflowError

pytestmark = pytest.mark.needs("openff.toolkit", "rdkit", "kartograf", "lomap", "openmmforcefields")


def _ring_case(tmp_path, size=6, *, shift=(15, 13, 14), third=False):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from test_rbfe_run import _protein

    _protein().write_pdb(tmp_path / "peptide.pdb")
    entries = [("ring", "C1" + "C" * (size - 1) + "1"), ("chain", "C" * size)]
    if third:
        entries.append(("second", "C" * size))
    with Chem.SDWriter(str(tmp_path / "poses.sdf")) as writer:
        for name, smiles in entries:
            mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
            mol.SetProp("_Name", name)
            assert AllChem.EmbedMolecule(mol, randomSeed=11) == 0
            for i, p in enumerate(mol.GetConformer().GetPositions() + shift):
                mol.GetConformer().SetAtomPosition(i, p.tolist())
            writer.write(mol)
    path = tmp_path / "settings.yaml"
    path.write_text("system: {protein: peptide.pdb, ligands: poses.sdf}\n")
    return path


def test_common_pocket_required_before_using_unmapped_poses(tmp_path):
    path = _ring_case(tmp_path, shift=(65, 63, 64))
    cfg = load_rbfe_config(path)
    cfg.output.dir = tmp_path / "new"
    with pytest.raises(WorkflowError, match="common protein"):
        run.run_rbfe(cfg)
    assert not cfg.output.dir.exists()


@pytest.mark.needs("prolif", "MDAnalysis")
def test_automatic_separation_requires_an_empty_mapping_and_a_shared_site(tmp_path):
    path = _ring_case(tmp_path)
    with path.open("a") as stream:
        stream.write(f"output: {{dir: {tmp_path / 'untouched'}}}\n")
    before = set(tmp_path.rglob("*"))
    preview = CliRunner().invoke(main, ["rbfe", "plan", str(path)])
    assert preview.exit_code == 0, preview.output
    assert "SepTop Boresch selection from MD of each physical endpoint" in preview.output
    assert set(tmp_path.rglob("*")) == before
    original = load_rbfe_config(path)
    cfg = run.resolve_single_edge(original)
    assert cfg.alchemy.topology == "septop" and not cfg.sampling.gcmc.enabled
    assert cfg.alchemy.septop_restraints.selection == "interactions"
    assert original.alchemy.topology == "hybrid" and original.sampling.gcmc.enabled
    assert run.resolve_single_edge(RbfeConfig.model_validate(cfg.model_dump())) == cfg
    original.alchemy.topology = "hybrid"
    with pytest.raises(ValueError, match="maps no atom"):
        run.resolve_single_edge(original)


def test_hydrogen_only_mapping_is_reported_and_keeps_existing_hybrid(tmp_path):
    lines = []
    cfg = run.resolve_single_edge(load_rbfe_config(_ring_case(tmp_path, size=4)), log=lines.append)
    assert cfg.alchemy.topology == "hybrid" and cfg.sampling.gcmc.enabled
    assert any("hydrogen" in line for line in lines)


def test_hybrid_network_does_not_silently_ignore_requested_septop_settings(tmp_path):
    cfg = load_rbfe_config(_ring_case(tmp_path, size=4))
    cfg.alchemy.septop_restraints.selection = "interactions"
    with pytest.raises(WorkflowError, match="requires at least one SepTop edge"):
        run.resolve_single_edge(cfg)


def test_multiplicity_is_consistent_at_shared_nodes_before_running(tmp_path):
    path = _ring_case(tmp_path, third=True)
    with path.open("a") as stream:
        stream.write("network: {edges: [[ring, chain], [chain, second]]}\n"
                     "alchemy: {septop_edges: [[ring, chain]], septop_multiplicity: {chain: 2}}\n"
                     f"output: {{dir: {tmp_path / 'new'}}}\n")
    for command in (["plan"], ["run", "--edge", "ring~chain"]):
        result = CliRunner().invoke(main, ["rbfe", *command, str(path)])
        assert result.exit_code and "hybrid edges: chain" in result.output, result.output
        assert not (tmp_path / "new").exists()
    cfg = load_rbfe_config(path)
    cfg.alchemy.septop_multiplicity = {"ring": 2}
    assert run.resolve_single_edge(cfg).alchemy.septop_multiplicity == {"ring": 2}


@pytest.mark.needs("prolif", "MDAnalysis")
def test_lomap_keeps_directions_and_the_planned_mapping_of_every_edge(tmp_path):
    cfg = load_rbfe_config(_ring_case(tmp_path, third=True))
    ligands = run.ligands_of(cfg)
    original, _ = run.edges_of(cfg, ligands)
    resolved = run.resolve_single_edge(cfg)
    assert cfg.network.edges is None
    assert resolved.network.edges == original
    assert resolved.alchemy.septop_edges == [edge for edge in original if "ring" in edge]
    rows = run.mapped_edges(resolved, ligands, original)
    assert [(row["ligand_a"], row["ligand_b"]) for row in rows] == original
    for pair, row in zip(original, rows):
        assert (row["lomap_score"] is None) == ("ring" in pair)
        assert (row["mapped"] == 0) == ("ring" in pair)


def test_disconnected_network_needs_an_eligible_unmapped_pair(tmp_path, monkeypatch):
    from cufep import workflow
    from cufep.rbfe import mapping

    initial = load_rbfe_config(_ring_case(tmp_path, third=True))
    monkeypatch.setattr(mapping, "plan_network", lambda *a, **kw: [("chain", "second")])
    monkeypatch.setattr(workflow, "has_guest_anchors", lambda ligand: ligand.name != "chain")
    resolved = run.resolve_single_edge(initial)
    assert resolved.alchemy.septop_edges == [("ring", "second")]
    initial.alchemy.septop_restraints.selection = "pose"
    assert run.resolve_single_edge(initial).alchemy.septop_edges == [("ring", "chain")]
    initial.network.edges = [("chain", "second")]
    with pytest.raises(WorkflowError, match="do not connect"):
        run.resolve_single_edge(initial)
    initial.network.edges = None
    initial.alchemy.topology = "hybrid"
    with pytest.raises(WorkflowError, match="do not connect"):
        run.resolve_single_edge(initial)
    bad = load_rbfe_config(_ring_case(tmp_path, shift=(65, 63, 64), third=True))
    with pytest.raises(WorkflowError, match="no safe SepTop"):
        run.resolve_single_edge(bad)


@pytest.mark.parametrize("explicit", [False, True])
def test_auto_charge_applies_to_the_full_network_and_preserves_arrows(repo, explicit):
    template = load_rbfe_config(repo / "examples/rbfe_jnk1/one_edge_charge.yaml")
    supplied = [("19a_charg", "6a"), ("6a", "19a_neu"), ("19a_neu", "19b_neu"), ("19b_neu", "19b_charg")]
    cfg = RbfeConfig.model_validate({"system": {"protein": template.system.protein,
                                               "ligands": template.system.ligands},
                                     "network": {"edges": supplied if explicit else None}})
    ligands = run.ligands_of(cfg)
    before, _ = run.edges_of(cfg, ligands)
    selected = run.resolve_single_edge(cfg)
    assert selected.alchemy.charge_change == "water_to_ion" and not selected.sampling.gcmc.enabled
    assert run.edges_of(selected, ligands)[0] == before
    assert all(row["mapped"] for row in run.mapped_edges(selected, ligands, before))
    assert cfg.alchemy.charge_change == "reject" and cfg.sampling.gcmc.enabled
    cfg.sampling.gcmc.enabled = True
    with pytest.raises(WorkflowError, match="gcmc"):
        run.resolve_single_edge(cfg)


@pytest.mark.needs("prolif", "MDAnalysis")
@pytest.mark.parametrize("given", [False, True])
def test_mixed_network_preparation_job_and_replay_are_consistent(tmp_path, monkeypatch, given):
    from cufep import run as driver
    from cufep.rbfe import mapping, prep

    path = _ring_case(tmp_path, third=True)
    if given:
        with path.open("a") as stream:
            stream.write("network: {edges: [[ring, second], [chain, second]]}\n")
    else:
        def partial(*args, allow_disconnected=False):
            assert allow_disconnected
            return [("chain", "second")]

        monkeypatch.setattr(mapping, "plan_network", partial)
    chosen = "second" if given else "chain"
    edges = [["ring", chosen], ["chain", "second"]]
    out = tmp_path / "out"
    configs = []

    def prepare(cfg, a, b, protein, folder, shape, _log):
        record = prep.edge_made_from(cfg, a, b, shape)
        assert ("septop" in record) == (a.name == "ring")
        return {"legs": {leg: {"n_atoms_a": 1} for leg in ("complex", "solvent")}}

    def capture(jobs, *_):
        configs.append([(job.edge, job.leg, job.config["alchemy"]["topology"]) for job in jobs])
        raise WorkflowError("captured prior to execution")

    monkeypatch.setattr(prep, "prepare_edge", prepare)
    monkeypatch.setattr(driver, "execute_jobs", capture)
    for request in (path, out / "resolved_config.yaml"):
        result = CliRunner().invoke(main, ["rbfe", "run", str(request), "-o", str(out)])
        assert result.exit_code and "captured prior" in result.output, result.output
        stored = json.loads((out / "network.json").read_text())
        assert sorted(stored["edges"]) == sorted(edges)
        settings = yaml.safe_load((out / "resolved_config.yaml").read_text())
        assert settings["alchemy"]["septop_edges"] == [edges[0]]
        assert not settings["sampling"]["gcmc"]["enabled"]
    assert configs[0] == configs[1]
    assert set(configs[0]) == {("~".join(edge), leg, "septop" if edge[0] == "ring" else "hybrid")
                               for edge in edges for leg in ("complex", "solvent")}


@pytest.mark.parametrize("selected", ["ring", "chain"])
def test_changed_topology_is_refused_before_a_partial_resume(tmp_path, selected):
    from cufep.rbfe import prep

    original = load_rbfe_config(_ring_case(tmp_path, third=True))
    original.network.edges = [("ring", "chain"), ("chain", "second")]
    resolved = run.resolve_single_edge(original)
    assert resolved.alchemy.septop_edges == [("ring", "chain")]
    ligands = run.ligands_of(resolved)
    info = prep.edge_made_from(resolved, ligands[1], ligands[2], resolved.solvation.box_shape)
    folder = tmp_path / "edges" / "chain~second" / "prep"
    folder.mkdir(parents=True)
    marker = folder / "prep.json"
    marker.write_text(json.dumps({"made_from": info}))
    original.alchemy.topology = "septop"
    changed = run.resolve_single_edge(original)
    assert not changed.sampling.gcmc.enabled and original.sampling.gcmc.enabled
    with pytest.raises(WorkflowError, match="other inputs or settings"):
        edges = changed.network.edges
        run.check_before_writing(changed, tmp_path, ligands, edges, [e for e in edges if e[0] == selected],
                                 ["solvent"], True, lambda msg: None)
    assert json.loads(marker.read_text()) == {"made_from": info}
