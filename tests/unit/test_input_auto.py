"""User choices survive loaders and expanded templates, without changing resolved records."""
from __future__ import annotations

import pytest
import yaml
from click.testing import CliRunner

from cufep.cli import main
from cufep.config.schema import load_config
from cufep.rbfe.config import RbfeConfig


@pytest.mark.needs("openff.toolkit", "rdkit")
def test_full_template_preserves_automatic_charge_and_phosphate_choices(repo, tmp_path):
    from cufep.run import _automatic_absolute
    from cufep.workflow import ligands_of_run

    source = load_config(repo / "examples/kinase_jnk1/one_ligand_auto.yaml")
    path = tmp_path / "expanded.yaml"
    output = CliRunner().invoke(main, ["init", str(source.system.protein), str(source.system.ligand),
                                       "--full", "-o", str(path)])
    assert output.exit_code == 0, output.output
    data = yaml.safe_load(path.read_text())
    assert data["alchemy"]["charge_change"] == data["forcefield"]["phosphorylated"] == "auto"
    assert data["sampling"]["rest2"]["region"] == "auto"
    cfg = load_config(path)
    cfg.system.ligand_names = source.system.ligand_names
    resolved = _automatic_absolute(cfg, ligands_of_run(cfg), None)
    assert (resolved.alchemy.charge_change, resolved.sampling.rest2.region) == ("counterion", "ligand")
    assert "phosphorylated" not in cfg.forcefield.model_fields_set
    data["alchemy"]["charge_change"] = "reject"
    data["forcefield"]["phosphorylated"] = False
    path.write_text(yaml.safe_dump(data))
    strict = load_config(path)
    assert _automatic_absolute(strict, ligands_of_run(cfg), None).alchemy.charge_change == "reject"
    assert "phosphorylated" in strict.forcefield.model_fields_set


@pytest.mark.parametrize("option", ["septop", "water_swap", "mixed"])
def test_disable_only_implicit_gcmc_for_incompatible_water_moves(option):
    data = {"system": {"protein": "p", "ligands": "l"}, "sampling": {"gcmc": {"enabled": "auto"}}}
    if option == "water_swap":
        data["sampling"]["water_swap"] = {"enabled": True}
    elif option == "mixed":
        data["network"] = {"edges": [["a", "b"], ["b", "c"]]}
        data["alchemy"] = {"topology": "auto", "septop_edges": [["a", "b"]], "charge_change": "auto"}
    else:
        data["alchemy"] = {"topology": "septop"}
    cfg = RbfeConfig.model_validate(data)
    assert not cfg.sampling.gcmc.enabled
    assert RbfeConfig.model_validate(cfg.model_dump()) == cfg
    assert data["sampling"]["gcmc"] == {"enabled": "auto"}
    for choice in ({"enabled": True}, {"attempts": 5000}, {"ncmc": {}}):
        data["sampling"]["gcmc"] = choice
        with pytest.raises(ValueError, match="gcmc"):
            RbfeConfig.model_validate(data)
    del data["sampling"]["gcmc"]
    assert not RbfeConfig.model_validate(data).sampling.gcmc.enabled


def test_implicit_water_choice_does_not_mutate_a_shared_sampling_model():
    hybrid = RbfeConfig(system={"protein": "p", "ligands": "l"})
    separated = RbfeConfig(system=hybrid.system, sampling=hybrid.sampling, alchemy={"topology": "septop"})
    assert hybrid.sampling.gcmc.enabled
    assert not separated.sampling.gcmc.enabled
    assert RbfeConfig(system=hybrid.system, sampling=separated.sampling).sampling.gcmc.enabled


def test_endpoint_md_requires_a_nonzero_frame_threshold_before_simulation():
    # Four retained frames would round the 15% fallback threshold down to zero.
    short = {"trajectories": 1, "length_ns": 0.04, "discard_ns": 0, "frame_interval_ps": 10}
    with pytest.raises(ValueError, match=r"septop_restraints.interactions: 4 frame.*fallback_frame_fraction"):
        RbfeConfig(system={"protein": "p", "ligands": "l"},
                   alchemy={"topology": "septop", "septop_restraints": {"interactions": short}})


def test_mixed_edges_are_directed_and_unique():
    data = {"system": {"protein": "p", "ligands": "l"}, "network": {"edges": [["a", "b"], ["b", "c"]]}}
    for choice in ([["a", "b"], ["b", "a"]], [["b", "a"]], [["a", "z"]]):
        with pytest.raises(ValueError, match="septop_edges"):
            RbfeConfig.model_validate(dict(data, alchemy={"septop_edges": choice}))
    with pytest.raises(ValueError, match="septop_restraints"):
        RbfeConfig.model_validate(dict(data, alchemy={"topology": "septop",
                                                     "septop_restraints": {"selection": "pose",
                                                                           "interactions": {"trajectories": 1}}}))


@pytest.mark.needs("rdkit", "openff.toolkit", "kartograf", "lomap")
@pytest.mark.parametrize(("example", "field"), [("one_edge_auto", "axes"), ("state_populations", "axes_by_edge")])
def test_axis_recommendations_can_be_used_as_yaml_without_changing_the_input(tmp_path, repo, example, field):
    from cufep.rbfe.config import load_rbfe_config

    source = repo / f"examples/rbfe_jnk1/{example}.yaml"
    baseline = load_rbfe_config(source)
    result = CliRunner().invoke(main, ["rbfe", "plan", str(source), "--suggest-flip-axes"])
    assert result.exit_code == 0, result.output
    assert "±60" in result.output or "±120" in result.output
    data = baseline.model_dump(mode="json", exclude_unset=True)
    suggestion = yaml.safe_load(result.output.split("---\n")[-1])["sampling"]
    data.setdefault("sampling", {}).update(suggestion)
    assert data["sampling"]["terminal_flip"][field]
    path = tmp_path / "selected.yaml"
    path.write_text(yaml.safe_dump(data))
    follow = CliRunner().invoke(main, ["rbfe", "plan", str(path)])
    assert follow.exit_code == 0, follow.output
    assert load_rbfe_config(source) == baseline
