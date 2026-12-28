"""Keep ordinary one-ligand and one-edge inputs independent of benchmark flags."""

import numpy as np
import pytest
import yaml
from conftest import reference_context
from pydantic import ValidationError

from cufep.config.schema import Config, load_config
from cufep.rbfe.config import RbfeConfig, load_rbfe_config
from cufep.rbfe.leg import hybrid_settings
from cufep.rbfe.run import edges_of, ligands_of
from cufep.sampling.swap_spec import water_swap_spec
from cufep.sampling.worker import LegSpec, water_movers
from cufep.workflow import WorkflowError, samples_settings


@pytest.mark.needs("openff.toolkit", "rdkit")
def test_one_edge_keeps_direction_and_excludes_unselected_records(repo):
    examples = repo / "examples"
    for source, pair in (("rbfe_tyk2/one_edge.yaml", ("ejm_31", "ejm_46")),
                         ("rbfe_tyk2/one_edge_water_swap.yaml", ("ejm_31", "ejm_46")),
                         ("rbfe_jnk1/one_edge_charge.yaml", ("6a", "19a_charg"))):
        config = load_rbfe_config(examples / source)
        selected = ligands_of(config)
        assert {m.name for m in selected} == set(pair)
        assert edges_of(config, selected)[0] == [pair]
        assert config.sampling.repeats == 1
    default = load_rbfe_config(examples / "rbfe_tyk2/one_edge.yaml")
    assert default.sampling.terminal_flip.enabled and default.sampling.gcmc.enabled
    assert "water_swap" not in hybrid_settings(default, "complex")
    assert "charge_change" not in hybrid_settings(default, "complex")["rbfe"]["alchemy"]


@pytest.mark.parametrize("relative", [False, True])
def test_only_complex_samples_depend_on_swap(repo, relative):
    if relative:
        cfg = load_rbfe_config(repo / "examples/rbfe_tyk2/one_edge_water_swap.yaml")
        settings = hybrid_settings
    else:
        cfg = load_config(repo / "examples/kinase_tyk2/config_water_swap.yaml")
        settings = samples_settings
        assert cfg.sampling.repeats == 3 and cfg.sampling.production("complex") == 10
    before = cfg.model_dump(mode="json")
    del before["sampling"]["water_swap"]
    old = type(cfg).model_validate(before)
    assert settings(cfg, "solvent") == settings(old, "solvent")
    previous = settings(old, "complex")
    assert "water_swap" not in previous
    assert settings(cfg, "complex") == {**previous, "water_swap": cfg.sampling.water_swap.model_dump()}
    assert not old.sampling.water_swap.enabled
    assert not cfg.sampling.gcmc.enabled
    cfg.sampling.water_swap.stages = 12
    cfg.sampling.water_swap.steps_per_stage = 6
    custom = settings(cfg, "complex")["water_swap"]
    assert (custom["stages"], custom["steps_per_stage"]) == (12, 6)
    assert settings(cfg, "solvent") == settings(old, "solvent")
    assert type(cfg).model_validate(yaml.safe_load(yaml.safe_dump(cfg.model_dump(mode="json")))) == cfg


@pytest.mark.parametrize("relative,override", [
    (True, {"sampling": {"gcmc": {"enabled": True}}}),
    (True, {"alchemy": {"charge_change": "water_to_ion"}}),
    (False, {"sampling": {"relocation_mc": {"enabled": True}}}),
    (False, {"forcefield": {"water": "amber14/opc.xml"}}),
    (False, {"sampling": {"water_swap": {"enabled": True, "center_atom": "CA"}}}),
    (False, {"dynamics": {"timestep_fs": 3}}),
    (False, {"sampling": {"water_swap": {"enabled": True, "steps_per_stage": 3}}}),
    (True, {"sampling": {"water_swap": {"enabled": True, "stages": 0}}}),
    (True, {"sampling": {"water_swap": {"enabled": False, "stages": 20}}}),
])
def test_incompatible_swap_refused_before_sampling(relative, override):
    data = {"system": {"protein": "p.pdb", "ligands" if relative else "ligand": "l.sdf"},
            "backend": {"name": "openmm"},
            "sampling": {"water_swap": {"enabled": True}, "gcmc": {"enabled": False}}}
    for section, values in override.items():
        data.setdefault(section, {}).update(values)
    with pytest.raises(ValidationError, match="water_swap"):
        (RbfeConfig if relative else Config).model_validate(data)


@pytest.mark.parametrize("relative", [False, True])
def test_solvent_source_is_relative_to_yaml_and_output_stays_relative_to_workdir(relative, tmp_path):
    key = "ligands" if relative else "ligand"
    path = tmp_path / "trial.yaml"
    path.write_text(f"system: {{protein: p, {key}: l}}\noutput: {{dir: trial, reuse_solvent_from: original}}\n")
    cfg = (load_rbfe_config if relative else load_config)(path)
    assert cfg.output.reuse_solvent_from == tmp_path / "original"
    assert str(cfg.output.dir) == "trial"


def test_site_and_worker_on_prepared_complex(dipeptides_in_water, repo, monkeypatch):
    from cufep import workflow
    from cufep.alchemy.restraints import BoreschRestraint

    system, top, x, box, ligand, protein = dipeptides_in_water
    cfg = load_config(repo / "examples/kinase_tyk2/config_water_swap.yaml")
    ca = next(a for a in top.atoms() if a.index in protein and a.name == "CA")
    prep = dict(topology=top, positions=x, box=box, ligand=ligand, protein=protein,
                input_chains={ca.residue.chain.id: "H"})
    options = cfg.sampling.water_swap
    options.stages, options.steps_per_stage = 16, 8
    auto = water_swap_spec(options, prep)
    assert auto.centre == ca.index
    options.center_atom = f"H:{ca.residue.id}:CA"
    swap = water_swap_spec(options, prep, ligand=ligand)
    assert swap.centre == ca.index
    assert all(list(top.atoms())[i].name == "O" for i in swap.waters[:3, 0])
    # The fixture uses a peptide for the ligand, with no SDF of rotatable bonds.
    monkeypatch.setattr(workflow, "softened_axes_of", lambda prep: [])
    restraint = BoreschRestraint(tuple(protein[:3]), tuple(ligand[:3]), 0.8, 1.6, 1.6, 0, 2, 1)
    built = workflow.alchemical_leg(cfg, system, prep, box, restraint, True)
    assert built.relocation.centre == ca.index
    ctx = reference_context(built.alch.system, x, box)
    spec = LegSpec("complex", built.xml, [], len(x), relocation=built.relocation, backend="openmm")
    mover, steps, gcmc, _ = water_movers(spec, ctx, start=9)
    assert gcmc is None and steps == 6400
    assert mover.mover.volume == pytest.approx(np.linalg.det(box))
    assert (mover.mover.stages, mover.mover.steps_per_stage) == (16, 8)
    options.center_atom = "H:999:CA"
    with pytest.raises(WorkflowError, match="matches 0"):
        water_swap_spec(options, prep)


def test_water_override_cannot_bypass_water_swap_validation(tmp_path, repo, monkeypatch):
    from cufep.rbfe import run

    cfg = load_rbfe_config(repo / "examples/rbfe_tyk2/one_edge_water_swap.yaml")
    cfg.forcefield.water = "amber14/opc.xml"
    cfg.output.dir = tmp_path / "new"
    monkeypatch.setattr(run, "_run", lambda *args: pytest.fail("incompatible overrides reached execution"))
    with pytest.raises(ValueError, match="water_swap"):
        run.run_rbfe(cfg)
    assert not cfg.output.dir.exists()


def test_swap_never_uses_legacy_complex_samples(tmp_path, repo):
    from cufep.sampling.storage import conditions_differences
    from cufep.workflow import unrecorded_samples_problems

    cfg = load_config(repo / "examples/kinase_tyk2/config_water_swap.yaml")
    current = {"settings": samples_settings(cfg, "complex")}
    assert any("water_swap" in message for message in conditions_differences({}, current))
    assert conditions_differences({}, {"settings": samples_settings(cfg, "solvent")}) == []
    for leg in ("complex", "solvent"):
        issues = unrecorded_samples_problems({}, 4400, tmp_path, cfg, leg, 10, None, 4)
        assert any("water_swap" in issue for issue in issues) == (leg == "complex")


def test_swap_and_ordinary_npt_have_distinct_records(repo):
    from cufep.workflow import water_moves_differ, water_moves_of

    cfg = load_rbfe_config(repo / "examples/rbfe_tyk2/one_edge_water_swap.yaml")
    settings = hybrid_settings(cfg, "complex")
    swapped = water_moves_of({"settings": settings})
    cfg.sampling.water_swap.enabled = False
    control = water_moves_of({"settings": hybrid_settings(cfg, "complex")})
    assert water_moves_differ(swapped, control)
