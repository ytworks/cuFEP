"""Expanded input files expose options without turning automatic choices into overrides."""
from __future__ import annotations

from copy import deepcopy

import pytest
import yaml
from pydantic import BaseModel

from cufep.config.schema import Config
from cufep.config.template import full_template
from cufep.rbfe.config import RbfeConfig


def _config(kind, **overrides):
    key = "ligands" if kind is RbfeConfig else "ligand"
    return kind(system={"protein": "pocket #1.pdb", key: "test: poses.sdf"},
                output={"dir": "runs/selected"}, **overrides)


def _check_keys(model, section, path=""):
    for key in type(model).model_fields:
        value = getattr(model, key)
        field = f"{path}.{key}" if path else key
        if path == "sampling.gcmc" and section["enabled"] == "auto" and key != "enabled":
            continue
        if field in ("alchemy.septop_restraints.interactions", "alchemy.septop_restraints.selection",
                     "lambda_schedule.adaptive.bar_options"):
            continue
        assert key in section, field
        if isinstance(value, BaseModel):
            _check_keys(value, section[key], field)


@pytest.mark.parametrize("kind", [Config, RbfeConfig])
def test_expanded_template_includes_defaults_and_round_trips_as_automatic_input(kind):
    original = _config(kind)
    before = original.model_copy(deep=True)
    text = full_template(original)
    assert original == before and full_template(original) == text
    data = yaml.safe_load(text)
    _check_keys(original, data)
    assert data["system"]["use_sdf_experiment"] is True
    assert data["output"] == {"dir": "runs/selected", "reuse_solvent_from": None}
    assert data["sampling"]["water_swap"]["stages"] == 80
    assert data["sampling"]["water_swap"]["steps_per_stage"] is None
    assert data["sampling"]["rest2"]["atoms"] == data["analysis"]["state_populations"] == []
    adaptive = data["lambda_schedule"]["adaptive"]
    assert adaptive["method"] == "auto" and adaptive["bar_iterations"] == 0
    assert "bar_options" not in adaptive
    assert "overlap | bar | bar_then_overlap" in text
    assert "fractions:" in text and "pka:" in text
    assert data["forcefield"]["phosphorylated"] == data["alchemy"]["charge_change"] == "auto"
    assert data["sampling"]["rest2"]["region"] == "auto"
    restored = kind.model_validate(data)
    assert restored == original
    assert "charge_change" not in restored.alchemy.model_fields_set
    assert "phosphorylated" not in restored.forcefield.model_fields_set
    assert "region" not in restored.sampling.rest2.model_fields_set
    if kind is Config:
        assert data["sampling"]["gcmc"]["enabled"] is False
        assert data["sampling"]["gcmc"]["ncmc"] is None
    else:
        assert data["sampling"]["gcmc"] == {"enabled": "auto"}
        assert "# attempts: 2500" in text and "# ncmc: null" in text
        assert not restored.sampling.gcmc.model_fields_set
        assert data["alchemy"]["topology"] == "auto" and "topology" not in restored.alchemy.model_fields_set
        assert data["alchemy"]["septop_edges"] == []
        assert "selection" not in data["alchemy"]["septop_restraints"]
        assert "# selection: auto" in text
        assert "# interactions:" in text and "#   trajectories: 4" in text
        assert data["sampling"]["terminal_flip"]["axes_by_edge"] == []


@pytest.mark.parametrize("kind", [Config, RbfeConfig])
def test_commented_gcncmc_and_water_swap_options_are_usable(kind):
    text = full_template(_config(kind))
    data = yaml.safe_load(text)
    example = next(line.strip()[2:] for line in text.splitlines() if line.strip().startswith("# gcmc: {"))
    data["sampling"].update(yaml.safe_load(example))
    moves = kind.model_validate(data).sampling.gcmc
    assert moves.enabled and moves.batch_size == moves.attempts == 1
    assert (moves.ncmc.stages, moves.ncmc.steps_per_stage) == (80, 40)
    data = yaml.safe_load(text)
    data["sampling"]["water_swap"]["enabled"] = True
    assert not kind.model_validate(data).sampling.gcmc.enabled


def _comment_block(text, key):
    first = f"  # {key}:"
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == first.strip())
    prefix = lines[start].split("#")[0] + "# "
    block = []
    for line in lines[start:]:
        if not line.startswith(prefix):
            break
        block.append(line[len(prefix):])
    return yaml.safe_load("\n".join(block))


@pytest.mark.parametrize("kind", [Config, RbfeConfig])
def test_template_has_usable_bar_controls_without_changing_the_default(kind):
    text = full_template(_config(kind))
    options = _comment_block(text, "bar_options")
    assert options["bar_options"] == {"ratio_threshold": 1.4, "damping": 0.8, "max_shift": 0.08,
                                      "max_relative_shift": 0.8}
    data = yaml.safe_load(text)
    assert kind.model_validate(data).lambda_schedule.adaptive.placement_method == "overlap"
    adaptive = data["lambda_schedule"]["adaptive"]
    adaptive.update(options, method="bar")
    selected = kind.model_validate(data)
    assert selected.lambda_schedule.adaptive.bar_rounds == 1
    assert kind.model_validate(yaml.safe_load(full_template(selected))) == selected


@pytest.mark.needs("openff.toolkit", "rdkit")
@pytest.mark.parametrize("kind", [Config, RbfeConfig])
def test_template_population_example_matches_the_five_jnk1_states(kind, repo):
    from cufep.analysis.populations import population_model
    from cufep.prep.ligand import load_ligands

    text = full_template(_config(kind))
    data = yaml.safe_load(text)
    data["analysis"].update(_comment_block(text, "state_populations"))
    data["thermodynamics"]["ph"] = 7.2
    ligands = load_ligands(repo / "benchmarks/jnk1_charge/inputs/jnk1_ligands.sdf")
    table, _ = population_model(kind.model_validate(data), ligands)
    assert len(table) == len(ligands) == 5


def test_rbfe_commented_defaults_are_complete_and_independently_usable():
    text = full_template(_config(RbfeConfig))
    data = yaml.safe_load(text)
    defaults = RbfeConfig.model_validate(data)
    for group, name, model in [("sampling", "gcmc", defaults.sampling.gcmc),
                               ("alchemy", "septop_restraints", defaults.alchemy.septop_restraints)]:
        block = text.split(f"\n  {name}:\n", 1)[1]
        # Read only the indented YAML example, never any of the following sections.
        lines = []
        for line in block.splitlines():
            if not line.startswith("    "):
                break
            if line.startswith("    # "):
                lines.append(line[6:])
        example = yaml.safe_load("\n".join(lines))
        selected = deepcopy(data)
        selected[group][name].update(example)
        if group == "alchemy":
            selected[group]["topology"] = "septop"
            assert set(example["interactions"]) == set(type(model.interactions).model_fields)
            selected_cfg = RbfeConfig.model_validate(selected)
            assert selected_cfg.alchemy.septop_restraints.selection == "interactions"
            assert not selected_cfg.sampling.gcmc.enabled
        else:
            assert set(example) == set(type(model).model_fields) - {"enabled"}
            assert RbfeConfig.model_validate(selected).sampling.gcmc == model


def test_explicit_choices_and_nondefault_values_survive_expansion():
    cfg = _config(RbfeConfig, alchemy={"topology": "septop", "charge_change": "reject",
                                       "septop_restraints": {"interactions": {"trajectories": 2}}},
                  forcefield={"phosphorylated": False}, sampling={"gcmc": {"enabled": False},
                                                                  "rest2": {"region": "ligand"}})
    expanded = yaml.safe_load(full_template(cfg))
    assert expanded["alchemy"]["septop_restraints"]["interactions"]["trajectories"] == 2
    assert expanded["sampling"]["gcmc"]["enabled"] is False
    assert expanded["sampling"]["rest2"]["region"] == "ligand"
    assert expanded["forcefield"]["phosphorylated"] is False
    assert expanded["alchemy"]["charge_change"] == "reject"
    assert RbfeConfig.model_validate(expanded) == cfg
