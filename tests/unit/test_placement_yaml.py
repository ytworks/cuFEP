"""Both product entry points expose the same scheduler and keep old YAML meaningful."""
from __future__ import annotations

import pytest
import yaml
from click.testing import CliRunner

from cufep.cli import main
from cufep.config.schema import Config
from cufep.rbfe.config import RbfeConfig


@pytest.mark.parametrize("relative", [False, True])
@pytest.mark.needs("openff.toolkit", "rdkit", "prolif", "MDAnalysis", "pdbfixer", "kartograf", "lomap")
def test_bar_yaml_reaches_the_planner_and_round_trips(relative, repo, tmp_path):
    from cufep.workflow import als_settings

    source = repo / ("examples/rbfe_tyk2/one_edge.yaml" if relative else "examples/kinase_tyk2/config.yaml")
    model = RbfeConfig if relative else Config
    data = yaml.safe_load(source.read_text())
    for key in ("protein", "ligands" if relative else "ligand"):
        data["system"][key] = str(source.parent / data["system"][key])
    path = tmp_path / "bar.yaml"
    adaptive = {"method": "bar", "bar_iterations": 2}
    data["lambda_schedule"] = {"adaptive": adaptive}
    path.write_text(yaml.safe_dump(data))
    cfg = model.model_validate(data)
    assert model.model_validate(cfg.model_dump(mode="json")) == cfg
    if not relative:
        for leg in ("complex", "solvent"):
            settings = als_settings(cfg, leg)
            assert settings.method == "bar" and settings.bar_iterations == 2
    preview = CliRunner().invoke(main, (["rbfe"] if relative else []) + ["plan", str(path)])
    assert preview.exit_code == 0, preview.output
    assert "BAR only" in preview.output and "2 BAR" in preview.output
    assert "overlap threshold" not in preview.output and "overlap of neighbouring windows" not in preview.output
    adaptive.pop("method")
    assert model.model_validate(data).lambda_schedule.adaptive.placement_method == "bar_then_overlap"
    adaptive["method"] = "overlap"
    with pytest.raises(ValueError, match="bar_iterations"):
        model.model_validate(data)
    adaptive.clear()
    adaptive["method"] = "bar"
    assert model.model_validate(data).lambda_schedule.adaptive.bar_rounds == 1
    adaptive["bar_options"] = {"damping": True}
    with pytest.raises(ValueError, match="damping"):
        model.model_validate(data)
    del adaptive["bar_options"]
    data["lambda_schedule"]["mode"] = "fixed"
    with pytest.raises(ValueError, match="adaptive"):
        model.model_validate(data)


@pytest.mark.parametrize("relative", [False, True])
def test_a_new_placement_request_cannot_silently_reuse_overlapping_windows(tmp_path, relative):
    from cufep import workflow
    from cufep.alchemy.schedule import fixed_schedule
    from cufep.rbfe.leg import check_leg_reuse

    root = tmp_path / "a~b"
    folder = root / "repeat_0" / "solvent"
    folder.mkdir(parents=True)
    path = folder / "schedule.yaml"
    model = RbfeConfig if relative else Config
    cfg = model(system={"protein": "p", "ligands" if relative else "ligand": "l"},
                lambda_schedule={"adaptive": {"method": "bar", "bar_iterations": 2}})
    if relative:
        cfg.sampling.terminal_flip.enabled = False
    route = None if relative else workflow.path_of(cfg, "solvent")
    stages = ["morph"] if relative else list(route.stages)
    scheduled = fixed_schedule(stages, dict.fromkeys(stages, 5), cfg.sampling.rest2.scale, path=route)
    scheduled.mode = "adaptive"
    scheduled.provenance = {"method": "adaptive lambda scheduling", "bar_iterations": 2}
    scheduled.save(path, leg="solvent")
    before = path.read_bytes()
    with pytest.raises(workflow.WorkflowError, match="bar_then_overlap.*--reschedule"):
        if relative:
            check_leg_reuse(cfg, root, "solvent", 0)
        else:
            workflow.check_leg_reuse(cfg, root, "solvent", 0, {}, 1)
    assert path.read_bytes() == before
    scheduled.provenance = {"method": "bar", "bar_iterations": 2}
    workflow.check_placement(cfg, scheduled, "solvent", path)
    cfg.lambda_schedule.adaptive.bar_options.damping = 0.4
    with pytest.raises(workflow.WorkflowError, match="--reschedule"):
        workflow.check_placement(cfg, scheduled, "solvent", path)


def test_rbfe_init_full_takes_an_ordinary_two_pose_input(repo, tmp_path):
    from cufep.rbfe.config import load_rbfe_config

    paths = repo / "examples/rbfe_tyk2"
    out = tmp_path / "full.yaml"
    result = CliRunner().invoke(main, ["rbfe", "init", str(paths / "protein.pdb"), str(paths / "ligands.sdf"),
                                       "--full", "-o", str(out)])
    assert result.exit_code == 0, result.output
    cfg = load_rbfe_config(out)
    assert cfg.system.ligands == paths / "ligands.sdf"
    assert not cfg.sampling.gcmc.model_fields_set
    assert "topology" not in cfg.alchemy.model_fields_set
    doc = yaml.safe_load(out.read_text())
    assert doc["lambda_schedule"]["adaptive"]["method"] == "auto"
    assert "septop_restraints" in doc["alchemy"]
    assert "axes_by_edge" in doc["sampling"]["terminal_flip"]
