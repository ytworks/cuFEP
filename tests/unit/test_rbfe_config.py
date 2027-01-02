"""The configuration of a relative run (cufep.rbfe.config): its documented defaults and its refusals."""
from __future__ import annotations

import re

import pytest
import yaml

from cufep.rbfe.config import RbfeConfig


def _minimal(**more) -> dict:
    return {"system": {"protein": "p.pdb", "ligands": "l.sdf"}, **more}


def test_documented_defaults_are_the_defaults_of_the_code(repo):
    """docs/rbfe.md gives the defaults of the sections of a relative run; they are those of the code."""
    text = (repo / "docs" / "rbfe.md").read_text()
    block = yaml.safe_load(re.search(r"```yaml\n(.*?)```", text, re.S).group(1))
    cfg = RbfeConfig.model_validate(_minimal())
    defaults = cfg.model_dump(mode="json")
    # Disabled switches are omitted from old-compatible dumps. Document their inactive values too.
    sampling = defaults["sampling"]
    swap = cfg.sampling.water_swap
    sampling["water_swap"] = {**swap.model_dump(mode="json"), "ligand_atom": swap.ligand_atom}
    sampling["gcmc"]["ncmc"] = cfg.sampling.gcmc.ncmc
    for name in ("relocation_mc", "record_every_window", "record_torsions", "record_whole_system_frames",
                 "boosted_end_replicas"):
        sampling.pop(name)  # ABFE only
    for section, values in block.items():
        for key, value in values.items():
            assert defaults[section][key] == value, f"{section}.{key}"
    for section in ("network", "mapping", "alchemy", "lambda_schedule", "sampling"):
        assert block[section] == defaults[section], section


@pytest.mark.parametrize("more, message", [
    ({"sampling": {"relocation_mc": {"enabled": True}}}, "a move of the ABFE"),
    ({"sampling": {"record_every_window": True}}, "a record of the complex leg of the ABFE"),
    # the checks of the grand canonical moves are those of the ABFE (cufep.config.schema.gcmc_problems)
    ({"sampling": {"gcmc": {"batch_size": 3000}}}, "batch_size"),
    ({"sampling": {"gcmc": {"enabled": True}}, "forcefield": {"water": "amber14/spce.xml"}},
     "no value for forcefield.water"),
    ({"membrane": {"enabled": True, "complex_leg": "water"}}, "complex_leg"),
    ({"network": {"edges": [["a", "a"]]}}, "to itself"),
    ({"network": {"edges": [["a", "b"], ["b", "a"]]}}, "twice"),
    ({"analysis": {"lrc": "isotropic"}}, "lrc"),
    ({"analysis": {"lrc": "reweight"}}, "lrc"),
    ({"sampling": {"record_lrc": True}}, "record_lrc"),
    ({"sampling": {"rest2": {"scale": 1, "boundary_torsions": True}}}, "boundary_torsions"),
    ({"sampling": {"rest2": {"region": "ligand", "boundary_torsions": True}}}, "boundary_torsions"),
    ({"sampling": {"rest2": {"scale": 1, "schedule": "index_linear_h"}}}, "rest2.schedule"),
    ({"sampling": {"rest2": {"scale": 1, "schedule": "index_square_h"}}}, "rest2.schedule"),
    # Explicit starts must fit both limits.
    ({"lambda_schedule": {"adaptive": {"initial_windows": 12, "candidates": 11}}},
     "12 windows do not fit on 11 candidates"),
    ({"lambda_schedule": {"adaptive": {"initial_windows": 12, "max_windows": 11}}}, "max_windows"),
    ({"lambda_schedule": {"adaptive": {"initial_windows": [0, 0.25, 0.5, 1], "max_windows": 3}}}, "max_windows"),
    ({"sampling": {"rest2": {"scale": float("inf")}}}, "finite"),
    # the perturbed region of REST2 heats atoms of the ligand only; it is the default
    ({"sampling": {"rest2": {"region": "perturbed", "residues": ["B:960"]}}}, "heats atoms of the ligand only"),
    ({"sampling": {"rest2": {"residues": ["B:960"]}}}, "heats atoms of the ligand only"),
])
def test_settings_a_relative_run_cannot_take_are_refused_when_read(more, message):
    with pytest.raises(ValueError, match=message):
        RbfeConfig.model_validate(_minimal(**more))


@pytest.mark.parametrize("sampling,enabled,mover", [
    ({}, False, None),
    ({"gcmc": {}}, False, None),
    ({"gcmc": {"attempts": 5000}}, False, None),
    ({"gcmc": {"ncmc": {"enabled": False}}}, False, None),
    ({"gcmc": {"enabled": True}}, True, None),
    ({"gcmc": {"enabled": True, "ncmc": {"enabled": False}}}, True, None),
    ({"gcmc": {"ncmc": {}}}, True, "ncmc"),
    ({"gcmc": {"ncmc": {"enabled": True}}}, True, "ncmc"),
    ({"water_swap": {"enabled": True}}, False, "swap"),
])
def test_water_to_ion_moves_require_opt_in_and_round_trip(sampling, enabled, mover):
    from cufep.workflow import gcmc_in

    cfg = RbfeConfig.model_validate(_minimal(alchemy={"charge_change": "water_to_ion"}, sampling=sampling))
    assert gcmc_in(cfg, "complex") is enabled and not gcmc_in(cfg, "solvent")
    assert (cfg.sampling.gcmc.ncmc is not None) == (mover == "ncmc")
    assert cfg.sampling.water_swap.enabled == (mover == "swap")
    saved = cfg.model_dump(mode="json")
    assert saved["sampling"]["gcmc"]["enabled"] is enabled
    assert RbfeConfig.model_validate(saved) == cfg


def test_water_to_ion_defaults_are_resolved_before_checks():
    data = _minimal(alchemy={"charge_change": "water_to_ion"}, thermodynamics={"temperature_K": 310.})
    assert not RbfeConfig.model_validate(data).sampling.gcmc.enabled
    with pytest.raises(ValueError, match="temperature_K"):
        RbfeConfig.model_validate({**data, "sampling": {"gcmc": {"enabled": True}}})
    with pytest.raises(ValueError, match="requires enabled"):
        RbfeConfig.model_validate({**data, "sampling": {"gcmc": {"enabled": False, "ncmc": {}}}})
    # Revalidating an edited model retains the distinction between omitted and explicit flags.
    cfg = RbfeConfig.model_validate(_minimal())
    cfg.alchemy.charge_change = "water_to_ion"
    assert not RbfeConfig.model_validate(cfg).sampling.gcmc.enabled
    cfg.sampling.gcmc.enabled = True
    assert RbfeConfig.model_validate(cfg).sampling.gcmc.enabled


def test_water_to_ion_does_not_change_shared_neutral_sampling():
    neutral = RbfeConfig.model_validate(_minimal())
    charged = RbfeConfig.model_validate(_minimal(alchemy={"charge_change": "water_to_ion"}, sampling=neutral.sampling))
    assert not charged.sampling.gcmc.enabled
    assert neutral.sampling.gcmc.enabled


def test_disabled_ncmc_keeps_instantaneous_settings():
    def sampling(**gcmc):
        return RbfeConfig.model_validate(_minimal(sampling={"gcmc": gcmc})).sampling

    assert sampling(ncmc={"enabled": False}) == sampling()
    assert sampling(attempts=12, batch_size=6, ncmc={"enabled": False}) == sampling(attempts=12, batch_size=6)
    with pytest.raises(ValueError, match="ncmc"):
        sampling(ncmc={"enabled": False, "radius_nm": 0.5})


@pytest.mark.parametrize("settings, start", [
    ({}, 12), ({"candidates": 11}, 11), ({"max_windows": 10}, 10),
    ({"candidates": 9, "max_windows": 11}, 9), ({"candidates": 11, "max_windows": 8}, 8),
    ({"initial_windows": 9, "candidates": 11}, 9),
    ({"initial_windows": [0, 0.3, 1], "candidates": 11}, [0, 0.3, 1]),
])
def test_only_an_omitted_relative_start_is_adjusted_to_fit_the_limits(tmp_path, settings, start):
    from cufep.rbfe.config import load_rbfe_config

    path = tmp_path / "config.yaml"
    data = _minimal()
    if settings:
        data["lambda_schedule"] = {"adaptive": settings}
    path.write_text(yaml.safe_dump(data))
    cfg = load_rbfe_config(path)
    assert cfg.lambda_schedule.adaptive.initial_windows == start
    saved = cfg.model_dump(mode="json")
    assert saved["lambda_schedule"]["adaptive"]["initial_windows"] == start
    assert RbfeConfig.model_validate(saved) == cfg


@pytest.mark.parametrize("schedule, field", [
    ({"adaptive": {"max_windows": 2}}, "max_windows"),
    ({"adaptive": {"initial_windows": 2}}, "initial_windows"),
    ({"adaptive": {"initial_windows": [0, 1], "max_windows": 2}}, "initial_windows"),
    ({"mode": "fixed", "windows": 2}, "lambda_schedule.windows"),
    ({"mode": "fixed", "windows": {"complex": 12, "solvent": [0, 1]}}, "solvent"),
    ({"mode": "fixed", "windows": {"complex": [0, 1e-20, 1], "solvent": 12}}, "complex"),
])
def test_rest2_requires_a_heated_window_before_a_run_writes_anything(tmp_path, schedule, field):
    from click.testing import CliRunner

    from cufep import cli

    path, out = tmp_path / "config.yaml", tmp_path / "output"
    data = _minimal(lambda_schedule=schedule)
    path.write_text(yaml.safe_dump(data))
    result = CliRunner().invoke(cli.main, ["rbfe", "run", str(path), "-o", str(out)])
    assert result.exit_code == 1 and "REST2" in result.output and field in result.output, result.output
    assert not out.exists()
    data["sampling"] = {"rest2": {"scale": 1}}
    RbfeConfig.model_validate(data)


@pytest.mark.parametrize("intervals", [1, 2])
def test_rest2_cannot_reuse_unheated_windows_even_when_the_record_has_the_right_peak(tmp_path, intervals):
    from cufep.alchemy.schedule import fixed_schedule
    from cufep.rbfe.leg import STAGES, _schedule_from_solvent, check_leg_reuse
    from cufep.rbfe.run import check_legs_have_their_windows, check_windows_of_the_solvent_leg
    from cufep.workflow import WorkflowError

    cfg = RbfeConfig.model_validate(_minimal(sampling={"terminal_flip": {"enabled": False}},
                                            lambda_schedule={"adaptive": {"legs": "solvent"}}))
    edge = tmp_path / "edges" / "a~b"
    solvent = edge / "repeat_0" / "solvent"
    solvent.mkdir(parents=True)
    schedule = fixed_schedule(STAGES, {"morph": intervals})
    schedule.rest2_scale = cfg.sampling.rest2.scale
    path = solvent / "schedule.yaml"
    schedule.save(path)
    original = path.read_bytes()
    with pytest.raises(WorkflowError, match="REST2.*--reschedule"):
        check_leg_reuse(cfg, edge, "solvent", 0)
    # A directory can hold a schedule with no prepared systems for check_leg_reuse yet.
    with pytest.raises(WorkflowError, match="REST2.*--reschedule"):
        check_legs_have_their_windows(tmp_path, [("a", "b")], 1, None)
    (solvent / "start_configs.npz").touch()
    with pytest.raises(WorkflowError, match="REST2"):
        check_windows_of_the_solvent_leg(cfg, tmp_path, [("a", "b")], ["complex"])
    with pytest.raises(WorkflowError, match="REST2"):
        _schedule_from_solvent(cfg, edge, 0, lambda line: None)
    assert path.read_bytes() == original


def test_the_complex_leg_is_pre_equilibrated_with_the_solute_held_and_no_free_md():
    """The pre-equilibration of a complex leg of a relative run: the pose that was given, held through NVT and NPT
    and through the equilibration of a new bilayer, without free MD (docs/rbfe.md, "Sampling")."""
    from cufep.workflow import pre_equilibration_parts

    rcfg = RbfeConfig.model_validate(_minimal())
    assert pre_equilibration_parts(rcfg, "complex", False) == (0.0, True)
    in_bilayer = RbfeConfig.model_validate(_minimal(membrane={"enabled": True}))
    assert pre_equilibration_parts(in_bilayer, "complex", True) == (in_bilayer.membrane.equilibration_ns, True)
    assert pre_equilibration_parts(rcfg, "solvent", False) == (rcfg.sampling.pre_equilibration.solvent.md_ns, False)


def test_complex_legs_alone_that_take_the_windows_of_a_solvent_leg_without_them_are_refused(tmp_path):
    """With `lambda_schedule.adaptive.legs: solvent` a complex leg takes the windows of the solvent leg of its edge;
    `cufep rbfe run --leg complex` before that leg has them is refused before the edges are prepared (the complex
    leg would otherwise wait for ever for a solvent leg that is not run)."""
    from cufep.rbfe.run import check_windows_of_the_solvent_leg
    from cufep.workflow import WorkflowError

    paper = RbfeConfig.model_validate(_minimal(lambda_schedule={"adaptive": {"legs": "solvent"}}))
    edges = [("a", "b")]
    with pytest.raises(WorkflowError, match="a~b/repeat_0"):
        check_windows_of_the_solvent_leg(paper, tmp_path, edges, ["complex"])
    for allowed in (None, ["solvent"], ["complex", "solvent"]):
        check_windows_of_the_solvent_leg(paper, tmp_path, edges, allowed)
    check_windows_of_the_solvent_leg(RbfeConfig.model_validate(_minimal()), tmp_path, edges, ["complex"])
    solvent = tmp_path / "edges" / "a~b" / "repeat_0" / "solvent"
    solvent.mkdir(parents=True)
    for name in ("schedule.yaml", "start_configs.npz"):
        (solvent / name).write_text("")
    # the windows it would take are read before anything is set aside: an empty file is no schedule (review of
    # 098f16a), one of the solvent leg of the REST2 scale of the run is taken
    with pytest.raises(WorkflowError, match="a~b/repeat_0"):
        check_windows_of_the_solvent_leg(paper, tmp_path, edges, ["complex"])
    from cufep.alchemy.schedule import fixed_schedule
    from cufep.rbfe.leg import STAGES

    scale = paper.sampling.rest2.scale if paper.sampling.rest2.scale > 1.0 else 1.0
    fixed_schedule(STAGES, {stage: 3 for stage in STAGES}, rest2_scale=scale).save(solvent / "schedule.yaml")
    check_windows_of_the_solvent_leg(paper, tmp_path, edges, ["complex"])


@pytest.mark.parametrize("failed, missing, code", [([], ["a~b"], 0), (["a~b/r1/complex"], [], 1)])
def test_the_exit_code_is_that_of_the_jobs_of_this_run(monkeypatch, tmp_path, failed, missing, code):
    """Review of PR #17: the exit code said whether every edge had a ddG. A run of --leg solvent alone that
    succeeded ended with 1 (the complex legs were not run), and a repeat that failed next to one that gave the ddG
    ended with 0. It is 1 exactly when a job of this run failed."""
    from click.testing import CliRunner

    from cufep import cli
    from cufep.rbfe import run as run_module

    summary = {"edges": [{"edge": e} for e in missing] + [{"edge": "x~y", "ddg": 1.0}], "failed_in_this_run": failed}
    monkeypatch.setattr(run_module, "run_rbfe", lambda *args, **kwargs: summary)
    monkeypatch.setattr(cli, "_load_rbfe", lambda path: RbfeConfig.model_validate(_minimal()))
    (tmp_path / "c.yaml").write_text("x: 1\n")
    result = CliRunner().invoke(cli.main, ["rbfe", "run", str(tmp_path / "c.yaml")])
    assert result.exit_code == code, result.output


def test_a_relative_run_makes_grand_canonical_moves_of_water_in_the_complex_leg_by_default():
    """The owner's decision of 2026-11-28: on by default in the complex leg of a relative calculation (off in the
    ABFE); the solvent leg never has them."""
    from cufep.config.schema import Config
    from cufep.workflow import gcmc_in

    rcfg = RbfeConfig.model_validate(_minimal())
    assert rcfg.sampling.gcmc.enabled is True
    assert gcmc_in(rcfg, "complex") and not gcmc_in(rcfg, "solvent")
    assert Config.model_validate({"system": {"protein": "p.pdb", "ligand": "l.sdf"}}).sampling.gcmc.enabled is False
    off = RbfeConfig.model_validate(_minimal(sampling={"gcmc": {"enabled": False}}))
    assert not gcmc_in(off, "complex")
    # the values of the water that auto gives are those of 298.15 K, 1 bar and a cutoff of 0.9 nm (review of PR #21):
    # a relative run under other conditions, whose moves are on by default, is told what it can do
    with pytest.raises(ValueError, match="were determined at 298.15 K, 1 bar, 0.15 M and a cutoff of 0.9 nm; "
                                         "this run has thermodynamics.temperature_K = 310") as refused:
        RbfeConfig.model_validate(_minimal(thermodynamics={"temperature_K": 310.0}))
    assert "give the numbers of these conditions" in str(refused.value)
    assert "sampling.gcmc.enabled: false" in str(refused.value)
    RbfeConfig.model_validate(_minimal(thermodynamics={"temperature_K": 310.0}, sampling={"gcmc": {"enabled": False}}))
    # a YAML that gives only some of the settings of the moves keeps them on (they were switched off so before)
    some = RbfeConfig.model_validate(_minimal(sampling={"gcmc": {"attempts": 5000}}))
    assert gcmc_in(some, "complex") and some.sampling.gcmc.attempts == 5000



def test_default_lambda_points_for_new_relative_legs():
    from cufep.alchemy.schedule import first_iteration_states, schedule_from_windows
    from cufep.rbfe.leg import STAGES

    cfg = RbfeConfig.model_validate(_minimal())
    adaptive = cfg.lambda_schedule.adaptive
    scale = cfg.sampling.rest2.scale
    start = first_iteration_states(STAGES, {"morph": adaptive.initial_windows}, adaptive.candidates, scale)
    assert [s.lambda_hybrid for s in start] == [0, .09, .18, .27, .36, .45, .55, .64, .73, .82, .91, 1]
    assert max(s.rest2_scale for s in start) == pytest.approx(1.45)

    fixed = RbfeConfig.model_validate(_minimal(lambda_schedule={"mode": "fixed"}))
    for leg in ("complex", "solvent"):
        windows = {"morph": fixed.lambda_schedule.windows_of(leg)}
        schedule = schedule_from_windows(STAGES, windows, windows, fixed.sampling.rest2.scale)
        assert [s.lambda_hybrid for s in schedule.states] == pytest.approx([i / 11 for i in range(12)])


def test_the_windows_and_the_production_of_a_relative_run_are_given_for_both_legs_or_for_each():
    """``lambda_schedule.windows`` and ``sampling.production_ns``: one value for both legs, or one for each
    (``{complex: ..., solvent: ...}``); the windows of a leg are a number or lambda values from 0 to 1."""
    both = RbfeConfig.model_validate(_minimal(lambda_schedule={"mode": "fixed"}))
    assert both.lambda_schedule.start_configurations == "pre_equilibration"
    assert both.sampling.production("complex") == both.sampling.production("solvent") == 5.0
    assert both.sampling.production_text() == "5"
    each = RbfeConfig.model_validate(_minimal(
        lambda_schedule={"mode": "fixed", "start_configurations": "precalculation",
                         "windows": {"complex": [0.0, 0.25, 0.5, 1.0], "solvent": 9}},
        sampling={"production_ns": {"complex": 4.5, "solvent": 6.0}}))
    assert each.lambda_schedule.windows_of("complex") == [0.0, 0.25, 0.5, 1.0]
    assert each.lambda_schedule.windows_of("solvent") == 9
    assert (each.sampling.production("complex"), each.sampling.production("solvent")) == (4.5, 6.0)
    assert each.sampling.production_text() == "4.5 (complex leg) and 6 (solvent leg)"
    for windows, message in (({"complex": [0.0, 0.5], "solvent": 9}, "from 0.0"), ({"complex": 1, "solvent": 9}, "two"),
                             ({"complex": 9}, "solvent")):
        with pytest.raises(ValueError, match=message):
            RbfeConfig.model_validate(_minimal(lambda_schedule={"windows": windows}))
    assert each.lambda_schedule.windows_text() == "[0.0, 0.25, 0.5, 1.0] (complex leg) and 9 (solvent leg)"
    assert both.lambda_schedule.windows_text() == "12"
    # review of 3367749: given windows are started as a precalculation that walks starts its first windows; with a
    # precalculation that starts them one from the other there is no such start, and the two settings are refused
    with pytest.raises(ValueError, match="with sequential there is no such start for given windows"):
        RbfeConfig.model_validate(_minimal(lambda_schedule={
            "start_configurations": "precalculation", "adaptive": {"start_configurations": "sequential"}}))
    RbfeConfig.model_validate(_minimal(lambda_schedule={"adaptive": {"start_configurations": "sequential"}}))
    with pytest.raises(ValueError, match="start_configurations"):
        RbfeConfig.model_validate(_minimal(lambda_schedule={"start_configurations": "walk"}))


def test_given_windows_started_as_those_of_a_precalculation_are_held_to_the_barostat_where_a_leg_has_one():
    """The two reviews of PR #28 (P2). The MD one window of a precalculation gets must hold a move of the barostat
    (25 steps by default). With ``lambda_schedule.start_configurations: precalculation`` given windows get that MD
    as well, and only the legs that run a precalculation were looked at: fixed windows with a time step of 4 fs,
    0.04 ps per window, a sample every 0.02 ps and no equilibration (10 steps) were accepted. Every leg that gets
    the MD and has a barostat is looked at. The complex leg with grand canonical moves of water (the default of a
    relative run) has none in its alchemical run: with 0.04 ps in the complex leg and 0.5 ps (125 steps) in the
    solvent leg the configuration is one it can run, and was refused for the complex leg; without the moves that
    leg has a barostat and is refused. Where no leg gets the MD (fixed windows started from the pre-equilibration)
    the settings are not used and not refused."""
    short = {"window_ps": 0.04, "sample_interval_ps": 0.02, "equilibration_ps": 0.0}

    def read(mode: str, start: str, legs: str = "each", moves: bool = True, **windows):
        return RbfeConfig.model_validate(_minimal(
            dynamics={"timestep_fs": 4.0}, sampling={"gcmc": {"enabled": moves}},
            lambda_schedule={"mode": mode, "start_configurations": start,
                             "adaptive": {**short, **windows, "legs": legs}}))

    def refused_for(*args, **more) -> tuple[bool, bool]:
        with pytest.raises(ValueError) as refused:
            read(*args, **more)
        assert "barostat" in str(refused.value)
        return "of the complex leg" in str(refused.value), "of the solvent leg" in str(refused.value)

    for mode, legs in (("fixed", "each"), ("adaptive", "solvent"), ("adaptive", "each")):
        assert refused_for(mode, "precalculation", legs, moves=False) == (True, True)
        assert refused_for(mode, "precalculation", legs) == (False, True)     # the complex leg has no barostat
    # a precalculation of the solvent leg alone, the complex leg started from its pre-equilibration: that leg only
    assert refused_for("adaptive", "pre_equilibration", "solvent", moves=False) == (False, True)
    assert read("fixed", "pre_equilibration").lambda_schedule.window_md_legs() == []
    # the second review: 10 steps in the complex leg, 125 in the solvent leg
    longer_in_the_solvent = {"window_ps": {"complex": 0.04, "solvent": 0.5}}
    assert read("fixed", "precalculation", **longer_in_the_solvent).sampling.gcmc.enabled
    assert refused_for("fixed", "precalculation", moves=False, **longer_in_the_solvent) == (True, False)
    assert read("adaptive", "pre_equilibration", **longer_in_the_solvent)      # a precalculation of each leg
    assert refused_for("adaptive", "pre_equilibration", moves=False, **longer_in_the_solvent) == (True, False)


def test_the_defaults_of_a_relative_run_are_the_perturbed_region_of_rest2_and_the_terminal_flip_moves():
    """The owner's decision of 2026-11-30: a relative run heats the atoms of the ligand that the transformation
    changes (``sampling.rest2.region: perturbed``, a region of a relative run alone; the other REST2 settings are
    those of the ABFE) and makes terminal flip moves with the second move. The regions of the ABFE can be asked
    for; the pocket was the default until then, and is what the samples made before record."""
    from cufep.config.schema import Rest2Config

    default = RbfeConfig.model_validate(_minimal()).sampling
    assert default.rest2.model_dump(mode="json") == {
        **Rest2Config().model_dump(mode="json"), "region": "perturbed",
        "boundary_torsions": False, "schedule": "lambda_linear"}
    assert default.terminal_flip.model_dump(mode="json") == {
        "enabled": True, "interval_ps": 2.5, "opposite_substituent_stays": True}
    for region in ("pocket", "ligand"):
        rcfg = RbfeConfig.model_validate(_minimal(sampling={"rest2": {"region": region, "residues": ["B:960"]}}))
        assert rcfg.sampling.rest2.region == region
    with pytest.raises(ValueError):
        Rest2Config(region="perturbed")
