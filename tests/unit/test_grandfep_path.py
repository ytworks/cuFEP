"""Independent lambda paths and REST2 schedules, including production and restarts."""
from __future__ import annotations

import math

import numpy as np
import pytest
from conftest import build_hybrid_edge, potential, reference_context


def test_bad_saved_state_cannot_produce_nonphysical_couplings():
    from cufep.rbfe.states import HybridState, lambda_functions, validate_hybrid_states

    for scale in (math.nan, math.inf):
        with pytest.raises(ValueError, match="rest2_scale"):
            validate_hybrid_states([HybridState(0), HybridState(.5, scale), HybridState(1)])
    for x in (-.01, 1.01, math.nan, math.inf):
        for path in (False, True):
            with pytest.raises(ValueError, match="lambda"):
                lambda_functions(x, three_stage=path)


def test_unique_charges_vanish_before_sterics_change_and_return_afterwards():
    from cufep.rbfe.states import HybridState, hybrid_states_from_lambdas

    states = hybrid_states_from_lambdas([0, 1/6, 1/3, 1/2, 2/3, 5/6, 1], 1.0, lambda_path="grandfep")
    params = [s.as_parameters() for s in states]
    assert [p["lambda_electrostatics_delete"] for p in params] == pytest.approx([0, .5, 1, 1, 1, 1, 1])
    assert [p["lambda_electrostatics_insert"] for p in params] == pytest.approx([0, 0, 0, 0, 0, .5, 1])
    for key in ("lambda_sterics_insert", "lambda_sterics_delete"):
        assert [p[key] for p in params] == pytest.approx([0, 0, 0, .5, 1, 1, 1])
    for index in (0, -1):
        assert params[index] == HybridState(states[index].lambda_hybrid).as_parameters()
    # Both unique groups interact fully at the same point on the existing OpenFE path.
    middle = HybridState(.5)
    assert middle.as_parameters()["lambda_sterics_insert"] == 1
    assert middle.as_parameters()["lambda_sterics_delete"] == 0
    assert middle.to_dict() == {"lambda_hybrid": .5, "rest2_scale": 1.}


def test_rest2_stays_at_the_window_index_after_redistribution_and_restart(tmp_path):
    from cufep.alchemy.schedule import Schedule
    from cufep.rbfe.states import HybridState, hybrid_states_from_lambdas

    # A square_H ladder with six windows has relative curvatures 0, 4, 6, 6, 4, 0.
    x = [0., .078456789, .164, .47, .8, 1.]
    states = hybrid_states_from_lambdas(x, 1.5, lambda_path="grandfep", rest2_schedule="index_square_h")
    schedule = Schedule(["morph"], states, [0] * len(x), x, mode="adaptive", rest2_scale=1.5)
    schedule.save(tmp_path / "schedule.yaml", leg="solvent")
    saved = Schedule.load(tmp_path / "schedule.yaml")
    saved.check_leg("solvent", ["morph"])
    assert saved.states == states
    assert [s.rest2_scale for s in saved.states] == pytest.approx([1., 9/7, 1.5, 1.5, 9/7, 1.])
    for state, lam in zip(saved.states, x, strict=True):
        p = state.as_parameters()
        for key in ("lambda_angles", "lambda_bonds", "lambda_torsions", "lambda_sterics_core",
                    "lambda_electrostatics_core_cold"):
            assert p[key] == lam
        assert p["lambda_electrostatics_core"] == pytest.approx(lam / math.sqrt(state.rest2_scale))
    assert saved.states[2].as_parameters()["lambda_electrostatics_delete"] == pytest.approx(3 * .164 / math.sqrt(1.5))
    # A missing path marker must not silently turn an interior window back into an OpenFE state.
    saved.states[2] = HybridState(saved.stage_lambda[2], saved.states[2].rest2_scale)
    saved.save(tmp_path / "schedule.yaml")
    with pytest.raises(ValueError, match="different lambda paths"):
        Schedule.load(tmp_path / "schedule.yaml")


@pytest.mark.parametrize("path", ["openfe", "grandfep"])
def test_linear_h_is_independent_of_path_and_updated_when_a_window_is_inserted(tmp_path, path):
    from cufep.alchemy.schedule import Schedule, schedule_from_windows

    schedule = schedule_from_windows(["morph"], {"morph": [0., .1, .4, .9, 1.]}, {"morph": 5}, 2.,
                                     lambda_path=path, rest2_schedule="index_linear_h")
    assert [s.rest2_scale for s in schedule.states] == pytest.approx([1., 4/3, 2., 4/3, 1.])
    schedule.save(tmp_path / "schedule.yaml")
    placed = Schedule.load(tmp_path / "schedule.yaml").with_window("morph", .3)
    assert [s.lambda_hybrid for s in placed.states] == [0., .1, .3, .4, .9, 1.]
    assert [s.rest2_scale for s in placed.states] == pytest.approx([1., 4/3, 2., 2., 4/3, 1.])
    assert all(s.three_stage == (path == "grandfep") for s in placed.states)
    assert placed.state_ids == [0, 1, 5, 2, 3, 4]
    # Another insertion changes the existing Hamiltonian at .1, which must now get a fresh ID.
    changed = placed.with_window("morph", .05)
    assert changed.states[2].rest2_scale == pytest.approx(1.5)
    assert changed.state_ids[2] not in placed.state_ids


def test_implicit_legacy_settings_and_nondefault_ladder_reuse(tmp_path):
    from test_rbfe_config import _minimal

    from cufep.alchemy.schedule import schedule_from_windows
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.leg import check_leg_reuse, hybrid_settings
    from cufep.rbfe.run import check_windows_of_the_solvent_leg
    from cufep.workflow import WorkflowError

    def config(path="openfe", ladder="lambda_linear"):
        return RbfeConfig.model_validate(_minimal(
            alchemy={"lambda_path": path}, lambda_schedule={"adaptive": {"legs": "solvent"}},
            sampling={"terminal_flip": {"enabled": False}, "rest2": {"schedule": ladder, "scale": 1.5}}))

    legacy = hybrid_settings(config(), "solvent")
    assert "lambda_path" not in legacy["rbfe"]["alchemy"] and "schedule" not in legacy["sampling.rest2"]
    edge = tmp_path / "edges" / "a~b"
    file = edge / "repeat_0" / "solvent" / "schedule.yaml"
    file.parent.mkdir(parents=True)
    schedule = schedule_from_windows(["morph"], {"morph": [0., .1, .9, 1.]}, {"morph": 5}, 1.5,
                                     lambda_path="grandfep", rest2_schedule="index_square_h")
    cfg = config("grandfep", "index_square_h")
    schedule.save(file, leg="solvent")
    check_leg_reuse(cfg, edge, "solvent", 0)
    (file.parent / "start_configs.npz").touch()
    check_windows_of_the_solvent_leg(cfg, tmp_path, [("a", "b")], ["complex"])
    before = file.read_bytes()
    # The two index-based ladders have equal scales at all four positions. Check their identity too.
    for changed in (config("openfe", "index_square_h"), config("grandfep", "index_linear_h")):
        with pytest.raises(WorkflowError, match="lambda path or REST2 schedule"):
            check_leg_reuse(changed, edge, "solvent", 0)
        with pytest.raises(WorkflowError, match="lambda path or REST2 schedule"):
            check_windows_of_the_solvent_leg(changed, tmp_path, [("a", "b")], ["complex"])
    assert file.read_bytes() == before


def test_index_schedule_heats_a_window_even_when_its_lambda_rounds_to_the_endpoint():
    from test_rbfe_config import _minimal

    from cufep.rbfe.config import RbfeConfig

    data = _minimal(lambda_schedule={"mode": "fixed", "windows": [0., 1e-20, 1.]})
    with pytest.raises(ValueError, match="REST2 needs an intermediate"):
        RbfeConfig.model_validate(data)
    RbfeConfig.model_validate({**data, "sampling": {"rest2": {"schedule": "index_linear_h"}}})


def test_adaptive_index_ladder_measures_again_when_unchanged_lambdas_get_new_temperatures(monkeypatch):
    from types import SimpleNamespace

    from cufep.alchemy import schedule
    from cufep.engine.protocol import stage_parameter

    sampled = []

    def evaluate(_ctx, states, *_):
        def potentials(restore):
            assert restore == current[-1] and restore in states
            assert all(st.three_stage for st in states)
            sampled.append(restore)
            return np.array([st.rest2_scale for st in states]), None

        return SimpleNamespace(reduced_potentials=potentials)

    def overlap(energies, indices):
        # Only the first pair needs a window. Windows at .25 and .75 then heat differently.
        expected = [1., 4/3, 1.5, 4/3, 1.] if len(indices) == 5 else [1., 9/7, 1.5, 1.5, 9/7, 1.]
        for energy in energies:
            assert energy[0, indices] == pytest.approx(expected)
        return np.array([0., .4, .4, .4]) if len(indices) == 5 else np.full(5, .4)

    current = []
    monkeypatch.setattr(schedule, "_snapshot", lambda *_: None)
    monkeypatch.setattr(schedule, "_load", lambda *_: None)
    monkeypatch.setattr(schedule, "set_state", lambda _, st: current.append(st))
    monkeypatch.setattr(schedule, "make_state_evaluator", evaluate)
    monkeypatch.setattr(schedule, "stage_overlap", overlap)
    context = SimpleNamespace(getParameters=lambda: {stage_parameter("morph"): 0.0})
    settings = schedule.AlsSettings(candidates=9, initial_windows={"morph": 5}, window_ps=.01,
                                    sample_interval_ps=.002, start_configurations="sequential",
                                    rest2_scale=1.5, lambda_path="grandfep", rest2_schedule="index_square_h")
    result, _ = schedule.adaptive_schedule(context, SimpleNamespace(step=lambda _: None), ["morph"], 300.,
                                           2., settings, lambda _: None)
    assert result.stage_lambda == [0., .125, .25, .5, .75, 1.]
    assert result.states == current[-6:]
    assert len(current) == 11 and len(sampled) == 55
    assert result.state_ids[2] != 1 and result.state_ids[3] == 2


@pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields")
def test_three_stage_exchange_energies_and_gcmc_proposals_follow_the_same_path():
    from test_rbfe_gcmc import _hybrid, _spec

    from cufep.rbfe.states import HybridEnergyEvaluator, hybrid_states_from_lambdas
    from cufep.sampling.gcmc import GcmcMover
    from cufep.sampling.states import R_GAS, set_state

    edge = build_hybrid_edge(with_topologies=True)
    box = edge[-2]
    hybrid, topology = _hybrid(edge, True, rest2_region="perturbed", boundary_torsions=True)
    states = hybrid_states_from_lambdas([0., .19, .38, .5, .63, .87, 1.], 1.5, lambda_path="grandfep")
    ctx = reference_context(hybrid.system, hybrid.positions, box)
    evaluator = HybridEnergyEvaluator(ctx, states, 298.15, None)
    reduced, _ = evaluator.reduced_potentials(restore=states[3])
    assert potential(ctx) == pytest.approx(reduced[3] * R_GAS * 298.15, abs=1.e-5)
    for state, value in zip(states, reduced, strict=True):
        set_state(ctx, state)
        assert value * R_GAS * 298.15 == pytest.approx(potential(ctx), abs=1.e-5)

    spec = _spec(edge, hybrid, topology)
    mover = GcmcMover(spec, None, seed=2)
    trial = mover._stand_in(hybrid.positions, box, states[3], mover.on)
    unique = np.asarray(spec.ligand)[spec.hybrid["kind"] != 0]
    assert len(unique) > 0 and np.allclose(trial.scale[unique], .5)
    assert np.allclose(trial.charge[unique], 0.)


def test_a_three_stage_path_must_reach_the_physical_endpoint_before_any_preparation():
    from test_rbfe_config import _minimal

    from cufep.rbfe.config import RbfeConfig

    data = _minimal(alchemy={"lambda_path": "grandfep"},
                    lambda_schedule={"mode": "fixed", "windows": [0., .5, .99999999999]})
    with pytest.raises(ValueError, match="exact endpoints"):
        RbfeConfig.model_validate(data)
