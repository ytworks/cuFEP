"""Geometric morph ladders from worker candidates to reuse of saved windows, with no MD."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from cufep.alchemy import schedule as windows
from cufep.rbfe.config import RbfeConfig
from cufep.rbfe.leg import (
    STAGES,
    _schedule_from_solvent,
    check_leg_reuse,
    hybrid_als_settings,
    hybrid_settings,
)
from cufep.rbfe.run import check_legs_have_their_windows, check_windows_of_the_solvent_leg
from cufep.rbfe.states import HybridState
from cufep.workflow import WorkflowError, publish_windows, stored_windows


def configuration(ladder):
    return RbfeConfig(system={"protein": "p", "ligands": "l"},
                      lambda_schedule={"adaptive": {"legs": "solvent", "initial_windows": 3,
                                                    "window_ps": 1, "candidates": 5}},
                      sampling={"terminal_flip": {"enabled": False}, "rest2": {"ladder": ladder, "scale": 3}})


def test_geometric_ladder_in_candidates_insertions_and_restarts(tmp_path, monkeypatch):
    cfg = configuration("geometric")
    settings = hybrid_als_settings(cfg, "solvent")
    ctx = Mock()
    ctx.getParameters.return_value = HybridState().as_parameters()
    frame = np.zeros((1, 3)), np.eye(3), np.zeros((1, 3))
    monkeypatch.setattr(windows, "_snapshot", lambda *args: frame)
    candidates, sampled = [], []

    def evaluator(context, states, *args):
        candidates.append([s.rest2_scale for s in states])

        def energies(restore):
            sampled.append(restore)
            return (np.zeros(len(states)),)

        return SimpleNamespace(reduced_potentials=energies)

    monkeypatch.setattr(windows, "make_state_evaluator", evaluator)
    # Force a single insertion between 0 and 0.5 in the real precalculation loop.
    monkeypatch.setattr(windows, "stage_overlap", lambda _, grid: [0.01, 0.2] if len(grid) == 3 else [0.2] * 3)
    schedule, starts = windows.adaptive_schedule(ctx, Mock(), STAGES, 298.15, 4, settings)
    assert len(candidates) == 4
    for scales in candidates:
        assert scales == pytest.approx([1, np.sqrt(3), 3, np.sqrt(3), 1])
    assert set(sampled) == set(schedule.states)
    assert [s.rest2_scale for s in schedule.states] == pytest.approx([1, np.sqrt(3), 3, 1])

    edge = tmp_path / "edges" / "a~b"
    solvent = edge / "repeat_0" / "solvent"
    solvent.mkdir(parents=True)
    path = cfg.sampling.rest2.path()
    record = dict(settings=hybrid_settings(cfg, "solvent"), states=[s.to_dict() for s in schedule.states])
    publish_windows(solvent, schedule, starts, record, leg="solvent")
    resumed, _, _ = stored_windows(solvent, "solvent", STAGES, record["settings"], leg_path=path)
    assert resumed.states == schedule.states
    assert resumed.with_window("morph", 0.75).states[-2].rest2_scale == pytest.approx(np.sqrt(3))
    assert _schedule_from_solvent(cfg, edge, 0, print).states == schedule.states
    check_leg_reuse(cfg, edge, "solvent", 0)

    def refused(other):
        with pytest.raises(WorkflowError, match="path|ladder"):
            check_leg_reuse(other, edge, "solvent", 0)
        with pytest.raises(WorkflowError, match="ladder"):
            check_legs_have_their_windows(tmp_path, [("a", "b")], 1, None, other.sampling.rest2)
        with pytest.raises(WorkflowError, match="path|ladder"):
            check_windows_of_the_solvent_leg(other, tmp_path, [("a", "b")], ["complex"])
        with pytest.raises(WorkflowError, match="ladder"):
            _schedule_from_solvent(other, edge, 0, print)

    linear = configuration("linear")
    assert "ladder" not in hybrid_settings(linear, "solvent")["sampling.rest2"]
    refused(linear)
    # The metadata still says geometric but an inserted replica is on the linear ladder.
    resumed.states[1] = HybridState(0.25, 2)
    resumed.save(solvent / "schedule.yaml")
    refused(cfg)
    # The converse, a genuine older linear schedule with no path marker.
    windows.fixed_schedule(STAGES, {"morph": 4}, 3).save(solvent / "schedule.yaml")
    refused(cfg)
