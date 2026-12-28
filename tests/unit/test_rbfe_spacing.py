"""P2 of #45. Synthetic morph gradients and exact production move counts, without MD."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import openmm.unit as unit
import pytest
import yaml

from cufep.rbfe.config import RbfeConfig


@pytest.fixture
def spacing(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "spikes"))
    import rbfe_spacing

    return rbfe_spacing


def result(grid, window_ps, *, leg="solvent", dt=2.5):
    """A full 1 + 5 ns exchange on a synthetic morph grid."""
    n = len(grid.states)
    samples = [80] * n
    analysis = dict(n_iterations_used=int(5000 / dt), swap_acceptance_neighbour=[0.4] * (n - 1), min_overlap=0.1,
                    min_overlap_used=0.1, window_effective_samples=samples, window_kept_samples=samples, round_trips=12)
    rest = dict(scale=grid.rest2_scale, scale_of_window=[s.rest2_scale for s in grid.states])
    if grid.path:
        rest["ladder"] = grid.path["rest2_ladder"]
    water = dict(insertions_attempted=[1_500_000] * n, insertions_accepted=[300] * n,
                 deletions_attempted=[1_625_000] * n, deletions_accepted=[300] * n)
    return dict(leg=leg, edge="L~R", repeat=0, timestep_fs=4, n_states=n, lambda_windows=grid.windows(),
                production_ns=5, analysis=analysis, n_equilibration_iterations=int(1000 / dt),
                n_iterations_stored=int(6000 / dt), run=dict(rest2=rest),
                md_ps=dict(lambda_windows=window_ps, replica_exchange=6000 * n, total=window_ps + 6000 * n),
                gcmc=water if leg == "complex" else None, terminal_flip=None)


@pytest.mark.parametrize("timestep_fs", [4, 2])
def test_shorter_iterations_keep_the_trial_budget_and_change_the_gaps(timestep_fs, spacing):
    slow, fast = [spacing.moves(ps, timestep_fs) for ps in (2.5, 1)]
    for run in (slow, fast):
        assert run["equilibration"] * run["steps_per_iteration"] * timestep_fs == 1_000_000
        assert run["production"] * run["steps_per_iteration"] * timestep_fs == 5_000_000
        assert run["complex_gcmc"]["trials"] == 3_125_000
        assert run["flip_if_present"]["trials"] == 2000
    assert slow["complex_gcmc"]["intervals_ps"] == {"2.5": 500, "5.0": 750}
    assert fast["complex_gcmc"]["intervals_ps"] == {"4.0": 1250}
    assert slow["flip_if_present"]["intervals_ps"] == {"2.5": 2000}
    assert fast["flip_if_present"]["intervals_ps"] == {"2.0": 1000, "3.0": 1000}


def test_actual_moves_across_a_restart_catch_a_displaced_flip_with_unchanged_totals(spacing, tmp_path):
    import json

    import h5py

    from cufep.sampling.storage import MANIFEST

    # At 1 ps per iteration flips are on 3, 5, 8, 10, ... and water on 4, 8, 12, ...
    steps = np.arange(1, 6001)
    flips = np.zeros((6000, 3, 2), dtype=int)
    flips[np.isin(steps % 5, (3, 0)), :, 0] = 1
    water = np.zeros((6000, 3, 5), dtype=int)
    water[steps % 4 == 0, :, 0] = 1000
    water[steps % 4 == 0, :, 2] = 1500
    parts = []
    for i, j in ((0, 2043), (2043, 6000)):
        file = tmp_path / f"segment_{i}.h5"
        with h5py.File(file, "w") as part:
            part["gcmc"] = water[i:j+1]
            part["flips"] = flips[i:j+1]
        parts.append(dict(file=file.name, rows=j-i, tail=0, frames=0))
    attrs = dict(iteration_ps=1.0, n_equilibration_iterations=1000, n_planned_iterations=6000)
    (tmp_path / MANIFEST).write_text(json.dumps(dict(parts=parts, attrs=attrs)))
    summary = dict(n_equilibration_iterations=1000, n_iterations_stored=6000, n_states=3, gcmc={}, terminal_flip={})
    timing = dict(iteration_ps=1.0, timestep_fs=4)
    actual = spacing.observed_moves(tmp_path, summary, timing)
    assert actual["gcmc"] == dict(moves=1250, trials=3_125_000, intervals_ps={"4.0": 1250})
    assert actual["flips"] == dict(moves=2000, trials=2000, intervals_ps={"2.0": 1000, "3.0": 1000})
    with h5py.File(tmp_path / "segment_2043.h5", "r+") as part:
        part["flips"][:2, 1, 0] = [1, 0]   # first two resumed iterations, second window only
    with pytest.raises(ValueError, match="flips attempt timing"):
        spacing.observed_moves(tmp_path, summary, timing)


@pytest.mark.parametrize("leg,ps", [("complex", 500), ("solvent", 25)])
def test_length_redistributes_hybrid_states_and_restarts_from_the_second_placement(
        tmp_path, monkeypatch, spacing, leg, ps):
    from cufep.engine import leg as engine
    from cufep.rbfe.leg import STAGES, hybrid_als_settings, md_of_leg, placed_hybrid_windows
    from cufep.rbfe.states import HybridState
    from cufep.workflow import publish_windows, stored_windows

    cfg = RbfeConfig(system={"protein": "p", "ligands": "l"}, **spacing.P2_ARMS["p2_length12"])
    run = SimpleNamespace(job=SimpleNamespace(leg=leg), cfg=cfg, log=print)
    als = hybrid_als_settings(cfg, leg)
    spec = SimpleNamespace(timestep_fs=4, temperature_K=298.15)
    ctx, integrator = Mock(), Mock()
    ctx.getParameters.return_value = HybridState().as_parameters()
    frame = ctx.getState.return_value
    frame.getPositions.return_value = np.zeros((1, 3)) * unit.nanometer
    frame.getPeriodicBoxVectors.return_value = np.eye(3) * unit.nanometer
    frame.getVelocities.return_value = np.zeros((1, 3)) * unit.nanometer / unit.picosecond

    def config(i):
        return np.full((1, 3), i), np.eye(3), np.zeros((1, 3)), np.array([i % 2])

    batches = []

    def worker(tasks):
        batches.append(tasks)
        replies = []
        for i, task in enumerate(tasks):
            n = task["n_samples"]
            assert (task["equilibration_steps"] + n * task["steps_per_sample"]) * 0.004 == ps
            if n:
                # Linear reduced energies with slope SD 1 through λ=0.45, 3 from 0.55.
                grid = np.linspace(0, 1, task["candidates"])
                slopes = np.arange(n, dtype=float)
                slopes *= (1 if task["state"]["lambda_hybrid"] < 0.5 else 3) / slopes.std(ddof=1)
                replies.append(dict(config=config(i), energies={"morph": np.outer(slopes, grid)}))
            else:
                replies.append(dict(config=config(i + 100)))
        return replies

    pool = SimpleNamespace(run=worker)
    monkeypatch.setattr(engine, "window_workers", lambda *args: nullcontext(dict(pool=pool)))
    schedule, configs, how = placed_hybrid_windows(run, spec, ctx, integrator, als, 1)
    first, second = batches
    assert len(first) == len(second) == 12
    assert sum(c.args[0] for c in integrator.step.call_args_list) * 0.004 == 60
    # Total length = 0.45 + 0.2 + 1.35. Invert the three linear pieces at 2/11, 6/11 and 20/11.
    assert schedule.provenance["length_kT"]["morph"] == pytest.approx(2)
    assert [schedule.states[i].lambda_hybrid for i in (0, 1, 3, 10, 11)] == [0, 0.182, 0.498, 0.939, 1]
    assert schedule.states[3].rest2_scale == pytest.approx(1.498)
    assert [t["state"] for t in second] == [s.to_dict() for s in schedule.states]
    # λ=0.498 starts at 0.45 (index 5) with the same interacting waters.
    assert second[3]["config"][0][0, 0] == 5 and second[3]["config"][3][0]
    record = dict(how, states=[s.to_dict() for s in schedule.states], settings={})
    publish_windows(tmp_path, schedule, configs, record, leg=leg)
    resumed, starts, _ = stored_windows(tmp_path, leg, STAGES, {})
    assert resumed.states == schedule.states and list(starts[0][:, 0, 0]) == list(range(100, 112))
    samples = {"u": np.zeros((3, 12, 12)), "attrs": {"iteration_ps": 2.5}}
    assert md_of_leg(tmp_path, resumed, samples)["total"] == 60 + 24 * ps + 90
    saved = dict(resumed.to_dict(), leg=leg, edge="L~R", repeat=0)
    data = result(resumed, 60 + 24 * ps, leg=leg)
    assert spacing.spacing_record(saved, data, "p2_length12")["placement_ps_per_window"] == [ps, ps]
    data["md_ps"]["lambda_windows"] -= 12 * ps
    with pytest.raises(ValueError, match="integrated MD"):
        spacing.spacing_record(saved, data, "p2_length12")


def test_fixed_windows_use_unrounded_lambdas_even_when_the_display_grid_matches(spacing):
    from cufep.alchemy.schedule import schedule_from_windows

    grid = schedule_from_windows(["morph"], {"morph": 12}, {"morph": 12}, 1.5)
    saved = dict(grid.to_dict(), leg="solvent", edge="L~R", repeat=0, provenance=None)
    data = result(grid, 660)
    assert spacing.spacing_record(saved, data, "p2_fixed12")["placement_ps_per_window"] == [50]
    saved["stage_lambda"] = saved["windows"]["morph"]
    with pytest.raises(ValueError, match="production states"):
        spacing.spacing_record(saved, data, "p2_fixed12")


@pytest.mark.parametrize("settings,reason", [
    ({"windows": {"complex": 12, "solvent": [0, 0.333, 1]}}, "solvent leg"),
    ({"adaptive": {"window_ps": 0.12, "sample_interval_ps": 0.02}}, "half of"),
    ({"adaptive": {"legs": "solvent"}}, "legs: each"),
    ({"adaptive": {"start_configurations": "sequential"}}, "start_configurations: walk"),
])
def test_unusable_first_placement_is_refused_before_writing(tmp_path, settings, reason):
    from click.testing import CliRunner

    from cufep.cli import main

    path, out = tmp_path / "config.yaml", tmp_path / "run"
    path.write_text(yaml.safe_dump(dict(system=dict(protein="p", ligands="l"),
                                        lambda_schedule=dict(mode="thermodynamic_length", **settings))))
    result = CliRunner().invoke(main, ["rbfe", "run", str(path), "-o", str(out)])
    assert result.exit_code == 1 and reason in result.output, result.output
    assert not out.exists()


def test_pair_diagnostics_count_redistributed_and_retired_windows_separately(spacing):
    from cufep.alchemy.candidates import initial_indices
    from cufep.alchemy.schedule import als_step, schedule_from_windows

    initial = initial_indices(12)
    # Two adjacent deficient pairs replace their shared window with two new ones.
    new, _ = als_step(initial, [0.1, 0.1] + [0.3] * 9, 0.20)
    grid = [v / 100 for v in new]
    rest = spacing.RbfeRest2Config(scale=2.5, ladder="geometric")
    states = schedule_from_windows(["morph"], {"morph": grid}, {"morph": 12}, rest.scale, path=rest.path())
    schedule = states.to_dict()
    identity = dict(leg="solvent", edge="L~R", repeat=0)
    schedule.update(identity, mode="adaptive")
    schedule["provenance"] = dict(initial_lambda={"morph": [i / 100 for i in initial]}, candidates=101,
                                  walk_ps=5, start_configurations="walk", overlap_matrix="pair",
                                  overlap_threshold=0.2, windows_simulated=14, iterations=[{"lambda": grid}],
                                  window_ps_integrated=50, equilibration_ps_integrated=0)
    data = result(states, 760, dt=1)
    row = spacing.spacing_record(schedule, data, "p2_pair20_1ps", rest2=rest)
    assert row["net_added"] == 1 and row["new_lambda"] == [0.06, 0.12] and row["removed_lambda"] == [0.09]
    with pytest.raises(ValueError, match="production states"):
        spacing.spacing_record(schedule, data, "p2_pair20_1ps", rest2={"scale": 2.5})
    with pytest.raises(ValueError, match="wrong adaptive settings"):
        spacing.spacing_record(schedule, data, "p2_pair25_1ps", rest2=rest)
    with pytest.raises(ValueError, match="wrong placement or MD length"):
        spacing.spacing_record(schedule, data, "p2_pair20", rest2=rest)
