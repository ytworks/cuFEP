"""Frozen-window GaMD. Independent target energies, overlap, restart and MBAR."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import yaml

from cufep.alchemy.gamd_schedule import cross_energies, freeze, progress, without_calibration
from cufep.alchemy.schedule import Schedule, fixed_schedule
from cufep.config.schema import GamdConfig
from cufep.rbfe.states import HybridState
from cufep.sampling.gamd import calibrate, settings, weighted_boost


def _spec(sigma0=6.0):
    return settings(GamdConfig(enabled=True, sigma0_kcal_per_mol=sigma0, calibration_ns=0.102), 2.0,
                    {"regions": [{"name": "ligand"}], "sha256": "test"})


def test_each_window_discards_before_calibration_then_freezes_its_weighted_boost(monkeypatch, tmp_path):
    import cufep.sampling.gamd as gamd

    # V = 1, 3, 1, 3 at each intermediate. SD = 1 and range = 2.
    spec = _spec()
    schedule = fixed_schedule(["morph"], {"morph": 4})
    runs, elapsed = [], []
    for state in schedule.states:
        x = state.lambda_hybrid
        stats = None
        if 0 < x < 1:
            stream = iter(([v, v] for v in (1.0, 3.0, 1.0, 3.0)))
            monkeypatch.setattr(gamd, "basis_values", lambda _, stream=stream: next(stream))
            state, stats = calibrate(None, state, elapsed.append, spec, x)
            assert state.gamd == ((3.0, min(x, 1 - x)),)
            # The other branch of k (a smaller sigma0), kcal/mol to kJ/mol.
            assert weighted_boost(stats, _spec(0.05), x)[0][1] == pytest.approx(2 * min(x, 1 - x) * 0.05 * 4.184)
        runs.append({"calibrated_state": state, "statistics": stats})
    assert elapsed == [50000, 250, 250, 250, 250] * 3
    freeze(schedule, spec, runs)
    file = tmp_path / "schedule.yaml"
    schedule.save(file)
    saved = Schedule.load(file)
    assert saved.to_dict() == schedule.to_dict()
    fresh = without_calibration(saved)
    assert [s.gamd for s in fresh.states] == [None] * 5 and saved.states[2].gamd
    for key in ("coefficient", "statistics", "id", "missing"):
        d = yaml.safe_load(file.read_text())
        if key == "coefficient":
            d["states"][1]["gamd_ligand_k"] *= 2
        elif key == "statistics":
            d["provenance"]["gamd"]["windows"][2]["statistics"][0]["sd"] = 3
        elif key == "id":
            d["state_ids"][2] = 20
        else:
            del d["provenance"]["gamd"]
        file.write_text(yaml.safe_dump(d))
        with pytest.raises(ValueError, match="GaMD"):
            Schedule.load(file)
        schedule.save(file)


@pytest.mark.parametrize("relative", [False, True])
def test_missing_starts_cannot_be_replaced_under_a_saved_calibration(tmp_path, relative):
    from cufep.config.schema import Config
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.leg import check_leg_reuse as check_edge
    from cufep.workflow import WorkflowError, check_leg_reuse, publish_windows, stored_windows

    leg = tmp_path / "repeat_0" / "solvent"
    leg.mkdir(parents=True)
    spec = _spec()
    counts = {"morph": 2} if relative else {"discharge": 1, "vanish": 1}
    schedule = fixed_schedule(list(counts), counts)
    runs = [{"calibrated_state": s, "statistics": None} for s in schedule.states]
    runs[1] = {"calibrated_state": replace(schedule.states[1], gamd=((2.0, 0.5),)),
               "statistics": [{"min": 0.0, "max": 2.0, "mean": 1.0, "sd": 1.0}]}
    freeze(schedule, spec, runs)
    start = (np.zeros((1, 3)), np.eye(3), np.zeros((1, 3)))
    publish_windows(leg, schedule, [start] * 3, {}, leg="solvent", repeat=0)
    saved = (leg / "schedule.yaml").read_bytes()
    (leg / "start_configs.npz").unlink()
    sampling = {"rest2": {"scale": 1}, "gamd": spec["config"]}
    with pytest.raises(WorkflowError, match=r"start_configs\.npz.*--reschedule"):
        if relative:
            cfg = RbfeConfig.model_validate({"system": {"protein": "p.pdb", "ligands": "l.sdf"},
                                             "sampling": {**sampling, "terminal_flip": {"enabled": False}}})
            check_edge(cfg, tmp_path, "solvent", 0)
        else:
            cfg = Config.model_validate({"system": {"protein": "p.pdb", "ligand": "l.sdf"},
                                         "alchemy": {"torsion_softening": "off"}, "sampling": sampling})
            check_leg_reuse(cfg, tmp_path, "solvent", 0, {}, 5.0)
    with pytest.raises(WorkflowError, match=r"start_configs\.npz.*--reschedule"):
        stored_windows(leg, "solvent", list(counts), {})
    assert (leg / "schedule.yaml").read_bytes() == saved and not (leg / "start_configs.npz").exists()


@pytest.mark.parametrize("bad", [np.nan, np.inf, 0.0])
def test_calibration_cannot_silently_disable_a_region(bad):
    with pytest.raises(ValueError, match="variance"):
        weighted_boost([{"min": 0.0, "max": 2.0, "mean": 1.0, "sd": bad}], _spec(), 0.5)


@pytest.mark.parametrize("beta", [1.0, 0.5])
def test_new_windows_evaluate_old_frames_and_mbar_recovers_the_unbiased_endpoints(beta):
    """Two configurations, energies in kT. Draw exactly the rounded Boltzmann counts.

    The energy at x=0 is [0, 2] and at x=1 it is [1, 0], so the endpoint
    free energy is known. The boosted window sees a *different* torsion energy
    in each configuration. Its populations must also be those of the boost.
    """
    import pymbar

    from cufep.analysis.mbar import assemble, solve_mbar

    states = [HybridState(x) for x in (0, 0.5, 1)]
    states[1] = replace(states[1], gamd=((4.0, 0.4),))
    base = np.array([[0, 0.5, 1], [2, 1, 0]])
    basis = np.array([[0.0, 2.0], [7.0, 3.0]])
    if beta == 0.5:
        # V = 1 and 5 in energy units, from cold and hot terms at s = 2/3.
        # Double k to keep the reduced potentials, hence the answer, identical.
        states[1] = HybridState(0.5, 1.5, ((4.0, 0.8),))
        basis = np.array([[0, 1, 1.5, 0], [3, 3, 0, 6]])
    exact = base.copy()
    exact[0, 1] += 0.2 * 3 ** 2          # V = 1 here, V = 5 > E at the other point
    n = 20000
    runs = []
    for i, state in enumerate(states):
        p = np.exp(-exact[:, i])
        ix = np.arange(n) >= round(n * p[0] / sum(p))
        runs.append({"calibrated_state": state, "basis": basis[ix.astype(int)],
                     "energies": {"morph": base[ix.astype(int)]}})
    ends = [runs[0], runs[2]]
    before = cross_energies("morph", [0, 2], ends, beta)
    u = np.stack(cross_energies("morph", [0, 1, 2], runs, beta), axis=1)
    assert np.array_equal(u[0], np.tile(exact[0], (3, 1)))
    assert np.array_equal(u[-1], np.tile(exact[1], (3, 1)))
    assert np.array_equal(before, cross_energies("morph", [0, 2], ends, beta))
    indices = np.tile(np.arange(3), (n, 1))
    f, _, _ = solve_mbar(u, indices)
    # Rounding each population changes its probability by at most 0.5/n.
    truth = -np.log(np.exp(-exact).sum(axis=0))
    np.testing.assert_allclose(f, truth - truth[0], atol=2 / n)
    direct = pymbar.MBAR(*assemble(u, indices), solver_protocol="robust").compute_free_energy_differences()
    np.testing.assert_allclose(f, direct["Delta_f"][0], atol=1e-8)


def test_rest2_calibration_uses_window_scale_and_not_reference_table_progress(monkeypatch):
    from cufep.alchemy.paths import LegPath
    from cufep.sampling import gamd

    path = LegPath("complex", "staged", "rotatable")
    counts = {"discharge": 2, "vanish": 2}
    schedule = fixed_schedule(list(counts), counts, rest2_scale=1.5, path=path)
    assert progress(schedule) == [0, 0.25, 0.5, 0.75, 1]
    state = schedule.states[2]
    assert state == path.state("discharge", 1, 1.5) == path.state("vanish", 0, 1.5)
    assert state.lambda_torsions == pytest.approx(1 - 20 / 63)
    stream = iter(([1, 1, v, v] for v in (3, 6, 3, 6)))
    monkeypatch.setattr(gamd, "basis_values", lambda ctx: next(stream))
    calibrated, stats = calibrate(None, state, lambda steps: None, _spec(), 0.5)
    assert stats[0] == pytest.approx(dict(min=3, max=5, mean=4, sd=1))
    assert calibrated.gamd[0] == pytest.approx((5, 0.5))
    schedule.states[2] = replace(state, rest2_scale=1.25)
    with pytest.raises(ValueError, match="REST2 scale"):
        progress(schedule)


def test_given_windows_keep_the_ghosts_of_each_configuration(tmp_path, monkeypatch):
    """Walking gives no explicit mask. The calibrated window has moved a water."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from cufep.alchemy import schedule as placement
    from cufep.engine import leg
    from cufep.workflow import publish_windows

    spec = _spec()
    config = GamdConfig(**spec["config"])
    run = SimpleNamespace(cfg=SimpleNamespace(sampling=SimpleNamespace(gamd=config)), gamd=spec["system"])
    pool = SimpleNamespace(temperature_K=300.0, timestep_fs=2.0,
                           gcmc=SimpleNamespace(initial_on=lambda: [True, False]))
    schedule = fixed_schedule(["discharge", "vanish"], {"discharge": 1, "vanish": 1})
    start = (np.zeros((1, 3)), np.eye(3), np.zeros((1, 3)))
    window = replace(schedule.states[1], gamd=((2.0, 0.5),))
    monkeypatch.setattr(leg, "window_workers", lambda *args: nullcontext({}))
    monkeypatch.setattr(placement, "run_tasks", lambda *args: [
        {"config": (*start, [False, True]), "calibrated_state": window,
         "statistics": [{"min": 0.0, "max": 2.0, "mean": 1.0, "sd": 1.0}]}])
    configs = leg.calibrate_windows(run, pool, None, None, schedule, [start] * 3, 1)
    publish_windows(tmp_path, schedule, configs, {})
    with np.load(tmp_path / "start_configs.npz") as data:
        assert data["water_on"].tolist() == [[True, False], [False, True], [True, False]]
    from cufep.workflow import WorkflowError, has_starts_of

    assert has_starts_of(tmp_path, schedule)
    with np.load(tmp_path / "start_configs.npz") as data:
        changed = dict(data)
    changed["water_on"][1] = [True, False]
    np.savez(tmp_path / "start_configs.npz", **changed)
    with pytest.raises(WorkflowError, match="GaMD"):
        has_starts_of(tmp_path, schedule)
