"""Boosted replicas at the end states of the complex leg (``sampling.boosted_end_replicas``): the reduced
FEP/(lambda,H)-REMD of Jiang, Thirman, Jo and Roux (J. Phys. Chem. B 2018, 122, 9435). Replicas at the lambda of the
coupled and of the decoupled end with the REST2 hot region scaled more the farther they are from the end exchange with
the lambda windows; the free energy is that of the windows alone ("only lambda-windows with zero bias are taken into
account"). Off by default; the hypothesis B of the owner's order of 2026-12-01 (issue #26)."""
from __future__ import annotations

import numpy as np
import pytest
from test_sampling import harmonic_samples

from cufep.alchemy.schedule import schedule_from_windows
from cufep.analysis.mbar import analyze_leg, count_round_trips, solve_mbar
from cufep.config.schema import Config
from cufep.sampling.storage import LegStorage, path_samples, read_samples
from cufep.workflow import boosted_scales, replica_states, samples_settings, with_boosted_starts

BASE = {"system": {"protein": "p.pdb", "ligand": "l.sdf"}}


def test_the_boosted_replicas_are_a_setting_of_the_complex_leg_with_rest2():
    """Off by default. With n replicas per end: the lambda windows of the leg, then n at its decoupled end and n at its
    coupled end, each a copy of its end window whose REST2 scale grows outwards, the inverse temperature of the hot
    region falling linearly to that of ``sampling.rest2.scale`` (the paper: linearly increasing strengths). Their
    replicas start from the configuration of their end window. The setting is a condition of the samples of the
    complex leg only where it is on; refused where REST2 is off (the replicas would be copies of the end states) and
    in a relative calculation."""
    from cufep.rbfe.config import RbfeConfig  # noqa: F401  (imported for the refusal below)

    assert Config.model_validate(BASE).sampling.boosted_end_replicas == 0
    assert boosted_scales(1.5, 4) == pytest.approx([1 / (1 - 1 / 12), 1 / (1 - 2 / 12), 1 / (1 - 3 / 12), 1.5])
    on = Config.model_validate({**BASE, "sampling": {"boosted_end_replicas": 2}})
    stages = ["restrain", "discharge", "vanish"]
    schedule = schedule_from_windows(stages, {"restrain": 2, "discharge": 2, "vanish": 3},
                                     {"restrain": 2, "discharge": 2, "vanish": 3}, 1.5)
    path = [s.to_dict() for s in schedule.states]
    states = replica_states(on, "complex", schedule)
    scales = boosted_scales(1.5, 2)
    assert states[:len(path)] == path and len(states) == len(path) + 4
    assert states[len(path):len(path) + 2] == [{**path[-1], "rest2_scale": s} for s in scales]
    assert states[len(path) + 2:] == [{**path[0], "rest2_scale": s} for s in scales]
    assert replica_states(on, "solvent", schedule) == path
    assert replica_states(Config.model_validate(BASE), "complex", schedule) == path
    configs = (np.arange(len(path)).reshape(-1, 1, 1) * np.ones((1, 2, 3)), np.ones((len(path), 3, 3)),
               np.arange(len(path)).reshape(-1, 1, 1) * np.ones((1, 2, 3)))
    started = with_boosted_starts(on, "complex", configs)
    assert [int(row[0, 0]) for row in started[0][len(path):]] == [len(path) - 1] * 2 + [0] * 2
    assert with_boosted_starts(on, "solvent", configs) is configs
    assert samples_settings(on, "complex")["boosted_end_replicas"] == 2
    assert "boosted_end_replicas" not in samples_settings(on, "solvent")
    assert "boosted_end_replicas" not in samples_settings(Config.model_validate(BASE), "complex")
    with pytest.raises(Exception, match="boosted_end_replicas.*rest2.scale 1 switches off"):
        Config.model_validate({**BASE, "sampling": {"boosted_end_replicas": 2, "rest2": {"scale": 1.0}}})
    from cufep.rbfe.config import RbfeSampling

    with pytest.raises(Exception, match="boosted_end_replicas are replicas of the complex leg of the ABFE"):
        RbfeSampling.model_validate({"boosted_end_replicas": 1})


def test_the_free_energy_is_that_of_the_windows_alone(tmp_path):
    """Harmonic states sampled exactly with replica mixing: four windows of a path and, at each end, two boosted
    states (the spring of the end scaled down, as REST2 scales a hot region). Read back from storage, the samples are
    those of the path: in every iteration the reduced potentials at the four windows of the replicas that were in
    them, the rows kept per window and per pair of neighbouring windows for the path, and the free energies MBAR
    gives are the exact ones of the path. The round trips are counted from what each replica did, a boosted state
    counted as the end it is attached to."""
    rng = np.random.default_rng(11)
    path_k = np.array([1.0, 1.8, 3.2, 5.8])
    x0 = np.array([0.0, 0.3, 0.6, 1.0])
    boost = np.array([0.75, 0.5])                               # inverse temperatures of the boosted replicas
    k_spring = np.concatenate([path_k, path_k[-1] * boost, path_k[0] * boost])
    centres = np.concatenate([x0, [x0[-1]] * 2, [x0[0]] * 2])
    u, states, _ = harmonic_samples(1500, k_spring, centres, rng)
    k, n = len(k_spring), len(u)
    storage = LegStorage(tmp_path / "hrex", k, k)
    storage.set_meta(states=[{"index": i} for i in range(k)], temperature_K=298.15, iteration_ps=2.5,
                     n_equilibration_iterations=0, n_planned_iterations=n, boosted_states=4)
    gcmc = rng.integers(0, 9, size=(n, k, 5))
    swaps = rng.integers(0, 9, size=(n, k - 1, 2))
    for it in range(n):
        storage.append(u[it], states[it], np.full(k, 27.0) + states[it], swaps=swaps[it], gcmc=gcmc[it])
    storage.close()
    samples = read_samples(tmp_path / "hrex")
    assert samples["u"].shape == (n, 4, 4) and (samples["states"] == np.arange(4)).all()
    replica_in = np.argsort(states, axis=1)[:, :4]
    assert np.array_equal(samples["u"], u[np.arange(n)[:, None], replica_in][:, :, :4])
    assert np.array_equal(samples["volume"], 27.0 + np.arange(4)[None, :].repeat(n, axis=0))
    assert np.array_equal(samples["gcmc"], gcmc[:, :4]) and np.array_equal(samples["swaps"], swaps[:, :3])
    assert samples["attrs"]["states"] == [{"index": i} for i in range(4)] and len(
        samples["attrs"]["boosted_states_dicts"]) == 4
    mapped = samples["replica_states"]
    assert np.array_equal(mapped, np.where(states < 4, states, np.where(states < 6, 3, 0)))
    f, df, _ = solve_mbar(samples["u"], samples["states"], overlap=False)
    exact = 0.5 * np.log(path_k / path_k[0])
    assert np.all(np.abs(f - exact) < 5 * np.maximum(df, 0.01))
    res = analyze_leg(samples, 298.15, n_equilibration=0)
    assert res.n_states == 4 and res.round_trips == count_round_trips(mapped) > 0
    # samples without boosted replicas are read as they are
    assert path_samples({"u": u, "states": states, "attrs": {}})["u"] is u
