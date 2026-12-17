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
from cufep.sampling.storage import LegStorage, StorageError, path_samples, read_samples
from cufep.workflow import boosted_scales, replica_states, samples_settings, with_boosted_starts

# the boosted replicas are attached to the restrained coupled state, the end of the restrain stage, which
# only the path `sequential` passes through (the default path is `staged` since 2026-12-17)
BASE = {"system": {"protein": "p.pdb", "ligand": "l.sdf"},
        "alchemy": {"restraint_schedule": "sequential"}}


def test_the_boosted_replicas_are_a_setting_of_the_complex_leg_with_rest2():
    """Off by default. With n replicas per end: the lambda windows of the leg, then n at its decoupled end and n at its
    restrained coupled state (the end of the restrain stage: the holo end of the paper's replica exchange is
    restrained; review of 110b246, which attached them to the unrestrained first window), each a copy of its window
    whose REST2 scale grows outwards from that of the window, the inverse temperature of the hot region falling
    linearly to that of ``sampling.rest2.scale`` (the paper: linearly increasing strengths). Their replicas start
    from the configuration of their window. The setting is a condition of the samples of the complex leg only where
    it is on; refused where REST2 is off (the replicas would be copies of their windows), with independent windows
    (nothing would reach a window) and in a relative calculation."""
    assert Config.model_validate(BASE).sampling.boosted_end_replicas == 0
    assert boosted_scales(1.0, 1.5, 4) == pytest.approx([1 / (1 - 1 / 12), 1 / (1 - 2 / 12), 1 / (1 - 3 / 12), 1.5])
    assert boosted_scales(4 / 3, 1.5, 2) == pytest.approx([1 / (0.75 - 1 / 24), 1.5])
    on = Config.model_validate({**BASE, "sampling": {"boosted_end_replicas": 2}})
    stages = ["restrain", "discharge", "vanish"]
    schedule = schedule_from_windows(stages, {"restrain": 2, "discharge": 2, "vanish": 3},
                                     {"restrain": 2, "discharge": 2, "vanish": 3}, 1.5)
    path = [s.to_dict() for s in schedule.states]
    states = replica_states(on, "complex", schedule)
    # the end of the restrain stage: the restraint on, the ligand coupled, REST2 4/3 by the rule along the leg
    holo = 1
    assert (path[holo]["lambda_restraints"], path[holo]["lambda_electrostatics"], path[holo]["lambda_sterics"]) == (
        1.0, 1.0, 1.0) and path[0]["lambda_restraints"] == 0.0
    assert path[holo]["rest2_scale"] == pytest.approx(4 / 3)
    assert states[:len(path)] == path and len(states) == len(path) + 4
    assert states[len(path):len(path) + 2] == [{**path[-1], "rest2_scale": s} for s in boosted_scales(1.0, 1.5, 2)]
    assert states[len(path) + 2:] == [{**path[holo], "rest2_scale": s} for s in boosted_scales(4 / 3, 1.5, 2)]
    assert replica_states(on, "solvent", schedule) == path
    assert replica_states(Config.model_validate(BASE), "complex", schedule) == path
    configs = (np.arange(len(path)).reshape(-1, 1, 1) * np.ones((1, 2, 3)), np.ones((len(path), 3, 3)),
               np.arange(len(path)).reshape(-1, 1, 1) * np.ones((1, 2, 3)))
    started = with_boosted_starts(on, "complex", schedule, configs)
    assert [int(row[0, 0]) for row in started[0][len(path):]] == [len(path) - 1] * 2 + [holo] * 2
    assert with_boosted_starts(on, "solvent", schedule, configs) is configs
    assert samples_settings(on, "complex")["boosted_end_replicas"] == 2
    assert "boosted_end_replicas" not in samples_settings(on, "solvent")
    assert "boosted_end_replicas" not in samples_settings(Config.model_validate(BASE), "complex")
    with pytest.raises(Exception, match="boosted_end_replicas.*rest2.scale 1 switches off"):
        Config.model_validate({**BASE, "sampling": {"boosted_end_replicas": 2, "rest2": {"scale": 1.0}}})
    with pytest.raises(Exception, match="boosted_end_replicas.*sampling.exchange: none switches off"):
        Config.model_validate({**BASE, "sampling": {"boosted_end_replicas": 2, "exchange": "none"}})
    from cufep.rbfe.config import RbfeSampling

    with pytest.raises(Exception, match="boosted_end_replicas are replicas of the complex leg of the ABFE"):
        RbfeSampling.model_validate({"boosted_end_replicas": 1})


def test_the_free_energy_is_that_of_the_windows_alone(tmp_path):
    """Harmonic states sampled exactly with replica mixing: four windows of a path and, at each end, two boosted
    states (the spring of the end scaled down, as REST2 scales a hot region). Read back from storage, the samples are
    those of the path: in every iteration the reduced potentials at the four windows of the replicas that were in
    them, the rows kept per window and per pair of neighbouring windows for the path, and the free energies MBAR
    gives are the exact ones of the path. The round trips are counted from what each replica did, a boosted state
    counted as the window it is attached to (the one with its lambda values)."""
    rng = np.random.default_rng(11)
    path_k = np.array([1.0, 1.8, 3.2, 5.8])
    x0 = np.array([0.0, 0.3, 0.6, 1.0])
    boost = np.array([0.75, 0.5])                               # inverse temperatures of the boosted replicas
    k_spring = np.concatenate([path_k, path_k[-1] * boost, path_k[0] * boost])
    centres = np.concatenate([x0, [x0[-1]] * 2, [x0[0]] * 2])
    u, states, _ = harmonic_samples(1500, k_spring, centres, rng)
    k, n = len(k_spring), len(u)
    storage = LegStorage(tmp_path / "hrex", k, k)
    window = [{"lambda_restraints": 1.0, "lambda_electrostatics": 1.0, "lambda_sterics": s, "rest2_scale": 1.0}
              for s in (1.0, 0.6, 0.3, 0.0)]
    every = window + [{**window[3], "rest2_scale": 1.2}] * 2 + [{**window[0], "rest2_scale": 1.2}] * 2
    storage.set_meta(states=every, temperature_K=298.15, iteration_ps=2.5,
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
    assert samples["attrs"]["states"] == window and len(samples["attrs"]["boosted_states_dicts"]) == 4
    mapped = samples["replica_states"]
    assert np.array_equal(mapped, np.where(states < 4, states, np.where(states < 6, 3, 0)))
    f, df, _ = solve_mbar(samples["u"], samples["states"], overlap=False)
    exact = 0.5 * np.log(path_k / path_k[0])
    assert np.all(np.abs(f - exact) < 5 * np.maximum(df, 0.01))
    res = analyze_leg(samples, 298.15, n_equilibration=0)
    assert res.n_states == 4 and res.round_trips == count_round_trips(mapped) > 0
    # samples without boosted replicas are read as they are
    assert path_samples({"u": u, "states": states, "attrs": {}})["u"] is u


#: a complex leg as a file can give it (``lambda_schedule.file``): the last two windows have the lambda values of
#: the decoupled end and differ in the REST2 scale alone
def _schedule_with_two_windows_at_the_decoupled_end():
    from cufep.alchemy.schedule import Schedule
    from cufep.sampling.states import AlchemicalState

    states = [AlchemicalState(0.0, 1.0, 1.0), AlchemicalState(1.0, 1.0, 1.0, 4 / 3),
              AlchemicalState(1.0, 0.0, 1.0, 1.5), AlchemicalState(1.0, 0.0, 0.0, 1.25), AlchemicalState(1.0, 0.0, 0.0)]
    return Schedule(stages=["restrain", "discharge", "vanish"], states=states, stage_of_state=[0, 0, 1, 2, 2],
                    stage_lambda=[0.0, 1.0, 1.0, 1.0, 1.0], rest2_scale=1.5, state_ids=[0, 1, 2, 7, 3])


def test_a_boosted_replica_names_the_window_it_was_made_from():
    """Issue #34, 1.4. Every state of the replica exchange has an ID: the windows those of the schedule, a boosted
    replica a new one, with the ID of the window it is a copy of as its parent. The IDs are not positions (here the
    window before the last was added later and has the ID 7), and the parent is the window the replica was made
    from, also where another window has the same lambda values."""
    from cufep.workflow import replica_state_ids, replica_state_table

    on = Config.model_validate({**BASE, "sampling": {"boosted_end_replicas": 2}})
    schedule = _schedule_with_two_windows_at_the_decoupled_end()
    states = replica_states(on, "complex", schedule)
    table = replica_state_table(on, "complex", schedule)
    assert [row["state_id"] for row in table] == [0, 1, 2, 7, 3, 8, 9, 10, 11]
    # the decoupled end is the last window (ID 3), not the one before it with the same lambda values (ID 7); the
    # restrained coupled state is the window with the ID 1
    assert [row["parent_state_id"] for row in table] == [None] * 5 + [3, 3, 1, 1]
    for row, state in zip(table, states, strict=True):
        assert all(row[name] == value for name, value in state.items())
        assert row["lambda_torsions"] == 1.0 and row["lambda_restraint_dihedrals"] == row["lambda_restraints"]
    # a boosted replica is at the place of its window on the path
    assert [row["t"] for row in table[5:]] == [1.0, 1.0, table[1]["t"], table[1]["t"]] and table[1]["t"] == 5 / 68
    assert replica_state_ids(on, "complex", schedule) == {
        "state_ids": [0, 1, 2, 7, 3, 8, 9, 10, 11], "parent_state_ids": [None] * 5 + [3, 3, 1, 1],
        "stage_state_ids": {"restrain": [0, 1], "discharge": [1, 2], "vanish": [2, 3]}}
    # without boosted replicas: the windows of the schedule, none with a parent
    assert replica_state_ids(on, "solvent", schedule)["state_ids"] == [0, 1, 2, 7, 3]
    assert replica_state_ids(Config.model_validate(BASE), "complex", schedule)["parent_state_ids"] == [None] * 5
    assert replica_state_table(Config.model_validate(BASE), "complex", schedule) == schedule.state_table()


def test_a_boosted_replica_is_counted_at_its_parent_not_at_another_window_with_its_lambda_values(tmp_path):
    """Issue #34, 1.4. Two windows of the path have the lambda values of the decoupled end (they differ in the REST2
    scale), and the boosted replica of that end was made from the last one. The samples record the IDs of their
    states and the parent of the boosted one, and the replica is counted at that window. (Until then the parent was
    taken to be the first window with the lambda values of the boosted state: the one before the last, so a replica
    that went from the boosted state to the last window had moved by a window that it never left.) Samples that
    name a parent no window has are damaged, and are not read."""
    on = Config.model_validate({**BASE, "sampling": {"boosted_end_replicas": 1}})
    schedule = _schedule_with_two_windows_at_the_decoupled_end()
    from cufep.workflow import replica_state_ids

    every, identity = replica_states(on, "complex", schedule), replica_state_ids(on, "complex", schedule)
    assert identity["state_ids"] == [0, 1, 2, 7, 3, 8, 9] and identity["parent_state_ids"] == [None] * 5 + [3, 1]
    rng = np.random.default_rng(5)
    k_spring = np.array([1.0, 1.4, 2.0, 2.8, 4.0, 3.0, 1.0])
    centres = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 0.25])
    u, states, _ = harmonic_samples(600, k_spring, centres, rng)
    k, n = len(k_spring), len(u)

    def stored(where, **identity_of_the_states):
        storage = LegStorage(tmp_path / where, k, k)
        storage.set_meta(states=every, temperature_K=298.15, iteration_ps=2.5, n_equilibration_iterations=0,
                         n_planned_iterations=n, boosted_states=2, **identity_of_the_states)
        for it in range(n):
            storage.append(u[it], states[it], np.full(k, 27.0))
        storage.close()
        return tmp_path / where

    samples = read_samples(stored("hrex", **identity))
    # states 5 and 6 are the boosted ones: counted at windows 4 (the last) and 1 (the restrained coupled state)
    assert np.array_equal(samples["replica_states"], np.where(states < 5, states, np.where(states == 5, 4, 1)))
    assert (samples["attrs"]["boosted_parents"], samples["attrs"]["boosted_state_ids"]) == ([4, 1], [8, 9])
    assert samples["attrs"]["state_ids"] == [0, 1, 2, 7, 3] and len(samples["attrs"]["states"]) == 5
    assert samples["u"].shape == (n, 5, 5)
    # the stages of the path are those the samples name by the IDs of their windows
    res = analyze_leg(samples, 298.15, n_equilibration=0)
    f = res.f_k
    assert res.stage_delta_g == pytest.approx(
        {"restrain": f[1] - f[0], "discharge": f[2] - f[1], "vanish": f[4] - f[2]})
    assert res.round_trips == count_round_trips(samples["replica_states"])
    # samples whose boosted state names a state that is no window of the path
    wrong = {**identity, "parent_state_ids": [None] * 5 + [8, 1]}
    with pytest.raises(StorageError, match="names the state 8 as the window it was made from.*damaged"):
        read_samples(stored("wrong", **wrong))

    # samples written before the states had IDs record no parent. Where one window alone has the lambda values of a
    # boosted state it is that window, as such samples were always read (the test of the free energy above, whose
    # samples name no IDs); here two have them, and the samples are not read as if it were the first
    with pytest.raises(StorageError, match="has the lambda values of 2 windows of the path .windows 3, 4.*written "
                                           "before a boosted state recorded the window it was made from.*cannot be "
                                           "restored"):
        read_samples(stored("before"))
