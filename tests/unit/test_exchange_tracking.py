"""The analysis that follows replicas through the exchange: wells of a torsion, crossings, arrivals, occupancy."""
import numpy as np
import pytest

from cufep.analysis.exchange_tracking import find_wells, replica_series, track, wells_of_angles

DEG = np.pi / 180.0


def _two_wells():
    """Wells at 60 and 180 degrees from a preliminary trajectory that visited both."""
    rng = np.random.default_rng(1)
    angles = np.concatenate([rng.normal(60.0, 8.0, 4000), rng.normal(180.0, 8.0, 2000)]) * DEG
    return find_wells(angles)


def test_wells_are_the_maxima_of_the_preliminary_angles_and_their_borders_the_minima_between():
    wells = _two_wells()
    assert np.degrees(wells["centres"]) == pytest.approx([65.0, 185.0], abs=10.0) and wells["period"] == 2 * np.pi
    low, high = np.degrees(wells["borders"])
    assert 90.0 < low < 160.0 and (high > 210.0 or high < 30.0)
    # one maximum: one well and no border; no angles: no well
    assert find_wells(np.full(100, 1.0)) == {"symmetry": 1, "period": 2 * np.pi, "centres": [pytest.approx(
        1.0, abs=np.radians(5.0))], "borders": []}
    assert find_wells([])["centres"] == []
    # a maximum below a tenth of the highest one is no well
    rare = np.concatenate([np.full(1000, 60.0), np.full(30, 180.0)]) * DEG
    assert len(find_wells(rare)["centres"]) == 1
    # two maxima without a valley between them are one well (a histogram of few frames has many small maxima)
    rng = np.random.default_rng(2)
    ragged = np.concatenate([rng.normal(150.0, 6.0, 30), rng.normal(170.0, 6.0, 30)]) * DEG
    assert len(find_wells(ragged)["centres"]) == 1
    apart = np.concatenate([rng.normal(100.0, 6.0, 300), rng.normal(170.0, 6.0, 300)]) * DEG
    assert len(find_wells(apart)["centres"]) == 2
    # a torsion that turns into itself after half a turn: 30 and 210 degrees are one well
    ring = find_wells(np.array([30.0, 210.0] * 500) * DEG, symmetry=2)
    assert ring["period"] == pytest.approx(np.pi) and len(ring["centres"]) == 1


def test_a_configuration_is_of_a_well_from_its_core_until_the_core_of_another():
    wells = {"symmetry": 1, "period": 2 * np.pi, "centres": [60 * DEG, 180 * DEG], "borders": [120 * DEG, 300 * DEG]}
    # in the core of the first well, over the border and back without reaching the second core, then into it
    path = np.array([60.0, 100.0, 125.0, 110.0, 70.0, 130.0, 170.0, 150.0, 115.0, 65.0]) * DEG
    assert wells_of_angles(path, wells).tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 1, 0]
    # the first well reaches around the end of the circle: 310 and 20 degrees are in its sector; 240 degrees is
    # in the sector of the second well and outside its core, 200 degrees is in the core
    assert wells_of_angles(np.array([310.0, 20.0, 240.0, 200.0]) * DEG, wells).tolist() == [0, 0, 0, 1]
    assert wells_of_angles(np.array([240.0, 20.0]) * DEG, wells).tolist() == [1, 1]     # a start is of its sector
    one = {"symmetry": 1, "period": 2 * np.pi, "centres": [1.0], "borders": []}
    assert wells_of_angles(path, one).tolist() == [0] * 10
    none = {"symmetry": 1, "period": 2 * np.pi, "centres": [], "borders": []}
    assert wells_of_angles(path, none).tolist() == [-1] * 10


def test_an_exchange_of_labels_is_no_crossing_and_a_turn_of_the_molecule_is():
    """Three replicas in three windows. Replica 0 stays at 60 degrees, replica 1 at 180, and they exchange the
    coupled window every iteration: the angle in the coupled window jumps, no molecule turns. Replica 2 turns from
    60 to 180 degrees in the last window (iteration 4) and is in the coupled window at iteration 7."""
    wells = _two_wells()
    n = 10
    states = np.zeros((n, 3), dtype=int)
    states[:, 0], states[:, 1], states[:, 2] = [0, 1] * 5, [1, 0] * 5, 2
    angles = np.zeros((n, 3))
    angles[:, 0], angles[:, 1], angles[:, 2] = 60 * DEG, 180 * DEG, 60 * DEG
    still = track(angles, states, wells)
    assert still["crossings"] == 0 and still["arrivals"] == 0 and still["replicas_that_crossed"] == 0
    assert still["occupancy"]["shares"] == [0.5, 0.5] and still["occupancy"]["iterations"] == n
    # what the windows saw is another matter: by window the angle of the coupled one changes at every iteration
    by_state = np.empty((n, 3))
    by_state[np.arange(n)[:, None], states] = angles
    assert len(set(np.round(by_state[:, 0], 6))) == 2
    assert replica_series(by_state, states) == pytest.approx(angles)

    angles[4:, 2] = 180 * DEG
    states[7:, 2], states[7:, 0], states[7:, 1] = 0, [1, 2, 1], [2, 1, 2]
    turned = track(angles, states, wells)
    assert turned["crossings"] == 1 and turned["crossings_by_window"] == [0, 0, 1]
    assert turned["crossings_outside_the_coupled_window"] == 1 and turned["arrivals"] == 1
    assert turned["replicas_that_crossed"] == 1
    # the coupled window: iterations 0 to 6 alternate between the wells, 7 to 9 are replica 2 in the second
    assert turned["occupancy"]["shares"] == pytest.approx([0.4, 0.6])
    # a turn that goes back before the replica reaches the coupled window has not arrived there; the turn back,
    # also made in the last window, is what arrives
    angles[6:, 2] = 60 * DEG
    back = track(angles, states, wells)
    assert back["crossings"] == 2 and back["arrivals"] == 1 and back["crossings_outside_the_coupled_window"] == 2
    assert back["occupancy"]["shares"] == pytest.approx([0.7, 0.3])
    # ... and neither arrives if the replica never comes to the coupled window
    stays = states.copy()
    stays[:, 0], stays[:, 1], stays[:, 2] = [0, 1] * 5, [1, 0] * 5, 2
    assert track(angles, stays, wells)["arrivals"] == 0
    # a turn made in the coupled window is a crossing there and no arrival
    states[:] = np.array([2, 1, 0])
    there = track(angles, states, wells)
    assert there["crossings_by_window"] == [2, 0, 0] and there["arrivals"] == 0
    assert there["crossings_outside_the_coupled_window"] == 0


def test_the_occupancy_counts_independent_iterations():
    wells = _two_wells()
    rng = np.random.default_rng(3)
    n = 400
    # one replica in the coupled window that changes its well every 50 iterations: few independent samples
    slow = np.where((np.arange(n) // 50) % 2 == 0, 60.0, 180.0) * DEG
    fast = rng.choice([60.0, 180.0], size=n) * DEG
    states = np.zeros((n, 1), dtype=int)
    slow_numbers, fast_numbers = track(slow[:, None], states, wells), track(fast[:, None], states, wells)
    assert slow_numbers["occupancy"]["shares"] == pytest.approx([0.5, 0.5])
    assert slow_numbers["occupancy"]["independent"] < 30 < 200 < fast_numbers["occupancy"]["independent"] <= n
    assert slow_numbers["crossings"] == 7 and slow_numbers["crossings_by_window"] == [7]
    # a well that never changes: every iteration is counted, there is nothing to correlate
    assert track(np.full((n, 1), 60 * DEG), states, wells)["occupancy"]["independent"] == n
