"""The analysis that follows replicas through the exchange: wells of a torsion, crossings, arrivals, occupancy."""
import numpy as np
import pytest

from cufep.analysis.exchange_tracking import find_wells, replica_series, track, wells_of_angles

DEG = np.pi / 180.0
#: the cell of frames whose atoms are written whole (nm)
BOX = 10.0 * np.eye(3, dtype=np.float32)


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


def test_the_result_of_a_leg_that_recorded_its_torsions_holds_what_its_replicas_did(tmp_path):
    """Through the result of a leg: a solvent leg of four windows that recorded one torsion. The wells are those
    of its pre-equilibration (two, at 60 and 180 degrees); one replica turns in the last window and is carried
    to the coupled window, another turns back and forth where it is. The result holds the numbers of
    :func:`cufep.analysis.exchange_tracking.track` for it; a leg without the record has no such key."""
    import json

    from test_sampling import harmonic_samples

    from cufep.alchemy.restraints import _dihedral
    from cufep.config.schema import AnalysisConfig
    from cufep.sampling.site import TORSION_COLUMN
    from cufep.sampling.storage import LegStorage
    from cufep.workflow import SITE_RECORD, exchange_tracking_of, leg_result_from_samples

    def frames_of(angles: np.ndarray) -> np.ndarray:
        """Four atoms i, j, k, l whose torsion about j-k is each of ``angles`` (frames x 4 x 3)."""
        out = np.zeros((len(angles), 4, 3))
        out[:, 0] = [1.0, 0.0, 0.0]
        out[:, 2] = [0.0, 0.0, 1.0]
        out[:, 3] = np.stack([np.cos(angles), np.sin(angles), np.ones(len(angles))], axis=1)
        return out

    rng = np.random.default_rng(3)
    preliminary = np.concatenate([rng.normal(60.0, 8.0, 600), rng.normal(180.0, 8.0, 400)]) * DEG
    frames = frames_of(preliminary)
    # (the sign of the angle is the one the leg records)
    recorded = _dihedral(frames[:, 0], frames[:, 1], frames[:, 2], frames[:, 3])
    sign = 1.0 if np.allclose(np.cos(recorded - preliminary), 1.0) else -1.0
    leg = tmp_path / "lig" / "repeat_0" / "solvent"
    leg.mkdir(parents=True)
    np.savez(leg / "equil.npz", frames=frames.astype(np.float32), frame_atoms=np.array([10, 11, 12, 13]),
             frame_boxes=np.tile(BOX, (len(frames), 1, 1)))
    (leg / SITE_RECORD).write_text(json.dumps({
        "columns": [TORSION_COLUMN + "0-1-2-3"],
        "ligand_torsions": {"atoms": [[0, 1, 2, 3]], "system_atoms": [[10, 11, 12, 13]], "symmetry": [1]}}))
    # 200 iterations of 4 windows: replica 0 starts in the last window, turns at iteration 60 and walks to the
    # coupled window by iteration 120; replica 3 flips between the wells every 25 iterations in window 2
    n, k = 200, 4
    states = np.tile(np.arange(k), (n, 1))
    walk = np.clip(3 - (np.arange(n) - 60) // 20, 0, 3)
    walk[:60] = 3
    states[:, 0] = walk
    for it in range(n):                                   # the other replicas fill the windows replica 0 is not in
        states[it, 1:] = [s for s in range(k) if s != states[it, 0]]
    angle = np.full((n, k), 60.0)                         # by replica
    angle[60:, 0] = 180.0
    flipping = (np.arange(n) // 25) % 2 == 1
    angle[flipping, 3] = 180.0
    angle = sign * (angle + rng.normal(0.0, 3.0, (n, k))) * DEG
    by_state = np.zeros((n, k, 1))
    by_state[np.arange(n)[:, None], states, 0] = angle
    u, _states, _x = harmonic_samples(
        n, np.array([1.0, 1.6, 2.6, 4.2]), np.linspace(0.0, 0.6, 4), np.random.default_rng(12), exchange=False)
    storage = LegStorage(leg / "hrex", k, k)
    for it in range(n):
        storage.append(u[it], states[it], np.ones(k), site=by_state[it])
    storage.set_meta(temperature_K=300.0, iteration_ps=2.5, backend="openmm", leg="solvent")
    storage.set_plan(0, n)
    storage.close()
    run = {"ligand": "lig", "leg": "solvent", "repeat": 0, "backend": "openmm", "notes": []}
    result = leg_result_from_samples(leg, AnalysisConfig(lrc="none"), run)
    tracking = result["exchange_tracking"]
    assert tracking["wells_from"] == "pre-equilibration and the coupled window of the production"
    assert tracking["preliminary_frames"] == 1000
    torsion, = tracking["torsions"]
    assert torsion["ligand_atoms"] == [0, 1, 2, 3] and torsion["wells"] == 2
    assert sorted(np.round(np.abs(torsion["wells_deg"]), -1) % 360) == pytest.approx([60.0, 180.0], abs=10.0)
    # replica 0: one crossing, outside the coupled window, carried to it; replica 3: 7 crossings in a window that
    # is not the coupled one (it is in window 3 or 2 throughout), none carried
    assert torsion["crossings"] == 8 and torsion["crossings_outside_the_coupled_window"] == 8
    assert torsion["arrivals"] == 1 and torsion["replicas_that_crossed"] == 2
    # the coupled window: the well at 60 degrees until replica 0 arrives with the other one (iteration 120)
    assert sorted(torsion["occupancy"]["shares"]) == pytest.approx([0.4, 0.6], abs=0.02)
    assert json.loads(json.dumps(tracking)) == tracking
    # samples written before every row said which structure it is of (its cell, its worker, its state after the
    # exchange): the result says that they do not; with them it says how many rows do and where workers changed
    assert tracking["record_of_replicas"] is None
    workers = np.zeros((n, k, 2), dtype=int)
    workers[150:, :, 0] = 1                               # the leg was resumed at iteration 150
    recorded = {"site": by_state, "states": states, "states_after": np.roll(states, -1, axis=0), "workers": workers,
                "box": np.tile(np.eye(3), (n, k, 1, 1))}
    assert exchange_tracking_of(leg, recorded, 0)["record_of_replicas"] == {
        "key": "replica", "rows": n, "rows_recorded": n,
        "worker_changes": [{"row": 150, "replicas": k, "start": 1, "resumed": True}]}
    # a leg that did not record the torsions, or whose record does not name the atoms of the System
    samples = {"site": by_state, "states": states}
    assert exchange_tracking_of(leg, samples, 0)["torsions"][0]["crossings"] == 8
    (leg / SITE_RECORD).write_text(json.dumps({
        "columns": [TORSION_COLUMN + "0-1-2-3"], "ligand_torsions": {"atoms": [[0, 1, 2, 3]], "symmetry": [1]}}))
    assert exchange_tracking_of(leg, samples, 0) is None
    (leg / SITE_RECORD).unlink()
    assert "exchange_tracking" not in leg_result_from_samples(leg, AnalysisConfig(lrc="none"), run)


def test_the_wells_of_a_leg_are_those_of_its_physical_end_not_of_a_few_preliminary_frames(tmp_path):
    """ejm_49 in water (stage A of issue #34): a torsion with two wells, each with half of the coupled window,
    had one well by the 25 frames of the pre-equilibration of its solvent leg, which sat in one of them: no
    crossing could be counted. The wells are those of the preliminary frames and of the coupled window of the
    production together."""
    import json

    from cufep.sampling.site import TORSION_COLUMN
    from cufep.workflow import SITE_RECORD, exchange_tracking_of

    rng = np.random.default_rng(7)
    leg = tmp_path / "solvent"
    leg.mkdir()
    few = np.zeros((25, 4, 3))                             # 25 frames, all in the well at 60 degrees
    few[:, 0], few[:, 2] = [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]
    at = rng.normal(60.0, 6.0, 25) * DEG
    few[:, 3] = np.stack([np.cos(at), np.sin(at), np.ones(25)], axis=1)
    np.savez(leg / "equil.npz", frames=few.astype(np.float32), frame_atoms=np.arange(4),
             frame_boxes=np.tile(BOX, (25, 1, 1)))
    (leg / SITE_RECORD).write_text(json.dumps({
        "columns": [TORSION_COLUMN + "0-1-2-3"],
        "ligand_torsions": {"atoms": [[0, 1, 2, 3]], "system_atoms": [[0, 1, 2, 3]], "symmetry": [1]}}))
    # two replicas that stay in their windows; the one in the coupled window turns every 100 iterations
    n = 800
    states = np.tile(np.arange(2), (n, 1))
    sign = np.sign(exchange_tracking_angles(few)[0])
    turning = np.where((np.arange(n) // 100) % 2 == 0, 60.0, 180.0)
    by_state = np.stack([turning, np.full(n, 60.0)], axis=1)[:, :, None] + rng.normal(0.0, 4.0, (n, 2, 1))
    tracking = exchange_tracking_of(leg, {"site": sign * by_state * DEG, "states": states}, 0)
    torsion, = tracking["torsions"]
    assert tracking["preliminary_frames"] == 25 and torsion["wells"] == 2 and torsion["crossings"] == 7
    assert sorted(torsion["occupancy"]["shares"]) == pytest.approx([0.5, 0.5], abs=0.02)


def exchange_tracking_angles(frames):
    from cufep.analysis.exchange_tracking import torsion_angles

    return torsion_angles(frames, np.arange(4), [[0, 1, 2, 3]], BOX)[:, 0]


def test_exchanged_labels_a_molecule_a_lattice_vector_away_and_wrapped_atoms_are_no_crossing(tmp_path):
    """The three inputs of issue #34, through the record of a leg (:func:`cufep.sampling.site.site_numbers`), the
    angles of its preliminary trajectory and its analysis, in a triclinic cell. Replicas 0 and 1 stay at 60 and
    at 180 degrees and exchange the coupled window at every iteration; replica 2 stays in the last window.

    * only the assignment of the replicas is exchanged: no crossing;
    * every molecule is written a lattice vector away, another one in every configuration: the angles and the
      wells of the molecules written whole, no crossing;
    * some of the four atoms are written in other periodic images than the rest: the same.

    And a turn of the molecule of replica 2 is one crossing in all three. (As the atoms are written, the code
    before had the second right too and not the third.)"""
    import json

    from test_site import CELL, four_atoms, written

    from cufep.sampling.site import TORSION_COLUMN, site_numbers
    from cufep.workflow import SITE_RECORD, exchange_tracking_of

    spec = {"torsions": [[0, 1, 2, 3]], "columns": [TORSION_COLUMN + "0-1-2-3"]}
    n, k = 40, 3
    states = np.zeros((n, k), dtype=int)
    states[:, 0], states[:, 1], states[:, 2] = [0, 1] * (n // 2), [1, 0] * (n // 2), 2

    def tracked(how: str, turn_at: int | None = None, cells_stored: bool = True) -> tuple[dict, np.ndarray]:
        rng = np.random.default_rng(5)                        # the same molecules in every writing
        images = np.random.default_rng(11)
        leg = tmp_path / f"{how}-{turn_at}-{cells_stored}" / "solvent"
        leg.mkdir(parents=True, exist_ok=True)
        # the preliminary trajectory: 600 frames about 60 degrees and 400 about 180, each in a cell of its own
        preliminary = np.concatenate([rng.normal(60.0, 8.0, 600), rng.normal(180.0, 8.0, 400)]) * DEG
        cells = CELL[None] * (1.0 + 0.02 * rng.uniform(-1.0, 1.0, len(preliminary)))[:, None, None]
        frames = np.stack([written(four_atoms(a), how, images, cell)
                           for a, cell in zip(preliminary, cells, strict=True)])
        np.savez(leg / "equil.npz", frames=frames.astype(np.float32), frame_atoms=np.arange(4),
                 **({"frame_boxes": cells.astype(np.float32)} if cells_stored else {}))
        (leg / SITE_RECORD).write_text(json.dumps({
            "columns": spec["columns"],
            "ligand_torsions": {"atoms": [[0, 1, 2, 3]], "system_atoms": [[0, 1, 2, 3]], "symmetry": [1]}}))
        angle = np.empty((n, k))                              # by replica
        angle[:, 0], angle[:, 1], angle[:, 2] = 60.0, 180.0, 60.0
        if turn_at is not None:
            angle[turn_at:, 2] = 180.0
        angle = (angle + rng.normal(0.0, 3.0, (n, k))) * DEG
        by_state = np.zeros((n, k, 1), dtype=np.float32)
        for t in range(n):
            for r in range(k):
                by_state[t, states[t, r], 0] = site_numbers(written(four_atoms(angle[t, r]), how, images), CELL,
                                                            spec)[0]
        return exchange_tracking_of(leg, {"site": by_state, "states": states}, 0), by_state

    whole, recorded_whole = tracked("whole")
    for how in ("whole", "moved", "wrapped"):
        numbers, recorded = tracked(how)
        torsion, = numbers["torsions"]
        assert numbers["preliminary_frames"] == 1000 and torsion["wells"] == 2
        assert (torsion["crossings"], torsion["replicas_that_crossed"], torsion["arrivals"]) == (0, 0, 0)
        assert torsion["occupancy"]["shares"] == [0.5, 0.5]
        # the angles and the wells of the molecules written whole
        assert np.abs(np.angle(np.exp(1j * (recorded - recorded_whole)))).max() < 1e-5
        assert torsion["wells_deg"] == pytest.approx(whole["torsions"][0]["wells_deg"])
        assert torsion["borders_deg"] == pytest.approx(whole["torsions"][0]["borders_deg"])
        turned, = tracked(how, turn_at=20)[0]["torsions"]
        assert turned["crossings"] == 1 and turned["crossings_by_window"] == [0, 0, 1]
        assert turned["replicas_that_crossed"] == 1 and turned["arrivals"] == 0
    # a pre-equilibration of an earlier version holds no cells of its frames: its angles are not taken, and the
    # wells are those of the coupled window of the production alone
    without, _recorded = tracked("whole", cells_stored=False)
    assert without["preliminary_frames"] == 0 and without["wells_from"] == "the coupled window of the production"
    assert without["torsions"][0]["wells"] == 2 and without["torsions"][0]["crossings"] == 0
