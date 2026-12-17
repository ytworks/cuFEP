"""Lambda windows from the configuration, and the rule of adaptive lambda scheduling.

The adaptive rule is the one of Midgley et al., J. Chem. Inf. Model. 2025, 65, 512; the
module docstring of cufep.alchemy.schedule states it step by step.
"""
import numpy as np
import openmm as mm
import pytest
import yaml

from cufep.alchemy.factory import make_alchemical_system
from cufep.alchemy.schedule import (
    AlsSettings,
    Schedule,
    adaptive_schedule,
    als_step,
    bad_sections,
    choose_section,
    fixed_schedule,
    initial_indices,
    initial_window_indices,
    pair_overlap,
    redistribute,
    run_window,
    schedule_from_windows,
    stage_overlap,
    stage_values,
)
from cufep.config.schema import RECOMMENDED_VANISH_COMPLEX, RECOMMENDED_VANISH_SOLVENT, WindowsConfig
from cufep.sampling.states import AlchemicalState

T = 0.04


# ---------------------------------------------------------------- windows from the configuration
def test_recommended_windows_are_those_of_openfe():
    rec = WindowsConfig()
    cx = schedule_from_windows(["restrain", "discharge", "vanish"], rec.for_leg("complex"), rec.for_leg("complex"))
    assert len(cx.states) == 30
    assert cx.windows() == {"restrain": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                            "discharge": [round(0.1 * i, 6) for i in range(11)],
                            "vanish": RECOMMENDED_VANISH_COMPLEX}
    assert cx.states[0] == AlchemicalState(0.0, 1.0, 1.0)             # no restraint, fully interacting
    assert cx.states[5] == AlchemicalState(1.0, 1.0, 1.0)             # end of restrain = start of discharge
    assert cx.states[15] == AlchemicalState(1.0, 0.0, 1.0)            # end of discharge = start of vanish
    assert cx.states[-1] == AlchemicalState(1.0, 0.0, 0.0)
    sv = schedule_from_windows(["discharge", "vanish"], rec.for_leg("solvent"), rec.for_leg("solvent"))
    assert len(sv.states) == 14
    assert sv.windows() == {"discharge": [0.0, 0.25, 0.5, 0.75, 1.0], "vanish": RECOMMENDED_VANISH_SOLVENT}


def test_a_number_of_windows_keeps_the_recommended_spacing():
    assert stage_values(5, 11) == [0.0, 0.25, 0.5, 0.75, 1.0]                      # evenly spaced stays even
    assert stage_values(15, RECOMMENDED_VANISH_COMPLEX) == RECOMMENDED_VANISH_COMPLEX
    more = stage_values(29, RECOMMENDED_VANISH_COMPLEX)
    assert len(more) == 29 and more[0] == 0.0 and more[-1] == 1.0
    assert more[::2] == pytest.approx(RECOMMENDED_VANISH_COMPLEX)                  # the old values, one new in between
    fewer = np.array(stage_values(8, RECOMMENDED_VANISH_COMPLEX))
    steps = np.diff(fewer)
    assert steps[0] > steps[-1]                                                    # still denser at the end
    assert stage_values([0.0, 0.3, 1.0], 6) == [0.0, 0.3, 1.0]                     # explicit values are used as given
    with pytest.raises(ValueError):
        stage_values(1, 6)


def test_windows_given_as_numbers_or_values():
    rec = WindowsConfig().for_leg("solvent")
    s = schedule_from_windows(["discharge", "vanish"], {"discharge": 3, "vanish": [0.0, 0.5, 0.9, 1.0]}, rec)
    assert s.windows() == {"discharge": [0.0, 0.5, 1.0], "vanish": [0.0, 0.5, 0.9, 1.0]}
    assert [st.lambda_sterics for st in s.states] == [1.0, 1.0, 1.0, 0.5, pytest.approx(0.1), 0.0]


def test_schedule_file_round_trip_and_old_stage_names(tmp_path):
    s = fixed_schedule(["discharge", "vanish"], {"discharge": 3, "vanish": 5})
    assert len(s.states) == 9
    assert s.states[0] == AlchemicalState(1.0, 1.0, 1.0) and s.states[-1] == AlchemicalState(1.0, 0.0, 0.0)
    s.save(tmp_path / "schedule.yaml", leg="solvent")
    again = Schedule.load(tmp_path / "schedule.yaml")
    assert again.states == s.states and again.stages == s.stages and again.windows() == s.windows()
    data = yaml.safe_load((tmp_path / "schedule.yaml").read_text())
    data["stages"] = ["electrostatics", "sterics"]                    # as written by earlier versions
    data["progress"] = data.pop("stage_lambda")
    (tmp_path / "old.yaml").write_text(yaml.safe_dump(data))
    old = Schedule.load(tmp_path / "old.yaml")
    assert old.stages == ["discharge", "vanish"] and old.states == s.states and old.windows() == s.windows()
    assert fixed_schedule(["electrostatics", "sterics"], {"electrostatics": 3, "sterics": 5}).states == s.states


# ---------------------------------------------------------------- the identity of a state
def test_every_state_of_a_schedule_has_a_persistent_id_and_its_progress_on_the_path(tmp_path):
    """Issue #34, 1.4. A schedule that is made at once numbers its states in their order, and its file holds the
    IDs and the progress t of every state in the order of the states: t is 0 at the physical end, 1 at the decoupled
    end and i / (N - 1) at row i of the N rows of the reference table of the path (the default complex leg: six rows
    of the restrain stage, then the 64 of the bound leg of Table S1). The IDs of a file are read as they are (they
    are not positions); a file written before they existed has those of the positions and the same states, and is
    written with them from then on. IDs that do not name the states one by one are refused with the file."""
    rec = WindowsConfig()
    stages = ["restrain", "discharge", "vanish"]
    cx = schedule_from_windows(stages, rec.for_leg("complex"), rec.for_leg("complex"), rest2_scale=1.5)
    assert cx.state_ids == list(range(30))
    t = cx.t
    assert t[0] == 0.0 and t[-1] == 1.0 and all(a < b for a, b in zip(t, t[1:]))
    # the ends of the stages are rows 5 and 25 of the 69 rows; the windows of the restrain stage are its rows
    assert t[:6] == pytest.approx([i / 68 for i in range(6)], abs=1e-12) and t[15] == pytest.approx(25 / 68)
    assert cx.stage_state_ids() == {"restrain": [0, 5], "discharge": [5, 15], "vanish": [15, 29]}
    table = cx.state_table()
    assert [row["state_id"] for row in table] == cx.state_ids and [row["t"] for row in table] == t
    assert all(row["parent_state_id"] is None for row in table)
    # every coefficient of a state is in its row, those its dictionary leaves out too
    assert not {"lambda_torsions", "lambda_restraint_dihedrals"} & set(cx.states[3].to_dict())
    assert [table[3][key] for key in ("lambda_restraints", "lambda_restraint_dihedrals", "lambda_electrostatics",
                                      "lambda_sterics", "lambda_torsions")] == pytest.approx([0.6, 0.6, 1.0, 1.0, 1.0])
    assert table[3]["rest2_scale"] == cx.states[3].rest2_scale > 1.0

    cx.save(tmp_path / "schedule.yaml", leg="complex")
    data = yaml.safe_load((tmp_path / "schedule.yaml").read_text())
    assert data["state_ids"] == list(range(30)) and data["t"] == t and len(data["states"]) == 30
    again = Schedule.load(tmp_path / "schedule.yaml")
    assert again.state_ids == cx.state_ids and again.t == t and again.states == cx.states

    # IDs are names, not positions: a file is read with the ones it gives, and written with them
    named = [7, 3, *range(40, 68)]
    (tmp_path / "named.yaml").write_text(yaml.safe_dump({**data, "state_ids": named}))
    of_file = Schedule.load(tmp_path / "named.yaml")
    assert of_file.state_ids == named and of_file.states == cx.states and of_file.t == t
    assert of_file.stage_state_ids() == {"restrain": [7, 43], "discharge": [43, 53], "vanish": [53, 67]}
    assert of_file.to_dict()["state_ids"] == named
    # a file may list the window at the end of a stage at lambda 0 of the next one: the same state, the same stages
    lists = {key: list(data[key]) for key in ("states", "stage_of_state", "stage_lambda", "state_ids")}
    (tmp_path / "listed.yaml").write_text(yaml.safe_dump({
        **data, "stage_of_state": [*lists["stage_of_state"][:5], 1, *lists["stage_of_state"][6:]],
        "stage_lambda": [*lists["stage_lambda"][:5], 0.0, *lists["stage_lambda"][6:]]}))
    listed = Schedule.load(tmp_path / "listed.yaml")
    assert listed.t == pytest.approx(t) and listed.stage_state_ids() == cx.stage_state_ids()
    # a schedule without a window where a stage ends names no stages by IDs (they are told as before the IDs)
    (tmp_path / "open.yaml").write_text(yaml.safe_dump({
        **data, **{key: [*values[:5], *values[6:]] for key, values in lists.items()}}))
    without = Schedule.load(tmp_path / "open.yaml")
    assert without.state_ids == [0, 1, 2, 3, 4, *range(6, 30)] and len(without.t) == 29
    assert without.stage_state_ids() is None
    # a file written before the states had IDs: the same windows, the IDs of their positions
    before = {key: value for key, value in data.items() if key not in ("state_ids", "t")}
    (tmp_path / "before.yaml").write_text(yaml.safe_dump(before))
    old = Schedule.load(tmp_path / "before.yaml")
    assert old.state_ids == list(range(30)) and old.states == cx.states and old.windows() == cx.windows()
    assert old.t == t and old.to_dict() == again.to_dict()
    for bad, n in (([0] * 30, 30), (list(range(29)), 30), ([-1, *range(1, 30)], 30), ([0.5, *range(1, 30)], 30)):
        (tmp_path / "bad.yaml").write_text(yaml.safe_dump({**data, "state_ids": bad}))
        with pytest.raises(ValueError, match=f"bad.yaml: the state IDs .* are not {n} different whole numbers"):
            Schedule.load(tmp_path / "bad.yaml")

    # a file that does not say where its states are (read with every state at lambda 0 of the first stage): the
    # progress and the stages by IDs are not known, and nothing is written of them
    bare = {key: value for key, value in before.items() if key not in ("stage_of_state", "stage_lambda", "windows")}
    (tmp_path / "bare.yaml").write_text(yaml.safe_dump(bare))
    unplaced = Schedule.load(tmp_path / "bare.yaml")
    assert unplaced.states == cx.states and unplaced.state_ids == list(range(30))
    assert unplaced.t is None and unplaced.stage_state_ids() is None and "t" not in unplaced.to_dict()
    assert [row["t"] for row in unplaced.state_table()] == [None] * 30
    # the solvent leg: the 48 rows of the free leg of the table are its reference
    sv = schedule_from_windows(["discharge", "vanish"], rec.for_leg("solvent"), rec.for_leg("solvent"))
    assert sv.state_ids == list(range(14)) and sv.t[0] == 0.0 and sv.t[4] == pytest.approx(23 / 47) and sv.t[-1] == 1.0
    # a leg of another protocol has the IDs; the progress is that of a path of the ABFE
    morph = schedule_from_windows(["morph"], {"morph": 4}, {"morph": 4})
    assert morph.state_ids == [0, 1, 2, 3] and morph.t is None and "t" not in morph.to_dict()
    assert morph.to_dict()["state_ids"] == [0, 1, 2, 3]


def test_a_window_that_a_precalculation_adds_gets_a_new_id_and_the_others_keep_theirs(water_ligand_system):
    """Issue #34, 1.4. The windows adaptive lambda scheduling starts with are 0, 1, ... in their order. Every window
    an iteration adds has the next number, in the order in which they were made, wherever it lies among the others;
    a window of the start that is still in the schedule has the ID and the state it started with. (The windows are
    unit-width harmonic windows, as in the tests above: 21 at the start, 1.5 widths apart, and a threshold that
    adds windows.)"""
    from cufep.sampling.states import stage_state

    system, pos, box, ligand = water_ligand_system
    alch = make_alchemical_system(system, ligand)
    integ = mm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
    integ.setRandomNumberSeed(31)
    ctx = mm.Context(alch.system, integ, mm.Platform.getPlatformByName("CPU"))
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx.setPositions(pos)
    ctx.setVelocitiesToTemperature(300.0, 5)

    schedule = precalculation_of_harmonic_windows(ctx, integ, "pair", max_windows=100)
    start = schedule.provenance["initial_lambda"]["vanish"]
    values, ids = schedule.windows()["vanish"], schedule.state_ids
    assert len(start) == 21 and len(values) == len(ids) > 21 and len(set(ids)) == len(ids)
    # the IDs as they were given out: the start in its order, then every window in the order it was made
    made = {lam: i for i, lam in enumerate(start)}
    for record in schedule.provenance["iterations"]:
        for lam in record.get("new_lambda", []):
            made.setdefault(lam, len(made))
    assert ids == [made[lam] for lam in values]
    assert len(made) == schedule.provenance["windows_simulated"] > max(ids)
    kept = [lam for lam in values if lam in start]
    added = [lam for lam in values if lam not in start]
    assert kept and added and all(made[lam] == start.index(lam) for lam in kept)
    assert all(made[lam] >= 21 for lam in added) and ids != sorted(ids)            # an ID is not a position
    # a window that was there before the others were added is the state it was
    assert all(schedule.states[values.index(lam)] == stage_state("vanish", lam) for lam in kept)
    assert schedule.to_dict()["state_ids"] == ids


# ---------------------------------------------------------------- the adaptive rule
def test_nine_initial_windows_on_101_candidates():
    assert initial_indices(9, 101) == [0, 12, 25, 38, 50, 62, 75, 88, 100]        # 0.12 is the value in the paper
    assert initial_indices(3, 101) == [0, 50, 100] and initial_indices(5, 101) == [0, 25, 50, 75, 100]
    with pytest.raises(ValueError):
        initial_indices(1)


def test_a_stage_starts_from_a_number_of_windows_or_from_given_candidates():
    assert initial_window_indices(5, 21) == initial_indices(5, 21) == [0, 5, 10, 15, 20]
    assert initial_window_indices([0.0, 0.5, 0.8, 0.9, 1.0], 21) == [0, 10, 16, 18, 20]      # not evenly spaced
    assert initial_window_indices([0.0, 0.29, 0.58, 1.0], 101) == [0, 29, 58, 100]            # 0.29 * 100 = 28.99...
    for bad, why in (([0.0, 0.125, 1.0], "0.125 is not one of the 101 candidate lambda values"),
                     ([0.0, 0.5], "increase from 0.0"), ([0.5, 1.0], "increase from 0.0"),
                     ([0.0, 0.5, 0.5, 1.0], "increase from 0.0"), ([0.0], "increase from 0.0")):
        with pytest.raises(ValueError, match=why):
            initial_window_indices(bad, 101)
    with pytest.raises(ValueError, match="12 windows do not fit on 11 candidates"):
        initial_window_indices(12, 11)
    # Reviews of PR 7: lambda values are written with six decimals, and what one run wrote as its
    # start (or its windows) was refused as the start of another unless a candidate step is a
    # decimal: "0.266667 is not one of the 31 candidate lambda values".
    assert initial_window_indices([0.0, 0.266667, 0.5, 0.733333, 1.0], 31) == [0, 8, 15, 22, 30]
    assert initial_window_indices([0.0, 0.333333, 0.666667, 1.0], 100) == initial_indices(4, 100) == [0, 33, 66, 99]
    assert initial_window_indices([0.0, 0.333333, 0.666667, 1.0], 7) == [0, 2, 4, 6]
    with pytest.raises(ValueError, match="0.33334 is not one of the 100 candidate lambda values"):
        initial_window_indices([0.0, 0.33334, 1.0], 100)                           # not to six decimals


def test_a_pair_is_deficient_at_or_below_the_threshold():
    assert bad_sections([0.2, 0.05, 0.3], T) == []
    assert bad_sections([0.2, 0.04, 0.3], T) == [(1, 2)]                           # exactly at the threshold
    assert bad_sections([0.01, 0.02, 0.3, 0.03], T) == [(0, 2), (3, 4)]
    assert bad_sections([0.3, float("nan")], T) == [(1, 2)]


def test_the_example_of_the_paper():
    """A bad section with lambda 0.00, 0.06, 0.12 becomes 0.00, 0.04, 0.08, 0.12."""
    windows = [0, 6, 12, 25, 38, 50, 62, 75, 88, 100]
    sup = [0.01, 0.02, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2]
    new, rec = als_step(windows, sup, T)
    assert new == [0, 4, 8, 12, 25, 38, 50, 62, 75, 88, 100]
    assert rec["status"] == "inserted" and rec["section"] == [0, 12] and rec["new_windows"] == [4, 8]
    assert len(new) == len(windows) + 1                                            # one window per iteration


def test_three_iterations_as_in_the_plan():
    w = initial_indices(9, 101)
    w, rec = als_step(w, [0.20, 0.15, 0.09, 0.03, 0.02, 0.06, 0.03, 0.10], T)
    assert rec["bad_sections"] == [[38, 62], [75, 88]] and rec["section"] == [38, 62]        # the longest one
    assert w == [0, 12, 25, 38, 46, 54, 62, 75, 88, 100] and rec["new_windows"] == [46, 54]
    w, rec = als_step(w, [0.20, 0.15, 0.09, 0.08, 0.05, 0.07, 0.06, 0.03, 0.10], T)
    assert rec["section"] == [75, 88] and rec["new_windows"] == [82]
    assert w == [0, 12, 25, 38, 46, 54, 62, 75, 82, 88, 100]
    new, rec = als_step(w, [0.20, 0.15, 0.09, 0.08, 0.05, 0.07, 0.06, 0.07, 0.06, 0.10], T)
    assert new is None and rec["status"] == "converged"


def test_equally_long_sections_the_lowest_overlap_decides():
    sup = [0.2, 0.03, 0.2, 0.01, 0.2]
    sections = bad_sections(sup, T)
    assert sections == [(1, 2), (3, 4)] and choose_section(sections, sup) == (3, 4)
    assert choose_section(bad_sections([0.03, 0.2, 0.01, 0.02], T), [0.03, 0.2, 0.01, 0.02]) == (2, 4)   # longer wins


def test_a_section_without_free_candidates_is_skipped():
    windows = [0, 1, 2, 50, 100]
    assert redistribute(windows, (0, 2)) is None                                   # 0, 1, 2 cannot take a fourth value
    new, rec = als_step(windows, [0.01, 0.01, 0.2, 0.02], T)
    assert rec["status"] == "inserted" and rec["section"] == [50, 100] and new == [0, 1, 2, 50, 75, 100]
    new, rec = als_step([0, 1, 2], [0.01, 0.01], T)
    assert new is None and rec["status"] == "saturated"


def test_the_window_limit_stops_the_insertion():
    new, rec = als_step([0, 50, 100], [0.01, 0.2], T, room=0)
    assert new is None and rec["status"] == "max_windows"
    new, rec = als_step([0, 50, 100], [0.2, 0.2], T, room=0)
    assert new is None and rec["status"] == "converged"                            # nothing to add anyway


def test_the_rule_ends_with_every_pair_above_the_threshold():
    """A model in which the overlap of two windows is known in closed form.

    Windows are unit-width Gaussians along x(lambda); for equal sample numbers the MBAR overlap
    of two neighbours that only overlap with each other is 0.5 * exp(-d^2 / 8)-like and falls
    monotonically with their distance d. x(lambda) is steep near lambda = 1, as a soft-core
    stage is, so windows must be added there and nowhere else.
    """
    def x(lam):
        return 6.0 * lam + 30.0 * lam ** 6

    def overlap(a, b):
        d = x(b / 100.0) - x(a / 100.0)
        return 0.5 * np.exp(-d * d / 8.0)

    w = initial_indices(9, 101)
    history = [list(w)]
    for _ in range(100):
        sup = [overlap(a, b) for a, b in zip(w, w[1:])]
        new, rec = als_step(w, sup, T)
        if new is None:
            break
        assert len(new) == len(w) + 1 and set(new) >= {0, 100}
        w = new
        history.append(list(w))
    assert rec["status"] == "converged"
    assert min(overlap(a, b) for a, b in zip(w, w[1:])) > T
    assert 9 < len(w) < 30
    assert w[:4] == [0, 12, 25, 38]                                               # nothing added where it was fine
    assert sum(1 for i in w if i > 62) > sum(1 for i in history[0] if i > 62)       # added at the steep end


# ---------------------------------------------------------------- overlap from samples, and the precalculation
def test_stage_overlap_of_harmonic_windows():
    rng = np.random.default_rng(3)
    centres = np.array([0.0, 1.0, 2.0, 8.0])                                       # the last one is far away
    grid = np.linspace(0.0, 8.0, 9)                                                # candidates at 0, 1, ..., 8
    windows = [0, 1, 2, 8]
    energies = [0.5 * (rng.normal(c, 1.0, size=4000)[:, None] - grid[None, :]) ** 2 for c in centres]
    sup = stage_overlap(energies, windows)
    assert sup.shape == (3,)
    assert sup[0] == pytest.approx(sup[1], abs=0.03) and 0.15 < sup[0] < 0.5       # unit distance: good overlap
    assert sup[2] < 0.01                                                           # six sigma apart: none
    assert bad_sections(sup, T) == [(2, 3)]


def harmonic_windows(spacing, length=8.0, samples=4000, seed=5):
    """Unit-width windows along a line of ``length``, ``spacing`` apart: what stage_overlap takes."""
    rng = np.random.default_rng(seed)
    centres = np.arange(0.0, length + 1e-9, spacing)
    energies = [0.5 * (rng.normal(c, 1.0, size=samples)[:, None] - centres[None, :]) ** 2 for c in centres]
    return energies, list(range(len(centres)))


def test_the_overlap_of_a_pair_alone_rises_as_windows_get_closer_and_the_matrix_of_the_stage_falls():
    """Why a threshold above about 0.2 cannot be met in the matrix of a stage, and what
    ``overlap_matrix: pair`` reads instead (the owner's decision of 2026-11-21).

    For unit-width harmonic windows d apart the element of a pair alone is known and rises to
    0.5; in the matrix of the stage it is d * exp(-d^2 / 4) / (2 sqrt(pi)) once windows are close,
    shared among all windows that overlap, with its largest value 0.242 at d = sqrt(2). The
    numbers are those measured with three seeds, which differ by 0.002 at most.
    """
    alone, in_stage = [], []
    for spacing in (2.0, 1.0, 0.5, 0.25):
        energies, windows = harmonic_windows(spacing)
        middle = len(windows) // 2
        alone.append(pair_overlap(energies, windows)[middle])
        in_stage.append(stage_overlap(energies, windows)[middle])
    assert alone == pytest.approx([0.223, 0.400, 0.470, 0.492], abs=0.01)
    assert alone[0] < alone[1] < alone[2] < alone[3] < 0.5
    # in the matrix of the stage: nearly the same while only neighbours overlap, then falling
    assert in_stage == pytest.approx([0.207, 0.220, 0.1325, 0.0694], abs=0.01)
    assert max(in_stage) < 0.25 and in_stage[1] > in_stage[2] > in_stage[3]
    # windows that only overlap with each other: the two matrices give the same number
    energies, windows = harmonic_windows(1.0)
    assert pair_overlap(energies[:2], windows[:2])[0] == stage_overlap(energies[:2], windows[:2])[0]
    assert pair_overlap(energies, windows).shape == (len(windows) - 1,)


def precalculation_of_harmonic_windows(context, integrator, overlap_matrix, max_windows, per_lambda=30.0,
                                       threshold=0.33, candidates=101, start=21):
    """The precalculation of a vanish stage whose windows are unit-width harmonic windows,
    ``per_lambda`` widths per unit of lambda: the pool returns the energies of such windows at
    the candidates, the Context only gives the stage and the start configurations."""
    class Pool:
        def run(self, tasks):
            out = []
            for task in tasks:
                lam = 1.0 - task["state"]["lambda_sterics"]
                grid = np.linspace(0.0, 1.0, task["candidates"])
                x = np.random.default_rng(int(round(lam * 100)) + 17).normal(per_lambda * lam, 1.0, task["n_samples"])
                out.append({"energies": {"vanish": 0.5 * (x[:, None] - per_lambda * grid[None, :]) ** 2},
                            "config": task["config"]})
            return out

    settings = AlsSettings(overlap_threshold=threshold, overlap_matrix=overlap_matrix, candidates=candidates,
                           initial_windows={"vanish": start}, window_ps=4.0, sample_interval_ps=0.002, walk_ps=0.004,
                           max_windows=max_windows)
    return adaptive_schedule(context, integrator, ["vanish"], 300.0, 2.0, settings, lambda m: None, pool=Pool())[0]


def test_many_initial_windows_and_a_raised_threshold_converge_by_the_overlap_of_a_pair_alone(water_ligand_system):
    """The owner's choice of 2026-11-21: a start with many windows and a threshold above 0.18.

    21 windows 1.5 widths apart overlap by 0.30 as pairs and by 0.24 in the matrix of the stage.
    With a threshold of 0.33 the rule on the pair adds windows until neighbours are 1.2 widths
    apart or less (0.36) and ends; on the matrix of the stage every added window lowers the
    elements, so it adds until ``max_windows`` and says so.
    """
    system, pos, box, ligand = water_ligand_system
    alch = make_alchemical_system(system, ligand)
    integ = mm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
    integ.setRandomNumberSeed(31)
    ctx = mm.Context(alch.system, integ, mm.Platform.getPlatformByName("CPU"))
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx.setPositions(pos)
    ctx.setVelocitiesToTemperature(300.0, 5)

    by_pair = precalculation_of_harmonic_windows(ctx, integ, "pair", max_windows=100)
    last = by_pair.provenance["iterations"][-1]
    values = by_pair.windows()["vanish"]
    assert by_pair.provenance["overlap_matrix"] == "pair" and last["status"] == "converged" and by_pair.notes == []
    assert min(last["pair_overlap"]) > 0.33 and len(last["pair_overlap"]) == len(last["superdiagonal"])
    assert max(np.diff(values)) < 0.045 and 26 <= len(values) <= 32            # 1.2 widths or less, and no more
    assert max(last["superdiagonal"][1:-1]) < 0.26                             # what the matrix of the stage reads

    by_stage = precalculation_of_harmonic_windows(ctx, integ, "stage", max_windows=28)
    last = by_stage.provenance["iterations"][-1]
    assert by_stage.provenance["overlap_matrix"] == "stage" and "pair_overlap" not in last
    assert last["status"] == "max_windows" and len(by_stage.states) == 28
    assert any("stopped in the vanish stage at the limit of 28 windows" in note for note in by_stage.notes)
    assert max(last["superdiagonal"][1:-1]) < 0.26                             # no window could have raised it
    with pytest.raises(ValueError, match="overlap_matrix is 'stage' or 'pair'"):
        precalculation_of_harmonic_windows(ctx, integ, "neighbours", max_windows=28)

    # the start and the windows that a schedule records are a start again, also where a candidate
    # step is no decimal (100 candidates: 1/99)
    thirds = precalculation_of_harmonic_windows(ctx, integ, "pair", max_windows=100, per_lambda=3.0,
                                                candidates=100, start=4)
    assert thirds.provenance["initial_lambda"]["vanish"] == [0.0, 0.333333, 0.666667, 1.0]
    assert initial_window_indices(thirds.provenance["initial_lambda"]["vanish"], 100) == [0, 33, 66, 99]
    again = initial_window_indices(thirds.windows()["vanish"], 100)
    assert again[0] == 0 and again[-1] == 99 and len(again) == len(thirds.states)


def test_a_leg_that_is_only_told_its_overlap_matrix_gets_the_threshold_of_that_matrix(water_ligand_system):
    """Review of the defaults of 2026-11-22. The complex leg reads the overlap of a pair alone
    with a threshold of 0.30; ``overlap_matrix: stage`` alone left it that threshold, which the
    elements of the matrix of a stage between close windows do not reach: from the default start
    of the complex leg, harmonic windows 30 widths per unit of lambda went to ``max_windows``
    (100; lowest element 0.083). A threshold that is not given is the one that belongs to the matrix its leg reads:
    0.18 for the stage, 0.30 for the pair."""
    from cufep.config.schema import AdaptiveConfig

    system, pos, box, ligand = water_ligand_system
    alch = make_alchemical_system(system, ligand)
    integ = mm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
    integ.setRandomNumberSeed(31)
    ctx = mm.Context(alch.system, integ, mm.Platform.getPlatformByName("CPU"))
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx.setPositions(pos)
    ctx.setVelocitiesToTemperature(300.0, 5)

    def precalculation(adaptive, max_windows, threshold=None):
        # the start this test measures the thresholds from, kept as it was: the default start of the complex leg
        # is the 44 values of the table of the path `staged` since 2026-12-17, which end at other window counts
        start = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
        return precalculation_of_harmonic_windows(
            ctx, integ, adaptive.matrix("complex"), max_windows=max_windows, start=start,
            threshold=adaptive.threshold("complex") if threshold is None else threshold)

    default, stage = AdaptiveConfig(), AdaptiveConfig(overlap_matrix="stage")
    assert (default.threshold("complex"), default.matrix("complex")) == (0.30, "pair")
    assert (stage.threshold("complex"), stage.matrix("complex")) == (0.18, "stage")
    assert (stage.threshold("solvent"), stage.matrix("solvent")) == (0.18, "stage")
    assert AdaptiveConfig(overlap_matrix="pair").threshold("solvent") == 0.30
    mixed = AdaptiveConfig(overlap_matrix={"complex": "stage", "solvent": "pair"})
    assert (mixed.threshold("complex"), mixed.threshold("solvent")) == (0.18, 0.30)
    # a threshold that is given is kept, whatever the matrix
    given = AdaptiveConfig(overlap_matrix="stage", overlap_threshold=0.1)
    assert (given.threshold("complex"), given.threshold("solvent")) == (0.1, 0.1)

    for adaptive, windows in ((default, 25), (stage, 22)):
        schedule = precalculation(adaptive, 100)
        last = schedule.provenance["iterations"][-1]
        assert last["status"] == "converged" and schedule.notes == [], adaptive.matrix("complex")
        assert abs(len(schedule.states) - windows) <= 3
    # what the review found: the threshold of the pair on the matrix of the stage does not end
    unreachable = precalculation(stage, 40, threshold=0.30)
    last = unreachable.provenance["iterations"][-1]
    assert last["status"] == "max_windows" and len(unreachable.states) == 40
    assert max(last["superdiagonal"][1:-1]) < 0.30


def test_precalculation_on_a_small_system(water_ligand_system):
    system, pos, box, ligand = water_ligand_system
    alch = make_alchemical_system(system, ligand)
    integ = mm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
    integ.setRandomNumberSeed(11)
    ctx = mm.Context(alch.system, integ, mm.Platform.getPlatformByName("CPU"))
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx.setPositions(pos)
    ctx.setVelocitiesToTemperature(300.0, 2)
    messages = []
    settings = AlsSettings(overlap_threshold=0.04, candidates=21, initial_windows={"discharge": 2, "vanish": 3},
                           window_ps=0.4, sample_interval_ps=0.02, walk_ps=0.02, max_windows=9)
    schedule, configs = adaptive_schedule(ctx, integ, ["discharge", "vanish"], 300.0, 2.0, settings, messages.append)
    assert schedule.mode == "adaptive" and schedule.stages == ["discharge", "vanish"]
    assert len(configs) == len(schedule.states) <= 9
    assert schedule.states[0] == AlchemicalState(1.0, 1.0, 1.0) and schedule.states[-1] == AlchemicalState(
        1.0, 0.0, 0.0
    )
    w = schedule.windows()
    assert w["discharge"][0] == 0.0 and w["discharge"][-1] == 1.0 and w["vanish"][0] == 0.0 and w["vanish"][-1] == 1.0
    assert all(abs(v * 20 - round(v * 20)) < 1e-9 for vals in w.values() for v in vals)       # on the candidate grid
    prov = schedule.provenance
    assert prov["overlap_threshold"] == 0.04 and prov["candidates"] == 21
    last = {}
    for rec in prov["iterations"]:
        assert len(rec["superdiagonal"]) == len(rec["lambda"]) - 1
        if rec["status"] == "inserted":
            assert len(rec["new_lambda"]) >= 1 and rec["section"][0] < rec["section"][1]
        last[rec["stage"]] = rec
    for stage, rec in last.items():
        assert rec["status"] in ("converged", "saturated", "max_windows")
        assert rec["lambda"] == w[stage]
        if rec["status"] == "converged":
            assert min(rec["superdiagonal"]) > 0.04
    for p, b, v in configs:
        assert np.all(np.isfinite(p)) and np.all(np.isfinite(v)) and b.shape == (3, 3)
    assert any("lambda schedule" in m for m in messages)


def test_precalculation_from_given_lambda_values(water_ligand_system):
    """The start of a stage given as lambda values: those windows are run first. The schedule
    never has fewer windows than its start; where the rule adds a window it spaces the windows
    of that bad section evenly again, so only values of the start outside such a section stay."""
    system, pos, box, ligand = water_ligand_system
    alch = make_alchemical_system(system, ligand)
    integ = mm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
    integ.setRandomNumberSeed(13)
    ctx = mm.Context(alch.system, integ, mm.Platform.getPlatformByName("CPU"))
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx.setPositions(pos)
    ctx.setVelocitiesToTemperature(300.0, 4)
    start = [0.0, 0.5, 0.8, 0.9, 1.0]
    settings = AlsSettings(overlap_threshold=0.04, candidates=21, initial_windows={"discharge": 2, "vanish": start},
                           window_ps=0.2, sample_interval_ps=0.02, walk_ps=0.02, max_windows=9)
    schedule, configs = adaptive_schedule(ctx, integ, ["discharge", "vanish"], 300.0, 2.0, settings, lambda m: None)
    prov = schedule.provenance
    assert prov["initial_windows"] == {"discharge": 2, "vanish": 5}
    assert prov["initial_lambda"] == {"discharge": [0.0, 1.0], "vanish": start}
    first = next(rec for rec in prov["iterations"] if rec["stage"] == "vanish")
    assert first["iteration"] == 1 and first["lambda"] == start
    final = schedule.windows()["vanish"]
    refined = [rec["section"] for rec in prov["iterations"] if rec["stage"] == "vanish" and rec["status"] == "inserted"]
    assert len(final) >= len(start)
    assert {v for v in start if not any(a < v < b for a, b in refined)} <= set(final)
    assert len(configs) == len(schedule.states) <= 9


def test_precalculation_with_the_windows_of_an_iteration_run_by_a_pool(water_ligand_system):
    """With a pool, all new windows of an iteration are handed over together."""
    system, pos, box, ligand = water_ligand_system
    alch = make_alchemical_system(system, ligand)

    def make(seed):
        integ = mm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
        integ.setRandomNumberSeed(seed)
        ctx = mm.Context(alch.system, integ, mm.Platform.getPlatformByName("CPU"))
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        ctx.setPositions(pos)
        ctx.setVelocitiesToTemperature(300.0, seed)
        return ctx, integ

    ctx, integ = make(21)
    helper = make(22)

    class Pool:
        calls: list = []

        def run(self, tasks):
            self.calls.append([t["state"] for t in tasks])
            assert all(t["equilibration_steps"] == 10 and t["n_samples"] == 10 for t in tasks)
            return [run_window(*helper, t) for t in tasks]

    pool = Pool()
    settings = AlsSettings(overlap_threshold=0.04, candidates=21, initial_windows={"discharge": 2, "vanish": 3},
                           window_ps=0.2, equilibration_ps=0.02, sample_interval_ps=0.02, walk_ps=0.02, max_windows=6)
    schedule, configs = adaptive_schedule(ctx, integ, ["discharge", "vanish"], 300.0, 2.0, settings, lambda m: None,
                                          pool=pool)
    assert len(pool.calls[0]) == 4                                      # 2 + 3 windows, one shared
    assert pool.calls[0][0] == AlchemicalState(1.0, 1.0, 1.0).to_dict()
    assert pool.calls[0][-1] == AlchemicalState(1.0, 0.0, 0.0).to_dict()
    assert sum(len(c) for c in pool.calls) == schedule.provenance["windows_simulated"]
    assert schedule.provenance["windows_run_concurrently"] is True and schedule.provenance["equilibration_ps"] == 0.02
    assert len(configs) == len(schedule.states) <= 6
    assert schedule.states[0] == AlchemicalState(1.0, 1.0, 1.0) and schedule.states[-1] == AlchemicalState(
        1.0, 0.0, 0.0
    )
    # started one from another, the windows of the first iteration are run by the pool too, one at a
    # time: every window is run where the workers and their water relocation moves are (review of
    # 723b12f: these windows ran in the Context of the leg, which makes no moves when a pool has them)
    pool.calls.clear()
    sequential = AlsSettings(overlap_threshold=0.04, candidates=21, initial_windows={"discharge": 2, "vanish": 3},
                             window_ps=0.2, equilibration_ps=0.02, sample_interval_ps=0.02, max_windows=6,
                             start_configurations="sequential")
    schedule, _configs = adaptive_schedule(*make(23), ["discharge", "vanish"], 300.0, 2.0, sequential,
                                           lambda m: None, pool=pool)
    assert [len(c) for c in pool.calls[:4]] == [1, 1, 1, 1]
    assert sum(len(c) for c in pool.calls) == schedule.provenance["windows_simulated"]


@pytest.mark.parametrize("start", ["walk", "sequential"])
def test_what_a_window_starts_from_does_not_depend_on_a_pool(water_ligand_system, start):
    """The windows that are chosen, their overlaps and the configuration each replica starts from
    are the same whether a pool runs the windows of an iteration or they run one after another
    in the Context of the leg.

    Until 2026-11-22 a leg without a pool started every window from the end of the one before
    it and a leg with a pool from a walk through the windows, so the number of workers a leg
    happened to get decided how its windows were started: in the full benchmark runs of e77a6c5
    4 of the 16 complex legs of TYK2 and 7 of the 17 of A2A had one worker.

    The pool of this test runs its tasks one after another in the Context of its leg, so both
    runs integrate the same steps with the same random numbers (CPU platform, one thread,
    deterministic forces), and the comparison is exact. The threshold makes the rule add windows
    in several iterations, so that windows of later iterations are compared too."""
    system, pos, box, ligand = water_ligand_system
    alch = make_alchemical_system(system, ligand)

    def make():
        integ = mm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
        integ.setRandomNumberSeed(31)
        ctx = mm.Context(alch.system, integ, mm.Platform.getPlatformByName("CPU"),
                         {"Threads": "1", "DeterministicForces": "true"})
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        ctx.setPositions(pos)
        ctx.setVelocitiesToTemperature(300.0, 32)
        return ctx, integ

    settings = AlsSettings(overlap_threshold=0.25, candidates=21, initial_windows={"discharge": 2, "vanish": 3},
                           window_ps=0.2, equilibration_ps=0.02, sample_interval_ps=0.02, walk_ps=0.02, max_windows=8,
                           start_configurations=start)
    alone = adaptive_schedule(*make(), ["discharge", "vanish"], 300.0, 2.0, settings, lambda m: None)

    leg = make()

    class Pool:
        def run(self, tasks):
            return [run_window(*leg, t) for t in tasks]

    pooled = adaptive_schedule(*leg, ["discharge", "vanish"], 300.0, 2.0, settings, lambda m: None, pool=Pool())

    (a, configs_a), (b, configs_b) = alone, pooled
    assert a.provenance["start_configurations"] == b.provenance["start_configurations"] == start
    assert a.provenance["windows_run_concurrently"] is False and b.provenance["windows_run_concurrently"] is True
    assert sum(rec["status"] == "inserted" for rec in a.provenance["iterations"]) >= 2
    assert a.windows() == b.windows()
    assert a.provenance["iterations"] == b.provenance["iterations"]
    assert len(configs_a) == len(configs_b) == len(a.states)
    for (pa, ba, va), (pb, bb, vb) in zip(configs_a, configs_b):
        assert np.array_equal(pa, pb) and np.array_equal(ba, bb) and np.array_equal(va, vb)
    if start == "sequential":
        # the record says whether windows ran at the same time, not whether there was a pool (review
        # of 2861b93: a leg that ran its windows one after another and added none, so that its pool
        # was never given a window, was recorded as having run them concurrently)
        capped = AlsSettings(overlap_threshold=0.25, candidates=21, initial_windows={"discharge": 2, "vanish": 3},
                             window_ps=0.2, equilibration_ps=0.02, sample_interval_ps=0.02, max_windows=4,
                             start_configurations="sequential")
        only, _configs = adaptive_schedule(*leg, ["discharge", "vanish"], 300.0, 2.0, capped, lambda m: None,
                                           pool=Pool())
        assert len(only.states) == 4 and only.provenance["windows_run_concurrently"] is False


def test_the_two_ways_of_starting_the_first_windows(water_ligand_system):
    """walk: every window of the first iteration starts from the configuration a walk through the
    windows left it. sequential: each starts from the last configuration of the window before it.
    Seen in what the windows are handed (the configuration a task starts from)."""
    import cufep.alchemy.schedule as module

    system, pos, box, ligand = water_ligand_system
    alch = make_alchemical_system(system, ligand)
    handed: dict[str, list] = {}

    def run(start):
        integ = mm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
        integ.setRandomNumberSeed(41)
        ctx = mm.Context(alch.system, integ, mm.Platform.getPlatformByName("CPU"),
                         {"Threads": "1", "DeterministicForces": "true"})
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        ctx.setPositions(pos)
        ctx.setVelocitiesToTemperature(300.0, 42)
        settings = AlsSettings(overlap_threshold=0.001, candidates=21, initial_windows={"vanish": 4}, window_ps=0.1,
                               sample_interval_ps=0.02, walk_ps=0.02, max_windows=4, start_configurations=start)
        original = module.run_window
        tasks, results = [], []

        def recording(context, integrator, task):
            tasks.append(np.array(task["config"][0]))
            results.append(original(context, integrator, task))
            return results[-1]

        module.run_window = recording
        try:
            adaptive_schedule(ctx, integ, ["vanish"], 300.0, 2.0, settings, lambda m: None)
        finally:
            module.run_window = original
        handed[start] = tasks
        return tasks, [np.array(r["config"][0]) for r in results]

    starts, ends = run("sequential")
    assert len(starts) == 4 and np.allclose(starts[0], pos, atol=1e-5)          # the first from where the leg is
    assert all(np.array_equal(starts[k], ends[k - 1]) for k in range(1, 4))     # the others from the one before
    starts, ends = run("walk")
    assert len(starts) == 4
    assert not any(np.array_equal(starts[k], ends[k - 1]) for k in range(1, 4))
    assert not any(np.array_equal(starts[k], starts[k - 1]) for k in range(1, 4))   # the walk moved on between them
    with pytest.raises(ValueError, match="start_configurations"):
        adaptive_schedule(None, None, ["vanish"], 300.0, 2.0, AlsSettings(start_configurations="chain"))


def test_given_windows_started_as_a_precalculation_start_as_its_first_iteration_does(water_ligand_system):
    """Given lambda windows whose replicas are started as a precalculation starts them (``cufep rbfe``,
    ``lambda_schedule.start_configurations: precalculation``) get what the first iteration of adaptive lambda
    scheduling gives the same windows: every window is handed the configuration the same walk left it (the same to
    the bit: CPU platform, one thread, deterministic forces, the same seeds), in the same state, and integrates as
    many steps, with or without a pool. So a calculation with given windows and one whose precalculation chose the
    same windows differ in nothing but who chose them.

    The configurations the windows end with are not compared between the two: the precalculation records energies
    between its MD steps and the given windows do not, and on some machines that changes the order of the sums of
    the forces, after which two MD runs differ in their last digits (the CI runner: the first version of this
    test compared them and failed there, while it passed in the image). They are compared with and without a
    pool, where the same steps are computed in the same order."""
    import cufep.alchemy.schedule as module
    from cufep.alchemy.schedule import precalculation_md_ps, precalculation_starts

    system, pos, box, ligand = water_ligand_system
    alch = make_alchemical_system(system, ligand)

    def make():
        integ = mm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
        integ.setRandomNumberSeed(51)
        ctx = mm.Context(alch.system, integ, mm.Platform.getPlatformByName("CPU"),
                         {"Threads": "1", "DeterministicForces": "true"})
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        ctx.setPositions(pos)
        ctx.setVelocitiesToTemperature(300.0, 52)
        return ctx, integ

    # a precalculation that adds no window: its four windows are those of its first iteration
    settings = AlsSettings(overlap_threshold=0.001, candidates=21, initial_windows={"vanish": 4}, window_ps=0.1,
                           equilibration_ps=0.04, sample_interval_ps=0.02, walk_ps=0.02, max_windows=4)
    original = module.run_window
    handed: list[dict] = []

    def recording(context, integrator, task, **moves):
        handed.append(task)
        return original(context, integrator, task, **moves)

    module.run_window = recording
    try:
        schedule, chosen = adaptive_schedule(*make(), ["vanish"], 300.0, 2.0, settings, lambda m: None)
        of_the_precalculation, handed[:] = list(handed), []
        given = precalculation_starts(*make(), list(schedule.states), 300.0, 2.0, settings)
        of_the_given = list(handed)
    finally:
        module.run_window = original
    assert len(schedule.states) == len(of_the_precalculation) == len(of_the_given) == 4

    def md_steps_of(task) -> int:
        return int(task["equilibration_steps"]) + int(task["n_samples"]) * int(task["steps_per_sample"])

    for a, b in zip(of_the_precalculation, of_the_given):
        assert a["state"] == b["state"]
        assert all(np.array_equal(x, y) for x, y in zip(a["config"], b["config"]))        # the same walk
        assert md_steps_of(a) == md_steps_of(b) == 70                                    # 0.04 + 0.1 ps at 2 fs
        assert b["stages"] == [] and b["n_samples"] == 0 and not b.get("minimize_steps")  # nothing recorded

    leg = make()

    class Pool:
        def run(self, tasks):
            return [run_window(*leg, t) for t in tasks]

    pooled = precalculation_starts(*leg, list(schedule.states), 300.0, 2.0, settings, pool=Pool())
    for (pa, ba, va), (pb, bb, vb) in zip(given, pooled):
        assert np.array_equal(pa, pb) and np.array_equal(ba, bb) and np.array_equal(va, vb)
    assert precalculation_md_ps(settings, 2.0) == pytest.approx({"walk_ps": 0.02, "window_md_ps": 0.14})


def test_decoupled_side_windows_start_from_md_at_the_decoupled_end_and_a_walk_back(water_ligand_system):
    """Item 2 of the plan of 2026-11-30 (issue #26), ``lambda_schedule.decoupled_end_start``: of four given windows
    started as a precalculation starts them, the last two start from the other end. The first two are handed what
    they are without the setting (the configuration of the walk, the whole MD of a window). Before any window runs,
    the last window runs the MD at the decoupled end from where the walk left it, in the Context of the leg: the
    equilibration the two windows give up (``pooled``), or the length that is given. The last window then starts at
    the end of that MD and the one before it from a walk back from there, and all four windows run at the same time,
    each with the MD left to it. The configurations come back in the order of the windows, the same with and without
    a pool; a pool runs one batch of windows of the length of a window of the precalculation, and is not given the
    windows unless their starts were made before it (with a pool the MD at the end would run while its workers
    wait: the measured 4k arm of 2026-12-01)."""
    import cufep.alchemy.schedule as module
    from cufep.alchemy.schedule import (
        decoupled_end_md_ps,
        precalculation_starts,
        schedule_from_windows,
        starts_from_both_ends,
    )

    system, pos, box, ligand = water_ligand_system
    alch = make_alchemical_system(system, ligand)

    def make():
        integ = mm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
        integ.setRandomNumberSeed(51)
        ctx = mm.Context(alch.system, integ, mm.Platform.getPlatformByName("CPU"),
                         {"Threads": "1", "DeterministicForces": "true"})
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        ctx.setPositions(pos)
        ctx.setVelocitiesToTemperature(300.0, 52)
        return ctx, integ

    # 0.04 ps of equilibration and 0.1 ps recorded at 2 fs: 20 and 50 steps; the walk 10 steps in each window
    settings = AlsSettings(candidates=21, window_ps=0.1, equilibration_ps=0.04, sample_interval_ps=0.02, walk_ps=0.02)
    states = list(schedule_from_windows(["vanish"], {"vanish": 4}, {"vanish": 4}).states)
    original = module.run_window
    handed: list[dict] = []
    ended: list[tuple] = []

    def recording(context, integrator, task, **moves):
        handed.append(task)
        ended.append(original(context, integrator, task, **moves)["config"])
        return {"energies": {}, "config": ended[-1]}

    def same(a, b) -> bool:
        return all(np.array_equal(x, y) for x, y in zip(a, b))

    module.run_window = recording
    try:
        plain = precalculation_starts(*make(), states, 300.0, 2.0, settings)
        of_the_plain, handed[:], ended[:] = list(handed), [], []
        pooled = precalculation_starts(*make(), states, 300.0, 2.0, settings,
                                       decoupled_end={"windows": 2, "end_md_ps": None})
        of_the_pooled, ends_of_the_pooled, handed[:] = list(handed), list(ended), []
        given = precalculation_starts(*make(), states, 300.0, 2.0, settings,
                                      decoupled_end={"windows": 2, "end_md_ps": 0.06})
        of_the_given = list(handed)
    finally:
        module.run_window = original
    assert [t["equilibration_steps"] for t in of_the_plain] == [70, 70, 70, 70]
    for tasks, end_steps, window_steps in ((of_the_pooled, 40, 50), (of_the_given, 30, 70)):
        end, head, branch = tasks[0], tasks[1:3], tasks[3:]
        # the windows before the decoupled side: as without the setting
        for a, b in zip(of_the_plain[:2], head):
            assert a["state"] == b["state"] and same(a["config"], b["config"]) and b["equilibration_steps"] == 70
        # the MD at the end: in the last window, from where the walk left it
        assert end["state"] == states[-1].to_dict() and same(end["config"], of_the_plain[-1]["config"])
        assert end["equilibration_steps"] == end_steps and end["n_samples"] == 0
        # the two decoupled-side windows, in their order, each with the MD left to it
        assert [t["state"] for t in branch] == [s.to_dict() for s in states[2:]]
        assert [t["equilibration_steps"] for t in branch] == [window_steps, window_steps]
        # neither starts from the walk that came from the coupled end
        assert not same(branch[0]["config"], of_the_plain[2]["config"])
        assert not same(branch[1]["config"], of_the_plain[3]["config"])
        assert not same(branch[0]["config"], branch[1]["config"])
    # what comes back: the configuration each window ended with, in the order of the windows (not the MD at the
    # end, which ran before them), and the last window is not where the walk from the coupled end took it
    assert len(plain) == len(pooled) == len(given) == 4
    assert all(same(a, b) for a, b in zip(pooled, ends_of_the_pooled[1:])) and not same(plain[3], pooled[3])
    # what the record says, as integrated
    assert decoupled_end_md_ps(settings, 2.0, 2, None) == pytest.approx(
        {"windows": 2, "end_md_ps": 0.08, "walk_back_ps": 0.02, "window_md_ps": 0.1})
    assert decoupled_end_md_ps(settings, 2.0, 2, 0.06) == pytest.approx(
        {"windows": 2, "end_md_ps": 0.06, "walk_back_ps": 0.02, "window_md_ps": 0.14})

    leg = make()

    class Pool:
        longest = []

        def run(self, tasks, window_timeout=3600.0):
            self.longest.append(window_timeout)
            return [run_window(*leg, t) for t in tasks]

    pooled_end = {"windows": 2, "end_md_ps": None}
    with pytest.raises(ValueError, match="before workers are taken"):
        precalculation_starts(*leg, states, 300.0, 2.0, settings, pool=Pool(), decoupled_end=pooled_end)
    leg = make()
    made = starts_from_both_ends(*leg, states, 300.0, 2.0, settings, pooled_end)
    assert made["windows"] == 2 and made["states"] == [s.to_dict() for s in states] and len(made["starts"]) == 4
    in_a_pool = precalculation_starts(*leg, states, 300.0, 2.0, settings, pool=Pool(), decoupled_end=made)
    for a, b in zip(pooled, in_a_pool):
        assert same(a, b)
    # one batch, whose longest window is one of the precalculation, also with a long MD at the end (made before it)
    assert Pool.longest == [3600.0]
    Pool.longest.clear()
    long_end = starts_from_both_ends(*leg, states, 300.0, 2.0, settings, {"windows": 2, "end_md_ps": 0.28})
    precalculation_starts(*leg, states, 300.0, 2.0, settings, pool=Pool(), decoupled_end=long_end)
    assert Pool.longest == [3600.0]
    with pytest.raises(ValueError, match="other windows"):
        precalculation_starts(*leg, states[1:], 300.0, 2.0, settings, pool=Pool(), decoupled_end=long_end)
    for n in (1, 5):
        with pytest.raises(ValueError, match="decoupled-side windows"):
            precalculation_starts(*make(), states, 300.0, 2.0, settings, decoupled_end={"windows": n,
                                                                                        "end_md_ps": None})


def test_the_windows_a_precalculation_starts_with_start_from_the_decoupled_end_as_given_windows_do(
        water_ligand_system):
    """``lambda_schedule.decoupled_end_start`` where adaptive lambda scheduling chooses the windows (the default
    mode; plan of 2026-11-30, item 2): of the four windows of the first iteration, the two on the decoupled side
    (electrostatics off, lambda_sterics at most 0.4 here: 0.35 and 0) start from MD at the decoupled end and a walk
    back, by the routine of given windows. The two before them are handed what they are without the setting. The
    MD at the end is in the last window from where the walk left it, records nothing and runs before the windows,
    in the Context of the leg. The two decoupled-side windows record their energies as every window of a
    precalculation does, after the
    equilibration left to them (none with ``pooled``, their own with a length that is given), and do not start
    from the walk that came from the coupled end. The record of the schedule says how many windows of the first
    iteration started so and with how much MD; without the setting it has no such key."""
    import cufep.alchemy.schedule as module

    system, pos, box, ligand = water_ligand_system
    alch = make_alchemical_system(system, ligand)

    def make():
        integ = mm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
        integ.setRandomNumberSeed(51)
        ctx = mm.Context(alch.system, integ, mm.Platform.getPlatformByName("CPU"),
                         {"Threads": "1", "DeterministicForces": "true"})
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        ctx.setPositions(pos)
        ctx.setVelocitiesToTemperature(300.0, 52)
        return ctx, integ

    # a precalculation that adds no window; 0.04 ps of equilibration and 0.1 ps recorded at 2 fs: 20 and 50 steps
    settings = AlsSettings(overlap_threshold=0.001, candidates=21, initial_windows={"vanish": 4}, window_ps=0.1,
                           equilibration_ps=0.04, sample_interval_ps=0.02, walk_ps=0.02, max_windows=4)
    original = module.run_window
    handed: list[dict] = []

    def recording(context, integrator, task, **moves):
        handed.append(task)
        return original(context, integrator, task, **moves)

    def same(a, b) -> bool:
        return all(np.array_equal(x, y) for x, y in zip(a, b))

    def run(**end):
        handed.clear()
        schedule, configs = adaptive_schedule(*make(), ["vanish"], 300.0, 2.0, settings, lambda m: None, **end)
        return schedule, configs, list(handed)

    module.run_window = recording
    try:
        plain, _configs, of_the_plain = run()
        pooled, configs, of_the_pooled = run(decoupled_end={"sterics_at_most": 0.4, "end_md_ps": None})
        given, _configs, of_the_given = run(decoupled_end={"sterics_at_most": 0.4, "end_md_ps": 0.06})
        with pytest.raises(ValueError, match="decoupled-side windows"):         # one window there: the end alone
            run(decoupled_end={"sterics_at_most": 0.1, "end_md_ps": None})
    finally:
        module.run_window = original
    with pytest.raises(ValueError, match="start_configurations: walk"):
        adaptive_schedule(None, None, ["vanish"], 300.0, 2.0, AlsSettings(start_configurations="sequential"),
                          decoupled_end={"sterics_at_most": 0.4, "end_md_ps": None})
    assert [s.lambda_sterics for s in plain.states] == pytest.approx([1.0, 0.65, 0.35, 0.0])
    assert plain.windows() == pooled.windows() == given.windows() and len(configs) == 4
    assert len(of_the_plain) == 4 and "decoupled_end_start" not in plain.provenance
    for tasks, end_steps, equilibration in ((of_the_pooled, 40, 0), (of_the_given, 30, 20)):
        end, head, branch = tasks[0], tasks[1:3], tasks[3:]
        assert len(tasks) == 5
        for a, b in zip(of_the_plain[:2], head):                                # as without the setting
            assert {k: v for k, v in a.items() if k != "config"} == {k: v for k, v in b.items() if k != "config"}
            assert same(a["config"], b["config"])
        assert end["state"] == of_the_plain[3]["state"] and same(end["config"], of_the_plain[3]["config"])
        assert (end["equilibration_steps"], end["n_samples"], end["stages"]) == (end_steps, 0, [])
        for a, b in zip(of_the_plain[2:], branch):
            # the window of the precalculation, its energies recorded, but for its start and its equilibration
            assert {k: v for k, v in a.items() if k not in ("config", "equilibration_steps")} == {
                k: v for k, v in b.items() if k not in ("config", "equilibration_steps")}
            assert (a["equilibration_steps"], b["equilibration_steps"]) == (20, equilibration)
            assert b["stages"] == ["vanish"] and b["n_samples"] == 5
            assert not same(a["config"], b["config"])
        assert not same(branch[0]["config"], branch[1]["config"])
    assert pooled.provenance["decoupled_end_start"] == pytest.approx({
        "sterics_at_most": 0.4, "windows": 2, "end_md_ps": 0.08, "walk_back_ps": 0.02, "window_md_ps": 0.1,
        "windows_of": "the first iteration of the precalculation"})
    assert given.provenance["decoupled_end_start"]["end_md_ps"] == pytest.approx(0.06)
    assert given.provenance["decoupled_end_start"]["window_md_ps"] == pytest.approx(0.14)


def test_the_starts_from_the_decoupled_end_are_made_for_the_windows_the_precalculation_starts_with():
    """Review of bbad9a1: the starts from the decoupled end of the windows of the first iteration of a precalculation
    are made before the precalculation runs, for the states :func:`first_iteration_states` gives
    (:func:`cufep.engine.leg.adaptive_windows`); the precalculation refuses starts made for other states. Those states
    are the ones it runs in its first iteration: the three stages of the complex leg, the default start (30 windows)
    and a start given as values, without REST2 and with it (the scale of each window from its place along the
    leg)."""
    import cufep.alchemy.schedule as module
    from cufep.alchemy.schedule import first_iteration_states
    from cufep.config.schema import InitialWindows
    from cufep.engine.protocol import stage_parameter

    stages = ["restrain", "discharge", "vanish"]
    system = mm.System()
    system.addParticle(1.0)
    force = mm.CustomExternalForce("0")                 # a System with the parameters of the three stages
    for name in stages:
        force.addGlobalParameter(stage_parameter(name), 1.0)
    force.addParticle(0, [])
    system.addForce(force)
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    context.setPositions([[0.0, 0.0, 0.0]])

    class Seen(Exception):
        pass

    def seen(context, integrator, states, *rest):
        raise Seen([state.to_dict() for state in states])

    original, module.made_from_both_ends = module.made_from_both_ends, seen
    try:
        for initial in (InitialWindows().for_leg("complex"),
                        {"restrain": 3, "discharge": [0.0, 0.3, 1.0], "vanish": [0.0, 0.5, 0.8, 0.9, 1.0]}):
            for scale in (1.0, 2.0):
                settings = AlsSettings(initial_windows=initial, rest2_scale=scale)
                with pytest.raises(Seen) as ran:
                    adaptive_schedule(context, None, stages, 300.0, 2.0, settings, lambda m: None,
                                      decoupled_end={"sterics_at_most": 0.25, "end_md_ps": None})
                made = [state.to_dict() for state in first_iteration_states(stages, initial, 101, scale)]
                assert ran.value.args[0] == made
                assert len(made) == (69 if initial == InitialWindows().for_leg("complex") else 9)
    finally:
        module.made_from_both_ends = original


def test_windows_are_placed_by_thermodynamic_length_with_their_number_and_their_md_kept(water_ligand_system):
    """Item 3 of the plan of 2026-11-30 (issue #26), ``lambda_schedule.mode: thermodynamic_length``: five given
    windows of a stage. The first placement walks through them as a precalculation does and each runs half the MD
    of a window of the precalculation, recording the energies at the candidates. The schedule has five windows
    again, the two ends where they were and the three between at equal steps of the length those energies give
    (recomputed here from what the windows returned). In the second placement every window runs the other half at
    its new value, from the last configuration of the nearest window of the first one. A window gets the MD a
    given window started as a precalculation gets; with and without a pool the windows are the same."""
    import cufep.alchemy.schedule as module
    from cufep.alchemy.schedule import length_schedule, placement_steps, precalculation_md_ps
    from cufep.alchemy.thermodynamic_length import equal_length_values, gradient_sd

    system, pos, box, ligand = water_ligand_system
    alch = make_alchemical_system(system, ligand)

    def make():
        integ = mm.LangevinMiddleIntegrator(300.0, 1.0, 0.002)
        integ.setRandomNumberSeed(51)
        ctx = mm.Context(alch.system, integ, mm.Platform.getPlatformByName("CPU"),
                         {"Threads": "1", "DeterministicForces": "true"})
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        ctx.setPositions(pos)
        ctx.setVelocitiesToTemperature(300.0, 52)
        return ctx, integ

    # halves of 0.04 ps of equilibration and 0.2 ps recorded at 2 fs: 10 steps, then 5 samples 10 steps apart
    settings = AlsSettings(candidates=21, window_ps=0.2, equilibration_ps=0.04, sample_interval_ps=0.02, walk_ps=0.02)
    assert placement_steps(settings, 2.0) == (10, 5, 10)
    first = {"vanish": [0.0, 0.25, 0.5, 0.75, 1.0]}
    original = module.run_window
    handed, returned = [], []

    def recording(context, integrator, task, **moves):
        handed.append(task)
        returned.append(original(context, integrator, task, **moves))
        return returned[-1]

    module.run_window = recording
    try:
        schedule, configs = length_schedule(*make(), ["vanish"], 300.0, 2.0, settings, first, lambda m: None)
    finally:
        module.run_window = original
    one, two = handed[:5], handed[5:]
    assert len(handed) == 10 and len(configs) == len(schedule.states) == 5
    # the first placement: the given windows, with the energies of the stage at the 21 candidates
    assert [t["state"]["lambda_sterics"] for t in one] == pytest.approx([1.0, 0.75, 0.5, 0.25, 0.0])
    assert all(t["stages"] == ["vanish"] and (t["equilibration_steps"], t["n_samples"], t["steps_per_sample"])
               == (10, 5, 10) for t in one)
    assert all(r["energies"]["vanish"].shape == (5, 21) for r in returned[:5])
    # the windows: as many, the ends where they were, the others where the rule puts them
    sds = [gradient_sd(r["energies"]["vanish"], index, 0.05) for r, index in zip(returned[:5], (0, 5, 10, 15, 20))]
    placed = equal_length_values(first["vanish"], sds, 5)
    assert schedule.windows() == {"vanish": placed} and (placed[0], placed[-1]) == (0.0, 1.0)
    assert schedule.mode == "thermodynamic_length"
    # no window is added: the windows of the schedule are numbered as they are placed
    assert schedule.state_ids == list(range(5))
    made = schedule.provenance
    assert made["first_lambda"] == {"vanish": first["vanish"]} and made["samples_of_the_first_placement"] == 5
    assert made["gradient_sd_kT"]["vanish"] == pytest.approx(sds, abs=1e-4)
    assert made["placement_md_ps_integrated"] == pytest.approx(0.12)
    # the second placement: each window at its new value, the other half of the MD, nothing recorded, from the
    # window of the first placement that is nearest to it
    assert [1.0 - t["state"]["lambda_sterics"] for t in two] == pytest.approx(placed)
    assert all((t["equilibration_steps"], t["n_samples"], t["stages"]) == (60, 0, []) for t in two)
    for t, value in zip(two, placed):
        nearest = min(range(5), key=lambda k, value=value: (abs(first["vanish"][k] - value), k))
        assert all(np.array_equal(x, y) for x, y in zip(t["config"], returned[nearest]["config"]))
    # a window gets the MD of a given window that starts as a precalculation starts it
    whole = precalculation_md_ps(settings, 2.0)["window_md_ps"]
    assert 2 * made["placement_md_ps_integrated"] == pytest.approx(whole) == pytest.approx(0.24)

    leg = make()

    class Pool:
        def run(self, tasks):
            return [run_window(*leg, t) for t in tasks]

    pooled, pooled_configs = length_schedule(*leg, ["vanish"], 300.0, 2.0, settings, first, lambda m: None,
                                             pool=Pool())
    assert pooled.windows() == schedule.windows()
    for a, b in zip(configs, pooled_configs):
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert pooled.provenance["windows_run_concurrently"] and not made["windows_run_concurrently"]
    with pytest.raises(ValueError, match="not one of the 21 candidate lambda values"):
        length_schedule(*make(), ["vanish"], 300.0, 2.0, settings, {"vanish": [0.0, 0.33, 1.0]}, lambda m: None)


def test_a_schedule_is_accepted_only_for_its_own_leg(tmp_path):
    """Review of PR 1: a complex leg took the frozen schedule of a solvent leg and lost its restrain stage."""
    from dataclasses import replace

    from cufep.workflow import WorkflowError, _schedule_of_this_leg

    complex_stages, solvent_stages = ["restrain", "discharge", "vanish"], ["discharge", "vanish"]
    of_complex = fixed_schedule(complex_stages, {"restrain": 2, "discharge": 2, "vanish": 3}, rest2_scale=1.5)
    of_solvent = fixed_schedule(solvent_stages, {"discharge": 2, "vanish": 3})
    of_complex.check_leg("complex", complex_stages)
    of_solvent.check_leg("solvent", solvent_stages)
    with pytest.raises(ValueError, match="its stages are discharge, vanish; the complex leg has restrain"):
        of_solvent.check_leg("complex", complex_stages)
    with pytest.raises(ValueError, match="its stages are restrain"):
        of_complex.check_leg("solvent", solvent_stages)

    # the right stage names do not help if the states are not the ends of the leg
    restrained_from_the_start = replace(
        of_complex, states=[replace(st, lambda_restraints=1.0) for st in of_complex.states]
    )
    with pytest.raises(ValueError, match="its first state .lambda_restraints 1,.* is not the first end of the complex"):
        restrained_from_the_start.check_leg("complex", complex_stages)
    cut_short = replace(of_complex, states=of_complex.states[:-1], state_ids=of_complex.state_ids[:-1])
    with pytest.raises(ValueError, match="its last state .* is not the last end"):
        cut_short.check_leg("complex", complex_stages)

    # files: the leg a schedule was saved for is kept, and the workflow names the file it refuses
    solvent_file, complex_file = tmp_path / "solvent.yaml", tmp_path / "complex.yaml"
    of_solvent.save(solvent_file, leg="solvent", ligand="lig", repeat=0)
    of_complex.save(complex_file, leg="complex", ligand="lig", repeat=0)
    assert Schedule.load(solvent_file).leg == "solvent"
    assert len(_schedule_of_this_leg(complex_file, "complex", complex_stages).states) == len(of_complex.states)
    with pytest.raises(
        WorkflowError, match="solvent.yaml cannot be used for the complex leg: it was written for the solvent leg"
    ):
        _schedule_of_this_leg(solvent_file, "complex", complex_stages)
    of_solvent.save(solvent_file)                                       # a file that does not name its leg
    with pytest.raises(WorkflowError, match="cannot be used for the complex leg: its stages are discharge, vanish"):
        _schedule_of_this_leg(solvent_file, "complex", complex_stages)

