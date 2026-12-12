"""The path of a leg: the reference table, the states at (stage, lambda), the schedule of a path."""
import numpy as np
import pytest

from cufep.alchemy.paths import BOUND_ROWS, FREE_ROWS, LegPath, bound_table, free_table
from cufep.alchemy.schedule import Schedule, schedule_from_table, schedule_from_windows
from cufep.sampling.states import AlchemicalState, stage_state, validate_states

STAGED = LegPath("complex", "staged")


def _vector(state) -> np.ndarray:
    c = state.coefficients()
    return np.array([c["lambda_electrostatics"], c["lambda_sterics"], c["lambda_restraint_dihedrals"],
                     c["lambda_restraints"], c["lambda_torsions"]])


# ----------------------------------------------------------------------------- the table
def test_the_reference_table_is_table_s1():
    bound, free = bound_table(), free_table()
    assert bound.shape == (64, 4) == (BOUND_ROWS, 4) and free.shape == (48, 3) == (FREE_ROWS, 3)
    # the two rows issue #34 quotes (windows 31 and 32, counted from 0): Coul, vdW, angle/bond, dihedral
    assert list(bound[31]) == [1.0, 0.2923, 0.0, 1.0] and list(bound[32]) == [1.0, 0.3164, 0.0100, 1.0]
    assert list(bound[0]) == [0.0, 0.0, 0.0, 0.0] and list(bound[-1]) == [1.0, 1.0, 1.0, 1.0]
    assert list(bound[20]) == [1.0, 0.0, 0.0, 0.1848] and list(bound[21]) == [1.0, 0.0436, 0.0, 0.2154]
    assert list(free[23]) == [1.0, 0.0, 23 / 47] and list(free[24])[:2] == [1.0, 0.0687]
    assert list(free[0]) == [0.0, 0.0, 0.0] and list(free[-1]) == [1.0, 1.0, 1.0]
    for table in (bound, free):
        # nothing goes back, and the charges are gone before the Lennard-Jones interactions are scaled
        assert np.all(np.diff(table, axis=0) >= 0.0)
        assert np.all(table[table[:, 1] > 0.0, 0] == 1.0)
        # every row differs from the one before in the charges or the Lennard-Jones interactions
        assert np.all(np.diff(table[:, 0] + table[:, 1]) > 0.0)
    # the dihedrals are on before the distance and the angles start
    assert np.all(bound[bound[:, 2] > 0.0, 3] == 1.0)


def test_the_windows_of_a_staged_leg_are_the_rows_of_the_table():
    schedule = schedule_from_table(STAGED)
    table = bound_table()
    assert schedule.stages == ["discharge", "vanish"] and len(schedule.states) == 64
    assert schedule.stage_of_state == [0] * 21 + [1] * 43
    for row, state in zip(table, schedule.states, strict=True):
        # the columns Coul and vdW are what is removed; a state has what is left
        assert _vector(state) == pytest.approx([1.0 - row[0], 1.0 - row[1], row[3], row[2], 1.0], abs=1e-12)
    # the rows of the issue in the coefficients of cuFEP: (q, v, dihedrals, distance and angles)
    assert _vector(schedule.states[31])[:4] == pytest.approx([0.0, 0.7077, 1.0, 0.0])
    assert _vector(schedule.states[32])[:4] == pytest.approx([0.0, 0.6836, 1.0, 0.0100])
    # the ends are the ends of the complex leg as it always was
    assert schedule.states[0] == AlchemicalState(0.0, 1.0, 1.0) == stage_state("restrain", 0.0)
    assert schedule.states[-1] == AlchemicalState(1.0, 0.0, 0.0) == stage_state("vanish", 1.0)
    validate_states(schedule.states)
    assert schedule.path == {"leg": "complex", "restraint_schedule": "staged", "torsion_softening": "off",
                             "version": 1}


def test_the_windows_of_the_solvent_leg_are_the_rows_of_the_free_table():
    schedule = schedule_from_table(LegPath("solvent", "staged", "rotatable"))
    table = free_table()
    assert schedule.stages == ["discharge", "vanish"] and len(schedule.states) == 48
    for row, state in zip(table, schedule.states, strict=True):
        assert _vector(state) == pytest.approx([1.0 - row[0], 1.0 - row[1], 1.0, 1.0, 1.0 - row[2]], abs=1e-12)
    # without softened torsions the solvent leg is on the path of the first versions, whatever the restraint does
    plain = schedule_from_table(LegPath("solvent", "staged"))
    assert plain.path is None and "path" not in plain.to_dict()
    assert all(s == stage_state("discharge" if k == 0 else "vanish", lam)
               for s, k, lam in zip(plain.states, plain.stage_of_state, plain.stage_lambda, strict=True))


@pytest.mark.parametrize("path, rows", [(LegPath("complex", "staged", "rotatable"), 64),
                                        (LegPath("complex", "synchronous", "rotatable"), 64),
                                        (LegPath("solvent", "sequential", "rotatable"), 48),
                                        (LegPath("complex", "sequential", "rotatable"), 69)])
def test_softened_torsions_go_linearly_with_the_rows_of_the_table(path, rows):
    schedule = schedule_from_table(path)
    assert len(schedule.states) == rows == path.rows
    left = [s.lambda_torsions for s in schedule.states]
    assert left == pytest.approx([1.0 - i / (rows - 1) for i in range(rows)], abs=1e-12)
    if path.restraint_schedule == "synchronous":
        # the whole restraint comes on with the progress of the leg
        assert [s.lambda_restraints for s in schedule.states] == pytest.approx([1.0 - a for a in left], abs=1e-12)
        assert all(s.lambda_restraint_dihedrals is None for s in schedule.states)
    if path.restraint_schedule == "sequential" and path.leg == "complex":
        # the restraint first, in six rows, then the charges and the Lennard-Jones interactions of the table
        assert schedule.stages == ["restrain", "discharge", "vanish"]
        assert [s.lambda_restraints for s in schedule.states[:6]] == pytest.approx([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        table = bound_table()
        for row, state in zip(table, schedule.states[5:], strict=True):
            assert _vector(state)[:4] == pytest.approx([1.0 - row[0], 1.0 - row[1], 1.0, 1.0], abs=1e-12)


def test_a_window_between_two_rows_is_linear_in_the_progress_and_moves_no_other_window():
    path = LegPath("complex", "staged", "rotatable")
    rows = schedule_from_table(path)
    windows = path.reference_windows()
    for stage, first in (("discharge", 0), ("vanish", 20)):
        knots = windows[stage]
        for j in (0, 5, 11, 12, len(knots) - 2):
            lam = 0.5 * (knots[j] + knots[j + 1])
            middle = path.state(stage, lam)
            mean = 0.5 * (_vector(rows.states[first + j]) + _vector(rows.states[first + j + 1]))
            assert _vector(middle) == pytest.approx(mean, abs=1e-12)
            assert path.progress(stage, lam) == pytest.approx((first + j + 0.5) / 63)
    # a schedule with one more window in the vanish stage: every other state is the one of the table
    more = {name: list(values) for name, values in windows.items()}
    more["vanish"].insert(13, 0.5 * (windows["vanish"][12] + windows["vanish"][13]))
    longer = schedule_from_windows(list(path.stages), more, more, path=path)
    assert len(longer.states) == 65
    assert longer.states[:33] == rows.states[:33] and longer.states[34:] == rows.states[33:]


@pytest.mark.parametrize("leg, stages", [("complex", ["restrain", "discharge", "vanish"]),
                                         ("solvent", ["discharge", "vanish"])])
def test_the_path_of_the_first_versions_gives_the_states_of_before(leg, stages):
    path = LegPath(leg)
    assert path.is_first_path and list(path.stages) == stages
    for stage in stages:
        for lam in (0.0, 0.13, 0.5, 1.0):
            for scale in (1.0, 1.5):
                assert path.state(stage, lam, scale) == stage_state(stage, lam, stages, scale)
    windows = {"restrain": 4, "discharge": 5, "vanish": [0.0, 0.3, 0.7, 1.0]}
    recommended = {"restrain": 6, "discharge": 11, "vanish": 15}
    with_path = schedule_from_windows(stages, windows, recommended, 1.5, path=path)
    assert with_path.to_dict() == schedule_from_windows(stages, windows, recommended, 1.5).to_dict()
    assert with_path.path is None and "path" not in with_path.to_dict()


def test_rest2_on_a_staged_leg_is_off_at_both_ends_and_highest_where_the_stages_meet():
    schedule = schedule_from_table(STAGED, rest2_scale=1.5)
    scales = [s.rest2_scale for s in schedule.states]
    assert scales[0] == 1.0 == scales[-1] and max(scales) == pytest.approx(1.5) == scales[20]
    validate_states(schedule.states)
    # the other coefficients are those without REST2
    plain = schedule_from_table(STAGED)
    assert [_vector(s) for s in schedule.states] == [pytest.approx(_vector(s)) for s in plain.states]


def test_a_schedule_is_of_one_path(tmp_path):
    softened = LegPath("complex", "staged", "rotatable")
    schedule = schedule_from_table(softened, rest2_scale=1.5)
    schedule.save(tmp_path / "schedule.yaml", leg="complex")
    again = Schedule.load(tmp_path / "schedule.yaml")
    assert again.states == schedule.states and again.path == softened.to_dict() and again.leg == "complex"
    assert LegPath.from_dict(again.path) == softened
    again.check_leg("complex", list(softened.stages), softened)
    # run with another path, the states between the ends would be those of the wrong Hamiltonian
    for other in (None, LegPath("complex"), STAGED, LegPath("complex", "synchronous", "rotatable")):
        with pytest.raises(ValueError, match="another path"):
            again.check_leg("complex", ["discharge", "vanish"] if other is None else list(other.stages), other)
    # a schedule of the first versions names no path and is refused for a leg on another one
    first = schedule_from_windows(["restrain", "discharge", "vanish"], {"restrain": 3, "discharge": 3, "vanish": 3},
                                  {"restrain": 6, "discharge": 11, "vanish": 15})
    first.check_leg("complex", ["restrain", "discharge", "vanish"])
    first.check_leg("complex", ["restrain", "discharge", "vanish"], LegPath("complex"))
    with pytest.raises(ValueError, match="another path"):
        first.check_leg("complex", list(STAGED.stages), STAGED)
    # the ends are compared in every coefficient: torsions left softened at the physical end are not an end
    bad = schedule_from_table(softened)
    bad.states[0] = AlchemicalState(0.0, 1.0, 1.0, lambda_torsions=0.9)
    with pytest.raises(ValueError, match="first state"):
        bad.check_leg("complex", list(softened.stages), softened)
    with pytest.raises(ValueError, match="version"):
        LegPath.from_dict({**softened.to_dict(), "version": 0})


def test_names_that_are_no_path_are_refused():
    with pytest.raises(ValueError, match="restraint_schedule"):
        LegPath("complex", "parallel")
    with pytest.raises(ValueError, match="torsion_softening"):
        LegPath("complex", "staged", "all")
    with pytest.raises(ValueError, match="complex or of the solvent"):
        LegPath("apo")
    with pytest.raises(ValueError, match="not a stage of this path"):
        STAGED.state("restrain", 0.5)
    with pytest.raises(ValueError, match="not those of the path"):
        schedule_from_windows(["restrain", "discharge", "vanish"], {"restrain": 3, "discharge": 3, "vanish": 3},
                              {"restrain": 6, "discharge": 11, "vanish": 15}, path=STAGED)
