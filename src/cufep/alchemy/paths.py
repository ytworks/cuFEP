"""The path of a leg: how the coefficients of its states depend on the stage and its lambda.

A state of the absolute calculation has the coefficients q and v (what is left of the charges and of
the Lennard-Jones interactions of the ligand with its surroundings), the two coefficients of the
Boresch restraint (the three dihedral terms; the distance with the two angles) and a, what is left
of the softened proper torsions inside the ligand. A path says how they change together between the
physical end of a leg (ligand fully interacting, no restraint) and its decoupled end.

Two settings choose the path (issue #34):

``restraint_schedule``
    * ``sequential``: the restraint comes on first, in a stage of its own (restrain), then the charges
      go (discharge), then the Lennard-Jones interactions (vanish). The path of every run before paths
      existed.
    * ``staged``: no stage of its own for the restraint. Its dihedral terms come on while the charges
      and the first part of the Lennard-Jones interactions go, its distance while the rest of the
      Lennard-Jones interactions go: the 64 rows of the bound leg of Table S1 of Wu, König, Boresch and
      Cossins (J. Chem. Theory Comput. 2025, 21, 8330, Supporting Information), the column dihedral for
      the dihedral terms and the column angle/bond for the distance. The two angles take the column
      dihedral (cuFEP's own, the owner's decision of 2026-12-17, issue #37): a dihedral is not defined
      where an angle of its four points is 0 or 180 degrees, and with the angles free its force diverged
      there (the faults of the plugin: a replica with an angle 2 to 23 degrees from a straight line in
      states 13 to 24, spikes/m70_replay_failures.py). With the angles on, OpenFE's rule for the anchors
      (10 kT from 0 and 180 degrees by the force constant of the angle) holds by the coefficient of the
      state from row 10 on the side of 0 degrees and from row 17 on the side of 180 degrees for the
      anchors of ejm_54 (reference angles 112.5 degrees, the force constants of
      ``restraints.force_constants: openfe``); the rows differ with the reference angles. The first
      version of the path (version 1) switched the angles on with the distance.
    * ``synchronous``: the whole restraint comes on linearly along the leg, while the ligand goes.

``torsion_softening``
    * ``off``: a = 1 in every state.
    * ``rotatable``: a = 1 - t in both legs, with t the progress of the leg (below).

The reference table of a leg, and the progress t
    Every path has a reference table: rows from the physical end to the decoupled end, each a lambda
    of one stage. Row i of N has the progress t = i / (N - 1). The solvent leg has the 48 rows of the
    free leg of Table S1; the complex leg the 64 rows of its bound leg (``staged``, ``synchronous``),
    or, with ``sequential``, six evenly spaced rows of the restrain stage followed by those 64 rows
    (cuFEP's own: the table has no stage for the restraint). The columns Coul and vdW of the table are
    what is removed, so q and v are one minus them, and they are the lambda of the stages discharge
    and vanish as cuFEP has them.

    Between two rows every coefficient is linear in t. Within a stage that is the same as linear in
    the lambda of the stage, so a state is given by (stage, lambda) as everywhere else in cuFEP: a
    window put between two rows leaves the states of all other windows as they are, and the windows
    need not be the rows.

    The table keeps the rule that the charges are gone before the Lennard-Jones interactions are
    scaled (q = 0 wherever v < 1).

What the Supporting Information does not say (the main text was not at hand): the length of a window,
how the restraint atoms are chosen, and how REST2 would go with the table; the REST2 scale along a leg
is cuFEP's rule for the stages of the leg, as for every other path.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from cufep.engine.protocol import rest2_scale_along_leg
from cufep.sampling.states import STAGES_COMPLEX, STAGES_SOLVENT, AlchemicalState, stage_state

RESTRAINT_SCHEDULES = ("sequential", "staged", "synchronous")
TORSION_SOFTENING = ("off", "rotatable")
#: the version of the rule of each path of a complex leg, raised when that rule changes, so that samples of the path
#: as it was are not continued; every other path has version 1. ``staged`` 2: the angles of the restraint come on
#: with its dihedrals (issue #37; version 1 switched them on with the distance)
PATH_VERSIONS = {"staged": 2}

# ---------------------------------------------------------------------------- Table S1 of Wu et al. 2025
# Bound leg ("RXRX Bound"), 64 rows. Coul: rows 0 to 20 in steps of 0.05, then 1.
_BOUND_COUL = tuple(round(0.05 * i, 2) for i in range(21))
#: vdW, rows 20 to 63 (0 before)
_BOUND_VDW = (
    0.0000, 0.0436, 0.0753, 0.1037, 0.1298, 0.1542, 0.1776, 0.2003, 0.2229, 0.2457, 0.2687, 0.2923,
    0.3164, 0.3412, 0.3664, 0.3922, 0.4182, 0.4445, 0.4707, 0.4968, 0.5225, 0.5475, 0.5717, 0.5950,
    0.6170, 0.6377, 0.6570, 0.6748, 0.6910, 0.7058, 0.7191, 0.7313, 0.7425, 0.7530, 0.7634, 0.7740,
    0.7857, 0.7990, 0.8149, 0.8345, 0.8587, 0.8890, 0.9268, 1.0000)
#: the column "dihdedral" (the three dihedral terms of the restraint), rows 0 to 31 (1 after)
_BOUND_DIHEDRAL = (
    0.0000, 0.0100, 0.0117, 0.0136, 0.0158, 0.0185, 0.0215, 0.0251, 0.0293, 0.0341, 0.0398, 0.0464,
    0.0541, 0.0631, 0.0736, 0.0858, 0.1000, 0.1166, 0.1359, 0.1585, 0.1848, 0.2154, 0.2512, 0.2929,
    0.3415, 0.3981, 0.4642, 0.5412, 0.6310, 0.7356, 0.8577, 1.0000)
#: the column "angle/bond", rows 32 to 63 (0 before): the distance of the restraint (the two angles take the column
#: "dihedral" since issue #37, the module docstring)
_BOUND_DISTANCE_ANGLES = (
    0.0100, 0.0116, 0.0135, 0.0156, 0.0181, 0.0210, 0.0244, 0.0283, 0.0328, 0.0381, 0.0442, 0.0512,
    0.0595, 0.0690, 0.0800, 0.0928, 0.1077, 0.1250, 0.1450, 0.1682, 0.1951, 0.2264, 0.2626, 0.3047,
    0.3535, 0.4101, 0.4758, 0.5520, 0.6404, 0.7430, 0.8620, 1.0000)
# Free leg ("RXRX Free"), 48 rows. Coul: rows 0 to 23 as printed (i / 23 to four decimals), then 1.
_FREE_COUL = (
    0.0000, 0.0435, 0.0870, 0.1304, 0.1739, 0.2174, 0.2609, 0.3043, 0.3478, 0.3913, 0.4348, 0.4783,
    0.5217, 0.5652, 0.6087, 0.6522, 0.6957, 0.7391, 0.7826, 0.8261, 0.8696, 0.9130, 0.9565, 1.0000)
#: vdW, rows 23 to 47 (0 before). The column "Torsion" of the free leg is i / 47, the progress t.
_FREE_VDW = (
    0.0000, 0.0687, 0.1200, 0.1642, 0.2053, 0.2459, 0.2877, 0.3314, 0.3772, 0.4245, 0.4724, 0.5198,
    0.5653, 0.6076, 0.6458, 0.6791, 0.7074, 0.7310, 0.7513, 0.7704, 0.7919, 0.8201, 0.8613, 0.9231,
    1.0000)
#: the rows of the restrain stage in the reference table of a sequential complex leg (cuFEP's own)
_RESTRAIN_ROWS = tuple(round(0.2 * i, 1) for i in range(6))

BOUND_ROWS = len(_BOUND_COUL) + len(_BOUND_VDW) - 1          # 64
FREE_ROWS = len(_FREE_COUL) + len(_FREE_VDW) - 1             # 48


def bound_table() -> np.ndarray:
    """The 64 rows of the bound leg of Table S1 as printed: Coul, vdW, angle/bond, dihedral."""
    n_coul, rows = len(_BOUND_COUL), np.zeros((BOUND_ROWS, 4))
    rows[:n_coul, 0], rows[n_coul:, 0] = _BOUND_COUL, 1.0
    rows[n_coul - 1:, 1] = _BOUND_VDW
    rows[BOUND_ROWS - len(_BOUND_DISTANCE_ANGLES):, 2] = _BOUND_DISTANCE_ANGLES
    rows[:len(_BOUND_DIHEDRAL), 3], rows[len(_BOUND_DIHEDRAL):, 3] = _BOUND_DIHEDRAL, 1.0
    return rows


def free_table() -> np.ndarray:
    """The 48 rows of the free leg of Table S1: Coul and vdW as printed, Torsion as i / 47."""
    n_coul, rows = len(_FREE_COUL), np.zeros((FREE_ROWS, 3))
    rows[:n_coul, 0], rows[n_coul:, 0] = _FREE_COUL, 1.0
    rows[n_coul - 1:, 1] = _FREE_VDW
    rows[:, 2] = np.arange(FREE_ROWS) / (FREE_ROWS - 1)
    return rows


@dataclass(frozen=True)
class LegPath:
    """The path of one leg (module docstring)."""

    leg: str
    restraint_schedule: str = "sequential"
    torsion_softening: str = "off"

    def __post_init__(self) -> None:
        if self.leg not in ("complex", "solvent"):
            raise ValueError(f"a path is of the complex or of the solvent leg, not of '{self.leg}'")
        if self.restraint_schedule not in RESTRAINT_SCHEDULES:
            raise ValueError(f"restraint_schedule is one of {', '.join(RESTRAINT_SCHEDULES)}, "
                             f"not '{self.restraint_schedule}'")
        if self.torsion_softening not in TORSION_SOFTENING:
            raise ValueError(f"torsion_softening is one of {', '.join(TORSION_SOFTENING)}, "
                             f"not '{self.torsion_softening}'")
        if self.leg == "solvent":
            # the solvent leg has no restraint: its path is the same whatever the restraint does in the complex
            # leg, and it is written one way
            object.__setattr__(self, "restraint_schedule", "sequential")

    # -- what kind of path ---------------------------------------------------------
    @property
    def restrained(self) -> bool:
        """Whether the leg has the restraint (the complex leg)."""
        return self.leg == "complex"

    @property
    def restraint_in_parts(self) -> bool:
        """Whether the parts of the restraint (distance, angles, dihedrals) have coefficients of their own on this
        path."""
        return self.restrained and self.restraint_schedule == "staged"

    @property
    def softened(self) -> bool:
        return self.torsion_softening == "rotatable"

    @property
    def is_first_path(self) -> bool:
        """The path of every run before paths existed: its states and its Systems are those of before."""
        return not self.softened and (not self.restrained or self.restraint_schedule == "sequential")

    @property
    def stages(self) -> tuple[str, ...]:
        if self.restrained and self.restraint_schedule == "sequential":
            return STAGES_COMPLEX
        return STAGES_SOLVENT

    # -- the reference table --------------------------------------------------------
    def reference_windows(self) -> dict[str, list[float]]:
        """The lambda values of the rows of the reference table, per stage, both ends of a stage included."""
        if not self.restrained:
            return {"discharge": list(_FREE_COUL), "vanish": list(_FREE_VDW)}
        windows = {"discharge": list(_BOUND_COUL), "vanish": list(_BOUND_VDW)}
        if self.restraint_schedule == "sequential":
            windows = {"restrain": list(_RESTRAIN_ROWS), **windows}
        return windows

    @property
    def rows(self) -> int:
        """The number of rows of the reference table."""
        return sum(len(v) for v in self.reference_windows().values()) - len(self.stages) + 1

    def _row(self, stage: str, lam: float) -> float:
        """The place of (stage, lambda) in the reference table, in rows (a whole number at a row)."""
        windows, first = self.reference_windows(), 0
        if stage not in windows:
            raise ValueError(f"'{stage}' is not a stage of this path ({', '.join(self.stages)})")
        for name in self.stages:
            if name == stage:
                knots = windows[name]
                return first + float(np.interp(lam, knots, np.arange(len(knots))))
            first += len(windows[name]) - 1
        raise AssertionError("unreachable")

    def progress(self, stage: str, lam: float) -> float:
        """t: 0 at the physical end of the leg, 1 at its decoupled end, i / (N - 1) at row i of N."""
        return self._row(stage, min(1.0, max(0.0, float(lam)))) / (self.rows - 1)

    # -- the states -------------------------------------------------------------------
    def state(self, stage: str, lam: float, rest2_scale: float = 1.0) -> AlchemicalState:
        """The state at lambda ``lam`` of ``stage`` (0 its start, 1 its end); with REST2 (``rest2_scale``
        above 1, the scale in the middle of the leg) at its place along the stages of the leg."""
        lam = float(min(1.0, max(0.0, lam)))
        stages = self.stages
        if stage not in stages:
            raise ValueError(f"'{stage}' is not a stage of this path ({', '.join(stages)})")
        if self.restrained and self.restraint_schedule != "sequential":
            # no stage for the restraint: its coefficients ride on the two stages of the ligand
            state = (AlchemicalState(0.0, 1.0 - lam, 1.0) if stage == "discharge"
                     else AlchemicalState(0.0, 0.0, 1.0 - lam))
            if self.restraint_schedule == "staged":
                distance, dihedrals = self._restraint_parts(stage, lam)
                angles = dihedrals                       # (module docstring: the angles with the dihedrals)
            else:
                distance = angles = dihedrals = self.progress(stage, lam)
            state = replace(state, lambda_restraints=distance, lambda_restraint_angles=angles,
                            lambda_restraint_dihedrals=dihedrals)
            if rest2_scale != 1.0:
                state = replace(state, rest2_scale=rest2_scale_along_leg(stages, stage, lam, rest2_scale))
        else:
            state = stage_state(stage, lam, stages, rest2_scale)
        if self.softened:
            state = replace(state, lambda_torsions=1.0 - self.progress(stage, lam))
        return state

    @staticmethod
    def _restraint_parts(stage: str, lam: float) -> tuple[float, float]:
        """The coefficients of the staged path from the bound leg of Table S1: the column angle/bond (the distance)
        and the column dihedral (the dihedrals, and the angles: :meth:`state`)."""
        table = bound_table()
        n_coul = len(_BOUND_COUL)
        rows = table[:n_coul] if stage == "discharge" else table[n_coul - 1:]
        knots = rows[:, 0] if stage == "discharge" else rows[:, 1]
        return float(np.interp(lam, knots, rows[:, 2])), float(np.interp(lam, knots, rows[:, 3]))

    def ends(self) -> tuple[AlchemicalState, AlchemicalState]:
        """The physical end and the decoupled end of the leg (without REST2)."""
        stages = self.stages
        return self.state(stages[0], 0.0), self.state(stages[-1], 1.0)

    # -- written and read ---------------------------------------------------------------
    @property
    def version(self) -> int:
        """The version of the rule of this path (:data:`PATH_VERSIONS`)."""
        return PATH_VERSIONS.get(self.restraint_schedule, 1) if self.restrained else 1

    def to_dict(self) -> dict:
        return {"leg": self.leg, "restraint_schedule": self.restraint_schedule,
                "torsion_softening": self.torsion_softening, "version": self.version}

    @classmethod
    def from_dict(cls, d: dict) -> "LegPath":
        path = cls(leg=str(d["leg"]), restraint_schedule=str(d["restraint_schedule"]),
                   torsion_softening=str(d["torsion_softening"]))
        if int(d.get("version", path.version)) != path.version:
            raise ValueError(f"the path is of version {d.get('version')}, this code has version {path.version} of it")
        return path
