"""Lambda schedules: fixed windows from the configuration, and adaptive lambda scheduling.

A leg is a sequence of stages (complex: restrain, discharge, vanish; solvent: discharge,
vanish). Within a stage lambda runs from 0 at its start to 1 at its end; the window at the
end of a stage is the window at the start of the next one.

Fixed mode
    The configuration gives, per stage, either the lambda values or a number of windows.
    A number is turned into values by re-sampling the recommended values of that stage, so
    the relative spacing is kept.

Adaptive mode: adaptive lambda scheduling (ALS)
    Midgley, Bariami, Habgood and Mackey, J. Chem. Inf. Model. 2025, 65, 512. A short
    precalculation decides the windows; its data are discarded afterwards. The rule of the
    paper, applied here to every stage separately:

    1. Lambda can take ``candidates`` equally spaced values (101). Start with a few evenly
       spaced windows. Run a short MD (50 ps) in every window that has not been run yet and
       record the energy of every sample at all candidate values.
    2. Compute the overlap matrix of the current windows. A pair of neighbouring windows is
       *deficient* if its overlap (the superdiagonal element) is at or below the threshold
       (0.04). If no pair is deficient, the schedule is final.
    3. A *bad section* is a maximal run of consecutive deficient pairs. Take the longest
       one; among equally long ones the one that contains the lowest overlap.
    4. Keep the two end windows of that section, add one window between them and space all
       windows of the section evenly. Only lambda values that have not been simulated yet
       are run; data of the others are kept. With index-based REST2, inserting a window
       changes the ladder, so all windows run again against the new states. Go to 2.

    So one window is added per iteration, only where neighbouring windows overlap too
    little, and windows are never removed.

    RBFE may instead use adjacent BAR errors to redistribute a fixed number of
    windows on this grid. Both placement methods use the same production analysis.

    The paper does not say what to do in the cases below; cuFEP's rules are:
    evenly spaced values are rounded to the nearest candidate, halves to the even candidate
    (0.125 becomes 0.12, the value that appears in the paper); a section that cannot take
    another distinct candidate is skipped; the precalculation stops with a warning when no
    section can be refined or when the leg has ``max_windows`` windows; the overlap matrix
    uses the data of the windows currently in the schedule.

    cuFEP's own: the start of a stage can also be given as lambda values, which need not be
    evenly spaced (:mod:`cufep.alchemy.candidates`). They are candidates. As with every start
    the schedule never has fewer windows than it; step 4 spaces the windows of a bad section
    evenly, so given values inside a bad section move and those outside every bad section stay.

    cuFEP's own, by a setting (``overlap_matrix: pair``): in step 2 the overlap of a pair is
    read from the overlap matrix of its two windows alone (:func:`pair_overlap`), not from the
    matrix of all windows of the stage. The element of the matrix of the stage is shared among
    all windows that overlap, so it falls when windows get closer than they need to be, and a
    start with many windows, or a threshold above what that element can reach, makes the rule
    add windows where none are needed until ``max_windows``. The overlap of a pair alone rises
    to 0.5 as its windows meet. The rule itself (steps 3 and 4) is the same.

The identity of a state (issue #34)
    Every state of a schedule has a persistent ID (``state_ids``, whole numbers in the order of the
    states) and, in a leg of the ABFE, its progress ``t`` on the path of the leg
    (:meth:`cufep.alchemy.paths.LegPath.progress`: i / (N - 1) at row i of the N rows of the reference
    table). An ID names one state, with its coefficients, for as long as the leg has the schedule: in
    ``schedule.yaml``, with the samples of the leg and in every check of the two. A schedule that is
    made at once (fixed windows, the rows of the reference table, windows placed by thermodynamic
    length) has the IDs 0, 1, ... in its order. A window that is made later gets the next number, one
    above every ID there is (:func:`new_state_id`), and the others keep theirs, so an ID is not a
    position: the windows a precalculation of adaptive lambda scheduling starts with are 0, 1, ... and
    each window it adds has the next number, wherever it lies; a window put into a schedule
    (:meth:`Schedule.with_window`) likewise. A file written before the IDs existed, and a file from a
    user that gives none, has the IDs of the positions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from numbers import Integral
from pathlib import Path

import numpy as np
import yaml

from cufep.alchemy import gamd_schedule
from cufep.alchemy.candidates import initial_indices, initial_window_indices
from cufep.engine.protocol import (
    ABFE,
    HYBRID,
    STAGE_ALIASES,
    canonical_stage,
    make_state_evaluator,
    protocol_of_stages,
    stage_parameter,
    stage_state,
    state_from_dict,
    validate_states,
)
from cufep.sampling.states import R_GAS, set_state

__all__ = ["Schedule", "AlsSettings", "stage_values", "schedule_from_windows", "schedule_from_table", "fixed_schedule",
           "initial_indices", "new_state_id",
           "initial_window_indices", "bad_sections", "choose_section", "redistribute", "als_step", "stage_overlap",
           "pair_overlap", "adaptive_schedule", "run_window", "STAGE_ALIASES"]


# ============================================================================ the schedule
def rest2_scale_differs(of_file, of_run) -> bool:
    """Whether a schedule of REST2 scale ``of_file`` is not one of a leg run with ``of_run`` (1: without REST2): a scale
    of the file that is no finite number of at least 1, REST2 on in one and off in the other (above 1 or not; the System
    of the leg has REST2 or not), or two scales of REST2 apart. The one comparison of every reader of a schedule with
    the run (the owner's review of 39076f5: a file of scale nan, and one of 1.0000000005 for a leg without REST2,
    passed a comparison within 1e-9)."""
    file_scale, run_scale = float(of_file), float(of_run)
    if not math.isfinite(file_scale) or file_scale < 1.0:
        return True
    return (file_scale > 1.0) != (run_scale > 1.0) or abs(file_scale - run_scale) > 1e-9


def scale_named(scale) -> str:
    """A REST2 scale as a message gives it: short, but never the same text for two scales (1.0000000005 is not
    '1')."""
    text = f"{float(scale):g}"
    return text if float(text) == float(scale) else repr(float(scale))


def new_state_id(issued) -> int:
    """The ID of a state that is made after the states with the IDs ``issued``: one above the largest of them,
    so that no ID names two states. The one rule for a window a precalculation adds (:func:`adaptive_schedule`),
    a window put into a schedule (:meth:`Schedule.with_window`) and the auxiliary windows of a replica exchange
    (:func:`cufep.workflow.replica_state_table`)."""
    return max((int(i) for i in issued), default=-1) + 1


def _leg_path(stages, path: dict | None):
    """The path (:class:`cufep.alchemy.paths.LegPath`) of the leg of the ABFE that has these stages: the one
    ``path`` names (``LegPath.to_dict()``), without one the path of the first versions of the leg whose stages
    they are. None for stages that are those of no leg (another protocol, a part of a leg) and for a path this
    code does not have (another version of its rule)."""
    from cufep.alchemy.paths import LegPath
    from cufep.sampling.states import STAGES_COMPLEX, STAGES_SOLVENT

    try:
        if path is not None:
            leg_path = LegPath.from_dict(path)
        else:
            leg = {STAGES_COMPLEX: "complex", STAGES_SOLVENT: "solvent"}.get(tuple(stages))
            if leg is None:
                return None
            leg_path = LegPath(leg)
    except (ValueError, KeyError, TypeError):
        return None
    return leg_path if list(leg_path.stages) == list(stages) else None


@dataclass
class Schedule:
    stages: list[str]
    states: list                      # the states of the protocol of the stages (cufep.engine.protocol)
    stage_of_state: list[int]         # stage in which the state is listed (a boundary belongs to the earlier one)
    stage_lambda: list[float]         # lambda of the state within that stage
    mode: str = "fixed"
    #: how the schedule was obtained: for adaptive schedules the threshold and one record per iteration
    provenance: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    #: REST2: temperature scale of the hot region in the middle of the leg (1 = no REST2); the
    #: scale of each window is in its state
    rest2_scale: float = 1.0
    #: the leg the schedule was written for, if the file says so
    leg: str | None = None
    #: the path of the leg (cufep.alchemy.paths.LegPath.to_dict()) if it is not the path of every run
    #: before paths existed; a schedule of that path does not name one
    path: dict | None = None
    #: the persistent ID of every state, in the order of the states (module docstring): whole numbers, no two
    #: alike. Not given (a schedule made at once; a file that has none): those of the positions
    state_ids: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        n = len(self.states)
        ids = list(self.state_ids) if len(self.state_ids) else list(range(n))
        if len(ids) != n or len(set(ids)) != n or any(
                isinstance(i, bool) or not isinstance(i, Integral) or i < 0 for i in ids):
            raise ValueError(f"the state IDs ({', '.join(map(str, ids))}) are not {n} different whole numbers, one "
                             "for every state")
        self.state_ids = [int(i) for i in ids]
        gamd_schedule.validate(self)

    @property
    def t(self) -> list[float] | None:
        """The progress of every state on the path of the leg (:meth:`cufep.alchemy.paths.LegPath.progress`:
        0 at the physical end, 1 at the decoupled end, i / (N - 1) at row i of the N rows of the reference
        table), from the stage and the lambda the schedule lists the state at.

        None where that is not the place of the state: stages that are not those of a leg of the ABFE, or a
        state whose lambda values are not those of the path at its stage and lambda (a file that does not say
        where its states are, which is read with every state at lambda 0 of the first stage). The REST2 scale
        is not compared: it is not a function of t (a file may hold windows that differ in it alone)."""
        leg_path, n = _leg_path(self.stages, self.path), len(self.states)
        if leg_path is None or len(self.stage_of_state) != n or len(self.stage_lambda) != n:
            return None
        out = []
        for state, k, lam in zip(self.states, self.stage_of_state, self.stage_lambda):
            if not 0 <= int(k) < len(self.stages) or not hasattr(state, "coefficients"):
                return None
            name = self.stages[int(k)]
            have, want = state.coefficients(), leg_path.state(name, lam).coefficients()
            if any(abs(have[c] - want[c]) > 1e-9 for c in want if c != "rest2_scale"):
                return None
            out.append(float(leg_path.progress(name, lam)))
        return out

    def state_table(self) -> list[dict]:
        """One row per state, in the order of the states, with what says which state it is: ``state_id``,
        ``parent_state_id`` (None: no state of a schedule is made from another; the auxiliary windows of a
        replica exchange are, :func:`cufep.workflow.replica_state_table`), ``t`` (None where it is not known)
        and every coefficient of the state by its name, those its dictionary leaves out too (for the ABFE
        ``AlchemicalState.coefficients``: lambda_electrostatics, the q of a path, lambda_sterics, its v,
        lambda_restraints, lambda_restraint_angles and lambda_restraint_dihedrals, the parts of the restraint,
        lambda_torsions, its a, and rest2_scale)."""
        t = self.t
        return [{"state_id": i, "parent_state_id": None, "t": None if t is None else t[n],
                 **getattr(state, "coefficients", state.to_dict)()}
                for n, (i, state) in enumerate(zip(self.state_ids, self.states, strict=True))]

    def stage_state_ids(self) -> dict[str, list[int]] | None:
        """Per stage the IDs of its first and of its last state (the state at the end of a stage is the first
        of the next one): the stages as the samples of a leg record them, by the IDs of their states and not
        by where a coefficient changes (:func:`cufep.analysis.mbar.stage_boundaries`).

        The state at the end of a stage is the last one the schedule lists at lambda 1 of the stage, as every
        schedule cuFEP makes lists it; a file may list it at lambda 0 of the next stage instead. None where the
        schedule does not say where its states are on the path of a leg (``t`` is None), or has no window
        where a stage ends: the stages of such samples are told as they were before the IDs existed."""
        stage_of, lam = [int(k) for k in self.stage_of_state], [float(v) for v in self.stage_lambda]
        if self.t is None or not lam or any(b < a for a, b in zip(stage_of, stage_of[1:])) \
                or stage_of[0] != 0 or abs(lam[0]) > 1e-9:
            return None
        out, first = {}, 0
        for k, name in enumerate(self.stages):
            listed = [i for i, stage in enumerate(stage_of) if stage == k]
            following = [i for i, stage in enumerate(stage_of) if stage == k + 1]
            if listed and abs(lam[listed[-1]] - 1.0) < 1e-9:
                last = listed[-1]
            elif following and abs(lam[following[0]]) < 1e-9:
                last = following[0]
            else:
                return None
            if last <= first:
                return None                                # (a stage without a window of its own)
            out[name] = [self.state_ids[first], self.state_ids[last]]
            first = last
        return out if first == len(self.states) - 1 else None

    def with_window(self, stage: str, lam: float) -> "Schedule":
        """This schedule with one more window, at lambda ``lam`` inside ``stage`` (the two ends of a stage are
        windows already): the state of the leg there (:func:`state_at`, on the path of the schedule and with
        its REST2 scale). The new window gets an ID no state of the schedule has (:func:`new_state_id`); every
        unchanged window keeps its ID. Index-based REST2 can also change the Hamiltonian of existing
        windows, which must then get fresh IDs."""
        name = canonical_stage(stage)
        if name not in self.stages:
            raise ValueError(f"'{name}' is not a stage of this schedule ({', '.join(self.stages)})")
        k, lam = self.stages.index(name), float(lam)
        places = list(zip((int(s) for s in self.stage_of_state), (float(v) for v in self.stage_lambda)))
        later = [i for i, place in enumerate(places) if place > (k, lam)]
        if not 0.0 < lam < 1.0 or not later or any(s == k and abs(v - lam) < 1e-9 for s, v in places):
            raise ValueError(f"a window is added inside a stage, where it has none: not at lambda {lam:g} of the "
                             f"{name} stage of this schedule")
        at = later[0]
        values = [*self.stage_lambda[:at], lam, *self.stage_lambda[at:]]
        ids = [*self.state_ids[:at], new_state_id(self.state_ids), *self.state_ids[at:]]
        state = state_at(name, lam, self.stages, self.rest2_scale, self.path)
        states = [*self.states[:at], state, *self.states[at:]]
        if self.protocol == HYBRID:
            from cufep.rbfe.states import hybrid_states_from_lambdas

            ladder = self.provenance.get("rest2_schedule", "lambda_linear")
            path = "grandfep" if self.states[0].three_stage else "openfe"
            if path != "openfe" or ladder != "lambda_linear":
                target = hybrid_states_from_lambdas(values, self.rest2_scale, lambda_path=path, rest2_schedule=ladder)
                states[at] = target[at]
                for i, st in enumerate(target):
                    if states[i].rest2_scale != st.rest2_scale and ladder != "lambda_linear":
                        ids[i] = new_state_id(ids)
                        states[i] = st
        return replace(self, states=states, stage_lambda=values, state_ids=ids,
                       stage_of_state=[*self.stage_of_state[:at], k, *self.stage_of_state[at:]],
                       provenance=dict(self.provenance), notes=list(self.notes))

    def check_arrays(self) -> None:
        """Raise ValueError unless the file holds one stage number and one lambda for each state, each stage number one
        of its stages and each lambda a number from 0 to 1, and each state a REST2 scale the file can have (1 in a
        file of scale 1): what is checked before anything reads them (the owner's review of 2728474: a stage number
        -1 was taken as the last stage, and arrays one too short raised an IndexError where a refusal with the file
        was meant)."""
        n = len(self.states)
        if len(self.stage_of_state) != n or len(self.stage_lambda) != n:
            raise ValueError(f"it has {n} states, {len(self.stage_of_state)} stage numbers and "
                             f"{len(self.stage_lambda)} lambda values")
        for k, (number, lam) in enumerate(zip(self.stage_of_state, self.stage_lambda, strict=True)):
            if isinstance(number, bool) or not isinstance(number, Integral) or not 0 <= number < len(self.stages):
                raise ValueError(f"the stage number of its state {k} is {number!r}, not one of 0 to "
                                 f"{len(self.stages) - 1}")
            if isinstance(lam, bool) or not isinstance(lam, (int, float, np.floating)) \
                    or not math.isfinite(float(lam)) or not 0.0 <= lam <= 1.0:
                raise ValueError(f"the lambda of its state {k} is {lam!r}, not a number from 0 to 1")
        # the REST2 scale of each window: a window may have one of its own (Schedule.t allows several scales at one
        # lambda), but a file of a leg without REST2 (its scale 1) has windows of scale 1 only, since the System of
        # such a leg is built without REST2 and refuses a scaled window when the run sets it (the owner's review of
        # 97bd6a7: a file of scale 1 with one window at 1.25 passed every check, also before --reschedule set the
        # windows and samples of the leg aside). Exactly 1, as the run sets a window (cufep.sampling.states.set_state;
        # review of 39076f5: a window at 1.0000000005 passed a tolerance, and a file of scale nan was neither on nor
        # off). The scale of the file is held to that of the run where it is read (rest2_scale_differs)
        if not math.isfinite(float(self.rest2_scale)) or float(self.rest2_scale) < 1.0:
            raise ValueError(f"its REST2 scale is {self.rest2_scale!r}, not a finite number of at least 1")
        off = float(self.rest2_scale) == 1.0
        for k, state in enumerate(self.states):
            scale = float(getattr(state, "rest2_scale", 1.0))
            if off and scale != 1.0:
                raise ValueError(f"it is of a leg without REST2 (its REST2 scale is 1), but its state {k} has a "
                                 f"REST2 scale of {scale_named(scale)}; a leg without REST2 has none")
            if not math.isfinite(scale) or scale < 1.0:
                raise ValueError(f"the REST2 scale of its state {k} is {scale!r}, not a finite number of at least 1")

    def check_leg(self, leg: str, stages: list[str], path=None) -> None:
        """Raise ValueError unless this is a schedule of the given leg, and of the given path
        (:class:`cufep.alchemy.paths.LegPath`; None: the path of every run before paths existed).

        A schedule of the solvent leg has no restrain stage and its states carry the restraint at
        full strength; used for a complex leg it would leave out the free energy of switching the
        restraint on, while the correction for releasing it is still applied. So the stages must
        be those of the leg, and the first and the last state must be its physical ends: the
        ligand fully interacting (in a complex leg without the restraint) and the ligand
        decoupled (in a complex leg with the restraint). The states between the ends are those of
        one path, so the path must be the one the leg is run with.
        """
        stages = [canonical_stage(s) for s in stages]
        if self.leg is not None and self.leg != leg:
            raise ValueError(f"it was written for the {self.leg} leg")
        wanted_path = None if path is None or path.is_first_path else path.to_dict()
        if self.path != wanted_path:
            def named(p) -> str:
                return "the path of the first versions" if p is None else ", ".join(f"{k} {v}" for k, v in p.items())
            raise ValueError(f"it is of another path ({named(self.path)}) than the leg is run with "
                             f"({named(wanted_path)})")
        if list(self.stages) != stages:
            raise ValueError(f"its stages are {', '.join(self.stages)}; the {leg} leg has {', '.join(stages)}")

        def described(state) -> str:
            return ", ".join(f"{name} {value:g}" for name, value in state.to_dict().items())

        def coefficients(state) -> dict:
            # every coefficient, those a state does not write too (a state of another protocol writes all)
            return getattr(state, "coefficients", state.to_dict)()

        # the ends: the states of the path at the start of the first stage and the end of the last, without REST2
        first, last = (stage_state(stages[0], 0.0), stage_state(stages[-1], 1.0)) if path is None else path.ends()
        for which, state, wanted in (("first", self.states[0], first), ("last", self.states[-1], last)):
            have, want = coefficients(state), coefficients(wanted)
            if type(state) is not type(wanted) or any(abs(have[k] - want[k]) > 1e-9 for k in want):
                raise ValueError(f"its {which} state ({described(state)}) is not the {which} end of the {leg} leg "
                                 f"({described(wanted)})")
        # (the ends read the first and the last state alone; what follows reads the stage and lambda of every state)
        self.check_arrays()
        ids = list(self.state_ids) if self.state_ids is not None else list(range(len(self.states)))
        if path is None or path.is_first_path:
            # the path of the first versions, whose System has the restraint whole and the torsions of the ligand as
            # the force field has them: a state has one coefficient for the distance, the angles and the dihedrals of
            # the restraint, and torsions at 1. Where its windows are is the file's (the owner's review of 97bd6a7: a
            # window of the restrain stage with lambda_restraint_angles 0.1 and lambda_restraints 0.2 was taken, and
            # the evaluator of the energies and the setting of the window refused it when the run came to it)
            for k, state in enumerate(self.states):
                own = [(name, getattr(state, name)) for name in ("lambda_restraint_angles",
                                                                 "lambda_restraint_dihedrals")
                       if getattr(state, name, None) is not None]
                if own:
                    raise ValueError(f"its state {k} (ID {ids[k]}) has " + ", ".join(f"{name} {value:g}"
                                                                                  for name, value in own)
                                     + f" where lambda_restraints is {state.lambda_restraints:g}; on the path of "
                                     "the first versions the restraint is switched on whole, with one coefficient")
                if getattr(state, "lambda_torsions", 1.0) != 1.0:
                    raise ValueError(f"its state {k} (ID {ids[k]}) has lambda_torsions {state.lambda_torsions:g}; on "
                                     "the path of the first versions the torsions of the ligand are not softened")
        else:
            # every state is the state of the path at its stage and lambda (the owner's review of 1e5f569: a file of the
            # path staged whose states between the ends left out the angles of the restraint was taken, and its states
            # had the angles at the coefficient of the distance). Every coefficient but the REST2 scale, which a
            # window may have of its own (Schedule.t allows several scales at one lambda; the owner's review of
            # 2728474: a window at the lambda of another with another scale was refused)
            for k, state in enumerate(self.states):
                stage, lam = stages[self.stage_of_state[k]], float(self.stage_lambda[k])
                wanted = path.state(stage, lam, self.rest2_scale)
                have, want = coefficients(state), coefficients(wanted)
                differing = [key for key in want if key != "rest2_scale" and abs(have[key] - want[key]) > 1e-9]
                if type(state) is not type(wanted) or differing:
                    raise ValueError(f"its state {k} (ID {ids[k]}) is not the state of its path at {stage} {lam:g}: "
                                     + ", ".join(f"{key} {have[key]:g} where the path has {want[key]:g}"
                                                 for key in differing))

    def windows(self) -> dict[str, list[float]]:
        """Lambda values per stage, both ends included."""
        out: dict[str, list[float]] = {}
        for k, name in enumerate(self.stages):
            vals = [lam for i, lam in enumerate(self.stage_lambda) if self.stage_of_state[i] == k]
            if k > 0:
                vals = [0.0] + vals
            out[name] = [round(float(v), 6) for v in vals]
        return out

    def to_dict(self) -> dict:
        """The schedule as its file holds it. Per state, in one order: ``states`` (the coefficients; a state
        leaves out lambda_restraint_angles and lambda_restraint_dihedrals where they are lambda_restraints and
        lambda_torsions where it is 1, :meth:`state_table` gives all of them), ``stage_of_state`` and
        ``stage_lambda``, ``state_ids`` and,
        where it is known, ``t``. ``t`` is written for the reader of the file: it follows from the stage and
        the lambda of a state and is not read back."""
        t = self.t
        d = {"mode": self.mode, "stages": self.stages, "windows": self.windows(),
             "states": [s.to_dict() for s in self.states], "stage_of_state": self.stage_of_state,
             "stage_lambda": [float(v) for v in self.stage_lambda], "state_ids": list(self.state_ids),
             **({} if t is None else {"t": t}), "rest2_scale": float(self.rest2_scale),
             "provenance": self.provenance, "notes": self.notes}
        if self.path is not None:
            d["path"] = dict(self.path)
        return d

    @property
    def protocol(self) -> str:
        """The protocol of the leg the schedule is of (cufep.engine.protocol), from its stages."""
        return protocol_of_stages(self.stages)

    def save(self, path: str | Path, **meta) -> None:
        data = self.to_dict()
        # the file of a schedule of another protocol than the ABFE names it (a file that names none is of the ABFE)
        if self.protocol != ABFE:
            data["protocol"] = self.protocol
        data.update(meta)
        from cufep.files import publish_text

        publish_text(path, yaml.safe_dump(data, sort_keys=False))

    @classmethod
    def load(cls, path: str | Path) -> "Schedule":
        """The schedule in the file ``path``. Every reason it cannot be read is a ValueError that names the file (the
        independent review of 39076f5: a state with a coefficient above 1 was refused without it); a file that is
        not there is a FileNotFoundError."""
        text = Path(path).read_text()
        try:
            d = yaml.safe_load(text)
            # the protocol the file names; a file that names none (every file of the ABFE, and those of the relative
            # legs of version 0.1 before the engine) is of the protocol of its stages
            name = protocol_of_stages(d["stages"])
            if d.get("protocol") not in (None, name):
                raise ValueError(f"the stages {', '.join(d['stages'])} are not those of the protocol {d['protocol']}")
            states = [state_from_dict(s, name) for s in d["states"]]
            validate_states(states)
            n = len(states)
            # (a file written before the states had IDs, or one of a user that gives none: those of the positions)
            return cls(stages=[canonical_stage(s) for s in d["stages"]], states=states,
                       stage_of_state=list(d.get("stage_of_state", [0] * n)),
                       stage_lambda=list(d.get("stage_lambda", d.get("progress", [0.0] * n))),
                       mode=str(d.get("mode", "fixed")), provenance=dict(d.get("provenance", {})),
                       notes=list(d.get("notes", [])), rest2_scale=float(d.get("rest2_scale", 1.0)),
                       leg=d.get("leg"), path=None if d.get("path") is None else dict(d["path"]),
                       state_ids=list(d.get("state_ids") or []))
        except KeyError as exc:
            raise ValueError(f"{path}: it has no {exc}") from exc
        except (ValueError, TypeError, AttributeError, yaml.YAMLError) as exc:
            raise ValueError(f"{path}: {exc}") from exc


def stage_values(spec, recommended) -> list[float]:
    """Lambda values of one stage from a number of windows or a list of values.

    A number re-samples ``recommended`` (itself a number, meaning even spacing, or a list) so
    that the relative spacing of the recommended values is kept.
    """
    if not isinstance(spec, (int, np.integer)):
        return [float(v) for v in spec]
    n = int(spec)
    if n < 2:
        raise ValueError("a stage needs at least two lambda windows")
    base = np.linspace(0.0, 1.0, int(recommended)) if isinstance(recommended, (int, np.integer)) \
        else np.asarray(recommended, dtype=float)
    if n == len(base):
        return [float(v) for v in base]
    values = np.interp(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, len(base)), base)
    values = np.round(values, 4)
    values[0], values[-1] = 0.0, 1.0
    if np.any(np.diff(values) <= 0):
        raise ValueError(f"{n} windows cannot be placed on this stage")
    return [float(v) for v in values]


def _assemble(stages: list[str], values: dict[str, list[float]], mode: str, rest2_scale: float = 1.0,
              path=None, *, lambda_path="openfe", rest2_schedule="lambda_linear", **extra) -> Schedule:
    """The schedule of the lambda ``values`` per stage. ``path`` (cufep.alchemy.paths.LegPath) gives the
    states of a leg that is not on the path of the first versions; its stages are then the leg's. The states
    have the IDs of their positions unless ``state_ids`` gives them (a precalculation that made its windows one
    after another)."""
    if path is not None and list(path.stages) != list(stages):
        raise ValueError(f"the stages {', '.join(stages)} are not those of the path ({', '.join(path.stages)})")
    if lambda_path != "openfe" or rest2_schedule != "lambda_linear":
        from cufep.rbfe.states import MORPH, hybrid_states_from_lambdas

        if list(stages) != [MORPH]:
            raise ValueError("hybrid lambda paths and index-based REST2 apply only to the morph stage")
        lam = list(values[MORPH])
        states = hybrid_states_from_lambdas(lam, rest2_scale, lambda_path=lambda_path, rest2_schedule=rest2_schedule)
        validate_states(states)
        extra.setdefault("provenance", {}).update(lambda_path=lambda_path, rest2_schedule=rest2_schedule)
        return Schedule(stages=[MORPH], states=states, stage_of_state=[0] * len(lam), stage_lambda=lam, mode=mode,
                        rest2_scale=float(rest2_scale), **extra)
    states, stage_of, lam = [], [], []
    for k, name in enumerate(stages):
        for j, v in enumerate(values[name]):
            if k > 0 and j == 0:
                continue                                   # shared with the end of the previous stage
            states.append(stage_state(name, v, stages, rest2_scale) if path is None
                          else path.state(name, v, rest2_scale))
            stage_of.append(k)
            lam.append(float(v))
    validate_states(states)
    return Schedule(stages=list(stages), states=states, stage_of_state=stage_of, stage_lambda=lam, mode=mode,
                    rest2_scale=float(rest2_scale),
                    path=None if path is None or path.is_first_path else path.to_dict(), **extra)


def schedule_from_windows(stages: list[str], windows: dict, recommended: dict, rest2_scale: float = 1.0,
                          path=None, *, lambda_path="openfe", rest2_schedule="lambda_linear") -> Schedule:
    """Fixed schedule from the ``lambda_schedule.windows`` section of the configuration."""
    stages = [canonical_stage(s) for s in stages]
    values = {name: stage_values(windows[name], recommended[name]) for name in stages}
    return _assemble(stages, values, "fixed", rest2_scale, path=path, lambda_path=lambda_path,
                     rest2_schedule=rest2_schedule)


def schedule_from_table(path, rest2_scale: float = 1.0) -> Schedule:
    """Fixed schedule whose windows are the rows of the reference table of ``path``
    (:class:`cufep.alchemy.paths.LegPath`)."""
    return _assemble(list(path.stages), path.reference_windows(), "fixed", rest2_scale, path=path)


def fixed_schedule(stages: list[str], n_per_stage: dict[str, int], rest2_scale: float = 1.0,
                   path=None) -> Schedule:
    """Evenly spaced schedule with ``n`` intervals per stage (tests and diagnostics). ``path``
    (:class:`cufep.alchemy.paths.LegPath`) gives the states of the leg's own path, so that a diagnostic of a leg
    whose torsions are softened, or whose restraint comes on along the leg, has the coefficients of the run."""
    stages = [canonical_stage(s) for s in stages]
    counts = {canonical_stage(k): int(v) for k, v in n_per_stage.items()}
    values = {name: [float(v) for v in np.linspace(0.0, 1.0, max(1, counts.get(name, 4)) + 1)] for name in stages}
    return _assemble(stages, values, "fixed", rest2_scale, path=path)


# ============================================================================ ALS: the rule
# The windows a stage starts with (initial_indices, initial_window_indices) are in
# cufep.alchemy.candidates, where the check of the configuration finds them as well.
def bad_sections(superdiagonal, threshold: float) -> list[tuple[int, int]]:
    """Maximal runs of deficient neighbouring pairs, as (first window, last window) positions.

    Pair ``k`` joins windows ``k`` and ``k + 1`` and is deficient if its overlap is at or
    below ``threshold``. The length of a section is its number of pairs, ``last - first``.
    """
    out, start = [], None
    for k, value in enumerate(superdiagonal):
        deficient = not (float(value) > threshold)        # NaN counts as deficient
        if deficient and start is None:
            start = k
        if not deficient and start is not None:
            out.append((start, k))
            start = None
    if start is not None:
        out.append((start, len(superdiagonal)))
    return out


def choose_section(sections: list[tuple[int, int]], superdiagonal) -> tuple[int, int]:
    """The longest section; among equally long ones the one containing the lowest overlap."""
    def key(section):
        a, b = section
        lowest = min(float(v) if np.isfinite(v) else -np.inf for v in superdiagonal[a:b])
        return (-(b - a), lowest, a)
    return min(sections, key=key)


def redistribute(windows: list[int], section: tuple[int, int]) -> list[int] | None:
    """Add one window to ``section`` and space its windows evenly; ``None`` if it cannot be done.

    ``windows`` are candidate indices in increasing order. The two end windows of the section
    stay where they are.
    """
    a, b = section
    lo, hi = windows[a], windows[b]
    n_intervals = (b - a) + 1                              # one more than before
    if hi - lo < n_intervals:
        return None                                       # not enough distinct candidates in between
    inner = [int(round(lo + (hi - lo) * j / n_intervals)) for j in range(1, n_intervals)]
    new = windows[:a + 1] + inner + windows[b:]
    if any(y <= x for x, y in zip(new, new[1:])):
        return None
    return new


def als_step(windows: list[int], superdiagonal, threshold: float, room: int = 1) -> tuple[list[int] | None, dict]:
    """One decision of adaptive lambda scheduling for one stage.

    Returns the new window list, or ``None`` if nothing is changed, and a record with
    ``status``: ``converged`` (no deficient pair), ``inserted``, ``saturated`` (deficient
    pairs remain but no section can take another candidate) or ``max_windows``.
    """
    sections = bad_sections(superdiagonal, threshold)
    record = {"windows": list(windows), "superdiagonal": [float(v) for v in superdiagonal],
              "bad_sections": [[windows[a], windows[b]] for a, b in sections]}
    if not sections:
        return None, {**record, "status": "converged"}
    if room < 1:
        return None, {**record, "status": "max_windows"}
    remaining = list(sections)
    while remaining:
        section = choose_section(remaining, superdiagonal)
        new = redistribute(windows, section)
        if new is not None:
            return new, {**record, "status": "inserted", "section": [windows[section[0]], windows[section[1]]],
                         "new_windows": sorted(set(new) - set(windows))}
        remaining.remove(section)
    return None, {**record, "status": "saturated"}


# ============================================================================ ALS: the precalculation
#: how the windows of the first iteration of the precalculation get their start configurations
START_CONFIGURATIONS = ("walk", "sequential")


@dataclass
class AlsSettings:
    """The settings of the precalculation of one leg. A run takes them from the configuration,
    leg by leg (``cufep.workflow.als_settings``, whose defaults are those of
    ``lambda_schedule.adaptive``); the values here are those of a call that gives none."""

    overlap_threshold: float = 0.18             # the owner's choice of 2026-11-20 (the paper: 0.04)
    #: the overlap matrix whose element is compared with the threshold: "stage", the matrix of all
    #: windows of the stage (the paper), or "pair", that of the two neighbouring windows alone
    overlap_matrix: str = "stage"
    candidates: int = 101
    #: per stage the windows of the first iteration: a number of evenly spaced windows, or the
    #: lambda values (candidates, not necessarily evenly spaced)
    initial_windows: dict = field(default_factory=lambda: {"restrain": 3, "discharge": 5, "vanish": 9})
    window_ps: float = 50.0
    #: MD in a new window before its energies are recorded
    equilibration_ps: float = 0.0
    sample_interval_ps: float = 0.5
    #: how the windows of the first iteration get their start configurations (START_CONFIGURATIONS):
    #: "walk", a walk through them in order with ``walk_ps`` of MD in each, after which every window
    #: runs from its own; or "sequential", each window from the last configuration of the one before
    #: it. Neither depends on whether a pool of workers runs the windows
    start_configurations: str = "walk"
    #: MD per window of that walk
    walk_ps: float = 5.0
    max_windows: int = 100
    #: REST2: temperature scale of the hot region in the middle of the leg (1 = no REST2). The
    #: windows of the precalculation carry the scale of their place along the leg, and so do
    #: the candidates whose energies are recorded.
    rest2_scale: float = 1.0
    #: the path of the leg (``cufep.alchemy.paths.LegPath.to_dict()``) if it is not the path of the first
    #: versions (None): the windows of the precalculation and the candidates whose energies are recorded are
    #: states of that path
    path: dict | None = None
    gamd: dict | None = None
    lambda_path: str = "openfe"
    rest2_schedule: str = "lambda_linear"
    bar_iterations: int = 0
    placement: str = "overlap"
    bar_options: dict | None = None


def state_at(stage: str, lam: float, stages=None, rest2_scale: float = 1.0, path: dict | None = None):
    """The state at lambda ``lam`` of ``stage`` of a leg: on the path of the leg (``path``:
    ``LegPath.to_dict()``), or without one that of the protocol of the stage (the path of the first versions,
    and every leg of another protocol). The one place where a precalculation makes a state."""
    if path is None:
        return stage_state(stage, lam, stages, rest2_scale)
    from cufep.alchemy.paths import LegPath

    return LegPath.from_dict(path).state(stage, lam, rest2_scale)


def _path_of(settings: AlsSettings):
    """The path of the leg of these settings as a ``LegPath``, None for the path of the first versions."""
    if settings.path is None:
        return None
    from cufep.alchemy.paths import LegPath

    return LegPath.from_dict(settings.path)


def candidate_energies(context, stage: str, grid: np.ndarray, beta: float, leg_stages=None,
                       rest2_scale: float = 1.0, path: dict | None = None) -> np.ndarray:
    """Reduced energy of the current configuration at every candidate lambda of ``stage``.

    The Context is left at the last state that was evaluated; the caller sets its own state
    again. With REST2 the stages of the leg are needed (``leg_stages``).
    """
    states = [state_at(stage, lam, leg_stages, rest2_scale, path) for lam in grid]
    return make_state_evaluator(context, states, 1.0 / (R_GAS * beta), None).reduced_potentials()[0]


def stage_overlap(energies: list[np.ndarray], windows: list[int]) -> np.ndarray:
    """Superdiagonal of the overlap matrix of ``windows``.

    ``energies[i]`` holds the samples of window ``i`` at all candidates, shape (frames, candidates).
    """
    from cufep.analysis.mbar import overlap_matrix

    u_kn = np.concatenate([e[:, windows] for e in energies], axis=0).T        # (windows, all samples)
    n_k = np.array([len(e) for e in energies])
    try:
        o = overlap_matrix(u_kn, n_k)
    except Exception:  # noqa: BLE001 - no solution means no usable overlap
        return np.zeros(len(windows) - 1)
    return np.array([o[i, i + 1] for i in range(len(windows) - 1)])


def pair_overlap(energies: list[np.ndarray], windows: list[int]) -> np.ndarray:
    """Overlap of every pair of neighbouring ``windows``, from the samples of the two alone.

    The element of the overlap matrix of just the two windows of a pair, by the same estimator
    as :func:`stage_overlap` (for a stage of two windows the two are the same number). It lies
    between 0 and 0.5 and rises as the two windows get closer, whatever other windows the stage
    has. An element of the matrix of the whole stage is shared among all windows that overlap:
    it falls again when windows get close, and cannot say then whether a pair is close enough.
    """
    return np.array([stage_overlap(energies[i:i + 2], windows[i:i + 2])[0] for i in range(len(windows) - 1)])


def _snapshot(context, mover=None):
    """(positions, box, velocities) of the Context; with a mover of grand canonical moves of water
    (:class:`cufep.sampling.gcmc.GcmcMover`) also which waters interact in it."""
    import openmm.unit as unit
    st = context.getState(getPositions=True, getVelocities=True)
    return (st.getPositions(asNumpy=True).value_in_unit(unit.nanometer),
            st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer),
            st.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond),
            *(() if not hasattr(mover, "set_on") else (mover.on,)))


def _load(context, config, mover=None) -> None:
    import openmm as mm
    pos, box, vel, *water_on = config
    if water_on and not hasattr(mover, "set_on"):
        # a configuration of a leg with grand canonical moves of water says which waters interact in it; a Context
        # that cannot be given them would run it with the waters it has (review of 7d9b4eb: the walk back from the
        # decoupled end, in the Context of a leg whose windows ran on workers, ran with the ghosts of the start)
        raise ValueError("this configuration says which waters interact in it, and this Context has nothing that "
                         "switches its waters: it would be run with other waters than its own")
    context.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in np.asarray(box)])
    context.setPositions(pos)
    context.setVelocities(vel)
    if hasattr(mover, "set_on"):
        # the waters that interact in this configuration; one that does not say has the ghosts of the start
        mover.set_on(water_on[0] if water_on else mover.spec.initial_on())


def run_window(context, integrator, task: dict, mover=None, interval_steps: int = 0) -> dict:
    """One window of the precalculation in an existing Context (this process or a pool worker).

    ``task``: ``state`` (lambda parameters), ``config`` (positions, box, velocities) to start
    from, ``stages`` whose candidate energies are recorded, ``candidates``, ``temperature_K``,
    ``equilibration_steps``, ``n_samples`` and ``steps_per_sample``.
    Returns the energies per stage, shape (samples, candidates), and the last configuration.

    With ``mover`` (:class:`cufep.sampling.relocation_mc.RelocationMover` on this Context) one
    water relocation move is attempted for every ``interval_steps`` of the MD of the window, in
    its equilibration and between its samples, in the state of the window.
    """
    grid = np.linspace(0.0, 1.0, int(task["candidates"]))
    state = state_from_dict(task["state"], task.get("protocol"))
    leg_stages, peak = task.get("leg_stages"), float(task.get("rest2_scale", 1.0))
    # With an index-based ladder only the current windows have a temperature. Evaluate those exact
    # states and store their energies in the corresponding columns of the candidate grid.
    columns = task.get("candidate_indices", slice(None))

    def targets(name):
        if "hybrid_targets" in task:
            return [state_from_dict(st, HYBRID) for st in task["hybrid_targets"]]
        return [state_at(name, lam, leg_stages, peak, task.get("path")) for lam in grid]

    evaluators = {name: make_state_evaluator(context, targets(name), task["temperature_K"], None)
                  for name in task["stages"]}
    _load(context, task["config"], mover)
    set_state(context, state)
    if task.get("grandfep_reference"):
        from cufep.rbfe.water_start import set_reference

        set_reference(context, task["config"][0])
    if task.get("minimize_steps"):
        # a window that starts from a configuration of another state (cufep.rbfe.leg): minimised in its own
        # state first, as OpenFE minimises every replica before its equilibration
        import openmm as mm

        mm.LocalEnergyMinimizer.minimize(context, 10.0, int(task["minimize_steps"]))
    done = 0

    def md(steps: int) -> None:
        nonlocal done
        steps = int(steps)
        while steps > 0:
            chunk = steps if mover is None else min(steps, int(interval_steps) - done % int(interval_steps))
            integrator.step(chunk)
            done, steps = done + chunk, steps - chunk
            if mover is not None and done % int(interval_steps) == 0:
                mover.attempt(state)

    extra = {}
    if task.get("gamd"):
        from cufep.alchemy.gamd import basis_values
        from cufep.sampling.gamd import calibrate

        x = task["progress"]
        stats = None
        if 0 < x < 1:
            state, stats = calibrate(context, state, md, task["gamd"], x)
            set_state(context, state)
        extra = {"statistics": stats, "calibrated_state": state, "basis": []}
    md(task["equilibration_steps"])
    energies = {name: np.full((int(task["n_samples"]), len(grid)), np.nan) for name in task["stages"]}
    for i in range(int(task["n_samples"])):
        md(task["steps_per_sample"])
        if extra:
            extra["basis"].append(basis_values(context))
        for name in task["stages"]:
            energies[name][i, columns] = evaluators[name].reduced_potentials(restore=state)[0]
    return {"energies": energies, "config": _snapshot(context, mover), **extra}


def walk_starts(context, integrator, states: list, walk_steps: int, start, mover=None) -> list:
    """The configurations a walk through windows gives them to start from: from ``start`` (positions, box,
    velocities), ``walk_steps`` of MD in the state of each window in order, in ``context``; the configuration after
    each. The one walk of the first iteration of adaptive lambda scheduling and of given windows that are started
    as it starts them (:func:`precalculation_starts`)."""
    starts = []
    _load(context, start, mover)
    for state in states:
        set_state(context, state)
        integrator.step(int(walk_steps))
        starts.append(_snapshot(context, mover))
    return starts


def _task_steps(task: dict) -> int:
    """The MD steps of one window task of :func:`run_window`."""
    steps = int(task["equilibration_steps"]) + int(task["n_samples"]) * int(task["steps_per_sample"])
    if task.get("gamd") and 0 < task["progress"] < 1:
        steps += gamd_schedule.steps(task["gamd"])
    return steps


def run_tasks(context, integrator, tasks: list[dict], whole: int, pool=None, mover=None,
              interval_steps: int = 0) -> list:
    """Run windows whose start configurations are known (:func:`run_window` tasks): at the same time on the workers
    of ``pool``, or one after another in ``context`` (with the water moves of ``mover`` there). ``whole``: the MD
    steps of a window of the precalculation, which the time limit of a window of a pool is one of; a task with a
    longer MD gets as much more (no caller hands a pool one since the MD at the decoupled end runs before the
    workers are taken, :func:`starts_from_both_ends`)."""
    if pool is None:
        moves = {} if mover is None else {"mover": mover, "interval_steps": interval_steps}
        return [run_window(context, integrator, t, **moves) for t in tasks]
    longest = max((_task_steps(t) for t in tasks), default=0)        # (an iteration may have no window to run)
    return pool.run(tasks) if longest <= whole else pool.run(tasks, window_timeout=3600.0 * longest / whole)


def decoupled_side(states: list, sterics_at_most: float) -> int:
    """How many of the last of ``states`` (the lambda windows of a leg of the ABFE, in order) are its decoupled side
    for ``lambda_schedule.decoupled_end_start``: those whose electrostatics are off and whose ``lambda_sterics`` is
    at most ``sterics_at_most``, from the last window back for as long as they are (a lambda value is stored as
    1 - x and compared with a tolerance). The one count for given windows, for the windows a precalculation starts
    with and for the checks before a run."""
    n = 0
    for state in reversed(states):
        if abs(state.lambda_electrostatics) > 1e-9 or state.lambda_sterics > float(sterics_at_most) + 1e-9:
            break
        n += 1
    return n


def first_iteration_states(stages: list[str], initial_windows: dict, candidates: int,
                           rest2_scale: float = 1.0, path: dict | None = None) -> list:
    """The states of the windows with which a precalculation of adaptive lambda scheduling starts, in the order of
    the leg, as :func:`adaptive_schedule` makes them (the window at the end of a stage is the one at the start of
    the next; the REST2 scale of each window from its place along the leg): what a check before a run reads of them,
    and the windows whose starts are made from both ends before the precalculation runs them
    (:func:`starts_from_both_ends`)."""
    stages = [canonical_stage(name) for name in stages]
    top = int(candidates) - 1
    nodes = set()
    for k, name in enumerate(stages):
        for i in initial_window_indices(initial_windows.get(name, 3), candidates):
            nodes.add((k + 1, 0) if (i == top and k + 1 < len(stages)) else (k, i))
    return [state_at(stages[k], i / top, stages, rest2_scale, path)
            for k, i in sorted(nodes, key=lambda n: n[0] + n[1] / top)]


def starts_from_both_ends(context, integrator, states: list, temperature_K: float, timestep_fs: float,
                          settings: AlsSettings, decoupled_end: dict, mover=None, interval_steps: int = 0) -> dict:
    """The start configurations of the windows ``states`` of a leg (in order) with those of its decoupled side
    started from the other end (``lambda_schedule.decoupled_end_start``; ``decoupled_end``: ``sterics_at_most``,
    or ``windows``, how many of the last states are on that side, :func:`decoupled_side`; and ``end_md_ps``,
    :func:`decoupled_end_steps`). All of it runs in ``context`` (the process of the leg, with the water moves of
    ``mover`` there), which holds one GPU, before workers are taken for the windows: a walk through the windows from
    the Context's configuration (``settings.walk_ps`` in each; the windows before the decoupled side start where it
    leaves them), then the MD at the decoupled end in the last window from where the walk left it, then a second
    walk from the end of that MD back through the decoupled-side windows towards the first of them (the last one
    starts at that end itself). Nothing of the environment those windows start from has seen the coupled ligand
    since the MD at the end. (Until 2026-12-01 the MD at the end ran on a worker beside the other windows, and the
    workers of the leg waited for it.)

    Returns ``starts`` (one configuration per window), ``windows`` (how many are on the decoupled side), ``steps``
    (:func:`decoupled_end_steps`) and ``states`` (those of the windows, as dicts). The one routine for given windows
    (:func:`precalculation_starts`) and for the windows a precalculation starts with (:func:`adaptive_schedule`)."""
    from cufep.steps import md_steps

    n = int(decoupled_end["windows"]) if "windows" in decoupled_end else \
        decoupled_side(states, decoupled_end["sterics_at_most"])
    if not 2 <= n <= len(states):
        raise ValueError(f"{n} decoupled-side windows of {len(states)}: at least two, at most all, start from the end")
    steps = decoupled_end_steps(settings, timestep_fs, n, decoupled_end.get("end_md_ps"))
    walk_steps = md_steps(settings.walk_ps, timestep_fs)
    starts = walk_starts(context, integrator, states, walk_steps, _snapshot(context, mover), mover)
    last = states[-1]
    at_the_end = {"state": last.to_dict(), "protocol": last.protocol, "config": starts[-1], "stages": [],
                  "candidates": 2, "temperature_K": temperature_K, "equilibration_steps": steps["end"],
                  "n_samples": 0, "steps_per_sample": 1}
    moves = {} if mover is None else {"mover": mover, "interval_steps": interval_steps}
    end = run_window(context, integrator, at_the_end, **moves)["config"]
    bound = len(states) - n
    back = walk_starts(context, integrator, list(reversed(states[bound:-1])), walk_steps, end, mover)
    return {**decoupled_end, "starts": [*starts[:bound], *reversed(back), end], "windows": n, "steps": steps,
            "states": [state.to_dict() for state in states]}


def made_from_both_ends(context, integrator, states: list, temperature_K: float, timestep_fs: float,
                        settings: AlsSettings, decoupled_end: dict, pool, mover, interval_steps: int) -> dict:
    """``decoupled_end`` as :func:`starts_from_both_ends` returns it for ``states``: as it is where it holds the
    starts (made in the process of the leg before its workers were taken), else made here, which only a leg
    without workers can (with workers the MD at the end would run while they wait, and without the water moves of
    the leg). The starts must be those of ``states``."""
    if "starts" not in decoupled_end:
        if pool is not None:
            raise ValueError("the starts from the decoupled end are made in the process of the leg before workers are "
                             "taken for its windows (starts_from_both_ends)")
        return starts_from_both_ends(context, integrator, states, temperature_K, timestep_fs, settings, decoupled_end,
                                     mover, interval_steps)
    if decoupled_end["states"] != [state.to_dict() for state in states]:
        raise ValueError("the starts from the decoupled end were made for other windows than these")
    return decoupled_end


def precalculation_starts(context, integrator, states: list, temperature_K: float, timestep_fs: float,
                          settings: AlsSettings, pool=None, mover=None, interval_steps: int = 0,
                          decoupled_end: dict | None = None) -> list:
    """Start configurations of given lambda windows (``states``, in order), made as the first iteration of adaptive
    lambda scheduling makes those of its windows (:func:`adaptive_schedule` with ``start_configurations: walk``):
    a walk through the windows from the Context's current configuration (``settings.walk_ps`` in each), then in each
    window the MD of a window of the precalculation (``settings.equilibration_ps`` and ``settings.window_ps``, as
    many steps as the precalculation integrates, :func:`cufep.steps.precalculation_steps`), with the water moves a
    window of the precalculation makes; the last configuration of each. No energies are recorded and no window is
    added: given windows and windows the precalculation chose then differ in their lambda values alone. With
    ``pool`` the windows run at the same time, else one after another in ``context``.

    ``decoupled_end`` (``lambda_schedule.decoupled_end_start``): the windows of the decoupled side of the leg start
    from the other end (:func:`starts_from_both_ends`, whose result it is where the leg has workers); the windows
    before them start from the walk as above. Each decoupled-side window then integrates the MD left to it
    (:func:`decoupled_end_steps`), all windows at the same time."""
    from cufep.steps import md_steps, precalculation_steps

    equilibration_steps, n_samples, steps_per_sample = precalculation_steps(
        settings.window_ps, settings.equilibration_ps, settings.sample_interval_ps, timestep_fs)
    whole = equilibration_steps + n_samples * steps_per_sample

    def task(i: int, config, steps: int) -> dict:
        # nothing is recorded: the whole MD of the window is integrated in one go
        return {"state": states[i].to_dict(), "protocol": states[i].protocol, "config": config, "stages": [],
                "candidates": 2, "temperature_K": temperature_K, "equilibration_steps": int(steps), "n_samples": 0,
                "steps_per_sample": 1}

    if decoupled_end is None:
        starts = walk_starts(context, integrator, states, md_steps(settings.walk_ps, timestep_fs),
                             _snapshot(context, mover), mover)
        tasks = [task(i, c, whole) for i, c in enumerate(starts)]
    else:
        made = made_from_both_ends(context, integrator, states, temperature_K, timestep_fs, settings, decoupled_end,
                                   pool, mover, interval_steps)
        bound = len(states) - made["windows"]
        # (a window from the end integrates its equilibration and its recorded MD in one go as well)
        tasks = [task(i, c, whole if i < bound else made["steps"]["window"]) for i, c in enumerate(made["starts"])]
    return [d["config"] for d in run_tasks(context, integrator, tasks, whole, pool, mover, interval_steps)]


def decoupled_end_steps(settings: AlsSettings, timestep_fs: float, n_windows: int, end_md_ps: float | None) -> dict:
    """The MD steps of ``lambda_schedule.decoupled_end_start`` for ``n_windows`` decoupled-side windows: ``end``,
    the MD in the last window before the walk back; ``window``, the MD of each of those windows after it, and
    ``equilibration``, how much of that is before the MD a precalculation records.
    ``end_md_ps`` None (``pooled``): the windows give up the equilibration of a window of the precalculation
    (``settings.equilibration_ps``), the sum of it is the MD at the end, and each then runs ``window_ps`` alone,
    so the leg integrates what it does without the setting but for the walk back. A number: that much MD at the
    end, and the windows keep their equilibration."""
    from cufep.steps import md_steps, precalculation_steps

    equilibration_steps, n_samples, steps_per_sample = precalculation_steps(
        settings.window_ps, settings.equilibration_ps, settings.sample_interval_ps, timestep_fs)
    sampled = n_samples * steps_per_sample
    if end_md_ps is None:
        return {"end": int(n_windows) * equilibration_steps, "window": sampled, "equilibration": 0}
    return {"end": md_steps(float(end_md_ps), timestep_fs), "window": equilibration_steps + sampled,
            "equilibration": equilibration_steps}


def decoupled_end_md_ps(settings: AlsSettings, timestep_fs: float, n_windows: int, end_md_ps: float | None) -> dict:
    """What the record of start configurations says of windows started from the decoupled end
    (:func:`precalculation_starts` with ``decoupled_end``), as integrated (ps): how many windows, the MD at the
    end, the walk back in each window but the last, and the MD each of them then ran."""
    from cufep.steps import md_steps

    steps, ps = decoupled_end_steps(settings, timestep_fs, n_windows, end_md_ps), float(timestep_fs) / 1000.0
    return {"windows": int(n_windows), "end_md_ps": steps["end"] * ps,
            "walk_back_ps": md_steps(settings.walk_ps, timestep_fs) * ps, "window_md_ps": steps["window"] * ps}


def precalculation_md_ps(settings: AlsSettings, timestep_fs: float) -> dict:
    """The MD one window gets where its start configuration is made by :func:`precalculation_starts`, as
    integrated (ps): its part of the walk and the MD of a window of the precalculation."""
    from cufep.steps import md_steps, precalculation_steps

    equilibration_steps, n_samples, steps_per_sample = precalculation_steps(
        settings.window_ps, settings.equilibration_ps, settings.sample_interval_ps, timestep_fs)
    ps = float(timestep_fs) / 1000.0
    return {"walk_ps": md_steps(settings.walk_ps, timestep_fs) * ps,
            "window_md_ps": (equilibration_steps + n_samples * steps_per_sample) * ps}


def adaptive_schedule(context, integrator, stages: list[str], temperature_K: float, timestep_fs: float,
                      settings: AlsSettings | None = None, log=print, pool=None, mover=None,
                      interval_steps: int = 0, decoupled_end: dict | None = None):
    """Adaptive lambda scheduling for one leg, starting from the Context's current configuration.

    The windows of the first iteration get their start configurations as
    ``settings.start_configurations`` says: from a walk through them in ``context`` (``walk_ps``
    of MD in each, in order), or each from the last configuration of the window before it. A
    window that a later iteration adds starts from the last configuration of the nearest window
    that had been run before that iteration. With ``pool`` (an object whose ``run(tasks)``
    executes :func:`run_window` tasks concurrently, e.g. on several GPUs) windows that have their
    start configurations run at the same time; without it they run one after another in
    ``context``. What a window starts from and how much MD it gets is the same either way (until
    2026-11-22 a leg without a pool made every window start from the end of the one before it,
    so that the number of workers a leg happened to get decided how its windows were started).

    ``decoupled_end`` (``lambda_schedule.decoupled_end_start`` of an absolute complex leg; ``sterics_at_most`` and
    ``end_md_ps``): the windows of the first iteration that are on the decoupled side of the leg
    (:func:`decoupled_side`) start from MD at its decoupled end and a walk back from it, as given windows do
    (:func:`starts_from_both_ends`, whose result it is where the leg has workers: those starts are made in the process
    of the leg before the workers are taken), and record their energies after that, all windows of the first
    iteration at the same time. The rule of the paper is applied to those
    energies as to any; a window it adds starts from the nearest window that had been run, as always, which on the
    decoupled side is one that started from that end. The record of the schedule says how many windows started so
    and with how much MD (``decoupled_end_start``).

    Returns ``(schedule, configurations)`` with one ``(positions_nm, box_nm, velocities)``
    tuple per window: the last configuration of that window's precalculation run.
    """

    s = settings or AlsSettings()
    if s.placement not in ("overlap", "bar"):
        raise ValueError(f"unknown adaptive placement method {s.placement!r}")
    bar_only = s.placement == "bar"
    if not bar_only and (s.bar_iterations or s.bar_options):
        raise ValueError("overlap placement does not use bar_iterations or bar_options")
    if bar_only and (type(s.bar_iterations) is not int or s.bar_iterations < 1):
        raise ValueError("BAR placement requires a positive integer bar_iterations")
    if s.overlap_matrix not in ("stage", "pair"):
        raise ValueError(f"overlap_matrix is 'stage' or 'pair', not {s.overlap_matrix!r}")
    if s.start_configurations not in START_CONFIGURATIONS:
        raise ValueError(f"start_configurations is one of {', '.join(START_CONFIGURATIONS)}, "
                         f"not {s.start_configurations!r}")
    if decoupled_end is not None and s.start_configurations != "walk":
        raise ValueError("windows start from the decoupled end beside a walk from the coupled end "
                         f"(start_configurations: walk), not with {s.start_configurations!r}")
    by_pair = s.overlap_matrix == "pair"
    params = context.getParameters()
    stages = [st for st in (canonical_stage(x) for x in stages) if stage_parameter(st) in params]
    if not stages:
        raise ValueError("the Context has no alchemical parameters")
    top = s.candidates - 1
    from cufep.steps import md_steps, precalculation_steps

    equilibration_steps, n_samples, steps_per_sample = precalculation_steps(
        s.window_ps, s.equilibration_ps, s.sample_interval_ps, timestep_fs)

    def node(k: int, idx: int) -> tuple[int, int]:
        """The window at the end of a stage is the window at the start of the next one."""
        return (k + 1, 0) if (idx == top and k + 1 < len(stages)) else (k, idx)

    def path(nd: tuple[int, int]) -> float:
        return nd[0] + nd[1] / top

    indexed = s.rest2_schedule != "lambda_linear" and s.rest2_scale > 1
    hybrid_states = {}
    targets = {}

    def state_of(nd: tuple[int, int]):
        if hybrid_states:
            return hybrid_states[nd]
        return state_at(stages[nd[0]], nd[1] / top, stages, s.rest2_scale, s.path)

    windows = {k: initial_window_indices(s.initial_windows.get(name, 3), s.candidates)
               for k, name in enumerate(stages)}
    first = {k: list(v) for k, v in windows.items()}
    runs: dict[tuple[int, int], dict] = {}
    start = _snapshot(context, mover)

    def task_for(nd: tuple[int, int], config) -> dict:
        member = [stages[k] for k in range(len(stages)) if nd in (node(k, 0), node(k, top)) or nd[0] == k]
        return {"state": state_of(nd).to_dict(), "config": config, "stages": member, "candidates": s.candidates,
                "temperature_K": temperature_K, "equilibration_steps": equilibration_steps, "n_samples": n_samples,
                "steps_per_sample": steps_per_sample, "leg_stages": list(stages), "rest2_scale": s.rest2_scale,
                "path": s.path, **targets,
                **({"gamd": s.gamd, "progress": path(nd) / len(stages)} if s.gamd else {}),
                "protocol": protocol_of_stages(stages)}

    def nearest(nd: tuple[int, int]):
        return runs[min(runs, key=lambda other: abs(path(other) - path(nd)))]["config"] if runs else start

    concurrent = []                              # the numbers of windows a pool was given at a time
    whole = equilibration_steps + n_samples * steps_per_sample
    from_the_end: dict = {}                      # windows started from the decoupled end, as the record says it

    def run(tasks: list[dict]) -> list:
        """Run windows whose start configurations are known: at the same time, or one by one (with the water
        relocation moves of a window, where this process runs it; a pool's workers have their own)."""
        if pool is not None:
            concurrent.append(len(tasks))
        return run_tasks(context, integrator, tasks, whole, pool, mover, interval_steps)

    def run_from(todo: list[tuple[int, int]], starts: list) -> None:
        for nd, result in zip(todo, run([task_for(nd, config) for nd, config in zip(todo, starts)])):
            runs[nd] = result

    def run_from_the_walk(todo: list[tuple[int, int]]) -> None:
        """The first iteration: a short walk gives the starts; with ``decoupled_end`` it gives those of the windows
        before the decoupled side, and the others start from MD at the decoupled end."""
        states = [state_of(nd) for nd in todo]
        if decoupled_end is None:
            run_from(todo, walk_starts(context, integrator, states, md_steps(s.walk_ps, timestep_fs), start, mover))
            return
        made = made_from_both_ends(context, integrator, states, temperature_K, timestep_fs, s, decoupled_end, pool,
                                   mover, interval_steps)
        n, bound = made["windows"], len(todo) - made["windows"]
        tasks = [task_for(nd, config) for nd, config in zip(todo, made["starts"])]
        for task in tasks[bound:]:
            task["equilibration_steps"] = int(made["steps"]["equilibration"])
        for nd, result in zip(todo, run(tasks)):
            runs[nd] = result
        from_the_end.update({"sterics_at_most": float(decoupled_end["sterics_at_most"]),
                             **decoupled_end_md_ps(s, timestep_fs, n, decoupled_end.get("end_md_ps")),
                             "windows_of": "the first iteration of the precalculation"})
        log(f"lambda schedule: the last {n} windows of the first iteration (electrostatics off, lambda_sterics at "
            f"most {from_the_end['sterics_at_most']:g}) started from {from_the_end['end_md_ps']:g} ps of MD at the "
            "decoupled end and a walk back from it")

    def run_all(todo: list[tuple[int, int]]) -> None:
        if runs:                                          # a later iteration: from what had been run before it
            run_from(todo, [nearest(nd) for nd in todo])
        elif s.start_configurations == "walk":            # first iteration: a short walk gives the starts
            run_from_the_walk(todo)
        else:                                             # first iteration: each from the end of the one before
            # run where every other window is run (a pool, if there is one): its workers make the
            # water relocation moves of a window (review of 723b12f: these windows ran in the
            # Context of the leg, which has no mover when a pool has them)
            config = start
            for nd in todo:
                run_from([nd], [config])
                config = runs[nd]["config"]

    def total_windows() -> int:
        return len({node(k, i) for k in windows for i in windows[k]})

    records, status = [], {k: "running" for k in windows}
    bar_history, remaining = [], dict.fromkeys(windows, s.bar_iterations)
    #: the persistent ID of every window the precalculation has made: those of its start 0, 1, ... in their
    #: order, each window an iteration adds the next number (a window that is taken up again has the one it had)
    ids: dict[tuple[int, int], int] = {}
    ladder_ids = {}
    iteration = simulated = 0
    previous = set()
    while True:
        iteration += 1
        # A pure BAR move back to a discarded window gets fresh samples and retains its state ID.
        current = {node(k, i) for k in windows for i in windows[k]}
        todo = sorted(current - (previous if bar_only else set(runs)), key=path)
        previous = current
        if indexed or s.lambda_path != "openfe" and not hybrid_states:
            from cufep.rbfe.states import MORPH, hybrid_states_from_lambdas

            if stages != [MORPH]:
                raise ValueError("a hybrid ladder requires the morph stage")
            indices = windows[0] if indexed else range(s.candidates)
            states = hybrid_states_from_lambdas([i / top for i in indices], s.rest2_scale,
                                                lambda_path=s.lambda_path, rest2_schedule=s.rest2_schedule)
            hybrid_states = {(0, i): st for i, st in zip(indices, states, strict=True)}
            targets = {"hybrid_targets": [st.to_dict() for st in states]}
            if indexed:
                # The old reduced potentials have columns for the old temperatures only. Keep
                # their last configurations as starts but resample the full updated ladder.
                targets["candidate_indices"] = list(indices)
                todo = sorted(current, key=path)
        for nd in todo:
            if indexed:
                ids[nd] = ladder_ids.setdefault(hybrid_states[nd], len(ladder_ids))
            elif nd not in ids:
                ids[nd] = new_state_id(ids.values())
        run_all(todo)
        simulated += len(todo)
        changed = False
        for k, name in enumerate(stages):
            if status[k] != "running":
                continue
            members = [runs[node(k, i)] for i in windows[k]]
            if s.gamd:
                energies = gamd_schedule.cross_energies(name, windows[k], members, 1 / (R_GAS * temperature_K))
            else:
                energies = [run["energies"][name] for run in members]
            if bar_only:
                from cufep.alchemy.bar_placement import bar_only_step

                proposed, detail = bar_only_step(energies, windows[k], name, remaining[k], **(s.bar_options or {}))
                bar_history.append({"stage": name, "iteration": iteration, **detail})
                if proposed != windows[k]:
                    remaining[k] -= 1
                    windows[k] = proposed
                    changed = True
                    log(f"lambda schedule, {name}: BAR redistribution on candidate grid: {proposed}")
                    continue
                status[k] = detail["status"]
                records.append({"iteration": iteration, "stage": name, "status": status[k],
                                "lambda": [round(i / top, 6) for i in windows[k]],
                                "max_over_mean": detail["max_over_mean"]})
                log(f"lambda schedule, {name}: BAR {status[k]}, {len(windows[k])} windows, "
                    f"max/mean uncertainty {detail['max_over_mean']:.3f}")
                continue
            # the element of the matrix of the windows of the stage is always recorded (from the
            # samples of the precalculation; the analysis of the production checks the matrix of all
            # windows of the leg from its own samples); the rule reads it, or each pair alone
            sup = stage_overlap(energies, windows[k])
            read = pair_overlap(energies, windows[k]) if by_pair else sup
            new, rec = als_step(windows[k], read, s.overlap_threshold, room=s.max_windows - total_windows())
            rec = {"iteration": iteration, "stage": name,
                   "lambda": [round(i / top, 6) for i in rec.pop("windows")],
                   "superdiagonal": [round(float(v), 4) for v in sup],
                   **({"pair_overlap": [round(float(v), 4) for v in read]} if by_pair else {}),
                   "bad_sections": [[round(a / top, 6), round(b / top, 6)] for a, b in rec.pop("bad_sections")],
                   "status": rec["status"],
                   **({"section": [round(v / top, 6) for v in rec["section"]],
                       "new_lambda": [round(v / top, 6) for v in rec["new_windows"]]} if new is not None else {})}
            records.append(rec)
            if new is None:
                status[k] = rec["status"]
                log(f"lambda schedule, {name}: {len(windows[k])} windows, {rec['status']} "
                    f"(lowest overlap {min(rec['pair_overlap' if by_pair else 'superdiagonal']):.3f}"
                    + (f" of a pair alone, {min(rec['superdiagonal']):.3f} in the matrix of the stage)"
                       if by_pair else ")"))
            else:
                log(f"lambda schedule, {name}: iteration {iteration}, overlap at or below {s.overlap_threshold:g} "
                    f"between {rec['section'][0]:g} and {rec['section'][1]:g}; running {rec['new_lambda']}")
                windows[k] = new
                changed = True
        if not changed:
            break
    notes = []
    for k, name in enumerate(stages):
        if bar_only and status[k] != "balanced":
            notes.append(f"BAR placement in {name} stopped before the uncertainties were balanced: {status[k]}")
        elif status[k] == "saturated":
            notes.append(f"adaptive lambda scheduling could not reach the overlap threshold in the {name} stage: "
                         f"the windows there are already one candidate apart")
        elif status[k] == "max_windows":
            notes.append(f"adaptive lambda scheduling stopped in the {name} stage at the limit of "
                         f"{s.max_windows} windows with neighbouring windows still below the overlap threshold")
    values = {name: [i / top for i in windows[k]] for k, name in enumerate(stages)}
    # the windows of the schedule in its order (the window at the end of a stage is the first of the next)
    final = [node(k, i) for k in range(len(stages)) for j, i in enumerate(windows[k]) if not (k > 0 and j == 0)]
    placement = ({"method": "bar"} if bar_only else
                 {"method": "adaptive lambda scheduling", "overlap_threshold": s.overlap_threshold,
                  "overlap_matrix": s.overlap_matrix})
    schedule = _assemble(stages, values, "adaptive", s.rest2_scale, path=_path_of(s), notes=notes,
                         lambda_path=s.lambda_path, rest2_schedule=s.rest2_schedule,
                         state_ids=[ids[nd] for nd in final],
                         provenance={**placement,
                                     **({"bar_options": dict(s.bar_options)} if s.bar_options else {}),
                                     **({"bar_iterations": s.bar_iterations, "bar_history": bar_history}
                                        if s.bar_iterations else {}),
                                     "candidates": s.candidates, "window_ps": s.window_ps,
                                     "equilibration_ps": s.equilibration_ps,
                                     "sample_interval_ps": s.sample_interval_ps,
                                     # the MD each window ran: whole sample intervals, as many as are
                                     # nearest to window_ps (precalculation_steps), and its equilibration
                                     "window_ps_integrated": n_samples * steps_per_sample * float(timestep_fs) / 1000.0,
                                     "equilibration_ps_integrated": equilibration_steps * float(timestep_fs) / 1000.0,
                                     # how the windows of the first iteration were started, and
                                     # whether two or more windows were given to workers at the
                                     # same time in some iteration (which changes nothing of what a
                                     # window starts from)
                                     "start_configurations": s.start_configurations,
                                     **({"walk_ps": s.walk_ps} if s.start_configurations == "walk" else {}),
                                     # the windows of the first iteration that started from MD at the decoupled
                                     # end (lambda_schedule.decoupled_end_start), with that MD as integrated
                                     **({"decoupled_end_start": dict(from_the_end)} if from_the_end else {}),
                                     "windows_run_concurrently": any(n > 1 for n in concurrent),
                                     # the start, as a number per stage and as its lambda values
                                     "initial_windows": {n: len(first[k]) for k, n in enumerate(stages)},
                                     "initial_lambda": {n: [round(i / top, 6) for i in first[k]]
                                                        for k, n in enumerate(stages)},
                                     "windows_simulated": simulated, "iterations": records})
    if s.gamd:
        gamd_schedule.freeze(schedule, s.gamd, [runs[nd] for nd in final], simulated - 2)
    configs = [runs[nd]["config"] for nd in final]
    log(f"lambda schedule: {len(schedule.states)} windows ("
        + ", ".join(f"{name} {len(windows[k])}" for k, name in enumerate(stages))
        + f"), {simulated} window runs of {s.window_ps:g} ps in {iteration} iteration(s)")
    return schedule, configs


def placement_steps(settings: AlsSettings, timestep_fs: float) -> tuple[int, int, int]:
    """The MD of one window in each of the two placements of :func:`length_schedule`: half the equilibration and
    half the recorded MD of a window of the precalculation, as (equilibration steps, samples, steps per sample;
    two samples at least, as in every window of a precalculation). Two such stretches are the MD a window of the
    precalculation gets (to a sample, where the recorded MD is an odd number of sample intervals)."""
    from cufep.steps import precalculation_steps

    return precalculation_steps(settings.window_ps / 2.0, settings.equilibration_ps / 2.0,
                                settings.sample_interval_ps, timestep_fs)


def length_schedule(context, integrator, stages: list[str], temperature_K: float, timestep_fs: float,
                    settings: AlsSettings, first: dict[str, list[float]], log=print, pool=None, mover=None,
                    interval_steps: int = 0):
    """Lambda windows of one leg placed at equal steps of the thermodynamic length of each stage, their number
    fixed (``lambda_schedule.mode: thermodynamic_length``; :mod:`cufep.alchemy.thermodynamic_length`), starting
    from the Context's current configuration.

    ``first``: the lambda values each stage starts with, which must be candidates. In the first placement a walk
    goes through these windows (``walk_ps`` in each, as the first iteration of adaptive lambda scheduling walks)
    and each runs half the MD of a window of the precalculation (:func:`placement_steps`), recording the energies
    at the candidates of its stages. From them: the standard deviation of the gradient in every window, the
    length of every stage, and as many lambda values per stage at equal steps of it; the two ends of a stage
    stay. In the second placement every window runs the other half of that MD at its new value, from the last
    configuration of the window of the first placement that is nearest to it in its stage (the windows at the
    ends of a stage go on from their own). No window is added or removed, and a window gets the MD a window of
    the precalculation gets.

    Returns ``(schedule, configurations)``, one configuration per window: the last one of its second run."""
    from cufep.alchemy.candidates import candidate_indices
    from cufep.alchemy.thermodynamic_length import equal_length_values, gradient_sd, integrated_length
    from cufep.steps import md_steps

    s = settings
    params = context.getParameters()
    stages = [st for st in (canonical_stage(x) for x in stages) if stage_parameter(st) in params]
    if not stages:
        raise ValueError("the Context has no alchemical parameters")
    top = s.candidates - 1
    equilibration_steps, n_samples, steps_per_sample = placement_steps(s, timestep_fs)
    indices = {k: candidate_indices(first[name], s.candidates) for k, name in enumerate(stages)}

    def node(k: int, idx: int) -> tuple[int, int]:
        """The window at the end of a stage is the window at the start of the next one."""
        return (k + 1, 0) if (idx == top and k + 1 < len(stages)) else (k, idx)

    def path(nd: tuple[int, int]) -> float:
        return nd[0] + nd[1] / top

    moves = {} if mover is None else {"mover": mover, "interval_steps": interval_steps}
    concurrent = []

    def run(tasks: list[dict]) -> list:
        if pool is not None:
            concurrent.append(len(tasks))
            return pool.run(tasks)
        return [run_window(context, integrator, t, **moves) for t in tasks]

    def task(state, config, member: list[str], samples: int) -> dict:
        return {"state": state.to_dict(), "protocol": state.protocol, "config": config, "stages": member,
                "candidates": s.candidates, "temperature_K": temperature_K,
                "equilibration_steps": equilibration_steps + (0 if samples else n_samples * steps_per_sample),
                "n_samples": samples, "steps_per_sample": steps_per_sample if samples else 1,
                "leg_stages": list(stages), "rest2_scale": s.rest2_scale, "path": s.path}

    # ---- the first placement: the windows that were given, with the energies at the candidates
    nodes = sorted({node(k, i) for k in indices for i in indices[k]}, key=path)
    states = [state_at(stages[nd[0]], nd[1] / top, stages, s.rest2_scale, s.path) for nd in nodes]
    start = _snapshot(context, mover)
    starts = walk_starts(context, integrator, states, md_steps(s.walk_ps, timestep_fs), start, mover)
    members = [[stages[k] for k in range(len(stages)) if nd in (node(k, 0), node(k, top)) or nd[0] == k]
               for nd in nodes]
    done = run([task(state, config, member, n_samples) for state, config, member in zip(states, starts, members)])
    runs = dict(zip(nodes, done))

    # ---- the length of every stage, and the same number of windows at equal steps of it
    values, sds, lengths = {}, {}, {}
    for k, name in enumerate(stages):
        lam = [i / top for i in indices[k]]
        sds[name] = [gradient_sd(runs[node(k, i)]["energies"][name], i, 1.0 / top) for i in indices[k]]
        try:
            values[name] = equal_length_values(lam, sds[name], len(lam))
        except ValueError as exc:
            raise ValueError(f"the lambda windows of the {name} stage cannot be placed by thermodynamic length: "
                             f"{exc}") from exc
        lengths[name] = float(integrated_length(lam, sds[name])[-1])
        log(f"lambda schedule, {name}: {len(lam)} windows placed over a length of {lengths[name]:.2f} kT: "
            + " ".join(f"{v:g}" for v in values[name]))

    # ---- the second placement: every window at its new value, from the nearest window of the first one
    placed, sources = [], []
    for k, name in enumerate(stages):
        for j, value in enumerate(values[name]):
            if k > 0 and j == 0:
                continue                                  # shared with the end of the stage before
            nearest = min(indices[k], key=lambda i, value=value: (abs(i / top - value), i))
            placed.append(state_at(name, value, stages, s.rest2_scale, s.path))
            sources.append(runs[node(k, nearest)]["config"])
    again = run([task(state, config, [], 0) for state, config in zip(placed, sources)])
    ps = float(timestep_fs) / 1000.0
    stretch = (equilibration_steps + n_samples * steps_per_sample) * ps
    schedule = _assemble(stages, values, "thermodynamic_length", s.rest2_scale, path=_path_of(s), provenance={
        "method": "thermodynamic length, the number of lambda windows fixed", "candidates": s.candidates,
        "window_ps": s.window_ps, "equilibration_ps": s.equilibration_ps,
        "sample_interval_ps": s.sample_interval_ps, "walk_ps": s.walk_ps,
        # the MD every window ran in each of the two placements, as integrated, and what was recorded of the first
        "placement_md_ps_integrated": stretch, "samples_of_the_first_placement": int(n_samples),
        "first_lambda": {name: [round(i / top, 6) for i in indices[k]] for k, name in enumerate(stages)},
        "gradient_sd_kT": {name: [round(float(v), 4) for v in sds[name]] for name in stages},
        "length_kT": {name: round(lengths[name], 4) for name in stages},
        "windows_run_concurrently": any(n > 1 for n in concurrent)})
    log(f"lambda schedule: {len(schedule.states)} windows ("
        + ", ".join(f"{name} {len(values[name])}" for name in stages)
        + f"), placed by thermodynamic length; {stretch:g} ps of MD per window in each of two placements")
    return schedule, [d["config"] for d in again]
