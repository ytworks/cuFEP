"""Thermodynamic states and cheap evaluation of all state energies.

A state is the triple (lambda_restraints, lambda_electrostatics, lambda_sterics), and with
REST2 the effective temperature of the hot region relative to that of the run. Where the restraint
is built in parts (a path that switches it on in steps), a state also has lambda_restraint_angles and
lambda_restraint_dihedrals, the coefficients of the two angles and of the three dihedral terms;
lambda_restraints is then that of the distance, and lambda_restraints * G2 below is the three parts with
a coefficient each. Where proper torsions inside the ligand are softened, a state has lambda_torsions,
what is left of them, and the energy has the term lambda_torsions * s * G7 (s = 1 without REST2).
The path for the complex leg is

    A  restraints on      (0,1,1) -> (1,1,1)
    B  charges off        (1,1,1) -> (1,0,1)
    C  Lennard-Jones off  (1,0,1) -> (1,0,0)

and B, C for the solvent leg (no restraint). Electrostatics must be fully off before the
soft-core Lennard-Jones stage starts; there is no soft-core for Coulomb.

Energy decomposition (see ``alchemy/factory.py`` for the force groups):

    U(state) = G0(lambda_elec) + G1(lambda_sterics) + lambda_restraints * G2

G0 is an exact quadratic in lambda_elec (charges scale linearly, and Ewald energies are a
quadratic form in the charges), so three evaluations give it for every state. G1 is
evaluated once per distinct lambda_sterics. This avoids one full parameter update and
energy evaluation per state, which is the expensive path on the cuPotential plugin.

With REST2 (energy scale s = 1 / rest2_scale of the hot region, a = sqrt(s)):

    U(state) = G0(g, a) + G1(lambda_sterics, a) + lambda_restraints * G2 + s * G3

g = lambda_elec * a is the factor of the ligand charges. G0 is an exact quadratic polynomial
in (g, a): charges are linear in g (ligand) and a (hot environment atoms), Lennard-Jones
pairs carry a for each hot atom, and exception pairs s or a. Six evaluations give its six
coefficients. G1 = a * A(lambda_sterics) + a^2 * B(lambda_sterics): ligand atoms are hot, so a
pair with a cold atom carries a and a pair with a hot environment atom a^2; two evaluations
per lambda_sterics. G3 is the energy of the proper torsions inside the hot region.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import ClassVar

import numpy as np
import openmm as mm
import openmm.unit as unit

from cufep.alchemy.factory import (
    LAMBDA_ELECTROSTATICS,
    LAMBDA_RESTRAINT_ANGLES,
    LAMBDA_RESTRAINT_DIHEDRALS,
    LAMBDA_RESTRAINTS,
    LAMBDA_STERICS,
    LAMBDA_TORSIONS,
    MAIN_GROUP,
    PART_PARAMETERS,
    REST2_DQ,
    REST2_DS,
    REST2_GROUP,
    RESTRAINT_GROUP,
    SOFTCORE_FORCE_NAME,
    SOFTCORE_GROUP,
    SOFTENED_GROUP,
)
from cufep.alchemy.gamd import boost_parameters, set_boost
from cufep.engine.protocol import ABFE, canonical_stage, rest2_scale_along_leg
from cufep.sampling import gamd

R_GAS = 8.31446261815324e-3            # kJ/mol/K
BAR_NM3_TO_KJ_MOL = 0.0602214076       # 1 bar nm^3 in kJ/mol
_KJ = unit.kilojoule_per_mole


@dataclass(frozen=True)
class AlchemicalState:
    #: the protocol of the state (cufep.engine.protocol)
    protocol: ClassVar[str] = ABFE
    lambda_restraints: float = 1.0
    lambda_electrostatics: float = 1.0
    lambda_sterics: float = 1.0
    #: REST2: effective temperature of the hot region relative to the temperature of the run
    #: (T_hot / T, the meaning of SOMD2's rest2_scale); 1 is the physical Hamiltonian
    rest2_scale: float = 1.0
    #: the coefficient of the three dihedral terms of the restraint, where it is not that of the rest
    #: of the restraint (a path that switches the restraint on in parts; `lambda_restraints` is then
    #: the coefficient of the distance). None: the dihedrals have `lambda_restraints`, as in every state
    #: written before the parts existed
    lambda_restraint_dihedrals: float | None = None
    #: what is left of the softened proper torsions inside the ligand (1: the force field's, as in
    #: every state written before torsions could be softened)
    lambda_torsions: float = 1.0
    #: the coefficient of the two angles of the restraint, where it is not `lambda_restraints` (a path that
    #: switches the restraint on in parts). None: the angles have `lambda_restraints`, as in every state written
    #: before the angles had a coefficient of their own (issue #37; the first version of the path `staged`
    #: switched them on with the distance)
    lambda_restraint_angles: float | None = None

    gamd: gamd.Boost | None = None

    def __post_init__(self) -> None:
        gamd.check_state(self)
        # one way of writing a state: a part with the coefficient of the distance is not named
        for name in ("lambda_restraint_dihedrals", "lambda_restraint_angles"):
            if getattr(self, name) is not None and getattr(self, name) == self.lambda_restraints:
                object.__setattr__(self, name, None)

    @property
    def rest2_energy_scale(self) -> float:
        """s = T / T_hot, the factor of the energy inside the hot region."""
        return 1.0 / self.rest2_scale

    @property
    def restraint_dihedrals(self) -> float:
        """The coefficient of the three dihedral terms of the restraint."""
        return self.lambda_restraints if self.lambda_restraint_dihedrals is None else self.lambda_restraint_dihedrals

    @property
    def restraint_angles(self) -> float:
        """The coefficient of the two angles of the restraint."""
        return self.lambda_restraints if self.lambda_restraint_angles is None else self.lambda_restraint_angles

    def as_parameters(self) -> dict[str, float]:
        s = self.rest2_energy_scale
        a = math.sqrt(s)
        return {LAMBDA_RESTRAINTS: self.lambda_restraints,
                LAMBDA_RESTRAINT_ANGLES: self.restraint_angles,
                LAMBDA_RESTRAINT_DIHEDRALS: self.restraint_dihedrals,
                LAMBDA_TORSIONS: self.lambda_torsions,
                # the ligand is hot: its charges carry sqrt(s) on top of lambda
                LAMBDA_ELECTROSTATICS: self.lambda_electrostatics * a,
                LAMBDA_STERICS: self.lambda_sterics,
                REST2_DQ: a - 1.0, REST2_DS: s - 1.0}

    def coefficients(self) -> dict[str, float]:
        """Every coefficient of the state by its name, those that are not written too: two states are the
        same Hamiltonian if these agree."""
        return {"lambda_restraints": self.lambda_restraints, "lambda_restraint_angles": self.restraint_angles,
                "lambda_restraint_dihedrals": self.restraint_dihedrals,
                "lambda_electrostatics": self.lambda_electrostatics, "lambda_sterics": self.lambda_sterics,
                "lambda_torsions": self.lambda_torsions, "rest2_scale": self.rest2_scale,
                **(boost_parameters(self.gamd) if self.gamd else {})}

    def to_dict(self) -> dict:
        """The state as it is written. A coefficient that is not there is not written, so a state
        without it is written as before the coefficient existed."""
        d = gamd.state_dict(self)
        for name in ("lambda_restraint_dihedrals", "lambda_restraint_angles"):
            if d[name] is None:
                del d[name]
        if d["lambda_torsions"] == 1.0:
            del d["lambda_torsions"]
        return d


def restraint_coefficients(state) -> tuple[float, float, float]:
    """The coefficients of the distance, the two angles and the three dihedrals of the restraint in ``state``,
    an :class:`AlchemicalState` or a state as it is written (a dict): a part a state does not name has the
    coefficient of the distance, and a state without ``lambda_restraints`` has the whole restraint, as every state
    written before the coefficient existed. The one reader of them for the run and every reading of samples."""
    if isinstance(state, AlchemicalState):
        return state.lambda_restraints, state.restraint_angles, state.restraint_dihedrals
    distance = float(state.get("lambda_restraints", 1.0))
    return (distance, float(state.get("lambda_restraint_angles", distance)),
            float(state.get("lambda_restraint_dihedrals", distance)))


#: Stages of a leg, in the order in which they are passed. The names are those of
#: A3FE: restrain (restraint off -> on), discharge (charges on -> off), vanish (LJ on -> off).
STAGES_COMPLEX = ("restrain", "discharge", "vanish")
STAGES_SOLVENT = ("discharge", "vanish")
#: a global parameter that a System has if it can pass through the stage (adaptive lambda scheduling
#: leaves out a stage whose parameter the Context does not have)
STAGE_PARAMETER = {"restrain": LAMBDA_RESTRAINTS, "discharge": LAMBDA_ELECTROSTATICS, "vanish": LAMBDA_STERICS}


def stage_state(stage: str, lam: float, stages=None, rest2_scale: float = 1.0) -> AlchemicalState:
    """State at lambda ``lam`` of one stage (0 = start of the stage, 1 = its end).

    With REST2 (``rest2_scale`` above 1, the scale in the middle of the leg) the stages of the
    leg are needed too, since the scale of a state depends on where it is along the leg.
    """
    lam = float(min(1.0, max(0.0, lam)))
    stage = canonical_stage(stage)
    if stage not in STAGE_PARAMETER:
        raise ValueError(f"'{stage}' is not a stage of the ABFE")
    if stage == "restrain":
        state = AlchemicalState(lam, 1.0, 1.0)
    elif stage == "discharge":
        state = AlchemicalState(1.0, 1.0 - lam, 1.0)
    else:
        state = AlchemicalState(1.0, 0.0, 1.0 - lam)
    if rest2_scale != 1.0:
        if stages is None:
            raise ValueError("the stages of the leg are needed to place a REST2 scale")
        state = replace(state, rest2_scale=rest2_scale_along_leg(stages, stage, lam, rest2_scale))
    return state


def validate_states(states: list[AlchemicalState]) -> None:
    if not all(isinstance(s, AlchemicalState) for s in states):
        raise ValueError("the states are not all states of the ABFE")
    if len(states) < 2:
        raise ValueError("at least two thermodynamic states are needed")
    for s in states:
        for v in (*restraint_coefficients(s), s.lambda_electrostatics, s.lambda_sterics, s.lambda_torsions):
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"lambda outside [0, 1] in {s}")
        if s.lambda_sterics < 1.0 and s.lambda_electrostatics > 0.0:
            raise ValueError(f"{s}: electrostatics must be fully off before sterics are scaled "
                             "(the soft-core potential covers Lennard-Jones only)")
        if s.rest2_scale < 1.0:
            raise ValueError(f"{s}: rest2_scale must be at least 1")
    for s in (states[0], states[-1]):
        if s.gamd is not None:
            raise ValueError("GaMD must be off in the first and last states")
        if abs(s.rest2_scale - 1.0) > 1e-9:
            raise ValueError("REST2 scaling must be off (rest2_scale 1) in the first and in the last state")


def set_state(context: mm.Context, state: AlchemicalState) -> None:
    known = context.getParameters()
    if state.rest2_scale != 1.0 and REST2_DS not in known:
        raise ValueError("the state has a REST2 scale but the System was built without REST2")
    # (a state of another protocol, which is set here too, has none of the coefficients below)
    for name, parameter, what in (("lambda_restraint_dihedrals", LAMBDA_RESTRAINT_DIHEDRALS, "dihedrals"),
                                  ("lambda_restraint_angles", LAMBDA_RESTRAINT_ANGLES, "angles")):
        if getattr(state, name, None) is not None and parameter not in known:
            raise ValueError(f"the state has a coefficient of its own for the {what} of the restraint but the "
                             "System has no restraint built in parts")
    if getattr(state, "lambda_torsions", 1.0) != 1.0 and LAMBDA_TORSIONS not in known:
        raise ValueError("the state softens torsions of the ligand but the System was built without softened torsions")
    if "gamd_ligand_k" in known or getattr(state, "gamd", None) is not None:
        set_boost(context, state.gamd)
    for name, value in state.as_parameters().items():
        if name in known:
            context.setParameter(name, float(value))


#: (g, a) at which the main group is evaluated to get its quadratic polynomial with REST2
_MAIN_DESIGN = ((0.0, 1.0), (0.5, 1.0), (1.0, 1.0), (0.0, 0.5), (1.0, 0.5), (0.0, 0.75))


def _main_basis(g, a) -> np.ndarray:
    g, a = np.asarray(g, dtype=float), np.asarray(a, dtype=float)
    return np.stack([np.ones_like(g), g, g * g, a, a * a, g * a], axis=-1)


_MAIN_SOLVE = np.linalg.inv(_main_basis(*np.array(_MAIN_DESIGN).T))


class StateEnergyEvaluator:
    """Reduced potentials of the Context's current configuration at every state."""

    def __init__(self, context: mm.Context, states: list[AlchemicalState], temperature_K: float,
                 pressure_bar: float | None) -> None:
        self.context = context
        self.states = list(states)
        self.beta = 1.0 / (R_GAS * temperature_K)
        self.pressure_bar = pressure_bar
        params = context.getParameters()
        self.has_restraint = LAMBDA_RESTRAINTS in params
        self.has_elec = LAMBDA_ELECTROSTATICS in params
        self.has_sterics = LAMBDA_STERICS in params
        self.has_rest2 = REST2_DS in params
        self._le = np.array([s.lambda_electrostatics for s in self.states])
        self._ls = np.array([s.lambda_sterics for s in self.states])
        self._lr = np.array([s.lambda_restraints for s in self.states])
        #: the restraint in parts: the coefficients of the two angles and of the three dihedral terms
        self.has_restraint_parts = LAMBDA_RESTRAINT_DIHEDRALS in params
        self._la = np.array([s.restraint_angles for s in self.states])
        self._lp = np.array([s.restraint_dihedrals for s in self.states])
        if not self.has_restraint_parts and any(s.lambda_restraint_dihedrals is not None
                                                or s.lambda_restraint_angles is not None for s in self.states):
            raise ValueError("states with a coefficient of their own for a part of the restraint need a "
                             "System whose restraint is built in parts")
        if self.has_restraint_parts and LAMBDA_RESTRAINT_ANGLES not in params:
            # a System of the first version of the path staged (the angles with the distance) is not run again
            raise ValueError("the restraint of this System is built in two parts (the angles with the distance), "
                             "as the first version of the path staged built it; it is built in three now")
        #: the softened proper torsions inside the ligand: what is left of them in each state
        self.has_softened = LAMBDA_TORSIONS in params
        self._lt = np.array([s.lambda_torsions for s in self.states])
        if not self.has_softened and np.any(self._lt != 1.0):
            raise ValueError("states that soften torsions of the ligand need a System built with softened torsions")
        self._s = np.array([s.rest2_energy_scale for s in self.states])
        self._a = np.sqrt(self._s)
        self._le_unique = np.unique(self._le)
        self._ls_unique = np.unique(self._ls)
        #: REST2 changes the energies only if some state is scaled
        self.rest2_active = bool(np.any(np.abs(self._s - 1.0) > 1e-12))
        if self.rest2_active and not self.has_rest2:
            raise ValueError("states with a REST2 scale need a System built with REST2")
        self._hot_environment = self.rest2_active and self._has_hot_environment()

    def _has_hot_environment(self) -> bool:
        """Whether the soft-core force has hot atoms on the environment side."""
        system = self.context.getSystem()
        for force in system.getForces():
            if isinstance(force, mm.CustomNonbondedForce) and force.getName() == SOFTCORE_FORCE_NAME:
                names = [force.getPerParticleParameterName(i) for i in range(force.getNumPerParticleParameters())]
                if "hot" not in names:
                    return False
                column = names.index("hot")
                _ligand, environment = force.getInteractionGroupParameters(0)
                return any(force.getParticleParameters(i)[column] != 0.0 for i in environment)
        return False

    def _group(self, group: int) -> float:
        st = self.context.getState(getEnergy=True, groups={group})
        return st.getPotentialEnergy().value_in_unit(_KJ)

    def _set_rest2(self, a: float) -> None:
        self.context.setParameter(REST2_DQ, float(a) - 1.0)
        self.context.setParameter(REST2_DS, float(a) * float(a) - 1.0)

    def main_group(self) -> np.ndarray:
        """G0 at every state."""
        if self.rest2_active:
            values = []
            for g, a in _MAIN_DESIGN:
                self._set_rest2(a)
                if self.has_elec:
                    self.context.setParameter(LAMBDA_ELECTROSTATICS, g)
                values.append(self._group(MAIN_GROUP))
            coefficients = _MAIN_SOLVE @ np.array(values)
            return _main_basis(self._le * self._a, self._a) @ coefficients
        if self.has_rest2:
            self._set_rest2(1.0)
        if not self.has_elec:
            return np.full(len(self.states), self._group(MAIN_GROUP))
        if len(self._le_unique) <= 3:
            table = {}
            for le in self._le_unique:
                self.context.setParameter(LAMBDA_ELECTROSTATICS, float(le))
                table[float(le)] = self._group(MAIN_GROUP)
            return np.array([table[float(le)] for le in self._le])
        g = []
        for le in (0.0, 0.5, 1.0):
            self.context.setParameter(LAMBDA_ELECTROSTATICS, le)
            g.append(self._group(MAIN_GROUP))
        a2 = 2.0 * (g[2] - 2.0 * g[1] + g[0])
        a1 = g[2] - g[0] - a2
        return g[0] + a1 * self._le + a2 * self._le ** 2

    def softcore_group(self) -> np.ndarray:
        if not self.has_sterics:
            return np.zeros(len(self.states))
        if self.has_rest2:
            self._set_rest2(1.0)
        table = {}
        for ls in self._ls_unique:
            self.context.setParameter(LAMBDA_STERICS, float(ls))
            table[float(ls)] = self._group(SOFTCORE_GROUP)
        full = np.array([table[float(ls)] for ls in self._ls])            # at a = 1: A + B
        if not self.rest2_active:
            return full
        if not self._hot_environment:                                      # B = 0: every pair carries a
            return self._a * full
        self._set_rest2(0.5)
        for ls in self._ls_unique:
            self.context.setParameter(LAMBDA_STERICS, float(ls))
            table[float(ls)] = self._group(SOFTCORE_GROUP)
        half = np.array([table[float(ls)] for ls in self._ls])            # at a = 1/2: A/2 + B/4
        self._set_rest2(1.0)
        cold = 4.0 * half - full                                           # A: pairs with a cold atom
        hot = full - cold                                                  # B: pairs with a hot environment atom
        return self._a * cold + self._s * hot

    def rest2_group(self) -> np.ndarray:
        """s * (energy of the proper torsions inside the hot region) at every state."""
        if not self.has_rest2:
            return np.zeros(len(self.states))
        self._set_rest2(1.0)
        return self._s * self._group(REST2_GROUP)

    def softened_group(self) -> np.ndarray:
        """lambda_torsions * s * (energy of the softened torsions of the ligand) at every state; s is
        1 without REST2, and the ligand is in the hot region with it."""
        if not self.has_softened:
            return np.zeros(len(self.states))
        if self.has_rest2:
            self._set_rest2(1.0)
        self.context.setParameter(LAMBDA_TORSIONS, 1.0)
        return self._lt * self._s * self._group(SOFTENED_GROUP)

    def restraint_energy(self) -> float:
        if not self.has_restraint:
            return 0.0
        self.context.setParameter(LAMBDA_RESTRAINTS, 1.0)
        if self.has_restraint_parts:
            self.context.setParameter(LAMBDA_RESTRAINT_ANGLES, 1.0)
            self.context.setParameter(LAMBDA_RESTRAINT_DIHEDRALS, 1.0)
        return self._group(RESTRAINT_GROUP)

    def restraint_parts(self) -> tuple[float, float, float]:
        """The energies of the three parts of the restraint with coefficient 1: the distance, the two angles
        and the three dihedrals. The force is linear in each coefficient."""
        energies = []
        for on in PART_PARAMETERS:
            for name in PART_PARAMETERS:
                self.context.setParameter(name, 1.0 if name == on else 0.0)
            energies.append(self._group(RESTRAINT_GROUP))
        return energies[0], energies[1], energies[2]

    def volume_nm3(self) -> float:
        return self.context.getState().getPeriodicBoxVolume().value_in_unit(unit.nanometer ** 3)

    def reduced_potentials(self, restore: AlchemicalState | None = None) -> tuple[np.ndarray, float]:
        """Return ``(u_k, volume)``; ``restore`` re-applies a state afterwards."""
        try:
            return self._evaluate()
        finally:
            if restore is not None:
                set_state(self.context, restore)

    def _evaluate(self) -> tuple[np.ndarray, float]:
        if self.has_sterics:
            # OpenMM rebuilds the neighbour list of an interaction-group CustomNonbondedForce (the
            # soft-core force) only in a computation that also runs the standard nonbonded kernel.
            # Evaluating the soft-core group on its own after the positions changed would use a
            # stale list (errors of several kT). One evaluation of all groups brings both lists
            # up to date for the current positions; the per-group evaluations below then agree.
            self.context.getState(getEnergy=True)
        energy = self.main_group() + self.softcore_group() + self.rest2_group()
        if self.has_softened:
            energy = energy + self.softened_group()
        if self.has_restraint_parts:
            distance, angles, dihedrals = self.restraint_parts()
            energy = energy + self._lr * distance + self._la * angles + self._lp * dihedrals
        elif self.has_restraint:
            energy = energy + self._lr * self.restraint_energy()
        self.gamd_boost = gamd.add_bias(self.context, self.states, energy)
        volume = self.volume_nm3()
        if self.pressure_bar is not None:
            energy = energy + self.pressure_bar * volume * BAR_NM3_TO_KJ_MOL
        return self.beta * energy, volume


class _Abfe:
    """The protocol of the ABFE (:mod:`cufep.engine.protocol`): the double decoupling of a ligand."""

    name = ABFE
    stages = STAGES_COMPLEX
    stage_parameter = STAGE_PARAMETER

    @staticmethod
    def leg_stages(leg: str) -> tuple[str, ...]:
        return STAGES_COMPLEX if leg == "complex" else STAGES_SOLVENT

    @staticmethod
    def stage_state(stage: str, lam: float, stages=None, rest2_scale: float = 1.0) -> AlchemicalState:
        return stage_state(stage, lam, stages, rest2_scale)

    @staticmethod
    def state_from_dict(d: dict) -> AlchemicalState:
        return AlchemicalState(**gamd.state_args(d))

    @staticmethod
    def evaluator(context, states, temperature_K: float, pressure_bar: float | None) -> "StateEnergyEvaluator":
        return StateEnergyEvaluator(context, states, temperature_K, pressure_bar)

    @staticmethod
    def validate(states) -> None:
        validate_states(states)


PROTOCOL = _Abfe()
