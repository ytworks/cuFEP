"""States of a hybrid System and the cheap evaluation of all their energies.

A state is the position ``lambda_hybrid`` (x) on the one alchemical coordinate of a relative transformation,
from ligand A (0) to ligand B (1), and with REST2 the temperature scale of the hot region. The leg has one
stage, ``morph`` (the name of the stage of Sire's standard_morph schedule, which SOMD2 uses for relative
transformations). By default each lambda of the hybrid System is OpenFE's function of x (the
``LambdaProtocol`` of perses, ``openfe/protocols/openmm_rfe/_rfe_utils/lambdaprotocol.py``):

    lambda_sterics_core = lambda_electrostatics_core = lambda_bonds = lambda_angles = lambda_torsions = x
    lambda_electrostatics_delete = 2x for x < 0.5, else 1      (charges of the unique old atoms off)
    lambda_sterics_insert        = 2x for x < 0.5, else 1      (Lennard-Jones of the unique new atoms on)
    lambda_sterics_delete        = 0 for x < 0.5, else 2(x - 0.5)
    lambda_electrostatics_insert = 0 for x < 0.5, else 2(x - 0.5)

GrandFEP's three intervals for unique atoms and its index-based REST2 ladders can each be
selected independently of window placement. Core and bonded parameters still follow x.
The three electrostatic lambdas of the System carry sqrt(s) with REST2 (``cufep.rbfe.hybrid``).

Energy of all states (``cufep.rbfe.hybrid`` for the groups):

    U(x) = G0(x) + G1(x) + G4(x) + s G5(x) + s G3

G0 holds the NonbondedForce and the Coulomb energy inside the ligand. On the default path in each half the charges are
linear in x (and with REST2 linear in g = x sqrt(s) and a = sqrt(s)), so G0 is an exact quadratic there:
three evaluations per half give it (with REST2 six per half, the quadratic in (g, a) of the ABFE). G1 (the
Lennard-Jones of the ligand with the environment), G4 (core bonds, angles and improper torsions) and G5 (the
Lennard-Jones inside the ligand and the core proper torsions) are evaluated once per distinct x; with REST2
G1 is a A(x) + s B(x) as in the ABFE. G3 holds the proper torsions of the hot region that do not change.

With the perturbed region of REST2 (``cufep.rbfe.hybrid``) the ligand has cold atoms, whose charges are functions
of x without sqrt(s): G0 is then a quadratic in x for each of the powers 0, 1 and 2 of a = sqrt(s), nine numbers per
half from three values of x at three of a; G1 is C(x) + a A(x) (no hot atom in the environment); and the
Lennard-Jones inside the ligand of a hot and a cold atom, G6, carries a: U(x) gains a G6(x).

Co-alchemical waters also use unscaled x, so the nine-term quadratic applies. When REST2
heats the pocket, group 1 then has cold-cold, cold-hot and hot-hot pairs, C(x) + a A(x) + s B(x).
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import openmm as mm
import openmm.unit as unit

from cufep.alchemy.factory import MAIN_GROUP, REST2_DQ, REST2_DS, REST2_GROUP, SOFTCORE_GROUP
from cufep.engine.protocol import HYBRID, canonical_stage, rest2_scale_along_leg
from cufep.rbfe.hybrid import (
    BOUNDARY_GROUP,
    HYBRID_GROUP,
    HYBRID_HOT_GROUP,
    HYBRID_LJ_FORCE_NAME,
    HYBRID_MIXED_GROUP,
    LAMBDA_ANGLES,
    LAMBDA_BONDS,
    LAMBDA_ELECTROSTATICS_CORE,
    LAMBDA_ELECTROSTATICS_CORE_COLD,
    LAMBDA_ELECTROSTATICS_DELETE,
    LAMBDA_ELECTROSTATICS_INSERT,
    LAMBDA_STERICS_CORE,
    LAMBDA_STERICS_DELETE,
    LAMBDA_STERICS_INSERT,
    LAMBDA_TORSIONS,
    STERIC_LAMBDAS,
)
from cufep.sampling import gamd
from cufep.sampling.states import BAR_NM3_TO_KJ_MOL, R_GAS, set_state

_KJ = unit.kilojoule_per_mole
#: the stage of a relative transformation
MORPH = "morph"


def lambda_functions(x: float, *, three_stage: bool = False) -> dict[str, float]:
    """Unscaled hybrid parameters. Only the unique atoms change path under GrandFEP."""
    x = float(x)
    if not 0.0 <= x <= 1.0:
        raise ValueError(f"lambda outside [0, 1]: {x}")
    if three_stage:
        delete = min(1.0, 3.0 * x)
        lj_insert = lj_delete = min(1.0, max(0.0, 3.0 * x - 1.0))
        insert = max(0.0, 3.0 * x - 2.0)
    else:
        delete = lj_insert = 2.0 * x if x < 0.5 else 1.0
        insert = lj_delete = 0.0 if x < 0.5 else 2.0 * (x - 0.5)
    return {LAMBDA_STERICS_CORE: x, LAMBDA_ELECTROSTATICS_CORE: x, LAMBDA_ELECTROSTATICS_CORE_COLD: x,
            LAMBDA_STERICS_INSERT: lj_insert, LAMBDA_STERICS_DELETE: lj_delete,
            LAMBDA_ELECTROSTATICS_INSERT: insert, LAMBDA_ELECTROSTATICS_DELETE: delete,
            LAMBDA_BONDS: x, LAMBDA_ANGLES: x, LAMBDA_TORSIONS: x}


@dataclass(frozen=True)
class HybridState:
    #: the protocol of the state (cufep.engine.protocol)
    protocol: ClassVar[str] = HYBRID
    lambda_hybrid: float = 0.0
    #: REST2: effective temperature of the hot region relative to that of the run (as AlchemicalState)
    rest2_scale: float = 1.0
    gamd: gamd.Boost | None = None
    three_stage: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.three_stage, bool):
            raise ValueError("three_stage must be a boolean")
        gamd.check_state(self)

    @property
    def rest2_energy_scale(self) -> float:
        return 1.0 / self.rest2_scale

    def as_parameters(self) -> dict[str, float]:
        s = self.rest2_energy_scale
        a = math.sqrt(s)
        out = lambda_functions(self.lambda_hybrid, three_stage=self.three_stage)
        for name in (LAMBDA_ELECTROSTATICS_CORE, LAMBDA_ELECTROSTATICS_DELETE, LAMBDA_ELECTROSTATICS_INSERT):
            out[name] = out[name] * a          # the ligand is hot: its charges carry sqrt(s)
        out[REST2_DQ] = a - 1.0
        out[REST2_DS] = s - 1.0
        return out

    def to_dict(self) -> dict:
        data = gamd.state_dict(self)
        if not self.three_stage:
            del data["three_stage"]  # keep existing schedules and checkpoints byte-for-byte compatible
        return data


def rest2_ladder(n_windows: int, rest2_scale: float, schedule: str) -> list[float]:
    """Temperature multipliers for GrandFEP's square_H and linear_H (lambda_opt.py, 5e94f82).

    cuFEP specifies peak T_eff/T, the reciprocal of the minimum k_rest2. Normalize on the
    actual window indices so the requested peak is reached for both odd and even counts.
    """
    if n_windows < 2 or not math.isfinite(rest2_scale) or rest2_scale < 1.0:
        raise ValueError("REST2 needs at least two windows and a finite temperature scale of at least 1")
    i = np.arange(n_windows, dtype=float)
    if schedule == "index_square_h":
        weight = i * (n_windows - 1 - i)
    elif schedule == "index_linear_h":
        weight = np.minimum(i, n_windows - 1 - i)
    else:
        raise ValueError(f"unknown window index REST2 schedule {schedule!r}")
    if rest2_scale == 1.0:
        return [1.0] * n_windows
    if n_windows < 3:
        raise ValueError("REST2 needs an intermediate window")
    weight /= weight.max()
    k = (1.0 - weight) + weight / rest2_scale
    return (1.0 / k).tolist()


def hybrid_states_from_lambdas(windows: Sequence[float], rest2_scale: float, *,
                               lambda_path: str = "openfe", rest2_schedule: str = "lambda_linear") -> list[HybridState]:
    """Build a whole RBFE ladder. Number-based tempering depends on the current count and order."""
    x = np.asarray(windows, dtype=float)
    if x.ndim != 1 or len(x) < 2 or x[0] != 0.0 or x[-1] != 1.0 or not np.all(np.diff(x) > 0):
        raise ValueError("RBFE needs strictly increasing lambda windows from 0 to 1")
    if not math.isfinite(rest2_scale) or rest2_scale < 1.0:
        raise ValueError("REST2 temperature scale must be finite and at least 1")
    if lambda_path not in ("openfe", "grandfep"):
        raise ValueError(f"unknown RBFE lambda path {lambda_path!r}")
    if rest2_schedule == "lambda_linear":
        scales = [rest2_scale_along_leg([MORPH], MORPH, v, rest2_scale) for v in x]
    else:
        scales = rest2_ladder(len(x), rest2_scale, rest2_schedule)
    return [HybridState(float(v), t, three_stage=lambda_path == "grandfep") for v, t in zip(x, scales, strict=True)]


def _three_stage(states: list[HybridState]) -> bool:
    if not states or any(s.three_stage != states[0].three_stage for s in states):
        raise ValueError("the hybrid states use different lambda paths")
    return states[0].three_stage


def validate_hybrid_states(states: list[HybridState]) -> None:
    if not all(isinstance(s, HybridState) for s in states):
        raise ValueError("the states are not all hybrid states")
    if len(states) < 2:
        raise ValueError("at least two thermodynamic states are needed")
    _three_stage(states)
    for s in states:
        if not 0.0 <= s.lambda_hybrid <= 1.0:
            raise ValueError(f"lambda outside [0, 1] in {s}")
        if not math.isfinite(s.rest2_scale) or s.rest2_scale < 1.0:
            raise ValueError(f"{s}: rest2_scale must be finite and at least 1")
    for s in (states[0], states[-1]):
        if s.gamd is not None:
            raise ValueError("GaMD must be off in the first and last states")
        if abs(s.rest2_scale - 1.0) > 1e-9:
            raise ValueError("REST2 scaling must be off (rest2_scale 1) in the first and in the last state")


def _electrostatics(half: int, g: float, a: float) -> dict[str, float]:
    """The three electrostatic parameters as affine functions of (g, a) = (x sqrt(s), sqrt(s)) in one half:
    the first half x <= 0.5, the second x >= 0.5 (both give the same values at x = 0.5); and the lambda of the
    charges of cold core atoms, x = g / a, which a System has with the perturbed region of REST2."""
    cold = {LAMBDA_ELECTROSTATICS_CORE_COLD: g / a}
    if half == 0:
        return {LAMBDA_ELECTROSTATICS_CORE: g, LAMBDA_ELECTROSTATICS_DELETE: 2.0 * g,
                LAMBDA_ELECTROSTATICS_INSERT: 0.0, **cold}
    return {LAMBDA_ELECTROSTATICS_CORE: g, LAMBDA_ELECTROSTATICS_DELETE: a,
            LAMBDA_ELECTROSTATICS_INSERT: 2.0 * g - a, **cold}


#: (g, a) at which the main group is evaluated in a half with REST2 (those of the ABFE, cufep.sampling.states)
_MAIN_DESIGN = ((0.0, 1.0), (0.5, 1.0), (1.0, 1.0), (0.0, 0.5), (1.0, 0.5), (0.0, 0.75))


def _main_basis(g, a) -> np.ndarray:
    g, a = np.asarray(g, dtype=float), np.asarray(a, dtype=float)
    return np.stack([np.ones_like(g), g, g * g, a, a * a, g * a], axis=-1)


_MAIN_SOLVE = np.linalg.inv(_main_basis(*np.array(_MAIN_DESIGN).T))
#: sqrt(s) at which the main group is evaluated in a half when the ligand has cold atoms (the perturbed region of
#: REST2): the charges of the hot atoms are sqrt(s) times a function of x, those of the cold atoms a function of x,
#: so the group is a quadratic in x for each of the powers 0, 1 and 2 of sqrt(s), nine numbers per half, from three
#: values of x at three values of sqrt(s)
_COLD_DESIGN_A = (1.0, 0.75, 0.5)


class HybridEnergyEvaluator:
    """Reduced potentials of the Context's current configuration at every hybrid state."""

    def __init__(self, context: mm.Context, states: list[HybridState], temperature_K: float,
                 pressure_bar: float | None) -> None:
        self.context = context
        self.states = list(states)
        self._three_stage = _three_stage(self.states)
        self.beta = 1.0 / (R_GAS * temperature_K)
        self.pressure_bar = pressure_bar
        params = context.getParameters()
        self.has_rest2 = REST2_DS in params
        self._x = np.array([s.lambda_hybrid for s in self.states])
        self._s = np.array([s.rest2_energy_scale for s in self.states])
        self._a = np.sqrt(self._s)
        self._x_unique = np.unique(self._x)
        self.rest2_active = bool(np.any(np.abs(self._s - 1.0) > 1e-12))
        if self.rest2_active and not self.has_rest2:
            raise ValueError("states with a REST2 scale need a System built with REST2")
        #: The unscaled core lambda belongs to cold ligand atoms or to co-alchemical waters.
        self._cold_core = LAMBDA_ELECTROSTATICS_CORE_COLD in params
        self._hot_environment = self.rest2_active and self._has_hot_environment()
        groups = {f.getForceGroup() for f in context.getSystem().getForces()}
        self._has = {g: g in groups for g in (SOFTCORE_GROUP, REST2_GROUP, HYBRID_GROUP, HYBRID_HOT_GROUP,
                                              HYBRID_MIXED_GROUP, BOUNDARY_GROUP)}

    def _has_hot_environment(self) -> bool:
        for force in self.context.getSystem().getForces():
            if isinstance(force, mm.CustomNonbondedForce) and force.getName() == HYBRID_LJ_FORCE_NAME:
                names = [force.getPerParticleParameterName(i) for i in range(force.getNumPerParticleParameters())]
                if "hot" not in names:
                    return False
                column = names.index("hot")
                environment = force.getInteractionGroupParameters(0)[1]
                return any(force.getParticleParameters(i)[column] != 0.0 for i in environment)
        return False

    def _group(self, group: int) -> float:
        return self.context.getState(getEnergy=True, groups={group}).getPotentialEnergy().value_in_unit(_KJ)

    def _set(self, values: dict[str, float]) -> None:
        for name, value in values.items():
            if name != LAMBDA_ELECTROSTATICS_CORE_COLD or self._cold_core:
                self.context.setParameter(name, float(value))

    def _set_rest2(self, a: float) -> None:
        if self.has_rest2:
            self._set({REST2_DQ: float(a) - 1.0, REST2_DS: float(a) * float(a) - 1.0})

    def _set_x(self, x: float) -> None:
        """Every lambda at ``x`` without REST2 scaling (the charges included)."""
        self._set(lambda_functions(x, three_stage=self._three_stage))

    def main_group(self) -> np.ndarray:
        out = np.empty(len(self.states))
        if self._three_stage:
            # The two-half polynomial below does not hold across 1/3 or 2/3. Evaluate the actual
            # windows directly instead of fitting three quadratics across the three intervals.
            for i, state in enumerate(self.states):
                set_state(self.context, state)
                out[i] = self._group(MAIN_GROUP)
            return out
        halves = (self._x <= 0.5, self._x > 0.5)
        at: dict[tuple[float, float], float] = {}       # (x, sqrt(s)) -> energy: x = 0.5 is in both halves
        for half, members in enumerate(halves):
            if not np.any(members):
                continue
            if self.rest2_active and self._cold_core:
                xs = (0.0, 0.25, 0.5) if half == 0 else (0.5, 0.75, 1.0)
                values = np.empty((3, 3))
                for i, x in enumerate(xs):
                    for j, a in enumerate(_COLD_DESIGN_A):
                        if (x, a) not in at:
                            self._set_rest2(a)
                            self._set(_electrostatics(half, x * a, a))
                            at[x, a] = self._group(MAIN_GROUP)
                        values[i, j] = at[x, a]
                # values = X C A^T with the rows (1, x, x^2) of X and (1, a, a^2) of A
                coefficients = np.linalg.solve(np.vander(xs, 3, increasing=True), values)
                coefficients = np.linalg.solve(np.vander(_COLD_DESIGN_A, 3, increasing=True), coefficients.T).T
                powers_x = np.vander(self._x[members], 3, increasing=True)
                powers_a = np.vander(self._a[members], 3, increasing=True)
                out[members] = np.einsum("ni,ij,nj->n", powers_x, coefficients, powers_a)
            elif self.rest2_active:
                values = []
                for g, a in _MAIN_DESIGN:
                    self._set_rest2(a)
                    self._set(_electrostatics(half, g, a))
                    values.append(self._group(MAIN_GROUP))
                coefficients = _MAIN_SOLVE @ np.array(values)
                out[members] = _main_basis(self._x[members] * self._a[members], self._a[members]) @ coefficients
            else:
                self._set_rest2(1.0)
                xs = (0.0, 0.25, 0.5) if half == 0 else (0.5, 0.75, 1.0)
                values = []
                for x in xs:
                    self._set(_electrostatics(half, x, 1.0))
                    values.append(self._group(MAIN_GROUP))
                coefficients = np.polyfit(xs, values, 2)
                out[members] = np.polyval(coefficients, self._x[members])
        return out

    def _per_x(self, group: int, a: float = 1.0) -> np.ndarray:
        self._set_rest2(a)
        table = {}
        for x in self._x_unique:
            self._set_x(float(x))
            table[float(x)] = self._group(group)
        return np.array([table[float(x)] for x in self._x])

    def softcore_group(self) -> np.ndarray:
        if not self._has[SOFTCORE_GROUP]:
            return np.zeros(len(self.states))
        full = self._per_x(SOFTCORE_GROUP)                       # at a = 1: A + B
        if not self.rest2_active:
            return full
        if not self._hot_environment and not self._cold_core:  # every pair carries a
            return self._a * full
        half = self._per_x(SOFTCORE_GROUP, 0.5)
        if self._cold_core and self._hot_environment:
            # Evaluate only LJ at a=0 to isolate the cold oxygen-environment pairs.
            cold = self._per_x(SOFTCORE_GROUP, 0.0)
            self._set_rest2(1.0)
            both_hot = 2.0 * (full - 2.0 * half + cold)
            return cold + self._a * (full - cold - both_hot) + self._s * both_hot
        self._set_rest2(1.0)
        if self._cold_core:
            # Only cold-cold and hot-cold pairs: half = C + A/2.
            one_hot = 2.0 * (full - half)
            return (full - one_hot) + self._a * one_hot
        cold = 4.0 * half - full                                 # hot environment: half = A/2 + B/4
        return self._a * cold + self._s * (full - cold)

    def hybrid_groups(self) -> np.ndarray:
        out = np.zeros(len(self.states))
        if self._has[HYBRID_GROUP]:
            out += self._per_x(HYBRID_GROUP)
        if self._has[HYBRID_HOT_GROUP]:
            out += self._s * self._per_x(HYBRID_HOT_GROUP)
        if self._has[HYBRID_MIXED_GROUP]:
            out += self._a * self._per_x(HYBRID_MIXED_GROUP)
        if self._has[BOUNDARY_GROUP]:
            # The same x may occur at different temperatures. Each torsion has
            # its own exponent, so this group cannot be scaled as a whole.
            for i, state in enumerate(self.states):
                self.context.setParameter(LAMBDA_TORSIONS, state.lambda_hybrid)
                self.context.setParameter(REST2_DS, state.rest2_energy_scale - 1)
                out[i] += self._group(BOUNDARY_GROUP)
            self._set_rest2(1.0)
        return out

    def rest2_group(self) -> np.ndarray:
        if not self.has_rest2 or not self._has[REST2_GROUP]:
            return np.zeros(len(self.states))
        self._set_rest2(1.0)
        return self._s * self._group(REST2_GROUP)

    def volume_nm3(self) -> float:
        return self.context.getState().getPeriodicBoxVolume().value_in_unit(unit.nanometer ** 3)

    def reduced_potentials(self, restore: HybridState | None = None) -> tuple[np.ndarray, float]:
        """Return ``(u_k, volume)``; ``restore`` re-applies a state afterwards."""
        # one evaluation of all groups first: the interaction-group lists of the CustomNonbondedForce are
        # rebuilt only with the standard nonbonded kernel (cufep.sampling.states)
        self.context.getState(getEnergy=True)
        energy = self.main_group() + self.softcore_group() + self.hybrid_groups() + self.rest2_group()
        self.gamd_boost = gamd.add_bias(self.context, self.states, energy)
        volume = self.volume_nm3()
        if self.pressure_bar is not None:
            energy = energy + self.pressure_bar * volume * BAR_NM3_TO_KJ_MOL
        if restore is not None:
            set_state(self.context, restore)
        return self.beta * energy, volume


class _Hybrid:
    """The protocol of a relative transformation through a hybrid topology (:mod:`cufep.engine.protocol`)."""

    name = HYBRID
    stages = (MORPH,)
    stage_parameter = {MORPH: LAMBDA_STERICS_CORE}

    @staticmethod
    def leg_stages(leg: str) -> tuple[str, ...]:
        return (MORPH,)

    @staticmethod
    def stage_state(stage: str, lam: float, stages=None, rest2_scale: float = 1.0) -> HybridState:
        if canonical_stage(stage) != MORPH:
            raise ValueError(f"'{stage}' is not the stage of a relative transformation")
        lam = float(min(1.0, max(0.0, lam)))
        scale = 1.0 if rest2_scale == 1.0 else rest2_scale_along_leg(stages or [MORPH], MORPH, lam, rest2_scale)
        return HybridState(lam, scale)

    @staticmethod
    def state_from_dict(d: dict) -> HybridState:
        return HybridState(**gamd.state_args(d))

    @staticmethod
    def evaluator(context, states, temperature_K: float, pressure_bar: float | None) -> "HybridEnergyEvaluator":
        return HybridEnergyEvaluator(context, states, temperature_K, pressure_bar)

    @staticmethod
    def validate(states) -> None:
        validate_hybrid_states(states)


PROTOCOL = _Hybrid()

__all__ = ["HybridState", "HybridEnergyEvaluator", "hybrid_states_from_lambdas", "rest2_ladder",
           "lambda_functions", "validate_hybrid_states",
           "MORPH", "STERIC_LAMBDAS", "PROTOCOL"]
