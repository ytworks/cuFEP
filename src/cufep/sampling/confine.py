"""The protocol of a leg that confines the receptor (:mod:`cufep.engine.protocol`): the one stage ``confine``, in
which the flat-bottomed restraint on the receptor's region (:mod:`cufep.alchemy.receptor_restraint`) is switched
on, its coefficient eta (``lambda_receptor``) from 0 to 1. Nothing else of the System changes along the leg.

The free energy of the leg is C = F(W) - F(0) of confine and release (issue #34, work 4): C_holo for the
complex with the ligand fully interacting and without a restraint on its pose, C_apo for the receptor without
the ligand.

The energy of a configuration in the state eta is U_0 + eta W, so the energies of all states come from one
evaluation of the System and one of the group of the restraint.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import ClassVar

import numpy as np
import openmm as mm
import openmm.unit as unit

from cufep.alchemy.receptor_restraint import LAMBDA_RECEPTOR, RECEPTOR_GROUP
from cufep.engine.protocol import CONFINE, canonical_stage
from cufep.sampling.states import BAR_NM3_TO_KJ_MOL, R_GAS

STAGE = "confine"
_KJ = unit.kilojoule_per_mole


@dataclass(frozen=True)
class ConfineState:
    #: the protocol of the state (cufep.engine.protocol)
    protocol: ClassVar[str] = CONFINE
    #: eta: the coefficient of the restraint on the receptor, 0 (off) to 1 (on)
    lambda_receptor: float = 0.0
    #: as every state has it; these legs have no REST2
    rest2_scale: float = 1.0

    @property
    def rest2_energy_scale(self) -> float:
        return 1.0

    def as_parameters(self) -> dict[str, float]:
        return {LAMBDA_RECEPTOR: float(self.lambda_receptor)}

    def to_dict(self) -> dict:
        return asdict(self)


def validate_confine_states(states) -> None:
    if not all(isinstance(s, ConfineState) for s in states):
        raise ValueError("the states are not all states of a leg that confines the receptor")
    if len(states) < 2:
        raise ValueError("at least two thermodynamic states are needed")
    for s in states:
        if not 0.0 <= s.lambda_receptor <= 1.0:
            raise ValueError(f"lambda outside [0, 1] in {s}")
        if abs(s.rest2_scale - 1.0) > 1e-9:
            raise ValueError(f"{s}: a leg that confines the receptor has no REST2")


class ConfineEnergyEvaluator:
    """The reduced potentials of all states of a leg that confines the receptor, for the configuration of a
    Context whose System has the restraint in the force group :data:`RECEPTOR_GROUP`."""

    def __init__(self, context: mm.Context, states, temperature_K: float, pressure_bar: float | None) -> None:
        if LAMBDA_RECEPTOR not in context.getParameters():
            raise ValueError("the System of this Context has no restraint on the receptor (lambda_receptor)")
        self.context = context
        self.states = list(states)
        self.beta = 1.0 / (R_GAS * float(temperature_K))
        self.pressure_bar = pressure_bar
        self._eta = np.array([float(s.lambda_receptor) for s in self.states])

    def volume_nm3(self) -> float:
        return self.context.getState().getPeriodicBoxVolume().value_in_unit(unit.nanometer ** 3)

    def reduced_potentials(self, restore: ConfineState | None = None) -> tuple[np.ndarray, float]:
        """Return ``(u_k, volume)``; ``restore`` re-applies a state afterwards."""
        self.context.setParameter(LAMBDA_RECEPTOR, 1.0)
        whole = self.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(_KJ)
        w = self.context.getState(getEnergy=True, groups={RECEPTOR_GROUP}).getPotentialEnergy().value_in_unit(_KJ)
        energy = (whole - w) + self._eta * w
        volume = self.volume_nm3()
        if self.pressure_bar is not None:
            energy = energy + self.pressure_bar * volume * BAR_NM3_TO_KJ_MOL
        if restore is not None:
            self.context.setParameter(LAMBDA_RECEPTOR, float(restore.lambda_receptor))
        return self.beta * energy, volume


class _Confine:
    """The protocol of a leg that confines the receptor (:mod:`cufep.engine.protocol`)."""

    name = CONFINE
    stages = (STAGE,)
    stage_parameter = {STAGE: LAMBDA_RECEPTOR}

    @staticmethod
    def leg_stages(leg: str) -> tuple[str, ...]:
        return (STAGE,)

    @staticmethod
    def stage_state(stage: str, lam: float, stages=None, rest2_scale: float = 1.0) -> ConfineState:
        if canonical_stage(stage) != STAGE:
            raise ValueError(f"'{stage}' is not the stage of a leg that confines the receptor")
        return ConfineState(float(min(1.0, max(0.0, lam))))

    @staticmethod
    def state_from_dict(d: dict) -> ConfineState:
        return ConfineState(**d)

    @staticmethod
    def evaluator(context, states, temperature_K: float, pressure_bar: float | None) -> ConfineEnergyEvaluator:
        return ConfineEnergyEvaluator(context, states, temperature_K, pressure_bar)

    @staticmethod
    def validate(states) -> None:
        validate_confine_states(states)


PROTOCOL = _Confine()

__all__ = ["ConfineState", "ConfineEnergyEvaluator", "validate_confine_states", "STAGE", "PROTOCOL"]
