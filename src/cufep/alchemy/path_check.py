"""The states of a path on one platform, against the Context set to each state and against the path of the
first versions where the two must agree: one record of the differences.

The record is made by one function for the unit tests (OpenMM's Reference platform), the GPU tests (the backends
a leg runs on) and ``spikes/m63_path_state_record.py``, which writes it as JSON. It holds numbers, each with its
unit and the tolerance the caller gave for it, and the platform they were made on; :func:`beyond_tolerance`
names the numbers that are larger than their tolerance.

What is compared (issue #34, the conditions under which work 1 is handed on):

``evaluator_vs_context``
    The reduced potential of every state from :class:`cufep.sampling.states.StateEnergyEvaluator`, which the
    replica exchange and MBAR read, against the potential energy of the Context set to that state, on which the
    MD of the window runs: the differences between the states (each relative to the first state), in kT, and
    the differences of the numbers themselves (``evaluator_vs_context_absolute``).
``physical_end_energy``, ``physical_end_force``
    The whole System at the physical end of the path against the System of the path of the first versions (no
    force of softened torsions, the restraint with one coefficient) at its physical end.
``restraint_energy``, ``restraint_force``
    For every state whose two coefficients of the restraint are equal and not zero: the restraint alone against
    the restraint with one coefficient.
``translation_energy``, ``translation_force``, ``translation_evaluator``
    In the state in the middle: the whole System, and the reduced potentials of all states relative to the
    first, after the ligand is moved by a cell vector against before.
"""
from __future__ import annotations

import numpy as np

#: the unit of every number of a record
UNITS = {"evaluator_vs_context": "kT", "evaluator_vs_context_absolute": "kT", "physical_end_energy": "kJ/mol",
         "physical_end_force": "kJ/mol/nm", "restraint_energy": "kJ/mol", "restraint_force": "kJ/mol/nm",
         "translation_energy": "kJ/mol", "translation_force": "kJ/mol/nm", "translation_evaluator": "kT"}


def _load(context, positions, box) -> None:
    import openmm as mm

    context.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in np.asarray(box, dtype=float)])
    context.setPositions(np.asarray(positions, dtype=float))


def _energy_and_forces(context, groups=None) -> tuple[float, np.ndarray]:
    """Potential energy (kJ/mol) and forces (kJ/mol/nm) of the Context as it is, of all forces or of ``groups``."""
    import openmm.unit as unit

    state = context.getState(getEnergy=True, getForces=True, **({} if groups is None else {"groups": groups}))
    return (state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            np.asarray(state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)))


def path_state_record(system, first_path_system, states, positions, box, ligand, context_of, backend: str,
                      tolerances: dict[str, float], temperature_K: float = 300.0,
                      pressure_bar: float | None = None, description: dict | None = None) -> dict:
    """The differences of the module docstring for one System of a path.

    ``system`` is the alchemical System of the path with the restraint in parts, ``first_path_system`` the
    one of the path of the first versions for the same prepared System (the same REST2 region, no softened
    torsions, the restraint with one coefficient). ``states`` are states of the path from its physical end
    (first) to its decoupled end; ``ligand`` the atoms that are moved by the first cell vector.
    ``context_of(system)`` makes a Context of a System on the platform that is examined; ``backend`` names it in
    the record. ``tolerances`` gives a tolerance for the numbers of :data:`UNITS` that the caller judges (a
    number without one is recorded with None). ``description`` is recorded as it is (what the input is).
    """
    from cufep.alchemy.factory import (
        LAMBDA_RESTRAINT_DIHEDRALS,
        LAMBDA_RESTRAINTS,
        REST2_DS,
        RESTRAINT_GROUP,
        softened_terms,
    )
    from cufep.sampling.states import (
        BAR_NM3_TO_KJ_MOL,
        R_GAS,
        AlchemicalState,
        StateEnergyEvaluator,
        restraint_coefficients,
        set_state,
    )

    unknown = sorted(set(tolerances) - set(UNITS))
    if unknown:
        raise ValueError(f"no number of the record is called {', '.join(unknown)} (the numbers: {', '.join(UNITS)})")
    states = list(states)
    first = states[0].coefficients()
    if (first["lambda_electrostatics"], first["lambda_sterics"], first["lambda_torsions"], first["rest2_scale"],
            *restraint_coefficients(states[0])) != (1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0):
        raise ValueError(f"the first state is not the physical end of a path: {states[0]}")
    positions, box = np.asarray(positions, dtype=float), np.asarray(box, dtype=float)
    beta = 1.0 / (R_GAS * temperature_K)
    middle = len(states) // 2
    context = context_of(system)
    _load(context, positions, box)
    parameters = context.getParameters()

    def from_the_evaluator() -> tuple[np.ndarray, float]:
        """Reduced potentials of every state as the replica exchange gets them, and the volume."""
        set_state(context, states[middle])
        reduced, volume = StateEnergyEvaluator(context, states, temperature_K, pressure_bar).reduced_potentials(
            restore=states[middle])
        return np.asarray(reduced, dtype=float), volume

    numbers: dict[str, float | None] = {}
    evaluated, volume = from_the_evaluator()
    pv = 0.0 if pressure_bar is None else pressure_bar * volume * BAR_NM3_TO_KJ_MOL
    direct = []
    for state in states:
        set_state(context, state)
        direct.append(beta * (_energy_and_forces(context)[0] + pv))
    absolute = evaluated - np.array(direct)
    numbers["evaluator_vs_context"] = float(np.max(np.abs(absolute - absolute[0])))
    numbers["evaluator_vs_context_absolute"] = float(np.max(np.abs(absolute)))

    # the physical end against the path of the first versions
    old = context_of(first_path_system)
    _load(old, positions, box)
    set_state(context, states[0])
    set_state(old, AlchemicalState(0.0, 1.0, 1.0))
    (energy, forces), (old_energy, old_forces) = _energy_and_forces(context), _energy_and_forces(old)
    numbers["physical_end_energy"] = abs(energy - old_energy)
    numbers["physical_end_force"] = float(np.max(np.abs(forces - old_forces)))
    largest_force = float(np.max(np.abs(old_forces)))

    # the restraint with its parts at equal coefficients against the restraint with one
    equal = [k for k, state in enumerate(states)
             if len(set(restraint_coefficients(state))) == 1 and state.lambda_restraints > 0.0]
    numbers["restraint_energy"] = numbers["restraint_force"] = None
    for k in equal:
        set_state(context, states[k])
        old.setParameter(LAMBDA_RESTRAINTS, states[k].lambda_restraints)
        (energy, forces), (old_energy, old_forces) = (_energy_and_forces(c, {RESTRAINT_GROUP}) for c in (context, old))
        numbers["restraint_energy"] = max(numbers["restraint_energy"] or 0.0, abs(energy - old_energy))
        numbers["restraint_force"] = max(numbers["restraint_force"] or 0.0, float(np.max(np.abs(forces - old_forces))))
    del old

    # the ligand one cell further, in the state in the middle
    set_state(context, states[middle])
    energy, forces = _energy_and_forces(context)
    moved = positions.copy()
    moved[np.asarray(ligand, dtype=int)] += box[0]
    context.setPositions(moved)
    moved_energy, moved_forces = _energy_and_forces(context)
    moved_evaluated, _volume = from_the_evaluator()
    numbers["translation_energy"] = abs(moved_energy - energy)
    numbers["translation_force"] = float(np.max(np.abs(moved_forces - forces)))
    numbers["translation_evaluator"] = float(np.max(np.abs((moved_evaluated - moved_evaluated[0])
                                                           - (evaluated - evaluated[0]))))

    terms = softened_terms(system)
    of_a_torsion: dict[tuple, int] = {}
    for atoms, _periodicity, _phase, _k in terms:
        key = atoms if atoms[1] < atoms[2] else atoms[::-1]
        of_a_torsion[key] = of_a_torsion.get(key, 0) + 1
    import openmm as mm

    platform = context.getPlatform()
    return {
        "backend": backend, "platform": platform.getName(),
        "precision": (platform.getPropertyValue(context, "Precision")
                      if "Precision" in platform.getPropertyNames() else None),
        "openmm": mm.Platform.getOpenMMVersion(),
        "temperature_K": float(temperature_K), "pressure_bar": pressure_bar, "n_atoms": system.getNumParticles(),
        "input": description,
        "system": {"rest2": REST2_DS in parameters, "restraint_in_parts": LAMBDA_RESTRAINT_DIHEDRALS in parameters,
                   "softened_terms": len(terms), "most_terms_of_a_torsion": max(of_a_torsion.values(), default=0)},
        "states": [state.coefficients() for state in states],
        "state_in_the_middle": middle, "states_with_equal_restraint_coefficients": equal,
        "largest_force": {"value": largest_force, "unit": "kJ/mol/nm"},
        "differences": {name: {"value": numbers[name], "unit": UNITS[name], "tolerance": tolerances.get(name)}
                        for name in UNITS},
    }


def beyond_tolerance(record: dict) -> list[str]:
    """The numbers of a record (:func:`path_state_record`) that are larger than the tolerance the record names
    for them, or not finite: ``"name: value unit (tolerance ...)"``. A number without a tolerance, and one that
    the input does not have (None), is not named."""
    out = []
    for name, number in record["differences"].items():
        value, tolerance = number["value"], number["tolerance"]
        if value is None or tolerance is None:
            continue
        if not (np.isfinite(value) and value <= tolerance):
            out.append(f"{name}: {value:.3g} {number['unit']} (tolerance {tolerance:g})")
    return out
