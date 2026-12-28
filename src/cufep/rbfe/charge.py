"""Endpoint charge and co-alchemical ions of a relative calculation (docs/rbfe.md)."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as unit

from cufep.rbfe.config import ION_MIN_DISTANCE_NM
from cufep.workflow import WorkflowError


def check_ion_distance(cfg, ligands, edges) -> None:
    """Check a whole map, before it is split into jobs that may have equal charges."""
    if cfg.alchemy.ion_min_distance_nm == ION_MIN_DISTANCE_NM:
        return
    charge = {lig.name: lig.formal_charge for lig in ligands}
    if not any(charge[a] != charge[b] for a, b in edges):
        raise WorkflowError("alchemy.ion_min_distance_nm requires at least one charge-changing edge")


def check_edge_charge(cfg, a, b) -> None:
    """Called for the whole selection before a run writes an edge, including on resume."""
    difference = a.formal_charge - b.formal_charge
    if not difference:
        return
    if cfg.alchemy.charge_change != "water_to_ion":
        raise WorkflowError(f"{a.name} -> {b.name} changes the net charge. An explicit treatment is required "
                            "(alchemy.charge_change: water_to_ion)")
    if abs(difference) > 2:
        raise WorkflowError(f"{a.name} -> {b.name}: water_to_ion supports ligand charge changes of ±1 or ±2 e")
    if cfg.membrane.enabled or cfg.forcefield.water != "amber14/tip3p.xml":
        raise WorkflowError("water_to_ion requires amber14/tip3p.xml and a soluble system")
    if cfg.sampling.gcmc.enabled or cfg.sampling.relocation_mc.enabled:
        raise WorkflowError("water_to_ion requires sampling.gcmc.enabled and sampling.relocation_mc.enabled false")
    rest = cfg.sampling.rest2
    if rest.scale > 1 and (rest.region not in ("ligand", "perturbed") or rest.residues or rest.atoms):
        raise WorkflowError("water_to_ion supports REST2 on the ligand only (ligand or perturbed)")


def _nonbonded(system):
    (nb,) = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    return nb


def _bulk_waters(modeller_a, atoms_a, modeller_b, atoms_b, count, *, ion_min_distance_nm=ION_MIN_DISTANCE_NM):
    """OHH triples in A. The input precedes ligand A, added solvent follows it.

    At least OpenFE's initial 0.8 nm separation, here for all sites of the water, both poses and
    also between two selected waters, in the periodic cell.
    """
    from cufep.sampling.relocation_mc import Environment

    if not math.isfinite(ion_min_distance_nm) or ion_min_distance_nm < ION_MIN_DISTANCE_NM:
        raise WorkflowError(f"ion_min_distance_nm must be finite and at least {ION_MIN_DISTANCE_NM:g} nm")
    xyz = np.asarray(modeller_a.positions.value_in_unit(unit.nanometer))
    pose_b = np.asarray(modeller_b.positions.value_in_unit(unit.nanometer))[atoms_b]
    box = np.asarray(modeller_a.topology.getPeriodicBoxVectors().value_in_unit(unit.nanometer))
    last = max(atoms_a)
    waters = [[a.index for a in res.atoms()] for res in modeller_a.topology.residues()
              if res.name == "HOH" and next(res.atoms()).index > last]
    if len(waters) < count:
        raise WorkflowError(f"water_to_ion needs {count} bulk water(s)")
    if any(len(w) != 3 for w in waters):
        raise WorkflowError("water_to_ion needs three-site waters")
    chosen = []
    for _ in range(count):
        query = np.vstack([xyz[:last + 1], pose_b, *(xyz[w] for w in chosen)])
        try:
            env = Environment(query, box, margin_nm=ion_min_distance_nm)
        except ValueError as exc:
            raise WorkflowError(f"water_to_ion: {exc}") from exc
        distances, _ = env.tree.query(env.wrapped(xyz[waters]), distance_upper_bound=ion_min_distance_nm)
        available = np.flatnonzero(np.all(np.isinf(distances), axis=1))
        if not len(available):
            raise WorkflowError(f"water_to_ion needs {count} bulk water(s) at least {ion_min_distance_nm:g} nm "
                                "from both solutes and one another")
        chosen.append(waters[available[0]])
    return chosen


def _ion_parameters(forcefield, difference):
    """Use the water force field also when neutralisation did not require this ion in A."""
    element = app.element.sodium if difference > 0 else app.element.chlorine
    top = app.Topology()
    name = element.symbol.upper()
    top.addAtom(name, element, top.addResidue(name, top.addChain()))
    system = forcefield.createSystem(top)
    return _nonbonded(system).getParticleParameters(0)


def prepare_charge(modeller_a, system_a, atoms_a, qa, modeller_b, system_b, atoms_b, qb, forcefield, *,
                   ion_min_distance_nm=ION_MIN_DISTANCE_NM):
    """Change B's NonbondedForce in place. Retain water masses, constraints and internal exclusions."""
    if not (qa or qb):
        return {}
    difference = qa - qb
    record = {"formal_charges_e": [qa, qb]}
    if difference:
        waters = _bulk_waters(modeller_a, atoms_a, modeller_b, atoms_b, abs(difference),
                              ion_min_distance_nm=ion_min_distance_nm)
        if ion_min_distance_nm != ION_MIN_DISTANCE_NM:
            record["ion_min_distance_nm"] = ion_min_distance_nm
        ion = _ion_parameters(forcefield, difference)
        nb = _nonbonded(system_b)
        for water in waters:
            # B is A with the ligand removed and B's ligand appended after the solvent.
            oxygen, *hydrogens = [i - len(atoms_a) for i in water]
            nb.setParticleParameters(oxygen, *ion)
            for h in hydrogens:
                _, sigma, epsilon = nb.getParticleParameters(h)
                nb.setParticleParameters(h, 0.0, sigma, epsilon)
        record.update(alchemical_waters=waters, ion="Na+" if difference > 0 else "Cl-")
    for system, atoms, formal in ((system_a, atoms_a, qa), (system_b, atoms_b, qb)):
        nb = _nonbonded(system)
        q = [nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
             for i in range(nb.getNumParticles())]
        if not math.isclose(math.fsum(q[i] for i in atoms), formal, abs_tol=1e-8):
            raise WorkflowError(f"the ligand partial charges do not sum to the formal charge of {formal} e")
        if not math.isclose(math.fsum(q), 0.0, abs_tol=1e-8):
            raise WorkflowError(f"the solvated endpoint is not neutral ({math.fsum(q)} e)")
    return record


def charge_offsets(nb):
    """Coefficient of each independent global parameter in the total PME charge."""
    terms = defaultdict(float)
    for i in range(nb.getNumParticleParameterOffsets()):
        name, _, dq, _, _ = nb.getParticleParameterOffset(i)
        terms[name] += dq
    return terms


def charge_record(system, states):
    """PME totals of the sampled Hamiltonians, including staged charges and REST2."""
    nb = _nonbonded(system)
    base = math.fsum(nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
                     for i in range(nb.getNumParticles()))
    terms = charge_offsets(nb)
    records = []
    for state in states:
        values = state.as_parameters()
        records.append({"lambda": state.lambda_hybrid, "rest2_scale": state.rest2_scale,
                        "total_charge_e": base + math.fsum(values[k] * v for k, v in terms.items())})
    return records
