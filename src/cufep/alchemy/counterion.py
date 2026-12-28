"""Charge-conserving ABFE by co-discharge of mobile salt ions (docs/charged-abfe.md)."""
from __future__ import annotations

import math

import numpy as np
import openmm as mm
import openmm.unit as unit

from cufep.alchemy.factory import LAMBDA_ELECTROSTATICS, AlchemyError
from cufep.alchemy.lrc import nearest_image
from cufep.prep.ligand import LigandError


def check_method(cfg) -> None:
    """Only paths with a common aqueous reference for the ion are implemented."""
    if cfg.membrane.enabled or cfg.receptor_reorganization.mode != "off":
        raise LigandError("alchemy.charge_change: counterion requires a soluble system and "
                          "receptor_reorganization.mode: off")
    if cfg.sampling.gcmc.enabled or cfg.sampling.relocation_mc.enabled or cfg.sampling.water_swap.enabled:
        raise LigandError("counterion requires sampling.gcmc.enabled, sampling.relocation_mc.enabled and "
                          "sampling.water_swap.enabled false")
    rest = cfg.sampling.rest2
    if rest.scale > 1 and (rest.region != "ligand" or rest.residues or rest.atoms):
        raise LigandError("counterion requires sampling.rest2.region: ligand without added atoms or residues, "
                          "or REST2 off")


def _nonbonded(system):
    (nb,) = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    return nb


def _charge(nb, i):
    return nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)


def select_ions(system, topology, positions, box, ligand, formal: int) -> dict:
    """Choose one salt ion per unit of charge, farthest from the solute in the prepared periodic box.

    Added salt follows the ligand. Input ions, including any bound to the receptor, precede it.
    Successive choices also maximise separation from the previously selected ions.
    """
    nb = _nonbonded(system)
    q = [_charge(nb, i) for i in range(nb.getNumParticles())]
    ligand_q = math.fsum(q[i] for i in ligand)
    if not formal or not math.isclose(ligand_q, formal, abs_tol=1e-8):
        raise AlchemyError(f"ligand partial charges sum to {ligand_q} e, expected formal charge {formal} e")
    if not math.isclose(math.fsum(q), 0.0, abs_tol=1e-8):
        raise AlchemyError(f"counterion requires a neutral solvated system, found {math.fsum(q)} e")
    element, sign = ("Cl", -1) if formal > 0 else ("Na", 1)
    last = max(ligand)
    candidates = [a.index for a in topology.atoms() if a.index > last and a.element is not None
                  and a.element.symbol == element and len(list(a.residue.atoms())) == 1
                  and math.isclose(q[a.index], sign, rel_tol=0, abs_tol=1e-8)]
    if len(candidates) < abs(formal):
        raise AlchemyError(f"need {abs(formal)} {element} counterion(s) added by solvation, found {len(candidates)}. "
                           "Check the box size and thermodynamics.ionic_strength_M")
    chosen, separation = [], []
    for _ in range(abs(formal)):
        reference = np.vstack((positions[:last + 1], positions[chosen]))
        distances = [np.linalg.norm(nearest_image(reference - positions[i], box), axis=1).min()
                     for i in candidates]
        k = int(np.argmax(distances))
        chosen.append(candidates.pop(k))
        separation.append(float(distances[k]))
    sigma_eps = []
    for i in chosen:
        _, sigma, epsilon = nb.getParticleParameters(i)
        sigma_eps.append([sigma.value_in_unit(unit.nanometer), epsilon.value_in_unit(unit.kilojoule_per_mole)])
    scaled = set(ligand) | set(chosen)
    return {"formal_charge_e": formal, "ion": "Cl-" if formal > 0 else "Na+", "atoms": chosen,
            "initial_separation_nm": separation, "sigma_nm_epsilon_kj_mol": sigma_eps,
            "scaled_charge_e": math.fsum([ligand_q] + [q[i] for i in chosen]),
            "base_charge_e": math.fsum(q[i] for i in range(len(q)) if i not in scaled)}


def install(alch, record: dict) -> None:
    """Put ion charge on the same PME parameter as the ligand, retaining the entire ion LJ term.

    The parameter includes the square root of REST2 scaling. Charge neutrality therefore
    holds also in replica exchange and during the quadratic interpolation of the PME energy.
    """
    nb = _nonbonded(alch.system)
    ions = set(record["atoms"])
    if (len(ions) != abs(record["formal_charge_e"]) or alch.rest2_atoms or ions.intersection(alch.ligand_atoms)
            or any(ions.intersection(nb.getExceptionParameters(k)[:2]) for k in range(nb.getNumExceptions()))):
        raise AlchemyError("counterions must be independent, monatomic, unbonded salt ions with ligand-only REST2")
    for i in sorted(ions):
        charge, sigma, epsilon = nb.getParticleParameters(i)
        nb.setParticleParameters(i, 0.0, sigma, epsilon)
        nb.addParticleParameterOffset(LAMBDA_ELECTROSTATICS, i, charge, 0.0, 0.0)
    base = math.fsum(_charge(nb, i) for i in range(nb.getNumParticles()))
    offsets = [nb.getParticleParameterOffset(i) for i in range(nb.getNumParticleParameterOffsets())]
    scaled = math.fsum(dq for name, _, dq, _, _ in offsets if name == LAMBDA_ELECTROSTATICS)
    if (any(dq and name != LAMBDA_ELECTROSTATICS for name, _, dq, _, _ in offsets)
            or not math.isclose(base, 0.0, abs_tol=1e-8) or not math.isclose(scaled, 0.0, abs_tol=1e-8)):
        raise AlchemyError(f"the PME charge is not conserved (base {base} e, scaled {scaled} e)")


def charge_record(record: dict, states: list[dict]) -> dict:
    """The affine PME charge of every sampled Hamiltonian, including boosted replicas."""
    windows = []
    for state in states:
        scale = state.get("rest2_scale", 1.0)
        factor = state["lambda_electrostatics"] / math.sqrt(scale)
        windows.append({"lambda_electrostatics": state["lambda_electrostatics"], "rest2_scale": scale,
                        "ligand_charge_e": record["formal_charge_e"] * factor,
                        "total_charge_e": record["base_charge_e"] + record["scaled_charge_e"] * factor})
    return {**record, "windows": windows}


def cycle_identity(record: dict | None):
    """The counterion discharged by one leg, independent of atom numbering in its box."""
    if record:
        return {key: record[key] for key in ("formal_charge_e", "ion", "sigma_nm_epsilon_kj_mol")}
    return None
