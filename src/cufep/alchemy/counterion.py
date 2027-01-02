"""ABFE with mobile salt ions discharged on the ligand's PME path."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import openmm as mm
import openmm.unit as u

from cufep.alchemy.charge import (
    CHARGE_TOLERANCE,
    base_charge,
    charge_offsets,
    check_charge,
    heavy_solute,
    install_dispersion,
    ion_distances,
    require_charge,
)
from cufep.alchemy.factory import LAMBDA_ELECTROSTATICS, REST2_DQ, AlchemyError
from cufep.engine.protocol import state_from_dict


def _nonbonded(system):
    nb, = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    return nb


def prep_digest(directory, info: dict) -> str:
    """Check the files a charged leg is built from, even before it has a sampling record."""
    from cufep.workflow import BILAYER_COMPLEX, WorkflowError

    names = ["complex", "solvent"]
    if info.get("restraint_system"):
        names.append(BILAYER_COMPLEX)
    files = ["ligand.json", *(name + suffix for name in names for suffix in
                              ("_system.xml", "_topology.json", ".npz"))]
    digest = hashlib.sha256(json.dumps(info["charge"], sort_keys=True, allow_nan=False).encode())
    for name in files:
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise WorkflowError(f"{path}: missing or linked charged endpoint")
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def select_ions(system, topology, positions, box, ligand, formal: int, water: str) -> dict:
    """Successively maximise the shortest periodic distance to the solute and earlier choices.

    Solvation appends ions after the ligand, also when building a bilayer. Ions present
    in the receptor input precede the ligand and are never candidates. Atom order breaks ties.
    """
    from cufep.workflow import _solute_of

    nb = _nonbonded(system)
    require_charge(base_charge(nb, ligand), formal, "ligand")
    require_charge(base_charge(nb))
    symbol, sign = ("Cl", -1) if formal > 0 else ("Na", 1)
    last = max(ligand)
    candidates = [a.index for a in topology.atoms() if a.index > last and a.element is not None
                  and a.element.symbol == symbol and len(list(a.residue.atoms())) == 1
                  and abs(base_charge(nb, [a.index]) - sign) < CHARGE_TOLERANCE]
    if not formal or len(candidates) < abs(formal):
        raise AlchemyError(f"need {abs(formal)} {symbol} counterion(s) added by solvation, found {len(candidates)}. "
                           "Check the box size and thermodynamics.ionic_strength_M")
    solute = heavy_solute(topology, _solute_of(topology, ligand)["solute"])
    chosen, separation, lj = [], [], []
    for _ in range(abs(formal)):
        distances = ion_distances(positions, box, solute + chosen, candidates)
        k = int(np.argmax([row[0] for row in distances]))
        chosen.append(candidates.pop(k))
        separation.append(float(distances[k][0]))
        _, sigma, epsilon = nb.getParticleParameters(chosen[-1])
        lj.append([sigma.value_in_unit(u.nanometer), epsilon.value_in_unit(u.kilojoule_per_mole)])
    require_charge(base_charge(nb, [*ligand, *chosen]), what="ligand plus counterions")
    # Same ligand in both boxes, independent of its absolute atom numbers. A redistribution
    # of its partial charges must also invalidate saved window starts and replica exchange.
    units = (u.elementary_charge, u.nanometer, u.kilojoule_per_mole)
    parameters = [[p.value_in_unit(unit) for p, unit in zip(nb.getParticleParameters(i), units, strict=True)]
                  for i in ligand]
    return {"method": "counterion", "formal_charge_e": formal, "water": water,
            "ligand_parameters_sha256": hashlib.sha256(json.dumps(parameters, allow_nan=False).encode()).hexdigest(),
            "ion": "Cl-" if formal > 0 else "Na+", "atoms": chosen,
            "initial_separation_nm": separation, "sigma_nm_epsilon_kj_mol": lj}


def cycle_identity(record: dict | None):
    """Cycle partners have different boxes and atom numbers but must discharge the same ions."""
    if record is None:
        return None
    formal, atoms = record["formal_charge_e"], record["atoms"]
    lj = record["sigma_nm_epsilon_kj_mol"]
    if (record["method"] != "counterion" or not formal or not record["water"]
            or record["ion"] != ("Cl-" if formal > 0 else "Na+")
            or len(set(atoms)) != abs(formal) or len(atoms) != abs(formal) or len(lj) != abs(formal)):
        raise AlchemyError("invalid counterion identity")
    identity = {k: record[k] for k in ("method", "formal_charge_e", "water", "ion", "sigma_nm_epsilon_kj_mol")}
    # A standalone archive can contain records from before ligand parameters were fingerprinted.
    identity["ligand_parameters_sha256"] = record.get("ligand_parameters_sha256")
    return identity


def install(alch, record: dict, gcmc=None) -> None:
    """Counterions keep all their LJ, mass and mobility.

    The ligand and its counterions share g = lambda_electrostatics * sqrt(s).
    A hot protein region of charge Q adds (sqrt(s)-1) Q to the box. Distribute
    its opposite equally over these ions. Both offsets are affine in the existing
    PME parameters, including in the basis evaluations, and s = 1 at both endpoints.
    """
    nb = _nonbonded(alch.system)
    ions = set(record["atoms"])
    if (ions.intersection(alch.ligand_atoms) or ions.intersection(alch.rest2_atoms)
            or any(ions.intersection(nb.getExceptionParameters(k)[:2]) for k in range(nb.getNumExceptions()))):
        raise AlchemyError("counterions must be independent, unbonded salt ions outside the REST2 region")
    hot = charge_offsets(nb).get(REST2_DQ, 0.0)
    for i in sorted(ions):
        q, sigma, epsilon = nb.getParticleParameters(i)
        nb.setParticleParameters(i, 0.0, sigma, epsilon)
        nb.addParticleParameterOffset(LAMBDA_ELECTROSTATICS, i, q, 0.0, 0.0)
        if hot:
            nb.addParticleParameterOffset(REST2_DQ, i, -hot / len(ions), 0.0, 0.0)
    check_charge(alch.system)
    install_dispersion(alch.system, mobile=gcmc)


def from_conditions(conditions: dict) -> dict | None:
    """Only a complete, neutral record of the Hamiltonians in the samples can be used."""
    settings = conditions.get("settings") or {}
    record = settings.get("charge")
    if record is None:
        if "charge_totals_e" in conditions or (settings.get("alchemy") or {}).get("charge_change") == "counterion":
            raise AlchemyError("missing counterion site record")
        return None
    if (settings.get("alchemy") or {}).get("charge_change") != "counterion":
        raise AlchemyError("charged samples without alchemy.charge_change: counterion")
    cycle_identity(record)
    windows = []
    states, totals = conditions.get("states"), conditions.get("charge_totals_e")
    if not states or not totals or len(states) != len(totals):
        raise AlchemyError("missing or inconsistent counterion charge totals")
    for state, q in zip(states, totals, strict=True):
        s = state_from_dict(state)
        require_charge(q)
        windows.append({"lambda_electrostatics": s.lambda_electrostatics, "rest2_scale": s.rest2_scale,
                        "ligand_charge_e": record["formal_charge_e"] * s.as_parameters()[LAMBDA_ELECTROSTATICS],
                        "total_charge_e": q})
    return {"sites": record, "windows": windows}
