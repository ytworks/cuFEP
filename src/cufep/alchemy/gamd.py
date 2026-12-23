"""Local dihedral GaMD for a leg of cuFEP.

For each region, add 0.5 k max(E - V, 0)^2 (Miao, Feher and McCammon, JCTC 2015,
doi:10.1021/acs.jctc.5b00436). Here k includes the weight along the leg. The choice
of regions and weight is cuFEP's. V is the sum of the proper torsions of the
region at the lambda of this window. The original forces stay in the System. A
CustomCVForce adds just the boost, including in the energies of MC proposals.

The ligand sum is affine in lambda_torsions for both protocols. Two collective
variables give its values at 0 and 1. The optional pocket sum is constant in
lambda. Thus one reading of the variables gives V for *all* candidate states,
before the nonlinear boost is applied. Energies in kJ/mol, k in mol/kJ.
"""
from __future__ import annotations

import hashlib
import math
from itertools import pairwise

import numpy as np
import openmm as mm
import openmm.unit as unit

from cufep.alchemy.factory import (
    LAMBDA_TORSIONS,
    REST2_TORSION_FORCE_NAME,
    SOFTENED_TORSION_FORCE_NAME,
    AlchemyError,
    bonded_pairs,
)
from cufep.rbfe.hybrid import CORE_PROPER_TORSION_FORCE_NAME

GAMD_GROUP = 9
GAMD_FORCE_NAME = "cufep_gamd_dihedrals"
_REGIONS = ("ligand", "pocket")


def boost_parameters(boost) -> dict[str, float]:
    """OpenMM parameters of the (E, k) pairs in region order. None resets both regions."""
    if boost is None:
        boost = ((0.0, 0.0), (0.0, 0.0))
    if len(boost) not in (1, 2):
        raise ValueError("GaMD needs one (E, k) pair per region, ligand then optional pocket")
    params = {}
    for region, (e, k) in zip(_REGIONS, boost):
        if not math.isfinite(e) or not math.isfinite(k) or k < 0:
            raise ValueError(f"GaMD {region} needs finite E and non-negative finite k")
        params[f"gamd_{region}_E"] = float(e)
        params[f"gamd_{region}_k"] = float(k)
    return params


def has_gamd(context: mm.Context) -> bool:
    return "gamd_ligand_k" in context.getParameters()


def set_boost(context: mm.Context, boost) -> None:
    """Set only the GaMD parameters. A worker can use one Context for many states."""
    known = context.getParameters()
    if boost is not None and len(boost) != sum(f"gamd_{r}_k" in known for r in _REGIONS):
        raise ValueError("GaMD regions of the state and the System differ")
    for name, value in boost_parameters(boost).items():
        if name in known:
            context.setParameter(name, value)


def basis_values(context: mm.Context) -> np.ndarray:
    """Ligand energies at lambda_torsions 0 and 1, then the pocket's if present."""
    for force in context.getSystem().getForces():
        if force.getName() == GAMD_FORCE_NAME:
            return np.asarray(force.getCollectiveVariableValues(context), dtype=float)
    raise ValueError("this System has no GaMD force")


def region_energies(basis, state) -> np.ndarray:
    """Region energies in one state for one or many configurations (last axis of basis)."""
    values = np.asarray(basis, dtype=float)
    if values.shape[-1] not in (2, 3):
        raise ValueError("GaMD needs two ligand energies and optionally the pocket energy")
    x = state.lambda_hybrid if hasattr(state, "lambda_hybrid") else state.lambda_torsions
    ligand = (1.0 - x) * values[..., 0] + x * values[..., 1]
    return np.concatenate((ligand[..., None], values[..., 2:]), axis=-1)


def _terms(force, hybrid: bool):
    """Yield atoms and Fourier parameters (periodicity, phase, k) at each end of lambda_torsions."""
    if isinstance(force, mm.PeriodicTorsionForce):
        for i in range(force.getNumTorsions()):
            a, b, c, d, n, phase, k = force.getTorsionParameters(i)
            term = n, phase.value_in_unit(unit.radian), k.value_in_unit(unit.kilojoule_per_mole)
            if term[2] != 0.0:  # in particular, omit the copies zeroed when torsions were softened
                yield (a, b, c, d), term, term
    elif force.getName() == SOFTENED_TORSION_FORCE_NAME and not hybrid:
        for i in range(force.getNumTorsions()):
            a, b, c, d, (k, n, phase) = force.getTorsionParameters(i)
            if k != 0.0:
                yield (a, b, c, d), None, (int(n), phase, k)
    elif force.getName() == CORE_PROPER_TORSION_FORCE_NAME and hybrid:
        # The hybrid builder also puts the proper terms switched off/on at a dummy end here.
        for i in range(force.getNumTorsions()):
            a, b, c, d, (n0, p0, k0, n1, p1, k1) = force.getTorsionParameters(i)
            if k0 != 0.0 or k1 != 0.0:
                yield (a, b, c, d), (int(n0), p0, k0) if k0 else None, (int(n1), p1, k1) if k1 else None


def _copy_term(target, atoms, term, periodic: bool) -> None:
    if term is None:
        return
    if target.getNumTorsions() and target.usesPeriodicBoundaryConditions() != periodic:
        raise AlchemyError("GaMD cannot mix periodic and nonperiodic torsions within one region")
    target.setUsesPeriodicBoundaryConditions(periodic)
    target.addTorsion(*atoms, *term)


def install_gamd(system: mm.System, ligand_atoms, pocket_atoms, bonds, *, hybrid: bool) -> dict:
    """Add a zero-initialised boost to a stock alchemical System before backend conversion.

    As in the REST2 construction, a proper torsion is a chain of three bonds including
    constraints. For the hybrid the graph must include bonds from both end states.
    """
    ligand = set(map(int, ligand_atoms))
    pocket = set(map(int, pocket_atoms))
    if not ligand or ligand & pocket or any(i < 0 or i >= system.getNumParticles() for i in ligand | pocket):
        raise AlchemyError("GaMD needs ligand atoms and a disjoint optional pocket in the System")
    if hybrid and (pocket or bonds is None):
        raise AlchemyError("GaMD of a hybrid needs its bond graph and acts on the ligand alone")
    graph = bonded_pairs(system) if bonds is None else {(min(i, j), max(i, j)) for i, j in bonds}
    first, last, host = (mm.PeriodicTorsionForce() for _ in range(3))
    n_ligand = 0
    varying = False
    for source in system.getForces():
        if source.getForceGroup() == GAMD_GROUP:
            raise AlchemyError("the GaMD force group is already in use")
        if source.getName() == REST2_TORSION_FORCE_NAME:
            raise AlchemyError("GaMD needs a System built without REST2")
        for atoms, left, right in _terms(source, hybrid):
            if not all((min(i, j), max(i, j)) in graph for i, j in pairwise(atoms)):
                continue
            if set(atoms) <= ligand:
                _copy_term(first, atoms, left, source.usesPeriodicBoundaryConditions())
                _copy_term(last, atoms, right, source.usesPeriodicBoundaryConditions())
                varying |= left != right
                n_ligand += 1
            elif pocket and set(atoms) <= pocket:
                _copy_term(host, atoms, left, source.usesPeriodicBoundaryConditions())
    regions = [{"name": "ligand", "atom_indices": sorted(ligand), "n_terms": n_ligand}]
    if pocket:
        regions.append({"name": "pocket", "atom_indices": sorted(pocket), "n_terms": host.getNumTorsions()})
    for region in regions:
        if region["n_terms"] == 0:
            raise AlchemyError(f"GaMD {region['name']} has no nonzero proper torsion terms")

    # Do not introduce lambda_torsions in an ABFE leg that has no softened torsions.
    v = f"((1-{LAMBDA_TORSIONS})*v0 + {LAMBDA_TORSIONS}*v1)" if varying else "v0"
    expression = f"0.5*gamd_ligand_k*max(gamd_ligand_E-{v},0)^2"
    if pocket:
        expression += " + 0.5*gamd_pocket_k*max(gamd_pocket_E-vp,0)^2"
    force = mm.CustomCVForce(expression)
    force.setName(GAMD_FORCE_NAME)
    force.setForceGroup(GAMD_GROUP)
    force.addCollectiveVariable("v0", first)
    force.addCollectiveVariable("v1", last)
    if pocket:
        force.addCollectiveVariable("vp", host)
    if varying:
        force.addGlobalParameter(LAMBDA_TORSIONS, 0.0 if hybrid else 1.0)
    for name, value in boost_parameters(((0.0, 0.0),) * len(regions)).items():
        force.addGlobalParameter(name, value)
    digest = hashlib.sha256(mm.XmlSerializer.serialize(force).encode()).hexdigest()
    system.addForce(force)
    return {"regions": regions, "sha256": digest}
