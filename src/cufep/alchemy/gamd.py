"""Local dihedral GaMD for a leg of cuFEP.

For each region, add 0.5 k max(E - V, 0)^2 (Miao, Feher and McCammon, JCTC 2015,
doi:10.1021/acs.jctc.5b00436). Here k includes the weight along the leg. The choice
of regions and weight is cuFEP's. V is the sum of the proper torsions of the
region at the lambda of this window. The original forces stay in the System. A
CustomCVForce adds just the boost, including in the energies of MC proposals.

Without REST2 the ligand sum is affine in lambda_torsions and the optional
pocket sum is constant. With REST2 each region has two such sums, of the
unscaled and scaled terms, each read at lambda_torsions 0 and 1 before any
scaling. Thus one reading gives V for *all* candidate states, before the
nonlinear boost is applied. Energies in kJ/mol, k in mol/kJ.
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
    REST2_DS,
    REST2_GROUP,
    REST2_TORSION_FORCE_NAME,
    SOFTENED_GROUP,
    SOFTENED_TORSION_FORCE_NAME,
    AlchemyError,
    bonded_pairs,
)
from cufep.rbfe.hybrid import (
    CORE_PROPER_TORSION_FORCE_NAME,
    CORE_TORSION_FORCE_NAME,
    HYBRID_GROUP,
    HYBRID_HOT_GROUP,
)

GAMD_GROUP = 9
GAMD_FORCE_NAME = "cufep_gamd_dihedrals"
_REGIONS = ("ligand", "pocket")
REST2_BASIS = "rest2-v1"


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
    """Unscaled torsion energies in the order of the variables of :func:`install_gamd`."""
    for force in context.getSystem().getForces():
        if force.getName() == GAMD_FORCE_NAME:
            return np.asarray(force.getCollectiveVariableValues(context), dtype=float)
    raise ValueError("this System has no GaMD force")


def n_regions(basis) -> int:
    """Number of regions in a single frame's basis or a batch of frames."""
    shape = np.shape(basis)
    if shape and shape[-1] in (2, 3):
        return shape[-1] - 1
    if shape and shape[-1] in (4, 8):
        return shape[-1] // 4
    raise ValueError("GaMD needs a basis of 2 or 3 energies, or 4 or 8 with REST2")


def region_energies(basis, state) -> np.ndarray:
    """Region energies in one state for one or many configurations (last axis of basis)."""
    values = np.asarray(basis, dtype=float)
    count = n_regions(values)
    z = state.lambda_hybrid if hasattr(state, "lambda_hybrid") else state.lambda_torsions
    if values.shape[-1] == 4 * count:
        s = state.rest2_energy_scale
        c0, c1, h0, h1 = (values[..., j::4] for j in range(4))
        return (1.0 - z) * (c0 + s * h0) + z * (c1 + s * h1)
    if state.rest2_scale != 1.0:
        raise ValueError("a REST2 state needs separate hot and unscaled GaMD terms")
    ligand = (1.0 - z) * values[..., 0] + z * values[..., 1]
    return np.concatenate((ligand[..., None], values[..., 2:]), axis=-1)


def _terms(force, hybrid: bool, rest2: bool):
    """Yield atoms and Fourier parameters (periodicity, phase, k) at each end of lambda_torsions."""
    if isinstance(force, mm.PeriodicTorsionForce):
        for i in range(force.getNumTorsions()):
            a, b, c, d, n, phase, k = force.getTorsionParameters(i)
            term = n, phase.value_in_unit(unit.radian), k.value_in_unit(unit.kilojoule_per_mole)
            if term[2] != 0.0:  # in particular, omit the copies zeroed when torsions were softened
                yield (a, b, c, d), term, term
    elif force.getName() == REST2_TORSION_FORCE_NAME or (force.getName() == SOFTENED_TORSION_FORCE_NAME and not hybrid):
        softened = force.getName() == SOFTENED_TORSION_FORCE_NAME
        for i in range(force.getNumTorsions()):
            a, b, c, d, (k, n, phase) = force.getTorsionParameters(i)
            if k != 0.0:
                term = int(n), phase, k
                yield (a, b, c, d), None if softened else term, term
    elif hybrid and (force.getName() == CORE_PROPER_TORSION_FORCE_NAME
                     or (rest2 and force.getName() == CORE_TORSION_FORCE_NAME)):
        # With partial REST2, group 4 also has proper torsions. Check the bond graph
        # for both groups, including terms switched off/on at a dummy end.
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


def _scaled_source(source, hybrid: bool) -> bool:
    """Check the builder's placement of the torsions against the groups used in cross energies."""
    if not isinstance(source, mm.CustomTorsionForce):
        return False
    groups = {REST2_TORSION_FORCE_NAME: REST2_GROUP}
    if hybrid:
        groups.update({CORE_PROPER_TORSION_FORCE_NAME: HYBRID_HOT_GROUP, CORE_TORSION_FORCE_NAME: HYBRID_GROUP})
    else:
        groups[SOFTENED_TORSION_FORCE_NAME] = SOFTENED_GROUP
    group = groups.get(source.getName())
    params = {source.getGlobalParameterName(i) for i in range(source.getNumGlobalParameters())}
    scaled = REST2_DS in params
    if group != source.getForceGroup() or scaled != (group != HYBRID_GROUP):
        raise AlchemyError(f"GaMD cannot identify the REST2 scaling of {source.getName()}")
    return scaled


def _scaled_energy(region: str, columns: tuple[str, ...], varying: bool) -> str:
    """The same interpolation as region_energies, with s = 1 + rest2_ds."""
    c0, c1, h0, h1 = columns
    left, right = f"({c0}+(1+{REST2_DS})*{h0})", f"({c1}+(1+{REST2_DS})*{h1})"
    v = f"((1-{LAMBDA_TORSIONS})*{left}+{LAMBDA_TORSIONS}*{right})" if varying else left
    return f"0.5*gamd_{region}_k*max(gamd_{region}_E-{v},0)^2"


def install_gamd(system: mm.System, ligand_atoms, pocket_atoms, bonds, *, hybrid: bool, hot_atoms=None) -> dict:
    """Add a zero-initialised boost to a stock alchemical System before backend conversion.

    As in the REST2 construction, a proper torsion is a chain of three bonds including
    constraints. For the hybrid the graph must include bonds from both end states. With
    REST2, hot_atoms is the builder's whole hot set, independent of the boost regions.
    Per region the four collective variables are the unscaled terms at z=0,1 and the
    hot terms at z=0,1. The latter acquire s only when evaluating a particular state.
    """
    ligand = set(map(int, ligand_atoms))
    pocket = set(map(int, pocket_atoms))
    if not ligand or ligand & pocket or any(i < 0 or i >= system.getNumParticles() for i in ligand | pocket):
        raise AlchemyError("GaMD needs ligand atoms and a disjoint optional pocket in the System")
    if hybrid and (pocket or bonds is None):
        raise AlchemyError("GaMD of a hybrid needs its bond graph and acts on the ligand alone")
    graph = bonded_pairs(system) if bonds is None else {(min(i, j), max(i, j)) for i, j in bonds}
    members = {"ligand": ligand}
    if pocket:
        members["pocket"] = pocket
    rest2 = hot_atoms is not None
    sources = system.getForces()
    if rest2 != any(f.getName() == REST2_TORSION_FORCE_NAME for f in sources):
        raise AlchemyError("GaMD needs hot atoms if and only if the System was built with REST2")
    hot = set(map(int, hot_atoms)) if rest2 else set()
    if rest2 and (not hot or min(hot) < 0 or max(hot) >= system.getNumParticles()):
        raise AlchemyError("GaMD needs the REST2 hot atoms of the System")
    columns = {"ligand": ("v0", "v1"), "pocket": ("vp",)}
    if rest2:
        columns = {r: tuple(f"{r}_{suffix}" for suffix in ("c0", "c1", "h0", "h1")) for r in members}
    variables = {name: mm.PeriodicTorsionForce() for r in members for name in columns[r]}
    counts = dict.fromkeys(members, 0)
    varying = False
    for source in sources:
        if source.getForceGroup() == GAMD_GROUP:
            raise AlchemyError("the GaMD force group is already in use")
        scaled = rest2 and _scaled_source(source, hybrid)
        for atoms, left, right in _terms(source, hybrid, rest2):
            region = next((r for r, selected in members.items() if selected.issuperset(atoms)), None)
            if region is None:
                continue
            if not all((min(i, j), max(i, j)) in graph for i, j in pairwise(atoms)):
                if scaled:
                    raise AlchemyError(f"GaMD bond graph disagrees with REST2 for torsion {atoms}")
                continue
            if rest2 and scaled != hot.issuperset(atoms):
                raise AlchemyError(f"GaMD hot atoms disagree with the REST2 force for torsion {atoms}")
            # Count Fourier terms, including duplicates. Only zeroed originals were
            # skipped by _terms. A fixed term contributes once at either end.
            pair = columns[region][2:4] if scaled else columns[region][:2]
            for name, term in zip(pair, (left, right)):
                _copy_term(variables[name], atoms, term, source.usesPeriodicBoundaryConditions())
            varying |= left != right
            counts[region] += 1
    regions = []
    for region, selected in members.items():
        if not counts[region]:
            raise AlchemyError(f"GaMD {region} has no nonzero proper torsion terms")
        regions.append({"name": region, "atom_indices": sorted(selected), "n_terms": counts[region]})

    # Do not introduce lambda_torsions in an ABFE leg that has no softened torsions.
    if rest2:
        expression = " + ".join(_scaled_energy(r, columns[r], varying) for r in members)
    else:
        v = f"((1-{LAMBDA_TORSIONS})*v0 + {LAMBDA_TORSIONS}*v1)" if varying else "v0"
        expression = f"0.5*gamd_ligand_k*max(gamd_ligand_E-{v},0)^2"
        if pocket:
            expression += " + 0.5*gamd_pocket_k*max(gamd_pocket_E-vp,0)^2"
    force = mm.CustomCVForce(expression)
    force.setName(GAMD_FORCE_NAME)
    force.setForceGroup(GAMD_GROUP)
    for name, variable in variables.items():
        force.addCollectiveVariable(name, variable)
    if rest2:
        force.addGlobalParameter(REST2_DS, 0.0)
    if varying:
        force.addGlobalParameter(LAMBDA_TORSIONS, 0.0 if hybrid else 1.0)
    for name, value in boost_parameters(((0.0, 0.0),) * len(regions)).items():
        force.addGlobalParameter(name, value)
    digest = hashlib.sha256(mm.XmlSerializer.serialize(force).encode()).hexdigest()
    system.addForce(force)
    manifest = {"regions": regions, "sha256": digest}
    if rest2:
        manifest.update(basis=REST2_BASIS, hot_atoms=sorted(hot))
    return manifest
