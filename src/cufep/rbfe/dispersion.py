"""Homogeneous hybrid LJ correction for a fixed cell with a variable number of waters.

OpenMM 8.6.1 can abort in CustomNonbondedForce's numerical long-range integral
when both particle parameters (ghost waters) and globals (HREX) change on CUDA.
In a fixed cell the integral is a constant in space. Evaluate it analytically
in the same force group, including the active water count and REST2 scaling.
NPT and pre-equilibration keep OpenMM's native volume-dependent correction.
"""
from __future__ import annotations

import math

import numpy as np
import openmm as mm

from cufep.alchemy.factory import REST2_DQ
from cufep.rbfe.hybrid import STERIC_LAMBDAS
from cufep.sampling.gcmc import hybrid_lj_force

ACTIVE_WATERS = "cufep_lrc_active_waters"


def _coefficients(sigmas, epsilons, cutoff, factor):
    """Environment sum as a polynomial in the ligand sigma, using the binomial expansion
    of ((sigma_i+sigma_j)/2)^p at p=6,12. Epsilon mixes geometrically at each endpoint.
    """
    coefficients = np.zeros(13)
    root = np.sqrt(epsilons)
    for p, integral in ((12, 1 / (9 * cutoff**9)), (6, -1 / (3 * cutoff**3))):
        for k in range(p + 1):
            moment = np.sum(root * sigmas**(p - k))
            coefficients[k] += factor * integral * math.comb(p, k) * moment / 2**p
    return coefficients


def fixed_cell_correction(hybrid, spec, box):
    """Replace the hybrid LJ tail after the last NPT step and before any water switches."""
    system = hybrid.system
    lj, _ = hybrid_lj_force(system)
    if not lj.getUseLongRangeCorrection():
        return
    n = system.getNumParticles()
    # OpenMM normalises the interaction-group sum by N(N+1)/2 and multiplies by N^2/2V.
    factor = 16 * np.pi * n / ((n + 1) * np.linalg.det(box))
    hot_env = set(hybrid.rest2_atoms)
    water = set(spec.waters.ravel())
    sites = {i for w in hybrid.alchemical_waters for i in w}
    oxygens = tuple(w[0] for w in hybrid.alchemical_waters)
    if water & (hot_env | sites) or any(not np.all(vals[spec.waters] == vals[spec.waters[0]])
                                        for vals in (spec.sigma, spec.epsilon)):
        raise ValueError("the fixed-cell correction requires identical waters outside the hot region")
    cold = set(range(n)) - set(hybrid.ligand_atoms) - water - hot_env - sites
    types = [("1", sorted(cold)), (ACTIVE_WATERS, spec.waters[0])]
    if hot_env:
        types.append((f"(1+{REST2_DQ})", sorted(hot_env)))
    terms = []
    max_sigma = 0.
    for count, atoms in types:
        if not len(atoms):
            continue
        sigma, eps = spec.sigma[atoms], spec.epsilon[atoms]
        max_sigma = max(max_sigma, sigma[eps > 0].max(initial=0.))
        coeffs = _coefficients(sigma, eps, spec.cutoff_nm, factor)
        polynomial = "+".join(f"({c:.17g})*sig^{i}" for i, c in enumerate(coeffs))
        terms.append(f"{count}*({polynomial})")

    # Ligand and transforming oxygen atoms against the static LJ types (including mobile water).
    forces = [_tail_force(lj, hybrid, spec, hybrid.ligand_atoms + oxygens, "+".join(terms), max_sigma)]
    # Both partners' LJ parameters change. Mix at each endpoint before interpolating
    # the pair, with the unique atom's steric lambda where there is one.
    if oxygens:
        tail = f"({factor / (9 * spec.cutoff_nm**9):.17g})*sig^12-({factor / (3 * spec.cutoff_nm**3):.17g})*sig^6"
        for k, oxygen in enumerate(oxygens):
            forces.append(_tail_force(lj, hybrid, spec, hybrid.ligand_atoms + oxygens[:k], tail, 0., oxygen))
    lj.setUseLongRangeCorrection(False)
    for force in forces:
        system.addForce(force)


def _tail_force(lj, hybrid, spec, atoms, tail, max_sigma, oxygen=None):
    hot = f"(1+isHot*{REST2_DQ})" if hybrid.rest2 else "1"
    core, insert, delete = STERIC_LAMBDAS
    force = mm.CustomExternalForce(
        f"{hot}*((1-t)*rootA+t*rootB)*({tail});sig=(1-t)*sigA+t*sigB;"
        f"t=(1-old-new)*{core}+old*{delete}+new*{insert}")
    force.setName("cufep_hybrid_fixed_cell_lrc")
    force.setForceGroup(lj.getForceGroup())
    if oxygen is None:
        force.addGlobalParameter(ACTIVE_WATERS, int(spec.initial_on().sum()))
    else:
        osa, oea, osb, oeb = lj.getParticleParameters(oxygen)[:4]
        max_sigma = max(osa, osb)
    for key in STERIC_LAMBDAS:
        force.addGlobalParameter(key, 0.)
    if hybrid.rest2:
        force.addGlobalParameter(REST2_DQ, 0.)
    for key in ("sigA", "rootA", "sigB", "rootB", "old", "new", "isHot"):
        force.addPerParticleParameter(key)
    for i in atoms:
        sa, ea, sb, eb, old, new, *heated = lj.getParticleParameters(i)
        # Only the regular LJ branch may contribute to the integral from the cutoff outwards.
        if (old or new) and hybrid.softcore_alpha * (26/7)**(1/6) * (max(sa, sb) + max_sigma)/2 > spec.cutoff_nm:
            raise ValueError("the hybrid soft core extends beyond the fixed-cell dispersion cutoff")
        if oxygen is not None:
            sa, ea, sb, eb = (sa+osa)/2, ea*oea, (sb+osb)/2, eb*oeb
        force.addParticle(i, [sa, math.sqrt(ea), sb, math.sqrt(eb), old, new, heated[0] if heated else 0.])
    return force
