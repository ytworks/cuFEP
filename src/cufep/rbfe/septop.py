"""Separated topologies (Rocklin, Mobley & Dill, JCP 138, 085104, 2013).

Both ligands retain their internal interactions. The complex has two independent
orientational restraints. At either end only the decoupled ligand is restrained.
The configurational integral of that restraint is included exactly once, as a
constant in the complex Hamiltonian, so every MBAR estimate includes it.
"""
from __future__ import annotations

import math

import numpy as np
import openmm as mm

from cufep.alchemy.factory import LAMBDA_RESTRAINTS
from cufep.alchemy.restraints import (
    K_R_DEFAULT,
    R_GAS,
    BoreschRestraint,
    RestraintSearchSettings,
    anchor_margins,
    backbone_hosts,
    flat_rule_problem,
    measure_anchors,
)
from cufep.workflow import KCAL, WorkflowError, record_digest, restraint_anchor_problems, restraint_in_system

CHARGE = "septop_charge"
INSERT = "septop_insert"
DELETE = "septop_delete"
RESTRAIN_A = "septop_restrain_a"
RESTRAIN_B = "septop_restrain_b"


def parameters(x: float, sqrt_s: float) -> dict[str, float]:
    """Five segments. Only the charges carry the REST2 factor here."""
    def ramp(lo, hi):
        return min(1.0, max(0.0, (x - lo) / (hi - lo)))

    return {RESTRAIN_A: ramp(0.0, 0.1) ** 2, INSERT: ramp(0.1, 0.4), CHARGE: sqrt_s * ramp(0.4, 0.6),
            DELETE: ramp(0.6, 0.9), RESTRAIN_B: (1 - ramp(0.9, 1.0)) ** 2}


def _central_heavy(topology, positions, atoms):
    members = set(atoms)
    heavy = [a.index for a in topology.atoms() if a.index in members and a.element.atomic_number > 1]
    if not heavy:
        raise WorkflowError("SepTop needs a heavy atom in each ligand")
    centre = positions[heavy].mean(axis=0)
    return sorted(heavy, key=lambda i: (np.linalg.norm(positions[i] - centre), i))


def pose_options(cfg, leg):
    """Only non-default settings enter the pose record so legacy samples remain usable."""
    rc = cfg.alchemy.septop_restraints
    if leg == "complex" and cfg.alchemy.topology == "septop" and rc.selection == "pose" and rc.pose_settings:
        return rc.model_dump(mode="json", exclude={"interactions"})
    return None


def _restraint(topology, positions, box, ligand, temperature, options):
    """Choose two bonded triples deterministically from the supplied complex pose.

    A guest atom near the centre and the closest backbone triple that pass the
    existing geometry checks. This uses a single pose, not an MD-based search.
    """
    from cufep.alchemy.lrc import minimum_image

    settings = RestraintSearchSettings()
    if options:
        settings.k_r = options.get("k_r_kcal_per_A2", 10.0) * KCAL * 100.0
        settings.k_angle = options.get("k_angle_kcal_per_rad2", 80.0) * KCAL
        settings.host_min_distance_nm = options.get("host_min_distance_nm", settings.host_min_distance_nm)
        settings.host_max_distance_nm = options.get("host_max_distance_nm", settings.host_max_distance_nm)
    margin = anchor_margins(settings, temperature)
    atoms = _central_heavy(topology, positions, ligand)
    bonds = {i: [] for i in atoms}
    for a, b in topology.bonds():
        if a.index in bonds and b.index in bonds:
            bonds[a.index].append(b.index)
            bonds[b.index].append(a.index)
    hosts = [triplet for chain in backbone_hosts(topology).values() for triplet in (chain, chain[::-1])]
    if not hosts:
        raise WorkflowError("SepTop needs a protein backbone with N, CA and C anchors")
    for g0 in atoms:
        guests = [(g0, j, k) for j in sorted(bonds[g0]) for k in sorted(bonds[j]) if k != g0]
        if not guests:
            continue
        delta = minimum_image(positions[[h[0] for h in hosts]] - positions[g0], box)
        for d, host in sorted(zip(np.linalg.norm(delta, axis=1), hosts)):
            if not settings.host_min_distance_nm <= d <= settings.host_max_distance_nm:
                continue
            for guest in guests:
                indices = list(host + guest)
                measured = measure_anchors(host, guest, ligand, positions[indices][None], indices, box[None], margin)
                if measured.problem is None and np.isfinite(measured.values).all():
                    return BoreschRestraint(host, guest, *map(float, measured.values[0]),
                                            settings.k_r, *([settings.k_angle] * 5))
    raise WorkflowError("no valid SepTop Boresch anchors in the prepared pose of this ligand")


def check_geometry(record, hybrid, protein, positions, box):
    """Validate both remapped restraints where the hybrid starts, including the ghost."""
    for side, atoms in (("a", hybrid.atoms_a), ("b", hybrid.atoms_b)):
        r = BoreschRestraint.from_dict(record[f"restraint_{side}"])
        errors = restraint_anchor_problems(r.host_atoms, r.guest_atoms, {"protein": protein, "ligand": atoms})
        if errors:
            raise WorkflowError(f"SepTop {side.upper()} hybrid: " + ", ".join(errors))
        indices = list(r.host_atoms + r.guest_atoms)
        m = measure_anchors(r.host_atoms, r.guest_atoms, atoms, positions[indices][None], indices, box[None], None)
        theta = np.concatenate([m.held_theta, [[r.theta_a0, r.theta_b0]]])
        problem = m.problem or flat_rule_problem(r.k_theta_a, r.k_theta_b, theta, record["temperature_K"])
        if problem or not np.isfinite(m.values).all():
            raise WorkflowError(f"SepTop {side.upper()} hybrid: {problem or 'non-finite anchor geometry'}")


def install(hybrid, topology, box, leg: str, settings: dict, *, selections=None, protein=None, pose=None) -> dict:
    """Install the restraint and any standard-state or symmetry offset before serialization."""
    from cufep.rbfe.hybrid import HYBRID_GROUP, LAMBDA_STERICS_CORE

    a, b = hybrid.atoms_a, hybrid.atoms_b
    pos = hybrid.positions
    # Coincident coordinates (including a pose compared to itself) can give 0/0
    # in the PME exclusion correction, even for a pair excluded at every lambda.
    if np.any(np.linalg.norm(pos[list(a), None] - pos[list(b)], axis=-1) < 1e-6):
        pos[list(b), 0] += 1e-4
    if leg == "solvent":
        # The same zero-length spring at both ends. Integration over the ghost's
        # translation and rotation gives the same factor whichever ligand is real.
        i, j = [_central_heavy(topology, pos, atoms)[0] for atoms in (a, b)]
        spring = mm.HarmonicBondForce()
        spring.setName("cufep_septop_solvent")
        spring.addBond(i, j, 0.0, K_R_DEFAULT)
        spring.setForceGroup(HYBRID_GROUP)
        hybrid.system.addForce(spring)
        return {"spring_atoms": [i, j], "k_r": K_R_DEFAULT, "offset_kj_mol": 0.0}
    temperature = settings["temperature_K"]
    if selections is None:
        ra, rb = [_restraint(topology, pos, box, atoms, temperature, pose) for atoms in (a, b)]
        if pose:
            settings = dict(settings, selection="pose", pose_settings=pose)
    else:
        ra, rb = [restraint_in_system(BoreschRestraint.from_dict(selections[side]["restraint"]), mapping)
                  for side, mapping in (("a", hybrid.a_to_hybrid), ("b", hybrid.b_to_hybrid))]
        settings = dict(settings, selection=selections["a"]["info"]["selection"], endpoints=selections,
                        endpoints_digest=record_digest(selections))
        check_geometry(dict(settings, restraint_a=ra.to_dict(), restraint_b=rb.to_dict()), hybrid, protein, pos, box)
    release_a, release_b = [r.release_free_energy(temperature) for r in (ra, rb)]
    na, nb = settings["multiplicity"]
    symmetry = R_GAS * temperature * math.log(na / nb)
    # B is inserted from 1 M into its restraint, A is released to 1 M.
    offset = release_a - release_b + symmetry
    for r, name, default in ((ra, RESTRAIN_A, 0.0), (rb, RESTRAIN_B, 1.0)):
        force = r.create_force()
        force.setName(f"cufep_{name}")
        force.setGlobalParameterName(0, name)
        force.setGlobalParameterDefaultValue(0, default)
        expression = force.getEnergyFunction().replace(LAMBDA_RESTRAINTS, name)
        if name == RESTRAIN_A:
            # A single configuration-independent shift. No second correction in analysis.
            force.addGlobalParameter(LAMBDA_STERICS_CORE, 0.0)
            expression = f"({offset!r})*{LAMBDA_STERICS_CORE}+" + expression
        force.setEnergyFunction(expression)
        force.setForceGroup(HYBRID_GROUP)
        hybrid.system.addForce(force)
    return {**settings, "restraint_a": ra.to_dict(), "restraint_b": rb.to_dict(),
            "release_a_kj_mol": release_a, "release_b_kj_mol": release_b,
            "symmetry_kj_mol": symmetry, "offset_kj_mol": offset}
