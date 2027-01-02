"""Compensating sites and physical endpoints of directed hybrid transformations."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u

from cufep.alchemy.charge import base_charge, heavy_solute, require_charge
from cufep.workflow import WorkflowError


def edge_charge(cfg, a, b):
    qa, qb = getattr(a, "formal_charge", 0), getattr(b, "formal_charge", 0)
    if qa == qb == 0:
        return {}
    info = {"formal_charges_e": [qa, qb], "water": cfg.forcefield.water}
    if qa == qb:
        return {**info, "method": cfg.alchemy.same_charge_balance}
    if cfg.alchemy.charge_change != "water_to_ion":
        raise WorkflowError(f"{a.name} -> {b.name} changes the net charge by {qb-qa:+d} e. "
                            "Set alchemy.charge_change: water_to_ion")
    if abs(qb - qa) > 2:
        raise WorkflowError(f"{a.name} -> {b.name}: water_to_ion supports only ±1 or ±2 e")
    return {**info, "method": "water_to_ion", "ion_min_distance_nm": cfg.alchemy.ion_min_distance_nm,
            "ion": "Na+" if qa > qb else "Cl-"}


def _ion_parameters(forcefield, species):
    element = app.element.sodium if species == "Na+" else app.element.chlorine
    top = app.Topology()
    name = element.symbol.upper()
    top.addAtom(name, element, top.addResidue(name, top.addChain()))
    system = forcefield.createSystem(top)
    return _nb(system).getParticleParameters(0)


def _nb(system):
    nb, = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    return nb


def _farthest(xyz, box, reference, candidates, count, minimum):
    """Maximize the nearest site-site distance including all periodic images.

    Unlike a cutoff search, the ordering matters even for sites beyond half a cell.
    OpenMM reduced boxes use the central image and its 26 neighbours.
    """
    from itertools import product

    from scipy.spatial import cKDTree

    if len(candidates) < count:
        raise WorkflowError(f"need {count} eligible bulk sites, found {len(candidates)}")
    inverse = np.linalg.inv(box)

    def wrap(points):
        return ((points @ inverse) % 1.) @ box

    def distances(points, others):
        copies = np.asarray(list(product((-1, 0, 1), repeat=3))) @ box
        tree = cKDTree((wrap(others)[None, :, :] + copies[:, None, :]).reshape(-1, 3))
        return tree.query(points)[0].min(axis=1)

    sites = wrap(xyz[candidates])
    d = distances(sites, reference)
    selected, separations = [], []
    for _ in range(count):
        k = int(np.argmax(d))
        if not d[k] >= minimum:
            raise WorkflowError(f"need {count} eligible bulk sites at least {minimum:g} nm away from both "
                                "solutes and one another")
        selected.append(candidates[k])
        separations.append(float(d[k]))
        d = np.minimum(d, distances(sites, sites[k]))
        d[k] = -np.inf
    return selected, separations


def select_sites(a, atoms_a, b, atoms_b, count, minimum, *, water, membrane_info, ion=None):
    top = a.topology
    xyz = np.asarray(a.positions.value_in_unit(u.nanometer))
    box = np.asarray(top.getPeriodicBoxVectors().value_in_unit(u.nanometer))
    pose = np.asarray(b.positions.value_in_unit(u.nanometer))
    last = max(atoms_a)
    protein = [i.index for i in top.atoms() if i.index < min(atoms_a)
               and i.residue.name != "HOH" and len(list(i.residue.atoms())) > 1]
    reference = np.vstack((xyz[heavy_solute(top, protein)], xyz[atoms_a], pose[atoms_b]))
    candidates = []
    for residue in top.residues():
        members = list(residue.atoms())
        if not members or members[0].index <= last:
            continue
        if water:
            if residue.name != "HOH":
                continue
            members.sort(key=lambda a: 0 if a.element == app.element.oxygen else 2 if a.element is None else 1)
            if (len(members) not in (3, 4) or [a.element for a in members[:3]] !=
                    [app.element.oxygen, app.element.hydrogen, app.element.hydrogen]):
                raise WorkflowError("expected three- or four-site bulk water")
        elif len(members) != 1 or members[0].element != ion:
            continue
        indices = [a.index for a in members]
        if membrane_info:
            # Reuse the membrane builder's own outer bulk threshold, centred at z=0.
            z = xyz[indices, 2]
            z = z - box[2, 2] * np.rint(z / box[2, 2])
            plane = membrane_info["phosphate_plane_nm"]
            limit = (plane + 0.3 if plane > 0 else 2.) + 0.2
            if not (np.all(z > limit) or np.all(z < -limit)):
                continue
        candidates.append(indices)
    return _farthest(xyz, box, reference, candidates, count, minimum)


def prepare_charge(plan, a, sa, ia, b, sb, ib, core, forcefield, membrane_info):
    """Modify only selected B solvent particles. A, B and hybrid have distinct ligand indexing."""
    qa, qb = plan["formal_charges_e"]
    na, nb = _nb(sa), _nb(sb)
    record = dict(plan)
    if qa != qb:
        waters, distances = select_sites(a, ia, b, ib, abs(qa-qb), plan["ion_min_distance_nm"],
                                         water=True, membrane_info=membrane_info)
        ion = _ion_parameters(forcefield, plan["ion"])
        a_env, b_env = set(ia), set(ib)
        mapping = dict(zip((i for i in range(sa.getNumParticles()) if i not in a_env),
                           (i for i in range(sb.getNumParticles()) if i not in b_env), strict=True))
        for oxygen, *sites in waters:
            nb.setParticleParameters(mapping[oxygen], *ion)
            for site in sites:
                _, sigma, _ = nb.getParticleParameters(mapping[site])
                nb.setParticleParameters(mapping[site], 0., sigma, 0.)
        record.update(alchemical_waters=waters, atoms=[w[0] for w in waters],
                      initial_separation_nm=distances,
                      sigma_nm_epsilon_kj_mol=[ion[1].value_in_unit(u.nanometer),
                                               ion[2].value_in_unit(u.kilojoule_per_mole)])
    elif plan["method"] == "solvent_ions":
        element = app.element.chlorine if qa > 0 else app.element.sodium
        ions, distances = select_sites(a, ia, b, ib, abs(qa), 0., water=False,
                                       membrane_info=membrane_info, ion=element)
        record.update(atoms=[w[0] for w in ions], ion="Cl-" if qa > 0 else "Na+",
                      initial_separation_nm=distances)
    else:
        record["atoms"] = heavy_solute(a.topology, core)
        if not record["atoms"]:
            raise WorkflowError("mapped_core needs a mapped heavy atom")
    for force, ids, formal in ((na, ia, qa), (nb, ib, qb)):
        require_charge(base_charge(force, ids), formal, "ligand partial")
        require_charge(base_charge(force))
    return record


def prep_digest(directory, leg, info):
    h = hashlib.sha256(json.dumps(info, sort_keys=True, allow_nan=False).encode())
    for endpoint in ("a", "b"):
        for suffix in ("_system.xml", "_topology.json", ".npz"):
            path = directory / f"{leg}_{endpoint}{suffix}"
            if path.is_symlink() or not path.is_file():
                raise WorkflowError(f"{path}: missing or linked charged endpoint")
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
    return h.hexdigest()


def check_preparation(directory, info):
    plan = (info.get("made_from") or {}).get("charge")
    if not plan:
        if any(leg.get("charge") for leg in info.get("legs", {}).values()):
            raise WorkflowError("missing charge protocol in the edge preparation")
        return
    for leg in ("solvent", "complex"):
        item = (info.get("legs") or {}).get(leg) or {}
        record = item.get("charge")
        if (not isinstance(record, dict) or "mapping" not in item or any(record.get(k) != v for k, v in plan.items())
                or prep_digest(directory, leg, {"charge": record, "mapping": item["mapping"]})
                != item.get("charge_sha256")):
            raise WorkflowError(f"{leg}: charged endpoint or compensating sites changed")


def charge_windows(conditions):
    """Check the mandatory state and total charge records before analysis or combination."""
    states, totals = conditions.get("states"), conditions.get("charge_totals_e")
    if not states or not totals or len(states) != len(totals):
        raise WorkflowError("missing or inconsistent hybrid window charges")
    windows = []
    for state, q in zip(states, totals, strict=True):
        require_charge(q)
        windows.append({"lambda": state["lambda_hybrid"], "rest2_scale": state.get("rest2_scale", 1.),
                        "total_charge_e": q})
    return windows
