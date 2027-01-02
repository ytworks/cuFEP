"""Compensating sites and physical endpoints of directed hybrid transformations."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u

from cufep.alchemy.charge import (
    CHARGE_TOLERANCE,
    ChargeSiteError,
    base_charge,
    charge_reference,
    heavy_solute,
    require_charge,
)
from cufep.workflow import WorkflowError

_IONS = {"Na+": (app.element.sodium, 1), "Cl-": (app.element.chlorine, -1)}


def edge_charge(cfg, a, b, *, selected=True):
    qa, qb = getattr(a, "formal_charge", 0), getattr(b, "formal_charge", 0)
    if qa == qb == 0:
        return {}
    info = {"formal_charges_e": [qa, qb], "water": cfg.forcefield.water}
    if qa == qb:
        if cfg.alchemy.same_charge_balance == "solvent_ions":
            info["ion_min_distance_nm"] = cfg.alchemy.ion_min_distance_nm
        return {**info, "method": cfg.alchemy.same_charge_balance}
    if selected and cfg.alchemy.charge_change != "water_to_ion":
        raise WorkflowError(f"{a.name} -> {b.name} changes the net charge by {qb-qa:+d} e. "
                            "Set alchemy.charge_change: water_to_ion")
    if abs(qb - qa) > 2:
        raise WorkflowError(f"{a.name} -> {b.name}: water_to_ion supports only ±1 or ±2 e")
    return {**info, "method": "water_to_ion", "ion_min_distance_nm": cfg.alchemy.ion_min_distance_nm,
            "ion": "Na+" if qa > qb else "Cl-"}


def _ion_lj(parameters):
    _, sigma, epsilon = parameters
    lj = [sigma.value_in_unit(u.nanometer), epsilon.value_in_unit(u.kilojoule_per_mole)]
    if not all(np.isfinite(x) and x > 0 for x in lj):
        raise WorkflowError("expected positive finite ion sigma and epsilon")
    return lj


def _ion_parameters(forcefield, species):
    if species not in _IONS:
        raise WorkflowError(f"unsupported compensating ion {species}")
    element, sign = _IONS[species]
    top = app.Topology()
    name = element.symbol.upper()
    top.addAtom(name, element, top.addResidue(name, top.addChain()))
    system = forcefield.createSystem(top)
    parameters = _nb(system).getParticleParameters(0)
    require_charge(parameters[0].value_in_unit(u.elementary_charge), sign, species)
    return parameters


def _nb(system):
    nb, = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    return nb


def _farthest(xyz, box, reference, candidates, count, minimum, ion_summary=None):
    """Maximize the nearest site-site distance including all periodic images.

    Unlike a cutoff search, the ordering matters even for sites beyond half a cell.
    OpenMM reduced boxes use the central image and its 26 neighbours.
    """
    from itertools import product

    from scipy.spatial import cKDTree

    inverse = np.linalg.inv(box)

    def wrap(points):
        return ((points @ inverse) % 1.) @ box

    def distances(points, others):
        copies = np.asarray(list(product((-1, 0, 1), repeat=3))) @ box
        tree = cKDTree((wrap(others)[None, :, :] + copies[:, None, :]).reshape(-1, 3))
        return tree.query(points)[0].min(axis=1)

    sites = wrap(xyz[candidates])
    d = distances(sites, reference) if candidates else np.empty(0)
    eligible = int(np.count_nonzero(d >= minimum))
    if ion_summary is not None:
        ion_summary.update(ion_candidate_count=len(candidates), eligible_ion_count=eligible,
                           farthest_ion_nm=float(d.max()) if candidates else None)

    def choose(dist, remaining):
        # Prefer the farthest site. If it blocks all combinations, retry the next
        # best first site. Remove each tried site so no subset is tested twice.
        while np.count_nonzero(dist >= minimum) >= remaining:
            k = int(np.argmax(dist))
            separation = float(dist[k])
            dist[k] = -np.inf
            if remaining == 1:
                return [(candidates[k], separation)]
            rest = choose(np.minimum(dist, distances(sites, sites[k])), remaining - 1)
            if rest:
                return [(candidates[k], separation), *rest]

    result = choose(d, count)
    if not result:
        raise ChargeSiteError(f"need {count} eligible bulk sites at least {minimum:g} nm away from both "
                              f"solutes and one another, {eligible} of {len(candidates)} clear the solutes")
    return [site for site, _ in result], [distance for _, distance in result]


def select_sites(a, atoms_a, b, atoms_b, count, minimum, *, water, membrane_info, ion=None, nb=None, ion_summary=None):
    top = a.topology
    xyz = np.asarray(a.positions.value_in_unit(u.nanometer))
    box = np.asarray(top.getPeriodicBoxVectors().value_in_unit(u.nanometer))
    pose = np.asarray(b.positions.value_in_unit(u.nanometer))
    last = max(atoms_a)
    reference = np.vstack((xyz[charge_reference(top, atoms_a)], xyz[atoms_a], pose[atoms_b]))
    if not water:
        element, sign = _IONS[ion]
        excluded = {i for k in range(nb.getNumExceptions()) for i in nb.getExceptionParameters(k)[:2] if i > last}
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
        elif (len(members) != 1 or members[0].element != element or members[0].index in excluded
              or not abs(base_charge(nb, [members[0].index]) - sign) < CHARGE_TOLERANCE):
            continue
        indices = [a.index for a in members]
        if membrane_info:
            # Reuse the membrane builder's own outer bulk threshold, centred at z=0.
            z = xyz[indices, 2]
            z = z - box[2, 2] * np.rint(z / box[2, 2])
            plane = membrane_info["phosphate_plane_nm"]
            limit = (plane + 0.3 if plane > 0 else 2.) + 0.2
            # A bulk water may straddle the periodic boundary at ±Lz/2.
            if not np.all(np.abs(z) > limit):
                continue
        candidates.append(indices)
    return _farthest(xyz, box, reference, candidates, count, minimum, ion_summary)


def prepare_charge(plan, a, sa, ia, b, sb, ib, core, forcefield, membrane_info, *, ion_summary=None):
    """Modify only selected B solvent particles. A, B and hybrid have distinct ligand indexing."""
    qa, qb = plan["formal_charges_e"]
    na, nb = _nb(sa), _nb(sb)
    record = dict(plan)
    if qa != qb:
        waters, distances = select_sites(a, ia, b, ib, abs(qa-qb), plan["ion_min_distance_nm"],
                                         water=True, membrane_info=membrane_info)
        ion = _ion_parameters(forcefield, plan["ion"])
        lj = _ion_lj(ion)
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
                      sigma_nm_epsilon_kj_mol=lj)
    elif plan["method"] == "solvent_ions":
        species = "Cl-" if qa > 0 else "Na+"
        if ion_summary is None:
            ion_summary = {}
        ion_summary.update(requested_method=plan["method"], candidate_ion=species)
        ions, distances = select_sites(a, ia, b, ib, abs(qa), plan["ion_min_distance_nm"], water=False,
                                       membrane_info=membrane_info, ion=species, nb=na, ion_summary=ion_summary)
        atoms = [i for i, in ions]
        record.update(ion_summary, atoms=atoms, ion=species, initial_separation_nm=distances,
                      sigma_nm_epsilon_kj_mol=[_ion_lj(na.getParticleParameters(i)) for i in atoms])
    else:
        record["atoms"] = heavy_solute(a.topology, core)
        if not record["atoms"]:
            raise ChargeSiteError("mapped_core needs a mapped heavy atom")
    for force, ids, formal in ((na, ia, qa), (nb, ib, qb)):
        require_charge(base_charge(force, ids), formal, "ligand partial")
        require_charge(base_charge(force))
    return record


def prepare_charges(plan, inputs):
    """Resolve both legs together, before publishing either prepared system."""
    if plan["method"] != "solvent_ions":
        return {leg: prepare_charge(plan, *args) for leg, args in inputs.items()}
    records, reports, reasons = {}, {}, []
    for leg, args in inputs.items():
        reports[leg] = {}
        try:
            records[leg] = prepare_charge(plan, *args, ion_summary=reports[leg])
        except ChargeSiteError as exc:
            reasons.append(f"{leg}: {exc}")
    if reasons:
        for leg, args in inputs.items():
            records[leg] = prepare_charge(dict(plan, method="mapped_core"), *args)
            records[leg].update(reports[leg], fallback_reason="; ".join(reasons))
    return records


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


def _matches_plan(record, plan):
    if not isinstance(record, dict):
        return False
    method = record.get("method")
    requested = record.get("requested_method", method)
    if any(record.get(k) != v for k, v in plan.items() if k != "method") or requested != plan["method"]:
        return False
    if method == requested:
        return "fallback_reason" not in record
    return requested == "solvent_ions" and method == "mapped_core" and bool(record.get("fallback_reason"))


def check_preparation(directory, info):
    plan = (info.get("made_from") or {}).get("charge")
    if not plan:
        if any(leg.get("charge") for leg in info.get("legs", {}).values()):
            raise WorkflowError("missing charge protocol in the edge preparation")
        return
    identity = None
    for leg in ("solvent", "complex"):
        item = (info.get("legs") or {}).get(leg) or {}
        record = item.get("charge")
        if (not _matches_plan(record, plan) or "mapping" not in item
                or prep_digest(directory, leg, {"charge": record, "mapping": item["mapping"]})
                != item.get("charge_sha256")):
            raise WorkflowError(f"{leg}: charged endpoint or compensating sites changed")
        current = (record["method"], record.get("fallback_reason"), record.get("candidate_ion"),
                   record.get("ion"), record.get("sigma_nm_epsilon_kj_mol"))
        if identity is not None and identity != current:
            raise WorkflowError("compensating sites use different protocols in the two legs")
        identity = current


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
