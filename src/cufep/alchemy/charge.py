"""Exact PME charge accounting and the volume term of compensated systems."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import openmm as mm
import openmm.unit as u

from cufep.alchemy.factory import REST2_DQ, REST2_DS, AlchemyError
from cufep.alchemy.lrc import nearest_image
from cufep.workflow import WorkflowError

CHARGE_TOLERANCE = 1e-8
VOLUME_FORCE = "cufep_charge_dispersion"
WATER_COUNT = "cufep_charge_active_waters"


class ChargeSiteError(AlchemyError, WorkflowError):
    """A unit lacks suitable compensating sites in its solvated box."""


@contextmanager
def preparing_sites(name, count, out_dir, record, failed, log):
    """Keep a failure local in a multi-unit run. A set already handles its units separately."""
    from cufep.workflow import record_units_not_run

    try:
        yield
    except ChargeSiteError as exc:
        if count == 1:
            raise
        reason = f"charge preparation failed: {exc}"
        # Persist immediately, even if another preparation or the start of sampling is interrupted.
        record_units_not_run(out_dir, [], {name: reason}, log, record=record)
        failed[name] = reason
        log(f"{name}: {reason}")
        if len(failed) == count:
            raise ChargeSiteError("; ".join(f"{key}: {why}" for key, why in failed.items())) from exc


def checkpoint_identity(conditions, arrays, extra):
    """Bind a charged checkpoint to its Hamiltonian, schedule, counters and actual array data."""
    identity = {"charge": conditions["settings"]["charge"], "states": conditions["states"],
                "charge_totals_e": conditions["charge_totals_e"],
                "system": conditions["system_sha256"], "extra": extra}
    return _array_digest(identity, arrays)


def start_identity(record, arrays):
    """Bind the starts (including optional water masks) to the sites and ordered states."""
    return _array_digest({"charge": record["settings"]["charge"], "states": record["states"]}, arrays)


def _array_digest(identity, arrays):
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode())
    for name in sorted(arrays):
        data = np.ascontiguousarray(arrays[name])
        digest.update(f"{name}:{data.dtype}:{data.shape}".encode())
        digest.update(data.view(np.uint8))
    return digest.hexdigest()


def check_charge_checkpoint(hrex_dir, conditions):
    from cufep.sampling.storage import ConditionsError

    path = Path(hrex_dir) / "checkpoint.npz"
    if not ((conditions or {}).get("settings") or {}).get("charge") or not path.exists():
        return
    try:
        with np.load(path, allow_pickle=False) as data:
            extra = json.loads(str(data["extra"]))
            saved = extra.pop("charge_sha256")
            arrays = {k: data[k] for k in data.files if k != "extra"}
            if saved != checkpoint_identity(conditions, arrays, extra):
                raise ValueError("the charge path, system or stored state changed")
    except (KeyError, OSError, TypeError, ValueError, AttributeError, BadZipFile, EOFError) as exc:
        raise ConditionsError(f"{path}: invalid charged checkpoint ({exc})") from exc


def _nb(system):
    nb, = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    return nb


def charge_offsets(nb) -> dict[str, float]:
    """Sum the coefficients, not the current values of the parameters."""
    terms = defaultdict(list)
    for k in range(nb.getNumParticleParameterOffsets()):
        name, _, dq, _, _ = nb.getParticleParameterOffset(k)
        terms[name].append(dq)
    return {name: math.fsum(dq) for name, dq in terms.items()}


def base_charge(nb, atoms=None) -> float:
    if atoms is None:
        atoms = range(nb.getNumParticles())
    return math.fsum(nb.getParticleParameters(int(i))[0].value_in_unit(u.elementary_charge) for i in atoms)


def require_charge(value, expected=0., what="PME total"):
    if not abs(value - expected) < CHARGE_TOLERANCE:
        raise AlchemyError(f"{what} charge {value:.12g} e, expected {expected:g} e")


def check_charge(system) -> None:
    """Sufficient for neutrality over continuous paths, including the REST2 basis evaluations."""
    nb = _nb(system)
    require_charge(base_charge(nb))
    for name, dq in charge_offsets(nb).items():
        require_charge(dq, what=name)


def total_charges(system, states) -> list[float]:
    nb = _nb(system)
    base, terms = base_charge(nb), charge_offsets(nb)
    totals = []
    for state in states:
        parameters = state.as_parameters()
        charge = base + math.fsum(parameters[key] * dq for key, dq in terms.items() if dq)
        require_charge(charge)
        totals.append(charge)
    return totals


def heavy_solute(topology, indices):
    selected = set(indices)
    return [a.index for a in topology.atoms() if a.index in selected and a.element and a.element.atomic_number > 1]


def charge_reference(topology, ligand):
    """Heavy atoms of the input receptor, including structural ions, before the ligand."""
    first = min(ligand)
    return [a.index for a in topology.atoms() if a.index < first and a.residue.name != "HOH"
            and a.element and a.element.atomic_number > 1]


def charge_solute(topology, ligand):
    """Reference for each measured distance, also including the ligand's heavy atoms."""
    return charge_reference(topology, ligand) + heavy_solute(topology, ligand)


def ion_distances(positions, box, solute, sites):
    """Minimum periodic separation and wrapped z relative to the box origin, nm."""
    xyz = np.asarray(positions)
    cell = np.asarray(box)
    reference = xyz[solute]
    rows = []
    for i in sites:
        d = nearest_image(reference - xyz[i], cell)
        z = xyz[i, 2] - cell[2, 2] * np.rint(xyz[i, 2] / cell[2, 2])
        rows.append([np.sqrt(np.min(np.einsum("ij,ij->i", d, d))), z])
    return rows


def distance_statistics(samples, first):
    """State order, then site order as recorded in the conditions."""
    if "ion_distances" not in samples:
        return None
    data = np.asarray(samples["ion_distances"][first:], dtype=float)
    if data.ndim != 4 or data.shape[-1] != 2 or not np.isfinite(data).all() or len(data) == 0:
        raise ValueError("missing or invalid charged-site measurements")

    def summary(x):
        return {"count": len(x), "min": float(x.min()), "mean": float(x.mean()), "max": float(x.max())}

    return [[{"separation_nm": summary(site[:, 0]), "z_nm": summary(site[:, 1])}
             for site in window.transpose(1, 0, 2)] for window in data.transpose(1, 0, 2, 3)]


def _tail(counts, cutoff, n, *, omit_distinct_sites=False):
    """OpenMM 8.6.1 NonbondedForceImpl::calcDispersionCorrection, without switching.

    Return the coefficients of 1, sqrt(s), s in the volume numerator. OpenMM counts
    each unordered pair and one self term per particle. The last flag leaves distinct
    transforming-site pairs to the hybrid interaction-group LRC.
    """
    coeff = [0., 0., 0.]
    factor = 16 * math.pi * n / (n + 1)
    types = sorted(counts)
    for k, key in enumerate(types):
        sig, eps, hot, site = key
        for other in types[:k + 1]:
            sig2, eps2, hot2, site2 = other
            multiplicity = (counts[key] * (counts[key] + 1) / 2 if key == other else counts[key] * counts[other])
            if omit_distinct_sites and (site or site2):
                multiplicity = counts[key] if key == other else 0
            s6 = ((sig + sig2) / 2) ** 6
            coeff[hot + hot2] += (multiplicity * factor * math.sqrt(eps * eps2)
                                  * (s6**2 / (9 * cutoff**9) - s6 / (3 * cutoff**3)))
    return np.array(coeff)


def install_dispersion(system, alchemical_waters=(), *, mobile=None):
    """Use the same analytical environment tail in MD, barostat work and state evaluation.

    The changing solvent contribution interpolates between its endpoint tail coefficients.
    Group 1 owns this interpolation. With hybrid LRC enabled, its explicit interaction
    groups already cover distinct alchemical pairs. Ghost counts enter quadratically.
    """
    from cufep.rbfe.hybrid import HYBRID_LJ_FORCE_NAME, LAMBDA_STERICS_CORE

    nb = _nb(system)
    previous = [i for i, f in enumerate(system.getForces()) if f.getName() == VOLUME_FORCE]
    if not previous and not nb.getUseDispersionCorrection():
        return
    for i in reversed(previous):
        system.removeForce(i)
    if nb.getUseSwitchingFunction():
        raise AlchemyError("charged dispersion requires the unswitched LJ cutoff")
    hot = set()
    for i in range(nb.getNumParticleParameterOffsets()):
        name, index, _, ds, de = nb.getParticleParameterOffset(i)
        if ds or (de and name != REST2_DS):
            raise AlchemyError("unexpected LJ offset in charged dispersion")
        if de:
            hot.add(index)
    if not (hot or len(alchemical_waters)):
        return
    n = system.getNumParticles()
    cutoff = nb.getCutoffDistance().value_in_unit(u.nanometer)
    lj = next((f for f in system.getForces() if f.getName() == HYBRID_LJ_FORCE_NAME), None)
    mobile_atoms = set() if mobile is None else set(np.asarray(mobile.waters).ravel())
    counts = Counter()
    for i in range(n):
        if i not in mobile_atoms:
            _, sigma, epsilon = nb.getParticleParameters(i)
            eps = epsilon.value_in_unit(u.kilojoule_per_mole)
            if eps:
                counts[(sigma.value_in_unit(u.nanometer), eps, int(i in hot), False)] += 1
    ordinary = Counter()
    if mobile is not None:
        for i in mobile.waters[0]:
            if mobile.epsilon[i]:
                ordinary[(float(mobile.sigma[i]), float(mobile.epsilon[i]), 0, False)] += 1

    def expression(endpoint):
        classes = counts.copy()
        for water in alchemical_waters:
            sig, eps = lj.getParticleParameters(int(water[0]))[2*endpoint:2*endpoint+2]
            classes[(sig, eps, 0, True)] += 1
        # The only nonlinear dependence on the mobile count is the water-water pair sum.
        values = []
        for _ in range(3 if mobile is not None else 1):
            values.append(_tail(classes, cutoff, n, omit_distinct_sites=lj is not None
                                and lj.getUseLongRangeCorrection()))
            classes.update(ordinary)
        c = values[0]
        terms = [f"({v:.17g})" for v in c]
        if mobile is not None:
            a = (values[2] - 2 * values[1] + c) / 2
            b = values[1] - c - a
            terms = [f"({v}+{WATER_COUNT}*(({y:.17g})+{WATER_COUNT}*({x:.17g})))"
                     for v, x, y in zip(terms, a, b, strict=True)]
        if not hot:
            return terms[0]
        return f"({terms[0]}+(1+{REST2_DQ})*({terms[1]}+(1+{REST2_DQ})*{terms[2]}))"

    base = expression(0)
    params = {nb.getGlobalParameterName(i): nb.getGlobalParameterDefaultValue(i)
              for i in range(nb.getNumGlobalParameters())}
    for group, energy in [(0, base), (1, f"{LAMBDA_STERICS_CORE}*({expression(1)}-{base})"
                                      if len(alchemical_waters) else None)]:
        if energy is None:
            continue
        force = mm.CustomVolumeForce(f"({energy})/v")
        force.setForceGroup(group)
        force.setName(VOLUME_FORCE)
        if hot:
            force.addGlobalParameter(REST2_DQ, params[REST2_DQ])
        if mobile is not None:
            force.addGlobalParameter(WATER_COUNT, float(mobile.initial_on().sum()))
        if group:
            force.addGlobalParameter(LAMBDA_STERICS_CORE, 0.)
        system.addForce(force)
    nb.setUseDispersionCorrection(False)
