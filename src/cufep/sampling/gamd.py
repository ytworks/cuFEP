"""Selective dihedral GaMD with fixed intermediate Hamiltonians.

Each (E, k) uses kJ/mol and mol/kJ. The k in a thermodynamic state already
includes the weight along the leg. Both the Context and MBAR take this same k.
"""
from __future__ import annotations

import math
from dataclasses import asdict, replace

import numpy as np

from cufep.alchemy.gamd import basis_values, boost_parameters, n_regions, region_energies

Boost = tuple[tuple[float, float], ...]


def check_state(state) -> None:
    if state.gamd is not None:
        boost_parameters(state.gamd)
        if not math.isfinite(state.rest2_scale) or state.rest2_scale < 1.0 or any(k <= 0 for _, k in state.gamd):
            raise ValueError("GaMD needs positive k and a finite REST2 scale of at least 1")


def state_dict(state) -> dict:
    """Scalar coefficients only, so the old state tables and samples stay readable."""
    data = asdict(state)
    boost = data.pop("gamd")
    if boost is not None:
        data.update(boost_parameters(boost))
    return data


def state_args(data: dict) -> dict:
    if "gamd" in data:
        raise ValueError("use the GaMD coefficients for each region")
    if "gamd_ligand_E" not in data:
        return data
    args = dict(data)
    regions = ("ligand", "pocket") if "gamd_pocket_E" in data else ("ligand",)
    args["gamd"] = tuple((float(args.pop(f"gamd_{r}_E")), float(args.pop(f"gamd_{r}_k"))) for r in regions)
    return args


def region_bias(basis, state):
    """ΔV of each region in one target state on one or many frames, including its λ dependence."""
    energies = region_energies(basis, state)
    e, k = np.asarray(state.gamd).T
    if len(k) != energies.shape[-1]:
        raise ValueError("GaMD regions of the state and the System differ")
    return 0.5 * k * np.maximum(e - energies, 0.0) ** 2


def bias(basis, state):
    """Total ΔV on one or many frames."""
    return region_bias(basis, state).sum(axis=-1)


def add_bias(context, states, energy) -> np.ndarray | None:
    """Add the boost for MBAR and return the same numbers by state and region for the worker's record."""
    if not any(s.gamd is not None for s in states):
        return None
    basis = basis_values(context)
    boosts = np.zeros((len(states), n_regions(basis)))
    for i, state in enumerate(states):
        if state.gamd is not None:
            boosts[i] = region_bias(basis, state)
    energy += boosts.sum(axis=1)
    return boosts


def settings(config, timestep_fs: float, manifest: dict) -> dict:
    discard, samples, interval = config.calibration_steps(timestep_fs)
    if not manifest or not manifest.get("regions"):
        raise ValueError("GaMD needs the proper torsions of the leg")
    return {"method": "selective dihedral GaMD", "config": config.model_dump(), "system": manifest,
            "timestep_fs": timestep_fs, "discard_steps": discard, "n_samples": samples,
            "steps_per_sample": interval}


def weighted_boost(stats: list[dict], spec: dict, progress: float) -> Boost:
    """GaMD lower threshold (Miao et al., 2015), then cuFEP's triangular weight."""
    sigma0 = spec["config"]["sigma0_kcal_per_mol"] * 4.184
    weight = 2 * min(progress, 1 - progress)
    result = []
    for region, row in zip(spec["system"]["regions"], stats, strict=True):
        lo, hi, mean, sd = (row[key] for key in ("min", "max", "mean", "sd"))
        if not (all(map(math.isfinite, (lo, hi, mean, sd))) and lo < mean < hi and sd > 0):
            raise ValueError(f"GaMD {region['name']} needs finite energies with nonzero variance")
        k = min(1.0 / (hi - lo), sigma0 / (sd * (hi - mean)))
        result.append((hi, weight * k))
    return tuple(result)


def calibrate(context, state, md, spec: dict, progress: float) -> tuple:
    """MD at this λ and REST2 scale. Only the GaMD boost is off during calibration."""
    if state.gamd is not None or not 0 < progress < 1:
        raise ValueError("calibrate an intermediate window without a GaMD boost")
    md(spec["discard_steps"])
    frames = []
    for _ in range(spec["n_samples"]):
        md(spec["steps_per_sample"])
        frames.append(region_energies(basis_values(context), state))
    stats = [{"min": float(v.min()), "max": float(v.max()), "mean": float(v.mean()), "sd": float(v.std())}
             for v in np.asarray(frames).T]
    return replace(state, gamd=weighted_boost(stats, spec, progress)), stats
