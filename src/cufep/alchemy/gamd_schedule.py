"""Calibration records for fixed windows and adaptive lambda scheduling."""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np

from cufep.engine.protocol import ABFE, HYBRID
from cufep.sampling.gamd import bias, settings, weighted_boost


def progress(schedule) -> list[float]:
    """Each stage occupies an equal fraction. Shared boundaries have just one weight."""
    schedule.check_arrays()
    x = [(int(k) + float(lam)) / len(schedule.stages)
         for k, lam in zip(schedule.stage_of_state, schedule.stage_lambda, strict=True)]
    if len(x) < 3 or x[0] != 0 or x[-1] != 1 or not np.all(np.diff(x) > 0):
        raise ValueError("GaMD needs ordered stage lambdas from 0 to 1 and at least one intermediate window")
    if schedule.protocol == HYBRID and x != [s.lambda_hybrid for s in schedule.states]:
        raise ValueError("GaMD morph lambdas differ from the hybrid states")
    if schedule.protocol == ABFE and schedule.t is None:
        raise ValueError("GaMD needs stage lambdas that locate the states on the path")
    if schedule.rest2_scale != 1 or any(state.rest2_scale != 1 for state in schedule.states):
        raise ValueError("GaMD needs REST2 off in every window")
    return x


def steps(spec: dict) -> int:
    return spec["discard_steps"] + spec["n_samples"] * spec["steps_per_sample"]


def cross_energies(stage: str, indices: list[int], runs: list[dict], beta: float) -> list:
    """Re-evaluate also the old frames at the newly calibrated candidate states.

    Always start from the unboosted candidate energies. A target's boost cannot be
    known before its own calibration. Its torsion energy on every frame can.
    """
    energies = []
    for source in runs:
        u = source["energies"][stage].copy()
        for i, target in zip(indices, runs, strict=True):
            state = target["calibrated_state"]
            if state.gamd is not None:
                u[:, i] += beta * bias(source["basis"], state)
        energies.append(u)
    return energies


def _digest(record) -> str:
    return hashlib.sha256(json.dumps(record, allow_nan=False, sort_keys=True).encode()).hexdigest()


def freeze(schedule, spec: dict, runs: list[dict], n_calibrated: int | None = None) -> None:
    """Publish once together with the window IDs, the statistics and the start configurations."""
    windows, states = [], []
    for i, state, run in zip(schedule.state_ids, schedule.states, runs, strict=True):
        calibrated = run["calibrated_state"]
        if replace(calibrated, gamd=None) != state:
            raise ValueError(f"GaMD calibration is for a different window than state ID {i}")
        windows.append({"state_id": i, "state": state.to_dict(), "statistics": run["statistics"]})
        states.append(calibrated)
    record = {"settings": spec, "windows": windows,
              "n_calibrated": len(states) - 2 if n_calibrated is None else n_calibrated,
              "calibration_ps": steps(spec) * spec["timestep_fs"] / 1000}
    schedule.states = states
    schedule.provenance["gamd"] = {**record, "sha256": _digest(record)}
    validate(schedule)


def validate(schedule) -> None:
    """Bind every frozen coefficient to its calibration and to its place on the leg."""
    if "gamd" not in schedule.provenance:
        if any(getattr(state, "gamd", None) is not None for state in schedule.states):
            raise ValueError("GaMD coefficients without their calibration")
        return
    record = dict(schedule.provenance["gamd"])
    digest = record.pop("sha256")
    if _digest(record) != digest:
        raise ValueError("damaged GaMD calibration record")
    spec = record["settings"]
    for state, i, x, window in zip(schedule.states, schedule.state_ids, progress(schedule),
                                   record["windows"], strict=True):
        stats = window["statistics"]
        expected = None if x in (0, 1) else weighted_boost(stats, spec, x)
        if (window["state_id"] != i or window["state"] != replace(state, gamd=None).to_dict()
                or state.gamd != expected or (expected is None and stats is not None)):
            raise ValueError(f"GaMD calibration differs from state ID {i}")


def start_digest(schedule, configs) -> str:
    """Ordered coordinates, boxes, velocities and any water masks for this calibration."""
    digest = hashlib.sha256(schedule.provenance["gamd"]["sha256"].encode())
    for array in configs:
        digest.update(str((array.dtype, array.shape)).encode())
        digest.update(np.ascontiguousarray(array).view(np.uint8))
    return digest.hexdigest()


def check_config(schedule, config) -> None:
    stored = schedule.provenance.get("gamd", {}).get("settings", {}).get("config")
    if stored != (config.model_dump() if config.enabled else None):
        raise ValueError("GaMD settings differ from the leg's windows")


def check_reuse(run, schedule, timestep_fs: float) -> None:
    """Before reusing a leg's windows, even when it has no production samples yet."""
    from cufep.workflow import WorkflowError

    config = run.cfg.sampling.gamd
    stored = schedule.provenance.get("gamd", {}).get("settings")
    if stored != (settings(config, timestep_fs, run.gamd) if config.enabled else None):
        raise WorkflowError("GaMD calibration, settings or torsion regions differ from the leg's windows. "
                            "Use --reschedule to make new windows")


def without_calibration(schedule):
    """Transfer only the placement of solvent windows to the complex."""
    if "gamd" not in schedule.provenance:
        return schedule
    return replace(schedule, states=[replace(s, gamd=None) for s in schedule.states],
                   provenance={k: v for k, v in schedule.provenance.items() if k != "gamd"})
