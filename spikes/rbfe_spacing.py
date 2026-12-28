"""P2 of #45. Check planned move intervals and measure the saved #43 w12 diagnostics without MD.

    scripts/in_docker.sh python spikes/rbfe_spacing.py

The saved summaries have stage overlaps, with no candidate energies to reconstruct pair overlaps
or thermodynamic length. New results use the same spacing_record, with the requested arm.
"""
from __future__ import annotations

import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

import yaml

from cufep.alchemy.candidates import initial_indices
from cufep.alchemy.schedule import stage_values
from cufep.engine.protocol import stage_state
from cufep.files import publish_text
from cufep.rbfe.config import HybridLambdaSchedule, RbfeRest2Config, RbfeSampling
from cufep.sampling.relocation_mc import attempts_due
from cufep.steps import md_steps
from cufep.workflow import planned_iterations

OUTPUT = Path("runs/rbfe_accuracy/spacing")
P2_EXTRA = ("ejm_42~ejm_54", "ejm_49~ejm_31", "ejm_31~ejm_44")


def _pair(threshold):
    return {"lambda_schedule": {"adaptive": {"overlap_matrix": "pair", "overlap_threshold": threshold}}}


def _given(mode):
    return {"lambda_schedule": {"mode": mode, "windows": 12, "start_configurations": "precalculation"}}


P2_ARMS = {
    "p2_pair20": _pair(0.20),
    "p2_pair25": _pair(0.25),
    "p2_1ps": {"sampling": {"time_per_iteration_ps": 1.0}},
    "p2_fixed12": _given("fixed"),
    "p2_length12": _given("thermodynamic_length"),
    "p2_pair20_1ps": {**_pair(0.20), "sampling": {"time_per_iteration_ps": 1.0}},
    "p2_pair25_1ps": {**_pair(0.25), "sampling": {"time_per_iteration_ps": 1.0}},
}


def moves(iteration_ps, timestep_fs):
    """Per replica, in production. Both intervals divide the equilibration exactly, so its last
    iteration ends with both moves. Include the gap from that boundary to the first production move."""
    plan = planned_iterations(iteration_ps, timestep_fs, 1, 5)
    n, start = plan.steps_per_iteration, plan.n_equilibration

    def due(interval_ps, trials):
        interval = md_steps(interval_ps, timestep_fs)
        if (start * n) % interval:
            raise ValueError("equilibration does not end on a move")
        times = [(i + 1 - start) * plan.iteration_ps for i in range(start, start + plan.n_production)
                 for _ in range(attempts_due(i, n, interval))]
        gaps = Counter(b - a for a, b in pairwise([0, *times]))
        return dict(moves=len(times), trials=trials * len(times),
                    intervals_ps={str(t): gaps[t] for t in sorted(gaps)})

    s = RbfeSampling()
    return dict(timestep_fs=timestep_fs, iteration_ps=plan.iteration_ps, equilibration=start,
                production=plan.n_production, steps_per_iteration=n,
                complex_gcmc=due(s.gcmc.interval_ps, s.gcmc.attempts),
                flip_if_present=due(s.terminal_flip.interval_ps, 1))


def _trials(record, prefix, n):
    attempted, accepted = record[prefix + "attempted"], record[prefix + "accepted"]
    if len(attempted) != n or len(accepted) != n or any(not 0 <= a <= b for a, b in zip(accepted, attempted)):
        raise ValueError("invalid move counts")
    return dict(attempted=attempted, accepted=accepted,
                rate=[a / b if b else None for a, b in zip(accepted, attempted)])


def observed_moves(directory, result, spacing):
    """Check actual attempts in every iteration and window, even across checkpoints. For the new pilot
    only: #43's archive has totals but not the move rows. Intervals are common to all windows."""
    import numpy as np

    from cufep.sampling.storage import _read

    rows = _read(directory, ("gcmc", "flips"))
    meta = rows["attrs"]
    ps, dt = spacing["iteration_ps"], spacing["timestep_fs"]
    first, total = result["n_equilibration_iterations"], result["n_iterations_stored"]
    if (meta["iteration_ps"] != ps or meta["n_equilibration_iterations"] != first
            or meta["n_planned_iterations"] != total):
        raise ValueError(f"{directory}: wrong HREX iteration record")
    sampling, observed = RbfeSampling(), {}
    for name, move, trials, record in (("gcmc", sampling.gcmc, sampling.gcmc.attempts, result["gcmc"]),
                                       ("flips", sampling.terminal_flip, 1, result["terminal_flip"])):
        if (name in rows) != (record is not None):
            raise ValueError(f"{directory}: missing or unexpected {name} rows")
        if record is None:
            continue
        raw = rows[name]
        if raw.shape != (total, result["n_states"], 5 if name == "gcmc" else 2):
            raise ValueError(f"{directory}: incomplete {name} record")
        counts = raw[:, :, 0] + raw[:, :, 2] if name == "gcmc" else raw[:, :, 0]
        steps, interval = md_steps(ps, dt), md_steps(move.interval_ps, dt)
        expected = np.array([trials * attempts_due(i, steps, interval) for i in range(total)])
        if not np.all(counts == expected[:, None]):
            raise ValueError(f"{directory}: wrong {name} attempt timing")
        # Both moves end exactly on the equilibration boundary. Each iteration has at most one.
        times = (np.flatnonzero(counts[first:, 0]) + 1) * ps
        gaps = Counter(np.diff(times, prepend=0.0).tolist())
        observed[name] = dict(moves=len(times), trials=int(counts[first:, 0].sum()),
                              intervals_ps={str(t): gaps[t] for t in sorted(gaps)})
    return observed


def spacing_record(schedule, result, arm="w12", *, rest2=None):
    """Per-leg P2 diagnostics. Check the actual grids, iterations, integrated MD and move totals.
    The number of windows simulated can exceed the final count when ALS redistributes several windows."""
    overrides = {} if arm == "w12" else P2_ARMS[arm]
    ls = HybridLambdaSchedule(**overrides.get("lambda_schedule", {}))
    sampling = RbfeSampling(**overrides.get("sampling", {}))
    rest2 = sampling.rest2 if rest2 is None else RbfeRest2Config.model_validate(rest2)
    path = rest2.path()
    leg, a = result["leg"], result["analysis"]
    dt = result["timestep_fs"]
    plan = moves(sampling.time_per_iteration_ps, dt)
    n = result["n_states"]
    where = f"{arm} {result['edge']} {leg}"
    final = schedule["windows"]["morph"]
    p = schedule.get("provenance") or {}
    if (schedule["mode"] != ls.mode or schedule["windows"] != result["lambda_windows"]
            or any(schedule[k] != result[k] for k in ("edge", "leg", "repeat"))
            or len(final) != n or final != sorted(set(final)) or dt not in (2, 4)
            or final[0] != 0.0 or final[-1] != 1.0 or leg not in ("complex", "solvent")
            or result["production_ns"] != 5 or a["n_iterations_used"] != plan["production"]
            or result["n_equilibration_iterations"] != plan["equilibration"]
            or result["n_iterations_stored"] != plan["equilibration"] + plan["production"]):
        raise ValueError(f"{where}: wrong placement or MD length")
    first = [i / 100 for i in initial_indices(12)]
    values = final
    per_window = 1000 if leg == "complex" else 50
    simulated, placements = n, [per_window]
    if ls.mode == "adaptive":
        simulated = p["windows_simulated"]
        if (p["initial_lambda"]["morph"] != first or p["candidates"] != 101 or p["walk_ps"] != 5
                or p["start_configurations"] != "walk" or n < len(first)
                or p["overlap_matrix"] != ls.adaptive.overlap_matrix
                or p["overlap_threshold"] != ls.adaptive.overlap_threshold
                or p["iterations"][-1]["lambda"] != final or simulated < n
                or p["window_ps_integrated"] + p["equilibration_ps_integrated"] != per_window):
            raise ValueError(f"{where}: wrong adaptive settings")
    elif ls.mode == "thermodynamic_length":
        placements = [p["placement_md_ps_integrated"]] * 2
        if (n != 12 or p["first_lambda"]["morph"] != first or p["candidates"] != 101 or p["walk_ps"] != 5
                or sum(placements) != per_window or len(p["gradient_sd_kT"]["morph"]) != n):
            raise ValueError(f"{where}: wrong length placements")
    else:
        values = stage_values(12, 12)
        if final != [round(v, 6) for v in values]:
            raise ValueError(f"{where}: wrong fixed windows")
        first = final
    # The display grid rounds to six decimals. The actual coefficients are stored at full precision.
    states = [stage_state("morph", v, ["morph"], rest2.scale) if path is None
              else path.state("morph", v, rest2.scale) for v in values]
    recorded = result["run"]["rest2"]
    if (schedule["stage_lambda"] != values or schedule["states"] != [s.to_dict() for s in states]
            or schedule.get("path") != (None if path is None else path.to_dict())
            or schedule["rest2_scale"] != rest2.scale or recorded["scale"] != rest2.scale
            or recorded.get("ladder", "linear") != rest2.ladder
            or recorded.get("normalize_improper_order", False) != rest2.normalize_improper_order
            or recorded["scale_of_window"] != [s.rest2_scale for s in states]):
        raise ValueError(f"{where}: wrong production states")
    window_md = 5 * len(first) + simulated * per_window
    if result["md_ps"] != dict(lambda_windows=window_md, replica_exchange=6000*n, total=window_md + 6000*n):
        raise ValueError(f"{where}: wrong integrated MD")
    water, flip = result["gcmc"], result["terminal_flip"]
    if (water is not None) != (leg == "complex"):
        raise ValueError(f"{where}: unexpected water move setting")
    if water is not None:
        water = {k: _trials(water, k + "_", n) for k in ("insertions", "deletions")}
        if any(i + d != plan["complex_gcmc"]["trials"]
               for i, d in zip(water["insertions"]["attempted"], water["deletions"]["attempted"])):
            raise ValueError(f"{where}: wrong GCMC count")
    if flip is not None:
        flip = _trials(flip, "", n)
        if flip["attempted"] != [plan["flip_if_present"]["trials"]] * n:
            raise ValueError(f"{where}: wrong flip count")
    swaps = a["swap_acceptance_neighbour"]
    if len(swaps) != n - 1 or len(a["window_effective_samples"]) != n or len(a["window_kept_samples"]) != n:
        raise ValueError(f"{where}: missing window diagnostics")
    low = min((i for i, s in enumerate(swaps) if s is not None), key=swaps.__getitem__, default=None)
    return dict(arm=arm, edge=result["edge"], leg=leg, timestep_fs=dt, iteration_ps=plan["iteration_ps"],
                first_lambda=first, final_lambda=final, net_added=n - len(first), windows_simulated=simulated,
                new_lambda=sorted(set(final) - set(first)), removed_lambda=sorted(set(first) - set(final)),
                placement_ps_per_window=placements, md_ps_after_pre_equilibration=result["md_ps"],
                production_ns_per_window=result["production_ns"], min_overlap=a["min_overlap"],
                min_overlap_used=a["min_overlap_used"], swap_acceptance_neighbour=swaps,
                min_swap=None if low is None else swaps[low], min_swap_pair=None if low is None else final[low:low+2],
                round_trips=a["round_trips"], window_effective_samples=a["window_effective_samples"],
                window_kept_samples=a["window_kept_samples"], gcmc=water, terminal_flip=flip)


def main():
    from rbfe_windows import ORIGIN, ROOT, check_config, edges, validate_legs

    origin = json.loads((ROOT / "origin.json").read_text())
    if any(origin[k] != v for k, v in ORIGIN.items()):
        raise ValueError("unexpected source image or GPUs")
    planned = [moves(ps, dt) for ps in (2.5, 1.0) for dt in (4, 2)]
    rows = []
    for target in ("tyk2", "a2a"):
        directory = ROOT / "rbfe" / target / "w12"
        check_config(yaml.safe_load((directory / "resolved_config.yaml").read_text()), target, 12)
        for edge in edges(target):
            for schedule, result in validate_legs(directory, edge, 12).values():
                rows.append(dict(target=target, **spacing_record(schedule, result)))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    checks = dict(source=str(ROOT), origin=origin, overrides=P2_ARMS, planned=planned, archived_w12=rows)
    publish_text(OUTPUT / "checks.json", json.dumps(checks, indent=2, allow_nan=False))
    print(f"{len(rows)} archived w12 legs, {sum(r['terminal_flip'] is not None for r in rows)} with flips")
    for row in planned:
        print(row)


if __name__ == "__main__":
    main()
