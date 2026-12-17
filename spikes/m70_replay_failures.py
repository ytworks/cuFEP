"""Run again what workers of a complex leg were given when they failed (issue #37, plan of 2026-12-17, step 3).

Every failure of a worker keeps the configurations its replicas start the iteration from, with their states
(``failures/*.npz`` of the leg, :func:`cufep.sampling.hrex.keep_failure`). This script builds the System of the leg
as the run builds it (the functions :func:`cufep.workflow.conditions_of_this_run` uses), checks that it is the System
the samples were made with (their recorded conditions), and then runs each kept replica again in its state for one
iteration, on the platform asked for (default: the CPU platform of stock OpenMM), a few times with new random
streams. Every ``--chunk`` steps it records:

* the two angles and the distance of the Boresch restraint (theta_A = H1-H0-G0, theta_B = H0-G0-G1) and how near
  each angle is to 0 or 180 degrees;
* the largest force on an atom, and the largest force of the restraint alone (its force group);
* whether a coordinate or the energy has become non-finite, or the platform raised.

The decision fixed in the plan before the run (H1): the configurations diverge with an angle of the restraint near
0 or 180 degrees and the force of the restraint the largest. The script reports the numbers; it decides nothing.

    scripts/in_docker.sh python spikes/m70_replay_failures.py runs/i37_diag_ejm_54 ejm_54 [--repeats 0,1,2]
        [--tries 4] [--chunk 25] [--platform CPU|CUDA] [--threads 8] [--out spikes/out/m70]

Reads only the run directory; writes ``<out>/<ligand>_r<repeat>.json`` (untracked).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np


def leg_spec_of(run: Path, ligand: str, repeat: int):
    """The LegSpec of the complex leg of ``repeat`` as the run made it, checked against the conditions its samples
    record, and its restraint."""
    from cufep.alchemy.lddm import restraint_from_dict
    from cufep.alchemy.schedule import Schedule
    from cufep.config.schema import Config, read_settings
    from cufep.sampling.storage import conditions_differences, stored_backend, stored_conditions
    from cufep.workflow import (
        alchemical_box,
        alchemical_leg,
        leg_spec,
        leg_system,
        load_prepared,
        replica_state_ids,
        replica_states,
    )

    cfg = Config.model_validate(read_settings(run / "resolved_config.yaml"))
    lig_dir = run / ligand
    leg_dir = lig_dir / f"repeat_{repeat}" / "complex"
    prep = load_prepared(lig_dir / "prep", "complex")
    prep_info = json.loads((lig_dir / "prep" / "prep.json").read_text())
    eq = np.load(leg_dir / "equil.npz")
    restraint = restraint_from_dict(json.loads((leg_dir / "restraint.json").read_text())["restraint"])
    system, gcmc = leg_system(cfg, prep, "complex")
    built = alchemical_leg(cfg, system, prep, alchemical_box(eq, gcmc, leg_dir), restraint, True, gcmc)
    schedule = Schedule.load(leg_dir / "schedule.yaml")
    backend = stored_backend(leg_dir / "hrex")
    spec = leg_spec(cfg, built, replica_states(cfg, "complex", schedule), prep_info["complex_barostat"],
                    float(eq["timestep_fs"]), backend, 0, **replica_state_ids(cfg, "complex", schedule))
    _n, stored = stored_conditions(leg_dir / "hrex")
    differing = conditions_differences(stored or {}, spec.conditions())
    if stored is None or differing:
        raise SystemExit(f"{leg_dir}: the System built here is not the one the samples were made with: "
                         + ("; ".join(differing) if differing else "the samples record no conditions"))
    return spec, restraint, leg_dir


def minimum_image(d: np.ndarray, box: np.ndarray) -> np.ndarray:
    """The shortest image of the vector ``d`` in the reduced triclinic cell ``box`` (rows a, b, c), as OpenMM takes
    it."""
    d = np.array(d, dtype=float)
    for k in (2, 1, 0):
        d -= box[k] * np.round(d[k] / box[k, k])
    return d


def restraint_geometry(restraint, pos: np.ndarray, box: np.ndarray) -> dict:
    """theta_A, theta_B (degrees), their distance to 0 or 180 degrees, and r (nm) of the Boresch restraint, the six
    atoms put in the images nearest one another along H2-H1-H0-G0-G1-G2, as its periodic force takes them."""
    order = [*restraint.host_atoms[::-1], *restraint.guest_atoms]           # H2, H1, H0, G0, G1, G2
    points = [np.asarray(pos[order[0]], dtype=float)]
    for i in order[1:]:
        points.append(points[-1] + minimum_image(np.asarray(pos[i], dtype=float) - points[-1], box))
    h2, h1, h0, g0, g1, g2 = points

    def angle(a, b, c):
        u, v = a - b, c - b
        cos = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
        return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

    ta, tb = angle(h1, h0, g0), angle(h0, g0, g1)
    return {"theta_A": ta, "theta_B": tb, "theta_A_from_line": min(ta, 180.0 - ta),
            "theta_B_from_line": min(tb, 180.0 - tb), "r_nm": float(np.linalg.norm(g0 - h0))}


def replay(spec, restraint, record: dict, arrays: dict, tries: int, chunk: int, platform: str, threads: int) -> list:
    import openmm as mm
    import openmm.unit as u

    from cufep.alchemy.factory import RESTRAINT_GROUP
    from cufep.sampling.states import set_state
    from cufep.sampling.worker import ReplicaWorker, SharedArrays

    run_spec = replace(spec, backend="openmm", platform=platform, cpu_threads=threads) if platform == "CPU" \
        else replace(spec, platform=platform)
    shared = SharedArrays(1, spec.n_atoms, spec.n_states)
    out = []
    try:
        for k, (replica, state_index) in enumerate(zip(record["replicas"], record["states"])):
            for t in range(tries):
                worker = ReplicaWorker(run_spec, 0 if platform == "CUDA" else None, shared, worker_id=1000 + t,
                                       start=int(record.get("start", 0)) + 100)
                ctx, integ = worker.context, worker.integrator
                box = np.asarray(arrays["boxes"][k], dtype=float)
                ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in box])
                ctx.setPositions(arrays["positions"][k])
                vel = np.asarray(arrays["velocities"][k])
                if np.isnan(vel[0, 0]):
                    ctx.setVelocitiesToTemperature(spec.temperature_K * u.kelvin, 1000 + t)
                else:
                    ctx.setVelocities(vel)
                set_state(ctx, worker.states[state_index])
                trace, ended = [], "ran the iteration"
                for step in range(0, spec.steps_per_iteration + 1, chunk):
                    try:
                        if step:
                            integ.step(chunk)
                        st = ctx.getState(getPositions=True, getForces=True, getEnergy=True, enforcePeriodicBox=False)
                        rst = ctx.getState(getForces=True, groups={RESTRAINT_GROUP})
                    except Exception as exc:  # noqa: BLE001  what the platform says is the finding
                        ended = f"raised at step {step}: {type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
                        break
                    pos = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
                    cell = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
                    forces = st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
                    rforces = rst.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
                    energy = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
                    finite = bool(np.all(np.isfinite(pos)) and np.isfinite(energy))
                    row = {"step": step, "energy_kJ": float(energy) if np.isfinite(energy) else None,
                           "max_force": float(np.nanmax(np.linalg.norm(forces, axis=1))),
                           "max_restraint_force": float(np.nanmax(np.linalg.norm(rforces, axis=1)))}
                    if finite:
                        row.update(restraint_geometry(restraint, pos, np.asarray(cell)))
                    trace.append(row)
                    if not finite:
                        ended = f"non-finite at step {step}"
                        break
                del ctx, integ, worker
                near = [r for r in trace if "theta_A_from_line" in r]
                out.append({"replica": int(replica), "state": int(state_index), "try": t, "ended": ended,
                            "start": trace[0] if trace else None, "last": trace[-1] if trace else None,
                            "closest_to_a_line_deg": min((min(r["theta_A_from_line"], r["theta_B_from_line"])
                                                          for r in near), default=None),
                            "largest_force": max((r["max_force"] for r in trace), default=None),
                            "largest_restraint_force": max((r["max_restraint_force"] for r in trace), default=None),
                            "trace": trace})
                print(f"  replica {replica} state {state_index} try {t}: {ended}; start theta_A "
                      f"{out[-1]['start'].get('theta_A', float('nan')):.1f}, theta_B "
                      f"{out[-1]['start'].get('theta_B', float('nan')):.1f}; closest to a line "
                      f"{out[-1]['closest_to_a_line_deg']}; largest force {out[-1]['largest_force']:.3g}, "
                      f"of the restraint {out[-1]['largest_restraint_force']:.3g} kJ/mol/nm", flush=True)
    finally:
        shared.close()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("ligand")
    parser.add_argument("--repeats", default="0,1,2")
    parser.add_argument("--tries", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=25)
    parser.add_argument("--platform", default="CPU", choices=("CPU", "CUDA"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("spikes/out/m70"))
    parser.add_argument("--only", default="", help="replay only the kept files whose names hold one of these (comma)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for repeat in (int(r) for r in args.repeats.split(",")):
        leg_dir = args.run / args.ligand / f"repeat_{repeat}" / "complex"
        kept = sorted((leg_dir / "failures").glob("*.npz")) if (leg_dir / "failures").is_dir() else []
        wanted = [w for w in args.only.split(",") if w]
        kept = [p for p in kept if not wanted or any(w in p.name for w in wanted)]
        if not kept:
            print(f"{leg_dir}: no failure kept")
            continue
        spec, restraint, _ = leg_spec_of(args.run, args.ligand, repeat)
        print(f"{leg_dir}: {len(kept)} failure(s); the System is that of the samples ({spec.n_states} states)")
        results = []
        for path in kept:
            with np.load(path) as f:
                record = json.loads(str(f["record"]))
                arrays = {key: np.array(f[key]) for key in ("positions", "velocities", "boxes")}
            if "replicas" not in record:          # a window of the precalculation: no state index of the exchange
                print(f" {path.name}: a window of the precalculation, not replayed here")
                continue
            print(f" {path.name}: worker {record['worker']} (device {record['device']}, process {record['process']}), "
                  f"iteration {record['iteration']}, states {record['states']}: {record['error'][:160]}", flush=True)
            results.append({"file": path.name, "record": record,
                            "replays": replay(spec, restraint, record, arrays, args.tries, args.chunk, args.platform,
                                              args.threads)})
        (args.out / f"{args.ligand}_r{repeat}.json").write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
