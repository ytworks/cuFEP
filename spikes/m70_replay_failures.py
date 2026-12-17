"""Run again what workers of a complex leg were given when they failed (issue #37, plan of 2026-12-17, step 3).

Every failure of a worker keeps the configurations its replicas start the iteration from, with their states
(``failures/*.npz`` of the leg, :func:`cufep.sampling.hrex.keep_failure`). This script builds the System of the leg
as the run builds it (the functions :func:`cufep.workflow.conditions_of_this_run` uses), checks that it is the System
the samples were made with (their recorded conditions), and runs each kept replica again in its state, a few times
with new random streams. Every try runs in a process of its own, which writes its trace as it goes: a try that ends
with an error after which CUDA cannot be used (719) or that kills its process leaves what it saw, and the next try
starts in a clean process (the owner's review of 1e5f569).

Two modes, kept apart:

* ``production``: what a worker does with the replica in one iteration (``ReplicaWorker.run``: the MD of the
  iteration in one call, then the energies of every state and the check of the result), with the waters that
  interact restored for a leg with grand canonical moves. The trace has the start and the end.
* ``integration``: the MD of the iteration in pieces of ``--chunk`` steps, without the energies of the other states;
  after each piece the two angles and the distance of the Boresch restraint, how near each angle is to 0 or 180
  degrees, and per force group the largest force on an atom and that atom, with the force of the group on each of the
  six atoms of the restraint. Not for a leg with grand canonical moves of water (refused: the waters of the replica
  are not set).

The decision fixed in the plan before the run (H1): the configurations diverge with an angle of the restraint near
0 or 180 degrees and the force of the restraint the largest. The script reports the numbers; it decides nothing.

Run it with the source of the rule of the path the records were made on: the System is built by that source and
held to the conditions of the samples. The records of ``runs/i37_diag_ejm_54`` (image of fefb683) are of version 1
of the path staged; a tree with version 2 refuses them. To replay them, run this script with the source of 1115301
(the last commit with version 1), the run directory mounted:

    git worktree add ../wt_1115301 1115301 && cp spikes/m70_replay_failures.py ../wt_1115301/spikes/
    cd ../wt_1115301 && scripts/in_docker.sh --gpus 7 --mount /home/y-takagi/cuFEP/runs/i37_diag_ejm_54:/data/run \
        python spikes/m70_replay_failures.py /data/run ejm_54 --repeats 0 --only iteration877_worker21 \
        --mode integration --platform CUDA --tries 8 --out spikes/out/m70

Records made with the source of this tree run with it directly:

    scripts/in_docker.sh [--gpus N] python spikes/m70_replay_failures.py RUN LIGAND [--repeats 0,1,2] [--only NAMES]
        [--mode production|integration] [--tries 4] [--chunk 25] [--platform CPU|CUDA] [--threads 8]
        [--out spikes/out/m70]

Reads only the run directory; writes ``<out>/<run>/<ligand>/<platform>/<mode>/r<repeat>.json`` and the trace of every
try in ``traces/`` beside it (untracked). Every result names the path of the records, the state and its coefficients.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np


def leg_spec_of(run: Path, ligand: str, repeat: int):
    """The LegSpec of the complex leg of ``repeat`` as the run made it, checked against the conditions its samples
    record (a leg without samples yet: those recorded with the checkpoint of its start, the owner's review of 97bd6a7:
    a leg stopped by failures in its first iteration was not replayed), its restraint, the directory of the leg and its
    schedule."""
    from cufep.alchemy.lddm import restraint_from_dict
    from cufep.alchemy.schedule import Schedule
    from cufep.config.schema import Config, read_settings
    from cufep.engine.leg import start_conditions
    from cufep.sampling.storage import conditions_differences, stored_conditions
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
    n, stored = stored_conditions(leg_dir / "hrex")
    if n == 0:
        stored = start_conditions(leg_dir)
    what = "samples" if n else "checkpoint of the start"
    if stored is None:
        raise SystemExit(f"{leg_dir}: its {what} record no conditions, so the System the failures were made with "
                         "cannot be checked; nothing is replayed")
    backend = stored.get("backend")
    if not backend:
        raise SystemExit(f"{leg_dir}: the conditions of its {what} name no backend; nothing is replayed")
    spec = leg_spec(cfg, built, replica_states(cfg, "complex", schedule), prep_info["complex_barostat"],
                    float(eq["timestep_fs"]), backend, 0, **replica_state_ids(cfg, "complex", schedule))
    differing = conditions_differences(stored, spec.conditions())
    if differing:
        raise SystemExit(f"{leg_dir}: the System built here is not the one of its {what} (run this script with the "
                         "source of the rule of their path, the module docstring): " + "; ".join(differing))
    return spec, restraint, leg_dir, schedule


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


def _write(trace_path: Path, row: dict) -> None:
    with open(trace_path, "a") as fh:
        fh.write(json.dumps(row) + "\n")
        fh.flush()


def one_try(run: str, ligand: str, repeat: int, file: str, k: int, t: int, mode: str, platform: str, threads: int,
            chunk: int, trace_path: str) -> None:
    """A try of replica ``k`` of a kept failure, in this process; every observation is appended to ``trace_path``."""
    import openmm as mm
    import openmm.unit as u

    from cufep.sampling.worker import ReplicaWorker, SharedArrays

    trace = Path(trace_path)
    spec, restraint, leg_dir, _schedule = leg_spec_of(Path(run), ligand, repeat)
    with np.load(leg_dir / "failures" / file) as f:
        record = json.loads(str(f["record"]))
        pos, box, vel = (np.array(f[key][k], dtype=float) for key in ("positions", "boxes", "velocities"))
        water_on = np.array(f["water_on"][k]) if "water_on" in f.files else None
    state_index = int(record["states"][k])
    if mode == "integration" and spec.gcmc is not None:
        _write(trace, {"what": "raised", "error": "--mode integration does not set the waters of a leg with grand "
                       "canonical moves of water; use --mode production"})
        return
    run_spec = replace(spec, backend="openmm", platform=platform, cpu_threads=threads) if platform == "CPU" \
        else replace(spec, platform=platform)
    shared = SharedArrays(1, spec.n_atoms, spec.n_states, n_waters=getattr(spec, "n_switched_waters", 0))
    _write(trace, {"what": "start", "replica": int(record["replicas"][k]), "state": state_index,
                   "coefficients": spec.states[state_index], **restraint_geometry(restraint, pos, box)})
    try:
        worker = ReplicaWorker(run_spec, 0 if platform == "CUDA" else None, shared, worker_id=1000 + t,
                               start=int(record.get("start", 0)) + 100)
        if mode == "production":
            shared.pos[0, 0], shared.box[0, 0], shared.vel[0, 0] = pos, box, vel
            if water_on is not None:
                shared.won[0, 0] = water_on
            result = worker.run(0, [(0, state_index)], int(record.get("iteration", 0)), False)
            end_pos, end_box = np.array(shared.pos[1, 0]), np.array(shared.box[1, 0])
            _write(trace, {"what": "end", "seconds": float(result.get("seconds", 0.0)),
                           "reduced_potentials_finite": bool(np.all(np.isfinite(shared.u[0]))),
                           **restraint_geometry(restraint, end_pos, end_box)})
            return
        from cufep.sampling.states import set_state

        ctx, integ = worker.context, worker.integrator
        groups = sorted({force.getForceGroup() for force in ctx.getSystem().getForces()})
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in box])
        ctx.setPositions(pos)
        if np.isnan(vel[0, 0]):
            ctx.setVelocitiesToTemperature(spec.temperature_K * u.kelvin, 1000 + t)
        else:
            ctx.setVelocities(vel)
        set_state(ctx, worker.states[state_index])
        six = [*restraint.host_atoms[::-1], *restraint.guest_atoms]
        unit_f = u.kilojoule_per_mole / u.nanometer
        total, step = int(spec.steps_per_iteration), 0
        _write(trace, {"what": "plan", "steps": total, "chunk": int(chunk)})
        while True:
            st = ctx.getState(getPositions=True, getEnergy=True)
            now = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
            cell = np.asarray(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
            energy = st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
            row = {"what": "step", "step": step, "energy_kJ": float(energy) if np.isfinite(energy) else None,
                   "finite": bool(np.all(np.isfinite(now)) and np.isfinite(energy)), "groups": {}}
            for g in groups:
                forces = np.linalg.norm(ctx.getState(getForces=True, groups={g}).getForces(asNumpy=True)
                                        .value_in_unit(unit_f), axis=1)
                atom = int(np.nanargmax(forces)) if np.any(np.isfinite(forces)) else -1
                row["groups"][str(g)] = {"largest": float(np.nanmax(forces)) if atom >= 0 else None, "atom": atom,
                                         "on_the_six": [float(forces[i]) for i in six]}
            if row["finite"]:
                row.update(restraint_geometry(restraint, now, cell))
            _write(trace, row)
            if not row["finite"] or step >= total:
                return
            # the last piece is what is left: every try integrates the whole iteration, whatever the chunk (the
            # owner's review of 2728474: a chunk of 100 stopped at 600 of 625 steps, one of 1000 at the start)
            n = min(chunk, total - step)
            integ.step(n)
            step += n
    except Exception as exc:  # noqa: BLE001  what the platform says is the finding
        _write(trace, {"what": "raised", "error": f"{type(exc).__name__}: {str(exc).splitlines()[0][:300]}"})
    finally:
        shared.close()


def summary(trace_path: Path, exitcode) -> dict:
    """What a try left: how it ended, its last finite observation, how near an angle came to a straight line."""
    rows = [json.loads(line) for line in trace_path.read_text().splitlines()] if trace_path.exists() else []
    steps = [r for r in rows if r.get("what") == "step"]
    near = [min(r["theta_A_from_line"], r["theta_B_from_line"]) for r in rows if "theta_A_from_line" in r]
    raised = [r["error"] for r in rows if r.get("what") == "raised"]
    plan = next((r for r in rows if r.get("what") == "plan"), None)
    end = next((r for r in rows if r.get("what") == "end"), None)
    # the iteration counts as run only where the trace shows its end: the last step of the plan (integration), or the
    # end of the worker's iteration with the energies of every state finite (production)
    if raised:
        ended = "raised: " + raised[0]
    elif any(not r["finite"] for r in steps):
        ended = "non-finite"
    elif end is not None:
        ended = "ran the iteration" if end["reduced_potentials_finite"] else "ran the iteration; energies non-finite"
    elif plan is not None and steps and steps[-1]["step"] == plan["steps"]:
        ended = "ran the iteration"
    else:
        last = steps[-1]["step"] if steps else None
        ended = f"not to its end (last step recorded {last}; the process ended with exit code {exitcode})"
    if exitcode != 0 and "exit code" not in ended:
        # the end of the process apart from what the trace reached (the owner's review of 97bd6a7: a process that
        # ended with -6 after its last record was told as one that ran the iteration)
        ended += f"; the process ended with exit code {exitcode}"
    finite = [r for r in steps if r["finite"]]
    return {"ended": ended, "exit_code": exitcode, "start": rows[0] if rows else None,
            "last_finite_step": finite[-1] if finite else None, "closest_to_a_line_deg": min(near, default=None),
            "trace": str(trace_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("ligand")
    parser.add_argument("--repeats", default="0,1,2")
    parser.add_argument("--only", default="", help="replay only the kept files whose names hold one of these (comma)")
    parser.add_argument("--mode", default="integration", choices=("production", "integration"))
    parser.add_argument("--tries", type=int, default=4)
    parser.add_argument("--chunk", type=int, default=25)
    parser.add_argument("--platform", default="CPU", choices=("CPU", "CUDA"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=1800.0, help="seconds a try may take")
    parser.add_argument("--out", type=Path, default=Path("spikes/out/m70"))
    args = parser.parse_args()
    if args.chunk <= 0 or args.tries <= 0:
        parser.error("--chunk and --tries take numbers above 0")
    # one directory per run, ligand, platform and mode: replays of one record on other platforms or in the other mode
    # keep their traces and results apart (the owner's review of 2728474)
    out = args.out / args.run.resolve().name / args.ligand / args.platform / args.mode
    (out / "traces").mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    for repeat in (int(r) for r in args.repeats.split(",")):
        leg_dir = args.run / args.ligand / f"repeat_{repeat}" / "complex"
        kept = sorted((leg_dir / "failures").glob("*.npz")) if (leg_dir / "failures").is_dir() else []
        wanted = [w for w in args.only.split(",") if w]
        kept = [p for p in kept if not wanted or any(w in p.name for w in wanted)]
        if not kept:
            print(f"{leg_dir}: no failure kept")
            continue
        # the failures of the replica exchange alone: a window of the precalculation has no state index of the
        # exchange, and a leg stopped in its precalculation has no schedule.yaml yet (the owner's review of 39076f5:
        # such a repeat stopped the script before the repeats it could replay)
        exchange = []
        for path in kept:
            with np.load(path) as f:
                record = json.loads(str(f["record"]))
            if "replicas" in record:
                exchange.append((path, record))
        if not exchange:
            print(f"{leg_dir}: {len(kept)} failure(s), windows of the precalculation only, not replayed here")
            continue
        if not (leg_dir / "schedule.yaml").is_file():
            raise SystemExit(f"{leg_dir}: it keeps failures of the replica exchange but has no schedule.yaml; nothing "
                             "is replayed")
        spec, _restraint, _leg, schedule = leg_spec_of(args.run, args.ligand, repeat)
        print(f"{leg_dir}: {len(exchange)} failure(s) of the exchange, {len(kept) - len(exchange)} of windows of the "
              f"precalculation (not replayed); the System is that of the samples ({spec.n_states} states, path "
              f"{schedule.path})", flush=True)
        results = []
        for path, record in exchange:
            error = record["error"].splitlines()[0][:160]
            print(f" {path.name}: worker {record['worker']} (device {record['device']}, process {record['process']}), "
                  f"iteration {record['iteration']}, states {record['states']}: {error}", flush=True)
            replays = []
            for k in range(len(record["replicas"])):
                for t in range(args.tries):
                    trace = out / "traces" / f"r{repeat}_{path.stem}_replica{k}_try{t}.jsonl"
                    trace.unlink(missing_ok=True)
                    p = ctx.Process(target=one_try, args=(str(args.run), args.ligand, repeat, path.name, k, t,
                                                          args.mode, args.platform, args.threads, args.chunk,
                                                          str(trace)))
                    p.start()
                    p.join(args.timeout)
                    if p.is_alive():
                        p.kill()
                        p.join(10)
                    got = {"replica": int(record["replicas"][k]), "state": int(record["states"][k]), "try": t,
                           **summary(trace, p.exitcode)}
                    replays.append(got)
                    print(f"  replica {got['replica']} state {got['state']} try {t}: {got['ended']}; closest to a "
                          f"line {got['closest_to_a_line_deg']}", flush=True)
            results.append({"file": path.name, "record": record, "mode": args.mode, "platform": args.platform,
                            "path_of_the_records": schedule.path, "replays": replays})
        (out / f"r{repeat}.json").write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
