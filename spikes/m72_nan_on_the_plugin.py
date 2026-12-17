"""What the cuPotential plugin does with a configuration that has become non-finite, against stock OpenMM (issue #37,
plan of 2026-12-17, step 3).

The replay of a kept failure (spikes/m70_replay_failures.py) made a replica whose restraint angle theta_B was 13 degrees
from a straight line non-finite on stock OpenMM, where OpenMM says "Particle coordinate is NaN". This script takes a
kept configuration of a complex leg, sets one atom of the ligand (the guest atom G1 of the restraint) to NaN, or far
away, and makes one step and one energy, each in a process of its own without MPS, on the plugin and on stock OpenMM's
CUDA platform; it prints what each says. A fault of a kernel of the plugin ends the CUDA context of the process
(CUDA_ERROR_LAUNCH_FAILED, 719), which under MPS is a fatal error of the whole GPU.

The System is built by the source the script runs with and held to the conditions of the samples
(``spikes/m70_replay_failures.py``, ``leg_spec_of``). The records of ``runs/i37_diag_ejm_54`` are of version 1 of the
path staged: run both scripts from a worktree of 1115301, the last commit with version 1 (``scripts/in_docker.sh``
mounts the source of the worktree it is called from; an image alone does not change it), the run directory mounted:

    git worktree add ../wt_1115301 1115301 && cp spikes/m70_replay_failures.py spikes/m72_nan_on_the_plugin.py \
        ../wt_1115301/spikes/
    cd ../wt_1115301 && scripts/in_docker.sh --gpus 7 --mount /home/y-takagi/cuFEP/runs/i37_diag_ejm_54:/data/run \
        python spikes/m72_nan_on_the_plugin.py /data/run ejm_54 0 start0_iteration877_worker21.npz 1
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np


def case(run: str, ligand: str, repeat: int, file: str, k: int, backend: str, change: str, queue) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    import openmm as mm
    from m70_replay_failures import leg_spec_of

    from cufep.sampling.states import set_state
    from cufep.sampling.worker import ReplicaWorker, SharedArrays

    spec, restraint, leg_dir, _schedule = leg_spec_of(Path(run), ligand, repeat)
    with np.load(leg_dir / "failures" / file) as f:
        record = json.loads(str(f["record"]))
        pos, box, vel = (np.array(f[key][k]) for key in ("positions", "boxes", "velocities"))
    run_spec = spec if backend == "cupotential" else replace(spec, backend="openmm")
    shared = SharedArrays(1, spec.n_atoms, spec.n_states)
    out = {"backend": backend, "change": change, "state": record["states"][k]}
    try:
        worker = ReplicaWorker(run_spec, 0, shared, worker_id=2000, start=7)
        ctx, integ = worker.context, worker.integrator
        g1 = restraint.guest_atoms[1]
        if change == "NaN":
            pos[g1] = np.nan
        elif change == "far":
            pos[g1] = pos[g1] + 1.0e4
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in box])
        ctx.setPositions(pos)
        ctx.setVelocities(vel)
        set_state(ctx, worker.states[record["states"][k]])
        for what, call in (("step", lambda: integ.step(1)),
                           ("energy", lambda: ctx.getState(getEnergy=True).getPotentialEnergy()),
                           ("positions", lambda: ctx.getState(getPositions=True).getPositions(asNumpy=True)[g1])):
            try:
                value = call()
                out[what] = f"returned {value}"
            except Exception as exc:  # noqa: BLE001  what the platform says is the finding
                out[what] = f"raised {type(exc).__name__}: {str(exc).splitlines()[0][:160]}"
    except Exception as exc:  # noqa: BLE001
        out["setup"] = f"raised {type(exc).__name__}: {str(exc).splitlines()[0][:160]}"
    queue.put(out)


def main() -> None:
    run, ligand, repeat, file, k = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5])
    ctx = mp.get_context("spawn")
    for backend in ("cupotential", "openmm"):
        for change in ("none", "far", "NaN"):
            q = ctx.Queue()
            p = ctx.Process(target=case, args=(run, ligand, repeat, file, k, backend, change, q))
            p.start()
            p.join(600)
            print(q.get(timeout=5) if not q.empty() else {"backend": backend, "change": change,
                                                          "process": f"ended with exit code {p.exitcode}"},
                  flush=True)


if __name__ == "__main__":
    main()
