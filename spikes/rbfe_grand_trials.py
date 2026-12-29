"""Compare switching integration steps at the same stored window starts. No binding estimates."""
from __future__ import annotations

import argparse

import numpy as np
import openmm as mm
from rbfe_grand_prepare import ROOT

from cufep.alchemy.schedule import Schedule
from cufep.files import publish_text
from cufep.jsonio import dumps
from cufep.rbfe.config import load_rbfe_config
from cufep.rbfe.leg import build_leg, fixed_box_system, hybrid_gcmc, hybrid_leg_spec
from cufep.sampling.states import set_state
from cufep.sampling.worker import water_movers


def trials(target, step, repeats):
    out = ROOT / "smoke" / target
    cfg = load_rbfe_config(out / "resolved_config.yaml")
    g = cfg.sampling.gcmc
    switch = g.ncmc if g.enabled else cfg.sampling.water_swap
    switch.switching_timestep_fs = step
    edge, = (out / "edges").iterdir()
    leg = edge / "repeat_0" / "complex"
    schedule = Schedule.load(leg / "schedule.yaml")
    built = build_leg(cfg, edge, "complex")
    moves = hybrid_gcmc(cfg, built, "complex")
    with np.load(leg / "equil.npz") as eq:
        fixed_box_system(cfg, built, moves, eq["box"])
        dt = float(eq["timestep_fs"])
    spec = hybrid_leg_spec(cfg, built, moves, "complex", "pilot", [s.to_dict() for s in schedule.states],
                           "openmm", dt, round(1000 * cfg.sampling.time_per_iteration_ps / dt), seed=20261228)
    ctx = mm.Context(built.hybrid.system, mm.VerletIntegrator(dt/1000), mm.Platform.getPlatformByName("CUDA"),
                     {"Precision": "mixed"})
    swap, _, grand, _ = water_movers(spec, ctx)
    rows = []
    with np.load(leg / "start_configs.npz") as starts:
        positions, velocities, boxes = starts["positions"], starts["velocities"], starts["boxes"]
        for r in range(repeats):
            for i, state in enumerate(schedule.states):
                ctx.setPeriodicBoxVectors(*boxes[i])
                ctx.setPositions(positions[i])
                ctx.setVelocities(velocities[i])
                set_state(ctx, state)
                if grand:
                    grand.set_on(starts["water_on"][i])
                row = (grand or swap).attempt(state)["trial"]
                rows.append([r, i, *row])
                print(rows[-1], flush=True)
    publish_text(ROOT / f"{target}-trial-{step}fs.json", dumps(rows, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("tyk2", "a2a"))
    parser.add_argument("step", type=int, choices=(1, 2, 4))
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    trials(args.target, args.step, args.repeats)
