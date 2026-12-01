"""Where along lambda the complex legs of two runs of the same ligands differ, and whether their replicas cross the
decoupled side of the vanish stage (hypothesis B of the owner's order of 2026-12-01, issue #26: the vanish stage keeps
the memory of where its windows were started).

For every ligand found in both run directories: the free energy of the complex leg from its samples (MBAR on every fifth
iteration of the production, every replica, no decorrelation: a profile, not an estimate) at the lambda values
both legs have
(the ends of each stage and the vanish values 0.5 and 0.75), the difference of the two runs in each part of the leg,
the round trips of each leg and, per leg, how many replicas visited both sides of lambda_sterics 0.25 in the
production and the lowest exchange acceptance between neighbouring windows with its place. Reads only.

    scripts/in_docker.sh python spikes/m55_vanish_mixing.py A=RUN_DIR B=RUN_DIR [LIGAND ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from cufep.alchemy.schedule import Schedule
from cufep.sampling.storage import read_samples

KT = 0.0019872043 * 298.15          # kcal/mol per kT at the temperature of the runs
POINTS = [("restrain", 1.0), ("discharge", 1.0), ("vanish", 0.5), ("vanish", 0.75), ("vanish", 1.0)]


def profile(leg: Path) -> dict:
    from cufep.analysis.mbar import solve_mbar

    schedule = Schedule.load(leg / "schedule.yaml")
    samples = read_samples(leg / "hrex")
    n_eq = int(samples["attrs"].get("n_equilibration_iterations", 0))
    u, states = samples["u"][n_eq:], samples["states"][n_eq:]
    # every fifth iteration of the production (12.5 ps apart), all replicas: the solver of the analysis
    f = solve_mbar(u[::5], states[::5], overlap=False)[0] * KT
    where = {(schedule.stages[k], round(float(lam), 6)): index
             for index, (k, lam) in enumerate(zip(schedule.stage_of_state, schedule.stage_lambda))}
    # a boundary window is listed in the earlier stage at lambda 1: the start of the next stage is that window
    values = {"start": 0.0}
    for stage, lam in POINTS:
        index = where.get((stage, lam))
        values[f"{stage} {lam:g}"] = None if index is None else float(f[index])
    # inside the vanish stage the windows adaptive lambda scheduling chose differ between runs: the profile is
    # interpolated linearly in the lambda of the stage between its windows (the start of the stage is the end of the
    # discharge stage)
    lams = [0.0] + [lam for (stage, lam) in where if stage == "vanish"]
    fs = [values["discharge 1"]] + [float(f[where[("vanish", lam)]]) for (stage, lam) in where if stage == "vanish"]
    order = np.argsort(lams)
    for lam in (0.5, 0.75):
        values[f"vanish {lam:g}"] = float(np.interp(lam, np.asarray(lams)[order], np.asarray(fs)[order]))
    sterics = np.array([s.lambda_sterics for s in schedule.states])
    decoupled = sterics <= 0.25 + 1e-9
    visited = [set(states[:, r].tolist()) for r in range(states.shape[1])]
    both = sum(1 for v in visited if decoupled[list(v)].any() and (~decoupled[list(v)]).any())
    result = json.loads((leg / "result.json").read_text())
    acc = result["analysis"].get("swap_acceptance_neighbour") or []
    low = int(np.argmin(acc)) if acc else None
    return {"values": values, "round_trips": result["analysis"].get("round_trips"), "replicas": states.shape[1],
            "crossing_025": both, "lowest_acceptance": None if low is None else round(float(acc[low]), 3),
            "lowest_between": None if low is None else (round(float(sterics[low]), 2),
                                                         round(float(sterics[low + 1]), 2),
                                                         round(float(schedule.states[low].lambda_electrostatics), 2))}


def main() -> None:
    runs = dict(arg.split("=", 1) for arg in sys.argv[1:] if "=" in arg)
    only = [arg for arg in sys.argv[1:] if "=" not in arg]
    (name_a, dir_a), (name_b, dir_b) = list(runs.items())[:2]
    ligands = only or sorted(p.name for p in Path(dir_a).iterdir()
                             if (p / "repeat_0" / "complex" / "result.json").exists()
                             and (Path(dir_b) / p.name / "repeat_0" / "complex" / "result.json").exists())
    parts = [("restrain", "start", "restrain 1"), ("discharge", "restrain 1", "discharge 1"),
             ("vanish 0-0.5", "discharge 1", "vanish 0.5"), ("vanish 0.5-0.75", "vanish 0.5", "vanish 0.75"),
             ("vanish 0.75-1 (decoupled side)", "vanish 0.75", "vanish 1")]
    print(f"{name_b} minus {name_a}, kcal/mol, by part of the complex leg (MBAR profile of all production samples)")
    print("| ligand | " + " | ".join(p[0] for p in parts) + f" | whole | round trips {name_a}/{name_b} | replicas "
          f"crossing sterics 0.25 {name_a}/{name_b} | lowest neighbour acceptance {name_a} / {name_b} "
          "(sterics, sterics, "
          "electrostatics) |")
    print("|---" * (len(parts) + 5) + "|")
    sums = np.zeros(len(parts) + 1)
    for lig in ligands:
        a = profile(Path(dir_a) / lig / "repeat_0" / "complex")
        b = profile(Path(dir_b) / lig / "repeat_0" / "complex")
        row = []
        for i, (_label, lo, hi) in enumerate(parts):
            if None in (a["values"][lo], a["values"][hi], b["values"][lo], b["values"][hi]):
                row.append("n/a")
                continue
            d = (b["values"][hi] - b["values"][lo]) - (a["values"][hi] - a["values"][lo])
            sums[i] += d
            row.append(f"{d:+.2f}")
        whole = b["values"]["vanish 1"] - a["values"]["vanish 1"]
        sums[-1] += whole
        print(f"| {lig} | " + " | ".join(row) + f" | {whole:+.2f} | {a['round_trips']}/{b['round_trips']} | "
              f"{a['crossing_025']}/{b['crossing_025']} of {a['replicas']}/{b['replicas']} | "
              f"{a['lowest_acceptance']} {a['lowest_between']} / {b['lowest_acceptance']} {b['lowest_between']} |")
    means = [f"{s / len(ligands):+.2f}" for s in sums]
    print("| mean | " + " | ".join(means[:-1]) + f" | {means[-1]} |")


if __name__ == "__main__":
    main()
