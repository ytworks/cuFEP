"""Every fatal GPU error of a run, with what each worker of the GPU held (issue #37, the owner's review of 1e5f569).

For each teardown of the MPS server of a run (``mps_log/<n>/server.log``): the device, the clients it tore down and
the one that returned the error first (which, by NVIDIA's MPS, does not say which client caused it). For each worker
among those clients that kept what it was given (``failures/*.npz`` of a complex leg, by its process): its replicas,
their state IDs and the coefficients of those states in the schedule of the repeat (the windows of the run, not the
rows of Table S1), the two angles of the Boresch restraint at the start of the iteration and how near each is to a
straight line, and the barrier of each angle to 0 and to 180 degrees in kT, by the reference angle and force constant of
the restraint of the leg at the temperature of the run: with the angles at the coefficient of the distance (version
1 of the path staged) and at that of the dihedrals (version 2). The step each worker was at is in its error from the
version with it on. Reads only; prints a table and writes ``<out>/<run name>.json`` (untracked).

    scripts/in_docker.sh python spikes/m73_fault_events.py runs/i37_diag_ejm_54 ejm_54 [--out spikes/out/m73]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from m70_replay_failures import restraint_geometry  # noqa: E402

R_KJ = 8.31446261815324e-3


def teardowns(log: Path) -> list[dict]:
    """The teardowns of an MPS server log: device, the clients torn down, the client that returned 719 first."""
    lines = log.read_text().splitlines()
    out = []
    for i, line in enumerate(lines):
        if "Server has begun teardown sequence" not in line:
            continue
        window = lines[max(0, i - 3):i + 60]

        def found(pattern: str, window=window) -> list[str]:
            return [m.group(1) for x in window for m in [re.search(pattern, x)] if m]

        clients = sorted({int(p) for p in found(r"MPS Client \{PID: (\d+),.*on device")})
        device = next(iter(found(r"on device (\d+) to be torn down")), "?")
        first = next((int(m.group(1)) for x in window for m in [re.search(r"Client +(\d+)\] Returning 719", x)] if m),
                     None)
        out.append({"at": line[1:24], "device": device, "clients": clients, "first": first})
    return out


def barriers(coefficient: float, k: float, theta0: float, temperature: float) -> tuple[float, float]:
    """The energy of an angle term of ``coefficient`` at 0 and at 180 degrees above its reference value, in kT."""
    kt = R_KJ * temperature
    return (coefficient * 0.5 * k * theta0 ** 2 / kt, coefficient * 0.5 * k * (math.pi - theta0) ** 2 / kt)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("ligand")
    parser.add_argument("--out", type=Path, default=Path("spikes/out/m73"))
    args = parser.parse_args()
    from cufep.alchemy.lddm import restraint_from_dict
    from cufep.alchemy.schedule import Schedule
    from cufep.config.schema import Config, read_settings
    from cufep.sampling.states import AlchemicalState, restraint_coefficients

    temperature = float(Config.model_validate(read_settings(args.run / "resolved_config.yaml"))
                        .thermodynamics.temperature_K)
    kept: dict[int, list] = {}
    legs = {}
    for leg_dir in sorted(args.run.glob(f"{args.ligand}/repeat_*/complex")):
        repeat = int(leg_dir.parent.name.split("_")[1])
        legs[repeat] = (Schedule.load(leg_dir / "schedule.yaml"),
                        restraint_from_dict(json.loads((leg_dir / "restraint.json").read_text())["restraint"]))
        for path in sorted((leg_dir / "failures").glob("*.npz")):
            with np.load(path) as f:
                record = json.loads(str(f["record"]))
                arrays = {key: np.array(f[key]) for key in ("positions", "boxes")}
            if "replicas" in record:
                kept.setdefault(int(record["process"]), []).append((repeat, path.name, record, arrays))
    events = []
    for n, log in enumerate(sorted(args.run.glob("mps_log/*/server.log"))):
        for event in teardowns(log):
            workers = []
            for pid in event["clients"]:
                for repeat, name, record, arrays in kept.get(pid, []):
                    schedule, restraint = legs[repeat]
                    replicas = []
                    for k, (replica, state) in enumerate(zip(record["replicas"], record["states"], strict=True)):
                        coefficients = AlchemicalState(**schedule.states[state].to_dict()) \
                            if hasattr(schedule.states[state], "to_dict") else schedule.states[state]
                        distance, angles, dihedrals = restraint_coefficients(coefficients)
                        geometry = restraint_geometry(restraint, arrays["positions"][k], arrays["boxes"][k])
                        b = {}
                        for which, theta0, kk in (("A", restraint.theta_a0, restraint.k_theta_a),
                                                  ("B", restraint.theta_b0, restraint.k_theta_b)):
                            b[which] = {"v1": barriers(distance, kk, theta0, temperature),
                                        "v2": barriers(dihedrals, kk, theta0, temperature)}
                        replicas.append({"replica": replica, "state": state, "state_id": schedule.state_ids[state],
                                         "lambda": schedule.stage_lambda[state],
                                         "stage": schedule.stages[schedule.stage_of_state[state]],
                                         "distance": distance, "angles": angles, "dihedrals": dihedrals,
                                         **geometry, "barriers_kT": b})
                    workers.append({"repeat": repeat, "file": name, "process": pid, "first": pid == event["first"],
                                    "iteration": record["iteration"], "error": record["error"].splitlines()[0][:200],
                                    "replicas": replicas})
            events.append({"log": n + 1, **event, "workers": workers})
            print(f"teardown on GPU {event['device']}: {len(event['clients'])} clients, first to return 719: process "
                  f"{event['first']}; {len(workers)} of them kept what they were given")
            for w in workers:
                for r in w["replicas"]:
                    near = "B" if r["theta_B_from_line"] < r["theta_A_from_line"] else "A"
                    side = 0 if r[f"theta_{near}"] < 90 else 1
                    v1, v2 = (r["barriers_kT"][near][v][side] for v in ("v1", "v2"))
                    print(f"  {'*' if w['first'] else ' '} r{w['repeat']} process {w['process']} replica "
                          f"{r['replica']:2d} state {r['state']:2d} ({r['stage']} {r['lambda']:.4f}): dihedrals "
                          f"{r['dihedrals']:.4f}, angles {r['angles']:.4f}; theta_{near} {r[f'theta_{near}']:.1f} deg "
                          f"({r[f'theta_{near}_from_line']:.1f} from a line); barrier to the near line v1 "
                          f"{v1:.1f} kT, v2 {v2:.1f} kT")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.run.name}.json").write_text(json.dumps(events, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
