"""Every fatal GPU error of a run, with what each worker of the GPU held (issue #37, the owner's reviews of 1e5f569 and
2728474).

For each teardown of an MPS server of a run (``mps_log/<n>/server.log``), from its line to the next teardown: the
clients it tore down, each with its device (a teardown can reach the clients of several devices, as NVIDIA's MPS
documents for a fatal error), and the first of those clients to return 719 (which, by NVIDIA's MPS, does not say which
client caused the error). Only the clients on the device of that first client are compared; where its device is not one
(its process named on several), the teardown is not decided. Each client is joined to what it kept of its failure
(``failures/*.npz`` of a complex leg) by the start of the daemon (the record's ``mps_log``, the name of the log
directory) and its process: a record that has the field is joined to that start alone (``null``, a start without MPS,
to none); one made before the field existed is joined only where its process is in no other log of the run, and is left
out otherwise (counted). (The owner's review of 97bd6a7: a record of a start without MPS was joined to an earlier
teardown by a process number used again, and a replica of another device was compared.) For each joined replica: its
state ID
and the coefficients of that state in the schedule of its repeat (the windows of the run, not the rows of Table S1),
the two angles of the Boresch restraint at the start of the iteration and how near each is to a straight line, and the
barrier of each angle to 0 and to 180 degrees in kT by the reference angle and force constant of the restraint of the
leg at the temperature of the run, with the angles at the coefficient of the distance (version 1 of the path staged)
and at that of the dihedrals (version 2).

Per teardown two conditions, decided where the first client and at least one other were joined: (a) the replica
nearest to a straight line among the joined replicas is one of the first client's; (b) that replica is in a state with
the dihedrals of the restraint on and its angles off. The counts are printed; the script decides nothing else.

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
TEARDOWN = "Server has begun teardown sequence"


def teardowns(log: Path) -> list[dict]:
    """The teardowns of an MPS server log, each from its line to the next one: its clients torn down as (process,
    device) pairs, the first of them to return 719, and the device of that first client (None where its process is
    named on more than one device)."""
    return teardowns_of(log.read_text().splitlines())


def teardowns_of(lines: list[str]) -> list[dict]:
    """:func:`teardowns` of the lines of a log."""
    starts = [i for i, line in enumerate(lines) if TEARDOWN in line]
    out = []
    for n, i in enumerate(starts):
        block = lines[i:starts[n + 1] if n + 1 < len(starts) else len(lines)]
        torn = sorted({(int(m.group(1)), m.group(2)) for x in block
                       for m in [re.search(r"MPS Client \{PID: (\d+), Context ID: \d+\} on device (\d+) to be torn "
                                           r"down", x)] if m})
        pids = {p for p, _ in torn}
        # the 719 of a client torn down, from the line before the teardown (written in the same instant) on
        before = lines[max(0, i - 2):i]
        first = next((int(m.group(1)) for x in before + block
                      for m in [re.search(r"Client +(\d+)\] Returning 719", x)] if m and int(m.group(1)) in pids),
                     None)
        first_devices = sorted({d for p, d in torn if p == first})
        out.append({"at": lines[i][1:24], "devices": sorted({d for _, d in torn}), "clients": [list(c) for c in torn],
                    "first": first, "first_device": first_devices[0] if len(first_devices) == 1 else None})
    return out


def join(records: list, pids_of_log: dict, log_name: str, pid: int) -> tuple[list, int]:
    """The records (repeat, file, record, arrays) of process ``pid`` in the start ``log_name`` of the daemon, and how
    many records of that process were left out for a start that cannot be told. A record with the field ``mps_log``
    is of that start alone (None: of a start without MPS, of no teardown); one without it (made before the field
    existed) is taken where its process is in no other log of the run."""
    found, undecided = [], 0
    for entry in records:
        record = entry[2]
        if int(record["process"] or -1) != pid:
            continue
        if "mps_log" in record:
            if record["mps_log"] == log_name:
                found.append(entry)
        elif sum(pid in pids for pids in pids_of_log.values()) == 1:
            found.append(entry)
        else:
            undecided += 1
    return found, undecided


def decide(event: dict, workers: list) -> dict:
    """The two conditions of a teardown (module docstring) from its ``workers`` joined on the device of its first
    client: decided where the first client and at least one other have replicas."""
    mine = [r for w in workers if w["first"] for r in w["replicas"]]
    theirs = [r for w in workers if not w["first"] for r in w["replicas"]]
    if event["first_device"] is None or not (mine and theirs):
        return {"decided": False}
    nearest = min(mine + theirs, key=lambda r: r["from_line"])
    return {"decided": True, "a": any(r is nearest for r in mine),
            "b": nearest["dihedrals"] > 0.0 and nearest["angles"] == 0.0, "nearest": nearest["replica"],
            "first_nearest": min(r["from_line"] for r in mine), "others_nearest": min(r["from_line"] for r in theirs),
            "nearest_replica": nearest}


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
    from cufep.sampling.states import restraint_coefficients

    temperature = float(Config.model_validate(read_settings(args.run / "resolved_config.yaml"))
                        .thermodynamics.temperature_K)
    logs = {log.parent.name: log for log in sorted(args.run.glob("mps_log/*/server.log"))}
    pids_of_log = {name: set() for name in logs}
    events = []
    for name, log in logs.items():
        for event in teardowns(log):
            pids_of_log[name] |= {pid for pid, _device in event["clients"]}
            events.append({"log": name, **event})
    records, legs = [], {}
    for leg_dir in sorted(args.run.glob(f"{args.ligand}/repeat_*/complex")):
        repeat = int(leg_dir.parent.name.split("_")[1])
        legs[repeat] = (Schedule.load(leg_dir / "schedule.yaml"),
                        restraint_from_dict(json.loads((leg_dir / "restraint.json").read_text())["restraint"]))
        for path in sorted((leg_dir / "failures").glob("*.npz")):
            with np.load(path) as f:
                record = json.loads(str(f["record"]))
                arrays = {key: np.array(f[key]) for key in ("positions", "boxes")}
            if "replicas" in record:
                records.append((repeat, path.name, record, arrays))
    undecided_joins = 0
    counts = {"teardowns": len(events), "decided": 0, "a": 0, "b": 0, "both": 0, "first_device_not_one": 0}
    for event in events:
        workers = []
        # the clients on the device of the first client alone (None: its device is not one, nothing is compared)
        same = [pid for pid, device in event["clients"] if device == event["first_device"]]
        counts["first_device_not_one"] += int(event["first_device"] is None)
        for pid in same:
            found, undecided = join(records, pids_of_log, event["log"], pid)
            undecided_joins += undecided             # (a record without its start, its process in several logs)
            for repeat, name, record, arrays in found:
                schedule, restraint = legs[repeat]
                replicas = []
                for k, (replica, state) in enumerate(zip(record["replicas"], record["states"], strict=True)):
                    distance, angles, dihedrals = restraint_coefficients(schedule.states[state])
                    geometry = restraint_geometry(restraint, arrays["positions"][k], arrays["boxes"][k])
                    b = {which: {"v1": barriers(distance, kk, theta0, temperature),
                                 "v2": barriers(dihedrals, kk, theta0, temperature)}
                         for which, theta0, kk in (("A", restraint.theta_a0, restraint.k_theta_a),
                                                   ("B", restraint.theta_b0, restraint.k_theta_b))}
                    replicas.append({"replica": replica, "state": state, "state_id": schedule.state_ids[state],
                                     "lambda": schedule.stage_lambda[state],
                                     "stage": schedule.stages[schedule.stage_of_state[state]], "distance": distance,
                                     "angles": angles, "dihedrals": dihedrals, **geometry, "barriers_kT": b,
                                     "from_line": min(geometry["theta_A_from_line"], geometry["theta_B_from_line"])})
                workers.append({"repeat": repeat, "file": name, "process": pid, "first": pid == event["first"],
                                "iteration": record["iteration"], "error": record["error"].splitlines()[0][:200],
                                "replicas": replicas})
        event["workers"] = workers
        verdict = decide(event, workers)
        nearest = verdict.pop("nearest_replica", None)
        event.update(verdict)
        n_mine = sum(len(w["replicas"]) for w in workers if w["first"])
        n_theirs = sum(len(w["replicas"]) for w in workers if not w["first"])
        print(f"teardown ({event['log']}) on GPU {','.join(event['devices'])}: {len(event['clients'])} clients, first "
              f"to return 719: process {event['first']} on GPU {event['first_device']}; {len(same)} clients on that "
              f"GPU; {len(workers)} joined ({n_mine} replicas of the first, {n_theirs} of the others)")
        if event["decided"]:
            counts["decided"] += 1
            counts["a"] += int(event["a"])
            counts["b"] += int(event["b"])
            counts["both"] += int(event["a"] and event["b"])
            print(f"  nearest to a line: replica {nearest['replica']} (state {nearest['state']}, dihedrals "
                  f"{nearest['dihedrals']:.4f}, angles {nearest['angles']:.4f}), {nearest['from_line']:.1f} deg; "
                  f"of the first: {event['a']}; dihedrals on, angles off: {event['b']}; the first's nearest "
                  f"{event['first_nearest']:.1f}, the others' {event['others_nearest']:.1f}")
    print(f"teardowns {counts['teardowns']}, decided {counts['decided']}: (a) {counts['a']}, (b) {counts['b']}, both "
          f"{counts['both']}; first client's GPU not one {counts['first_device_not_one']}; records left out for an "
          f"undecided join {undecided_joins}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.run.resolve().name}.json").write_text(
        json.dumps({"counts": counts, "undecided_joins": undecided_joins, "events": events}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
