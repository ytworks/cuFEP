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
out otherwise (counted once per record). (The owner's review of 97bd6a7: a record of a start without MPS was joined to
an earlier teardown by a process number used again, and a replica of another device was compared.) Only failures of the
replica exchange are compared; a repeat whose failures are windows of the precalculation alone is named and left out
(the owner's review of 39076f5). For each joined replica: its state ID
and the coefficients of that state among the states of the replica exchange of its repeat (the windows of the run, not
the rows of Table S1, and the boosted replicas of ``sampling.boosted_end_replicas`` with the stage and lambda of the
window each is made from; the owner's review of e294aa9), as the leg recorded them with its samples (not by the
configuration of the run directory, which a later run of another ligand writes again; the owner's review of 7a87a94),
the two angles of the Boresch restraint at the start of the iteration and how near each is to a straight line, and the
barrier of each angle to 0 and to 180 degrees in kT by the reference angle and force constant of the restraint of the
leg at the temperature the leg recorded, with the angles at the coefficient of the distance (version 1 of the path
staged) and at that of the dihedrals (version 2).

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


def join(records: list, pids_of_log: dict, log_name: str, pid: int) -> tuple[list, list]:
    """The records (repeat, file, record, arrays) of process ``pid`` in the start ``log_name`` of the daemon, and the
    records of that process left out for a start that cannot be told, as (repeat, file). A record with the field
    ``mps_log`` is of that start alone (None: of a start without MPS, of no teardown); one without it (made before
    the field existed) is taken where its process is in no other log of the run. A record left out by several
    teardowns is one record (the owner's review of 39076f5): the caller counts the distinct (repeat, file)."""
    found, left_out = [], []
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
            left_out.append((entry[0], entry[1]))
    return found, left_out


def state_of(schedule, table: list, state: int) -> dict:
    """State ``state`` of the replica exchange of a leg (an index of the states its samples and its failures name), from
    the table of those states as the leg recorded them (:func:`leg_states`): its ID, the window it is made from (a
    boosted replica of ``sampling.boosted_end_replicas``: its parent; a window: itself) with the stage and lambda of
    that window, its REST2 scale and the coefficients of the restraint. The owner's review of e294aa9: a state of a
    boosted replica, after the windows, was read from the windows of the schedule and stopped the count (IndexError)."""
    from cufep.sampling.states import restraint_coefficients

    if not 0 <= state < len(table):
        raise SystemExit(f"a failure names state {state}, and the replica exchange of its leg recorded {len(table)} "
                         "states; nothing is counted")
    row = table[state]
    window = list(schedule.state_ids).index(row["state_id"] if row["parent_state_id"] is None
                                            else row["parent_state_id"])
    distance, angles, dihedrals = restraint_coefficients(row)
    return {"state_id": row["state_id"], "parent_state_id": row["parent_state_id"],
            "stage": schedule.stages[schedule.stage_of_state[window]], "lambda": schedule.stage_lambda[window],
            "rest2_scale": float(row.get("rest2_scale", 1.0)), "distance": distance, "angles": angles,
            "dihedrals": dihedrals}


def leg_states(leg_dir: Path, schedule) -> tuple[list, float]:
    """The states of the replica exchange of a leg as the leg recorded them (the conditions of its samples, or of the
    checkpoint of its start where it has none), each with its ID and the ID of the window it is made from, and the
    temperature of the leg. Samples written before the states had IDs have the windows of the schedule alone. The
    owner's review of 7a87a94: the table made from the configuration of the run directory, which a later run of
    another ligand writes again, named another window as the parent of a boosted replica of an earlier run."""
    from cufep.engine.leg import start_conditions
    from cufep.sampling.storage import stored_conditions

    n, conditions = stored_conditions(leg_dir / "hrex")
    if n == 0:
        conditions = start_conditions(leg_dir)
    if conditions is None:
        raise SystemExit(f"{leg_dir}: the leg records no conditions of its samples or of its start (the states of its "
                         "replica exchange); nothing is counted")
    states = [dict(s) for s in conditions["states"]]
    ids = conditions.get("state_ids")
    if ids is None:
        if len(states) != len(schedule.states):
            raise SystemExit(f"{leg_dir}: its samples name no IDs of their {len(states)} states, and its schedule has "
                             f"{len(schedule.states)} windows; nothing is counted")
        ids = list(schedule.state_ids)
    parents = conditions.get("parent_state_ids") or [None] * len(states)
    table = [{**s, "state_id": int(i), "parent_state_id": None if p is None else int(p)}
             for s, i, p in zip(states, ids, parents, strict=True)]
    return table, float(conditions["temperature_K"])


def exchange_records(run: Path, ligand: str) -> tuple[list, dict, list]:
    """The kept failures of the replica exchange of the complex legs of ``ligand`` (those with ``replicas``), as
    (repeat, file, record, arrays); the schedule, the restraint, the states of the exchange and the temperature of each
    repeat that has one, as its leg recorded them (:func:`leg_states`); and the repeats whose failures are windows of
    the precalculation alone, which are not compared (they have no replicas, and a leg stopped in its precalculation
    has no schedule.yaml yet; the owner's review of 39076f5: such a repeat stopped the count of the others). A repeat
    with failures of the exchange and without its schedule or restraint stops the script."""
    from cufep.alchemy.lddm import restraint_from_dict
    from cufep.alchemy.schedule import Schedule

    records, legs, only_windows = [], {}, []
    for leg_dir in sorted(run.glob(f"{ligand}/repeat_*/complex")):
        repeat = int(leg_dir.parent.name.split("_")[1])
        kept, of_the_exchange = sorted((leg_dir / "failures").glob("*.npz")), []
        for path in kept:
            with np.load(path) as f:
                record = json.loads(str(f["record"]))
                if "replicas" in record:
                    of_the_exchange.append((repeat, path.name, record,
                                            {key: np.array(f[key]) for key in ("positions", "boxes")}))
        if not of_the_exchange:
            if kept:
                only_windows.append(repeat)
            continue
        missing = [name for name in ("schedule.yaml", "restraint.json") if not (leg_dir / name).is_file()]
        if missing:
            raise SystemExit(f"{leg_dir}: it keeps failures of the replica exchange but has no "
                             f"{' and no '.join(missing)}; nothing is counted")
        schedule = Schedule.load(leg_dir / "schedule.yaml")
        legs[repeat] = (schedule,
                        restraint_from_dict(json.loads((leg_dir / "restraint.json").read_text())["restraint"]),
                        *leg_states(leg_dir, schedule))
        records.extend(of_the_exchange)
    return records, legs, only_windows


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
    logs = {log.parent.name: log for log in sorted(args.run.glob("mps_log/*/server.log"))}
    pids_of_log = {name: set() for name in logs}
    events = []
    for name, log in logs.items():
        for event in teardowns(log):
            pids_of_log[name] |= {pid for pid, _device in event["clients"]}
            events.append({"log": name, **event})
    records, legs, only_windows = exchange_records(args.run, args.ligand)
    for repeat in only_windows:
        print(f"repeat {repeat}: failures of windows of the precalculation only, not compared here")
    left_out: set = set()                            # (a record without its start, its process in several logs)
    counts = {"teardowns": len(events), "decided": 0, "a": 0, "b": 0, "both": 0, "first_device_not_one": 0}
    for event in events:
        workers = []
        # the clients on the device of the first client alone (None: its device is not one, nothing is compared)
        same = [pid for pid, device in event["clients"] if device == event["first_device"]]
        counts["first_device_not_one"] += int(event["first_device"] is None)
        for pid in same:
            found, undecided = join(records, pids_of_log, event["log"], pid)
            left_out.update(undecided)
            for repeat, name, record, arrays in found:
                schedule, restraint, table, temperature = legs[repeat]
                replicas = []
                for k, (replica, state) in enumerate(zip(record["replicas"], record["states"], strict=True)):
                    of = state_of(schedule, table, int(state))
                    geometry = restraint_geometry(restraint, arrays["positions"][k], arrays["boxes"][k])
                    b = {which: {"v1": barriers(of["distance"], kk, theta0, temperature),
                                 "v2": barriers(of["dihedrals"], kk, theta0, temperature)}
                         for which, theta0, kk in (("A", restraint.theta_a0, restraint.k_theta_a),
                                                   ("B", restraint.theta_b0, restraint.k_theta_b))}
                    replicas.append({"replica": replica, "state": state, **of, **geometry, "barriers_kT": b,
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
          f"undecided join {len(left_out)}; repeats with windows of the precalculation only {only_windows}")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.run.resolve().name}.json").write_text(
        json.dumps({"counts": counts, "undecided_joins": sorted(left_out), "precalculation_only_repeats": only_windows,
                    "events": events}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
