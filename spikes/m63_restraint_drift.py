"""The drift of the six coordinates of the restraint between groups (``restraints.type: lddm``) in the arms of a
ligand, lambda window by lambda window and repeat by repeat (issue #34, work 3B). Reads only.

    scripts/in_docker.sh python spikes/m63_restraint_drift.py LIGAND NAME=RUN_DIR [NAME=RUN_DIR ...]

Per arm and repeat, for every lambda window of the complex leg: the mean and the spread (standard deviation) of
q - q0 over the production, q the six coordinates of the restraint in the configurations sampled in that window
and q0 the centres of its springs (:mod:`cufep.analysis.restraint_drift`; the dihedral angles by
atan2(sin d, cos d)); then, per window, the mean of the repeats and their standard deviation (n - 1). The numbers
are made from the samples of the legs (:func:`cufep.workflow.restraint_drift_of`), so that a run made before the
result of a leg held them is read too: of such a run only the coupled window has numbers (from the frames stored
of it), and the other windows say why they have none.

An arm NAME_reverse beside an arm NAME is the same arm started from the decoupled end: for every repeat both
have, the mean of the reverse start minus that of the normal start, window by window. Distances in A, angles in
degrees. Numbers without a verdict.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from cufep.analysis.restraint_drift import difference_of_runs
from cufep.sampling.storage import read_samples
from cufep.workflow import restraint_drift_of

#: nm to A and rad to degrees, for the six coordinates in their order
SCALE = np.array([10.0, *[180.0 / np.pi] * 5])


def head(record: dict) -> str:
    """The six column heads of a table, from the coordinates the record names (distances in A, angles in degrees)."""
    return " | ".join(f"{name} ({'A' if unit == 'nm' else 'deg'})"
                      for name, unit in zip(record["coordinates"], record["units"], strict=True))


REVERSE = "_reverse"


def drifts_of(run: Path, ligand: str) -> dict[int, dict]:
    """By repeat, the record of the drift of the complex leg of ``ligand`` in ``run``; a leg without samples or
    without a restraint between groups has none."""
    out = {}
    for repeat in sorted((run / ligand).glob("repeat_*"), key=lambda path: int(path.name.split("_")[1])):
        leg = repeat / "complex"
        if not (leg / "hrex").exists():
            continue
        samples = read_samples(leg / "hrex")
        first = int(samples.get("attrs", {}).get("n_equilibration_iterations", 0))
        record = restraint_drift_of(leg, samples, first)
        if record is not None:
            out[int(repeat.name.split("_")[1])] = record
    return out


def cells(mean, spread=None) -> str:
    """Six cells of a table: the numbers in A and degrees, with the spread in brackets where it is given."""
    if mean is None:
        return " | ".join(["n/a"] * 6)
    m = np.asarray(mean, dtype=float) * SCALE
    if spread is None:
        return " | ".join(f"{x:+.2f}" for x in m)
    return " | ".join(f"{x:+.2f} ({y:.2f})" for x, y in zip(m, np.asarray(spread, dtype=float) * SCALE, strict=True))


def print_arm(name: str, run: Path, drifts: dict[int, dict]) -> None:
    print(f"\n## {name}: {run} ({len(drifts)} repeat(s) with a restraint between groups)")
    if not drifts:
        return
    for repeat, record in drifts.items():
        print(f"repeat {repeat}: centres q0 " + cells(record["centres"]).replace("+", "").replace(" | ", ", ")
              + f" ({head(record).replace(' | ', ', ')}); coordinates from {record['from']}")
        for reason in sorted({w["missing"] for w in record["windows"] if w.get("missing")}):
            at = [str(w["window"]) for w in record["windows"] if w.get("missing") == reason]
            print(f"repeat {repeat}: no numbers of the lambda windows {', '.join(at)}: {reason}")
    print("mean (spread) of q - q0 over the iterations of the production that record the lambda window:")
    print(f"| lambda window | repeat | iterations | {head(next(iter(drifts.values())))} |")
    print("|" + "---|" * 9)
    n_windows = max(len(record["windows"]) for record in drifts.values())
    for k in range(n_windows):
        means = []
        for repeat, record in drifts.items():
            if k >= len(record["windows"]):
                continue
            window = record["windows"][k]
            print(f"| {k} | {repeat} | {window['iterations']} | {cells(window['mean'], window['spread'])} |")
            if window["mean"] is not None:
                means.append(window["mean"])
        if len(means) > 1:
            print(f"| {k} | mean of {len(means)} repeats (their standard deviation) | | "
                  f"{cells(np.mean(means, axis=0), np.std(means, axis=0, ddof=1))} |")


def print_reverse(name: str, normal: dict[int, dict], reverse: dict[int, dict]) -> None:
    shared = sorted(set(normal) & set(reverse))
    print(f"\n## {name}{REVERSE} minus {name}: the mean of q - q0 of the start from the decoupled end minus that "
          f"of the normal start ({len(shared)} repeat(s) in both)")
    compared = {repeat: difference_of_runs(normal[repeat], reverse[repeat]) for repeat in shared}
    for repeat, record in compared.items():
        if "missing" in record:
            print(f"repeat {repeat}: no difference: {record['missing']}")
        elif not record["same_centres"]:
            print(f"repeat {repeat}: the two restraints have other centres q0; the difference holds theirs too")
    compared = {repeat: record for repeat, record in compared.items() if "missing" not in record}
    if not compared:
        return
    print(f"| lambda window | repeat | {head(next(iter(compared.values())))} |")
    print("|" + "---|" * 8)
    for k in range(max(len(record["windows"]) for record in compared.values())):
        rows = []
        for repeat, record in compared.items():
            if k >= len(record["windows"]):
                continue
            difference = record["windows"][k]["difference"]
            print(f"| {k} | {repeat} | {cells(difference)} |")
            if difference is not None:
                rows.append(difference)
        if len(rows) > 1:
            print(f"| {k} | mean of {len(rows)} repeats (their standard deviation) | "
                  f"{cells(np.mean(rows, axis=0), np.std(rows, axis=0, ddof=1))} |")


def main(argv: list[str]) -> int:
    ligand, arms = argv[0], [(item.split("=", 1)[0], Path(item.split("=", 1)[1])) for item in argv[1:]]
    print(f"{ligand}: q - q0 of the six coordinates of the restraint between groups, per lambda window of the "
          "complex leg, over the production; distances in A, angles in degrees")
    drifts = {name: drifts_of(run, ligand) for name, run in arms}
    for name, run in arms:
        print_arm(name, run, drifts[name])
    for name, _run in arms:
        if name + REVERSE in drifts and drifts[name] and drifts[name + REVERSE]:
            print_reverse(name, drifts[name], drifts[name + REVERSE])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
