"""The table of issue #34, step 5A, for one ligand: every path with its start from the decoupled end beside it.

    scripts/in_docker.sh python spikes/m69_start_dependence.py LIGAND EXPERIMENT NAME=RUN_DIR[,REVERSE_RUN_DIR] ...

Per path (NAME): the binding free energy of its repeats (mean, standard deviation, number of repeats that have one),
its difference from experiment, the same for the run started from the decoupled end, the difference between the two
starts with its standard error (from the two standard deviations and numbers of repeats), the lowest overlap of
neighbouring windows and the fewest independent samples of a window among the legs of the path. kcal/mol. Reads the
summaries only. Numbers without a verdict: issue #34 names what is compared (the overlap against 0.03, the difference
between the starts, the spread between repeats), and the choice is made from this table by its rule.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path


def row_of(run: Path, ligand: str) -> dict | None:
    f = run / "summary.json"
    if not f.exists():
        return None
    rows = [r for r in json.loads(f.read_text()) if r.get("ligand") == ligand]
    if not rows:
        return None
    r = rows[0]
    values = [x["dg_bind"] for x in r.get("repeats", []) if x.get("dg_bind") is not None]
    n = len(values)
    mean = sum(values) / n if n else None
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else None
    few = None
    for leg_file in sorted(run.glob(f"{ligand}/repeat_*/*/result.json")):
        quality = json.loads(leg_file.read_text()).get("quality", {})
        fewest = quality.get("samples", {}).get("fewest")
        if fewest is not None:
            few = fewest if few is None else min(few, fewest)
    return {"values": values, "n": n, "mean": mean, "sd": sd, "overlap": r.get("min_overlap"), "few": few,
            "failed": r.get("failed_legs") or []}


def cell(x, digits: int = 2, sign: bool = False) -> str:
    return "n/a" if x is None else f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"


def main() -> None:
    ligand, experiment = sys.argv[1], float(sys.argv[2])
    print(f"# {ligand}: paths and their start from the decoupled end (kcal/mol; experiment {experiment:.2f})\n")
    print("| path | mean | sd | n | from experiment |")
    print("|---|---|---|---|---|")
    table = []
    for item in sys.argv[3:]:
        name, runs = item.split("=", 1)
        normal, _, reverse = runs.partition(",")
        a = row_of(Path(normal), ligand)
        b = row_of(Path(reverse), ligand) if reverse else None
        table.append((name, a, b))
        if a is not None:
            print(f"| {name} | {cell(a['mean'])} | {cell(a['sd'])} | {a['n']} | "
                  f"{cell(None if a['mean'] is None else a['mean'] - experiment, sign=True)} |")
    print("\n| path | reverse start | sd | n | reverse - normal | standard error |")
    print("|---|---|---|---|---|---|")
    for name, a, b in table:
        if a is None or b is None or a["mean"] is None or b["mean"] is None:
            print(f"| {name} | n/a | n/a | 0 | n/a | n/a |")
            continue
        error = None
        if a["sd"] is not None and b["sd"] is not None:
            error = math.sqrt(a["sd"] ** 2 / a["n"] + b["sd"] ** 2 / b["n"])
        print(f"| {name} | {cell(b['mean'])} | {cell(b['sd'])} | {b['n']} | {cell(b['mean'] - a['mean'], sign=True)} | "
              f"{cell(error)} |")
    print("\n| path | lowest overlap | fewest samples | failed legs |")
    print("|---|---|---|---|")
    for name, a, b in table:
        for label, r in ((name, a), (name + ", reverse start", b)):
            if r is not None:
                print(f"| {label} | {cell(r['overlap'], 3)} | {cell(r['few'], 0)} | {len(r['failed'])} |")


if __name__ == "__main__":
    main()
