"""The comparison of terminal flip moves over the edges of a set (plan of 2026-11-28, issue #27), as numbers without
a verdict: for every edge that was run without and with the moves its ddG in the record of the set, without the
moves and with them, each with its difference from experiment; then the root mean square and the mean absolute
difference from experiment over those edges and over all edges of the record, an edge that was not run keeping
the value of the record in all three columns. With ``--timing`` also the seconds of the sampling of the complex
leg of each pair (for the chat; times measured with the cuPotential plugin go to no tracked file). Reads only.

    scripts/in_docker.sh python spikes/m49_flip_edges_summary.py [--timing] RECORD_EDGES.csv EDGE=OFF_DIR,ON_DIR ...
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

KCAL = 4.184


def ddg_of(run_dir: Path, edge: str) -> tuple[float, float, float]:
    """(ddG, its standard error, seconds of the sampling of the complex leg) of an edge of a run."""
    legs = {leg: run_dir / "edges" / edge / "repeat_0" / leg for leg in ("complex", "solvent")}
    c, s = (json.loads((legs[leg] / "result.json").read_text()) for leg in ("complex", "solvent"))
    seconds = json.loads((legs["complex"] / "timing.json").read_text())["phases"].get("sampling", float("nan"))
    return ((c["delta_g"] - s["delta_g"]) / KCAL, math.hypot(c["delta_g_error"], s["delta_g_error"]) / KCAL,
            float(seconds))


def spread(differences: list[float]) -> str:
    rmse = math.sqrt(sum(d * d for d in differences) / len(differences))
    mue = sum(abs(d) for d in differences) / len(differences)
    return f"{rmse:.2f} / {mue:.2f}"


def main(*args: str) -> None:
    timing = "--timing" in args
    record_csv, *pairs = [a for a in args if a != "--timing"]
    with open(record_csv, newline="") as f:
        record = {row["edge"]: row for row in csv.DictReader(f)}
    runs = {}
    for pair in pairs:
        edge, dirs = pair.split("=")
        off, on = dirs.split(",")
        runs[edge] = (ddg_of(Path(off), edge), ddg_of(Path(on), edge))
    print("| edge | experiment | record | without the moves | with the moves | difference from experiment: record | "
          "without | with |" + (" sampling seconds of the complex leg, without / with |" if timing else ""))
    print("|---|---|---|---|---|---|---|---|" + ("---|" if timing else ""))
    columns: dict[str, list[float]] = {"record": [], "without": [], "with": []}
    run_only: dict[str, list[float]] = {"record": [], "without": [], "with": []}
    for edge, row in record.items():
        exp, rec = float(row["exp_ddg_kcal_mol"]), float(row["ddg_kcal_mol"])
        if edge not in runs:
            for values in columns.values():
                values.append(rec - exp)
            continue
        (off, off_se, off_s), (on, on_se, on_s) = runs[edge]
        for name, value in (("record", rec), ("without", off), ("with", on)):
            columns[name].append(value - exp)
            run_only[name].append(value - exp)
        print(f"| {edge} | {exp:+.2f} | {rec:+.2f} ± {float(row['standard_error']):.2f} | {off:+.2f} ± {off_se:.2f} | "
              f"{on:+.2f} ± {on_se:.2f} | {rec - exp:+.2f} | {off - exp:+.2f} | {on - exp:+.2f} |"
              + (f" {off_s:.0f} / {on_s:.0f} ({100 * (on_s / off_s - 1):+.1f} %) |" if timing else ""))
    missing = sorted(set(runs) - set(record))
    if missing:
        raise SystemExit(f"not edges of the record: {missing}")
    print("root mean square / mean absolute difference from experiment (kcal/mol), record | without | with:")
    print(f"  the {len(run_only['record'])} edges that were run: " + " | ".join(spread(run_only[k]) for k in run_only))
    print(f"  all {len(columns['record'])} edges of the record (the others as recorded): "
          + " | ".join(spread(columns[k]) for k in columns))
    closer = sum(abs(w) < abs(o) for o, w in zip(run_only["without"], run_only["with"]))
    print(f"  edges whose absolute difference is smaller with the moves than without: {closer} of "
          f"{len(run_only['with'])}")


if __name__ == "__main__":
    main(*sys.argv[1:])
