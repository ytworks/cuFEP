"""One ligand in several run directories (the arms of a comparison), repeat by repeat: what the verification runs
of the plan of 2026-11-30 (issue #26) report. Reads the results of the runs only; kcal/mol.

Per repeat: the binding free energy and its legs, the stages of the complex leg, its two halves and its blocks,
the lowest overlap and the fewest independent samples of a window of the complex leg, its round trips, the RMSD of
the ligand from the input pose, and how the windows of the complex leg were started (with the energy of the
restraint in the configuration they were started from, where the record has it). Per arm: the mean and the
standard deviation over the repeats (n - 1). Numbers without a verdict.

    scripts/in_docker.sh python spikes/m53_arms_of_a_ligand.py LIGAND [--exp KCAL] NAME=RUN_DIR [NAME=RUN_DIR ...]
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

KCAL = 4.184
#: the terms of a repeat whose complex leg was run with the receptor confined (receptor_reorganization)
RECEPTOR = ("dg_bind_confined", "c_apo", "c_apo_error", "c_holo", "c_holo_error")


def number(value, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def repeats_of(run: Path, ligand: str) -> list[dict]:
    """What is reported of every repeat of ``ligand`` in ``run`` that has both of its legs."""
    summary = json.loads((run / ligand / "result.json").read_text())
    rows = []
    for entry in summary.get("repeats") or []:
        k = int(entry["repeat"])
        leg = json.loads((run / ligand / f"repeat_{k}" / "complex" / "result.json").read_text())
        a = leg["analysis"]
        begun = leg.get("start_from") or {}
        rows.append({
            "repeat": k, "dg_bind": entry.get("dg_bind"), "error": entry.get("error"),
            "complex": entry.get("dg_complex"), "solvent": entry.get("dg_solvent"),
            "release": entry.get("restraint_release"),
            **{key: entry.get(key) for key in RECEPTOR if key in entry},
            **{f"stage_{name}": value for name, value in
                                                         (entry.get("stage_complex") or {}).items()},
            "first_half": a["first_half"][0] / KCAL if a.get("first_half") else None,
            "second_half": a["second_half"][0] / KCAL if a.get("second_half") else None,
            "blocks": [block[2] / KCAL for block in a.get("blocks") or []],
            "min_overlap": a.get("min_overlap"),
            "fewest_samples": min(a["window_effective_samples"]) if a.get("window_effective_samples") else None,
            "round_trips": a.get("round_trips"), "windows": leg.get("n_states"),
            "rmsd": leg.get("ligand_rmsd_from_input_A"),
            "anchor": ((leg.get("restraint_choice") or {}).get("interaction") or {}).get("residue"),
            "start": leg.get("start_configurations"),
            "start_energy": begun["restraint_energy_kJ_per_mol"] / KCAL
            if "restraint_energy_kJ_per_mol" in begun else None})
    return rows


def main(argv: list[str]) -> int:
    exp = None
    if "--exp" in argv:
        at = argv.index("--exp")
        exp = float(argv[at + 1])
        del argv[at:at + 2]
    ligand, arms = argv[0], [item.split("=", 1) for item in argv[1:]]
    print(f"{ligand}" + ("" if exp is None else f" (experiment {exp:.2f})") + ", kcal/mol")
    for name, run in arms:
        rows = repeats_of(Path(run), ligand)
        print(f"\n## {name}: {run} ({len(rows)} repeat(s))")
        if rows:
            print("start of the complex windows: " + "; ".join(sorted({str(row["start"]) for row in rows})))
        print("| repeat | dG bind | error | vs exp | complex | solvent | restrain | discharge | vanish | first half | "
              "second half | blocks of the complex leg | lowest overlap | fewest samples | round trips | windows | "
              "ligand RMSD (A) | anchor | restraint energy at the start |")
        print("|" + "---|" * 19)
        for row in rows:
            print("| " + " | ".join([
                str(row["repeat"]), number(row["dg_bind"]), number(row["error"]),
                number(None if exp is None or row["dg_bind"] is None else row["dg_bind"] - exp),
                number(row["complex"]), number(row["solvent"]), number(row.get("stage_restrain")),
                number(row.get("stage_discharge")), number(row.get("stage_vanish")), number(row["first_half"]),
                number(row["second_half"]), " ".join(number(v) for v in row["blocks"]),
                number(row["min_overlap"], 3), number(row["fewest_samples"], 0), str(row["round_trips"]),
                str(row["windows"]), number(row["rmsd"]), str(row["anchor"]), number(row["start_energy"])]) + " |")
        for key, label in (("dg_bind", "dG bind"), ("complex", "complex leg"), ("stage_restrain", "restrain stage"),
                           ("stage_discharge", "discharge stage"), ("stage_vanish", "vanish stage")):
            values = [row[key] for row in rows if row.get(key) is not None]
            if len(values) > 1:
                print(f"{label}: mean {statistics.mean(values):.2f}, standard deviation {statistics.stdev(values):.2f}"
                      f", range {max(values) - min(values):.2f} ({len(values)} repeats)")
        if any("c_apo" in row for row in rows):
            print("with the receptor confined (dG bind = confined + C_apo - C_holo), per repeat: " + "; ".join(
                f"confined {number(row.get('dg_bind_confined'))}, C_apo {number(row.get('c_apo'))} +- "
                f"{number(row.get('c_apo_error'))}, C_holo {number(row.get('c_holo'))} +- "
                f"{number(row.get('c_holo_error'))}" for row in rows))
            for key, label in (("dg_bind_confined", "dG bind of the confined receptor"),
                               ("c_apo", "C_apo"), ("c_holo", "C_holo")):
                values = [row[key] for row in rows if row.get(key) is not None]
                if len(values) > 1:
                    print(f"{label}: mean {statistics.mean(values):.2f}, standard deviation "
                          f"{statistics.stdev(values):.2f} ({len(values)} repeats)")
        halves = [row["second_half"] - row["first_half"] for row in rows
                  if row["first_half"] is not None and row["second_half"] is not None]
        if halves:
            print("second half minus first half of the complex leg: " + ", ".join(f"{v:+.2f}" for v in halves))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
