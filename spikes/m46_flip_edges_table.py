"""One row per run of the comparison of terminal flip moves on an edge (plan of 2026-11-28, issue #27), as a table of
numbers without a verdict: the free energy of each leg, the ddG and its difference from experiment, the share of the
stored frames at lambda 0 in which the terminal group has the orientation of the input structure (complex and
solvent leg), the moves accepted of those attempted at lambda 0 and lambda 1 of the complex leg, the lowest overlap
and the fewest independent samples. With ``--timing`` also the seconds of the sampling of each leg (for the chat;
times measured with the cuPotential plugin go to no tracked file). Reads only.

    scripts/in_docker.sh python spikes/m46_flip_edges_table.py [--timing] RUN_DIR [RUN_DIR ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
KCAL = 4.184


def main(*args: str) -> None:
    from m41_terminal_group_orientations import orientations

    timing = "--timing" in args
    print("| run | complex dG | solvent dG | ddG | experiment | difference | input orientation, complex / solvent (%) "
          "| flips accepted at lambda 0, 1 (complex) | lowest overlap | fewest independent samples |"
          + (" sampling seconds, complex / solvent |" if timing else ""))
    print("|---|---|---|---|---|---|---|---|---|---|" + ("---|" if timing else ""))
    for run_dir in (Path(a) for a in args if a != "--timing"):
        share = {(r["edge"], r["leg"]): r for r in orientations(str(run_dir), log=lambda *line, **how: None)}
        header, *rows = [line.split(",") for line in (run_dir / "edges.csv").read_text().splitlines()]
        for row in rows:
            d = dict(zip(header, row))
            edge = d["edge"]
            legs = {leg: json.loads((run_dir / "edges" / edge / "repeat_0" / leg / "result.json").read_text())
                    for leg in ("complex", "solvent")}
            c, s = legs["complex"], legs["solvent"]
            ddg = (c["delta_g"] - s["delta_g"]) / KCAL
            err = (c["delta_g_error"] ** 2 + s["delta_g_error"] ** 2) ** 0.5 / KCAL
            exp = float(d["exp_ddg_kcal_mol"])
            flips = c.get("terminal_flip")
            orient = " / ".join(f"{100 * share[edge, leg]['fraction_input_orientation']:.1f}" if (edge, leg) in share
                                else "-" for leg in ("complex", "solvent"))
            moves = "-"
            if flips:
                done, tried = flips["accepted"], flips["attempted"]
                moves = f"{done[0]}/{tried[0]}, {done[-1]}/{tried[-1]}"
            ac, as_ = c["analysis"], s["analysis"]
            line = (f"| {run_dir} {edge} | {c['delta_g'] / KCAL:+.2f} ± {c['delta_g_error'] / KCAL:.2f} | "
                    f"{s['delta_g'] / KCAL:+.2f} ± {s['delta_g_error'] / KCAL:.2f} | {ddg:+.2f} ± {err:.2f} | "
                    f"{exp:+.2f} | {ddg - exp:+.2f} | {orient} | {moves} | "
                    f"{ac['min_overlap']:.3f} / {as_['min_overlap']:.3f} | "
                    f"{ac['effective_samples_per_state']:.0f} / {as_['effective_samples_per_state']:.0f} |")
            if timing:
                seconds = [json.loads((run_dir / "edges" / edge / "repeat_0" / leg / "timing.json").read_text())
                           ["phases"].get("sampling") for leg in ("complex", "solvent")]
                line += f" {seconds[0]:.0f} / {seconds[1]:.0f} |"
            print(line, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
