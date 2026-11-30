"""The record of the binding site of every lambda window (``sampling.record_every_window``) of the complex leg of
one ligand, in one or several run directories (the arms of a comparison). Reads the samples only.

Per lambda window, over the production: the mean and the standard deviation of the waters at the ligand and of
the heavy atoms of the pocket in its place. With two arms, per window also how the pocket differs between them:
the root mean square, over the C-alpha pairs, of the difference of the mean distances (nm), and the largest
difference, over the residues, of the share of a chi1 rotamer (three bins of 120 degrees). Numbers without a
verdict (plan of 2026-11-30, issue #26, item 2').

    scripts/in_docker.sh python spikes/m54_site_of_windows.py LIGAND [--repeat K] NAME=RUN_DIR [NAME=RUN_DIR]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def leg_record(run: Path, ligand: str, repeat: int) -> dict:
    """The record of one complex leg: its columns, its windows, and the rows of its production."""
    from cufep.alchemy.schedule import Schedule
    from cufep.sampling.storage import read_samples

    leg = run / ligand / f"repeat_{repeat}" / "complex"
    samples = read_samples(leg / "hrex")
    if "site" not in samples:
        raise SystemExit(f"{leg}: the samples hold no record of the site (sampling.record_every_window was off)")
    result = json.loads((leg / "result.json").read_text())
    first = int(result["n_equilibration_iterations"])
    return {"columns": json.loads((leg / "site_record.json").read_text())["columns"],
            "states": [state.to_dict() for state in Schedule.load(leg / "schedule.yaml").states],
            "site": np.asarray(samples["site"][first:], dtype=float)}


def rotamer_shares(angles: np.ndarray) -> np.ndarray:
    """The shares of the three chi1 rotamers (bins of 120 degrees from -180) of rows of angles (rad): windows x
    residues x 3."""
    bins = np.floor((np.degrees(angles) + 180.0) / 120.0).astype(int).clip(0, 2)
    return np.stack([(bins == k).mean(axis=0) for k in range(3)], axis=-1)


def main(argv: list[str]) -> int:
    repeat = 0
    if "--repeat" in argv:
        at = argv.index("--repeat")
        repeat = int(argv[at + 1])
        del argv[at:at + 2]
    ligand, arms = argv[0], [item.split("=", 1) for item in argv[1:]]
    records = {name: leg_record(Path(run), ligand, repeat) for name, run in arms}
    first = next(iter(records.values()))
    columns = first["columns"]
    ca = [i for i, c in enumerate(columns) if c.startswith("ca_nm ")]
    chi = [i for i, c in enumerate(columns) if c.startswith("chi1_rad ")]
    names = list(records)
    print(f"{ligand}, repeat {repeat}, complex leg: {len(first['states'])} lambda windows, {len(ca)} C-alpha "
          f"distances, {len(chi)} chi1 angles; rows of the production: "
          + ", ".join(f"{name} {records[name]['site'].shape[0]}" for name in names))
    head = "| window | restraints | electrostatics | sterics |"
    for name in names:
        head += f" waters ({name}) | pocket atoms ({name}) |"
    two = len(names) == 2 and records[names[0]]["columns"] == records[names[1]]["columns"] \
        and records[names[0]]["states"] == records[names[1]]["states"]
    if two:
        head += " C-alpha distances, rms difference of the means (nm) | chi1, largest difference of a rotamer share |"
    print(head)
    print("|" + "---|" * (head.count("|") - 1))
    shares = {name: rotamer_shares(records[name]["site"][:, :, chi]) if chi else None for name in names}
    for k, state in enumerate(first["states"]):
        row = (f"| {k} | {state['lambda_restraints']:g} | {state['lambda_electrostatics']:.3g} | "
               f"{state['lambda_sterics']:.3g} |")
        for name in names:
            site = records[name]["site"][:, k, :]
            row += (f" {site[:, 0].mean():.1f} ± {site[:, 0].std():.1f} | {site[:, 1].mean():.2f} ± "
                    f"{site[:, 1].std():.2f} |")
        if two:
            a, b = (records[name]["site"][:, k, :] for name in names)
            apart = float(np.sqrt(np.mean((a[:, ca].mean(axis=0) - b[:, ca].mean(axis=0)) ** 2))) if ca else 0.0
            turned = float(np.abs(shares[names[0]][k] - shares[names[1]][k]).max()) if chi else 0.0
            row += f" {apart:.3f} | {turned:.2f} |"
        print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
