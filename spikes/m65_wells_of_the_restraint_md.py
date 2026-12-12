"""Which rotatable bonds of a ligand show a second well in the unrestrained MD of its bound state (plan of
2026-12-12, issue #34: the control that starts from the other bound conformation, ``lambda_schedule.start_well``).
Reads only.

    scripts/in_docker.sh python spikes/m65_wells_of_the_restraint_md.py RUN_DIR LIGAND [--json FILE]

RUN_DIR is the directory of a run whose complex legs have the MD for their restraint
(``restraints.selection: interactions``). For every repeat and every rotatable bond of the ligand (the bonds a leg
records with ``sampling.record_torsions``) it prints what the frames of that MD after their discarded part show,
all trajectories of the leg together (:func:`cufep.workflow.wells_of_restraint_md`): the wells of the torsion about
the bond (centres and borders, degrees on the circle of the torsion), the number of frames, the frames in each well
in all and by trajectory with their shares, and the representative frame of each well. Then, per repeat, the bonds
with more than one well, as ``lambda_schedule.start_well`` names them. Numbers without a verdict: for a ligand
without a second well they are what there is to record of it (the bond, the number of frames, one well).
``--json`` writes the same numbers to a file.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from cufep.workflow import ligand_dir_name, load_prepared, wells_of_restraint_md


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("ligand")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    from openff.toolkit import Molecule

    interactions = yaml.safe_load((args.run / "resolved_config.yaml").read_text())["restraints"]["interactions"]
    n, discard_ns = int(interactions["trajectories"]), float(interactions["discard_ns"])
    lig_dir = args.run / ligand_dir_name(args.ligand)
    rdmol = Molecule.from_json((lig_dir / "prep" / "ligand.json").read_text()).to_rdkit()
    ligand = load_prepared(lig_dir / "prep", "complex")["ligand"]
    print(f"# {args.ligand}: the MD for the restraint of the complex legs of {args.run} ({n} trajectories per leg, "
          f"their frames after {discard_ns:g} ns)")
    numbers, second = {}, {}
    for repeat in sorted(lig_dir.glob("repeat_*"), key=lambda path: int(path.name.split("_")[1])):
        leg_dir = repeat / "complex"
        if not all((leg_dir / "restraint_md" / f"trajectory_{k}.npz").exists() for k in range(n)):
            print(f"{repeat.name}: the complex leg does not have the {n} trajectories")
            continue
        bonds = wells_of_restraint_md(leg_dir, rdmol, ligand, n, discard_ns)
        numbers[repeat.name] = bonds
        print(f"{repeat.name}: {len(bonds)} rotatable bonds")
        for bond in bonds:
            wells = range(bond["wells"])
            print(f"  bond {bond['axis'][0]}-{bond['axis'][1]} (torsion {'-'.join(map(str, bond['ligand_atoms']))}, "
                  f"circle of {bond['period_deg']:g} deg), {bond['frames']} frames: {bond['wells']} well(s) at "
                  + ", ".join(f"{c:.0f}" for c in bond["wells_deg"]) + " deg"
                  + ("; borders at " + ", ".join(f"{b:.0f}" for b in bond["borders_deg"]) if bond["borders_deg"]
                     else "")
                  + "; frames " + "/".join(map(str, bond["frames_in_wells"]))
                  + " (shares " + "/".join(f"{s:.3f}" for s in bond["shares"]) + ")"
                  + "; by trajectory " + ", ".join("/".join(map(str, row))
                                                   for row in bond["frames_in_wells_by_trajectory"])
                  + "; representative frames: "
                  + ", ".join(f"MD {bond['representative_frames'][w]['trajectory']} at "
                              f"{bond['representative_frames'][w]['frame_time_ps']:g} ps "
                              f"({bond['representative_frames'][w]['angle_deg']:.0f} deg)" for w in wells))
        second[repeat.name] = [bond for bond in bonds if bond["wells"] > 1]
    print("bonds with more than one well (lambda_schedule.start_well: {axis: [j, k], angle_deg: the centre of a "
          "well}):")
    for name, bonds in second.items():
        print(f"  {name}: " + ("; ".join(f"axis [{b['axis'][0]}, {b['axis'][1]}], wells at "
                                         + ", ".join(f"{c:.0f}" for c in b["wells_deg"]) + " deg" for b in bonds)
                               or "none"))
    if args.json is not None:
        args.json.write_text(json.dumps({"run": str(args.run), "ligand": args.ligand, "trajectories": n,
                                         "discard_ns": discard_ns, "repeats": numbers}, indent=1) + "\n")


if __name__ == "__main__":
    main()
