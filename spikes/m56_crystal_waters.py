"""The protein of a benchmark set with the crystal waters of its original PDB entry near the ligand (hypothesis C
of the owner's order of 2026-12-01, issue #26: the hydration of the pocket of the bound state; the inputs of the
public benchmark hold no water). cuFEP keeps every water of the protein file it is given (it adds their hydrogens).

The entry's protein is superposed on the input protein by the C-alpha atoms of the residues both have with the same
number and name; its waters whose oxygen lies within CUTOFF (A) of a heavy atom of the ligand of the input (the SDF
record of LIGAND) are kept, except those within CLASH (A) of a heavy atom of the input protein or of that ligand.
Both numbers are cuFEP's own (5 A is the distance from a ligand within which crystal waters are commonly kept when a
structure is prepared; 2.2 A is closer than any hydrogen bond of a water oxygen). Writes OUT: the input protein with
every record as it is, the kept waters as residues HOH of a chain of their own inserted before its first CONECT,
MASTER or END record. Reads only otherwise.

    scripts/in_docker.sh python spikes/m56_crystal_waters.py ENTRY.pdb PROTEIN.pdb LIGANDS.sdf LIGAND OUT.pdb \
        [--cutoff 5.0] [--clash 2.2] [--chain A]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def atoms(path: Path) -> list[dict]:
    out = []
    for line in Path(path).read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")):
            out.append({"record": line[:6].strip(), "name": line[12:16].strip(), "res": line[17:20].strip(),
                        "chain": line[21], "seq": int(line[22:26]), "xyz": np.array([float(line[30:38]),
                                                                                    float(line[38:46]),
                                                                                    float(line[46:54])]),
                        "element": (line[76:78].strip() or line[12:16].strip()[0]).upper()})
    return out


def kabsch(moving: np.ndarray, onto: np.ndarray):
    a, b = moving.mean(axis=0), onto.mean(axis=0)
    u, _s, vt = np.linalg.svd((moving - a).T @ (onto - b))
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    return lambda x: (np.asarray(x) - a) @ r + b


def main() -> None:
    from rdkit import Chem

    ap = argparse.ArgumentParser()
    ap.add_argument("entry"), ap.add_argument("protein"), ap.add_argument("ligands"), ap.add_argument("ligand")
    ap.add_argument("out")
    ap.add_argument("--cutoff", type=float, default=5.0)
    ap.add_argument("--clash", type=float, default=2.2)
    ap.add_argument("--chain", default="A")
    args = ap.parse_args()

    entry, protein = atoms(Path(args.entry)), atoms(Path(args.protein))
    ca_entry = {(a["seq"], a["res"]): a["xyz"] for a in entry
                if a["record"] == "ATOM" and a["name"] == "CA" and a["chain"] == args.chain}
    ca_input = {(a["seq"], a["res"]): a["xyz"] for a in protein if a["record"] == "ATOM" and a["name"] == "CA"}
    common = sorted(set(ca_entry) & set(ca_input))
    if len(common) < 50:
        raise SystemExit(f"only {len(common)} C-alpha atoms in common: the residues do not match")
    moving, onto = np.array([ca_entry[k] for k in common]), np.array([ca_input[k] for k in common])
    move = kabsch(moving, onto)
    rmsd = float(np.sqrt(((move(moving) - onto) ** 2).sum(axis=1).mean()))

    mol = next(m for m in Chem.SDMolSupplier(args.ligands, removeHs=False) if m is not None
               and m.GetProp("_Name") == args.ligand)
    lig = np.array([list(mol.GetConformer().GetAtomPosition(a.GetIdx())) for a in mol.GetAtoms()
                    if a.GetAtomicNum() > 1])
    heavy_protein = np.array([a["xyz"] for a in protein if a["element"] != "H"])
    waters = [a for a in entry if a["res"] == "HOH" and a["element"] == "O"]
    kept, clashing = [], 0
    for w in waters:
        x = move(w["xyz"][None])[0]
        near = np.min(np.linalg.norm(lig - x, axis=1))
        if near > args.cutoff:
            continue
        if near < args.clash or np.min(np.linalg.norm(heavy_protein - x, axis=1)) < args.clash:
            clashing += 1
            continue
        kept.append(x)
    # the input as it is, every record (the CONECT records name the bonds of capping groups), with the waters and a
    # TER inserted before the first CONECT, MASTER or END
    lines = Path(args.protein).read_text().splitlines()
    at = next((k for k, line in enumerate(lines) if line.startswith(("CONECT", "MASTER", "END"))), len(lines))
    water_lines = [f"HETATM{(90000 + i) % 100000:5d}  O   HOH W{i:4d}    {x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}  1.00  0.00"
                   "           O" for i, x in enumerate(kept, start=1)]
    lines = lines[:at] + water_lines + (["TER"] if water_lines else []) + lines[at:]
    if not any(line.startswith("END") for line in lines):
        lines.append("END")
    Path(args.out).write_text("\n".join(lines) + "\n")
    print(f"{args.ligand}: {len(common)} C-alpha atoms superposed (RMSD {rmsd:.2f} A); {len(waters)} crystal waters, "
          f"{len(kept) + clashing} within {args.cutoff:g} A of the ligand, {clashing} of them within {args.clash:g} A "
          f"of a heavy atom of the input and left out; {len(kept)} kept -> {args.out}")


if __name__ == "__main__":
    main()
