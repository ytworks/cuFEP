"""Numbers of the binding site, recorded for every lambda window of a complex leg (``sampling.record_every_window``).

The production of a leg stores the solute of the coupled window alone, so nothing tells how the site looks in the
windows in which the ligand has vanished. With the setting every replica records, in every iteration and in the
state it is simulated in, a few numbers of its configuration, and the samples hold them by lambda window:

* the water molecules within ``WATER_NM`` of a heavy atom of the ligand (by their oxygen), and the heavy atoms of
  the pocket within ``PROTEIN_NM`` of one: what fills the place of the ligand where it does not interact;
* the distances between the C-alpha atoms of the residues of the pocket, and their chi1 angles: the conformation
  of the pocket.

The residues of the pocket are those with a heavy atom within ``POCKET_NM`` of a heavy atom of the ligand in the
prepared structure. The three distances are cuFEP's own: they are those of the measurements of the plan of
2026-11-22 (``spikes/m21``, ``spikes/m22``). The numbers are diagnostics without a verdict; nothing of the free
energy reads them, and they are not among the conditions of the samples.
"""
from __future__ import annotations

import numpy as np

#: a water molecule is at the ligand if its oxygen is within this of a heavy atom of the ligand (nm)
WATER_NM = 0.35
#: a heavy atom of the pocket is in the place of the ligand if it is within this of a heavy atom of the ligand (nm)
PROTEIN_NM = 0.20
#: the residues of the pocket: a heavy atom within this of a heavy atom of the ligand in the prepared structure (nm)
POCKET_NM = 0.8
#: the fourth atom of chi1, by the name of the first one a residue has
GAMMA_ATOMS = ("CG", "CG1", "OG", "OG1", "SG")


def site_spec(topology, positions_nm, ligand_atoms, protein_atoms) -> dict:
    """What a worker needs to record the numbers of the site, from the prepared complex (its OpenMM topology,
    its positions in nm, the atoms of the ligand and of the protein, as :func:`cufep.workflow.load_prepared`
    gives them): lists of atom numbers of the System and the names of the columns (:func:`site_numbers`). Plain
    lists and strings, so that it travels to the workers and into ``site_record.json`` as it is."""
    positions = np.asarray(positions_nm, dtype=float)
    ligand, protein = {int(i) for i in ligand_atoms}, {int(i) for i in protein_atoms}
    atoms = list(topology.atoms())
    heavy = [a.index for a in atoms if a.index in ligand and a.element is not None and a.element.symbol != "H"]
    # the water of a prepared system is HOH (cufep.prep)
    waters = [a.index for a in atoms if a.residue.name == "HOH" and a.element is not None
              and a.element.symbol == "O"]
    pocket = []
    for residue in topology.residues():
        own = [a.index for a in residue.atoms() if a.index in protein and a.element is not None
               and a.element.symbol != "H"]
        if not own:
            continue
        apart = positions[own][:, None, :] - positions[heavy][None, :, :]
        if float((apart * apart).sum(axis=2).min()) < POCKET_NM ** 2:
            pocket.append(residue)

    def label(residue) -> str:
        return f"{residue.chain.id}:{residue.name}{residue.id}"

    protein_heavy = [a.index for r in pocket for a in r.atoms() if a.element is not None and a.element.symbol != "H"]
    ca = [(label(r), next(a.index for a in r.atoms() if a.name == "CA")) for r in pocket
          if any(a.name == "CA" for a in r.atoms())]
    pairs = [(ca[i][0], ca[j][0], ca[i][1], ca[j][1]) for i in range(len(ca)) for j in range(i + 1, len(ca))]
    chi1 = []
    for residue in pocket:
        named = {a.name: a.index for a in residue.atoms()}
        gamma = next((named[name] for name in GAMMA_ATOMS if name in named), None)
        if gamma is not None and all(name in named for name in ("N", "CA", "CB")):
            chi1.append((label(residue), [named["N"], named["CA"], named["CB"], gamma]))
    columns = ["waters", "protein_atoms", *[f"ca_nm {a}-{b}" for a, b, _i, _j in pairs],
               *[f"chi1_rad {name}" for name, _atoms in chi1]]
    return {"ligand": heavy, "waters": waters, "protein": protein_heavy,
            "ca_pairs": [[i, j] for _a, _b, i, j in pairs], "chi1": [quad for _name, quad in chi1],
            "columns": columns, "water_nm": WATER_NM, "protein_nm": PROTEIN_NM, "pocket_nm": POCKET_NM,
            "pocket": [label(r) for r in pocket]}


def site_numbers(positions_nm, box_nm, spec: dict, off=None) -> np.ndarray:
    """The numbers of the site in one configuration (the positions of the whole System and its cell, nm), in the
    order of ``spec["columns"]``: the waters at the ligand, the heavy atoms of the pocket in its place, the
    C-alpha distances (nm) and the chi1 angles (rad) of the pocket. The two counts are taken across the periodic
    boundary (water diffuses through the cells; :func:`cufep.alchemy.lrc.minimum_image`); the distances and
    angles are of atoms of the protein as they are written. ``off``: atoms that do not interact in this
    configuration (the ghost waters of grand canonical moves), which are not counted."""
    from cufep.alchemy.lrc import minimum_image

    x = np.asarray(positions_nm, dtype=float)
    box = np.asarray(box_nm, dtype=float)
    ligand = x[spec["ligand"]]
    centre = ligand.mean(axis=0)
    around = minimum_image(ligand - centre, box)
    reach = float(np.sqrt((around * around).sum(axis=1).max()))

    def within(candidates, cutoff: float) -> int:
        candidates = np.asarray(candidates, dtype=int)
        if off is not None and len(candidates):
            candidates = candidates[~np.isin(candidates, np.asarray(off, dtype=int))]
        if not len(candidates):
            return 0
        apart = minimum_image(x[candidates] - centre, box)
        near = apart[(apart * apart).sum(axis=1) < (reach + cutoff) ** 2]
        if not len(near):
            return 0
        d2 = ((near[:, None, :] - around[None, :, :]) ** 2).sum(axis=2)
        return int((d2.min(axis=1) < cutoff ** 2).sum())

    out = [float(within(spec["waters"], spec["water_nm"])), float(within(spec["protein"], spec["protein_nm"]))]
    pairs = np.asarray(spec["ca_pairs"], dtype=int).reshape(-1, 2)
    if len(pairs):
        out += np.linalg.norm(x[pairs[:, 0]] - x[pairs[:, 1]], axis=1).tolist()
    quads = np.asarray(spec["chi1"], dtype=int).reshape(-1, 4)
    if len(quads):
        # the dihedral angle of the restraint (cufep.alchemy.restraints): one definition of the sign
        from cufep.alchemy.restraints import _dihedral

        out += _dihedral(x[quads[:, 0]], x[quads[:, 1]], x[quads[:, 2]], x[quads[:, 3]]).tolist()
    return np.asarray(out, dtype=np.float32)
