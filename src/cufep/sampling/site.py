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

``sampling.record_torsions`` adds, in both legs, the torsion angle about every rotatable bond of the ligand
(:func:`torsion_spec`): with the state each replica was in, they tell where the ligand of a replica turned and
whether the turn reached the coupled window (:mod:`cufep.analysis.exchange_tracking`). They are columns of the
same record, after those of the site where a leg has both.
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
    pocket, nearest = [], {}
    for residue in topology.residues():
        own = [a.index for a in residue.atoms() if a.index in protein and a.element is not None
               and a.element.symbol != "H"]
        if not own:
            continue
        apart = positions[own][:, None, :] - positions[heavy][None, :, :]
        distance_squared = float((apart * apart).sum(axis=2).min())
        if distance_squared < POCKET_NM ** 2:
            pocket.append(residue)
            nearest[residue.index] = distance_squared ** 0.5

    def label(residue) -> str:
        return f"{residue.chain.id}:{residue.name}{residue.id}"

    protein_heavy = [a.index for r in pocket for a in r.atoms() if a.element is not None and a.element.symbol != "H"]
    ca = [(label(r), next(a.index for a in r.atoms() if a.name == "CA")) for r in pocket
          if any(a.name == "CA" for a in r.atoms())]
    pairs = [(ca[i][0], ca[j][0], ca[i][1], ca[j][1]) for i in range(len(ca)) for j in range(i + 1, len(ca))]
    chi1, distances = [], []
    for residue in pocket:
        named = {a.name: a.index for a in residue.atoms()}
        gamma = next((named[name] for name in GAMMA_ATOMS if name in named), None)
        if gamma is not None and all(name in named for name in ("N", "CA", "CB")):
            chi1.append((label(residue), [named["N"], named["CA"], named["CB"], gamma]))
            distances.append(nearest[residue.index])
    columns = ["waters", "protein_atoms", *[f"ca_nm {a}-{b}" for a, b, _i, _j in pairs],
               *[f"chi1_rad {name}" for name, _atoms in chi1]]
    return {"ligand": heavy, "waters": waters, "protein": protein_heavy,
            "ca_pairs": [[i, j] for _a, _b, i, j in pairs], "chi1": [quad for _name, quad in chi1],
            "columns": columns, "water_nm": WATER_NM, "protein_nm": PROTEIN_NM, "pocket_nm": POCKET_NM,
            "pocket": [label(r) for r in pocket], "chi1_nearest_ligand_nm": distances}


#: how a column of the record that is a torsion of the ligand begins
TORSION_COLUMN = "ligand_torsion_rad "


def torsion_spec(rdmol, ligand_atoms) -> dict:
    """What a worker needs to record the torsions of the ligand (``sampling.record_torsions``): for every
    rotatable bond j-k of the prepared ligand (:func:`cufep.alchemy.torsions.rotatable_axes`) the torsion
    i-j-k-l with i and l the heavy neighbours of j and k of lowest number, in the atoms of the System of the leg
    (``ligand_atoms``: the atoms of the ligand in the order of ``rdmol``); the names of the columns, which hold
    the atom numbers of the prepared ligand; and how many times each torsion turns into itself in a whole turn
    (:func:`cufep.alchemy.representative.torsion_symmetries`), for telling its wells apart."""
    from cufep.alchemy.representative import torsion_symmetries
    from cufep.alchemy.torsions import rotatable_axes

    def beside(atom: int, other: int) -> int:
        return min(n.GetIdx() for n in rdmol.GetAtomWithIdx(atom).GetNeighbors()
                   if n.GetIdx() != other and n.GetAtomicNum() > 1)

    torsions = [(beside(j, k), j, k, beside(k, j)) for j, k in rotatable_axes(rdmol)]
    atoms = [int(i) for i in ligand_atoms]
    return {"torsions": [[atoms[i] for i in quad] for quad in torsions],
            "torsion_ligand_atoms": [[int(i) for i in quad] for quad in torsions],
            "torsion_symmetry": [int(n) for n in torsion_symmetries(rdmol, torsions)],
            "columns": [TORSION_COLUMN + "-".join(str(i) for i in quad) for quad in torsions]}


def with_torsions(site: dict | None, torsions: dict) -> dict:
    """The record of a leg with the torsions of the ligand (:func:`torsion_spec`) after the numbers of its site
    (:func:`site_spec`; None: a leg that records the torsions alone)."""
    if site is None:
        return dict(torsions)
    return {**site, **{key: value for key, value in torsions.items() if key != "columns"},
            "columns": [*site["columns"], *torsions["columns"]]}


def torsions_in_cell(positions_nm, box_nm, quads) -> np.ndarray:
    """The torsion angles (rad) of the quadruples of atoms ``quads`` (the atoms i, j, k, l of every torsion, rows
    of ``positions_nm``) in one configuration with its cell (nm): the three bonds i-j, j-k and k-l are joined by
    the minimum image of the cell (:func:`cufep.alchemy.lrc.minimum_image`: the reduced triclinic cell of
    OpenMM; a bond is far shorter than half its smallest height), and the angle is taken of the bonds so joined,
    with the sign of the dihedral angle of the restraint (:mod:`cufep.alchemy.restraints`). Four atoms of which
    some are written in another periodic image than the others, and a molecule written a lattice vector away,
    give the angle of the molecule; atoms written whole give the angle of the atoms as written, to the last bit.

    The one function of every torsion angle of the record (issue #34): the running record of a leg
    (:func:`site_numbers`), the frames of its preliminary trajectory and a re-analysis of frames
    (:func:`cufep.analysis.exchange_tracking.torsion_angles`)."""
    from cufep.alchemy.lrc import minimum_image
    from cufep.alchemy.restraints import _dihedral_of_bonds

    quads = np.asarray(quads, dtype=int).reshape(-1, 4)
    if not len(quads):
        return np.zeros(0)
    x = np.asarray(positions_nm, dtype=float)[quads]                               # torsions x 4 x 3, as written
    # the three vectors of the dihedral angle: i - j, k - j and l - k
    apart = np.stack([x[:, 0] - x[:, 1], x[:, 2] - x[:, 1], x[:, 3] - x[:, 2]], axis=1)
    bonds = minimum_image(apart.reshape(-1, 3), np.asarray(box_nm, dtype=float)).reshape(-1, 3, 3)
    return _dihedral_of_bonds(bonds[:, 0], bonds[:, 1], bonds[:, 2])


def site_numbers(positions_nm, box_nm, spec: dict, off=None) -> np.ndarray:
    """The numbers of the site in one configuration (the positions of the whole System and its cell, nm), in the
    order of ``spec["columns"]``: the waters at the ligand, the heavy atoms of the pocket in its place, the
    C-alpha distances (nm) and the chi1 angles (rad) of the pocket, and the torsions of the ligand (rad) where
    the record has them. The two counts are taken across the periodic boundary (water diffuses through the
    cells; :func:`cufep.alchemy.lrc.minimum_image`); the chi1 angles and the torsions of the ligand are those of
    their bonds joined across it (:func:`torsions_in_cell`: in whatever image each atom is written); the
    C-alpha distances are of the atoms of the protein as they are written. ``off``: atoms that do not interact
    in this configuration (the ghost waters of grand canonical moves), which are not counted."""
    from cufep.alchemy.lrc import minimum_image

    x = np.asarray(positions_nm, dtype=float)
    box = np.asarray(box_nm, dtype=float)
    turned = torsions_in_cell(x, box, spec.get("torsions", ())).tolist()
    if "waters" not in spec:                                  # a record of the torsions alone
        return np.asarray(turned, dtype=np.float32)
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
    # the dihedral angle of the restraint (cufep.alchemy.restraints): one definition of the sign
    out += torsions_in_cell(x, box, spec["chi1"]).tolist()
    return np.asarray(out + turned, dtype=np.float32)
