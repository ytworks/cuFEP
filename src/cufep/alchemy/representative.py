"""The representative frame of an MD of the complex: the start of the alchemical legs of Chen et al. (J. Chem.
Inf. Model. 2023, 63, 3171; ChemRxiv 2022-2t0dq-v3, "Simulation details"):

    "After the MD relaxation and the selection of atoms for the cross-link restraints, a representative structure
    from the MD trajectory was used as the input for the following FEP simulations. To select the representative
    structure, the mean value of each rotatable bond in the ligand sampled during the MD trajectory was calculated,
    and the representative structure had the ligand torsions closest to the corresponding mean values."
    "For the solvent leg FEP, the ligand was extracted from the representative structure selected above and then
    solvated ..."

The paper does not say which bonds are rotatable, which atoms define the torsion of a bond, how a mean of angles is
taken, or how "closest" is measured over several torsions. cuFEP's choices: the rotatable bonds of RDKit
(``Lipinski.RotatableBondSmarts``: single, not in a ring, between atoms of more than one bond, not an amide C-N,
not next to a triple bond); the torsion of a bond j-k through the heavy neighbour of j and of k with the lowest
index (a bond with no heavy atom beyond one end, a methyl or a hydroxyl, has no torsion of heavy atoms and is left
out); the circular mean of each torsion; the frame with the least sum of the squared differences from the means,
each wrapped to [-180, 180) degrees, the first of equal ones; without any torsion, the last frame.
"""
from __future__ import annotations

import numpy as np

__all__ = ["rotatable_torsions", "torsion_angles", "representative_frame"]


def rotatable_torsions(rdmol) -> list[tuple[int, int, int, int]]:
    """The torsions (i, j, k, l) of heavy atoms, by the index of the atoms of ``rdmol``, of its rotatable bonds."""
    from rdkit.Chem import Lipinski

    out = []
    for j, k in rdmol.GetSubstructMatches(Lipinski.RotatableBondSmarts):
        a, b = rdmol.GetAtomWithIdx(j), rdmol.GetAtomWithIdx(k)
        before = sorted(n.GetIdx() for n in a.GetNeighbors() if n.GetIdx() != k and n.GetAtomicNum() > 1)
        after = sorted(n.GetIdx() for n in b.GetNeighbors() if n.GetIdx() != j and n.GetAtomicNum() > 1)
        if before and after:
            out.append((before[0], j, k, after[0]))
    return sorted(set(out), key=lambda t: (t[1], t[2]))


def torsion_angles(positions: np.ndarray, torsions: list[tuple[int, int, int, int]]) -> np.ndarray:
    """The torsion angles (radians, IUPAC sign) of ``torsions`` in every frame of ``positions`` (frames, atoms, 3):
    shape (frames, torsions)."""
    p = np.asarray(positions, dtype=float)
    if not torsions:
        return np.zeros((p.shape[0], 0))
    t = np.asarray(torsions, dtype=int)
    b0, b1, b2 = p[:, t[:, 0]] - p[:, t[:, 1]], p[:, t[:, 2]] - p[:, t[:, 1]], p[:, t[:, 3]] - p[:, t[:, 2]]
    b1 = b1 / np.linalg.norm(b1, axis=-1, keepdims=True)
    v = b0 - np.einsum("ftd,ftd->ft", b0, b1)[..., None] * b1        # the two bonds without their part along b1
    w = b2 - np.einsum("ftd,ftd->ft", b2, b1)[..., None] * b1
    return np.arctan2(np.einsum("ftd,ftd->ft", np.cross(b1, v), w), np.einsum("ftd,ftd->ft", v, w))


def representative_frame(ligand_positions: np.ndarray, torsions: list[tuple[int, int, int, int]]) -> dict:
    """The representative frame of the frames of a ligand (``ligand_positions``, frames x atoms of the ligand x 3,
    the atoms in the order of ``torsions``): ``index``, the circular ``means`` of the torsions and the ``angles`` of
    that frame (degrees), and its ``distance_deg`` (root of the mean squared difference from the means)."""
    angles = torsion_angles(ligand_positions, torsions)
    n = angles.shape[0]
    if n == 0:
        raise ValueError("no frame to choose from")
    if not torsions:
        return {"index": n - 1, "torsions": 0, "means": [], "angles": [], "distance_deg": 0.0}
    means = np.arctan2(np.sin(angles).mean(axis=0), np.cos(angles).mean(axis=0))
    diff = (angles - means + np.pi) % (2 * np.pi) - np.pi
    score = (diff ** 2).sum(axis=1)
    index = int(np.argmin(score))
    return {"index": index, "torsions": len(torsions), "means": np.degrees(means).round(2).tolist(),
            "angles": np.degrees(angles[index]).round(2).tolist(),
            "distance_deg": float(np.degrees(np.sqrt(score[index] / len(torsions))))}
