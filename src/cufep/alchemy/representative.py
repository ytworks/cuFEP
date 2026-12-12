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
each wrapped to [-180, 180) degrees, the first of equal ones; without any torsion, the last frame. An end of a bond
whose other neighbours (hydrogens counted) are all of one class of graph symmetry, n of them, turns into itself every
360/n degrees (the ring of a phenyl: 2; a CF3 or a tert-butyl: 3): a torsion is then taken modulo 360/m, m the least
common multiple of its two ends, as the mean of m times the angle (review of 1c2ce58: without it the frames of a ring
flipped by 180 degrees averaged to a perpendicular ring, and the rarest frame was chosen).

The frame of one well (issue #34, the control that starts from the other bound conformation;
``lambda_schedule.start_well``): where the MD shows two wells of the torsion about one rotatable bond, the frames of
one of them are a conformation of their own, and the representative frame of that well is the frame the same rule
chooses among them alone (the means are those of the frames of the well). cuFEP's own: the issue asks for a
representative frame of each well and gives no rule. The wells are those of
:func:`cufep.analysis.exchange_tracking.find_wells`; a frame is of the well between whose borders its angle lies
(:func:`frames_in_wells`).
"""
from __future__ import annotations

import numpy as np

__all__ = ["rotatable_torsions", "torsion_symmetries", "torsion_angles", "representative_frame", "frames_in_wells",
           "wells_of_frames", "representative_frame_among"]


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


def torsion_symmetries(rdmol, torsions: list[tuple[int, int, int, int]]) -> list[int]:
    """For every torsion (i, j, k, l) the number of times it turns into itself in a whole turn: the least common
    multiple of the symmetry of the two ends (an end j: the neighbours of j other than k, hydrogens counted, all of
    one class of graph symmetry, ``CanonicalRankAtoms`` without breaking ties; 1 otherwise)."""
    from math import lcm

    from rdkit import Chem

    ranks = list(Chem.CanonicalRankAtoms(rdmol, breakTies=False))

    def end(a: int, other: int) -> int:
        beyond = [n.GetIdx() for n in rdmol.GetAtomWithIdx(a).GetNeighbors() if n.GetIdx() != other]
        return len(beyond) if len(beyond) > 1 and len({ranks[n] for n in beyond}) == 1 else 1

    return [lcm(end(j, k), end(k, j)) for _i, j, k, _l in torsions]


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


def representative_frame(ligand_positions: np.ndarray, torsions: list[tuple[int, int, int, int]],
                         symmetries: list[int] | None = None) -> dict:
    """The representative frame of the frames of a ligand (``ligand_positions``, frames x atoms of the ligand x 3,
    the atoms in the order of ``torsions``): ``index``, the circular ``means`` of the torsions and the ``angles`` of
    that frame (degrees), and its ``distance_deg`` (root of the mean squared difference from the means). A torsion
    with ``symmetries`` m is compared modulo 360/m (:func:`torsion_symmetries`)."""
    m = np.ones(len(torsions)) if symmetries is None else np.asarray(symmetries, dtype=float)
    angles = torsion_angles(ligand_positions, torsions) * m
    n = angles.shape[0]
    if n == 0:
        raise ValueError("no frame to choose from")
    if not torsions:
        return {"index": n - 1, "torsions": 0, "means": [], "angles": [], "distance_deg": 0.0}
    means = np.arctan2(np.sin(angles).mean(axis=0), np.cos(angles).mean(axis=0))
    diff = ((angles - means + np.pi) % (2 * np.pi) - np.pi) / m          # back to degrees of the torsion
    score = (diff ** 2).sum(axis=1)
    index = int(np.argmin(score))
    return {"index": index, "torsions": len(torsions), "means": np.degrees(means / m).round(2).tolist(),
            "angles": np.degrees(angles[index] / m).round(2).tolist(), "symmetries": [int(x) for x in m],
            "distance_deg": float(np.degrees(np.sqrt(score[index] / len(torsions))))}


def frames_in_wells(angles, wells: dict) -> np.ndarray:
    """The well of every angle (rad) of frames that are no single trajectory (the frames of several MD together, or
    of another MD than the wells were made from): the well between whose borders the angle lies, the index of
    ``wells["centres"]`` (:func:`cufep.analysis.exchange_tracking.find_wells`). All zero for a torsion with one
    well, -1 for one with none."""
    from cufep.analysis.exchange_tracking import wells_of_angles

    # (one time step of many trajectories: the rule of that function without its memory of the step before)
    return wells_of_angles(np.asarray(angles, dtype=float).ravel()[None, :], wells)[0]


def wells_of_frames(angles, symmetry: int = 1) -> dict:
    """What the frames of an MD show of one torsion (``angles``, rad; ``symmetry``: :func:`torsion_symmetries`): the
    number of its wells, their centres and the borders between them (degrees on the circle of the torsion, a whole
    turn over ``symmetry``), the number of frames, the frames in each well and their shares; ``found`` is what
    :func:`cufep.analysis.exchange_tracking.find_wells` gave and ``member`` the well of every frame
    (:func:`frames_in_wells`). Numbers without a verdict."""
    from cufep.analysis.exchange_tracking import find_wells

    x = np.asarray(angles, dtype=float).ravel()
    found = find_wells(x, symmetry)
    member = frames_in_wells(x, found)
    counts = [int((member == w).sum()) for w in range(len(found["centres"]))]
    return {"symmetry": int(symmetry), "period_deg": float(np.degrees(found["period"])),
            "wells": len(found["centres"]), "wells_deg": [float(np.degrees(c)) for c in found["centres"]],
            "borders_deg": [float(np.degrees(b)) for b in found["borders"]], "frames": int(len(x)),
            "frames_in_wells": counts, "shares": [count / len(x) for count in counts] if len(x) else [],
            "found": found, "member": member}


def representative_frame_among(ligand_positions: np.ndarray, torsions: list[tuple[int, int, int, int]],
                               symmetries: list[int] | None, among) -> dict:
    """:func:`representative_frame` among the frames ``among`` alone (their indices in ``ligand_positions``, or a
    mask of them): the means are those of these frames, ``index`` is the index of the chosen frame in
    ``ligand_positions``, and ``frames_compared`` says how many there were."""
    among = np.asarray(among)
    which = np.flatnonzero(among) if among.dtype == bool else among.astype(int)
    if not len(which):
        raise ValueError("no frame to choose from")
    chosen = representative_frame(np.asarray(ligand_positions)[which], torsions, symmetries)
    return {**chosen, "index": int(which[chosen["index"]]), "frames_compared": int(len(which))}
