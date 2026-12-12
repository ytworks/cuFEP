"""A flat-bottomed restraint on the conformation of the receptor about the binding site (issue #34, work 4).

Confine and release: Mobley, Chodera and Dill, J. Chem. Theory Comput. 2007, 3, 1231. The binding free energy
is that of the ligand to the receptor confined to a region of its conformations, with the free energy of
confining the receptor without the ligand and that of releasing it with the ligand bound:
"dG_bind = dG_conf + dG_bind,C + dG_rel", dG_conf "the free energy of confining the protein to this smaller
region of configuration space in the unbound state" and dG_rel "the free energy of releasing the protein from
conformational confinement in the bound state". With C = F(W) - F(0), the free energy of switching the
restraint W of this module on:

    dG_bind = dG_bind(confined) + C_apo - C_holo

The paper confines one side-chain rotamer and takes both terms from its potential of mean force. The region of
this module is not from a publication: it is the first rule of issue #34, whose numbers that issue calls
initial values for the verification, and it is cuFEP's own.

* The residues: those of the receptor with a C-alpha atom and a heavy atom within ``cutoff_nm`` (0.6 nm) of a
  heavy atom of the ligand in the prepared pose. The region is made of atoms of the receptor alone, so that it
  is the same region without the ligand.
* The features of a conformation: the distances between the C-alpha atoms of those residues (every pair), and
  the side-chain dihedral angles chi_1 to chi_4 of those residues, as far as their atoms are there (:data:`CHI`).
* The distance between two conformations x and y:

      D(x, y)^2 = [ mean over the pairs of ((d(x) - d(y)) / 0.1 nm)^2
                    + mean over the angles of (sin a(x) - sin a(y))^2 + (cos a(x) - cos a(y))^2 ] / G

  with G the number of the two kinds of features that are there (2, or 1).
* The reference: the frame of the unrestrained MD of the complex whose sum of distances to the other frames
  is smallest (the medoid). Q(x) is the distance from it.
* The restraint: W(Q) = k / 2 max(0, Q - R)^2, with R the 90th percentile of Q over those frames and
  k = RT / max(Var(Q), 0.01).

One addition of cuFEP's own to that rule: a dihedral angle about which the end of the side chain is symmetric
(chi_2 of PHE, TYR and ASP, chi_3 of GLU: :data:`SYMMETRIC`) enters with sin and cos of twice the angle, so that
two conformations that differ by the flip of a ring or of a carboxylate, which are the same conformation, have
no distance.

Lengths in nm, angles in rad, energies in kJ/mol; Q and R have no unit.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import openmm as mm

from cufep.alchemy.restraints import R_GAS, RestraintError, _dihedral

#: the global parameter that scales the restraint: eta, 0 (off) to 1 (on)
LAMBDA_RECEPTOR = "lambda_receptor"
RECEPTOR_FORCE_NAME = "cufep_receptor_restraint"
#: the force group of the restraint in a leg that switches it on (the legs of :mod:`cufep.sampling.confine`)
RECEPTOR_GROUP = 8

#: the atoms of the side-chain dihedral angles chi_1 to chi_4 of every residue that has them
CHI = {
    "ARG": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "NE"), ("CG", "CD", "NE", "CZ")),
    "ASN": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1")),
    "ASP": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "OD1")),
    "CYS": (("N", "CA", "CB", "SG"),),
    "GLN": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "OE1")),
    "GLU": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "OE1")),
    "HIS": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "ND1")),
    "ILE": (("N", "CA", "CB", "CG1"), ("CA", "CB", "CG1", "CD1")),
    "LEU": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")),
    "LYS": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD"), ("CB", "CG", "CD", "CE"), ("CG", "CD", "CE", "NZ")),
    "MET": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "SD"), ("CB", "CG", "SD", "CE")),
    "PHE": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")),
    "PRO": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD")),
    "SER": (("N", "CA", "CB", "OG"),),
    "THR": (("N", "CA", "CB", "OG1"),),
    "TRP": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")),
    "TYR": (("N", "CA", "CB", "CG"), ("CA", "CB", "CG", "CD1")),
    "VAL": (("N", "CA", "CB", "CG1"),),
}
#: the names of residues in another protonation state or bond, and the residue whose angles they have
SAME_SIDE_CHAIN = {"HID": "HIS", "HIE": "HIS", "HIP": "HIS", "HSD": "HIS", "HSE": "HIS", "HSP": "HIS",
                   "CYX": "CYS", "CYM": "CYS", "ASH": "ASP", "GLH": "GLU", "LYN": "LYS"}
#: (residue, number of the chi angle): the end of the side chain is the same after half a turn about its bond
SYMMETRIC = {("PHE", 2), ("TYR", 2), ("ASP", 2), ("GLU", 3)}


@dataclass(frozen=True)
class ReceptorRestraint:
    """W(Q) = k / 2 max(0, Q - R)^2 on the distance Q of the receptor's region from its reference (module
    docstring). ``pairs`` are pairs of C-alpha atoms with their reference ``distances``; ``torsions`` the four
    atoms of each side-chain angle with its reference ``angles`` and its ``periods`` (2 for a symmetric end)."""

    pairs: tuple[tuple[int, int], ...]
    distances: tuple[float, ...]
    torsions: tuple[tuple[int, int, int, int], ...]
    angles: tuple[float, ...]
    periods: tuple[int, ...]
    boundary: float                        # R
    k: float                               # kJ/mol
    scale_nm: float = 0.1

    def __post_init__(self) -> None:
        if not (self.pairs or self.torsions):
            raise RestraintError("the region of the receptor has no feature: no restraint can be made of it")
        if len(self.pairs) != len(self.distances) or not len(self.torsions) == len(self.angles) == len(self.periods):
            raise RestraintError("the features of the region and their reference values are not of the same number")

    @property
    def kinds(self) -> int:
        """G: how many of the two kinds of features the region has."""
        return int(bool(self.pairs)) + int(bool(self.torsions))

    @property
    def atoms(self) -> list[int]:
        return sorted({int(i) for group in (*self.pairs, *self.torsions) for i in group})

    # -- force ------------------------------------------------------------------
    def create_force(self, group: int = 0) -> mm.CustomCVForce:
        """The restraint as an OpenMM force, scaled by the global parameter ``lambda_receptor`` (1 unless it
        is set). The two means of the squared differences are collective variables; the square root of their
        sum is taken only outside the flat bottom, so that the force is defined at the reference itself."""
        variables = []
        if self.pairs:
            bonds = mm.CustomBondForce(f"((r - r0) / {float(self.scale_nm)!r})^2 / {len(self.pairs)}")
            bonds.addPerBondParameter("r0")
            for (i, j), d in zip(self.pairs, self.distances, strict=True):
                bonds.addBond(int(i), int(j), [float(d)])
            bonds.setUsesPeriodicBoundaryConditions(True)
            variables.append(("mean_distance_term", bonds))
        if self.torsions:
            turns = mm.CustomTorsionForce(f"(2 - 2 * cos(m * (theta - theta0))) / {len(self.torsions)}")
            turns.addPerTorsionParameter("theta0")
            turns.addPerTorsionParameter("m")
            for atoms, angle, period in zip(self.torsions, self.angles, self.periods, strict=True):
                turns.addTorsion(*[int(i) for i in atoms], [float(angle), float(period)])
            turns.setUsesPeriodicBoundaryConditions(True)
            variables.append(("mean_angle_term", turns))
        force = mm.CustomCVForce(
            f"{LAMBDA_RECEPTOR} * {0.5 * float(self.k)!r} * select(step(S - R * R), (sqrt(S) - R)^2, 0); "
            f"S = ({' + '.join(name for name, _f in variables)}) / {self.kinds}; R = {float(self.boundary)!r}")
        force.addGlobalParameter(LAMBDA_RECEPTOR, 1.0)
        for name, inner in variables:
            force.addCollectiveVariable(name, inner)
        force.setName(RECEPTOR_FORCE_NAME)
        force.setForceGroup(int(group))
        return force

    # -- geometry ---------------------------------------------------------------
    def features(self, positions_nm, boxes_nm) -> tuple[np.ndarray, np.ndarray]:
        """The distances of the pairs (frames x pairs, nm; between the nearest images, as the force measures
        them) and the side-chain angles (frames x angles, rad) of positions of shape (frames, atoms, 3)."""
        from cufep.alchemy.lrc import minimum_image

        x = np.asarray(positions_nm, dtype=float)
        x = x[None] if x.ndim == 2 else x
        boxes = np.asarray(boxes_nm, dtype=float).reshape(-1, 3, 3)
        d = np.zeros((x.shape[0], len(self.pairs)))
        if self.pairs:
            i, j = np.array(self.pairs, dtype=int).T
            for f in range(x.shape[0]):
                d[f] = np.linalg.norm(minimum_image(x[f, j] - x[f, i], boxes[min(f, len(boxes) - 1)]), axis=1)
        a = np.zeros((x.shape[0], len(self.torsions)))
        if self.torsions:
            t = np.array(self.torsions, dtype=int)
            a = _dihedral(x[:, t[:, 0]], x[:, t[:, 1]], x[:, t[:, 2]], x[:, t[:, 3]])
        return d, a

    def q(self, positions_nm, boxes_nm) -> np.ndarray:
        """Q of every frame: the distance of the region from its reference."""
        d, a = self.features(positions_nm, boxes_nm)
        s = np.zeros(d.shape[0])
        if self.pairs:
            s += (((d - np.array(self.distances)) / self.scale_nm) ** 2).mean(axis=1)
        if self.torsions:
            s += (2.0 - 2.0 * np.cos(np.array(self.periods) * (a - np.array(self.angles)))).mean(axis=1)
        return np.sqrt(s / self.kinds)

    def energy(self, positions_nm, boxes_nm) -> np.ndarray:
        """W of every frame (kJ/mol), the restraint fully on."""
        return 0.5 * self.k * np.maximum(0.0, self.q(positions_nm, boxes_nm) - self.boundary) ** 2

    # -- files, other systems -----------------------------------------------------
    def in_system(self, atom_map: dict[int, int]) -> "ReceptorRestraint":
        """The same restraint on the atoms as another prepared system of the same receptor numbers them."""
        try:
            return replace(self, pairs=tuple(tuple(atom_map[int(i)] for i in p) for p in self.pairs),
                           torsions=tuple(tuple(atom_map[int(i)] for i in t) for t in self.torsions))
        except KeyError as exc:
            raise RestraintError(f"atom {exc.args[0]} of the region of the receptor is not in the other system") \
                from exc

    def to_dict(self) -> dict:
        return {"pairs": [list(p) for p in self.pairs], "distances": list(self.distances),
                "torsions": [list(t) for t in self.torsions], "angles": list(self.angles),
                "periods": list(self.periods), "boundary": self.boundary, "k": self.k, "scale_nm": self.scale_nm}

    @classmethod
    def from_dict(cls, d: dict) -> "ReceptorRestraint":
        return cls(pairs=tuple((int(i), int(j)) for i, j in d["pairs"]),
                   distances=tuple(float(v) for v in d["distances"]),
                   torsions=tuple(tuple(int(i) for i in t) for t in d["torsions"]),
                   angles=tuple(float(v) for v in d["angles"]), periods=tuple(int(m) for m in d["periods"]),
                   boundary=float(d["boundary"]), k=float(d["k"]), scale_nm=float(d.get("scale_nm", 0.1)))


def region_residues(topology, positions_nm, ligand_atoms, protein_atoms, cutoff_nm: float) -> list:
    """The residues of the receptor's region (of the OpenMM ``topology``, in its order): those of the protein
    that have a C-alpha atom and a heavy atom within ``cutoff_nm`` of a heavy atom of the ligand."""
    x = np.asarray(positions_nm, dtype=float)
    atoms = list(topology.atoms())

    def heavy(atom) -> bool:
        return atom.element is not None and atom.element.symbol != "H"

    ligand = np.array([i for i in ligand_atoms if heavy(atoms[int(i)])], dtype=int)
    if not len(ligand):
        raise RestraintError("the ligand has no heavy atom to define the region of the receptor from")
    protein = {int(i) for i in protein_atoms}
    found = []
    for residue in topology.residues():
        own = [a for a in residue.atoms() if a.index in protein]
        near = np.array([a.index for a in own if heavy(a)], dtype=int)
        if not len(near) or not any(a.name == "CA" for a in own):
            continue
        gap = np.linalg.norm(x[near][:, None, :] - x[ligand][None, :, :], axis=2).min()
        if gap <= float(cutoff_nm):
            found.append(residue)
    return found


def chi_angles(residue) -> list[tuple[tuple[int, int, int, int], int, str]]:
    """The side-chain dihedral angles of a residue whose four atoms are there: (atoms, period, name)."""
    name = SAME_SIDE_CHAIN.get(residue.name, residue.name)
    index = {a.name: a.index for a in residue.atoms()}
    if name == "ILE" and "CD1" not in index and "CD" in index:
        index["CD1"] = index["CD"]                      # (the name of the atom in some force fields)
    out = []
    for n, names in enumerate(CHI.get(name, ()), start=1):
        if all(atom in index for atom in names):
            out.append((tuple(index[atom] for atom in names), 2 if (name, n) in SYMMETRIC else 1, f"chi{n}"))
    return out


def medoid(features: np.ndarray) -> tuple[int, np.ndarray]:
    """The row of ``features`` (frames x numbers) whose sum of Euclidean distances to the other rows is
    smallest (the first of equals), and the distance of every row from it."""
    z = np.asarray(features, dtype=float)
    squares = (z * z).sum(axis=1)
    distance = np.sqrt(np.maximum(squares[:, None] + squares[None, :] - 2.0 * z @ z.T, 0.0))
    chosen = int(np.argmin(distance.sum(axis=1)))
    return chosen, np.linalg.norm(z - z[chosen], axis=1)


def restraint_from_frames(topology, positions_nm, ligand_atoms, protein_atoms, frames_nm, frame_atoms, frame_boxes,
                          temperature_K: float, cutoff_nm: float = 0.6, boundary_percentile: float = 90.0,
                          variance_floor: float = 0.01, scale_nm: float = 0.1,
                          residue_name=None) -> tuple[ReceptorRestraint, dict]:
    """The restraint on the receptor of a complex, from the prepared pose (which gives the residues) and frames
    of its unrestrained MD (which give the reference, R and k; module docstring): ``(restraint, record)``.

    ``frames_nm`` (frames x frame atoms x 3) hold the atoms ``frame_atoms`` of the System, whole molecules in
    whatever image they are written. The record names the residues (``residue_name``: what a residue is called,
    by its index), the frame of the reference among those given, and the numbers R and k rest on."""
    residues = region_residues(topology, positions_nm, ligand_atoms, protein_atoms, cutoff_nm)
    ca = [next(a.index for a in residue.atoms() if a.name == "CA") for residue in residues]
    pairs = tuple((ca[i], ca[j]) for i in range(len(ca)) for j in range(i + 1, len(ca)))
    chi = [(residue, *angle) for residue in residues for angle in chi_angles(residue)]
    if not pairs and not chi:
        raise RestraintError(f"fewer than two residues of the receptor have a heavy atom within {cutoff_nm:g} nm of "
                             "the ligand, and none has a side-chain angle: the region has no feature")
    frames = np.asarray(frames_nm, dtype=float)
    if frames.ndim != 3 or frames.shape[0] < 2:
        raise RestraintError("at least two frames of the unrestrained complex are needed for the reference of the "
                             "receptor's region")
    row = {int(a): i for i, a in enumerate(np.asarray(frame_atoms, dtype=int))}
    needed = sorted({i for p in pairs for i in p} | {i for _r, atoms, _m, _n in chi for i in atoms})
    missing = [i for i in needed if i not in row]
    if missing:
        raise RestraintError(f"the frames hold no positions of the atoms {missing[:5]} of the receptor's region")
    # the features of every frame, measured by a restraint on the rows of the frames with no reference yet
    probe = ReceptorRestraint(tuple((row[i], row[j]) for i, j in pairs), (0.0,) * len(pairs),
                              tuple(tuple(row[i] for i in atoms) for _r, atoms, _m, _n in chi), (0.0,) * len(chi),
                              tuple(m for _r, _atoms, m, _n in chi), boundary=0.0, k=0.0, scale_nm=scale_nm)
    d, a = probe.features(frames, frame_boxes)
    kinds = probe.kinds
    periods = np.array(probe.periods, dtype=float)
    # Q is the Euclidean distance between these rows: every squared difference with the weight of its mean
    columns = []
    if pairs:
        columns.append(d / scale_nm / np.sqrt(len(pairs) * kinds))
    if chi:
        columns += [np.sin(periods * a) / np.sqrt(len(chi) * kinds), np.cos(periods * a) / np.sqrt(len(chi) * kinds)]
    chosen, q = medoid(np.concatenate(columns, axis=1))
    boundary = float(np.percentile(q, float(boundary_percentile)))
    variance = float(np.var(q))
    k = R_GAS * float(temperature_K) / max(variance, float(variance_floor))
    restraint = ReceptorRestraint(pairs, tuple(float(v) for v in d[chosen]),
                                  tuple(atoms for _r, atoms, _m, _n in chi), tuple(float(v) for v in a[chosen]),
                                  probe.periods, boundary=boundary, k=float(k), scale_nm=float(scale_nm))
    label = residue_name or (lambda index: f"{residues_by_index[index].name}{residues_by_index[index].id}")
    residues_by_index = {residue.index: residue for residue in residues}
    record = {"rule": "C-alpha distances and side-chain angles of the residues at the ligand",
              "cutoff_nm": float(cutoff_nm), "boundary_percentile": float(boundary_percentile),
              "variance_floor": float(variance_floor), "scale_nm": float(scale_nm),
              "residues": [label(residue.index) for residue in residues],
              "residue_indices": [int(residue.index) for residue in residues],
              "c_alpha_pairs": len(pairs),
              "side_chain_angles": [f"{label(residue.index)}:{name}" + (" (period pi)" if m == 2 else "")
                                    for residue, _atoms, m, name in chi],
              "frames": int(frames.shape[0]), "reference_frame": chosen,
              "q": {"mean": float(q.mean()), "variance": variance, "max": float(q.max())},
              "boundary": boundary, "k_kJ_per_mol": float(k)}
    return restraint, record
