"""A restraint on the six degrees of freedom of the ligand in its site, with springs fitted to the complex.

The method is LDDM: Bian, Shao, Chipot, Cai and Fu, Nat. Comput. Sci. 2025, 5, 621 (read: the submitted
manuscript, main text and Methods; the Supplementary Information was not at hand). Its rules:

* the coordinates: "three translational and three orientational components. The translational components
  are described using spherical coordinates, calculated from the vector connecting the centers of mass of
  the protein and ligand. The orientational components are represented by Euler angles, based on the
  optimal rotation of the ligand relative to its reference orientation in the native, bound state";
* the springs: "During the preliminary equilibration of the protein-ligand complex, free-energy profiles are
  derived from the probability distributions of the collective variables ... We then design for all CVs
  harmonic restraints that mimic these force-field contributions", each by "fitting the curve with a
  quadratic function";
* the path: "the ligand appearing/vanishing in the binding site while restraints defining the relative
  translation and orientation of the complex simultaneously vanish/appear"
  (``alchemy.restraint_schedule: synchronous``, :mod:`cufep.alchemy.paths`);
* the unbound side: the contribution of the restraints "can be determined analytically using the formula put
  forth by Boresch et al.".

What is cuFEP's own, and why
    OpenMM has no force that gives the Euler angles of an optimal rotation (its ``OrientationRestraintForce``
    restrains the one angle of the optimal rotation of a group against positions fixed in space). The same
    six degrees of freedom are therefore taken between the centres of three groups of receptor atoms and
    three groups of ligand atoms, in Boresch's convention (:class:`GroupRestraint`): the distance and the
    two angles of the centre of the ligand seen from the receptor's three centres are its spherical
    coordinates, and the angle and the two dihedral angles that the ligand's three centres add are Euler
    angles of its orientation. The measure of these coordinates is Boresch's, r^2 sin(theta_A) sin(theta_B),
    so the release of the restraint is the integral cuFEP has for the Boresch restraint. A centre is the
    plain mean of the positions of its atoms.

    The fit of a spring (:func:`fit_spring`): the paper gives no numbers, and its reference program fits a
    parabola through three bins of a histogram. Here -RT ln p(q) = c + k (q - q0)^2 / 2 is fitted by least
    squares to the fullest bin and the four bins on each side of it, with bins of half the standard deviation
    of the samples (two standard deviations each way) and every bin weighted by the number of its samples
    (the variance of the logarithm of a count n is 1 / n). For a harmonic distribution it gives
    k = RT / sigma^2. Five bins weighted alike, the first rule here, gave no spring or a spring wrong
    by a factor of two for a fifth of sets of 100 independent samples (tests/unit/test_lddm.py).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import openmm as mm

from cufep.alchemy.factory import LAMBDA_RESTRAINT_DIHEDRALS, LAMBDA_RESTRAINTS, RESTRAINT_GROUP
from cufep.alchemy.restraints import (
    K_ANGLE_DEFAULT,
    K_R_DEFAULT,
    R_GAS,
    RESTRAINT_PARAMETERS,
    BoreschRestraint,
    RestraintError,
    circular_mean,
    restraint_energy_expression,
)

GROUP_FORCE_NAME = "cufep_group_restraint"
#: the bins of the fit of a spring are this share of the standard deviation of the samples wide
FIT_BIN = 0.5
#: the fit takes the fullest bin and this many bins on each side of it (two standard deviations)
FIT_REACH = 4


@dataclass
class GroupRestraint:
    """Boresch's six coordinates between the centres of three groups of receptor atoms (``host_groups``: P0,
    P1, P2) and three groups of ligand atoms (``guest_groups``: L0, L1, L2), each with a harmonic spring:

        r      = |P0 - L0|
        thetaA = angle(P1, P0, L0)          thetaB = angle(P0, L0, L1)
        phiA   = dihedral(P2, P1, P0, L0)   phiB   = dihedral(P1, P0, L0, L1)
        phiC   = dihedral(P0, L0, L1, L2)

    Lengths in nm, angles in rad, force constants in kJ/mol/nm^2 and kJ/mol/rad^2. The atoms of a group
    belong to one molecule."""

    host_groups: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    guest_groups: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    r0: float
    theta_a0: float
    theta_b0: float
    phi_a0: float
    phi_b0: float
    phi_c0: float
    k_r: float = K_R_DEFAULT
    k_theta_a: float = K_ANGLE_DEFAULT
    k_theta_b: float = K_ANGLE_DEFAULT
    k_phi_a: float = K_ANGLE_DEFAULT
    k_phi_b: float = K_ANGLE_DEFAULT
    k_phi_c: float = K_ANGLE_DEFAULT

    def chain(self) -> list[tuple[int, ...]]:
        """The six groups in the order of the force: P2, P1, P0, L0, L1, L2."""
        p0, p1, p2 = self.host_groups
        return [tuple(p2), tuple(p1), tuple(p0), *(tuple(g) for g in self.guest_groups)]

    def between_points(self) -> BoreschRestraint:
        """The same six springs between six points (the centres, in the order of :meth:`chain`)."""
        return BoreschRestraint((2, 1, 0), (3, 4, 5), self.r0, self.theta_a0, self.theta_b0, self.phi_a0,
                                self.phi_b0, self.phi_c0, self.k_r, self.k_theta_a, self.k_theta_b,
                                self.k_phi_a, self.k_phi_b, self.k_phi_c)

    # -- force ------------------------------------------------------------------
    def create_force(self, parts: bool = False) -> mm.CustomCentroidBondForce:
        """The restraint as an OpenMM force between the centres of the groups, with the coefficients and the
        energy of the Boresch restraint (:func:`cufep.alchemy.restraints.restraint_energy_expression`)."""
        force = mm.CustomCentroidBondForce(6, restraint_energy_expression(parts, "g"))
        force.setName(GROUP_FORCE_NAME)
        force.addGlobalParameter(LAMBDA_RESTRAINTS, 1.0)
        if parts:
            force.addGlobalParameter(LAMBDA_RESTRAINT_DIHEDRALS, 1.0)
        for name in RESTRAINT_PARAMETERS:
            force.addPerBondParameter(name)
        for group in self.chain():
            force.addGroup([int(i) for i in group], [1.0] * len(group))          # the plain mean of the positions
        force.addBond(list(range(6)), self.between_points().parameters())
        force.setUsesPeriodicBoundaryConditions(True)
        force.setForceGroup(RESTRAINT_GROUP)
        return force

    # -- geometry ---------------------------------------------------------------
    def centres(self, positions: np.ndarray) -> np.ndarray:
        """The six centres, in the order of :meth:`chain`, for positions of shape (..., n_atoms, 3)."""
        positions = np.asarray(positions, dtype=float)
        return np.stack([positions[..., list(group), :].mean(axis=-2) for group in self.chain()], axis=-2)

    def values(self, positions: np.ndarray) -> np.ndarray:
        """The six restraint coordinates for positions of shape (..., n_atoms, 3)."""
        return self.between_points().values(self.centres(positions))

    def energy(self, positions: np.ndarray) -> np.ndarray:
        """Restraint energy (kJ/mol, coefficients 1)."""
        return self.between_points().energy(self.centres(positions))

    def energy_parts(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The energy of the distance and the two angles, and that of the three dihedrals (kJ/mol)."""
        return self.between_points().energy_parts(self.centres(positions))

    # -- standard state ----------------------------------------------------------
    def release_free_energy(self, temperature_K: float, method: str = "numerical") -> float:
        """Free energy (kJ/mol) of releasing the restraint on the decoupled ligand into the standard-state
        volume: that of the Boresch restraint with these springs (the coordinates have the same measure)."""
        return self.between_points().release_free_energy(temperature_K, method)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["host_groups"] = [list(g) for g in self.host_groups]
        d["guest_groups"] = [list(g) for g in self.guest_groups]
        return {"type": "lddm", **d}

    @classmethod
    def from_dict(cls, d: dict) -> "GroupRestraint":
        d = {key: value for key, value in d.items() if key != "type"}
        d["host_groups"] = tuple(tuple(int(i) for i in g) for g in d["host_groups"])
        d["guest_groups"] = tuple(tuple(int(i) for i in g) for g in d["guest_groups"])
        return cls(**d)


def maxima_of(samples, periodic: bool = False) -> int:
    """How many maxima the distribution of a coordinate has, by the rule of the wells of a torsion
    (:func:`cufep.analysis.exchange_tracking.find_wells`: a histogram of 36 bins smoothed over three, a maximum
    that reaches a tenth of the highest one, with a valley on both sides). An angle on the whole circle is taken
    on its circle; another coordinate is laid on half a circle, whose other half is empty, so that its two ends
    are not neighbours. The spring is fitted about the fullest bin whatever this number is; issue #34 asks that a
    distribution with several maxima be told."""
    from cufep.analysis.exchange_tracking import find_wells

    x = np.asarray(samples, dtype=float).ravel()
    if not periodic:
        span = float(x.max() - x.min()) if len(x) else 0.0
        if not span > 0.0:
            return 1 if len(x) else 0
        x = (x - x.min()) / span * np.pi
    return len(find_wells(x)["centres"])


def fit_spring(samples, temperature_K: float, periodic: bool = False) -> dict:
    """The harmonic spring that the distribution of one coordinate asks for (module docstring): ``centre`` and
    ``k`` of -RT ln p(q) = c + k (q - centre)^2 / 2 near the fullest bin, with what the fit was made of
    (``low`` and ``high``, the range of the bins it took; ``samples`` in them; ``bin``, their width; ``maxima``,
    how many maxima the distribution of all samples has, :func:`maxima_of`: a number, no verdict). The units
    are those of the samples (nm or rad) and kJ/mol. ``periodic``: an angle on the whole circle, taken about
    its circular mean. Raises :class:`RestraintError` where no parabola with a minimum can be fitted."""
    x = np.asarray(samples, dtype=float).ravel()
    if periodic:
        middle = circular_mean(x)
        x = middle + (x - middle + np.pi) % (2.0 * np.pi) - np.pi
    sigma = float(np.std(x))
    if len(x) < 10 or not sigma > 0.0:
        raise RestraintError("too few samples, or samples without a spread, to fit a spring")
    width = FIT_BIN * sigma
    first = np.floor(x.min() / width) * width
    edges = first + width * np.arange(int(np.ceil((x.max() - first) / width)) + 2)
    counts, edges = np.histogram(x, bins=edges)
    peak = int(np.argmax(counts))
    taken = [i for i in range(peak - FIT_REACH, peak + FIT_REACH + 1) if 0 <= i < len(counts) and counts[i] > 0]
    if len(taken) < 3:
        raise RestraintError("fewer than three bins about the fullest one hold samples: no spring can be fitted")
    centres = 0.5 * (edges[:-1] + edges[1:])[taken]
    energy = -R_GAS * float(temperature_K) * np.log(counts[taken])
    # (about the middle of the bins, so that the squares of the coordinate stay small; each bin with the weight of
    # its samples: the variance of the logarithm of a count n is 1 / n)
    a, b, _c = np.polyfit(centres - centres.mean(), energy, 2, w=np.sqrt(counts[taken]))
    if not a > 0.0:
        raise RestraintError("the distribution has no minimum of its free energy about its fullest bin")
    centre = float(centres.mean() - b / (2.0 * a))
    low, high = float(edges[taken[0]]), float(edges[taken[-1] + 1])
    if not low <= centre <= high:
        centre = float(0.5 * (edges[peak] + edges[peak + 1]))
    if periodic:
        centre = float((centre + np.pi) % (2.0 * np.pi) - np.pi)
    return {"centre": centre, "k": float(2.0 * a), "low": low, "high": high, "maxima": maxima_of(samples, periodic),
            "samples": int(counts[taken].sum()), "bin": float(width)}


#: a group at the end of an axis holds this share of the atoms it is made from (at least one)
END_SHARE = 1.0 / 3.0


def _axes(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The principal axes of a cloud of points (rows of the result, the longest first) and the variance along
    each. An axis points to the side of the point that lies farthest out along it (the one of lowest number
    among equals), so that the same cloud gives the same axes."""
    centred = points - points.mean(axis=0)
    variance, vectors = np.linalg.eigh(centred.T @ centred / len(points))
    order = np.argsort(variance)[::-1]
    axes = vectors[:, order].T.copy()
    for axis in axes:
        along = centred @ axis
        if along[int(np.argmax(np.abs(along)))] < 0.0:
            axis *= -1.0
    return axes, variance[order]


def _end(atoms: list[int], points: np.ndarray, axis: np.ndarray) -> tuple[int, ...]:
    """The atoms at the far end of ``axis``: the share ``END_SHARE`` of them with the largest projections."""
    along = (points - points.mean(axis=0)) @ axis
    n = max(1, int(np.ceil(END_SHARE * len(atoms))))
    return tuple(sorted(atoms[i] for i in np.argsort(-along, kind="stable")[:n]))


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    """The cosine of the angle between two vectors (1 for a vector without a length: no angle is defined)."""
    length = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / length if length > 0.0 else 1.0


def _order(x: np.ndarray, whole, ends, other: np.ndarray) -> tuple[int, int]:
    """Which of the two ``ends`` of a molecule comes first in the chain of the six centres: ``(first, second)``
    as numbers of ``ends``. The chain runs other - whole - first - second (``other``: the centre of the whole
    other molecule), and the order is the one whose two angles, at the centre of the whole and at the first
    end, are farther from a straight line in the prepared pose: the smaller of the two largest absolute
    cosines, the ends in the order of their axes where the two are equal."""
    centre = x[list(whole)].mean(axis=0)
    at = [x[list(end)].mean(axis=0) for end in ends]

    def straightest(first: int, second: int) -> float:
        return max(abs(_cos(other - centre, at[first] - centre)), abs(_cos(centre - at[first], at[second] - at[first])))

    return (0, 1) if straightest(0, 1) <= straightest(1, 0) else (1, 0)


def choose_groups(topology, positions_nm, ligand_atoms, protein_atoms) -> tuple[tuple, tuple, dict]:
    """The three groups of receptor atoms and the three groups of ligand atoms of a :class:`GroupRestraint`,
    from the prepared complex (its OpenMM topology and positions, nm): ``(host_groups, guest_groups, record)``.

    cuFEP's own rule (the paper restrains the vector between the centres of mass of protein and ligand and the
    rotation of the whole ligand; module docstring):

    * the ligand: L0 is all its heavy atoms; L1 and L2 are the two thirds of them that lie farthest out along
      the first and along the second principal axis of the heavy atoms in the prepared pose;
    * the receptor: of the chain with the C-alpha atom nearest to the ligand, P0 is all C-alpha atoms, and P1
      and P2 are the two thirds of them farthest out along the first and along the second principal axis of
      those atoms;
    * which of the two ends is L1 (P1) and which L2 (P2): the order in which the three centres of the molecule
      and the centre of the other molecule are farther from a straight line in the prepared pose
      (:func:`_order`). The end of the long axis as L1 puts L0, L1 and L2 of a long ligand nearly on a line
      (an angle of atan(b / a) at L1, for ends a and b from the centre), which the rule every restraint is
      held to refuses; the other order has atan(a / b) there.

    Every group is of one molecule, as the force needs it. Raises :class:`RestraintError` for a ligand with
    fewer than three heavy atoms or with its heavy atoms on a line (no second axis: its orientation is not
    defined), and for a chain with fewer than three C-alpha atoms."""
    x = np.asarray(positions_nm, dtype=float)
    atoms = list(topology.atoms())
    ligand, protein = [int(i) for i in ligand_atoms], {int(i) for i in protein_atoms}
    heavy = [i for i in ligand if atoms[i].element is not None and atoms[i].element.symbol != "H"]
    if len(heavy) < 3:
        raise RestraintError("the ligand has fewer than three heavy atoms: its orientation cannot be restrained")
    axes, variance = _axes(x[heavy])
    if variance[1] < 1.0e-4 * variance[0] or variance[1] < 1.0e-6:
        raise RestraintError("the heavy atoms of the ligand lie on a line: its orientation is not defined")
    guest_ends = (_end(heavy, x[heavy], axes[0]), _end(heavy, x[heavy], axes[1]))
    centre = x[heavy].mean(axis=0)
    by_chain: dict[int, list[int]] = {}
    for atom in atoms:
        if atom.index in protein and atom.name == "CA":
            by_chain.setdefault(atom.residue.chain.index, []).append(atom.index)
    if not by_chain:
        raise RestraintError("the receptor has no C-alpha atom")
    chain = min(by_chain, key=lambda c: (float(np.linalg.norm(x[by_chain[c]] - centre, axis=1).min()), c))
    ca = by_chain[chain]
    if len(ca) < 3:
        raise RestraintError("the chain of the receptor at the ligand has fewer than three C-alpha atoms")
    host_axes, _variance = _axes(x[ca])
    host_ends = (_end(ca, x[ca], host_axes[0]), _end(ca, x[ca], host_axes[1]))
    host_order = _order(x, ca, host_ends, centre)
    guest_order = _order(x, heavy, guest_ends, x[ca].mean(axis=0))
    host = (tuple(sorted(ca)), host_ends[host_order[0]], host_ends[host_order[1]])
    guest = (tuple(sorted(heavy)), guest_ends[guest_order[0]], guest_ends[guest_order[1]])
    # (the axes of P1, P2 and of L1, L2: 1 the first principal axis, 2 the second)
    record = {"rule": "centres of groups along principal axes", "chain": atoms[ca[0]].residue.chain.id,
              "c_alpha_atoms": len(ca), "ligand_heavy_atoms": len(heavy), "end_share": END_SHARE,
              "receptor_axes": [i + 1 for i in host_order], "ligand_axes": [i + 1 for i in guest_order]}
    return host, guest, record


def coordinates_of_frames(host_groups, guest_groups, frames_nm, frame_atoms, frame_boxes) -> np.ndarray:
    """The six coordinates of a group restraint in every frame (frames x 6; nm and rad), as its force measures
    them across the periodic boundary (:func:`cufep.alchemy.restraints.as_the_force_measures`). ``frames_nm``
    holds the atoms ``frame_atoms`` of the System, whole molecules in whatever image they are written."""
    return POINTS.values(centres_of_frames(host_groups, guest_groups, frames_nm, frame_atoms, frame_boxes))


#: the six centres as six points, in the order of the force (P2, P1, P0, L0, L1, L2): what measures them
POINTS = BoreschRestraint((2, 1, 0), (3, 4, 5), 0, 0, 0, 0, 0, 0)


def centres_of_frames(host_groups, guest_groups, frames_nm, frame_atoms, frame_boxes) -> np.ndarray:
    """The six centres of a group restraint in every frame (frames x 6 x 3, nm; P2, P1, P0, L0, L1, L2), laid out
    as its force sees them across the periodic boundary: each from the one before it by the periodic
    displacement (:func:`cufep.alchemy.restraints.as_the_force_measures`)."""
    from cufep.alchemy.restraints import as_the_force_measures

    row = {int(a): i for i, a in enumerate(np.asarray(frame_atoms, dtype=int))}
    missing = [a for group in (*host_groups, *guest_groups) for a in group if int(a) not in row]
    if missing:
        raise RestraintError(f"the frames hold no positions of the atoms {missing[:5]} of the groups of the restraint")
    probe = GroupRestraint(tuple(tuple(row[int(a)] for a in g) for g in host_groups),
                           tuple(tuple(row[int(a)] for a in g) for g in guest_groups), 0, 0, 0, 0, 0, 0)
    return as_the_force_measures(probe.centres(np.asarray(frames_nm, dtype=float)), frame_boxes)


#: the coordinates in the order of the restraint, and whether each is an angle on the whole circle
SPRINGS = (("r", False), ("theta_a", False), ("theta_b", False), ("phi_a", True), ("phi_b", True), ("phi_c", True))
#: the units of the six coordinates, in that order
UNITS = ("nm", "rad", "rad", "rad", "rad", "rad")


def fitted_restraint(host_groups, guest_groups, values: np.ndarray, temperature_K: float,
                     fixed: tuple[float, float] | None = None) -> tuple[GroupRestraint, list[dict]]:
    """The group restraint whose six springs are fitted to the coordinates of the unrestrained complex
    (``values``: frames x 6, :func:`coordinates_of_frames`), and the record of every fit
    (:func:`fit_spring`, with the name of the coordinate). ``fixed``: the force constants of the distance and
    of the five angles (kJ/mol/nm^2, kJ/mol/rad^2) in place of the fitted ones; the centres are the fitted
    ones either way."""
    values = np.asarray(values, dtype=float)
    fits = [{"coordinate": name, **fit_spring(values[:, i], temperature_K, periodic=periodic)}
            for i, (name, periodic) in enumerate(SPRINGS)]
    centres = [fit["centre"] for fit in fits]
    if fixed is None:
        springs = [fit["k"] for fit in fits]
    else:
        springs = [float(fixed[0]), *[float(fixed[1])] * 5]
    return GroupRestraint(tuple(tuple(g) for g in host_groups), tuple(tuple(g) for g in guest_groups),
                          *centres, *springs), fits


def restraint_from_dict(d: dict):
    """The restraint a ``restraint.json`` holds: a :class:`GroupRestraint` if it says ``type: lddm``, else the
    Boresch restraint between six atoms (every file written before there was another type names none)."""
    return GroupRestraint.from_dict(d) if d.get("type") == "lddm" else BoreschRestraint.from_dict(d)


def restraint_atoms(restraint) -> tuple[list[int], list[int]]:
    """The atoms of the receptor and those of the ligand that a restraint of either type acts on."""
    if isinstance(restraint, GroupRestraint):
        return (sorted({int(i) for group in restraint.host_groups for i in group}),
                sorted({int(i) for group in restraint.guest_groups for i in group}))
    return [int(i) for i in restraint.host_atoms], [int(i) for i in restraint.guest_atoms]


def _centres_in_cell(restraint: GroupRestraint, positions, box) -> np.ndarray:
    """The six centres of a group restraint in one configuration of the whole System (6 x 3, nm), laid out as
    its force sees them across the periodic boundary (:func:`cufep.alchemy.restraints.as_the_force_measures`)."""
    from cufep.alchemy.restraints import as_the_force_measures

    return as_the_force_measures(restraint.centres(np.asarray(positions, dtype=float))[None],
                                 np.asarray(box, dtype=float)[None])[0]


def coordinates_in_cell(restraint: GroupRestraint, positions, box) -> np.ndarray:
    """The six coordinates of a group restraint (:data:`SPRINGS`, :data:`UNITS`: nm and rad) in one configuration
    of the whole System (``positions`` and its cell ``box``, nm), between the centres of its six groups as the
    periodic force measures them, in whatever images the molecules are written: what every replica of a leg with
    such a restraint records of the configuration it samples (:mod:`cufep.analysis.restraint_drift`)."""
    return POINTS.values(_centres_in_cell(restraint, positions, box))


def energy_in_cell(restraint, positions, box) -> float:
    """The energy of a restraint of either type (kJ/mol, at its full strength) in one configuration of the whole
    System (``positions`` and its cell ``box``, nm), of the six coordinates as the periodic force measures them
    in whatever images the molecules are written."""
    from cufep.alchemy.restraints import energy_as_the_force_measures

    if not isinstance(restraint, GroupRestraint):
        return energy_as_the_force_measures(restraint, positions, box)
    return float(restraint.between_points().energy(_centres_in_cell(restraint, positions, box)))
