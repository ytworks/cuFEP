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

The coordinates of the paper themselves (``restraints.coordinates: spherical_euler``)
    The last part of this module, :class:`SphericalEulerRestraint`: the spherical coordinates and the Euler
    angles as the reference program of the paper and Colvars compute them, their force made of forces of stock
    OpenMM (no one force gives the Euler angles; twenty ``OrientationRestraintForce`` give the two rotation
    matrices they are made of), and the release with their own measure.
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
        return {"type": "lddm", "coordinates": GROUP_CENTRES, "version": COORDINATE_VERSIONS[GROUP_CENTRES], **d}

    @classmethod
    def from_dict(cls, d: dict) -> "GroupRestraint":
        # (a record written before there was another scheme names none)
        named = (d.get("coordinates", GROUP_CENTRES), d.get("version", COORDINATE_VERSIONS[GROUP_CENTRES]))
        if named != (GROUP_CENTRES, COORDINATE_VERSIONS[GROUP_CENTRES]):
            raise RestraintError(f"the record is not of the coordinates {GROUP_CENTRES}, version "
                                 f"{COORDINATE_VERSIONS[GROUP_CENTRES]}: it names {named[0]!r}, version {named[1]!r}")
        d = {key: value for key, value in d.items() if key not in ("type", "coordinates", "version")}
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
    """The restraint a ``restraint.json`` holds: if it says ``type: lddm``, a :class:`GroupRestraint` or, with
    ``coordinates: spherical_euler``, a :class:`SphericalEulerRestraint` (a record of that type written before
    there were two schemes names none and is of the centres of groups); else the Boresch restraint between six
    atoms (every file written before there was another type names none)."""
    if d.get("type") != "lddm":
        return BoreschRestraint.from_dict(d)
    return SphericalEulerRestraint.from_dict(d) if d.get("coordinates") == SPHERICAL_EULER \
        else GroupRestraint.from_dict(d)


def restraint_atoms(restraint) -> tuple[list[int], list[int]]:
    """The atoms of the receptor and those of the ligand that a restraint of any type acts on."""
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


def coordinates_in_cell(restraint, positions, box) -> np.ndarray:
    """The six coordinates of a restraint of ``restraints.type: lddm`` (:func:`coordinate_record`: their order and
    units, nm and rad) in one configuration of the whole System (``positions`` and its cell ``box``, nm), as its
    periodic force measures them, in whatever images the molecules are written: what every replica of a leg with
    such a restraint records of the configuration it samples (:mod:`cufep.analysis.restraint_drift`). Of the
    scheme ``group_centres`` between the centres of its six groups; of ``spherical_euler`` the coordinates of
    the paper, the ligand brought to the image of the receptor it is restrained in."""
    if isinstance(restraint, SphericalEulerRestraint):
        x = np.asarray(positions, dtype=float)
        host_xyz, guest_xyz = _in_one_image(restraint, x[None], np.arange(len(x)), np.asarray(box, dtype=float)[None])
        return np.asarray(restraint.geometry(host_xyz[0], guest_xyz[0])["values"], dtype=float)
    return POINTS.values(_centres_in_cell(restraint, positions, box))


def coordinate_record(restraint) -> dict:
    """What names the six coordinates of a restraint of ``restraints.type: lddm`` wherever they are recorded: the
    scheme, the ``coordinates`` in their order, their ``units``, which are angles on the whole circle
    (``periodic``) and the ``centres`` of the springs."""
    if isinstance(restraint, SphericalEulerRestraint):
        return {"scheme": SPHERICAL_EULER, "coordinates": list(EULER_COORDINATES), "units": list(UNITS),
                "periodic": [bool(p) for p in EULER_PERIODIC], "centres": [float(x) for x in restraint.centres()]}
    return {"scheme": GROUP_CENTRES, "coordinates": [name for name, _periodic in SPRINGS], "units": list(UNITS),
            "periodic": [bool(periodic) for _name, periodic in SPRINGS],
            "centres": [float(x) for x in restraint.between_points().parameters()[1::2]]}


def energy_in_cell(restraint, positions, box) -> float:
    """The energy of a restraint of any type (kJ/mol, at its full strength) in one configuration of the whole
    System (``positions`` and its cell ``box``, nm), of the six coordinates as the periodic force measures them
    in whatever images the molecules are written."""
    from cufep.alchemy.restraints import energy_as_the_force_measures

    if isinstance(restraint, SphericalEulerRestraint):
        x = np.asarray(positions, dtype=float)
        host_xyz, guest_xyz = _in_one_image(restraint, x[None], np.arange(len(x)), np.asarray(box, dtype=float)[None])
        d = restraint.deviations(restraint.geometry(host_xyz[0], guest_xyz[0])["values"])
        return float(0.5 * np.sum(restraint.springs() * d * d))
    if not isinstance(restraint, GroupRestraint):
        return energy_as_the_force_measures(restraint, positions, box)
    return float(restraint.between_points().energy(_centres_in_cell(restraint, positions, box)))


# =====================================================================================================================
# The original coordinates of LDDM: spherical coordinates and Euler angles (issue #34, stage 3A)
#
# Sources, read in full: the manuscript of Bian et al. (module docstring); its reference program BFEE3
# (github.com/fhh2626/BFEE3, main of 2026-12-12: templates_namd/configTemplate.py, the definitions of the
# collective variables; templates_namd/scriptTemplate.py, parseDat; third_party/py_bar.py,
# _alchemicalRestraintContributionBulk; inputGenerator.py, _generateAlchemicalColvarsConfig; commonTools/
# fileParser.py, saveNDX and measurePolarAngles); and Colvars, which computes the variables
# (github.com/Colvars/colvars, master of 2026-12-12: colvartypes.cpp and .h, the optimal rotation and the matrix
# of a quaternion; colvaratoms.cpp, calc_apply_roto_translation; colvarcomp_rotations.cpp, eulerPhi, eulerTheta,
# eulerPsi; colvarcomp_distances.cpp, distance and distanceDir; colvarcomp_angles.cpp, polarTheta and polarPhi).
# The rules are stated in the docstring of SphericalEulerRestraint, each with the lines it comes from. The
# Supplementary Information of the paper was not at hand.
# =====================================================================================================================

#: the schemes of the six coordinates of ``restraints.type: lddm``, and the version of each (a record of a
#: scheme is read by the rules of the version it names)
GROUP_CENTRES = "group_centres"
SPHERICAL_EULER = "spherical_euler"
COORDINATE_VERSIONS = {GROUP_CENTRES: 1, SPHERICAL_EULER: 1}

#: the six coordinates of the scheme ``spherical_euler`` in the order of every array of them, and whether each
#: is an angle on the whole circle (the others have ends: r >= 0, 0 <= polar_theta <= pi, |euler_theta| <= pi/2)
EULER_COORDINATES = ("r", "polar_theta", "polar_phi", "euler_theta", "euler_phi", "euler_psi")
EULER_PERIODIC = (False, False, True, False, True, True)

#: what a record of the scheme says of its conventions (``restraint.json``; SphericalEulerRestraint)
EULER_CONVENTIONS = {
    "order": list(EULER_COORDINATES),
    "units": {"r": "nm", "angles": "rad", "force_constants": "kJ/mol/nm^2, kJ/mol/rad^2"},
    "frame": "the receptor atoms of a configuration are superposed on their reference positions by least squares, "
             "every atom with the same weight, each set about its centre of geometry; x, y, z are the axes of the "
             "reference positions",
    "vector": "from the centre of mass of the receptor atoms to that of the ligand atoms (weights: host_weights, "
              "guest_weights), in that frame",
    "polar_theta": "acos(-y / r), 0 to pi",
    "polar_phi": "atan2(z, x), -pi to pi, periodic",
    "rotation": "the least-squares rotation of the reference positions of the ligand atoms onto the ligand atoms "
                "of the configuration in that frame, every atom with the same weight, each set about its centre of "
                "geometry. As a matrix it is Rz(euler_psi) Ry(euler_theta) Rx(euler_phi): a turn about the axis x "
                "of the frame, then about its axis y, then about its axis z, each counter-clockwise for an "
                "observer the axis points at",
    "euler_theta": "asin(2 (q0 q2 - q3 q1)), -pi/2 to pi/2",
    "euler_phi": "atan2(2 (q0 q1 + q2 q3), 1 - 2 (q1^2 + q2^2)), -pi to pi, periodic",
    "euler_psi": "atan2(2 (q0 q3 + q1 q2), 1 - 2 (q2^2 + q3^2)), -pi to pi, periodic",
    "measure": "r^2 sin(polar_theta) cos(euler_theta)",
}
EULER_FORCE_NAME = "cufep_spherical_euler_restraint"
#: how far a centre of mass is moved along an axis to measure the component of the vector between the two
#: centres along it with periodic distances (nm; SphericalEulerRestraint.create_force, vector_room)
VECTOR_OFFSET = 0.1


def optimal_rotation(reference: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The least-squares rotation of the points ``reference`` (n x 3) onto the points ``current`` (... x n x 3),
    each set about its centre of geometry and every point with the same weight, as Colvars computes it
    (colvartypes.cpp, ``build_correlation_matrix``, ``compute_overlap_matrix``, ``calc_optimal_rotation_impl``;
    the method of Coutsias, Seok and Dill, J. Comput. Chem. 2004, 25, 1849): ``(q, eigenvalues)``. q (... x 4,
    q0 >= 0) is the unit eigenvector of the largest eigenvalue of the overlap matrix S of
    C_ab = sum_i reference_ia current_ib, and turns ``reference`` onto ``current``; the four eigenvalues are in
    descending order. The rotation is unique where the first eigenvalue is larger than the second."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref = ref - ref.mean(axis=0)
    cur = cur - cur.mean(axis=-2, keepdims=True)
    c = np.einsum("ia,...ib->...ab", ref, cur)
    s = np.empty((*c.shape[:-2], 4, 4))
    s[..., 0, 0] = c[..., 0, 0] + c[..., 1, 1] + c[..., 2, 2]
    s[..., 1, 0] = s[..., 0, 1] = c[..., 1, 2] - c[..., 2, 1]
    s[..., 2, 0] = s[..., 0, 2] = c[..., 2, 0] - c[..., 0, 2]
    s[..., 3, 0] = s[..., 0, 3] = c[..., 0, 1] - c[..., 1, 0]
    s[..., 1, 1] = c[..., 0, 0] - c[..., 1, 1] - c[..., 2, 2]
    s[..., 2, 1] = s[..., 1, 2] = c[..., 0, 1] + c[..., 1, 0]
    s[..., 3, 1] = s[..., 1, 3] = c[..., 0, 2] + c[..., 2, 0]
    s[..., 2, 2] = -c[..., 0, 0] + c[..., 1, 1] - c[..., 2, 2]
    s[..., 3, 2] = s[..., 2, 3] = c[..., 1, 2] + c[..., 2, 1]
    s[..., 3, 3] = -c[..., 0, 0] - c[..., 1, 1] + c[..., 2, 2]
    values, vectors = np.linalg.eigh(s)
    q = vectors[..., :, -1]
    return np.where(q[..., :1] < 0.0, -q, q), values[..., ::-1]


def quaternion_matrix(q: np.ndarray) -> np.ndarray:
    """The rotation matrix (... x 3 x 3) of a unit quaternion (... x 4), as Colvars writes it (colvartypes.h,
    ``quaternion::rotation_matrix``): ``matrix @ v`` is v turned."""
    q0, q1, q2, q3 = (q[..., i] for i in range(4))
    rows = [[q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2.0 * (q1 * q2 - q0 * q3), 2.0 * (q0 * q2 + q1 * q3)],
            [2.0 * (q0 * q3 + q1 * q2), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2.0 * (q2 * q3 - q0 * q1)],
            [2.0 * (q1 * q3 - q0 * q2), 2.0 * (q0 * q1 + q2 * q3), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3]]
    return np.stack([np.stack(row, axis=-1) for row in rows], axis=-2)


def euler_angles(q: np.ndarray) -> np.ndarray:
    """The three Euler angles (... x 3: euler_theta, euler_phi, euler_psi; rad) of a unit quaternion (... x 4),
    by the expressions of Colvars (colvarcomp_rotations.cpp, ``euler_theta::calc_value``,
    ``euler_phi::calc_value``, ``euler_psi::calc_value``; the same three that BFEE3 writes as custom functions of
    the quaternion, configTemplate.py lines 608 to 616)."""
    q0, q1, q2, q3 = (q[..., i] for i in range(4))
    theta = np.arcsin(np.clip(2.0 * (q0 * q2 - q3 * q1), -1.0, 1.0))
    phi = np.arctan2(2.0 * (q0 * q1 + q2 * q3), 1.0 - 2.0 * (q1 * q1 + q2 * q2))
    psi = np.arctan2(2.0 * (q0 * q3 + q1 * q2), 1.0 - 2.0 * (q2 * q2 + q3 * q3))
    return np.stack([theta, phi, psi], axis=-1)


def _relative(q_host: np.ndarray, q_guest: np.ndarray) -> np.ndarray:
    """conj(q_host) q_guest: the rotation of the guest seen in the frame of the host."""
    a0, a1, a2, a3 = q_host[..., 0], -q_host[..., 1], -q_host[..., 2], -q_host[..., 3]
    b0, b1, b2, b3 = (q_guest[..., i] for i in range(4))
    return np.stack([a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3, a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
                     a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1, a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0], axis=-1)


def _wrapped(angle):
    """An angle, or a difference of two, in [-pi, pi)."""
    return (np.asarray(angle, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi


@dataclass
class SphericalEulerRestraint:
    """The six coordinates of LDDM as its paper and its reference program define them, each with a harmonic
    spring (``restraints.type: lddm`` in the scheme ``spherical_euler``). Lengths in nm, angles in rad, force
    constants in kJ/mol/nm^2 and kJ/mol/rad^2.

    The atoms (``host_atoms`` of the receptor, ``guest_atoms`` of the ligand; the order is that of the reference
    positions and of the weights) have reference positions (``host_reference``, ``guest_reference``: the bound
    state the angles are counted from) and weights (``host_weights``, ``guest_weights``: masses, for the two
    centres of mass only). The coordinates of a configuration, in the order ``EULER_COORDINATES``:

    * the frame: the receptor atoms are superposed on their reference positions by least squares, every atom
      with the same weight, about the centres of geometry (BFEE3 configTemplate.py lines 641 to 646, 709 to 726:
      ``centerReference on``, ``rotateReference on``, ``fittingGroup``; Colvars colvaratoms.cpp,
      ``calc_apply_roto_translation``). x, y, z below are the axes of the reference positions;
    * ``r``, ``polar_theta``, ``polar_phi``: the vector from the centre of mass of the receptor atoms to that of
      the ligand atoms (the paper: "the vector connecting the centers of mass of the protein and ligand"; Colvars
      ``distance`` and ``distanceDir`` take ``center_of_mass()``), in the frame: r its length,
      polar_theta = acos(-y / r) in [0, pi], polar_phi = atan2(z, x) in (-pi, pi] (configTemplate.py lines 681
      and 684, ``acos(-i2)`` and ``atan2(i3, i1)``; fileParser.py line 344). They are the spherical coordinates
      of the vector in the right-handed axes (x, z, -y), with -y the polar axis: the volume element is
      r^2 sin(polar_theta);
    * ``euler_theta``, ``euler_phi``, ``euler_psi``: the least-squares rotation of the reference positions of the
      ligand atoms onto the ligand atoms in the frame (:func:`optimal_rotation`), as the quaternion q
      (:func:`euler_angles`): euler_theta = asin(2 (q0 q2 - q3 q1)) in [-pi/2, pi/2],
      euler_phi = atan2(2 (q0 q1 + q2 q3), 1 - 2 (q1^2 + q2^2)) and
      euler_psi = atan2(2 (q0 q3 + q1 q2), 1 - 2 (q2^2 + q3^2)) in (-pi, pi]. The matrix of the rotation is
      Rz(euler_psi) Ry(euler_theta) Rx(euler_phi): a turn by euler_phi about the axis x of the frame, then by
      euler_theta about its axis y, then by euler_psi about its axis z, each counter-clockwise for an observer
      the axis points at. The volume element of the three is cos(euler_theta) (py_bar.py line 362 adds 90
      degrees to the centre of eulerTheta and takes the sine), and the whole of it is 8 pi^2.

    polar_phi, euler_phi and euler_psi are angles on the whole circle, and a spring acts on the difference
    brought into [-pi, pi) (Colvars: ``polarPhi`` with ``period 360``, ``eulerPhi`` and ``eulerPsi`` are periodic
    components). The superposition is that of the atoms as they are: a ligand with atoms that a symmetry of
    the molecule exchanges has several arrangements with other angles for the same pose.

    Where the sources leave a choice, and what was chosen:

    * the reference program has two definitions of the polar angles (``useOldCv``). The one written with
      ``distanceDir`` (lines 654 to 729) takes the vector between the two centres of mass, as the paper says and
      as ``r`` does; the other (lines 792 to 872, what its window sets unless "Use quaternion-based CVs" is
      ticked) takes the centre of mass of the ligand from the centre of geometry of the fitted receptor atoms,
      so that its two angles and ``r`` belong to two vectors. This class has the first;
    * the weights of the centres of mass are whatever masses are given: Colvars takes those of the engine, so
      with repartitioned hydrogen masses the repartitioned ones. The caller says which
      (:func:`choose_reference_atoms`).
    """

    host_atoms: tuple[int, ...]
    guest_atoms: tuple[int, ...]
    host_weights: tuple[float, ...]
    guest_weights: tuple[float, ...]
    host_reference: tuple[tuple[float, float, float], ...]
    guest_reference: tuple[tuple[float, float, float], ...]
    r0: float = 0.0
    polar_theta0: float = 0.0
    polar_phi0: float = 0.0
    euler_theta0: float = 0.0
    euler_phi0: float = 0.0
    euler_psi0: float = 0.0
    k_r: float = K_R_DEFAULT
    k_polar_theta: float = K_ANGLE_DEFAULT
    k_polar_phi: float = K_ANGLE_DEFAULT
    k_euler_theta: float = K_ANGLE_DEFAULT
    k_euler_phi: float = K_ANGLE_DEFAULT
    k_euler_psi: float = K_ANGLE_DEFAULT

    def __post_init__(self) -> None:
        self.host_atoms = tuple(int(i) for i in self.host_atoms)
        self.guest_atoms = tuple(int(i) for i in self.guest_atoms)
        self.host_weights = tuple(float(w) for w in self.host_weights)
        self.guest_weights = tuple(float(w) for w in self.guest_weights)
        self.host_reference = tuple(tuple(float(x) for x in row) for row in self.host_reference)
        self.guest_reference = tuple(tuple(float(x) for x in row) for row in self.guest_reference)
        for name, atoms, weights, reference in (
                ("receptor", self.host_atoms, self.host_weights, self.host_reference),
                ("ligand", self.guest_atoms, self.guest_weights, self.guest_reference)):
            if len(atoms) < 3 or len(set(atoms)) != len(atoms):
                raise RestraintError(f"the {name} needs three or more different atoms for its orientation")
            if len(weights) != len(atoms) or len(reference) != len(atoms) or any(len(row) != 3 for row in reference):
                raise RestraintError(f"the {name} atoms need a weight and a reference position each")
            if not all(w > 0.0 for w in weights):
                raise RestraintError(f"the weights of the {name} atoms must be positive")
        if set(self.host_atoms) & set(self.guest_atoms):
            raise RestraintError("an atom cannot be of the receptor and of the ligand")
        # what every evaluation uses: the reference positions about their centres of geometry, the weights as shares
        self._host = np.array(self.host_atoms, dtype=int)
        self._guest = np.array(self.guest_atoms, dtype=int)
        reference = np.array(self.host_reference, dtype=float)
        self._host_reference = reference - reference.mean(axis=0)
        reference = np.array(self.guest_reference, dtype=float)
        self._guest_reference = reference - reference.mean(axis=0)
        self._host_share = np.array(self.host_weights) / np.sum(self.host_weights)
        self._guest_share = np.array(self.guest_weights) / np.sum(self.guest_weights)

    # -- geometry ---------------------------------------------------------------
    def centres(self) -> np.ndarray:
        """The six reference values, in the order ``EULER_COORDINATES``."""
        return np.array([self.r0, self.polar_theta0, self.polar_phi0, self.euler_theta0, self.euler_phi0,
                         self.euler_psi0])

    def springs(self) -> np.ndarray:
        """The six force constants, in the order ``EULER_COORDINATES``."""
        return np.array([self.k_r, self.k_polar_theta, self.k_polar_phi, self.k_euler_theta, self.k_euler_phi,
                         self.k_euler_psi])

    def geometry(self, host_xyz: np.ndarray, guest_xyz: np.ndarray) -> dict:
        """The six coordinates (``values``, ... x 6) of receptor atoms at ``host_xyz`` (... x atoms x 3) and
        ligand atoms at ``guest_xyz``, with what they are made of: the quaternions of the two least-squares
        rotations from the reference positions (``q_host``, ``q_guest``), the eigenvalues that say whether each
        is unique (``eigen_host``, ``eigen_guest``; :func:`optimal_rotation`), the vector between the centres of
        mass as it is (``d``) and in the frame of the receptor (``u``)."""
        host_xyz, guest_xyz = np.asarray(host_xyz, dtype=float), np.asarray(guest_xyz, dtype=float)
        q_host, eigen_host = optimal_rotation(self._host_reference, host_xyz)
        q_guest, eigen_guest = optimal_rotation(self._guest_reference, guest_xyz)
        d = (np.einsum("i,...ia->...a", self._guest_share, guest_xyz)
             - np.einsum("i,...ia->...a", self._host_share, host_xyz))
        u = np.einsum("...ba,...b->...a", quaternion_matrix(q_host), d)          # the vector in the frame
        r = np.linalg.norm(u, axis=-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            polar_theta = np.arccos(np.clip(-u[..., 1] / r, -1.0, 1.0))
        polar_phi = np.arctan2(u[..., 2], u[..., 0])
        euler = euler_angles(_relative(q_host, q_guest))
        values = np.stack([r, polar_theta, polar_phi, euler[..., 0], euler[..., 1], euler[..., 2]], axis=-1)
        return {"values": values, "q_host": q_host, "q_guest": q_guest, "eigen_host": eigen_host,
                "eigen_guest": eigen_guest, "d": d, "u": u}

    def values(self, positions: np.ndarray) -> np.ndarray:
        """The six coordinates for positions of shape (..., n_atoms, 3), the ligand written in the periodic image
        that is meant (:func:`euler_coordinates_of_frames` brings it there)."""
        positions = np.asarray(positions, dtype=float)
        return self.geometry(positions[..., self._host, :], positions[..., self._guest, :])["values"]

    def deviations(self, values: np.ndarray) -> np.ndarray:
        """The six coordinates less their reference values, the angles on the whole circle in [-pi, pi)."""
        d = np.asarray(values, dtype=float) - self.centres()
        periodic = np.array(EULER_PERIODIC)
        d[..., periodic] = _wrapped(d[..., periodic])
        return d

    def energy(self, positions: np.ndarray) -> np.ndarray:
        """Restraint energy (kJ/mol, coefficient 1)."""
        d = self.deviations(self.values(positions))
        return 0.5 * np.sum(self.springs() * d * d, axis=-1)

    def gradients(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The six coordinates of one configuration (n_atoms x 3) and the derivative of each by the position of
        every atom (6 x n_atoms x 3; nm and rad per nm), through the two centres of mass and through the two
        least-squares rotations.

        A least-squares rotation R of points a_i onto points y_i (both about their centres of geometry) has
        sum_i (R a_i) x y_i = 0. Moving the points by dy_i turns it by the small vector w that solves
        G w = sum_i (R a_i) x dy_i, G = sum_i [(R a_i . y_i) 1 - (R a_i) y_i^T], so a number that changes by
        h . w with the turn has the derivative (G^-1 h) x (R a_i) by y_i. The frame turns with the receptor:
        the vector u = R_host^T d changes by R_host^T (dd - w_host x d), and the rotation of the ligand in the
        frame turns by R_host^T (w_guest - w_host), which changes the Euler angles by the rows of the inverse
        of the matrix whose columns are the three axes of their turns."""
        x = np.asarray(positions, dtype=float)
        if x.ndim != 2:
            raise ValueError("the derivatives are those of one configuration (n_atoms x 3)")
        host_xyz, guest_xyz = x[self._host], x[self._guest]
        g = self.geometry(host_xyz, guest_xyz)
        values, d, u = g["values"], g["d"], g["u"]
        turn_host, turn_guest = quaternion_matrix(g["q_host"]), quaternion_matrix(g["q_guest"])
        out = np.zeros((6, *x.shape))

        def stiffness(reference, xyz, turn):
            turned = reference @ turn.T                                   # R a_i
            y = xyz - xyz.mean(axis=0)
            return turned, np.sum(turned * y) * np.eye(3) - turned.T @ y

        host_turned, host_g = stiffness(self._host_reference, host_xyz, turn_host)
        guest_turned, guest_g = stiffness(self._guest_reference, guest_xyz, turn_guest)
        host_share, guest_share = self._host_share[:, None], self._guest_share[:, None]
        r = values[0]
        # r, polar_theta, polar_phi: by the vector u in the frame
        sin_theta = np.sin(values[1])
        by_u = (u / r,
                (np.array([0.0, 1.0, 0.0]) / r - u[1] * u / r ** 3) / sin_theta,
                np.array([-u[2], 0.0, u[0]]) / (u[0] ** 2 + u[2] ** 2))
        for k, slope in enumerate(by_u):
            along = turn_host @ slope                                     # the slope by d, as the atoms are written
            out[k, self._guest] = guest_share * along
            out[k, self._host] = -host_share * along
            if k:                                                         # (the length does not turn with the frame)
                out[k, self._host] += np.cross(np.linalg.solve(host_g, np.cross(along, d)), host_turned)
        # euler_theta, euler_phi, euler_psi: by a small turn of the rotation of the ligand in the frame
        theta, _phi, psi = values[3], values[4], values[5]
        by_turn = (np.array([-np.sin(psi), np.cos(psi), 0.0]),
                   np.array([np.cos(psi), np.sin(psi), 0.0]) / np.cos(theta),
                   np.array([np.cos(psi) * np.tan(theta), np.sin(psi) * np.tan(theta), 1.0]))
        for k, slope in enumerate(by_turn, start=3):
            h = turn_host @ slope
            out[k, self._guest] = np.cross(np.linalg.solve(guest_g, h), guest_turned)
            out[k, self._host] = -np.cross(np.linalg.solve(host_g, h), host_turned)
        return values, out

    def energy_and_gradient(self, positions: np.ndarray) -> tuple[float, np.ndarray]:
        """The restraint energy of one configuration (kJ/mol, coefficient 1) and its derivative by the position
        of every atom (n_atoms x 3, kJ/mol/nm): the force on an atom is minus its row."""
        values, slopes = self.gradients(positions)
        deviation = self.deviations(values)
        pull = self.springs() * deviation
        return float(0.5 * np.sum(pull * deviation)), np.einsum("k,kia->ia", pull, slopes)

    # -- force ------------------------------------------------------------------
    def create_force(self, parts: bool = False, particles: int | None = None) -> mm.CustomCVForce:
        """The restraint as a force of stock OpenMM, scaled by ``lambda_restraints``: a ``CustomCVForce`` whose
        energy is that of :meth:`energy` in the 23 numbers that forces of OpenMM give of a configuration.
        ``particles``: the number of particles of the System the force is for (OpenMM asks a force of a rotation
        for a reference position of every particle of the System: twenty such lists, 44 MB of the written System
        for 60,000 particles); without it, one more than the highest atom of the restraint.

        * A least-squares rotation: ``OrientationRestraintForce`` has the energy 2 k sin^2(angle / 2) of the
          least-squares rotation of its particles from its reference positions, which is 2 k (1 - q0^2) of the
          quaternion q of that rotation. Against reference positions turned by a unit quaternion p it is
          2 k (1 - (q . p)^2). Ten such forces, p the four unit vectors and the six sums of two of them over
          sqrt(2), give the ten products q_i q_j, and with them the matrix of the rotation, which is made of
          those products alone (:func:`quaternion_matrix`). Ten on the receptor atoms and ten on the ligand
          atoms: the rotation of the ligand in the frame of the receptor is R_host^T R_guest, and its Euler
          angles are those of :func:`euler_angles` written with the elements of the matrix.
        * The vector between the centres of mass: three ``CustomCentroidBondForce`` between the two groups of
          atoms with their weights, one for each component, as the periodic displacement of the two centres:
          with d the periodic distance of the centres and D that of the first centre moved by ``VECTOR_OFFSET``
          along an axis, the component along that axis is (d^2 + offset^2 - D^2) / (2 offset), and with the
          centre moved the other way (D^2 - d^2 - offset^2) / (2 offset). The one whose D is the shorter is
          taken. Its two distances are of one periodic image, and the component is right, where
          :func:`vector_room` is positive (in a rectangular cell wherever the periodic displacement is).

        The centroid force makes one molecule of the receptor atoms and the ligand for OpenMM (the atoms of the
        groups of a bond are tied), so that both are moved together where a platform lays molecules into the
        cell and where a barostat scales their places. ``parts``: the staged schedule switches on the two
        parts of Boresch's six coordinates; this scheme has no such parts."""
        if parts:
            raise RestraintError(f"the coordinates {SPHERICAL_EULER} have no two parts to switch on one after the "
                                 "other (alchemy.restraint_schedule: staged is of Boresch's six coordinates)")
        products = [(i, j) for i in range(4) for j in range(i, 4)]
        if particles is None:
            particles = max(*self.host_atoms, *self.guest_atoms) + 1

        def rotation(tag: str) -> str:
            """The definitions of the nine elements of a rotation matrix by the energies of its ten forces."""
            # (a definition is read after those that follow it: the squares last)
            text = "".join(f"{tag}q{i}{j} = 1 - {tag}e{i}{j} / 2 - ({tag}q{i}{i} + {tag}q{j}{j}) / 2; "
                           for i, j in products if i != j)
            text += "".join(f"{tag}q{i}{i} = 1 - {tag}e{i}{i} / 2; " for i in range(4))
            q = lambda i, j: f"{tag}q{i}{j}"                                                   # noqa: E731
            return (f"{tag}xx = {q(0, 0)} + {q(1, 1)} - {q(2, 2)} - {q(3, 3)}; "
                    f"{tag}yy = {q(0, 0)} - {q(1, 1)} + {q(2, 2)} - {q(3, 3)}; "
                    f"{tag}zz = {q(0, 0)} - {q(1, 1)} - {q(2, 2)} + {q(3, 3)}; "
                    f"{tag}xy = 2 * ({q(1, 2)} - {q(0, 3)}); {tag}xz = 2 * ({q(0, 2)} + {q(1, 3)}); "
                    f"{tag}yx = 2 * ({q(0, 3)} + {q(1, 2)}); {tag}yz = 2 * ({q(2, 3)} - {q(0, 1)}); "
                    f"{tag}zx = 2 * ({q(1, 3)} - {q(0, 2)}); {tag}zy = 2 * ({q(0, 1)} + {q(2, 3)}); " + text)

        def in_frame(a: str, b: str) -> str:
            """Element (a, b) of R_host^T R_guest."""
            return " + ".join(f"h{c}{a} * g{c}{b}" for c in "xyz")

        k, c = [float(v) for v in self.springs()], [float(v) for v in self.centres()]
        twopi = repr(2.0 * float(np.pi))
        energy = (
            f"{LAMBDA_RESTRAINTS} * 0.5 * ({k[0]!r} * (r - {c[0]!r})^2 + {k[1]!r} * (pt - {c[1]!r})^2"
            f" + {k[2]!r} * dpp^2 + {k[3]!r} * (et - {c[3]!r})^2 + {k[4]!r} * dep^2 + {k[5]!r} * des^2); "
            f"dpp = xpp - floor(xpp / {twopi} + 0.5) * {twopi}; xpp = atan2(uz, ux) - {c[2]!r}; "
            f"dep = xep - floor(xep / {twopi} + 0.5) * {twopi}; xep = atan2(mzy, mzz) - {c[4]!r}; "
            f"des = xes - floor(xes / {twopi} + 0.5) * {twopi}; xes = atan2(myx, mxx) - {c[5]!r}; "
            "pt = acos(min(1, max(-1, -uy / r))); et = asin(min(1, max(-1, -mzx))); "
            "r = sqrt(dx * dx + dy * dy + dz * dz); "
            "ux = hxx * dx + hyx * dy + hzx * dz; uy = hxy * dx + hyy * dy + hzy * dz; "
            "uz = hxz * dx + hyz * dy + hzz * dz; "
            f"mzx = {in_frame('z', 'x')}; mzy = {in_frame('z', 'y')}; mzz = {in_frame('z', 'z')}; "
            f"myx = {in_frame('y', 'x')}; mxx = {in_frame('x', 'x')}; "
            + rotation("h") + rotation("g")).rstrip("; ")
        force = mm.CustomCVForce(energy)
        force.setName(EULER_FORCE_NAME)
        force.addGlobalParameter(LAMBDA_RESTRAINTS, 1.0)
        offset = float(VECTOR_OFFSET)
        for axis, moved in (("x", "x1 {0} {1!r}, y1, z1"), ("y", "x1, y1 {0} {1!r}, z1"),
                            ("z", "x1, y1, z1 {0} {1!r}")):
            # (from the centre moved forwards where that is the shorter of the two distances, else backwards)
            component = mm.CustomCentroidBondForce(2, (
                f"select(step(back - forth), (d2 + {offset * offset!r} - forth) / {2 * offset!r}, "
                f"(back - d2 - {offset * offset!r}) / {2 * offset!r}); d2 = distance(g1, g2)^2; "
                f"forth = pointdistance({moved.format('+', offset)}, x2, y2, z2)^2; "
                f"back = pointdistance({moved.format('-', offset)}, x2, y2, z2)^2"))
            component.addGroup([int(i) for i in self.host_atoms], list(self.host_weights))
            component.addGroup([int(i) for i in self.guest_atoms], list(self.guest_weights))
            component.addBond([0, 1], [])
            component.setUsesPeriodicBoundaryConditions(True)
            force.addCollectiveVariable(f"d{axis}", component)
        unit = np.eye(4)
        for tag, atoms, reference in (("h", self.host_atoms, self._host_reference),
                                      ("g", self.guest_atoms, self._guest_reference)):
            for i, j in products:
                p = unit[i] if i == j else (unit[i] + unit[j]) / np.sqrt(2.0)
                turned = reference @ quaternion_matrix(p).T
                # (the reference positions of an OrientationRestraintForce are one for every particle of the System)
                everywhere = [mm.Vec3(0.0, 0.0, 0.0)] * int(particles)
                for atom, row in zip(atoms, turned, strict=True):
                    everywhere[atom] = mm.Vec3(*row)
                force.addCollectiveVariable(f"{tag}e{i}{j}", mm.OrientationRestraintForce(
                    1.0, everywhere, [int(a) for a in atoms]))
        force.setForceGroup(RESTRAINT_GROUP)
        return force

    # -- standard state ----------------------------------------------------------
    def release_free_energy(self, temperature_K: float, method: str = "numerical") -> float:
        """Free energy (kJ/mol) of releasing the restraint on the decoupled ligand into the standard-state
        volume: ``-kT ln(8 pi^2 V0 / Z)``, V0 the volume of 1 mol/L and 8 pi^2 the whole of the orientations.
        Negative.

        ``numerical``: Z is the integral of exp(-U / kT) over the six coordinates with the volume element
        r^2 sin(polar_theta) cos(euler_theta): r from 0, polar_theta from 0 to pi, euler_theta from -pi/2 to
        pi/2 and the three angles on the whole circle over all of it (the six are separable).
        ``analytical``: the limit of stiff springs that the reference program computes (py_bar.py lines 362 to
        374; eq. 1 of the paper): Z = r0^2 sin(polar_theta0) cos(euler_theta0) (2 pi kT)^3 / sqrt(product of
        the six force constants)."""
        from cufep.alchemy.restraints import STANDARD_VOLUME_NM3

        kt = R_GAS * temperature_K
        if method == "analytical":
            z = (self.r0 ** 2 * np.sin(self.polar_theta0) * np.cos(self.euler_theta0) * (2.0 * np.pi * kt) ** 3
                 / np.sqrt(np.prod(self.springs())))
        elif method == "numerical":
            from scipy import integrate

            beta = 1.0 / kt

            def integral(weight, k, centre, low, high):
                inside = [centre] if low < centre < high else None
                return integrate.quad(lambda q: weight(q) * np.exp(-0.5 * beta * k * (q - centre) ** 2), low, high,
                                      points=inside, limit=200)[0]

            z = integral(lambda r: r * r, self.k_r, self.r0, 0.0, self.r0 + 12.0 * np.sqrt(kt / self.k_r))
            z *= integral(np.sin, self.k_polar_theta, self.polar_theta0, 0.0, np.pi)
            z *= integral(np.cos, self.k_euler_theta, self.euler_theta0, -0.5 * np.pi, 0.5 * np.pi)
            for k in (self.k_polar_phi, self.k_euler_phi, self.k_euler_psi):
                z *= integral(lambda q: 1.0, k, 0.0, -np.pi, np.pi)
        else:
            raise ValueError("method must be 'numerical' or 'analytical'")
        return float(-kt * np.log(8.0 * np.pi ** 2 * STANDARD_VOLUME_NM3 / z))

    # -- record -------------------------------------------------------------------
    def to_dict(self) -> dict:
        d = asdict(self)
        for key in ("host_atoms", "guest_atoms", "host_weights", "guest_weights"):
            d[key] = list(d[key])
        for key in ("host_reference", "guest_reference"):
            d[key] = [list(row) for row in d[key]]
        return {"type": "lddm", "coordinates": SPHERICAL_EULER, "version": COORDINATE_VERSIONS[SPHERICAL_EULER],
                "conventions": EULER_CONVENTIONS, **d}

    @classmethod
    def from_dict(cls, d: dict) -> "SphericalEulerRestraint":
        if d.get("coordinates") != SPHERICAL_EULER or d.get("version") != COORDINATE_VERSIONS[SPHERICAL_EULER]:
            raise RestraintError(f"the record is not of the coordinates {SPHERICAL_EULER}, version "
                                 f"{COORDINATE_VERSIONS[SPHERICAL_EULER]}: it names {d.get('coordinates')!r}, "
                                 f"version {d.get('version')!r}")
        if d.get("conventions") != EULER_CONVENTIONS:
            raise RestraintError(f"the record of the coordinates {SPHERICAL_EULER} was written with other "
                                 "conventions than this version has")
        return cls(**{key: value for key, value in d.items()
                      if key not in ("type", "coordinates", "version", "conventions")})


def angles_not_unique(restraint: SphericalEulerRestraint, positions: np.ndarray, tolerance: float = 1.0e-6) -> list:
    """Which of the five angles of the scheme ``spherical_euler`` are not determined by the configurations
    ``positions`` (... x n_atoms x 3), each with the reason and the number of configurations: a list of
    ``{"angles", "reason", "configurations"}``, empty where every angle is determined everywhere.

    An angle is not determined where the number it hangs on is zero; ``tolerance`` is how near zero that is
    told (a relative gap of eigenvalues, a sine, a cosine, a length in nm), for the rounding of the numbers
    and not as a level of what is good enough: how far the frames of an MD are from these places is given as
    numbers (:func:`uniqueness_numbers`)."""
    return not_unique_by(uniqueness_numbers(restraint, positions), tolerance)


def not_unique_by(numbers: dict, tolerance: float = 1.0e-6) -> list:
    """:func:`angles_not_unique` of the numbers of :func:`uniqueness_numbers` (or of
    :func:`euler_coordinates_and_uniqueness_of_frames`)."""
    cases = (
        ("receptor_rotation_gap", list(EULER_COORDINATES[1:]),
         "the least-squares rotation of the receptor atoms onto their reference positions is not unique (the two "
         "largest eigenvalues of the overlap matrix are equal): the atoms, or their reference positions, lie on a "
         "line, or in an arrangement that two rotations fit alike; the frame of the five angles is not defined"),
        ("ligand_rotation_gap", list(EULER_COORDINATES[3:]),
         "the least-squares rotation of the ligand atoms onto their reference positions is not unique (the two "
         "largest eigenvalues of the overlap matrix are equal): the atoms, or their reference positions, lie on a "
         "line, or in an arrangement that two rotations fit alike"),
        ("r", ["polar_theta", "polar_phi"],
         "the two centres of mass are at one place: the vector between them has no direction"),
        ("sin_polar_theta", ["polar_phi"],
         "the vector between the centres of mass lies on the polar axis (the axis y of the frame): polar_phi is "
         "the angle about that axis and has no value there"),
        ("cos_euler_theta", ["euler_phi", "euler_psi"],
         "euler_theta is 90 or -90 degrees: the turns of euler_phi and of euler_psi are about one axis there, "
         "and only euler_phi - euler_psi (at 90) or euler_phi + euler_psi (at -90) is determined"),
    )
    found = []
    for key, angles, reason in cases:
        n = int(np.count_nonzero(~(np.asarray(numbers[key]) > tolerance)))
        if n:
            found.append({"angles": angles, "reason": reason, "configurations": n})
    return found


def uniqueness_numbers(restraint: SphericalEulerRestraint, positions: np.ndarray) -> dict:
    """The numbers that are zero where an angle of the scheme ``spherical_euler`` is not determined, for
    configurations ``positions`` (... x n_atoms x 3): ``receptor_rotation_gap`` and ``ligand_rotation_gap``
    (the two largest eigenvalues of the overlap matrix of each least-squares rotation, their difference over
    the largest; 0 where the largest is not positive), ``r`` (nm), ``sin_polar_theta`` and ``cos_euler_theta``.
    Numbers without a verdict."""
    positions = np.asarray(positions, dtype=float)
    return _uniqueness(restraint.geometry(positions[..., restraint._host, :], positions[..., restraint._guest, :]))


def _uniqueness(geometry: dict) -> dict:
    """:func:`uniqueness_numbers` of what :meth:`SphericalEulerRestraint.geometry` gives."""
    def gap(eigen):
        top = eigen[..., 0]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(top > 0.0, (top - eigen[..., 1]) / top, 0.0)

    values = geometry["values"]
    return {"receptor_rotation_gap": gap(geometry["eigen_host"]), "ligand_rotation_gap": gap(geometry["eigen_guest"]),
            "r": values[..., 0], "sin_polar_theta": np.sin(values[..., 1]), "cos_euler_theta": np.cos(values[..., 3])}


def euler_coordinates_of_frames(restraint: SphericalEulerRestraint, frames_nm, frame_atoms, frame_boxes) -> np.ndarray:
    """The six coordinates of the scheme ``spherical_euler`` in every frame (frames x 6; nm and rad).
    ``frames_nm`` holds the atoms ``frame_atoms`` of the System, whole molecules in whatever image they are
    written: the ligand is taken in the image whose centre of mass is the periodic displacement from that of the
    receptor atoms (:func:`cufep.alchemy.lrc.minimum_image`, as a periodic force of OpenMM measures it). The
    receptor atoms are taken as they are written: they are of one molecule (:func:`choose_reference_atoms`)."""
    return euler_coordinates_and_uniqueness_of_frames(restraint, frames_nm, frame_atoms, frame_boxes)[0]


def euler_coordinates_and_uniqueness_of_frames(restraint: SphericalEulerRestraint, frames_nm, frame_atoms,
                                               frame_boxes) -> tuple[np.ndarray, dict]:
    """:func:`euler_coordinates_of_frames` and, of the same frames, the numbers of :func:`uniqueness_numbers`."""
    host_xyz, guest_xyz = _in_one_image(restraint, frames_nm, frame_atoms, frame_boxes)
    geometry = restraint.geometry(host_xyz, guest_xyz)
    return geometry["values"], _uniqueness(geometry)


def vector_room(r, boxes_nm) -> np.ndarray:
    """How much shorter the vector between the two centres of mass (its length ``r``, nm, one per configuration)
    is than half the shortest of the three lengths that OpenMM rounds a periodic displacement by (the diagonal
    of the cell in its reduced form; ``boxes_nm``: one cell for all or one each), less ``VECTOR_OFFSET`` (nm).
    The force of the scheme ``spherical_euler`` measures the components of the vector with periodic distances
    from a centre moved by that offset (:meth:`SphericalEulerRestraint.create_force`): where this number is
    positive, neither the vector nor the moved one is rounded, and the components are right."""
    boxes = np.asarray(boxes_nm, dtype=float).reshape(-1, 3, 3)
    shortest = np.minimum(np.minimum(boxes[:, 0, 0], boxes[:, 1, 1]), boxes[:, 2, 2])
    return 0.5 * shortest - np.asarray(r, dtype=float) - VECTOR_OFFSET


def _in_one_image(restraint: SphericalEulerRestraint, frames_nm, frame_atoms, frame_boxes) -> tuple:
    """The receptor atoms and the ligand atoms of every frame (frames x atoms x 3 each), the ligand moved as a
    whole into the image next to the receptor atoms."""
    from cufep.alchemy.lrc import minimum_image

    row = {int(a): i for i, a in enumerate(np.asarray(frame_atoms, dtype=int))}
    missing = [a for a in (*restraint.host_atoms, *restraint.guest_atoms) if a not in row]
    if missing:
        raise RestraintError(f"the frames hold no positions of the atoms {missing[:5]} of the restraint")
    frames = np.asarray(frames_nm, dtype=float)
    host_xyz = frames[:, [row[a] for a in restraint.host_atoms], :]
    guest_xyz = frames[:, [row[a] for a in restraint.guest_atoms], :].copy()
    boxes = np.asarray(frame_boxes, dtype=float).reshape(-1, 3, 3)
    written = (np.einsum("i,fia->fa", restraint._guest_share, guest_xyz)
               - np.einsum("i,fia->fa", restraint._host_share, host_xyz))
    for f in range(frames.shape[0]):
        guest_xyz[f] += minimum_image(written[f][None], boxes[min(f, len(boxes) - 1)])[0] - written[f]
    return host_xyz, guest_xyz


def choose_reference_atoms(topology, positions_nm, ligand_atoms, protein_atoms, masses) -> tuple:
    """The receptor atoms and the ligand atoms of the scheme ``spherical_euler`` with their reference positions
    and weights, from the prepared complex (its OpenMM topology and positions, nm; ``masses``: one per atom of
    the System): ``(restraint without reference values, record)``.

    * the ligand: every atom of it that is not a hydrogen, in the order of the System (BFEE3 fileParser.py,
      ``saveNDX`` with ``nonHydrogen=True``);
    * the receptor: every atom that is not a hydrogen of one chain of the protein, the chain with the atom
      nearest to such a ligand atom. BFEE3 takes the atoms the user selects as the protein; one chain is cuFEP's
      own, because a periodic System of OpenMM keeps each molecule in an image of its own and the least-squares
      superposition is of the atoms as they are written;
    * the reference positions: those of the prepared complex (BFEE3: ``complex.xyz``, the structure it is
      given);
    * the weights: ``masses`` (Colvars: the masses of the engine).

    Raises :class:`RestraintError` for a ligand with fewer than three such atoms or with them on a line (its
    orientation is not defined), and for a chain with fewer than three."""
    x = np.asarray(positions_nm, dtype=float)
    atoms = list(topology.atoms())
    protein = {int(i) for i in protein_atoms}

    def heavy(atom) -> bool:
        return atom.element is not None and atom.element.symbol != "H"

    guest = sorted(int(i) for i in ligand_atoms if heavy(atoms[int(i)]))
    if len(guest) < 3:
        raise RestraintError("the ligand has fewer than three heavy atoms: its orientation cannot be restrained")
    _axes_of_ligand, variance = _axes(x[guest])
    if variance[1] < 1.0e-4 * variance[0] or variance[1] < 1.0e-6:
        raise RestraintError("the heavy atoms of the ligand lie on a line: its orientation is not defined")
    by_chain: dict[int, list[int]] = {}
    for atom in atoms:
        if atom.index in protein and heavy(atom):
            by_chain.setdefault(atom.residue.chain.index, []).append(atom.index)
    if not by_chain:
        raise RestraintError("the receptor has no heavy atom")

    def nearest(chain: int) -> float:
        return float(np.linalg.norm(x[by_chain[chain]][:, None, :] - x[guest][None, :, :], axis=2).min())

    chain = min(by_chain, key=lambda c: (nearest(c), c))
    host = sorted(by_chain[chain])
    if len(host) < 3:
        raise RestraintError("the chain of the receptor at the ligand has fewer than three heavy atoms")
    masses = np.asarray(masses, dtype=float)
    restraint = SphericalEulerRestraint(tuple(host), tuple(guest), tuple(masses[host]), tuple(masses[guest]),
                                        tuple(map(tuple, x[host])), tuple(map(tuple, x[guest])))
    record = {"rule": "heavy atoms of the chain at the ligand and of the ligand", "coordinates": SPHERICAL_EULER,
              "version": COORDINATE_VERSIONS[SPHERICAL_EULER], "chain": atoms[host[0]].residue.chain.id,
              "receptor_heavy_atoms": len(host), "ligand_heavy_atoms": len(guest),
              "weights": "the masses of the System", "reference": "the prepared complex"}
    return restraint, record


#: the bins of the circle in which the highest peak of an angle on the whole circle is looked for
PEAK_BINS = 36


def fit_euler_spring(samples, temperature_K: float, periodic: bool = False) -> dict:
    """The spring of one coordinate of the scheme ``spherical_euler``: the fit of :func:`fit_spring` at the highest
    peak of the distribution, with ``peaks``, where its maxima are (those ``maxima`` counts, :func:`maxima_of`;
    in ascending order), and for a distribution with several ``of_peak``: the borders of the highest peak and
    the number of samples between them, which are the samples of the fit.

    The highest peak is the fullest of ``PEAK_BINS`` bins (of the circle; of the range of the samples of a
    coordinate with ends). An angle on the whole circle is laid out about the middle of that bin before the fit,
    so ``low`` and ``high`` of such an angle can lie beyond pi. The borders of a peak are those of the wells of a
    torsion (:func:`cufep.analysis.exchange_tracking.find_wells`).

    The paper fits "the curve with a quadratic function" and says nothing of a distribution with several peaks;
    its reference program fits at the fullest bin (:func:`reference_program_spring`). Taking the samples of the
    highest peak alone is cuFEP's own: the bins of ``fit_spring`` are half the standard deviation of its samples
    wide, and through all samples of two peaks they give the spring of neither."""
    from cufep.analysis.exchange_tracking import find_wells

    x = np.asarray(samples, dtype=float).ravel()
    if len(x) < 2 or not np.ptp(x) > 0.0:
        return fit_spring(x, temperature_K)                              # (raises: nothing to fit)
    span = 2.0 * np.pi if periodic else float(np.ptp(x))
    start = 0.0 if periodic else float(x.min())
    # every sample on a circle: an angle on its own circle, a coordinate with ends on half of one, whose other
    # half is empty (maxima_of)
    on_circle = np.mod(x, 2.0 * np.pi) if periodic else (x - start) / span * np.pi
    wells = find_wells(on_circle)
    counts, edges = np.histogram(on_circle, bins=PEAK_BINS, range=(0.0, 2.0 * np.pi if periodic else np.pi))
    peak = 0.5 * (edges[np.argmax(counts)] + edges[np.argmax(counts) + 1])
    back = (lambda c: float(_wrapped(c))) if periodic else (lambda c: float(start + c / np.pi * span))
    mine, of_peak = np.ones(len(x), dtype=bool), None
    if len(wells["centres"]) > 1 and periodic:
        borders = np.array(wells["borders"])
        low = borders[np.searchsorted(borders, peak) - 1]                # (below the first: the last, round the circle)
        high = borders[np.searchsorted(borders, peak) % len(borders)]
        mine = np.mod(on_circle - low, 2.0 * np.pi) < np.mod(high - low, 2.0 * np.pi)
        of_peak = {"low": back(low), "high": back(high), "samples": int(mine.sum())}
    elif len(wells["centres"]) > 1:
        # (the borders on the line; the one in the empty half of the circle is the two ends of the line)
        borders = np.array([0.0, *[b for b in wells["borders"] if b <= np.pi], np.inf])
        low, high = borders[np.searchsorted(borders, peak, side="right") - 1], borders[
            np.searchsorted(borders, peak, side="right")]
        mine = (on_circle >= low) & (on_circle < high)
        of_peak = {"low": back(low), "high": back(min(high, np.pi)), "samples": int(mine.sum())}
    fit = fit_spring(back(peak) + _wrapped(x[mine] - back(peak)) if periodic else x[mine], temperature_K)
    if periodic:
        fit["centre"] = float(_wrapped(fit["centre"]))
    fit["peaks"] = sorted(back(c) for c in wells["centres"])
    fit["maxima"] = len(fit["peaks"])
    if of_peak is not None:
        fit["of_peak"] = of_peak
    return fit


def fitted_euler_restraint(restraint: SphericalEulerRestraint, values: np.ndarray, temperature_K: float,
                           trajectory=None, fixed: tuple[float, float] | None = None) -> tuple:
    """``restraint`` with its six reference values and springs fitted to the coordinates of the unrestrained
    complex (``values``: frames x 6, :func:`euler_coordinates_of_frames`), and the record of every fit:
    :func:`fit_euler_spring` with the name of the coordinate, its unit, whether it is on the whole circle, the
    temperature and the number of frames. ``trajectory`` (one number per frame): the independent trajectories
    the frames are of; the record then has the fit of each alone (``trajectories``; the reason where one cannot
    be fitted) and the largest difference between them of the centre and of the force constant
    (``between_trajectories``; numbers without a verdict). ``fixed``: the force constants of the distance and of
    the five angles (kJ/mol/nm^2, kJ/mol/rad^2) in place of the fitted ones; the centres are the fitted ones
    either way."""
    from dataclasses import replace

    values = np.asarray(values, dtype=float)
    which = None if trajectory is None else np.asarray(trajectory).ravel()
    fits = []
    for i, (name, periodic) in enumerate(zip(EULER_COORDINATES, EULER_PERIODIC, strict=True)):
        fit = {"coordinate": name, "unit": "nm" if i == 0 else "rad", "energy_unit": "kJ/mol", "periodic": periodic,
               "temperature_K": float(temperature_K), "frames": int(values.shape[0]),
               **fit_euler_spring(values[:, i], temperature_K, periodic)}
        if which is not None:
            alone = []
            for t in np.unique(which):
                mine = values[which == t, i]
                entry = {"trajectory": int(t), "frames": int(len(mine))}
                try:
                    one = fit_euler_spring(mine, temperature_K, periodic)
                    entry.update(centre=one["centre"], k=one["k"])
                except RestraintError as exc:
                    entry.update(centre=None, k=None, reason=str(exc))
                alone.append(entry)
            fit["trajectories"] = alone
            fitted = [entry for entry in alone if entry["k"] is not None]
            if len(fitted) > 1:
                centres = np.array([entry["centre"] for entry in fitted]) - fit["centre"]
                centres = _wrapped(centres) if periodic else centres
                springs = [entry["k"] for entry in fitted]
                fit["between_trajectories"] = {"centre": float(centres.max() - centres.min()),
                                               "k": float(max(springs) - min(springs))}
        fits.append(fit)
    centres = [fit["centre"] for fit in fits]
    springs = [fit["k"] for fit in fits] if fixed is None else [float(fixed[0]), *[float(fixed[1])] * 5]
    names = ("r0", "polar_theta0", "polar_phi0", "euler_theta0", "euler_phi0", "euler_psi0",
             "k_r", "k_polar_theta", "k_polar_phi", "k_euler_theta", "k_euler_phi", "k_euler_psi")
    return replace(restraint, **dict(zip(names, [*centres, *springs], strict=True))), fits


#: Boltzmann's constant as the reference program has it (kcal/mol/K; scriptTemplate.py line 157)
REFERENCE_PROGRAM_BOLTZMANN = 0.0019872041


def reference_program_spring(samples, temperature_K: float, width: float, lower: float) -> dict:
    """What the reference program of the paper computes from the samples of one coordinate (BFEE3,
    templates_namd/scriptTemplate.py, ``parseDat``, lines 159 to 193), line by line: the histogram of Colvars
    (bins of ``width`` from the boundary ``lower``, each given by its middle; BFEE3 sets a width of 1 degree
    for the five angles and of 0.1 A for the distance), the fullest bin (the first of equals), and the
    coefficient of the square of the parabola through three bins, the fullest and the second on each side of
    it, of ``ln(count) / (-kB T)``, kB in kcal/mol/K: ``centre`` (the middle of the fullest bin) and
    ``coefficient``. The samples are in the units of the program (degrees, A).

    BFEE3 writes the coefficient as the ``forceConstant`` of the harmonic restraint of Colvars, whose energy is
    forceConstant (q - centre)^2 / 2 in kcal/mol. For samples of exp(-k (q - q0)^2 / 2 kB T) the coefficient is
    k / (2 (kB T)^2), kB T in kcal/mol: the logarithm is divided by kB T where the free energy is its product
    with kB T, and the coefficient of the square is taken where the force constant is twice it. At 300 K that
    is 1.407 k; :func:`fit_spring` gives k. It is another rule than ``restraints.force_constants: fitted``; as a
    setting its name would be ``reference_program``. Raises :class:`RestraintError` where the program stops (the
    fullest bin less than two bins from an end of the histogram) or takes the logarithm of an empty bin."""
    x = np.asarray(samples, dtype=float).ravel()
    n_bins = int(np.floor((x.max() - lower) / width)) + 1 if len(x) else 0
    if n_bins < 5 or x.min() < lower:
        raise RestraintError("the histogram of the reference program needs samples in five bins or more above "
                             "its lower boundary")
    counts, edges = np.histogram(x, bins=lower + width * np.arange(n_bins + 1))
    middles = 0.5 * (edges[:-1] + edges[1:])
    fullest = int(np.argmax(counts))
    if fullest - 2 < 0 or fullest + 2 >= len(counts):
        raise RestraintError("the fullest bin is less than two bins from an end of the histogram: the reference "
                             "program stops there")
    three = [fullest - 2, fullest, fullest + 2]
    if np.any(counts[three] == 0):
        raise RestraintError("a bin of the three the reference program fits is empty")
    beta = 1.0 / (-REFERENCE_PROGRAM_BOLTZMANN * float(temperature_K))
    coefficient = np.polyfit(middles[three], beta * np.log(counts[three]), 2)[0]
    return {"centre": float(middles[fullest]), "coefficient": float(coefficient), "bin": float(width),
            "samples": int(counts[three].sum())}
