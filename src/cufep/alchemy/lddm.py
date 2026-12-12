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
    squares to the bins within two bins of the fullest one, with bins of half the standard deviation of
    the samples, so that for a harmonic distribution the fit spans about one standard deviation each way
    and gives k = RT / sigma^2.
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
#: the fit takes the fullest bin and this many bins on each side of it
FIT_REACH = 2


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


def fit_spring(samples, temperature_K: float, periodic: bool = False) -> dict:
    """The harmonic spring that the distribution of one coordinate asks for (module docstring): ``centre`` and
    ``k`` of -RT ln p(q) = c + k (q - centre)^2 / 2 near the fullest bin, with what the fit was made of
    (``low`` and ``high``, the range of the bins it took; ``samples`` in them; ``bin``, their width). The units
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
    # (about the fullest bin, so that the squares of the coordinate stay small)
    a, b, _c = np.polyfit(centres - centres.mean(), energy, 2)
    if not a > 0.0:
        raise RestraintError("the distribution has no minimum of its free energy about its fullest bin")
    centre = float(centres.mean() - b / (2.0 * a))
    low, high = float(edges[taken[0]]), float(edges[taken[-1] + 1])
    if not low <= centre <= high:
        centre = float(0.5 * (edges[peak] + edges[peak + 1]))
    if periodic:
        centre = float((centre + np.pi) % (2.0 * np.pi) - np.pi)
    return {"centre": centre, "k": float(2.0 * a), "low": low, "high": high,
            "samples": int(counts[taken].sum()), "bin": float(width)}
