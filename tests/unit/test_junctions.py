"""The junctions of a hybrid topology (cufep.rbfe.junctions) and ``alchemy.dummy_bonded_terms: separated``: which
junction is which, which terms go to zero or are added at an end, and that the dummies then contribute a constant
to the partition function whatever the physical atoms do."""
from __future__ import annotations

import math

import numpy as np
import openmm as mm
import pytest
from conftest import build_hybrid_edge, potential, reference_context

from cufep.rbfe.junctions import K_ANCHOR, dihedral, end_terms

KT = 8.31446261815324e-3 * 300.0


# ---- which junction is which --------------------------------------------------------------------------------
# A methyl group on R (0) becomes a nitrile: X (4) is the carbon of both, 5, 6, 7 the hydrogens of A, 8 the nitrogen
# of B. R holds Q1 (1, which has a further atom 9), Q2 (2) and a hydrogen (3)
CORE = {0, 1, 2, 3, 4, 9}
SHARED = {(0, 1), (0, 2), (0, 3), (0, 4), (1, 9)}
BONDS_A = SHARED | {(4, 5), (4, 6), (4, 7)}
BONDS_B = SHARED | {(4, 8)}


def test_a_junction_is_named_by_the_core_atoms_on_the_bridge_in_the_ligand_of_the_dummies():
    """The methyl carbon has four physical neighbours at the end of A, and the dummy nitrogen is tied to one of them
    by the terms of B: a terminal junction, as the three dummy hydrogens at the end of B are. Of the atoms two bonds
    from the bridge, the dihedrals through the one with the most bonds (then the lowest number) are kept; every
    angle is kept and nothing is added."""
    (at_a,) = end_terms("A", BONDS_B, CORE, {8}).junctions
    assert (at_a.bridge, at_a.dummies, at_a.core_neighbours, at_a.kind) == (4, (8,), (0,), "terminal")
    assert at_a.separated and at_a.kept_through == 1 and at_a.removed_through == (2, 3)
    # the terms of A that go to zero at the end of B: the proper torsions Q-R-X-D through 2 and 3, either way round
    torsions = [(1, 0, 4, 5), (2, 0, 4, 5), (6, 4, 0, 2), (3, 0, 4, 7), (9, 1, 0, 4), (0, 4, 5, 6), (5, 4, 0, 1)]
    angles = [(0, 4, 5), (5, 4, 6), (0, 4, 7)]
    found = end_terms("B", BONDS_A, CORE, {5, 6, 7}, angles, torsions)
    (at_b,) = found.junctions
    assert (at_b.bridge, at_b.dummies, at_b.kind, at_b.kept_through, at_b.removed_through) == (
        4, (5, 6, 7), "terminal", 1, (2, 3))
    assert at_b.to_dict()["end"] == "B"
    assert (found.torsions_off, found.angles_off, found.torsions_added) == ([1, 2, 3], [], [])
    assert end_terms("A", BONDS_B, CORE, {8}, [(0, 4, 8)], torsions).torsions_off == []   # the nitrogen has none


#: a dummy D (5) with two dummies behind it (6, 7) on the bridge X (0), which holds the core atoms R1 (1, with Q1 = 3
#: on it) and R2 (2, with Q2 = 4 on it): a dual junction
DUAL_BONDS = {(0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (5, 6), (5, 7)}
DUAL_CORE = {0, 1, 2, 3, 4}
WHERE = {0: (0.0, 0.0, 0.0), 1: (0.14, 0.0, 0.0), 2: (-0.07, 0.12, 0.0), 3: (0.21, 0.12, 0.02), 4: (-0.2, 0.13, 0.0),
         5: (-0.06, -0.09, 0.04), 6: (-0.15, -0.1, 0.1), 7: (-0.02, -0.18, 0.0), 8: (-0.05, 0.0, -0.1)}


def test_a_dummy_of_a_dual_junction_keeps_a_bond_an_angle_and_one_dihedral_to_the_physical_atoms():
    """The dummy bridge atom keeps its angle to one core atom on the bridge (R, the first in the order) and gets one
    dihedral of periodicity 1, that of D, X, R and the other core atom on the bridge (R'), with its minimum where D
    is in the input structure; its other angle to a core atom and every force-field dihedral or improper from it
    into the physical part go to zero, and of the dihedrals of the dummies behind it those that end at the other
    core atom."""
    angles = [(1, 0, 5), (2, 0, 5), (0, 5, 6), (6, 5, 7)]
    torsions = [(3, 1, 0, 5), (4, 2, 0, 5), (1, 0, 5, 6), (2, 0, 5, 6), (0, 1, 2, 5), (6, 5, 0, 1), (7, 5, 0, 2),
                (0, 5, 6, 7)]
    found = end_terms("B", DUAL_BONDS, DUAL_CORE, {5, 6, 7}, angles, torsions, WHERE)
    (junction,) = found.junctions
    assert (junction.kind, junction.separated, junction.core_neighbours) == ("dual", True, (1, 2))
    assert (junction.kept_through, junction.anchor, junction.dummies) == (1, 2, (5,))
    assert found.angles_off == [1]                                 # R2-X-D; R1-X-D and the angles of the dummies stay
    assert found.torsions_off == [0, 1, 3, 4, 6]                   # from D into the physical part; ending at R2
    at = dihedral(WHERE[2], WHERE[1], WHERE[0], WHERE[5])
    assert found.torsions_added == [((2, 1, 0, 5), 1, pytest.approx(at - math.pi), K_ANCHOR)]
    assert junction.anchored_at_deg == (pytest.approx(math.degrees(at)),) and K_ANCHOR == pytest.approx(418.4)
    # without the input structure there is nothing to put the minimum at: the junction is left
    (left,) = end_terms("B", DUAL_BONDS, DUAL_CORE, {5, 6, 7}, angles, torsions).junctions
    assert not left.separated and left.kind == "dual, no input structure"


def test_two_groups_on_one_bridge_and_a_triple_junction_are_anchored_the_same_way():
    """Two dummies on one bridge are two groups: each gets its dihedral, the angle between them stays, and a term
    with dummies of both goes to zero. A bridge with three core atoms (a triple junction) is treated as a dual one:
    a bond, an angle and a dihedral for the dummy."""
    bonds = {(0, 1), (0, 2), (1, 3), (0, 5), (0, 8)}
    found = end_terms("A", bonds, {0, 1, 2, 3}, {5, 8}, [(5, 0, 8), (1, 0, 5), (2, 0, 8)],
                      [(0, 1, 5, 8), (3, 1, 0, 8)], WHERE)
    (junction,) = found.junctions
    assert (junction.kind, junction.dummies, junction.kept_through, junction.anchor) == ("dual", (5, 8), 1, 2)
    assert (found.angles_off, found.torsions_off) == ([2], [0, 1])
    assert [term[0] for term in found.torsions_added] == [(2, 1, 0, 5), (2, 1, 0, 8)]
    # three core atoms on the bridge; the first two in the order (most bonds, then number) are 2 and 1
    bonds = {(0, 1), (0, 2), (0, 4), (2, 3), (2, 6), (0, 5)}
    found = end_terms("A", bonds, {0, 1, 2, 3, 4, 6}, {5}, [(1, 0, 5), (2, 0, 5), (4, 0, 5)], [(3, 2, 0, 5)], WHERE)
    (junction,) = found.junctions
    assert (junction.kind, junction.separated, junction.core_neighbours) == ("triple", True, (2, 1, 4))
    assert (junction.kept_through, junction.anchor) == (2, 1)
    assert (found.angles_off, found.torsions_off) == ([0, 2], [0])
    assert [term[0] for term in found.torsions_added] == [(1, 2, 0, 5)]


def test_junctions_the_rule_does_not_treat_are_named_and_left():
    """The two core atoms of a dual junction on a line with the bridge (the dihedral that anchors the dummy would be
    counted from an atom on its own axis), in the ligand of the dummies or in the ligand that is physical at the end;
    four core atoms on the bridge; dummies bonded to more than one core atom (a ring that closes at one end): named,
    and nothing is changed. A bridge without a core atom two bonds away is anchored like any other: the dihedral
    needs none."""
    terms = ([(1, 0, 5), (2, 0, 5)], [(1, 0, 5, 6), (2, 0, 5, 6), (3, 0, 5, 6)])
    line = {**WHERE, 2: (-0.139, 0.01, 0.0)}                        # R-X-R' at 176 degrees
    dual = ({(0, 1), (0, 2), (0, 5), (5, 6)}, {0, 1, 2}, {5, 6})
    for bonds, core, dummies, kind, where, physical in (
            (*dual, "dual, the core atoms on the bridge lie on a line with it", line, None),
            (*dual, "dual, the core atoms on the bridge lie on a line with it", WHERE, line),
            ({(0, 1), (0, 2), (0, 3), (0, 4), (1, 7), (0, 5)}, {0, 1, 2, 3, 4, 7}, {5}, "4 core neighbours", WHERE,
             None),
            ({(0, 1), (1, 2), (2, 3), (0, 5), (5, 6), (6, 3)}, {0, 1, 2, 3}, {5, 6}, "more than one core atom", WHERE,
             None)):
        found = end_terms("A", bonds, core, dummies, *terms, where, physical)
        assert all(not j.separated and kind in j.kind for j in found.junctions), found.junctions
        assert (found.angles_off, found.torsions_off, found.torsions_added) == ([], [], [])
    found = end_terms("A", *dual, *terms, WHERE, WHERE)
    (junction,) = found.junctions
    assert (junction.kind, junction.separated, junction.kept_through, junction.anchor) == ("dual", True, 1, 2)
    # of three core atoms the first pair in the order that is not on a line: R1 and R2 are, R1 and R3 are not
    triple = end_terms("A", {(0, 1), (0, 2), (0, 3), (0, 5)}, {0, 1, 2, 3}, {5}, [], [],
                       {**line, 3: (0.0, 0.0, 0.14)})
    assert [(j.kept_through, j.anchor) for j in triple.junctions] == [(1, 3)]


@pytest.mark.parametrize("turn_deg", [70.0, -110.0, 180.0])
def test_the_added_dihedral_is_lowest_where_the_dummy_is(turn_deg):
    """The dihedral angle as cuFEP computes it is the one OpenMM computes: a torsion of periodicity 1 with the phase
    of an added dihedral has no energy at the dihedral it was made for, whatever its sign, and has energy away
    from it."""
    turn = math.radians(turn_deg)
    points = np.array([[0.1, 0.1, 0.0], [0.0, 0.0, 0.0], [0.15, 0.0, 0.0],
                       [0.2, 0.1 * math.cos(turn), 0.1 * math.sin(turn)]]) + 1.0
    at = dihedral(*points)
    assert math.degrees(at) == pytest.approx(turn_deg) or abs(abs(math.degrees(at)) - 180.0) < 1e-9
    system = mm.System()
    for _ in range(4):
        system.addParticle(1.0)
    force = mm.PeriodicTorsionForce()
    force.addTorsion(0, 1, 2, 3, 1, at - math.pi, K_ANCHOR)
    system.addForce(force)
    box = 3.0 * np.eye(3)
    assert potential(reference_context(system, points, box)) == pytest.approx(0.0, abs=1e-9)
    moved = points.copy()
    moved[3] = [1.2, 1.0 + 0.1 * math.cos(turn + 0.5), 1.0 + 0.1 * math.sin(turn + 0.5)]
    assert potential(reference_context(system, moved, box)) == pytest.approx(K_ANCHOR * (1 - math.cos(0.5)), rel=1e-6)


# ---- the dummies contribute a constant ---------------------------------------------------------------------------
K_TORSION = 6.0                                    # kJ/mol: 2.4 kT, so that a redundant term matters


def _around(origin, axis_sign: float, turn_deg: float, angle_deg: float = 109.5, length: float = 0.11):
    """A point bonded to ``origin`` at ``angle_deg`` from the x axis (pointing away from it for sign -1), turned by
    ``turn_deg`` about it."""
    theta, turn = math.radians(angle_deg), math.radians(turn_deg)
    return np.asarray(origin) + length * np.array([axis_sign * math.cos(math.pi - theta),
                                                   math.sin(theta) * math.cos(turn), math.sin(theta) * math.sin(turn)])


def _system(n: int, bonds, angles, torsions) -> mm.System:
    """Particles without charges or Lennard-Jones, with the bonded terms given (a NonbondedForce with PME, as a
    hybrid needs one)."""
    s = mm.System()
    for _ in range(n):
        s.addParticle(12.0)
    s.setDefaultPeriodicBoxVectors(mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3))
    fb, fa, ft = mm.HarmonicBondForce(), mm.HarmonicAngleForce(), mm.PeriodicTorsionForce()
    for i, j, length in bonds:
        fb.addBond(i, j, length, 2000.0)
    for i, j, m, theta0 in angles:
        fa.addAngle(i, j, m, math.radians(theta0), 400.0)
    for i, j, m, q, periodicity in torsions:
        ft.addTorsion(i, j, m, q, periodicity, 0.0, K_TORSION)
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.PME)
    nb.setCutoffDistance(0.9)
    nb.setUseDispersionCorrection(False)
    for _ in range(n):
        nb.addParticle(0.0, 0.3, 0.0)
    nb.createExceptionsFromBonds([(i, j) for i, j, _length in bonds], 0.5, 0.5)
    for force in (fb, fa, ft, nb):
        s.addForce(force)
    return s


def _set(ctx, lam: float) -> None:
    from cufep.rbfe.states import HybridState

    for name, value in HybridState(lam).as_parameters().items():
        if name in ctx.getParameters():
            ctx.setParameter(name, value)


def _toy_terminal(delta_deg: float, phi_deg: float = 0.0):
    """Q1, Q2 on R, the bridge X on R, and D on X (atoms 0 to 4): Q2 turned by ``delta_deg`` from Q1 about the axis
    R-X and D by ``phi_deg``; System A has D with the torsions Q1-R-X-D and Q2-R-X-D, System B is the four others."""
    r, x = np.array([1.0, 1.0, 1.0]), np.array([1.15, 1.0, 1.0])
    positions = np.array([_around(r, -1.0, 0.0), _around(r, -1.0, delta_deg), r, x, _around(x, 1.0, phi_deg)])
    bonds = [(0, 2, 0.11), (1, 2, 0.11), (2, 3, 0.15)]
    angles = [(0, 2, 1, 109.5), (0, 2, 3, 109.5), (1, 2, 3, 109.5)]
    system_a = _system(5, [*bonds, (3, 4, 0.11)], [*angles, (2, 3, 4, 109.5)], [(0, 2, 3, 4, 3), (1, 2, 3, 4, 3)])
    return system_a, _system(4, bonds, angles, []), positions


@pytest.mark.parametrize("terms, constant", [("all", False), ("separated", True)])
def test_the_dummy_of_a_terminal_junction_contributes_a_constant_whatever_the_physical_atoms_do(terms, constant):
    """At the end at which D is a dummy, the integral of exp(-U/kT) over the turn of D about the bond R-X, relative
    to the physical molecule alone, is the dummy's contribution to the partition function as far as it can depend
    on the physical atoms (its bond and its angle are terms of D with R and X alone).

    With every term kept (all) the two torsions Q1-R-X-D and Q2-R-X-D, K (1 + cos 3 phi) each, add up to
    2 K + 2 K cos(3 delta / 2) cos(3 phi - 3 delta / 2), delta the turn between Q1 and Q2: the integral is
    2 pi exp(-2 K / kT) I0(2 K cos(3 delta / 2) / kT) and changes with delta, a physical coordinate. By the rule of
    Fleck et al. for a terminal junction (separated) the torsion through Q2 is off at this end, and the integral
    is 2 pi exp(-K / kT) I0(K / kT) for every delta. At the other end, where D is physical, both are on."""
    from scipy.special import i0

    from cufep.rbfe.hybrid import make_hybrid_system

    box = 3.0 * np.eye(3)
    n = 720
    logs, expected = [], []
    for delta in (120.0, 100.0, 80.0):
        system_a, system_b, positions = _toy_terminal(delta)
        hybrid = make_hybrid_system(system_a, positions, [0, 1, 2, 3, 4], system_b, positions[:4], [0, 1, 2, 3],
                                    {i: i for i in range(4)}, dummy_bonded_terms=terms)
        assert hybrid.unique_old == (4,) and hybrid.unique_new == ()
        ctx = reference_context(hybrid.system, positions, box)
        physical = reference_context(system_b, positions[:4], box)
        _set(ctx, 1.0)
        weights = []
        for k in range(n):
            ctx.setPositions(_toy_terminal(delta, 360.0 * k / n)[2])
            weights.append(math.exp(-(potential(ctx) - potential(physical)) / KT))
        logs.append(math.log(2.0 * math.pi * float(np.mean(weights))))
        amplitude = K_TORSION / KT if constant else 2.0 * K_TORSION * math.cos(math.radians(1.5 * delta)) / KT
        offset = (1.0 if constant else 2.0) * K_TORSION / KT
        expected.append(math.log(2.0 * math.pi * float(i0(amplitude))) - offset)
        # the end at which D is physical: the energy of System A, both torsions on
        _set(ctx, 0.0)
        ctx.setPositions(positions)
        assert potential(ctx) == pytest.approx(potential(reference_context(system_a, positions, box)), abs=1e-6)
        assert hybrid.torsions_off_at_an_end == (1 if constant else 0)
        assert (hybrid.angles_off_at_an_end, hybrid.torsions_added_at_an_end) == (0, 0)
    assert logs == pytest.approx(expected, abs=1e-6)                       # the analytic values
    spread = max(logs) - min(logs)
    if constant:
        assert spread < 1e-9
    else:
        assert spread > 1.5                                                 # kT: 1.99 between 120 and 80 degrees


def _toy_junction(n_core: int, alpha_deg: float, psi_deg: float, theta_deg: float = 115.0, phi_deg: float = 70.0,
                  tied_to_r2: bool = True):
    """Q (0) on R1 (1) on the bridge X (2), which holds R2 (3), with three core atoms also R3 (4), and the dummy D
    (the last atom, unique to A). ``alpha_deg`` is the angle R1-X-R2 and ``psi_deg`` the dihedral Q-R1-X-R2, the
    physical coordinates that are varied; D is at the angle ``theta_deg`` to R1 and the dihedral ``phi_deg`` to Q.
    System A has D with an angle to every core atom on the bridge, torsions to Q and an improper; System B is the
    molecule without D. Without ``tied_to_r2`` System A has no angle and no improper of D with R2."""
    x, r1 = np.array([1.5, 1.5, 1.5]), np.array([1.5 - 0.15, 1.5, 1.5])
    # R1 is on the -x side of the bridge: the angles at the bridge are measured from the direction to R1
    q = _around(r1, -1.0, 0.0, 110.0)
    others = [_around(x, 1.0, psi_deg, alpha_deg, 0.14)]
    if n_core == 3:
        others.append(_around(x, 1.0, psi_deg + 125.0, 112.0, 0.14))
    d = _around(x, 1.0, phi_deg, theta_deg, 0.11)
    positions = np.array([q, r1, x, *others, d])
    core = list(range(len(positions) - 1))
    last = len(positions) - 1
    bonds = [(0, 1, 0.11), (1, 2, 0.15), *[(2, k, 0.14) for k in core[3:]]]
    angles = [(0, 1, 2, 110.0), *[(1, 2, k, 115.0) for k in core[3:]]]
    torsions = [(0, 1, 2, k, 2) for k in core[3:]]
    if n_core == 3:
        angles.append((3, 2, 4, 110.0))
    of_d = [(1, 2, last, 115.0), *[(k, 2, last, 110.0) for k in core[3 if tied_to_r2 else 4:]]]
    torsions_d = [(0, 1, 2, last, 3), (0, 1, 2, last, 1)]
    if tied_to_r2:
        torsions_d.append((2, 1, 3, last, 2))                                       # an improper about X
    system_a = _system(last + 1, [*bonds, (2, last, 0.11)], [*angles, *of_d], [*torsions, *torsions_d])
    return system_a, _system(last, bonds, angles, torsions), positions


@pytest.mark.parametrize("n_core", [2, 3], ids=["dual", "triple"])
def test_the_dummy_of_a_dual_or_triple_junction_contributes_a_constant_whatever_the_physical_atoms_do(n_core):
    """At the end at which D is a dummy, the integral of exp(-U/kT) over the directions of D about the bridge, in the
    physical molecule's own frame (the angle to R1 and the dihedral to Q; the bond of D is radial), relative to the
    physical molecule alone, for physical angles R1-X-R2 of 105 to 125 degrees and two values of the dihedral
    Q-R1-X-R2 (the grid of the dihedral, 3 degrees, resolves the added term, whose width is 4.4 degrees, wherever
    its minimum lies: the second dihedral is not a multiple of the grid). With a bond, an angle and one dihedral
    for D (separated) it is the same number for all of them; with every term of the force field kept it changes by
    more than 1 kT. At the end at which D is physical the hybrid has the energy of System A either way, and at the
    dummy end the added dihedral, that of D, X, R1 and R2, has no energy where D is in the input structure: at 70
    degrees less the dihedral of R2."""
    from cufep.rbfe.hybrid import make_hybrid_system

    box = 3.0 * np.eye(3)
    n_theta, n_phi = 30, 120
    logs = {"all": [], "separated": []}
    for alpha, psi in ((115.0, 180.0), (105.0, 180.0), (125.0, 180.0), (115.0, 137.0)):
        system_a, system_b, positions = _toy_junction(n_core, alpha, psi)
        last = len(positions) - 1
        ligand_a, ligand_b = list(range(last + 1)), list(range(last))
        for terms in logs:
            hybrid = make_hybrid_system(system_a, positions, ligand_a, system_b, positions[:last], ligand_b,
                                        {i: i for i in ligand_b}, dummy_bonded_terms=terms)
            ctx = reference_context(hybrid.system, positions, box)
            physical = potential(reference_context(system_b, positions[:last], box))
            _set(ctx, 0.0)
            assert potential(ctx) == pytest.approx(potential(reference_context(system_a, positions, box)), abs=1e-6)
            _set(ctx, 1.0)
            if terms == "separated":
                (junction,) = hybrid.junctions
                assert (junction["kind"], junction["bridge"], junction["kept_through"], junction["anchor"]) == (
                    "dual" if n_core == 2 else "triple", 2, 1, 3)
                assert junction["anchored_at_deg"] == [pytest.approx(70.0 - psi, abs=0.01)]
                assert (hybrid.angles_off_at_an_end, hybrid.torsions_added_at_an_end) == (n_core - 1, 1)
                assert hybrid.torsions_off_at_an_end == 3
                # in the input structure D is at the minimum of its dihedral: what is left of its terms is its angle
                # to R1, at its equilibrium value
                assert potential(ctx) - physical == pytest.approx(0.0, abs=1e-6)
            total = 0.0
            for a in range(n_theta):
                theta = 180.0 * (a + 0.5) / n_theta
                for b in range(n_phi):
                    moved = positions.copy()
                    moved[last] = _toy_junction(n_core, alpha, psi, theta, 360.0 * b / n_phi)[2][last]
                    ctx.setPositions(moved)
                    total += math.sin(math.radians(theta)) * math.exp(-(potential(ctx) - physical) / KT)
            logs[terms].append(math.log(total * (math.pi / n_theta) * (2.0 * math.pi / n_phi)))
    assert max(logs["separated"]) - min(logs["separated"]) < 1e-9
    assert max(logs["all"]) - min(logs["all"]) > 1.0


@pytest.mark.parametrize("n_core", [2, 3], ids=["dual", "triple"])
def test_the_dummy_of_a_dual_or_triple_junction_turns_with_the_atoms_of_its_bridge(n_core):
    """The dihedral that anchors a dummy is counted from a core atom on its own bridge, not from an atom beyond the
    bond X-R1: where the atoms on the bridge turn about that bond (a methyl group that becomes the CH2 of an ethyl
    group), the dummy turns with them at no cost, as it does when it is physical and the angles of the force field
    hold it; turned alone, away from them, it pays the added dihedral, K (1 - cos turn).

    Before 2026-11-30 the dihedral was D-X-R1-Q, and held the dummy to Q with 100 kcal/mol whatever the atoms on
    the bridge did: turned with them it paid K (1 - cos turn) (this test failed), and the group that appears on TYK2
    ejm_55 -> ejm_54 stayed in the rotamer of the input structure in every lambda window but the last (four
    calculations gave ddG of -0.17 to +1.55 kcal/mol; plan of 2026-11-28, record of item 3)."""
    from cufep.rbfe.hybrid import make_hybrid_system

    box = 3.0 * np.eye(3)
    system_a, system_b, positions = _toy_junction(n_core, 115.0, 180.0)
    last = len(positions) - 1
    hybrid = make_hybrid_system(system_a, positions, list(range(last + 1)), system_b, positions[:last],
                                list(range(last)), {i: i for i in range(last)}, dummy_bonded_terms="separated")
    ctx = reference_context(hybrid.system, positions, box)
    physical = reference_context(system_b, positions[:last], box)
    _set(ctx, 1.0)
    for turn in (40.0, -75.0, 160.0):
        together = _toy_junction(n_core, 115.0, 180.0 + turn, 115.0, 70.0 + turn)[2]
        ctx.setPositions(together)
        physical.setPositions(together[:last])
        assert potential(ctx) - potential(physical) == pytest.approx(0.0, abs=1e-6)
        alone = _toy_junction(n_core, 115.0, 180.0, 115.0, 70.0 + turn)[2]
        ctx.setPositions(alone)
        physical.setPositions(alone[:last])
        assert potential(ctx) - potential(physical) == pytest.approx(
            K_ANCHOR * (1.0 - math.cos(math.radians(turn))), rel=1e-6)
    assert [j["anchor"] for j in hybrid.junctions] == [3]                    # R2, on the bridge; not Q


def test_a_dummy_unique_to_b_is_anchored_where_it_is_among_the_atoms_of_b():
    """Review of 4eaee31: no test had a dual junction at the end of A, where the dummy is an atom of B and its place
    is read from B's structure through B's own numbering. Here D is unique to B, the atoms of B are in another order
    than those of A (D, R2, X, R1, Q) and the input structure of B is another one: turned and moved, with another
    angle R1-X-R2 (118 degrees) and another dihedral of R2 (155). The added dihedral, that of D, X, R1 and R2, has
    its minimum where D is among the atoms of B in B's structure, 70 - 155 degrees, whatever the structure of A is:
    at the end of A a dummy at that turn from the R2 of A has no energy and 40 degrees further K (1 - cos 40); at the
    end of B the hybrid has the energy of System B; and the integral over the directions of the dummy is the same
    for physical angles R1-X-R2 of 60 to 150 degrees (the widest the line rule admits is 154)."""
    from cufep.rbfe.hybrid import make_hybrid_system

    box = 3.0 * np.eye(3)
    to_b = {0: 4, 1: 3, 2: 2, 3: 1, 4: 0}                                  # atom of the toy -> atom of B
    bonds = [(0, 1, 0.11), (1, 2, 0.15), (2, 3, 0.14), (2, 4, 0.11)]
    angles = [(0, 1, 2, 110.0), (1, 2, 3, 115.0), (1, 2, 4, 115.0), (3, 2, 4, 110.0)]
    torsions = [(0, 1, 2, 3, 2), (0, 1, 2, 4, 3), (0, 1, 2, 4, 1), (2, 1, 3, 4, 2)]
    system_b = _system(5, [(to_b[i], to_b[j], length) for i, j, length in bonds],
                       [(to_b[i], to_b[j], to_b[m], theta0) for i, j, m, theta0 in angles],
                       [(to_b[i], to_b[j], to_b[m], to_b[q], periodicity) for i, j, m, q, periodicity in torsions])
    cos, sin = math.cos(1.1), math.sin(1.1)
    turn = np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]]) @ np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.6, -0.8], [0.0, 0.8, 0.6]])
    toy = _toy_junction(2, 118.0, 155.0)[2]
    toy = (toy - toy.mean(axis=0)) @ turn.T + toy.mean(axis=0) + np.array([0.07, -0.05, 0.11])
    positions_b = np.array([toy[k] for k in (4, 3, 2, 1, 0)])
    energy_b = potential(reference_context(system_b, positions_b, box))
    n_theta, n_phi = 30, 120
    logs = []
    for alpha, psi in ((115.0, 180.0), (150.0, 137.0), (60.0, 20.0)):
        _system_with_d, system_a, with_d = _toy_junction(2, alpha, psi)
        hybrid = make_hybrid_system(system_a, with_d[:4], [0, 1, 2, 3], system_b, positions_b, [0, 1, 2, 3, 4],
                                    {i: to_b[i] for i in range(4)}, dummy_bonded_terms="separated")
        assert (hybrid.unique_old, hybrid.unique_new) == ((), (4,))
        (junction,) = hybrid.junctions
        assert (junction["end"], junction["kind"], junction["kept_through"], junction["anchor"]) == ("A", "dual", 1, 3)
        assert junction["anchored_at_deg"] == [pytest.approx(70.0 - 155.0, abs=0.01)]
        ctx = reference_context(hybrid.system, hybrid.positions, box)
        _set(ctx, 1.0)
        ctx.setPositions(toy)
        assert potential(ctx) == pytest.approx(energy_b, abs=1e-6)
        _set(ctx, 0.0)
        physical = potential(reference_context(system_a, with_d[:4], box))
        moved = with_d.copy()
        for further, energy in ((0.0, 0.0), (40.0, K_ANCHOR * (1.0 - math.cos(math.radians(40.0))))):
            moved[4] = _toy_junction(2, alpha, psi, 115.0, psi + 70.0 - 155.0 + further)[2][4]
            ctx.setPositions(moved)
            assert potential(ctx) - physical == pytest.approx(energy, abs=1e-6)
        total = 0.0
        for a in range(n_theta):
            theta = 180.0 * (a + 0.5) / n_theta
            for b in range(n_phi):
                moved[4] = _toy_junction(2, alpha, psi, theta, 360.0 * b / n_phi)[2][4]
                ctx.setPositions(moved)
                total += math.sin(math.radians(theta)) * math.exp(-(potential(ctx) - physical) / KT)
        logs.append(math.log(total * (math.pi / n_theta) * (2.0 * math.pi / n_phi)))
    assert max(logs) - min(logs) < 1e-9


def test_the_core_atom_a_dummy_is_anchored_to_is_hot_with_the_perturbed_region_of_rest2():
    """The dihedral that anchors a dummy is a bonded term with a unique atom: its core atoms are hot by the rule of
    the perturbed region of REST2 (review of 72f9e0e: the added dihedrals were not among the terms the rule read),
    also where the force field has no term of the dummy with the atom the dihedral is counted from. Here System A
    has no angle and no improper of D with R2, so only the added dihedral joins them: with every term kept R2 is
    cold, with ``separated`` it is hot."""
    from cufep.rbfe.hybrid import make_hybrid_system

    system_a, system_b, positions = _toy_junction(2, 115.0, 180.0, tied_to_r2=False)
    args = (system_a, positions, [0, 1, 2, 3, 4], system_b, positions[:4], [0, 1, 2, 3], {i: i for i in range(4)})
    kept = make_hybrid_system(*args, rest2=True, rest2_region="perturbed")
    separated = make_hybrid_system(*args, rest2=True, rest2_region="perturbed", dummy_bonded_terms="separated")
    assert set(kept.rest2_ligand_atoms) == {0, 1, 2, 4}                    # Q, R1, X and D
    assert [(j["kept_through"], j["anchor"]) for j in separated.junctions] == [(1, 3)]
    assert set(separated.rest2_ligand_atoms) == {0, 1, 2, 3, 4}


# ---- real molecules ------------------------------------------------------------------------------------------------
#: toluene (Cc1ccccc1) -> benzonitrile (N#Cc1ccccc1): the methyl carbon onto the nitrile carbon, the ring and its
#: hydrogens; the three methyl hydrogens (7, 8, 9) are unique to A, the nitrogen (0) to B
NITRILE_MAP = {0: 1, **{i: i + 1 for i in range(1, 7)}, **{10 + k: 8 + k for k in range(5)}}
#: toluene -> 4-methylpyridine (Cc1ccncc1): the atoms in the same places; the hydrogen (12) of the ring carbon that
#: becomes the nitrogen is unique to A and is a dummy on a bridge with two core atoms at the end of B
PYRIDINE_MAP = {**{i: i for i in range(0, 10)}, 10: 10, 11: 11, 13: 12, 14: 13}


def _energies(edge, rest2: bool = False, region: str = "ligand"):
    """The hybrid of an edge with every term kept and with separated terms, and its energy at both ends with each
    (with REST2 on the whole ligand also nine atoms of the water are hot; the perturbed region has none)."""
    from cufep.rbfe.hybrid import make_hybrid_system

    system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core, box = edge
    hot = list(range(len(ligand_a), len(ligand_a) + 9)) if rest2 and region == "ligand" else []
    hybrids = {terms: make_hybrid_system(system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core, rest2=rest2,
                                         rest2_atoms=hot, dummy_bonded_terms=terms, rest2_region=region)
               for terms in ("all", "separated")}
    energies = {}
    for terms, hybrid in hybrids.items():
        ctx = reference_context(hybrid.system, hybrid.positions, box)
        for lam in (0.0, 1.0):
            _set(ctx, lam)
            energies[terms, lam] = potential(ctx)
    return hybrids, energies


@pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields")
@pytest.mark.parametrize("rest2", [False, True])
def test_the_ends_of_a_hybrid_with_separated_terms_are_those_of_all_terms_less_the_torsions_that_are_off(rest2):
    """Both junctions of toluene to benzonitrile are terminal. With ``separated`` the hybrid has, at the end at
    which the methyl hydrogens are dummies (lambda 1), the energy it has with every term kept less that of the
    torsions H-C-C-C through the ring carbon that is not kept (computed from System A), and at lambda 0, where they
    are physical, the same energy as with every term kept. With REST2 the same."""
    edge = build_hybrid_edge(smiles_b="N#Cc1ccccc1", core_b=NITRILE_MAP)
    system_a, pos_a, *_rest, box = edge
    hybrids, energies = _energies(edge, rest2)
    kept, separated = hybrids["all"], hybrids["separated"]
    assert kept.junctions == () and kept.torsions_off_at_an_end == 0
    kinds = {(j["end"], j["kind"], len(j["dummies"]), j["separated"]) for j in separated.junctions}
    assert kinds == {("A", "terminal", 1, True), ("B", "terminal", 3, True)}
    (at_b,) = [j for j in separated.junctions if j["end"] == "B"]
    assert at_b["bridge"] == 0 and at_b["core_neighbours"] == [1] and at_b["dummies"] == [7, 8, 9]
    assert {at_b["kept_through"], *at_b["removed_through"]} == {2, 6}             # the two ortho carbons
    # the energy of the torsions of A through the ortho carbon that is not kept
    off = mm.System()
    for _atom in range(system_a.getNumParticles()):
        off.addParticle(1.0)
    off.setDefaultPeriodicBoxVectors(*system_a.getDefaultPeriodicBoxVectors())
    (torsions,) = [f for f in system_a.getForces() if isinstance(f, mm.PeriodicTorsionForce)]
    chosen, n_terms = mm.PeriodicTorsionForce(), 0
    for k in range(torsions.getNumTorsions()):
        i, j, m, n, per, phase, kk = torsions.getTorsionParameters(k)
        atoms = (i, j, m, n) if i in at_b["removed_through"] else (n, m, j, i)
        if atoms[0] in at_b["removed_through"] and atoms[1:3] == (1, 0) and atoms[3] in (7, 8, 9):
            chosen.addTorsion(i, j, m, n, per, phase, kk)
            n_terms += 1
    off.addForce(chosen)
    assert separated.torsions_off_at_an_end == n_terms and n_terms >= 3
    assert (separated.angles_off_at_an_end, separated.torsions_added_at_an_end) == (0, 0)
    removed = potential(reference_context(off, pos_a, box))
    assert energies["separated", 0.0] == pytest.approx(energies["all", 0.0], abs=1e-6)
    assert energies["separated", 1.0] == pytest.approx(energies["all", 1.0] - removed, abs=1e-6)


@pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields")
@pytest.mark.parametrize("region", ["ligand", "perturbed"])
def test_a_dual_junction_of_a_real_ligand_is_anchored_and_the_evaluator_gives_its_states(region):
    """Toluene to 4-methylpyridine: at the end of B the hydrogen of the carbon that becomes the nitrogen is a dummy
    on a bridge with two core atoms. With ``separated`` it keeps one angle and gets one dihedral; where it is
    physical (lambda 0) the hybrid has the energy it has with every term kept. The energies of all states from the
    evaluator of the replica exchange are those of setting each state, with REST2 on the whole ligand and on the
    atoms the transformation changes (the default region of a relative run): the torsions that go to zero are proper
    torsions, scaled where their four atoms are hot; the added dihedral is not one along bonds here and is not
    scaled (it is one, and is scaled like the others, only where the two core atoms on the bridge are bonded to each
    other: a bridge in a ring of three atoms)."""
    from cufep.alchemy.schedule import fixed_schedule
    from cufep.rbfe.states import HybridEnergyEvaluator
    from cufep.sampling.states import R_GAS

    edge = build_hybrid_edge(smiles_b="Cc1ccncc1", core_b=PYRIDINE_MAP)
    hybrids, energies = _energies(edge, rest2=True, region=region)
    separated = hybrids["separated"]
    assert (set(separated.rest2_ligand_atoms) != set(separated.ligand_atoms)) == (region == "perturbed")
    (junction,) = separated.junctions
    assert (junction["end"], junction["kind"], junction["separated"], junction["dummies"]) == ("B", "dual", True, [12])
    assert junction["bridge"] == 4 and set(junction["core_neighbours"]) == {3, 5}
    assert junction["anchor"] in junction["core_neighbours"]                   # the other ring atom on the bridge
    assert abs(abs(junction["anchored_at_deg"][0]) - 180.0) < 15.0             # in the plane of the ring, outside it
    assert (separated.angles_off_at_an_end, separated.torsions_added_at_an_end) == (1, 1)
    assert separated.torsions_off_at_an_end >= 2
    assert energies["separated", 0.0] == pytest.approx(energies["all", 0.0], abs=1e-6)
    assert energies["separated", 1.0] != pytest.approx(energies["all", 1.0], abs=1e-3)

    box = edge[-1]
    integ = mm.LangevinMiddleIntegrator(298.15, 1.0, 0.002)
    integ.setRandomNumberSeed(3)
    ctx = mm.Context(separated.system, integ, mm.Platform.getPlatformByName("Reference"))
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in box])
    ctx.setPositions(separated.positions)
    states = fixed_schedule(["morph"], {"morph": 8}, rest2_scale=2.0).states
    for name, value in states[4].as_parameters().items():
        if name in ctx.getParameters():
            ctx.setParameter(name, value)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 100)
    integ.step(50)
    fast, _volume = HybridEnergyEvaluator(ctx, states, 298.15, None).reduced_potentials()
    beta = 1.0 / (R_GAS * 298.15)
    slow = []
    for state in states:
        for name, value in state.as_parameters().items():
            if name in ctx.getParameters():
                ctx.setParameter(name, value)
        slow.append(beta * potential(ctx))
    assert np.allclose(fast, slow, rtol=0, atol=2e-6 * np.max(np.abs(slow)))


def test_every_term_kept_builds_the_system_that_was_built_before_the_setting():
    """``dummy_bonded_terms: all`` is the hybrid as it was before the setting (what a call without the argument
    builds): the same System to the byte whether the argument is given or not, and a value that is neither is
    refused."""
    from cufep.rbfe.hybrid import AlchemyError, make_hybrid_system

    system_a, system_b, positions = _toy_terminal(120.0)
    args = (system_a, positions, [0, 1, 2, 3, 4], system_b, positions[:4], [0, 1, 2, 3], {i: i for i in range(4)})
    default, given = make_hybrid_system(*args), make_hybrid_system(*args, dummy_bonded_terms="all")
    assert mm.XmlSerializer.serialize(default.system) == mm.XmlSerializer.serialize(given.system)
    separated = make_hybrid_system(*args, dummy_bonded_terms="separated")
    assert mm.XmlSerializer.serialize(separated.system) != mm.XmlSerializer.serialize(default.system)
    with pytest.raises(AlchemyError, match="all or separated"):
        make_hybrid_system(*args, dummy_bonded_terms="none")


def test_the_settings_of_the_samples_name_separated_terms_and_say_nothing_of_every_term_kept():
    """The settings recorded with the samples of a leg: with every term kept they are those of the records made
    before the setting existed, so that those samples are taken as they are; ``separated``, the default since
    2026-11-30 (the owner's decision), is named, so that a run of the default does not go on from them."""
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.leg import hybrid_settings

    system = {"protein": "p.pdb", "ligands": "l.sdf"}
    default = RbfeConfig.model_validate({"system": system})
    assert default.alchemy.dummy_bonded_terms == "separated"
    assert hybrid_settings(default, "solvent")["rbfe"]["alchemy"] == {
        "softcore_alpha": 0.85, "dummy_bonded_terms": "separated"}
    kept = RbfeConfig.model_validate({"system": system, "alchemy": {"dummy_bonded_terms": "all"}})
    assert hybrid_settings(kept, "solvent")["rbfe"]["alchemy"] == {"softcore_alpha": 0.85}
    with pytest.raises(ValueError, match="dummy_bonded_terms"):
        RbfeConfig.model_validate({"system": system, "alchemy": {"dummy_bonded_terms": "none"}})


def test_a_dihedral_between_dummies_on_two_bridges_bonded_to_each_other_goes_off():
    """Found by the distributions of TYK2 ejm_55 -> ejm_54 (O-CH3 becomes NH-CH2-CH3: a hydrogen appears on the
    oxygen that becomes the nitrogen, a carbon on the methyl carbon beside it): the force-field dihedral
    H-N-C-C between the two dummies, each of a group of its own on a bridge of its own, was kept (the rule took a
    term with two bridges for dummies bonded to more than one core atom), so the place of one dummy depended on the
    other, and the methyl group of the physical end had another distribution than in the ligand alone. X1 (0, with
    the core atoms 1 and 2) carries D1 (5), X2 (1, with the core atoms 0, 3 and 4) carries D2 (6)."""
    bonds = {(0, 1), (0, 2), (2, 7), (1, 3), (1, 4), (0, 5), (1, 6)}
    core = {0, 1, 2, 3, 4, 7}
    where = {0: (0.0, 0.0, 0.0), 1: (0.14, 0.0, 0.0), 2: (-0.07, 0.12, 0.0), 3: (0.18, 0.1, 0.0),
             4: (0.18, -0.06, 0.08), 5: (-0.06, -0.09, 0.04), 6: (0.2, -0.04, -0.1), 7: (-0.2, 0.13, 0.02)}
    torsions = [(5, 0, 1, 6), (5, 0, 1, 3), (2, 0, 1, 6), (7, 2, 0, 5)]
    found = end_terms("A", bonds, core, {5, 6}, [(1, 0, 5), (2, 0, 5), (0, 1, 6)], torsions, where)
    assert [(j.bridge, j.kind, j.separated) for j in found.junctions] == [(0, "dual", True), (1, "triple", True)]
    assert 0 in found.torsions_off                                   # D1-X1-X2-D2
    assert found.torsions_off == [0, 1, 2, 3]                        # and those from each dummy into the physical part
    # with one of the two junctions left as it is, the term between them stays, like its other terms
    left = end_terms("A", bonds, core, {5, 6}, [(1, 0, 5), (2, 0, 5), (0, 1, 6)], torsions)
    assert not any(j.separated for j in left.junctions) and left.torsions_off == []


def test_a_dummy_is_anchored_to_the_atoms_on_its_bridge_and_to_no_atom_of_a_group_that_turns():
    """The dihedral that anchors a dummy is that of the dummy, the bridge and two core atoms on the bridge. Found on
    TYK2 ejm_55 -> ejm_54 (O-CH3 becomes NH-CH2-CH3): the hydrogen that appears on the bridge (the oxygen that
    becomes the nitrogen) was anchored, by a dihedral D-X-R-Q, through the methyl carbon to one of its hydrogens,
    so the dummy turned with the methyl group, and where it becomes physical its place in the plane of the carbonyl
    group was tied to a hydrogen of a turning group. Here X (0) holds R1 (1, with three hydrogens 3, 4, 6) and R2
    (2, with the chain atom 5, which has two more atoms): the dihedral is that of D, X, R1 and R2, the plane of
    the three atoms of the bridge, whatever turns beyond them."""
    bonds = {(0, 1), (0, 2), (1, 3), (1, 4), (1, 6), (2, 5), (5, 8), (5, 9), (0, 10)}
    core = {0, 1, 2, 3, 4, 5, 6, 8, 9}
    where = {0: (0.0, 0.0, 0.0), 1: (0.14, 0.0, 0.0), 2: (-0.07, 0.12, 0.0), 3: (0.18, 0.1, 0.0), 5: (-0.2, 0.13, 0.02),
             10: (-0.06, -0.09, 0.04)}
    found = end_terms("A", bonds, core, {10}, [(1, 0, 10), (2, 0, 10)], [(3, 1, 0, 10), (5, 2, 0, 10)], where)
    (junction,) = found.junctions
    assert (junction.kind, junction.core_neighbours) == ("dual", (1, 2))
    assert (junction.kept_through, junction.anchor) == (1, 2)
    assert [term[0] for term in found.torsions_added] == [(2, 1, 0, 10)]
    assert found.angles_off == [1]                                     # R2-X-D; the angle to R1 is the one kept
