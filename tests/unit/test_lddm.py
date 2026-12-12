"""The restraint between the centres of groups of atoms and the fit of its springs (LDDM, issue #34, work 3)."""
import numpy as np
import openmm as mm
import openmm.unit as u
import pytest
from conftest import potential, reference_context

from cufep.alchemy.lddm import GroupRestraint, fit_spring
from cufep.alchemy.restraints import R_GAS, BoreschRestraint, RestraintError

BOX = np.eye(3) * 30.0
HOST = ((0, 1, 2), (3, 4), (5, 6, 7, 8))             # P0, P1, P2
GUEST = ((9, 10, 11, 12), (9, 10), (12,))            # L0 (the whole ligand), L1, L2
REFERENCE = dict(r0=0.9, theta_a0=1.5, theta_b0=1.2, phi_a0=0.7, phi_b0=-2.9, phi_c0=2.0)


def _restraint(**springs) -> GroupRestraint:
    return GroupRestraint(HOST, GUEST, **REFERENCE, **springs)


def _system(force) -> mm.System:
    system = mm.System()
    for _ in range(13):
        system.addParticle(12.0)
    system.setDefaultPeriodicBoxVectors(*[mm.Vec3(*row) for row in BOX])
    system.addForce(force)
    return system


def _positions(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(scale=0.5, size=(13, 3)) + 15.0


def _forces(ctx) -> np.ndarray:
    return ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)


def test_the_group_restraint_is_the_boresch_restraint_between_the_centres_of_the_groups():
    r = _restraint()
    system = _system(r.create_force(parts=True))
    for seed in range(8):
        pos = _positions(seed)
        centres = r.centres(pos)
        assert centres.shape == (6, 3) and centres[2] == pytest.approx(pos[[0, 1, 2]].mean(axis=0))   # P0 is third
        between = r.between_points()
        assert r.values(pos) == pytest.approx(between.values(centres))
        distance_angles, dihedrals = (float(x) for x in r.energy_parts(pos))
        assert distance_angles + dihedrals == pytest.approx(float(r.energy(pos)))
        ctx = reference_context(system, pos, BOX)
        for b_rtheta, b_phi in ((1.0, 1.0), (1.0, 0.0), (0.0, 1.0), (0.3, 0.8)):
            ctx.setParameter("lambda_restraints", b_rtheta)
            ctx.setParameter("lambda_restraint_dihedrals", b_phi)
            assert potential(ctx) == pytest.approx(b_rtheta * distance_angles + b_phi * dihedrals, rel=1e-6)
    # groups of one atom each: the Boresch restraint between those atoms, energy and forces
    single = GroupRestraint(((2,), (1,), (0,)), ((3,), (4,), (5,)), **REFERENCE)
    atoms = BoreschRestraint((2, 1, 0), (3, 4, 5), **REFERENCE)
    pos = _positions(20)
    a = reference_context(_system(single.create_force()), pos, BOX)
    b = reference_context(_system(atoms.create_force()), pos, BOX)
    assert potential(a) == pytest.approx(potential(b), rel=1e-9)
    np.testing.assert_allclose(_forces(a), _forces(b), rtol=1e-7, atol=1e-6)


def test_the_force_is_the_gradient_of_the_energy_and_does_not_change_with_the_place_of_the_complex():
    r = _restraint()
    system = _system(r.create_force())
    pos = _positions(3)
    ctx = reference_context(system, pos, BOX)
    forces = _forces(ctx)
    step = 1e-5
    for atom in (0, 4, 8, 9, 12):
        for axis in range(3):
            plus, minus = pos.copy(), pos.copy()
            plus[atom, axis] += step
            minus[atom, axis] -= step
            slope = (float(r.energy(plus)) - float(r.energy(minus))) / (2 * step)
            assert forces[atom, axis] == pytest.approx(-slope, rel=1e-4, abs=1e-4)
    energy = potential(ctx)
    # the whole complex moved and turned: the same energy
    angle = 0.7
    turn = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    moved = (pos - 15.0) @ turn.T + 15.0 + np.array([0.4, -0.3, 0.2])
    assert float(r.energy(moved)) == pytest.approx(float(r.energy(pos)), rel=1e-9)
    assert potential(reference_context(system, moved, BOX)) == pytest.approx(energy, rel=1e-6)
    # the ligand written one cell away: the force is between the nearest images
    away = pos.copy()
    away[9:] += BOX[0]
    assert potential(reference_context(system, away, BOX)) == pytest.approx(energy, rel=1e-6)
    np.testing.assert_allclose(_forces(reference_context(system, away, BOX)), forces, rtol=1e-6, atol=1e-5)


def test_the_release_is_that_of_the_boresch_restraint_and_a_group_restraint_is_written_and_read():
    r = _restraint(k_r=5000.0, k_theta_a=300.0, k_theta_b=250.0, k_phi_a=200.0, k_phi_b=150.0, k_phi_c=100.0)
    same = BoreschRestraint((2, 1, 0), (3, 4, 5), **REFERENCE, k_r=5000.0, k_theta_a=300.0, k_theta_b=250.0,
                            k_phi_a=200.0, k_phi_b=150.0, k_phi_c=100.0)
    for method in ("numerical", "analytical"):
        assert r.release_free_energy(298.15, method) == same.release_free_energy(298.15, method)
    # stiff springs: the integral is Boresch's formula
    stiff = _restraint(k_r=4.0e5, k_theta_a=4000.0, k_theta_b=4000.0, k_phi_a=4000.0, k_phi_b=4000.0, k_phi_c=4000.0)
    assert stiff.release_free_energy(298.15) == pytest.approx(stiff.release_free_energy(298.15, "analytical"), abs=0.05)
    written = r.to_dict()
    assert written["type"] == "lddm" and written["host_groups"] == [[0, 1, 2], [3, 4], [5, 6, 7, 8]]
    assert GroupRestraint.from_dict(written) == r


@pytest.mark.parametrize("temperature", [298.15, 350.0])
def test_a_spring_fitted_to_a_harmonic_distribution_is_that_spring(temperature):
    """Samples of exp(-k (q - q0)^2 / 2RT): the fit gives k and q0, at every temperature and in every unit."""
    rng = np.random.default_rng(7)
    for k, q0 in ((4184.0, 0.85), (334.72, 1.4), (60.0, -2.0)):
        sigma = np.sqrt(R_GAS * temperature / k)
        fit = fit_spring(rng.normal(q0, sigma, 40000), temperature)
        assert fit["k"] == pytest.approx(k, rel=0.08) and fit["centre"] == pytest.approx(q0, abs=0.1 * sigma)
        assert fit["low"] < q0 < fit["high"] and fit["high"] - fit["low"] == pytest.approx(2.5 * sigma, rel=0.05)
        assert fit["bin"] == pytest.approx(0.5 * sigma, rel=0.02) and 20000 < fit["samples"] <= 40000
    # the same samples read at another temperature are another spring: k is RT over the variance
    samples = rng.normal(0.0, 0.1, 40000)
    assert fit_spring(samples, 2 * temperature)["k"] == pytest.approx(2 * fit_spring(samples, temperature)["k"])
    # degrees instead of radians: the force constant per square of the unit
    in_degrees = fit_spring(np.degrees(samples), temperature)["k"]
    assert in_degrees == pytest.approx(fit_spring(samples, temperature)["k"] * np.radians(1.0) ** 2, rel=1e-6)


def test_a_dihedral_angle_is_fitted_on_the_circle():
    rng = np.random.default_rng(9)
    k, temperature = 200.0, 298.15
    sigma = np.sqrt(R_GAS * temperature / k)
    around_pi = (rng.normal(np.pi, sigma, 40000) + np.pi) % (2 * np.pi) - np.pi      # written as -pi..pi
    fit = fit_spring(around_pi, temperature, periodic=True)
    assert fit["k"] == pytest.approx(k, rel=0.08) and abs(abs(fit["centre"]) - np.pi) < 0.1 * sigma
    # read as a coordinate on a line, the two halves are at the two ends of it: no spring
    with pytest.raises(RestraintError, match="three bins"):
        fit_spring(around_pi, temperature)
    with pytest.raises(RestraintError, match="spread"):
        fit_spring(np.full(100, 1.0), temperature)
    with pytest.raises(RestraintError, match="spread"):
        fit_spring([1.0, 1.1, 1.2], temperature)


# ----------------------------------------------------------------------------- the groups and the fit from frames
def _complex(seed: int = 4):
    """A chain of 30 residues with a C-alpha atom each (a bent rod, with a nitrogen beside every C-alpha) and a
    ligand of 9 heavy atoms and 3 hydrogens (a flat, long molecule) next to it. Returns (topology, positions,
    ligand atoms, protein atoms)."""
    import openmm.app as app

    rng = np.random.default_rng(seed)
    top, pos = app.Topology(), []
    chain = top.addChain("A")
    for i in range(30):
        residue = top.addResidue("ALA", chain)
        top.addAtom("N", app.element.nitrogen, residue)
        top.addAtom("CA", app.element.carbon, residue)
        ca = np.array([0.35 * i, 0.04 * i * i / 10.0, 0.0]) + rng.normal(scale=0.05, size=3)
        pos += [ca + np.array([0.0, 0.0, 0.15]), ca]
    residue = top.addResidue("LIG", top.addChain("L"))
    for i in range(9):
        top.addAtom(f"C{i}", app.element.carbon, residue)
        pos.append(np.array([5.0 + 0.14 * i, 2.5 + 0.05 * (i % 3), 0.8]) + rng.normal(scale=0.01, size=3))
    for i in range(3):
        top.addAtom(f"H{i}", app.element.hydrogen, residue)
        pos.append(np.array([5.0 + 0.3 * i, 2.5, 0.9]))
    return top, np.array(pos), list(range(60, 72)), list(range(60))


def test_the_groups_are_the_whole_and_the_far_ends_of_the_two_longest_axes():
    from cufep.alchemy.lddm import choose_groups

    top, pos, ligand, protein = _complex()
    host, guest, record = choose_groups(top, pos, ligand, protein)
    ca = list(range(1, 60, 2))
    assert host[0] == tuple(ca) and guest[0] == tuple(range(60, 69))           # every C-alpha; every heavy atom
    assert len(host[1]) == len(host[2]) == 10 and len(guest[1]) == len(guest[2]) == 3
    assert set(host[1]) <= set(ca) and set(guest[2]) <= set(range(60, 69))
    assert record["chain"] == "A" and record["c_alpha_atoms"] == 30 and record["ligand_heavy_atoms"] == 9
    for whole, first, second in (host, guest):
        points = pos[list(whole)] - pos[list(whole)].mean(axis=0)
        _u, _s, axes = np.linalg.svd(points, full_matrices=False)               # the principal axes, by another route
        to_first = pos[list(first)].mean(axis=0) - pos[list(whole)].mean(axis=0)
        to_second = pos[list(second)].mean(axis=0) - pos[list(whole)].mean(axis=0)
        assert abs(to_first @ axes[0]) / np.linalg.norm(to_first) > 0.95
        assert abs(to_second @ axes[1]) > abs(to_second @ axes[2])
    # the rule reads the shape alone: the complex moved and turned gives the same groups
    angle = 1.1
    turn = np.array([[np.cos(angle), 0.0, np.sin(angle)], [0.0, 1.0, 0.0], [-np.sin(angle), 0.0, np.cos(angle)]])
    assert choose_groups(top, pos @ turn.T + 3.0, ligand, protein)[:2] == (host, guest)
    # a ligand on a line has no orientation; a ligand of two heavy atoms neither
    line = pos.copy()
    line[60:69] = np.array([5.0, 2.5, 0.8]) + np.outer(np.arange(9), [0.14, 0.0, 0.0])
    with pytest.raises(RestraintError, match="on a line"):
        choose_groups(top, line, ligand, protein)
    with pytest.raises(RestraintError, match="fewer than three heavy atoms"):
        choose_groups(top, pos, [60, 61, 69, 70], protein)


def test_the_springs_are_those_of_the_coordinates_of_the_unrestrained_complex():
    """Frames in which the six coordinates are drawn from six harmonic distributions: the fitted restraint has
    their centres and their springs, whatever image the ligand is written in."""
    import math

    from cufep.alchemy.lddm import coordinates_of_frames, fitted_restraint

    def place(a, b, c, dist, angle, dihedral):
        bc = (c - b) / np.linalg.norm(c - b)
        n = np.cross(b - a, bc)
        n /= np.linalg.norm(n)
        m = np.cross(n, bc)
        return c + dist * (-math.cos(angle) * bc + math.sin(angle) * math.cos(dihedral) * m
                           + math.sin(angle) * math.sin(dihedral) * n)

    rng = np.random.default_rng(12)
    temperature, n = 298.15, 20000
    centres = np.array([0.9, 1.5, 1.2, 0.7, 3.1, -2.0])                     # phi_B next to the end of the circle
    springs = np.array([3000.0, 250.0, 200.0, 150.0, 120.0, 90.0])
    drawn = centres + rng.normal(size=(n, 6)) * np.sqrt(R_GAS * temperature / springs)
    box = np.eye(3) * 6.0
    frames = np.empty((n, 6, 3))
    for f, (r, ta, tb, pa, pb, pc) in enumerate(drawn):
        p2, p1, p0 = np.array([1.0, 1.0, 1.0]), np.array([1.4, 1.0, 1.0]), np.array([1.5, 1.4, 1.0])
        l0 = place(p2, p1, p0, r, ta, pa)
        l1 = place(p1, p0, l0, 0.3, tb, pb)
        l2 = place(p0, l0, l1, 0.3, 1.9, pc)
        frames[f] = [p2, p1, p0, l0, l1, l2]
    frames[::2, 3:] += box[1]                                  # the ligand a cell away in every other frame
    # the frames hold the atoms 10 to 15 of the System: P2, P1, P0 and L0, L1, L2
    frame_atoms = [10, 11, 12, 13, 14, 15]
    host, guest = ((12,), (11,), (10,)), ((13,), (14,), (15,))
    values = coordinates_of_frames(host, guest, frames, frame_atoms, np.broadcast_to(box, (n, 3, 3)))
    wrapped = (drawn[:, 3:] + np.pi) % (2 * np.pi) - np.pi
    assert values[:, :3] == pytest.approx(drawn[:, :3], abs=1e-9)
    assert np.abs((values[:, 3:] - wrapped + np.pi) % (2 * np.pi) - np.pi).max() < 1e-9
    restraint, fits = fitted_restraint(host, guest, values, temperature)
    fitted = np.array(restraint.between_points().parameters())
    assert fitted[0::2] == pytest.approx(springs, rel=0.1)
    width = np.sqrt(R_GAS * temperature / springs)
    off = (fitted[1::2] - centres + np.pi) % (2 * np.pi) - np.pi
    assert np.all(np.abs(off) < 0.15 * width)
    assert [fit["coordinate"] for fit in fits] == ["r", "theta_a", "theta_b", "phi_a", "phi_b", "phi_c"]
    assert restraint.host_groups == host and restraint.guest_groups == guest
    # fixed springs: the centres of the fits, the force constants that are given
    fixed, _fits = fitted_restraint(host, guest, values, temperature, fixed=(4184.0, 334.72))
    assert fixed.k_r == 4184.0 and fixed.k_phi_c == 334.72 and fixed.r0 == restraint.r0
    with pytest.raises(RestraintError, match="no positions"):
        coordinates_of_frames(host, ((13,), (14,), (99,)), frames, frame_atoms, box[None])
