"""The six coordinates of LDDM as its paper and its reference program define them: spherical coordinates and
Euler angles, their springs, their force and the release of the restraint (issue #34, stage 3A)."""
import dataclasses
import math

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest
from conftest import potential, reference_context

from cufep.alchemy.factory import RESTRAINT_GROUP
from cufep.alchemy.lddm import (
    EULER_COORDINATES,
    EULER_PERIODIC,
    GROUP_CENTRES,
    REFERENCE_PROGRAM_BOLTZMANN,
    SPHERICAL_EULER,
    GroupRestraint,
    SphericalEulerRestraint,
    angles_not_unique,
    choose_reference_atoms,
    energy_in_cell,
    euler_coordinates_of_frames,
    fit_euler_spring,
    fit_spring,
    fitted_euler_restraint,
    optimal_rotation,
    quaternion_matrix,
    reference_program_spring,
    restraint_atoms,
    restraint_from_dict,
    uniqueness_numbers,
    vector_room,
)
from cufep.alchemy.restraints import KCAL, R_GAS, STANDARD_VOLUME_NM3, RestraintError

N_HOST, N_GUEST = 40, 9
HOST = tuple(range(3, 3 + N_HOST))                    # (three other atoms first: the atoms are not the first ones)
GUEST = tuple(range(3 + N_HOST, 3 + N_HOST + N_GUEST))
N_ATOMS = 3 + N_HOST + N_GUEST


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _any_turn(rng) -> np.ndarray:
    """A rotation matrix drawn evenly from all rotations."""
    q = rng.normal(size=4)
    return quaternion_matrix(q / np.linalg.norm(q))


def _reference(seed: int = 1):
    """A receptor of 40 atoms and a ligand of 9 beside it: (positions of all atoms, masses, the restraint without
    reference values)."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 6.0, size=(N_ATOMS, 3))
    x[list(HOST)] = rng.normal(scale=0.9, size=(N_HOST, 3)) + 3.0
    x[list(GUEST)] = rng.normal(scale=0.3, size=(N_GUEST, 3)) + 3.0 + np.array([0.5, 0.2, -0.4])
    masses = rng.uniform(12.0, 32.0, N_ATOMS)
    probe = SphericalEulerRestraint(HOST, GUEST, masses[list(HOST)], masses[list(GUEST)], x[list(HOST)],
                                    x[list(GUEST)])
    return x, masses, probe


def _placed(x, masses, turn, vector=None) -> np.ndarray:
    """The reference with the ligand turned as a rigid body by ``turn`` about its centre of geometry and, with
    ``vector``, moved so that its centre of mass is at ``vector`` from that of the receptor."""
    out = x.copy()
    g, h = list(GUEST), list(HOST)
    cog = x[g].mean(axis=0)
    out[g] = (x[g] - cog) @ turn.T + cog
    if vector is not None:
        com_h = masses[h] @ out[h] / masses[h].sum()
        out[g] += com_h + np.asarray(vector) - masses[g] @ out[g] / masses[g].sum()
    return out


def _moved(x, rng) -> np.ndarray:
    """The whole system turned and moved."""
    return (x - 3.0) @ _any_turn(rng).T + 3.0 + rng.normal(scale=2.0, size=3)


# ----------------------------------------------------------------------------- the reference code, transcribed
def _colvars_rotation(pos1, pos2) -> np.ndarray:
    """colvartypes.cpp of Colvars: ``build_correlation_matrix``, ``compute_overlap_matrix`` and the eigenvector
    of the largest eigenvalue (``calc_optimal_rotation_impl``): the quaternion that turns pos1 onto pos2."""
    c = np.zeros((3, 3))
    for a, b in zip(pos1, pos2, strict=True):
        c += np.outer(a, b)
    (cxx, cxy, cxz), (cyx, cyy, cyz), (czx, czy, czz) = c
    s = np.zeros((4, 4))
    s[0][0] = cxx + cyy + czz
    s[1][0] = cyz - czy
    s[0][1] = s[1][0]
    s[2][0] = -cxz + czx
    s[0][2] = s[2][0]
    s[3][0] = cxy - cyx
    s[0][3] = s[3][0]
    s[1][1] = cxx - cyy - czz
    s[2][1] = cxy + cyx
    s[1][2] = s[2][1]
    s[3][1] = cxz + czx
    s[1][3] = s[3][1]
    s[2][2] = -cxx + cyy - czz
    s[3][2] = cyz + czy
    s[2][3] = s[3][2]
    s[3][3] = -cxx - cyy + czz
    values, vectors = np.linalg.eigh(s)
    return vectors[:, int(np.argmax(values))]


def _colvars_matrix(q) -> np.ndarray:
    """colvartypes.h, ``quaternion::rotation_matrix``."""
    q0, q1, q2, q3 = q
    return np.array([[q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2.0 * (q1 * q2 - q0 * q3), 2.0 * (q0 * q2 + q1 * q3)],
                     [2.0 * (q0 * q3 + q1 * q2), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2.0 * (q2 * q3 - q0 * q1)],
                     [2.0 * (q1 * q3 - q0 * q2), 2.0 * (q0 * q1 + q2 * q3), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3]])


def _reference_code(x_ref, masses, x) -> np.ndarray:
    """The six variables as the configuration files of BFEE3 define them and Colvars computes them, step by step,
    in the units and the order of this module (r, polarTheta, polarPhi, eulerTheta, eulerPhi, eulerPsi; nm, rad).

    The atom groups (configTemplate.py lines 637 to 649 and 707 to 727): ``centerReference on``,
    ``rotateReference on`` with the protein as ``fittingGroup``; colvaratoms.cpp,
    ``calc_apply_roto_translation``: the centre of geometry of the fitting group is taken off, the rotation that
    fits the fitting group onto its centred reference positions is applied, the centre of geometry of the
    reference positions is added. Then ``Orientation`` (colvarcomp_rotations.cpp, ``orientation::calc_value``):
    the rotation of the centred reference positions of the ligand onto the ligand about its centre of geometry;
    eulerTheta, eulerPhi, eulerPsi by the custom functions of lines 610 to 616 (q1..q4 there are q0..q3). And
    ``distanceDir`` between the centres of mass of the fitted groups: acos(-i2), atan2(i3, i1) (lines 681, 684);
    ``distance`` between the centres of mass (lines 920 to 928)."""
    h, g = list(HOST), list(GUEST)
    ref_h = x_ref[h] - x_ref[h].mean(axis=0)
    ref_cog = x_ref[h].mean(axis=0)
    cog = x[h].mean(axis=0)
    fit = _colvars_matrix(_colvars_rotation(x[h] - cog, ref_h))          # pos1 the group, pos2 its reference
    fitted_h = (x[h] - cog) @ fit.T + ref_cog
    fitted_g = (x[g] - cog) @ fit.T + ref_cog
    ref_g = x_ref[g] - x_ref[g].mean(axis=0)
    q0, q1, q2, q3 = _colvars_rotation(ref_g, fitted_g - fitted_g.mean(axis=0))
    euler_theta = math.asin(2 * (q0 * q2 - q3 * q1))
    euler_phi = math.atan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1 * q1 + q2 * q2))
    euler_psi = math.atan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2 * q2 + q3 * q3))
    vector = masses[g] @ fitted_g / masses[g].sum() - masses[h] @ fitted_h / masses[h].sum()
    i1, i2, i3 = vector / np.linalg.norm(vector)
    r = np.linalg.norm(masses[g] @ x[g] / masses[g].sum() - masses[h] @ x[h] / masses[h].sum())
    return np.array([r, math.acos(-i2), math.atan2(i3, i1), euler_theta, euler_phi, euler_psi])


def _same_angles(a, b, tolerance: float) -> None:
    difference = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    periodic = np.array(EULER_PERIODIC)
    difference[..., periodic] = (difference[..., periodic] + np.pi) % (2 * np.pi) - np.pi
    assert np.abs(difference).max() < tolerance, difference


# ----------------------------------------------------------------------------- 3A.1: the six coordinates
def test_a_rigid_ligand_turned_by_known_angles_has_those_angles_and_those_of_the_reference_code():
    """The ligand turned by Rz(psi) Ry(theta) Rx(phi) in the frame of the receptor and put at a known place of
    the spherical coordinates, the whole then turned and moved: the six numbers are the known ones, and the
    ones the reference code gives."""
    x_ref, masses, probe = _reference()
    assert probe.values(x_ref)[3:] == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
    rng = np.random.default_rng(11)
    cases = [(0.3, -0.4, 1.1, 1.3, 0.7, 2.0), (-2.5, 1.2, 3.0, 0.4, 2.9, -3.0), (3.1, -1.5, -3.1, 2.2, 0.05, 0.4),
             (0.0, 0.0, 0.0, 0.8, 1.5707, 3.1), (1.0, 1.5, -1.0, 0.6, 3.0, -0.1)]
    for phi, theta, psi, r, polar_theta, polar_phi in cases:
        # the axes (x, z, -y): the polar axis is -y, the azimuth runs from x towards z
        vector = r * np.array([math.sin(polar_theta) * math.cos(polar_phi), -math.cos(polar_theta),
                               math.sin(polar_theta) * math.sin(polar_phi)])
        placed = _placed(x_ref, masses, _rz(psi) @ _ry(theta) @ _rx(phi), vector)
        for x in (placed, _moved(placed, rng), _moved(placed, rng)):
            values = probe.values(x)
            _same_angles(values, [r, polar_theta, polar_phi, theta, phi, psi], 1e-9)
            _same_angles(values, _reference_code(x_ref, masses, x), 1e-9)
    # one turn at a time, each counter-clockwise about its axis of the frame: a ligand atom on the axis y, seen
    # from the centre of the ligand, goes towards z under a turn about x
    for axis, (phi, theta, psi) in enumerate(((0.2, 0, 0), (0, 0.2, 0), (0, 0, 0.2))):
        turn = (_rx, _ry, _rz)[axis](0.2)
        assert np.cross(np.eye(3)[(axis + 1) % 3], turn @ np.eye(3)[(axis + 1) % 3])[axis] > 0
        assert probe.values(_placed(x_ref, masses, turn))[3:] == pytest.approx([theta, phi, psi], abs=1e-12)
    # the ranges: euler_theta in [-pi/2, pi/2], polar_theta in [0, pi], the other three on the whole circle
    many = np.stack([_placed(x_ref, masses, _any_turn(rng), rng.normal(size=3)) for _ in range(400)])
    values = probe.values(many)
    assert values.shape == (400, 6) and (values[:, 0] > 0).all()
    assert 0 <= values[:, 1].min() and values[:, 1].max() <= np.pi and np.ptp(values[:, 1]) > 2.5
    assert -np.pi / 2 <= values[:, 3].min() and values[:, 3].max() <= np.pi / 2 and np.ptp(values[:, 3]) > 2.5
    for column in (2, 4, 5):
        assert -np.pi <= values[:, column].min() and values[:, column].max() <= np.pi
        assert np.ptp(values[:, column]) > 6.0


def test_atoms_that_moved_apart_have_the_angles_of_the_reference_code_too():
    """Not rigid bodies: every atom moved on its own (the superpositions are least squares then)."""
    x_ref, masses, probe = _reference()
    rng = np.random.default_rng(12)
    for _ in range(20):
        x = _placed(x_ref, masses, _any_turn(rng), rng.normal(scale=0.6, size=3))
        x = _moved(x + rng.normal(scale=0.08, size=x.shape), rng)
        _same_angles(probe.values(x), _reference_code(x_ref, masses, x), 1e-9)
    # the order of the atoms is that of the reference positions and of the weights: the same atoms in another
    # order with their rows are the same coordinates
    order = rng.permutation(N_GUEST)
    other = SphericalEulerRestraint(HOST, np.array(GUEST)[order], masses[list(HOST)], masses[np.array(GUEST)[order]],
                                    x_ref[list(HOST)], x_ref[np.array(GUEST)[order]])
    assert other.values(x) == pytest.approx(probe.values(x), abs=1e-12)


def test_the_least_squares_rotation_is_the_turn_of_a_turned_copy():
    rng = np.random.default_rng(13)
    points = rng.normal(size=(7, 3))
    for _ in range(10):
        turn = _any_turn(rng)
        q, eigenvalues = optimal_rotation(points, points @ turn.T + rng.normal(size=3))
        assert quaternion_matrix(q) == pytest.approx(turn, abs=1e-12) and q[0] >= 0
        assert _colvars_matrix(_colvars_rotation(points - points.mean(0), (points - points.mean(0)) @ turn.T)) \
            == pytest.approx(turn, abs=1e-12)
        assert eigenvalues[0] > eigenvalues[1] >= eigenvalues[2] >= eigenvalues[3]


def test_the_coordinates_do_not_change_with_the_place_of_the_complex_or_the_image_the_ligand_is_written_in():
    x_ref, masses, probe = _reference()
    rng = np.random.default_rng(14)
    x = _placed(x_ref, masses, _any_turn(rng)) + rng.normal(scale=0.05, size=x_ref.shape)
    values = probe.values(x)
    for _ in range(5):
        assert probe.values(_moved(x, rng)) == pytest.approx(values, abs=1e-10)
    # frames whose ligand is written in other periodic images, in a cube and in a skewed cell
    frame_atoms = np.array([*HOST, *GUEST])
    for box in (np.eye(3) * 7.0, np.array([[7.0, 0, 0], [0, 7.0, 0], [3.5, 3.5, 4.95]])):
        frames = []
        for shift in ((0, 0, 0), (1, 0, 0), (0, -1, 1), (-2, 1, 1)):
            written = x.copy()
            written[list(GUEST)] += np.array(shift) @ box
            frames.append(written[frame_atoms])
        of_frames = euler_coordinates_of_frames(probe, np.array(frames), frame_atoms, np.array([box] * 4))
        assert of_frames == pytest.approx(np.array([values] * 4), abs=1e-9)
    with pytest.raises(RestraintError, match="hold no positions of the atoms"):
        euler_coordinates_of_frames(probe, x[None, list(HOST)], np.array(HOST), np.eye(3)[None] * 7.0)


def test_angles_that_are_not_unique_are_told_with_the_reason():
    x_ref, masses, probe = _reference()
    rng = np.random.default_rng(15)
    x = _placed(x_ref, masses, _any_turn(rng)) + rng.normal(scale=0.05, size=x_ref.shape)
    assert angles_not_unique(probe, x) == []
    numbers = uniqueness_numbers(probe, x)
    assert 0 < numbers["ligand_rotation_gap"] < 2 and 0 < numbers["sin_polar_theta"] <= 1
    # a pole of the spherical coordinates: the vector on the axis -y of the frame
    on_axis = _placed(x_ref, masses, np.eye(3), [0.0, -0.9, 0.0])
    (case,) = angles_not_unique(probe, on_axis)
    assert case["angles"] == ["polar_phi"] and "polar axis" in case["reason"] and case["configurations"] == 1
    # the pole of the Euler angles: euler_theta 90 degrees; only euler_phi - euler_psi is left
    locked = _placed(x_ref, masses, _rz(0.4) @ _ry(np.pi / 2) @ _rx(1.0))
    (case,) = angles_not_unique(probe, locked)
    assert case["angles"] == ["euler_phi", "euler_psi"] and "euler_phi - euler_psi" in case["reason"]
    assert probe.values(locked)[3] == pytest.approx(np.pi / 2, abs=1e-6)
    # (another euler_phi and euler_psi with the same difference are the same configuration)
    assert _placed(x_ref, masses, _rz(0.4 + 0.3) @ _ry(np.pi / 2) @ _rx(1.0 + 0.3)) == pytest.approx(locked, abs=1e-12)
    # the centres of mass at one place: no direction
    (case,) = angles_not_unique(probe, _placed(x_ref, masses, np.eye(3), [0.0, 0.0, 0.0]))
    assert case["angles"] == ["polar_theta", "polar_phi"]
    # a symmetric arrangement: ligand atoms on a line (the turn about the line is free), in two of three frames
    line = x_ref.copy()
    line[list(GUEST)] = np.outer(np.arange(N_GUEST) - 4.0, [0.1, 0.05, 0.02]) + x_ref[list(GUEST)].mean(axis=0)
    (case,) = angles_not_unique(probe, np.stack([line, x, line]))
    assert case["angles"] == ["euler_theta", "euler_phi", "euler_psi"] and case["configurations"] == 2
    assert "on a line" in case["reason"]
    # ... and a ligand with a threefold axis whose two ends on the axis have changed places: every half turn
    # about a line across the axis fits it alike
    ring = [[1.0, 0.0, 5.0], [-0.5, math.sqrt(0.75), 5.0], [-0.5, -math.sqrt(0.75), 5.0]]
    ends = SphericalEulerRestraint((0, 1, 2), (3, 4, 5, 6, 7), [1, 1, 1], [1, 1, 1, 1, 1],
                                   [[0, 0, 0], [1, 0, 0], [0, 1, 0]], [*ring, [0, 0, 6.5], [0, 0, 3.5]])
    exchanged = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], *ring, [0, 0, 3.5], [0, 0, 6.5]])
    (case,) = angles_not_unique(ends, exchanged)
    assert case["angles"] == ["euler_theta", "euler_phi", "euler_psi"] and "two rotations fit alike" in case["reason"]
    assert angles_not_unique(ends, np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], *ring, [0, 0, 6.5], [0, 0, 3.5]])) == []
    # the atoms the frame is made of on a line: none of the five angles
    host_line = x.copy()
    host_line[list(HOST)] = np.outer(np.arange(N_HOST), [0.1, 0.0, 0.0]) + 3.0
    assert angles_not_unique(probe, host_line)[0]["angles"] == list(EULER_COORDINATES[1:])
    with pytest.raises(RestraintError, match="three or more"):
        SphericalEulerRestraint((0, 1), (2, 3, 4), [1, 1], [1, 1, 1], np.zeros((2, 3)), np.zeros((3, 3)))


# ----------------------------------------------------------------------------- 3A.3: force and release
def _restraint(probe, x_ref, **springs) -> SphericalEulerRestraint:
    centre = probe.values(x_ref)
    values = dict(r0=centre[0] + 0.05, polar_theta0=centre[1] - 0.1, polar_phi0=centre[2] + 0.2, euler_theta0=0.1,
                  euler_phi0=-0.2, euler_psi0=0.15, k_r=3000.0, k_polar_theta=200.0, k_polar_phi=150.0,
                  k_euler_theta=120.0, k_euler_phi=90.0, k_euler_psi=70.0)
    return dataclasses.replace(probe, **{**values, **springs})


def test_the_derivative_of_every_coordinate_is_that_of_finite_differences_atom_by_atom():
    """Through the two centres of mass, the superposition of the receptor and the rotation of the ligand: every
    atom, every direction, every coordinate; and the energy with it."""
    x_ref, masses, probe = _reference()
    rng = np.random.default_rng(16)
    r = _restraint(probe, x_ref)
    step = 1e-6
    for trial in range(3):
        x = _placed(x_ref, masses, _any_turn(rng), rng.normal(scale=0.5, size=3))
        x = _moved(x + rng.normal(scale=0.08, size=x.shape), rng)
        values, slopes = r.gradients(x)
        assert values == pytest.approx(r.values(x), abs=1e-14) and slopes.shape == (6, N_ATOMS, 3)
        energy, gradient = r.energy_and_gradient(x)
        assert energy == pytest.approx(float(r.energy(x)), rel=1e-12) and energy > 1.0
        for atom in range(N_ATOMS):
            for axis in range(3):
                plus, minus = x.copy(), x.copy()
                plus[atom, axis] += step
                minus[atom, axis] -= step
                difference = r.values(plus) - r.values(minus)
                periodic = np.array(EULER_PERIODIC)
                difference[periodic] = (difference[periodic] + np.pi) % (2 * np.pi) - np.pi
                # (largest slope about 1 per nm; the differences are good to about 1e-9)
                assert slopes[:, atom, axis] == pytest.approx(difference / (2 * step), rel=1e-6, abs=2e-7), \
                    (trial, atom, axis)
                slope = (float(r.energy(plus)) - float(r.energy(minus))) / (2 * step)
                assert gradient[atom, axis] == pytest.approx(slope, rel=1e-6, abs=1e-5)
        # an atom of neither group has no force; the forces have no sum and no torque (the energy does not change
        # when the whole is moved or turned)
        assert not gradient[:3].any() and np.abs(gradient).max() > 10.0
        assert gradient.sum(axis=0) == pytest.approx(0.0, abs=1e-9)
        assert np.cross(x, gradient).sum(axis=0) == pytest.approx(0.0, abs=1e-8)
    with pytest.raises(ValueError, match="one configuration"):
        r.gradients(np.stack([x, x]))


def test_the_energy_does_not_change_and_the_forces_turn_with_the_whole_system():
    x_ref, masses, probe = _reference()
    rng = np.random.default_rng(17)
    r = _restraint(probe, x_ref)
    x = _placed(x_ref, masses, _any_turn(rng), rng.normal(scale=0.5, size=3)) + rng.normal(scale=0.05, size=x_ref.shape)
    energy, gradient = r.energy_and_gradient(x)
    for _ in range(4):
        turn, shift = _any_turn(rng), rng.normal(scale=3.0, size=3)
        moved_energy, moved_gradient = r.energy_and_gradient(x @ turn.T + shift)
        assert moved_energy == pytest.approx(energy, rel=1e-10)
        assert moved_gradient == pytest.approx(gradient @ turn.T, abs=1e-7)
    # an angle on the whole circle is pulled the short way round: a centre just across the cut
    values = r.values(x)
    across = dataclasses.replace(r, polar_phi0=float(values[2]) + 2 * np.pi - 0.01)
    near = dataclasses.replace(r, polar_phi0=float(values[2]) - 0.01)
    assert float(across.energy(x)) == pytest.approx(float(near.energy(x)), rel=1e-9)


def _py_bar(euler_theta, polar_theta, distance, k_theta, k_phi, k_psi, k_polar_theta, k_polar_phi, k_r,
            temperature, cstar=1661):
    """BFEE3, third_party/py_bar.py, ``_alchemicalRestraintContributionBulk`` (lines 361 to 375), as it is
    written: degrees and A, kcal/mol/degree^2 and kcal/mol/A^2; kcal/mol."""
    boltzmann = 0.0019872041
    euler_theta = math.radians(euler_theta + 90)
    polar_theta = math.radians(polar_theta)
    k_theta *= (180 / math.pi) ** 2
    k_phi *= (180 / math.pi) ** 2
    k_psi *= (180 / math.pi) ** 2
    k_polar_theta *= (180 / math.pi) ** 2
    k_polar_phi *= (180 / math.pi) ** 2
    return boltzmann * temperature * math.log(
        8 * (math.pi ** 2) * cstar / ((distance ** 2) * math.sin(euler_theta) * math.sin(polar_theta))
        * math.sqrt(k_theta * k_phi * k_psi * k_polar_theta * k_polar_phi * k_r)
        / ((2 * math.pi * boltzmann * temperature) ** 3))


def test_the_release_of_stiff_springs_is_the_formula_of_the_reference_program():
    _x, _masses, probe = _reference()
    temperature = 300.0
    r = dataclasses.replace(probe, r0=0.62, polar_theta0=1.1, polar_phi0=-2.0, euler_theta0=0.35, euler_phi0=3.0,
                            euler_psi0=-1.0, k_r=4.0e5, k_polar_theta=5000.0, k_polar_phi=4500.0, k_euler_theta=4000.0,
                            k_euler_phi=3500.0, k_euler_psi=3000.0)
    analytical = r.release_free_energy(temperature, "analytical")
    assert analytical < 0
    # the integral over the measure r^2 sin(polar_theta) cos(euler_theta) is the formula where the springs are stiff
    assert r.release_free_energy(temperature) == pytest.approx(analytical, abs=0.01)
    softer = dataclasses.replace(r, k_euler_theta=20.0, k_polar_theta=20.0)
    assert abs(softer.release_free_energy(temperature) - softer.release_free_energy(temperature, "analytical")) > 0.1
    # the program's own lines, in its units: the same number with its sign turned (it gives what the restraint
    # costs the free ligand), but for its standard volume of 1661 A^3 where 1 mol/L is 1660.539
    per_degree2 = (np.pi / 180.0) ** 2 / KCAL
    theirs = _py_bar(math.degrees(r.euler_theta0), math.degrees(r.polar_theta0), 10 * r.r0,
                     r.k_euler_theta * per_degree2, r.k_euler_phi * per_degree2, r.k_euler_psi * per_degree2,
                     r.k_polar_theta * per_degree2, r.k_polar_phi * per_degree2, r.k_r / KCAL / 100.0, temperature,
                     cstar=1000 * STANDARD_VOLUME_NM3)
    kcal = 0.0019872041 * 4.184 / R_GAS            # the program's kB T over that of this module: 1 to seven digits
    assert -analytical / KCAL == pytest.approx(theirs / kcal, abs=2e-5)
    as_written = _py_bar(math.degrees(r.euler_theta0), math.degrees(r.polar_theta0), 10 * r.r0,
                         r.k_euler_theta * per_degree2, r.k_euler_phi * per_degree2, r.k_euler_psi * per_degree2,
                         r.k_polar_theta * per_degree2, r.k_polar_phi * per_degree2, r.k_r / KCAL / 100.0, temperature)
    assert as_written - theirs == pytest.approx(0.0019872041 * temperature * math.log(1661 / 1660.5390666), abs=1e-9)
    with pytest.raises(ValueError, match="numerical"):
        r.release_free_energy(temperature, "other")


def test_the_release_counts_the_whole_of_the_angles_and_the_standard_volume():
    """Springs on the angles too weak to hold anything: the angles fill their whole ranges, whose measure is
    4 pi for the direction of the vector and 8 pi^2 for the orientation, and what is left is the release of
    a spring on the distance alone, -kT ln(V0 / (4 pi integral of r^2 exp(-k (r - r0)^2 / 2kT)))."""
    from scipy import integrate

    _x, _masses, probe = _reference()
    temperature, k_r, r0 = 298.15, 2500.0, 0.7
    kt = R_GAS * temperature
    free = dataclasses.replace(probe, r0=r0, polar_theta0=0.3, polar_phi0=1.0, euler_theta0=-1.2, euler_phi0=2.0,
                               euler_psi0=0.5, k_r=k_r, k_polar_theta=1e-9, k_polar_phi=1e-9, k_euler_theta=1e-9,
                               k_euler_phi=1e-9, k_euler_psi=1e-9)
    shell = integrate.quad(lambda r: r * r * math.exp(-0.5 * k_r * (r - r0) ** 2 / kt), 0.0, 3.0, points=[r0])[0]
    assert STANDARD_VOLUME_NM3 == pytest.approx(1.66054, abs=1e-5)
    distance_alone = -kt * math.log(STANDARD_VOLUME_NM3 / (4 * np.pi * shell))
    assert free.release_free_energy(temperature) == pytest.approx(distance_alone, abs=1e-6)


def test_rigid_bodies_placed_evenly_have_the_measure_of_the_release():
    """Ligands as rigid bodies with every orientation alike and their centres of mass evenly in a ball about that
    of the receptor: the mean of exp(-U / kT) over them, times the volume of the ball and 8 pi^2, is the
    integral of the release, with the coordinates measured by the least-squares superpositions themselves."""
    x_ref, masses, probe = _reference()
    temperature = 298.15
    kt = R_GAS * temperature
    r = dataclasses.replace(probe, r0=0.55, polar_theta0=0.5, polar_phi0=3.0, euler_theta0=1.0, euler_phi0=-3.0,
                            euler_psi0=0.4, k_r=120.0, k_polar_theta=4.0, k_polar_phi=3.0, k_euler_theta=5.0,
                            k_euler_phi=2.5, k_euler_psi=3.5)
    rng = np.random.default_rng(18)
    radius, n = 1.3, 200000                # (the spring on r leaves exp(-14) at the radius)
    g, h = list(GUEST), list(HOST)
    q = rng.normal(size=(n, 4))
    turns = quaternion_matrix(q / np.linalg.norm(q, axis=1, keepdims=True))
    direction = rng.normal(size=(n, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    vectors = direction * radius * rng.uniform(size=(n, 1)) ** (1 / 3)
    centred = x_ref[g] - masses[g] @ x_ref[g] / masses[g].sum()
    host = _moved(x_ref, rng)[h]                                         # the receptor anywhere, the same for all
    com_h = masses[h] @ host / masses[h].sum()
    guests = np.einsum("nab,ib->nia", turns, centred) + com_h + vectors[:, None, :]
    values = r.geometry(np.broadcast_to(host, (n, N_HOST, 3)), guests)["values"]
    d = r.deviations(values)
    weights = np.exp(-0.5 * np.sum(r.springs() * d * d, axis=1) / kt)
    z = weights.mean() * (4.0 / 3.0 * np.pi * radius ** 3) * 8.0 * np.pi ** 2
    release = -kt * math.log(8.0 * np.pi ** 2 * STANDARD_VOLUME_NM3 / z)
    error = kt * weights.std() / weights.mean() / math.sqrt(n)           # of the logarithm of a mean
    assert 0.01 < error < 0.06
    assert release == pytest.approx(r.release_free_energy(temperature), abs=4 * error)
    # the same bodies have the densities of the measure: cos(polar_theta) and sin(euler_theta) are even, and the
    # three angles on the circle are; r^3 is even in the ball
    for sample, low, high in ((np.cos(values[:, 1]), -1, 1), (np.sin(values[:, 3]), -1, 1),
                              (values[:, 2], -np.pi, np.pi), (values[:, 4], -np.pi, np.pi),
                              (values[:, 5], -np.pi, np.pi), (values[:, 0] ** 3, 0, radius ** 3)):
        counts = np.histogram(sample, bins=10, range=(low, high))[0]
        assert counts.sum() == n and np.abs(counts - n / 10).max() < 5 * math.sqrt(n / 10 * 0.9)


def test_a_restraint_is_written_with_its_scheme_its_version_and_its_conventions_and_read_again():
    x_ref, _masses, probe = _reference()
    r = _restraint(probe, x_ref)
    written = r.to_dict()
    assert written["type"] == "lddm" and written["coordinates"] == SPHERICAL_EULER and written["version"] == 1
    assert written["conventions"]["order"] == list(EULER_COORDINATES)
    assert written["conventions"]["measure"] == "r^2 sin(polar_theta) cos(euler_theta)"
    assert written["host_atoms"] == list(HOST) and len(written["host_reference"]) == N_HOST
    import json

    again = SphericalEulerRestraint.from_dict(json.loads(json.dumps(written)))
    assert again == r and again.values(x_ref) == pytest.approx(r.values(x_ref), abs=0)
    for change in ({"version": 2}, {"coordinates": "group_centres"},
                   {"conventions": {**written["conventions"], "polar_theta": "acos(z / r)"}}):
        with pytest.raises(RestraintError, match="version|conventions"):
            SphericalEulerRestraint.from_dict({**written, **change})


# ----------------------------------------------------------------------------- 3A.2: centres and springs
@pytest.mark.parametrize("temperature", [298.15, 350.0])
def test_the_fit_of_a_coordinate_is_the_spring_of_a_harmonic_distribution(temperature):
    rng = np.random.default_rng(19)
    for k, q0, periodic in ((3000.0, 0.85, False), (150.0, 1.4, False), (90.0, 3.1, True), (60.0, -3.0, True)):
        sigma = math.sqrt(R_GAS * temperature / k)
        samples = rng.normal(q0, sigma, 40000)
        if periodic:
            samples = (samples + np.pi) % (2 * np.pi) - np.pi                    # written in -pi..pi: cut at the peak
        fit = fit_euler_spring(samples, temperature, periodic)
        assert fit["k"] == pytest.approx(k, rel=0.08)
        assert abs((fit["centre"] - q0 + np.pi) % (2 * np.pi) - np.pi) < 0.1 * sigma
        assert fit["maxima"] == 1 and len(fit["peaks"]) == 1
        assert abs((fit["peaks"][0] - q0 + np.pi) % (2 * np.pi) - np.pi) < 0.2 + sigma
        assert fit["high"] - fit["low"] == pytest.approx(4.5 * sigma, rel=0.05) and fit["bin"] == pytest.approx(
            0.5 * sigma, rel=0.02)


def test_a_distribution_with_several_peaks_is_fitted_at_its_highest_and_all_of_them_are_told():
    """Two peaks on the circle, the higher one at the cut of -pi..pi: the spring and the centre are those of the
    higher peak, and the record says where both are and which samples were fitted. (``fit_spring`` through all
    the samples has bins of half their standard deviation, 0.8 rad here: it gives 2.8 kJ/mol/rad^2 where each
    peak has 120.)"""
    rng = np.random.default_rng(20)
    temperature, k = 298.15, 120.0
    sigma = math.sqrt(R_GAS * temperature / k)
    samples = np.concatenate([rng.normal(3.1, sigma, 30000), rng.normal(-0.3, sigma, 12000)])
    samples = (samples + np.pi) % (2 * np.pi) - np.pi
    fit = fit_euler_spring(samples, temperature, periodic=True)
    assert fit["maxima"] == 2 and fit["peaks"] == pytest.approx([-0.3, 3.1], abs=0.1)
    assert fit["k"] == pytest.approx(k, rel=0.08) and -np.pi <= fit["centre"] < np.pi
    assert abs((fit["centre"] - 3.1 + np.pi) % (2 * np.pi) - np.pi) < 0.1 * sigma
    assert fit["of_peak"]["samples"] == 30000 and fit["samples"] <= 30000
    assert -0.3 < fit["of_peak"]["high"] < 3.1 or -0.3 < fit["of_peak"]["low"] < 3.1     # a border between the two
    assert fit_spring(samples, temperature, periodic=True)["k"] < 0.1 * k
    # a coordinate with ends, the higher peak at either end of its line
    for high_peak, low_peak in ((0.4, 0.9), (0.9, 0.4)):
        line = np.concatenate([rng.normal(high_peak, 0.03, 30000), rng.normal(low_peak, 0.03, 20000)])
        fit = fit_euler_spring(line, temperature)
        assert fit["maxima"] == 2 and fit["peaks"] == pytest.approx(sorted((high_peak, low_peak)), abs=0.03)
        assert fit["k"] == pytest.approx(R_GAS * temperature / 0.03 ** 2, rel=0.08)
        assert fit["centre"] == pytest.approx(high_peak, abs=0.003) and fit["of_peak"]["samples"] == 30000
        assert line.min() <= fit["of_peak"]["low"] < fit["of_peak"]["high"] <= line.max()
    # one peak: the fit of all samples, nothing said of a peak
    one = fit_euler_spring(rng.normal(0.4, 0.03, 30000), temperature)
    assert one["maxima"] == 1 and "of_peak" not in one
    with pytest.raises(RestraintError, match="spread"):
        fit_euler_spring(np.full(50, 1.0), temperature, periodic=True)


def _histogram_of_colvars(density, width, lower, n_bins, total=1.0e6):
    """Samples that fill the bins of a histogram of Colvars exactly as ``density`` does at their middles."""
    middles = lower + width * (np.arange(n_bins) + 0.5)
    counts = np.round(total * density(middles) * width).astype(int)
    return np.repeat(middles, counts), middles, counts


def test_the_fit_of_the_reference_program_is_another_rule_than_the_fit_of_cufep():
    """A known harmonic distribution, exp(-k (q - q0)^2 / 2kT) with k in kcal/mol per degree^2: ``fit_spring``
    gives k. The lines of the reference program give k / (2 (kT)^2) with kT in kcal/mol, which it uses as the
    force constant of U = forceConstant (q - q0)^2 / 2: 1.407 k at 300 K, another number at another
    temperature."""
    k, q0 = 0.02, 37.3                                  # kcal/mol/degree^2, degrees
    rng = np.random.default_rng(21)
    for temperature, ratio in ((300.0, 1.407), (350.0, 1.034)):
        kt = REFERENCE_PROGRAM_BOLTZMANN * temperature
        assert 1.0 / (2.0 * kt * kt) == pytest.approx(ratio, abs=5e-4)
        sigma = math.sqrt(kt / k)
        samples, _middles, counts = _histogram_of_colvars(
            lambda q, s=sigma: np.exp(-0.5 * ((q - q0) / s) ** 2) / (s * math.sqrt(2 * np.pi)), 1.0, -90.0, 180)
        theirs = reference_program_spring(samples, temperature, 1.0, -90.0)
        assert theirs["centre"] == pytest.approx(37.5) and theirs["bin"] == 1.0     # the middle of the fullest bin
        # (the counts are whole numbers: the logarithms of three bins of 70000 samples are good to 1e-5)
        assert theirs["coefficient"] == pytest.approx(k / (2.0 * kt * kt), rel=2e-3)
        assert theirs["coefficient"] / k == pytest.approx(ratio, rel=2e-3)
        assert theirs["samples"] == int(counts[[125, 127, 129]].sum())
        # cuFEP's rule on samples of the same distribution, in the same units
        assert fit_spring(rng.normal(q0, sigma, 40000), temperature)["k"] / KCAL == pytest.approx(k, rel=0.08)
    # drawn samples, as many as the frames of an MD for the restraint: the three bins of the program against
    # the bins of two standard deviations each way, weighted
    kt = REFERENCE_PROGRAM_BOLTZMANN * 300.0
    sigma = math.sqrt(kt / k)
    theirs = np.array([reference_program_spring(rng.normal(q0, sigma, 4000), 300.0, 1.0, -90.0)["coefficient"]
                       for _ in range(200)])
    ours = np.array([fit_spring(rng.normal(q0, sigma, 4000), 300.0)["k"] / KCAL for _ in range(200)])
    # (measured: the number of the program scatters by 1.08 k about 2.97 k, the fullest of 1 degree bins with 290
    # samples being higher above its neighbours than the density is; with 400000 samples it is 1.43 k, scatter
    # 0.14 k. The fit of cuFEP: 0.98 k, scatter 0.03 k)
    assert np.mean(ours) == pytest.approx(k, rel=0.04) and np.std(ours) < 0.08 * k
    assert np.std(theirs) > 5 * np.std(ours) and np.mean(theirs) > 2 * k
    # where the program stops
    with pytest.raises(RestraintError, match="two bins from an end"):
        at_the_end = np.concatenate([np.full(100, -89.5), np.linspace(-88.0, -80.0, 20)])
        reference_program_spring(at_the_end, 300.0, 1.0, -90.0)
    with pytest.raises(RestraintError, match="empty"):
        reference_program_spring(np.array([0.5] * 50 + [1.5] * 40 + [3.5] * 5 + [9.5]), 300.0, 1.0, -3.0)


def test_the_springs_of_a_complex_are_those_its_six_coordinates_were_drawn_with():
    """Frames of a complex whose six coordinates are drawn from known harmonic distributions, from four
    trajectories, the ligand written in any image: the reference values and the springs come back, with the
    record of every fit and of the trajectories alone."""
    x_ref, masses, probe = _reference()
    rng = np.random.default_rng(22)
    temperature = 298.15
    kt = R_GAS * temperature
    centres = np.array([0.8, 1.9, 3.0, 0.3, -3.1, 1.0])
    springs = np.array([4000.0, 300.0, 250.0, 220.0, 180.0, 150.0])
    n = 6000
    drawn = centres + rng.normal(size=(n, 6)) * np.sqrt(kt / springs)
    box = np.eye(3) * 8.0
    frame_atoms = np.array([*GUEST, *HOST])                       # (the frames hold the atoms in another order)
    frames = np.empty((n, len(frame_atoms), 3))
    for f, (r, polar_theta, polar_phi, theta, phi, psi) in enumerate(drawn):
        vector = r * np.array([math.sin(polar_theta) * math.cos(polar_phi), -math.cos(polar_theta),
                               math.sin(polar_theta) * math.sin(polar_phi)])
        x = _moved(_placed(x_ref, masses, _rz(psi) @ _ry(theta) @ _rx(phi), vector), rng)
        x[list(GUEST)] += rng.integers(-1, 2, size=3) @ box
        frames[f] = x[frame_atoms]
    values = euler_coordinates_of_frames(probe, frames, frame_atoms, box[None])
    _same_angles(values, drawn, 1e-8)
    trajectory = np.repeat(np.arange(4), n // 4)
    fitted, fits = fitted_euler_restraint(probe, values, temperature, trajectory)
    assert [fit["coordinate"] for fit in fits] == list(EULER_COORDINATES)
    assert [fit["unit"] for fit in fits] == ["nm", "rad", "rad", "rad", "rad", "rad"]
    assert [fit["periodic"] for fit in fits] == list(EULER_PERIODIC)
    sigma = np.sqrt(kt / springs)
    off = fitted.centres() - centres
    off[np.array(EULER_PERIODIC)] = (off[np.array(EULER_PERIODIC)] + np.pi) % (2 * np.pi) - np.pi
    assert (np.abs(off) < 0.1 * sigma).all()
    assert fitted.springs() == pytest.approx(springs, rel=0.15)
    assert fitted.host_atoms == probe.host_atoms and fitted.guest_reference == probe.guest_reference
    for i, fit in enumerate(fits):
        assert fit["temperature_K"] == temperature and fit["frames"] == n and fit["energy_unit"] == "kJ/mol"
        assert fit["samples"] > 0.9 * n and fit["bin"] == pytest.approx(0.5 * sigma[i], rel=0.05)
        assert [t["trajectory"] for t in fit["trajectories"]] == [0, 1, 2, 3]
        assert all(t["frames"] == n // 4 for t in fit["trajectories"])
        assert [t["k"] for t in fit["trajectories"]] == pytest.approx([springs[i]] * 4, rel=0.3)
        between = fit["between_trajectories"]
        assert 0 < between["centre"] < 0.5 * sigma[i] and 0 < between["k"] < 0.5 * springs[i]
    # the two force constants that are given instead of the fitted ones: the centres stay
    fixed, _fits = fitted_euler_restraint(probe, values, temperature, fixed=(4184.0, 334.72))
    assert fixed.springs() == pytest.approx([4184.0, *[334.72] * 5])
    assert fixed.centres() == pytest.approx(fitted.centres())
    assert "trajectories" not in _fits[0]
    # a trajectory too short for a fit of its own is told with the reason
    short = np.concatenate([np.zeros(n - 5, dtype=int), np.ones(5, dtype=int)])
    alone = fitted_euler_restraint(probe, values, temperature, short)[1][0]["trajectories"]
    assert alone[1]["k"] is None and "too few samples" in alone[1]["reason"] and alone[0]["k"] is not None


# ----------------------------------------------------------------------------- 3A.3, 3A.4: the force of OpenMM
SKEWED = np.array([[7.0, 0.0, 0.0], [0.0, 7.0, 0.0], [3.5, 3.5, 4.95]])


def _system(masses, box, *forces) -> mm.System:
    system = mm.System()
    for mass in masses:
        system.addParticle(float(mass))
    system.setDefaultPeriodicBoxVectors(*[mm.Vec3(*row) for row in box])
    for force in forces:
        system.addForce(force)
    return system


def _forces(ctx) -> np.ndarray:
    return ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)


@pytest.mark.parametrize("platform", ["Reference", "CPU"])
def test_the_force_of_openmm_has_the_energy_and_the_forces_of_the_coordinates(platform):
    """The restraint as forces of stock OpenMM (20 least-squares rotations and 3 components of the vector between
    the centres of mass in one force of collective variables) against the energy and the derivative of this
    module: the ligand turned any way, every atom moved, the whole complex moved and turned, the ligand written
    in another periodic image of a skewed cell, the restraint partly on."""
    x_ref, masses, probe = _reference()
    r = _restraint(probe, x_ref)
    force = r.create_force(particles=N_ATOMS)
    assert force.getNumCollectiveVariables() == 23 and force.getForceGroup() == RESTRAINT_GROUP
    assert force.getName() == "cufep_spherical_euler_restraint"
    ctx = reference_context(_system(masses, SKEWED, force), x_ref, SKEWED, platform)
    rng = np.random.default_rng(23)
    for trial in range(10):
        x = _placed(x_ref, masses, _any_turn(rng), rng.normal(scale=0.4, size=3))
        x += rng.normal(scale=0.06, size=x.shape)
        if trial % 2:
            x = _moved(x, rng)
        energy, gradient = r.energy_and_gradient(x)
        written = x.copy()
        if trial % 3 == 2:
            written[list(GUEST)] += rng.integers(-2, 3, size=3) @ SKEWED
            assert energy_in_cell(r, written, SKEWED) == pytest.approx(energy, rel=1e-10)
        ctx.setPositions(written)
        for coefficient in (1.0, 0.3):
            ctx.setParameter("lambda_restraints", coefficient)
            assert potential(ctx) == pytest.approx(coefficient * energy, rel=1e-9)
            forces = _forces(ctx)
            np.testing.assert_allclose(forces, -coefficient * gradient, rtol=1e-7, atol=1e-7 * np.abs(gradient).max())
            assert not forces[:3].any()
    # the receptor atoms and the ligand are one molecule for OpenMM: what moves molecules moves them together
    together = [set(m) for m in ctx.getMolecules() if HOST[0] in m]
    assert together == [set(HOST) | set(GUEST)]
    with pytest.raises(RestraintError, match="no two parts"):
        r.create_force(parts=True)


def test_the_vector_between_the_centres_is_measured_right_where_it_has_room_in_the_cell():
    """The three components of the vector between the centres of mass, as the force measures them with periodic
    distances: the periodic displacement in every place of a rectangular cell, and in a skewed cell wherever
    ``vector_room`` is positive (beyond that they can be those of another image)."""
    from cufep.alchemy.lrc import minimum_image

    rng = np.random.default_rng(28)
    x0 = rng.normal(scale=0.2, size=(6, 3))
    weights = (np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0]))
    r = SphericalEulerRestraint((0, 1, 2), (3, 4, 5), *weights, x0[:3], x0[3:])
    force = r.create_force(particles=6)
    skewed = np.array([[2.5, 0, 0], [-0.8, 2.2, 0], [0.9, -1.0, 2.0]])
    for box, everywhere in ((np.eye(3) * 2.4, True), (skewed, False)):
        assert vector_room([0.3, 1.2], box) == pytest.approx(0.5 * box.diagonal().min() - np.array([0.3, 1.2]) - 0.1)
        with_room = wrong = 0
        for k in range(3):
            component = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(force.getCollectiveVariable(k)))
            ctx = reference_context(_system(np.ones(6), box, component), x0, box)
            for _ in range(400):
                x = x0.copy()
                x[3:] += rng.uniform(-2, 2, size=3) @ box
                ctx.setPositions(x)
                d = weights[1] @ x[3:] / 6.0 - weights[0] @ x[:3] / 6.0
                image = minimum_image(d[None], box)[0]
                if everywhere or vector_room(np.linalg.norm(image), box)[0] > 0:
                    with_room += 1
                    assert potential(ctx) == pytest.approx(image[k], abs=1e-12)
                else:
                    wrong += abs(potential(ctx) - image[k]) > 1e-6
        assert with_room > 100 and (everywhere or wrong > 0)


def test_the_energy_of_md_with_the_force_is_conserved():
    """Two molecules of harmonic bonds, the atoms of one restrained to the other with the force of the six
    coordinates: the total energy of 4000 steps of 0.5 fs without a thermostat keeps to the size of the error of
    the integrator, which the same molecules without the restraint show."""
    rng = np.random.default_rng(24)
    n_host, n_guest = 10, 6
    host, guest = tuple(range(n_host)), tuple(range(n_host, n_host + n_guest))
    x = np.concatenate([rng.normal(scale=0.35, size=(n_host, 3)), rng.normal(scale=0.2, size=(n_guest, 3)) + 0.7]) + 3.0
    masses = np.full(n_host + n_guest, 12.0)
    probe = SphericalEulerRestraint(host, guest, masses[:n_host], masses[n_host:], x[:n_host], x[n_host:])
    here = probe.values(x)
    r = dataclasses.replace(probe, r0=here[0] + 0.05, polar_theta0=here[1] + 0.2, polar_phi0=here[2] - 0.3,
                            euler_theta0=0.3, euler_phi0=-0.4, euler_psi0=0.5, k_r=2000.0, k_polar_theta=400.0,
                            k_polar_phi=300.0, k_euler_theta=250.0, k_euler_phi=200.0, k_euler_psi=150.0)

    def bonds() -> mm.HarmonicBondForce:
        """Every pair of atoms of a molecule held at its distance: two bodies that bend a little."""
        force = mm.HarmonicBondForce()
        for atoms in (host, guest):
            for i in atoms:
                for j in atoms:
                    if i < j:
                        force.addBond(i, j, float(np.linalg.norm(x[i] - x[j])), 2000.0)
        return force

    def spread_of_the_energy(*forces) -> tuple[float, float]:
        integrator = mm.VerletIntegrator(0.0005)
        ctx = mm.Context(_system(masses, np.eye(3) * 8.0, *forces), integrator,
                         mm.Platform.getPlatformByName("Reference"))
        ctx.setPositions(x)
        ctx.setVelocitiesToTemperature(300.0, 3)
        total, restraint = [], []
        for _ in range(40):
            integrator.step(100)
            state = ctx.getState(getEnergy=True)
            total.append((state.getPotentialEnergy() + state.getKineticEnergy()).value_in_unit(u.kilojoule_per_mole))
            restraint.append(potential(ctx, {RESTRAINT_GROUP}))
        return float(np.ptp(total)), float(np.ptp(restraint))

    free, _none = spread_of_the_energy(bonds())
    held, of_restraint = spread_of_the_energy(bonds(), r.create_force(particles=n_host + n_guest))
    # (measured: the total energy, 121 kJ/mol, moves by 0.0011 kJ/mol with the restraint and by 0.0008 without,
    # while the energy of the restraint moves by 61 kJ/mol and its angles by up to 1 rad; with half the step,
    # by 0.0003 and 0.0002)
    assert of_restraint > 10.0 and held < 0.005 and held < 3 * free


def test_the_energies_of_all_states_of_a_leg_with_the_force_are_those_of_setting_each_state():
    """A ligand that is decoupled while the restraint of the six coordinates comes on (the synchronous path): the
    evaluation of the energies of all windows equals switching the Context to each state, also with the ligand
    written one cell further; and the restraint of the Context is the one the positions give."""
    from conftest import build_dipeptides_in_water

    from cufep.alchemy.factory import make_alchemical_system
    from cufep.alchemy.paths import LegPath
    from cufep.alchemy.schedule import schedule_from_windows
    from cufep.sampling.states import StateEnergyEvaluator, set_state

    system, top, pos, box, ligand, other = build_dipeptides_in_water()
    atoms = list(top.atoms())
    heavy = lambda molecule: tuple(i for i in molecule if atoms[i].element.symbol != "H")            # noqa: E731
    masses = np.array([system.getParticleMass(i).value_in_unit(u.dalton) for i in range(system.getNumParticles())])
    host, guest = heavy(other), heavy(ligand)
    probe = SphericalEulerRestraint(host, guest, masses[list(host)], masses[list(guest)], pos[list(host)],
                                    pos[list(guest)])
    here = probe.values(pos)
    restraint = dataclasses.replace(probe, **dict(zip(
        ("r0", "polar_theta0", "polar_phi0", "euler_theta0", "euler_phi0", "euler_psi0"),
        (float(v) + 0.05 for v in here), strict=True)))
    path = LegPath("complex", "synchronous")
    alch = make_alchemical_system(system, ligand)
    alch.system.addForce(restraint.create_force(parts=path.restraint_in_parts, particles=system.getNumParticles()))
    windows = {"discharge": [0.0, 0.5, 1.0], "vanish": [0.0, 0.2, 0.5, 0.8, 1.0]}
    schedule = schedule_from_windows(list(path.stages), windows, windows, path=path)
    assert len(schedule.states) == 7 and 0.0 < schedule.states[3].lambda_restraints < 1.0
    integrator = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds)
    integrator.setRandomNumberSeed(3)
    ctx = mm.Context(alch.system, integrator, mm.Platform.getPlatformByName("CPU"),
                     {"Threads": "1", "DeterministicForces": "true"})
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in box])
    ctx.setPositions(pos)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
    set_state(ctx, schedule.states[3])
    integrator.step(50)
    kt = R_GAS * 300.0

    def energies():
        reduced = StateEnergyEvaluator(ctx, schedule.states, 300.0, None).reduced_potentials(
            restore=schedule.states[3])[0]
        direct = []
        for state in schedule.states:
            set_state(ctx, state)
            direct.append(potential(ctx) / kt)
        set_state(ctx, schedule.states[3])
        return reduced, np.array(direct)

    reduced, direct = energies()
    assert np.abs((reduced - reduced[0]) - (direct - direct[0])).max() < 1e-6          # kT, double precision
    set_state(ctx, schedule.states[-1])                                               # the whole restraint
    state = ctx.getState(getEnergy=True, getPositions=True, groups={RESTRAINT_GROUP})
    now = np.asarray(state.getPositions(asNumpy=True).value_in_unit(u.nanometer))
    in_context = state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    assert in_context > 0.1 and in_context == pytest.approx(energy_in_cell(restraint, now, box), rel=1e-9)
    moved = now.copy()
    moved[ligand] += box[0]
    ctx.setPositions(moved)
    assert potential(ctx, {RESTRAINT_GROUP}) == pytest.approx(in_context, rel=1e-9)
    set_state(ctx, schedule.states[3])
    again, direct_again = energies()
    # (the nonbonded forces of the CPU platform are in single precision: the same to 6e-5 kT after the move)
    assert np.abs((again - again[0]) - (reduced - reduced[0])).max() < 1e-3
    assert np.abs((direct_again - direct_again[0]) - (direct - direct[0])).max() < 1e-3


# ----------------------------------------------------------------------------- 3A.4: atoms and records
def _topology(chains, ligand):
    """A topology of protein chains and a ligand: ``chains`` lists the elements of the atoms of each chain,
    ``ligand`` those of the ligand."""
    import openmm.app as app

    top = app.Topology()
    for elements in chains:
        chain = top.addChain()
        residue = top.addResidue("ALA", chain)
        for k, symbol in enumerate(elements):
            top.addAtom(f"{symbol}{k}", app.Element.getBySymbol(symbol), residue)
    chain = top.addChain()
    residue = top.addResidue("LIG", chain)
    for k, symbol in enumerate(ligand):
        top.addAtom(f"{symbol}{k}", app.Element.getBySymbol(symbol), residue)
    return top


def test_the_atoms_are_the_heavy_atoms_of_the_chain_at_the_ligand_and_of_the_ligand():
    rng = np.random.default_rng(25)
    top = _topology([["C", "H", "N", "C", "O", "H"], ["C", "C", "H", "N", "S"]], ["C", "H", "O", "N", "H", "C"])
    x = rng.normal(scale=0.3, size=(17, 3))
    x[:6] += [3.0, 0.0, 0.0]                                   # the first chain far from the ligand
    x[6:11] += [0.8, 0.0, 0.0]                                 # the second one beside it
    masses = np.arange(17) + 1.0
    restraint, record = choose_reference_atoms(top, x, range(11, 17), range(11), masses)
    assert restraint.host_atoms == (6, 7, 9, 10) and restraint.guest_atoms == (11, 13, 14, 16)
    assert restraint.host_weights == (7.0, 8.0, 10.0, 11.0) and restraint.guest_weights == (12.0, 14.0, 15.0, 17.0)
    assert np.array(restraint.host_reference) == pytest.approx(x[[6, 7, 9, 10]])
    assert np.array(restraint.guest_reference) == pytest.approx(x[[11, 13, 14, 16]])
    assert restraint.values(x)[3:] == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
    assert record["coordinates"] == SPHERICAL_EULER and record["version"] == 1
    assert record["receptor_heavy_atoms"] == 4 and record["ligand_heavy_atoms"] == 4 and record["chain"] == "2"
    # the ligand with two heavy atoms, or with its heavy atoms on a line: no orientation
    with pytest.raises(RestraintError, match="fewer than three heavy atoms"):
        choose_reference_atoms(_topology([["C", "N", "C"]], ["C", "H", "O"]), x[:6], range(3, 6), range(3), masses[:6])
    line = x.copy()
    line[[11, 13, 14, 16]] = np.outer([0.0, 1.0, 2.0, 3.5], [0.1, 0.05, 0.0])
    with pytest.raises(RestraintError, match="on a line"):
        choose_reference_atoms(top, line, range(11, 17), range(11), masses)
    with pytest.raises(RestraintError, match="fewer than three heavy atoms"):
        choose_reference_atoms(_topology([["C", "N", "H"]], ["C", "N", "O"]), x[:6], range(3, 6), range(3), masses[:6])


def test_a_record_names_its_coordinates_and_one_that_names_none_is_of_the_centres_of_groups():
    import json

    x_ref, _masses, probe = _reference()
    r = _restraint(probe, x_ref)
    assert restraint_from_dict(r.to_dict()) == r
    assert restraint_atoms(r) == (list(HOST), list(GUEST))
    # a run that starts again builds the System of its leg from the record: the same force, to the last digit
    again = restraint_from_dict(json.loads(json.dumps(r.to_dict())))
    assert mm.XmlSerializer.serialize(again.create_force(particles=N_ATOMS)) == \
        mm.XmlSerializer.serialize(r.create_force(particles=N_ATOMS))
    groups = GroupRestraint(((0, 1, 2), (3, 4), (5, 6, 7, 8)), ((9, 10, 11, 12), (9, 10), (12,)), 0.9, 1.5, 1.2, 0.7,
                            -2.9, 2.0)
    written = groups.to_dict()
    assert written["coordinates"] == GROUP_CENTRES and written["version"] == 1
    assert restraint_from_dict(written) == groups
    # a record of the first version of the type: no coordinates are named
    earlier = {key: value for key, value in written.items() if key not in ("coordinates", "version")}
    assert restraint_from_dict(earlier) == groups
    with pytest.raises(RestraintError, match="version"):
        restraint_from_dict({**written, "version": 2})


# ----------------------------------------------------------------------------- 3A.4: in a calculation
def _system_xml(topology, masses=None) -> str:
    """A System with a particle for every atom of ``topology``, as a prepared complex holds it."""
    system = mm.System()
    for k, atom in enumerate(topology.atoms()):
        system.addParticle(atom.element.mass if masses is None else float(masses[k]))
    return mm.XmlSerializer.serialize(system)


def test_the_coordinates_of_the_restraint_are_a_setting_and_its_default_is_recorded_as_before():
    from pydantic import ValidationError
    from test_lddm import _config

    from cufep.workflow import restraint_made_with

    assert _config().restraints.coordinates == "group_centres"
    assert _config(restraints={"type": "lddm"}).restraints.coordinates == "group_centres"
    cfg = _config(restraints={"type": "lddm", "coordinates": "spherical_euler", "force_constants": "fitted"},
                  alchemy={"restraint_schedule": "synchronous"})
    assert cfg.restraints.coordinates == "spherical_euler"
    _config(restraints={"type": "lddm", "coordinates": "spherical_euler"})               # with the first schedule too
    for sections, said in (
            ({"restraints": {"coordinates": "spherical_euler"}}, "names coordinates of restraints.type: lddm"),
            ({"restraints": {"type": "lddm", "coordinates": "spherical_euler"},
              "alchemy": {"restraint_schedule": "staged"}}, "the two parts of the staged schedule")):
        with pytest.raises(ValidationError, match=said):
            _config(**sections)
    # what a restraint is recorded to be made with: the coordinates of before are not named, so that the
    # record of a restraint made before there were others is still the one of this run
    assert "coordinates" not in restraint_made_with(_config(restraints={"type": "lddm"}))
    assert "coordinates" not in restraint_made_with(_config())
    assert restraint_made_with(cfg)["coordinates"] == "spherical_euler"


def test_a_stored_restraint_gives_its_release_and_is_of_the_coordinates_the_run_asks_for(tmp_path):
    """Re-analysis and restart: the release of a stored restraint of these coordinates is that of its record, and
    a stored restraint is used again only by a run that asks for its coordinates; one made before they could be
    named is of the centres of groups."""
    import json

    from test_lddm import _config

    from cufep.workflow import WorkflowError, check_restraint_file, restraint_made_with, restraint_release_of

    x_ref, _masses, probe = _reference()
    r = _restraint(probe, x_ref)
    euler = _config(restraints={"type": "lddm", "coordinates": "spherical_euler"})
    groups = _config(restraints={"type": "lddm"})
    leg_dir = tmp_path / "complex"
    leg_dir.mkdir()
    rfile = leg_dir / "restraint.json"
    stored = {"restraint": r.to_dict(), "info": {"selection": "interactions", "type": "lddm",
                                                 "coordinates": "spherical_euler", "force_constants": "openfe"},
              "made_with": restraint_made_with(euler)}
    rfile.write_text(json.dumps(stored))
    attrs = {"states": [{"lambda_restraints": 0.0}, {"lambda_restraints": 1.0}]}
    assert restraint_release_of(leg_dir, attrs, 300.0) == pytest.approx(
        (r.release_free_energy(300.0), r.release_free_energy(300.0, "analytical")))
    assert check_restraint_file(json.loads(rfile.read_text()), rfile, euler, lambda line: None) is True
    with pytest.raises(WorkflowError, match="coordinates: spherical_euler -> not given"):
        check_restraint_file(stored, rfile, groups, lambda line: None)
    # a restraint between the centres of groups whose record was written before the setting existed
    earlier = {"restraint": {}, "info": {"selection": "interactions", "type": "lddm", "force_constants": "openfe"},
               "made_with": {key: value for key, value in groups.restraints.model_dump(mode="json").items()
                             if key != "coordinates"}}
    assert check_restraint_file(earlier, rfile, groups, lambda line: None) is True
    with pytest.raises(WorkflowError, match="coordinates: not recorded -> spherical_euler"):
        check_restraint_file(earlier, rfile, euler, lambda line: None)


def test_the_restraint_of_a_leg_in_the_coordinates_of_the_paper_is_fitted_to_its_frames():
    import hashlib
    from dataclasses import replace

    from test_lddm import _leg

    from cufep.workflow import WorkflowError, restraint_members_problems, spherical_euler_restraint

    temperature = 298.15
    cfg, prep, eq, trajectories = _leg(coordinates="spherical_euler", force_constants="fitted")
    masses = np.random.default_rng(26).uniform(6.0, 16.0, 72)
    prep["system_xml"] = _system_xml(prep["topology"], masses)
    restraint, info = spherical_euler_restraint(cfg, prep, eq, trajectories, temperature)
    # the atoms: the 60 heavy atoms of the chain and the 9 of the ligand, with the masses of the System and the
    # positions of the prepared complex
    assert isinstance(restraint, SphericalEulerRestraint)
    assert restraint.host_atoms == tuple(range(60)) and restraint.guest_atoms == tuple(range(60, 69))
    assert restraint.guest_weights == pytest.approx(masses[60:69])
    assert np.array(restraint.host_reference) == pytest.approx(prep["positions"][:60])
    assert restraint_members_problems(restraint, prep) == []
    # the springs: those of the six coordinates of the frames
    values = euler_coordinates_of_frames(restraint, trajectories.frames, trajectories.frame_atoms, trajectories.boxes)
    off = restraint.deviations(values)
    sigma = off.std(axis=0)
    assert np.all(np.abs(off.mean(axis=0)) < 0.3 * sigma)
    assert restraint.springs() == pytest.approx(R_GAS * temperature / sigma ** 2, rel=0.25)
    assert (info["type"], info["coordinates"], info["version"], info["selection"], info["force_constants"],
            info["frames"]) == ("lddm", "spherical_euler", 1, "interactions", "fitted", 3000)
    assert [fit["coordinate"] for fit in info["fits"]] == list(EULER_COORDINATES)
    assert [t["trajectory"] for t in info["fits"][0]["trajectories"]] == [0, 1]
    assert info["atoms"]["receptor_heavy_atoms"] == 60 and info["atoms"]["chain"] == "A"
    reference = np.concatenate([np.array(restraint.host_reference), np.array(restraint.guest_reference)])
    assert info["reference_sha256"] == hashlib.sha256(reference.astype("<f8").tobytes()).hexdigest()
    assert info["observed"]["order"] == list(EULER_COORDINATES) and info["observed"]["trajectory"][:3] == [0, 1, 0]
    assert np.array(info["observed"]["values"]) == pytest.approx(values)
    assert info["start_values"]["r"] == pytest.approx(restraint.values(eq["positions"])[0])
    assert info["start_values"]["euler_phi"] == pytest.approx(0.0, abs=1e-9)             # the prepared pose itself
    assert 0 < info["uniqueness"]["sin_polar_theta"]["lowest_of_frames"] <= 1
    assert info["uniqueness"]["cos_euler_theta"]["start"] == pytest.approx(1.0)
    polar = min(restraint.polar_theta0, np.pi - restraint.polar_theta0)
    assert info["poles"]["polar_theta"]["kT_at_the_nearest_pole"] == pytest.approx(
        0.5 * restraint.k_polar_theta * polar ** 2 / (R_GAS * temperature))
    import json

    assert json.loads(json.dumps(info)) == info
    # the two given force constants in place of the fitted ones: the same centres
    cfg, _prep, _eq, _trajectories = _leg(coordinates="spherical_euler")
    given, info = spherical_euler_restraint(cfg, prep, eq, trajectories, temperature)
    assert given.springs() == pytest.approx([4184.0, *[334.72] * 5]) and info["force_constants"] == "openfe"
    assert given.centres() == pytest.approx(restraint.centres())
    # a stored restraint whose atoms or reference positions are not those of the prepared complex
    other = dict(prep, protein=list(range(1, 60)))
    assert "[0] of the restraint are not atoms of the receptor" in restraint_members_problems(restraint, other)[0]
    shifted = dict(prep, positions=prep["positions"] + 0.01)
    assert len(restraint_members_problems(restraint, shifted)) == 2
    assert "reference positions of the receptor atoms" in restraint_members_problems(restraint, shifted)[0]
    # no frame later than discard_ns: nothing to fit
    early = replace(trajectories, time_ps=np.full(3000, 900.0))
    with pytest.raises(WorkflowError, match="no frame of the MD for the restraint is later"):
        spherical_euler_restraint(cfg, prep, eq, early, temperature)
    # the ligand, where the alchemical run starts, on the polar axis of the frame: polar_phi has no value there
    start = eq["positions"].copy()
    host, guest = list(restraint.host_atoms), list(restraint.guest_atoms)
    com = lambda atoms: masses[atoms] @ start[atoms] / masses[atoms].sum()                 # noqa: E731
    start[prep["ligand"]] += com(host) + np.array([0.0, -1.5, 0.0]) - com(guest)
    with pytest.raises(WorkflowError, match="coordinates: spherical_euler: no restraint can be fitted.*polar_phi in 1 "
                                            "of the 3000 frames and the start: the vector .* on the polar axis"):
        spherical_euler_restraint(cfg, prep, dict(eq, positions=start), trajectories, temperature)
    # a cell that is not rectangular and too small for the force to measure the vector (1.6 nm long) in it
    assert info["vector_room_nm"] == pytest.approx(7.0 - values[:, 0].max() - 0.1, abs=1e-3)
    skewed = np.array([[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [7.0, 7.0, 3.3]])
    with pytest.raises(WorkflowError, match="comes within 0.1 nm of half the cell .*not rectangular"):
        spherical_euler_restraint(cfg, prep, dict(eq, box=skewed), trajectories, temperature)
    wider = np.array([[14.0, 0.0, 0.0], [0.0, 14.0, 0.0], [7.0, 7.0, 9.9]])
    assert spherical_euler_restraint(cfg, prep, dict(eq, box=wider), trajectories, temperature)[1]["vector_room_nm"] > 3


@pytest.mark.needs("rdkit", "openff.toolkit")
def test_the_restraint_stage_of_a_leg_fits_the_restraint_in_the_coordinates_of_the_paper(tmp_path, monkeypatch, repo):
    """``restraints.coordinates: spherical_euler`` through the restraint stage of a complex leg, for TYK2 with
    ejm_31: the trajectories are those of ``selection: interactions``, the record says what the restraint rests
    on, and the force of the restraint in the prepared complex has the energy of its coordinates."""
    import json

    from test_interactions import BOX, leg_inputs, trajectories_by_hand

    from cufep.config.schema import Config
    from cufep.prep.ligand import load_ligands
    from cufep.prep.protein import prepare_protein
    from cufep.prep.solvate import combine, ligand_atom_indices
    from cufep.workflow import restraint_choice, restraint_from_interactions, restraint_members_problems

    protein = prepare_protein(repo / "benchmarks/tyk2/inputs/tyk2_protein.pdb")
    molecule = next(m for m in load_ligands(repo / "benchmarks/tyk2/inputs/tyk2_ligands.sdf") if m.name == "ejm_31")
    modeller = combine((protein.topology, protein.positions), molecule)
    pos = np.asarray(modeller.positions.value_in_unit(u.nanometer))
    ligand = list(ligand_atom_indices(modeller.topology))
    tyk2 = (modeller.topology, pos, ligand, molecule.to_rdkit(), protein.topology)
    cfg, job, leg_dir, prep, eq = leg_inputs(tyk2, tmp_path, length_ns=2.0)
    data = cfg.model_dump(mode="json")
    data["restraints"].update(type="lddm", coordinates="spherical_euler", force_constants="fitted")
    # the coordinates of the paper are fitted on the first path (the defaults are `staged` and `rotatable` since
    # 2026-12-17, and `staged` carries the two parts of Boresch's restraint, which these coordinates are not)
    data["alchemy"].update(restraint_schedule="sequential", torsion_softening="off")
    cfg = Config.model_validate(data)
    prep["protein"] = [i for i in range(len(pos)) if i not in set(ligand)]
    prep["system_xml"] = _system_xml(modeller.topology)
    made = trajectories_by_hand(monkeypatch, pos, n_frames=200)
    lines = []
    restraint, info, _seconds = restraint_from_interactions(cfg, job, leg_dir, prep, tyk2[3], eq, False, 7, len(pos),
                                                            lines.append)
    assert [task.index for task in made] == [0, 1] and isinstance(restraint, SphericalEulerRestraint)
    assert not (leg_dir / "interactions.json").exists()
    assert (info["type"], info["coordinates"], info["method"], info["frames"]) == \
        ("lddm", "spherical_euler", "lddm", 380)                                         # later than 0.1 ns
    assert info["ligand_rmsd_reference"] == "input pose" and 0.0 < info["ligand_rmsd_A"] < 1.0 and info["start"]
    assert json.loads(json.dumps(info)) == info
    written = json.loads(json.dumps(restraint.to_dict()))
    assert written["coordinates"] == "spherical_euler" and restraint_from_dict(written) == restraint
    choice = restraint_choice(info)
    assert (choice["type"], choice["coordinates"], choice["atoms"]) == ("lddm", "spherical_euler", info["atoms"])
    assert "groups" not in choice and choice["fits"] == info["fits"]
    assert restraint_members_problems(restraint, prep) == []
    assert sum("restraint (lddm, spherical coordinates and Euler angles" in line for line in lines) == 1
    # the atoms of this complex: every heavy atom of the chain at the ligand and of the ligand
    atoms = list(modeller.topology.atoms())
    chain = {atoms[i].residue.chain.index for i in restraint.host_atoms}
    assert len(chain) == 1 and len(restraint.host_atoms) > 2000
    assert all(atoms[i].element.symbol != "H" for i in (*restraint.host_atoms, *restraint.guest_atoms))
    assert len(restraint.host_atoms) == sum(a.element.symbol != "H" for a in atoms
                                            if a.residue.chain.index in chain and a.index not in set(ligand))
    assert len(restraint.guest_atoms) == sum(atoms[i].element.symbol != "H" for i in ligand)
    # the force in a System of this size: the energy and the forces of the coordinates
    system = mm.XmlSerializer.deserialize(prep["system_xml"])
    system.setDefaultPeriodicBoxVectors(*[mm.Vec3(*row) for row in BOX])
    system.addForce(restraint.create_force(particles=len(pos)))
    moved = pos + np.random.default_rng(27).normal(scale=0.02, size=pos.shape)
    ctx = reference_context(system, moved, BOX)
    energy, gradient = restraint.energy_and_gradient(moved)
    assert energy > 1.0 and potential(ctx) == pytest.approx(energy, rel=1e-8)
    np.testing.assert_allclose(_forces(ctx), -gradient, rtol=1e-6, atol=1e-6 * np.abs(gradient).max())


# ------------------------------------------------------------------ the record of every lambda window and its drift
def test_the_coordinates_a_replica_records_are_those_of_the_paper_and_their_drift_wraps_its_three_circles():
    """What every replica of a leg records of a configuration (issue #34, 3A.4: the drift per lambda window) is the
    six coordinates of the scheme of its restraint, whatever image the ligand is written in; the drift takes the
    polar azimuth and the two Euler angles about x and z on the circle, and the Euler angle theta as it is."""
    from cufep.alchemy.lddm import coordinate_record, coordinates_in_cell
    from cufep.analysis.restraint_drift import difference_of_runs, drift

    x_ref, masses, probe = _reference()
    restraint = _restraint(probe, x_ref)
    rng = np.random.default_rng(31)
    x = _placed(x_ref, masses, _any_turn(rng)) + rng.normal(scale=0.05, size=x_ref.shape)
    values = restraint.values(x)
    box = np.array([[7.0, 0, 0], [0, 7.0, 0], [3.5, 3.5, 4.95]])
    for shift in ((0, 0, 0), (1, 0, 0), (-2, 1, 1)):
        written = x.copy()
        written[list(GUEST)] += np.array(shift) @ box
        assert coordinates_in_cell(restraint, written, box) == pytest.approx(values, abs=1e-9)
    # the restraint the workers are given is read again as one of this scheme, and gives the same coordinates
    again = restraint_from_dict(restraint.to_dict())
    assert isinstance(again, SphericalEulerRestraint)
    assert coordinates_in_cell(again, x, box) == pytest.approx(values, abs=1e-9)

    named = coordinate_record(restraint)
    assert named["scheme"] == SPHERICAL_EULER and named["coordinates"] == list(EULER_COORDINATES)
    assert named["periodic"] == list(EULER_PERIODIC) and named["centres"] == pytest.approx(restraint.centres())

    # one lambda window, two iterations a whole turn apart in every angle: only the three circles see no difference
    centres = np.array(named["centres"])
    rows = np.array([[centres + 0.01], [centres + 0.01 + np.array([0, 0, 1, 1, 1, 1]) * 2 * np.pi]])
    record = drift(rows, centres, "the record of every lambda window", named=named)
    assert record["coordinates"] == list(EULER_COORDINATES) and record["periodic"] == list(EULER_PERIODIC)
    mean, spread = record["windows"][0]["mean"], record["windows"][0]["spread"]
    assert [mean[i] for i in (0, 1, 2, 4, 5)] == pytest.approx([0.01] * 5, abs=1e-12)
    assert [spread[i] for i in (0, 1, 2, 4, 5)] == pytest.approx([0.0] * 5, abs=1e-12)
    assert mean[3] == pytest.approx(0.01 + np.pi) and spread[3] == pytest.approx(np.pi)   # theta is no circle
    # the difference of two runs is taken on the same circles
    other = drift(rows[:1] + np.array([0, 0, 2 * np.pi - 0.02, 0.5, 0, 0]), centres, "the record", named=named)
    d = difference_of_runs(drift(rows[:1], centres, "the record", named=named), other)["windows"][0]["difference"]
    assert d == pytest.approx([0, 0, -0.02, 0.5, 0, 0], abs=1e-12)
