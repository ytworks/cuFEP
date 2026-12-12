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
