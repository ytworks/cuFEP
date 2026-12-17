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
        distance, angles, dihedrals = (float(x) for x in r.energy_parts(pos))
        assert distance + angles + dihedrals == pytest.approx(float(r.energy(pos)))
        ctx = reference_context(system, pos, BOX)
        for b_r, b_theta, b_phi in ((1.0, 1.0, 1.0), (1.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.3, 0.8, 0.8),
                                    (1.0, 0.0, 0.0), (0.0, 0.5, 0.0)):
            ctx.setParameter("lambda_restraints", b_r)
            ctx.setParameter("lambda_restraint_angles", b_theta)
            ctx.setParameter("lambda_restraint_dihedrals", b_phi)
            assert potential(ctx) == pytest.approx(b_r * distance + b_theta * angles + b_phi * dihedrals, rel=1e-6)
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
        assert fit["low"] < q0 < fit["high"] and fit["high"] - fit["low"] == pytest.approx(4.5 * sigma, rel=0.05)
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
    with pytest.raises(RestraintError, match="no minimum of its free energy"):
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
        pos.append(np.array([5.0 + 0.14 * i, 2.5 + 0.12 * (i % 3), 0.8]) + rng.normal(scale=0.01, size=3))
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
    from cufep.alchemy.lddm import POINTS
    from cufep.alchemy.restraints import collinear_frames

    def cosines(host, guest):
        """The absolute cosines of the four angles of the chain P2-P1-P0-L0-L1-L2."""
        c = GroupRestraint(host, guest, **REFERENCE).centres(pos)
        steps = np.diff(c, axis=0)
        return [abs(float(steps[i] @ steps[i + 1])) / float(np.linalg.norm(steps[i]) * np.linalg.norm(steps[i + 1]))
                for i in range(4)]

    for (whole, first, second), order in ((host, record["receptor_axes"]), (guest, record["ligand_axes"])):
        points = pos[list(whole)] - pos[list(whole)].mean(axis=0)
        _u, _s, axes = np.linalg.svd(points, full_matrices=False)               # the principal axes, by another route
        ends = {order[0]: first, order[1]: second}                              # by the number of the axis
        along = pos[list(ends[1])].mean(axis=0) - pos[list(whole)].mean(axis=0)
        across = pos[list(ends[2])].mean(axis=0) - pos[list(whole)].mean(axis=0)
        assert abs(along @ axes[0]) / np.linalg.norm(along) > 0.95
        assert abs(across @ axes[1]) > abs(across @ axes[2])
    # a long chain and a long ligand: the end of the second axis comes first on both sides, where the three
    # centres of each are not on a line by the rule of the anchors; the end of the long axis first puts them on one
    assert record["receptor_axes"] == [2, 1] and record["ligand_axes"] == [2, 1]
    chosen = cosines(host, guest)
    assert max(chosen) < 0.9 and not collinear_frames(POINTS, GroupRestraint(host, guest, **REFERENCE).centres(pos))[0]
    long_first = cosines((host[0], host[2], host[1]), (guest[0], guest[2], guest[1]))
    assert long_first[0] > 0.9 and long_first[3] > 0.9
    assert max(chosen[0], chosen[1]) < max(long_first[0], long_first[1])        # the receptor's two angles
    assert max(chosen[2], chosen[3]) < max(long_first[2], long_first[3])        # the ligand's two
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


# ---- restraints.type: lddm in a calculation -------------------------------------------------------------------

def _config(**sections):
    """A configuration on the first path of cuFEP (`sequential`, no softening of the ligand's rotatable torsions),
    which the restraint of the LDDM method is fitted on; `alchemy` given here is merged onto it (the defaults are
    `staged` and `rotatable` since 2026-12-17, and the coordinates of the paper are refused with `staged`)."""
    from cufep.config.schema import Config

    alchemy = {"restraint_schedule": "sequential", "torsion_softening": "off", **sections.pop("alchemy", {})}
    return Config.model_validate({"system": {"protein": "protein.pdb", "ligand": "ligand.sdf"},
                                  "alchemy": alchemy, **sections})


def test_the_restraint_between_groups_is_a_setting_with_the_selection_it_is_fitted_to():
    from pydantic import ValidationError

    assert _config().restraints.type == "boresch"
    cfg = _config(restraints={"type": "lddm", "force_constants": "fitted"},
                  alchemy={"restraint_schedule": "synchronous"})
    assert (cfg.restraints.type, cfg.restraints.selection, cfg.restraints.force_constants) == \
        ("lddm", "interactions", "fitted")
    assert _config(restraints={"type": "lddm"}).restraints.force_constants == "openfe"    # the two given constants
    for restraints, said in (({"type": "lddm", "selection": "auto"}, "only restraints.selection: interactions"),
                             ({"type": "lddm", "selection": "manual", "host_atoms": [0, 1, 2],
                               "guest_atoms": [3, 4, 5]}, "only restraints.selection: interactions"),
                             ({"type": "lddm", "force_constants": "auto"}, "force_constants: auto is the rule"),
                             ({"force_constants": "fitted"}, "fitted is the fit of restraints.type: lddm")):
        with pytest.raises(ValidationError, match=said):
            _config(restraints=restraints)


def test_a_stored_restraint_of_either_type_is_read_measured_and_checked():
    from cufep.alchemy.lddm import energy_in_cell, restraint_atoms, restraint_from_dict
    from cufep.workflow import restraint_members_problems

    group, atoms = _restraint(k_r=3000.0), BoreschRestraint((2, 1, 0), (9, 10, 11), **REFERENCE)
    assert restraint_from_dict(group.to_dict()) == group and restraint_from_dict(atoms.to_dict()) == atoms
    assert restraint_atoms(group) == (list(range(9)), [9, 10, 11, 12])
    assert restraint_atoms(atoms) == ([2, 1, 0], [9, 10, 11])
    # the energy as the periodic force gives it, whatever image the ligand is written in
    pos = _positions(3)
    system = _system(group.create_force())
    for shift in (0.0, 1.0, -2.0):
        moved = pos.copy()
        moved[9:] += shift * BOX[1]
        assert energy_in_cell(group, moved, BOX) == pytest.approx(float(group.energy(pos)), rel=1e-9)
        assert potential(reference_context(system, moved, BOX)) == pytest.approx(float(group.energy(pos)), rel=1e-6)
    # the groups of a stored restraint are of the receptor and of the ligand of the prepared complex
    prep = {"protein": list(range(9)), "ligand": [9, 10, 11, 12]}
    assert restraint_members_problems(group, prep) == []
    mixed = GroupRestraint(HOST, ((9, 10, 11, 12), (8, 9), (12,)), **REFERENCE)
    problems = restraint_members_problems(mixed, prep)
    assert len(problems) == 1 and "[8] of the groups of the restraint are not atoms of the ligand" in problems[0]


def _leg(seed: int = 5, n: int = 3000, theta_a_deg: float | None = None, **restraints):
    """What ``workflow.group_restraint`` gets: the complex of :func:`_complex` with its ligand moved and turned
    as a rigid body from frame to frame and its protein nearly still. ``theta_a_deg``: the ligand is moved, after
    the pose was prepared, to where the angle P1-P0-L0 of the groups of the prepared pose is this."""
    from cufep.alchemy.lddm import choose_groups
    from cufep.sampling.restraint_md import Trajectories

    top, prepared, ligand, protein = _complex()
    pos = prepared.copy()
    if theta_a_deg is not None:
        host, guest, _record = choose_groups(top, prepared, ligand, protein)
        _p2, p1, p0 = GroupRestraint(host, guest, **REFERENCE).centres(prepared)[:3]
        along = (p1 - p0) / np.linalg.norm(p1 - p0)
        across = np.array([0.0, 0.0, 1.0]) - along[2] * along
        across /= np.linalg.norm(across)
        angle = np.radians(theta_a_deg)
        pos[ligand] += p0 + 1.5 * (np.cos(angle) * along + np.sin(angle) * across) - pos[ligand[:9]].mean(axis=0)
    rng = np.random.default_rng(seed)
    frames = np.repeat(pos[None], n, axis=0)
    frames[:, protein] += rng.normal(scale=0.003, size=(n, len(protein), 3))
    centre = pos[ligand].mean(axis=0)
    for f in range(n):
        turn = rng.normal(scale=0.04, size=3)
        k = np.array([[0.0, -turn[2], turn[1]], [turn[2], 0.0, -turn[0]], [-turn[1], turn[0], 0.0]])
        rotation = np.eye(3) + k + 0.5 * k @ k                              # a small turn about the centre
        frames[f, ligand] = (pos[ligand] - centre) @ rotation.T + centre + rng.normal(scale=0.02, size=3)
    box = np.eye(3) * 14.0
    cfg = _config(restraints={"type": "lddm", "interactions": {"discard_ns": 1.0}, **restraints})
    trajectories = Trajectories(frames=frames, boxes=np.repeat(box[None], n, axis=0), frame_atoms=np.arange(len(pos)),
                                trajectory=np.arange(n) % 2, time_ps=1010.0 + 10.0 * (np.arange(n) // 2),
                                backends=["openmm", "openmm"], timesteps_fs=[4.0, 4.0], notes=[])
    prep = {"topology": top, "positions": prepared, "ligand": ligand, "protein": protein}
    return cfg, prep, {"positions": pos, "box": box}, trajectories


def test_the_restraint_of_a_leg_is_fitted_to_the_frames_of_its_unrestrained_complex():
    from cufep.alchemy.lddm import choose_groups, coordinates_of_frames
    from cufep.workflow import WorkflowError, group_restraint

    temperature = 298.15
    cfg, prep, eq, trajectories = _leg(force_constants="fitted")
    restraint, info = group_restraint(cfg, prep, eq, trajectories, temperature)
    host, guest, _record = choose_groups(prep["topology"], prep["positions"], prep["ligand"], prep["protein"])
    assert isinstance(restraint, GroupRestraint) and (restraint.host_groups, restraint.guest_groups) == (host, guest)
    values = coordinates_of_frames(host, guest, trajectories.frames, trajectories.frame_atoms, trajectories.boxes)
    centres = np.array(restraint.between_points().parameters()[1::2])
    springs = np.array(restraint.between_points().parameters()[0::2])
    sigma = np.array([values[:, 0].std(), values[:, 1].std(), values[:, 2].std(),
                      *[np.std((values[:, i] - centres[i] + np.pi) % (2 * np.pi) - np.pi) for i in (3, 4, 5)]])
    middle = np.array([*values[:, :3].mean(axis=0), *centres[3:]])
    assert np.all(np.abs(centres - middle) < 0.3 * sigma)
    assert springs == pytest.approx(R_GAS * temperature / sigma ** 2, rel=0.25)           # k = RT / sigma^2
    assert (info["type"], info["selection"], info["force_constants"], info["frames"]) == \
        ("lddm", "interactions", "fitted", 3000)
    assert [fit["coordinate"] for fit in info["fits"]] == ["r", "theta_a", "theta_b", "phi_a", "phi_b", "phi_c"]
    assert info["groups"]["c_alpha_atoms"] == 30 and info["md"]["frames_analysed"] == 3000
    assert info["start_values"]["r"] == pytest.approx(restraint.values(eq["positions"])[0])
    # the two given force constants in place of the fitted ones: the same centres
    cfg, prep, eq, trajectories = _leg()
    given, info = group_restraint(cfg, prep, eq, trajectories, temperature)
    assert (given.k_r, given.k_theta_a, given.k_phi_c) == pytest.approx((4184.0, 334.72, 334.72))
    assert given.r0 == restraint.r0 and given.phi_b0 == restraint.phi_b0 and info["force_constants"] == "openfe"
    # only the frames later than discard_ns are fitted, and without one there is no restraint
    from dataclasses import replace

    half = replace(trajectories, time_ps=np.where(np.arange(3000) < 1500, 900.0, trajectories.time_ps))
    assert group_restraint(cfg, prep, eq, half, temperature)[1]["frames"] == 1500
    early = replace(trajectories, time_ps=np.full(3000, 900.0))
    with pytest.raises(WorkflowError, match="no frame of the MD for the restraint is later"):
        group_restraint(cfg, prep, eq, early, temperature)


def test_centres_on_a_line_or_with_a_flat_angle_give_no_restraint():
    """The six centres are held to the two rules of the anchors of a restraint, with the force constants the
    restraint gets. The groups are those of the prepared pose; here the ligand has moved since."""
    from cufep.workflow import WorkflowError, group_restraint

    # theta_A of 10 degrees in every frame: P1, P0 and L0 are on a line by the rule (|cos| above 0.9)
    with pytest.raises(WorkflowError, match="restraints.type: lddm: the restraint between the centres of the "
                                            "groups cannot be used: .*on a straight line in every frame"):
        group_restraint(*_leg(theta_a_deg=10.0), 298.15)
    # 35 degrees: not on a line (cos 0.82), and with 80 kcal/mol/rad^2 more than the 22 degrees that 10 kT need
    restraint, _info = group_restraint(*_leg(theta_a_deg=35.0), 298.15)
    assert np.degrees(restraint.theta_a0) == pytest.approx(35.0, abs=2.0)
    # with 20 kcal/mol/rad^2 the 10 kT need 44 degrees
    soft = {"force_constants": "custom", "k_angle_kcal_per_rad2": 20.0}
    with pytest.raises(WorkflowError, match=r"cannot be used: the anchor angle H1-H0-G0 \(theta_A\) comes within 44 "
                                            "degrees"):
        group_restraint(*_leg(theta_a_deg=35.0, **soft), 298.15)


@pytest.mark.needs("rdkit", "openff.toolkit")
def test_the_restraint_stage_of_a_leg_fits_the_restraint_between_groups(tmp_path, monkeypatch, repo):
    """``restraints.type: lddm`` through the restraint stage of a complex leg, for TYK2 with ejm_31: the
    trajectories are those of ``selection: interactions``, the restraint is between the centres of groups, no
    analysis of interactions is written, and the record says what the restraint rests on. In this complex the
    six centres are not on a line by the rule of the anchors."""
    import json

    import openmm.unit as unit
    from test_interactions import leg_inputs, trajectories_by_hand

    from cufep.alchemy.lddm import POINTS
    from cufep.alchemy.restraints import collinear_frames
    from cufep.config.schema import Config
    from cufep.prep.ligand import load_ligands
    from cufep.prep.protein import prepare_protein
    from cufep.prep.solvate import combine, ligand_atom_indices
    from cufep.workflow import restraint_choice, restraint_from_interactions, restraint_members_problems

    protein = prepare_protein(repo / "benchmarks/tyk2/inputs/tyk2_protein.pdb")
    molecule = next(m for m in load_ligands(repo / "benchmarks/tyk2/inputs/tyk2_ligands.sdf") if m.name == "ejm_31")
    modeller = combine((protein.topology, protein.positions), molecule)
    pos = np.asarray(modeller.positions.value_in_unit(unit.nanometer))
    ligand = list(ligand_atom_indices(modeller.topology))
    tyk2 = (modeller.topology, pos, ligand, molecule.to_rdkit(), protein.topology)
    cfg, job, leg_dir, prep, eq = leg_inputs(tyk2, tmp_path, length_ns=2.0)
    data = cfg.model_dump(mode="json")
    data["restraints"].update(type="lddm", force_constants="fitted")
    cfg = Config.model_validate(data)
    prep["protein"] = [i for i in range(len(pos)) if i not in set(ligand)]
    made = trajectories_by_hand(monkeypatch, pos, n_frames=200)
    lines = []
    restraint, info, _seconds = restraint_from_interactions(cfg, job, leg_dir, prep, tyk2[3], eq, False, 7, len(pos),
                                                            lines.append)
    assert [task.index for task in made] == [0, 1] and isinstance(restraint, GroupRestraint)
    assert not (leg_dir / "interactions.json").exists()
    assert (info["type"], info["method"], info["frames"]) == ("lddm", "lddm", 380)       # later than 0.1 ns
    assert info["ligand_rmsd_reference"] == "input pose" and 0.0 < info["ligand_rmsd_A"] < 1.0 and info["start"]
    assert json.loads(json.dumps(info)) == info and json.loads(json.dumps(restraint.to_dict()))["type"] == "lddm"
    assert restraint_choice(info)["groups"] == info["groups"] and restraint_choice(info)["type"] == "lddm"
    assert restraint_members_problems(restraint, prep) == []
    assert sum("restraint (lddm, between the centres of groups" in line for line in lines) == 1
    # the groups of this complex: every C-alpha atom of the chain and every heavy atom of the ligand, and centres
    # that are not on a line; theta_A and theta_B farther from one than the 22 degrees of 80 kcal/mol/rad^2
    atoms = list(modeller.topology.atoms())
    assert all(atoms[i].name == "CA" for i in restraint.host_groups[0])
    assert len(restraint.guest_groups[0]) == sum(atoms[i].element.symbol != "H" for i in ligand)
    assert not collinear_frames(POINTS, restraint.centres(pos))[0]
    theta = np.degrees(restraint.values(pos)[1:3])
    assert np.all(theta > 30.0) and np.all(theta < 150.0), theta


def test_a_spring_is_fitted_to_the_few_independent_frames_a_trajectory_has():
    """A smoke run stopped with "the distribution has no minimum of its free energy about its fullest bin": 40
    frames, and the parabola through the fullest bin and two bins on each side, each bin weighted alike, bent the
    wrong way. The frames of a trajectory are correlated: its 800 frames need not be many more independent
    samples than that. Of 300 sets of 100 samples of one harmonic distribution that rule gave no spring for 2,
    less than 0.4 of the spring for 14 and more than twice the spring for 39 (median 1.21 of it). With the bins
    of two standard deviations each side, each weighted by its samples, every set gives a spring within those
    bounds (median 0.95 of it)."""
    temperature, k = 298.15, 500.0
    sigma = np.sqrt(R_GAS * temperature / k)
    fitted = np.array([fit_spring(np.random.default_rng(seed).normal(1.0, sigma, 100), temperature)["k"]
                       for seed in range(300)])
    assert np.all(fitted > 0.4 * k) and np.all(fitted < 2.0 * k)
    assert np.median(fitted) == pytest.approx(k, rel=0.1)


def test_the_record_of_a_fit_says_how_many_maxima_the_distribution_has():
    """Issue #34: a distribution with several maxima is told. The spring is that of the fullest one."""
    from cufep.alchemy.lddm import maxima_of

    rng = np.random.default_rng(11)
    one = rng.normal(1.0, 0.05, 4000)
    two = np.concatenate([rng.normal(1.0, 0.05, 3000), rng.normal(1.6, 0.05, 1500)])
    assert maxima_of(one) == 1 and maxima_of(two) == 2 and maxima_of(np.full(50, 2.0)) == 1 and maxima_of([]) == 0
    assert fit_spring(one, 298.15)["maxima"] == 1 and fit_spring(two, 298.15)["maxima"] == 2
    # an angle on the circle: one maximum across the end of the circle is one, two on the circle are two
    across = (rng.normal(np.pi, 0.2, 4000) + np.pi) % (2 * np.pi) - np.pi
    assert maxima_of(across, periodic=True) == 1 and fit_spring(across, 298.15, periodic=True)["maxima"] == 1
    both = np.concatenate([rng.normal(-2.0, 0.2, 3000), rng.normal(1.0, 0.2, 2000)])
    assert maxima_of(both, periodic=True) == 2


# ---- the six coordinates of every lambda window, and how far they are from their centres (issue #34, work 3B) ---

#: a reduced triclinic cell as OpenMM writes one (rows a, b, c; nm), of the size of ``BOX``
TRICLINIC = np.array([[30.0, 0.0, 0.0], [6.0, 28.0, 0.0], [-4.0, 9.0, 25.0]])
NAMES = ["r", "theta_a", "theta_b", "phi_a", "phi_b", "phi_c"]
UNITS = ["nm", "rad", "rad", "rad", "rad", "rad"]
SPRING_CONSTANTS = dict(k_r=3000.0, k_theta_a=300.0, k_theta_b=250.0, k_phi_a=200.0, k_phi_b=150.0, k_phi_c=100.0)


def _six(points: np.ndarray) -> np.ndarray:
    """The six coordinates of six points P2, P1, P0, L0, L1, L2 by formulae of their own, not those of the
    restraint: the distance, two angles by the law of cosines, three dihedral angles from the normals of their
    planes."""
    p2, p1, p0, l0, l1, l2 = np.asarray(points, dtype=float)

    def angle(a, b, c) -> float:                              # at b
        ab, cb, ac = np.linalg.norm(a - b), np.linalg.norm(c - b), np.linalg.norm(a - c)
        return float(np.arccos((ab ** 2 + cb ** 2 - ac ** 2) / (2.0 * ab * cb)))

    def dihedral(a, b, c, d) -> float:
        n1, n2 = np.cross(b - a, c - b), np.cross(c - b, d - c)
        cosine = float(n1 @ n2) / float(np.linalg.norm(n1) * np.linalg.norm(n2))
        return float(np.sign(np.cross(n1, n2) @ (c - b)) * np.arccos(np.clip(cosine, -1.0, 1.0)))

    return np.array([np.linalg.norm(l0 - p0), angle(p1, p0, l0), angle(p0, l0, l1), dihedral(p2, p1, p0, l0),
                     dihedral(p1, p0, l0, l1), dihedral(p0, l0, l1, l2)])


def _apart(a, b) -> float:
    """The largest difference between two sets of six coordinates, the dihedral angles on the circle."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d[..., 3:] = (d[..., 3:] + np.pi) % (2.0 * np.pi) - np.pi
    return float(np.abs(d).max())


def test_the_recorded_coordinates_are_those_of_the_groups_as_the_force_measures_them():
    """What a worker records of a configuration (:func:`cufep.alchemy.lddm.coordinates_in_cell`): the six
    coordinates between the centres of the six groups, here computed directly by other formulae, in the order and
    the units the record names. In a triclinic cell they are the same in whatever periodic images the receptor and
    the ligand are written, and they are the coordinates the periodic force acts on: its energy is that of their
    differences from the centres of the springs."""
    from cufep.alchemy.lddm import SPRINGS, coordinates_in_cell, energy_in_cell
    from cufep.alchemy.lddm import UNITS as units_of_the_record
    from cufep.analysis.restraint_drift import differences

    assert [name for name, _periodic in SPRINGS] == NAMES and list(units_of_the_record) == UNITS
    r = _restraint(**SPRING_CONSTANTS)
    system = _system(r.create_force())
    q0, k = np.array(list(REFERENCE.values())), np.array(list(SPRING_CONSTANTS.values()))
    rng = np.random.default_rng(8)
    for seed in range(6):
        pos = _positions(seed)
        direct = _six([pos[list(group)].mean(axis=0) for group in r.chain()])
        whole = coordinates_in_cell(r, pos, TRICLINIC)
        assert whole.shape == (6,) and _apart(whole, direct) < 1e-9
        for _ in range(5):
            moved = pos.copy()
            moved[:9] += rng.integers(-2, 3, size=3) @ TRICLINIC          # the receptor (the atoms of its groups)
            moved[9:] += rng.integers(-2, 3, size=3) @ TRICLINIC          # the ligand, in an image of its own
            q = coordinates_in_cell(r, moved, TRICLINIC)
            assert _apart(q, direct) < 1e-9
            energy = float(0.5 * np.sum(k * differences(q, q0) ** 2))
            assert energy_in_cell(r, moved, TRICLINIC) == pytest.approx(energy, rel=1e-12)
            assert potential(reference_context(system, moved, TRICLINIC)) == pytest.approx(energy, rel=1e-6)


def test_the_difference_from_a_centre_is_plain_for_a_distance_and_an_angle_and_on_the_circle_for_a_dihedral():
    """q - q0: the distance and the two angles as they are, a dihedral angle by atan2(sin d, cos d); the mean and
    the spread of a lambda window over the iterations that record it; and the mean of a run started from the
    decoupled end minus that of a run started as always."""
    from cufep.analysis.restraint_drift import difference_of_runs, differences, drift, window_numbers

    q0 = np.array([0.9, 1.5, 0.1, 3.1, -3.1, 0.0])
    q = np.array([1.0, 1.4, 3.0, -3.1, 3.1, 3.0])
    turn = 2.0 * np.pi
    assert differences(q, q0) == pytest.approx([0.1, -0.1, 2.9, turn - 6.2, 6.2 - turn, 3.0])
    assert differences(np.array([q, q0]), q0).shape == (2, 6) and differences(q0, q0).tolist() == [0.0] * 6
    # a lambda window: three iterations that record it and one that does not
    rows = np.array([q, q + [0.02, 0.0, 0.0, 0.0, 0.0, 0.0], np.full(6, np.nan), q + [0.04, 0.0, 0.0, 0.3, 0.0, 0.0]])
    numbers = window_numbers(rows, q0)
    assert numbers["iterations"] == 3
    assert numbers["mean"] == pytest.approx([0.12, -0.1, 2.9, turn - 6.2 + 0.1, 6.2 - turn, 3.0])
    assert numbers["spread"] == pytest.approx([np.std([0.1, 0.12, 0.14]), 0.0, 0.0, np.std([0.0, 0.0, 0.3]), 0.0, 0.0],
                                              abs=1e-12)
    assert window_numbers(np.full((2, 6), np.nan), q0) == {"iterations": 0, "mean": None, "spread": None}
    # a leg of two lambda windows of which the second is not recorded, with the reason it is given
    normal = drift(np.stack([rows, np.full((4, 6), np.nan)], axis=1), q0, "the record", {1: "why"})
    assert normal["coordinates"] == NAMES and normal["units"] == UNITS and normal["centres"] == q0.tolist()
    assert normal["from"] == "the record" and [w["window"] for w in normal["windows"]] == [0, 1]
    assert normal["windows"][0]["mean"] == numbers["mean"] and "missing" not in normal["windows"][0]
    assert normal["windows"][1] == {"window": 1, "iterations": 0, "mean": None, "spread": None, "missing": "why"}
    # the reverse start: its mean minus that of the normal start, a dihedral angle on the circle again (phi_C of
    # the reverse start is 3.4 - 2 pi from its centre where that of the normal start is 3.0: 0.4 further round)
    other = rows + [0.05, 0.0, -0.2, 0.0, -0.3, 0.4]
    reverse = drift(np.stack([other, other], axis=1), q0, "the record")
    assert reverse["windows"][0]["mean"][5] == pytest.approx(3.4 - turn)
    compared = difference_of_runs(normal, reverse)
    assert compared["same_centres"] is True and compared["coordinates"] == NAMES and compared["units"] == UNITS
    assert compared["windows"][0]["difference"] == pytest.approx([0.05, 0.0, -0.2, 0.0, -0.3, 0.4])
    assert compared["windows"][1] == {"window": 1, "difference": None, "missing": "why"}
    assert difference_of_runs(normal, drift(other[:, None], q0 + 0.1, "the record")) == {
        "missing": "the two runs have other numbers of lambda windows (2 and 1)"}
    assert difference_of_runs(reverse, drift(np.stack([other, other], axis=1), q0 + 0.1, "x"))["same_centres"] is False


def test_every_replica_records_the_six_coordinates_and_an_interrupted_leg_goes_on_in_the_same_order(
        water_ligand_system, tmp_path):
    """Replica exchange of a small leg (one water as the ligand, another water as the receptor; stock OpenMM on
    the CPU platform) with a restraint between groups to record: the samples hold, per iteration and lambda
    window, the six coordinates of the configuration sampled there, and say their order and units. They are the
    coordinates of the replica that was in the window, computed here directly; those of the coupled window are
    those of the frame the leg stores of it. A leg that is interrupted (rows stored after its last checkpoint)
    and resumed goes on in the same order; the record is no condition of the samples, and a leg without it has
    no such rows."""
    from dataclasses import replace

    from test_site import water_leg

    from cufep.sampling.hrex import ReplicaExchangeSampler
    from cufep.sampling.storage import read_samples, stored_attributes

    _system, pos, box, ligand = water_ligand_system
    plain, _with_site, _site = water_leg(water_ligand_system)
    k = len(plain.states)
    oxygen, first, second = ligand                           # a water: the oxygen and its two hydrogens
    host = oxygen + 3 if oxygen + 3 < plain.n_atoms else oxygen - 3
    restraint = GroupRestraint(((host, host + 1, host + 2), (host + 1,), (host + 2,)),
                               ((oxygen, first, second), (first,), (second,)), **REFERENCE)
    spec = replace(plain, group_restraint=restraint.to_dict())
    assert spec.conditions() == plain.conditions()

    def direct(positions, cell) -> np.ndarray:
        """The six coordinates in a rectangular cell, the ligand in the image nearest to the receptor."""
        x = np.asarray(positions, dtype=float)
        p2, p1, p0, l0, l1, l2 = (x[list(group)].mean(axis=0) for group in restraint.chain())
        edges = np.diag(np.asarray(cell, dtype=float))
        shift = -edges * np.round((l0 - p0) / edges)
        return _six([p2, p1, p0, l0 + shift, l1 + shift, l2 + shift])

    leg = tmp_path / "hrex"

    def sampler(leg_spec=spec, directory=leg):
        return ReplicaExchangeSampler(leg_spec, directory, devices=[None], inline=True, log=lambda m: None)

    with sampler() as s:
        s.initialize(pos, box)
        s.run(4, record_stride=1, checkpoint_stride=4)
        at_four = (leg / "checkpoint.npz").read_bytes()
        s.run(2, record_stride=1, checkpoint_stride=0)
    abandoned = read_samples(leg)
    assert abandoned["restraint"].shape == (6, k, 6)
    (leg / "checkpoint.npz").write_bytes(at_four)             # the leg as an interruption after these rows leaves it
    with sampler() as s:
        assert s.restore()
        s.run(3, record_stride=1, checkpoint_stride=3)
        at_the_end, cells, _states = s.current_configurations()
    samples = read_samples(leg)
    recorded, states = samples["restraint"], samples["states"]
    assert recorded.shape == (7, k, 6) and recorded.dtype == np.float64 and np.isfinite(recorded).all()
    assert stored_attributes(leg)[1]["restraint_coordinates"] == {"coordinates": NAMES, "units": UNITS}
    # the rows before the interruption are those the leg had, and the rows after it follow them
    assert recorded[:4].tolist() == abandoned["restraint"][:4].tolist()
    assert samples["states_after"][:-1].tolist() == states[1:].tolist() and samples["workers"][:, :, 0].tolist() == \
        [[0] * k] * 4 + [[1] * k] * 3
    # the last row: of every replica, the coordinates of its configuration, in the column of the state it was in
    for replica in range(k):
        assert _apart(recorded[-1, states[-1, replica]], direct(at_the_end[replica], cells[replica])) < 1e-9
        assert samples["box"][-1, replica].tolist() == cells[replica].astype(np.float32).tolist()
    # the coupled window: the coordinates of the frame that is stored of it, iteration by iteration
    assert samples["frame_iter"].tolist() == list(range(7))
    for row, frame, cell in zip(samples["frame_iter"], samples["frames"], samples["frame_box"], strict=True):
        assert _apart(recorded[row, 0], direct(frame, cell)) < 1e-4
    assert len({round(float(x), 6) for x in recorded[:, :, 0].ravel()}) > 1   # (not one number everywhere)

    with sampler(plain, tmp_path / "plain") as s:
        s.initialize(pos, box)
        s.run(2, record_stride=1, checkpoint_stride=2)
    assert not {"restraint", "box", "workers", "states_after"} & set(read_samples(tmp_path / "plain"))
    assert "restraint_coordinates" not in stored_attributes(tmp_path / "plain")[1]


def test_the_result_of_a_leg_holds_the_drift_of_every_lambda_window(tmp_path):
    """Through the result of a complex leg whose samples record the six coordinates of its restraint between
    groups: per lambda window the mean and the spread of q - q0 over the production, q0 the centres stored with
    the restraint. The coordinates of window k are drawn about centres shifted by k times a step; phi_B, whose
    centre is next to the end of the circle, is shifted across it. A leg with a restraint between atoms has no
    such key."""
    import json

    from test_sampling import harmonic_samples

    from cufep.config.schema import AnalysisConfig
    from cufep.sampling.storage import LegStorage, read_samples
    from cufep.workflow import leg_result_from_samples, restraint_drift_of

    restraint = _restraint(**SPRING_CONSTANTS)
    q0 = np.array(list(REFERENCE.values()))
    n, k, first = 300, 4, 100
    rng = np.random.default_rng(21)
    step = np.array([0.02, 0.05, -0.04, 0.3, -0.2, 0.1])
    width = np.array([0.01, 0.03, 0.03, 0.1, 0.1, 0.1])
    values = q0 + np.arange(k)[None, :, None] * step + rng.normal(size=(n, k, 6)) * width
    values[..., 3:] = (values[..., 3:] + np.pi) % (2.0 * np.pi) - np.pi          # as a dihedral angle is written
    assert (values[first:, 3, 4] > 0.0).all() and q0[4] < 0.0                       # phi_B went across the end
    u, states, _x = harmonic_samples(n, np.array([1.0, 1.6, 2.6, 4.2]), np.linspace(0.0, 0.6, 4),
                                     np.random.default_rng(12), exchange=False)
    leg = tmp_path / "lig" / "repeat_0" / "complex"
    storage = LegStorage(leg / "hrex", k, k)
    for it in range(n):
        storage.append(u[it], states[it], np.ones(k), restraint=values[it])
    storage.set_meta(temperature_K=300.0, iteration_ps=2.5, backend="openmm", leg="complex",
                     restraint_coordinates={"coordinates": NAMES, "units": UNITS})
    storage.set_plan(first, n)
    storage.close()
    (leg / "restraint.json").write_text(json.dumps({"restraint": restraint.to_dict(), "info": {}}))
    run = {"ligand": "lig", "leg": "complex", "repeat": 0, "backend": "openmm", "notes": []}
    result = leg_result_from_samples(leg, AnalysisConfig(lrc="none"), run)
    drift = result["restraint_drift"]
    assert json.loads(json.dumps(drift)) == drift
    assert drift["coordinates"] == NAMES and drift["units"] == UNITS and drift["centres"] == pytest.approx(q0)
    assert drift["from"] == "the record of every lambda window" and len(drift["windows"]) == k
    for window in drift["windows"]:
        d = values[first:, window["window"]] - q0
        d[:, 3:] = (d[:, 3:] + np.pi) % (2.0 * np.pi) - np.pi
        assert window["iterations"] == n - first and "missing" not in window
        assert window["mean"] == pytest.approx(d.mean(axis=0), abs=1e-12)
        assert window["spread"] == pytest.approx(d.std(axis=0), abs=1e-12)
        # (the numbers that were drawn: 200 independent iterations, five standard errors of their mean)
        assert np.all(np.abs(window["mean"] - window["window"] * step) < 5.0 * width / np.sqrt(n - first))
        assert window["spread"] == pytest.approx(width, rel=0.25)
    # rows of a part of the samples written before the record are not counted
    samples = read_samples(leg / "hrex")
    early = samples["restraint"].copy()
    early[:150] = np.nan
    counted = restraint_drift_of(leg, dict(samples, restraint=early), first)
    assert [w["iterations"] for w in counted["windows"]] == [150] * k
    # a restraint between six atoms, or no restraint: no drift is recorded
    atoms = BoreschRestraint((2, 1, 0), (9, 10, 11), **REFERENCE)
    (leg / "restraint.json").write_text(json.dumps({"restraint": atoms.to_dict(), "info": {}}))
    assert restraint_drift_of(leg, samples, first) is None
    assert "restraint_drift" not in leg_result_from_samples(leg, AnalysisConfig(lrc="none"), run)
    (leg / "restraint.json").unlink()
    assert restraint_drift_of(leg, samples, first) is None


def test_samples_written_before_the_record_give_the_drift_of_the_coupled_window_or_say_why_not(tmp_path):
    """A leg sampled before the coordinates of every lambda window were recorded: its samples hold the frames of
    the coupled window alone, and the atoms of those frames are those of its pre-equilibration. The drift of the
    coupled window is made from them, the ligand in whatever image it is written; every other window says why it
    has none; and a leg whose frames cannot give the coordinates says why for every window."""
    import json

    from cufep.analysis.restraint_drift import NOT_STORED
    from cufep.sampling.storage import LegStorage, read_samples
    from cufep.workflow import restraint_drift_of

    restraint = _restraint(**SPRING_CONSTANTS)
    q0 = np.array(list(REFERENCE.values()))
    n, k, first = 40, 3, 8
    order = np.arange(13)[::-1].copy()                        # the frames hold the atoms of the System in this order
    leg = tmp_path / "complex"
    storage = LegStorage(leg / "hrex", k, k, n_frame_atoms=13)
    of_frames = {}
    for it in range(n):
        storage.append(np.zeros((k, k)), np.arange(k), np.ones(k))
        if it % 4 == 0:
            pos = _positions(100 + it)
            of_frames[it] = _six([pos[list(group)].mean(axis=0) for group in restraint.chain()])
            pos[9:] += (it % 3 - 1) * BOX[0]                  # the ligand a cell away in two of three frames
            storage.append_record(it, {"frame": pos[order].astype(np.float32), "box": BOX.astype(np.float32)})
    storage.set_meta(temperature_K=300.0, iteration_ps=2.5, backend="openmm", leg="complex")
    storage.close()
    (leg / "restraint.json").write_text(json.dumps({"restraint": restraint.to_dict(), "info": {}}))
    np.savez(leg / "equil.npz", frame_atoms=order)
    samples = read_samples(leg / "hrex")
    assert "restraint" not in samples
    drift = restraint_drift_of(leg, samples, first)
    assert drift["from"] == "the frames stored of the coupled window" and len(drift["windows"]) == k
    d = np.array([of_frames[it] - q0 for it in of_frames if it >= first])
    d[:, 3:] = (d[:, 3:] + np.pi) % (2.0 * np.pi) - np.pi
    coupled = drift["windows"][0]
    assert coupled["iterations"] == len(d) == 8
    assert coupled["mean"] == pytest.approx(d.mean(axis=0), abs=1e-4)
    assert coupled["spread"] == pytest.approx(d.std(axis=0), abs=1e-4)
    for window in drift["windows"][1:]:
        assert window == {"window": window["window"], "iterations": 0, "mean": None, "spread": None,
                          "missing": NOT_STORED}
    # the pre-equilibration is not there, or holds other atoms than the frames: nothing says which atoms the
    # frames hold
    np.savez(leg / "equil.npz", frame_atoms=np.arange(5))
    unknown = restraint_drift_of(leg, samples, first)
    assert unknown["from"] == "nothing" and all(w["mean"] is None and not w["iterations"] for w in unknown["windows"])
    assert "the atoms of the frames stored of the coupled window are not known" in unknown["windows"][0]["missing"]
    assert [w["missing"] for w in unknown["windows"][1:]] == [NOT_STORED] * (k - 1)
    (leg / "equil.npz").unlink()
    assert "are not known" in restraint_drift_of(leg, samples, first)["windows"][0]["missing"]
    # frames that do not hold the atoms of the groups
    np.savez(leg / "equil.npz", frame_atoms=np.arange(100, 113))
    assert "hold no positions of the atoms" in restraint_drift_of(leg, samples, first)["windows"][0]["missing"]
    # samples without frames
    bare = {key: value for key, value in samples.items() if key not in ("frames", "frame_box", "frame_iter")}
    assert "hold no frames" in restraint_drift_of(leg, bare, first)["windows"][0]["missing"]
