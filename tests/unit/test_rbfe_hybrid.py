"""The hybrid System of a relative transformation (cufep.rbfe.hybrid) and the energies of its states
(cufep.rbfe.states), on the CPU with stock OpenMM.

Toluene (A) becomes phenol (B) in a small box of water: the ring and its hydrogens are the core, the methyl
group the unique old atoms, the hydroxyl the unique new ones.
"""
from __future__ import annotations

import math

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest
from conftest import TOLUENE, build_hybrid_edge, potential, reference_context

pytestmark = pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields")


@pytest.fixture(scope="module")
def edge():
    return build_hybrid_edge()


def _hybrid(edge, **kwargs):
    from cufep.rbfe.hybrid import make_hybrid_system

    system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core, _box = edge
    return make_hybrid_system(system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core, **kwargs)


def _set(ctx, state):
    for name, value in state.as_parameters().items():
        if name in ctx.getParameters():
            ctx.setParameter(name, value)


def _valence_of(system, atoms, positions, box) -> float:
    """Energy of the bonds, angles and torsions of ``system`` that have an atom of ``atoms``."""
    keep = mm.System()
    for i in range(system.getNumParticles()):
        keep.addParticle(system.getParticleMass(i))
    keep.setDefaultPeriodicBoxVectors(*system.getDefaultPeriodicBoxVectors())
    atoms = set(atoms)
    for f in system.getForces():
        if isinstance(f, mm.HarmonicBondForce):
            g = mm.HarmonicBondForce()
            for k in range(f.getNumBonds()):
                i, j, r, kk = f.getBondParameters(k)
                if {i, j} & atoms:
                    g.addBond(i, j, r, kk)
        elif isinstance(f, mm.HarmonicAngleForce):
            g = mm.HarmonicAngleForce()
            for k in range(f.getNumAngles()):
                i, j, m, t, kk = f.getAngleParameters(k)
                if {i, j, m} & atoms:
                    g.addAngle(i, j, m, t, kk)
        elif isinstance(f, mm.PeriodicTorsionForce):
            g = mm.PeriodicTorsionForce()
            for k in range(f.getNumTorsions()):
                i, j, m, n, p, ph, kk = f.getTorsionParameters(k)
                if {i, j, m, n} & atoms:
                    g.addTorsion(i, j, m, n, p, ph, kk)
        else:
            continue
        keep.addForce(g)
    return potential(reference_context(keep, positions, box))


@pytest.mark.parametrize("rest2", [False, True])
def test_the_ends_of_the_hybrid_are_the_two_ligands_and_the_dummies_keep_their_bonded_terms(edge, rest2):
    """At lambda 0 the hybrid System has the energy of System A plus the bonded terms of the unique atoms of B
    (dummies that do not interact), at lambda 1 that of System B plus the bonded terms of the unique atoms of
    A: the rules of OpenFE's hybrid topology, in cuFEP's layout. With REST2 (the ends are not scaled) the
    same, with water molecules in the hot region."""
    from cufep.rbfe.states import HybridState

    system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core, box = edge
    hot = list(range(len(ligand_a), len(ligand_a) + 9)) if rest2 else []
    hybrid = _hybrid(edge, rest2=rest2, rest2_atoms=hot)
    positions = hybrid.positions
    h_to_b = {h: j for j, h in hybrid.b_to_hybrid.items()}
    positions_b = np.array([positions[hybrid.b_to_hybrid[j]] for j in range(system_b.getNumParticles())])
    ctx = reference_context(hybrid.system, positions, box)

    _set(ctx, HybridState(0.0))
    expected = potential(reference_context(system_a, positions[: system_a.getNumParticles()], box)) \
        + _valence_of(system_b, [h_to_b[h] for h in hybrid.unique_new], positions_b, box)
    assert potential(ctx) == pytest.approx(expected, abs=2e-3)

    _set(ctx, HybridState(1.0))
    expected = potential(reference_context(system_b, positions_b, box)) \
        + _valence_of(system_a, hybrid.unique_old, positions[: system_a.getNumParticles()], box)
    assert potential(ctx) == pytest.approx(expected, abs=2e-3)


def test_the_plugin_gets_only_charges_of_the_ligand(edge):
    """The design that keeps the hybrid on the cuPotential plugin (spikes/m36): the NonbondedForce, which the
    plugin replaces, has no Lennard-Jones of a ligand atom and offsets on charges only, under the three
    electrostatic lambdas and REST2."""
    from cufep.rbfe.hybrid import ELECTROSTATIC_LAMBDAS

    hybrid = _hybrid(edge, rest2=True, rest2_atoms=[len(edge[2])])
    (nb,) = [f for f in hybrid.system.getForces() if isinstance(f, mm.NonbondedForce)]
    for i in hybrid.ligand_atoms:
        assert nb.getParticleParameters(i)[2].value_in_unit(u.kilojoule_per_mole) == 0.0
    names = {nb.getGlobalParameterName(k) for k in range(nb.getNumGlobalParameters())}
    assert names == set(ELECTROSTATIC_LAMBDAS) | {"rest2_dq", "rest2_ds"}
    for k in range(nb.getNumParticleParameterOffsets()):
        name, i, dq, dsig, deps = nb.getParticleParameterOffset(k)
        assert dsig == 0.0
        assert deps == 0.0 or (name == "rest2_ds" and i not in hybrid.ligand_atoms)
    # with the perturbed region of REST2 one lambda more, that of the charges of the cold core atoms
    perturbed = _hybrid(edge, rest2=True, rest2_region="perturbed")
    (nb,) = [f for f in perturbed.system.getForces() if isinstance(f, mm.NonbondedForce)]
    names = {nb.getGlobalParameterName(k) for k in range(nb.getNumGlobalParameters())}
    assert names == set(ELECTROSTATIC_LAMBDAS) | {"rest2_dq", "rest2_ds", "lambda_electrostatics_core_cold"}
    offsets = [nb.getParticleParameterOffset(k) for k in range(nb.getNumParticleParameterOffsets())]
    assert all(dsig == 0.0 and deps == 0.0 for _name, _i, _dq, dsig, deps in offsets)
    cold = set(perturbed.ligand_atoms) - set(perturbed.rest2_ligand_atoms)
    assert {name for name, i, *_rest in offsets if i in cold} == {"lambda_electrostatics_core_cold"}


@pytest.mark.parametrize("rest2", [False, True])
def test_the_evaluator_gives_the_energy_of_every_state(edge, rest2):
    """The cheap evaluation (a quadratic in each half of lambda for the main group, the others per value)
    equals setting each state and computing the energy, for a configuration after MD in the middle."""
    _check_the_evaluator(edge, rest2)


#: toluene -> 4-methylpyridine (Cc1ccncc1): the atoms in the same places, the hydrogen of the ring carbon that
#: becomes the nitrogen (12) unique; the ring torsions through that atom differ between A and B, so the hybrid has
#: core proper torsions with a term of B
PYRIDINE_MAP = {**{i: i for i in range(0, 10)}, 10: 10, 11: 11, 13: 12, 14: 13}


def test_rest2_scales_the_whole_core_proper_torsion_and_the_evaluator_gives_every_state():
    """Review of PR #21 (found in the record of PR #19): the REST2 factor was put in front of
    (1-lambda)*U1 + lambda*U2 and multiplied the term of A alone, so in a window with s != 1 the System sampled
    another Hamiltonian than the one the evaluator gives MBAR (s times the whole group). Toluene ->
    4-methylpyridine has core proper torsions with a term of B (4 of 8)."""
    from cufep.rbfe.hybrid import CORE_PROPER_TORSION_FORCE_NAME, HYBRID_HOT_GROUP
    from cufep.rbfe.states import HybridState

    pyridine = build_hybrid_edge("Cc1ccncc1", PYRIDINE_MAP)
    *_, box = pyridine
    hybrid = _hybrid(pyridine, rest2=True, rest2_atoms=[])
    (propers,) = [f for f in hybrid.system.getForces() if f.getName() == CORE_PROPER_TORSION_FORCE_NAME]
    assert sum(1 for k in range(propers.getNumTorsions()) if propers.getTorsionParameters(k)[4][5] != 0.0) == 4
    # the ring twisted out of its plane, so that the torsion terms of B are not near their minimum of 0
    positions = hybrid.positions.copy()
    rng = np.random.default_rng(5)
    ligand = list(hybrid.ligand_atoms)
    positions[ligand] += rng.normal(0.0, 0.02, size=(len(ligand), 3))
    ctx = reference_context(hybrid.system, positions, box)
    for x in (0.25, 0.5, 0.75):
        _set(ctx, HybridState(x, 1.0))
        cold = potential(ctx, {HYBRID_HOT_GROUP})
        state = HybridState(x, 2.0)
        _set(ctx, state)
        hot = potential(ctx, {HYBRID_HOT_GROUP})
        # the whole group times s (here 1/2); before the fix the term x * U2 of B kept its full size
        assert state.rest2_energy_scale == pytest.approx(0.5)
        assert hot == pytest.approx(state.rest2_energy_scale * cold, abs=1e-6 * abs(cold) + 1e-6)
    _check_the_evaluator(pyridine, True)


def _check_the_evaluator(edge, rest2, region="ligand", **kwargs):
    from cufep.alchemy.schedule import fixed_schedule
    from cufep.rbfe.states import HybridEnergyEvaluator, HybridState
    from cufep.sampling.states import R_GAS

    *_, box = edge
    hot = list(range(len(edge[2]), len(edge[2]) + 12)) if rest2 and region == "ligand" else []
    hybrid = _hybrid(edge, rest2=rest2, rest2_atoms=hot, rest2_region=region, **kwargs)
    integ = mm.LangevinMiddleIntegrator(298.15 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
    integ.setRandomNumberSeed(3)
    ctx = mm.Context(hybrid.system, integ, mm.Platform.getPlatformByName("Reference"))
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in box])
    ctx.setPositions(hybrid.positions)
    _set(ctx, HybridState(0.5, 1.6 if rest2 else 1.0))
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 100)
    integ.step(50)
    schedule = fixed_schedule(["morph"], {"morph": 8}, rest2_scale=2.0 if rest2 else 1.0)
    states = schedule.states
    assert all(isinstance(s, HybridState) for s in states) and states[0].lambda_hybrid == 0.0
    assert (max(s.rest2_scale for s in states) == pytest.approx(2.0)) == rest2
    evaluator = HybridEnergyEvaluator(ctx, states, 298.15, None)
    fast, _volume = evaluator.reduced_potentials()
    beta = 1.0 / (R_GAS * 298.15)
    slow = []
    for state in states:
        _set(ctx, state)
        slow.append(beta * potential(ctx))
    assert np.allclose(fast, slow, rtol=0, atol=2e-6 * np.max(np.abs(slow)))


def test_boundary_propers_scale_by_hot_atom_count_and_endpoints_are_unchanged(edge):
    from cufep.rbfe.hybrid import BOUNDARY_GROUP
    from cufep.rbfe.states import HybridState

    plain, changed = [_hybrid(edge, rest2=True, rest2_region="perturbed", boundary_torsions=b)
                      for b in (False, True)]
    before, after = [reference_context(h.system, h.positions, edge[-1]) for h in (plain, changed)]
    boundary = next(f for f in changed.system.getForces() if f.getForceGroup() == BOUNDARY_GROUP)
    hot = set(changed.rest2_ligand_atoms)
    for x, scale in ((0., 1.), (0.42, 1.8), (1., 1.)):
        for ctx in (before, after):
            _set(ctx, HybridState(x, scale))
        expected = 0.
        for i in range(boundary.getNumTorsions()):
            *atoms, params = boundary.getTorsionParameters(i)
            n = len(hot.intersection(atoms))
            assert 0 < n < 4
            p, q, r, t = changed.positions[atoms]
            axis = (r - q) / np.linalg.norm(r - q)
            v = (p - q) - np.dot(p - q, axis) * axis
            w = (t - r) - np.dot(t - r, axis) * axis
            theta = np.arctan2(np.dot(np.cross(axis, v), w), np.dot(v, w))
            e = sum(a * params[j+2] * (1 + np.cos(params[j] * theta - params[j+1]))
                    for j, a in ((0, 1-x), (3, x)))
            expected += (scale ** (-n / 4) - 1) * e
        assert potential(after) - potential(before) == pytest.approx(expected, abs=1e-7)
    _check_the_evaluator(edge, True, region="perturbed", boundary_torsions=True, ligand_lj_lrc=True)


@pytest.mark.parametrize("n_hot", range(5))
@pytest.mark.parametrize("periodic", [False, True])
def test_rest2_proper_energy_and_forces_match_a_scaled_periodic_torsion(n_hot, periodic):
    """Only LJ changes mark the hot atoms. Atom 4 keeps the hot region nonempty even for a cold torsion."""
    from cufep.rbfe.hybrid import make_hybrid_system
    from cufep.rbfe.states import HybridState

    atoms = list(range(5))
    xyz = np.array([[0., 0., 0.], [.1, .1, 0.], [.2, .1, 0.], [.3, .2, .1], [.4, .2, .2]])
    box = np.eye(3) * 3
    if periodic:
        xyz[3] += box[2]  # the last atom of the proper dihedral is in the next periodic image
    hot = set(range(n_hot)) | {4}

    def endpoint(b):
        system = mm.System()
        nb, bonds, torsion = mm.NonbondedForce(), mm.HarmonicBondForce(), mm.PeriodicTorsionForce()
        nb.setNonbondedMethod(mm.NonbondedForce.PME)
        for i in atoms:
            system.addParticle(12.)
            nb.addParticle(0., 0.3, 0.5 if b and i in hot else 0.2)
            if i:
                bonds.addBond(i - 1, i, 0.14, 100.)
        # The reverse listing makes the same physical term pass through both interpolation branches.
        chain = (3, 2, 1, 0) if b and n_hot in (1, 3) else (0, 1, 2, 3)
        torsion.setUsesPeriodicBoundaryConditions(periodic)
        # With four hot atoms, two nonzero interpolated terms replace one common term.
        torsion.addTorsion(*chain, 3, 0.4, 7. if b and n_hot == 4 else 5.)
        if b:
            torsion.addTorsion(*chain, 2, 0.4, 0.)
        for force in (nb, bonds, torsion):
            system.addForce(force)
        return system

    hybrid = make_hybrid_system(endpoint(False), xyz, atoms, endpoint(True), xyz, atoms, {i: i for i in atoms},
                                rest2=True, rest2_region="perturbed", boundary_torsions=True)
    assert set(hybrid.rest2_ligand_atoms) == hot
    # The reverse listing also gives one entry for each endpoint. Zero-amplitude terms never count.
    assert hybrid.rest2_torsions == [0, 2, 1, 2, 2][n_hot]
    assert hybrid.boundary_terms == [0, 2, 1, 2, 0][n_hot]
    system = hybrid.system
    for i in reversed(range(system.getNumForces())):
        if not isinstance(system.getForce(i), (mm.PeriodicTorsionForce, mm.CustomTorsionForce)):
            system.removeForce(i)
    actual = reference_context(system, xyz, box)
    _set(actual, HybridState(0.42, 1.8))
    direct = mm.System()
    for _ in atoms:
        direct.addParticle(12.)
    torsion = mm.PeriodicTorsionForce()
    torsion.setUsesPeriodicBoundaryConditions(periodic)
    amplitude = (1 - 0.42) * 5 + 0.42 * 7 if n_hot == 4 else 5.
    torsion.addTorsion(0, 1, 2, 3, 3, 0.4, amplitude * (1 / 1.8) ** (n_hot / 4))
    direct.addForce(torsion)
    expected = reference_context(direct, xyz, box)
    assert potential(actual) == pytest.approx(potential(expected), abs=1e-10)
    forces = [ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
              for ctx in (actual, expected)]
    np.testing.assert_allclose(*forces, rtol=0, atol=1e-9)


@pytest.mark.parametrize("region,n_hot", [("pocket", 2), *(("ligand", n) for n in range(1, 5))])
def test_protein_boundary_torsion_matches_scaled_reference(region, n_hot):
    """Scale the peptide proper by s^(n_hot/4). Its improper stays cold."""
    import openmm.app as app

    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.hybrid import make_hybrid_system
    from cufep.rbfe.states import HybridState
    from cufep.workflow import rest2_region

    residues = [] if region == "pocket" else ["A:1"]
    cfg = RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"},
                                     "sampling": {"rest2": {"region": region, "residues": residues,
                                                             "boundary_torsions": True}}})
    top = app.Topology()
    chain = top.addChain("A")
    xyz = np.array([[0., 0., 0.], [.12, .05, 0.], [.25, .04, .06], [.36, .12, .10], [-.21, 0., .04]])
    for rid, count in enumerate([n_hot, 4 - n_hot, 1], start=1):
        if not count:
            continue
        res = top.addResidue("ALA" if rid < 3 else "MOL", chain, str(rid))
        for _ in range(count):
            top.addAtom("C", app.element.carbon, res)
    hot, _ = rest2_region(cfg.sampling.rest2, top, xyz, [4], range(4), {"A": "A"})
    assert set(hot) == set(range(n_hot))

    def torsions(k):
        force = mm.PeriodicTorsionForce()
        force.addTorsion(0, 1, 2, 3, 3, 0.4, k)
        force.addTorsion(0, 2, 1, 3, 2, 0.2, 7.)
        return force

    original, direct = mm.System(), mm.System()
    nb, bonds = mm.NonbondedForce(), mm.HarmonicBondForce()
    nb.setNonbondedMethod(mm.NonbondedForce.PME)
    for i in range(5):
        original.addParticle(12.)
        direct.addParticle(12.)
        nb.addParticle(0., 0.3, 0.1)
        if 0 < i < 4:
            bonds.addBond(i-1, i, 0.14, 100.)
    for force in (nb, bonds, torsions(5.)):
        original.addForce(force)
    hybrid = make_hybrid_system(original, xyz, [4], original, xyz, [4], {4: 4}, rest2=True,
                                rest2_atoms=hot, boundary_torsions=True)
    assert hybrid.rest2_torsions == 1 and hybrid.boundary_terms == int(n_hot < 4)
    for i in reversed(range(hybrid.system.getNumForces())):
        if not isinstance(hybrid.system.getForce(i), (mm.PeriodicTorsionForce, mm.CustomTorsionForce)):
            hybrid.system.removeForce(i)
    direct.addForce(torsions(5. / 1.5 ** (n_hot / 4)))
    actual, expected = [reference_context(sys, xyz, 3. * np.eye(3)) for sys in (hybrid.system, direct)]
    _set(actual, HybridState(0.45, 1.5))
    assert potential(actual) == pytest.approx(potential(expected), abs=1e-10)
    forces = [ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
              for ctx in (actual, expected)]
    np.testing.assert_allclose(*forces, rtol=0, atol=1e-9)


def test_boundary_terms_and_fixed_cell_tail_with_a_hot_protein():
    from conftest import check_hot_protein_and_tail

    check_hot_protein_and_tail(reference_context, 1e-6)


def test_in_run_correction_is_the_homogeneous_ligand_tail_at_both_ends(edge):
    from cufep.rbfe.states import HybridState

    plain, live = [_hybrid(edge, ligand_lj_lrc=b) for b in (False, True)]
    box = edge[-1]
    before, after = [reference_context(h.system, h.positions, box) for h in (plain, live)]
    n = live.system.getNumParticles()
    for x, (system, atoms) in enumerate(((edge[0], edge[2]), (edge[3], edge[5]))):
        forces = []
        for ctx in (before, after):
            _set(ctx, HybridState(float(x)))
            forces.append(ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit_system(u.md_unit_system))
        np.testing.assert_allclose(*forces, atol=1e-7, rtol=0)
        # Evaluate the integral independently from each physical endpoint's force field.
        nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
        params = np.array([[v.value_in_unit_system(u.md_unit_system) for v in nb.getParticleParameters(i)]
                           for i in range(nb.getNumParticles())])
        env = np.delete(params, atoms, axis=0)
        sigma = (params[atoms, 1, None] + env[:, 1]) * 0.5
        eps = np.sqrt(np.outer(params[atoms, 2], env[:, 2]))
        integral = 16 * np.pi * np.sum(eps * (sigma**12 / (9 * 0.9**9) - sigma**6 / (3 * 0.9**3)))
        # OpenMM normalises the pair sum by N(N+1)/2 before multiplying by N^2/2V.
        expected = integral * n / ((n + 1) * np.linalg.det(box))
        assert potential(after) - potential(before) == pytest.approx(expected, rel=2e-6)


def test_a_group_that_becomes_itself_gives_the_same_energy_forwards_and_backwards():
    """Toluene into toluene with only the ring mapped: the methyl group of A is deleted and an identical one of
    B, at the same place, inserted. With the old and new copies on top of each other every state x has the
    energy of the state 1 - x: the delete and insert halves of the rules mirror each other."""
    from cufep.rbfe.hybrid import make_hybrid_system
    from cufep.rbfe.states import HybridState

    same = {**{i: i for i in range(1, 7)}, **{10 + k: 10 + k for k in range(5)}}
    system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core, box = build_hybrid_edge(TOLUENE, same)
    hybrid = make_hybrid_system(system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core)
    positions = hybrid.positions.copy()
    b_unique = sorted(set(ligand_b) - set(core.values()))
    old_of_b = {j: ligand_a[j - ligand_b[0]] for j in b_unique}
    for j in b_unique:
        positions[hybrid.b_to_hybrid[j]] = positions[old_of_b[j]]
    ctx = reference_context(hybrid.system, positions, box)
    for x in (0.1, 0.3, 0.45, 0.5):
        _set(ctx, HybridState(x))
        forwards = potential(ctx)
        _set(ctx, HybridState(1.0 - x))
        assert potential(ctx) == pytest.approx(forwards, abs=1e-4), x


def test_a_mapping_that_changes_a_constrained_length_or_names_other_atoms_is_refused(edge):
    from cufep.alchemy.factory import AlchemyError
    from cufep.rbfe.hybrid import make_hybrid_system

    system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core, _box = edge
    with pytest.raises(AlchemyError, match="not atoms of the ligands"):
        make_hybrid_system(system_a, pos_a, ligand_a, system_b, pos_b, ligand_b,
                           {**core, len(ligand_a) + 3: ligand_b[0]})
    # a methyl hydrogen of toluene mapped onto the hydroxyl hydrogen of phenol: C-H and O-H are constrained
    # with other lengths
    with pytest.raises(AlchemyError, match="constraint"):
        make_hybrid_system(system_a, pos_a, ligand_a, system_b, pos_b, ligand_b,
                           {**core, 0: ligand_b[0], 7: ligand_b[7]})


def test_lambda_functions_switch_the_unique_atoms_in_halves():
    from cufep.rbfe.states import lambda_functions

    first, middle, second = lambda_functions(0.25), lambda_functions(0.5), lambda_functions(0.75)
    assert first["lambda_electrostatics_delete"] == 0.5 and first["lambda_sterics_insert"] == 0.5
    assert first["lambda_sterics_delete"] == 0.0 and first["lambda_electrostatics_insert"] == 0.0
    assert middle["lambda_electrostatics_delete"] == 1.0 and middle["lambda_sterics_insert"] == 1.0
    assert middle["lambda_sterics_delete"] == 0.0 and middle["lambda_electrostatics_insert"] == 0.0
    assert second["lambda_sterics_delete"] == 0.5 and second["lambda_electrostatics_insert"] == 0.5
    assert all(math.isclose(v, 0.75) for k, v in second.items() if k.endswith(("core", "bonds", "angles", "torsions")))


def test_a_window_where_the_other_ligand_interacts_starts_only_after_a_minimisation(edge):
    """The bug of the first run of the TYK2 example (2026-11-25): every window of the complex leg started from the
    end of its pre-equilibration at lambda 0, where the atoms unique to B do not interact and water can sit on them;
    the windows in which they interact went to NaN at once. A water put on an atom unique to B: at lambda 1 that
    configuration has an energy no MD survives (the windows of that run failed at their first step), and after the
    window is minimised in its own state (run_window, ``minimize_steps``, as the leg starts such windows) its MD
    stays finite."""
    from cufep.alchemy.schedule import run_window
    from cufep.rbfe.states import HybridState

    *_, box = edge
    hybrid = _hybrid(edge)
    positions = hybrid.positions.copy()
    water_o = next(i for i in range(len(edge[2]), edge[0].getNumParticles())
                   if edge[0].getParticleMass(i).value_in_unit(u.dalton) > 15.0)
    shift = positions[hybrid.unique_new[0]] - positions[water_o]
    positions[water_o:water_o + 3] += shift + 0.02             # the water's oxygen on the unique atom

    def context():
        integ = mm.LangevinMiddleIntegrator(298.15 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        integ.setRandomNumberSeed(2)
        ctx = mm.Context(hybrid.system, integ, mm.Platform.getPlatformByName("CPU"),
                         {"Threads": "1", "DeterministicForces": "true"})
        return ctx, integ

    ctx, _integ = context()
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in box])
    ctx.setPositions(positions)
    _set(ctx, HybridState(1.0))
    assert potential(ctx) > 1e6                                # kJ/mol: an overlap of hard Lennard-Jones
    ctx, integ = context()
    task = {"state": HybridState(1.0).to_dict(), "config": (positions, box, np.zeros_like(positions)), "stages": [],
            "candidates": 2, "temperature_K": 298.15, "equilibration_steps": 200, "n_samples": 0,
            "steps_per_sample": 1, "minimize_steps": 500, "protocol": "hybrid"}
    out = run_window(ctx, integ, task)
    assert np.all(np.isfinite(out["config"][0])) and potential(ctx) < 0.0


def _copy_with(system, kind, add):
    copy = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    add(next(f for f in copy.getForces() if isinstance(f, kind)))
    return copy


def test_shared_torsions_cannot_have_two_periodicity_conventions(edge):
    from cufep.alchemy.factory import AlchemyError

    changed = list(edge)
    changed[3] = _copy_with(edge[3], mm.PeriodicTorsionForce, lambda f: f.setUsesPeriodicBoundaryConditions(True))
    with pytest.raises(AlchemyError, match="torsion.*periodic"):
        _hybrid(changed)


def test_a_torsion_that_a_system_has_twice_counts_twice_at_its_end(edge):
    """Regression (review of PR #17): torsions were keyed by their atoms and parameters, as OpenFE keys them, so a
    term that a System has twice became one term and the end of the hybrid was not that System. One term twice in
    both Systems, another twice in A only: each end is its System."""
    from cufep.rbfe.hybrid import make_hybrid_system
    from cufep.rbfe.states import HybridState

    system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core, box = edge
    f = next(f for f in system_a.getForces() if isinstance(f, mm.PeriodicTorsionForce))
    atoms = next(f.getTorsionParameters(k)[:4] for k in range(f.getNumTorsions())
                 if set(f.getTorsionParameters(k)[:4]) <= set(core))
    # phases that give energies far from zero at a planar ring
    both, only_a = (1, 0.7, 5.0), (2, 0.3, 4.0)

    def twice_in_a(t):
        for per, phase, k in (both, both, only_a, only_a):
            t.addTorsion(*atoms, per, phase, k)

    def twice_in_b(t):
        for _ in range(2):
            t.addTorsion(*[core[i] for i in atoms], *both)

    sys_a = _copy_with(system_a, mm.PeriodicTorsionForce, twice_in_a)
    sys_b = _copy_with(system_b, mm.PeriodicTorsionForce, twice_in_b)
    hybrid = make_hybrid_system(sys_a, pos_a, ligand_a, sys_b, pos_b, ligand_b, core)
    positions = hybrid.positions
    h_to_b = {h: j for j, h in hybrid.b_to_hybrid.items()}
    positions_b = np.array([positions[hybrid.b_to_hybrid[j]] for j in range(sys_b.getNumParticles())])
    ctx = reference_context(hybrid.system, positions, box)
    _set(ctx, HybridState(0.0))
    expected = potential(reference_context(sys_a, positions[: sys_a.getNumParticles()], box)) \
        + _valence_of(sys_b, [h_to_b[h] for h in hybrid.unique_new], positions_b, box)
    assert potential(ctx) == pytest.approx(expected, abs=2e-3)
    _set(ctx, HybridState(1.0))
    expected = potential(reference_context(sys_b, positions_b, box)) \
        + _valence_of(sys_a, hybrid.unique_old, positions[: sys_a.getNumParticles()], box)
    assert potential(ctx) == pytest.approx(expected, abs=2e-3)


def test_bonds_and_angles_of_the_environment_that_differ_between_a_and_b_are_refused(edge):
    """Regression (review of PR #17): the hybrid takes the bonded terms of the environment from A and did not look at
    those of B. A bond or an angle of the environment in one System only, or with other parameters, is refused; the
    same term in both is taken."""
    from cufep.alchemy.factory import AlchemyError
    from cufep.rbfe.hybrid import make_hybrid_system

    system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core, _box = edge
    n_a = len(ligand_a)
    # two oxygens of the water: n_a + 0 and n_a + 3 in A, 0 and 3 in B (B has its ligand last)
    bond_a = lambda k: lambda f: f.addBond(n_a, n_a + 3, 0.3, k)  # noqa: E731
    bond_b = lambda k: lambda f: f.addBond(0, 3, 0.3, k)  # noqa: E731
    same = make_hybrid_system(_copy_with(system_a, mm.HarmonicBondForce, bond_a(100.0)), pos_a, ligand_a,
                              _copy_with(system_b, mm.HarmonicBondForce, bond_b(100.0)), pos_b, ligand_b, core)
    assert same.system.getNumParticles() > 0
    cases = [(system_a, _copy_with(system_b, mm.HarmonicBondForce, bond_b(100.0)), "bond .* in B but not in A"),
             (_copy_with(system_a, mm.HarmonicBondForce, bond_a(100.0)),
              _copy_with(system_b, mm.HarmonicBondForce, bond_b(200.0)), "bond .* other parameters"),
             (_copy_with(system_a, mm.HarmonicAngleForce, lambda f: f.addAngle(n_a, n_a + 3, n_a + 6, 1.9, 50.0)),
              system_b, "angle .* in A but not in B")]
    for sys_a, sys_b, message in cases:
        with pytest.raises(AlchemyError, match=message):
            make_hybrid_system(sys_a, pos_a, ligand_a, sys_b, pos_b, ligand_b, core)


# ---- REST2 on the atoms of the ligand that the transformation changes (rest2_region="perturbed") ---------------

#: toluene -> phenol in atoms of toluene (RDKit's order with hydrogens: the methyl carbon 0, the ring carbons 1 to 6
#: from the one that carries the methyl group, the hydrogens of the methyl group 7 to 9, those of the ring 10 to 14):
#: the ring carbon that carries the group, its two neighbours and theirs, and the hydrogens of the first two, are in
#: a bonded term with a unique atom; the carbon opposite the group, its hydrogen and the two beside it are not
PHENOL_HOT_CORE, PHENOL_COLD = {1, 2, 3, 5, 6, 10, 14}, {4, 11, 12, 13}
#: toluene -> 4-methylpyridine: the carbon that becomes the nitrogen (4) changes its Lennard-Jones, its bonds and
#: angles and the torsions about its bonds, which with the terms of its hydrogen (unique) reach its two neighbours,
#: theirs and the hydrogens of the first two; the methyl group, the carbon that carries it and the hydrogens of the
#: two carbons beside that one are in no term that changes (a torsion about a bond between two ring carbons is the
#: same whatever the atoms at its ends are)
PYRIDINE_COLD = {0, 1, 7, 8, 9, 10, 14}


def test_the_perturbed_region_is_the_unique_atoms_and_the_core_atoms_whose_terms_change(edge):
    """The rule of cufep.rbfe.hybrid.perturbed_atoms on two transformations with a known answer, and on its parts:
    a core atom is hot if it is in a bonded term with a unique atom, in a term among core atoms that the ligands do
    not share, or changes its Lennard-Jones; its charge does not decide."""
    from cufep.rbfe.hybrid import perturbed_atoms

    hybrid = _hybrid(edge, rest2=True, rest2_region="perturbed")
    hot = set(hybrid.rest2_ligand_atoms)
    assert set(hybrid.unique_old) | set(hybrid.unique_new) <= hot
    assert hot & set(hybrid.core) == PHENOL_HOT_CORE
    assert set(hybrid.core) - hot == PHENOL_COLD
    assert hybrid.rest2_region == "perturbed" and hybrid.rest2_cold_charge_change > 0.0

    pyridine = _hybrid(build_hybrid_edge("Cc1ccncc1", PYRIDINE_MAP), rest2=True, rest2_region="perturbed")
    assert set(pyridine.ligand_atoms) - set(pyridine.rest2_ligand_atoms) == PYRIDINE_COLD

    whole = _hybrid(edge, rest2=True)
    assert whole.rest2_region == "ligand" and set(whole.rest2_ligand_atoms) == set(whole.ligand_atoms)
    assert _hybrid(edge, rest2_region="perturbed").rest2_ligand_atoms == ()        # without REST2: no region

    same = {i: (0.3, 0.4) for i in range(1, 7)}
    assert perturbed_atoms(set(range(1, 7)), {0}, [(0, 1), (0, 1, 2)], [], same, same) == {0, 1, 2}
    assert perturbed_atoms(set(range(1, 7)), {0}, [(0, 1)], [(4, 5, 6)], same, same) == {0, 1, 4, 5, 6}
    assert perturbed_atoms(set(range(1, 7)), {0}, [(0, 1)], [], same, {**same, 3: (0.3, 0.5)}) == {0, 1, 3}


def test_the_perturbed_region_does_not_depend_on_the_order_a_ligand_lists_the_atoms_of_a_torsion_in(edge):
    """Review of f3559f6 (P2). A torsion of the atoms (i, j, m, n) is that of (n, m, j, i): the same energy in every
    configuration. Terms were held against each other with their atoms in the order listed, so a torsion that B
    lists the other way round counted as one that only A has and one that only B has, and its four atoms, unchanged
    and away from the substituent, were heated. Here B lists every torsion in reverse: the hybrid has the energies
    it had at both ends, and the hot atoms are those of B as it was listed (toluene -> phenol: the four cold atoms
    stay cold)."""
    from cufep.rbfe.states import HybridState

    system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core, box = edge

    def in_reverse(force):
        for k in range(force.getNumTorsions()):
            i, j, m, n, periodicity, phase, kk = force.getTorsionParameters(k)
            force.setTorsionParameters(k, n, m, j, i, periodicity, phase, kk)

    reversed_b = _copy_with(system_b, mm.PeriodicTorsionForce, in_reverse)
    assert potential(reference_context(reversed_b, pos_b, box)) == pytest.approx(
        potential(reference_context(system_b, pos_b, box)), abs=1e-6)
    listed = _hybrid(edge, rest2=True, rest2_region="perturbed")
    other_way = _hybrid((system_a, pos_a, ligand_a, reversed_b, pos_b, ligand_b, core, box), rest2=True,
                        rest2_region="perturbed")
    assert set(listed.rest2_ligand_atoms) == set(other_way.rest2_ligand_atoms)
    assert set(other_way.core) - set(other_way.rest2_ligand_atoms) == PHENOL_COLD
    for x in (0.0, 1.0):
        energies = []
        for hybrid in (listed, other_way):
            ctx = reference_context(hybrid.system, hybrid.positions, box)
            _set(ctx, HybridState(x))
            energies.append(potential(ctx))
        assert energies[1] == pytest.approx(energies[0], abs=1e-6)


def test_rest2_refuses_an_empty_perturbed_region(edge):
    from cufep.alchemy.factory import AlchemyError

    system, pos, ligand, *_ = edge
    same = (system, pos, ligand, system, pos, ligand, {i: i for i in ligand}, edge[-1])
    with pytest.raises(AlchemyError, match="REST2.*no atoms"):
        _hybrid(same, rest2=True, rest2_region="perturbed")
    assert set(_hybrid(same, rest2=True, rest2_region="ligand").rest2_ligand_atoms) == set(ligand)
    assert not _hybrid(same, rest2=False, rest2_region="perturbed").rest2


def test_the_perturbed_region_has_no_atoms_of_the_environment(edge):
    from cufep.alchemy.factory import AlchemyError

    with pytest.raises(AlchemyError, match="no atoms of the environment"):
        _hybrid(edge, rest2=True, rest2_atoms=[len(edge[2])], rest2_region="perturbed")
    with pytest.raises(AlchemyError, match="ligand or perturbed"):
        _hybrid(edge, rest2=True, rest2_region="pocket")


def _copy(force):
    return mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(force))


def _without_charges(nb, atoms):
    """A copy of a NonbondedForce in which ``atoms`` have no charge, whatever the lambdas are."""
    out = _copy(nb)
    for i in atoms:
        _q, sigma, epsilon = out.getParticleParameters(i)
        out.setParticleParameters(i, 0.0, sigma, epsilon)
    for k in range(out.getNumParticleParameterOffsets()):
        name, i, _dq, dsigma, depsilon = out.getParticleParameterOffset(k)
        if i in atoms:
            out.setParticleParameterOffset(k, name, i, 0.0, dsigma, depsilon)
    return out


def _energy_by_hot_atoms(plain, hot, positions, box, x):
    """The energy of a hybrid System built without REST2, at ``x``, in the parts that REST2 with the hot atoms ``hot``
    leaves as they are (0), multiplies by sqrt(s) (1) and by s (2): every pair by its hot atoms, a proper torsion by
    whether its four atoms are hot. Built from the forces of the System term by term, apart from
    cufep.rbfe.hybrid: the pairs inside the ligand and the torsions sorted here, the Lennard-Jones of the ligand
    with the water from copies in which the hot or the cold atoms have no epsilon, the Ewald sum from four copies
    with and without the charges of the hot atoms and of all the others (it is a quadratic form of the charges)."""
    from cufep.rbfe.hybrid import (
        CORE_PROPER_TORSION_FORCE_NAME,
        HYBRID_LJ_FORCE_NAME,
        LIGAND_COULOMB_FORCE_NAME,
        LIGAND_LJ_FORCE_NAME,
    )
    from cufep.rbfe.states import lambda_functions

    system = plain.system
    hot, ligand = set(hot), set(plain.ligand_atoms)
    bonds = plain.bonds
    reference = mm.System()
    for i in range(system.getNumParticles()):
        reference.addParticle(system.getParticleMass(i))
    # the mesh of the Ewald sum is chosen for the cell the System has when its Context is made
    reference.setDefaultPeriodicBoxVectors(*system.getDefaultPeriodicBoxVectors())

    def add(force, group):
        force.setForceGroup(group)
        reference.addForce(force)

    def bonded(i, j):
        return (min(i, j), max(i, j)) in bonds

    def scaled_torsion(atoms):
        i, j, m, n = atoms
        return set(atoms) <= hot and bonded(i, j) and bonded(j, m) and bonded(m, n)

    everyone = set(range(system.getNumParticles()))
    for force in system.getForces():
        name = force.getName()
        if isinstance(force, mm.NonbondedForce):
            # groups 3 to 6: all charges, those of the hot atoms removed, only those of the hot atoms, none
            for group, without in ((3, set()), (4, hot), (5, everyone - hot), (6, everyone)):
                add(_without_charges(force, without), group)
        elif isinstance(force, mm.PeriodicTorsionForce):
            parts = {0: mm.PeriodicTorsionForce(), 2: mm.PeriodicTorsionForce()}
            for k in range(force.getNumTorsions()):
                *atoms, periodicity, phase, kk = force.getTorsionParameters(k)
                parts[2 if scaled_torsion(atoms) else 0].addTorsion(*atoms, periodicity, phase, kk)
            for power, part in parts.items():
                add(part, power)
        elif name == CORE_PROPER_TORSION_FORCE_NAME:
            parts = {0: _copy(force), 2: _copy(force)}
            for k in range(force.getNumTorsions()):
                *atoms, values = force.getTorsionParameters(k)
                parts[0 if scaled_torsion(atoms) else 2].setTorsionParameters(k, *atoms, [0.0] * 6)
            for power, part in parts.items():
                add(part, power)
        elif name in (LIGAND_COULOMB_FORCE_NAME, LIGAND_LJ_FORCE_NAME):
            parts = {0: _copy(force), 1: _copy(force), 2: _copy(force)}
            for k in range(force.getNumBonds()):
                i, j, values = force.getBondParameters(k)
                for power, part in parts.items():
                    if power != (i in hot) + (j in hot):
                        part.setBondParameters(k, i, j, [0.0] * len(values))
            for power, part in parts.items():
                add(part, power)
        elif name == HYBRID_LJ_FORCE_NAME:
            names = [force.getPerParticleParameterName(k) for k in range(force.getNumPerParticleParameters())]
            columns = [names.index("epsilonA"), names.index("epsilonB")]
            for power, without in ((0, hot), (1, ligand - hot)):
                part = _copy(force)
                for i in without:
                    values = list(part.getParticleParameters(i))
                    for column in columns:
                        values[column] = 0.0
                    part.setParticleParameters(i, values)
                add(part, power)
        elif not isinstance(force, mm.CMMotionRemover):
            add(_copy(force), 0)
    ctx = reference_context(reference, positions, box)
    for name, value in lambda_functions(x).items():
        if name in ctx.getParameters():
            ctx.setParameter(name, value)
    unscaled, mixed, both = (potential(ctx, {group}) for group in (0, 1, 2))
    e11, e01, e10, e00 = (potential(ctx, {group}) for group in (3, 4, 5, 6))
    return unscaled + e01, mixed + (e11 - e01 - e10 + e00), both + (e10 - e00)


@pytest.mark.parametrize("smiles_b, core_b, region", [
    (None, None, "perturbed"), ("Cc1ccncc1", PYRIDINE_MAP, "perturbed"), (None, None, "ligand")])
def test_rest2_scales_every_pair_by_its_hot_atoms_and_a_proper_torsion_of_hot_atoms(edge, smiles_b, core_b, region):
    """A pair of two hot atoms carries s, a pair of a hot and a cold atom sqrt(s), a pair of cold atoms 1, and a
    proper torsion of four hot atoms s: the energy of a state of the System with REST2 equals the energy of the System
    without REST2 taken apart by the hot atoms and put together with these factors (:func:`_energy_by_hot_atoms`),
    in both halves of lambda. With the perturbed region the ligand has cold atoms (toluene -> phenol: four,
    toluene -> 4-methylpyridine: the methyl group, with core proper torsions that have a term of one end); with the
    whole ligand hot the same check holds the region that was there before."""
    from cufep.rbfe.states import HybridState

    edge = edge if smiles_b is None else build_hybrid_edge(smiles_b, core_b)
    *_, box = edge
    plain = _hybrid(edge)
    scaled = _hybrid(edge, rest2=True, rest2_region=region)
    hot = set(scaled.rest2_ligand_atoms)
    assert (hot != set(scaled.ligand_atoms)) == (region == "perturbed")
    # the ligand out of its minimum, so that no part of the energy is near zero
    positions = plain.positions.copy()
    ligand = list(plain.ligand_atoms)
    positions[ligand] += np.random.default_rng(7).normal(0.0, 0.01, size=(len(ligand), 3))
    ctx = reference_context(scaled.system, positions, box)
    for x in (0.25, 0.75):
        unscaled, mixed, both = _energy_by_hot_atoms(plain, hot, positions, box, x)
        assert abs(mixed) > 1.0 and abs(both) > 1.0
        for scale in (1.0, 2.0, 1.44):
            state = HybridState(x, scale)
            _set(ctx, state)
            s = state.rest2_energy_scale
            expected = unscaled + math.sqrt(s) * mixed + s * both
            assert potential(ctx) == pytest.approx(expected, abs=2e-3)


def test_the_ends_and_the_evaluator_with_the_perturbed_region(edge):
    """With the perturbed region the ends, which are not scaled, are the two ligands as with the other regions, and
    the cheap evaluation (the main group a quadratic in lambda for each power of sqrt(s)) equals setting each state,
    also where the core proper torsions have a term of one end."""
    from cufep.rbfe.states import HybridState

    system_a, _pos_a, _ligand_a, system_b, _pos_b, _ligand_b, _core, box = edge
    plain = _hybrid(edge)
    hybrid = _hybrid(edge, rest2=True, rest2_region="perturbed")
    for x in (0.0, 1.0):
        energies = []
        for h in (plain, hybrid):
            ctx = reference_context(h.system, h.positions, box)
            _set(ctx, HybridState(x))
            energies.append(potential(ctx))
        assert energies[1] == pytest.approx(energies[0], abs=1e-6)
    _check_the_evaluator(edge, True, region="perturbed")
    _check_the_evaluator(build_hybrid_edge("Cc1ccncc1", PYRIDINE_MAP), True, region="perturbed")
