"""Dihedral GaMD on the Reference platform. Compare with the terms of the original System."""
from dataclasses import replace

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest
from conftest import build_hybrid_edge, path_check_case, potential, reference_context

from cufep.alchemy.factory import REST2_GROUP, SOFTENED_GROUP, AlchemyError, bonded_pairs, make_alchemical_system
from cufep.alchemy.gamd import GAMD_GROUP, basis_values, has_gamd, install_gamd, region_energies, set_boost
from cufep.backends.base import clone_system
from cufep.engine.protocol import make_state_evaluator
from cufep.sampling.states import R_GAS, set_state


def _proper_energy(system, atoms, pos, box):
    # Independent selection by the existing REST2 builder with unit scaling.
    selected = make_alchemical_system(system, atoms, rest2=True)
    return potential(reference_context(selected.system, pos, box), {REST2_GROUP})


def test_ligand_and_pocket_have_separate_boosts_after_torsion_softening(dipeptides_in_water):
    original, _, pos, box, ligand, pocket = dipeptides_in_water
    case = path_check_case(dipeptides_in_water, False, "different", "impropers")
    system, state = case["system"], case["states"][1]
    plain = reference_context(system, pos, box)
    assert not has_gamd(plain)
    softened = potential(plain, {SOFTENED_GROUP})
    set_state(plain, state)
    expected = np.array([_proper_energy(original, ligand, pos, box) - (1 - state.lambda_torsions) * softened,
                         _proper_energy(original, pocket, pos, box)])
    # The restraint, impropers and the zeroed copies of the softened terms are all present.
    boosted = clone_system(system)
    install_gamd(boosted, ligand, pocket, bonded_pairs(original), hybrid=False)
    ctx = reference_context(clone_system(boosted), pos, box)  # round trip through XML as for a worker
    set_state(ctx, state)
    assert has_gamd(ctx)
    assert potential(ctx) == pytest.approx(potential(plain), abs=1e-8)
    basis = basis_values(ctx)
    assert region_energies(basis, state) == pytest.approx(expected, abs=1e-8)
    assert region_energies(np.stack((basis, basis)), state) == pytest.approx(np.stack((expected, expected)))
    from cufep.validate import gamd_probe

    probe = gamd_probe(ctx, case["states"], 6.0)
    set_state(ctx, probe[1])
    assert potential(ctx) - potential(plain) == pytest.approx(2 * 6.0 * 4.184 / 4, abs=1e-8)
    set_state(ctx, probe[-1])
    assert potential(ctx, {GAMD_GROUP}) == 0
    set_state(ctx, state)
    # Both regions below their thresholds, then the ligand above its threshold.
    for delta, energy in ((5, 0.5 * (0.04 * 25 + 0.05 * 9)), (-5, 0.5 * 0.05 * 9)):
        set_boost(ctx, ((expected[0] + delta, 0.04), (expected[1] + 3, 0.05)))
        assert potential(ctx) - potential(plain) == pytest.approx(energy, abs=1e-8)
        st = ctx.getState(getForces=True, groups={GAMD_GROUP})
        f = st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
        for atoms in (ligand, pocket):
            i, j = np.unravel_index(np.abs(f[atoms]).argmax(), (len(atoms), 3))
            atom = atoms[i]
            if delta < 0 and atoms is ligand:
                assert np.max(np.abs(f[ligand])) == 0.0
                continue
            assert abs(f[atom, j]) > 0
            h = 1e-7
            shift = np.zeros_like(pos)
            shift[atom, j] = h
            ctx.setPositions(pos - shift)
            before = potential(ctx, {GAMD_GROUP})
            ctx.setPositions(pos + shift)
            after = potential(ctx, {GAMD_GROUP})
            ctx.setPositions(pos)
            assert f[atom, j] == pytest.approx((before - after) / (2 * h), rel=1e-6)
    with pytest.raises(ValueError, match="regions"):
        set_boost(ctx, ((100, 0.01),))
    set_boost(ctx, None)
    assert potential(ctx) == pytest.approx(potential(plain), abs=1e-8)
    states = list(case["states"])
    for i in range(1, len(states) - 1):
        lig, host = region_energies(basis, states[i])
        states[i] = replace(states[i], gamd=((lig + i, 0.03), (host + 6 - i, 0.04)))
    red, volume = make_state_evaluator(ctx, states, 300.0, 1.0).reduced_potentials(restore=states[1])
    assert potential(ctx) - potential(plain) == pytest.approx(0.5 * (0.03 + 0.04 * 25), abs=1e-8)
    for predicted, target in zip(red, states):
        set_state(ctx, target)
        assert predicted * (300 * R_GAS) == pytest.approx(potential(ctx) + 0.0602214076 * volume, abs=5e-3)


@pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields")
def test_hybrid_includes_the_interpolated_torsions_and_keeps_the_two_ends():
    from cufep.rbfe.hybrid import CORE_PROPER_TORSION_FORCE_NAME, make_hybrid_system
    from cufep.rbfe.states import HybridState

    *edge, box = build_hybrid_edge()
    hybrid = make_hybrid_system(*edge, dummy_bonded_terms="separated")
    # Read the lambda-dependent proper energy directly from the original hybrid, in isolation.
    separate = clone_system(hybrid.system)
    core = next(f for f in separate.getForces() if f.getName() == CORE_PROPER_TORSION_FORCE_NAME)
    core.setForceGroup(14)
    pos = hybrid.positions.copy()
    atoms = list(hybrid.ligand_atoms)
    pos[atoms] += np.random.default_rng(82).normal(0, 0.01, (len(atoms), 3))
    plain = reference_context(separate, pos, box)
    install_gamd(hybrid.system, atoms, (), hybrid.bonds, hybrid=True)
    ctx = reference_context(hybrid.system, pos, box)
    basis = basis_values(ctx)
    direct, changing = [], []
    states = [HybridState(x) for x in (0.0, 0.2, 0.5, 0.7, 1.0)]
    for i, state in enumerate(states):
        set_state(plain, state)
        changing.append(potential(plain, {14}))
        energy, = region_energies(basis, state)
        delta = 4 + i
        k = 0.02 * (1 - abs(2 * state.lambda_hybrid - 1))
        if k:
            states[i] = replace(state, gamd=((energy + delta, k),))
        set_state(ctx, states[i])
        direct.append(potential(ctx))
        assert direct[-1] - potential(plain) == pytest.approx(0.5 * k * delta ** 2, abs=1e-7)
    assert np.ptp(changing) > 0
    assert basis[1] - basis[0] == pytest.approx(changing[-1] - changing[0], abs=1e-8)
    red, _ = make_state_evaluator(ctx, states, 300.0, None).reduced_potentials(restore=states[1])
    assert red * (300 * R_GAS) == pytest.approx(np.array(direct), abs=5e-3)
    assert potential(ctx) == pytest.approx(direct[1], abs=1e-8)


def test_no_proper_torsion_is_refused_without_modifying_the_system(water_ligand_system):
    system, _, _, ligand = water_ligand_system
    before = mm.XmlSerializer.serialize(system)
    with pytest.raises(AlchemyError, match="ligand.*proper torsion"):
        install_gamd(system, ligand, (), bonded_pairs(system), hybrid=False)
    assert mm.XmlSerializer.serialize(system) == before
