"""Selective boosts of the actual REST2 torsions, independent of the evaluator's basis."""
from dataclasses import replace

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest
from conftest import path_check_case, potential, reference_context

from cufep.alchemy.factory import AlchemyError, bonded_pairs
from cufep.alchemy.gamd import GAMD_GROUP, basis_values, install_gamd, region_energies
from cufep.backends.base import clone_system
from cufep.engine.protocol import make_state_evaluator
from cufep.rbfe.hybrid import make_hybrid_system
from cufep.rbfe.junctions import dihedral
from cufep.rbfe.states import HybridState
from cufep.sampling.states import BAR_NM3_TO_KJ_MOL, R_GAS, set_state


def _check_force(ctx, pos, atoms):
    """Check a nonzero component of the chain rule separately in each region."""
    st = ctx.getState(getForces=True, groups={GAMD_GROUP})
    f = st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
    atoms = list(atoms)
    i, j = np.unravel_index(np.abs(f[atoms]).argmax(), (len(atoms), 3))
    delta = np.zeros_like(pos)
    delta[atoms[i], j] = h = 1e-7
    ctx.setPositions(pos - delta)
    before = potential(ctx, {GAMD_GROUP})
    ctx.setPositions(pos + delta)
    after = potential(ctx, {GAMD_GROUP})
    ctx.setPositions(pos)
    assert abs(f[atoms[i], j]) > 0
    assert f[atoms[i], j] == pytest.approx((before - after) / (2 * h), rel=1e-6)


def _check_cross_energies(ctx, states, pressure):
    """Every target has its own boost. Reuse the same Context with a nonzero source boost."""
    set_state(ctx, states[1])
    before = dict(ctx.getParameters())
    evaluator = make_state_evaluator(ctx, states, 298.15, pressure)
    reduced, volume = evaluator.reduced_potentials(restore=states[1])
    assert dict(ctx.getParameters()) == before
    for state, u, boost in zip(states, reduced, evaluator.gamd_boost, strict=True):
        set_state(ctx, state)
        assert sum(boost) == pytest.approx(potential(ctx, {GAMD_GROUP}), abs=1e-8)
        pv = (pressure or 0) * volume * BAR_NM3_TO_KJ_MOL
        assert u * (298.15 * R_GAS) == pytest.approx(potential(ctx) + pv, abs=5e-3)


def test_softened_and_fixed_abfe_propers_are_scaled_once_and_the_restraint_is_excluded(dipeptides_in_water):
    original, top, pos, box, ligand, pocket = dipeptides_in_water
    case = path_check_case(dipeptides_in_water, True, "different", "impropers")
    # This fixture heats only part of the other peptide. Include all of it in the
    # boost to check terms that span hot and cold atoms as well as all-hot ones.
    hot = set(ligand + pocket[:12])
    graph = bonded_pairs(original)
    system = case["system"]
    install_gamd(system, ligand, pocket, graph, hybrid=False, hot_atoms=hot)
    ctx = reference_context(clone_system(system), pos, box)
    basis = basis_values(ctx)
    names = {a.index: (a.residue.name, a.name) for a in top.atoms()}
    axes = [{("ALA", "N"), ("ALA", "CA")}, {("ALA", "CA"), ("ALA", "C")}]
    # Independent Fourier sum from the original force field, before either move.
    torsions, = [f for f in original.getForces() if isinstance(f, mm.PeriodicTorsionForce)]
    states = list(case["states"])
    for i, state in enumerate(states):
        expected = np.zeros(2)
        for t in range(torsions.getNumTorsions()):
            a, b, c, d, n, phase, k = torsions.getTorsionParameters(t)
            if not all((min(p, q), max(p, q)) in graph for p, q in ((a, b), (b, c), (c, d))):
                continue
            atoms = {a, b, c, d}
            if not (atoms.issubset(ligand) or atoms.issubset(pocket)):
                continue
            factor = 1 / state.rest2_scale if atoms <= hot else 1
            if a in ligand and {names[b], names[c]} in axes:
                factor *= state.lambda_torsions
            theta = dihedral(pos[a], pos[b], pos[c], pos[d])
            phi = phase.value_in_unit(unit.radian)
            value = k.value_in_unit(unit.kilojoule_per_mole) * (1 + np.cos(n * theta - phi))
            expected[int(a in pocket)] += factor * value
        assert region_energies(basis, state) == pytest.approx(expected, abs=1e-8)
        if i not in (0, len(states) - 1):
            boost = ((expected[0] + i, 0.03), (expected[1] + 2, 0.07))
            states[i] = replace(state, gamd=boost)
            set_state(ctx, states[i])
            assert potential(ctx, {GAMD_GROUP}) == pytest.approx(0.5 * (0.03 * i ** 2 + 0.07 * 4), abs=1e-8)
    _check_force(ctx, pos, ligand)
    _check_force(ctx, pos, pocket)
    _check_cross_energies(ctx, states, 1.0)


def _hybrid_end(second):
    """Core 0..5, one unique atom 6, and one environment atom. Only 2..6 are hot."""
    system = mm.System()
    nonbonded = mm.NonbondedForce()
    nonbonded.setNonbondedMethod(mm.NonbondedForce.PME)
    nonbonded.setCutoffDistance(0.9)
    nonbonded.setUseDispersionCorrection(False)
    for _ in range(8):
        system.addParticle(12)
        nonbonded.addParticle(0, 0.2, 0.01)
    system.addForce(nonbonded)
    bonds = mm.HarmonicBondForce()
    # Terminal junction at 5, kept through atom 2. The proper through 3
    # disappears when 6 becomes a dummy. Include a constrained bond in 0..3.
    system.addConstraint(0, 1, 0.2)
    for a, b in ((1, 2), (2, 3), (3, 4), (2, 4), (4, 5), (5, 6)):
        bonds.addBond(a, b, 0.2, 30)
    system.addForce(bonds)
    terms = mm.PeriodicTorsionForce()
    for _ in range(2):
        # Same two terms listed the other way round in B. Both pass through
        # the unscaled group of the hybrid along with its impropers.
        atoms = (3, 2, 1, 0) if second else (0, 1, 2, 3)
        terms.addTorsion(*atoms, 2, 0.4, 1.5)
    terms.addTorsion(1, 2, 3, 4, 3, 0.2, 2.0)  # fixed, partly hot
    terms.addTorsion(2, 4, 5, 6, 1, 0.3, 3.0)  # fixed, entirely hot
    terms.addTorsion(3, 4, 5, 6, 2, 0.7, 7.0 if second else 4.0)
    terms.addTorsion(3, 2, 5, 4, 1, 0.1, 20.0 if second else 30.0)  # improper
    system.addForce(terms)
    pos = np.array([[0.1, 0, 0], [0.3, 0, 0], [0.4, 0.2, 0], [0.5, 0.3, 0.2],
                    [0.6, 0.2, 0], [0.8, 0.3, 0], [0.9, 0.4, -0.2 if second else 0.1], [1.3, 1.3, 1.3]])
    return system, pos, list(range(7))


@pytest.mark.parametrize("reverse", [False, True])
def test_perturbed_hybrid_keeps_cold_propers_multiplicity_and_dummy_switches(reverse):
    hybrid = make_hybrid_system(*_hybrid_end(reverse), *_hybrid_end(not reverse), {i: i for i in range(6)},
                                rest2=True, rest2_region="perturbed", dummy_bonded_terms="separated")
    pos, system = hybrid.positions, hybrid.system
    before = mm.XmlSerializer.serialize(system)
    with pytest.raises(AlchemyError, match="hot atoms"):
        install_gamd(system, hybrid.ligand_atoms, (), hybrid.bonds, hybrid=True, hot_atoms=hybrid.ligand_atoms)
    assert mm.XmlSerializer.serialize(system) == before
    install_gamd(system, hybrid.ligand_atoms, (), hybrid.bonds, hybrid=True, hot_atoms=hybrid.rest2_ligand_atoms)
    ctx = reference_context(clone_system(system), pos, np.eye(3) * 2)

    def term(atoms, n, phase, k):
        return k * (1 + np.cos(n * dihedral(*pos[atoms]) - phase))

    cold = 2 * term([0, 1, 2, 3], 2, 0.4, 1.5) + term([1, 2, 3, 4], 3, 0.2, 2)
    fixed = sum(term([2, 4, 5, d], 1, 0.3, 3) for d in (6, 8))
    old = term([3, 4, 5, 6], 2, 0.7, 7 if reverse else 4)
    new = term([3, 4, 5, 8], 2, 0.7, 4 if reverse else 7)
    basis = basis_values(ctx)
    assert basis == pytest.approx([cold, cold, fixed + old, fixed + new], abs=1e-9)
    states = []
    for x in (0.0, 0.25, 0.45, 0.55, 0.75, 1.0):
        state = HybridState(x, 1 + min(x, 1 - x))
        v = cold + (fixed + (1 - x) * old + x * new) / state.rest2_scale
        assert region_energies([basis, basis], state) == pytest.approx(np.full((2, 1), v), abs=1e-9)
        gap = 10 * (0.55 - x)
        if 0 < x < 1:
            state = replace(state, gamd=((v + gap, 0.05),))
        states.append(state)
        set_state(ctx, state)
        expected = 0.025 * max(gap, 0) ** 2 if state.gamd else 0
        assert potential(ctx, {GAMD_GROUP}) == pytest.approx(expected, abs=1e-9)
    set_state(ctx, states[1])
    _check_force(ctx, pos, hybrid.ligand_atoms)
    _check_cross_energies(ctx, states, None)
