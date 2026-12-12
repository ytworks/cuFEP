"""Softened torsions: the axes of a ligand, the force that scales their proper torsions, the energies of states."""
import openmm as mm
import openmm.unit as u
import pytest
from conftest import potential, reference_context

from cufep.alchemy.factory import (
    LAMBDA_TORSIONS,
    REST2_TORSION_FORCE_NAME,
    SOFTENED_GROUP,
    SOFTENED_TORSION_FORCE_NAME,
    AlchemyError,
    bonded_pairs,
    make_alchemical_system,
)
from cufep.alchemy.torsions import rotatable_axes
from cufep.sampling.states import AlchemicalState, StateEnergyEvaluator, set_state, validate_states

_KJ = u.kilojoule_per_mole


def _mol(smiles: str, keep_hydrogens: bool = False):
    from rdkit import Chem

    parameters = Chem.SmilesParserParams()
    parameters.removeHs = not keep_hydrogens
    return Chem.MolFromSmiles(smiles, parameters)


# ----------------------------------------------------------------------------- the axes
@pytest.mark.parametrize("smiles, axes", [
    ("CCCC", [(1, 2)]),                                  # the bond in the middle; a bond to a terminal atom is none
    ("CC(=O)NC", []),                                    # the N-C bond of an amide is taken out
    ("CC(=O)NCC", [(3, 4)]),                             # ... and only that bond
    ("CC#CCC", []),                                      # an atom of a triple bond holds no axis
    ("C1CCCCC1", []),                                    # a bond of a ring is none
    ("C1CCCCC1CC", [(5, 6)]),                            # the bond from a ring to a chain is one
    ("c1ccccc1Cc1ccccc1", [(5, 6), (6, 7)]),
])
def test_the_axes_are_single_bonds_outside_rings_between_atoms_that_are_not_terminal(smiles, axes):
    assert list(rotatable_axes(_mol(smiles))) == axes


def test_the_axes_are_in_the_atom_numbers_of_the_molecule_with_its_hydrogens():
    # butane written with a hydrogen first: the carbons are atoms 1, 4, 7 and 10
    butane = _mol("[H]C([H])([H])C([H])([H])C([H])([H])C([H])([H])[H]", keep_hydrogens=True)
    assert [a.GetAtomicNum() for a in butane.GetAtoms()][:5] == [1, 6, 1, 1, 6]
    assert rotatable_axes(butane) == ((4, 7),)
    # hydrogens do not make a terminal atom an inner one: ethane and methanol have no axis
    assert rotatable_axes(_mol("[H]C([H])([H])C([H])([H])[H]", keep_hydrogens=True)) == ()
    assert rotatable_axes(_mol("[H]OC([H])([H])[H]", keep_hydrogens=True)) == ()


@pytest.mark.parametrize("name, compounds, axes", [("tyk2", 16, 67), ("a2a", 17, 37)])
def test_the_rule_selects_the_axes_of_the_benchmark_ligands(repo, name, compounds, axes):
    """The numbers issue #34 gives for the ligands of the two sets."""
    from rdkit import Chem

    found = [rotatable_axes(mol) for mol in Chem.SDMolSupplier(str(repo / "benchmarks" / name / "ligands.sdf"),
                                                               removeHs=False)]
    assert len(found) == compounds and sum(len(a) for a in found) == axes
    assert all(found)                                    # no ligand without an axis


# ----------------------------------------------------------------------------- the force
def _backbone_axes(top, ligand):
    """The N-CA and CA-C bonds of the alanine of the ligand peptide."""
    atoms = {(a.residue.name, a.name): a.index for a in top.atoms() if a.index in set(ligand)}
    return [(atoms["ALA", "N"], atoms["ALA", "CA"]), (atoms["ALA", "CA"], atoms["ALA", "C"])]


def _terms_about(system, axes):
    """(index, atoms, periodicity, phase, k) of every proper torsion term about the axes, by hand."""
    bonds = bonded_pairs(system)
    axes = {(min(i, j), max(i, j)) for i, j in axes}
    force = next(f for f in system.getForces() if type(f) is mm.PeriodicTorsionForce)
    terms = []
    for t in range(force.getNumTorsions()):
        i, j, k, l, n, phase, kval = force.getTorsionParameters(t)
        proper = all((min(a, b), max(a, b)) in bonds for a, b in ((i, j), (j, k), (k, l)))
        if proper and (min(j, k), max(j, k)) in axes and kval.value_in_unit(_KJ) != 0.0:
            terms.append((t, (i, j, k, l), n, phase.value_in_unit(u.radian), kval.value_in_unit(_KJ)))
    return terms


def _energy_of(system, terms, pos, box) -> float:
    """The energy of the torsion terms alone."""
    only = mm.System()
    for i in range(system.getNumParticles()):
        only.addParticle(system.getParticleMass(i))
    force = mm.PeriodicTorsionForce()
    for _t, (i, j, k, l), n, phase, kval in terms:
        force.addTorsion(i, j, k, l, n, phase, kval)
    only.addForce(force)
    return potential(reference_context(only, pos, box))


def _force(system, name):
    return next(f for f in system.getForces() if f.getName() == name)


def test_every_term_of_the_proper_torsions_about_the_axes_is_softened_once(dipeptides_in_water):
    system, top, pos, box, ligand, other = dipeptides_in_water
    axes = _backbone_axes(top, ligand)
    terms = _terms_about(system, axes)
    quadruples = [atoms for _t, atoms, *_rest in terms]
    hydrogens = {a.index for a in top.atoms() if a.element.symbol == "H"}
    # the test has what the rule must treat: several terms of one torsion, and torsions that end in a hydrogen
    assert len(quadruples) > len(set(quadruples)) and any({i, l} & hydrogens for i, _j, _k, l in quadruples)

    alch = make_alchemical_system(system, ligand, softened_axes=axes)
    soft = _force(alch.system, SOFTENED_TORSION_FORCE_NAME)
    moved = sorted((tuple(soft.getTorsionParameters(t)[:4]), *soft.getTorsionParameters(t)[4])
                   for t in range(soft.getNumTorsions()))
    assert moved == sorted((atoms, kval, float(n), phase) for _t, atoms, n, phase, kval in terms)
    assert alch.softened_torsions == len(terms) and alch.softened_axes == tuple(sorted(axes))
    assert soft.getForceGroup() == SOFTENED_GROUP

    # in the force of the force field these terms are zero and every other term is as it was (the impropers too)
    original = next(f for f in system.getForces() if type(f) is mm.PeriodicTorsionForce)
    kept = next(f for f in alch.system.getForces() if type(f) is mm.PeriodicTorsionForce)
    softened = {t for t, *_rest in terms}
    for t in range(original.getNumTorsions()):
        before, after = original.getTorsionParameters(t), kept.getTorsionParameters(t)
        assert after[:6] == before[:6]
        assert after[6].value_in_unit(_KJ) == (0.0 if t in softened else before[6].value_in_unit(_KJ))

    # with lambda_torsions 1 the System is the one without softened torsions; below 1 the terms are scaled
    plain = make_alchemical_system(system, ligand)
    assert plain.softened_axes is None and SOFTENED_TORSION_FORCE_NAME not in [f.getName() for f in
                                                                              plain.system.getForces()]
    reference = potential(reference_context(plain.system, pos, box))
    energy = _energy_of(system, terms, pos, box)
    assert abs(energy) > 1.0
    ctx = reference_context(alch.system, pos, box)
    for left in (1.0, 0.6, 0.0):
        ctx.setParameter(LAMBDA_TORSIONS, left)
        assert potential(ctx) == pytest.approx(reference - (1.0 - left) * energy, abs=1e-6)
        assert potential(ctx, {SOFTENED_GROUP}) == pytest.approx(left * energy, abs=1e-6)


def test_softened_torsions_carry_the_rest2_scale_and_are_not_in_the_rest2_force(dipeptides_in_water):
    system, top, pos, box, ligand, other = dipeptides_in_water
    axes = _backbone_axes(top, ligand)
    terms = _terms_about(system, axes)
    energy = _energy_of(system, terms, pos, box)
    hot = other[:12]
    rest = make_alchemical_system(system, ligand, rest2=True, rest2_atoms=hot)
    both = make_alchemical_system(system, ligand, rest2=True, rest2_atoms=hot, softened_axes=axes)
    # every proper torsion of the region is scaled once: by the softened force or by the REST2 force
    assert both.softened_torsions == len(terms) and both.softened_torsions + both.rest2_torsions == rest.rest2_torsions
    rest2_force = _force(both.system, REST2_TORSION_FORCE_NAME)
    in_rest2 = {tuple(rest2_force.getTorsionParameters(t)[:4]) for t in range(rest2_force.getNumTorsions())}
    assert not in_rest2 & {atoms for _t, atoms, *_rest in terms}

    ctx_rest, ctx_both = reference_context(rest.system, pos, box), reference_context(both.system, pos, box)
    for scale, left in ((1.0, 1.0), (1.0, 0.3), (2.0, 1.0), (2.0, 0.3), (1.5, 0.0)):
        s = 1.0 / scale
        set_state(ctx_rest, AlchemicalState(1.0, 0.0, 0.5, rest2_scale=scale))
        set_state(ctx_both, AlchemicalState(1.0, 0.0, 0.5, rest2_scale=scale, lambda_torsions=left))
        assert potential(ctx_both) == pytest.approx(potential(ctx_rest) - (1.0 - left) * s * energy, abs=1e-5)


@pytest.mark.parametrize("rest2", [False, True])
def test_evaluator_gives_the_energies_of_states_with_softened_torsions(dipeptides_in_water, rest2):
    system, top, pos, box, ligand, other = dipeptides_in_water
    alch = make_alchemical_system(system, ligand, rest2=rest2, rest2_atoms=other[:12] if rest2 else (),
                                  softened_axes=_backbone_axes(top, ligand))
    scale = (lambda x: 1.0 + 1.5 * (1.0 - abs(2.0 * x - 1.0))) if rest2 else (lambda x: 1.0)
    # the torsions go linearly along the leg, as the charges and then the sterics do
    path = [(1.0, 1.0), (0.5, 1.0), (0.0, 1.0), (0.0, 0.7), (0.0, 0.3), (0.0, 0.0)]
    states = [AlchemicalState(1.0, q, v, rest2_scale=scale(i / 5), lambda_torsions=1.0 - i / 5)
              for i, (q, v) in enumerate(path)]
    validate_states(states)
    ctx = reference_context(alch.system, pos, box)
    T, P = 298.15, 1.0
    red, vol = StateEnergyEvaluator(ctx, states, T, P).reduced_potentials(restore=states[2])
    assert ctx.getParameter(LAMBDA_TORSIONS) == pytest.approx(0.6)
    kt = 8.31446261815324e-3 * T
    for k, state in enumerate(states):
        set_state(ctx, state)
        brute = (potential(ctx) + P * vol * 0.0602214076) / kt
        assert red[k] == pytest.approx(brute, abs=2e-3)
    # the softened torsions change the energies: the same states without them differ
    without = [AlchemicalState(1.0, s.lambda_electrostatics, s.lambda_sterics, rest2_scale=s.rest2_scale)
               for s in states]
    red_without, _vol = StateEnergyEvaluator(ctx, without, T, P).reduced_potentials()
    assert red_without[0] == pytest.approx(red[0], abs=1e-6) and abs(red_without[-1] - red[-1]) > 0.5


def test_a_ligand_without_an_axis_has_the_force_with_no_term(dipeptides_in_water):
    system, top, pos, box, ligand, other = dipeptides_in_water
    alch = make_alchemical_system(system, ligand, softened_axes=[])
    assert alch.softened_axes == () and alch.softened_torsions == 0
    reference = potential(reference_context(make_alchemical_system(system, ligand).system, pos, box))
    ctx = reference_context(alch.system, pos, box)
    for left in (1.0, 0.0):
        set_state(ctx, AlchemicalState(1.0, 1.0, 1.0, lambda_torsions=left))
        assert potential(ctx) == pytest.approx(reference, abs=1e-6)


def test_softened_torsions_are_refused_where_they_cannot_be(dipeptides_in_water):
    system, top, pos, box, ligand, other = dipeptides_in_water
    n, ca = _backbone_axes(top, ligand)[0]
    with pytest.raises(AlchemyError, match="two ligand atoms"):
        make_alchemical_system(system, ligand, softened_axes=[(other[0], other[1])])
    not_bonded = next(i for i in ligand if i not in (n, ca) and (min(i, n), max(i, n)) not in bonded_pairs(system))
    with pytest.raises(AlchemyError, match="not a bond"):
        make_alchemical_system(system, ligand, softened_axes=[(n, not_bonded)])
    # a state that softens torsions needs a System that has them; a state that does not is written as before
    softened = AlchemicalState(1.0, 0.0, 0.5, lambda_torsions=0.4)
    assert softened.to_dict()["lambda_torsions"] == 0.4 and AlchemicalState(**softened.to_dict()) == softened
    assert "lambda_torsions" not in AlchemicalState(1.0, 0.0, 0.5).to_dict()
    ctx = reference_context(make_alchemical_system(system, ligand).system, pos, box)
    with pytest.raises(ValueError, match="softened torsions"):
        set_state(ctx, softened)
    with pytest.raises(ValueError, match="softened torsions"):
        StateEnergyEvaluator(ctx, [AlchemicalState(1.0, 1.0, 1.0), softened], 298.15, 1.0)
    with pytest.raises(ValueError, match="outside"):
        validate_states([AlchemicalState(1.0, 1.0, 1.0), AlchemicalState(1.0, 0.0, 0.0, lambda_torsions=-0.1)])
