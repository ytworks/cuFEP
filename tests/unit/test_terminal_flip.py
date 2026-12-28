"""Terminal flip Monte Carlo (cufep.sampling.terminal_flip): which groups are turned, and that the move samples
the distribution of the state it is made in."""
from __future__ import annotations

import numpy as np
import pytest

from cufep.sampling.terminal_flip import (
    FlipGroup,
    FlipMover,
    FlipSpec,
    half_turn,
    hybrid_flip_groups,
    ligand_graph,
    terminal_groups,
)

pytestmark = pytest.mark.needs("rdkit")

KT = 8.31446261815324e-3 * 300.0


def _mol(smiles: str):
    from rdkit import Chem

    return Chem.AddHs(Chem.MolFromSmiles(smiles))


@pytest.mark.parametrize("smiles,angle", [("CCCC", 120), ("C=CCC", 60)])
def test_suggested_bond_is_unique_and_passes_the_same_hybrid_checks(smiles, angle):
    from cufep.sampling.terminal_flip import mapped_flip_groups, suggested_axes

    a = _mol(smiles)
    mapping = {i: i for i in range(a.GetNumAtoms())}
    candidates = suggested_axes(a, a, mapping)
    assert candidates == [(("A", 1, 2), angle)]
    groups, _ = mapped_flip_groups(a, a, mapping, axes=[axis for axis, _ in candidates])
    assert [g.explicit_degrees for g in groups] == [angle]
    ring = _mol("C1CCC1")
    assert suggested_axes(ring, ring, {}) == []
    # SP2–SP3 on one endpoint and SP3–SP3 on the other give incompatible proposals.
    assert suggested_axes(_mol("C=CCC"), _mol("CCCC"), {i: i for i in range(4)}) == []


@pytest.mark.parametrize("smiles, axis, degrees", [
    ("C=CCC", (1, 2), 60), ("CCCC", (1, 2), 120), ("Cc1ccccc1", (0, 1), 180),
])
def test_selected_axes_use_the_pivot_side_and_reverse_with_the_opposite_sign(smiles, axis, degrees):
    from cufep.sampling.terminal_flip import proposed

    mol = _mol(smiles)
    core = {i: i for i in range(mol.GetNumAtoms())}
    (group,), _ = hybrid_flip_groups(mol, mol, core, *ligand_graph(mol, mol, core), axes=[("A", *axis)])
    anchor, pivot = axis
    assert pivot in group.mobile and anchor not in group.mobile
    positions = np.random.default_rng(11).normal(size=(mol.GetNumAtoms(), 3))
    positions[anchor], positions[pivot] = [-1, 0, 0], [0, 0, 0]
    atom = pivot + 1
    positions[atom] = [0, 1, 0]
    box = np.eye(3)
    y, matrix, second = proposed(positions, box, group)
    assert second is None
    assert np.allclose(y[atom], [0, np.cos(np.radians(degrees)), np.sin(np.radians(degrees))])
    assert np.linalg.det(matrix) == pytest.approx(1)
    assert np.allclose(proposed(y, box, group, sign=-1)[0], positions)


@pytest.mark.parametrize("axes", [
    [["A", 2, 2]], [["A", 1, -1]], [["B", 1, 2], ["B", 2, 1]], [["A", True, 2]], [["C", 0, 1]],
])
def test_invalid_axes_are_refused_in_the_configuration(axes):
    from cufep.rbfe.config import TerminalFlipConfig

    with pytest.raises(ValueError, match="axes"):
        TerminalFlipConfig(axes=axes)


def test_an_explicit_axis_must_match_both_ligands_and_the_hybrid_constraints():
    a, b = _mol("CCCC"), _mol("C=CCC")
    core = {i: i for i in range(4)}
    with pytest.raises(ValueError, match="angle class"):
        hybrid_flip_groups(a, b, core, *ligand_graph(a, b, core), axes=[("A", 1, 2)])
    with pytest.raises(ValueError, match="outside ligand"):
        hybrid_flip_groups(a, b, core, *ligand_graph(a, b, core), axes=[("A", 1, 23)])
    ring = _mol("C1CCC1")
    with pytest.raises(ValueError, match="outside rings"):
        hybrid_flip_groups(ring, ring, core, *ligand_graph(ring, ring, core), axes=[("A", 1, 2)])
    to_a, to_b, bonds, constraints = ligand_graph(a, a, core)
    with pytest.raises(ValueError, match="constraint"):
        hybrid_flip_groups(a, a, core, to_a, to_b, bonds, constraints | {(1, 2)}, axes=[("A", 1, 2)])
    with pytest.raises(ValueError, match="repeats a hybrid bond"):
        hybrid_flip_groups(a, a, core, to_a, to_b, bonds, constraints, axes=[("A", 1, 2), ("B", 1, 2)])


def test_explicit_axis_on_a_separately_mapped_ring_turns_only_the_chosen_endpoint():
    a, b = _mol("CCc1ccccc1"), _mol("CCc1ccccc1F")
    core = {0: 0, 1: 1}
    to_a, to_b, bonds, constraints = ligand_graph(a, b, core)
    (group,), _ = hybrid_flip_groups(a, b, core, to_a, to_b, bonds, constraints, axes=[("B", 1, 2)])
    assert group.explicit_degrees == 180 and group.pivot == to_b[2]
    assert {to_b[i] for i in range(2, 9)} <= set(group.mobile)
    assert set(group.mobile).isdisjoint(to_a.values())
    with pytest.raises(ValueError, match="rotate the core"):
        hybrid_flip_groups(a, b, core, to_a, to_b, bonds, constraints, axes=[("B", 2, 1)])


def test_explicit_axes_are_part_of_the_sample_conditions(monkeypatch, tmp_path):
    from cufep.rbfe import leg
    from cufep.rbfe.config import RbfeConfig

    mol = _mol("CCCC")
    core = {i: i for i in range(mol.GetNumAtoms())}
    monkeypatch.setattr(leg, "edge_ligands", lambda *_: (mol, mol, core))
    cfg = RbfeConfig.model_validate({"system": {"protein": "p.pdb", "ligands": "l.sdf"},
                                     "sampling": {"terminal_flip": {"axes": [["A", 1, 2]]}}})
    stored = leg.flip_settings(cfg, tmp_path, "solvent")
    assert stored["groups"][0]["degrees"] == 120
    assert leg.flip_settings(RbfeConfig.model_validate(cfg.model_dump(mode="json")), tmp_path, "solvent") == stored
    cfg.sampling.terminal_flip.axes = [("A", 2, 1)]
    assert leg.flip_settings(cfg, tmp_path, "solvent") != stored
    cfg.sampling.terminal_flip.axes = []
    assert leg.flip_settings(cfg, tmp_path, "solvent") is None


def _groups(smiles: str) -> list[tuple[str, int, bool]]:
    """(element of the anchor, heavy atoms beyond the pivot with the pivot, whether the orientations differ)."""
    mol = _mol(smiles)
    return [(mol.GetAtomWithIdx(g["anchor"]).GetSymbol(),
             1 + sum(mol.GetAtomWithIdx(i).GetAtomicNum() > 1 for i in g["mobile"]), g["distinct"])
            for g in terminal_groups(mol)]


@pytest.mark.parametrize("smiles, expected", [
    # a ring on the smaller side of a bond that is in no ring; the two orientations of a phenyl ring are one
    ("O=C(NCC(C)(C)C)c1ccccc1", [("C", 6, False)]),
    ("O=C(NCC(C)(C)C)c1cccc(Cl)c1", [("C", 7, True)]),
    ("O=C(NCCC(C)(C)C)c1c(Cl)cccc1Cl", [("C", 8, False)]),          # 2,6-dichlorophenyl: equivalent ortho atoms
    ("O=C(NCCC(C)(C)C)c1c(Cl)cccc1F", [("C", 8, True)]),
    ("O=C(NCC(C)(C)C)c1cccnc1", [("C", 6, True)]),                  # pyridin-3-yl
    ("O=C(NCCCCC(C)(C)C)c1ccc2ccccc2c1", [("C", 10, True)]),           # a fused ring system is one group
    # the ring is the larger side, or as large as the other: which side is the terminal one is not determined
    ("Cc1ccccc1", []),
    ("c1ccccc1-c1ccccc1", []),
    # the anchor may be an atom of another ring (a biaryl); what lies beyond holds one ring system only
    ("CCCCCCCCC(=O)Nc1ccc(cc1)-c1cccc(F)c1", [("C", 7, True)]),
    # a ring that is not aromatic is not turned
    ("O=C(NCC(C)(C)C)C1CCCCC1", []),
])
def test_terminal_groups_are_aromatic_rings_on_the_smaller_side_of_a_bond_outside_rings(smiles, expected):
    assert _groups(smiles) == expected


def _replaced(mol, atom: int, number: int):
    """``mol`` with one atom of another element (the same atom numbers)."""
    from rdkit import Chem

    out = Chem.RWMol(mol)
    out.GetAtomWithIdx(atom).SetAtomicNum(number)
    out = out.GetMol()
    Chem.SanitizeMol(out)
    return out


def _meta_hydrogen(mol) -> int:
    """A hydrogen in a meta position of the benzoyl ring of N-neopentylbenzamide."""
    from rdkit import Chem

    ipso, ortho, meta = mol.GetSubstructMatch(Chem.MolFromSmarts("[c;$(cC=O)]:c:c"))[:3]
    return next(n.GetIdx() for n in mol.GetAtomWithIdx(meta).GetNeighbors() if n.GetAtomicNum() == 1)


def test_a_hybrid_turns_the_groups_both_ligands_have_and_the_dummies_with_them():
    """The benzoyl ring of N-neopentylbenzamide (A) gets a chlorine in a meta position (B); the hydrogen and the
    chlorine are unique atoms. The ring is a terminal group of both ligands and its two orientations differ in B:
    it is turned, with the unique atoms of both ligands. Whether the unique atoms are numbered as the atoms of a
    System or after the atoms of A changes nothing but the numbers."""
    a = _mol("O=C(NCC(C)(C)C)c1ccccc1")
    h = _meta_hydrogen(a)
    b = _replaced(a, h, 17)
    mapping = {i: i for i in range(a.GetNumAtoms()) if i != h}
    to_a, to_b, bonds, with_hydrogen = ligand_graph(a, b, mapping)
    assert to_b[h] == a.GetNumAtoms() and all(to_b[i] == i for i in mapping)
    groups, record = hybrid_flip_groups(a, b, mapping, to_a, to_b, bonds, with_hydrogen)
    assert len(groups) == 1 and [r["used"] for r in record] == [True]
    group = groups[0]
    from rdkit import Chem

    carbonyl, ipso = a.GetSubstructMatch(Chem.MolFromSmarts("[C;$(C=O)]c"))
    assert (group.anchor, group.pivot) == (carbonyl, ipso)
    assert h in group.mobile and a.GetNumAtoms() in group.mobile              # the dummies of both ligands
    assert len(group.mobile) == 5 + 5 + 1                                       # ring atoms, hydrogens of A, chlorine
    assert record[0]["distinct"] is False and record[0]["found_in"] == "A"      # A alone would not be turned
    # other numbers of the hybrid (those of a System): the same group in them
    shift = {i: i + 100 for i in range(a.GetNumAtoms() + 1)}
    moved, _ = hybrid_flip_groups(a, b, mapping, {i: shift[j] for i, j in to_a.items()},
                                  {i: shift[j] for i, j in to_b.items()},
                                  {(shift[i], shift[j]) for i, j in bonds},
                                  {(shift[i], shift[j]) for i, j in with_hydrogen})
    assert [(g.anchor, g.pivot, g.mobile) for g in moved] == [
        (shift[group.anchor], shift[group.pivot], tuple(shift[i] for i in group.mobile))]


def test_groups_that_are_not_those_of_both_ligands_or_cannot_turn_are_left_with_the_reason():
    from rdkit import Chem

    a = _mol("O=C(NCC(C)(C)C)c1ccccc1")
    h = _meta_hydrogen(a)
    # the same ring in both ligands, phenyl in both: its orientations do not differ
    same = {i: i for i in range(a.GetNumAtoms())}
    groups, record = hybrid_flip_groups(a, a, same, *ligand_graph(a, a, same))
    assert not groups and [r["why_not"] for r in record] == ["the two orientations do not differ in either ligand"]
    # the ring is in B only (it grows from a hydrogen of the amide carbon's neighbour): not turned
    small = _mol("O=CNCC(C)(C)C")
    b = _replaced(a, h, 9)
    match = b.GetSubstructMatch(Chem.MolFromSmarts("O=CNCC(C)(C)C"))
    core = dict(zip(small.GetSubstructMatch(Chem.MolFromSmarts("O=CNCC(C)(C)C")), match))
    groups, record = hybrid_flip_groups(small, b, core, *ligand_graph(small, b, core))
    assert not groups and [r["why_not"] for r in record] == ["the ring or the anchor is in one ligand only"]
    # a constraint of the System that holds an atom of the group to one that does not turn
    b = _replaced(a, h, 17)
    mapping = {i: i for i in range(a.GetNumAtoms()) if i != h}
    to_a, to_b, bonds, with_hydrogen = ligand_graph(a, b, mapping)
    carbonyl, ipso, ortho = a.GetSubstructMatch(Chem.MolFromSmarts("[C;$(C=O)]cc"))
    groups, record = hybrid_flip_groups(a, b, mapping, to_a, to_b, bonds, {*with_hydrogen, (ipso, ortho)})
    assert not groups
    assert [r["why_not"] for r in record] == ["a constraint joins an atom that turns to one that does not"]
    # the atoms beyond the pivot reach the anchor in the hybrid (a ring closed by atoms of B alone)
    groups, record = hybrid_flip_groups(a, b, mapping, to_a, to_b, {*bonds, (a.GetNumAtoms(), carbonyl)}, with_hydrogen)
    assert not groups
    assert [r["why_not"] for r in record] == ["the atoms beyond the pivot reach the anchor in the hybrid"]


# ----------------------------------------------------------------------------------------------- the move
GROUP = FlipGroup(anchor=0, pivot=1, mobile=(2, 3))


def _positions() -> np.ndarray:
    # anchor, pivot on the x axis; two atoms beyond the pivot, off the axis
    return np.array([[1.0, 1.0, 1.0], [1.15, 1.0, 1.0], [1.22, 1.12, 1.0], [1.22, 1.12, 1.1]])


def test_half_a_turn_twice_is_the_configuration_and_distances_within_the_group_stay():
    box = 3.0 * np.eye(3)
    x = _positions()
    y, rotation = half_turn(x, box, GROUP)
    assert np.allclose(rotation @ rotation, np.eye(3)) and np.isclose(np.linalg.det(rotation), 1.0)
    assert np.allclose(y[[0, 1]], x[[0, 1]])                                      # the axis does not move
    assert np.allclose(y[2], [1.22, 0.88, 1.0]) and np.allclose(y[3], [1.22, 0.88, 0.9])
    for i, j in ((1, 2), (2, 3), (0, 3)):                                         # to the axis and within the group
        assert np.isclose(np.linalg.norm(y[i] - y[j]), np.linalg.norm(x[i] - x[j]))
    assert np.allclose(half_turn(y, box, GROUP)[0], x)
    # a ligand that lies across the edge of the cell is whole in the coordinates of the Context and is turned where
    # it is: the same molecule moved by a cell vector gives the same turn moved by it, in whatever cell
    moved = x - box[1] + 0.5 * box[2]
    for cell in (box, 0.2 * box):
        assert np.allclose(half_turn(moved, cell, GROUP)[0], y - box[1] + 0.5 * box[2])


def test_a_flip_of_a_long_group_keeps_its_constraints_and_is_undone_by_the_same_move():
    """The two reviews of PR #28 (P2). The turn took every atom by its nearest image to the pivot, which is not the
    coordinate OpenMM computes a constraint from. In a cubic cell of 3 nm, with the pivot at the origin and the axis
    along x, the hydrogen of a constrained C-H at x = 1.45 and 1.55 nm (y and z alike) was put at x = -1.45: the
    distance OpenMM constrains went from 0.10 to 2.90 nm, a check by nearest images took the move for brought back,
    and with the constraint alone (no change of the energy) it was accepted. And with the axis at 22.5 degrees in
    the xy plane an atom at (1.2, 1.2, 0) nm went to (1.6971, 0, 0) and from there, by its image, to
    (-0.9213, -0.9213, 0). The turn is made in the coordinates as they are: it keeps the constrained distance,
    made twice it gives the configuration it started from, and the mover accepts it and leaves the constraint what
    it was."""
    import openmm as mm
    import openmm.unit as u

    from cufep.sampling.terminal_flip import proposed

    box = 3.0 * np.eye(3)
    # the constrained pair of the second review: C (2) and H (3) of the group, on both sides of half the cell
    constrained = np.array([[-0.15, 0.0, 0.0], [0.0, 0.0, 0.0], [1.45, 0.3, 0.0], [1.55, 0.3, 0.0]])
    turned, _rotation, second = proposed(constrained, box, GROUP)
    assert second is None and np.allclose(turned[[2, 3]], [[1.45, -0.3, 0.0], [1.55, -0.3, 0.0]])
    assert np.linalg.norm(turned[3] - turned[2]) == pytest.approx(0.10, abs=1e-12)
    assert np.allclose(proposed(turned, box, GROUP)[0], constrained, atol=1e-12)
    system = mm.System()
    for _ in range(4):
        system.addParticle(12.0)
    system.setDefaultPeriodicBoxVectors(mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3))
    system.addConstraint(2, 3, 0.10)                              # nothing else: the move changes no energy
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(constrained)
    move = FlipMover(FlipSpec(groups=[GROUP], temperature_K=300.0, interval_ps=1.0), context, seed=1).attempt()
    assert move["accepted"] and move["log_r"] == pytest.approx(0.0, abs=1e-9)
    after = context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    assert np.linalg.norm(after[3] - after[2]) == pytest.approx(0.10, abs=1e-6)       # the distance OpenMM constrains
    assert np.allclose(after, turned, atol=1e-6)
    # the atom of the first review, more than half a cell from the pivot after the turn: undone by the same move
    angle = np.radians(22.5)
    axis = np.array([np.cos(angle), np.sin(angle), 0.0])
    long_group = np.array([-0.15 * axis, [0.0, 0.0, 0.0], [1.2, 1.2, 0.0], [1.2, 1.2, 0.1]])
    first = proposed(long_group, box, GROUP)[0]
    assert np.allclose(first[2], [1.6971, 0.0, 0.0], atol=1e-4)
    assert np.allclose(proposed(first, box, GROUP)[0], long_group, atol=1e-12)


def _context(k_kj_per_nm: float, constraint: bool = False):
    """Four particles on the Reference platform; the potential energy is ``k`` times the y of atom 2, so the two
    orientations of the group differ in energy by 2 k times its distance from the axis."""
    import openmm as mm

    system = mm.System()
    for _ in range(4):
        system.addParticle(12.0)
    system.setDefaultPeriodicBoxVectors(mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3))
    force = mm.CustomExternalForce("k*y")
    force.addGlobalParameter("k", k_kj_per_nm)
    force.addParticle(2, [])
    system.addForce(force)
    if constraint:
        system.addConstraint(2, 3, 0.1)
    context = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    context.setPositions(_positions())
    return context


@pytest.mark.parametrize("degrees", [60, 120])
def test_signed_moves_sample_both_directions_and_turn_pivot_velocity(degrees):
    import openmm.unit as u

    group = FlipGroup(0, 1, (1, 2, 3), explicit_degrees=degrees)
    context = _context(1000.0, constraint=True)
    mover = FlipMover(FlipSpec([group], 300.0, 1.0), context, seed=7)
    v = np.array([[0.1, 0.2, 0.3], [0.5, -0.4, 0.3], [0.5, -0.4, 0.3], [0.5, -0.4, 0.3]])
    signs = set()
    for _ in range(16):
        context.setPositions(_positions())
        context.setVelocities(v)
        move = mover.attempt()
        assert move["accepted"]
        assert move["log_r"] == pytest.approx(120.0 * (1 - np.cos(np.radians(degrees))) / KT)
        state = context.getState(getPositions=True, getVelocities=True)
        x = state.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        w = state.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
        signs.add(np.sign(x[2, 2] - 1))
        assert np.allclose(w[1], w[2]) and np.allclose(w[0], v[0])
        assert np.linalg.norm(w) == pytest.approx(np.linalg.norm(v))
    assert signs == {-1, 1}


def test_the_flips_alone_keep_the_distribution_of_two_orientations_of_unequal_energy():
    """Moves alone, in a potential in which the two orientations of the group differ by 1 kT: the higher one is
    populated as exp(-1) / (1 + exp(-1)) = 0.269. 6000 moves with a fixed seed on the Reference platform; the
    tolerance is four standard errors of that many moves of this chain (its samples are correlated: 0.012)."""
    import openmm.unit as u

    delta = KT                                                   # U(y = 1.12) - U(y = 0.88) = 0.24 k
    context = _context(delta / 0.24)
    mover = FlipMover(FlipSpec(groups=[GROUP], temperature_K=300.0, interval_ps=1.0), context, seed=7)
    high, accepted, n = 0, 0, 6000
    for _ in range(n):
        accepted += mover.attempt()["accepted"]
        y = context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)[2, 1]
        high += y > 1.0
    expected = np.exp(-1.0) / (1.0 + np.exp(-1.0))
    assert abs(high / n - expected) < 0.048
    # every move down is accepted and the moves up as exp(-1): the accepted fraction is 2 p(high)
    assert abs(accepted / n - 2.0 * expected) < 0.06


def test_an_accepted_flip_turns_the_velocities_with_the_group_and_a_rejected_one_changes_nothing():
    import openmm.unit as u

    def state(context):
        st = context.getState(getPositions=True, getVelocities=True)
        v = st.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
        # the kinetic energy of the velocities as they are stored (the one a leapfrog integrator reports is that
        # of velocities shifted by half a step of the forces)
        return st.getPositions(asNumpy=True).value_in_unit(u.nanometer), v, 0.5 * 12.0 * float((v ** 2).sum())

    velocities = np.array([[0.1, 0.2, 0.3], [0.3, 0.1, 0.2], [0.5, -0.4, 0.3], [0.5, -0.4, 0.3]])
    # downhill: accepted whatever the random number
    context = _context(1000.0, constraint=True)
    context.setVelocities(velocities)
    x, v, kinetic = state(context)
    move = FlipMover(FlipSpec(groups=[GROUP], temperature_K=300.0, interval_ps=1.0), context, seed=1).attempt()
    assert move["accepted"] and move["group"] == 0 and move["log_r"] == pytest.approx(240.0 / KT)
    y, w, kinetic_after = state(context)
    assert np.allclose(y[2], [1.22, 0.88, 1.0]) and np.allclose(y[[0, 1]], x[[0, 1]])
    assert np.allclose(w[[0, 1]], v[[0, 1]]) and np.allclose(w[2], [0.5, 0.4, -0.3])     # a half turn about x
    assert kinetic_after == pytest.approx(kinetic)
    # the constrained pair inside the group: its length, and no velocity along it, as before
    assert np.linalg.norm(y[3] - y[2]) == pytest.approx(0.1) and abs((w[3] - w[2]) @ (y[3] - y[2])) < 1e-12
    # uphill by 96 kT: rejected, and positions and velocities are what they were
    context = _context(-1000.0)
    context.setVelocities(velocities)
    x, v, _ = state(context)
    move = FlipMover(FlipSpec(groups=[GROUP], temperature_K=300.0, interval_ps=1.0), context, seed=1).attempt()
    assert not move["accepted"]
    y, w, _ = state(context)
    assert np.array_equal(y, x) and np.array_equal(w, v)


def test_a_ring_system_that_only_one_ligand_has_is_not_turned_in_either_direction():
    """Review of 3367749. One ligand has a 2-naphthyl group where the other has a 3-chlorophenyl ring; the six atoms
    of the ring on the nitrogen are mapped and the second ring of the naphthyl is unique. The ring system of the
    naphthyl is not in both ligands, so the group is left whichever ligand is A, with one record that says why. The
    first version held only the ligand a group was found in to the rule: it took the group from the phenyl ligand
    and turned the whole naphthyl with it, and its record of the bond said both that it was used and why not."""
    from rdkit import Chem

    naphthyl, phenyl = _mol("O=C(C1CCC(CCCC)CC1)Nc1ccc2ccccc2c1"), _mol("O=C(C1CCC(CCCC)CC1)Nc1cccc(Cl)c1")
    shared = Chem.MolFromSmarts("O=C(C1CCC(CCCC)CC1)Nc1ccccc1")
    mapping = dict(zip(naphthyl.GetSubstructMatch(shared), phenyl.GetSubstructMatch(shared)))
    assert len(mapping) == 19
    for a, b, core in ((naphthyl, phenyl, mapping), (phenyl, naphthyl, {j: i for i, j in mapping.items()})):
        groups, record = hybrid_flip_groups(a, b, core, *ligand_graph(a, b, core))
        assert groups == []
        assert [(r["used"], r["why_not"]) for r in record] == [(False, "the ring or the anchor is in one ligand only")]


# ---- the second move: the substituent opposite the pivot stays (terminal_flip.opposite_substituent_stays) ----
def _opposite(smiles: str):
    """(element of Y, element of X, elements of the atoms beyond X) of the one terminal group of a molecule."""
    mol = _mol(smiles)
    (group,) = terminal_groups(mol)
    if group["opposite"] is None:
        return None
    y, x, beyond = group["opposite"]
    symbol = lambda i: mol.GetAtomWithIdx(i).GetSymbol()                    # noqa: E731
    return symbol(y), symbol(x), sorted(symbol(i) for i in beyond)


@pytest.mark.parametrize("smiles, expected", [
    ("O=C(NCCC(C)(C)C)c1ccc(O)c(Cl)c1", ("C", "O", ["H"])),             # 3-chloro-4-hydroxyphenyl
    ("O=C(NCCC(C)(C)C)c1ccc(OC)cc1", ("C", "O", ["C", "H", "H", "H"])),  # the methyl group of a methoxy group
    ("O=C(NCCC(C)(C)C)c1ccc(N)cc1", ("C", "N", ["H", "H"])),
    ("O=C(NCCC(C)(C)C)c1ccc(Cl)c(F)c1", None),                          # nothing beyond the chlorine
    ("O=C(NCCC(C)(C)C)c1cccc(O)c1", None),                              # the hydroxyl group is beside, not opposite
    ("O=C(NCCC(C)(C)C)c1ccc(O)s1", None),                               # a ring of five atoms has no opposite atom
    ("O=C(NCCCCCCC(C)(C)C)c1ccc2cc(O)ccc2c1", None),                    # opposite the pivot: an atom of two rings
])
def test_the_substituent_opposite_the_pivot_is_one_with_atoms_beyond_its_first_on_a_ring_of_six(smiles, expected):
    assert _opposite(smiles) == expected


#: anchor (0) and pivot (1) on the x axis, a ring atom off the axis (2), the ring atom opposite the pivot (3, Y) and
#: the atom it carries (4, X) close to the axis, and an atom beyond X off their line (5): a hydroxyl hydrogen
SECOND = FlipGroup(anchor=0, pivot=1, mobile=(2, 3, 4, 5), second_axis=(3, 4), second=(4, 5))


def _positions_with_a_substituent() -> np.ndarray:
    return np.array([[1.0, 1.0, 1.0], [1.15, 1.0, 1.0], [1.22, 1.12, 1.0], [1.43, 1.002, 1.0], [1.57, 1.004, 1.001],
                     [1.60, 1.094, 1.011]])


def test_the_second_move_turns_the_ring_and_leaves_the_atoms_beyond_the_substituent_near_their_place():
    """After the half turn of the group the atoms beyond X are turned by half a turn about the line Y-X: the ring
    atom is where the plain move puts it, the atom beyond X close to where it was (the plain move carries it 0.19 nm
    away), every distance two rigid turns keep is kept, and the move done twice is the configuration."""
    from cufep.sampling.terminal_flip import second_turn

    box = 3.0 * np.eye(3)
    x = _positions_with_a_substituent()
    plain, _ = half_turn(x, box, SECOND)
    y, rotation = second_turn(plain, box, SECOND)
    assert np.allclose(rotation @ rotation, np.eye(3)) and np.isclose(np.linalg.det(rotation), 1.0)
    assert np.allclose(y[:5], plain[:5])                                   # X is on the second axis and keeps its place
    assert np.linalg.norm(plain[5] - x[5]) > 0.18 and np.linalg.norm(y[5] - x[5]) < 0.01
    for i, j in ((4, 5), (3, 5), (3, 4), (1, 3), (2, 3)):                   # the bond X-H, the angle at X, the ring
        assert np.isclose(np.linalg.norm(y[i] - y[j]), np.linalg.norm(x[i] - x[j]))
    back = second_turn(half_turn(y, box, SECOND)[0], box, SECOND)[0]
    assert np.allclose(back, x, atol=1e-12)
    # across the edge of the cell: the molecule is whole in the coordinates as they are, and the move of the molecule
    # moved by a cell vector is the move moved by it
    across = x - box[1]
    z = second_turn(half_turn(across, box, SECOND)[0], box, SECOND)[0]
    assert np.allclose(z, y - box[1])


def test_the_second_move_is_accepted_where_the_plain_move_breaks_the_hold_of_the_hydrogen():
    """A potential that holds the atom beyond X where it is (a hydrogen bond) and one that favours the other
    orientation of the ring: the plain move carries the hydrogen away and is rejected, the second move is accepted.
    Its velocities: those of X and of the atom beyond it are turned by both rotations, the kinetic energy is what it
    was, the constrained bond from X keeps its length and no velocity along it, and the move done again gives the
    positions and velocities it started from."""
    import openmm as mm
    import openmm.unit as u

    x0 = _positions_with_a_substituent()
    system = mm.System()
    for _ in range(6):
        system.addParticle(12.0)
    system.setDefaultPeriodicBoxVectors(mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3))
    ring = mm.CustomExternalForce("1000*y")                               # 240 kJ/mol lower with the ring turned
    ring.addParticle(2, [])
    hold = mm.CustomExternalForce("100000*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    for name in ("x0", "y0", "z0"):
        hold.addPerParticleParameter(name)
    hold.addParticle(5, list(x0[5]))
    system.addForce(ring)
    system.addForce(hold)
    system.addConstraint(4, 5, float(np.linalg.norm(x0[5] - x0[4])))

    def context():
        ctx = mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
        ctx.setPositions(x0)
        bond = x0[5] - x0[4]
        across = np.cross(bond, [0.0, 0.0, 1.0])
        v = np.array([[0.1, 0.2, 0.3], [0.3, 0.1, 0.2], [0.5, -0.4, 0.3], [0.2, 0.1, -0.3], [0.4, 0.2, 0.1],
                      [0.4, 0.2, 0.1]])
        v[5] += 3.0 * across / np.linalg.norm(across)                     # no velocity along the constrained bond
        ctx.setVelocities(v)
        return ctx

    def state(ctx):
        st = ctx.getState(getPositions=True, getVelocities=True)
        return (np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer)),
                np.asarray(st.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)))

    plain = FlipGroup(anchor=0, pivot=1, mobile=SECOND.mobile)
    ctx = context()
    move = FlipMover(FlipSpec(groups=[plain], temperature_K=300.0, interval_ps=1.0), ctx, seed=1).attempt()
    assert not move["accepted"] and move["log_r"] < -1000.0              # the hold of the hydrogen is broken
    ctx = context()
    x, v = state(ctx)
    mover = FlipMover(FlipSpec(groups=[SECOND], temperature_K=300.0, interval_ps=1.0), ctx, seed=1)
    move = mover.attempt()
    assert move["accepted"] and move["log_r"] > 80.0
    y, w = state(ctx)
    assert np.allclose(y[2], [1.22, 0.88, 1.0]) and np.linalg.norm(y[5] - x[5]) < 0.01
    assert np.allclose(w[[0, 1]], v[[0, 1]]) and np.allclose(w[2], [0.5, 0.4, -0.3])
    assert float((w ** 2).sum()) == pytest.approx(float((v ** 2).sum()))
    assert np.linalg.norm(y[5] - y[4]) == pytest.approx(np.linalg.norm(x[5] - x[4]))
    assert abs((w[5] - w[4]) @ (y[5] - y[4])) < 1e-12 and abs((v[5] - v[4]) @ (x[5] - x[4])) < 1e-12
    # the record of the group names the second turn, and the rule of the samples is named with it
    assert SECOND.to_dict() == {"anchor": 0, "pivot": 1, "mobile": [2, 3, 4, 5], "second_axis": [3, 4],
                                "second": [4, 5]}
    assert "second" not in plain.to_dict()
    # again: back where it started (uphill now, so the move is made by hand)
    from cufep.sampling.terminal_flip import second_turn

    box = 3.0 * np.eye(3)
    first, r1 = half_turn(y, box, SECOND)
    again, r2 = second_turn(first, box, SECOND)
    w_again = w.copy()
    w_again[list(SECOND.mobile)] = w_again[list(SECOND.mobile)] @ r1.T
    w_again[list(SECOND.second)] = w_again[list(SECOND.second)] @ r2.T
    assert np.allclose(again, x, atol=1e-9) and np.allclose(w_again, v, atol=1e-9)


def test_a_hybrid_gets_the_second_move_for_a_hydroxyl_group_opposite_the_pivot_only_when_asked():
    """4-hydroxybenzamide (A) gets a chlorine beside the hydroxyl group (B), as the A2A ligands 4f and 4e: the ring
    is turned as before, and with ``opposite_substituent_stays`` the group is in the list a second time, with the
    oxygen and its hydrogen turned back about the bond that carries the oxygen. A ring without such a substituent
    has the one move, and the record says why."""
    from rdkit import Chem

    from cufep.sampling.terminal_flip import FLIP_RULE, FLIP_RULE_STAYS, rule_of

    a = _mol("O=C(NCCC(C)(C)C)c1ccc(O)cc1")
    h = _meta_hydrogen(a)
    b = _replaced(a, h, 17)
    mapping = {i: i for i in range(a.GetNumAtoms()) if i != h}
    to_a, to_b, bonds, with_hydrogen = ligand_graph(a, b, mapping)
    before, _ = hybrid_flip_groups(a, b, mapping, to_a, to_b, bonds, with_hydrogen)
    groups, record = hybrid_flip_groups(a, b, mapping, to_a, to_b, bonds, with_hydrogen, True)
    assert len(before) == 1 and groups[0] == before[0] and not before[0].second and rule_of(before) == FLIP_RULE
    assert len(groups) == 2 and rule_of(groups) == FLIP_RULE_STAYS
    second = groups[1]
    para, oxygen, hydrogen = a.GetSubstructMatch(Chem.MolFromSmarts("c[OX2][H]"))
    assert (second.anchor, second.pivot, second.mobile) == (before[0].anchor, before[0].pivot, before[0].mobile)
    assert second.second_axis == (para, oxygen) and second.second == tuple(sorted((oxygen, hydrogen)))
    assert record[0]["opposite_substituent_stays"] is True and "why_no_second_move" not in record[0]
    # with every bond constrained the oxygen is held to the ring: the group keeps its one move
    held, record = hybrid_flip_groups(a, b, mapping, to_a, to_b, bonds, with_hydrogen | {(para, oxygen)}, True)
    assert held == before and "constraint" in record[0]["why_no_second_move"]
    # a ring with nothing opposite the pivot that has atoms beyond its first
    a = _mol("O=C(NCCC(C)(C)C)c1ccccc1")
    h = _meta_hydrogen(a)
    b = _replaced(a, h, 17)
    mapping = {i: i for i in range(a.GetNumAtoms()) if i != h}
    to_a, to_b, bonds, with_hydrogen = ligand_graph(a, b, mapping)
    groups, record = hybrid_flip_groups(a, b, mapping, to_a, to_b, bonds, with_hydrogen, True)
    assert len(groups) == 1 and not groups[0].second and rule_of(groups) == FLIP_RULE
    assert record[0]["opposite_substituent_stays"] is False and "no substituent" in record[0]["why_no_second_move"]
