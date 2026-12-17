"""The restraint on the conformation of the receptor about the binding site (issue #34, work 4)."""
import json

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import pytest
from conftest import potential, reference_context

from cufep.alchemy.receptor_restraint import (
    LAMBDA_RECEPTOR,
    ReceptorRestraint,
    chi_angles,
    region_residues,
    restraint_from_frames,
)
from cufep.alchemy.restraints import R_GAS, RestraintError

BOX = np.eye(3) * 5.0
#: the side-chain atoms after CA of the residues of the chain, in the order they are placed
SIDE_CHAINS = {"ALA": ("CB",), "PHE": ("CB", "CG", "CD1"), "VAL": ("CB", "CG1"), "LYS": ("CB", "CG", "CD", "CE", "NZ"),
               "ASP": ("CB", "CG", "OD1"), "GLY": (), "SER": ("CB", "OG"), "HIE": ("CB", "CG", "ND1")}
CHAIN = ("ALA", "PHE", "VAL", "LYS", "ASP", "GLY", "SER", "HIE")


def _complex(seed: int = 0):
    """Two chains of four residues each along x, their side chains towards +y, and a ligand of four carbons and
    a hydrogen over the residues 1 to 4 (PHE, VAL, LYS, ASP): ``(topology, positions, ligand, protein)``. The
    hydrogen of the ligand lies over residue 6 and counts for nothing."""
    rng = np.random.default_rng(seed)
    top, pos = app.Topology(), []
    chains = [top.addChain("A"), top.addChain("B")]
    for i, name in enumerate(CHAIN):
        residue = top.addResidue(name, chains[i // 4], id=str(100 + i))
        x = 0.38 * i
        top.addAtom("N", app.element.nitrogen, residue)
        pos.append([x, 0.0, 0.0])
        top.addAtom("CA", app.element.carbon, residue)
        pos.append([x + 0.1, 0.1, 0.0])
        for k, atom in enumerate(SIDE_CHAINS[name], start=1):
            top.addAtom(atom, app.element.get_by_symbol(atom[0]), residue)
            pos.append([x + 0.1, 0.1 + 0.15 * k, 0.0])
    n_protein = len(pos)
    residue = top.addResidue("LIG", top.addChain("L"))
    for k in range(4):
        top.addAtom(f"C{k}", app.element.carbon, residue)
        pos.append([1.0 + 0.15 * k, 0.5, 0.0])
    top.addAtom("H1", app.element.hydrogen, residue)
    pos.append([2.4, 0.3, 0.0])
    pos = np.array(pos) + rng.normal(scale=0.03, size=(len(pos), 3)) + 1.0
    return top, pos, list(range(n_protein, len(pos))), list(range(n_protein))


def _system(n: int, force) -> mm.System:
    system = mm.System()
    for _ in range(n):
        system.addParticle(12.0)
    system.setDefaultPeriodicBoxVectors(*[mm.Vec3(*row) for row in BOX])
    system.addForce(force)
    return system


def _frames(pos, n: int, scale: float, seed: int = 1) -> np.ndarray:
    return pos[None] + np.random.default_rng(seed).normal(scale=scale, size=(n, *pos.shape))


def _restraint(pos, top, ligand, protein, n: int = 40, scale: float = 0.02, **settings):
    frames = _frames(pos, n, scale)
    return restraint_from_frames(top, pos, ligand, protein, frames, np.arange(len(pos)), BOX[None], 298.15, **settings)


def test_the_region_is_of_the_residues_at_the_ligand_and_of_atoms_of_the_receptor_alone():
    top, pos, ligand, protein = _complex()
    residues = region_residues(top, pos, ligand, protein, 0.6)
    assert [r.name for r in residues] == ["PHE", "VAL", "LYS", "ASP"]
    # a wider region takes the glycine too, which has a C-alpha atom and no side-chain angle
    assert [r.name for r in region_residues(top, pos, ligand, protein, 0.75)][-1] == "GLY"
    by_name = {r.name: r for r in top.residues()}
    assert [(name, period) for _atoms, period, name in chi_angles(by_name["LYS"])] == \
        [("chi1", 1), ("chi2", 1), ("chi3", 1), ("chi4", 1)]
    assert [(name, period) for _atoms, period, name in chi_angles(by_name["PHE"])] == [("chi1", 1), ("chi2", 2)]
    assert [(name, period) for _atoms, period, name in chi_angles(by_name["ASP"])] == [("chi1", 1), ("chi2", 2)]
    assert len(chi_angles(by_name["HIE"])) == 2 and chi_angles(by_name["ALA"]) == [] == chi_angles(by_name["GLY"])
    restraint, record = _restraint(pos, top, ligand, protein)
    assert record["residues"] == ["PHE101", "VAL102", "LYS103", "ASP104"]
    assert record["c_alpha_pairs"] == len(restraint.pairs) == 6 and len(restraint.torsions) == 9
    assert sum(restraint.periods) == 11 and "PHE101:chi2 (period pi)" in record["side_chain_angles"]
    assert set(restraint.atoms) <= set(protein)
    assert json.loads(json.dumps(record)) == record
    again = ReceptorRestraint.from_dict(json.loads(json.dumps(restraint.to_dict())))
    assert again == restraint
    # a region without a feature is no restraint
    with pytest.raises(RestraintError, match="the region has no feature"):
        _restraint(pos, top, ligand, protein, cutoff_nm=0.05)
    with pytest.raises(RestraintError, match="at least two frames"):
        restraint_from_frames(top, pos, ligand, protein, pos[None], np.arange(len(pos)), BOX[None], 298.15)


def test_the_reference_is_the_medoid_and_the_boundary_and_the_spring_are_of_the_distances_from_it():
    """Against the rule as issue #34 writes it, computed here frame by frame."""
    top, pos, ligand, protein = _complex()
    frames = _frames(pos, 30, 0.03, seed=4)
    frames[20:] += np.random.default_rng(5).normal(scale=0.08, size=frames[20:].shape)     # a second population
    restraint, record = restraint_from_frames(top, pos, ligand, protein, frames, np.arange(len(pos)), BOX[None],
                                              298.15)
    d, a = restraint.features(frames, BOX[None])
    m = np.array(restraint.periods)

    def distance(f: int, g: int) -> float:
        of_pairs = np.mean(((d[f] - d[g]) / 0.1) ** 2)
        of_angles = np.mean((np.sin(m * a[f]) - np.sin(m * a[g])) ** 2 + (np.cos(m * a[f]) - np.cos(m * a[g])) ** 2)
        return float(np.sqrt((of_pairs + of_angles) / 2.0))

    sums = [sum(distance(f, g) for g in range(30)) for f in range(30)]
    chosen = int(np.argmin(sums))
    assert record["reference_frame"] == chosen and chosen < 20
    q = np.array([distance(f, chosen) for f in range(30)])
    assert restraint.q(frames, BOX[None]) == pytest.approx(q, abs=1e-9)
    assert restraint.boundary == pytest.approx(np.percentile(q, 90.0)) == record["boundary"]
    assert np.var(q) > 0.01 and restraint.k == pytest.approx(R_GAS * 298.15 / np.var(q))
    assert restraint.distances == pytest.approx(d[chosen]) and restraint.angles == pytest.approx(a[chosen])
    # frames that hardly differ: the variance of Q is below its floor, and the spring is RT / 0.01
    tight, record = _restraint(pos, top, ligand, protein, scale=0.002)
    assert record["q"]["variance"] < 0.01 and tight.k == pytest.approx(R_GAS * 298.15 / 0.01)
    # the settings of the rule
    other, record = _restraint(pos, top, ligand, protein, boundary_percentile=50.0, variance_floor=1.0e-6,
                               scale_nm=0.2)
    q = other.q(_frames(pos, 40, 0.02), BOX[None])
    assert other.boundary == pytest.approx(np.percentile(q, 50.0)) and other.k == pytest.approx(
        R_GAS * 298.15 / np.var(q)) and other.scale_nm == 0.2
    # the frames may hold only some atoms of the System, in another order
    order = np.random.default_rng(2).permutation(len(pos))
    shuffled, _record = restraint_from_frames(top, pos, ligand, protein, frames[:, order], order, BOX[None], 298.15)
    assert shuffled.boundary == pytest.approx(restraint.boundary) and shuffled.pairs == restraint.pairs
    with pytest.raises(RestraintError, match="hold no positions of the atoms"):
        restraint_from_frames(top, pos, ligand, protein, frames[:, ligand], ligand, BOX[None], 298.15)


def test_the_force_is_the_restraint_of_the_positions_flat_inside_the_boundary_and_scaled_by_eta():
    top, pos, ligand, protein = _complex()
    restraint, _record = _restraint(pos, top, ligand, protein)
    system = _system(len(pos), restraint.create_force())
    reference = _frames(pos, 40, 0.02)[_record["reference_frame"]]
    # at the reference itself Q is 0: no energy, and a force of zero that is a number
    ctx = reference_context(system, reference, BOX)
    forces = ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
    assert potential(ctx) == 0.0 and np.all(forces == 0.0)
    rng = np.random.default_rng(8)
    outside = 0
    for scale in (0.01, 0.03, 0.06, 0.1, 0.2):
        moved = reference + rng.normal(scale=scale, size=reference.shape)
        q = float(restraint.q(moved, BOX)[0])
        w = float(restraint.energy(moved, BOX)[0])
        assert w == pytest.approx(0.5 * restraint.k * max(0.0, q - restraint.boundary) ** 2)
        ctx.setPositions(moved)
        assert potential(ctx) == pytest.approx(w, rel=1e-6, abs=1e-9)
        forces = ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        if q < restraint.boundary:
            assert w == 0.0 and np.all(forces == 0.0)                # the flat bottom
            continue
        outside += 1
        for eta in (0.0, 0.3, 1.0):
            ctx.setParameter(LAMBDA_RECEPTOR, eta)
            assert potential(ctx) == pytest.approx(eta * w, rel=1e-6, abs=1e-9)
        # the force is minus the gradient of the energy (central differences on three atoms of the region)
        for atom in restraint.atoms[:3]:
            for axis in range(3):
                step = np.zeros_like(moved)
                step[atom, axis] = 1.0e-5
                slope = (restraint.energy(moved + step, BOX)[0] - restraint.energy(moved - step, BOX)[0]) / 2.0e-5
                assert forces[atom, axis] == pytest.approx(-slope, rel=1e-3, abs=1e-3)
        # no force on an atom outside the region, the ligand among them
        assert np.all(forces[[i for i in range(len(pos)) if i not in restraint.atoms]] == 0.0)
    assert outside >= 2
    assert restraint.create_force(group=8).getForceGroup() == 8 and restraint.create_force().getForceGroup() == 0


def test_a_chain_a_cell_away_and_a_flipped_ring_are_the_same_conformation():
    top, pos, ligand, protein = _complex()
    restraint, record = _restraint(pos, top, ligand, protein)
    moved = _frames(pos, 40, 0.02)[record["reference_frame"]] + np.random.default_rng(3).normal(
        scale=0.08, size=pos.shape)
    w = float(restraint.energy(moved, BOX)[0])
    assert w > 0.0
    ctx = reference_context(_system(len(pos), restraint.create_force()), moved, BOX)
    # the second chain (the residues 4 to 7) written a cell away: the distances between C-alpha atoms of the two
    # chains are between the nearest images
    atoms = list(top.atoms())
    away = moved.copy()
    away[[a.index for a in atoms if a.residue.chain.id == "B"]] += BOX[0] - BOX[2]
    assert float(restraint.energy(away, BOX)[0]) == pytest.approx(w, rel=1e-9)
    ctx.setPositions(away)
    assert potential(ctx) == pytest.approx(w, rel=1e-6)

    def turned(x, residue_name: str, about: tuple[str, str], atom: str, angle: float):
        """``atom`` of a residue turned about the bond ``about`` of its side chain."""
        index = {a.name: a.index for a in atoms if a.residue.name == residue_name}
        origin, axis = x[index[about[1]]], x[index[about[1]]] - x[index[about[0]]]
        axis = axis / np.linalg.norm(axis)
        v = x[index[atom]] - origin
        out = x.copy()
        out[index[atom]] = origin + v * np.cos(angle) + np.cross(axis, v) * np.sin(angle) \
            + axis * (axis @ v) * (1.0 - np.cos(angle))
        return out

    # half a turn of the ring of PHE about CB-CG (chi2): the same conformation; of chi2 of LYS: another one
    q = float(restraint.q(moved, BOX)[0])
    assert float(restraint.q(turned(moved, "PHE", ("CB", "CG"), "CD1", np.pi), BOX)[0]) == pytest.approx(q, abs=1e-9)
    quarter = turned(moved, "PHE", ("CB", "CG"), "CD1", np.pi / 2)
    assert float(restraint.q(quarter, BOX)[0]) != pytest.approx(q, abs=1e-3)
    assert float(restraint.q(turned(moved, "LYS", ("CB", "CG"), "CD", np.pi), BOX)[0]) != pytest.approx(q, abs=1e-3)
    ctx.setPositions(turned(moved, "PHE", ("CB", "CG"), "CD1", np.pi))
    assert potential(ctx) == pytest.approx(w, rel=1e-6)
    # the same restraint on the atoms as another system numbers them
    shift = {i: i + 7 for i in protein}
    other = restraint.in_system(shift)
    padded = np.concatenate([np.zeros((7, 3)), moved])
    assert float(other.energy(padded, BOX)[0]) == pytest.approx(w, rel=1e-12)
    with pytest.raises(RestraintError, match="is not in the other system"):
        restraint.in_system({i: i for i in protein[:5]})
