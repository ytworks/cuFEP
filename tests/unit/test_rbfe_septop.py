"""Separated-topology ring opening, macrocyclization and standard-state terms on stock OpenMM."""
from __future__ import annotations

import math

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest
from conftest import potential, reference_context
from test_rbfe_hybrid import _valence_of
from test_rbfe_run import _config, _protein

pytestmark = pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields")


def _ring(tmp_path, monkeypatch, size=5, closing=False):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.prep import edge_name, prepare_edge
    from cufep.rbfe.run import edges_of, ligands_of, mapped_edges

    cfg = _config(tmp_path, tmp_path / "run", "fixed")
    cfg.sampling.gcmc.enabled = False
    cfg.alchemy.topology = "septop"
    cfg.alchemy.septop_multiplicity = {"ring": 2}
    cfg = RbfeConfig.model_validate(cfg.model_dump())
    compounds = [("ring", "C1" + "C" * (size - 1) + "1"), ("chain", "C" * size)]
    with Chem.SDWriter(str(cfg.system.ligands)) as writer:
        for name, smiles in (reversed(compounds) if closing else compounds):
            mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
            mol.SetProp("_Name", name)
            assert AllChem.EmbedMolecule(mol, randomSeed=11) == 0
            for i, p in enumerate(mol.GetConformer().GetPositions() + [16, 14, 16]):
                mol.GetConformer().SetAtomPosition(i, p.tolist())
            writer.write(mol)
    monkeypatch.setattr("cufep.prep.ligand.assign_partial_charges",
                        lambda lig, *args, **kwargs: lig.offmol.assign_partial_charges("gasteiger"))
    ligands = ligands_of(cfg)
    edges, _ = edges_of(cfg, ligands)
    row, = mapped_edges(cfg, ligands, edges)
    assert row["mapped"] == 0 and row["lomap_score"] is None
    edge = cfg.output.dir / "edges" / edge_name(*edges[0])
    prepare_edge(cfg, *ligands, _protein(), edge, "cube")
    return cfg, edge, ligands


def _isolated(system, ligand, pos, box):
    """The ghost is the isolated force-field molecule including 1-4 terms."""
    nb, = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    xyz = pos[ligand]
    molecule, electrostatics = mm.System(), mm.NonbondedForce()
    to_local = {a: i for i, a in enumerate(ligand)}
    for a in ligand:
        molecule.addParticle(system.getParticleMass(a))
        electrostatics.addParticle(*nb.getParticleParameters(a))
    for i in range(nb.getNumExceptions()):
        a, b, *args = nb.getExceptionParameters(i)
        if a in to_local and b in to_local:
            electrostatics.addException(to_local[a], to_local[b], *args)
    molecule.addForce(electrostatics)
    return _valence_of(system, ligand, pos, box) + potential(reference_context(molecule, xyz, box))


def test_ring_opening_has_the_physical_endpoints_and_one_standard_state_correction(tmp_path, monkeypatch):
    from cufep.alchemy.restraints import R_GAS, BoreschRestraint
    from cufep.rbfe.leg import build_leg
    from cufep.rbfe.prep import load_end_states
    from cufep.rbfe.states import HybridState
    from cufep.sampling.states import set_state
    from cufep.workflow import WATER_CLASH_NM

    cfg, edge, _ = _ring(tmp_path, monkeypatch)
    temperature = cfg.thermodynamics.temperature_K

    def forces(context, indices):
        values = context.getState(getForces=True).getForces(asNumpy=True)
        return values.value_in_unit(unit.kilojoule_per_mole / unit.nanometer)[list(indices)]

    for leg in ("complex", "solvent"):
        built = build_leg(cfg, edge, leg)
        h, record = built.hybrid, built.septop
        assert not h.core and set(h.atoms_a).isdisjoint(h.atoms_b)
        xyz, box = h.positions.copy(), built.prep["box"]
        atoms = list(built.prep["topology"].atoms())
        oxygens = [a.index for a in atoms if a.residue.name == "HOH" and a.element.symbol == "O"]
        heavy_b = [i for i in h.atoms_b if atoms[i].element.atomic_number > 1]
        assert np.linalg.norm(xyz[oxygens, None] - xyz[heavy_b], axis=-1).min() >= WATER_CLASH_NM
        # Moving both ligands off their reference poses distinguishes which restraint is on.
        xyz[list(h.atoms_a)] += [0.01, 0.02, 0.0]
        xyz[list(h.atoms_b)] += [0.0, 0.0, -0.02]
        ends = load_end_states(edge, leg)
        systems = [mm.XmlSerializer.deserialize(ends[k]["system_xml"]) for k in ("a", "b")]
        for system in (h.system, *systems):
            nb, = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
            nb.setUseDispersionCorrection(False)
        pos = [xyz[:systems[0].getNumParticles()], xyz[[h.b_to_hybrid[i] for i in range(systems[1].getNumParticles())]]]
        if leg == "complex":
            ra, rb = [BoreschRestraint.from_dict(record[f"restraint_{k}"]) for k in ("a", "b")]
            standard = ra.release_free_energy(temperature) - rb.release_free_energy(temperature)
            shift = standard + R_GAS * temperature * math.log(2)
            assert record["offset_kj_mol"] == pytest.approx(shift)
            restraints = [rb.energy(xyz), ra.energy(xyz) + shift]
        else:
            i, j = record["spring_atoms"]
            restraints = [0.5 * record["k_r"] * np.sum((xyz[i] - xyz[j]) ** 2)] * 2
        ctx = reference_context(h.system, xyz, box)
        for x, ghost in ((0, "b"), (1, "a")):
            set_state(ctx, HybridState(x))
            actual = potential(ctx)
            isolated = _isolated(systems[1 - x], ends[ghost]["ligand"], pos[1 - x], box)
            physical = reference_context(systems[x], pos[x], box)
            expected = potential(physical) + isolated + restraints[x]
            assert actual == pytest.approx(expected, abs=2e-3)
            # Only the solvent spring acts on the interacting ligand at either endpoint.
            active = h.atoms_a if x == 0 else h.atoms_b
            expected_forces = forces(physical, ends["a" if x == 0 else "b"]["ligand"])
            if leg == "solvent":
                this, other = record["spring_atoms"][::1 if x == 0 else -1]
                expected_forces[active.index(this)] -= record["k_r"] * (xyz[this] - xyz[other])
            assert forces(ctx, active) == pytest.approx(expected_forces, abs=2e-3)
            del physical
        del ctx


def test_macrocycle_closure_rest2_energies_are_those_of_each_state(tmp_path, monkeypatch):
    from cufep.rbfe.leg import build_leg
    from cufep.rbfe.prep import prepared_edge
    from cufep.rbfe.states import HybridEnergyEvaluator, HybridState
    from cufep.sampling.states import set_state
    from cufep.workflow import WorkflowError

    cfg, edge, ligands = _ring(tmp_path, monkeypatch, 12, closing=True)
    for leg in ("complex", "solvent"):
        built = build_leg(cfg, edge, leg)
        ctx = reference_context(built.hybrid.system, built.hybrid.positions, built.prep["box"])
        states = [HybridState(x, 1 + min(x, 1 - x)) for x in (0., 0.07, 0.21, 0.41, 0.5, 0.72, 0.93, 1.)]
        evaluator = HybridEnergyEvaluator(ctx, states, 298.15, None)
        energies, _ = evaluator.reduced_potentials()
        assert np.isfinite(energies).all()
        for state, energy in zip(states, energies):
            set_state(ctx, state)
            assert energy == pytest.approx(evaluator.beta * potential(ctx), abs=2e-5)
        del evaluator, ctx
    cfg.alchemy.septop_multiplicity = {}
    with pytest.raises(WorkflowError, match="other inputs"):
        prepared_edge(cfg, *ligands, edge, "cube")
    cfg.alchemy.septop_multiplicity = {"ring": 2}
    cfg.alchemy.topology = "hybrid"
    with pytest.raises(WorkflowError, match="other inputs"):
        prepared_edge(cfg, *ligands, edge, "cube")


def test_one_edge_example_and_symmetry_consistency(repo, tmp_path):
    import json

    from test_rbfe_network import _leg_result, _write_legs

    from cufep.rbfe.config import load_rbfe_config
    from cufep.rbfe.run import combine_network, edges_of, ligands_of, mapped_edges
    from cufep.workflow import WorkflowError

    cfg = load_rbfe_config(repo / "examples/rbfe_tyk2/one_edge_septop.yaml")
    cfg.alchemy.septop_multiplicity = {"ejm_49": 2}
    ligands = ligands_of(cfg)
    edges, _ = edges_of(cfg, ligands)
    assert len(ligands) == 2 and edges == [("ejm_31", "ejm_46")]
    assert mapped_edges(cfg, ligands, edges)[0]["mapped"] == 0
    cfg.alchemy.septop_multiplicity = {"typo": 2}
    with pytest.raises(WorkflowError, match="unknown ligands"):
        ligands_of(cfg)
    for a, b, n in [("a", "b", [1, 2]), ("b", "c", [1, 1])]:
        _write_legs(tmp_path, f"{a}~{b}", 0, _leg_result(-8), _leg_result(-9))
        prep = tmp_path / "edges" / f"{a}~{b}" / "prep"
        prep.mkdir()
        made = {"ligand_a": a, "ligand_b": b, "septop": {"multiplicity": n}}
        (prep / "prep.json").write_text(json.dumps({"made_from": made}))
    summary = combine_network(tmp_path, ["a", "b", "c"], [("a", "b"), ("b", "c")], 1, {})
    assert summary["dg"] is None and any("multiplicities" in text for text in summary["inconsistent_edges"])


def test_charge_transfer_with_two_alchemical_ions_matches_every_state(tmp_path, monkeypatch):
    from test_rbfe_charge import _charged_pair

    from cufep.rbfe.charge import charge_record
    from cufep.rbfe.leg import build_leg
    from cufep.rbfe.prep import prepare_edge
    from cufep.rbfe.states import HybridEnergyEvaluator, HybridState
    from cufep.sampling.states import set_state

    cfg = _config(tmp_path, tmp_path / "run", "fixed")
    cfg.sampling.gcmc.enabled = False
    cfg.alchemy.topology = "septop"
    cfg.alchemy.charge_change = "water_to_ion"
    cfg.solvation.padding_solvent_nm = 1.0
    ligands = _charged_pair(tmp_path, monkeypatch, "[NH3+]c1ccccc1")
    edge = tmp_path / "edge"
    prepare_edge(cfg, *ligands, _protein(), edge, "cube")
    for leg in ("complex", "solvent"):
        built = build_leg(cfg, edge, leg)
        ctx = reference_context(built.hybrid.system, built.hybrid.positions, built.prep["box"])
        states = [HybridState(x, 1 + min(x, 1 - x)) for x in (0., 0.31, 0.45, 0.50, 0.58, 0.8, 1.)]
        records = charge_record(built.hybrid.system, states)
        evaluator = HybridEnergyEvaluator(ctx, states, 298.15, None)
        energies, _ = evaluator.reduced_potentials()
        for state, row, energy in zip(states, records, energies):
            set_state(ctx, state)
            assert row["total_charge_e"] == pytest.approx(0.0, abs=1e-8)
            assert energy == pytest.approx(evaluator.beta * potential(ctx), abs=2e-5)
        del evaluator, ctx


def test_lipid_check_uses_periodic_box_and_only_the_selected_lipid_atoms():
    from cufep.rbfe.prep import check_septop_lipids
    from cufep.workflow import WorkflowError

    box = 3 * np.eye(3)
    xyz = np.array([[2.9, 1., 1.], [0.3, 1., 1.]])
    heavy_b = np.array([[0.1, 1., 1.]])
    with pytest.raises(WorkflowError, match="lipid"):
        check_septop_lipids(heavy_b, xyz[:1], box, "test")
    check_septop_lipids(heavy_b, xyz[1:] + [0.2, 0., 0.], box, "test")
    check_septop_lipids(heavy_b, xyz[:0], box, "test")
