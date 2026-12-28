"""Charged relative transformations with stock OpenMM."""
from __future__ import annotations

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest
from conftest import potential, reference_context
from test_rbfe_run import _config, _protein

pytestmark = pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields", "kartograf", "lomap")


def _charged_pair(tmp_path, monkeypatch, second):
    from rdkit import Chem
    from rdkit.Chem import AllChem, rdMolAlign

    from cufep.prep.ligand import load_ligands

    mols = [Chem.AddHs(Chem.MolFromSmiles(s)) for s in ("[O-]c1ccccc1", second)]
    with Chem.SDWriter(str(tmp_path / "ligands.sdf")) as writer:
        for name, mol in zip(("A", "B"), mols):
            mol.SetProp("_Name", name)
            AllChem.EmbedMolecule(mol, randomSeed=11)
            if name == "A":
                for i, p in enumerate(mol.GetConformer().GetPositions() + [16, 14, 16]):
                    mol.GetConformer().SetAtomPosition(i, p.tolist())
            else:
                rdMolAlign.AlignMol(mol, mols[0], atomMap=[(i, i) for i in range(7)])
            writer.write(mol)
    monkeypatch.setattr("cufep.prep.ligand.assign_partial_charges",
                        lambda lig, *args, **kwargs: lig.offmol.assign_partial_charges("gasteiger"))
    return load_ligands(tmp_path / "ligands.sdf")


@pytest.mark.parametrize("second,reverse", [("[O-]c1ccccc1F", False), ("Oc1ccccc1", False), ("Oc1ccccc1", True),
                                             ("[NH3+]c1ccccc1", False), ("[NH3+]c1ccccc1", True)])
def test_both_legs_of_an_anion_have_neutral_endpoints(tmp_path, monkeypatch, second, reverse):
    from cufep.rbfe.charge import charge_record
    from cufep.rbfe.leg import build_leg
    from cufep.rbfe.prep import prepare_edge
    from cufep.rbfe.states import HybridEnergyEvaluator, HybridState
    from cufep.sampling.states import set_state

    cfg = _config(tmp_path, tmp_path / "out", "fixed")
    cfg.solvation.padding_solvent_nm = 1.0
    a, b = _charged_pair(tmp_path, monkeypatch, second)
    if reverse:
        a, b = b, a
        cfg.sampling.rest2.region = "ligand"
    delta = b.formal_charge - a.formal_charge
    cfg.sampling.gcmc.enabled = False
    if delta:
        cfg.alchemy.charge_change = "water_to_ion"
    if abs(delta) == 2:
        cfg.alchemy.dummy_bonded_terms = "all"       # lets us subtract the exact dummy valence energy below
    edge = tmp_path / "edge"
    info = prepare_edge(cfg, a, b, _protein(), edge, "cube")
    for leg in ("complex", "solvent"):
        waters = info["legs"][leg].get("alchemical_waters", [])
        assert len(waters) == abs(delta)
        built = build_leg(cfg, edge, leg)
        ctx = reference_context(built.hybrid.system, built.prep["positions"], built.prep["box"])
        nb, = [f for f in built.hybrid.system.getForces() if isinstance(f, mm.NonbondedForce)]
        base = np.array([nb.getParticleParameters(i)[0].value_in_unit(u.elementary_charge)
                         for i in range(nb.getNumParticles())])
        states = [HybridState(0), HybridState(0.17, 1.2), HybridState(0.5, 1.5), HybridState(0.79, 1.25),
                  HybridState(1)]
        records = charge_record(built.hybrid.system, states)
        evaluator = HybridEnergyEvaluator(ctx, states, 298.15, None)
        fast, _ = evaluator.reduced_potentials()
        for state, row, value in zip(states, records, fast):
            x = state.lambda_hybrid
            set_state(ctx, state)
            q = base.copy()
            for i in range(nb.getNumParticleParameterOffsets()):
                param, atom, dq, _, _ = nb.getParticleParameterOffset(i)
                q[atom] += dq * ctx.getParameter(param)
            assert np.isfinite(value)
            assert value == pytest.approx(evaluator.beta * potential(ctx), abs=2e-5)
            assert row["total_charge_e"] == pytest.approx(q.sum(), abs=1e-8)
            if delta or x in (0, 1):
                assert q.sum() == pytest.approx(0.0, abs=1e-8)
            if x in (0, 1):
                assert q[built.prep["ligand"]].sum() == pytest.approx(a.formal_charge + x * delta)
                if x:
                    for water in waters:
                        assert q[water] == pytest.approx([-np.sign(delta), 0.0, 0.0], abs=1e-8)
        del evaluator, ctx
        if abs(delta) == 2 and leg == "solvent":
            _check_ion_endpoints(edge, built, waters)


def _check_ion_endpoints(edge, built, waters):
    """Compare PME, dispersion up to the cutoff and valence against both standalone Systems.

    Put the two selected waters within the cutoff of each other and of the ligand to exercise
    every changed pair, including a single copy of the ion-ion interaction.
    """
    from test_rbfe_hybrid import _valence_of

    from cufep.rbfe.prep import load_end_states
    from cufep.rbfe.states import HybridState
    from cufep.sampling.states import set_state

    ends = load_end_states(edge, "solvent")
    system_a, system_b = [mm.XmlSerializer.deserialize(ends[k]["system_xml"]) for k in ("a", "b")]
    hybrid = built.hybrid
    for system in (system_a, system_b, hybrid.system):
        nb, = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
        nb.setUseDispersionCorrection(False)
    xyz, box = hybrid.positions.copy(), built.prep["box"]
    ligand = xyz[ends["a"]["ligand"]]
    nearby = [w for res in ends["a"]["topology"].residues() if res.name == "HOH"
              and (w := [atom.index for atom in res.atoms()]) not in waters
              and np.linalg.norm(ligand - xyz[w[0]], axis=1).min() < 0.5]
    p, q = next((p, q) for p in nearby for q in nearby
                if p != q and np.linalg.norm(xyz[p[0]] - xyz[q[0]]) < 0.5)
    for w, v in zip(waters, (p, q)):
        xyz[w + v] = xyz[v + w]
    pos_a = xyz[:system_a.getNumParticles()]
    pos_b = xyz[[hybrid.b_to_hybrid[j] for j in range(system_b.getNumParticles())]]
    unique_b = [j for j, h in hybrid.b_to_hybrid.items() if h in hybrid.unique_new]
    ctx = reference_context(hybrid.system, xyz, box)
    for x, sys, pos, dummy_sys, dummy_pos, dummy_atoms in (
        (0, system_a, pos_a, system_b, pos_b, unique_b),
        (1, system_b, pos_b, system_a, pos_a, hybrid.unique_old),
    ):
        set_state(ctx, HybridState(x))
        expected = potential(reference_context(sys, pos, box)) + _valence_of(dummy_sys, dummy_atoms, dummy_pos, box)
        assert potential(ctx) == pytest.approx(expected, abs=2e-3)


def test_an_unhandled_change_is_refused_before_writing(tmp_path, monkeypatch):
    from cufep.rbfe.prep import prepare_edge
    from cufep.rbfe.run import mapped_edges
    from cufep.workflow import WorkflowError

    cfg = _config(tmp_path, tmp_path / "out", "fixed")
    a, b = _charged_pair(tmp_path, monkeypatch, "Oc1ccccc1")
    edge = tmp_path / "edge"
    with pytest.raises(WorkflowError, match="changes the net charge"):
        mapped_edges(cfg, [a, b], [(a.name, b.name)])
    with pytest.raises(WorkflowError, match="changes the net charge"):
        prepare_edge(cfg, a, b, None, edge, "cube")
    cfg.alchemy.charge_change = "water_to_ion"
    with pytest.raises(WorkflowError, match="gcmc"):
        prepare_edge(cfg, a, b, None, edge, "cube")
    cfg.sampling.gcmc.enabled = False
    cfg.forcefield.water = "amber14/opc.xml"
    with pytest.raises(WorkflowError, match="tip3p"):
        prepare_edge(cfg, a, b, None, edge, "cube")
    assert not edge.exists() and not cfg.output.dir.exists()
