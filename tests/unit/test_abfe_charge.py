"""Co-discharge in a solvated peptide complex and in water, using stock OpenMM."""
from __future__ import annotations

import json

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import pytest
from conftest import potential, reference_context

from cufep.alchemy.counterion import charge_record, select_ions
from cufep.alchemy.factory import AlchemyError
from cufep.backends.base import clone_system
from cufep.config.schema import Config
from cufep.prep.ligand import LigandError, load_ligands
from cufep.sampling.states import AlchemicalState, StateEnergyEvaluator, set_state
from cufep.workflow import (
    WorkflowError,
    alchemical_leg,
    check_prepared,
    cycle_differences,
    leg_spec,
    load_prepared,
    prepare_ligand,
)

pytestmark = pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields")


def _case(tmp_path, monkeypatch, smiles):
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    AllChem.EmbedMolecule(mol, randomSeed=11)
    mol.SetProp("_Name", "charged")
    for i, point in enumerate(mol.GetConformer().GetPositions() + [16, 14, 16]):
        mol.GetConformer().SetAtomPosition(i, point.tolist())
    path = tmp_path / "ligand.sdf"
    with Chem.SDWriter(str(path)) as out:
        out.write(mol)
    monkeypatch.setattr("cufep.prep.ligand.assign_partial_charges",
                        lambda lig, *args, **kwargs: lig.offmol.assign_partial_charges("gasteiger"))
    cfg = Config.model_validate({
        "system": {"protein": tmp_path / "peptide.pdb", "ligand": path},
        "backend": {"name": "openmm", "platform": "CPU"},
        "dynamics": {"cutoff_nm": 0.6}, "thermodynamics": {"ionic_strength_M": 0.0},
        "solvation": {"box_shape": "cube", "padding_complex_nm": 0.8, "padding_solvent_nm": 0.8},
        "alchemy": {"charge_change": "counterion", "torsion_softening": "off", "restraint_schedule": "sequential"},
        "sampling": {"rest2": {"region": "ligand"}}, "output": {"dir": tmp_path}})
    return cfg, load_ligands(path)[0]


def _nonbonded(system):
    return next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))


def _forces(ctx):
    return ctx.getState(getForces=True).getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)


def test_two_counterions_respect_input_ions_and_periodic_separation():
    """The chloride preceding the divalent guest belongs to the input. Only added salt may be discharged."""
    topology, system, nb = app.Topology(), mm.System(), mm.NonbondedForce()
    system.addForce(nb)
    chain, box = topology.addChain(), 3.0 * np.eye(3)
    xyz = np.array([[1.5, 1.5, 1.5], [0.05, 0, 0], [2.95, 0, 0], [1.5, 0, 0], [1.55, 0, 0],
                    [0.05, 0.7, 0], [1, 1, 1], [1, 1, 2], [2, 2, 2]])
    for i, charge in enumerate([-1, 2, -1, -1, -1, -1, 1, 1, 1]):
        element = {2: app.element.calcium, -1: app.element.chlorine, 1: app.element.sodium}[charge]
        topology.addAtom(element.symbol, element, topology.addResidue(element.symbol.upper(), chain))
        system.addParticle(element.mass)
        nb.addParticle(charge, 0.3, 0.5)
        if i == 2:
            with pytest.raises(AlchemyError, match="need 2 Cl"):
                select_ions(system, topology, xyz[:3], box, [1], 2)
    # Atom 2 is just across the boundary. Atom 3 is too close to the first choice, atom 4.
    record = select_ions(system, topology, xyz, box, [1], 2)
    assert record["atoms"] == [4, 5]
    assert record["initial_separation_nm"] == pytest.approx([1.5, 0.7])
    # Salt parameters rounded on input must not change which ions are selected.
    for delta, farthest in ((5e-9, 4), (2e-8, 3)):
        nb.setParticleParameters(4, -1 + delta, 0.3, 0.5)
        nb.setParticleParameters(6, 1 - delta, 0.3, 0.5)
        assert select_ions(system, topology, xyz, box, [1], 2)["atoms"][0] == farthest


@pytest.mark.parametrize("smiles,ion", [("C[NH3+]", "Cl-"), ("[O-]C=O", "Na+")])
def test_both_legs_preserve_pme_charge_and_match_physical_endpoints(tmp_path, monkeypatch, smiles, ion):
    from test_rbfe_run import _protein

    cfg, ligand = _case(tmp_path, monkeypatch, smiles)
    info = prepare_ligand(cfg, ligand, _protein(), tmp_path, False, "cube")
    assert check_prepared(cfg, ligand, tmp_path, False, "cube") == info
    states = [AlchemicalState(1, 1, 1), AlchemicalState(1, 0.87, 1, 1.15), AlchemicalState(1, 0.25, 1, 1.5),
              AlchemicalState(1, 0, 1, 1.5), AlchemicalState(1, 0, 0.45, 1.3), AlchemicalState(1, 0, 0)]
    recorded = []
    for leg in ("complex", "solvent"):
        prep = load_prepared(tmp_path / "prep", leg)
        physical = mm.XmlSerializer.deserialize(prep["system_xml"])
        _nonbonded(physical).setUseDispersionCorrection(False)
        pos, box = prep["positions"], prep["box"]
        built = alchemical_leg(cfg, physical, prep, box, None, leg == "complex")
        spec = leg_spec(cfg, built, [s.to_dict() for s in states], "isotropic", 2, "openmm", 42)
        data = spec.conditions()
        record = charge_record(data["settings"]["counterion"], data["states"])
        recorded.append((leg, {"counterion": record}))
        assert record["ion"] == ion
        counter, = record["atoms"]
        assert counter not in prep["solute"]
        ctx = reference_context(built.alch.system, pos, box)
        nb = _nonbonded(built.alch.system)
        evaluator = StateEnergyEvaluator(ctx, states, 298.15, None)
        energies, _ = evaluator.reduced_potentials()
        for state, row, energy in zip(states, record["windows"], energies, strict=True):
            set_state(ctx, state)
            charges = np.array([nb.getParticleParameters(i)[0].value_in_unit(u.elementary_charge)
                                for i in range(nb.getNumParticles())])
            for k in range(nb.getNumParticleParameterOffsets()):
                parameter, atom, dq, _, _ = nb.getParticleParameterOffset(k)
                charges[atom] += dq * ctx.getParameter(parameter)
            assert charges.sum() == pytest.approx(0, abs=1e-8)
            assert row["total_charge_e"] == pytest.approx(charges.sum(), abs=1e-8)
            assert row["ligand_charge_e"] == pytest.approx(charges[prep["ligand"]].sum(), abs=1e-8)
            assert charges[counter] == pytest.approx(-row["ligand_charge_e"], abs=1e-8)
            assert energy == pytest.approx(evaluator.beta * potential(ctx), abs=2e-5)
        # These molecules have only exception pairs inside the ligand. Keep their original
        # products in the independent endpoint and switch off all ligand-environment pairs.
        decoupled = clone_system(physical)
        ref = _nonbonded(decoupled)
        for i in [*prep["ligand"], counter]:
            _, sigma, epsilon = ref.getParticleParameters(i)
            ref.setParticleParameters(i, 0.0, sigma, epsilon if i == counter else 0.0)
        for system, state in ((physical, states[0]), (decoupled, states[-1])):
            set_state(ctx, state)
            independent = reference_context(system, pos, box)
            assert potential(ctx) == pytest.approx(potential(independent), abs=2e-5)
            np.testing.assert_allclose(_forces(ctx), _forces(independent), atol=2e-5, rtol=1e-8)
            del independent
        del ctx, evaluator
    assert not cycle_differences(recorded)[0]
    assert "counterion" in cycle_differences([recorded[0], ("solvent", {})])[0][0]
    # A preparation cannot be resumed after losing the ion identity.
    del info["counterion"]["solvent"]
    (tmp_path / "prep/prep.json").write_text(json.dumps(info))
    with pytest.raises(WorkflowError, match="counterion"):
        check_prepared(cfg, ligand, tmp_path, False, "cube")


def test_charged_preparation_refuses_incompatible_paths_before_writing(tmp_path, monkeypatch):
    cfg, ligand = _case(tmp_path, monkeypatch, "C[NH3+]")
    cfg.alchemy.charge_change = "reject"
    with pytest.raises(LigandError, match="formal charge"):
        prepare_ligand(cfg, ligand, None, tmp_path, False, "cube")
    cfg.alchemy.charge_change = "counterion"
    cfg.sampling.rest2.region = "pocket"
    with pytest.raises(LigandError, match="rest2.region"):
        prepare_ligand(cfg, ligand, None, tmp_path, False, "cube")
    assert not (tmp_path / "prep").exists()


def test_one_charged_pose_selects_counterion_without_protocol_settings(tmp_path, repo, monkeypatch):
    from cufep import run as driver
    from cufep.config.auto import AutoReport
    from cufep.config.schema import load_config

    template = load_config(repo / "examples/kinase_jnk1/one_ligand_charge.yaml")
    sdf = tmp_path / "single.sdf"
    from rdkit import Chem

    with Chem.SDWriter(str(sdf)) as writer:
        for mol in Chem.SDMolSupplier(str(template.system.ligand), removeHs=False):
            if mol.GetProp("_Name") == "19a_charg":
                writer.write(mol)
    path = tmp_path / "pose.yaml"
    path.write_text(f"system: {{protein: {template.system.protein}, ligand: single.sdf}}\n")
    cfg = load_config(path)
    cfg.output.dir = tmp_path / "new"
    monkeypatch.setattr(driver, "prepare_protein_and_settings",
                        lambda cfg, *_: (cfg, AutoReport(), None))
    resolved, report, _, _ = driver.plan(cfg)
    assert resolved.alchemy.charge_change == "counterion" and resolved.sampling.rest2.region == "ligand"
    assert [key for key, _, _ in report.decisions] == ["alchemy.charge_change", "sampling.rest2.region"]
    assert resolved.restraints.selection == "interactions"
    assert cfg.alchemy.charge_change == "reject" and cfg.sampling.rest2.region == "pocket"
    observed = []
    monkeypatch.setattr(driver, "_run", lambda selected, *args, **kw: observed.append((selected, kw["planned"][1])))
    driver.run(cfg)
    assert observed == [(resolved, report)]
    cfg.sampling.rest2.region = "pocket"
    with pytest.raises(LigandError, match="requires sampling.rest2.region: ligand"):
        driver.plan(cfg)


def test_charge_checked_before_planning_or_writing_only_for_selected_ligands(tmp_path, repo, monkeypatch):
    from cufep import run as driver
    from cufep import validate as validation
    from cufep.backends.cupotential import CuPotentialBackend
    from cufep.config.schema import load_config

    cfg = load_config(repo / "examples/kinase_jnk1/one_ligand_charge.yaml")
    cfg.output.dir = tmp_path / "output"
    cfg.alchemy.charge_change = "reject"
    cfg.restraints.selection = "auto"

    class ReachedProtein(Exception):
        pass

    def stop(*_args, **_kwargs):
        raise ReachedProtein

    monkeypatch.setattr(driver, "prepare_protein_and_settings", stop)
    monkeypatch.setattr(CuPotentialBackend, "available", staticmethod(lambda: (True, "")))
    for entry in (driver.plan, driver.run, validation.validate):
        with pytest.raises(LigandError, match=r"19a_charg.*formal charge \+1"):
            entry(cfg)
        assert not cfg.output.dir.exists()
    cfg.system.ligand_names = ["6a", "19a_charg"]
    with pytest.raises(LigandError, match="19a_charg"):
        driver.run(cfg, only_ligands=["19a_charg"], only_legs=["solvent"])
    with pytest.raises(LigandError, match="19a_charg"):
        validation.validate(cfg, "19a_charg")
    assert not cfg.output.dir.exists()
    with pytest.raises(ReachedProtein):
        validation.validate(cfg)  # first ligand only
    with pytest.raises(ReachedProtein):
        driver.run(cfg, only_ligands=["6a"])
    cfg.alchemy.charge_change = "counterion"
    with pytest.raises(ReachedProtein):
        driver.plan(cfg)  # both species can be prepared
