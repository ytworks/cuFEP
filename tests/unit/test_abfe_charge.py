"""Co-discharge in a solvated peptide complex and in water, using stock OpenMM."""
from __future__ import annotations

import json
import random

import numpy as np
import openmm as mm
import openmm.app as app
import openmm.unit as u
import pytest
from conftest import potential, reference_context

from cufep.alchemy.counterion import from_conditions, select_ions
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


@pytest.fixture(autouse=True)
def _seed_ion_placement():
    before = random.getstate()
    try:
        random.seed(20270102)
        yield
    finally:
        random.setstate(before)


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
                select_ions(system, topology, xyz[:3], box, [1], 2, "amber14/tip3p.xml")
    # Atom 2 is just across the boundary. Atom 3 is too close to the first choice, atom 4.
    record = select_ions(system, topology, xyz, box, [1], 2, "amber14/tip3p.xml")
    assert record["atoms"] == [4, 5]
    assert record["initial_separation_nm"] == pytest.approx([1.5, 0.7])
    # A candidate outside the charge tolerance must not be selected.
    for delta, farthest in ((5e-9, 4), (2e-8, 3)):
        nb.setParticleParameters(4, -1 + delta, 0.3, 0.5)
        nb.setParticleParameters(6, 1 - delta, 0.3, 0.5)
        assert select_ions(system, topology, xyz, box, [1], 2, "amber14/tip3p.xml")["atoms"][0] == farthest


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
        record = from_conditions(data)
        recorded.append((leg, {"charge": record}))
        assert data["settings"]["charge"] == record["sites"] == info["charge"][leg]
        assert record["sites"]["ion"] == ion
        counter, = record["sites"]["atoms"]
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
    del info["charge"]["solvent"]
    (tmp_path / "prep/prep.json").write_text(json.dumps(info))
    with pytest.raises(WorkflowError, match="counterion"):
        check_prepared(cfg, ligand, tmp_path, False, "cube")


def test_selection_and_charge_method_checked_before_writing(tmp_path, monkeypatch):
    from cufep import run as driver
    from cufep import validate as validation
    from cufep.backends.cupotential import CuPotentialBackend

    cfg, ligand = _case(tmp_path, monkeypatch, "C[NH3+]")
    cfg.alchemy.charge_change = "none"
    cfg.output.dir = tmp_path / "out"
    monkeypatch.setattr(CuPotentialBackend, "available", staticmethod(lambda: (True, "")))
    for entry in (driver.plan, driver.run, validation.validate):
        with pytest.raises(LigandError, match="formal charge"):
            entry(cfg)
        assert not cfg.output.dir.exists()
    with pytest.raises(LigandError, match="formal charge"):
        prepare_ligand(cfg, ligand, None, tmp_path, False, "cube")
    assert not (tmp_path / "prep").exists()


def test_neutral_start_records_stay_compatible_while_charged_ones_bind_the_ion(tmp_path):
    from cufep.alchemy.schedule import fixed_schedule
    from cufep.workflow import (
        check_windows_settings,
        has_starts_of,
        publish_windows,
        samples_settings,
        start_record,
        windows_settings,
    )

    cfg = Config.model_validate({"system": {"protein": "p.pdb", "ligand": "l.sdf"}})
    neutral = samples_settings(cfg, "complex"), windows_settings(cfg, "complex")
    cfg.alchemy.charge_change = "counterion"
    assert (samples_settings(cfg, "complex"), windows_settings(cfg, "complex")) == neutral
    schedule = fixed_schedule(["discharge", "vanish"], {"discharge": 2, "vanish": 2}, 1.)
    ion = {"method": "counterion", "atoms": [17]}
    record = start_record(cfg, schedule, {}, "complex", ion)
    settings = windows_settings(cfg, "complex", ion)
    start_file = tmp_path / "start_configs.npz"
    assert check_windows_settings(record, settings, start_file)
    for previous in ({}, {"settings": neutral[1]},
                     {"settings": windows_settings(cfg, "complex", dict(ion, atoms=[18]))}):
        with pytest.raises(WorkflowError, match="charge"):
            check_windows_settings(previous, settings, start_file)
    starts = [(np.zeros((18, 3)), np.eye(3), np.zeros((18, 3)), [False, True]) for _ in schedule.states]
    publish_windows(tmp_path, schedule, starts, record)
    assert has_starts_of(tmp_path, schedule)
    with np.load(start_file) as saved:
        arrays = dict(saved)
    for key in ("positions", "boxes", "velocities", "water_on"):
        changed = arrays[key].copy()
        changed.flat[0] = 1 - changed.flat[0]
        np.savez(start_file, **{**arrays, key: changed})
        with pytest.raises(WorkflowError, match="charged start"):
            has_starts_of(tmp_path, schedule)
    del arrays["water_on"]
    np.savez(start_file, **arrays)
    with pytest.raises(WorkflowError, match="charged start"):
        has_starts_of(tmp_path, schedule)


def test_changed_ion_identity_refused_before_publishing_either_leg(tmp_path, monkeypatch):
    from test_rbfe_run import _protein

    from cufep.alchemy import counterion

    cfg, ligand = _case(tmp_path, monkeypatch, "C[NH3+]")

    def water_of_each_leg(system, topology, pos, box, atoms, formal, water):
        if min(atoms) == 0:
            water = "amber14/opc.xml"
        return select_ions(system, topology, pos, box, atoms, formal, water)

    monkeypatch.setattr(counterion, "select_ions", water_of_each_leg)
    with pytest.raises(WorkflowError, match="water model"):
        prepare_ligand(cfg, ligand, _protein(), tmp_path, False, "cube")
    assert not (tmp_path / "prep").exists()


def test_counterions_are_outside_gcmc_and_the_wet_energy_is_recovered(tmp_path, monkeypatch):
    from test_rbfe_run import _protein

    from cufep.alchemy.charge import WATER_COUNT, check_charge
    from cufep.sampling.gcmc import WaterSwitch
    from cufep.workflow import leg_system

    cfg, ligand = _case(tmp_path, monkeypatch, "C[NH3+]")
    cfg.sampling.rest2.region = "pocket"
    cfg.sampling.rest2.pocket_cutoff_nm = 5.
    cfg.sampling.rest2.scale = 1.5
    prepare_ligand(cfg, ligand, _protein(), tmp_path, False, "cube")
    prep = load_prepared(tmp_path / "prep", "complex")
    pos, box = prep["positions"], prep["box"]
    wet, _ = leg_system(cfg, prep, "complex")
    full = alchemical_leg(cfg, wet, prep, box, None, True)
    cfg.sampling.gcmc.enabled = True
    cfg.sampling.gcmc.ghost_waters = 2
    dry, moves = leg_system(cfg, prep, "complex")
    with_ghosts = alchemical_leg(cfg, dry, prep, box, None, True, moves)
    assert not set(with_ghosts.charge["atoms"]).intersection(moves.waters.ravel())
    context = reference_context(with_ghosts.alch.system, pos, box)
    wet_context = reference_context(full.alch.system, pos, box)
    switch = WaterSwitch(context, moves)
    assert context.getParameter(WATER_COUNT) == len(moves.waters) - 2
    assert switch.apply(np.ones(len(moves.waters), dtype=bool)) == 2
    assert context.getParameter(WATER_COUNT) == len(moves.waters)
    check_charge(context.getSystem())
    for state in (AlchemicalState(1., .3, 1., 1.5), AlchemicalState(1., 0., .5, 1.2)):
        set_state(context, state)
        set_state(wet_context, state)
        assert potential(context) == pytest.approx(potential(wet_context), abs=2e-5)


def test_charged_hot_region_is_neutral_at_boosted_states_and_in_basis_evaluations(tmp_path, monkeypatch):
    from test_rbfe_run import _protein

    from cufep.alchemy.charge import total_charges
    from cufep.alchemy.schedule import fixed_schedule
    from cufep.sampling.storage import LegStorage, read_samples
    from cufep.workflow import leg_result_from_samples, replica_state_ids, replica_states

    cfg, ligand = _case(tmp_path, monkeypatch, "[O-]C=O")
    cfg.forcefield.water = "amber14/opc.xml"
    cfg.sampling.rest2.region = "pocket"
    cfg.sampling.rest2.pocket_cutoff_nm = 5.0
    prepare_ligand(cfg, ligand, _protein(), tmp_path, False, "cube")
    prep = load_prepared(tmp_path / "prep", "complex")
    system = mm.XmlSerializer.deserialize(prep["system_xml"])
    nb = _nonbonded(system)
    # Transfer a charge from cold water to the peptide to exercise a nonzero hot protein charge.
    cold = next(a.index for a in prep["topology"].atoms() if a.residue.name == "HOH" and a.name == "O")
    for i, change in ((prep["protein"][0], 1.), (cold, -1.)):
        q, sig, eps = nb.getParticleParameters(i)
        nb.setParticleParameters(i, q + change * u.elementary_charge, sig, eps)
    built = alchemical_leg(cfg, system, prep, prep["box"], None, True)
    states = [AlchemicalState(1., lam, 1., scale) for lam in (0., 0.25, 0.5, 0.75, 1.) for scale in (1., 1.5)]
    totals = total_charges(built.alch.system, states)
    assert max(abs(x) for x in totals) < 1e-8
    ctx = reference_context(built.alch.system, prep["positions"], prep["box"])
    evaluator = StateEnergyEvaluator(ctx, states, 298.15, None)
    energies, _ = evaluator.reduced_potentials()
    for state, energy in zip(states, energies, strict=True):
        set_state(ctx, state)
        assert energy == pytest.approx(evaluator.beta * potential(ctx), abs=2e-5)
    del ctx, evaluator

    # Reanalyse synthetic rows. MBAR uses the path alone, the charge diagnostics need all states.
    cfg.sampling.boosted_end_replicas = 1
    cfg.sampling.rest2.scale = 1.5
    cfg.analysis.lrc = "none"
    schedule = fixed_schedule(["discharge", "vanish"], {"discharge": 3, "vanish": 2}, 1.5)
    replicas = replica_states(cfg, "complex", schedule)
    ids = replica_state_ids(cfg, "complex", schedule)
    spec = leg_spec(cfg, built, replicas, "isotropic", 2, "openmm", 42, **ids)
    n = len(replicas)
    assert n == len(schedule.states) + 2
    storage = LegStorage(tmp_path / "hrex", n, n)
    storage.check_conditions(spec.conditions())
    storage.set_meta(temperature_K=298.15, iteration_ps=2.5, backend="openmm", leg="complex",
                     boosted_states=spec.boosted_states, states=replicas, **ids)
    storage.set_plan(20, 120)
    rng = np.random.default_rng(4)
    for _ in range(120):
        distances = np.full((n, 1, 2), 0.75)
        distances[-1] = 0.25
        energies = np.repeat((0.5 * rng.normal(size=n) ** 2)[:, None], n, axis=1)
        storage.append(energies, np.arange(n), np.ones(n), ion_distances=distances)
    storage.close()
    samples = read_samples(tmp_path / "hrex")
    assert samples["u"].shape[1:] == (n - 2, n - 2)
    result = leg_result_from_samples(tmp_path, cfg, {"leg": "complex"}, samples=samples, schedule=schedule)
    charge = result["charge"]
    assert len(charge["windows"]) == len(charge["distances"]) == n
    assert charge["windows"][-1]["rest2_scale"] == pytest.approx(1.5)
    assert charge["distances"][-1][0]["separation_nm"]["mean"] == .25


def test_reanalysis_reads_production_ion_distances_and_reuse_checks_checkpoint(tmp_path, monkeypatch):
    from test_rbfe_run import _protein

    from cufep.alchemy.schedule import fixed_schedule
    from cufep.sampling.storage import ConditionsError, LegStorage
    from cufep.workflow import (
        analyse_leg_directory,
        check_leg_reuse,
        check_partner_legs,
        conditions_of_this_run,
        equil_made_with,
        leg_result_from_samples,
        leg_seed,
        with_cycle_conditions,
        write_leg_result,
    )

    cfg, ligand = _case(tmp_path, monkeypatch, "C[NH3+]")
    cfg.analysis.lrc = "none"
    cfg.sampling.rest2.scale = 1.0
    info = prepare_ligand(cfg, ligand, _protein(), tmp_path, False, "cube")
    directory = tmp_path / "repeat_0" / "solvent"
    directory.mkdir(parents=True)
    prep = load_prepared(tmp_path / "prep", "solvent")
    np.savez(directory / "equil.npz", box=prep["box"], timestep_fs=2., simulated_ns=.5,
             made_with=json.dumps(equil_made_with(cfg, "solvent", False, leg_seed(cfg, 0, "solvent"))))
    schedule = fixed_schedule(["discharge", "vanish"], {"discharge": 2, "vanish": 2}, 1.)
    schedule.save(directory / "schedule.yaml", leg="solvent")
    n = len(schedule.states)
    hrex = directory / "hrex"
    storage = LegStorage(hrex, n, n)
    conditions = conditions_of_this_run(cfg, tmp_path, "solvent", 0, info, "openmm", 0)
    with pytest.raises(AlchemyError, match="charge totals"):
        from_conditions(dict(conditions, charge_totals_e=[0.]))
    with pytest.raises(AlchemyError, match="PME"):
        from_conditions(dict(conditions, charge_totals_e=[1.] * n))
    storage.check_conditions(conditions)
    storage.set_meta(temperature_K=298.15, iteration_ps=2.5, backend="openmm", leg="solvent")
    storage.set_plan(20, 120)
    rng = np.random.default_rng(4)
    for i in range(120):
        distances = np.full((n, 1, 2), 0.25 if i < 20 else 0.75)
        distances[-1] += 0.25
        energies = np.repeat((0.5 * rng.normal(size=n) ** 2)[:, None], n, axis=1)
        storage.append(energies, np.arange(n), np.ones(n), ion_distances=distances)
    positions = np.repeat(prep["positions"][None], n, axis=0)
    storage.write_checkpoint(positions, np.zeros_like(positions), np.repeat(prep["box"][None], n, axis=0),
                             np.arange(n), 120, {"rows": 120})
    storage.close()
    check_leg_reuse(cfg, tmp_path, "solvent", 0, info, 10.)
    result = leg_result_from_samples(directory, cfg, {"leg": "solvent"})
    write_leg_result(directory, result)
    repeated = analyse_leg_directory(directory, cfg)["result"]
    assert repeated["charge"] == result["charge"]
    assert repeated["charge"]["distances"][0][0]["separation_nm"] == {
        "count": 100, "min": .75, "mean": .75, "max": .75}
    assert repeated["charge"]["distances"][-1][0]["separation_nm"]["mean"] == 1.
    check_partner_legs(tmp_path, ligand.name, {(0, "complex")}, 1, cfg, info)
    with pytest.raises(WorkflowError, match="counterion"):
        with_cycle_conditions(directory, {k: v for k, v in repeated.items() if k != "charge"})
    archive = tmp_path / "archive"
    assert with_cycle_conditions(archive, repeated)["charge"] == result["charge"]
    # Only the manifest was archived. Neither a preparation nor any HDF5 parts are needed
    # to check the charged identity. A checkpoint can already have recorded it at zero rows.
    saved = archive / "hrex" / "manifest.json"
    saved.parent.mkdir(parents=True)
    manifest = json.loads((hrex / "manifest.json").read_text())
    for parts in (manifest["parts"], []):
        saved.write_text(json.dumps(dict(manifest, parts=parts)))
        assert with_cycle_conditions(archive, repeated)["charge"] == result["charge"]
        with pytest.raises(WorkflowError, match="counterion"):
            with_cycle_conditions(archive, {k: v for k, v in repeated.items() if k != "charge"})
    saved.write_text("{")
    with pytest.raises(WorkflowError, match="condition"):
        with_cycle_conditions(archive, repeated)
    # Earlier neutral results do not require their samples.
    neutral = {k: v for k, v in repeated.items() if k != "charge"}
    assert with_cycle_conditions(archive, neutral) == neutral
    saved.unlink()
    repeated["charge"]["windows"][1]["total_charge_e"] = 0.5
    with pytest.raises(WorkflowError, match="charged windows"):
        with_cycle_conditions(archive, repeated)
    info["charge"]["solvent"]["atoms"][0] += 1
    with pytest.raises(WorkflowError, match="counterion"):
        check_partner_legs(tmp_path, ligand.name, {(0, "complex")}, 1, cfg, info)

    checkpoint = hrex / "checkpoint.npz"
    with np.load(checkpoint) as stored:
        data = dict(stored)
    data["positions"][0, 0, 0] += 0.1
    np.savez(checkpoint, **data)
    with pytest.raises(ConditionsError, match="charged checkpoint"):
        check_leg_reuse(cfg, tmp_path, "solvent", 0, info, 10.)


def test_redistributed_ligand_charge_is_refused_before_reusing_either_leg(tmp_path, monkeypatch):
    """The formal charge and the selected salt ion survive a change to two partial charges."""
    from test_rbfe_run import _protein

    cfg, ligand = _case(tmp_path, monkeypatch, "C[NH3+]")
    info = prepare_ligand(cfg, ligand, _protein(), tmp_path, False, "cube")
    directory = tmp_path / "prep"
    prep = load_prepared(directory, "complex")
    system = mm.XmlSerializer.deserialize(prep["system_xml"])
    nb = _nonbonded(system)
    for i, dq in zip(prep["ligand"][:2], (+.1, -.1), strict=True):
        q, sigma, eps = nb.getParticleParameters(i)
        nb.setParticleParameters(i, q + dq * u.elementary_charge, sigma, eps)
    changed = select_ions(system, prep["topology"], prep["positions"], prep["box"], prep["ligand"],
                          ligand.formal_charge, cfg.forcefield.water)
    assert changed["atoms"] == prep["charge"]["atoms"]
    assert cycle_differences([("complex", {"charge": {"sites": changed}}),
                              ("solvent", {"charge": {"sites": info["charge"]["solvent"]}})])[0]
    (directory / "complex_system.xml").write_text(mm.XmlSerializer.serialize(system))
    before = {p: p.read_bytes() for p in directory.iterdir()}
    with pytest.raises(WorkflowError, match="charged endpoint"):
        prepare_ligand(cfg, ligand, None, tmp_path, False, "cube")
    assert {p: p.read_bytes() for p in directory.iterdir()} == before


def test_hybrid_archives_distinguish_missing_files_from_unreadable_conditions(tmp_path):
    from cufep.rbfe.run import _check_charge_result
    from cufep.sampling.storage import one_read_of_the_records, recorded_conditions

    leg = tmp_path / "complex"
    hrex = leg / "hrex"
    hrex.mkdir(parents=True)
    sites = {"method": "mapped_core", "atoms": [1]}
    prep = {"legs": {"complex": {"charge": sites}}}
    result = {"n_states": 1, "charge": {"sites": sites,
                                        "windows": [{"total_charge_e": 0., "rest2_scale": 1., "lambda": 0.}]}}
    _check_charge_result(prep, leg, result)
    manifest = hrex / "manifest.json"
    for damaged in ("{", '{"parts":[],"attrs":{}}'):
        manifest.write_text(damaged)
        with one_read_of_the_records():
            assert recorded_conditions(hrex) is None
            manifest.unlink()
            with pytest.raises(WorkflowError, match="conditions"):
                _check_charge_result(prep, leg, result)
    manifest.write_text(json.dumps({"parts": [], "attrs": {"conditions": {"charge_totals_e": [0.]}}}))
    with pytest.raises(WorkflowError, match="charge"):
        _check_charge_result({}, leg, {})
