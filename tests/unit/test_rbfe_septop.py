"""Separated-topology ring opening, macrocyclization and standard-state terms on stock OpenMM."""
from __future__ import annotations

import json
import math
import shutil

import numpy as np
import openmm as mm
import openmm.unit as unit
import pytest
from conftest import potential, reference_context
from test_rbfe_hybrid import _valence_of
from test_rbfe_run import _config, _protein

pytestmark = pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields")


def test_explicit_auto_requests_endpoint_md_omission_keeps_the_legacy_pose():
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.mapping import edge_config
    from cufep.rbfe.septop_md import enabled

    # Older full templates wrote auto even when the whole map could be built with hybrid edges.
    legacy = RbfeConfig(system={"protein": "p", "ligands": "l"},
                        alchemy={"septop_restraints": {"selection": "auto"}})
    assert "septop_restraints" not in legacy.alchemy.model_dump()
    shared = legacy.alchemy.septop_restraints
    other = RbfeConfig(system=legacy.system, alchemy={"topology": "septop", "septop_restraints": shared})
    assert enabled(other, "complex")
    assert "septop_restraints" not in legacy.alchemy.model_dump()
    for topology in ({"topology": "septop"}, {"septop_edges": [["A", "B"]]}):
        for options, md in (({}, False), ({"selection": "auto"}, True), ({"selection": "pose"}, False)):
            cfg = RbfeConfig(system={"protein": "p", "ligands": "l"}, network={"edges": [["A", "B"]]},
                             alchemy={**topology, "septop_restraints": options})
            restored = RbfeConfig.model_validate_json(cfg.model_dump_json())
            for c in (cfg, restored):
                edge = edge_config(c, "A", "B")
                assert enabled(edge, "complex") is md
                assert not enabled(edge, "solvent")


@pytest.mark.parametrize("options", [
    {"selection": "pose", "force_constants": "auto"},
    {"selection": "manual", "a": {"host_atoms": [0, 1, 2], "guest_atoms": [3, 4, 5]}},
    {"selection": "interactions", "k_r_kcal_per_A2": -1},
    {"selection": "pose", "host_min_distance_nm": 1.6},
    {"selection": "interactions", "force_constants": "auto", "k_angle_kcal_per_rad2": 75},
])
def test_unsatisfiable_septop_restraints_are_refused_at_input(options):
    from cufep.rbfe.config import SepTopRestraints

    with pytest.raises(ValueError):
        SepTopRestraints.model_validate(options)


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


def test_invalid_manual_b_rejected_before_any_fresh_jobs_except_solvent_only(tmp_path, monkeypatch):
    from cufep import run, workflow
    from cufep.config.auto import AutoReport
    from cufep.rbfe.config import SepTopRestraints
    from cufep.rbfe.leg import build_leg
    from cufep.rbfe.run import run_rbfe

    cfg, edge, _ = _ring(tmp_path, monkeypatch)
    built = build_leg(cfg, edge, "complex")
    anchors = {}
    for side, forward in (("a", built.hybrid.a_to_hybrid), ("b", built.hybrid.b_to_hybrid)):
        inverse = {new: int(old) for old, new in forward.items()}
        anchors[side] = {key: [inverse[i] for i in built.septop[f"restraint_{side}"][key]]
                         for key in ("host_atoms", "guest_atoms")}
    anchors["b"]["guest_atoms"][0] = 99999
    cfg.alchemy.septop_restraints = SepTopRestraints(selection="manual", **anchors)
    cfg.output.dir = tmp_path / "fresh"
    monkeypatch.setattr(run, "prepare_protein_and_settings", lambda c, *args: (c, AutoReport(), _protein()))

    def started(jobs, *_args, **_kwargs):
        assert [job.leg for job in jobs] == ["solvent"]
        raise RuntimeError("started solvent alone")

    monkeypatch.setattr(run, "execute_jobs", started)
    with pytest.raises(workflow.WorkflowError, match="SepTop B manual anchors"):
        run_rbfe(cfg)
    assert not (cfg.output.dir / "not_run.json").exists()
    assert not (cfg.output.dir / "edges" / edge.name / "repeat_0").exists()
    with pytest.raises(RuntimeError, match="started solvent alone"):
        run_rbfe(cfg, only_legs=["solvent"])


def test_manual_physical_anchors_and_pose_filters_are_checked_for_both_endpoints(tmp_path, monkeypatch):
    from cufep import workflow
    from cufep.engine.leg import LegRun
    from cufep.rbfe.config import RbfeConfig, SepTopRestraints
    from cufep.rbfe.leg import EdgeLegJob, build_leg
    from cufep.rbfe.septop_md import check_endpoints, run_endpoints

    cfg, edge, _ = _ring(tmp_path, monkeypatch)
    cfg.alchemy.septop_restraints = SepTopRestraints(selection="pose", host_min_distance_nm=1.9,
                                                    host_max_distance_nm=2.0)
    with pytest.raises(workflow.WorkflowError, match="no valid SepTop"):
        build_leg(cfg, edge, "complex")
    cfg.alchemy.septop_restraints = SepTopRestraints(selection="pose", force_constants="custom",
                                                    k_r_kcal_per_A2=12, k_angle_kcal_per_rad2=88)
    built = build_leg(cfg, edge, "complex")
    assert "septop_digest" in built.prep
    assert "septop_digest" not in build_leg(cfg, edge, "solvent").prep
    anchors = {}
    for side, forward in (("a", built.hybrid.a_to_hybrid), ("b", built.hybrid.b_to_hybrid)):
        r = built.septop[f"restraint_{side}"]
        assert r["k_r"] == pytest.approx(12 * 418.4)
        assert r["k_theta_b"] == pytest.approx(88 * 4.184)
        inverse = {new: int(old) for old, new in forward.items()}
        anchors[side] = {key: [inverse[i] for i in r[key]] for key in ("host_atoms", "guest_atoms")}
    cfg.alchemy.septop_restraints = SepTopRestraints(selection="manual", force_constants="custom",
                                                    k_r_kcal_per_A2=11, k_angle_kcal_per_rad2=90, **anchors)
    cfg = RbfeConfig.model_validate_json(cfg.model_dump_json())
    job = EdgeLegJob(edge=edge.name, edge_dir=str(edge), leg="complex", repeat=0, devices=[None], inline=True,
                     production_ns=0.005, config=cfg.model_dump(mode="json"))
    run = LegRun(job, cfg, job.leg_dir, print, workflow.leg_seed(cfg, 0, "complex"))
    wrong = cfg.model_copy(deep=True)
    guest = wrong.alchemy.septop_restraints.b.guest_atoms
    wrong.alchemy.septop_restraints.b.guest_atoms = (99999, *guest[1:])
    with pytest.raises(workflow.WorkflowError, match="SepTop B manual anchors"):
        run_endpoints(wrong, edge, 0, run)
    assert not job.leg_dir.exists()

    def frames(settings, leg, prep, _system, _barostat, _membrane_info, seed, path, *_args, **_kwargs):
        # Use a known reference geometry across a periodic boundary. A short random trajectory can
        # leave a hand-picked triple collinear and cannot test the expected manual coordinates.
        assert not settings.holds_solute(leg)
        xyz, box = prep["positions"], prep["box"]
        wrapped = xyz.copy()
        wrapped[list(prep["ligand"])] += box[0]
        np.savez(path, positions=wrapped, box=box, frame_atoms=np.arange(len(xyz)), frames=[xyz, wrapped],
                 frame_boxes=[box, box], septop_digest=prep["septop_digest"],
                 made_with=json.dumps(workflow.equil_made_with(settings, leg, False, seed)))

    monkeypatch.setattr(workflow, "run_pre_equilibration", frames)
    pair = run_endpoints(cfg, edge, 0, run)
    assert pair == check_endpoints(cfg, edge, 0)
    manual = build_leg(cfg, edge, "complex", selections=pair)
    assert manual.septop["selection"] == "manual"
    for side in ("a", "b"):
        r = manual.septop[f"restraint_{side}"]
        assert r["guest_atoms"] == built.septop[f"restraint_{side}"]["guest_atoms"]
        assert r["r0"] == pytest.approx(built.septop[f"restraint_{side}"]["r0"])
        assert r["k_r"] == pytest.approx(11 * 418.4)
        assert r["k_theta_a"] == pytest.approx(90 * 4.184)
        assert not pair[side]["trajectories"]
    cfg.alchemy.septop_restraints.k_r_kcal_per_A2 += 1
    with pytest.raises(workflow.WorkflowError, match="different SepTop"):
        check_endpoints(cfg, edge, 0)


@pytest.mark.needs("prolif", "MDAnalysis")
def test_septop_interactions_resume_each_physical_endpoint_before_the_hybrid(tmp_path, monkeypatch):
    from cufep import workflow
    from cufep.alchemy.restraints import BoreschRestraint
    from cufep.config.schema import InteractionsConfig
    from cufep.engine.leg import LegRun
    from cufep.rbfe.leg import EdgeLegJob, build_leg, check_leg_reuse, hybrid_settings
    from cufep.rbfe.prep import load_end_states
    from cufep.rbfe.septop_md import check_endpoints, check_interaction_ligands, run_endpoints
    from cufep.sampling.restraint_md import trajectory_file
    from cufep.workflow import WorkflowError

    cfg, edge, ligands = _ring(tmp_path, monkeypatch)
    legacy = {leg: hybrid_settings(cfg, leg, edge) for leg in ("complex", "solvent")}
    selected = cfg.alchemy.septop_restraints
    selected.selection = "pose"
    for leg in legacy:
        assert hybrid_settings(cfg, leg, edge) == legacy[leg]
        assert "septop_restraints" not in legacy[leg]["rbfe"]["alchemy"]
    selected.selection = "interactions"
    selected.interactions = InteractionsConfig(trajectories=1, length_ns=0.0004, discard_ns=0, frame_interval_ps=0.02)
    cfg.sampling.pre_equilibration.complex.nvt_ns = 0.0004
    cfg.sampling.pre_equilibration.complex.npt_ns = 0.0004
    assert hybrid_settings(cfg, "solvent", edge) == legacy["solvent"]
    assert hybrid_settings(cfg, "complex", edge) != legacy["complex"]
    job = EdgeLegJob(edge=edge.name, edge_dir=str(edge), leg="complex", repeat=0, devices=[None], inline=True,
                     production_ns=0.005, config=cfg.model_dump(mode="json"))
    run = LegRun(job, cfg, job.leg_dir, print, workflow.leg_seed(cfg, 0, "complex"))
    check_interaction_ligands(cfg, ligands)
    check_leg_reuse(cfg, edge, "complex", 0)
    assert not job.leg_dir.exists()
    with pytest.raises(WorkflowError, match="both physical complex endpoints"):
        build_leg(cfg, edge, "complex")
    ends = load_end_states(edge, "complex")
    a, b = [job.leg_dir / f"septop_{side}" for side in ("a", "b")]
    md = workflow.run_restraint_md
    sources = []

    def stop_after_b(cfg, job, prep, *args, **kwargs):
        sources.append(prep["system_xml"])
        md(cfg, job, prep, *args, **kwargs)
        if len(sources) == 2:
            raise InterruptedError

    monkeypatch.setattr(workflow, "run_restraint_md", stop_after_b)
    with pytest.raises(InterruptedError):
        run_endpoints(cfg, edge, 0, run)
    assert (a / "restraint.json").exists() and not (b / "restraint.json").exists()
    assert trajectory_file(b, 0).exists()
    assert check_endpoints(cfg, edge, 0) is None
    assert not (b / "restraint.json").exists()
    changed = cfg.model_copy(deep=True)
    changed.alchemy.septop_restraints.interactions.discard_ns = 0.0001
    with pytest.raises(WorkflowError, match="different SepTop"):
        check_leg_reuse(changed, edge, "complex", 0)
    pair = run_endpoints(cfg, edge, 0, run)
    assert pair == check_endpoints(cfg, edge, 0)
    assert sources == [ends[s]["system_xml"] for s in ("a", "b")]
    assert pair["a"]["origin"]["seed"] != pair["b"]["origin"]["seed"]
    assert all((root / name).exists() for root in (a, b) for name in ("interactions.json", "interactions.csv"))
    built = build_leg(cfg, edge, "complex", selections=pair)
    h = built.hybrid
    for side, atom_map, ligand in (("a", h.a_to_hybrid, h.atoms_a), ("b", h.b_to_hybrid, h.atoms_b)):
        record = json.loads((job.leg_dir / f"septop_{side}" / "restraint.json").read_text())
        assert record["info"]["md"]["frames_analysed"] == 20
        physical = BoreschRestraint.from_dict(record["restraint"])
        mapped = BoreschRestraint.from_dict(built.septop[f"restraint_{side}"])
        assert mapped == workflow.restraint_in_system(physical, atom_map)
        assert set(mapped.guest_atoms) <= set(ligand)
        assert set(mapped.host_atoms) <= set(built.prep["protein"])
    # The B numbering in the physical System must actually change in the hybrid.
    assert pair["b"]["restraint"]["guest_atoms"] != built.septop["restraint_b"]["guest_atoms"]
    assert built.septop["offset_kj_mol"] == pytest.approx(
        built.septop["release_a_kj_mol"] - built.septop["release_b_kj_mol"] + built.septop["symmetry_kj_mol"])
    digest = built.prep["septop_digest"]
    assert digest == workflow.record_digest(pair)
    assert hybrid_settings(cfg, "complex", edge, septop_digest=digest)["septop_digest"] == digest
    shutil.copytree(job.leg_dir, edge / "repeat_1" / "complex")
    with pytest.raises(WorkflowError, match="different SepTop"):
        check_endpoints(cfg, edge, 1)
    shutil.copyfile(a / "restraint.json", b / "restraint.json")
    with pytest.raises(WorkflowError, match="differs from the SepTop settings"):
        check_leg_reuse(cfg, edge, "complex", 0)
    (b / "restraint.json").write_text(json.dumps(pair["b"]))
    trajectory = trajectory_file(b, 0)
    original = trajectory.read_bytes()
    trajectory.write_bytes(original + b"changed")
    with pytest.raises(WorkflowError, match="differs from the SepTop settings"):
        check_leg_reuse(cfg, edge, "complex", 0)
    trajectory.write_bytes(original)
    np.savez(job.leg_dir / "equil.npz", septop_digest="other")
    with pytest.raises(WorkflowError, match="different SepTop"):
        check_leg_reuse(cfg, edge, "complex", 0)
    np.savez(job.leg_dir / "equil.npz", septop_digest=digest)
    assert check_endpoints(cfg, edge, 0) == pair
    (a / "restraint.json").unlink()
    with pytest.raises(WorkflowError, match="lacks SepTop"):
        check_leg_reuse(cfg, edge, "complex", 0)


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
