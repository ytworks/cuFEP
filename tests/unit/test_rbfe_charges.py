"""Regression checks for the offline P3 charge comparison."""
import json

import numpy as np
import pytest

pytestmark = pytest.mark.needs("openff.toolkit", "rdkit")


@pytest.fixture
def p3(monkeypatch, repo):
    monkeypatch.syspath_prepend(str(repo / "spikes"))
    import rbfe_charges

    return rbfe_charges


def test_contact_scores_include_hydrogens_and_both_signs_only_beyond_two_bonds(p3):
    from rdkit import Chem

    mol = Chem.AddHs(Chem.MolFromSmiles("CC"))
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(i, (float(i), 0., 0.))
    mol.AddConformer(conf)
    # The two carbons are within two bonds of every H. Only H2-H5 and H2-H6 contribute.
    q = np.array([1., 1., 2., 0., 0., -3., 4., 0.])
    assert p3.contact_scores(mol, q)[0] == pytest.approx(2 * 3 / 3 + 2 * 4 / 4)


def test_selection_checks_symmetry_against_all_retained_conformers_without_moving_atoms(p3):
    from rdkit import Chem

    mol = Chem.MolFromSmiles("CCCC")
    a = [(0., 0., 0.), (1., 0., 0.), (2., 1., 0.), (2., 5., 1.)]
    b = [(float(i), 0., 0.) for i in range(4)]
    for points in (a, b, list(reversed(a))):
        conf = Chem.Conformer(4)
        for i, xyz in enumerate(points):
            conf.SetAtomPosition(i, xyz)
        mol.AddConformer(conf, assignId=True)
    assert p3.diverse(mol, {2: 3, 1: 2, 0: 2}) == [0, 1]
    np.testing.assert_array_equal(mol.GetConformer(2).GetPositions(), a[::-1])


def test_trial_averages_only_selected_conformers_and_validates_the_original_pose(p3, monkeypatch, tmp_path):
    from openff.toolkit import Molecule
    from openff.units import unit

    mol = Molecule.from_smiles("O")
    pose = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    mol.add_conformer(pose * unit.angstrom)
    ligand = p3.Ligand(name="water", offmol=mol)

    def select(lig, details):
        details.update(generator="ETKDGv3", seed=p3.SEED, requested=100, generated=4)
        details["selected"] = [dict(id=i, positions_A=(i * pose).tolist()) for i in (2, 3)]

    def assign(lig, method, cache_dir):
        # Charge vector depends on the actual coordinates sent to the wrapper.
        q = lig.positions_nm()[1, 0]
        lig.offmol.partial_charges = np.array([-2 * q, q, q]) * unit.elementary_charge

    monkeypatch.setattr(p3, "select_conformers", select)
    monkeypatch.setattr(p3, "assign_partial_charges", assign)
    details = {}
    q = p3.trial(ligand, tmp_path, details)
    assert q == pytest.approx([-.5, .25, .25])
    np.testing.assert_allclose(ligand.positions_nm(), pose / 10)
    assert mol.partial_charges is None
    (tmp_path / "set").mkdir()
    record = dict(p3.identity(ligand, "set"), trial=details, methods={p3.TRIAL: q.tolist()}, errors={})
    path = tmp_path / "set" / "water.json"
    path.write_text(json.dumps(record))
    np.testing.assert_array_equal(p3.charges_for(ligand, "set", p3.TRIAL, tmp_path), q)
    record["methods"][p3.TRIAL] = [-.6, .3, .3]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="mean"):
        p3.charges_for(ligand, "set", p3.TRIAL, tmp_path)
    # A zero mean is neutral, but SMIRNOFFTemplateGenerator would recompute the charges.
    details["selected"][1]["charges_e"] = (-np.array(details["selected"][0]["charges_e"])).tolist()
    record["methods"][p3.TRIAL] = [0., 0., 0.]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="recompute"):
        p3.charges_for(ligand, "set", p3.TRIAL, tmp_path)
    record["pose_nm"][0][0] += 1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="different input"):
        p3.charges_for(ligand, "set", p3.TRIAL, tmp_path)


def test_same_pose_dipole_and_missing_trial_are_reported_without_substitution(p3, tmp_path):
    record = dict(target="set", ligand="pair", pose_nm=[[1., 0., 0.], [2., 0., 0.]],
                  methods={"am1bcc": [-1., 1.], "am1bcc-nagl": [-.5, .5]}, errors={p3.TRIAL: "sqm failed"})
    with pytest.raises(SystemExit, match="Incomplete"):
        p3.summarize([record], tmp_path)
    result = json.loads((tmp_path / "summary.json").read_text())
    baseline, other = result["rows"]
    assert baseline["dipole_D"] == pytest.approx(48.0321)
    assert other["delta_dipole_D"] == pytest.approx(-24.01605)
    assert other["max_abs_dq_e"] == other["rms_dq_e"] == .5
    assert result["errors"]["set/pair"] == {p3.TRIAL: "sqm failed"}


@pytest.mark.needs("openmmforcefields", "kartograf", "lomap")
def test_trial_preparation_uses_saved_charges_at_both_ends_and_rejects_changed_inputs(p3, tmp_path):
    import openmm as mm
    import yaml
    from test_rbfe_run import _config, _protein, _same_graph_ligands

    from cufep.benchmarks.configs import prefetch
    from cufep.rbfe.config import load_rbfe_config
    from cufep.rbfe.prep import load_end_states, prepare_edge, prepared_edge
    from cufep.workflow import WorkflowError

    out = tmp_path / "run"
    ligands, original = _same_graph_ligands(tmp_path, out)
    data = _config(tmp_path, out, "fixed").model_dump(mode="json")
    path = tmp_path / "multiconformer.json"
    data["forcefield"].update(ligand_charges=p3.TRIAL, multiconformer_file=path.name)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(data))
    cfg = load_rbfe_config(config)
    edge = out / "edges" / "toluene~toluene2"
    bundle = dict(method=p3.TRIAL, target="pair", ligands={})
    for lig in ligands:
        q = (original[lig.name] * .5).tolist()
        selected = [dict(id=0, positions_A=(10 * lig.positions_nm()).tolist(), charges_e=q)]
        trial = dict(generator="ETKDGv3", seed=p3.SEED, requested=100, generated=1, selected=selected)
        bundle["ligands"][lig.name] = dict(p3.identity(lig, "pair"), trial=trial,
                                          methods={p3.TRIAL: q}, errors={})
    protein = _protein()
    with pytest.raises(WorkflowError, match="cannot use"):
        prepare_edge(cfg, *ligands, protein, edge, "cube")
    assert not edge.exists()  # neither a partial preparation nor a fallback to the existing pose cache
    path.write_text(json.dumps(bundle))
    data = cfg.model_dump(mode="json")
    data["membrane"]["enabled"] = True
    assert prefetch("rbfe", data, print) == "charges"
    prepare_edge(cfg, *ligands, protein, edge, "cube")
    for leg in ("complex", "solvent"):
        end = load_end_states(edge, leg)
        for label, lig in zip("ab", ligands):
            system = mm.XmlSerializer.deserialize(end[label]["system_xml"])
            nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
            actual = [nb.getParticleParameters(i)[0].value_in_unit(mm.unit.elementary_charge)
                      for i in end[label]["ligand"]]
            np.testing.assert_allclose(actual, original[lig.name] * .5, atol=1e-6)
    # A valid, newly supplied vector under the very same file name invalidates prepared systems.
    changed = bundle["ligands"]["toluene"]
    changed["methods"][p3.TRIAL] = changed["trial"]["selected"][0]["charges_e"] = original["toluene"].tolist()
    path.write_text(json.dumps(bundle))
    with pytest.raises(WorkflowError, match="other inputs or settings"):
        prepared_edge(cfg, *ligands, edge, "cube")
