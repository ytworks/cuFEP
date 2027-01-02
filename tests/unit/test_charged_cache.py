"""A computed charge vector is reusable even when solvent preparation fails later."""
from __future__ import annotations

import json

import pytest

pytestmark = pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields")


def _count_assignments(monkeypatch):
    from openff.toolkit import Molecule

    real, assigned = Molecule.assign_partial_charges, []

    def assign(mol, method, *args, **kwargs):
        if method != "am1bcc":
            return real(mol, method, *args, **kwargs)
        assigned.append(mol.name)
        return real(mol, "gasteiger")

    monkeypatch.setattr(Molecule, "assign_partial_charges", assign)
    return assigned


def test_counterion_cache_survives_a_missing_solvent_ion(tmp_path, monkeypatch):
    from test_abfe_charge import _case
    from test_rbfe_run import _protein

    from cufep.alchemy import counterion
    from cufep.prep.ligand import load_ligands
    from cufep.workflow import prepare_ligand

    with monkeypatch.context() as inputs:
        cfg, ligand = _case(tmp_path, inputs, "C[NH3+]")
    cfg.forcefield.ligand_charges = "am1bcc"
    cache = cfg.output.dir / "cache"
    assigned, select = _count_assignments(monkeypatch), counterion.select_ions

    def fail_second(*args):
        if min(args[4]) == 0:
            raise ValueError("missing solvent counterion")
        return select(*args)

    with monkeypatch.context() as fail:
        fail.setattr(counterion, "select_ions", fail_second)
        with pytest.raises(ValueError, match="missing solvent"):
            prepare_ligand(cfg, ligand, _protein(), tmp_path / "bad", False, "cube")
    assert not (tmp_path / "bad/prep/prep.json").exists()
    file, = cache.glob("charges_*.json")
    assert json.loads(file.read_text())["digest"] == ligand.digest()
    prepare_ligand(cfg, load_ligands(cfg.system.ligand)[0], _protein(), tmp_path / "bad", False, "cube")
    assert assigned == ["charged"]


@pytest.mark.needs("kartograf", "lomap")
def test_charged_edge_shares_the_cache_with_another_edge(tmp_path, monkeypatch):
    from test_rbfe_charge import _charged_pair
    from test_rbfe_run import _config, _protein

    from cufep.prep.ligand import load_ligands
    from cufep.rbfe import charge
    from cufep.rbfe.prep import prepare_edge

    cfg = _config(tmp_path, tmp_path / "out", "fixed")
    cfg.forcefield.ligand_charges = "am1bcc"
    cfg.alchemy.charge_change = "water_to_ion"
    cfg.solvation.padding_solvent_nm = 1.0
    with monkeypatch.context() as inputs:
        a, b = _charged_pair(tmp_path, inputs, "Oc1ccccc1")
    cache = cfg.output.dir / "cache"
    assigned = _count_assignments(monkeypatch)

    def refuse(*args):
        raise ValueError("no sites")

    with monkeypatch.context() as fail:
        fail.setattr(charge, "prepare_charge", refuse)
        with pytest.raises(ValueError, match="no sites"):
            prepare_edge(cfg, a, b, _protein(), tmp_path / "bad", "cube")
    assert not (tmp_path / "bad/prep/prep.json").exists()
    assert len(list(cache.glob("charges_*.json"))) == 2
    a, b = load_ligands(tmp_path / "ligands.sdf")
    prepare_edge(cfg, b, a, _protein(), tmp_path / "reverse", "cube")
    assert assigned == ["A", "B"]


def test_cache_link_appearing_during_charge_calculation_is_refused(tmp_path, monkeypatch):
    from openff.toolkit import Molecule
    from test_abfe_charge import _case

    from cufep.prep.ligand import assign_partial_charges
    from cufep.workflow import WorkflowError

    with monkeypatch.context() as inputs:
        _, a = _case(tmp_path, inputs, "C[NH3+]")
    path, other = tmp_path / "cache", tmp_path / "untouched"
    other.mkdir()
    real = Molecule.assign_partial_charges

    def assign(mol, method, *args, **kwargs):
        real(mol, "gasteiger")
        if path.exists():
            path.rmdir()
        path.symlink_to(other, target_is_directory=True)

    monkeypatch.setattr(Molecule, "assign_partial_charges", assign)
    with pytest.raises(WorkflowError, match="link"):
        assign_partial_charges(a, cache_dir=path)
    assert not list(other.iterdir())


def test_invalid_cache_path_and_corrupt_charges_are_checked_before_publication(tmp_path, monkeypatch):
    from test_abfe_charge import _case

    from cufep.prep.ligand import assign_partial_charges
    from cufep.workflow import WorkflowError

    with monkeypatch.context() as inputs:
        _, ligand = _case(tmp_path, inputs, "C[NH3+]")
    hits = _count_assignments(monkeypatch)
    filename = tmp_path / f"charges_am1bcc_{ligand.digest()}.json"
    filename.mkdir()
    with pytest.raises(WorkflowError, match="charge cache file"):
        assign_partial_charges(ligand, cache_dir=tmp_path)
    assert not hits
    filename.rmdir()
    bad = json.dumps({"method": "am1bcc", "digest": ligand.digest(), "charges": [10**400] * ligand.n_atoms})
    filename.write_text(bad)
    assign_partial_charges(ligand, cache_dir=tmp_path)
    assert hits == [ligand.name]
    assert sum(json.loads(filename.read_text())["charges"]) == pytest.approx(ligand.formal_charge)


def test_membrane_prefetch_populates_the_same_cache_as_the_run(tmp_path, monkeypatch):
    from cufep.benchmarks import configs, relative
    from cufep.prep.ligand import assign_partial_charges
    from cufep.rbfe.run import ligands_of

    cfg = relative.benchmark_rbfe_config("a2a_charge_4o", "full")
    cfg.output.dir = tmp_path
    assigned = _count_assignments(monkeypatch)
    assert configs.prefetch("rbfe", cfg.model_dump(mode="json"), lambda _: None) == "charges"
    assert len(list((tmp_path / "cache").glob("charges_*.json"))) == 2
    for lig in ligands_of(cfg):
        assign_partial_charges(lig, cfg.forcefield.ligand_charges, cache_dir=tmp_path / "cache")
    assert len(assigned) == 2
