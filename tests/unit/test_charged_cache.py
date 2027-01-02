"""Shared charge calculations are published only after every leg of a charged unit is prepared."""
from __future__ import annotations

import json
import pickle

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


def test_counterion_cache_skips_recomputation_only_after_both_legs_pass(tmp_path, monkeypatch):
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
    assert not cache.exists()
    for unit in ("one", "two"):
        prepare_ligand(cfg, load_ligands(cfg.system.ligand)[0], _protein(), tmp_path / unit, False, "cube")
        assert len(list(cache.glob("charges_*.json"))) == 1
    assert assigned == ["charged", "charged"]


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
    assert not cache.exists()
    for unit in ("forward", "reverse"):
        a, b = load_ligands(tmp_path / "ligands.sdf")
        if unit == "reverse":
            a, b = b, a
        prepare_edge(cfg, a, b, _protein(), tmp_path / unit, "cube")
        assert len(list(cache.glob("charges_*.json"))) == 2
    assert assigned == ["A", "B", "A", "B"]


def test_prefetched_charges_never_follow_links_or_publish_unused_molecules(tmp_path, monkeypatch):
    from test_abfe_charge import _case

    from cufep.prep.ligand import DeferredChargeCache, assign_partial_charges, prefetched
    from cufep.workflow import WorkflowError

    with monkeypatch.context() as inputs:
        _, a = _case(tmp_path, inputs, "C[NH3+]")
        _, b = _case(tmp_path, inputs, "[O-]C=O")
    hits = _count_assignments(monkeypatch)
    path = tmp_path / "cache"
    cache = DeferredChargeCache(path)
    for ligand in (a, b):
        assign_partial_charges(ligand, cache_dir=cache)
    assert not path.exists()
    with prefetched(pickle.loads(pickle.dumps(cache))) as received:
        # The first unit fails before publication. Only the second one succeeds.
        assign_partial_charges(b, cache_dir=DeferredChargeCache.for_unit(path))
        local = DeferredChargeCache.for_unit(path)
        assert local is received
        assert DeferredChargeCache.for_unit(tmp_path / "elsewhere") is not local
        assign_partial_charges(a, cache_dir=local)
        assert len(hits) == 2
        other = tmp_path / "untouched"
        other.mkdir()
        path.symlink_to(other, target_is_directory=True)
        with pytest.raises(WorkflowError, match="link"):
            local.publish()
        assert not list(other.iterdir())
        path.unlink()
        local.publish()
    assert DeferredChargeCache.for_unit(path) is not local
    file, = path.glob("charges_*.json")
    assert json.loads(file.read_text())["digest"] == a.digest()


def test_invalid_cache_path_and_corrupt_charges_are_checked_before_publication(tmp_path, monkeypatch):
    from test_abfe_charge import _case

    from cufep.prep.ligand import DeferredChargeCache, assign_partial_charges
    from cufep.workflow import WorkflowError

    with monkeypatch.context() as inputs:
        _, ligand = _case(tmp_path, inputs, "C[NH3+]")
    hits = _count_assignments(monkeypatch)
    filename = tmp_path / f"charges_am1bcc_{ligand.digest()}.json"
    cache = DeferredChargeCache(tmp_path)
    filename.mkdir()
    with pytest.raises(WorkflowError, match="charge cache file"):
        assign_partial_charges(ligand, cache_dir=cache)
    assert not hits
    filename.rmdir()
    bad = json.dumps({"method": "am1bcc", "digest": ligand.digest(), "charges": [10**400] * ligand.n_atoms})
    filename.write_text(bad)
    assign_partial_charges(ligand, cache_dir=cache)
    assert hits == [ligand.name] and filename.read_text() == bad
    cache.publish()
    assert sum(json.loads(filename.read_text())["charges"]) == pytest.approx(ligand.formal_charge)


def test_membrane_prefetch_transfers_charges_before_publication(tmp_path, monkeypatch):
    from cufep.benchmarks import configs, relative
    from cufep.prep.ligand import DeferredChargeCache, assign_partial_charges, prefetched
    from cufep.rbfe.run import ligands_of

    cfg = relative.benchmark_rbfe_config("a2a_charge_4o", "full")
    cfg.output.dir = tmp_path
    assigned = _count_assignments(monkeypatch)
    pending = configs.prefetch("rbfe", cfg.model_dump(mode="json"), lambda _: None)
    assert not (tmp_path / "cache").exists()
    with prefetched(pickle.loads(pickle.dumps(pending))):
        current = DeferredChargeCache.for_unit(tmp_path / "cache")
        for lig in ligands_of(cfg):
            assign_partial_charges(lig, cfg.forcefield.ligand_charges, cache_dir=current)
        assert len(assigned) == 2
        assert not (tmp_path / "cache").exists()
        current.publish()
    assert len(list((tmp_path / "cache").glob("charges_*.json"))) == 2
