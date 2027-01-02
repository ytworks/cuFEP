"""A failure to find charge compensation sites concerns one unit of a larger selection."""
from types import SimpleNamespace

import numpy as np
import openmm as mm
import openmm.app as app
import pytest

from cufep import workflow
from cufep.alchemy.charge import ChargeSiteError
from cufep.alchemy.counterion import select_ions


def test_counterion_selection_respects_structural_metal_in_input():
    topology, system, nb = app.Topology(), mm.System(), mm.NonbondedForce()
    system.addForce(nb)
    chain = topology.addChain()
    # Metal, ligand, then added ions. The farthest chloride from LIG alone is 0.2 nm from Zn.
    for res, element, q in (("ZN", app.element.zinc, 2), ("LIG", app.element.carbon, 1),
                            *(("CL", app.element.chlorine, -1),) * 3):
        topology.addAtom(element.symbol, element, topology.addResidue(res, chain))
        system.addParticle(element.mass)
        nb.addParticle(q, 0.3, 0.5)
    xyz = np.array([[4.2, 0., 0.], [0., 0., 0.], [4., 0., 0.], [2., 0., 0.], [1., 0., 0.]])
    record = select_ions(system, topology, xyz, 10. * np.eye(3), [1], 1, "amber14/tip3p.xml")
    assert record["atoms"] == [3]
    assert record["initial_separation_nm"] == pytest.approx([2.])


@pytest.mark.parametrize("bad", ["a~b", "b~c"])
def test_rbfe_accumulates_despite_unavailable_site(tmp_path, monkeypatch, bad):
    from test_recovery_review_5c7d93b import _two_edges

    from cufep.rbfe import prep

    driver, cfg, done = _two_edges(tmp_path, monkeypatch)
    for lig in driver.ligands_of(cfg):
        lig.formal_charge = 1
    real = prep.prepare_edge
    good = "a~b" if bad == "b~c" else "b~c"

    def prepare(cfg, a, b, *args):
        if prep.edge_name(a.name, b.name) == bad:
            raise ChargeSiteError("no suitable bulk water")
        return real(cfg, a, b, *args)

    with monkeypatch.context() as m:
        m.setattr(prep, "prepare_edge", prepare)
        summary = driver.run_rbfe(cfg, log=lambda _: None, experiment={})
    assert {name for name, _ in done} == {good}
    assert summary["failed_in_this_run"] and "bulk water" in summary["not_run"][bad]
    for report in (summary, driver.analyse_directory(tmp_path)):
        assert [row["edge"] for row in report["edges"] if "ddg" in row] == [good]
    done.clear()
    retry = driver.run_rbfe(cfg, only_edges=[bad], log=lambda _: None, experiment={})
    assert {name for name, _ in done} == {bad}
    assert all("ddg" in row for row in retry["edges"])
    assert not workflow.units_not_run(tmp_path)


def test_abfe_accumulates_despite_missing_counterion(tmp_path, monkeypatch):
    from test_workflow import _a_run_of_some_legs, _write_ligand_legs

    ligands = [SimpleNamespace(name=name, formal_charge=1, properties={}) for name in ("a", "b", "c")]
    driver, cfg, out, _ = _a_run_of_some_legs(tmp_path, monkeypatch, ligands, 1)
    cfg.alchemy.charge_change = "counterion"
    _write_ligand_legs(out / "b", [-2.])
    for name in ("b", "c"):
        (out / name / "prep").mkdir(parents=True, exist_ok=True)
        (out / name / "prep/prep.json").write_bytes((out / "a/prep/prep.json").read_bytes())
    monkeypatch.setattr(driver, "check_before_writing", lambda *a, **kw: None)
    monkeypatch.setattr(driver, "check_before_jobs", lambda *a: None)
    resolved, report, protein, _ = driver.plan(cfg, print)
    planned = (resolved, report, protein, ligands)
    real = driver.prepare_ligand

    def prepare(cfg, lig, *args):
        if lig.name == "b":
            raise ChargeSiteError("need 1 Cl")
        return real(cfg, lig, *args)

    with monkeypatch.context() as m:
        m.setattr(driver, "prepare_ligand", prepare)
        summary = driver._run(cfg, out, False, lambda _: None, planned=planned)
    assert [r["ligand"] for r in summary if r.get("dg_bind") is not None] == ["a", "c"]
    assert "need 1 Cl" in workflow.units_not_run(out)["b"]
    assert any("need 1 Cl" in line for line in driver.failed_legs(summary))
    retry = driver._run(cfg, out, False, lambda _: None, only_ligands=["b"], planned=planned)
    assert retry[1].get("dg_bind") is not None
    assert not workflow.units_not_run(out)
