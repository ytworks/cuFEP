"""Charge preparation uses the ordinary direct-run errors, records and live logging."""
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
def test_site_error_stops_a_direct_run_before_any_jobs_or_exclusions(tmp_path, monkeypatch, bad):
    from test_recovery_review_5c7d93b import _two_edges

    from cufep.rbfe import prep

    driver, cfg, done = _two_edges(tmp_path, monkeypatch)
    for lig in driver.ligands_of(cfg):
        lig.formal_charge = 1
    record = tmp_path / "not_run.json"
    before = record.read_bytes()
    previous = {p: p.read_bytes() for p in tmp_path.rglob("result.json")}
    real = prep.prepare_edge
    attempted = []

    def prepare(cfg, a, b, *args):
        name = prep.edge_name(a.name, b.name)
        attempted.append(name)
        if name == bad:
            raise ChargeSiteError("no suitable counterion")
        return real(cfg, a, b, *args)

    with monkeypatch.context() as m:
        m.setattr(prep, "prepare_edge", prepare)
        with pytest.raises(ChargeSiteError, match="no suitable counterion"):
            driver.run_rbfe(cfg, experiment={})
    assert attempted == (["a~b"] if bad == "a~b" else ["a~b", "b~c"])
    assert not done
    assert record.read_bytes() == before
    assert previous and all(p.read_bytes() == data for p, data in previous.items())
    assert "no suitable counterion" in (tmp_path / "cufep.log").read_text()
    driver.run_rbfe(cfg, only_edges=[bad], experiment={})
    assert {name for name, _ in done} == {bad}


def test_charged_ligand_failure_keeps_live_log_and_previous_exclusions(tmp_path, monkeypatch):
    from test_workflow import _a_run_of_some_legs

    ligands = [SimpleNamespace(name=name, formal_charge=1, properties={}) for name in ("a", "b")]
    driver, cfg, out, _ = _a_run_of_some_legs(tmp_path, monkeypatch, ligands, 1)
    cfg.alchemy.charge_change = "counterion"
    monkeypatch.setattr(driver, "check_before_writing", lambda *a, **kw: None)
    monkeypatch.setattr(driver, "check_before_jobs", lambda *a: None)
    resolved, report, protein, _ = driver.plan(cfg, print)
    log = out / "cufep.log"
    seen = []

    def prepare(cfg, lig, protein, directory, membrane, box, emit):
        emit(f"preparing {lig.name}")
        seen.append(log.exists() and f"preparing {lig.name}" in log.read_text())
        raise ChargeSiteError("need 1 Cl")

    monkeypatch.setattr(driver, "prepare_ligand", prepare)
    with pytest.raises(ChargeSiteError, match="need 1 Cl"):
        driver._run(cfg, out, False, None, planned=(resolved, report, protein, ligands))
    assert not (out / "not_run.json").exists()
    assert seen == [True] and "need 1 Cl" in log.read_text()


def test_charged_refusal_records_the_attempt_without_replacing_the_run(tmp_path, monkeypatch):
    from test_workflow import _a_run_of_some_legs

    ligands = [SimpleNamespace(name="a", formal_charge=1, properties={})]
    driver, cfg, out, _ = _a_run_of_some_legs(tmp_path, monkeypatch, ligands, 1)
    cfg.alchemy.charge_change = "counterion"
    original = out / "resolved_config.yaml"
    original.write_text("previous run")

    def refuse(*args):
        raise workflow.WorkflowError("incompatible preparation")

    monkeypatch.setattr(driver, "check_ligand", refuse)
    with pytest.raises(workflow.WorkflowError, match="incompatible preparation"):
        driver._run(cfg, out, False, None)
    assert original.read_text() == "previous run"
    assert "counterion" in (out / "resolved_config.refused.yaml").read_text()
    assert "incompatible preparation" in (out / "cufep.log").read_text()
