# ruff: noqa  (the reviewer's code, kept as it was written)
"""The reproductions of the independent review of 830e8ff, as the reviewer wrote them: the run of the solvent leg of an
edge left out as a whole, whose complex leg holds a link that no combination reads, and one failed read of the summary
of an ABFE directory that let a link take the free energy of a ligand the run did not run out of the tables."""
import json
from pathlib import Path

import pytest

from cufep import workflow
from test_recovery_review_5c7d93b import _two_edges

pytestmark = pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")


def _network_run(tmp_path, monkeypatch):
    from cufep.rbfe import prep
    from cufep.rbfe import run as net0
    real = net0.check_before_writing
    net, cfg, done = _two_edges(tmp_path, monkeypatch)
    monkeypatch.setattr(net, "check_before_writing", real)
    monkeypatch.setattr(prep, "prepared_edge", lambda *a: None)
    for k in ("check_pre_equilibrations", "check_legs_have_their_windows", "check_legs_reuse"):
        monkeypatch.setattr(net, k, lambda *a: None)
    net.rewrite_results(tmp_path)
    return net, cfg, done


@pytest.mark.parametrize("link", ["none", "inside_complex"])
def test_whole_left_out_edge_run_of_its_solvent_leg_refused_after_its_jobs(tmp_path, monkeypatch, link):
    """a~b is left out as a whole (a set stopped in it; a run of 381593e stopped), the summary still holds its ddG.
    The run of its solvent leg alone passes check_before_writing (the complex leg of an edge left out as a whole is
    'kept out, never read' and skipped), runs the job, and then write_results refuses because edge_result reads the
    complex leg after all."""
    net, cfg, done = _network_run(tmp_path, monkeypatch)
    stored = json.loads((tmp_path / "summary.json").read_text())
    assert [e.get("ddg") for e in stored["edges"]][0] is not None
    workflow.record_units_not_run(tmp_path, [], {"a~b": "the set was stopped in its run"})
    if link == "inside_complex":
        hrex = tmp_path / "edges" / "a~b" / "repeat_0" / "complex" / "hrex"
        hrex.mkdir(exist_ok=True)
        (tmp_path / "elsewhere.json").write_text("{}")
        (hrex / "manifest.json").unlink(missing_ok=True)
        (hrex / "manifest.json").symlink_to(tmp_path / "elsewhere.json")
    try:
        net.run_rbfe(cfg, log=lambda _: None, experiment={}, only_edges=["a~b"], only_legs=["solvent"])
    except workflow.WorkflowError as exc:
        held = workflow.units_not_run(tmp_path)
        assert not done, (f"refused AFTER its job ran: done={done}; not_run={held}; "
                          f"summary unchanged={json.loads((tmp_path / 'summary.json').read_text()) == stored}; "
                          f"{str(exc)[:300]}")
        return
    assert done == [("a~b", "solvent")]


@pytest.mark.parametrize("fault", ["none", "one_failed_read"])
def test_one_failed_read_of_the_summary_lets_a_link_take_a_ligand_out_of_the_tables(tmp_path, monkeypatch, fault):
    """ligands_with_a_value reads summary.json once with a bare read_text: one OSError is taken for 'no ligand has a
    value', the link check of the ligands the run does not run is skipped, and the summary is written again without
    the free energy of b (not as every record is read, _confirmed_look)."""
    import pathlib
    from test_recovery_review_098f16a import _fixture
    out, a, b, done, module, func, invoke, rows = _fixture("abfe", tmp_path, monkeypatch)
    invoke([b])
    before = {s["ligand"]: s.get("dg_bind") for s in json.loads((out / "summary.json").read_text())}
    assert before[b] is not None
    leg = out / b / "repeat_0" / "complex"
    (tmp_path / "elsewhere.json").write_text("{}")
    (leg / "notes.json").symlink_to(tmp_path / "elsewhere.json")
    real = pathlib.Path.read_text
    seen = []

    def read_text(self, *args, **kw):
        if fault == "one_failed_read" and self.name == "summary.json" and not seen:
            seen.append(1)
            raise OSError(5, "Input/output error")
        return real(self, *args, **kw)

    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    try:
        invoke([a])
    except workflow.WorkflowError:
        after = {s["ligand"]: s.get("dg_bind") for s in json.loads(real(out / "summary.json"))}
        assert after[b] == before[b]
        return
    after = {s["ligand"]: s.get("dg_bind") for s in json.loads(real(out / "summary.json"))}
    assert after[b] == before[b], (fault, before, after, done)
