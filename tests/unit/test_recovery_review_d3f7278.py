# ruff: noqa  (the reviewer's code, kept as it was written)
"""The reproductions of the review of d3f7278 (048bc20 to d3f7278), as the reviewer wrote them: a change of the record
of the samples of a complex leg whose result records the values of the water alone (the rule of the mover read from the
samples), and the re-read of the result that failed as the summary of a relative run was made again."""
import json
from pathlib import Path
import pytest
from cufep import workflow
from cufep.rbfe import run
from test_rbfe_network import _moves, _run_directory, _with_moves, RULE

@pytest.mark.parametrize("case", ["full", "partial", "samples"])
@pytest.mark.parametrize("action", ["write", "reuse"])
def test_origin(tmp_path,case,action):
    _run_directory(tmp_path,{"a~b":(-12.,-10.5),"b~c":(-8.,-9.)})
    c=tmp_path/"edges/a~b/repeat_0/complex"
    vals=_moves()
    if case!="full": vals.pop(RULE)
    if case=="samples": vals=None
    (c/"result.json").write_text(json.dumps(dict(_with_moves(-12.,vals),gcmc={"insertions_accepted":[1]})))
    (c/"hrex").mkdir()
    p=c/"hrex/manifest.json"
    def change(rule):
        p.write_text(json.dumps({"parts":[],"attrs":{"conditions":{"settings":{"gcmc":_moves(rule=rule)}}}}))
    change("turned with it")
    old=run.rewrite_results(tmp_path)
    assert old["edges"][0]["conditions"]["water_moves"][RULE]=="turned with it"
    change("left as they were")
    try:
        if action=="write":
            new=run.rewrite_results(tmp_path)
            seen=new["edges"][0]["conditions"]["water_moves"][RULE]
            print("published",case,seen,new["notes"])
        else:
            run.check_results_combined(tmp_path,[("a","b"),("b","c")],[("a","b")],["solvent"],1,left_out={})
    except workflow.WorkflowError:
        assert case!="full"
        return
    assert case=="full",(case,action,"accepted a change only in the sample record")

@pytest.mark.parametrize("fails",[0,1,3])
def test_check_after_read(tmp_path,monkeypatch,fails):
    _run_directory(tmp_path,{"a~b":(-12.,-10.5),"b~c":(-8.,-9.)})
    c=tmp_path/"edges/a~b/repeat_0/complex"
    result=c/"result.json"
    result.write_text(json.dumps(dict(_with_moves(-12.,None),gcmc={"insertions_accepted":[1]})))
    (c/"hrex").mkdir()
    def change(mu):
        (c/"hrex/manifest.json").write_text(json.dumps({"parts":[],"attrs":{"conditions":{"settings":{"gcmc":_moves(mu=mu)}}}}))
    change(-5.)
    assert run.rewrite_results(tmp_path)["dg"] is None
    change(-6.09)
    saved={n:(tmp_path/n).read_bytes() for n in ("summary.json","edges.csv","ligands.csv")}
    original=run.analyse_directory
    read=Path.read_text
    armed=[]
    hits=[]
    def after(*a,**kw):
        data=original(*a,**kw)
        armed.append(True)
        return data
    def fail(p,*a,**kw):
        if p==result and armed and len(hits)<fails:
            hits.append(1)
            raise OSError(5,"I/O error")
        return read(p,*a,**kw)
    monkeypatch.setattr(run,"analyse_directory",after)
    monkeypatch.setattr(Path,"read_text",fail)
    monkeypatch.setattr(workflow.time,"sleep",lambda _:None)
    try: new=run.rewrite_results(tmp_path)
    except workflow.WorkflowError:
        assert all((tmp_path/n).read_bytes()==v for n,v in saved.items())
        return
    changed=[n for n,v in saved.items() if (tmp_path/n).read_bytes()!=v]
    print("writes",len(hits),changed,new["dg"])
    assert not changed and new["dg"] is None,(hits,changed,new["dg"])
