# ruff: noqa  (the reviewer's code, kept as it was written)
"""The reproductions of the review of 8913d6d of 2026-12-16 03:29 UTC (items 1-8), as the reviewer wrote them, four of
its files in one: a set stopped between the legs of an edge, the windows of a solvent leg reached through a link or
that failed, a record that keeps some legs of a unit, the two tables of an ABFE directory, the water read again, the
destination of freeze, the set-aside of a leg, and the cache of the charges."""
import pytest

pytestmark = pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")

# ---- r31_cross ----
import os, json, csv
from pathlib import Path
from types import SimpleNamespace
import pytest
from cufep import workflow
from cufep.rbfe import leg
from cufep.engine.leg import open_leg
from cufep.alchemy.schedule import fixed_schedule
from test_recovery_review_098f16a import _fixture
from test_recovery_review_830e8ff import _network_run

@pytest.mark.parametrize("when",["before","middle","after"])
def test_set(tmp_path,monkeypatch,when):
    from test_recovery_review_5c7d93b import _w_set
    from test_rbfe_network import _run_directory,_leg_result
    from cufep.benchmarks import configs
    from cufep.rbfe import run as net
    cfg,ls,index=_w_set(tmp_path,monkeypatch)
    monkeypatch.setattr(configs,'_check_and_record',lambda *a,**kw:None)
    _run_directory(tmp_path,{'a~b':(-12.,-10.5)})
    done=[]
    def run(j):
        data=dict(_leg_result(1. if j.leg=="solvent" else 6.),**j.identity())
        workflow.write_leg_result(j.leg_dir,data)
        done.append(j.leg)
        return data
    monkeypatch.setattr(leg,'run_hybrid_leg',run)
    original=leg.run_hybrid_leg_safe
    def stop(j):
        if when=="before" or (when=="middle" and j.leg=="complex"):
            raise KeyboardInterrupt()
        result=original(j)
        if len(done)==2: raise KeyboardInterrupt()
        return result
    monkeypatch.setattr(leg,'run_hybrid_leg_safe',stop)
    with pytest.raises(KeyboardInterrupt): configs._run_files(tmp_path,index,None,lambda _:None)
    ddg=net.analyse_directory(tmp_path)['edges'][0].get('ddg')
    assert ddg is None or ddg==pytest.approx({"before":-1.5,"middle":None,"after":5.}[when]),(when,done,workflow.units_not_run(tmp_path),ddg)

@pytest.mark.parametrize("record",["normal","partial"])
@pytest.mark.parametrize("missing",["ok","missing","bad"])
def test_partner(tmp_path,monkeypatch,record,missing):
    net,cfg,done=_network_run(tmp_path,monkeypatch)
    path=tmp_path/"edges/a~b/repeat_0/complex/result.json"
    if record=="partial":
        workflow.NotRunRecord({"a~b":"stopped"},{"a~b":{(0,"solvent")}}).write(tmp_path)
    if missing=="missing": path.rename(tmp_path/"saved")
    if missing=="bad": path.write_text("{")
    try:
        net.run_rbfe(cfg,log=lambda _:None,experiment={},only_edges=["a~b"],only_legs=["solvent"])
    except workflow.WorkflowError as exc:
        assert not done and missing!="ok",(record,missing,done,str(exc))
        return
    vals=[e.get("ddg") for e in json.loads((tmp_path/"summary.json").read_text())["edges"]]
    assert missing=="ok" and vals[0] is not None,(record,missing,done,vals,workflow.units_not_run(tmp_path))

@pytest.mark.parametrize("record",["normal","partial","whole"])
def test_temp(tmp_path,monkeypatch,record):
    import cufep.run as driver
    from test_workflow import _leg_result
    out,a,b,done,module,func,invoke,rows=_fixture("abfe",tmp_path,monkeypatch)
    d=out/a/"repeat_0/complex"
    workflow.write_leg_result(d,dict(_leg_result(4.184),temperature_K=315.0))
    if record!="normal":
        workflow.NotRunRecord({a:"stopped"},{a:{(0,"solvent")}} if record=="partial" else {}).write(out)
    refreshed=[]
    monkeypatch.setattr(driver,"refresh_leg_result",lambda d,*a,**k:refreshed.append(d.name) or "current")
    try:
        rr=invoke([a],["solvent"])
    except workflow.WorkflowError as e:
        assert not done and record!="whole",(record,done,str(e))
        return
    row=next(s for s in rr if s["ligand"]==a)
    assert record=="whole" and row.get("dg_bind") is None,(record,done,refreshed,row.get("dg_bind"),row.get("warnings"))

@pytest.mark.parametrize("case",["normal","missing","old"])
def test_csv(tmp_path,monkeypatch,case):
    out,a,b,done,module,func,invoke,rows=_fixture("abfe",tmp_path,monkeypatch)
    invoke([b])
    table=out/"summary.csv"
    def val():
        return next(r[1] for r in csv.reader(table.read_text().splitlines()) if r[0]==b)
    orig=val()
    assert float(orig)==pytest.approx(-1.)
    if case=="missing": (out/"summary.json").rename(tmp_path/"saved")
    if case=="old": (out/"summary.json").write_text("[]")
    p=out/b/"repeat_0/complex/result.json"
    p.rename(tmp_path/"result")
    p.symlink_to(tmp_path/"result")
    done.clear()
    try: invoke([a])
    except workflow.WorkflowError: pass
    assert val()==orig,(case,b,orig,val(),done)

@pytest.mark.parametrize("case",["normal","prior","restarting","link","held-link","held"])
def test_solvent(tmp_path,monkeypatch,case):
    net,cfg,done=_network_run(tmp_path,monkeypatch)
    cfg.lambda_schedule.adaptive.legs="solvent"
    edge=tmp_path/"edges/a~b"
    sol=edge/"repeat_0/solvent"
    cpx=edge/"repeat_0/complex"
    for d in [sol,cpx]:
        fixed_schedule(leg.STAGES,{s:3 for s in leg.STAGES},rest2_scale=cfg.sampling.rest2.scale).save(d/"schedule.yaml")
        (d/"start_configs.npz").write_bytes(b"prior")
    if case=="prior": workflow.write_leg_error(sol,"prior failure",drop_result=False)
    if case=="restarting":
        (sol/"result.json").rename(tmp_path/"saved")
        (sol/"error.json").write_text(json.dumps({"error":"old","new_process":True}))
    if "link" in case:
        sol.rename(tmp_path/"separate")
        sol.symlink_to(tmp_path/"separate",target_is_directory=True)
    if "held" in case: workflow.record_units_not_run(tmp_path,[],{"a~b":"not run"})
    waits,read,errors=[],[],[]
    ctrl=SimpleNamespace(leg_ended=lambda p:None,leg_of_this_run=lambda p:False,serial=lambda:None)
    def sleep(s):
        if s==leg.WAIT_SECONDS: waits.append(s)
        if len(waits)>100: pytest.fail("over 100 waits")
    monkeypatch.setattr(leg.time,"sleep",sleep)
    f=leg.run_hybrid_leg
    def run(j):
        open_leg(j,cfg)
        try: read.append(len(leg._schedule_from_solvent(cfg,edge,0,lambda _:None,ctrl).states))
        except leg.SolventLegEnded as exc:
            errors.append(str(exc))
            raise
        return f(j)
    monkeypatch.setattr(leg,"run_hybrid_leg",run)
    try:
        net.run_rbfe(cfg,reschedule=True,log=lambda _:None,experiment={},only_edges=["a~b"],only_legs=["complex"])
    except workflow.WorkflowError as exc: errors.append(str(exc))
    archived=(cpx/"previous_1/schedule.yaml").exists()
    assert (read==[4] and done and not errors if case in ("normal","held") else
            not archived and not read and not done and not waits),(case,archived,read,done,len(waits),errors)

# ---- r31_side ----
import json, os
from pathlib import Path
from types import SimpleNamespace
import pytest
from cufep import workflow
from cufep.rbfe import leg
from cufep.alchemy.schedule import fixed_schedule

@pytest.mark.parametrize("mode",["normal","changed","link","omitted","top"])
def test_water(tmp_path,monkeypatch,mode):
    from cufep.rbfe.run import rewrite_results
    from test_rbfe_network import _run_directory,_with_moves
    _run_directory(tmp_path,{"a~b":(-12.,-10.5),"b~c":(-8.,-9.)})
    c=tmp_path/"edges/a~b/repeat_0/complex"
    (c/"result.json").write_text(json.dumps(_with_moves(-12.,None)|{"gcmc":{"insertions_accepted":[1]}}))
    h=c/"hrex"
    h.mkdir()
    path=h/"manifest.json"
    def data(mu):
        return json.dumps({"parts":[],"attrs":{"conditions":{"settings":{"gcmc":{"enabled":True,"excess_chemical_potential_kcal_per_mol":mu,"standard_volume_nm3":0.030345}}}}})
    path.write_text(data(-5.))
    assert rewrite_results(tmp_path)["dg"] is None
    if mode=="changed": path.write_text(data(-6.09))
    if mode in ("link","omitted","top"):
        path.rename(tmp_path/"prior")
        (tmp_path/"other").write_text(data(-6.09))
        path.symlink_to(tmp_path/"other")
    real=os.listdir
    hits=[]
    def ls(p):
        if mode in ("omitted","top") and p==(h if mode=="omitted" else c.parents[1]) and not hits:
            hits.append(1)
            return [] if mode=="omitted" else [s for s in real(p) if s!="repeat_0"]
        return real(p)
    monkeypatch.setattr(os,"listdir",ls)
    try: after=rewrite_results(tmp_path)
    except workflow.WorkflowError:
        assert mode!="normal"
        return
    assert after["dg"] is None,(mode,hits,after["edges"][0]["conditions"]["water_moves"],after["dg"]["values"])

@pytest.mark.parametrize("part",["normal","dest","parent","ancestor"])
def test_freeze(tmp_path,part):
    from cufep.benchmarks.runner import freeze_schedules
    d=tmp_path/"run/A/repeat_0/complex"
    d.mkdir(parents=True)
    (d/"schedule.yaml").write_text("current")
    other=tmp_path/"other"
    other.mkdir()
    base=tmp_path/"link"
    if part!="normal": base.symlink_to(other,target_is_directory=True)
    dest={"normal":base,"dest":base,"parent":base/"export","ancestor":base/"a/export"}[part]
    try: freeze_schedules("tyk2",tmp_path/"run",dest)
    except workflow.WorkflowError:
        assert part!="normal"
        return
    p=dest/"A/complex_r0.yaml"
    assert part=="normal" and p.is_file(),(part,str(p.resolve().relative_to(tmp_path)),p.read_text())

@pytest.mark.parametrize("case",["normal","schedule","both"])
def test_archive(tmp_path,monkeypatch,case):
    edge=tmp_path/"edges/a~b"
    sol=edge/"repeat_0/solvent"
    sol.mkdir(parents=True)
    fixed_schedule(leg.STAGES,{s:3 for s in leg.STAGES}).save(sol/"schedule.yaml")
    (sol/"start_configs.npz").write_bytes(b"old")
    (sol/"hrex").mkdir()
    (sol/"hrex/manifest.json").write_text("{}")
    workflow.begin_leg(sol)
    original=Path.stat
    hidden=[]
    def stat(p,*a,**k):
        if p.parent==sol and p.name not in hidden and case!="normal" and (
              p.name=="schedule.yaml" or (case=="both" and p.name=="start_configs.npz")):
            hidden.append(p.name)
            raise FileNotFoundError(2,"not visible")
        return original(p,*a,**k)
    with monkeypatch.context() as m:
        m.setattr(Path,"stat",stat)
        workflow.archive_leg(sol)
    read=[]
    if leg._windows_there(sol):
        ctrl=SimpleNamespace(leg_ended=lambda p:None,leg_of_this_run=lambda p:True,serial=lambda:None)
        read.append(len(leg._schedule_from_solvent(None,edge,0,lambda _:None,ctrl).states))
    workflow.archive_leg(sol)
    files=sorted(str(p.relative_to(sol)) for p in sol.rglob("*") if p.is_file())
    assert not read and not (sol/"previous_2").exists(),(case,hidden,read,files)

# ---- r31_abfe ----
import pytest
from cufep import workflow
from cufep.benchmarks import configs
from test_recovery_review_098f16a import _fixture

@pytest.mark.parametrize("when",["before","middle","after"])
def test_abfe_set(tmp_path,monkeypatch,when):
    out,a,b,done,module,func,invoke,rows=_fixture("abfe",tmp_path,monkeypatch)
    from cufep.config.auto import AutoReport
    from cufep.config.schema import Config
    from test_workflow import load_ligands
    from pathlib import Path
    cfg=Config.model_validate({"system":{"protein":str(tmp_path/"p.pdb"),"ligand":"l.sdf"},
        "output":{"dir":str(out)},"resources":{"gpus":[]},
        "sampling":{"repeats":1},"solvation":{"box_shape":"dodecahedron"}})
    index=dict(benchmark="demo",protocol="abfe",compounds=[dict(name=a)])
    ls=load_ligands(Path("benchmarks/tyk2/inputs/tyk2_ligands.sdf"))
    monkeypatch.setattr(configs,"load_files",lambda *args:(cfg,{a:cfg},{}))
    monkeypatch.setattr(configs,"_resolved",lambda *args:(cfg,AutoReport(),None,ls[:1]))
    monkeypatch.setattr(configs,"_check_and_record",lambda *args,**kw:None)
    monkeypatch.setattr(configs,"for_compound",lambda *args:cfg)
    monkeypatch.setattr(configs,"prepared_already",lambda *args:True)
    original=getattr(module,func)
    def stop(j):
        if when=="before" or (when=="middle" and len(done)==1): raise KeyboardInterrupt()
        result=original(j)
        if len(done)==2: raise KeyboardInterrupt()
        return result
    with monkeypatch.context() as m:
        m.setattr(module,func,stop)
        with pytest.raises(KeyboardInterrupt): configs._run_files(out,index,None,lambda _:None)
    saved=list(done)
    held=workflow.units_not_run(out)
    v=rows()[a]
    print(when,saved,held,v)
    assert len(saved)=={"before":0,"middle":1,"after":2}[when]
    if when=="middle": assert v is None,(saved,held,v)
    if when=="after": assert v==pytest.approx(-1.),(saved,held,v)

@pytest.mark.parametrize("prior",["whole","partial","normal"])
def test_abfe_temp(tmp_path,monkeypatch,prior):
    from test_workflow import _leg_result
    out,a,b,done,module,func,invoke,rows=_fixture("abfe",tmp_path,monkeypatch)
    workflow.write_leg_result(out/a/"repeat_0/complex",dict(_leg_result(4.184),temperature_K=315.0))
    if prior!="normal":
        workflow.NotRunRecord({a:"stopped"},{a:{(0,"solvent")}} if prior=="partial" else {}).write(out)
    original=workflow.run_leg
    def run(j):
        val=original(j)
        val["temperature_K"]=298.15
        workflow.write_leg_result(j.leg_dir,val)
        return val
    monkeypatch.setattr(workflow,"run_leg",run)
    try: row=next(r for r in invoke([a],["solvent"]) if r["ligand"]==a)
    except workflow.WorkflowError:
        assert not done and prior!="whole"
        return
    assert prior=="whole" and row.get("dg_bind") is None,(prior,done,row.get("dg_bind"),row.get("failed_legs"),row.get("warnings"))

# ---- r31_cache ----
import json
from types import SimpleNamespace
import numpy as np
import pytest
from cufep.prep.ligand import assign_partial_charges

@pytest.mark.parametrize("case",["current","missing-digest","missing-method","mismatch","legacy"])
def test_cache(tmp_path,monkeypatch,case):
    from openff.units import unit
    import openff.toolkit.utils as u
    monkeypatch.setattr(u,"AmberToolsToolkitWrapper",lambda:None)
    hits=[]
    def calc(*args,**kw):
        hits.append(1)
        mol.partial_charges=np.array([.2,-.2])*unit.elementary_charge
    mol=SimpleNamespace(assign_partial_charges=calc,conformers=[])
    lig=SimpleNamespace(name="L",formal_charge=0.,digest=lambda:"current",n_atoms=2,offmol=mol)
    p=tmp_path/"charges_am1bcc_current.json"
    data={"charges":[0.3,-0.3],"method":"am1bcc","digest":"current"}
    if case in ("legacy","missing-method"): data.pop("method")
    if case in ("legacy","missing-digest"): data.pop("digest")
    if case=="mismatch": data["digest"]="different"
    p.write_text(json.dumps(data))
    assign_partial_charges(lig,cache_dir=tmp_path)
    new=json.loads(p.read_text())
    assert len(hits)==int(case!="current") and new["method"]=="am1bcc" and new["digest"]=="current"
    assert new["charges"]==pytest.approx([.3,-.3] if case=="current" else [.2,-.2])
