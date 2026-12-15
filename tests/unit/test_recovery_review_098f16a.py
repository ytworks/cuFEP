# ruff: noqa: E401, E402, E501, E701, E702, E731, F401, I001, W293  (the reviewer's code, kept as it was written)
"""The reproductions of the review of 098f16a of 2026-12-15 16:52 UTC (items 1-8), as the reviewer wrote them, with
two earlier tests of the reviewer: a record of the units not run written ahead of a run that ran nothing, a stop that
kept units it had not touched or had settled, a link that took the free energy of a unit the run did not run out of
the tables, a link that gave the network the water of another calculation, a schedule frozen from a backup, and the
windows of the solvent leg. The mode ``miss`` of ``test_windows_generations`` is the one change: it expected the
complex leg to wait for windows newer than the start of the solvent leg after one start record could not be looked
at, a rule of the times of the files that the same review showed wrong (``gpu``, ``retry``) and that is gone. The
windows of a run before are now set aside before the process of the solvent leg starts
(``test_the_windows_a_run_determines_again_are_set_aside_before_any_other_leg_reads_them`` in test_scheduler.py),
and the windows there are taken whatever the start record says."""
from pathlib import Path
from types import SimpleNamespace
import pytest

from cufep import scheduler, workflow

from test_recovery_review_5c7d93b import _two_edges
import os,json,signal,multiprocessing

pytestmark = pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")

def _fixture(protocol,tmp_path,monkeypatch):
    if protocol=="rbfe":
        from cufep.rbfe import leg
        net,cfg,done=_two_edges(tmp_path,monkeypatch)
        out=tmp_path
        module,func=leg,"run_hybrid_leg_safe"
        
    else:
        from test_workflow import _leg_result, _a_run_of_some_legs, load_ligands, _write_ligand_legs
        import cufep.run as driver
        old=driver.run_jobs
        ls=load_ligands(Path("benchmarks/tyk2/inputs/tyk2_ligands.sdf"))
        driver,cfg,out,a=_a_run_of_some_legs(tmp_path,monkeypatch,ls,1)
        b=ls[1]
        (out/b.name/"prep").mkdir(parents=True)
        (out/b.name/"prep"/"prep.json").write_text('{"n_atoms_complex":10,"n_atoms_solvent":5}')
        base=driver.plan
        monkeypatch.setattr(driver,"plan",lambda cfg,log,ligands=None,pair=[a,b]:(*base(cfg,log)[:3],pair))
        _write_ligand_legs(out/a.name,[-5.])
        _write_ligand_legs(out/b.name,[-6.])
        workflow.record_exclusions_at_root(out,{out/"other"/"repeat_0"/"solvent":{"error":"earlier"}},[])
        done=[]
        def run(j):
            result=dict(_leg_result(4.184 if j.leg=="complex" else 0.,leg=j.leg),**j.identity())
            workflow.write_leg_result(j.leg_dir,result)
            done.append((j.name,j.leg))
            return result
        monkeypatch.setattr(driver,"run_jobs",old)
        monkeypatch.setattr(workflow,"run_leg",run)
        workflow.write_leg_result(out/a.name/"repeat_0"/"solvent",_leg_result(2*workflow.KCAL,leg="solvent"))
        workflow.record_units_not_run(out,[],{"other":"earlier"})
        module,func=workflow,"run_leg_safe"
        

    if protocol=="rbfe":
        a,b="a~b","b~c"
        def invoke(subset=None,legs=None):
            return net.run_rbfe(cfg,log=lambda _:None,experiment={},only_edges=subset,only_legs=legs)
        def rows():
            return {e["edge"]:e.get("ddg") for e in net.analyse_directory(out)["edges"]}
    else:
        a,b=a.name,b.name
        def invoke(subset=None,legs=None):
            return driver._run(cfg,out,False,lambda _:None,only_ligands=subset,only_legs=legs)
        def rows():
            return {s["ligand"]:s.get("dg_bind") for s in invoke([b])}
    return out,a,b,done,module,func,invoke,rows

@pytest.mark.parametrize("protocol",["rbfe","abfe"])
@pytest.mark.parametrize("fault",["once","triple","interrupt"])
def test_entry_marker_failure_preserves_existing_values(tmp_path,monkeypatch,protocol,fault):
    out,a,b,done,module,func,invoke,rows=_fixture(protocol,tmp_path,monkeypatch)
    baseline=workflow.units_not_run(out)
    write=workflow._write_json
    seen=[]
    def fail(path,data):
        if path==out/"not_run.json" and not done and len(seen)<({"once":1,"triple":3,"interrupt":1}[fault]):
            seen.append(1)
            if fault=="interrupt": raise KeyboardInterrupt()
            raise OSError(5,"first marker")
        return write(path,data)
    with monkeypatch.context() as m:
        m.setattr(workflow.time,"sleep",lambda _:None)
        m.setattr(workflow,"_write_json",fail)
        try:
            invoke()
        except (OSError,KeyboardInterrupt):
            assert not done
    if not done:
        held=workflow.units_not_run(out)
        assert held==baseline,(protocol,fault,len(seen),held,rows())
    else:
        assert len(done)==4

@pytest.mark.parametrize("protocol",["rbfe","abfe"])
@pytest.mark.parametrize("case",["before","middle","next","partial","control"])
def test_stop_does_not_exclude_untouched_or_complete_units(tmp_path,monkeypatch,protocol,case):
    out,a,b,done,module,func,invoke,rows=_fixture(protocol,tmp_path,monkeypatch)
    original=getattr(module,func)
    def child():
        def wrapped(j):
            if case=="partial":
                original(j)
            if len(done)=={"before":0,"middle":1,"next":2,"partial":1}[case]:
                (out/"when").write_text(str(done))
                signal.raise_signal(signal.SIGTERM)
            return original(j)
        setattr(module,func,wrapped)
        invoke([a],["solvent"]) if case=="partial" else invoke()
    if case!="control":
        p=multiprocessing.get_context("fork").Process(target=child)
        p.start()
        p.join(20)
        assert p.exitcode in (-15,143) and (out/"when").exists()
    held=workflow.units_not_run(out)
    if case in ("partial","control"):
        invoke([a],["solvent"])
        vals=rows()
        assert vals[a] is not None,(protocol,case,held,vals,done)
    else:
        masked=set(held)&{a,b}
        assert (b not in masked and (case=="middle" or a not in masked)),(protocol,case,(out/"when").read_text(),held,rows())

@pytest.mark.parametrize("point",["plain","result","note","outside"])
def test_network_unchanged_for_other_edge(tmp_path,monkeypatch,point):
    from cufep.rbfe import run as net,prep
    real=net.check_before_writing
    net,cfg,done=_two_edges(tmp_path,monkeypatch)
    monkeypatch.setattr(net,"check_before_writing",real)
    monkeypatch.setattr(prep,"prepared_edge",lambda *a:None)
    for k in ("check_pre_equilibrations","check_legs_have_their_windows","check_legs_reuse"):
        monkeypatch.setattr(net,k,lambda *a:None)
    net.rewrite_results(tmp_path)
    folder=tmp_path/"edges"/"a~b"
    initial={n:(tmp_path/n).read_bytes() for n in ("summary.json","edges.csv","ligands.csv")}
    if point=="result":
        path=folder/"repeat_0"/"complex"/"result.json"
        path.rename(tmp_path/"same")
        path.symlink_to(tmp_path/"same")
    if point=="note":
        (tmp_path/"note").write_text("notes only")
        (folder/"notes.txt").symlink_to(tmp_path/"note")
    if point=="outside":
        (folder/"repeat_999").symlink_to(folder/"repeat_0",target_is_directory=True)
    try:
        net.run_rbfe(cfg,log=lambda _:None,experiment={},only_edges=["b~c"])
    except workflow.WorkflowError:
        assert point=="result" and not done and all((tmp_path/n).read_bytes()==x for n,x in initial.items())
        return
    after=json.loads((tmp_path/"summary.json").read_text())
    vals=[e.get("ddg") for e in after["edges"]]
    changed=[n for n,x in initial.items() if (tmp_path/n).read_bytes()!=x]
    assert vals==pytest.approx([-1.5,7.]),(point,changed,vals,after["edges"][0].get("not_combined"))

@pytest.mark.parametrize("link",["no","other","outside"])
def test_preserve_unselected_ligand_plan(tmp_path,monkeypatch,link):
    out,a,b,done,module,func,invoke,rows=_fixture("abfe",tmp_path,monkeypatch)
    result=invoke([b])
    orig=next(r for r in result if r["ligand"]==b).get("dg_bind")
    if link!="no":
        (out/b/("notes" if link=="other" else "repeat_999")).symlink_to(out/b/"repeat_0",target_is_directory=True)
    after=next(r for r in invoke([a]) if r["ligand"]==b)
    assert orig is not None and after.get("dg_bind")==orig,(link,orig,after.get("dg_bind"),after.get("warnings"))

@pytest.mark.parametrize("link",["plain","linked"])
def test_do_not_reconstruct_network_with_alias_water(tmp_path,link):
    from cufep.rbfe.run import rewrite_results
    from cufep.sampling.storage import MANIFEST
    from test_rbfe_network import _run_directory,_with_moves
    _run_directory(tmp_path,{"a~b":(-12.,-10.5),"b~c":(-8.,-9.)})
    leg=tmp_path/"edges"/"a~b"/"repeat_0"/"complex"
    (leg/"result.json").write_text(json.dumps(_with_moves(-12.,None)|{"gcmc":{"insertions_accepted":[1]}}))
    (leg/"hrex").mkdir()
    path=leg/"hrex"/MANIFEST
    def data(mu):
        return json.dumps({"parts":[],"attrs":{"conditions":{"settings":{"gcmc":{"enabled":True,"excess_chemical_potential_kcal_per_mol":mu,"standard_volume_nm3":0.030345}}}}})
    path.write_text(data(-5.))
    summary=rewrite_results(tmp_path)
    assert summary["dg"] is None
    old=(tmp_path/"summary.json").read_bytes()
    if link=="linked":
        path.rename(tmp_path/"prior")
        (tmp_path/"elsewhere").write_text(data(-6.09))
        path.symlink_to(tmp_path/"elsewhere")
    try:
        after=rewrite_results(tmp_path)
    except workflow.WorkflowError:
        assert link=="linked" and (tmp_path/"summary.json").read_bytes()==old
        return
    assert after["dg"] is None,(link,after["dg"],after["edges"][0]["conditions"]["water_moves"])

@pytest.mark.parametrize("case",["normal","backup","dest"])
def test_no_old_schedule_copied(tmp_path,case):
    from cufep.benchmarks.runner import freeze_schedules
    run=tmp_path/"out"
    for r in (["repeat_0","repeat_0_backup"] if case=="backup" else ["repeat_0"]):
        d=run/"A"/r/"complex"
        d.mkdir(parents=True)
        (d/"schedule.yaml").write_text(r)
    dest=tmp_path/"export"
    if case=="dest":
        (tmp_path/"separate").mkdir()
        dest.symlink_to(tmp_path/"separate",target_is_directory=True)
    result=dest/"A"/"complex_r0.yaml"
    try:
        freeze_schedules("tyk2",run,dest)
    except workflow.WorkflowError:
        assert case!="normal" and not result.exists()
        return
    assert result.read_text()=="repeat_0" and case!="dest",(case,result.read_text())

@pytest.mark.parametrize("mode",["normal","cpu","gpu","retry","miss"])
def test_windows_generations(tmp_path,monkeypatch,mode):
    from cufep.rbfe import leg,run as net
    from cufep.alchemy.schedule import fixed_schedule
    import inspect
    edge=tmp_path/"edges"/"a~b"
    sol=edge/"repeat_0"/"solvent"
    sol.mkdir(parents=True)
    files=[sol/"schedule.yaml",sol/"start_configs.npz"]
    fixed_schedule(leg.STAGES,{s:3 for s in leg.STAGES}).save(files[0])
    files[1].write_bytes(b"prior")
    workflow.begin_leg(sol)
    marker=sol/workflow.STARTED_FILE
    started=marker.stat().st_mtime_ns
    for path in files: os.utime(path,ns=(started-1000000,started-1000000))
    cfg=SimpleNamespace(lambda_schedule=SimpleNamespace(mode="adaptive",adaptive=SimpleNamespace(legs="solvent")),sampling=SimpleNamespace(repeats=1))
    net.check_windows_of_the_solvent_leg(cfg,tmp_path,[("a","b")],["complex"] if mode!="retry" else None)
    waits=[]
    control=SimpleNamespace(leg_ended=lambda p:None,serial=lambda:None) if mode not in ("cpu","normal") else None
    def tick(s):
        if s!=leg.WAIT_SECONDS: return
        waits.append(s)
        if len(waits)>=10: pytest.fail(f"{mode}: 10 waits with no new producer of windows")
        if mode=="miss":
            fixed_schedule(leg.STAGES,{s:4 for s in leg.STAGES}).save(files[0])
            for p in files: os.utime(p,ns=(started+1000000,started+1000000))
    if mode=="miss":
        orig=Path.stat
        hit=[]
        def hide(p,*a,**kw):
            if p==marker and not hit:
                hit.append(1)
                raise FileNotFoundError(2,"transient")
            return orig(p,*a,**kw)
        monkeypatch.setattr(Path,"stat",hide)
    monkeypatch.setattr(leg.time,"sleep",tick)
    args={"again":mode!="normal"} if "again" in inspect.signature(leg._schedule_from_solvent).parameters else {}
    schedule=leg._schedule_from_solvent(cfg,edge,0,lambda _:None,control,**args)
    # (miss: the windows there are taken, whatever one look at the start record of the solvent leg gave: see the docstring of the module)
    assert len(schedule.states)==4,(mode,len(waits),len(schedule.states))

from test_workflow import _a_run_of_some_legs, _write_ligand_legs, load_ligands

@pytest.mark.parametrize("mode",["control","excluded","link"])
def test_no_refresh_behind_unselected_link(tmp_path,monkeypatch,mode):
    ligands=load_ligands(Path("benchmarks/tyk2/inputs/tyk2_ligands.sdf"))
    driver,cfg,out,a=_a_run_of_some_legs(tmp_path,monkeypatch,ligands,1)
    unit=out/a.name
    _write_ligand_legs(unit,[-2.])
    leg=unit/"repeat_0"/"complex"
    if mode=="link":
        copy=tmp_path/"independent"
        leg.rename(copy)
        leg.symlink_to(copy,target_is_directory=True)
    if mode!="control":
        workflow.record_units_not_run(out,[],{a.name:"not run earlier"})
    old=(leg/"result.json").read_bytes()
    from cufep.sampling.storage import LegStorage
    LegStorage(leg/"hrex",2,2).close()
    made=[]
    def calculate(d,*args,**kw):
        made.append(str(d))
        return dict(json.loads(old),delta_g_decouple=21.)
    monkeypatch.setattr(workflow,"result_from_samples",calculate)
    monkeypatch.setattr(driver,"refresh_leg_result",workflow.refresh_leg_result)
    rows=driver._run(cfg,out,False,lambda m:None,only_ligands=[a.name],only_legs=["solvent"])
    if mode=="control":
        assert made and (leg/"result.json").read_bytes()!=old
    else:
        assert rows[0].get("dg_bind") is None
        assert (leg/"result.json").read_bytes()==old and not (leg/"result.replaced.json").exists(),(mode,made)


@pytest.mark.parametrize("case",["held-link","not-run","control"])
def test_excluded_unselected_leg_interactions_never_modified(tmp_path,monkeypatch,case):
    ligands=load_ligands(Path("benchmarks/tyk2/inputs/tyk2_ligands.sdf"))
    driver,cfg,out,a=_a_run_of_some_legs(tmp_path,monkeypatch,ligands,1)
    unit=out/a.name
    _write_ligand_legs(unit,[-2.])
    leg=unit/"repeat_0"/"complex"
    if case=="held-link":
        other=tmp_path/"saved-run"
        leg.rename(other)
        leg.symlink_to(other,target_is_directory=True)
    else:
        other=leg
    if case!="control":
        workflow.record_units_not_run(out,[],{a.name:"missed earlier"})
    f=other/"interactions.png"
    f.write_bytes(b"previous interactions figure")
    rows=driver._run(cfg,out,False,lambda m:None,only_ligands=[a.name],only_legs=["solvent"])
    if case=="control":
        assert rows[0].get("dg_bind") is not None
        return
    assert rows[0].get("dg_bind") is None
    assert f.exists() and f.read_bytes()==b"previous interactions figure", (case,workflow.units_not_run(out),f.exists())
