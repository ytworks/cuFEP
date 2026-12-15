# ruff: noqa: E501, E731  (the reviewer's code, kept as it was written)
"""The reproductions of the reviews of 97b74b9 (PR #36, the comments of 2026-12-15 15:57 UTC, items 1-11, and 16:03
UTC, items 12-27), as the reviewer wrote them: links in the repeats, legs and results of a unit a combination reads
and in what a command writes (configs/, the lock, the log, frozen schedules, the cache of charges), a path that cannot
be looked at, what a stop of a run of its own leaves where no record can be read or written, the end of a job the
scheduler stops, an earlier result beside an error of the same time, and a release interrupted once."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import job_doubles
import pytest
from test_rbfe_network import _run_directory
from test_recovery_faults import _job, _legs_in_full, _root_record_unreadable_when, _set
from test_recovery_review_5c7d93b import _two_edges

from cufep import scheduler, workflow

pytestmark = pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")


@pytest.mark.parametrize("where",["plain","unit","repeat","leg","file"])
def test_unselected_nested_abfe(tmp_path,monkeypatch,where):
    from cufep.benchmarks import configs
    out,a,b=_set(tmp_path)
    _legs_in_full(a,SimpleNamespace(sampling=SimpleNamespace(repeats=3)),out)
    if where=="plain":
        _legs_in_full(b,SimpleNamespace(sampling=SimpleNamespace(repeats=3)),out)
    elif where=="unit":
        (out/b).symlink_to(out/a,target_is_directory=True)
    else:
        for r in range(3):
            for leg in ("complex","solvent"):
                rel=Path(f"repeat_{r}") if where=="repeat" else Path(f"repeat_{r}")/leg
                if where=="file":
                    rel=rel/"result.json"
                (out/b/rel).parent.mkdir(parents=True,exist_ok=True)
                (out/b/rel).symlink_to(out/a/rel,target_is_directory=where!="file")
                if where=="repeat":
                    break
    if where not in ("plain","unit"):
        (out/b/"result.json").write_text('{"ligand":"previous"}')
    monkeypatch.setattr(configs,"prepared_already",lambda *a:True)
    monkeypatch.setattr(configs,"RUN_COMPOUND",lambda *a,**kw:[])
    rows,_=configs.run_files(out,only=[a],log=lambda m:None)
    values={s["ligand"]:s.get("dg_bind") for s in rows if s["ligand"] in (a,b)}
    assert values[a] is not None
    if where=="plain":
        assert values[b] is not None
    else:
        saved=json.loads((out/b/"result.json").read_text())
        assert values[b] is None and saved["ligand"]==(a if where=="unit" else "previous"),(where,values,saved["ligand"],saved.get("dg_bind"))

@pytest.mark.parametrize("where",["plain","unit","repeat","leg","file"])
def test_unselected_nested_rbfe(tmp_path,where):
    from cufep.rbfe import run as net
    _run_directory(tmp_path,{"a~b":(-12.,-10.5),"b~c":(-8.,-9.)})
    a,b=[tmp_path/"edges"/n for n in ("a~b","b~c")]
    if where!="plain":
        for leg in ("complex","solvent"):
            rel=Path(".") if where=="unit" else Path("repeat_0")
            if where in ("leg","file"):
                rel=rel/leg
            if where=="file":
                rel=rel/"result.json"
            (a/rel).rename(tmp_path/("old-"+leg))
            (a/rel).symlink_to(b/rel,target_is_directory=where!="file")
            if where in ("unit","repeat"):
                break
    vals=[e.get("ddg") for e in net.analyse_directory(tmp_path)["edges"]]
    assert vals==pytest.approx([-1.5 if where=="plain" else None,1.]),(where,vals)

@pytest.mark.parametrize("where",["plain","local","root","missing","bad","unreadable-root"])
def test_root_only_exclusion_does_not_falsely_refuse_b(tmp_path,monkeypatch,where):
    from cufep.rbfe import prep
    from cufep.rbfe import run as net
    real=net.check_before_writing
    net,cfg,done=_two_edges(tmp_path,monkeypatch)
    monkeypatch.setattr(net,"check_before_writing",real)
    monkeypatch.setattr(prep,"prepared_edge",lambda *a:None)
    for k in ("check_pre_equilibrations","check_legs_have_their_windows","check_legs_reuse"):
        monkeypatch.setattr(net,k,lambda *a:None)
    net.rewrite_results(tmp_path)
    leg=tmp_path/"edges"/"a~b"/"repeat_0"/"complex"
    if where=="root":
        workflow.record_exclusions_at_root(tmp_path,{leg:{"error":"not writable"}},[])
        assert (leg/"result.json").exists() and workflow.leg_state(leg)[0]=="failed"
        assert net.analyse_directory(tmp_path)["edges"][0].get("ddg") is None
    elif where=="local":
        workflow.record_not_run(leg.parent.parent,0,"complex","not run earlier")
    elif where=="missing":
        (leg/"result.json").unlink()
    elif where=="bad":
        (leg/"result.json").write_text("{")
    elif where=="unreadable-root":
        (tmp_path/workflow.ROOT_EXCLUSIONS).write_text("{")
    monkeypatch.setattr(workflow.time,"sleep",lambda _:None)
    def run():
        net.run_rbfe(cfg,log=lambda m:None,experiment={},only_edges=["b~c"])
    if where in ("missing","bad","unreadable-root"):
        with pytest.raises(workflow.RootRecordError if where=="unreadable-root" else workflow.WorkflowError):
            run()
        assert not done
    else:
        run()
        assert done==[("b~c","solvent"),("b~c","complex")]
        assert [e.get("ddg") for e in net.analyse_directory(tmp_path)["edges"]]==pytest.approx([-1.5 if where=="plain" else None,7.])

@pytest.mark.parametrize("slots",[1,2])
def test_final_error_before_second_start(tmp_path,monkeypatch,slots):
    first="other-error"
    import multiprocessing as mp
    out=tmp_path/"run"
    jobs=[_job(out,n) for n in (first,"other-0")]
    armed,injected,returned=[],[],[]
    _root_record_unreadable_when(monkeypatch,out/workflow.ROOT_EXCLUSIONS,armed,injected)
    real_begin,real_record=scheduler.begin_leg,scheduler.record_ended_job
    def begin(leg_dir,job=None,start_id=None):
        if job is jobs[1]:
            for proc in mp.active_children():
                proc.join(15)
                assert proc.exitcode==0
            assert (jobs[0].leg_dir/("result.json" if first=="fault-0" else "error.json")).exists()
            armed.append(1)
        return real_begin(leg_dir,job,start_id)
    def record(job,code,*a,**kw):
        data=real_record(job,code,*a,**kw)
        returned.append((job.name,code,"error" in data,scheduler.starts_again(data),data.get("start_id")==job.start_id))
        return data
    monkeypatch.setattr(scheduler,"begin_leg",begin)
    monkeypatch.setattr(scheduler,"record_ended_job",record)
    monkeypatch.setattr(scheduler,"JOB_FUNCTION",job_doubles.faulting_job)
    with pytest.raises(workflow.RootRecordError) as error:
        scheduler.run_jobs(jobs,[0,1],log=lambda m:None,mps=False,max_running=slots)
    assert len(injected)==3 and returned==[(first,0,True,False,True)],(injected,returned)
    batch,current=workflow.split_at_a_stop(error.value,jobs)
    left=workflow.units_a_stop_leaves_mixed([(j.name,j.repeat,j.leg) for j in jobs],[batch],current)
    assert not left,(slots,returned,left)

@pytest.mark.parametrize("protocol",["abfe","rbfe"])
def test_transient_lstat_on_linked_hrex(tmp_path,monkeypatch,protocol):
    from test_workflow import _a_run_of_some_legs, load_ligands

    from cufep.sampling.storage import LegStorage
    target=tmp_path/"independent"
    target.mkdir()
    if protocol=="abfe":
        ligands=load_ligands(Path("benchmarks/tyk2/inputs/tyk2_ligands.sdf"))
        driver,cfg,out,a=_a_run_of_some_legs(tmp_path,monkeypatch,ligands,1)
        path=out/a.name/"repeat_0"/"solvent"/"hrex"
        check=lambda:driver.check_before_writing(cfg,[a],[(a.name,0,"solvent")],out,False,lambda m:None)
    else:
        from cufep.rbfe import prep
        from cufep.rbfe import run as net
        out=tmp_path/"out"
        path=out/"edges"/"a~b"/"repeat_0"/"solvent"/"hrex"
        monkeypatch.setattr(prep,"prepared_edge",lambda *a:None)
        for k in ("check_pre_equilibrations","check_legs_reuse"):
            monkeypatch.setattr(net,k,lambda *a:None)
        cfg=SimpleNamespace(sampling=SimpleNamespace(repeats=1),solvation=SimpleNamespace(box_shape=None))
        check=lambda:net.check_before_writing(cfg,out,[SimpleNamespace(name=n) for n in "ab"],[("a","b")],[("a","b")],["solvent"],False,lambda m:None)
    path.parent.mkdir(parents=True)
    path.symlink_to(target,target_is_directory=True)
    original=os.lstat
    hits=[]
    def denied(p,*a,**kw):
        if Path(p)==path and not hits:
            hits.append(1)
            raise OSError(5,"lstat failed")
        return original(p,*a,**kw)
    monkeypatch.setattr(os,"lstat",denied)
    monkeypatch.setattr(workflow.time,"sleep",lambda _:None)
    try:
        check()
        LegStorage(path,2,2).close()
    except workflow.WorkflowError as e:
        assert "link" in str(e)
    assert len(hits)==1
    assert not list(target.iterdir()),[p.name for p in target.iterdir()]

@pytest.mark.parametrize("n",[1,3])
def test_unwritable_mask_rbfe(tmp_path,monkeypatch,n):
    net,cfg,done=_two_edges(tmp_path,monkeypatch)
    workflow.record_units_not_run(tmp_path,[],{"y~z":"earlier"})
    real=Path.read_text
    hits={workflow.ROOT_EXCLUSIONS:0,"not_run.json":0}
    def fail(p,*a,**kw):
        if p.parent==tmp_path and p.name in hits and len(done)==1 and hits[p.name]<(0 if p.name=="not_run.json" else 3):
            hits[p.name]+=1
            raise OSError(5,"injected")
        return real(p,*a,**kw)
    write=workflow._write_json
    def block(p,data):
        if p==tmp_path/"not_run.json" and len(done)==1 and hits["not_run.json"]<n:
            hits["not_run.json"]+=1
            raise OSError(5,"cannot write")
        return write(p,data)
    with monkeypatch.context() as m:
        m.setattr(workflow,"_write_json",block)
        m.setattr(Path,"read_text",fail)
        m.setattr(workflow.time,"sleep",lambda _:None)
        with pytest.raises(workflow.RootRecordError):
            net.run_rbfe(cfg,log=lambda m:None,experiment={})
    later=[e.get("ddg") for e in net.analyse_directory(tmp_path)["edges"]]
    assert hits[workflow.ROOT_EXCLUSIONS]==3 and len(done)==1
    assert workflow.units_not_run(tmp_path).get("y~z")=="earlier"
    assert later==pytest.approx([None,1.]),(hits,done,later,workflow.units_not_run(tmp_path))





@pytest.mark.parametrize("faults",[0,1,3])
def test_lstat_outage_cannot_erase_summary(tmp_path,monkeypatch,faults):
    from cufep.rbfe import run as net
    _run_directory(tmp_path,{"a~b":(-12.,-10.5),"b~c":(-8.,-9.)})
    net.rewrite_results(tmp_path)
    paths=[tmp_path/n for n in ("summary.json","edges.csv","ligands.csv")]
    prior={p.name:p.read_bytes() for p in paths}
    raw=os.lstat
    hits=[]
    def fail(path,*a,**kw):
        if Path(path)==tmp_path/"edges"/"a~b" and len(hits)<faults:
            hits.append(1)
            raise OSError(5,"lstat failure",str(path))
        return raw(path,*a,**kw)
    monkeypatch.setattr(os,"lstat",fail)
    monkeypatch.setattr(workflow.time,"sleep",lambda _:None)
    try:
        net.rewrite_results(tmp_path)
    except workflow.WorkflowError:
        assert faults==3
    after=json.loads(paths[0].read_text())
    vals=[e.get("ddg") for e in after["edges"]]
    changed=[p.name for p in paths if p.read_bytes()!=prior[p.name]]
    assert vals==pytest.approx([-1.5,1.]) and not changed,(faults,hits,changed,vals,after["edges"][0].get("not_combined"))

def test_configs_directory_link_does_not_replace_settings(tmp_path):
    from test_benchmarks import _subset_files
    out=tmp_path/"out"
    out.mkdir()
    independent=tmp_path/"independent"
    independent.mkdir()
    (independent/"set.yaml").write_text("original: true")
    (out/"configs").symlink_to(independent,target_is_directory=True)
    result=_subset_files(tmp_path)
    assert (independent/"set.yaml").read_text()=="original: true" and len(list(independent.iterdir()))==1,(result.exit_code,sorted(f.name for f in independent.iterdir()))


@pytest.mark.parametrize("n",[1,3])
def test_unwritable_mask_abfe(tmp_path,monkeypatch,n):
    from test_workflow import _a_run_of_some_legs, _leg_result, _write_ligand_legs, load_ligands

    import cufep.run as driver
    old=driver.run_jobs
    ls=load_ligands(Path("benchmarks/tyk2/inputs/tyk2_ligands.sdf"))
    driver,cfg,out,a=_a_run_of_some_legs(tmp_path,monkeypatch,ls,1)
    b=ls[1]
    (out/b.name/"prep").mkdir(parents=True)
    (out/b.name/"prep"/"prep.json").write_text('{"n_atoms_complex":10,"n_atoms_solvent":5}')
    base=driver.plan
    monkeypatch.setattr(driver,"plan",lambda cfg,log,ligands=None:(*base(cfg,log)[:3],[a,b]))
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
    real=Path.read_text
    hits={workflow.ROOT_EXCLUSIONS:0,"not_run.json":0}
    def fail(p,*a,**kw):
        if p.parent==out and p.name in hits and len(done)==1 and hits[p.name]<(0 if p.name=="not_run.json" else 3):
            hits[p.name]+=1
            raise OSError(5,"injected")
        return real(p,*a,**kw)
    write=workflow._write_json
    def block(p,data):
        if p==out/"not_run.json" and len(done)==1 and hits["not_run.json"]<n:
            hits["not_run.json"]+=1
            raise OSError(5,"cannot write")
        return write(p,data)
    with monkeypatch.context() as m:
        m.setattr(workflow,"_write_json",block)
        m.setattr(Path,"read_text",fail)
        m.setattr(workflow.time,"sleep",lambda _:None)
        with pytest.raises(workflow.RootRecordError):
            driver._run(cfg,out,False,lambda line:None)
    assert hits[workflow.ROOT_EXCLUSIONS]==3 and len(done)==1
    held=workflow.units_not_run(out)
    assert held["other"]=="earlier"
    rows=driver._run(cfg,out,False,lambda line:None,only_ligands=[b.name])
    row=next(r for r in rows if r["ligand"]==a.name)
    assert row.get("dg_bind") is None,(hits,held,row.get("dg_bind"))

@pytest.mark.parametrize("kind",["lock","log","schedule","charges"])
def test_other_link_writes_and_inputs(tmp_path,kind):
    from cufep import run as driver
    from cufep.benchmarks.runner import freeze_schedules
    from cufep.prep.ligand import assign_partial_charges
    out=tmp_path/"run"
    out.mkdir()
    d=tmp_path/"saved"
    d.mkdir()
    old=b'{"answer":1}'
    p=d/("complex_r0.yaml" if kind=="schedule" else "result.json")
    p.write_bytes(old)
    try:
        if kind=="lock":
            (out/".cufep.lock").symlink_to(p)
            driver.lock_output_directory(out).close()
        if kind=="log":
            (out/"cufep.log").symlink_to(p)
            workflow._Log(out/"cufep.log")("message")
        if kind=="schedule":
            source=out/"A"/"repeat_0"/"complex"
            source.mkdir(parents=True)
            (source/"schedule.yaml").write_text("changed: true")
            (out/"frozen_schedules").mkdir()
            (out/"frozen_schedules"/"A").symlink_to(d,target_is_directory=True)
            freeze_schedules("tyk2",out)
        if kind=="charges":
            from openff.units import unit
            path=d/"charges_am1bcc_b.json"
            path.write_text(json.dumps(dict(ligand="B",method="am1bcc",charges=[0.25,-0.25])))
            (out/"charges_am1bcc_a.json").symlink_to(path)
            a=SimpleNamespace(name="A",n_atoms=2,formal_charge=0,digest=lambda:"a",offmol=SimpleNamespace(partial_charges=None))
            assign_partial_charges(a,cache_dir=out)
            if a.offmol.partial_charges is not None:
                assert list(a.offmol.partial_charges.m_as(unit.elementary_charge))!=[0.25,-0.25]
    except (workflow.WorkflowError,OSError):
        pass
    assert p.read_bytes()==old,(kind,p.read_bytes())

@pytest.mark.parametrize("point",["edges","edge"])
def test_refuse_to_replace_tables_from_rejected_edge(tmp_path,point):
    from cufep.rbfe import run as net
    _run_directory(tmp_path,{"a~b":(-12.,-10.5),"b~c":(-8.,-9.)})
    net.rewrite_results(tmp_path)
    paths=[tmp_path/n for n in ("summary.json","edges.csv","ligands.csv")]
    prior={p.name:p.read_bytes() for p in paths}
    here=tmp_path/"edges"
    if point=="edge":
        here=here/"a~b"
    here.rename(tmp_path/"real")
    here.symlink_to(tmp_path/"real",target_is_directory=True)
    try:
        net.rewrite_results(tmp_path)
    except workflow.WorkflowError:
        pass
    after=json.loads(paths[0].read_text())
    vals=[e.get("ddg") for e in after["edges"]]
    changed=[p.name for p in paths if p.read_bytes()!=prior[p.name]]
    assert not changed,(point,changed,vals)

@pytest.mark.parametrize("mode",["normal","tie","stat","stat3","extra"])
def test_old_leg_never_wins_over_recorded_failure(tmp_path,monkeypatch,mode):
    from cufep.rbfe import run as net
    _run_directory(tmp_path,{"a~b":(-12.,-10.5)})
    leg=tmp_path/"edges"/"a~b"/"repeat_0"/"solvent"
    result,err=leg/"result.json",leg/"error.json"
    real=workflow._write_json
    def write(p,d):
        if mode!="extra" and p in workflow.failure_records(leg):
            raise OSError(5,"refuse copies")
        return real(p,d)
    monkeypatch.setattr(workflow,"_write_json",write)
    monkeypatch.setattr(workflow.time,"sleep",lambda _:None)
    workflow.write_leg_error(leg,"could not start",drop_result=False)
    os.utime(result,(1000,1000))
    os.utime(err,(1000,1000) if mode in ("tie","extra") else (1010,1010))
    before=Path.stat
    hits=[]
    def stat(p,*a,**kw):
        if p==result and len(hits)<{"stat":1,"stat3":3}.get(mode,0):
            hits.append(1)
            raise OSError(5,"stat unavailable")
        return before(p,*a,**kw)
    monkeypatch.setattr(Path,"stat",stat)
    later=net.analyse_directory(tmp_path)["edges"][0].get("ddg")
    assert later is None,(mode,len(hits),later)

@pytest.mark.parametrize("protocol",["rbfe","abfe"])
@pytest.mark.parametrize("interrupt",["no","read","write"])
def test_direct_release_after_success(tmp_path,monkeypatch,protocol,interrupt):
    if protocol=="rbfe":
        net,cfg,done=_two_edges(tmp_path,monkeypatch)
        out,name=tmp_path,"a~b"
        run=lambda:net.run_rbfe(cfg,log=lambda _:None,only_edges=[name],experiment={})
    else:
        from test_workflow import _a_run_of_some_legs, load_ligands
        ligands=load_ligands(Path("benchmarks/tyk2/inputs/tyk2_ligands.sdf"))
        driver,cfg,out,a=_a_run_of_some_legs(tmp_path,monkeypatch,ligands,1)
        name=a.name
        run=lambda:driver._run(cfg,out,False,lambda _:None,only_ligands=[name])
        done=[]
        runner=driver.run_jobs
        def run_batch(*a,**kw):
            result=runner(*a,**kw)
            done.extend(result)
            return result
        monkeypatch.setattr(driver,"run_jobs",run_batch)
    workflow.record_units_not_run(out,[],{name:"earlier","another":"unrelated"})
    read,write=Path.read_text,workflow._write_json
    hit=[]
    def fail(fn,k,p,*a,**kw):
        if len(done)==2 and not hit and k==interrupt and p==out/"not_run.json":
            hit.append(k)
            raise KeyboardInterrupt()
        return fn(p,*a,**kw)
    monkeypatch.setattr(Path,"read_text",lambda p,*a,**kw:fail(read,"read",p,*a,**kw))
    monkeypatch.setattr(workflow,"_write_json",lambda p,*a,**kw:fail(write,"write",p,*a,**kw))
    if interrupt=="write":
        with pytest.raises(KeyboardInterrupt):
            run()
        assert hit
    else:
        run()
        # (read: the release reads no record since the review of 098f16a, which this test interrupted then: the run
        # writes the record it knows, and nothing of it is read to interrupt)
        assert not hit
    monkeypatch.setattr(Path,"read_text",read)          # (the checks below read the record)
    monkeypatch.setattr(workflow,"_write_json",write)
    assert len(done)==2
    left=workflow.units_not_run(out)
    assert left=={"another":"unrelated"},(protocol,interrupt,left)

