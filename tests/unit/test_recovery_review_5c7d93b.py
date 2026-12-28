"""The reproductions of the review of 5c7d93b (PR #36, the comment of 2026-12-15 15:27 UTC), as the reviewer wrote
them: links on the way to what a run writes or analyses again (the legs of a ligand not run, the unselected ligands of a
set, timing/, hrex/), a stop by the record at the root with the record of the units not run unreadable too, the checks
of an RBFE run against an edge kept out, what the scheduler decided before a stop, and a set whose compound can neither
be read nor run. Each failed on 5c7d93b; the module keeps them as they were written."""
import json
from pathlib import Path
from types import SimpleNamespace

import job_doubles
import pytest
from test_rbfe_network import _run_directory
from test_recovery_faults import _job
from test_workflow import _a_run_of_some_legs, _write_ligand_legs, load_ligands

from cufep import scheduler, workflow

pytestmark = pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")


def _root_fails_after(monkeypatch, out, ready, count):
    seen=[]
    path=out/workflow.ROOT_EXCLUSIONS
    real=Path.read_text
    def fail(p,*a,**kw):
        if p==path and ready() and len(seen)<count:
            seen.append(1)
            raise OSError(5,"shared record not readable")
        return real(p,*a,**kw)
    monkeypatch.setattr(Path,"read_text",fail)
    monkeypatch.setattr(workflow.time,"sleep",lambda _:None)
    return seen



def _w_set(tmp_path,monkeypatch):
    import json

    import cufep.run as driver
    from cufep.benchmarks import configs, relative
    from cufep.config.auto import AutoReport
    from cufep.rbfe import prep
    from cufep.rbfe import run as net
    from cufep.rbfe.config import RbfeConfig
    (tmp_path/"network.json").write_text(json.dumps({"ligands":["a","b"],"edges":[["a","b"]]}))
    (tmp_path/"resolved_config.yaml").write_text("sampling: {repeats: 1}\n")
    (tmp_path/"not_run.json").write_text('{"units":{}}')
    cfg=RbfeConfig.model_validate({"system":{"protein":"p.pdb","ligands":"s.sdf"},
        "output":{"dir":str(tmp_path)},"resources":{"gpus":[]},
        "sampling":{"production_ns":10.0,"repeats":1},"solvation":{"box_shape":"dodecahedron"}})
    ls=[SimpleNamespace(name=n) for n in ("a","b")]
    index=dict(benchmark="demo",protocol="rbfe",compounds=[dict(name="a~b")])
    monkeypatch.setattr(configs,"load_files",lambda *a:(cfg,{"a~b":cfg},{}))
    monkeypatch.setattr(configs,"_resolved",lambda *a:(cfg,AutoReport(),None,ls))
    monkeypatch.setattr(configs,"_check_and_record",lambda *a:None)
    monkeypatch.setattr(configs,"for_compound",lambda *a:cfg)
    monkeypatch.setattr(configs,"prepared_already",lambda *a:True)
    monkeypatch.setattr(relative,"experiment",lambda *a:{})
    monkeypatch.setattr(net,"ligands_of",lambda *a,**kw:ls)
    # The recovery fixture has names only and substitutes its own network and preparation.
    monkeypatch.setattr(net, "resolve_single_edge", lambda cfg, *a, **kw: cfg)
    monkeypatch.setattr(net,"edges_of",lambda *a,**kw:([("a","b")],"explicit"))
    monkeypatch.setattr(net,"check_before_writing",lambda *a,**kw:None)
    monkeypatch.setattr(prep,"prepare_edge",lambda *a,**kw:{"legs":{k:{"n_atoms_a":5} for k in ("complex","solvent")}})


    monkeypatch.setattr(driver,"write_timing",lambda *a,**kw:None)
    return cfg,ls,index




def _two_edges(out,monkeypatch):
    from test_rbfe_network import _leg_result

    import cufep.run as driver
    from cufep.config.auto import AutoReport
    from cufep.rbfe import leg
    from cufep.rbfe import run as net
    cfg,ls,index=_w_set(out,monkeypatch)
    ls.append(SimpleNamespace(name="c"))
    _run_directory(out,{"a~b":(-12.,-10.5),"b~c":(-8.,-9.)})
    monkeypatch.setattr(net,"edges_of",lambda *a,**kw:([("a","b"),("b","c")],"explicit"))
    monkeypatch.setattr(net,"write_run_files",lambda *a,**kw:None)
    monkeypatch.setattr(driver,"prepare_protein_and_settings",
                        lambda *a:(cfg,AutoReport(),SimpleNamespace(write_pdb=lambda *a:None)))
    workflow.record_exclusions_at_root(out,{out/"edges"/"y~z"/"repeat_0"/"solvent":{"error":"other"}},[])
    done=[]
    def run(j):
        data=dict(_leg_result(1. if j.leg=="solvent" else (6. if j.name=="a~b" else 8.)),**j.identity())
        workflow.write_leg_result(j.leg_dir,data)
        done.append((j.name,j.leg))
        return data
    monkeypatch.setattr(leg,"run_hybrid_leg",run)
    return net,cfg,done



def test_refresh_on_unselected_partner(tmp_path,monkeypatch):
    mode="link"
    ligands=load_ligands(Path("benchmarks/tyk2/inputs/tyk2_ligands.sdf"))
    driver,cfg,out,a=_a_run_of_some_legs(tmp_path,monkeypatch,ligands,1)
    unit=out/a.name
    _write_ligand_legs(unit,[-2.])
    leg=unit/"repeat_0"/"complex"
    if mode=="link":
        copy=tmp_path/"independent"
        leg.rename(copy)
        leg.symlink_to(copy,target_is_directory=True)
    old=(leg/"result.json").read_bytes()
    from cufep.sampling.storage import LegStorage
    LegStorage(leg/"hrex",2,2).close()
    made=[]
    def calculate(d,*args,**kw):
        made.append(str(d))
        return dict(json.loads(old),delta_g_decouple=21.)
    monkeypatch.setattr(workflow,"result_from_samples",calculate)
    monkeypatch.setattr(driver,"refresh_leg_result",workflow.refresh_leg_result)
    try:
        driver._run(cfg,out,False,lambda m:None,only_ligands=[a.name],only_legs=["solvent"])
    except workflow.WorkflowError as e:
        assert "link" in str(e)
    before=json.loads(old)
    current=json.loads((leg/"result.json").read_bytes())
    saved=(leg/"result.replaced.json").exists()
    if current!=before or saved:
        pytest.fail(f"before={before!r} after={current!r} result.replaced.json={saved}")

@pytest.mark.parametrize("target",["plain","independent","other"])
def test_set_skips_linked_unselected_compound(tmp_path,monkeypatch,target):
    from test_recovery_faults import _legs_in_full, _set

    from cufep.benchmarks import configs
    out,first,second=_set(tmp_path)
    cfg=SimpleNamespace(sampling=SimpleNamespace(repeats=3))
    _legs_in_full(first,cfg,out)
    if target=="other":
        (out/second).symlink_to(out/first,target_is_directory=True)
    else:
        _legs_in_full(second,cfg,out)
        if target=="independent":
            copy=tmp_path/"independent"
            (out/second).rename(copy)
            (out/second).symlink_to(copy,target_is_directory=True)
    monkeypatch.setattr(configs,"prepared_already",lambda *a:True)
    monkeypatch.setattr(configs,"RUN_COMPOUND",lambda *a,**kw:[])
    try:
        summary,_=configs.run_files(out,only=[first],log=lambda m:None)
    except workflow.WorkflowError as e:
        assert target!="plain" and "link" in str(e)
        assert not (out/second/"result.json").exists()
        return
    files={n:json.loads((out/n/"result.json").read_text())["ligand"] if (out/n/"result.json").exists() else None
           for n in (first,second)}
    vals={s["ligand"]:s.get("dg_bind") for s in summary}
    vals={n:vals[n] for n in (first,second)}
    assert files[first]==first,(target,files,vals)
    if target=="independent":
        assert files[second] is None,(target,files,vals)
    elif target=="plain":
        assert vals[second] is not None
    else:
        assert vals[second] is None

@pytest.mark.parametrize("n",[0,1,3])
def test_joint_outage_does_not_mix_rbfe(tmp_path,monkeypatch,n):
    net,cfg,done=_two_edges(tmp_path,monkeypatch)
    workflow.record_units_not_run(tmp_path,[],{"y~z":"earlier"})
    real=Path.read_text
    hits={workflow.ROOT_EXCLUSIONS:0,"not_run.json":0}
    def fail(p,*a,**kw):
        if p.parent==tmp_path and p.name in hits and len(done)==1 and hits[p.name]<(n if p.name=="not_run.json" else 3):
            hits[p.name]+=1
            raise OSError(5,"injected")
        return real(p,*a,**kw)
    with monkeypatch.context() as m:
        m.setattr(Path,"read_text",fail)
        m.setattr(workflow.time,"sleep",lambda _:None)
        with pytest.raises(workflow.RootRecordError):
            net.run_rbfe(cfg,log=lambda m:None,experiment={})
    later=[e.get("ddg") for e in net.analyse_directory(tmp_path)["edges"]]
    assert hits[workflow.ROOT_EXCLUSIONS]==3 and len(done)==1
    assert workflow.units_not_run(tmp_path).get("y~z")=="earlier"
    assert later==pytest.approx([None,1.]),(hits,done,later,workflow.units_not_run(tmp_path))

@pytest.mark.parametrize("summary",[True,False])
def test_running_b_after_a_partial_mask(tmp_path,monkeypatch,summary):
    from cufep.rbfe import prep
    from cufep.rbfe import run as net
    real_check=net.check_before_writing
    net,cfg,done=_two_edges(tmp_path,monkeypatch)
    monkeypatch.setattr(net,"check_before_writing",real_check)
    monkeypatch.setattr(prep,"prepared_edge",lambda *a:None)
    for k in ("check_pre_equilibrations","check_legs_have_their_windows","check_legs_reuse"):
        monkeypatch.setattr(net,k,lambda *a:None)
    workflow.record_units_not_run(tmp_path,[],{"a~b":"earlier"})
    bad=tmp_path/"edges"/"a~b"/"repeat_0"/"complex"/"result.json"
    bad.write_text("{bad")
    net.run_rbfe(cfg,log=lambda m:None,experiment={},only_edges=["a~b"],only_legs=["solvent"])
    assert "a~b" not in workflow.units_not_run(tmp_path)
    assert net.analyse_directory(tmp_path)["edges"][0].get("ddg") is None
    if not summary:
        (tmp_path/"summary.json").unlink()
    net.run_rbfe(cfg,log=lambda m:None,experiment={},only_edges=["b~c"])
    assert done==[("a~b","solvent"),("b~c","solvent"),("b~c","complex")]
    assert [e.get("ddg") for e in net.analyse_directory(tmp_path)["edges"]]==pytest.approx([None,7.])

@pytest.mark.parametrize("first",["fault-0","fault-1"])
def test_finished_process_before_second_start(tmp_path,monkeypatch,first):
    import multiprocessing as mp

    from test_recovery_faults import _root_record_unreadable_when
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
        returned.append((job.name,code,"error" in data))
        return data
    monkeypatch.setattr(scheduler,"begin_leg",begin)
    monkeypatch.setattr(scheduler,"record_ended_job",record)
    monkeypatch.setattr(scheduler,"JOB_FUNCTION",job_doubles.safely_faulting)
    with pytest.raises(workflow.RootRecordError) as error:
        scheduler.run_jobs(jobs,[0,1],log=lambda m:None,mps=False,max_running=2)
    assert len(injected)==3 and returned==[(first,0,first=="fault-1")],(injected,returned)
    batch,current=workflow.split_at_a_stop(error.value,jobs)
    left=workflow.units_a_stop_leaves_mixed([(j.name,j.repeat,j.leg) for j in jobs],[batch],current)
    assert (first in left)==(first=="fault-1"),(returned,left,error.value.settled)
    assert [j.name for j,data in error.value.settled]==([first] if first=="fault-0" else [])

@pytest.mark.parametrize("linked",[False,True])
def test_broken_config_own_link_does_not_stop_others(tmp_path,monkeypatch,linked):
    from test_recovery_faults import _set

    from cufep.benchmarks import configs
    out,first,second=_set(tmp_path)
    (out/"configs"/(first+".yaml")).unlink()
    if linked:
        target=tmp_path/"independent"
        target.mkdir()
        here=out/first/"repeat_0"
        here.mkdir(parents=True)
        (here/"solvent").symlink_to(target,target_is_directory=True)
    started=[]
    monkeypatch.setattr(configs,"prepared_already",lambda *a:True)
    monkeypatch.setattr(configs,"RUN_COMPOUND",lambda proto,n,*a,**kw:started.append(n) or [])
    try:
        configs.run_files(out,only=[first,second],log=lambda m:None)
    except workflow.WorkflowError:
        assert started==[] and first not in workflow.units_not_run(out)
        raise
    assert started==[second] and first in workflow.units_not_run(out)
    if linked:
        assert not list(target.iterdir())

@pytest.mark.parametrize("timing",["set","write","plain"])
def test_linked_timing_never_changes_other_run(tmp_path,monkeypatch,timing):
    from test_recovery_faults import _set

    import cufep.run as driver
    from cufep.benchmarks import configs
    out,first,second=_set(tmp_path)
    target=tmp_path/"independent"
    target.mkdir()
    file=target/(first+".json")
    file.write_text("{}")
    if timing=="plain":
        (out/"timing").mkdir()
    else:
        (out/"timing").symlink_to(target,target_is_directory=True)
    if timing=="set":
        monkeypatch.setattr(configs,"prepared_already",lambda *a:True)
        monkeypatch.setattr(configs,"RUN_COMPOUND",lambda *a,**kw:[])
        configs.run_files(out,only=[first],log=lambda m:None)
    else:
        monitor=SimpleNamespace(gpus=[],mean=lambda:{},mean_over=lambda intervals:{})
        monkeypatch.setattr(driver,"time",SimpleNamespace(time=lambda:3))
        driver.write_timing(out,[],1,2,monitor,False,lambda m:None,file_name=f"timing/{first}.json")
        if timing=="plain":
            assert (out/"timing"/file.name).exists()
    current=json.loads(file.read_text()) if file.exists() else None
    if current!={}:
        pytest.fail(f"Expected file with {{}}. Got {current!r}")

@pytest.mark.parametrize("protocol",["abfe","rbfe"])
def test_linked_hrex_in_selected_leg(tmp_path,monkeypatch,protocol):
    from cufep.sampling.storage import LegStorage
    target=tmp_path/"independent"
    target.mkdir()
    if protocol=="abfe":
        ligands=load_ligands(Path("benchmarks/tyk2/inputs/tyk2_ligands.sdf"))
        driver,cfg,out,a=_a_run_of_some_legs(tmp_path,monkeypatch,ligands,1)
        path=out/a.name/"repeat_0"/"solvent"/"hrex"
        def check():
            return driver.check_before_writing(cfg,[a],[(a.name,0,"solvent")],out,False,lambda m:None)
    else:
        from cufep.rbfe import prep
        from cufep.rbfe import run as net
        out=tmp_path/"out"
        path=out/"edges"/"a~b"/"repeat_0"/"solvent"/"hrex"
        monkeypatch.setattr(prep,"prepared_edge",lambda *a:None)
        for k in ("check_pre_equilibrations","check_legs_reuse"):
            monkeypatch.setattr(net,k,lambda *a:None)
        cfg=SimpleNamespace(sampling=SimpleNamespace(repeats=1),solvation=SimpleNamespace(box_shape=None))
        def check():
            return net.check_before_writing(cfg,out,[SimpleNamespace(name=n) for n in "ab"],[("a","b")],[("a","b")],
                                            ["solvent"],False,lambda m:None)
    path.parent.mkdir(parents=True)
    path.symlink_to(target,target_is_directory=True)
    try:
        check()
        LegStorage(path,2,2).close()
    except workflow.WorkflowError as e:
        assert "link" in str(e)
    assert sorted(p.name for p in target.iterdir())==[]

@pytest.mark.parametrize("n",[0,1,3])
def test_joint_outage_does_not_mix_abfe(tmp_path,monkeypatch,n):
    from test_workflow import _leg_result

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
        if p.parent==out and p.name in hits and len(done)==1 and hits[p.name]<(n if p.name=="not_run.json" else 3):
            hits[p.name]+=1
            raise OSError(5,"injected")
        return real(p,*a,**kw)
    with monkeypatch.context() as m:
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
