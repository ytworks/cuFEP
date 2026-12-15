# ruff: noqa: E501, E731  (the reviewer's code, kept as it was written)
"""The reproductions of the review of 97b74b9 of 2026-12-15 16:04 UTC (items 28-36), as the reviewer wrote them: a
complex leg on the CPU that waits for a solvent leg that ended, windows of a run before taken for this run's, an
archive whose end was interrupted and a run that went on without completing it, a worker started on the last iteration,
a job started again on the GPU of another job's first worker, results settled before an interruption read again and
set aside, and a run of its own stopped by SIGTERM after one leg."""
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_recovery_faults import _job
from test_recovery_review_5c7d93b import _two_edges

from cufep import scheduler, workflow

pytestmark = pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")



@pytest.mark.parametrize("record",["local","copy","none"])
def test_inline_solvent_finished_no_unbounded_wait(tmp_path,monkeypatch,record):
    from cufep.rbfe import leg
    out=tmp_path/"run"
    jobs=[_job(out,"edge",k) for k in ("solvent","complex")]
    sol=jobs[0].leg_dir
    original=workflow._write_json
    def fail(p,data):
        if record=="none" or (record=="copy" and p==sol/"error.json"):
            raise OSError(5,"cannot write")
        return original(p,data)
    monkeypatch.setattr(workflow,"_write_json",fail)
    waits=[]
    class Limit(BaseException):
        pass
    def wait(s):
        if not (sol/"error.json").exists() and observed:
            waits.append(1)
            if len(waits)>=12:
                raise Limit()
    observed=[]
    monkeypatch.setattr(leg.time,"sleep",wait)
    def runner(job):
        if job is jobs[0]:
            try:
                return workflow.write_leg_error(sol,"permanent error",job,drop_result=False)
            except OSError:
                return {"error":"permanent error","not_written":"injected"}
        observed.append((job.inline,job.control is None))
        try:
            leg._schedule_from_solvent(None,out/"edge",0,lambda _:None,job.control)
        except leg.SolventLegEnded:
            return {"error":"solvent ended"}
        raise AssertionError("unexpected schedule")
    monkeypatch.setattr(type(jobs[0]),"runner",lambda self:runner)
    try:
        scheduler.run_jobs(jobs,[],log=lambda _:None)
    except Limit:
        pytest.fail(f"solvent already returned, inline and control missing={observed}, waits={len(waits)}, files={[p.name for p in workflow.failure_records(sol) if p.exists()]}")

def test_reschedule_old_windows_not_passed_to_complex(tmp_path,monkeypatch):
    from cufep.alchemy.schedule import fixed_schedule
    from cufep.rbfe import leg
    solvent=tmp_path/"repeat_0"/"solvent"
    solvent.mkdir(parents=True)
    prior=fixed_schedule(leg.STAGES,{s:3 for s in leg.STAGES})
    prior.notes.append("prior-run")
    prior.save(solvent/"schedule.yaml")
    (solvent/"start_configs.npz").write_bytes(b"earlier")
    workflow.write_leg_error(solvent,"could not start reschedule",drop_result=False)
    told=[]
    control=SimpleNamespace(leg_ended=lambda path:told.append(path) or "could not start")
    try:
        result=leg._schedule_from_solvent(None,tmp_path,0,lambda _:None,control)
    except leg.SolventLegEnded:
        return
    assert "prior-run" not in result.notes,(told,result.notes)


@pytest.mark.parametrize("rerun",["immediate","normal"])
def test_rbfe_unfinished_archive_no_replacement(tmp_path,monkeypatch,rerun):
    from cufep.rbfe import leg
    d=tmp_path/"repeat_0"/"solvent"
    def populate(text):
        (d/"hrex").mkdir(parents=True)
        for fname in ("schedule.yaml","start_configs.npz","hrex/samples.h5"):
            (d/fname).write_text(text)
    populate("original")
    stage=d/".previous_1.partial"
    raw=Path.rename
    def fail(p,dest):
        if p==stage:
            raise OSError(5,"before final publish")
        return raw(p,dest)
    with monkeypatch.context() as m:
        m.setattr(Path,"rename",fail)
        with pytest.raises(OSError):
            workflow.archive_leg(d)
    if rerun=="normal":
        try:
            leg.check_leg_reuse(None,tmp_path,"solvent",0)
        except workflow.WorkflowError:
            return
        populate("next")
    err=None
    try:
        workflow.archive_leg(d)
    except OSError as exc:
        err=exc.errno
    source=stage if stage.exists() else d/"previous_1"
    saved=[(source/f).read_text() for f in ("schedule.yaml","start_configs.npz","hrex/samples.h5")]
    assert saved==["original"]*3,(rerun,err,saved)

@pytest.mark.parametrize("on",[1,2])
def test_no_extra_worker_after_last_iteration(tmp_path,monkeypatch,on):
    from cufep.sampling import hrex, storage
    events=[]
    class Sampler:
        unrecorded=False
        iteration=0
        workers=[0]
        worker_seconds_available=0
        device_history=[]
        def __init__(self,*args,**kw):
            self.storage=SimpleNamespace(n_iterations=0,n_stored=0,set_plan=lambda *a:None)
        def __enter__(self): return self
        def __exit__(self,*a): pass
        def restore(self): return True
        def set_devices(self,devices): events.append((self.iteration,list(devices)))
        def run(self,n,on_iteration,**kw):
            for k in range(1,n+1):
                self.iteration=self.storage.n_iterations=k
                on_iteration(self,SimpleNamespace(all_workers=1))
            events.append(("checkpoint",n))
    replies=iter([[0,1] if i==on else None for i in (1,2)])
    control=SimpleNamespace(request_devices=lambda *a:None,poll_devices=lambda:next(replies),serial=lambda:None)
    job=SimpleNamespace(control=control,devices=[0],inline=False,oversubscription=1)
    cfg=SimpleNamespace(sampling=SimpleNamespace(time_per_iteration_ps=2.))
    monkeypatch.setattr(hrex,"ReplicaExchangeSampler",Sampler)
    monkeypatch.setattr(storage,"read_samples",lambda *a:{})
    monkeypatch.setattr(workflow,"leg_is_complete",lambda *a:False)
    monkeypatch.setattr(workflow,"analysis_record",lambda cfg:{})
    workflow.sample_leg(SimpleNamespace(states=[0,1],n_atoms=100),tmp_path,job,None,0,2,cfg,lambda _:None,{},lambda *a:None,5)
    assert events==([(1,[0,1])] if on==1 else [])+[("checkpoint",2)],events

def test_restarted_job_prefers_free_device():
    a=scheduler.Demand(job=0,phase="sampling",max_workers=2,devices=[0])
    b=scheduler.Demand(job=1,phase="serial",devices=[1])
    initial=scheduler.allocate([0,1],[a,b],strict=True)
    expanded=scheduler.allocate([0,1],[a],strict=True)
    a.devices=expanded[0]
    current=scheduler.allocate([0,1],[a,scheduler.Demand(job=1,phase="serial")],strict=True)
    assert current[1]==[1],(initial,expanded,current)

@pytest.mark.parametrize("count",[0,1,12])
def test_ctrl_c_cannot_invalidate_settled_legs(tmp_path,monkeypatch,count):
    from cufep.rbfe import leg
    net,cfg,done=_two_edges(tmp_path,monkeypatch)
    real=leg.run_hybrid_leg_safe
    stopped=[]
    def run(j):
        if j.name=="b~c":
            stopped.append(1)
            raise KeyboardInterrupt()
        return real(j)
    target=tmp_path/"edges"/"a~b"/"repeat_0"/"complex"
    original=Path.read_text
    hits=[]
    def read(p,*a,**kw):
        if stopped and p==target/"result.json" and len(hits)<count:
            hits.append(1)
            raise OSError(5,"unavailable in cleanup")
        return original(p,*a,**kw)
    with monkeypatch.context() as m:
        m.setattr(leg,"run_hybrid_leg_safe",run)
        m.setattr(Path,"read_text",read)
        m.setattr(workflow.time,"sleep",lambda _:None)
        with pytest.raises(KeyboardInterrupt):
            net.run_rbfe(cfg,log=lambda _:None,experiment={})
    assert done==[("a~b","solvent"),("a~b","complex")]
    value=net.analyse_directory(tmp_path)["edges"][0].get("ddg")
    assert value==pytest.approx(5.),(count,len(hits),value,(target/"result.unreadable.json").exists())

@pytest.mark.parametrize("protocol",["rbfe","abfe"])
def test_stop_after_one_leg_cannot_mix_runs(tmp_path,monkeypatch,protocol):
    import multiprocessing
    import signal
    if protocol=="rbfe":
        from cufep.rbfe import leg
        net,cfg,done=_two_edges(tmp_path,monkeypatch)
        out=tmp_path
        module,func=leg,"run_hybrid_leg_safe"
        start=lambda:net.run_rbfe(cfg,log=lambda _:None,experiment={})
    else:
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
        module,func=workflow,"run_leg_safe"
        start=lambda:driver._run(cfg,out,False,lambda line:None)
    original=getattr(module,func)
    def child():
        def second(j):
            if len(done)==1:
                (out/"before-second").write_text(str(done))
                signal.raise_signal(signal.SIGTERM)
            return original(j)
        setattr(module,func,second)
        start()
    proc=multiprocessing.get_context("fork").Process(target=child)
    proc.start()
    proc.join(15)
    assert not proc.is_alive()
    assert (out/"before-second").is_file() and proc.exitcode in (-15,143)
    if protocol=="rbfe":
        value=net.analyse_directory(out)["edges"][0].get("ddg")
    else:
        rows=driver._run(cfg,out,False,lambda line:None,only_ligands=[b.name])
        value=next(r for r in rows if r["ligand"]==a.name).get("dg_bind")
    assert value is None,(protocol,(out/"before-second").read_text(),proc.exitcode,workflow.units_not_run(out),value)

