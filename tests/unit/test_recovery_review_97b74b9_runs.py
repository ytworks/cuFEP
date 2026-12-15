# ruff: noqa: E501, E731  (the reviewer's code, kept as it was written)
"""The reproductions of the review of 97b74b9 of 2026-12-15 16:04 UTC (items 28-30 and 34-36), as the reviewer wrote
them: a complex leg on the CPU that waits for a solvent leg that ended, windows of a run before taken for this run's,
results settled before an interruption read again and set aside, and a run of its own stopped by SIGTERM after one leg."""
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

