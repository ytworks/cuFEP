"""The recovery of the records of a leg under one fault each (an independent review of 180eaec, and the review of the
owner of 180eaec): each test injects one failed read, look, stat, unlink or write and checks the outcome."""
import errno
import json
import pathlib
from types import SimpleNamespace

import job_doubles
import pytest

from cufep import scheduler, workflow
from cufep.workflow import LegJob, combine_ligand, leg_state, run_safely, write_leg_result


def _job(tmp_path, name, leg="solvent"):
    return LegJob(ligand=name, leg=leg, repeat=0, lig_dir=str(tmp_path / name), devices=[], config={},
                  production_ns=1.0)


def _abfe_leg(dg, leg):
    return {"leg": leg, "delta_g_decouple": dg, "delta_g_mbar_error": 0.4, "restraint_release": 0.0, "lrc": 0.0,
            "backend": "openmm", "analysis": {"stage_delta_g": {"vanish": dg}, "min_overlap": 0.2}, "n_states": 15,
            "production_ns": 5.0, "notes": [], "units": "kJ/mol"}


# ---- invariant 4: the restart decision through the real runner (run_safely) ------------------------------------
def test_restart_decision_of_a_fault_through_run_safely(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.safely_faulting)
    jobs = [_job(tmp_path, "fault-1")]
    lines = []
    results = scheduler.run_jobs(jobs, [0], log=lines.append, mps=False)
    leg = jobs[0].leg_dir
    print("\nRESULT:", results[0])
    print("STARTS:", (leg / "starts").read_text())
    print("ERROR.JSON:", json.loads((leg / "error.json").read_text()) if (leg / "error.json").exists() else None)
    print("LOG:", [line for line in lines if "fault-1" in line])
    assert int((leg / "starts").read_text()) == 2, "the leg with a 719 fault was not started again"
    assert "error" not in results[0]


# ---- invariant 1: the setting aside of an earlier result fails once (FileNotFoundError), the process is killed --
def test_old_result_taken_as_finished_after_one_failed_look_in_begin_leg(tmp_path, monkeypatch):
    """Reviews of 180eaec and 4bdb3df: the earlier result of a leg was not set aside where its move reported no file
    once, and the leg, whose process was then killed, was taken as finished with it. The move is tried again until
    the result is seen to be gone; the fault is injected into that move, and the test checks it was."""
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.ends_or_waits)
    jobs = [_job(tmp_path, "dies-a")]
    leg = jobs[0].leg_dir
    leg.mkdir(parents=True)
    write_leg_result(leg, {"ligand": "dies-a", "leg": "solvent", "repeat": 0, "OLD": True, "delta_g": -99.0})
    real_replace = pathlib.Path.replace
    failed = []

    def replace(self, target):
        if self.name == "result.json" and self.parent == leg and not failed:
            failed.append(str(self))
            raise FileNotFoundError(errno.ENOENT, "injected: not seen for a moment", str(self))
        return real_replace(self, target)

    monkeypatch.setattr(pathlib.Path, "replace", replace)
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    results = scheduler.run_jobs(jobs, [0], log=lambda m: None, mps=False)
    monkeypatch.setattr(pathlib.Path, "replace", real_replace)
    assert failed, "the fault was not injected"
    assert "error" in results[0] and leg_state(leg)[0] == "failed"
    assert json.loads((leg / "result.previous.json").read_text())["OLD"] is True     # set aside, not lost


def test_an_earlier_result_not_seen_once_as_it_is_set_aside_is_kept_on_the_cpu(tmp_path, monkeypatch):
    """Review of 4bdb3df (P1): on the CPU, the move of an earlier result reported no file once; the run went on, and
    its failure deleted that result. It is set aside once it is seen to be there; one that cannot be set aside keeps
    the leg from starting, and stays."""
    job = _job(tmp_path, "lig", leg="complex")
    job.leg_dir.mkdir(parents=True)
    write_leg_result(job.leg_dir, {"leg": "complex", "OLD": True, "delta_g_decouple": 160.0})
    real_replace = pathlib.Path.replace
    failures = {"left": 1}

    def replace(self, target):
        if self.name == "result.json" and failures["left"] > 0:
            failures["left"] -= 1
            raise FileNotFoundError(errno.ENOENT, "injected: not seen for a moment", str(self))
        return real_replace(self, target)

    monkeypatch.setattr(pathlib.Path, "replace", replace)
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)

    def run(job):
        raise ValueError("the MD failed")

    out = run_safely(job, run)
    assert failures["left"] == 0 and "the MD failed" in out["error"]
    assert json.loads((job.leg_dir / "result.previous.json").read_text())["OLD"] is True
    # a result that is there and can never be moved: the leg does not start, and the result stays
    (job.leg_dir / "result.json").write_text(json.dumps({"leg": "complex", "OLD": 2}))
    failures["left"] = 99
    ran = []
    out = run_safely(job, lambda job: ran.append(job) or {})
    assert ran == [] and "could not be recorded" in out["error"]
    # tried as every record: three times, not three times three (review of 499b243: the runner tried the start again
    # around the attempts of begin_leg)
    assert 99 - failures["left"] == workflow.READ_ATTEMPTS
    assert json.loads((job.leg_dir / "result.json").read_text())["OLD"] == 2


# ---- invariant 2: one read of result.json fails once (FileNotFoundError) while the combination reads it ----------
def test_one_unseen_result_drops_a_finished_leg_from_the_combination(tmp_path, monkeypatch):
    lig = tmp_path / "lig"
    for r in range(3):
        for leg, dg in (("complex", 160.0 + r), ("solvent", 80.0)):
            d = lig / f"repeat_{r}" / leg
            d.mkdir(parents=True)
            write_leg_result(d, _abfe_leg(dg, leg))
    clean = combine_ligand(lig, "lig", 3, publish=False)
    real = workflow._look_at
    looks = []

    def look_at(path):
        if path.name == "result.json" and path.parent.name == "complex" and path.parent.parent.name == "repeat_2":
            looks.append(path)
            if len(looks) == 2:                          # the read of the combination (the first is its digest)
                return "absent", None                    # FileNotFoundError for a file that is there
        return real(path)

    monkeypatch.setattr(workflow, "_look_at", look_at)
    faulty = combine_ligand(lig, "lig", 3, publish=True)
    from cufep.run import failed_legs
    print("\nCLEAN:", clean["n_repeats"], clean.get("dg_bind"))
    print("ONE FAILED READ:", faulty["n_repeats"], faulty.get("dg_bind"), faulty["failed_legs"], faulty["warnings"])
    print("EXIT LINES:", failed_legs([dict(faulty, selected_legs=[[r, g] for r in range(3)
                                                                  for g in ("complex", "solvent")])]))
    print("PUBLISHED ligand result.json n_repeats:", json.loads((lig / "result.json").read_text())["n_repeats"])
    assert faulty["n_repeats"] == clean["n_repeats"]


# ---- invariant 2 (rbfe analyze --write): one read fails once and the stored ddG is replaced by none --------------
def test_rbfe_analyze_write_erases_a_ddg_after_one_unseen_read(tmp_path, monkeypatch):
    import test_rbfe_network as rn

    from cufep.rbfe.run import rewrite_results

    run = tmp_path / "run"
    rn._run_directory(run, {"a~b": (-12.0, -10.5), "b~c": (-8.0, -9.0)})
    first = rewrite_results(run)
    real = workflow._look_at
    once = []

    def look_at(path):
        if path.name == "result.json" and "a~b" in str(path) and path.parent.name == "complex" and not once:
            once.append(path)
            return "absent", None
        return real(path)

    monkeypatch.setattr(workflow, "_look_at", look_at)
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    rewrite_results(run)
    written = json.loads((run / "summary.json").read_text())
    print("\nBEFORE:", [(e["edge"], e.get("ddg")) for e in first["edges"]], first.get("dg"))
    print("WRITTEN AFTER ONE FAILED READ:", [(e["edge"], e.get("ddg")) for e in written["edges"]], written.get("dg"))
    print("edges.csv:", (run / "edges.csv").read_text())
    assert written["edges"][0].get("ddg") is not None


# ---- invariant 3: one read of started.json fails with EIO at the end of a killed job ---------------------------------
def test_one_failed_exists_stops_the_other_jobs(tmp_path, monkeypatch):
    """Reviews of 180eaec and 4bdb3df: one failed look at the marker of the start of a job that was killed stopped
    every other job. The fault is injected into the read the end of the job makes, and the test checks it was."""
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.ends_or_waits)
    monkeypatch.setattr(scheduler, "STOP_GRACE_SECONDS", 5.0)
    jobs = [_job(tmp_path, "dies-a"), _job(tmp_path, "waits-dies-a")]
    target = jobs[0].leg_dir / workflow.STARTED_FILE
    real_read = pathlib.Path.read_text
    failed = []

    def read_text(self, *args, **kwargs):
        if str(self) == str(target) and not failed:
            failed.append(str(self))
            raise OSError(errno.EIO, "Input/output error (injected)", str(self))
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    results = scheduler.run_jobs(jobs, [0, 1], log=lambda line: None, mps=False)
    monkeypatch.setattr(pathlib.Path, "read_text", real_read)
    assert failed, "the fault was not injected"
    assert "ended without a result (exit code 3)" in results[0]["error"]
    assert "error" not in results[1] and "ended without a result (exit code 3)" in results[1]["told"]


# ---- invariant 2: the unlink of started.json fails once after the result was written ----------------------------
def test_one_failed_unlink_of_the_start_marker_fails_a_finished_leg(tmp_path, monkeypatch):
    job = _job(tmp_path, "lig", leg="complex")
    real_unlink = pathlib.Path.unlink
    failed = []

    def unlink(self, *args, **kwargs):
        if self.name == workflow.STARTED_FILE and not failed:
            failed.append(str(self))
            raise OSError(errno.EIO, "Input/output error (injected)", str(self))
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "unlink", unlink)

    def run(job):
        write_leg_result(job.leg_dir, _abfe_leg(161.0, "complex"))
        return {}

    out = run_safely(job, run)
    monkeypatch.setattr(pathlib.Path, "unlink", real_unlink)
    print("\nRETURNED:", {k: v for k, v in out.items() if k != "traceback"})
    print("FILES:", sorted(p.name for p in job.leg_dir.iterdir()))
    print("LEG_STATE:", leg_state(job.leg_dir)[0])
    assert "error" not in out


# ---- invariant 5: legacy record of edges not run (summary.json of d78e2a8) is lost after one failed read ---------
def test_legacy_not_run_record_lost_after_one_failed_read(tmp_path, monkeypatch):
    import test_rbfe_network as rn

    from cufep.rbfe.run import rewrite_results

    run = tmp_path / "run"
    rn._run_directory(run, {"a~b": (-12.0, -10.5), "b~c": (-8.0, -9.0)})
    rewrite_results(run)
    control_dir = tmp_path / "control"
    rn._run_directory(control_dir, {"a~b": (-12.0, -10.5), "b~c": (-8.0, -9.0)})
    rewrite_results(control_dir)
    # the directory as d78e2a8 left it: b~c did not run in the last run of the set; its legs hold an earlier result
    summary = json.loads((run / "summary.json").read_text())
    summary["edges"][1] = {"edge": "b~c", "ligand_a": "b", "ligand_b": "c", "repeats": [],
                           "not_run": "not run in this run: the preparation failed"}
    summary["not_run"] = {"b~c": "the preparation failed"}
    (run / "summary.json").write_text(json.dumps(summary))
    (control_dir / "summary.json").write_text(json.dumps(summary))
    control = rewrite_results(control_dir)               # the same directory, no fault
    print("\nCONTROL (no fault):", [(e["edge"], e.get("ddg"), e.get("not_run")) for e in control["edges"]],
          control.get("not_run"))
    assert workflow.units_not_run(run) == {"b~c": "the preparation failed"}
    real_read = pathlib.Path.read_text
    calls = []

    def read_text(self, *args, **kwargs):
        if self.name == "summary.json":
            calls.append(1)
            if len(calls) == 2:                          # the read of units_not_run
                raise OSError(errno.EIO, "Input/output error (injected)", str(self))
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    rewrite_results(run)
    monkeypatch.setattr(pathlib.Path, "read_text", real_read)
    after = json.loads((run / "summary.json").read_text())
    print("\nEDGES WRITTEN:", [(e["edge"], e.get("ddg"), e.get("not_run")) for e in after["edges"]])
    print("not_run in summary:", after.get("not_run"), " not_run.json:", (run / "not_run.json").exists())
    again = rewrite_results(run)                         # no fault now
    print("NEXT ANALYZE --write:", [(e["edge"], e.get("ddg")) for e in again["edges"]])
    assert "ddg" not in after["edges"][1]


def test_the_dropped_repeat_stays_in_later_runs_of_other_ligands(tmp_path, monkeypatch):
    """Follow-up: the digest was taken from the first look (finished), the combination from the second (missing)."""
    from cufep.config.schema import AnalysisConfig
    from cufep.workflow import stored_ligand_result

    lig = tmp_path / "lig"
    for r in range(3):
        for leg, dg in (("complex", 160.0 + r), ("solvent", 80.0)):
            d = lig / f"repeat_{r}" / leg
            d.mkdir(parents=True)
            write_leg_result(d, _abfe_leg(dg, leg))
    real = workflow._look_at
    looks = []

    def look_at(path):
        if path.name == "result.json" and path.parent.name == "complex" and path.parent.parent.name == "repeat_2":
            looks.append(path)
            if len(looks) == 2:
                return "absent", None
        return real(path)

    monkeypatch.setattr(workflow, "_look_at", look_at)
    combine_ligand(lig, "lig", 3, AnalysisConfig(), publish=True)       # as `cufep run` of this ligand does
    monkeypatch.setattr(workflow, "_look_at", real)
    later = stored_ligand_result(lig, "lig")                            # `cufep run --ligand other`, no fault
    print("\nLATER RUN OF ANOTHER LIGAND SHOWS:", later["n_repeats"], later.get("dg_bind"),
          later.get("combined_again_from_legs"))
    assert later["n_repeats"] == 3


# ======== an independent review of 4bdb3df: the records of a failure are written whatever else fails ========
# ---- A (invariant 4): one failed unlink of result.json in write_leg_error loses the restart decision -------------
def test_a_failed_unlink_of_the_result_does_not_lose_the_restart_decision(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.fault_with_one_failed_unlink)
    jobs = [_job(tmp_path, "fault-1")]
    lines = []
    results = scheduler.run_jobs(jobs, [0], log=lines.append, mps=False)
    leg = jobs[0].leg_dir
    # (the double writes a result of its first start before the fault, which the error drops: review of 499b243)
    assert (leg / "injected_unlink").exists(), "the fault was not injected"
    assert int((leg / "starts").read_text()) == 2, "the 719 fault of the leg was not started again"
    assert "error" not in results[0]


# ---- A' (invariant 4, CPU-free direct): the same in run_safely alone -----------------------------------------------
def test_a_failed_unlink_of_the_result_does_not_keep_the_error_from_being_written(tmp_path, monkeypatch):
    job = _job(tmp_path, "lig")
    real_unlink = pathlib.Path.unlink
    failed = []

    def unlink(self, *args, **kwargs):
        if self.name == "result.json" and not failed:
            failed.append(str(self))
            raise OSError(errno.EIO, "Input/output error (injected)", str(self))
        return real_unlink(self, *args, **kwargs)

    def run(job):
        # a result of this start, then the failure: the error drops that result, and that unlink fails (review of
        # 499b243: without a result of the start the drop was never reached)
        write_leg_result(job.leg_dir, _abfe_leg(80.0, "solvent"))
        monkeypatch.setattr(pathlib.Path, "unlink", unlink)
        raise ValueError("a mistake")

    out = run_safely(job, run)
    monkeypatch.setattr(pathlib.Path, "unlink", real_unlink)
    assert failed, "the fault was not injected"
    assert "a mistake" in out["error"] and leg_state(job.leg_dir)[0] == "failed"
    assert (job.leg_dir / "error.json").exists() and workflow.failure_record(job.leg_dir).exists()


# ---- B (invariant 2): a refreshed result after a marker left by one failed unlink turns the leg into a failure -----
def test_a_result_made_again_beside_a_left_marker_of_its_start_stays_finished(tmp_path, monkeypatch):
    from cufep.config.schema import AnalysisConfig
    from cufep.workflow import combine_ligand, refresh_leg_result

    lig = tmp_path / "lig"
    real_unlink = pathlib.Path.unlink
    failed = []

    def unlink(self, *args, **kwargs):
        if self.name == workflow.STARTED_FILE and "repeat_0/complex" in str(self) and not failed:
            failed.append(str(self))
            raise OSError(errno.EIO, "Input/output error (injected)", str(self))
        return real_unlink(self, *args, **kwargs)

    for leg, dg in (("complex", 160.0), ("solvent", 80.0)):
        job = LegJob(ligand="lig", leg=leg, repeat=0, lig_dir=str(lig), devices=[], config={}, production_ns=1.0)
        monkeypatch.setattr(pathlib.Path, "unlink", unlink)

        def run(job, dg=dg, leg=leg):
            write_leg_result(job.leg_dir, _abfe_leg(dg, leg))
            return {}

        out = run_safely(job, run)
        monkeypatch.setattr(pathlib.Path, "unlink", real_unlink)
        assert "error" not in out
    complex_dir = lig / "repeat_0" / "complex"
    before = combine_ligand(lig, "lig", 1, publish=False)
    print("\nINJECTED:", failed)
    print("BEFORE REFRESH:", leg_state(complex_dir)[0], before["n_repeats"], before.get("dg_bind"))
    # the samples, analysed again with this run's analysis: a stand-in for the analysis itself
    (complex_dir / "hrex").mkdir()
    (complex_dir / "hrex" / "samples.h5").write_bytes(b"")
    monkeypatch.setattr(workflow, "result_from_samples",
                        lambda leg_dir, analysis, run, **kw: dict(_abfe_leg(160.0, "complex"),
                                                                  analysis_record=workflow.analysis_record(analysis)))
    how = refresh_leg_result(complex_dir, AnalysisConfig(), log=print)
    (complex_dir / "hrex" / "samples.h5").unlink()            # (the stand-in samples: not read by the combination)
    after = combine_ligand(lig, "lig", 1, publish=False)
    print("REFRESH:", how, "FILES:", sorted(p.name for p in complex_dir.iterdir()))
    print("AFTER REFRESH:", leg_state(complex_dir), after["n_repeats"], after.get("dg_bind"), after["failed_legs"])
    assert leg_state(complex_dir)[0] == "finished"


# ---- C (invariant 2/3): one failed write of started.json in the job process fails the leg for good -------------
def test_one_failed_start_write_in_the_job_process_is_tried_again(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.fault_with_one_failed_start_write)
    jobs = [_job(tmp_path, "ok-0")]
    lines = []
    results = scheduler.run_jobs(jobs, [0], log=lines.append, mps=False)
    leg = jobs[0].leg_dir
    print("\nINJECTED:", (leg / "injected_start").exists())
    print("RESULT:", {k: v for k, v in results[0].items() if k != "traceback"})
    print("STARTS:", (leg / "starts").read_text() if (leg / "starts").exists() else 0)
    print("LOG:", [line for line in lines if "ok-0" in line])
    assert "error" not in results[0]


# ---- D (invariant 5/2): a compound whose legs all finished is recorded as not run after one failed timing write ----
def test_a_compound_whose_timing_could_not_be_written_is_not_recorded_as_not_run(tmp_path, monkeypatch):
    import errno as _errno

    import job_doubles
    import test_benchmarks as tb

    from cufep import run as driver
    from cufep.benchmarks import configs
    from cufep.workflow import ligand_directories

    assert tb._subset_files(tmp_path).exit_code == 0
    out = (tmp_path / "out").resolve()
    names = [c["name"] for c in configs.read_index(out)["compounds"]][:1]
    real_publish = driver.publish_text
    failed_once = []

    def publish_text(path, text):
        if Path(path).parent.name == "timing" and not failed_once:
            failed_once.append(str(path))
            raise OSError(_errno.EIO, "Input/output error (injected)", str(path))
        return real_publish(path, text)

    class Monitor:
        gpus = [0]

        def mean(self):
            return {0: None}

        def mean_over(self, intervals):
            return {0: None}

    def run_compound(protocol, name, cfg, out_dir, experiment, log, planned=None):
        # what `cufep run` of the compound leaves: every leg of every repeat finished; then, after the jobs, the
        # timing of the compound is written (run.write_timing) and its one write fails once
        lig_dir = ligand_directories(out_dir, [name])[name]
        for r in range(cfg.sampling.repeats):
            for leg, dg in (("complex", 160.0 + r), ("solvent", 80.0)):
                job = LegJob(ligand=name, leg=leg, repeat=r, lig_dir=str(lig_dir), devices=[], config={},
                             production_ns=1.0)
                assert "error" not in run_safely(job, lambda job, dg=dg, leg=leg: write_leg_result(
                    job.leg_dir, _abfe_leg(dg, leg)) or {})
        (Path(out_dir) / "timing").mkdir(exist_ok=True)
        driver.write_timing(Path(out_dir), [], 0.0, 0.0, Monitor(), False, log, file_name=f"timing/{name}.json")
        return []

    from pathlib import Path

    monkeypatch.setattr(driver, "publish_text", publish_text)
    monkeypatch.setattr(configs, "PREFETCH", job_doubles.prefetch_double)
    monkeypatch.setattr(configs, "RUN_COMPOUND", run_compound)
    summary, failed = configs.run_files(out, only=names, log=lambda line: None)
    monkeypatch.setattr(driver, "publish_text", real_publish)
    rows = summary if isinstance(summary, list) else summary.get("ligands", summary)
    print("\nINJECTED:", failed_once)
    print("FAILED:", failed)
    print("SET ROW:", [(s["ligand"], s.get("n_repeats"), s.get("dg_bind"), s.get("failed_legs")) for s in rows])
    print("not_run.json:", (out / "not_run.json").read_text() if (out / "not_run.json").exists() else None)
    assert names[0] not in json.loads((out / "not_run.json").read_text()).get("units", {}) \
        if (out / "not_run.json").exists() else True


# ======== the review of the owner of 4bdb3df ========
def test_an_error_of_null_is_the_end_of_that_job_alone(tmp_path, monkeypatch):
    """Review of 4bdb3df (P2): an error of the current start whose text was null broke the log of the scheduler
    outside the guard of the read, and every job of the run stopped (exit code 143). The error of an ended job is a
    text, and the whole end of one job is that job's alone."""
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.leaves_an_error_of_null)
    jobs = [_job(tmp_path, "null-a"), _job(tmp_path, "fault-0")]
    results = scheduler.run_jobs(jobs, [0, 1], log=lambda line: None, mps=False)
    assert "holds no error" in results[0]["error"] and "error" not in results[1]


def test_the_record_of_the_units_not_run_is_read_as_every_record_is(tmp_path, monkeypatch):
    """Review of 4bdb3df (P1): a failed read of not_run.json and then one look that did not see it were taken for no
    record, and a ligand left out came back (-2.000 kcal/mol). It is read as every record is."""
    import test_workflow as tw

    from cufep.workflow import record_units_not_run, units_not_run

    record_units_not_run(tmp_path, ["jmc_23"], {"jmc_23": "its file could not be read"})
    plan: dict = {}
    tw._looks_that_fail(monkeypatch, workflow, plan)
    plan["not_run.json"] = ["unreadable", "absent"]
    assert units_not_run(tmp_path) == {"jmc_23": "its file could not be read"} and plan["not_run.json"] == []


def test_a_leg_set_aside_with_its_directory_is_a_change_of_the_stored_result(tmp_path):
    """Review of 4bdb3df (P2): a leg that confines the receptor, set aside with its directory after the ligand was
    combined, was no longer looked at, and a run of another ligand showed the stored result (-9.560 kcal/mol). Every
    leg the stored result was combined from is looked at."""
    import shutil

    from cufep.workflow import stored_ligand_result

    lig = tmp_path / "lig"
    for leg, dg in (("complex", 160.0), ("solvent", 80.0), ("receptor_apo", 3.0)):
        d = lig / "repeat_0" / leg
        d.mkdir(parents=True)
        write_leg_result(d, dict(_abfe_leg(dg, "complex" if leg == "receptor_apo" else leg), leg=leg))
    stored = combine_ligand(lig, "lig", 1)
    assert "0/receptor_apo" in stored["leg_digests"]
    assert not stored_ligand_result(lig, "lig").get("combined_again_from_legs")
    shutil.move(str(lig / "repeat_0" / "receptor_apo"), str(tmp_path / "set_aside"))
    later = stored_ligand_result(lig, "lig")
    assert later.get("combined_again_from_legs") and any("receptor_apo" in w for w in later["warnings"])


# ======== the review of the owner of 499b243, and an independent review of 499b243 ========
class _Monitor:
    """The monitor of the GPUs a run hands its timing (no GPU here)."""
    gpus = [0]

    def mean(self):
        return {0: None}

    def mean_over(self, intervals):
        return {0: None}


@pytest.mark.parametrize("line", ["started again in a new process", " finished ("])
def test_a_line_of_the_log_that_fails_changes_no_decision_of_the_scheduler(tmp_path, monkeypatch, line):
    """Review of 499b243 (P1): a line of the log of the scheduler that failed once ended a leg that was to start
    again after a 719 fault, after one start, and failed a leg whose result was there. The decision is made first,
    and a line of a log never raises."""
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.safely_faulting)
    jobs = [_job(tmp_path, "fault-1")]
    injected = []

    def log(message):
        if line in str(message) and not injected:
            injected.append(message)
            raise OSError(errno.EIO, "Input/output error (injected)")

    results = scheduler.run_jobs(jobs, [0], log=log, mps=False)
    leg = jobs[0].leg_dir
    assert injected, "the fault was not injected"
    assert int((leg / "starts").read_text()) == 2 and "error" not in results[0] and leg_state(leg)[0] == "finished"


def test_a_result_that_can_never_be_set_aside_is_tried_three_times_by_the_scheduler(tmp_path, monkeypatch):
    """Review of 499b243: the scheduler tried the record of a start again around begin_leg, which tries each of its
    operations: nine attempts to set an earlier result aside under a fault that stays, for the three of every
    record. The leg does not start, and its result stays."""
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.ends_or_waits)
    jobs = [_job(tmp_path, "dies-a")]
    leg = jobs[0].leg_dir
    leg.mkdir(parents=True)
    write_leg_result(leg, {"ligand": "dies-a", "leg": "solvent", "repeat": 0, "OLD": True, "delta_g": -99.0})
    real_replace = pathlib.Path.replace
    attempts = []

    def replace(self, target):
        if self.name == "result.json" and self.parent == leg:
            attempts.append(str(self))
            raise OSError(errno.EIO, "Input/output error (injected)", str(self))
        return real_replace(self, target)

    monkeypatch.setattr(pathlib.Path, "replace", replace)
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    results = scheduler.run_jobs(jobs, [0], log=lambda m: None, mps=False)
    monkeypatch.setattr(pathlib.Path, "replace", real_replace)
    assert len(attempts) == workflow.READ_ATTEMPTS
    assert "could not be recorded" in results[0]["error"] and leg_state(leg)[0] == "failed"
    assert json.loads((leg / "result.json").read_text())["OLD"] is True


def test_the_legs_that_confine_the_receptor_are_failed_legs_of_a_run_that_did_not_run_them(tmp_path, monkeypatch):
    """Review of 499b243 (P1, ABFE): with receptor_reorganization.mode confine_release, the batch of the legs that
    confine the receptor was not made (one failed read of prep/apo.json) or did not start, after the complex and
    solvent legs had run; the legs of an earlier run confined by the same restraint were combined with this run's
    complex leg (-9.560 kcal/mol in the summary of a set). What a run was to run and did not run is settled as its
    batches return: recorded failed beside those legs, and handed over with the error."""
    import test_receptor_cycle as rc

    from cufep import run as driver
    from cufep.config.auto import AutoReport
    from cufep.receptor_cycle import APO, HOLO, RESTRAINT_FILE, receptor_leg_result
    from cufep.workflow import failed_in_this_run, ligand_directories

    cfg = rc._config(**rc.ON, sampling={"repeats": 1})
    out_dir = tmp_path / "run"
    lig_dir = ligand_directories(out_dir, ["lig"])["lig"]
    (lig_dir / "prep").mkdir(parents=True)
    (lig_dir / "prep" / "prep.json").write_text(json.dumps({"n_atoms_complex": 100, "n_atoms_solvent": 50}))
    (lig_dir / "prep" / "apo.json").write_text(json.dumps({"n_atoms": 90}))
    # an earlier run: every leg of the repeat, the receptor confined by the restraint "w"
    rc._other_legs(lig_dir, 0, "w")
    for name, seed in ((APO, 5), (HOLO, 6)):
        leg_dir = lig_dir / "repeat_0" / name
        rc._confining_leg(leg_dir, 0.2, seed, n=400)
        write_leg_result(leg_dir, receptor_leg_result(leg_dir, cfg, {
            "ligand": "lig", "leg": name, "repeat": 0, "backend": "openmm", "notes": [],
            "receptor_restraint_sha256": "w"}))
    assert "dg_bind" in combine_ligand(lig_dir, "lig", 1, publish=False)
    batches = []

    def execute_jobs(jobs, gpus, factor, log):
        batches.append({(job.repeat, job.leg) for job in jobs})
        if len(batches) == 2:
            raise RuntimeError("the batch of the legs that confine the receptor did not start (injected)")
        for job in jobs:                # this run's complex leg, confined by the same restraint, and solvent leg
            result = json.loads((job.leg_dir / "result.json").read_text())
            if job.leg == "complex":
                (job.leg_dir / RESTRAINT_FILE).write_text("{}")
            write_leg_result(job.leg_dir, dict(result, delta_g_decouple=result["delta_g_decouple"] + 1.0))
        return [{"ligand": job.ligand, "leg": job.leg, "repeat": job.repeat} for job in jobs], _Monitor(), False

    apo = lig_dir / "prep" / "apo.json"
    real_read = pathlib.Path.read_text
    injected = []

    def read_text(self, *args, **kwargs):
        if str(self) == str(apo) and not injected:
            injected.append(str(self))
            raise OSError(errno.EIO, "Input/output error (injected)", str(self))
        return real_read(self, *args, **kwargs)

    for name in ("check_before_writing", "prepare_ligand", "prepare_apo", "check_before_jobs"):
        monkeypatch.setattr(driver, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(driver, "execute_jobs", execute_jobs)
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    with pytest.raises(RuntimeError, match="did not start") as raised:
        driver._run(cfg, out_dir, False, lambda line: None, part_of_set="lig",
                    planned=(cfg, AutoReport(), None, [SimpleNamespace(name="lig")]))
    monkeypatch.setattr(pathlib.Path, "read_text", real_read)
    assert injected, "the fault was not injected"
    # the batch was made whatever one read of its sizes did, and it did not start
    assert batches == [{(0, "complex"), (0, "solvent")}, {(0, APO), (0, HOLO)}]
    # the legs it did not run go with the error and are recorded failed beside them: no reader combines them
    assert set(failed_in_this_run(raised.value.failed_legs, "lig")) == {(0, APO), (0, HOLO)}
    assert [leg_state(lig_dir / "repeat_0" / name)[0] for name in (APO, HOLO)] == ["failed", "failed"]
    out = combine_ligand(lig_dir, "lig", 1, publish=False)
    assert "dg_bind" not in out and sorted(map(tuple, out["failed_leg_ids"])) == [(0, APO), (0, HOLO)]


def test_the_failed_legs_of_an_edge_are_settled_before_its_log_and_go_with_a_later_error(tmp_path, monkeypatch):
    """Review of 499b243 (P1, RBFE): the solvent leg of an edge failed, its earlier result could not be set aside and
    neither record of the failure could be written; the complex leg finished. One line of the log that failed lost
    the failed legs of the run, and the set made the ddG of this run's complex leg and the earlier solvent leg
    (5.000 kcal/mol). They are settled as the batch returns: a line of the log changes nothing, and an error raised
    later hands them over."""
    from pathlib import Path

    import test_rbfe_network as rn
    import test_rbfe_run as rr

    from cufep import run as run_module
    from cufep.config.auto import AutoReport
    from cufep.rbfe import run as rbfe_run
    from cufep.rbfe.config import RbfeConfig
    from cufep.workflow import failed_in_this_run

    out_dir = tmp_path / "run"
    rr._ligands(tmp_path, out_dir)
    rcfg = RbfeConfig.model_validate({**rr._config(tmp_path, out_dir, "fixed").model_dump(mode="json"),
                                      "network": {"edges": [["toluene", "phenol"]]}})
    edge = "toluene~phenol"
    rn._write_legs(out_dir, edge, 0, rn._with_moves(-12.0, rn._moves()), rn._with_moves(-10.5, rn.NO_MOVES))
    rn._prepared(out_dir, edge, "toluene", "phenol")

    def jobs_of_the_run(jobs, gpus, factor, log):
        results = []
        for job in jobs:
            identity = {"edge": job.edge, "leg": job.leg, "repeat": job.repeat}
            if job.leg == "complex":    # this run's complex leg
                write_leg_result(Path(job.edge_dir) / "repeat_0" / "complex", rn._with_moves(-7.0, rn._moves()))
                results.append({**identity, "delta_g": -7.0 * 4.184})
            else:                       # its earlier result stays, and no record of its failure could be written
                results.append({**identity, "error": "the start of this leg could not be recorded (injected)"})
        return results, _Monitor(), False

    monkeypatch.setattr(rbfe_run, "check_before_writing", lambda *args, **kwargs: None)
    monkeypatch.setattr(rbfe_run, "check_windows_of_the_solvent_leg", lambda *args, **kwargs: None)
    monkeypatch.setattr("cufep.rbfe.prep.prepare_edge", lambda *args, **kwargs: {
        "legs": {leg: {"n_atoms_a": 100} for leg in ("complex", "solvent")}})
    monkeypatch.setattr(run_module, "execute_jobs", jobs_of_the_run)
    planned = (rcfg, AutoReport(), None)
    injected = []

    def log(line):
        if str(line).startswith("FAILED") and not injected:
            injected.append(line)
            raise OSError(errno.EIO, "Input/output error (injected)")

    summary = rbfe_run._run(rcfg, out_dir, False, log, part_of_set=edge, planned=planned)
    assert injected, "the fault was not injected"
    assert "ddg" not in summary["edges"][0] and (0, "solvent") in failed_in_this_run(summary["failed_in_this_run"],
                                                                                      edge)

    def fails(*args, **kwargs):
        raise RuntimeError("a step after the jobs failed (injected)")

    monkeypatch.setattr(run_module, "write_timing", fails)
    with pytest.raises(RuntimeError, match="after the jobs") as raised:
        rbfe_run._run(rcfg, out_dir, False, lambda line: None, part_of_set=edge, planned=planned)
    assert (0, "solvent") in failed_in_this_run(raised.value.failed_legs, edge)


def test_the_legs_a_run_hands_over_with_its_error_are_left_out_of_the_set(tmp_path, monkeypatch):
    """Review of 499b243 (P1): a run that raised after its jobs gave the set its error as a line of text alone, and
    the legs it had failed were combined from what their directories held. The legs it hands over with its error
    are failed legs of the set, whatever their directories hold."""
    import test_benchmarks as tb

    from cufep.benchmarks import configs
    from cufep.workflow import FailedLeg, ligand_directories

    assert tb._subset_files(tmp_path).exit_code == 0
    out = (tmp_path / "out").resolve()
    name = configs.read_index(out)["compounds"][0]["name"]
    repeats = []

    def run_compound(protocol, name, cfg, out_dir, experiment, log, planned=None):
        lig_dir = ligand_directories(out_dir, [name])[name]
        repeats.append(cfg.sampling.repeats)
        for r in range(cfg.sampling.repeats):
            for leg, dg in (("complex", 160.0 + r), ("solvent", 80.0)):
                d = lig_dir / f"repeat_{r}" / leg
                d.mkdir(parents=True, exist_ok=True)
                write_leg_result(d, _abfe_leg(dg, leg))     # (the solvent leg of repeat 0: an earlier result)
        exc = RuntimeError("a step after the jobs failed (injected)")
        exc.jobs_ended = True
        exc.failed_legs = [FailedLeg(f"{name}: solvent leg of repeat 0: it failed", name, 0, "solvent")]
        raise exc

    monkeypatch.setattr(configs, "PREFETCH", job_doubles.prefetch_double)
    monkeypatch.setattr(configs, "RUN_COMPOUND", run_compound)
    configs.run_files(out, only=[name], log=lambda line: None)
    row = {s["ligand"]: s for s in json.loads((out / "summary.json").read_text())}[name]
    assert [0, "solvent"] in row["failed_leg_ids"] and row["n_repeats"] == repeats[0] - 1


@pytest.mark.parametrize("fault", ["read", "unlink", "set"])
def test_a_timing_that_fails_stops_no_compound_of_a_set(tmp_path, monkeypatch, fault):
    """Review of 499b243 (P1) and an independent review of it: one failed read or removal of the timing of a compound
    stopped every later compound of a set and the record of a compound that had not run; a failed write of the
    timing of the set raised. A timing decides nothing: what fails of it is a line of the log (docs/protocol.md)."""
    from pathlib import Path

    import test_benchmarks as tb

    from cufep import run as driver
    from cufep.benchmarks import configs
    from cufep.workflow import ligand_directories, units_not_run

    assert tb._subset_files(tmp_path).exit_code == 0
    out = (tmp_path / "out").resolve()
    a, b, c = [entry["name"] for entry in configs.read_index(out)["compounds"]][:3]
    (out / "configs" / f"{a}.yaml").unlink()                    # a: its file cannot be read, and it does not run
    ran = []

    def run_compound(protocol, name, cfg, out_dir, experiment, log, planned=None):
        ran.append(name)
        lig_dir = ligand_directories(out_dir, [name])[name]
        for r in range(cfg.sampling.repeats):
            for leg, dg in (("complex", 160.0 + r), ("solvent", 80.0)):
                job = LegJob(ligand=name, leg=leg, repeat=r, lig_dir=str(lig_dir), devices=[], config={},
                             production_ns=1.0)
                assert "error" not in run_safely(job, lambda job, dg=dg, leg=leg: write_leg_result(
                    job.leg_dir, _abfe_leg(dg, leg)) or {})
        driver.write_timing(Path(out_dir), [], 0.0, 0.0, _Monitor(), False, log, file_name=f"timing/{name}.json")
        return []

    target = out / "timing" / f"{b}.json"
    injected = []
    if fault == "set":
        def write_set_timing(*args, **kwargs):
            injected.append("timing.json")
            raise OSError(errno.EIO, "Input/output error (injected)")

        monkeypatch.setattr(configs, "write_set_timing", write_set_timing)
    else:
        method = {"read": "read_text", "unlink": "unlink"}[fault]
        real = getattr(pathlib.Path, method)

        def faulty(self, *args, **kwargs):
            if str(self) == str(target) and not injected:
                injected.append(str(self))
                raise OSError(errno.EIO, "Input/output error (injected)", str(self))
            return real(self, *args, **kwargs)

        monkeypatch.setattr(pathlib.Path, method, faulty)
    monkeypatch.setattr(configs, "PREFETCH", job_doubles.prefetch_double)
    monkeypatch.setattr(configs, "RUN_COMPOUND", run_compound)
    configs.run_files(out, only=[a, b, c], log=lambda line: None)
    monkeypatch.undo()
    assert injected, "the fault was not injected"
    assert ran == [b, c] and (out / "summary.json").exists() and a in units_not_run(out)


def test_one_failed_write_of_the_timing_of_a_leg_does_not_fail_a_leg_that_ended_well(tmp_path, monkeypatch):
    """An independent review of 499b243: one failed write of timing.json at the end of a leg (finish_leg, the end
    of every leg) kept its result from being written, and the leg failed for good."""
    from pathlib import Path

    import cufep.files as files
    from cufep.engine import leg as engine_leg

    job = _job(tmp_path, "lig", leg="complex")
    real = files.publish_text
    injected = []

    def publish_text(path, text):
        if Path(path).name == "timing.json" and Path(path).parent == job.leg_dir and not injected:
            injected.append(str(path))
            raise OSError(errno.EIO, "Input/output error (injected)", str(path))
        return real(path, text)

    monkeypatch.setattr(files, "publish_text", publish_text)

    def run(job):
        leg_run = SimpleNamespace(timing={"phases": {}}, leg_dir=job.leg_dir, job=job, log=lambda line: None)
        engine_leg.finish_leg(leg_run, _abfe_leg(161.0, "complex"), "openmm", 1000, {"ligand": job.ligand})
        return {}

    out = run_safely(job, run)
    assert injected, "the fault was not injected"
    assert "error" not in out and leg_state(job.leg_dir)[0] == "finished"


def test_one_failed_write_of_the_result_of_a_leg_is_tried_again(tmp_path, monkeypatch):
    """An independent review of 499b243: the result of a leg was written once; it is tried as every record."""
    from pathlib import Path

    job = _job(tmp_path, "lig", leg="complex")
    real = workflow.publish_text
    injected = []

    def publish_text(path, text):
        if Path(path).name == "result.json" and Path(path).parent == job.leg_dir and not injected:
            injected.append(str(path))
            raise OSError(errno.EIO, "Input/output error (injected)", str(path))
        return real(path, text)

    monkeypatch.setattr(workflow, "publish_text", publish_text)
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    out = run_safely(job, lambda job: write_leg_result(job.leg_dir, _abfe_leg(161.0, "complex")) or {})
    assert injected, "the fault was not injected"
    assert "error" not in out and leg_state(job.leg_dir)[0] == "finished"


def test_one_missed_look_at_the_restraint_of_a_complex_leg_drops_no_repeat_silently(tmp_path, monkeypatch):
    """An independent review of 499b243: one look at the restraint of a complex leg that did not see it left the legs
    that confine the receptor of that repeat out of the run without a word, and the run ended with 0. The restraint
    is looked at as every record."""
    from cufep import receptor_cycle
    from cufep.run import failed_legs

    lig = tmp_path / "lig"
    (lig / "prep").mkdir(parents=True)
    (lig / "prep" / "prep.json").write_text(json.dumps({"n_atoms_complex": 1000}))
    (lig / "prep" / "apo.json").write_text(json.dumps({"n_atoms": 900}))
    for r in range(2):
        for leg, dg in (("complex", 160.0 + r), ("solvent", 80.0)):
            d = lig / f"repeat_{r}" / leg
            d.mkdir(parents=True)
            write_leg_result(d, dict(_abfe_leg(dg, leg), receptor_restraint_sha256="abc") if leg == "complex"
                             else _abfe_leg(dg, leg))
        (lig / f"repeat_{r}" / "complex" / receptor_cycle.RESTRAINT_FILE).write_text("{}")
    cfg = SimpleNamespace(receptor_reorganization=SimpleNamespace(mode="confine_release"),
                          sampling=SimpleNamespace(production=lambda leg: 1.0))
    selected = [("lig", r, leg) for r in range(2) for leg in ("complex", "solvent")]
    clean = receptor_cycle.receptor_jobs(cfg, selected, {"lig": lig}, {}, False)
    target = lig / "repeat_1" / "complex" / receptor_cycle.RESTRAINT_FILE
    real_stat = pathlib.Path.stat
    injected = []

    def stat(self, *args, **kwargs):
        if str(self) == str(target) and not injected:
            injected.append(str(self))
            raise FileNotFoundError(errno.ENOENT, "injected: not seen for a moment", str(self))
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "stat", stat)
    faulty = receptor_cycle.receptor_jobs(cfg, selected, {"lig": lig}, {}, False)
    monkeypatch.setattr(pathlib.Path, "stat", real_stat)
    assert injected, "the fault was not injected"
    assert [(j.repeat, j.leg) for j in faulty] == [(j.repeat, j.leg) for j in clean] and len(clean) == 4
    out = combine_ligand(lig, "lig", 2, publish=False)
    out["selected_legs"], out["n_repeats_planned"] = sorted([r, leg] for _n, r, leg in selected), 2
    assert failed_legs([out]) == []


def test_one_failed_read_of_a_stored_ligand_result_keeps_its_repeats(tmp_path, monkeypatch):
    """Review of 499b243 (P2) and an independent review of it: one failed read of the stored result of a ligand that
    a run did not run made it again from every repeat its directory holds (-2.000 became -2.500 kcal/mol). It is
    read as every record."""
    from cufep.config.schema import AnalysisConfig
    from cufep.workflow import stored_ligand_result

    lig = tmp_path / "lig"
    for r in range(3):
        for leg, dg in (("complex", 160.0 + 8.0 * r), ("solvent", 80.0)):
            d = lig / f"repeat_{r}" / leg
            d.mkdir(parents=True)
            write_leg_result(d, _abfe_leg(dg, leg))
    # the last run of this ligand had sampling.repeats: 1 (an earlier run of 3 repeats left repeat_1 and repeat_2)
    combine_ligand(lig, "lig", 1, AnalysisConfig(), publish=True)
    clean = stored_ligand_result(lig, "lig")                     # `cufep run --ligand other`, no fault
    target = lig / "result.json"
    real_read = pathlib.Path.read_text
    injected = []

    def read_text(self, *args, **kwargs):
        if str(self) == str(target) and not injected:
            injected.append(str(self))
            raise OSError(errno.EIO, "Input/output error (injected)", str(self))
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    faulty = stored_ligand_result(lig, "lig")                    # the same, one read fails once
    monkeypatch.setattr(pathlib.Path, "read_text", real_read)
    assert injected, "the fault was not injected"
    assert faulty["n_repeats"] == clean["n_repeats"] == 1 and faulty.get("dg_bind") == clean.get("dg_bind")
