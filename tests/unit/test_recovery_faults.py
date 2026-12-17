"""The recovery of the records of a leg under one fault each (an independent review of 180eaec, and the review of the
owner of 180eaec): each test injects one failed read, look, stat, unlink or write and checks the outcome."""
import errno
import json
import multiprocessing as mp
import os
import pathlib
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import job_doubles
import pytest
from test_workflow import _a_run_of_some_legs, _write_ligand_legs, ligands  # noqa: F401  (a fixture)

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

    def execute_jobs(jobs, gpus, factor, log, out_dir=None):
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

    def jobs_of_the_run(jobs, gpus, factor, log, out_dir=None):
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


# ======== the review of the owner of 4b61933, and an independent review of 4b61933 ========
@pytest.mark.parametrize("op", ["unlink", "mkdir"])
def test_one_fault_in_the_begin_of_the_second_start_does_not_end_a_719_leg(tmp_path, monkeypatch, op):
    """Review of 4b61933 (P1) and an independent review of it: a leg whose first start ends with a 719 fault is
    started again; the making of its directory and the removal of the record of the failure of its first start were
    not tried as the other operations of begin_leg are, and one EIO there failed the leg for good after one start."""
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.safely_faulting)
    jobs = [_job(tmp_path, "fault-1")]
    leg = jobs[0].leg_dir
    record = workflow.failure_record(leg)
    injected = []
    real_unlink, real_mkdir = pathlib.Path.unlink, pathlib.Path.mkdir

    def unlink(self, *args, **kwargs):
        # the record of the failure of the first start, as the begin_leg of the second start removes it
        if str(self) == str(record) and self.exists() and not injected:
            injected.append(("unlink", str(self)))
            raise OSError(errno.EIO, "Input/output error (injected)", str(self))
        return real_unlink(self, *args, **kwargs)

    def mkdir(self, *args, **kwargs):
        # the directory of the leg, as the begin_leg of the second start makes sure of it
        if str(self) == str(leg) and record.exists() and not injected:
            injected.append(("mkdir", str(self)))
            raise OSError(errno.EIO, "Input/output error (injected)", str(self))
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, op, {"unlink": unlink, "mkdir": mkdir}[op])
    results = scheduler.run_jobs(jobs, [0], log=lambda m: None, mps=False)
    monkeypatch.undo()
    assert injected, "the fault was not injected"
    assert int((leg / "starts").read_text()) == 2, "the leg with a 719 fault was not started again"
    assert "error" not in results[0] and leg_state(leg)[0] == "finished"


def test_one_failed_removal_of_the_record_of_an_earlier_failure_does_not_keep_a_leg_from_running(tmp_path,
                                                                                                monkeypatch):
    """An independent review of 4b61933: a leg that failed in an earlier run is run again (on the CPU); one EIO on
    the removal of the record of its earlier failure kept it from running."""
    job = _job(tmp_path, "lig", leg="complex")
    job.leg_dir.mkdir(parents=True)
    workflow.write_leg_error(job.leg_dir, "failed in an earlier run", drop_result=False)
    record = workflow.failure_record(job.leg_dir)
    real_unlink = pathlib.Path.unlink
    injected = []

    def unlink(self, *args, **kwargs):
        if str(self) == str(record) and not injected:
            injected.append(str(self))
            raise OSError(errno.EIO, "Input/output error (injected)", str(self))
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "unlink", unlink)
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    ran = []

    def run(job):
        ran.append(1)
        write_leg_result(job.leg_dir, _abfe_leg(160.0, "complex"))
        return {}

    out = run_safely(job, run)
    monkeypatch.undo()
    assert injected, "the fault was not injected"
    assert ran == [1] and "error" not in out and leg_state(job.leg_dir)[0] == "finished"


def test_one_line_of_a_failed_leg_that_cannot_be_printed_stops_no_leg_after_it_on_the_cpu(tmp_path, monkeypatch):
    """Review of 4b61933 (P2) and an independent review of it: on the CPU (the legs one after the other in this
    process) the line printed for a failed leg failed once (EIO, a broken pipe); the OSError left the runner, and the
    leg after it never ran."""
    import builtins

    def run_leg(job):
        if job.ligand == "a":
            raise ValueError("a failure of this leg")
        write_leg_result(job.leg_dir, {"ligand": job.ligand, "leg": job.leg, "repeat": 0, "delta_g_decouple": 80.0})
        return {"ligand": job.ligand}

    monkeypatch.setattr(workflow, "run_leg", run_leg)
    real_print = builtins.print
    injected = []

    def print_(*args, **kwargs):
        if args and "FAILED" in str(args[0]) and not injected:
            injected.append(str(args[0]))
            raise OSError(errno.EIO, "Input/output error (injected)")
        return real_print(*args, **kwargs)

    monkeypatch.setattr(builtins, "print", print_)
    jobs = [_job(tmp_path, "a"), _job(tmp_path, "b")]
    results = scheduler.run_jobs(jobs, [None], log=lambda m: None, mps=False)
    monkeypatch.undo()
    assert injected, "the fault was not injected"
    assert "a failure of this leg" in results[0]["error"] and "error" not in results[1]
    assert leg_state(jobs[0].leg_dir)[0] == "failed" and leg_state(jobs[1].leg_dir)[0] == "finished"


def test_a_process_that_cannot_be_started_ends_its_leg_alone(tmp_path, monkeypatch):
    """An independent review of 4b61933: the start of the process of one job failed, and every job of the run was
    stopped. It is tried as every record is written, and one that still fails ends that leg alone, recorded."""
    import multiprocessing.context as mpc

    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.safely_faulting)
    jobs = [_job(tmp_path, "fault-0"), _job(tmp_path, "nostart-0")]
    real_start = mpc.SpawnProcess.start
    attempts = []

    def start(self):
        if self._args[0].ligand == "nostart-0":
            attempts.append(1)
            raise OSError(errno.EAGAIN, "Resource temporarily unavailable (injected)")
        return real_start(self)

    monkeypatch.setattr(mpc.SpawnProcess, "start", start)
    results = scheduler.run_jobs(jobs, [0, 1], log=lambda m: None, mps=False)
    monkeypatch.undo()
    assert len(attempts) == workflow.READ_ATTEMPTS
    assert "error" not in results[0] and "could not be started" in results[1]["error"]
    assert leg_state(jobs[0].leg_dir)[0] == "finished" and leg_state(jobs[1].leg_dir)[0] == "failed"


def test_a_batch_that_does_not_return_keeps_the_legs_that_finished_in_it(tmp_path, monkeypatch):
    """Review of 4b61933 (P1): with receptor_reorganization.mode confine_release, the batch of the legs that confine
    the receptor was interrupted after the legs of one repeat had finished in it, with this run's start; every leg of
    the batch was recorded as not run, and the finished repeat was lost (1 repeat to 0). A batch that does not return
    is settled from the records of each of its legs: one that finished in it counts, one never begun did not run."""
    import test_receptor_cycle as rc

    from cufep import run as driver
    from cufep.config.auto import AutoReport
    from cufep.receptor_cycle import APO, HOLO, RESTRAINT_FILE, receptor_leg_result
    from cufep.workflow import begin_leg, failed_in_this_run, ligand_directories

    cfg = rc._config(**rc.ON, sampling={"repeats": 2})
    out_dir = tmp_path / "run"
    lig_dir = ligand_directories(out_dir, ["lig"])["lig"]
    (lig_dir / "prep").mkdir(parents=True)
    (lig_dir / "prep" / "prep.json").write_text(json.dumps({"n_atoms_complex": 100, "n_atoms_solvent": 50}))
    (lig_dir / "prep" / "apo.json").write_text(json.dumps({"n_atoms": 90}))
    for r in range(2):                  # an earlier run: every leg, the receptor confined by the restraint "w"
        rc._other_legs(lig_dir, r, "w")
        for name, seed in ((APO, 5 + 2 * r), (HOLO, 6 + 2 * r)):
            leg_dir = lig_dir / f"repeat_{r}" / name
            rc._confining_leg(leg_dir, 0.2, seed, n=400)
            write_leg_result(leg_dir, receptor_leg_result(leg_dir, cfg, {
                "ligand": "lig", "leg": name, "repeat": r, "backend": "openmm", "notes": [],
                "receptor_restraint_sha256": "w"}))
    batches = []

    def execute_jobs(jobs, gpus, factor, log, out_dir=None):
        batches.append({(job.repeat, job.leg) for job in jobs})
        if len(batches) == 1:           # this run's complex and solvent legs end well, confined by the same restraint
            for job in jobs:
                result = json.loads((job.leg_dir / "result.json").read_text())
                if job.leg == "complex":
                    (job.leg_dir / RESTRAINT_FILE).write_text("{}")
                write_leg_result(job.leg_dir, dict(result, delta_g_decouple=result["delta_g_decouple"] + 1.0))
            return [{"ligand": job.ligand, "leg": job.leg, "repeat": job.repeat} for job in jobs], _Monitor(), False
        # the legs of repeat 0 begin (as the scheduler begins a leg) and finish; the run is interrupted before those
        # of repeat 1 begin
        for job in jobs:
            if job.repeat == 0:
                begin_leg(job.leg_dir, job)
                write_leg_result(job.leg_dir, json.loads((job.leg_dir / "result.previous.json").read_text()))
        raise RuntimeError("the run was interrupted (injected)")

    for name in ("check_before_writing", "prepare_ligand", "prepare_apo", "check_before_jobs"):
        monkeypatch.setattr(driver, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(driver, "execute_jobs", execute_jobs)
    with pytest.raises(RuntimeError, match="interrupted") as raised:
        driver._run(cfg, out_dir, False, lambda line: None, part_of_set="lig",
                    planned=(cfg, AutoReport(), None, [SimpleNamespace(name="lig")]))
    assert batches[1] == {(r, leg) for r in range(2) for leg in (APO, HOLO)}
    assert set(failed_in_this_run(raised.value.failed_legs, "lig")) == {(1, APO), (1, HOLO)}
    assert [leg_state(lig_dir / f"repeat_{r}" / name)[0] for r in range(2) for name in (APO, HOLO)] == [
        "finished", "finished", "failed", "failed"]
    out = combine_ligand(lig_dir, "lig", 2, publish=False)
    assert out["n_repeats"] == 1 and sorted(map(tuple, out["failed_leg_ids"])) == [(1, APO), (1, HOLO)]


@pytest.mark.parametrize("how", ["a file", "no permission"])
def test_a_ligand_directory_that_cannot_be_looked_into_ends_the_count_of_its_repeats(tmp_path, monkeypatch, how):
    """Review of 4b61933 (P1): with `--ligand A`, the directory of B was a file, or could not be looked into; every
    number of a repeat was taken as there, and the count of B's repeats never ended (repeat_7 when it was stopped),
    nor did the run of A. The count stops where a repeat cannot be looked at, and B is shown without a result, with
    the reason."""
    import os
    import threading

    from cufep.workflow import stored_ligand_result

    if how == "no permission" and os.geteuid() == 0:
        pytest.skip("a directory without permission is looked into by root")
    b = tmp_path / "b"
    if how == "a file":
        b.write_text("not a directory")
    else:
        for r in range(2):
            for leg, dg in (("complex", 160.0 + r), ("solvent", 80.0)):
                d = b / f"repeat_{r}" / leg
                d.mkdir(parents=True)
                write_leg_result(d, _abfe_leg(dg, leg))
        b.chmod(0)
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    box = {}
    thread = threading.Thread(target=lambda: box.update(out=stored_ligand_result(b, "b")), daemon=True)
    thread.start()
    thread.join(60)
    if how == "no permission":
        b.chmod(0o755)
    assert not thread.is_alive(), "the count of the repeats did not end"
    out = box["out"]
    assert out["n_repeats"] == 0 and out.get("dg_bind") is None
    assert "its directory could not be listed" in out["warnings"][0]       # (listed before any repeat is looked at)


def test_a_failure_whose_records_in_and_beside_the_leg_are_refused_is_kept_for_later_analyses(tmp_path, monkeypatch):
    """Review of 4b61933 (P1, RBFE): the earlier result of a solvent leg could not be set aside, and its error and
    the copy beside the leg were both refused; the run left the edge out, but `cufep rbfe analyze --write` then wrote
    its ddG again (3.000 kcal/mol). The error has a third copy, in the directory of the edge, read by every reader
    until the leg runs again."""
    from pathlib import Path

    import test_rbfe_network as rn

    from cufep.rbfe.run import rewrite_results

    run = tmp_path / "run"
    rn._run_directory(run, {"a~b": (-12.0, -10.5), "b~c": (-8.0, -9.0)})
    leg = run / "edges" / "a~b" / "repeat_0" / "solvent"
    refused = {leg / "error.json", workflow.failure_record(leg)}
    real = workflow._write_json
    injected = []

    def write_json(path, data):
        if Path(path) in refused:
            injected.append(str(path))
            raise OSError(errno.EACCES, "Permission denied (injected)", str(path))
        return real(path, data)

    monkeypatch.setattr(workflow, "_write_json", write_json)
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    try:
        workflow.write_leg_error(leg, "the start of this leg could not be recorded (injected); it was not started",
                                 drop_result=False)
    except OSError:
        pass                            # (4b61933: no record written; the failure in the memory of the run alone)
    monkeypatch.setattr(workflow, "_write_json", real)
    assert injected, "the fault was not injected"
    written = rewrite_results(run)      # `cufep rbfe analyze --write`, no fault
    assert "ddg" not in written["edges"][0] and written["edges"][1].get("ddg") is not None


def test_a_failure_whose_records_in_and_beside_the_leg_are_refused_stays_out_of_a_stored_result(tmp_path,
                                                                                                monkeypatch):
    """Review of 4b61933 (P1, ABFE): a failed leg of ligand A whose error and copy beside the leg were refused was
    left out of A in its run alone; a later run of B alone, which combines A again from its legs (the set combines
    every compound from its directory), showed A with that leg again (2 repeats became 3)."""
    from pathlib import Path

    from cufep.config.schema import AnalysisConfig
    from cufep.workflow import stored_ligand_result

    lig = tmp_path / "a"
    for r in range(3):
        for leg, dg in (("complex", 160.0 + 8.0 * r), ("solvent", 80.0)):
            d = lig / f"repeat_{r}" / leg
            d.mkdir(parents=True)
            write_leg_result(d, _abfe_leg(dg, leg))
    leg = lig / "repeat_2" / "complex"
    refused = {leg / "error.json", workflow.failure_record(leg)}
    real = workflow._write_json
    injected = []

    def write_json(path, data):
        if Path(path) in refused:
            injected.append(str(path))
            raise OSError(errno.EACCES, "Permission denied (injected)", str(path))
        return real(path, data)

    monkeypatch.setattr(workflow, "_write_json", write_json)
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    try:
        workflow.write_leg_error(leg, "the MD of this leg failed (injected)", drop_result=False)
    except OSError:
        pass
    monkeypatch.setattr(workflow, "_write_json", real)
    assert injected, "the fault was not injected"
    failed_now = {(2, "complex"): "the MD of this leg failed (injected)"}
    stored = combine_ligand(lig, "a", 3, AnalysisConfig(), publish=True, failed_now=failed_now)   # A's run
    again = combine_ligand(lig, "a", 3, AnalysisConfig(), publish=False)     # a set's run of B: A from its legs
    later = stored_ligand_result(lig, "a")                                   # `cufep run --ligand B`
    assert stored["n_repeats"] == again["n_repeats"] == later["n_repeats"] == 2
    assert again.get("dg_bind") == stored.get("dg_bind") == later.get("dg_bind")


def test_a_size_that_cannot_be_read_is_no_small_system(tmp_path, monkeypatch):
    """Reviews of 4b61933 and 14d4095 (P2): the size of the receptor without the ligand that could not be read was 0,
    and the automatic share of the GPUs gave a system of 100,000 atoms the workers of the smallest (8 for 4); taken
    from the receptor with the ligand (59,990 atoms for 60,010) it crossed a bound of the share (8 for 4); and a size
    recorded as a text of a number raised. The size as the run prepared it is used; one that is not known gets the
    share of the largest systems; a text of a whole number is that number."""
    from cufep import receptor_cycle
    from cufep.receptor_cycle import APO, HOLO
    from cufep.scheduler import oversubscription_for
    from cufep.workflow import atom_count

    lig = tmp_path / "lig"
    (lig / "prep").mkdir(parents=True)
    (lig / "prep" / "prep.json").write_text(json.dumps({"n_atoms_complex": 59_990}))
    (lig / "prep" / "apo.json").write_text("{ not a record")
    (lig / "repeat_0" / "complex").mkdir(parents=True)
    (lig / "repeat_0" / "complex" / receptor_cycle.RESTRAINT_FILE).write_text("{}")
    cfg = SimpleNamespace(receptor_reorganization=SimpleNamespace(mode="confine_release"),
                          sampling=SimpleNamespace(production=lambda leg: 1.0))
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    jobs = receptor_cycle.receptor_jobs(cfg, [("lig", 0, "complex")], {"lig": lig}, {}, False)
    assert {job.leg: job.n_atoms for job in jobs} == {APO: None, HOLO: 59_990}
    jobs = receptor_cycle.receptor_jobs(cfg, [("lig", 0, "complex")], {"lig": lig}, {}, False,
                                        apo_sizes={"lig": 60_010})
    assert {job.leg: job.n_atoms for job in jobs} == {APO: 60_010, HOLO: 59_990}
    assert oversubscription_for(59_990) == 8 and oversubscription_for(60_010) == 4
    assert oversubscription_for(None) == oversubscription_for(0) == oversubscription_for("ten") == 2
    assert oversubscription_for("100000") == oversubscription_for(100_000) == 4
    assert atom_count("100000") == 100_000 and atom_count(1.5) is None and atom_count(True) is None


def test_a_timing_of_a_leg_without_phases_fails_no_run(tmp_path):
    """Review of 4b61933 (P2): a timing of a leg whose phases were null raised an AttributeError past the guard of
    the timing of the run. A timing decides nothing, whatever it raises."""
    from cufep import run as driver

    job = _job(tmp_path, "lig")
    job.leg_dir.mkdir(parents=True)
    (job.leg_dir / "timing.json").write_text(json.dumps({"phases": None}))
    lines = []
    driver.write_timing(tmp_path, [job], 0.0, 0.0, _Monitor(), False, lines.append)
    assert any(line.startswith("timing: not made (AttributeError") for line in lines)


# ======== the review of the owner of 14d4095 ========
def test_an_error_whose_leg_is_a_file_is_written_and_stops_no_other_job(tmp_path, monkeypatch):
    """Review of 14d4095 (P1): a file where the directory of a leg is: write_leg_error caught the failed mkdir as
    ``exc``, the name of its argument, which Python unbinds after the clause, and raised UnboundLocalError; the start
    that failed stopped every other job of the run. The error is written in the copies outside the leg."""
    leg = tmp_path / "file" / "repeat_0" / "solvent"
    leg.parent.mkdir(parents=True)
    leg.write_text("a file where the directory of the leg is")
    err = workflow.write_leg_error(leg, "it failed", exc=ValueError("x"))
    assert "mkdir" in err["not_done"] and err["new_process"] is False
    assert all(record.exists() for record in workflow.failure_records(leg))
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.safely_faulting)
    jobs = [_job(tmp_path, "fault-0"), LegJob(ligand="fault-0", leg="solvent", repeat=0,
                                              lig_dir=str(tmp_path / "file"), devices=[], config={},
                                              production_ns=1.0)]
    jobs[1].leg_dir.unlink()
    jobs[1].leg_dir.write_text("a file where the directory of the leg is")
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    results = scheduler.run_jobs(jobs, [0, 1], log=lambda m: None, mps=False)
    assert "error" not in results[0] and "could not be recorded" in results[1]["error"]
    assert leg_state(jobs[0].leg_dir)[0] == "finished" and leg_state(jobs[1].leg_dir)[0] == "failed"


def test_a_failure_no_record_under_its_edge_could_hold_is_kept_at_the_root(tmp_path, monkeypatch):
    """Review of 14d4095 (P1): with every record under the directory of an edge refused (its earlier solvent result
    not set aside), the run left the edge out, but `cufep rbfe analyze --write` wrote its ddG again (3.000 kcal/mol).
    The run records such a failure at the root of the directory, read by every reader until the leg ends well."""
    from pathlib import Path

    import test_rbfe_network as rn
    import test_rbfe_run as rr

    from cufep import run as run_module
    from cufep.config.auto import AutoReport
    from cufep.rbfe import run as rbfe_run
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.run import rewrite_results

    out_dir = tmp_path / "run"
    rr._ligands(tmp_path, out_dir)
    rcfg = RbfeConfig.model_validate({**rr._config(tmp_path, out_dir, "fixed").model_dump(mode="json"),
                                      "network": {"edges": [["toluene", "phenol"]]}})
    edge = "toluene~phenol"
    rn._write_legs(out_dir, edge, 0, rn._with_moves(-12.0, rn._moves()), rn._with_moves(-10.5, rn.NO_MOVES))
    rn._prepared(out_dir, edge, "toluene", "phenol")
    rbfe_run.write_run_files(out_dir, rcfg, ["toluene", "phenol"], [("toluene", "phenol")], "given", {})
    assert rewrite_results(out_dir)["edges"][0].get("ddg") is not None

    def jobs_of_the_run(jobs, gpus, factor, log, out_dir=None):
        results = []
        for job in jobs:
            identity = {"edge": job.edge, "leg": job.leg, "repeat": job.repeat}
            if job.leg == "complex":
                write_leg_result(Path(job.edge_dir) / "repeat_0" / "complex", rn._with_moves(-7.0, rn._moves()))
                results.append({**identity, "delta_g": -7.0 * 4.184})
            else:                       # no record of its failure could be written anywhere under the edge
                results.append({**identity, "error": "the start of this leg could not be recorded (injected)",
                                "not_written": "Permission denied (injected)"})
        return results, _Monitor(), False

    monkeypatch.setattr(rbfe_run, "check_before_writing", lambda *args, **kwargs: None)
    monkeypatch.setattr(rbfe_run, "check_windows_of_the_solvent_leg", lambda *args, **kwargs: None)
    monkeypatch.setattr("cufep.rbfe.prep.prepare_edge", lambda *args, **kwargs: {
        "legs": {leg: {"n_atoms_a": 100} for leg in ("complex", "solvent")}})
    monkeypatch.setattr(run_module, "execute_jobs", jobs_of_the_run)
    summary = rbfe_run._run(rcfg, out_dir, False, lambda line: None, part_of_set=edge,
                            planned=(rcfg, AutoReport(), None))
    assert "ddg" not in summary["edges"][0]
    solvent = out_dir / "edges" / edge / "repeat_0" / "solvent"
    assert leg_state(solvent)[0] == "failed" and not (solvent / "error.json").exists()
    assert "ddg" not in rewrite_results(out_dir)["edges"][0]          # `cufep rbfe analyze --write`, later


def test_a_close_of_the_pipe_of_a_job_that_fails_is_that_job_alone(tmp_path, monkeypatch):
    """Review of 14d4095 (P2): one close of the pipe of a job that failed (EIO), after its start or after its end,
    stopped every job of the run."""
    import multiprocessing.connection as mpconn

    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.safely_faulting)
    jobs = [_job(tmp_path, "fault-0"), _job(tmp_path, "other-0")]
    real_close = mpconn.Connection.close
    injected = []

    def close(self):
        if len(injected) < 2:
            injected.append(1)
            real_close(self)
            raise OSError(errno.EIO, "Input/output error (injected)")
        return real_close(self)

    monkeypatch.setattr(mpconn.Connection, "close", close)
    results = scheduler.run_jobs(jobs, [0, 1], log=lambda m: None, mps=False)
    monkeypatch.undo()
    assert len(injected) == 2, "the fault was not injected"
    assert all("error" not in r for r in results)
    assert [leg_state(job.leg_dir)[0] for job in jobs] == ["finished", "finished"]


def test_a_process_that_started_before_its_start_raised_is_not_started_again(tmp_path, monkeypatch):
    """Review of 14d4095 (P2): the start of the process of a job raised after the process had started; the start was
    tried again, and two processes ran one leg. Only a start that did not start a process is tried again; one that
    did is followed as it runs."""
    import multiprocessing.context as mpc

    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.safely_faulting)
    jobs = [_job(tmp_path, "fault-0")]
    real_start = mpc.SpawnProcess.start
    injected = []

    def start(self):
        real_start(self)
        if not injected:
            injected.append(self.pid)
            raise OSError(errno.EIO, "Input/output error (injected) after the process started")

    monkeypatch.setattr(mpc.SpawnProcess, "start", start)
    results = scheduler.run_jobs(jobs, [0], log=lambda m: None, mps=False)
    monkeypatch.undo()
    assert injected, "the fault was not injected"
    assert int((jobs[0].leg_dir / "starts").read_text()) == 1 and "error" not in results[0]
    assert leg_state(jobs[0].leg_dir)[0] == "finished"


# ======== an independent review of 537b7a5 ========

def _leg(out_dir):
    return LegJob(ligand="fault-0", leg="solvent", repeat=0, lig_dir=str(out_dir / "fault-0"), devices=[],
                  config={}, production_ns=1.0)


def test_a_leg_kept_at_the_root_that_ends_well_in_a_later_run_counts(tmp_path, monkeypatch):
    """Run 1: every record under the ligand is refused; the start of the leg fails and its failure goes to the root
    (excluded_legs.json), as run.py does. Run 2, no fault: the leg runs and writes its result. It must end well and
    leave the root record (record_exclusions_at_root's contract: 'the legs a run has ended well are removed')."""
    out_dir = tmp_path / "run"
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.safely_faulting)
    real = workflow._write_json
    injected = []

    def write_json(path, data):
        if str(path).startswith(str(out_dir / "fault-0")):
            injected.append(str(path))
            raise OSError(errno.EACCES, "Permission denied (injected)", str(path))
        return real(path, data)

    monkeypatch.setattr(workflow, "_write_json", write_json)
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    jobs = [_leg(out_dir)]
    results = scheduler.run_jobs(jobs, [0], log=lambda m: None, mps=False)
    monkeypatch.setattr(workflow, "_write_json", real)
    assert injected, "the fault was not injected"
    assert "error" in results[0] and results[0].get("not_written")
    batches = [(jobs, results)]
    workflow.record_exclusions_at_root(out_dir, workflow.without_records(batches), workflow.ended_well(batches))
    assert leg_state(jobs[0].leg_dir)[0] == "failed"

    # run 2: no fault; the leg runs once and writes its result
    jobs = [_leg(out_dir)]
    results = scheduler.run_jobs(jobs, [0], log=lambda m: None, mps=False)
    batches = [(jobs, results)]
    workflow.record_exclusions_at_root(out_dir, workflow.without_records(batches), workflow.ended_well(batches))
    assert int((jobs[0].leg_dir / "starts").read_text()) == 1
    assert "error" not in results[0], results[0]
    assert leg_state(jobs[0].leg_dir)[0] == "finished"


@pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")
def test_one_unseen_leg_directory_lets_its_earlier_result_be_combined(tmp_path, monkeypatch, ligands):  # noqa: F811
    """As test_a_run_of_some_legs_of_a_ligand_that_did_not_run_keeps_its_other_legs_out (ends well), with one fault:
    the stat of repeat_0/complex in keep_out_the_legs_not_run (Path.is_dir) fails once with FileNotFoundError while
    the directory is there. The complex leg of the run before must stay out of A's binding free energy."""
    import pathlib

    driver, cfg, out, a = _a_run_of_some_legs(tmp_path, monkeypatch, ligands, 1, "ends well")
    _write_ligand_legs(out / a.name, [-2.0])                             # A's legs of a run before
    workflow.record_units_not_run(out, [], {a.name: "its file could not be read"})
    target = out / a.name / "repeat_0" / "complex"
    real_stat = pathlib.Path.stat
    injected = []

    def stat(self, *args, **kwargs):
        if not injected and self == target:
            frame = sys._getframe(1)
            while frame is not None and frame.f_code.co_name != "keep_out_the_legs_not_run":
                frame = frame.f_back
            if frame is not None:
                injected.append(str(self))
                raise FileNotFoundError(errno.ENOENT, "No such file or directory (injected)", str(self))
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "stat", stat)
    summary = driver._run(cfg, out, False, lambda m: None, only_ligands=[a.name], only_legs=["solvent"])
    monkeypatch.setattr(pathlib.Path, "stat", real_stat)
    assert injected, "the fault was not injected"
    assert target.is_dir()
    entry = next(s for s in summary if s["ligand"] == a.name)
    assert entry.get("dg_bind") is None and [0, "complex"] in entry["failed_leg_ids"]


@pytest.mark.parametrize("out_name", ["run", "edges"])
def test_a_failure_kept_at_the_root_of_an_abfe_directory_named_edges_stays_out(tmp_path, monkeypatch, out_name):
    """As test_a_failure_whose_records_in_and_beside_the_leg_are_refused_stays_out_of_a_stored_result, with the
    record at the root written as run.py writes it (record_exclusions_at_root(out_dir, ...)), for an ABFE output
    directory named 'run' (control) and 'edges' (a legal output.dir: only ligand names are reserved)."""


    from cufep.config.schema import AnalysisConfig
    from cufep.workflow import combine_ligand, stored_ligand_result, write_leg_result

    out_dir = tmp_path / out_name
    lig = out_dir / "a"
    for r in range(3):
        for leg, dg in (("complex", 160.0 + 8.0 * r), ("solvent", 80.0)):
            d = lig / f"repeat_{r}" / leg
            d.mkdir(parents=True)
            write_leg_result(d, _abfe_leg(dg, leg))
    leg = lig / "repeat_2" / "complex"
    refused = {leg / "error.json", *workflow.failure_records(leg)}
    real = workflow._write_json
    injected = []

    def write_json(path, data):
        if Path(path) in refused:
            injected.append(str(path))
            raise OSError(errno.EACCES, "Permission denied (injected)", str(path))
        return real(path, data)

    monkeypatch.setattr(workflow, "_write_json", write_json)
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    err = workflow.record_not_run(lig, 2, "complex", "its batch did not return (injected)")
    monkeypatch.setattr(workflow, "_write_json", real)
    assert injected and err is not None, "the fault was not injected"
    workflow.record_exclusions_at_root(out_dir, {leg: err}, [])          # as run.py does with `unrecorded`
    assert (out_dir / workflow.ROOT_EXCLUSIONS).exists()
    again = combine_ligand(lig, "a", 3, AnalysisConfig(), publish=False)
    later = stored_ligand_result(lig, "a")
    assert leg_state(leg)[0] == "failed"
    assert again["n_repeats"] == later["n_repeats"] == 2


# ======== the review of the owner of 7d6831a ========
@pytest.mark.parametrize("parent", ["damaged", "with the key of the leg"])
def test_the_record_at_the_root_of_the_directory_above_is_never_read_or_written(tmp_path, monkeypatch, parent):
    """Review of 7d6831a (P1): both layouts were looked at, so the record at the root of the directory above the
    output directory (``project`` of ``project/new``, outside the lock of the run) was read and written: damaged, it
    kept a leg from starting after its earlier result had been set aside; holding the key of the leg, it lost it. A
    leg directory has one output directory, and only its record is read and written."""
    project = tmp_path / "project"
    out_dir = project / "new"
    above = project / workflow.ROOT_EXCLUSIONS
    project.mkdir()
    above.write_bytes(b'{"legs": {"new/A/re' if parent == "damaged" else
                      json.dumps({"legs": {"new/A/repeat_0/solvent": {"error": "of another directory"}}}).encode())
    before = above.read_bytes()
    job = LegJob(ligand="A", leg="solvent", repeat=0, lig_dir=str(out_dir / "A"), devices=[], config={},
                 production_ns=1.0)
    job.leg_dir.mkdir(parents=True)
    write_leg_result(job.leg_dir, _abfe_leg(80.0, "solvent"))           # an earlier result, set aside by the start
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    out = run_safely(job, lambda job: write_leg_result(job.leg_dir, _abfe_leg(81.0, "solvent")) or {})
    assert "error" not in out and leg_state(job.leg_dir)[0] == "finished"
    assert above.read_bytes() == before


@pytest.mark.parametrize("record", ['{"legs": {"edges/a~b/repeat_0/solvent": {"err', '{"legs": null}',
                                    '{"legs": {"edges/a~b/repeat_0/solvent": null}}', '{"legs": ["bad"]}'])
def test_a_damaged_record_at_the_root_stops_the_analysis_before_it_writes(tmp_path, record):
    """Review of 7d6831a (P1): a record at the root cut off, or of another shape, gave `cufep rbfe analyze --write`
    tables without the edge that was left out, or without every edge, or a ValueError. It is checked as the lock is
    taken, before anything is set aside or combined: the command stops, and nothing of the directory changes."""
    import test_rbfe_network as rn

    from cufep.rbfe.run import rewrite_results

    run = tmp_path / "run"
    rn._run_directory(run, {"a~b": (-12.0, -10.5), "b~c": (-8.0, -9.0)})
    rewrite_results(run)
    (run / workflow.ROOT_EXCLUSIONS).write_text(record)
    files = {p: p.read_bytes() for p in sorted(run.rglob("*")) if p.is_file() and p.name != ".cufep.lock"}
    with pytest.raises(workflow.WorkflowError, match="is no record of the failures of legs"):
        rewrite_results(run)
    assert {p: p.read_bytes() for p in sorted(run.rglob("*")) if p.is_file() and p.name != ".cufep.lock"} == files


def test_a_set_keeps_a_compound_not_run_whose_run_raised_before_it_ended(tmp_path, monkeypatch):
    """Review of 7d6831a (P1): a compound left out by a set, run again in a set whose run of it raised (its legs not
    run not yet kept out, leg by leg), was taken out of the record of the units not run all the same (ran: every
    compound chosen); a later analysis of three repeats mixed the new one with two of the run before. A compound
    leaves that record only where its run ended."""
    import test_benchmarks as tb

    from cufep.benchmarks import configs
    from cufep.workflow import units_not_run

    assert tb._subset_files(tmp_path).exit_code == 0
    out = (tmp_path / "out").resolve()
    name = configs.read_index(out)["compounds"][0]["name"]
    workflow.record_units_not_run(out, [], {name: "its file could not be read"})

    def run_compound(protocol, name, cfg, out_dir, experiment, log, planned=None):
        exc = RuntimeError("a read of not_run.json failed three times (injected)")
        exc.jobs_ended, exc.failed_legs = True, []
        raise exc

    monkeypatch.setattr(configs, "PREFETCH", job_doubles.prefetch_double)
    monkeypatch.setattr(configs, "RUN_COMPOUND", run_compound)
    configs.run_files(out, only=[name], log=lambda line: None)
    assert units_not_run(out) == {name: "its file could not be read"}


def test_a_failure_no_record_could_hold_keeps_its_ligand_not_run_in_a_set(tmp_path, monkeypatch):
    """Review of 7d6831a (P1): the failure of a leg that no record under its ligand could hold, and that the record at
    the root refused too (in the run and again as it raised), was combined from the earlier result of the leg in a
    later analysis. The ligand goes with the error to the set, which keeps it in the record of the units not run."""
    import test_receptor_cycle as rc

    from cufep import run as driver
    from cufep.config.auto import AutoReport
    from cufep.workflow import ligand_directories

    cfg = rc._config(sampling={"repeats": 1})
    out_dir = tmp_path / "run"
    lig_dir = ligand_directories(out_dir, ["lig"])["lig"]
    (lig_dir / "prep").mkdir(parents=True)
    (lig_dir / "prep" / "prep.json").write_text(json.dumps({"n_atoms_complex": 100, "n_atoms_solvent": 50}))
    rc._other_legs(lig_dir, 0, None)                                    # the legs of a run before

    def execute_jobs(jobs, gpus, factor, log, out_dir=None):
        return [{"ligand": job.ligand, "leg": job.leg, "repeat": job.repeat,
                 **({"error": "the start of this leg could not be recorded (injected)",
                     "not_written": "Permission denied (injected)"} if job.leg == "solvent" else {})}
                for job in jobs], _Monitor(), False

    injected = []

    def refused(*args, **kwargs):
        injected.append(1)
        raise OSError(errno.EACCES, "Permission denied (injected)")

    for name in ("check_before_writing", "prepare_ligand", "prepare_apo", "check_before_jobs"):
        monkeypatch.setattr(driver, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(driver, "execute_jobs", execute_jobs)
    monkeypatch.setattr(driver, "record_exclusions_at_root", refused)
    monkeypatch.setattr("cufep.workflow.record_exclusions_at_root", refused)
    with pytest.raises(OSError) as raised:
        driver._run(cfg, out_dir, False, lambda line: None, part_of_set="lig",
                    planned=(cfg, AutoReport(), None, [SimpleNamespace(name="lig")]))
    assert len(injected) == 2, "the record at the root was not refused in the run and as it raised"
    assert "lig" in raised.value.kept_not_run


@pytest.mark.parametrize("name", ["not_run.json", "excluded_legs.json"])
def test_a_ligand_cannot_take_the_name_of_a_record_at_the_root(tmp_path, name):
    """Review of 7d6831a (P2): a ligand could be named as the records of the units not run and of the failures at the
    root, and its directory would be that file."""
    from cufep.workflow import ligand_directories

    with pytest.raises(workflow.WorkflowError, match="cannot have a directory of its own"):
        ligand_directories(tmp_path, [name])


def test_the_figure_of_a_repeat_draws_no_leg_left_out(tmp_path):
    """Review of 7d6831a (P2): plot_repeat drew both legs of a repeat from their results while both were left out
    (records of their failure), and kept the figure. It draws the legs the one reader takes as finished; with none,
    the figure goes."""
    from cufep.analysis.plots import plot_repeat

    repeat = tmp_path / "lig" / "repeat_0"
    for leg, dg in (("complex", 160.0), ("solvent", 80.0)):
        (repeat / leg).mkdir(parents=True)
        write_leg_result(repeat / leg, _abfe_leg(dg, leg))
        workflow.write_leg_error(repeat / leg, "left out (injected)", drop_result=False)
    (repeat / "analysis.png").write_bytes(b"\x89PNG of the legs before")
    assert plot_repeat(repeat) is None and not (repeat / "analysis.png").exists()


# ======== an independent review of 9dca64f ========
def _finished_leg(leg, dg):
    return {"leg": leg, "delta_g_decouple": dg, "delta_g_error": 0.4, "delta_g_mbar_error": 0.4,
            "restraint_release": -40.0 if leg == "complex" else 0.0, "lrc": 0.0, "backend": "openmm",
            "analysis": {"stage_delta_g": {"vanish": dg}, "min_overlap": 0.2}, "n_states": 14,
            "production_ns": 5.0, "notes": [], "units": "kJ/mol"}


@pytest.mark.parametrize("fault", [False, True])
def test_one_failed_look_past_the_last_repeat_keeps_a_ligand_that_ran_in_full_not_run(tmp_path, monkeypatch, fault):
    """`cufep run` (not a set) of a ligand that a run before left in not_run.json (a failure of one of its legs that
    no record could hold, _failed_lines). This run runs both legs of its one repeat; both finish. One EIO on the
    lstat of a leg that is not there (<lig>/repeat_0/receptor_apo; first <lig>/repeat_1) made _kind_of say "unknown"
    (one failed look and two that found nothing), keep_out_the_legs_not_run returns None, and the ligand stays not run
    as a whole: no binding free energy, 'not run in this run', and failed_legs() is empty (exit code 0)."""
    import os

    import test_receptor_cycle as rc

    from cufep import run as driver
    from cufep.config.auto import AutoReport
    from cufep.workflow import ligand_directories, units_not_run

    cfg = rc._config(sampling={"repeats": 1})
    out_dir = tmp_path / "run"
    lig_dir = ligand_directories(out_dir, ["lig"])["lig"]
    (lig_dir / "prep").mkdir(parents=True)
    (lig_dir / "prep" / "prep.json").write_text(json.dumps({"n_atoms_complex": 100, "n_atoms_solvent": 50}))
    workflow.record_units_not_run(out_dir, [], {"lig": "a failure of one of its legs could not be recorded: (before)"})

    def execute_jobs(jobs, gpus, factor, log, out_dir=None):
        out = []
        for job in jobs:
            job.leg_dir.mkdir(parents=True, exist_ok=True)
            data = _finished_leg(job.leg, 160.0 if job.leg == "complex" else 80.0)
            write_leg_result(job.leg_dir, data)
            out.append(dict(data, ligand=job.ligand, repeat=job.repeat))
        return out, _Monitor(), False

    for name in ("check_before_writing", "prepare_ligand", "prepare_apo", "check_before_jobs", "write_run_record"):
        monkeypatch.setattr(driver, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(driver, "execute_jobs", execute_jobs)
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    target = lig_dir / "repeat_0" / "receptor_apo"      # not there (the receptor is not confined), and looked at
    real_lstat = os.lstat
    injected = []

    def lstat(path, *args, **kwargs):
        if fault and not injected and os.fspath(path) == os.fspath(target) \
                and sys._getframe(1).f_code.co_name == "_kind_of":
            injected.append(os.fspath(path))
            raise OSError(errno.EIO, "Input/output error (injected)", os.fspath(path))
        return real_lstat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", lstat)
    summary = driver._run(cfg, out_dir, False, lambda line: None,
                          planned=(cfg, AutoReport(), None, [SimpleNamespace(name="lig", properties={})]))
    monkeypatch.setattr(os, "lstat", real_lstat)
    assert bool(injected) == fault, "the fault was not injected"
    assert not target.exists()
    entry = summary[0]
    # every leg of the ligand ran in this run and finished: dG = (80 - 160 + 40) kJ/mol = -9.560 kcal/mol
    assert [workflow.leg_state(lig_dir / "repeat_0" / leg)[0] for leg in ("complex", "solvent")] == ["finished"] * 2
    assert entry.get("dg_bind") == pytest.approx(-40.0 / 4.184, abs=1e-6), entry
    assert "lig" not in units_not_run(out_dir) and driver.failed_legs(summary) == []


# ======== the review of the owner of d32b816 ========
def test_the_legs_of_an_edge_beyond_a_missing_repeat_are_kept_out(tmp_path, monkeypatch):
    """Review of d32b816 (P1, RBFE): the release of an edge stopped at the first repeat number missing; with repeat_0
    and repeat_2 left and repeat_1 set aside, the legs of repeat_2 of a run before were not kept out, and a later
    analysis of three repeats combined them (7.5 for 5 kcal/mol). Every repeat its directory lists is looked at."""
    import test_rbfe_network as rn

    run = tmp_path / "run"
    rn._run_directory(run, {"a~b": (-12.0, -10.5)})
    rn._write_legs(run, "a~b", 2, rn._with_moves(-12.0, rn._moves()), rn._with_moves(-10.5, rn.NO_MOVES))
    edge = run / "edges" / "a~b"
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    unrecorded = workflow.keep_out_the_legs_not_run(edge, {(0, "complex"), (0, "solvent")}, "not run (injected)",
                                                    planned=1)
    assert unrecorded == {}
    assert [leg_state(edge / "repeat_2" / leg)[0] for leg in ("complex", "solvent")] == ["failed", "failed"]
    assert [leg_state(edge / "repeat_0" / leg)[0] for leg in ("complex", "solvent")] == ["finished", "finished"]


def test_a_record_at_the_root_not_read_after_the_lock_stops_the_analysis(tmp_path, monkeypatch):
    """Review of d32b816 (P1): the record at the root was read as the lock was taken, and then could not be read
    (EIO three times): `cufep rbfe analyze --write` gave both edges no ddG and wrote that over the tables, ending with
    0; and `cufep rbfe analyze` gave no ddG for a record of another shape. The reader stops (WorkflowError) where it
    cannot read it, before anything is written; one failed read is read again."""
    import test_rbfe_network as rn

    from cufep.rbfe.run import analyse_directory, rewrite_results

    run = tmp_path / "run"
    rn._run_directory(run, {"a~b": (-12.0, -10.5), "b~c": (-8.0, -9.0)})
    first = rewrite_results(run)
    workflow.record_exclusions_at_root(run, {run / "edges" / "x~y" / "repeat_0" / "solvent": {"error": "of x~y"}},
                                       [])
    target = run / workflow.ROOT_EXCLUSIONS
    files = {p: p.read_bytes() for p in sorted(run.rglob("*")) if p.is_file() and p.name != ".cufep.lock"}
    real_read = pathlib.Path.read_text
    plan = {"left": 0, "skip": 1, "injected": 0}

    def read_text(self, *args, **kwargs):
        if str(self) == str(target):
            if plan["skip"] > 0:
                plan["skip"] -= 1                       # (the read of the lock)
            elif plan["left"] > 0:
                plan["left"] -= 1
                plan["injected"] += 1
                raise OSError(errno.EIO, "Input/output error (injected)", str(self))
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    plan.update(left=10**6, skip=1)
    with pytest.raises(workflow.WorkflowError, match="cannot be read"):
        rewrite_results(run)
    assert plan["injected"] >= 3, "the fault was not injected"
    assert {p: p.read_bytes() for p in sorted(run.rglob("*")) if p.is_file() and p.name != ".cufep.lock"} == files
    plan.update(left=1, skip=1, injected=0)                 # one failed read: read again
    again = rewrite_results(run)
    assert plan["injected"] == 1 and [e.get("ddg") for e in again["edges"]] == [e.get("ddg") for e in first["edges"]]
    monkeypatch.setattr(pathlib.Path, "read_text", real_read)
    target.write_text('{"legs": null}')
    with pytest.raises(workflow.WorkflowError, match="is no record of the failures of legs"):
        analyse_directory(run)                              # `cufep rbfe analyze`, which writes nothing


def test_the_end_of_a_job_reads_the_records_of_its_own_start_alone(tmp_path, monkeypatch):
    """Review of d32b816 (P1): a job wrote its result with the id of its start; as the scheduler read what it left,
    the record at the root of the directory (of another leg) could not be read three times, and the leg was recorded
    as one that ended without a result. The end of a job reads the records of its own start alone."""
    import sys

    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.safely_faulting)
    jobs = [_job(tmp_path, "fault-0")]
    workflow.record_exclusions_at_root(tmp_path, {tmp_path / "other" / "repeat_0" / "solvent": {"error": "x"}}, [])
    target = tmp_path / workflow.ROOT_EXCLUSIONS
    real_read = pathlib.Path.read_text
    injected = []

    def read_text(self, *args, **kwargs):
        if str(self) == str(target):
            frame = sys._getframe(1)
            while frame is not None and frame.f_code.co_name != "record_ended_job":
                frame = frame.f_back
            if frame is not None:
                injected.append(1)
                raise OSError(errno.EIO, "Input/output error (injected)", str(self))
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    results = scheduler.run_jobs(jobs, [0], log=lambda m: None, mps=False)
    monkeypatch.setattr(pathlib.Path, "read_text", real_read)
    leg = jobs[0].leg_dir
    assert "error" not in results[0] and leg_state(leg, root=False)[0] == "finished"
    assert not (leg / "error.json").exists() and not any(r.exists() for r in workflow.failure_records(leg))


@pytest.mark.parametrize("where", ["in the next compound", "in the compound itself"])
def test_a_compound_kept_not_run_is_kept_before_an_interruption(tmp_path, monkeypatch, where):
    """Review of d32b816 (P1): what a compound's run handed over to be kept not run (a failure no record could hold)
    lived in the memory of the set until its end; an interruption in the next compound lost it, and a later analysis
    combined the earlier leg (5.0 for none). It is kept at once, and before an interruption goes on."""
    import test_benchmarks as tb

    from cufep.benchmarks import configs
    from cufep.workflow import units_not_run

    assert tb._subset_files(tmp_path).exit_code == 0
    out = (tmp_path / "out").resolve()
    first, second = [c["name"] for c in configs.read_index(out)["compounds"]][:2]

    def run_compound(protocol, name, cfg, out_dir, experiment, log, planned=None):
        if name == first and where == "in the next compound":
            exc = RuntimeError("no record of a failure could be written (injected)")
        elif name == first or name == second:
            exc = KeyboardInterrupt()
        exc.jobs_ended, exc.failed_legs = True, []
        if name == first:
            exc.kept_not_run = {first: "a failure of one of its legs could not be recorded (injected)"}
        raise exc

    monkeypatch.setattr(configs, "PREFETCH", job_doubles.prefetch_double)
    monkeypatch.setattr(configs, "RUN_COMPOUND", run_compound)
    with pytest.raises(KeyboardInterrupt):
        configs.run_files(out, only=[first, second], log=lambda line: None)
    assert units_not_run(out) == {first: "a failure of one of its legs could not be recorded (injected)"}


def test_a_leg_that_confines_the_receptor_without_a_free_energy_fails_a_run_of_the_complex_leg(tmp_path):
    """Review of d32b816 (P1): with receptor_reorganization.mode confine_release, a run of the complex leg alone (the
    solvent leg not there) whose leg receptor_apo gave no standard error ended with 0: its repeat could not be
    combined, and the legs that confine the receptor were not checked. They are, whether or not it can be."""
    import test_receptor_cycle as rc

    from cufep.receptor_cycle import APO, HOLO
    from cufep.run import failed_legs

    lig = tmp_path / "lig"
    rc._other_legs(lig, 0, "w")
    (lig / "repeat_0" / "solvent" / "result.json").unlink()            # the solvent leg not there
    for name in (APO, HOLO):
        d = lig / "repeat_0" / name
        d.mkdir(parents=True)
        write_leg_result(d, {"leg": name, "delta_g": 3.0, "delta_g_error": None if name == APO else 0.2,
                             "receptor_restraint_sha256": "w", "units": "kJ/mol"})
    out = combine_ligand(lig, "lig", 1, publish=False)
    assert [0, APO] in out["failed_leg_ids"]
    out["selected_legs"], out["n_repeats_planned"] = [[0, "complex"], [0, APO], [0, HOLO]], 1
    assert failed_legs([out]) == [f"lig: {APO} leg failed or has no free energy"]


# ======== the review of the owner of 3a6c3ed ========
@pytest.mark.parametrize("where", ["the preparation of the next fails", "its run is interrupted before its jobs",
                                   "the next is interrupted after it ran"])
def test_a_set_keeps_its_record_of_the_compounds_not_run_wherever_it_stops(tmp_path, monkeypatch, where):
    """Review of 3a6c3ed (P1): a set stopped (the preparation of the next compound failed as it started, or an
    interruption) before what it knew of the compounds not run was kept: a compound whose file could not be read came
    back with its earlier result, one interrupted before its jobs came back, and one left out before whose run had
    ended stayed out (its new result dropped). Each is kept, or taken out, as it is known."""
    import test_benchmarks as tb

    from cufep.benchmarks import configs
    from cufep.workflow import units_not_run

    assert tb._subset_files(tmp_path).exit_code == 0
    out = (tmp_path / "out").resolve()
    first, second = [c["name"] for c in configs.read_index(out)["compounds"]][:2]
    if where == "the preparation of the next fails":
        (out / "configs" / f"{first}.yaml").unlink()                    # its file cannot be read
    if where == "the next is interrupted after it ran":
        workflow.record_units_not_run(out, [], {first: "its file could not be read (a set before)"})

    def run_compound(protocol, name, cfg, out_dir, experiment, log, planned=None):
        if name == first and where == "its run is interrupted before its jobs":
            raise KeyboardInterrupt()
        if name == second:
            raise KeyboardInterrupt()
        return []

    class Ahead(configs._Ahead):
        def start(self, name, data):
            if where == "the preparation of the next fails" and name == second:
                raise OSError(errno.EIO, "Input/output error (injected)")
            return super().start(name, data)

    monkeypatch.setattr(configs, "PREFETCH", job_doubles.prefetch_double)
    monkeypatch.setattr(configs, "RUN_COMPOUND", run_compound)
    monkeypatch.setattr(configs, "_Ahead", Ahead)
    monkeypatch.setattr(configs, "prepared_already", lambda *args, **kwargs: False)
    with pytest.raises((KeyboardInterrupt, OSError)):
        configs.run_files(out, only=[first, second], log=lambda line: None)
    if where == "the next is interrupted after it ran":
        assert first not in units_not_run(out)
    else:
        assert first in units_not_run(out)


def test_a_repeat_missing_once_from_a_listing_is_kept_out(tmp_path, monkeypatch):
    """Review of 3a6c3ed (P1): the repeats of a unit released from the record of the units not run were those of one
    listing; one that missed repeat_2 left its legs of a run before to be combined (-7 for -1 kcal/mol). Listings are
    taken together."""
    import os

    lig = tmp_path / "run" / "lig"
    for r in range(3):
        for leg, dg in (("complex", 160.0 + r), ("solvent", 80.0)):
            d = lig / f"repeat_{r}" / leg
            d.mkdir(parents=True)
            write_leg_result(d, _abfe_leg(dg, leg))
    real_listdir = os.listdir
    injected = []

    def listdir(path="."):
        names = real_listdir(path)
        if str(path) == str(lig) and not injected:
            injected.append(1)
            return [n for n in names if n != "repeat_2"]
        return names

    monkeypatch.setattr(os, "listdir", listdir)
    unrecorded = workflow.keep_out_the_legs_not_run(lig, {(0, "complex"), (0, "solvent")}, "not run (injected)",
                                                    planned=1)
    monkeypatch.setattr(os, "listdir", real_listdir)
    assert injected and unrecorded == {}
    assert [leg_state(lig / f"repeat_{r}" / "complex")[0] for r in range(3)] == ["finished", "failed", "failed"]


def test_a_stored_ligand_without_its_combination_counts_every_repeat_it_has(tmp_path):
    """Review of 3a6c3ed (P1): a ligand not part of a run, without its combined result, was combined over the repeats
    up to the first missing number: with repeat_0 and repeat_2 it was -1 for the mean of two, -7. Every repeat it
    lists is counted."""
    from cufep.workflow import KCAL, stored_ligand_result

    lig = tmp_path / "lig"
    for r, dg_bind in ((0, -1.0), (2, -13.0)):
        for leg, value in (("complex", -dg_bind * KCAL), ("solvent", 0.0)):
            d = lig / f"repeat_{r}" / leg
            d.mkdir(parents=True)
            write_leg_result(d, _abfe_leg(value, leg))
    out = stored_ligand_result(lig, "lig")
    assert out["n_repeats"] == 2 and out["dg_bind"] == pytest.approx(-7.0)


def test_a_record_at_the_root_not_read_at_a_start_touches_nothing_of_the_leg(tmp_path, monkeypatch):
    """Review of 3a6c3ed (P1): the record at the root (of another leg) could not be read three times as a leg began:
    its earlier result had been set aside, and the start was recorded as failed (error.json). The record is read
    first; one that cannot be read stops the run (RootRecordError), and nothing of the leg changes."""
    job = _job(tmp_path, "lig", leg="complex")
    job.leg_dir.mkdir(parents=True)
    write_leg_result(job.leg_dir, _abfe_leg(160.0, "complex"))
    workflow.record_exclusions_at_root(tmp_path, {tmp_path / "other" / "repeat_0" / "solvent": {"error": "x"}}, [])
    before = {p.name: p.read_bytes() for p in job.leg_dir.iterdir()}
    target = tmp_path / workflow.ROOT_EXCLUSIONS
    real_read = pathlib.Path.read_text
    injected = []

    def read_text(self, *args, **kwargs):
        if str(self) == str(target):
            injected.append(1)
            raise OSError(errno.EIO, "Input/output error (injected)", str(self))
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    with pytest.raises(workflow.RootRecordError):
        run_safely(job, lambda job: write_leg_result(job.leg_dir, _abfe_leg(161.0, "complex")) or {})
    monkeypatch.setattr(pathlib.Path, "read_text", real_read)
    assert injected, "the fault was not injected"
    assert {p.name: p.read_bytes() for p in job.leg_dir.iterdir()} == before
    assert not any(record.exists() for record in workflow.failure_records(job.leg_dir))


def test_the_legs_that_confine_the_receptor_are_held_to_the_restraint_of_their_complex_leg(tmp_path):
    """Review of 3a6c3ed (P2): with the solvent leg not there, a leg receptor_apo that confined the receptor by another
    restraint than its complex leg was no failed leg (exit code 0); and a leg receptor_apo of an earlier run that no
    complex leg needs (the complex leg not confined) was given as failed for a standard error of null."""
    import test_receptor_cycle as rc

    from cufep.receptor_cycle import APO, HOLO

    confined = tmp_path / "confined"
    rc._other_legs(confined, 0, "w")
    (confined / "repeat_0" / "solvent" / "result.json").unlink()        # the solvent leg not there
    for name, digest in ((APO, "x"), (HOLO, "w")):
        d = confined / "repeat_0" / name
        d.mkdir(parents=True)
        write_leg_result(d, {"leg": name, "delta_g": 3.0, "delta_g_error": 0.2, "receptor_restraint_sha256": digest,
                             "units": "kJ/mol"})
    assert [0, APO] in combine_ligand(confined, "lig", 1, publish=False)["failed_leg_ids"]
    plain = tmp_path / "plain"
    rc._other_legs(plain, 0, None)                                      # a complex leg that did not confine it
    d = plain / "repeat_0" / APO
    d.mkdir(parents=True)
    write_leg_result(d, {"leg": APO, "delta_g": 3.0, "delta_g_error": None, "units": "kJ/mol"})
    out = combine_ligand(plain, "lig", 1, publish=False)
    assert out["failed_leg_ids"] == [] and out.get("dg_bind") is not None


# ======== an independent review of d9d4dc2 ========
@pytest.mark.parametrize("fault", [None, "as it is taken out of the record", "as its run returns"])
def test_an_interruption_after_a_compound_ran_does_not_drop_it(tmp_path, monkeypatch, fault):
    """An independent review of d9d4dc2: the first compound of a clean set (never left out) runs every leg of its 3
    repeats to the end, and its run returns; a Ctrl-C arrives as the set takes it out of its record of the units not
    run (as it writes that record: it reads none since the review of 098f16a), or as the run of the compound finishes
    (failed_legs). The interruption was read as one
    before its jobs ended, and the compound was recorded as not run: a later combination of the set gave it no dG.
    It must give its legs' dG: the mean of (80 - (160 + r)) kJ/mol over r = 0, 1, 2 = -81 kJ/mol = -19.359 kcal/mol."""
    import test_benchmarks as tb

    from cufep import run as driver
    from cufep.benchmarks import configs
    from cufep.workflow import KCAL, ligand_directories, units_not_run

    assert tb._subset_files(tmp_path).exit_code == 0
    out = (tmp_path / "out").resolve()
    first, second = [c["name"] for c in configs.read_index(out)["compounds"]][:2]
    record = out / "not_run.json"
    assert first not in units_not_run(out)              # a clean set: the compound was never left out
    armed, injected = [], []
    real_write = workflow._write_json

    def write_json(path, data):
        # Ctrl-C as the set takes it out of its record: as it writes it (it reads none since the review of 098f16a,
        # which this test read then)
        if fault == "as it is taken out of the record" and armed and not injected and str(path) == str(record):
            injected.append(str(path))
            raise KeyboardInterrupt()
        return real_write(path, data)

    def legs_of(name, cfg, out_dir):
        if name == first:
            lig_dir = ligand_directories(out_dir, [name])[name]
            for r in range(cfg.sampling.repeats):
                for leg, dg in (("complex", 160.0 + r), ("solvent", 80.0)):
                    job = LegJob(ligand=name, leg=leg, repeat=r, lig_dir=str(lig_dir), devices=[], config={},
                                 production_ns=1.0)
                    assert "error" not in run_safely(job, lambda job, dg=dg, leg=leg: write_leg_result(
                        job.leg_dir, _abfe_leg(dg, leg)) or {})
            armed.append(1)                             # the run of the compound has ended, every leg finished

    def run_compound(protocol, name, cfg, out_dir, experiment, log, planned=None):
        legs_of(name, cfg, out_dir)
        return []

    def ended_run(cfg, out_dir, reschedule, log, part_of_set=None, planned=None):
        legs_of(part_of_set, cfg, out_dir)              # (the run of a compound of the set, its jobs ended)
        return [{"ligand": part_of_set}]

    def failed_legs(summary):
        if fault == "as its run returns" and summary[0]["ligand"] == first and not injected:
            injected.append("failed_legs")
            raise KeyboardInterrupt()                   # Ctrl-C as the run of the compound finishes
        return []

    monkeypatch.setattr(workflow, "_write_json", write_json)
    monkeypatch.setattr(configs, "PREFETCH", job_doubles.prefetch_double)
    monkeypatch.setattr(configs, "prepared_already", lambda *args, **kwargs: False)
    if fault == "as its run returns":
        monkeypatch.setattr(configs, "RUN_COMPOUND", configs._run_compound)
        monkeypatch.setattr(driver, "_run", ended_run)
        monkeypatch.setattr(driver, "failed_legs", failed_legs)
    else:
        monkeypatch.setattr(configs, "RUN_COMPOUND", run_compound)
    if fault is None:
        configs.run_files(out, only=[first], log=lambda line: None)
    else:
        with pytest.raises(KeyboardInterrupt):
            configs.run_files(out, only=[first], log=lambda line: None)
        assert injected, "the fault was not injected"
    assert first not in units_not_run(out)
    # a later run of the set (another compound) combines the set again
    summary, _failed = configs.run_files(out, only=[second], log=lambda line: None)
    row = {s["ligand"]: s for s in summary}[first]
    assert row.get("n_repeats") == 3
    assert row.get("dg_bind") == pytest.approx(-81.0 / KCAL, abs=1e-6)


# ======== an independent review of 7963da0 (how a set keeps its record of the compounds not run) ========
def _set(tmp_path):
    import test_benchmarks as tb

    from cufep.benchmarks import configs

    assert tb._subset_files(tmp_path).exit_code == 0
    out = (tmp_path / "out").resolve()
    first, second = [c["name"] for c in configs.read_index(out)["compounds"]][:2]
    return out, first, second


def _legs_in_full(name, cfg, out_dir):
    """Every leg of the 3 repeats of the compound runs to the end (as run_safely ends a leg)."""
    from cufep.workflow import ligand_directories

    lig_dir = ligand_directories(out_dir, [name])[name]
    for r in range(cfg.sampling.repeats):
        for leg, dg in (("complex", 160.0 + r), ("solvent", 80.0)):
            job = LegJob(ligand=name, leg=leg, repeat=r, lig_dir=str(lig_dir), devices=[], config={},
                         production_ns=1.0)
            assert "error" not in run_safely(job, lambda job, dg=dg, leg=leg: write_leg_result(
                job.leg_dir, _abfe_leg(dg, leg)) or {})


def _later_row(out, first, second):
    """A later run of the set (another compound) combines the set again: the row of the first compound."""
    from cufep.benchmarks import configs

    summary, _failed = configs.run_files(out, only=[second], log=lambda line: None)
    return {s["ligand"]: s for s in summary}[first]


# ---- F1: Ctrl-C as the set takes a compound left out BEFORE out of its record, after its run returned ----------
def test_an_interruption_as_a_compound_left_out_before_is_taken_out_keeps_its_full_run(tmp_path, monkeypatch):
    """The first compound was left out by a set before (its file could not be read). This set runs it in full and
    its run returns; a Ctrl-C arrives as the set takes it out of its record (as it writes it: it reads none since the
    review of 098f16a; the same place as the test of 7963da0, whose set was clean). Expected: the set knows its run
    returned, it leaves the record, and a later combination gives -19.359 kcal/mol."""
    from cufep.benchmarks import configs
    from cufep.workflow import KCAL, units_not_run

    out, first, second = _set(tmp_path)
    record = out / "not_run.json"
    workflow.record_units_not_run(out, [], {first: "its file could not be read (a set before)"})
    armed, injected = [], []
    real_write = workflow._write_json

    def write_json(path, data):
        if armed and not injected and str(path) == str(record):
            injected.append(str(path))
            raise KeyboardInterrupt()                   # Ctrl-C as the set writes its record (it reads none)
        return real_write(path, data)

    def run_compound(protocol, name, cfg, out_dir, experiment, log, planned=None):
        if name == first:
            _legs_in_full(name, cfg, out_dir)
            armed.append(1)                             # its run has ended, every leg finished
        return []

    monkeypatch.setattr(workflow, "_write_json", write_json)
    monkeypatch.setattr(configs, "PREFETCH", job_doubles.prefetch_double)
    monkeypatch.setattr(configs, "prepared_already", lambda *args, **kwargs: False)
    monkeypatch.setattr(configs, "RUN_COMPOUND", run_compound)
    with pytest.raises(KeyboardInterrupt):
        configs.run_files(out, only=[first], log=lambda line: None)
    monkeypatch.setattr(workflow, "_write_json", real_write)
    assert injected, "the fault was not injected"
    row = _later_row(out, first, second)
    assert first not in units_not_run(out)
    assert row.get("n_repeats") == 3
    assert row.get("dg_bind") == pytest.approx(-81.0 / KCAL, abs=1e-6)


# ---- F2: an error (not an interruption) as the run of a compound finishes, after its run ended ------------------
def test_an_error_as_the_run_of_a_compound_finishes_keeps_its_full_run(tmp_path, monkeypatch):
    """The first compound of a clean set runs every leg to the end and its run (cufep.run._run) returns; then
    failed_legs, the last call of _run_compound, raises MemoryError. _run_compound marks it run_ended (as it does a
    Ctrl-C there, the test of 7963da0), but the set's `except Exception` reads only jobs_ended. Expected, as for the
    Ctrl-C: the compound is no unit that did not run, and a later combination gives -19.359 kcal/mol."""
    from cufep import run as driver
    from cufep.benchmarks import configs
    from cufep.workflow import KCAL, units_not_run

    out, first, second = _set(tmp_path)
    injected = []

    def ended_run(cfg, out_dir, reschedule, log, part_of_set=None, planned=None):
        if part_of_set == first:
            _legs_in_full(part_of_set, cfg, out_dir)
        return [{"ligand": part_of_set}]

    def failed_legs(summary):
        if summary[0]["ligand"] == first and not injected:
            injected.append("failed_legs")
            raise MemoryError("injected")               # as the run of the compound finishes
        return []

    monkeypatch.setattr(configs, "PREFETCH", job_doubles.prefetch_double)
    monkeypatch.setattr(configs, "prepared_already", lambda *args, **kwargs: False)
    monkeypatch.setattr(configs, "RUN_COMPOUND", configs._run_compound)
    monkeypatch.setattr(driver, "_run", ended_run)
    monkeypatch.setattr(driver, "failed_legs", failed_legs)
    configs.run_files(out, only=[first], log=lambda line: None)
    assert injected, "the fault was not injected"
    row = _later_row(out, first, second)
    assert first not in units_not_run(out)
    assert row.get("n_repeats") == 3
    assert row.get("dg_bind") == pytest.approx(-81.0 / KCAL, abs=1e-6)


# ---- F3: SIGTERM (kill, docker stop, GNU timeout) while a compound's run is before its jobs -----------------------
def test_a_sigterm_before_the_jobs_of_a_compound_keeps_it_not_run_as_a_ctrl_c_does(tmp_path, monkeypatch):
    """A set before ran the first compound in full. This set's run of it is stopped by SIGTERM before its jobs (its
    preparation in its run: outside run_jobs, the only place that turns SIGTERM into an exception). With Ctrl-C at
    that place the compound is kept not run (test_a_set_keeps_its_record_of_the_compounds_not_run_wherever_it_stops,
    'its run is interrupted before its jobs'), and a later combination gives it no dG. Expected the same; the
    scheduler says a SIGTERM 'ends the run as Ctrl-C does'."""
    from cufep.benchmarks import configs
    from cufep.workflow import units_not_run

    out, first, second = _set(tmp_path)
    monkeypatch.setattr(configs, "PREFETCH", job_doubles.prefetch_double)
    monkeypatch.setattr(configs, "prepared_already", lambda *args, **kwargs: False)

    def ran_in_full(protocol, name, cfg, out_dir, experiment, log, planned=None):
        if name == first:
            _legs_in_full(name, cfg, out_dir)
        return []

    monkeypatch.setattr(configs, "RUN_COMPOUND", ran_in_full)
    configs.run_files(out, only=[first], log=lambda line: None)        # a set before
    assert first not in units_not_run(out)

    def stopped(protocol, name, cfg, out_dir, experiment, log, planned=None):
        (pathlib.Path(out_dir) / "sigterm_sent").write_text(name)
        os.kill(os.getpid(), signal.SIGTERM)            # kill / docker stop, before its jobs
        time.sleep(60)
        return []

    monkeypatch.setattr(configs, "RUN_COMPOUND", stopped)
    proc = mp.get_context("fork").Process(target=configs.run_files, args=(out,),
                                          kwargs={"only": [first], "log": lambda line: None})
    proc.start()
    proc.join(300)
    assert (out / "sigterm_sent").read_text() == first and proc.exitcode == -signal.SIGTERM, \
        "the fault was not injected"
    # the stand-in that sends SIGTERM is taken back before the later run of the set in this process (review of a75d8a3:
    # left in place, it sent SIGTERM to pytest itself as the later run ran the second compound)
    monkeypatch.setattr(configs, "RUN_COMPOUND", ran_in_full)
    row = _later_row(out, first, second)
    assert first in units_not_run(out)
    assert row.get("dg_bind") is None


# ======== the review of a75d8a3 ========
class _Protein:
    """The prepared protein a run writes beside its results."""

    def write_pdb(self, path):
        Path(path).write_text("ATOM")


def _root_record_unreadable_when(monkeypatch, record, armed: list, injected: list) -> None:
    """Every read of the record at the root (``record``) fails with EIO while ``armed`` holds anything."""
    real_read = pathlib.Path.read_text

    def read_text(self, *args, **kwargs):
        if armed and str(self) == str(record):
            injected.append(str(self))
            raise OSError(errno.EIO, "Input/output error (injected)", str(self))
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)


@pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")
def test_a_run_stopped_by_the_record_at_its_root_keeps_the_ligand_it_began_out_whole(tmp_path, monkeypatch,
                                                                                    ligands):  # noqa: F811
    """Review of a75d8a3 (P1): `cufep run` of A and B; the complex leg of A ended well, and the record at the root of
    the directory could not be read three times as the solvent leg of A began. The run stopped (RootRecordError) with
    nothing recorded, and a later run of C combined A from this run's complex leg (1.0) and the solvent leg of the run
    before (2.0): +1.0 kcal/mol, of no one run. A is kept not run as a whole before the run raises; B, none of whose
    legs began, keeps its legs of the run before (-4.0)."""
    from cufep.workflow import KCAL, RootRecordError, units_not_run

    driver, cfg, out, a = _a_run_of_some_legs(tmp_path, monkeypatch, ligands, 1)
    b, c = ligands[1], ligands[2]
    planned = driver.plan
    monkeypatch.setattr(driver, "plan", lambda cfg, log, ligands=None: (*planned(cfg, log)[:3], [a, b, c]))
    for lig in (b, c):
        (out / lig.name / "prep").mkdir(parents=True)
        (out / lig.name / "prep" / "prep.json").write_text(json.dumps({"n_atoms_complex": 10, "n_atoms_solvent": 5}))
    for lig, legs in ((a, {"complex": 5.0, "solvent": 2.0}), (b, {"complex": 4.0, "solvent": 0.0})):   # a run before
        for leg, kcal in legs.items():
            (out / lig.name / "repeat_0" / leg).mkdir(parents=True)
            write_leg_result(out / lig.name / "repeat_0" / leg, _abfe_leg(kcal * KCAL, leg))
    armed, injected = [], []
    _root_record_unreadable_when(monkeypatch, out / workflow.ROOT_EXCLUSIONS, armed, injected)

    def jobs_of_the_run(jobs, *args, **kwargs):
        results = []
        for job in jobs:
            armed[:] = [1] if (job.ligand, job.leg) == (a.name, "solvent") else []
            workflow.begin_leg(job.leg_dir, job)                        # as the scheduler begins a leg
            write_leg_result(job.leg_dir, _abfe_leg(KCAL if job.leg == "complex" else 0.0, job.leg))
            results.append(job.identity())
        return results

    monkeypatch.setattr(driver, "run_jobs", jobs_of_the_run)
    with pytest.raises(RootRecordError):
        driver._run(cfg, out, False, lambda line: None, only_ligands=[a.name, b.name])
    assert injected, "the fault was not injected"
    armed.clear()
    assert a.name in units_not_run(out) and b.name not in units_not_run(out)
    rows = {s["ligand"]: s for s in driver._run(cfg, out, False, lambda line: None, only_ligands=[c.name])}
    assert rows[a.name].get("dg_bind") is None
    assert rows[b.name]["dg_bind"] == pytest.approx(-4.0) and rows[c.name]["dg_bind"] == pytest.approx(-1.0)


@pytest.mark.parametrize("where", ["as its complex leg begins", "as its batch returns"])
def test_an_rbfe_run_stopped_by_the_record_at_its_root_keeps_the_edge_it_began_out_whole(tmp_path, monkeypatch,
                                                                                       where):
    """Review of a75d8a3 (P1): `cufep rbfe run` of an edge whose legs of a run before give -12.0 - (-10.5) = -1.5. Its
    solvent leg ended well (1.0), and the record at the root could not be read three times as its complex leg began:
    the run stopped (RootRecordError) with nothing recorded, and `cufep rbfe analyze --write` gave -12.0 - 1.0 = -13.0.
    Or its solvent leg could not start (its earlier result neither set aside nor any record of the failure written),
    its complex leg ended well (-7.0), and the record could not be read as the batch returned: +3.5, where 3a6c3ed left
    the edge out. The edge is kept not run as a whole before the run raises."""
    import test_rbfe_network as rn
    import test_rbfe_run as rr

    from cufep import run as run_module
    from cufep.config.auto import AutoReport
    from cufep.rbfe import run as rbfe_run
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.run import rewrite_results
    from cufep.workflow import RootRecordError, units_not_run

    out_dir = tmp_path / "run"
    rr._ligands(tmp_path, out_dir)
    rcfg = RbfeConfig.model_validate({**rr._config(tmp_path, out_dir, "fixed").model_dump(mode="json"),
                                      "network": {"edges": [["toluene", "phenol"]]}})
    edge = "toluene~phenol"
    rn._write_legs(out_dir, edge, 0, rn._with_moves(-12.0, rn._moves()), rn._with_moves(-10.5, rn.NO_MOVES))
    rn._prepared(out_dir, edge, "toluene", "phenol")
    rbfe_run.write_run_files(out_dir, rcfg, ["toluene", "phenol"], [("toluene", "phenol")], "given", {})
    assert rewrite_results(out_dir)["edges"][0]["ddg"] == pytest.approx(-1.5)
    armed, injected = [], []
    _root_record_unreadable_when(monkeypatch, out_dir / workflow.ROOT_EXCLUSIONS, armed, injected)

    def jobs_of_the_run(jobs, gpus, factor, log, out_dir=None):
        results = []
        for job in jobs:                                # the solvent leg first, as the run orders them
            identity = {"edge": job.edge, "leg": job.leg, "repeat": job.repeat}
            if job.leg == "solvent" and where == "as its batch returns":
                results.append({**identity, "error": "the start of this leg could not be recorded (injected)",
                                "not_written": "Permission denied (injected)"})
                continue
            armed[:] = [1] if job.leg == "complex" and where == "as its complex leg begins" else []
            workflow.begin_leg(job.leg_dir, job)
            value = -7.0 if job.leg == "complex" else 1.0
            write_leg_result(job.leg_dir, rn._with_moves(value, rn._moves() if job.leg == "complex" else rn.NO_MOVES))
            results.append({**identity, "delta_g": value * 4.184})
        armed[:] = [1]                                  # the record cannot be read as the batch returns
        return results, _Monitor(), False

    monkeypatch.setattr(rbfe_run, "check_before_writing", lambda *args, **kwargs: None)
    monkeypatch.setattr(rbfe_run, "check_windows_of_the_solvent_leg", lambda *args, **kwargs: None)
    monkeypatch.setattr("cufep.rbfe.prep.prepare_edge", lambda *args, **kwargs: {
        "legs": {leg: {"n_atoms_a": 100} for leg in ("complex", "solvent")}})
    monkeypatch.setattr(run_module, "execute_jobs", jobs_of_the_run)
    with pytest.raises(RootRecordError):
        rbfe_run._run(rcfg, out_dir, False, lambda line: None, planned=(rcfg, AutoReport(), _Protein()))
    assert injected, "the fault was not injected"
    armed.clear()
    assert edge in units_not_run(out_dir)
    assert "ddg" not in rewrite_results(out_dir)["edges"][0]          # `cufep rbfe analyze --write`, later


def test_a_set_stops_where_the_record_at_its_root_cannot_be_read(tmp_path, monkeypatch):
    """Review of a75d8a3 (P1): the record at the root of the directory of a set could not be read in the run of its
    first compound (RootRecordError): the set went on to run the second and wrote its summary. It stops there, and the
    first stays in the record of the units not run, where it was written ahead of its run."""
    from cufep.benchmarks import configs
    from cufep.workflow import RootRecordError, units_not_run

    out, first, second = _set(tmp_path)
    monkeypatch.setattr(configs, "PREFETCH", job_doubles.prefetch_double)
    monkeypatch.setattr(configs, "prepared_already", lambda *args, **kwargs: False)
    ran = []

    def run_compound(protocol, name, cfg, out_dir, experiment, log, planned=None):
        ran.append(name)
        if name == first:
            raise RootRecordError(f"{out_dir / workflow.ROOT_EXCLUSIONS} cannot be read (injected)")
        return []

    monkeypatch.setattr(configs, "RUN_COMPOUND", run_compound)
    with pytest.raises(RootRecordError):
        configs.run_files(out, only=[first, second], log=lambda line: None)
    assert ran == [first] and not (out / "summary.json").exists()
    assert first in units_not_run(out)


@pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")
@pytest.mark.parametrize("before", ["three repeats of a run before", "a repeat outside the plan is a link"])
def test_a_compound_never_left_out_keeps_what_its_run_in_a_set_does_not_run(tmp_path, monkeypatch, before):
    """Review of a75d8a3 (P1): the run of a compound read the record the set writes ahead of it as the record of a run
    before. A compound never left out, with three repeats of a run before, ran its one repeat in full: its repeats 1
    and 2 got the record of a failure, 'the set was stopped'. With repeat_1 a link (outside the plan of one repeat),
    the compound stayed not run after both its legs ended well, and its dG of this run, (80 - 100) kJ/mol, was not
    shown. Only a compound left out before the set has the legs its run does not run kept out."""
    import test_benchmarks as tb

    from cufep import run as driver
    from cufep.benchmarks import configs
    from cufep.workflow import KCAL, ligand_directories, units_not_run

    assert tb._subset_files(tmp_path, "sampling: {repeats: 1}\n").exit_code == 0
    out = (tmp_path / "out").resolve()
    first = configs.read_index(out)["compounds"][0]["name"]
    lig_dir = ligand_directories(out, [first])[first]
    _legs_in_full(first, SimpleNamespace(sampling=SimpleNamespace(repeats=3)), out)       # a run before
    elsewhere = tmp_path / "elsewhere"
    if before == "a repeat outside the plan is a link":
        (lig_dir / "repeat_1").rename(elsewhere)
        (lig_dir / "repeat_1").symlink_to(elsewhere, target_is_directory=True)
    (lig_dir / "prep").mkdir(parents=True, exist_ok=True)
    (lig_dir / "prep" / "prep.json").write_text(json.dumps({"n_atoms_complex": 10, "n_atoms_solvent": 5}))

    def execute_jobs(jobs, gpus, factor, log, out_dir=None):
        results = []
        for job in jobs:
            workflow.begin_leg(job.leg_dir, job)
            write_leg_result(job.leg_dir, _abfe_leg(100.0 if job.leg == "complex" else 80.0, job.leg))
            results.append(job.identity())
        return results, _Monitor(), False

    for name in ("prepare_ligand", "write_timing", "plot_repeat", "plot_interactions"):
        monkeypatch.setattr(driver, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(driver, "refresh_leg_result", lambda *args, **kwargs: "current")
    monkeypatch.setattr(driver, "execute_jobs", execute_jobs)
    monkeypatch.setattr(configs, "PREFETCH", job_doubles.prefetch_double)
    monkeypatch.setattr(configs, "prepared_already", lambda *args, **kwargs: False)
    monkeypatch.setattr(configs, "RUN_COMPOUND", configs._run_compound)
    shown = {p: p.read_bytes() for p in elsewhere.rglob("*") if p.is_file()}
    summary, failed = configs.run_files(out, only=[first], log=lambda line: None)
    row = {s["ligand"]: s for s in summary}[first]
    assert failed == [] and first not in units_not_run(out)
    assert row["n_repeats"] == 1 and row["dg_bind"] == pytest.approx(-20.0 / KCAL, abs=1e-6)
    for r in (1, 2):                                    # the repeats of the run before, as they were
        assert [leg_state(lig_dir / f"repeat_{r}" / leg)[0] for leg in ("complex", "solvent")] == ["finished"] * 2
    assert {p: p.read_bytes() for p in elsewhere.rglob("*") if p.is_file()} == shown


@pytest.mark.parametrize("before", ["three repeats of a run before", "a repeat outside the plan is a link"])
def test_an_edge_never_left_out_keeps_what_its_run_in_a_set_does_not_run(tmp_path, monkeypatch, before):
    """Review of a75d8a3 (P1, RBFE): as test_a_compound_never_left_out_keeps_what_its_run_in_a_set_does_not_run, for
    the run of an edge of a relative set, given the record of the units not run as the set found it (empty) while the
    set has written the edge there ahead of its run: its repeats 1 and 2 of a run before got the record of a failure;
    with repeat_1 a link, the edge stayed not run and its ddG of this run (5.0) was not shown."""
    import test_rbfe_network as rn
    import test_rbfe_run as rr

    from cufep import run as run_module
    from cufep.benchmarks.configs import STOPPED_IN_ITS_RUN
    from cufep.config.auto import AutoReport
    from cufep.rbfe import run as rbfe_run
    from cufep.rbfe.config import RbfeConfig
    from cufep.workflow import SetPlan

    out_dir = tmp_path / "run"
    rr._ligands(tmp_path, out_dir)
    rcfg = RbfeConfig.model_validate({**rr._config(tmp_path, out_dir, "fixed").model_dump(mode="json"),
                                      "network": {"edges": [["toluene", "phenol"]]}})
    assert rcfg.sampling.repeats == 1
    edge = "toluene~phenol"
    elsewhere = tmp_path / "elsewhere"
    for r in range(3):                                  # three repeats of a run before: -12.0 - (-10.5) = -1.5
        rn._write_legs(out_dir, edge, r, rn._with_moves(-12.0, rn._moves()), rn._with_moves(-10.5, rn.NO_MOVES))
    if before == "a repeat outside the plan is a link":
        (out_dir / "edges" / edge / "repeat_1").rename(elsewhere)
        (out_dir / "edges" / edge / "repeat_1").symlink_to(elsewhere, target_is_directory=True)
    rn._prepared(out_dir, edge, "toluene", "phenol")
    rbfe_run.write_run_files(out_dir, rcfg, ["toluene", "phenol"], [("toluene", "phenol")], "given", {})
    workflow.record_units_not_run(out_dir, [], {edge: STOPPED_IN_ITS_RUN})    # the set, ahead of the run of the edge

    def jobs_of_the_run(jobs, gpus, factor, log, out_dir=None):
        results = []
        for job in jobs:
            workflow.begin_leg(job.leg_dir, job)
            value = -2.0 if job.leg == "complex" else -7.0
            write_leg_result(job.leg_dir, rn._with_moves(value, rn._moves() if job.leg == "complex" else rn.NO_MOVES))
            results.append({"edge": job.edge, "leg": job.leg, "repeat": job.repeat, "delta_g": value * 4.184})
        return results, _Monitor(), False

    monkeypatch.setattr(rbfe_run, "check_before_writing", lambda *args, **kwargs: None)
    monkeypatch.setattr(rbfe_run, "check_windows_of_the_solvent_leg", lambda *args, **kwargs: None)
    monkeypatch.setattr("cufep.rbfe.prep.prepare_edge", lambda *args, **kwargs: {
        "legs": {leg: {"n_atoms_a": 100} for leg in ("complex", "solvent")}})
    monkeypatch.setattr(run_module, "execute_jobs", jobs_of_the_run)
    shown = {p: p.read_bytes() for p in elsewhere.rglob("*") if p.is_file()}
    summary = rbfe_run._run(rcfg, out_dir, False, lambda line: None, part_of_set=edge,
                            planned=SetPlan((rcfg, AutoReport(), None), {}))
    assert summary["edges"][0]["ddg"] == pytest.approx(5.0)
    for r in (1, 2):                                    # the repeats of the run before, as they were
        legs = out_dir / "edges" / edge / f"repeat_{r}"
        assert [leg_state(legs / leg)[0] for leg in ("complex", "solvent")] == ["finished"] * 2
    assert {p: p.read_bytes() for p in elsewhere.rglob("*") if p.is_file()} == shown


@pytest.mark.parametrize("where", ["the file of the next cannot be read, the first is interrupted",
                                   "the start of its preparation fails", "it is interrupted as its preparation ends",
                                   "the start of the preparation of the next fails"])
def test_a_set_keeps_a_compound_not_run_before_its_preparation_and_one_it_knows_cannot_run(tmp_path, monkeypatch,
                                                                                         where):
    """Review of a75d8a3 (P1): a compound whose file could not be read was kept not run only as the set came to it,
    and a set interrupted in the compound before left its earlier result to be combined; a compound was written in the
    record of the units not run only after its preparation, and one whose preparation could not start, or that was
    interrupted while it was awaited, was combined from its earlier result; the start of the preparation of the next
    that failed left it as it was. Each is kept not run before anything of it is prepared; a compound only being
    prepared ahead is not (test_a_compound_kept_not_run_is_kept_before_an_interruption)."""
    from cufep.benchmarks import configs
    from cufep.workflow import units_not_run

    out, first, second = _set(tmp_path)
    kept = second if where in ("the file of the next cannot be read, the first is interrupted",
                               "the start of the preparation of the next fails") else first
    later = first if kept == second else second
    _legs_in_full(kept, SimpleNamespace(sampling=SimpleNamespace(repeats=3)), out)    # a run before
    if where == "the file of the next cannot be read, the first is interrupted":
        (out / "configs" / f"{second}.yaml").unlink()

    class Ahead(configs._Ahead):
        def start(self, name, data):
            if (where == "the start of its preparation fails" and name == first) or (
                    where == "the start of the preparation of the next fails" and name == second):
                raise OSError(errno.EIO, "Input/output error (injected)")
            return super().start(name, data)

        def wait(self):
            out = super().wait()
            if where == "it is interrupted as its preparation ends":
                raise KeyboardInterrupt()
            return out

    def run_compound(protocol, name, cfg, out_dir, experiment, log, planned=None):
        if where == "the file of the next cannot be read, the first is interrupted":
            raise KeyboardInterrupt()
        return []

    monkeypatch.setattr(configs, "PREFETCH", job_doubles.prefetch_double)
    monkeypatch.setattr(configs, "prepared_already", lambda *args, **kwargs: False)
    monkeypatch.setattr(configs, "RUN_COMPOUND", run_compound)
    real_ahead = configs._Ahead
    monkeypatch.setattr(configs, "_Ahead", Ahead)
    with pytest.raises((KeyboardInterrupt, OSError)):
        configs.run_files(out, only=[first, second], log=lambda line: None)
    assert kept in units_not_run(out)
    monkeypatch.setattr(configs, "_Ahead", real_ahead)
    monkeypatch.setattr(configs, "RUN_COMPOUND", lambda *args, **kwargs: [])
    summary, _failed = configs.run_files(out, only=[later], log=lambda line: None)
    assert {s["ligand"]: s for s in summary}[kept].get("dg_bind") is None


def test_a_start_reads_the_record_at_the_root_once_and_takes_its_key_out_of_that_read(tmp_path, monkeypatch):
    """Review of a75d8a3 (P2): a leg kept at the root began again; the record was read and checked first, and read
    again after the earlier result had been set aside, and that read failed three times: the start stopped
    (RootRecordError) with result.previous.json written over and result.json gone from its place. The key is taken
    out of the record as it was read first: one read."""
    job = _job(tmp_path, "lig", leg="complex")
    job.leg_dir.mkdir(parents=True)
    write_leg_result(job.leg_dir, _abfe_leg(160.0, "complex"))
    workflow.record_exclusions_at_root(tmp_path, {job.leg_dir: {"error": "kept at the root (a run before)"},
                                                  tmp_path / "other" / "repeat_0" / "solvent": {"error": "x"}}, [])
    target = tmp_path / workflow.ROOT_EXCLUSIONS
    real_read = pathlib.Path.read_text
    reads = []

    def read_text(self, *args, **kwargs):
        if str(self) == str(target):
            reads.append(str(self))
            if len(reads) > 1:
                raise OSError(errno.EIO, "Input/output error (injected)", str(self))
        return real_read(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    workflow.begin_leg(job.leg_dir, job)
    monkeypatch.setattr(pathlib.Path, "read_text", real_read)
    assert len(reads) == 1
    assert list(json.loads(target.read_text())["legs"]) == ["other/repeat_0/solvent"]
    assert json.loads((job.leg_dir / "result.previous.json").read_text())["delta_g_decouple"] == 160.0
    assert job.start_id and (job.leg_dir / workflow.STARTED_FILE).exists()


def test_a_stored_ligand_without_its_combination_is_combined_over_the_numbers_of_its_repeats(tmp_path,
                                                                                            monkeypatch):
    """Review of a75d8a3 (P2): a ligand not part of a run, without its combined result, was combined over every number
    up to its highest repeat: with repeat_0 and repeat_2 it said 'the 3 repeat(s) it has', and with repeat_0 and
    repeat_1000 every number between was read. Its repeats are those its directory holds, by their numbers."""
    from cufep.workflow import KCAL, stored_ligand_result

    lig = tmp_path / "lig"
    for r, dg_bind in ((0, -1.0), (1000, -13.0)):
        for leg, value in (("complex", -dg_bind * KCAL), ("solvent", 0.0)):
            d = lig / f"repeat_{r}" / leg
            d.mkdir(parents=True)
            write_leg_result(d, _abfe_leg(value, leg))
    looked = set()
    real = workflow.legs_with_a_result

    def legs_with_a_result(lig_dir, repeat):
        looked.add(int(repeat))
        return real(lig_dir, repeat)

    monkeypatch.setattr(workflow, "legs_with_a_result", legs_with_a_result)
    out = stored_ligand_result(lig, "lig")
    assert looked == {0, 1000}
    assert out["n_repeats"] == 2 and out["dg_bind"] == pytest.approx(-7.0) and out["repeats_planned"] == 2
    assert "over the 2 repeat(s) (repeat_0, repeat_1000) it has" in out["warnings"][0]


@pytest.mark.parametrize("link", ["the ligand", "the edge", "edges/"])
def test_the_legs_of_a_unit_under_a_link_stay_out_whole_and_nothing_is_written_through_it(tmp_path, monkeypatch,
                                                                                          link):
    """Review of a75d8a3 (P2): with the directory of the ligand, of the edge or edges/ a link to another place, the
    release of a unit left out before wrote error.json and the two records of the failure of its legs where the link
    led. The directories above its legs are looked at first: a link keeps the unit out as a whole, and nothing is
    written."""
    out, elsewhere = tmp_path / "run", tmp_path / "elsewhere"
    unit = out / "lig" if link == "the ligand" else out / "edges" / "a~b"
    legs = elsewhere / ("edges/a~b" if link == "edges/" else "unit")
    for r in range(2):                                  # the legs of a run before, where the link leads
        for leg in ("complex", "solvent"):
            (legs / f"repeat_{r}" / leg).mkdir(parents=True)
            write_leg_result(legs / f"repeat_{r}" / leg, _abfe_leg(160.0, leg))
    unit.parent.mkdir(parents=True) if link != "edges/" else out.mkdir()
    if link == "edges/":
        (out / "edges").symlink_to(elsewhere / "edges", target_is_directory=True)
    else:
        unit.symlink_to(legs, target_is_directory=True)
    shown = {p: p.read_bytes() for p in elsewhere.rglob("*") if p.is_file()}
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    assert workflow.keep_out_the_legs_not_run(unit, {(0, "complex"), (0, "solvent")}, "a run before (injected)",
                                              planned=1) is None
    assert {p: p.read_bytes() for p in elsewhere.rglob("*") if p.is_file()} == shown


@pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")
def test_a_run_stopped_by_the_record_at_its_root_after_its_legs_are_recorded_keeps_out_nothing(tmp_path, monkeypatch,
                                                                                             ligands):  # noqa: F811
    """The independent check of 3327a46: a run whose batches had ended, and whose failure that no record under its
    ligand could hold had gone to the record at the root, was stopped by that record later (as the run combined A):
    A was kept not run as a whole, and its repeat that ended well in this run (-1.0) was not shown. What the batches
    left is all recorded then: nothing is kept out, and the failure stays at the root."""
    from cufep.workflow import KCAL, RootRecordError, units_not_run

    driver, cfg, out, a = _a_run_of_some_legs(tmp_path, monkeypatch, ligands, 2)
    c = ligands[2]
    planned = driver.plan
    monkeypatch.setattr(driver, "plan", lambda cfg, log, ligands=None: (*planned(cfg, log)[:3], [a, c]))
    (out / c.name / "prep").mkdir(parents=True)
    (out / c.name / "prep" / "prep.json").write_text(json.dumps({"n_atoms_complex": 10, "n_atoms_solvent": 5}))
    armed, injected = [], []
    _root_record_unreadable_when(monkeypatch, out / workflow.ROOT_EXCLUSIONS, armed, injected)

    def jobs_of_the_run(jobs, *args, **kwargs):
        results = []
        for job in jobs:
            if (job.repeat, job.leg) == (0, "solvent"):          # its start failed, and no record of it was written
                results.append({**job.identity(), "error": "the start of this leg could not be recorded (injected)",
                                "not_written": "Permission denied (injected)"})
                continue
            workflow.begin_leg(job.leg_dir, job)
            write_leg_result(job.leg_dir, _abfe_leg(KCAL if job.leg == "complex" else 0.0, job.leg))
            results.append(job.identity())
        return results

    monkeypatch.setattr(driver, "run_jobs", jobs_of_the_run)
    monkeypatch.setattr(driver, "write_timing", lambda *args, **kwargs: armed.append(1))    # after the root record
    with pytest.raises(RootRecordError):
        driver._run(cfg, out, False, lambda line: None, only_ligands=[a.name])
    assert injected, "the fault was not injected"
    armed.clear()
    monkeypatch.setattr(driver, "write_timing", lambda *args, **kwargs: None)
    assert a.name not in units_not_run(out)
    assert workflow.leg_state(out / a.name / "repeat_0" / "solvent")[0] == "failed"         # (kept at the root)
    rows = {s["ligand"]: s for s in driver._run(cfg, out, False, lambda line: None, only_ligands=[c.name])}
    assert rows[a.name]["n_repeats"] == 1 and rows[a.name]["dg_bind"] == pytest.approx(-1.0)


@pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")
def test_a_compound_a_stopped_set_left_in_the_record_has_its_other_repeats_kept_out(tmp_path, monkeypatch):
    """Review of a75d8a3 (P1): the record a set writes ahead of the run of a compound, left there by a set that was
    stopped, is a record of a run before for the next set, in the same words as the one it writes itself: the repeats
    of the compound its run does not run are kept out as its run of one repeat ends (they are not told apart by the
    words), and the compound leaves the record with the dG of this run, (80 - 100) kJ/mol."""
    import test_benchmarks as tb

    from cufep import run as driver
    from cufep.benchmarks import configs
    from cufep.benchmarks.configs import STOPPED_IN_ITS_RUN
    from cufep.workflow import KCAL, ligand_directories, units_not_run

    assert tb._subset_files(tmp_path, "sampling: {repeats: 1}\n").exit_code == 0
    out = (tmp_path / "out").resolve()
    first = configs.read_index(out)["compounds"][0]["name"]
    lig_dir = ligand_directories(out, [first])[first]
    _legs_in_full(first, SimpleNamespace(sampling=SimpleNamespace(repeats=3)), out)       # a run before
    workflow.record_units_not_run(out, [], {first: STOPPED_IN_ITS_RUN})                   # a set stopped in its run
    (lig_dir / "prep").mkdir(parents=True, exist_ok=True)
    (lig_dir / "prep" / "prep.json").write_text(json.dumps({"n_atoms_complex": 10, "n_atoms_solvent": 5}))

    def execute_jobs(jobs, gpus, factor, log, out_dir=None):
        results = []
        for job in jobs:
            workflow.begin_leg(job.leg_dir, job)
            write_leg_result(job.leg_dir, _abfe_leg(100.0 if job.leg == "complex" else 80.0, job.leg))
            results.append(job.identity())
        return results, _Monitor(), False

    for name in ("prepare_ligand", "write_timing", "plot_repeat", "plot_interactions"):
        monkeypatch.setattr(driver, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(driver, "refresh_leg_result", lambda *args, **kwargs: "current")
    monkeypatch.setattr(driver, "execute_jobs", execute_jobs)
    monkeypatch.setattr(configs, "PREFETCH", job_doubles.prefetch_double)
    monkeypatch.setattr(configs, "prepared_already", lambda *args, **kwargs: False)
    monkeypatch.setattr(configs, "RUN_COMPOUND", configs._run_compound)
    summary, failed = configs.run_files(out, only=[first], log=lambda line: None)
    row = {s["ligand"]: s for s in summary}[first]
    assert failed == [] and first not in units_not_run(out)
    assert row["n_repeats"] == 1 and row["dg_bind"] == pytest.approx(-20.0 / KCAL, abs=1e-6)
    for r in (1, 2):                                    # kept out, beside their directories
        for leg in ("complex", "solvent"):
            state, data = leg_state(lig_dir / f"repeat_{r}" / leg)
            assert state == "failed" and data["error"].startswith(
                f"not run since a run did not run its ligand: {STOPPED_IN_ITS_RUN}")


def test_a_compound_whose_preparation_failed_is_kept_for_that_reason_before_the_set_goes_on(tmp_path, monkeypatch):
    """Review of a75d8a3 (P1): a compound is written in the record of the units not run ahead of its preparation, as
    one whose run did not end; one whose preparation fails is kept there for that reason before the set goes on, and an
    interruption in the next compound leaves it so."""
    from cufep.benchmarks import configs
    from cufep.workflow import units_not_run

    out, first, second = _set(tmp_path)
    (out / f"fail_prefetch_{first}").write_text("")

    def run_compound(protocol, name, cfg, out_dir, experiment, log, planned=None):
        raise KeyboardInterrupt()

    monkeypatch.setattr(configs, "PREFETCH", job_doubles.prefetch_double)
    monkeypatch.setattr(configs, "prepared_already", lambda *args, **kwargs: False)
    monkeypatch.setattr(configs, "RUN_COMPOUND", run_compound)
    with pytest.raises(KeyboardInterrupt):
        configs.run_files(out, only=[first, second], log=lambda line: None)
    assert units_not_run(out)[first] == "the preparation failed: RuntimeError: the preparation failed"


# ======== the review of f73730c ========
@pytest.mark.parametrize("gpus", [[None], [0]])
@pytest.mark.parametrize("first", ["ends well", "its start is not recorded"])
def test_what_the_scheduler_decided_goes_with_a_stop_by_the_record_at_the_root(tmp_path, monkeypatch, gpus, first):
    """Review of f73730c (P1): the record at the root could not be read three times as the second job of a batch began
    (on the CPU, and in a job process): what the scheduler had decided of the first (it ended well, or its start
    failed with no record of it written anywhere) did not reach the run. It goes with the RootRecordError
    (``settled``); the job that was to begin is not in it."""
    from cufep.workflow import RootRecordError

    out = tmp_path / "run"
    jobs = [LegJob(ligand=name, leg="solvent", repeat=0, lig_dir=str(out / name), devices=[], config={},
                   production_ns=1.0) for name in ("fault-0", "other-0")]
    armed, injected = [], []
    _root_record_unreadable_when(monkeypatch, out / workflow.ROOT_EXCLUSIONS, armed, injected)
    real_begin, real_error = workflow.begin_leg, workflow.write_leg_error

    def begin(leg_dir, job=None, start_id=None):
        armed[:] = [1] if job is not None and job.ligand == "other-0" else []
        if job is not None and job.ligand == "fault-0" and first == "its start is not recorded":
            raise OSError(errno.EIO, "Input/output error (injected)", str(leg_dir))
        return real_begin(leg_dir, job, start_id)

    def write_leg_error(leg_dir, *args, **kwargs):
        if first == "its start is not recorded" and "fault-0" in str(leg_dir):
            raise OSError(errno.EACCES, "Permission denied (injected)", str(leg_dir))
        return real_error(leg_dir, *args, **kwargs)

    for module in (workflow, scheduler):                # (the start on the CPU, run_safely; that of a job process)
        monkeypatch.setattr(module, "begin_leg", begin)
        monkeypatch.setattr(module, "write_leg_error", write_leg_error)
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.safely_faulting)
    monkeypatch.setattr(LegJob, "runner", lambda self: job_doubles.safely_faulting)
    with pytest.raises(RootRecordError) as raised:
        scheduler.run_jobs(jobs, gpus, log=lambda line: None, mps=False, max_running=1)
    assert injected, "the fault was not injected"
    settled = raised.value.settled
    assert [job.ligand for job, _result in settled] == ["fault-0"]
    if first == "ends well":
        assert "error" not in settled[0][1]
    else:
        assert "error" in settled[0][1] and settled[0][1].get("not_written")


@pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")
def test_a_ligand_whose_legs_all_ended_well_stays_in_after_a_stop_in_the_next(tmp_path, monkeypatch,
                                                                            ligands):  # noqa: F811
    """Review of f73730c (P1): `cufep run` of A and B on the CPU; both legs of A ended well, and the record at the root
    could not be read three times as the complex leg of B began. What the scheduler had decided of A did not reach the
    run, which kept A not run as a whole: a later run of C showed A without its -1.0 of this run. A stays, and B, none
    of whose legs began, keeps its legs of the run before (-4.0)."""
    from cufep import scheduler as sched
    from cufep.workflow import KCAL, RootRecordError, units_not_run

    driver, cfg, out, a = _a_run_of_some_legs(tmp_path, monkeypatch, ligands, 1)
    b, c = ligands[1], ligands[2]
    planned = driver.plan
    monkeypatch.setattr(driver, "plan", lambda cfg, log, ligands=None: (*planned(cfg, log)[:3], [a, b, c]))
    for lig in (b, c):
        (out / lig.name / "prep").mkdir(parents=True)
        (out / lig.name / "prep" / "prep.json").write_text(json.dumps({"n_atoms_complex": 10, "n_atoms_solvent": 5}))
    for leg, kcal in (("complex", 4.0), ("solvent", 0.0)):              # B, a run before
        (out / b.name / "repeat_0" / leg).mkdir(parents=True)
        write_leg_result(out / b.name / "repeat_0" / leg, _abfe_leg(kcal * KCAL, leg))
    armed, injected = [], []
    _root_record_unreadable_when(monkeypatch, out / workflow.ROOT_EXCLUSIONS, armed, injected)
    real_begin = workflow.begin_leg

    def begin(leg_dir, job=None, start_id=None):
        armed[:] = [1] if job is not None and job.ligand == b.name else []
        return real_begin(leg_dir, job, start_id)

    def runner(job):
        return run_safely(job, lambda job: write_leg_result(
            job.leg_dir, _abfe_leg(KCAL if job.leg == "complex" else 0.0, job.leg)) or {})

    monkeypatch.setattr(workflow, "begin_leg", begin)
    monkeypatch.setattr(LegJob, "runner", lambda self: runner)
    monkeypatch.setattr(driver, "run_jobs", sched.run_jobs)                 # (the scheduler, on the CPU)
    with pytest.raises(RootRecordError):
        driver._run(cfg, out, False, lambda line: None, only_ligands=[a.name, b.name])
    assert injected, "the fault was not injected"
    armed.clear()
    assert a.name not in units_not_run(out) and b.name not in units_not_run(out)
    rows = {s["ligand"]: s for s in driver._run(cfg, out, False, lambda line: None, only_ligands=[c.name])}
    assert rows[a.name]["dg_bind"] == pytest.approx(-1.0)
    assert rows[b.name]["dg_bind"] == pytest.approx(-4.0) and rows[c.name]["dg_bind"] == pytest.approx(-1.0)


def test_a_failure_no_record_holds_stays_out_after_a_stop_as_the_next_leg_begins(tmp_path, monkeypatch):
    """Review of f73730c (P1): `cufep rbfe run` of an edge whose legs of a run before give -12.0 - (-10.5) = -1.5. Its
    solvent leg could not start (its earlier result not set aside, no record of the failure written anywhere: only
    the scheduler knew it), and the record at the root could not be read three times as its complex leg began. The
    failure was lost, and `cufep rbfe analyze --write` gave -1.5 again. It goes with the stop: the edge stays out."""
    import test_rbfe_network as rn
    import test_rbfe_run as rr

    from cufep.config.auto import AutoReport
    from cufep.rbfe import run as rbfe_run
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.leg import EdgeLegJob
    from cufep.rbfe.run import rewrite_results
    from cufep.workflow import RootRecordError, units_not_run

    out_dir = tmp_path / "run"
    rr._ligands(tmp_path, out_dir)
    rcfg = RbfeConfig.model_validate({**rr._config(tmp_path, out_dir, "fixed").model_dump(mode="json"),
                                      "network": {"edges": [["toluene", "phenol"]]}})
    edge = "toluene~phenol"
    rn._write_legs(out_dir, edge, 0, rn._with_moves(-12.0, rn._moves()), rn._with_moves(-10.5, rn.NO_MOVES))
    rn._prepared(out_dir, edge, "toluene", "phenol")
    rbfe_run.write_run_files(out_dir, rcfg, ["toluene", "phenol"], [("toluene", "phenol")], "given", {})
    assert rewrite_results(out_dir)["edges"][0]["ddg"] == pytest.approx(-1.5)
    armed, injected = [], []
    _root_record_unreadable_when(monkeypatch, out_dir / workflow.ROOT_EXCLUSIONS, armed, injected)
    real_begin, real_error = workflow.begin_leg, workflow.write_leg_error

    def begin(leg_dir, job=None, start_id=None):
        if Path(leg_dir).name == "solvent":           # its earlier result cannot be set aside
            raise OSError(errno.EIO, "Input/output error (injected)", str(leg_dir))
        armed.append(1)                               # the record at the root cannot be read as the next begins
        return real_begin(leg_dir, job, start_id)

    def write_leg_error(leg_dir, *args, **kwargs):
        if Path(leg_dir).name == "solvent":           # nor any record of its failure written
            raise OSError(errno.EACCES, "Permission denied (injected)", str(leg_dir))
        return real_error(leg_dir, *args, **kwargs)

    def runner(job):
        return run_safely(job, lambda job: write_leg_result(job.leg_dir, rn._with_moves(-7.0, rn._moves())) or {})

    monkeypatch.setattr(workflow, "begin_leg", begin)
    monkeypatch.setattr(workflow, "write_leg_error", write_leg_error)
    monkeypatch.setattr(EdgeLegJob, "runner", lambda self: runner)
    monkeypatch.setattr(rbfe_run, "check_before_writing", lambda *args, **kwargs: None)
    monkeypatch.setattr(rbfe_run, "check_windows_of_the_solvent_leg", lambda *args, **kwargs: None)
    monkeypatch.setattr("cufep.rbfe.prep.prepare_edge", lambda *args, **kwargs: {
        "legs": {leg: {"n_atoms_a": 100} for leg in ("complex", "solvent")}})
    with pytest.raises(RootRecordError):            # (the scheduler, on the CPU)
        rbfe_run._run(rcfg, out_dir, False, lambda line: None, planned=(rcfg, AutoReport(), _Protein()))
    assert injected, "the fault was not injected"
    armed.clear()
    assert edge in units_not_run(out_dir)
    assert "ddg" not in rewrite_results(out_dir)["edges"][0]          # `cufep rbfe analyze --write`, later


@pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")
@pytest.mark.parametrize("link", ["the leg", "the repeat", "the ligand"])
def test_a_run_writes_nothing_through_a_link_on_the_way_to_a_leg_it_runs(tmp_path, monkeypatch, link,
                                                                       ligands):  # noqa: F811
    """Review of f73730c (P1): A was left out, and its solvent leg (or its repeat, or its directory) was a link to that
    of B: `cufep run --ligand A --leg solvent` set aside the result of B and wrote its own there. The run is refused
    before anything is prepared or set aside, and nothing of B changes."""
    import shutil

    from cufep.workflow import WorkflowError

    driver, cfg, out, a = _a_run_of_some_legs(tmp_path, monkeypatch, ligands, 1)
    b = ligands[1]
    _write_ligand_legs(out / b.name, [-4.0])                            # B, a run before
    shutil.copytree(out / a.name / "prep", out / b.name / "prep")       # (and its prepared systems)
    workflow.record_units_not_run(out, [], {a.name: "its file could not be read"})
    if link == "the ligand":
        shutil.rmtree(out / a.name)
        (out / a.name).symlink_to(out / b.name, target_is_directory=True)
    elif link == "the repeat":
        (out / a.name / "repeat_0").symlink_to(out / b.name / "repeat_0", target_is_directory=True)
    else:
        (out / a.name / "repeat_0").mkdir()
        (out / a.name / "repeat_0" / "solvent").symlink_to(out / b.name / "repeat_0" / "solvent",
                                                          target_is_directory=True)
    shown = {p: p.read_bytes() for p in (out / b.name).rglob("*") if p.is_file()}
    with pytest.raises(WorkflowError, match="is a link"):
        driver._run(cfg, out, False, lambda line: None, only_ligands=[a.name], only_legs=["solvent"])
    assert {p: p.read_bytes() for p in (out / b.name).rglob("*") if p.is_file()} == shown


@pytest.mark.parametrize("link", ["edges/", "the edge", "the leg"])
def test_an_rbfe_run_writes_nothing_through_a_link_on_the_way_to_a_leg_it_runs(tmp_path, monkeypatch, link):
    """Review of f73730c (P1): as test_a_run_writes_nothing_through_a_link_on_the_way_to_a_leg_it_runs, for an edge:
    with edges/, the directory of the edge or a leg of it a link to another place, `cufep rbfe run` set aside and
    replaced the results there. The checks before the run refuse it, and nothing where the link leads changes."""
    import test_rbfe_network as rn
    import test_rbfe_run as rr

    from cufep import run as run_module
    from cufep.config.auto import AutoReport
    from cufep.rbfe import run as rbfe_run
    from cufep.rbfe.config import RbfeConfig
    from cufep.workflow import WorkflowError

    out_dir = tmp_path / "run"
    rr._ligands(tmp_path, out_dir)
    rcfg = RbfeConfig.model_validate({**rr._config(tmp_path, out_dir, "fixed").model_dump(mode="json"),
                                      "network": {"edges": [["toluene", "phenol"]]}})
    edge, elsewhere = "toluene~phenol", tmp_path / "elsewhere"
    rn._write_legs(elsewhere, edge, 0, rn._with_moves(-12.0, rn._moves()), rn._with_moves(-10.5, rn.NO_MOVES))
    rn._prepared(elsewhere, edge, "toluene", "phenol")
    out_dir.mkdir(exist_ok=True)
    if link == "edges/":
        (out_dir / "edges").symlink_to(elsewhere / "edges", target_is_directory=True)
    elif link == "the edge":
        (out_dir / "edges").mkdir()
        (out_dir / "edges" / edge).symlink_to(elsewhere / "edges" / edge, target_is_directory=True)
    else:
        (out_dir / "edges" / edge / "repeat_0").mkdir(parents=True)
        (out_dir / "edges" / edge / "repeat_0" / "solvent").symlink_to(
            elsewhere / "edges" / edge / "repeat_0" / "solvent", target_is_directory=True)
        rn._prepared(out_dir, edge, "toluene", "phenol")

    def jobs_of_the_run(jobs, gpus, factor, log, out_dir=None):
        results = []
        for job in jobs:
            workflow.begin_leg(job.leg_dir, job)
            write_leg_result(job.leg_dir, rn._with_moves(-7.0 if job.leg == "complex" else 1.0,
                                                         rn._moves() if job.leg == "complex" else rn.NO_MOVES))
            results.append({"edge": job.edge, "leg": job.leg, "repeat": job.repeat})
        return results, _Monitor(), False

    # (what a run checks of prepared systems and their samples, for an edge of the tests: not the point here)
    monkeypatch.setattr("cufep.rbfe.prep.prepared_edge", lambda *args, **kwargs: None)
    for name in ("check_windows_of_the_solvent_leg", "check_pre_equilibrations", "check_legs_have_their_windows",
                 "check_legs_reuse"):
        monkeypatch.setattr(rbfe_run, name, lambda *args, **kwargs: None)
    monkeypatch.setattr("cufep.rbfe.prep.prepare_edge", lambda *args, **kwargs: {
        "legs": {leg: {"n_atoms_a": 100} for leg in ("complex", "solvent")}})
    monkeypatch.setattr(run_module, "execute_jobs", jobs_of_the_run)
    shown = {p: p.read_bytes() for p in elsewhere.rglob("*") if p.is_file()}
    with pytest.raises(WorkflowError, match="is a link"):
        rbfe_run._run(rcfg, out_dir, False, lambda line: None, planned=(rcfg, AutoReport(), _Protein()))
    assert {p: p.read_bytes() for p in elsewhere.rglob("*") if p.is_file()} == shown


def test_a_compound_whose_file_cannot_be_read_is_kept_before_the_set_looks_at_any_other(tmp_path, monkeypatch):
    """Review of f73730c (P1): the file of B could not be read, and the set was stopped (Ctrl-C) as it looked whether A
    was prepared already, before B was kept not run: a later analysis gave B's earlier result. B is kept as soon as the
    checks of the set have passed; C, whose file cannot be read either but which this set does not run, is not."""
    import test_benchmarks as tb

    from cufep.benchmarks import configs
    from cufep.workflow import units_not_run

    assert tb._subset_files(tmp_path).exit_code == 0
    out = (tmp_path / "out").resolve()
    first, second, third = [c["name"] for c in configs.read_index(out)["compounds"]][:3]
    for name in (second, third):
        (out / "configs" / f"{name}.yaml").unlink()

    def prepared_already(*args, **kwargs):
        raise KeyboardInterrupt()

    monkeypatch.setattr(configs, "prepared_already", prepared_already)
    monkeypatch.setattr(configs, "PREFETCH", job_doubles.prefetch_double)
    with pytest.raises(KeyboardInterrupt):
        configs.run_files(out, only=[first, second], log=lambda line: None)
    left = units_not_run(out)
    assert second in left and third not in left and first not in left


def test_an_interruption_as_a_compound_whose_run_ended_with_an_error_is_taken_out_keeps_its_full_run(tmp_path,
                                                                                                   monkeypatch):
    """Review of f73730c (P2): the first compound ran in full, an error came as its run finished (run_ended), and a
    Ctrl-C came as the set read its record to take it out (now as it writes it: it reads none since the review of
    098f16a): it stayed not run, and a later combination gave it no dG. The set takes it out all the same before the
    interruption goes on, as for a run that returned: -19.359."""
    from cufep import run as driver
    from cufep.benchmarks import configs
    from cufep.workflow import KCAL, units_not_run

    out, first, second = _set(tmp_path)
    record = out / "not_run.json"
    armed, injected = [], []
    real_write = workflow._write_json

    def write_json(path, data):
        if armed and not injected and str(path) == str(record):
            injected.append(str(path))
            raise KeyboardInterrupt()                   # Ctrl-C as the set writes its record (it reads none)
        return real_write(path, data)

    def ended_run(cfg, out_dir, reschedule, log, part_of_set=None, planned=None):
        if part_of_set == first:
            _legs_in_full(part_of_set, cfg, out_dir)
        return [{"ligand": part_of_set}]

    def failed_legs(summary):
        if summary[0]["ligand"] == first and not armed:
            armed.append(1)
            raise MemoryError("injected")               # as the run of the compound finishes
        return []

    monkeypatch.setattr(workflow, "_write_json", write_json)
    monkeypatch.setattr(configs, "PREFETCH", job_doubles.prefetch_double)
    monkeypatch.setattr(configs, "prepared_already", lambda *args, **kwargs: False)
    monkeypatch.setattr(configs, "RUN_COMPOUND", configs._run_compound)
    monkeypatch.setattr(driver, "_run", ended_run)
    monkeypatch.setattr(driver, "failed_legs", failed_legs)
    with pytest.raises(KeyboardInterrupt):
        configs.run_files(out, only=[first], log=lambda line: None)
    monkeypatch.setattr(workflow, "_write_json", real_write)
    assert armed and injected, "the faults were not injected"
    row = _later_row(out, first, second)
    assert first not in units_not_run(out)
    assert row.get("n_repeats") == 3 and row.get("dg_bind") == pytest.approx(-81.0 / KCAL, abs=1e-6)


def test_an_edge_left_out_is_not_held_to_a_run_of_another(tmp_path):
    """Review of f73730c (P2): a~b was left out (not_run.json) and its earlier complex result was damaged; a run of b~c
    alone was refused because of it, though a~b is not combined (a later analysis leaves it out). The legs of an edge
    left out that the run does not run are not held to it; without that record they are."""
    import test_rbfe_network as rn

    from cufep.rbfe.run import check_results_combined
    from cufep.workflow import WorkflowError

    run = tmp_path / "run"
    rn._run_directory(run, {"a~b": (-12.0, -10.5), "b~c": (-11.0, -10.0)})
    (run / "edges" / "a~b" / "repeat_0" / "complex" / "result.json").write_text("{damaged")
    workflow.record_units_not_run(run, [], {"a~b": "its file could not be read"})
    edges, selected = [("a", "b"), ("b", "c")], [("b", "c")]
    check_results_combined(run, edges, selected, None, 1, left_out=workflow.units_not_run(run))
    with pytest.raises(WorkflowError, match="cannot be read"):
        check_results_combined(run, edges, selected, None, 1, left_out={})


def test_a_ligand_result_of_an_earlier_version_is_combined_over_the_numbers_it_names(tmp_path, monkeypatch):
    """Review of f73730c (P2): a ligand result of an earlier version (no record of its repeats or legs) naming the
    repeats 0 and 1000 was combined over every number up to 1000. It is combined over the numbers it names."""
    from cufep.workflow import KCAL, stored_ligand_result

    lig = tmp_path / "lig"
    for r, dg_bind in ((0, -1.0), (1000, -13.0)):
        for leg, value in (("complex", -dg_bind * KCAL), ("solvent", 0.0)):
            (lig / f"repeat_{r}" / leg).mkdir(parents=True)
            write_leg_result(lig / f"repeat_{r}" / leg, _abfe_leg(value, leg))
    (lig / "result.json").write_text(json.dumps({"ligand": "lig", "units": "kcal/mol", "n_repeats": 2, "dg_bind": -7.0,
                                                 "repeats": [{"repeat": 0, "dg_bind": -1.0},
                                                             {"repeat": 1000, "dg_bind": -13.0}], "warnings": []}))
    looked = set()
    real = workflow.legs_with_a_result

    def legs_with_a_result(lig_dir, repeat):
        looked.add(int(repeat))
        return real(lig_dir, repeat)

    monkeypatch.setattr(workflow, "legs_with_a_result", legs_with_a_result)
    out = stored_ligand_result(lig, "lig")
    assert looked == {0, 1000}
    assert out["n_repeats"] == 2 and out["dg_bind"] == pytest.approx(-7.0) and out["repeats_planned"] == 2


# ======== the review of 97b74b9: what a stop hands over is not read again ========
@pytest.mark.parametrize("gpus", [[None], [0]])
def test_what_the_scheduler_decided_goes_with_an_interrupt(tmp_path, monkeypatch, gpus):
    """Review of 97b74b9 (item 34): Ctrl-C as the second job of a batch began (on the CPU, and in a job process): what
    the scheduler had decided of the first (it ended well) did not go with the interrupt, and the run read that leg
    again. It goes with the KeyboardInterrupt (``settled``), as with the record at the root; the job that was to begin
    is not in it."""
    out = tmp_path / "run"
    jobs = [LegJob(ligand=name, leg="solvent", repeat=0, lig_dir=str(out / name), devices=[], config={},
                   production_ns=1.0) for name in ("fault-0", "other-0")]
    real_begin = workflow.begin_leg

    def begin(leg_dir, job=None, start_id=None):
        if job is not None and job.ligand == "other-0":
            raise KeyboardInterrupt()
        return real_begin(leg_dir, job, start_id)

    for module in (workflow, scheduler):                # (the start on the CPU, run_safely; that of a job process)
        monkeypatch.setattr(module, "begin_leg", begin)
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.safely_faulting)
    monkeypatch.setattr(LegJob, "runner", lambda self: job_doubles.safely_faulting)
    with pytest.raises(KeyboardInterrupt) as raised:
        scheduler.run_jobs(jobs, gpus, log=lambda line: None, mps=False, max_running=1)
    settled = raised.value.settled
    assert [job.ligand for job, _result in settled] == ["fault-0"]
    assert "error" not in settled[0][1]


@pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")
@pytest.mark.parametrize("count", [1, 12])
def test_a_leg_that_ended_well_before_an_interrupt_is_not_read_again(tmp_path, monkeypatch, ligands,  # noqa: F811
                                                                    count):
    """Review of 97b74b9 (item 34), `cufep run` on the CPU: Ctrl-C as the second leg of a ligand ran; the first had
    ended well in this run. The run read it again as it stopped, and reads that failed (``count`` times) set its
    result aside: the leg was lost. What the scheduler decided goes with the interrupt and is not read again."""
    import cufep.run as driver_module

    real_run_jobs = driver_module.run_jobs
    driver, cfg, out, a = _a_run_of_some_legs(tmp_path, monkeypatch, ligands, 1)
    monkeypatch.setattr(driver, "run_jobs", real_run_jobs)
    ran, stopped, hits = [], [], []

    def run(job):
        if ran:
            stopped.append(1)
            raise KeyboardInterrupt()
        result = {"leg": job.leg, "delta_g_decouple": 0.0, "delta_g_mbar_error": 0.1, **job.identity()}
        write_leg_result(job.leg_dir, result)
        ran.append(Path(job.leg_dir))
        return result

    original = Path.read_text

    def read_text(path, *args, **kwargs):
        if stopped and ran and path == ran[0] / "result.json" and len(hits) < count:
            hits.append(1)
            raise OSError(errno.EIO, "Input/output error (injected)", str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(workflow, "run_leg", run)
    with monkeypatch.context() as m:
        m.setattr(Path, "read_text", read_text)
        with pytest.raises(KeyboardInterrupt):
            driver._run(cfg, out, False, lambda line: None)
    assert ran and stopped
    assert leg_state(ran[0])[0] == "finished", (count, len(hits), sorted(p.name for p in ran[0].iterdir()))


def test_an_archive_never_takes_the_files_of_a_later_run_for_its_own(tmp_path, monkeypatch):
    """Review of 97b74b9 (item 31): the set-aside of a leg (archive_leg, --reschedule) was interrupted at its last step,
    its files in .previous_1.partial; a run that went on (here past the checks of a run) made the three files again,
    and the next set-aside replaced the windows and start configurations of the archive with the new ones and left its
    samples behind (ENOTEMPTY). Nothing is moved: both generations stay as they are."""
    leg_dir = tmp_path / "lig" / "repeat_0" / "solvent"
    names = ("schedule.yaml", "start_configs.npz", "hrex/samples.h5")

    def populate(text):
        (leg_dir / "hrex").mkdir(parents=True)
        for name in names:
            (leg_dir / name).write_text(text)

    populate("original")
    stage = leg_dir / ".previous_1.partial"
    rename = Path.rename

    def fail(path, dest):
        if path == stage:
            raise OSError(errno.EIO, "Input/output error (injected)", str(path))
        return rename(path, dest)

    with monkeypatch.context() as m:
        m.setattr(Path, "rename", fail)
        with pytest.raises(OSError):
            workflow.archive_leg(leg_dir)
    populate("next")
    with pytest.raises(workflow.WorkflowError, match="nothing was moved"):
        workflow.archive_leg(leg_dir)
    assert [(stage / name).read_text() for name in names] == ["original"] * 3
    assert [(leg_dir / name).read_text() for name in names] == ["next"] * 3
    assert not (leg_dir / "previous_1").exists()


# ======== the review of 098f16a ========
@pytest.mark.parametrize("read", ["as written", "an empty copy", "an earlier copy"])
def test_the_release_writes_the_record_the_run_knows_whatever_a_read_gives(tmp_path, monkeypatch, read):
    """Review of 098f16a (item 9): A ran while B was left out before; as A was released, a read of the record gave an
    earlier copy ({} or {A}). The release wrote nothing (the copy said no change) and A stayed out, or it wrote {} and
    the exclusion of B was lost. The release is made from the record the run read under its lock and what it did, and
    written whole: B stays, A leaves, whatever a read would give."""
    from cufep.workflow import NOT_RUN_FILE, RUN_NOT_ENDED, NotRunRecord, keep_record_of_units, units_not_run

    base = NotRunRecord({"B": "earlier"})
    ahead = base.ahead([("A", 0, "complex"), ("A", 0, "solvent")])
    ahead.write(tmp_path)
    assert units_not_run(tmp_path) == {"A": RUN_NOT_ENDED, "B": "earlier"}
    real_read = pathlib.Path.read_text

    def stale(self, *args, **kwargs):
        if self.name == NOT_RUN_FILE and read != "as written":
            return json.dumps({"units": {} if read == "an empty copy" else {"A": "before"}})
        return real_read(self, *args, **kwargs)

    batch = ([SimpleNamespace(name="A", repeat=0, leg=leg, start_id="s") for leg in ("complex", "solvent")],
             [{"ligand": "A"}, {"ligand": "A"}])
    with monkeypatch.context() as m:
        m.setattr(pathlib.Path, "read_text", stale)
        kept = keep_record_of_units(tmp_path, base.after([("A", 0, "complex"), ("A", 0, "solvent")], [batch]))
    assert kept.units == {"B": "earlier"} and units_not_run(tmp_path) == {"B": "earlier"}


@pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")
@pytest.mark.parametrize("record", ["the legs it did not settle", "as a whole"])
def test_a_run_killed_after_one_leg_is_recovered_by_a_run_of_that_leg(tmp_path, monkeypatch, record):
    """Review of 098f16a (item 5, partial): a run of the solvent leg of a~b was killed (no handler runs: SIGKILL) after
    the leg had written its result; its record kept a~b not run. A run of that same leg did not bring a~b back: its
    complex leg, which the killed run never touched, was kept out. The record holds the legs a stopped run did not
    settle, and a run that settles them takes the edge out, its complex leg kept as it is: the ddG of a~b is that of
    its legs again. An edge left out as a whole (a reason of its own) keeps its other legs out, as before."""
    from test_recovery_review_5c7d93b import _two_edges

    from cufep.workflow import RUN_NOT_ENDED, units_not_run

    net, cfg, done = _two_edges(tmp_path, monkeypatch)
    net.run_rbfe(cfg, log=lambda line: None, experiment={})
    before = {e["edge"]: e.get("ddg") for e in net.analyse_directory(tmp_path)["edges"]}
    assert before["a~b"] is not None
    # what the killed run left: its record, written ahead of its first job, and the result of its solvent leg
    legs = {"legs": {"a~b": [[0, "solvent"]]}} if record == "the legs it did not settle" else {}
    (tmp_path / "not_run.json").write_text(json.dumps({"units": {"a~b": RUN_NOT_ENDED}, **legs}))
    net.run_rbfe(cfg, log=lambda line: None, experiment={}, only_edges=["a~b"], only_legs=["solvent"])
    after = {e["edge"]: e.get("ddg") for e in net.analyse_directory(tmp_path)["edges"]}
    assert "a~b" not in units_not_run(tmp_path)
    if record == "the legs it did not settle":
        assert after["a~b"] == pytest.approx(before["a~b"]), after
    else:
        assert after["a~b"] is None, after


def test_a_run_of_its_own_ends_on_sigterm_as_on_ctrl_c_and_puts_the_handlers_back():
    """Reviews of 97b74b9 and 098f16a (items 35-36, 5): SIGTERM and SIGHUP end a run of its own as Ctrl-C does
    (SystemExit 128 + the signal), so that what it leaves is settled as at every stop; the handlers before are put back
    as it ends."""
    from cufep.workflow import EndsOnASignal

    before = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGHUP)}
    with pytest.raises(SystemExit) as stopped, EndsOnASignal():
        signal.raise_signal(signal.SIGTERM)
    assert stopped.value.code == 128 + signal.SIGTERM
    assert {sig: signal.getsignal(sig) for sig in before} == before
