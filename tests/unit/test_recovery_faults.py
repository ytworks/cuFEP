"""The recovery of the records of a leg under one fault each (an independent review of 180eaec, and the review of the
owner of 180eaec): each test injects one failed read, look, stat, unlink or write and checks the outcome."""
import errno
import json
import pathlib

import job_doubles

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


# ---- invariant 1: begin_leg's look for result.json fails once (FileNotFoundError), the process is killed --------
def test_old_result_taken_as_finished_after_one_failed_look_in_begin_leg(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.ends_or_waits)
    jobs = [_job(tmp_path, "dies-a")]
    leg = jobs[0].leg_dir
    leg.mkdir(parents=True)
    write_leg_result(leg, {"ligand": "dies-a", "leg": "solvent", "repeat": 0, "OLD": True, "delta_g": -99.0})
    real_stat = pathlib.Path.stat
    failed = []

    def stat(self, *args, **kwargs):
        if self.name == "result.json" and str(self).startswith(str(leg)) and not failed:
            failed.append(str(self))
            raise FileNotFoundError(errno.ENOENT, "injected: not seen for a moment", str(self))
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "stat", stat)
    monkeypatch.setattr(workflow.time, "sleep", lambda s: None)
    results = scheduler.run_jobs(jobs, [0], log=lambda m: None, mps=False)
    monkeypatch.setattr(pathlib.Path, "stat", real_stat)
    print("\nINJECTED:", failed)
    print("RESULT OF THE RUN:", results[0])
    print("LEG_STATE AFTERWARDS:", leg_state(leg))
    print("FILES:", sorted(p.name for p in leg.iterdir()))
    assert "error" in results[0], "a leg whose process was killed was taken as finished with its OLD result"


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


# ---- invariant 3: one stat (exists) of started.json fails with EIO at the end of a killed job --------------------
def test_one_failed_exists_stops_the_other_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.ends_or_waits)
    monkeypatch.setattr(scheduler, "STOP_GRACE_SECONDS", 5.0)
    jobs = [_job(tmp_path, "dies-a"), _job(tmp_path, "waits-dies-a")]
    target = jobs[0].leg_dir / workflow.STARTED_FILE
    real_exists = pathlib.Path.exists
    failed = []

    def exists(self, *args, **kwargs):
        if str(self) == str(target) and not failed:
            failed.append(str(self))
            raise OSError(errno.EIO, "Input/output error (injected)", str(self))
        return real_exists(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "exists", exists)
    lines = []
    outcome = None
    try:
        results = scheduler.run_jobs(jobs, [0, 1], log=lines.append, mps=False)
        outcome = results
    except BaseException as exc:  # noqa: BLE001
        outcome = f"run_jobs raised {type(exc).__name__}: {exc}"
    monkeypatch.setattr(pathlib.Path, "exists", real_exists)
    other = jobs[1].leg_dir
    print("\nINJECTED:", failed)
    print("OUTCOME:", outcome)
    print("OTHER JOB error.json:", (other / "error.json").read_text() if (other / "error.json").exists() else None)
    print("OTHER JOB result.json:", (other / "result.json").read_text() if (other / "result.json").exists() else None)
    print("LOG:", lines[-4:])
    assert not isinstance(outcome, str), "one failed stat of one job's record stopped every other job"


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
    print("\nINJECTED:", (leg / "injected_unlink").read_text() if (leg / "injected_unlink").exists() else None)
    print("RESULT:", {k: v for k, v in results[0].items() if k != "traceback"})
    print("STARTS:", (leg / "starts").read_text())
    print("ERROR.JSON:", json.loads((leg / "error.json").read_text()) if (leg / "error.json").exists() else None)
    print("LOG:", [line for line in lines if "fault-1" in line])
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
        monkeypatch.setattr(pathlib.Path, "unlink", unlink)
        raise ValueError("a mistake")

    out = run_safely(job, run)
    monkeypatch.setattr(pathlib.Path, "unlink", real_unlink)
    print("\nRETURNED:", {k: v for k, v in out.items() if k != "traceback"})
    print("FILES:", sorted(p.name for p in job.leg_dir.iterdir()),
          "record:", workflow.failure_record(job.leg_dir).exists())
    print("LEG_STATE:", leg_state(job.leg_dir))
    assert (job.leg_dir / "error.json").exists() or workflow.failure_record(job.leg_dir).exists()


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
