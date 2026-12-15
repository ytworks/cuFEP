"""The scheduler of the GPUs: which devices a run has, how many jobs share them, and that a run that
fails or is interrupted stops every process it started before it gives up its output directory
(review of PR 1 on a3462a5)."""
import json
import os
import random
import signal
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from cufep import scheduler
from cufep.scheduler import Demand, VisibleGpu, allocate, check_gpus, detect_gpus, use_pci_bus_order, visible_gpus
from cufep.workflow import LegJob

FOUR = [(0, "GPU-aaaa-0", 0.0), (1, "GPU-bbbb-1", 0.0), (2, "GPU-cccc-2", 0.0), (3, "GPU-dddd-3", 0.0)]


# ---- which GPUs a process has -----------------------------------------------------------------------------

def test_cuda_visible_devices_is_read_as_cuda_reads_it():
    """Review of PR 1 (P1): with CUDA_VISIBLE_DEVICES=2 on four GPUs only CUDA device 0 exists, and it is the GPU
    nvidia-smi calls 2; nvidia-smi's numbers were used as CUDA's."""
    assert visible_gpus(FOUR, {}) == [VisibleGpu(k, k, FOUR[k][1]) for k in range(4)]
    assert [(g.logical, g.physical) for g in visible_gpus(FOUR, {"CUDA_VISIBLE_DEVICES": "2"})] == [(0, 2)]
    assert [(g.logical, g.physical) for g in visible_gpus(FOUR, {"CUDA_VISIBLE_DEVICES": "3,1"})] == [(0, 3), (1, 1)]
    assert [(g.logical, g.physical) for g in visible_gpus(FOUR, {"CUDA_VISIBLE_DEVICES": "GPU-cccc"})] == [(0, 2)]
    assert (
        visible_gpus(FOUR, {"CUDA_VISIBLE_DEVICES": "-1"}) == []
        and visible_gpus(FOUR, {"CUDA_VISIBLE_DEVICES": ""}) == []
    )
    # CUDA stops at the first entry that is not a GPU, and at a repeated one
    assert [g.physical for g in visible_gpus(FOUR, {"CUDA_VISIBLE_DEVICES": "1,7,3"})] == [1]
    assert [g.physical for g in visible_gpus(FOUR, {"CUDA_VISIBLE_DEVICES": "1,1,3"})] == [1]
    with pytest.raises(ValueError, match="MIG"):
        visible_gpus(FOUR, {"CUDA_VISIBLE_DEVICES": "MIG-1234"})


def test_detected_gpus_are_cuda_device_numbers_and_their_load_is_their_own(monkeypatch):
    rows = [(0, "GPU-a", 95.0), (1, "GPU-b", 0.0), (2, "GPU-c", 97.0), (3, "GPU-d", 0.0)]
    monkeypatch.setattr(scheduler, "query_gpus", lambda: rows)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    assert detect_gpus() == [0]                       # the only device, though busy: shared rather than refused
    assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3,0")
    assert detect_gpus() == [1]                       # nvidia-smi's 3 is CUDA's 1, the one that is free
    with pytest.raises(ValueError, match=r"resources.gpus: \[3\] are no CUDA devices of this process, which has 3"):
        check_gpus([0, 3])
    check_gpus([0, 1, 2])
    monitor = scheduler.GpuMonitor([0, 1], interval=0.01).start()
    time.sleep(0.2)
    monitor.stop()
    assert monitor.samples and all(row == {0: 97.0, 1: 0.0} for _, row in monitor.samples)


def test_cuda_numbers_the_gpus_as_nvidia_smi_does():
    env = {}
    use_pci_bus_order(env)
    assert env == {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    with pytest.raises(ValueError, match="CUDA_DEVICE_ORDER=FASTEST_FIRST"):
        use_pci_bus_order({"CUDA_DEVICE_ORDER": "FASTEST_FIRST"})


# ---- how many jobs share the GPUs --------------------------------------------------------------------------

def _loads(plan, demands, gpus):
    load = {g: 0.0 for g in gpus}
    for d in demands:
        for g in plan[d.job]:
            load[g] += 1.0 / d.factor
    return load


def test_without_mps_one_gpu_takes_one_job_at_a_time():
    """Review of PR 1 (P2): on one GPU without MPS the complex and the solvent leg were started together and both
    put a Context on it."""
    running = [Demand(job=0, phase="serial", factor=1, devices=[0])]
    assert allocate([0], running + [Demand(job=1, factor=1)], strict=True) is None
    sampling = [Demand(job=0, phase="sampling", factor=1, max_workers=14, work=1.0, devices=[0])]
    assert allocate([0], sampling + [Demand(job=1, factor=1)], strict=True) is None
    assert allocate([0, 1], running + [Demand(job=1, factor=1)], strict=True) == {0: [0], 1: [1]}


@pytest.mark.parametrize("seed", range(200))
def test_no_gpu_is_ever_given_more_than_it_takes(seed):
    """Jobs start only when the strict allocation has room for their first worker; whatever they then do (plain MD,
    sampling with any number of replicas, any remaining work), no GPU carries more than its capacity."""
    rng = random.Random(seed)
    gpus = list(range(rng.randint(1, 4)))
    mps = rng.random() < 0.7
    running: list[Demand] = []
    for job in range(rng.randint(1, 10)):
        factor = rng.choice([2, 4, 8, 16]) if mps else 1
        candidate = Demand(job=job, phase="serial", factor=factor)
        plan = allocate(gpus, running + [candidate], strict=True)
        if plan is None:
            continue                                  # the scheduler lets it wait
        candidate.devices = plan[job]
        running.append(candidate)
        plan = allocate(gpus, running)                # the scheduler rebalances as soon as a job has started
        assert max(_loads(plan, running, gpus).values()) <= 1.0 + 1e-9, (seed, plan)
        for d in running:
            d.devices = plan[d.job]
        for _ in range(3):                            # jobs move between plain MD and sampling, work goes down
            for d in running:
                if rng.random() < 0.5:
                    d.phase = "sampling"
                    d.max_workers = rng.randint(2, 40)
                elif d.phase == "sampling":
                    d.phase, d.max_workers, d.devices = "serial", 1, d.devices[:1]
                d.work = rng.uniform(0.001, 5.0)
            plan = allocate(gpus, running)
            loads = _loads(plan, running, gpus)
            assert max(loads.values()) <= 1.0 + 1e-9, (seed, plan)
            assert all(1 <= len(plan[d.job]) <= d.max_workers for d in running)
            for d in running:
                d.devices = plan[d.job]


# ---- a run that fails stops everything it started --------------------------------------------------------

import subprocess  # noqa: E402
import sys  # noqa: E402

import job_doubles  # noqa: E402

TESTS = Path(__file__).parent


def _jobs(tmp_path, names):
    return [LegJob(ligand=name, leg="solvent", repeat=0, lig_dir=str(tmp_path / name), devices=[], config={},
                   production_ns=1.0) for name in names]


def _gone(pid: int) -> bool:
    """The process has ended: it does not exist, or it is a zombie that nobody has reaped yet (a job whose
    scheduler was killed belongs to pid 1, which in a test container does not reap)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] == "Z"
    except OSError:
        return True


def _wait_for(condition, timeout=60.0):
    end = time.time() + timeout
    while time.time() < end:
        if condition():
            return True
        time.sleep(0.05)
    return False


@pytest.mark.parametrize("name", ["polite", "stubborn"])
def test_a_scheduler_that_fails_stops_its_jobs_before_it_returns(tmp_path, monkeypatch, name):
    """Review of PR 1 (P1): an exception in the scheduler right after a job had started released the lock of the
    output directory while the job went on writing there. The exception is one of the scheduler itself, as the GPUs
    are given out after the start (a line of its log never raises since the review of 499b243)."""
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.heartbeat_job)
    monkeypatch.setattr(scheduler, "STOP_GRACE_SECONDS", 2.0)
    jobs = _jobs(tmp_path, [name])
    real_allocate = scheduler.allocate
    calls = []

    def allocate(gpus, demands, strict=False):
        if not strict and not calls:            # the GPUs given out again right after the job started
            calls.append(1)
            assert _wait_for(lambda: (jobs[0].leg_dir / "heartbeat").exists())
            raise OSError("the GPUs cannot be given out")
        return real_allocate(gpus, demands, strict=strict)

    monkeypatch.setattr(scheduler, "allocate", allocate)
    with pytest.raises(OSError, match="the GPUs cannot be given out"):
        scheduler.run_jobs(jobs, [0], log=lambda message: None, mps=False)
    leg = jobs[0].leg_dir
    assert _gone(int((leg / "pid").read_text()))       # gone, not only asked to go
    beat = (leg / "heartbeat").read_text()
    time.sleep(0.5)
    assert (leg / "heartbeat").read_text() == beat     # nothing writes there any more
    assert "the job process ended without a result" in json.loads((leg / "error.json").read_text())["error"]


def test_jobs_wait_for_room_on_a_single_gpu_without_mps(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.heartbeat_job)
    jobs = _jobs(tmp_path, ["short-0.6", "short-0.7"])
    scheduler.run_jobs(jobs, [0], log=lambda m: None, mps=False)
    spans = [(float((j.leg_dir / "began").read_text()), float((j.leg_dir / "ended").read_text())) for j in jobs]
    assert spans[1][0] >= spans[0][1]                  # the second began after the first had ended


def test_a_leg_whose_process_cannot_use_the_gpu_again_is_started_again_in_a_new_process(tmp_path, monkeypatch):
    """Review of b5f706b (P1): a process that met the fault of a kernel of the plugin (719) cannot use CUDA again,
    and a leg process that held a Context on the device the MPS server was clearing kept the server waiting. Such a
    leg is started again in a new process, three times in all at most, and goes on from what it stored; its notes
    say so. Review of 8309f92: the new process does not set the windows of the first start aside again
    (``--reschedule`` holds for the first start), and work that failed on as many new workers as it may be given is
    not started again (five attempts times three starts). A leg that failed otherwise is not started again."""
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.faulting_job)
    jobs = _jobs(tmp_path, ["fault-2", "fault-9", "given-up", "other-error"])
    jobs[0].reschedule = True
    lines = []
    results = scheduler.run_jobs(jobs, [0], log=lines.append, mps=False)
    starts = {job.ligand: int((job.leg_dir / "starts").read_text()) for job in jobs}
    assert starts == {"fault-2": 3, "fault-9": scheduler.JOB_ATTEMPTS, "given-up": 1, "other-error": 1}
    assert (jobs[0].leg_dir / "reschedule").read_text().split() == ["True", "False", "False"]
    by = {job.ligand: result for job, result in zip(jobs, results)}
    assert "error" not in by["fault-2"] and len(by["fault-2"]["recoveries"]) == 2
    assert "start 2 of at most 3" in by["fault-2"]["recoveries"][0]
    assert "CUDA_ERROR_LAUNCH_FAILED" in by["fault-9"]["error"] and "a mistake of cuFEP" in by["other-error"]["error"]
    assert "CUDA_ERROR_LAUNCH_FAILED" in by["given-up"]["error"]
    # a leg not started again says so for good, also to a leg that waits for it (review of a0b838d)
    ended = {job.ligand: json.loads((job.leg_dir / "error.json").read_text()) for job in jobs[1:]}
    assert ended["fault-9"]["new_process"] is False
    # the reason is decided by the leg as it writes its error (review of 2f195c1, P3: a leg at its last start was
    # recorded as one whose error does not call for a new process)
    assert ended["fault-9"]["not_started_again"] == "no start of the leg is left"
    assert all(ended[name]["new_process"] is False for name in ("given-up", "other-error"))
    assert all(ended[name]["not_started_again"] == "its error does not call for a new process"
               for name in ("given-up", "other-error"))
    assert sum("was started again in a new process" in line for line in lines) == 4


def test_a_record_that_cannot_be_written_again_stops_no_other_leg(tmp_path, monkeypatch):
    """Review of 2f195c1 (P1): the record of a leg not started again was written again by the scheduler; a write of
    it that failed (an I/O error) reached the scheduler, which stopped every job of the run (exit code 143), and a
    second read that failed replaced the error and its traceback with 'could not be read (None)'. The scheduler uses
    the record it read, writes it again only where it said the leg would start again, and a write that fails is
    logged: the other legs end as they would."""
    from cufep import workflow

    real = workflow._write_json

    def write(path, data):
        if Path(path).name == "error.json" and data.get("not_started_again") == "no start of the leg is left" \
                and "late-" in str(path):
            raise OSError(5, "Input/output error (injected)")
        return real(path, data)

    monkeypatch.setattr(workflow, "_write_json", write)
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.faulting_job)
    # the job processes are spawned and have JOB_ATTEMPTS = 3: the record of the leg says it starts again, and the
    # scheduler, here with one start, does not start it again; it writes the record for good, and that write fails
    monkeypatch.setattr(scheduler, "JOB_ATTEMPTS", 1)
    jobs = _jobs(tmp_path, ["late-fault-9", "fault-0"])
    lines = []
    results = scheduler.run_jobs(jobs, [0], log=lines.append, mps=False)
    by = {job.ligand: result for job, result in zip(jobs, results)}
    assert "error" not in by["fault-0"]                                     # the other leg ended as it would
    assert "CUDA_ERROR_LAUNCH_FAILED" in by["late-fault-9"]["error"]        # and this one failed, once
    assert int((jobs[0].leg_dir / "starts").read_text()) == 1
    on_disk = json.loads((jobs[0].leg_dir / "error.json").read_text())
    assert "CUDA_ERROR_LAUNCH_FAILED" in on_disk["error"]                   # the error as the leg wrote it
    # where the write works: the record read is written with the decision, its error and traceback as they were;
    # a record that says false already is not written
    monkeypatch.setattr(workflow, "_write_json", real)
    read = dict(on_disk, traceback="Traceback (most recent call last): ...")
    workflow.error_for_good(jobs[0], read, "no start of the leg is left", lines.append)
    again = json.loads((jobs[0].leg_dir / "error.json").read_text())
    assert again == dict(read, new_process=False, not_started_again="no start of the leg is left")
    workflow.error_for_good(jobs[0], dict(again, error="another text"), "no start of the leg is left")
    assert json.loads((jobs[0].leg_dir / "error.json").read_text()) == again
    assert any("could not be written again" in line for line in lines)




@pytest.mark.parametrize("gpus", [[0, 1], [0]], ids=["while it waits", "started after the end"])
def test_a_leg_that_waits_is_told_the_end_of_a_leg_whose_error_could_not_be_written(tmp_path, monkeypatch, gpus):
    """Review of 16f5af5 (P1): the solvent leg of an edge ended without a record and the scheduler could not write
    its error; the complex leg, which waits for the windows of that leg and reads its files, waited for ever (180
    looks). A write is tried three times, and the scheduler tells the end of a leg it does not start again to every
    job that runs and that starts later; a leg that waits for one that goes on is not told anything."""
    from cufep import workflow

    real, real_if_absent = workflow._write_json, workflow._write_json_if_absent

    def failing(write):
        def written(path, data):
            # (the error and its copies outside the leg: none can be written; reviews of 180eaec and 4b61933)
            if "/dies/" in str(path) and Path(path).name in ("error.json", "solvent.excluded.json",
                                                             "repeat_0.solvent.excluded.json"):
                raise OSError(5, "Input/output error (injected)")
            return write(path, data)
        return written

    # every way the scheduler writes the error of a leg (written only where there is none since 32bf6ba)
    monkeypatch.setattr(workflow, "_write_json", failing(real))
    monkeypatch.setattr(workflow, "_write_json_if_absent", failing(real_if_absent))
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.ends_or_waits)
    jobs = _jobs(tmp_path, ["dies", "waits-dies"])
    lines = []
    results = scheduler.run_jobs(jobs, gpus, log=lines.append, mps=False)
    assert "error" in results[0] and results[0].get("not_written") and not (jobs[0].leg_dir / "error.json").exists()
    assert "error" not in results[1] and "ended without a result (exit code 3)" in results[1]["told"]
    assert any("its error could not be written" in line for line in lines)      # (each write tried three times)


def test_the_scheduler_sends_no_job_the_ends_of_other_legs_unasked(tmp_path, monkeypatch):
    """Review of 00ed004 (P1): the end of every leg not started again was sent to every job that ran and to every job
    started later; a job that does not read its pipe (serial work) filled it, and the scheduler waited on a send (the
    94th of 200 ends), so no job got GPUs or ended. Only a leg that asks for one it waits for is answered."""
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.ends_or_waits)
    jobs = _jobs(tmp_path, ["listens-4", "dies-1", "dies-2", "dies-3", "dies-4"])
    results = scheduler.run_jobs(jobs, [0, 1], log=lambda line: None, mps=False)
    assert results[0]["received"] == 0 and all("error" in r for r in results[1:])


def test_a_start_record_that_cannot_be_written_ends_that_leg_alone(tmp_path, monkeypatch):
    """Review of 00ed004 (P1): one write of the record of the start of a leg that failed (an I/O error) stopped every
    job of the run, a leg that ran well among them (exit code 143). The write is tried three times; a leg whose
    record cannot be written is not started and fails, and the others go on."""
    from cufep import workflow

    real = workflow._write_json
    failures = {"once-fault-0": 1, "never-fault-0": 99}

    def write(path, data):
        name = Path(path).parents[2].name if len(Path(path).parents) > 2 else ""
        if Path(path).name == workflow.STARTED_FILE and failures.get(name, 0) > 0:
            failures[name] -= 1
            raise OSError(5, "Input/output error (injected)")
        return real(path, data)

    monkeypatch.setattr(workflow, "_write_json", write)
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.faulting_job)
    jobs = _jobs(tmp_path, ["fault-0", "once-fault-0", "never-fault-0"])
    results = scheduler.run_jobs(jobs, [0, 1], log=lambda line: None, mps=False)
    assert "error" not in results[0] and "error" not in results[1]
    assert "the start of this leg could not be recorded" in results[2]["error"]
    assert not (jobs[2].leg_dir / "starts").exists()                          # never started


def test_a_write_of_an_error_that_fails_once_is_tried_again(tmp_path, monkeypatch):
    """Review of 16f5af5 (P1): one I/O error in the first write of the error of a leg whose process ended without a
    record left no record at all."""
    from cufep import workflow

    real = workflow._write_json_if_absent           # how the scheduler writes the error of a leg that left none
    failures = {"left": 1}
    monkeypatch.setattr(workflow.time, "sleep", lambda seconds: None)

    def write(path, data):
        if Path(path).name == "error.json" and failures["left"] > 0:
            failures["left"] -= 1
            raise OSError(5, "Input/output error (injected)")
        return real(path, data)

    monkeypatch.setattr(workflow, "_write_json_if_absent", write)
    job = LegJob(ligand="lig", leg="solvent", repeat=0, lig_dir=str(tmp_path / "lig"), devices=[], config={},
                 production_ns=1.0)
    job.leg_dir.mkdir(parents=True)
    err = workflow.record_ended_job(job, -9, lambda line: None)
    assert failures["left"] == 0                                   # the first write failed
    assert "not_written" not in err and json.loads((job.leg_dir / "error.json").read_text())["error"] == err["error"]


def test_a_read_that_fails_once_changes_neither_a_start_nor_a_result(tmp_path, monkeypatch):
    """Review of 16f5af5 (P2): the first read of the error of a leg that was to start again in a new process failed
    once, and it was not started again; and a read of the files of every leg at the end that failed turned a leg
    that had its result into a failure. An error that cannot be read is read again, and the scheduler returns what
    it decided of each leg."""
    from cufep import workflow

    real = workflow._look_at
    failures = {"left": 1}

    def look_at(path):
        if path.name == "error.json" and failures["left"] > 0:
            failures["left"] -= 1
            return "unreadable", None                       # as a read that failed with an OSError
        return real(path)

    monkeypatch.setattr(workflow, "_look_at", look_at)
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.faulting_job)
    monkeypatch.setattr(scheduler, "read_result", lambda job: {"error": "the files could not be read (injected)"})
    jobs = _jobs(tmp_path, ["fault-1"])
    results = scheduler.run_jobs(jobs, [0], log=lambda line: None, mps=False)
    assert int((jobs[0].leg_dir / "starts").read_text()) == 2                 # started again once
    assert "error" not in results[0] and len(results[0]["recoveries"]) == 1    # the result as it was decided


def test_whether_a_leg_starts_again_is_decided_from_its_exception_and_recorded_with_its_error(tmp_path):
    """Review of ed26a1b: whether a leg starts again in a new process was read from the text of its error, and an
    error raised from the fault of a kernel that did not name it in its own text (``ValueError("MD failed") from
    RuntimeError("... CUDA_ERROR_LAUNCH_FAILED (719)")``) did not start it again. The leg decides it from the
    exception and what it was raised from, and records it with its error (``new_process``)."""
    from cufep.backends.base import GIVEN_UP
    from cufep.sampling.hrex import WorkerError
    from cufep.workflow import write_leg_error

    try:
        try:
            raise RuntimeError("Error invoking kernel: CUDA_ERROR_LAUNCH_FAILED (719)")
        except RuntimeError as inner:
            raise ValueError("MD failed") from inner
    except ValueError as exc:
        outer = exc
    leg = tmp_path / "ejm_31" / "repeat_0" / "complex"
    # a leg the scheduler runs (its control) with starts left: started again; the same alone (no scheduler) is not
    job = types.SimpleNamespace(control=object(), inline=False, recoveries=[],
                                identity=lambda: {"ligand": "ejm_31", "leg": "complex", "repeat": 0})
    err = write_leg_error(leg, f"{type(outer).__name__}: {outer}", job, exc=outer)
    assert err["new_process"] is True and scheduler.starts_again(err)
    assert json.loads((leg / "error.json").read_text())["new_process"] is True
    assert not scheduler.starts_again({"error": "ValueError: MD failed"})       # its text alone does not say so
    given_up = WorkerError(f"worker 3 failed 5 times ({GIVEN_UP}): Error invoking kernel: CUDA_ERROR_LAUNCH_FAILED")
    assert write_leg_error(leg, str(given_up), job, exc=given_up)["new_process"] is False
    refused = WorkerError("worker 4 failed to start: CUDA_ERROR_MPS_SERVER_NOT_READY (807)")
    assert write_leg_error(leg, str(refused), job, exc=refused)["new_process"] is True
    assert write_leg_error(leg, str(refused), exc=refused)["new_process"] is False          # no scheduler


def _start_run(out, names):
    """A run of heartbeat jobs in a process of its own, leader of its own process group, as at a terminal."""
    code = (f"import sys; sys.path.insert(0, {str(TESTS)!r}); import job_doubles; "
            f"job_doubles.scheduler_main({str(out)!r}, {list(names)!r})")
    proc = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    legs = [out / name / "repeat_0" / "solvent" for name in names]
    assert _wait_for(lambda: all((leg / "heartbeat").exists() for leg in legs)), "the jobs did not start"
    return proc, legs


def _lock_is_free(out) -> bool:
    import fcntl

    with open(out / ".cufep.lock", "a") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        fcntl.flock(fh, fcntl.LOCK_UN)
        return True


@pytest.mark.parametrize("how", ["SIGTERM to the run", "SIGHUP to its process group"])
def test_a_run_ended_by_a_signal_stops_its_jobs_before_its_lock_goes(tmp_path, how):
    """Review of PR 1 (P1): the jobs run in process groups of their own; a SIGTERM (kill, GNU timeout) or a hangup
    ended the run without stopping them, its lock went, and the jobs went on writing (heartbeat 11 -> 17 lines in
    3 s)."""

    out = tmp_path / "out"
    proc, legs = _start_run(out, ["slow-1", "polite"])
    if how.startswith("SIGTERM"):
        proc.send_signal(signal.SIGTERM)
    else:
        os.killpg(proc.pid, signal.SIGHUP)
    assert proc.wait(timeout=60) != 0
    for leg in legs:
        assert _gone(int((leg / "pid").read_text()))
        beat = (leg / "heartbeat").read_text()
        time.sleep(0.3)
        assert (leg / "heartbeat").read_text() == beat
    assert (legs[0] / "stopped").exists()               # the slow one was let finish its stop
    lines = (out / "scheduler.log").read_text().splitlines()
    assert lines[-1] == "released" and sum(" stopped (exit code" in line for line in lines) == 2
    assert _lock_is_free(out)


@pytest.mark.skipif(sys.platform != "linux", reason="the signal at the end of the parent (PR_SET_PDEATHSIG) is Linux's")
def test_a_run_that_is_killed_leaves_no_job_behind_and_no_second_run_meets_one(tmp_path):
    """SIGKILL cannot be caught: the jobs get a signal from the kernel when their scheduler ends and stop in
    order, and while one still stops, a new run in the same directory is refused."""

    from cufep.run import lock_output_directory
    from cufep.workflow import WorkflowError

    out = tmp_path / "out"
    proc, legs = _start_run(out, ["slow-2"])
    proc.send_signal(signal.SIGKILL)
    proc.wait(timeout=30)
    assert _wait_for(lambda: (legs[0] / "heartbeat").read_text().startswith("stopping"), timeout=10)
    with pytest.raises(WorkflowError, match=r"a job of an earlier run is still running in slow-2/repeat_0/solvent"):
        lock_output_directory(out)
    assert _wait_for(lambda: _gone(int((legs[0] / "pid").read_text())), timeout=30)
    assert (legs[0] / "stopped").exists()
    lock_output_directory(out).close()                  # once it has ended, the directory is free


def test_a_second_interrupt_does_not_release_the_lock_while_jobs_stop(tmp_path):
    """Review of PR 1 (P2): a second Ctrl-C while the jobs stopped left stop_jobs, and the lock went while a job
    was still stopping."""

    out = tmp_path / "out"
    proc, legs = _start_run(out, ["slow-3"])
    proc.send_signal(signal.SIGINT)
    time.sleep(0.5)
    proc.send_signal(signal.SIGINT)
    time.sleep(1.0)
    assert proc.poll() is None and not _lock_is_free(out)     # still stopping its job, still holding the lock
    proc.wait(timeout=60)
    assert (legs[0] / "stopped").exists() and _gone(int((legs[0] / "pid").read_text()))
    assert _lock_is_free(out)


def test_the_clients_of_cufeps_mps_daemon_do_not_carry_the_device_mask(monkeypatch):
    """Found by the check chain of plan revision 13 (B1): with CUDA_VISIBLE_DEVICES=2 the run chose CUDA device 0,
    GPU 2, and every job failed with CUDA_ERROR_NO_DEVICE: the clients of an MPS server number its GPUs from 0 and
    look for a client's mask among them. While cuFEP's daemon runs, its processes drop the mask; the monitor keeps
    the map from CUDA device numbers to nvidia-smi's that it took before."""
    import subprocess as sp

    from cufep import mps

    rows = [(0, "GPU-a", 0.0), (1, "GPU-b", 0.0), (2, "GPU-c", 77.0), (3, "GPU-d", 0.0)]
    monkeypatch.setattr(scheduler, "query_gpus", lambda: rows)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setattr(mps.shutil, "which", lambda name: "/usr/bin/" + name)
    seen = []
    monkeypatch.setattr(
        mps.subprocess,
        "run",
        lambda args, **kw: (
            seen.append(kw.get("env", {}).get("CUDA_VISIBLE_DEVICES")) or sp.CompletedProcess(args, 0, "", "")
        ),
    )
    monitor = scheduler.GpuMonitor([0], interval=0.01)
    daemon = mps.start(lambda m: None)
    try:
        assert seen == ["2"]                                 # the server sees GPU 2 alone
        assert "CUDA_VISIBLE_DEVICES" not in os.environ      # its clients find it as their device 0
        monitor.start()
        time.sleep(0.2)
        monitor.stop()
        assert monitor.samples and all(row == {0: 77.0} for _, row in monitor.samples)
    finally:
        daemon.stop()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2"


# ---- review of PR 1 on 64751ca: the GPUs and processes of the precalculation, and of the CPU ---------------

def test_the_precalculation_keeps_the_gpus_it_runs_on():
    """P2: the precalculation keeps its workers where they started, but the scheduler moved them on paper when a
    short job on GPU 1 ended, and started a new job on GPU 0, where the precalculation still ran."""
    precalculation = Demand(job=0, phase="pinned", factor=1, max_workers=1, devices=[0])
    plan = allocate([0, 1], [precalculation])
    assert plan[0] == [0]
    plan = allocate([0, 1], [precalculation, Demand(job=1, factor=1)], strict=True)
    assert plan == {0: [0], 1: [1]}
    assert allocate([0, 1], [precalculation, Demand(job=1, factor=1, devices=[1]),
                             Demand(job=2, factor=1)], strict=True) is None      # no room: the third waits


def _pool_of(seconds, n_workers=1):
    import multiprocessing as mp

    from cufep.sampling.hrex import WindowPool, _Process

    ctx = mp.get_context("spawn")

    def worker(device, k, ready=False):
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=job_doubles.window_worker, args=(child, seconds, ready))
        proc.start()
        child.close()
        made = _Process.__new__(_Process)
        made.parent, made.proc, made.device, made.worker_id, made.start = parent, proc, device, k, 0
        return made

    pool = WindowPool.__new__(WindowPool)
    pool.workers, pool.log = [worker(0, k) for k in range(n_workers)], (lambda message: None)
    # a worker that failed is replaced by one of the same kind (WindowPool.run)
    pool.spec, pool._next_worker_id, pool.holds = SimpleNamespace(name="leg"), n_workers, None
    pool._make = lambda device, k: worker(device, k, ready=True)
    return pool


def test_the_precalculation_limit_is_one_of_a_window_not_of_the_batch():
    """P2: one deadline for the whole batch stopped few workers that ran many windows, each in good time."""
    from cufep.sampling.hrex import WorkerError

    pool = _pool_of(0.3)
    try:
        results = pool.run([{"window": k} for k in range(5)], window_timeout=1.0)     # 1.5 s in all, 0.3 s each
        assert [r["window"] for r in results] == list(range(5))
    finally:
        for w in pool.workers:
            w.stop()
    slow = _pool_of(3.0)
    try:
        # the window is run again on new workers, and its fifth time over the limit is raised
        with pytest.raises(WorkerError, match="failed 5 times .*: a window .* did not finish within 1 s of its start"):
            slow.run([{"window": 0}], window_timeout=1.0)
    finally:
        for w in slow.workers:
            w.proc.kill()


def test_arrays_whose_owner_ended_are_removed(tmp_path, monkeypatch):
    """P2: a killed run left its replica arrays (288 MB for 30 replicas of 100,000 atoms) in /dev/shm."""
    from cufep.sampling.worker import ARRAYS_PREFIX, OWNER_LOCK, SharedArrays, remove_orphaned_arrays

    monkeypatch.setenv("CUFEP_SHM_DIR", str(tmp_path))
    living = SharedArrays(3, 10, 3)
    orphan = tmp_path / f"{ARRAYS_PREFIX}dead"
    orphan.mkdir()
    (orphan / OWNER_LOCK).write_text("")               # nobody holds it: its owner has ended
    (orphan / "pos.f8").write_bytes(b"\0" * 1000)
    earlier = tmp_path / f"{ARRAYS_PREFIX}of_an_earlier_version"
    earlier.mkdir()
    assert remove_orphaned_arrays(str(tmp_path)) == [str(orphan)]
    assert Path(living.directory).exists() and earlier.exists() and not orphan.exists()
    second = SharedArrays(3, 10, 3)                     # a new owner sweeps too, and leaves the living one
    assert Path(living.directory).exists()
    living.close()
    second.close()
    assert sorted(p.name for p in tmp_path.iterdir()) == [earlier.name]


def test_arrays_are_not_removed_while_their_owner_makes_them(tmp_path, monkeypatch):
    """Review of 037bdf1 (P2): between the creation of owner.lock and the lock, another job's removal of orphaned
    arrays found the lock free and removed the directory being made. With real files and flock, the removal runs just
    before the lock is taken: nothing is removed while the owner holds the lock, its directory once it is released."""
    import os

    from cufep.sampling import worker

    swept = []

    def sweep():
        swept.extend(worker.remove_orphaned_arrays(str(tmp_path)))

    directory, fd = worker.owned_directory(str(tmp_path), _before_lock=sweep)
    assert swept == [] and Path(directory).is_dir() and Path(directory).name.startswith(worker.ARRAYS_PREFIX)
    assert worker.remove_orphaned_arrays(str(tmp_path)) == []            # owned: 0 removed
    os.close(fd)
    assert worker.remove_orphaned_arrays(str(tmp_path)) == [directory]   # released: 1 removed
    # the order before the fix: the lock file under the public name, the lock taken after it; in between it went
    made = tmp_path / f"{worker.ARRAYS_PREFIX}being_made"
    made.mkdir()
    (made / worker.OWNER_LOCK).write_text("")
    assert worker.remove_orphaned_arrays(str(tmp_path)) == [str(made)]
    # and the arrays themselves, made with the removal just before their lock
    original = worker.owned_directory
    monkeypatch.setattr(worker, "owned_directory", lambda base: original(base, _before_lock=sweep))
    monkeypatch.setenv("CUFEP_SHM_DIR", str(tmp_path))
    arrays = worker.SharedArrays(2, 5, 2)
    arrays.pos[:] = 1.0
    assert swept == [] and Path(arrays.directory).is_dir() and float(arrays.pos.sum()) == 2 * 2 * 5 * 3
    assert worker.remove_orphaned_arrays(str(tmp_path)) == []
    arrays.close()
    assert list(tmp_path.iterdir()) == []                                 # no staging directory is left either


def test_a_cpu_context_has_the_threads_of_the_configuration(monkeypatch):
    """P2: the inline workers of CPU runs took OPENMM_CPU_THREADS (3) instead of resources.cpu_threads_per_worker
    (1). OpenCL got no precision at all."""
    import openmm as mm

    from cufep.backends import get_backend

    monkeypatch.setenv("OPENMM_CPU_THREADS", "3")
    backend = get_backend("openmm", platform="CPU", cpu_threads=1)
    system = mm.System()
    system.addParticle(1.0)
    context = backend.make_context(system, mm.VerletIntegrator(0.001))
    assert context.getPlatform().getPropertyValue(context, "Threads") == "1"
    assert get_backend("openmm", platform="OpenCL", precision="double").platform_properties(0) == {
        "Precision": "double", "DeviceIndex": "0"}


def test_jobs_that_ask_for_workers_they_cannot_give_back_each_get_their_share():
    """Six legs start their lambda windows a moment after one another, a part in which a leg cannot give workers
    back. Taking every free slot, the first three left the others one worker each for the whole part while GPUs
    stood idle (issue #34: the complex legs of an arm); with its share of the slots every leg gets ten."""
    gpus, factor, windows = list(range(8)), 8, [48, 48, 48, 69, 69, 69]

    def workers(cap) -> list[int]:
        demands = [scheduler.Demand(job=i, phase="serial", factor=factor, devices=[i]) for i in range(6)]
        for i, n in enumerate(windows):
            demands[i].phase, demands[i].max_workers = "sampling", min(n, cap)
            plan = scheduler.allocate(gpus, demands)
            demands[i].devices, demands[i].phase = plan[i], "pinned"
        plan = scheduler.allocate(gpus, demands)
        for g in gpus:                                            # no GPU holds more than it can take
            assert sum(devices.count(g) for devices in plan.values()) <= factor
        return [len(plan[i]) for i in range(6)]

    share = scheduler.pinned_share(len(gpus) * factor, len(windows))
    assert share == 10 and workers(share) == [10] * 6
    assert workers(10 ** 6)[3:] == [1, 1, 1]                      # what taking every free slot did
    assert scheduler.pinned_share(64, 1) == 64 and scheduler.pinned_share(4, 6) == 1


def test_a_result_of_bytes_that_are_no_utf8_fails_its_leg_alone(tmp_path, monkeypatch):
    """Review of 32bf6ba (P1): a result.json with two bytes that are no UTF-8 raised a UnicodeDecodeError in the
    scheduler, which stopped every job of the run, a leg that ran well among them (exit code 143)."""
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.faulting_job)
    jobs = _jobs(tmp_path, ["garbles", "fault-0"])
    results = scheduler.run_jobs(jobs, [0, 1], log=lambda line: None, mps=False)
    assert "could not be read in 3 attempts" in results[0]["error"] and "error" not in results[1]


def test_a_leg_the_scheduler_could_not_start_is_failed_for_every_reader(tmp_path, monkeypatch):
    """Reviews of 7703a82 to cba59d4 (P1): the result of an earlier run of a leg could not be set aside as the leg was
    started (three I/O errors), the leg was not started, and that result came back in the commands after the run. The
    scheduler writes the error of the leg, newer than that result, which stays where it is: the one reader of the
    state of a leg takes the leg as failed."""
    import time
    from pathlib import Path as _Path

    from cufep.workflow import leg_state

    real = _Path.replace

    def replace(self, target):
        if self.name == "result.json" and "never-" in str(self):
            raise OSError(5, "Input/output error (injected)")
        return real(self, target)

    monkeypatch.setattr(_Path, "replace", replace)
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.faulting_job)
    jobs = _jobs(tmp_path, ["never-fault-0", "fault-0"])
    jobs[0].leg_dir.mkdir(parents=True)
    (jobs[0].leg_dir / "result.json").write_text(json.dumps({"leg": "solvent", "delta_g_decouple": 80.0}))
    time.sleep(0.01)
    results = scheduler.run_jobs(jobs, [0, 1], log=lambda line: None, mps=False)
    assert "the start of this leg could not be recorded" in results[0]["error"] and "error" not in results[1]
    assert (jobs[0].leg_dir / "result.json").exists() and not (jobs[0].leg_dir / "starts").exists()
    state, data = leg_state(jobs[0].leg_dir)
    assert state == "failed" and "the start of this leg could not be recorded" in data["error"]


def test_a_request_for_gpus_is_answered_between_starts_that_fail(tmp_path, monkeypatch):
    """Review of 498d0eb (P2): starts whose records could not be written were each tried again a second apart, all in
    one pass of the scheduler; with 80 in a row a request for GPUs of a job that ran was not answered within its limit.
    A pass handles one such start, and the requests of the jobs that run are read before the next."""
    from cufep import workflow

    counter = tmp_path / "failed_starts"
    real = workflow.begin_leg

    def begin_leg(leg_dir, job=None):
        if job is not None and job.ligand.startswith("never-"):
            # (the first fails once the job that asks has asked: whatever the time its process takes to start)
            end = time.time() + 60.0
            while not (tmp_path / "asked").exists() and time.time() < end:
                time.sleep(0.05)
            counter.write_text(str(int(counter.read_text()) + 1 if counter.exists() else 1))
            raise OSError(5, "Input/output error (injected)")
        return real(leg_dir, job)

    monkeypatch.setattr(scheduler, "begin_leg", begin_leg)
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.asks_for_devices)
    jobs = _jobs(tmp_path, ["asks", *(f"never-{k}" for k in range(4))])
    results = scheduler.run_jobs(jobs, [0, 1], log=lambda line: None, mps=False)
    assert results[0]["granted"] and all("could not be recorded" in r["error"] for r in results[1:])
    # (three attempts of each start; four starts: 12 before the answer where they were all in one pass)
    assert results[0]["failed_before_reply"] < 3 * 4


def test_a_leg_started_again_keeps_its_gpu_and_no_other_job_takes_it_meanwhile(tmp_path, monkeypatch):
    """Review of 97b74b9 (item 33): a leg whose process met the fault of a kernel of the plugin (719) is started again
    in a new process. The GPU it left was given at once to the other job, which samples ('... is started again'), and
    the leg started again on the GPU of that job's first worker, which had to move. The GPU is kept for the leg until
    it starts again, there, and no other job is given it meanwhile."""
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.sampling_beside_a_restart)
    jobs = _jobs(tmp_path, ["samples", "restarts"])
    lines = []
    results = scheduler.run_jobs(jobs, [0, 1], log=lines.append, oversubscription=1, mps=False)
    assert all("error" not in result for result in results), results
    starts = [line.split(" on GPU ")[1].split()[0] for line in lines if line.startswith("started restarts/")]
    assert len(starts) == 2 and starts[0] == starts[1], lines
    assert not any("is started again)" in line for line in lines), lines


def test_the_windows_a_run_determines_again_are_set_aside_before_any_other_leg_reads_them(tmp_path, monkeypatch):
    """Review of 97b74b9 (item 30, and the independent review of b260f50): the windows of a leg run with --reschedule
    were set aside by the process of that leg, and another leg that read them before (the complex leg of an edge takes
    the windows of its solvent leg) took those of a run before. They are set aside as the leg is begun, before its
    process starts, and kept in previous_<n>/. The scheduler also tells a leg that asks whether the leg it waits for
    is one it runs."""
    monkeypatch.setattr(scheduler, "JOB_FUNCTION", job_doubles.reads_the_windows_of_another)
    jobs = _jobs(tmp_path, ["first", "reader"])
    jobs[0].reschedule = True
    jobs[0].leg_dir.mkdir(parents=True)
    (jobs[0].leg_dir / "schedule.yaml").write_text("old")
    lines = []
    results = scheduler.run_jobs(jobs, [0, 1], log=lines.append, oversubscription=1, mps=False)
    assert all("error" not in result for result in results), results
    assert (tmp_path / "seen").read_text() == "none"
    assert (jobs[0].leg_dir / "previous_1" / "schedule.yaml").read_text() == "old"
    assert (jobs[0].leg_dir / "schedule.yaml").read_text() == "new"
    assert json.loads((tmp_path / "answers").read_text()) == {"first": True, "other": False}
    assert any("are in previous_1/" in line for line in lines), lines
