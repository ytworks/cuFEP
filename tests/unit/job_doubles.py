"""Stand-ins for the work of a job process and for a scheduler process, for the tests of how a run stops.

They run in processes of their own (spawned jobs, a scheduler started with subprocess), so they live in a
module those processes can import.
"""
import errno
import json
import os
import pathlib
import sys
import time
from pathlib import Path


def heartbeat_job(job):
    """Writes its pid and a heartbeat into the leg directory until it is stopped. Named 'short-<s>': ends after s
    seconds with a result. Named 'slow-<s>': needs s seconds to stop after SIGTERM (its workers, its files).
    Named 'stubborn': ignores SIGTERM."""
    import signal

    leg = Path(job.leg_dir)
    leg.mkdir(parents=True, exist_ok=True)
    if job.ligand == "stubborn":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    (leg / "pid").write_text(str(os.getpid()))
    t0 = time.time()
    (leg / "began").write_text(repr(t0))
    try:
        while True:
            (leg / "heartbeat").write_text(repr(time.time()))
            if job.ligand.startswith("short-") and time.time() - t0 > float(job.ligand.split("-")[1]):
                (leg / "ended").write_text(repr(time.time()))
                (leg / "result.json").write_text(json.dumps({"ligand": job.ligand, "leg": job.leg, "repeat": 0,
                                                             "analysis": {}}))
                (leg / "started.json").unlink(missing_ok=True)
                return {}
            time.sleep(0.05)
    finally:
        if job.ligand.startswith("slow-"):
            end = time.time() + float(job.ligand.split("-")[1])
            while time.time() < end:
                (leg / "heartbeat").write_text("stopping " + repr(time.time()))
                time.sleep(0.05)
            (leg / "stopped").write_text(repr(time.time()))


def scheduler_main(out_dir: str, names: list[str]) -> None:
    """A run as `cufep run` makes it: the lock of the output directory, then the scheduler with jobs that run
    heartbeat_job."""
    from cufep import scheduler
    from cufep.run import lock_output_directory
    from cufep.workflow import LegJob

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scheduler.JOB_FUNCTION = heartbeat_job
    scheduler.STOP_GRACE_SECONDS = 20.0
    jobs = [LegJob(ligand=name, leg="solvent", repeat=0, lig_dir=str(out / name), devices=[], config={},
                   production_ns=1.0) for name in names]
    lock = lock_output_directory(out)
    log = open(out / "scheduler.log", "a", buffering=1)
    try:
        # one device per job (the jobs use none): without MPS a GPU takes one job at a time
        scheduler.run_jobs(jobs, list(range(len(jobs))), log=lambda m: log.write(m + "\n"), mps=False)
    finally:
        log.write("released\n")
        lock.close()


if __name__ == "__main__":
    scheduler_main(sys.argv[1], sys.argv[2:])


def window_worker(conn, seconds: float, ready: bool = False) -> None:
    """Stands in for a worker of the lambda precalculation: every window takes ``seconds``. ``ready``: it says
    first that it is ready, as a worker does that the pool starts (a replacement of a failed one)."""
    if ready:
        conn.send(("ready", "a worker of the precalculation"))
    while True:
        try:
            message = conn.recv()
        except EOFError:
            return
        if message[0] == "stop":
            return
        time.sleep(seconds)
        conn.send(("done", {"window": message[1].get("window")}))


def prefetch_double(protocol, data, log):
    """Stands in for `cufep.benchmarks.configs.prefetch` in the worker process of a set: waits while the file
    hold_prefetch_<compound> is there, then writes prefetched_<compound> (the files are in the directory of the set)."""
    names = data["system"]["ligand_names"]
    name = names[0] if protocol == "abfe" else "~".join(data["network"]["edges"][0])
    out = Path(data["output"]["dir"])
    while (out / f"hold_prefetch_{name}").exists():
        time.sleep(0.02)
    if (out / f"fail_prefetch_{name}").exists():
        raise RuntimeError("the preparation failed")
    (out / f"prefetched_{name}").write_text(repr(time.time()))
    return "prepared"


def trajectory_process_double(conn, task, device, parent_pid: int) -> None:
    """Stands in for the process of a trajectory of the MD for a restraint (cufep.sampling.restraint_md): above 2 fs
    it reports the fault of a kernel of the plugin after which a process cannot use the GPU again, as its process
    does; at 2 fs it runs the trajectory as that process does."""
    from cufep.sampling import restraint_md

    if float(task.timestep_fs) > 2.0:
        conn.send(("error", "Exception: Error invoking kernel: CUDA_ERROR_LAUNCH_FAILED (719)\nTraceback ..."))
        conn.close()
        return
    restraint_md._trajectory_process(conn, task, device, parent_pid)


def ends_or_waits(job):
    """A leg as the scheduler runs it. Named 'dies...': its process ends at once and writes nothing (killed). Named
    'waits-<name>': it waits, up to 60 s, until the scheduler tells it that the leg <name> (the solvent leg of
    repeat 0 of <name>) ended for good (``JobControl.leg_ended``), as the complex leg of an edge waits for its solvent
    leg, and writes what it was told as its result; it fails if it is not told."""
    from cufep.workflow import write_leg_error, write_leg_result

    if job.ligand.startswith("dies"):
        os._exit(3)
    if job.ligand.startswith("listens-"):
        # 'listens-<k>': waits until k legs named 'dies-...' have their error, then counts what the scheduler sent it
        # without being asked
        k, out = int(job.ligand.split("-")[1]), Path(job.lig_dir).parent
        end = time.time() + 60.0
        while len(list(out.glob("dies-*/repeat_0/solvent/error.json"))) < k and time.time() < end:
            time.sleep(0.1)
        time.sleep(2.0)
        received = 0
        while job.control.conn.poll():
            job.control.conn.recv()
            received += 1
        write_leg_result(Path(job.leg_dir), {"ligand": job.ligand, "received": received})
        return {}
    other = Path(job.lig_dir).parent / job.ligand.removeprefix("waits-") / "repeat_0" / "solvent"
    end = time.time() + 60.0
    while time.time() < end:
        told = job.control.leg_ended(other)
        if told is not None:
            write_leg_result(Path(job.leg_dir), {"ligand": job.ligand, "told": told})
            return {}
        time.sleep(0.1)
    write_leg_error(Path(job.leg_dir), "not told of the end of the leg it waits for in 60 s", job)
    return {}


def faulting_job(job):
    """A leg as the scheduler runs it. Named 'fault-<k>': its process ends with the fault of a kernel of the plugin,
    after which it cannot use the GPU again, while it has been started again fewer than k times, then with a result;
    'given-up': ends with work that failed on as many new workers as it may be given; 'other-error': ends with an
    error of another kind; 'garbles': leaves a result.json of bytes that are no UTF-8. Counts its starts, and
    records whether each start was asked to set the windows aside
    (``reschedule``), in the leg directory."""
    from cufep.sampling.hrex import GIVEN_UP
    from cufep.workflow import write_leg_error, write_leg_result

    leg = Path(job.leg_dir)
    leg.mkdir(parents=True, exist_ok=True)
    starts = leg / "starts"
    starts.write_text(str(int(starts.read_text()) + 1 if starts.exists() else 1))
    with open(leg / "reschedule", "a") as record:
        record.write(f"{job.reschedule}\n")
    fault = "Exception: Error invoking kernel: CUDA_ERROR_LAUNCH_FAILED (719)"
    # the error and the exception it is decided from, as a leg writes them (write_leg_error(..., exc=exc))
    if job.ligand == "garbles":                # a result.json of bytes that are no UTF-8
        (leg / "result.json").write_bytes(b"\xff\xfe{")
        return {}
    if job.ligand == "other-error":
        exc = ValueError("a mistake of cuFEP")
        write_leg_error(leg, f"ValueError: {exc}", job, exc=exc)
    elif job.ligand == "given-up":
        exc = RuntimeError(f"worker 3 failed 5 times from the same configurations at iteration 7 ({GIVEN_UP}): "
                           f"worker 9 (device 0): {fault}")
        write_leg_error(leg, f"WorkerError: {exc}", job, exc=exc)
    elif len(job.recoveries) < int(job.ligand.rsplit("-", 1)[1]):
        exc = Exception(fault.removeprefix("Exception: "))
        write_leg_error(leg, fault, job, exc=exc)
    else:
        write_leg_result(leg, {"ligand": job.ligand, "leg": job.leg, "repeat": job.repeat,
                               "recoveries": list(job.recoveries)})
    return {}


def trajectory_process_always_faults(conn, task, device, parent_pid: int) -> None:
    """Stands in for the process of a trajectory of the MD for a restraint that meets the fault of a kernel of the
    plugin at every time step."""
    conn.send(("error", "Exception: Error invoking kernel: CUDA_ERROR_LAUNCH_FAILED (719)\nTraceback ..."))
    conn.close()


def trajectory_process_fault_then_refused(conn, task, device, parent_pid: int) -> None:
    """Stands in for the process of a trajectory of the MD for a restraint: above 2 fs it meets the fault of a kernel
    of the plugin; at 2 fs the MPS server does not take it while the file 'refuse' is beside the trajectories, and it
    runs as that process does once it is gone. Every time step it was asked for is written to 'asked'."""
    from cufep.sampling import restraint_md

    here = Path(task.path).parent
    with open(here / "asked", "a") as asked:
        asked.write(f"{task.index} {float(task.timestep_fs):g}\n")
    if float(task.timestep_fs) > 2.0:
        conn.send(("error", "Exception: Error invoking kernel: CUDA_ERROR_LAUNCH_FAILED (719)\nTraceback ..."))
    elif (here / "refuse").exists():
        conn.send(("error", "EquilibrationError: OpenMMException: Error initializing CUDA: "
                            "CUDA_ERROR_MPS_SERVER_NOT_READY (807)\nTraceback ..."))
    else:
        restraint_md._trajectory_process(conn, task, device, parent_pid)
        return
    conn.close()


def trajectory_process_lowered_then_refused(conn, task, device, parent_pid: int) -> None:
    """Stands in for the process of a trajectory of the MD for a restraint, and runs as that process does
    (``restraint_md._trajectory_process``, with its recovery), with an MD that, while the file 'refuse' is beside the
    trajectories, is unstable at 4 fs and has every Context at 2 fs refused by the MPS server (two attempts); the
    refusals come once every trajectory of the directory has lowered its time step (as two processes that both
    report their error before they end). Every time step it was asked for is written to 'asked'."""
    import time

    import openmm as mm

    from cufep.sampling import equilibrate, hrex, restraint_md

    here = Path(task.path).parent
    with open(here / "asked", "a") as asked:
        asked.write(f"{task.index} {float(task.timestep_fs):g}\n")
    if (here / "refuse").exists():
        hrex.START_WAIT_S, hrex.START_ATTEMPTS = 0.0, 2
        trajectories = int((here / "refuse").read_text())

        def md(system, start, frame_atoms, settings, dt_fs, device, log, **kwargs):
            if dt_fs > 2.0:
                raise equilibrate.EquilibrationError(f"energy became non-finite during {kwargs.get('what')}")
            end = time.time() + 60.0
            while len(list(here.glob("*.lowered.json"))) < trajectories and time.time() < end:
                time.sleep(0.05)
            raise mm.OpenMMException("Error initializing CUDA: CUDA_ERROR_MPS_SERVER_NOT_READY (807)")

        restraint_md.unrestrained_md = md
    restraint_md._trajectory_process(conn, task, device, parent_pid)


def trajectory_process_lowered_then_dies(conn, task, device, parent_pid: int) -> None:
    """Stands in for the process of a trajectory of the MD for a restraint, and runs as that process does, with an MD
    that, for trajectory 0 while the file 'die' is beside the trajectories, is unstable at 4 fs and whose process
    ends without a word at 2 fs (the file goes with it). Every time step it was asked for is written to 'asked'."""
    from cufep.sampling import equilibrate, restraint_md

    here = Path(task.path).parent
    with open(here / "asked", "a") as asked:
        asked.write(f"{task.index} {float(task.timestep_fs):g}\n")
    if task.index == 0 and (here / "die").exists():
        def md(system, start, frame_atoms, settings, dt_fs, device, log, **kwargs):
            if dt_fs > 2.0:
                raise equilibrate.EquilibrationError(f"energy became non-finite during {kwargs.get('what')}")
            (here / "die").unlink()
            os._exit(1)

        restraint_md.unrestrained_md = md
    restraint_md._trajectory_process(conn, task, device, parent_pid)


def trajectory_process_fault_and_refused(conn, task, device, parent_pid: int) -> None:
    """Stands in for the process of a trajectory of the MD for a restraint while the file 'both' is beside the
    trajectories: trajectory 1 reports the fault of a kernel of the plugin (719) without a record of its own (or, if
    the file says "every step", an MD that failed at every time step), then trajectory 0 reports that the MPS server
    took no Context of it (807); runs as that process does otherwise. Every time step it was asked for is written to
    'asked'."""
    from cufep.sampling import restraint_md

    here = Path(task.path).parent
    with open(here / "asked", "a") as asked:
        asked.write(f"{task.index} {float(task.timestep_fs):g}\n")
    if not (here / "both").exists():
        restraint_md._trajectory_process(conn, task, device, parent_pid)
        return
    if task.index == 1:
        if (here / "both").read_text().strip() == "dies":           # ends without a word
            (here / "sent_1").write_text("")
            os._exit(1)
        if (here / "both").read_text().strip() == "every step":
            conn.send(("error", "EquilibrationError: MD 1 for the restraint failed at every time step tried "
                                "([4.0, 2.0]): EquilibrationError: energy became non-finite\nTraceback ..."))
        else:
            conn.send(("error", "Exception: Error invoking kernel: CUDA_ERROR_LAUNCH_FAILED (719)\nTraceback ..."))
        (here / "sent_1").write_text("")
    else:
        end = time.time() + 60.0
        while not (here / "sent_1").exists() and time.time() < end:
            time.sleep(0.02)
        conn.send(("error", "NewProcessNeeded: MD 0 for the restraint at 4 fs: the MPS server took no Context of it "
                            "in 61 attempts (CUDA_ERROR_MPS_SERVER_NOT_READY (807))\nTraceback ..."))
    time.sleep(5.0)                                 # alive until the stage ends: it has said how it ended
    conn.close()


def trajectory_process_dies_refused_dies(conn, task, device, parent_pid: int) -> None:
    """Stands in for the process of a trajectory of the MD for a restraint: trajectory 0 ends without a word while the
    file 'die' is beside the trajectories (the file goes with it), and reports that the MPS server took no Context of
    it while the file 'refuse' is there (likewise); it runs as that process does otherwise, and so does trajectory 1.
    Every start of trajectory 0 is written to 'starts'."""
    from cufep.sampling import restraint_md

    here = Path(task.path).parent
    if task.index == 0:
        with open(here / "starts", "a") as starts:
            starts.write(f"{float(task.timestep_fs):g}\n")
        if (here / "die").exists():
            (here / "die").unlink()
            os._exit(1)
        if (here / "refuse").exists():
            (here / "refuse").unlink()
            conn.send(("error", "NewProcessNeeded: MD 0 for the restraint at 4 fs: the MPS server took no Context "
                                "of it in 61 attempts (CUDA_ERROR_MPS_SERVER_NOT_READY (807))\nTraceback ..."))
            conn.close()
            return
    restraint_md._trajectory_process(conn, task, device, parent_pid)


def asks_for_devices(job):
    """A leg as the scheduler runs it that asks for GPUs at once (``JobControl.request_devices``) and writes, as its
    result, how many starts of other legs had failed when it was answered (the number the file 'failed_starts' beside
    the legs holds then)."""
    from cufep.workflow import write_leg_result

    (Path(job.lig_dir).parent / "asked").write_text("")      # (just before it asks)
    granted = job.control.request_devices(1, 1.0, timeout=120.0)
    counter = Path(job.lig_dir).parent / "failed_starts"
    failed = int(counter.read_text()) if counter.exists() else 0
    write_leg_result(Path(job.leg_dir), {"ligand": job.ligand, "granted": granted, "failed_before_reply": failed})
    return {}


def safely_faulting(job):
    """'fault-<k>': as :func:`faulting_job`, but run as the real runner of every leg runs it
    (``cufep.workflow.run_safely``: the leg begun again in the job process, an exception recorded with it), so that
    the start the scheduler began and the one of the job process are one (review of 180eaec)."""
    from cufep.workflow import run_safely, write_leg_result

    def run(job):
        leg = Path(job.leg_dir)
        starts = leg / "starts"
        starts.write_text(str(int(starts.read_text()) + 1 if starts.exists() else 1))
        if len(job.recoveries) < int(job.ligand.rsplit("-", 1)[1]):
            raise Exception("Error invoking kernel: CUDA_ERROR_LAUNCH_FAILED (719)")
        write_leg_result(leg, {"ligand": job.ligand, "leg": job.leg, "repeat": job.repeat,
                               "recoveries": list(job.recoveries)})
        return {}

    return run_safely(job, run)


def fault_with_one_failed_unlink(job):
    """'fault-<k>' as :func:`safely_faulting` (the real runner run_safely), and in its first start one unlink of
    result.json in the leg directory fails once with EIO (the drop of the result in write_leg_error)."""
    from cufep.workflow import run_safely, write_leg_result

    leg = Path(job.leg_dir)
    if not job.recoveries:
        real_unlink = pathlib.Path.unlink
        done = []

        def unlink(self, *args, **kwargs):
            if self.name == "result.json" and self.parent == leg and not done:
                done.append(1)
                (leg / "injected_unlink").write_text(str(self))
                raise OSError(errno.EIO, "Input/output error (injected)", str(self))
            return real_unlink(self, *args, **kwargs)

        pathlib.Path.unlink = unlink

    def run(job):
        starts = leg / "starts"
        starts.write_text(str(int(starts.read_text()) + 1 if starts.exists() else 1))
        if len(job.recoveries) < int(job.ligand.rsplit("-", 1)[1]):
            # a result of this start written before the fault: the error drops it, and that unlink is the one that
            # fails (review of 499b243: without a result of the start the drop was never reached)
            write_leg_result(leg, {"ligand": job.ligand, "leg": job.leg, "repeat": job.repeat, "of_the_fault": True})
            raise Exception("Error invoking kernel: CUDA_ERROR_LAUNCH_FAILED (719)")
        write_leg_result(leg, {"ligand": job.ligand, "leg": job.leg, "repeat": job.repeat,
                               "recoveries": list(job.recoveries)})
        return {}

    return run_safely(job, run)


def fault_with_one_failed_start_write(job):
    """'fault-<k>' run by run_safely; in the job process the first write of started.json fails once (EIO)."""
    from cufep import files
    from cufep.workflow import run_safely, write_leg_result

    leg = Path(job.leg_dir)
    real_publish = files.publish
    done = []

    def publish(path, write):
        if Path(path).name == "started.json" and not done:
            done.append(1)
            (leg / "injected_start").write_text("1")
            raise OSError(errno.EIO, "Input/output error (injected)", str(path))
        return real_publish(path, write)

    import cufep.workflow as wf
    files.publish = publish
    wf.publish_text = lambda path, text: publish(path, lambda tmp: tmp.write_text(text))

    def run(job):
        starts = leg / "starts"
        starts.write_text(str(int(starts.read_text()) + 1 if starts.exists() else 1))
        write_leg_result(leg, {"ligand": job.ligand, "leg": job.leg, "repeat": job.repeat})
        return {}

    return run_safely(job, run)


def leaves_an_error_of_null(job):
    """'null-...': a leg begun as the real runner begins it (the start of the scheduler kept) that leaves an error of
    its own start whose text is null; 'fault-<k>' as :func:`faulting_job`."""
    from cufep.workflow import _write_json, begin_leg

    if not job.ligand.startswith("null-"):
        return faulting_job(job)
    begin_leg(Path(job.leg_dir), job, start_id=job.start_id)
    _write_json(Path(job.leg_dir) / "error.json", {"error": None, "start_id": job.start_id})
    return {}


def sampling_beside_a_restart(job):
    """Two legs as the scheduler runs them. 'samples': asks for workers for 2 lambda windows and follows the GPUs it is
    given until the file 'done' beside the legs is there (at most 60 s). 'restarts': waits until 'samples' samples
    (the file 'sampling'), then its process ends with the fault of a kernel of the plugin, after which it cannot use
    the GPU again, in its first start, and with a result in the next (where it writes 'done')."""
    from cufep.workflow import write_leg_error, write_leg_result

    leg, beside = Path(job.leg_dir), Path(job.lig_dir).parent
    leg.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + 60.0
    if job.ligand == "samples":
        granted = job.control.request_devices(2, 1.0, timeout=120.0)
        (beside / "sampling").write_text(json.dumps(granted))
        while not (beside / "done").exists() and time.monotonic() < deadline:
            job.control.poll_devices()
            time.sleep(0.05)
    else:
        while not (beside / "sampling").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        if not job.recoveries:
            fault = "Exception: Error invoking kernel: CUDA_ERROR_LAUNCH_FAILED (719)"
            write_leg_error(leg, fault, job, exc=Exception(fault.removeprefix("Exception: ")))
            return {}
        (beside / "done").write_text("")
    write_leg_result(leg, {"ligand": job.ligand, "leg": job.leg, "repeat": job.repeat})
    return {}


def reads_the_windows_of_another(job):
    """Two legs as the scheduler runs them. 'first' (run with --reschedule): waits until 'reader' has looked (the file
    'looked' beside the legs, at most 60 s), then writes new windows and a result. 'reader': writes what the windows
    of 'first' are as it begins (the file 'seen': their text, or 'none'), and what the scheduler answers of 'first'
    and of a leg the run does not run ('answers': JSON), then a result."""
    from cufep.workflow import write_leg_result

    leg, beside = Path(job.leg_dir), Path(job.lig_dir).parent
    leg.mkdir(parents=True, exist_ok=True)
    first = beside / "first" / "repeat_0" / "solvent"
    if job.ligand == "reader":
        windows = first / "schedule.yaml"
        (beside / "seen").write_text(windows.read_text() if windows.exists() else "none")
        answers = {}
        for name, leg_dir in (("first", first), ("other", beside / "other" / "repeat_0" / "solvent")):
            job.control.leg_ended(leg_dir)
            answers[name] = job.control.leg_of_this_run(leg_dir)
        (beside / "answers").write_text(json.dumps(answers))
        (beside / "looked").write_text("")
    else:
        deadline = time.monotonic() + 60.0
        while not (beside / "looked").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        (leg / "schedule.yaml").write_text("new")
    write_leg_result(leg, {"ligand": job.ligand, "leg": job.leg, "repeat": job.repeat})
    return {}
