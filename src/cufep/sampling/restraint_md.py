"""The unrestrained MD of the complex from which the Boresch restraint is chosen.

``restraints.selection: interactions`` chooses the anchors of the restraint from the interactions
between protein and ligand in plain MD of the bound complex, as Ding et al. do
(arXiv:2603.22274 v3, sec. 2.4: four NPT trajectories at the target temperature, 3 ns each, a
frame every 10 ps, the first 1 ns of each not analysed). This module runs those trajectories.

* Every trajectory starts from the same configuration, the end of the pre-equilibration
  (positions, velocities, box), and differs from the others by its random numbers only: the
  thermostat and the barostat of trajectory k take the streams of the leg's seed and k
  (:func:`trajectory_seeds`), whatever GPU or process runs it and whenever.
* It is a plain MD of the leg like the unrestrained part of the pre-equilibration and goes
  through the same functions (:func:`cufep.sampling.equilibrate.unrestrained_md`,
  :func:`~cufep.sampling.equilibrate.with_time_step_recovery`): the backend, precision and
  fallback of the configuration for a System the plugin cannot run, the repeat at 2 fs, each said in the log and
  in the notes of the trajectory.
* A trajectory is one file, published in one step when it is complete
  (``restraint_md/trajectory_<k>.npz``): the frames of the solute atoms, their boxes and times,
  the backend that ran it, its notes and the record of what it was made from. A run that is
  interrupted keeps the trajectories that are complete and runs the others from their start.
* With several GPUs granted, the trajectories run at the same time, one process each
  (:func:`run_trajectories`); otherwise one after the other in the process of the job.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import traceback
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from cufep.backends.base import GIVEN_UP, needs_a_new_process, starts_the_leg_again
from cufep.files import publish_npz, publish_text
from cufep.sampling.equilibrate import (
    LOWERED_TIMESTEP_FS,
    EquilibrationSettings,
    NewProcessNeeded,
    unrestrained_md,
    with_time_step_recovery,
)
from cufep.sampling.worker import BAROSTAT_STREAM, INTEGRATOR_STREAM, stream_seed, worker_environment

#: the directory of the trajectories in the directory of the leg
DIRECTORY = "restraint_md"
#: what the leg's seed is raised by for these trajectories, so that they share no random stream
#: with the pre-equilibration, the lambda precalculation or the replica exchange of the leg
SEED_OFFSET = 31


class TrajectoryError(RuntimeError):
    """A trajectory for the restraint could not be made."""


def trajectory_file(leg_dir: Path | str, index: int) -> Path:
    return Path(leg_dir) / DIRECTORY / f"trajectory_{int(index)}.npz"


#: the arrays of a trajectory file that hold the last configuration of the whole system. A file written before
#: 2026-11-30 holds the frames of the analysed atoms alone and has none of them
END_ARRAYS = ("end_positions", "end_velocities", "end_box")
#: the whole system at the frames after the discarded part (sampling.record_whole_system_frames, MD 0)
WHOLE_ARRAYS = ("whole_positions", "whole_velocities", "whole_boxes", "whole_time_ps")


def has_whole_frames(leg_dir: Path | str, index: int) -> float | None:
    """Whether trajectory ``index`` holds the whole system at its frames: the time (ps) after which it stored them
    (-1 for a file that does not say), or None for a file without them (or none). Reads the names of the arrays and
    that number alone."""
    path = trajectory_file(leg_dir, index)
    if not path.exists():
        return None
    with np.load(path) as data:
        if any(key not in data.files for key in WHOLE_ARRAYS):
            return None
        return float(data["whole_after_ps"]) if "whole_after_ps" in data.files else -1.0


def whole_frames(leg_dir: Path | str, index: int) -> dict | None:
    """The whole system at the frames of trajectory ``index`` that it holds (positions, velocities, boxes, time_ps;
    ``sampling.record_whole_system_frames``), or None for a file without them."""
    path = trajectory_file(leg_dir, index)
    if not path.exists():
        return None
    with np.load(path) as data:
        if any(key not in data.files for key in WHOLE_ARRAYS):
            return None
        return {key[len("whole_"):]: np.asarray(data[key]) for key in WHOLE_ARRAYS}


def whole_system_file(leg_dir: Path | str, index: int) -> Path:
    """The file of trajectory ``index`` of a leg obtained again with the whole system at its frames
    (``lambda_schedule.start_well``, for a trajectory whose own file holds the frames of the solute alone): the
    same MD, of the same start, seeds and settings, written beside the trajectory, which is left as it is."""
    return Path(leg_dir) / DIRECTORY / f"whole_system_{int(index)}.npz"


def whole_system_after_ps(path: Path | str) -> float | None:
    """The time (ps) after which the trajectory file ``path`` stored the whole system at its frames (-1 for a file
    that does not say); None for a file without such frames, or none. Reads the names of the arrays and that number
    alone. A file that holds positions, cells and times and no velocities is one with such frames
    (:func:`whole_system_frame`)."""
    path = Path(path)
    if not path.exists():
        return None
    with np.load(path) as data:
        if any(key not in data.files for key in WHOLE_ARRAYS if key != "whole_velocities"):
            return None
        return float(data["whole_after_ps"]) if "whole_after_ps" in data.files else -1.0


def whole_system_frames(path: Path | str, atoms) -> dict:
    """The frames of the whole system in the trajectory file ``path`` (:func:`whole_system_after_ps`), for choosing
    one of them: their times (``time_ps``), the positions of ``atoms`` in every frame (``positions``) and the cell
    of every frame (``boxes``)."""
    with np.load(Path(path)) as data:
        return {"time_ps": np.asarray(data["whole_time_ps"], dtype=float),
                "positions": np.asarray(data["whole_positions"])[:, np.asarray(atoms, dtype=int)],
                "boxes": np.asarray(data["whole_boxes"], dtype=float)}


def whole_system_frame(path: Path | str, frame: int) -> dict:
    """Frame ``frame`` of the whole system in the trajectory file ``path`` (:func:`whole_system_frames`):
    ``positions`` (nm), ``box`` (nm) and ``velocities`` (nm/ps), None for a file that stored none: no velocities
    are made up here. With the ``timestep_fs`` and the ``backend`` the trajectory ended with and its ``notes`` (a
    trajectory that was repeated at 2 fs, or on stock OpenMM, says so)."""
    with np.load(Path(path)) as data:
        return {"positions": np.asarray(data["whole_positions"][int(frame)], dtype=float),
                "velocities": np.asarray(data["whole_velocities"][int(frame)], dtype=float)
                if "whole_velocities" in data.files else None,
                "box": np.asarray(data["whole_boxes"][int(frame)], dtype=float),
                "timestep_fs": float(data["timestep_fs"]), "backend": str(data["backend"]),
                "notes": [str(note) for note in json.loads(str(data["notes"]))] if "notes" in data.files else []}


def end_state(leg_dir: Path | str, index: int) -> dict | None:
    """The last configuration of trajectory ``index`` of a leg, of the whole system: ``positions`` (nm),
    ``velocities`` (nm/ps) and ``box`` (nm), with the ``timestep_fs`` and the ``backend`` the trajectory ended
    with (a trajectory that was repeated at 2 fs, or on stock OpenMM, says so). None for a file of a version that
    stored the frames alone: no configuration is made up for it."""
    with np.load(trajectory_file(leg_dir, index)) as data:
        if any(key not in data.files for key in END_ARRAYS):
            return None
        return {"positions": np.asarray(data["end_positions"], dtype=float),
                "velocities": np.asarray(data["end_velocities"], dtype=float),
                "box": np.asarray(data["end_box"], dtype=float),
                "timestep_fs": float(data["timestep_fs"]), "backend": str(data["backend"])}


def trajectory_seeds(seed: int, index: int) -> tuple[int, int]:
    """The seeds of the integrator and of the barostat of trajectory ``index`` of a leg with
    ``seed``: never zero, which the cuPotential plugin reads as "a new seed every time"."""
    base = int(seed) + SEED_OFFSET
    return stream_seed(base, 0, index, INTEGRATOR_STREAM), stream_seed(base, 0, index, BAROSTAT_STREAM)


def start_digest(positions, velocities, box) -> str:
    """What identifies the configuration the trajectories start from: a trajectory of another
    start (a pre-equilibration that was made again) is not one of this leg."""
    digest = hashlib.sha256()
    for array in (positions, velocities, box):
        digest.update(np.ascontiguousarray(np.asarray(array, dtype=np.float64)).tobytes())
    return digest.hexdigest()


def frame_times_ps(n_frames: int, length_ns: float, frame_interval_ps: float, timestep_fs: float) -> np.ndarray:
    """The time of every frame of an MD of ``length_ns`` (ps from its start): one after every frame
    interval and one at the end, in whole MD steps (:func:`cufep.steps.md_steps`)."""
    from cufep.steps import md_steps

    steps, per_frame = md_steps(length_ns * 1000.0, timestep_fs), md_steps(frame_interval_ps, timestep_fs)
    return np.array([min((i + 1) * per_frame, steps) * float(timestep_fs) / 1000.0 for i in range(int(n_frames))])


@dataclass
class TrajectoryTask:
    """One trajectory to run: everything its process needs."""

    index: int
    path: str
    system_xml: str
    positions: np.ndarray
    velocities: np.ndarray
    box: np.ndarray
    frame_atoms: list[int]
    settings: EquilibrationSettings        # production_ns is the length of the trajectory
    timestep_fs: float                     # the time step to begin with
    made_with: dict                        # the record of what the trajectory is made from
    cpu_threads: int = 2
    mps_thread_percentage: int | None = None
    notes: list[str] = field(default_factory=list)       # what happened to it before it ran (a repeat)

    @property
    def what(self) -> str:
        return f"MD {self.index} for the restraint"


def run_trajectory(task: TrajectoryTask, device, log=print) -> dict:
    """Run one trajectory and publish its file; returns what the log of the leg says about it."""
    import openmm as mm

    system = mm.XmlSerializer.deserialize(task.system_xml)
    seed, barostat_seed = trajectory_seeds(task.settings.seed, task.index)
    start = (np.asarray(task.positions), np.asarray(task.velocities), np.asarray(task.box))

    def lowered(dt: float, why) -> None:
        # kept beside the trajectory as it is lowered, before the MD at the new step: whatever ends this process
        # later (the MPS server takes no Context of it, the runner stops it), a new process of the leg begins at the
        # step it reached (reviews of a0b838d and 2f195c1: it went back to 4 fs, and of two only one was kept)
        keep_the_lowered_step(replace(task, timestep_fs=dt, notes=[
            *task.notes, f"{task.what} was lowered to {dt:g} fs after an unstable run at {float(task.timestep_fs):g} "
                         f"fs ({str(why)[:200]})"]))

    try:
        result = with_time_step_recovery(
            lambda dt: unrestrained_md(system, start, task.frame_atoms, task.settings, dt, device, log,
                                       what=task.what, seed=seed, barostat_seed=barostat_seed),
            task.timestep_fs, log, what=task.what, on_lowered=lowered)
    except NewProcessNeeded as exc:
        if not needs_a_new_process(exc):
            raise                                   # refused by the MPS server: the leg goes on in a new process
        # an error after which this process cannot use the GPU again: that the trajectory is made once more in a new
        # process at the lowered step is kept beside it here, as it fails, whatever happens to the process of the leg
        # (review of 16f5af5: the answer of this process was not read when another ended the stage first)
        if _at_the_lowered_step(as_recorded(task), str(exc)) is None:
            raise TrajectoryError(f"{task.what} failed with an error after which its process could not use the GPU "
                                  f"again, and it was made again in a new process once already ({GIVEN_UP}): "
                                  f"{exc}") from exc
        raise
    notes = [*task.notes, *result.notes]
    times = frame_times_ps(result.frames.shape[0], task.settings.production_ns, task.settings.frame_interval_ps,
                           result.timestep_fs)
    # with the frames of the atoms that are analysed: the last configuration of the whole system (positions,
    # velocities, cell), which the alchemical run of the leg can go on from (:func:`end_state`)
    publish_npz(Path(task.path), frames=result.frames, frame_boxes=result.frame_boxes,
                frame_atoms=np.array(result.frame_atoms), time_ps=times, timestep_fs=result.timestep_fs,
                simulated_ns=result.simulated_ns, backend=result.backend, notes=json.dumps(notes),
                made_with=json.dumps(task.made_with),
                end_positions=np.asarray(result.positions, dtype=np.float64),
                end_velocities=np.asarray(result.velocities, dtype=np.float64),
                end_box=np.asarray(result.box, dtype=np.float64),
                **({} if result.whole is None else {f"whole_{key}": value for key, value in result.whole.items()}),
                # the time after which the whole system was stored (restraints.interactions.discard_ns of the run)
                **({} if result.whole is None else {"whole_after_ps": float(task.settings.whole_frames_after_ps)}))
    return {"index": int(task.index), "backend": result.backend, "timestep_fs": float(result.timestep_fs),
            "frames": int(result.frames.shape[0]), "notes": notes}


def _trajectory_process(conn, task: TrajectoryTask, device, parent_pid: int) -> None:
    """Entry point of the process of one trajectory."""
    worker_environment(task.cpu_threads, task.mps_thread_percentage, parent_pid)
    try:
        summary = run_trajectory(task, device, lambda line: conn.send(("log", line)))
        conn.send(("done", summary))
    except Exception as exc:  # noqa: BLE001 - every failure is reported to the job
        try:
            # (a time step lowered here and not gone on with is kept beside the trajectory by run_trajectory)
            conn.send(("error", f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=6)}"))
        except Exception:  # noqa: BLE001
            pass
    finally:
        conn.close()


def published_summary(task: TrajectoryTask) -> dict | None:
    """What :func:`run_trajectory` returns for a trajectory whose file is there, made by this task; None
    without such a file. The file is published in one step when the trajectory is complete, so a process
    that ends between that step and its last word has done its work (review of eb6f89f: the trajectory was
    run again on stock OpenMM over the file, or the stage ended with ``backend.fallback: none``)."""
    path = Path(task.path)
    if not path.exists():
        return None
    try:
        with np.load(path) as data:
            if json.loads(str(data["made_with"])) != json.loads(json.dumps(task.made_with)):
                return None
            return {"index": int(task.index), "backend": str(data["backend"]),
                    "timestep_fs": float(data["timestep_fs"]), "frames": int(data["frames"].shape[0]),
                    "notes": list(json.loads(str(data["notes"])))}
    except (OSError, ValueError, KeyError):
        return None


def _once_more(task: TrajectoryTask) -> TrajectoryTask | None:
    """The task of a trajectory whose process died, to be run once more in a new process on the same backend;
    None if it was run once more already. It is not run on stock OpenMM (the owner's decision of 2026-12-15: a
    failure during the calculation is not one of the plugin)."""
    note = f"the process of {task.what} ended without a result on {task.settings.md_backend}; it was run once " \
           "more on the same backend"
    if note in task.notes:
        return None
    return replace(task, notes=[*task.notes, note])


def _at_the_lowered_step(task: TrajectoryTask, error: str) -> TrajectoryTask | None:
    """The task of a trajectory whose process reported an error after which it could not use the GPU again (a fault
    of a kernel of the plugin, which is how a blow-up shows there), to be made once more in a new process on the
    same backend at the lowered time step, as an unstable plain MD is (review of b5f706b: the 2 fs were tried in the
    process whose CUDA had failed); None if it was made so once already."""
    lowered = min(float(task.timestep_fs), LOWERED_TIMESTEP_FS)
    note = (f"{task.what} failed on {task.settings.md_backend} at {float(task.timestep_fs):g} fs with an error after "
            f"which its process could not use the GPU again; it was made again in a new process at {lowered:g} fs")
    if any(n.startswith(f"{task.what} failed on ") and "made again in a new process" in n for n in task.notes):
        return None
    again = replace(task, timestep_fs=lowered, notes=[*task.notes, f"{note} ({error.splitlines()[0][:200]})"])
    # kept beside the file of the trajectory, so that a new process of the leg makes it at that step too and counts
    # this attempt (review of 7da8871: it went back to 4 fs when the leg was started again)
    keep_the_lowered_step(again)
    return again


def keep_the_lowered_step(task: TrajectoryTask) -> None:
    """Keep the time step and the notes of ``task`` beside the file of its trajectory (:func:`lowered_step_record`),
    for a new process of the leg (:func:`as_recorded`)."""
    lowered_step_record(task.path).parent.mkdir(parents=True, exist_ok=True)
    publish_text(lowered_step_record(task.path), json.dumps({"made_with": json.loads(json.dumps(task.made_with)),
                                                             "timestep_fs": float(task.timestep_fs),
                                                             "notes": list(task.notes)}))


def lowered_step_record(path) -> Path:
    """Where the lowered time step of the trajectory whose file is ``path`` is kept (:func:`_at_the_lowered_step`)."""
    return Path(path).with_name(Path(path).stem + ".lowered.json")


def as_recorded(task: TrajectoryTask) -> TrajectoryTask:
    """``task`` as a process of the leg before left it, where the record beside its file (:func:`lowered_step_record`)
    is of the same trajectory (``made_with``): at the time step it was made again at (never above the one the task
    begins with) and with the notes of that, also where the time step is the same (a trajectory that began at 2 fs:
    review of 502b183, the notes that say it was made again once were lost); else as it is. A trajectory that was made
    again so once is not made again for the same error a second time, in this process of the leg or in another."""
    try:
        record = json.loads(lowered_step_record(task.path).read_text())
    except (OSError, ValueError):
        return task
    if not isinstance(record, dict) or record.get("made_with") != json.loads(json.dumps(task.made_with)):
        return task
    lowered = min(float(record.get("timestep_fs", task.timestep_fs)), float(task.timestep_fs))
    # the notes of the record, and those of the task it has not (the history of the attempts made in this process of
    # the leg after the record was written; review of 16f5af5: a trajectory run once more began at 4 fs again)
    kept = list(record.get("notes") or [])
    return replace(task, timestep_fs=lowered, notes=kept + [note for note in task.notes if note not in kept])


def _made_again(task: TrajectoryTask) -> int:
    """How often ``task`` was made again in a new process after an error after which its process could not use the
    GPU again, as its notes say (:func:`_at_the_lowered_step`)."""
    return sum(n.startswith(f"{task.what} failed on ") and "made again in a new process" in n for n in task.notes)


def _again_after_a_fault(task: TrajectoryTask, error: str) -> TrajectoryTask | None:
    """The task of a trajectory whose process reported an error after which it could not use the GPU again: as its
    process recorded it as it failed (:func:`run_trajectory`), or recorded here where it did not; None if it was made
    again so once already."""
    current = as_recorded(task)
    if _made_again(current) > _made_again(task):
        return current
    return _at_the_lowered_step(current, error)


def run_trajectories(tasks: list[TrajectoryTask], devices: list, log=print, inline: bool = False,
                     poll_seconds: float = 0.05) -> list[dict]:
    """Run every task and return their summaries in the order of the tasks.

    With ``inline``, or without a GPU and with fewer than two entries in ``devices`` or tasks, the trajectories
    run one after the other in this process. Otherwise there is one process per entry of ``devices`` at a time (a
    GPU listed n times runs n at once, under NVIDIA MPS), each running one trajectory, until all are done; on a GPU
    a trajectory alone runs in a process of its own too. A process that ends without a result is run once more in
    a new process on the same backend (never on stock OpenMM: the owner's decision of 2026-12-15); one that
    reports an error after which it could not use the GPU again is made once more in a new process at 2 fs (review
    of b5f706b); the note of the trajectory says so. After a second such end, and for any other error that the
    process reports, the others are stopped and :class:`TrajectoryError` is raised. There is no limit on the time
    of a trajectory: its length is a setting.
    """
    # a trajectory that a process of the leg before made again at a lowered time step goes on at it
    tasks = [as_recorded(task) for task in tasks]
    for task in tasks:
        Path(task.path).parent.mkdir(parents=True, exist_ok=True)
    # on a GPU every trajectory runs in a process of its own, also one alone: an error after which a process cannot
    # use the GPU again ends that process only, and the trajectory is made again in a new one (review of b5f706b)
    on_a_gpu = any(device is not None for device in devices)
    if inline or not devices or (not on_a_gpu and (len(devices) < 2 or len(tasks) < 2)):
        device = devices[0] if devices else None
        summaries = []
        for task in tasks:
            summaries.append(run_trajectory(task, device, log))
            lowered_step_record(task.path).unlink(missing_ok=True)      # it has done its work
        return summaries
    def last_word(pipe, wait: float):
        """What a process said of how its trajectory ended, if it has; its lines for the log are passed on."""
        try:
            while pipe.poll(wait):
                message = pipe.recv()
                if message[0] != "log":
                    return message
                log(message[1])
                wait = 0.0
        except (EOFError, OSError):
            return ("died",)
        return None

    ctx = mp.get_context("spawn")
    pending = list(tasks)
    running: dict[int, tuple] = {}                         # position in devices -> (process, pipe, task)
    done: dict[int, dict] = {}

    def answer(task: TrajectoryTask, ended: tuple, device) -> TrajectoryTask | None:
        """What the last word of the process of ``task`` makes of the trajectory: done (None), the task to run again
        (from the record beside it and the history of this process of the leg: review of 16f5af5), or raised."""
        if ended[0] == "done":
            lowered_step_record(task.path).unlink(missing_ok=True)      # it has done its work
            done[task.index] = ended[1]
            return None
        if ended[0] == "error":
            fault = needs_a_new_process(ended[1]) and GIVEN_UP not in ended[1]
            again = _again_after_a_fault(task, ended[1]) if fault else None
            if again is None:
                # made again in a new process already: that the leg is not started again for it (review of
                # ed26a1b: it went back to 4 fs in a new process of the leg, six times in all)
                given_up = f" ({GIVEN_UP})" if fault else ""
                raise TrajectoryError(f"{task.what} failed (device {device}){given_up}: {ended[1]}")
            log(f"{task.what} failed with an error after which its process could not use the GPU again; it is made "
                f"again in a new process at {again.timestep_fs:g} fs")
            keep_the_lowered_step(again)
            return again
        summary = published_summary(task)
        if summary is not None:
            done[task.index] = summary
            return None
        again = _once_more(as_recorded(task))
        if again is None:
            raise TrajectoryError(f"the process of {task.what} ended without a result (device {device})")
        log(f"the process of {task.what} ended without a result; running the trajectory once more")
        # the record beside the trajectory is the one record of its attempts: a process of the leg after this one
        # reads it (review of cba59d4: an attempt held in memory alone was made again after the leg started again)
        keep_the_lowered_step(again)
        return again

    try:
        while pending or running:
            for slot, device in enumerate(devices):
                if slot not in running and pending:
                    task = pending.pop(0)
                    parent, child = ctx.Pipe()
                    process = ctx.Process(target=_trajectory_process, args=(child, task, device, os.getpid()),
                                          daemon=True)
                    process.start()
                    child.close()
                    running[slot] = (process, parent, task)
            for slot in list(running):
                process, pipe, task = running[slot]
                ended = last_word(pipe, poll_seconds)
                if ended is None and not process.is_alive():
                    # it is gone; what it sent between the look at the pipe and this one is still to be read
                    ended = last_word(pipe, 0.0) or ("died",)
                if ended is None:
                    continue
                process.join(15)
                if process.is_alive():
                    # it has said how it ended and does not end: it does not keep its GPU
                    process.kill()
                    process.join(5)
                pipe.close()
                del running[slot]
                again = answer(task, ended, devices[slot])
                if again is not None:
                    pending.insert(0, again)
    except BaseException as ending:
        # the stage ends here: what the other processes have said already counts first (review of 16f5af5: a
        # trajectory whose process had reported the fault began at 4 fs again in the new process of the leg), and a
        # trajectory that failed for good among them (its attempts used up, whatever its error) is what ends the
        # stage, before an error that would start the leg again (reviews of 00ed004 and 7703a82: a second fault, and
        # an MD that failed at every time step, were dropped for a refusal of the MPS server of another trajectory,
        # and the leg was started again). Every cause is told to the log.
        for_good = None
        for slot, (process, pipe, task) in running.items():
            try:
                # as the stage reads a process that has ended (review of 32bf6ba: one that ended without a word was
                # passed over, and a trajectory run once more already was not given up)
                word = last_word(pipe, 0.0)
                if word is None and not process.is_alive():
                    word = last_word(pipe, 0.0) or ("died",)
                if word is not None:
                    answer(task, word, devices[slot])
            except TrajectoryError as exc:
                log(f"{task.what}, read as the stage ends: {str(exc)[:300]}")
                # its own error alone: raised here, it has the error that ends the stage as its context
                exc.__context__ = None
                if for_good is None and not starts_the_leg_again(exc):
                    for_good = exc
            except Exception:  # noqa: BLE001  the error that ends the stage is the one raised
                pass
        if for_good is not None and isinstance(ending, Exception) and starts_the_leg_again(ending):
            log(f"the stage ends for good: {str(for_good)[:300]} (also: {str(ending)[:300]})")
            raise for_good from None
        raise
    finally:
        for process, pipe, _task in running.values():
            if process.is_alive():
                process.kill()
            process.join(5)
            pipe.close()
    return [done[task.index] for task in tasks]


@dataclass
class Trajectories:
    """The trajectories of a leg as the analysis reads them."""

    frames: np.ndarray           # all frames x frame atoms x 3 (nm), one trajectory after the other
    boxes: np.ndarray            # all frames x 3 x 3
    frame_atoms: np.ndarray
    trajectory: np.ndarray       # the trajectory of every frame
    time_ps: np.ndarray          # the time of every frame from the start of its trajectory
    backends: list[str]          # the backend that ran each trajectory
    timesteps_fs: list[float]
    notes: list[str]             # of all trajectories, each naming its own

    def after(self, discard_ns: float) -> "Trajectories":
        """The frames whose time is later than ``discard_ns`` ("the first 1 ns of each trajectory is
        discarded"): by the time that was integrated, not by a count of frames, which depends on
        the time step."""
        keep = self.time_ps > float(discard_ns) * 1000.0 + 1e-9
        return replace(self, frames=self.frames[keep], boxes=self.boxes[keep], trajectory=self.trajectory[keep],
                       time_ps=self.time_ps[keep])


def read_trajectories(leg_dir: Path | str, n: int) -> Trajectories:
    """The ``n`` trajectories of a leg, in their order."""
    frames, boxes, which, times, backends, timesteps, notes = [], [], [], [], [], [], []
    frame_atoms = None
    for k in range(int(n)):
        with np.load(trajectory_file(leg_dir, k)) as data:
            atoms = np.asarray(data["frame_atoms"], dtype=int)
            if frame_atoms is not None and not np.array_equal(atoms, frame_atoms):
                raise TrajectoryError(
                    f"{trajectory_file(leg_dir, k)} holds other atoms than the trajectories before it")
            frame_atoms = atoms
            frames.append(np.asarray(data["frames"]))
            boxes.append(np.asarray(data["frame_boxes"]))
            times.append(np.asarray(data["time_ps"], dtype=float))
            which.append(np.full(frames[-1].shape[0], k, dtype=int))
            backends.append(str(data["backend"]))
            timesteps.append(float(data["timestep_fs"]))
            # a note that does not name its trajectory (the lowered time step) is given its name
            notes += [note if "for the restraint" in note else f"MD {k} for the restraint: {note}"
                      for note in json.loads(str(data["notes"]))]
    return Trajectories(np.concatenate(frames), np.concatenate(boxes), frame_atoms, np.concatenate(which),
                        np.concatenate(times), backends, timesteps, notes)
