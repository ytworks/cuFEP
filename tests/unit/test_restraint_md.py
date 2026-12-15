"""The trajectories from which a restraint is chosen: what each one is, and how they are run."""
import json

import numpy as np
import openmm as mm
import pytest
from conftest import lj_particles

from cufep.sampling import restraint_md
from cufep.sampling.equilibrate import EquilibrationSettings


def tasks_in(directory, n=2, **changes):
    """``n`` short trajectories of the eight particles on the Reference platform."""
    system, positions, box = lj_particles()
    values = dict(production_ns=0.0005, frame_interval_ps=0.2, platform="Reference", precision="double",
                  timestep_fs=4.0, seed=11, md_backend="openmm")
    values.update(changes)
    settings = EquilibrationSettings(**values)
    velocities = np.zeros_like(positions)
    return [restraint_md.TrajectoryTask(
        index=k, path=str(restraint_md.trajectory_file(directory, k)), system_xml=mm.XmlSerializer.serialize(system),
        positions=positions, velocities=velocities, box=box, frame_atoms=list(range(1, 8)), settings=settings,
        timestep_fs=float(settings.timestep_fs),
        made_with={"length_ns": settings.production_ns, "trajectory": k,
                   "start": restraint_md.start_digest(positions, velocities, box)}) for k in range(n)]


def test_a_trajectory_is_one_file_with_its_frames_their_times_and_what_made_it(tmp_path):
    """0.5 ps at 4 fs with a frame every 0.2 ps: 125 steps, frames after 50, 100 and 125 steps."""
    lines = []
    (summary,) = restraint_md.run_trajectories(tasks_in(tmp_path, n=1), [None], lines.append)
    assert summary == {"index": 0, "backend": "openmm", "timestep_fs": 4.0, "frames": 3, "notes": []}
    with np.load(restraint_md.trajectory_file(tmp_path, 0)) as data:
        assert data["frames"].shape == (3, 7, 3) and data["frame_boxes"].shape == (3, 3, 3)
        assert data["frame_atoms"].tolist() == list(range(1, 8))
        assert data["time_ps"].tolist() == pytest.approx([0.2, 0.4, 0.5])
        assert float(data["simulated_ns"]) == pytest.approx(0.0005) and str(data["backend"]) == "openmm"
        assert json.loads(str(data["made_with"]))["trajectory"] == 0 and json.loads(str(data["notes"])) == []
        # the last configuration of the whole system, which an MD can go on from (plan of 2026-11-30): all eight
        # particles where the frames hold seven, with their velocities and the cell of the last frame
        assert data["end_positions"].shape == (8, 3) and data["end_velocities"].shape == (8, 3)
        assert np.allclose(data["end_box"], data["frame_boxes"][-1], atol=1e-6)
        apart = (data["end_positions"][1:8] - data["frames"][-1]) @ np.linalg.inv(data["end_box"])
        assert np.allclose(apart, np.round(apart), atol=1e-5)          # the same particles, up to whole cells
        assert np.all(np.isfinite(data["end_velocities"])) and np.any(data["end_velocities"] != 0.0)
        kept = {key: data[key] for key in data.files}
    assert not list(restraint_md.trajectory_file(tmp_path, 0).parent.glob(".*"))        # nothing half written
    end = restraint_md.end_state(tmp_path, 0)
    assert np.array_equal(end["positions"], kept["end_positions"]) and np.array_equal(end["box"], kept["end_box"])
    assert np.array_equal(end["velocities"], kept["end_velocities"])
    assert (end["timestep_fs"], end["backend"]) == (4.0, "openmm")
    # a file of a version that stored the frames alone has no such configuration, and none is made up for it
    np.savez(restraint_md.trajectory_file(tmp_path, 0),
             **{key: value for key, value in kept.items() if not key.startswith("end_")})
    assert restraint_md.end_state(tmp_path, 0) is None


def test_the_trajectories_differ_by_their_random_numbers_only_wherever_they_run(tmp_path):
    """Trajectory k has the streams of the leg's seed and k: the same frames whether the
    trajectories run one after the other in the job or each in a process of its own, and other
    frames than every other trajectory from the first frame on."""
    in_turn, in_processes = tmp_path / "turn", tmp_path / "processes"
    restraint_md.run_trajectories(tasks_in(in_turn, n=3), [None], lambda line: None)
    restraint_md.run_trajectories(tasks_in(in_processes, n=3), [None, None], lambda line: None)
    one, other = restraint_md.read_trajectories(in_turn, 3), restraint_md.read_trajectories(in_processes, 3)
    assert np.array_equal(one.frames, other.frames) and np.array_equal(one.boxes, other.boxes)
    assert one.trajectory.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    first = [one.frames[one.trajectory == k][0] for k in range(3)]
    assert not np.allclose(first[0], first[1]) and not np.allclose(first[1], first[2])
    # a leg of another seed has other trajectories; no seed of a stream is zero
    restraint_md.run_trajectories(tasks_in(tmp_path / "seed", n=1, seed=12), [None], lambda line: None)
    assert not np.allclose(restraint_md.read_trajectories(tmp_path / "seed", 1).frames[0], first[0])
    assert all(s > 0 for k in range(8) for s in restraint_md.trajectory_seeds(0, k))
    assert len({restraint_md.trajectory_seeds(5, k) for k in range(8)}) == 8


@pytest.mark.parametrize("timestep_fs,frames,analysed", [(4.0, 300, 200), (3.0, 301, 201)])
def test_the_frames_of_the_first_part_are_left_out_by_their_time(timestep_fs, frames, analysed):
    """3 ns with a frame every 10 ps and the first 1 ns left out: 300 frames at 4 fs, of which 200
    are later than 1 ns. At 3 fs a frame interval is 3333 steps, 9.999 ps, so that there are 301
    frames and 201 of them are later than 1 ns: the time decides, not a count of frames."""
    from cufep.steps import frames_of

    assert frames_of(3000.0, 10.0, timestep_fs) == frames
    times = restraint_md.frame_times_ps(frames, 3.0, 10.0, timestep_fs)
    assert times[-1] == pytest.approx(3000.0) and np.all(np.diff(times) > 0)
    whole = restraint_md.Trajectories(frames=np.zeros((2 * frames, 1, 3)), boxes=np.zeros((2 * frames, 3, 3)),
                                      frame_atoms=np.array([0]), trajectory=np.repeat([0, 1], frames),
                                      time_ps=np.concatenate([times, times]), backends=["openmm"] * 2,
                                      timesteps_fs=[timestep_fs] * 2, notes=[])
    kept = whole.after(1.0)
    assert kept.frames.shape[0] == 2 * analysed and np.all(kept.time_ps > 1000.0)
    assert np.count_nonzero(kept.trajectory == 0) == analysed
    assert whole.after(0.0).frames.shape[0] == 2 * frames


def test_a_trajectory_runs_on_the_backend_of_the_leg_and_a_failure_there_is_not_repeated_on_stock_openmm(
        tmp_path, other_backend):
    """The backend of the leg runs a trajectory; a run that fails there is repeated at 2 fs on the same backend and
    never on stock OpenMM (the owner's decision of 2026-12-15, issue #37), whatever ``backend.fallback`` says."""
    restraint_md.run_trajectories(tasks_in(tmp_path / "plugin", n=1, md_backend="cupotential"), [None],
                                  lambda line: None)
    assert restraint_md.read_trajectories(tmp_path / "plugin", 1).backends == ["cupotential"]
    assert other_backend.contexts == 1
    other_backend.fail = True
    lines = []
    with pytest.raises(Exception, match="the plugin stopped"):
        restraint_md.run_trajectories(tasks_in(tmp_path / "failed", n=1, md_backend="cupotential"), [None],
                                      lines.append)
    assert lines == ["MD 0 for the restraint at 4 fs failed: the plugin stopped",
                     "MD 0 for the restraint at 2 fs failed: the plugin stopped"]
    assert not restraint_md.trajectory_file(tmp_path / "failed", 0).exists()      # stock OpenMM would have run it


def test_an_unstable_trajectory_is_repeated_at_2_fs_and_its_file_says_so(tmp_path, monkeypatch):
    from cufep.sampling import equilibrate

    run = equilibrate._production

    def production(system, backend, start, frame_atoms, settings, dt_fs, *args, **kwargs):
        if dt_fs > 2.0:
            raise equilibrate.EquilibrationError("energy became non-finite during the pre-equilibration MD")
        return run(system, backend, start, frame_atoms, settings, dt_fs, *args, **kwargs)

    monkeypatch.setattr(equilibrate, "_production", production)
    (summary,) = restraint_md.run_trajectories(tasks_in(tmp_path, n=1), [None], lambda line: None)
    read = restraint_md.read_trajectories(tmp_path, 1)
    assert summary["timestep_fs"] == 2.0 and read.timesteps_fs == [2.0]
    assert read.notes == ["MD 0 for the restraint: time step lowered automatically to 2 fs after an unstable run at "
                          "4 fs"]
    assert read.time_ps.tolist() == pytest.approx([0.2, 0.4, 0.5])


def test_a_process_that_reports_an_error_stops_the_others_and_one_that_dies_is_run_once_more_on_its_backend(
        tmp_path, monkeypatch):
    """An error in the process of a trajectory ends the stage with what it said. A process that ends without a word
    is run once more in a new process on the same backend, never on stock OpenMM (the owner's decision of
    2026-12-15), and its note says so; a second such end ends the stage."""
    broken = tasks_in(tmp_path / "broken", n=2)
    broken[1].system_xml = "<not a system/>"
    with pytest.raises(restraint_md.TrajectoryError, match="MD 1 for the restraint failed"):
        restraint_md.run_trajectories(broken, [None, None], lambda line: None)

    # what the job does when a process has died, without killing one: the task it runs next
    task = tasks_in(tmp_path / "died", n=1, md_backend="cupotential")[0]
    again = restraint_md._once_more(task)
    assert again.settings.md_backend == "cupotential" and again.index == task.index and again.path == task.path
    assert again.notes == ["the process of MD 0 for the restraint ended without a result on cupotential; it was run "
                           "once more on the same backend"]
    assert restraint_md._once_more(again) is None                                    # once only


def test_a_process_that_dies_is_seen_and_its_trajectory_is_run_again(tmp_path, monkeypatch):
    """A process killed in the middle of its trajectory (as a crash of the plugin ends it): the job
    notices, and runs the trajectory once more in a new process on the same backend (never on stock OpenMM)."""
    import multiprocessing as mp
    import os
    import signal

    tasks = tasks_in(tmp_path, n=2, md_backend="cupotential", production_ns=0.004)
    started = []
    context = mp.get_context("spawn")
    make = context.Process

    class KilledOnce:
        """A process; the first one of trajectory 0 is killed as soon as it has started."""

        def __init__(self, target=None, args=(), daemon=None):
            self.inner = make(target=target, args=args, daemon=daemon)
            self.task = args[1]

        def start(self):
            self.inner.start()
            started.append((self.task.index, self.task.settings.md_backend))
            if started.count((0, "cupotential")) == 1 and self.task.index == 0 \
                    and self.task.settings.md_backend == "cupotential":
                os.kill(self.inner.pid, signal.SIGKILL)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    class Context:
        Pipe = staticmethod(context.Pipe)
        Process = KilledOnce

    monkeypatch.setattr(restraint_md.mp, "get_context", lambda method: Context)
    lines = []
    # the plugin is not in the processes (no fixture reaches them): "cupotential" cannot run there, which is found
    # before each run, and stock OpenMM runs the trajectories; trajectory 0 is the one whose process died, and its
    # task is run once more as it was, on the backend of the leg
    summaries = restraint_md.run_trajectories(tasks, [None, None], lines.append)
    assert started.count((0, "cupotential")) == 2 and (0, "openmm") not in started
    assert "the process of MD 0 for the restraint ended without a result; running the trajectory once more" in lines
    assert summaries[0]["notes"][0] == ("the process of MD 0 for the restraint ended without a result on cupotential; "
                                        "it was run once more on the same backend")
    assert restraint_md.read_trajectories(tmp_path, 2).frames.shape[0] == 2 * 20


class _Pipes:
    """The two ends of a pipe without a process: what is sent into one end is read at the other."""

    def __init__(self):
        self.messages, self.other = [], None

    @classmethod
    def pair(cls):
        parent, child = cls(), cls()
        parent.other, child.other = child, parent
        return parent, child

    def send(self, message):
        self.other.messages.append(message)

    def poll(self, timeout=0.0):
        return bool(self.messages)

    def recv(self):
        return self.messages.pop(0)

    def close(self):
        pass


def test_a_result_sent_as_the_process_ends_is_read_and_a_process_that_does_not_end_is_stopped(tmp_path, monkeypatch):
    """Review of f5a77ce (P3, found by reading). A process that sends its result and ends between the job's look
    at its pipe and its look at the process was taken as one that died: its trajectory was run again on stock
    OpenMM, or the stage ended ("ended without a result"). And a process that has sent its result and does not
    end within the time it is given was forgotten, with its GPU: it is stopped."""
    tasks = tasks_in(tmp_path, n=2)
    made = []

    class Process:
        """Trajectory 0: its result arrives after the look at the pipe, and it is gone at the look at the
        process. Trajectory 1: its result is there at once, and it does not end unless it is killed."""

        def __init__(self, target=None, args=(), daemon=None):
            self.pipe, self.task, self.killed, self.sent = args[0], args[1], False, False
            made.append(self)

        def start(self):
            if self.task.index == 1:
                self.pipe.send(("done", {"index": 1}))

        def is_alive(self):
            if self.task.index == 0:
                if not self.sent:
                    self.pipe.send(("log", "a line of MD 0"))
                    self.pipe.send(("done", {"index": 0}))
                    self.sent = True
                return False
            return not self.killed

        def join(self, timeout=None):
            pass

        def kill(self):
            self.killed = True

    class Context:
        Pipe = staticmethod(_Pipes.pair)

    Context.Process = Process
    monkeypatch.setattr(restraint_md.mp, "get_context", lambda method: Context)
    lines = []
    assert restraint_md.run_trajectories(tasks, [None, None], lines.append) == [{"index": 0}, {"index": 1}]
    assert lines == ["a line of MD 0"]
    assert [process.killed for process in made] == [False, True] and len(made) == 2


def test_a_trajectory_that_was_published_before_its_process_ended_is_not_run_again(tmp_path, monkeypatch):
    """Review of eb6f89f (P1). A process that ends after it has published its trajectory and before it has
    said so was taken for one whose backend failed: the trajectory was run again on stock OpenMM over the
    file, or the stage ended (``backend.fallback: none``). The file is complete when it is there."""
    tasks = tasks_in(tmp_path, n=2, fallback="none")
    started = []

    class Process:
        """It runs its trajectory where it is made, and is gone without a word."""

        def __init__(self, target=None, args=(), daemon=None):
            self.task = args[1]

        def start(self):
            started.append(self.task.index)
            restraint_md.run_trajectory(self.task, None, lambda line: None)

        def is_alive(self):
            return False

        def join(self, timeout=None):
            pass

        def kill(self):
            pass

    class Context:
        Pipe = staticmethod(_Pipes.pair)

    Context.Process = Process
    monkeypatch.setattr(restraint_md.mp, "get_context", lambda method: Context)
    summaries = restraint_md.run_trajectories(tasks, [None, None], lambda line: None)
    assert started == [0, 1]                                    # none was run again
    assert [(s["index"], s["backend"], s["frames"], s["notes"]) for s in summaries] == [(0, "openmm", 3, []),
                                                                                        (1, "openmm", 3, [])]
    # a file of another task (other settings, another start) is not this trajectory
    other = tasks_in(tmp_path, n=1, production_ns=0.001)[0]
    assert restraint_md.published_summary(other) is None and restraint_md.published_summary(tasks[0])["frames"] == 3


def test_a_trajectory_of_a_bilayer_system_has_the_membrane_barostat_and_no_restraints(tmp_path, monkeypatch):
    """The trajectories of a system in a bilayer run with the barostat of the leg, the membrane
    one, at the temperature, pressure and frequency of the settings, with no force that holds
    atoms; and they do not report on the bilayer as its equilibration does."""
    import openmm.unit as unit

    from cufep.sampling import equilibrate

    made = equilibrate._context
    contexts = []

    def keep(*args, **kwargs):
        context, integrator = made(*args, **kwargs)
        contexts.append((context, integrator))
        return context, integrator

    monkeypatch.setattr(equilibrate, "_context", keep)
    lines = []
    tasks = tasks_in(tmp_path, n=1, barostat="membrane", bilayer_report=False, temperature_K=310.0, pressure_bar=2.0,
                     barostat_frequency=5, friction_per_ps=0.5, restrained_atoms=[0, 1], wall_atoms=[2],
                     wall_half_width_nm=1.0)
    restraint_md.run_trajectories(tasks, [None], lines.append)
    (context, integrator), = contexts
    forces = context.getSystem().getForces()
    barostat, = [f for f in forces if isinstance(f, mm.MonteCarloMembraneBarostat)]
    assert barostat.getFrequency() == 5
    assert barostat.getDefaultPressure().value_in_unit(unit.bar) == pytest.approx(2.0)
    assert barostat.getDefaultTemperature().value_in_unit(unit.kelvin) == pytest.approx(310.0)
    assert not [f for f in forces if isinstance(f, (mm.CustomExternalForce, mm.MonteCarloBarostat))]
    assert integrator.getTemperature().value_in_unit(unit.kelvin) == pytest.approx(310.0)
    assert integrator.getFriction().value_in_unit(unit.picosecond ** -1) == pytest.approx(0.5)
    seed, barostat_seed = restraint_md.trajectory_seeds(11, 0)
    assert integrator.getRandomNumberSeed() == seed and barostat.getRandomNumberSeed() == barostat_seed
    assert lines == []


def test_the_length_of_a_stored_trajectory_is_compared_in_whole_steps(tmp_path):
    """Review of 877ab88 (P2). 0.400002 ns at 4 fs is 100000.5 steps, which the MD rounds to 100000: the file it
    wrote holds 0.39999999999999997 ns, and the check of a stored trajectory, which compared the two times with
    half a step of tolerance, refused it for holding less than was asked. Both are counted in steps."""
    from cufep.workflow import WorkflowError, check_restraint_md_file

    made_with = {"length_ns": 0.400002, "timestep_fs": 4.0, "trajectory": 0}
    np.savez(tmp_path / "t.npz", made_with=json.dumps(made_with), simulated_ns=100000 * 4.0 * 1.0e-6, timestep_fs=4.0)
    check_restraint_md_file(tmp_path / "t.npz", 0, made_with, lambda line: None)
    np.savez(tmp_path / "short.npz", made_with=json.dumps(made_with), simulated_ns=99999 * 4.0 * 1.0e-6,
             timestep_fs=4.0)
    with pytest.raises(WorkflowError, match="holds 399.996 ps where 400.002 ps are asked for"):
        check_restraint_md_file(tmp_path / "short.npz", 0, made_with, lambda line: None)



def test_a_trajectory_whose_process_cannot_use_the_gpu_again_is_made_in_a_new_process_at_2_fs(tmp_path, monkeypatch):
    """Review of b5f706b (P1): the process of a trajectory that reported the fault of a kernel of the plugin (719,
    after which a process cannot use CUDA again) ended the stage; and in the process itself the repeat at 2 fs met
    the same fault. Such a trajectory is made once more in a new process at 2 fs, on the same backend, and its
    note says so; a second such end ends the stage."""
    import job_doubles

    monkeypatch.setattr(restraint_md, "_trajectory_process", job_doubles.trajectory_process_double)
    tasks = tasks_in(tmp_path, n=2, production_ns=0.004)
    lines = []
    summaries = restraint_md.run_trajectories(tasks, [None, None], lines.append)
    assert [s["timestep_fs"] for s in summaries] == [2.0, 2.0]
    assert summaries[0]["notes"][0].startswith("MD 0 for the restraint failed on openmm at 4 fs with an error after "
                                               "which its process could not use the GPU again; it was made again in a "
                                               "new process at 2 fs")
    assert sum("made again in a new process at 2 fs" in line for line in lines) == 2
    again = restraint_md._at_the_lowered_step(tasks[0], "CUDA_ERROR_LAUNCH_FAILED")
    assert again.timestep_fs == 2.0 and restraint_md._at_the_lowered_step(again, "CUDA_ERROR_LAUNCH_FAILED") is None


def test_a_trajectory_that_fails_in_its_new_process_too_does_not_start_the_leg_again(tmp_path, monkeypatch):
    """Review of ed26a1b (P2): a trajectory whose process met the fault at 4 fs and, made again in a new process,
    at 2 fs too ended the stage with an error that named the fault, so the leg was started again in a new process
    and made it at 4 fs and 2 fs again (six times in all). The error says now that it was given up, and the leg is
    not started again for it."""
    import job_doubles

    from cufep.backends.base import GIVEN_UP, starts_the_leg_again

    monkeypatch.setattr(restraint_md, "_trajectory_process", job_doubles.trajectory_process_always_faults)
    with pytest.raises(restraint_md.TrajectoryError, match="given to new workers as often as it may be") as caught:
        restraint_md.run_trajectories(tasks_in(tmp_path, n=2, production_ns=0.004), [None, None], lambda line: None)
    assert GIVEN_UP in str(caught.value) and "CUDA_ERROR_LAUNCH_FAILED" in str(caught.value)
    assert not starts_the_leg_again(caught.value)


def test_a_trajectory_lowered_to_2_fs_stays_there_when_its_process_is_refused_and_the_leg_starts_again(
        tmp_path, monkeypatch):
    """Review of 7da8871 (P2): a trajectory that met the fault at 4 fs was made again at 2 fs in a new process; the
    MPS server refused that process, the leg was started again in a new process and the trajectory was made at 4 fs
    again (three pairs of 4 and 2 fs with one seed). The process of a trajectory makes a refused Context again in
    itself (cufep.sampling.equilibrate.with_time_step_recovery); one refused in all its attempts ends the stage, the
    leg goes on in a new process, and the lowered time step is kept beside the trajectory for that new process."""
    import job_doubles

    from cufep.backends.base import starts_the_leg_again
    from cufep.sampling import hrex

    monkeypatch.setattr(restraint_md, "_trajectory_process", job_doubles.trajectory_process_fault_then_refused)
    monkeypatch.setattr(hrex, "START_WAIT_S", 0.0)
    monkeypatch.setattr(hrex, "START_ATTEMPTS", 3)
    here = restraint_md.trajectory_file(tmp_path, 0).parent
    here.mkdir(parents=True, exist_ok=True)
    (here / "refuse").write_text("")
    lines = []
    with pytest.raises(restraint_md.TrajectoryError, match="CUDA_ERROR_MPS_SERVER_NOT_READY") as caught:
        restraint_md.run_trajectories(tasks_in(tmp_path, n=2, production_ns=0.004), [None, None], lines.append)
    assert starts_the_leg_again(caught.value)                  # the leg goes on in a new process
    first = (here / "asked").read_text().split("\n")
    (here / "asked").unlink()
    (here / "refuse").unlink()
    # the new process of the leg: the same tasks as the leg makes them, at 4 fs; they are made at 2 fs
    summaries = restraint_md.run_trajectories(tasks_in(tmp_path, n=2, production_ns=0.004), [None, None],
                                              lines.append)
    assert [s["timestep_fs"] for s in summaries] == [2.0, 2.0]
    assert sorted((here / "asked").read_text().split()) == ["0", "1", "2", "2"]      # no 4 fs in the new process
    assert "0 4" in first and "1 4" in first and any(line.endswith(" 2") for line in first)
    assert not restraint_md.lowered_step_record(restraint_md.trajectory_file(tmp_path, 0)).exists()


def test_a_trajectory_that_began_at_2_fs_keeps_its_one_new_process_across_processes_of_the_leg(tmp_path):
    """Review of 502b183 (P2): the record of a trajectory made again in a new process was applied only where it
    lowered the time step, so a trajectory that began at 2 fs lost the note that it had been made again once, and a
    new process of the leg made it again a second time. The record is applied for the same trajectory whatever the
    time step."""
    task = tasks_in(tmp_path, n=1, timestep_fs=2.0)[0]
    again = restraint_md._at_the_lowered_step(task, "Exception: Error invoking kernel: CUDA_ERROR_LAUNCH_FAILED (719)")
    assert again.timestep_fs == 2.0 and restraint_md.lowered_step_record(task.path).exists()
    in_a_new_process = restraint_md.as_recorded(tasks_in(tmp_path, n=1, timestep_fs=2.0)[0])
    assert in_a_new_process.notes == again.notes
    assert restraint_md._at_the_lowered_step(in_a_new_process, "CUDA_ERROR_LAUNCH_FAILED") is None
    other = tasks_in(tmp_path, n=1, timestep_fs=2.0, production_ns=0.001)[0]     # another trajectory: not applied
    assert restraint_md.as_recorded(other).notes == []


def test_a_trajectory_lowered_in_its_process_and_then_refused_begins_at_the_lowered_step_in_a_new_process(
        tmp_path, monkeypatch):
    """Review of a0b838d (P2): the process of a trajectory lowered it to 2 fs after an unstable run and then had its
    Context refused in all attempts; the new process of the leg made it at 4 fs again. Review of 2f195c1 (P2): with
    two trajectories that both did so, the first answer was kept and the other process stopped, so one began at 4 fs
    again ([2, 4] or [4, 2] fs). The process of each trajectory keeps its step beside it as it lowers it."""
    import job_doubles

    from cufep.backends.base import starts_the_leg_again

    monkeypatch.setattr(restraint_md, "_trajectory_process", job_doubles.trajectory_process_lowered_then_refused)
    here = restraint_md.trajectory_file(tmp_path, 0).parent
    here.mkdir(parents=True, exist_ok=True)
    (here / "refuse").write_text("2")
    with pytest.raises(restraint_md.TrajectoryError, match="CUDA_ERROR_MPS_SERVER_NOT_READY") as caught:
        restraint_md.run_trajectories(tasks_in(tmp_path, n=2, production_ns=0.004), [None, None], lambda line: None)
    assert starts_the_leg_again(caught.value)
    (here / "asked").unlink()
    (here / "refuse").unlink()
    summaries = restraint_md.run_trajectories(tasks_in(tmp_path, n=2, production_ns=0.004), [None, None],
                                              lambda line: None)
    asked = (here / "asked").read_text().split()
    assert sorted(asked) == ["0", "1", "2", "2"]                                  # no 4 fs in the new process
    assert [s["timestep_fs"] for s in summaries] == [2.0, 2.0]                     # each at the step it reached
    assert all(any("was lowered to 2 fs after an unstable run" in note for note in s["notes"]) for s in summaries)
    assert not list(here.glob("*.lowered.json"))                                   # gone once they are made


def test_a_trajectory_run_once_more_in_the_same_process_of_the_leg_keeps_its_lowered_step_and_history(
        tmp_path, monkeypatch):
    """Review of 16f5af5 (P2): the process of a trajectory lowered it to 2 fs after an unstable run at 4 fs, kept that
    beside it, and ended without a word; the trajectory was run once more from the task as it was, at 4 fs. It is run
    once more at the step kept, with the notes of both."""
    import job_doubles

    monkeypatch.setattr(restraint_md, "_trajectory_process", job_doubles.trajectory_process_lowered_then_dies)
    here = restraint_md.trajectory_file(tmp_path, 0).parent
    here.mkdir(parents=True, exist_ok=True)
    (here / "die").write_text("")
    lines = []
    summaries = restraint_md.run_trajectories(tasks_in(tmp_path, n=2, production_ns=0.004), [None, None],
                                              lines.append)
    asked = (here / "asked").read_text().split("\n")
    assert "0 4" in asked and "0 2" in asked and asked.count("0 4") == 1                # once more at 2 fs
    assert summaries[0]["timestep_fs"] == 2.0 and summaries[1]["timestep_fs"] == 4.0
    notes = summaries[0]["notes"]
    assert any("was lowered to 2 fs after an unstable run" in note for note in notes)
    assert any("ended without a result" in note and "run once more" in note for note in notes)


def test_a_fault_reported_while_another_trajectory_ends_the_stage_is_kept_for_the_new_process(tmp_path, monkeypatch):
    """Review of 16f5af5 (P2): two trajectories had reported their end, one the fault of a kernel (719), the other
    that the MPS server took no Context of it (807); the 807 was read first, the stage ended without the other answer
    being read, and the new process of the leg made the first at 4 fs again ([4, 4] fs where [4, 2] is right). The
    answers the processes have given are read before the stage ends."""
    import job_doubles

    from cufep.backends.base import starts_the_leg_again

    monkeypatch.setattr(restraint_md, "_trajectory_process", job_doubles.trajectory_process_fault_and_refused)
    here = restraint_md.trajectory_file(tmp_path, 0).parent
    here.mkdir(parents=True, exist_ok=True)
    (here / "both").write_text("")
    with pytest.raises(restraint_md.TrajectoryError, match="CUDA_ERROR_MPS_SERVER_NOT_READY") as caught:
        # each process is waited for up to 30 s in turn: the 807 of trajectory 0, sent after the 719, is read first
        restraint_md.run_trajectories(tasks_in(tmp_path, n=2, production_ns=0.004), [None, None], lambda line: None,
                                      poll_seconds=30.0)
    assert starts_the_leg_again(caught.value)
    for name in ("asked", "both", "sent_1"):
        (here / name).unlink()
    summaries = restraint_md.run_trajectories(tasks_in(tmp_path, n=2, production_ns=0.004), [None, None],
                                              lambda line: None)
    assert sorted((here / "asked").read_text().split("\n")[:-1]) == ["0 4", "1 2"]
    assert [s["timestep_fs"] for s in summaries] == [4.0, 2.0]


def test_the_process_of_a_trajectory_keeps_its_one_new_process_after_a_fault_as_it_fails(tmp_path, monkeypatch):
    """Review of 16f5af5 (P2): a fault of a kernel (719) in the process of a trajectory was kept beside it only by the
    process of the leg, which may not read the answer. The process of the trajectory keeps it as it fails: the
    lowered step and the one attempt in a new process; a second fault after that gives the trajectory up."""
    import openmm as mm

    from cufep.backends.base import GIVEN_UP, needs_a_new_process
    from cufep.sampling.equilibrate import NewProcessNeeded

    def md(*args, **kwargs):
        raise mm.OpenMMException("Error invoking kernel: CUDA_ERROR_LAUNCH_FAILED (719)")

    monkeypatch.setattr(restraint_md, "unrestrained_md", md)
    task = tasks_in(tmp_path, n=1)[0]
    with pytest.raises(NewProcessNeeded) as caught:
        restraint_md.run_trajectory(task, None, lambda line: None)
    assert needs_a_new_process(caught.value)
    again = restraint_md.as_recorded(task)
    assert again.timestep_fs == 2.0 and any("made again in a new process at 2 fs" in note for note in again.notes)
    with pytest.raises(restraint_md.TrajectoryError, match=GIVEN_UP.replace("(", r"\(")):
        restraint_md.run_trajectory(again, None, lambda line: None)


def test_a_trajectory_given_up_among_the_answers_ends_the_stage_before_a_refusal_of_the_mps_server(
        tmp_path, monkeypatch):
    """Review of 00ed004 (P2): a trajectory made again once after a fault (719) reported the fault again, and another
    reported that the MPS server took no Context of it (807); the 807 was read first, the answers of the others were
    read but the trajectory given up was dropped, and the leg was started again in a new process. A trajectory given
    up is what ends the stage."""
    import job_doubles

    from cufep.backends.base import GIVEN_UP, starts_the_leg_again

    monkeypatch.setattr(restraint_md, "_trajectory_process", job_doubles.trajectory_process_fault_and_refused)
    tasks = tasks_in(tmp_path, n=2, production_ns=0.004)
    # trajectory 1 was made again in a new process once already (in a process of the leg before)
    restraint_md._at_the_lowered_step(tasks[1], "Exception: Error invoking kernel: CUDA_ERROR_LAUNCH_FAILED (719)")
    here = restraint_md.trajectory_file(tmp_path, 0).parent
    (here / "both").write_text("")
    with pytest.raises(restraint_md.TrajectoryError) as caught:
        restraint_md.run_trajectories(tasks_in(tmp_path, n=2, production_ns=0.004), [None, None], lambda line: None,
                                      poll_seconds=30.0)
    assert GIVEN_UP in str(caught.value) and "MD 1 for the restraint" in str(caught.value)
    assert not starts_the_leg_again(caught.value)
    # review of 7703a82 (P2): an MD that failed at every time step, read after the 807 of another, ends the stage for
    # good as well (it was dropped, and the leg was started again)
    for name in ("asked", "sent_1"):
        (here / name).unlink()
    restraint_md.lowered_step_record(tasks[1].path).unlink()
    (here / "both").write_text("every step")
    lines = []
    with pytest.raises(restraint_md.TrajectoryError) as caught:
        restraint_md.run_trajectories(tasks_in(tmp_path, n=2, production_ns=0.004), [None, None], lines.append,
                                      poll_seconds=30.0)
    assert "failed at every time step" in str(caught.value) and not starts_the_leg_again(caught.value)
    assert any("CUDA_ERROR_MPS_SERVER_NOT_READY" in line for line in lines)            # the other cause is told


def test_a_trajectory_that_ended_without_a_word_again_ends_the_stage_before_a_refusal_of_the_server(
        tmp_path, monkeypatch):
    """Review of 32bf6ba (P2): a trajectory run once more already ended again without a word, and another reported
    that the MPS server took no Context of it (807); with both processes ended, the leg was started again only where
    the 807 was read first: the ends without a word were passed over as the stage ended. They are read as in the
    stage, and the trajectory that has no attempt left ends it."""
    from dataclasses import replace

    import job_doubles

    from cufep.backends.base import starts_the_leg_again

    monkeypatch.setattr(restraint_md, "_trajectory_process", job_doubles.trajectory_process_fault_and_refused)
    tasks = tasks_in(tmp_path, n=2, production_ns=0.004)
    # trajectory 1 was run once more already (kept beside it, as a process of the leg before left it)
    restraint_md.keep_the_lowered_step(replace(tasks[1], notes=restraint_md._once_more(tasks[1]).notes))
    here = restraint_md.trajectory_file(tmp_path, 0).parent
    (here / "both").write_text("dies")
    with pytest.raises(restraint_md.TrajectoryError, match="MD 1 for the restraint ended without a result") as caught:
        restraint_md.run_trajectories(tasks_in(tmp_path, n=2, production_ns=0.004), [None, None], lambda line: None,
                                      poll_seconds=30.0)
    assert not starts_the_leg_again(caught.value)


def test_a_trajectory_run_once_more_is_not_run_once_more_again_in_a_new_process_of_the_leg(tmp_path, monkeypatch):
    """Review of cba59d4 (P2): a trajectory ended without a word and was run once more, that run was refused by the MPS
    server (807), the leg went on in a new process, and the trajectory ended without a word again and was run once
    more again (four starts): the attempt was held in memory alone. Every attempt is kept beside the trajectory
    before it is made, the one record of its attempts."""
    import job_doubles

    from cufep.backends.base import starts_the_leg_again

    monkeypatch.setattr(restraint_md, "_trajectory_process", job_doubles.trajectory_process_dies_refused_dies)
    here = restraint_md.trajectory_file(tmp_path, 0).parent
    here.mkdir(parents=True, exist_ok=True)
    (here / "die").write_text("")
    (here / "refuse").write_text("")
    with pytest.raises(restraint_md.TrajectoryError, match="CUDA_ERROR_MPS_SERVER_NOT_READY") as caught:
        restraint_md.run_trajectories(tasks_in(tmp_path, n=2, production_ns=0.004), [None, None], lambda line: None)
    assert starts_the_leg_again(caught.value)
    (here / "die").write_text("")                         # the new process of the leg: it ends without a word again
    with pytest.raises(restraint_md.TrajectoryError, match="ended without a result") as caught:
        restraint_md.run_trajectories(tasks_in(tmp_path, n=2, production_ns=0.004), [None, None], lambda line: None)
    assert not starts_the_leg_again(caught.value)
    assert len((here / "starts").read_text().split()) == 3
