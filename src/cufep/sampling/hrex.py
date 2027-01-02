"""Hamiltonian replica exchange controller.

One controller per leg. It owns the shared replica state, starts one worker process per
entry of its device list (a GPU listed n times gets n workers, which run concurrently under
NVIDIA MPS). Workers read buffer ``cur`` and write buffer ``1 - cur``. Only when all of
them report does the controller flip the buffer and mix the states. GrandFEP may
exchange several times per sample. Energies and checkpoints are written only for
complete samples.

Exchanges permute thermodynamic-state indices among replicas, so no coordinates move
between GPUs. The random numbers for mixing depend only on the seed and iteration
(exchange sweep for GrandFEP), independently of how replicas are spread over workers.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from cufep.backends.base import GIVEN_UP, MPS_NOT_READY, refused_by_the_mps_server  # noqa: F401  (MPS_NOT_READY too)
from cufep.sampling.grandfep_clock import Segment, exchange_neighbours, segments
from cufep.sampling.storage import LegStorage, StorageError
from cufep.sampling.worker import LegSpec, ReplicaWorker, SharedArrays, worker_main


class SamplerError(RuntimeError):
    """The sampler cannot go on: a worker failed (:class:`WorkerError`), or the sampler was used
    in a way it does not allow, or a checkpoint does not belong to the leg. Failures to store
    the samples are :class:`cufep.sampling.storage.StorageError`, which is not a SamplerError."""


class MovesError(SamplerError):
    """The water moves of the leg cannot go on (no ghost water is left for an insertion, the cell became
    too small for the sphere): the leg stops with the reason. Not a failure of a worker or of the
    backend: nothing is restarted or repeated for it, also where it was raised while a failure of a worker was
    handled (review of 7da8871: the fault and the refusal it was raised from started the leg again).
    """

    #: the leg stops for it, whatever it was raised from (:func:`cufep.backends.base.starts_the_leg_again`)
    stops_the_leg = True


class WorkerError(SamplerError):
    """A worker process failed, hung or did not start: the only kind of failure that says
    something about the backend (and so the only one after which a leg may be repeated on
    another backend)."""


@dataclass
class IterationStats:
    iteration: int
    seconds: float
    swap_fraction: float
    #: time the slowest worker needed, and the sum over workers (seconds)
    slowest_worker: float = 0.0
    all_workers: float = 0.0


def mix_replicas(
    u: np.ndarray,
    state_of_replica: np.ndarray,
    rng: np.random.Generator,
    n_attempts: int | None = None,
    neighbour_counts: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int]:
    """Gibbs-style mixing: many Metropolis swaps between random replica pairs.

    ``u[r, k]`` is the reduced potential of replica ``r``'s configuration in state ``k``.
    Returns the new assignment and (accepted, attempted) counts. ``neighbour_counts`` (states - 1
    rows of [proposed, accepted]) counts the proposals between the replicas in neighbouring states
    k and k + 1, row k, and how many of them were accepted: the acceptance of exchange between
    neighbouring windows (review of PR 1: what was reported as such was the fraction of iterations
    after which a replica had moved to a neighbouring state).
    """
    k = len(state_of_replica)
    if k < 2:
        return np.array(state_of_replica, dtype=int), 0, 0
    n = min(k ** 3, 50000) if n_attempts is None else int(n_attempts)
    pairs = rng.integers(0, k, size=(n, 2))
    log_r = np.log(rng.random(n))
    # Plain Python lists: this loop runs every iteration in the controller, and indexing NumPy
    # scalars made it the largest serial cost of an iteration (40 ms for 28 replicas).
    rows = np.asarray(u, dtype=float).tolist()
    s = [int(x) for x in state_of_replica]
    accepted = attempted = 0
    for i, j, lr in zip(pairs[:, 0].tolist(), pairs[:, 1].tolist(), log_r.tolist()):
        if i == j:
            continue
        attempted += 1
        si, sj = s[i], s[j]
        ui, uj = rows[i], rows[j]
        log_p = -(ui[sj] + uj[si] - ui[si] - uj[sj])
        neighbours = neighbour_counts is not None and abs(si - sj) == 1
        if neighbours:
            neighbour_counts[min(si, sj), 0] += 1
        if log_p >= 0.0 or lr < log_p:
            s[i], s[j] = sj, si
            accepted += 1
            if neighbours:
                neighbour_counts[min(si, sj), 1] += 1
    return np.array(s, dtype=int), accepted, attempted


def _worker_spec(spec: LegSpec) -> LegSpec:
    """Only the controller snapshots shared arrays and needs the trajectory topology."""
    return replace(spec, trajectory=None) if spec.trajectory is not None else spec


class _Process:
    """A worker in its own process."""

    def __init__(self, ctx, spec: LegSpec, device, shm_names: dict, worker_id: int, start: int = 0) -> None:
        spec = _worker_spec(spec)
        self.parent, child = ctx.Pipe()
        self.proc = ctx.Process(target=worker_main, args=(child, spec, device, shm_names, worker_id, start,
                                                          os.getpid()), daemon=True)
        self.proc.start()
        child.close()
        self.device, self.worker_id, self.start = device, worker_id, start

    def wait_ready(self, timeout: float) -> str:
        try:
            if not self.parent.poll(timeout):
                raise WorkerError(f"worker {self.worker_id} (device {self.device}) did not start in {timeout:.0f} s")
            msg = self.parent.recv()
        except (EOFError, OSError) as exc:            # the process ended before it said it was ready
            raise WorkerError(f"worker {self.worker_id} (device {self.device}) ended before it was ready") from exc
        if msg[0] != "ready":
            raise WorkerError(f"worker {self.worker_id} failed to start: {msg[1]}")
        return msg[1]

    def submit(self, *args) -> None:
        try:
            self.parent.send(("run", *args))
            self._dead = False
        except (BrokenPipeError, OSError):
            self._dead = True                 # reported by result(), which the controller handles

    def result(self, timeout: float) -> dict:
        if getattr(self, "_dead", False):
            raise WorkerError(f"worker {self.worker_id} (device {self.device}) is not running")
        try:
            if not self.parent.poll(timeout):
                raise WorkerError(f"worker {self.worker_id} (device {self.device}) gave no answer in {timeout:.0f} s")
            msg = self.parent.recv()
        except (EOFError, OSError) as exc:
            raise WorkerError(f"worker {self.worker_id} (device {self.device}) died") from exc
        if msg[0] == "refused":
            raise MovesError(msg[1])
        if msg[0] != "done":
            raise WorkerError(f"worker {self.worker_id} (device {self.device}): {msg[1]}")
        return msg[1]

    def stop(self) -> None:
        try:
            self.parent.send(("stop",))
        except Exception:  # noqa: BLE001
            pass
        self.proc.join(15)
        if self.proc.is_alive():
            self.proc.kill()
            self.proc.join(5)
        self.parent.close()


# MPS_NOT_READY (what a worker says when the NVIDIA MPS server does not take it as a client) and GIVEN_UP (work
# given to new workers as often as it may be) are those of cufep.backends.base: after a fatal GPU error on a device
# the server takes no new client until every client of that device has left and the device is cleared; a worker
# started in that time is refused, and a moment later it would have been taken (issue #37).
#: A worker that is refused so is started again: so many starts at most, so many seconds between them. The
#: server of a benchmark run of issue #34 cleared a device in 31 such episodes; the longest took 63.8 s (from the
#: fatal error to the first client taken), and one on the run of ejm_55 refused for more than 66 s, longer than
#: six starts 10 s apart wait. 61 starts wait up to 600 s: about ten times the longest that was seen.
START_ATTEMPTS = 61
START_WAIT_S = 10.0
#: How often the work of a worker that failed with it (a configuration that became non-finite, a fault of a kernel,
#: a process that died or hung) is done in all, each time on a new worker of its device with a new random stream,
#: before the failure is raised. The work goes on on the backend it runs on: a failure of the calculation is not
#: repeated on stock OpenMM (the owner's decision of 2026-12-15; issue #37: the faults of the plugin came with
#: replicas that became non-finite, and stock OpenMM gave "Particle coordinate is NaN" on the same legs). Five is
#: cuFEP's own number: a fault of one worker takes the other workers of its device with it (the MPS server clears
#: the device), so that a second failure was often not one of these configurations.
WORK_ATTEMPTS = 5
#: How often the workers of a leg that were stopped on a device whose MPS server refused a new worker there are started
#: again when the leg is given more workers (``set_devices``), before the leg fails: cuFEP's own number
START_ROUNDS = 2
#: the file beside the samples of a leg that holds the last number of a start given out (``_new_start_number``)
STARTS_FILE = "starts.json"
#: the directory of a leg (beside its samples, ``hrex``) that keeps what a worker was given when it failed
#: (:func:`keep_failure`; issue #37)
FAILURES_DIR = "failures"


def keep_failure(directory, name: str, record: dict, positions, boxes, velocities, water_on=None) -> Path:
    """Keep what a worker that failed was given, so that the failure can be looked at and run again (issue #37: the
    configurations that a fatal GPU error came with were lost with their worker): the configurations of its replicas
    or of its window (``positions``, ``boxes`` and ``velocities``, one row each; ``water_on``, which waters interact,
    for a leg with grand canonical moves of water) and ``record`` (the leg, the worker, its device and process, the
    iteration or window, the states and the error), in ``directory/<name>.npz``, written in one step. A name that is
    there already gets a number: nothing kept is written over. The one writer of these records, for the exchange
    (:meth:`ReplicaExchangeSampler._advance`) and the windows of a pool (:meth:`WindowPool.run`)."""
    from cufep.files import publish_npz

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path, n = directory / f"{name}.npz", 1
    while path.exists():
        n += 1
        path = directory / f"{name}_{n}.npz"
    arrays = {"positions": np.asarray(positions, dtype=float), "boxes": np.asarray(boxes, dtype=float),
              "velocities": np.asarray(velocities, dtype=float)}
    if water_on is not None:
        arrays["water_on"] = np.asarray(water_on, dtype=bool)
    return publish_npz(path, record=np.array(json.dumps(record, default=str)), **arrays)


def kept_failure(directory, name: str, record: dict, positions, boxes, velocities, water_on=None) -> str:
    """:func:`keep_failure`, told as a part of a line of the log: where it is kept, or why it could not be. A record
    that cannot be written does not change what happens to the work of the worker: it is told, and the work goes on
    as it would without it."""
    if directory is None:
        return "what it was given is not kept (no directory for it)"
    try:
        path = keep_failure(directory, name, record, positions, boxes, velocities, water_on)
    except Exception as exc:  # noqa: BLE001  a record of the failure, not a part of the calculation
        return f"what it was given could not be kept ({type(exc).__name__}: {exc})"
    return f"what it was given is kept in {path}"


def process_of(worker) -> int | None:
    """The process number of a worker in its own process (None for one without): the number the MPS server names its
    clients by in its log."""
    return getattr(getattr(worker, "proc", None), "pid", None)


def mps_log_of_this_run() -> str | None:
    """The directory of the logs of the MPS daemon this process is a client of (``mps_log/<n>`` of the output directory,
    :func:`cufep.mps.log_directory`), as its last part, or None without one: a process number is reused across starts
    of the daemon, and a record of a failure is joined to the log of its own start by both (the owner's review of
    2728474)."""
    path = os.environ.get("CUDA_MPS_LOG_DIRECTORY")
    return os.path.basename(os.path.normpath(path)) if path else None


def refused_by_mps(exc: BaseException) -> bool:
    """Whether a worker did not start only because the MPS server takes no new clients yet."""
    return refused_by_the_mps_server(exc)


#: what a process says that ends because the MPS server refuses a worker on a device where that process holds a
#: Context itself (``holder_device``): the server waits for it, and it would wait for the server
HOLDER_REFUSED = ("the MPS server takes no new client on device {device} until every client there has left, and the "
                  "process that waits for the new worker holds a Context there itself: it ends, and its leg is "
                  f"started again in a new process ({MPS_NOT_READY})")


def started_worker(make, timeout: float = 600.0, log=None, made=None, refused=None, holder_device=None) -> tuple:
    """One worker that is ready, and what it says of itself: ``make()`` makes it (``made``: one that is made
    already and only waited for). A worker the MPS server refuses (:data:`MPS_NOT_READY`) is stopped and made
    again after :data:`START_WAIT_S` seconds, :data:`START_ATTEMPTS` starts at most, each told to ``log``; any
    other failure, and the last refusal, is raised with the worker stopped. ``refused()`` is called after every
    refusal, before the wait: what the caller can do so that the server takes the next start (and what it must do
    first, as reading what the workers it stops have answered). The process that calls this may hold a Context of
    its own on a device (``holder_device``): a refusal there is raised at once, after ``refused()``
    (:data:`HOLDER_REFUSED`; reviews of b5f706b and 8309f92), and its leg is started again in a new process
    (:mod:`cufep.scheduler`). The one way a worker is started: at the start of a leg or of a precalculation, when a
    leg is given more workers and when a worker is replaced after a failure (:func:`start_workers`,
    :func:`replace_worker`)."""
    for attempt in range(1, START_ATTEMPTS + 1):
        worker = made if made is not None and attempt == 1 else make()
        try:
            return worker, worker.wait_ready(timeout)
        except BaseException as exc:
            try:
                worker.stop()
            except Exception:  # noqa: BLE001  the error of the start is the one that is told
                pass
            if not (isinstance(exc, WorkerError) and refused_by_mps(exc)) or attempt == START_ATTEMPTS:
                raise
            if refused is not None:
                refused()
            if holder_device is not None and worker.device == holder_device:
                raise WorkerError(HOLDER_REFUSED.format(device=worker.device)) from exc
            if log is not None:
                log(f"worker {worker.worker_id} (device {worker.device}) was not taken by the MPS server (it takes "
                    f"no new client while it clears a device, as after a fatal GPU error there); it is started "
                    f"again in {START_WAIT_S:.0f} s (start {attempt + 1} of at most {START_ATTEMPTS})")
            time.sleep(START_WAIT_S)
    raise AssertionError("the last start returns or raises")


def context_taken(make, what: str, log=None):
    """``make()``, a Context of this process on a GPU, made again after :data:`START_WAIT_S` seconds while the NVIDIA
    MPS server does not take it (:data:`MPS_NOT_READY`; it takes no new client while it clears a device after a fatal
    GPU error there), :data:`START_ATTEMPTS` times at most, each told to ``log``; any other failure, and the last
    refusal, is raised, and the leg goes on in a new process (:mod:`cufep.scheduler`). The rule of the workers
    (:func:`started_worker`) and of the plain MD (``cufep.sampling.equilibrate.with_time_step_recovery``) for the
    Context of the leg itself (plan of 2026-12-17, step 5b; control v1 of ejm_54: a leg started again after a fatal
    GPU error on its device was refused at once in each of its three new processes and failed). A process that holds
    a Context of its own does not wait: the server may wait for that one to leave, as it waits for every client of the
    device (:data:`HOLDER_REFUSED`), and the refusal is raised at once."""
    from cufep.backends.base import live_contexts, needs_a_new_process

    for attempt in range(1, START_ATTEMPTS + 1):
        try:
            return make()
        except Exception as exc:
            if not refused_by_mps(exc) or needs_a_new_process(exc) or attempt == START_ATTEMPTS or live_contexts():
                raise
            if log is not None:
                log(f"{what}: the MPS server did not take its Context (it takes no new client while it clears a "
                    f"device, as after a fatal GPU error there); it is made again in {START_WAIT_S:.0f} s (attempt "
                    f"{attempt + 1} of at most {START_ATTEMPTS})")
            time.sleep(START_WAIT_S)
    raise AssertionError("the last attempt returns or raises")


def replace_worker(workers: list, w: int, make, number, tell, before_stopping=None, holder_device=None) -> list[int]:
    """Replace ``workers[w]``, a worker that failed, by a new process on its device, made by ``make(device, n)``
    with a new number ``n = number()`` (and with it a new random stream: with the old one the worker would draw the
    thermal noise of its first iterations again; one number however often its start is refused). If the NVIDIA MPS
    server refuses a new worker, the other workers of ``workers`` on that device that run at that moment (those of
    the leg, and those made again before in this replacement) are stopped and made again after it: after a fatal
    GPU error the server takes no new client until every client of the device has left (review of the fix of issue
    #37; review of a0b838d: one made again before a second refusal stayed connected); the error has made their
    Contexts useless. ``before_stopping(v)`` is called for each before it is stopped: what it has answered already
    still counts (review of b5f706b: a result and a refusal of the water moves were lost). The refusals on the
    device are counted over the whole replacement, and the :data:`START_ATTEMPTS`-th is raised with the workers of
    the device stopped (review of a0b838d: two workers that stopped each other were started again for ever). The
    process that calls this may itself hold a Context on a device (``holder_device``): a refusal there is raised at
    once (:func:`started_worker`), and the leg is started again in a new process (:mod:`cufep.scheduler`). Returns
    the positions that were replaced, ``w`` first. The one way a failed worker is replaced: in the exchange
    (``ReplicaExchangeSampler._restart_worker``) and in the lambda precalculation and the MD of the restraint
    (``WindowPool.run``)."""
    old = workers[w]
    try:
        old.stop()
    except Exception:  # noqa: BLE001
        pass
    device = old.device
    stopped = {w}                                  # positions whose worker is stopped and is to be made again
    queue = [w]
    replaced = [w]
    refusals = 0

    def clear_the_device(current: int) -> None:
        # first what the other workers of the device have answered (before_stopping), also where the process then
        # ends (holder_device, raised by started_worker after this): a refusal of the water moves must not be hidden
        # by a start of the leg in a new process (review of 8309f92)
        nonlocal refusals
        refusals += 1
        running = [v for v, other in enumerate(workers) if v != current and v not in stopped and other.device == device]
        for v in running:
            if before_stopping is not None:
                before_stopping(v)
            try:
                workers[v].stop()
            except Exception:  # noqa: BLE001  stopping as many as can be stopped
                pass
            stopped.add(v)
            queue.append(v)
            if v not in replaced:
                replaced.append(v)
        if running:
            tell(f"the other {len(running)} worker(s) of this leg on device {device} are stopped and replaced "
                 "as well: the MPS server takes no new client until every client of the device has left")
        if refusals >= START_ATTEMPTS:
            raise WorkerError(f"the MPS server refused {refusals} new workers of this leg on device {device} "
                              f"({MPS_NOT_READY}); the workers of the leg there are stopped")

    def replacement(v: int):
        previous = workers[v]
        n = number()
        worker, described = started_worker(lambda: make(device, n), 600.0, tell,
                                           refused=lambda: clear_the_device(v), holder_device=holder_device)
        tell(f"worker {previous.worker_id} restarted as worker {n}: {described}")
        return worker

    while queue:
        v = queue.pop(0)
        if v not in stopped:                       # made again already
            continue
        workers[v] = replacement(v)
        stopped.discard(v)
    return replaced


def start_workers(factories, timeout: float = 600.0, log=None, holder_device=None,
                  refused_on=None) -> tuple[list, list[str]]:
    """Create workers (each callable of ``factories`` makes one) and wait until every one is ready.

    If one cannot be made or does not become ready, every worker that was made is stopped (its
    process joined, or killed) before the error is raised: a failed start leaves no process that
    holds a GPU while the leg goes on, or is repeated on another backend (review of PR 1). A worker
    that the MPS server refuses is started again first (:func:`started_worker`); ``refused_on(device)`` is called
    at every refusal. The other workers of this start on that device, those that are ready and those that may have
    connected and not said so yet, keep the server waiting as any client of the device does: they are stopped
    and made again after the refused one (review of 502b183: one that had connected first made another wait 61
    starts). The refusals of a device are counted over the whole start, and the :data:`START_ATTEMPTS`-th is raised
    with every worker of the start stopped (review of a0b838d). The workers come back in the order of ``factories``.
    """
    workers: list = []
    try:
        for make in factories:
            workers.append(make())
        described: list = [None] * len(factories)
        pending = list(range(len(factories)))
        made_again: set[int] = set()               # stopped for a refusal on their device: made anew at their turn
        refusals: dict = {}                        # device -> refusals over this whole start

        def clear_the_device(i: int, device) -> None:
            refusals[device] = refusals.get(device, 0) + 1
            if refused_on is not None:
                refused_on(device)
            for j, other in enumerate(workers):
                if j == i or other is None or other.device != device or j in made_again:
                    continue
                try:
                    other.stop()
                except Exception:  # noqa: BLE001  stopping as many as can be stopped
                    pass
                made_again.add(j)
                if j not in pending:
                    pending.append(j)
            # two workers of a device that stop each other in turn would be started again for ever: the refusals of
            # a device are counted over the whole start (review of a0b838d)
            if refusals[device] >= START_ATTEMPTS:
                raise WorkerError(f"the MPS server refused {refusals[device]} new workers on device {device} in this "
                                  f"start ({MPS_NOT_READY}); every worker of the start is stopped")

        while pending:
            i = pending.pop(0)
            device = workers[i].device
            made = None if i in made_again else workers[i]
            workers[i], described[i] = started_worker(factories[i], timeout, log, made=made,
                                                      refused=lambda i=i, device=device: clear_the_device(i, device),
                                                      holder_device=holder_device)
            made_again.discard(i)
    except BaseException:
        for w in workers:
            try:
                w.stop()
            except Exception:  # noqa: BLE001  stopping as many as can be stopped
                pass
        raise
    return workers, described


class WindowPool:
    """Worker processes that each run single lambda windows (the adaptive precalculation).

    One worker per entry of ``devices``; a GPU listed n times gets n workers, which run at the
    same time under NVIDIA MPS. ``run`` hands the tasks to the workers as they become free.
    ``holds``: the device on which the process of the pool holds a Context of its own (the Context of the
    leg that walks through the windows), :func:`replace_worker`. ``start``: the number of the start of the leg whose
    windows these are, which with the number of a worker names its random streams: 0 for a leg as it is started,
    and the count of its starts in a new process after a failure (review of ed26a1b: the windows drew the same
    noise again in the new process).
    """

    #: where what a worker was given is kept when its window fails (:func:`keep_failure`; None: nothing is kept), and
    #: the start of the leg: those of a pool that is not given them
    failures_dir = None
    start = 0

    def __init__(self, spec: LegSpec, devices: list, log=print, holds=None, start: int = 0,
                 failures_dir=None) -> None:
        ctx = mp.get_context("spawn")
        self.spec, self.log, self.holds = spec, log, holds
        self.failures_dir, self.start = failures_dir, start
        self._make = lambda device, number: _Process(ctx, spec, device, None, number, start)
        self._next_worker_id = len(devices)
        self.workers, _described = start_workers(
            [lambda d=d, w=w: self._make(d, w) for w, d in enumerate(devices)], log=self._tell, holder_device=holds)

    def _tell(self, text: str) -> None:
        self.log(f"[{self.spec.name}] {text}")

    def _number(self) -> int:
        self._next_worker_id += 1
        return self._next_worker_id - 1

    def run(self, tasks: list[dict], window_timeout: float = 3600.0) -> list[dict]:
        """Run every task (one window each) on the workers as they become free.

        A worker that fails with its window (its process has ended, it reports an error such as a fatal GPU
        error of the plugin, or the window runs longer than ``window_timeout`` seconds from its own start) is
        replaced by a new process on its device, and that new worker runs the window again, as the exchange runs
        the replicas of a failed worker again (:func:`replace_worker`; issue #37: one fatal GPU error in the
        precalculation sent a whole leg to stock OpenMM). When the other workers of that device are replaced with
        it, what each has answered counts (a window it finished stays, a refusal of the water moves is raised, a
        failure is one of its window) and a window it had not finished is run by its own new worker without
        counting as a failure (review of b5f706b). A window that has failed :data:`WORK_ATTEMPTS` times is raised
        as a WorkerError, and the leg fails with it (it is not repeated on stock OpenMM). A worker that had ended
        before it took its window is replaced without counting a failure of the window; that happening
        :data:`WORK_ATTEMPTS` times in a row at one position is raised. The limit of time is one of a window, not
        of the batch: few workers that run many windows one after another, each in good time, are not stopped
        after an hour in total (review of PR 1).
        """
        results: list = [None] * len(tasks)
        pending = list(range(len(tasks)))
        busy: dict[int, int] = {}                          # worker position -> task index
        started: dict[int, float] = {}                     # worker position -> start of its window
        retry: dict[int, int] = {}                         # worker position -> the task its new worker runs next
        failures: dict[int, int] = {}                      # task index -> how often its window failed
        undelivered: dict[int, int] = {}                   # worker position -> workers in a row that took nothing

        def count(i: int, error: WorkerError, worker) -> None:
            failures[i] = failures.get(i, 0) + 1
            self._keep_failure(tasks[i], i, failures[i], worker, error)
            if failures[i] >= WORK_ATTEMPTS:
                raise WorkerError(f"a window of the lambda precalculation failed {WORK_ATTEMPTS} times ({GIVEN_UP}): "
                                  f"{error}") \
                    from error

        def answered(v: int, msg) -> tuple[int, WorkerError] | None:
            """What the worker at ``v`` answered of its window: kept, raised, or the failure it is."""
            i = busy.pop(v)
            started.pop(v, None)
            if msg[0] == "done":
                results[i] = msg[1]
                return None
            if msg[0] == "refused":
                raise MovesError(msg[1])
            return i, WorkerError(f"lambda precalculation on device {self.workers[v].device}: {msg[1]}")

        def before_stopping(v: int) -> None:
            """A worker of the device that is stopped with a failed one: its answer counts; a worker that had died
            by itself before it is stopped has failed with its window, which counts (review of 2f195c1: its end was
            taken for one by the parent and its window ran a sixth time); a window that a living worker had not
            finished goes to its new worker without counting."""
            if v not in busy:
                return
            worker = self.workers[v]
            try:
                msg = worker.parent.recv() if worker.parent.poll(0) else None
                died = msg is None and not worker.proc.is_alive()
            except (EOFError, OSError):
                msg, died = None, True
            if died:
                i = busy.pop(v)
                started.pop(v, None)
                count(i, WorkerError(f"a worker of the lambda precalculation died (device {worker.device})"), worker)
                retry[v] = i
                return
            if msg is None:
                retry[v] = busy.pop(v)
                started.pop(v, None)
                return
            failure = answered(v, msg)
            if failure is not None:
                count(*failure, worker)
                retry[v] = failure[0]

        def replace(pos: int, what: str) -> None:
            self._tell(f"lambda precalculation: worker {self.workers[pos].worker_id} (device "
                       f"{self.workers[pos].device}): {what}")
            replace_worker(self.workers, pos, self._make, self._number, self._tell, before_stopping=before_stopping,
                           holder_device=self.holds)

        def failed(pos: int, i: int, error: WorkerError) -> None:
            busy.pop(pos, None)
            started.pop(pos, None)
            count(i, error, self.workers[pos])
            retry[pos] = i
            replace(pos, f"{str(error)[:300]}; restarting it and running its window again")

        try:
            while pending or busy or retry:
                for pos in range(len(self.workers)):
                    if pos in busy or not (pos in retry or pending):
                        continue
                    worker = self.workers[pos]
                    i = retry.pop(pos) if pos in retry else pending.pop(0)
                    try:
                        worker.parent.send(("window", tasks[i]))
                    except (EOFError, OSError) as exc:     # it had ended before it took the window: no failure of it
                        undelivered[pos] = undelivered.get(pos, 0) + 1
                        if undelivered[pos] >= WORK_ATTEMPTS:
                            raise WorkerError(f"{WORK_ATTEMPTS} workers of the lambda precalculation in a row on "
                                              f"device {worker.device} ended before they took a window ({GIVEN_UP})") \
                                from exc
                        retry[pos] = i
                        replace(pos, "it had ended before it took a window; restarting it")
                        continue
                    undelivered.pop(pos, None)
                    busy[pos], started[pos] = i, time.time()
                for pos in list(busy):
                    if pos not in busy:                        # its worker was replaced with another in this pass
                        continue
                    worker, i = self.workers[pos], busy[pos]
                    try:
                        if not worker.parent.poll(0.02):
                            if not worker.proc.is_alive():
                                raise WorkerError("a worker of the lambda precalculation died (device "
                                                  f"{worker.device})")
                            if time.time() - started[pos] > window_timeout:
                                raise WorkerError(
                                    f"a window of the lambda precalculation on device {worker.device} did not "
                                    f"finish within {window_timeout:.0f} s of its start"
                                )
                            continue
                        msg = worker.parent.recv()
                    except (EOFError, OSError) as exc:
                        error = WorkerError(f"a worker of the lambda precalculation died (device {worker.device})")
                        error.__cause__ = exc
                        failed(pos, i, error)
                        continue
                    except WorkerError as error:
                        failed(pos, i, error)
                        continue
                    failure = answered(pos, msg)
                    if failure is not None:
                        failed(pos, *failure)
        except WorkerError as ended:
            # the leg ends here: what the workers of every GPU have answered of their windows is read first, and a
            # refusal of the water moves, which stops the leg for good, comes before an error that would start the
            # leg again (review of ed26a1b: a refusal on GPU 1 was lost when the process ended at a refusal of the
            # MPS server on GPU 0, which it held)
            for v in list(busy):
                worker = self.workers[v]
                try:
                    msg = worker.parent.recv() if worker.parent.poll(0) else None
                except (EOFError, OSError):
                    msg = None
                if msg is not None and msg[0] == "refused":
                    raise MovesError(msg[1]) from ended
            raise
        return results

    def _keep_failure(self, task: dict, i: int, failures: int, worker, error: BaseException) -> None:
        """Keep the configuration and the state of window ``i`` (``task``), whose run on ``worker`` failed for the
        ``failures``-th time, with what names the worker and the failure (:func:`keep_failure`), and tell the log."""
        config = task.get("config")
        process = process_of(worker)
        record = {"leg": self.spec.name, "window": int(i), "attempt": int(failures), "start": int(self.start),
                  "worker": int(worker.worker_id), "device": worker.device, "process": process,
                  "state": task.get("state"), "error": str(error), "mps_log": mps_log_of_this_run()}
        if config is None:
            kept = "it was given no configuration of its own"
        else:
            pos, box, vel, *water_on = config
            kept = kept_failure(self.failures_dir, f"precalculation_start{self.start}_window{i}_worker"
                                f"{worker.worker_id}", record, [pos], [box], [vel],
                                [water_on[0]] if water_on else None)
        self._tell(f"lambda precalculation: worker {worker.worker_id} (device {worker.device}, process {process}) "
                   f"failed with window {i}; {kept}")

    def close(self) -> None:
        for w in self.workers:
            try:
                w.stop()
            except Exception:  # noqa: BLE001
                pass
        self.workers = []

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class _Inline:
    """A worker in the controller's own process (tests, CPU platforms)."""

    def __init__(self, spec: LegSpec, device, arrays: SharedArrays, worker_id: int, start: int = 0) -> None:
        self.worker = ReplicaWorker(_worker_spec(spec), device, arrays, worker_id, start)
        self.device, self.worker_id, self.start = device, worker_id, start
        self._pending = None

    def wait_ready(self, timeout: float) -> str:
        return self.worker.describe()

    def submit(self, *args) -> None:
        self._pending = args

    def result(self, timeout: float) -> dict:
        args, self._pending = self._pending, None
        return self.worker.run(*args)

    def stop(self) -> None:
        self.worker.close()


class ReplicaExchangeSampler:
    """Replica exchange over the states of ``spec`` (one replica per state)."""

    def __init__(self, spec: LegSpec, storage_dir, devices: list[int | None] | None = None,
                 inline: bool = False, exchange: bool | None = None, log=print, *, failures_dir=None) -> None:
        # the method of exchange is decided here, once: ``exchange`` (if given) replaces the one of
        # ``spec``, and the same value runs the leg, is stored with its samples and is compared when
        # the leg is continued (review of PR 1: exchange=False ran independent windows whose samples
        # were recorded as replica exchange, from the default of the spec)
        if exchange is not None:
            spec = replace(spec, exchange="hrex" if exchange else "none")
        if spec.exchange not in ("hrex", "none"):
            raise ValueError(f"exchange {spec.exchange!r} of the leg: 'hrex' or 'none'")
        from cufep.sampling.swap_spec import WaterSwapSpec

        swap = isinstance(spec.relocation, WaterSwapSpec)
        gc = getattr(spec.gcmc, "ncmc", None) is not None
        if swap or gc or spec.grandfep_equilibration_steps is not None:
            if (swap == gc or spec.grandfep_equilibration_steps is None or spec.exchange != "hrex"
                    or (spec.gcmc is not None and spec.relocation is not None)):
                raise ValueError("GrandFEP requires HREX, one GrandFEP mover and its equilibration length")
        self.spec = spec
        self.k = spec.n_states
        self.exchange = spec.exchange == "hrex"
        self.log = log
        self.devices = list(devices) if devices else [None]
        self.inline = inline
        self.cur = 0
        self.state_of_replica = np.arange(self.k)
        self.iteration = 0
        self._partial_sample = False
        self.storage = LegStorage(storage_dir, self.k, self.k, len(spec.frame_atoms))
        try:
            # before anything is written: samples are continued only under the conditions they
            # were made under
            self.conditions_of_storage = self.storage.check_conditions(spec.conditions())
        except Exception:
            self.storage.close()
            raise
        self.arrays = SharedArrays(self.k, spec.n_atoms, self.k, fallback_dir=str(self.storage.dir),
                                   n_waters=spec.n_switched_waters, trajectory=spec.trajectory is not None)
        #: the storage holds samples of an earlier version whose conditions are not recorded: they
        #: are not continued, and nothing is written to their file
        self.unrecorded = self.conditions_of_storage == "unrecorded"
        if not self.unrecorded:
            self._write_meta()
        self.workers: list = []
        self._next_worker_id = 0
        #: the number of this start of the leg: 0 for a new run, a number never given out before in its directory
        #: for every other start (_new_start_number). Part of the seed of every worker, see stream_seed
        self.start_number = 0
        #: the iteration of the last checkpoint that was written (None before the first)
        self.last_checkpoint: int | None = None
        self._iter_seconds: float | None = None
        #: seconds the workers were busy, summed, and (iteration, devices) whenever the workers changed
        self.busy_seconds = 0.0
        self.worker_seconds_available = 0.0
        self.device_history: list[tuple[int, list]] = []
        self.accepted = self.attempted = 0
        self.restarts = 0
        #: where what a worker that failed was given is kept (:func:`keep_failure`): beside the samples, in the leg
        self.failures_dir = Path(storage_dir).parent / FAILURES_DIR if failures_dir is None else Path(failures_dir)

    # -- life cycle -------------------------------------------------------------------
    def start(self) -> None:
        if self.workers:
            return
        n = min(len(self.devices), self.k)
        self.devices = self.devices[:n]
        if self.inline:
            factories = [lambda w=w: _Inline(self.spec, self.devices[w], self.arrays, w, self.start_number)
                         for w in range(n)]
        else:
            ctx = mp.get_context("spawn")
            factories = [lambda w=w: _Process(ctx, self.spec, self.devices[w], self.arrays.names, w, self.start_number)
                         for w in range(n)]
        self.workers, ready = start_workers(factories, log=lambda text: self.log(f"[{self.spec.name}] {text}"))
        # Keep the trial engine reported after the device index, once per distinct device description.
        described = "; ".join(dict.fromkeys(ready))
        self._next_worker_id = n
        self.log(f"[{self.spec.name}] {n} worker(s) on {self._device_summary()}: {described}")
        self.device_history.append((self.iteration, list(self.devices)))
        if not self.arrays.location.startswith("/dev/shm"):
            self.log(f"[{self.spec.name}] note: replica arrays are on disk ({self.arrays.location}) because "
                     "/dev/shm is too small; start the container with --shm-size=16g or --ipc=host to avoid this")

    def _device_summary(self) -> str:
        devs = [d for d in self.devices if d is not None]
        if not devs:
            return "the CPU"
        return "GPU " + ", ".join(f"{g}x{devs.count(g)}" if devs.count(g) > 1 else str(g) for g in sorted(set(devs)))

    def set_devices(self, devices: list) -> bool:
        """Change the workers between two iterations: one worker per entry of ``devices``.

        Workers that are still wanted keep running; the others are stopped and new ones are
        started. Replica coordinates are in shared memory, so nothing has to be moved.
        Returns whether anything changed.
        """
        target = list(devices)[: self.k]
        if not target or self.inline:
            return False
        if not self.workers:
            changed = target != self.devices
            self.devices = target
            return changed
        if sorted(target) == sorted(self.devices):
            return False
        wanted: dict = {}
        for d in target:
            wanted[d] = wanted.get(d, 0) + 1
        keep, stop = [], []
        for w in self.workers:
            if wanted.get(w.device, 0) > 0:
                wanted[w.device] -= 1
                keep.append(w)
            else:
                stop.append(w)
        for w in stop:
            try:
                w.stop()
            except Exception:  # noqa: BLE001
                pass
        ctx = mp.get_context("spawn")
        ids = []
        for d, n in wanted.items():
            for _ in range(n):
                ids.append((d, self._next_worker_id))
                self._next_worker_id += 1
        # the stopped ones are gone, whatever happens next: the workers and the devices they name agree
        # before anything can fail (review of PR 1: after a failed start the devices still named the
        # stopped workers, and asking for them again changed nothing)
        self.workers = keep
        self.devices = [w.device for w in keep]
        tell = lambda text: self.log(f"[{self.spec.name}] {text}")  # noqa: E731
        make = lambda d, i: _Process(ctx, self.spec, d, self.arrays.names, i, self.start_number)  # noqa: E731
        cleared: list = []                   # workers stopped on a device whose MPS server refused a new one

        def clear(device) -> None:
            """A new worker on ``device`` was refused by the MPS server, which takes no new client until every client
            of the device has left: the workers of this leg there that it keeps, and those of an earlier round, keep it
            waiting, so they are stopped and started again (reviews of ed26a1b and 7da8871: 61 refusals while they
            lived); those of the start under way are stopped and made again by it (:func:`start_workers`)."""
            there = [w for w in self.workers if w.device == device]
            for w in there:
                try:
                    w.stop()
                except Exception:  # noqa: BLE001  stopping as many as can be stopped
                    pass
            cleared.extend(there)
            # the workers and the devices the sampler names agree whatever happens next (review of PR 1)
            self.workers = [w for w in self.workers if w not in there]
            self.devices = [w.device for w in self.workers]
            if there:
                tell(f"the {len(there)} worker(s) of this leg on device {device} are stopped and started again: "
                     "the MPS server takes no new client until every client of the device has left")

        def start(started_ids) -> None:
            """Start these workers; they are the sampler's as soon as the start has returned, before any later start
            (review of 7da8871: one started before a later start failed was left running after the sampler closed).
            A start that fails stops its own workers (:func:`start_workers`)."""
            new, _ready = start_workers([lambda d=d, i=i: make(d, i) for d, i in started_ids], log=tell,
                                        refused_on=clear)
            self.workers = self.workers + new
            self.devices = [w.device for w in self.workers]

        start(ids)
        for _round in range(START_ROUNDS):
            if not cleared:
                break
            again = []
            for w in cleared:
                again.append((w.device, self._next_worker_id))
                self._next_worker_id += 1
            cleared.clear()
            start(again)
        if cleared:
            raise WorkerError(f"the workers of this leg on device(s) {sorted({w.device for w in cleared})} were "
                              f"refused by the MPS server in {START_ROUNDS + 1} rounds of starts ({GIVEN_UP})")
        self.log(f"[{self.spec.name}] iteration {self.iteration}: now {len(self.workers)} worker(s) on "
                 f"{self._device_summary()}")
        self.device_history.append((self.iteration, list(self.devices)))
        return True

    def close(self, failing: bool = False) -> None:
        """Stop the workers, store the samples that are still in memory and free the arrays.

        If those samples cannot be stored (they are the iterations after the last checkpoint),
        that is logged, and raised unless ``failing`` says that the sampler is being closed
        because of another error, which then stays the one that is raised.
        """
        for w in self.workers:
            try:
                w.stop()
            except Exception:  # noqa: BLE001
                pass
        self.workers = []
        try:
            self.storage.close()
        except StorageError as exc:
            self.log(f"[{self.spec.name}] {exc}")
            if not failing:
                raise
        finally:
            self.arrays.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(failing=exc_type is not None)

    def _write_meta(self) -> None:
        spec = self.spec
        identity = {}
        recorded = self.storage.attributes().get("conditions")
        if spec.state_ids is not None and isinstance(recorded, dict) and "state_ids" in recorded:
            # the IDs of the states in their order, the window a boosted replica was made from, and the stages by
            # the IDs of their windows: what the analysis reads of which state is which
            # (cufep.sampling.storage.boosted_parents, cufep.analysis.mbar.stage_boundaries). Samples whose
            # conditions name no IDs (written before they existed) stay as they are, and are read as they were
            # by every entry point
            identity = {"state_ids": [int(i) for i in spec.state_ids],
                        "parent_state_ids": [None] * self.k if spec.parent_state_ids is None
                        else [None if p is None else int(p) for p in spec.parent_state_ids],
                        "stage_state_ids": spec.stage_state_ids}
        self.storage.set_meta(states=spec.states, temperature_K=spec.temperature_K,
                              backend=spec.backend, leg=spec.name,
                              iteration_ps=spec.steps_per_iteration * spec.timestep_fs * 1e-3,
                              frame_ligand=list(spec.frame_ligand), frame_ca=list(spec.frame_ca), **identity)
        if getattr(spec, "boosted_states", 0):
            # the samples of the alchemical path are read without them (cufep.sampling.storage.path_samples)
            self.storage.set_meta(boosted_states=int(spec.boosted_states))
        if spec.group_restraint is not None:
            # the order and the units of the six coordinates of the row ``restraint``, of the scheme of the restraint
            from cufep.alchemy.lddm import coordinate_record, restraint_from_dict

            named = coordinate_record(restraint_from_dict(spec.group_restraint))
            self.storage.set_meta(restraint_coordinates={key: named[key] for key in ("coordinates", "units")}
                                  | ({} if named["scheme"] == "group_centres" else {"scheme": named["scheme"]}))
        if spec.lrc is not None:
            from cufep.alchemy.lrc import TailEnergy
            tail = TailEnergy.from_dict(spec.lrc)
            self.storage.set_meta(lrc_s6=tail._s6, lrc_s12=tail._s12, lrc_cutoff_nm=tail.cutoff_nm)  # noqa: SLF001

    # -- state ------------------------------------------------------------------------
    def initialize(self, positions: np.ndarray, boxes: np.ndarray, velocities: np.ndarray | None = None,
                   water_on: np.ndarray | None = None, on_start=None) -> None:
        """Start the run: set replica coordinates, one configuration for all or one per replica.

        ``water_on`` (a leg with grand canonical moves of water): which waters interact, for all
        replicas or per replica; None: the ghosts of the start.

        The storage is emptied: samples of a run that was interrupted before its first
        checkpoint would otherwise stay in front of the samples of this one. A checkpoint of
        the start is written, so that such an interruption resumes from here. ``on_start`` is called
        after the samples were emptied and before that checkpoint is written: what the files of the leg
        say of the start of its samples follows then (eighth review of PR #18).
        """
        if self.unrecorded:
            self.storage.refuse_unrecorded()
        self._refuse_with_workers("initialize")
        self.iteration = 0
        self.start_number = self._new_start_number(0)
        self.state_of_replica = np.arange(self.k)
        self.storage.truncate(0)
        self.storage.clear_plan()
        positions, boxes = np.asarray(positions, dtype=float), np.asarray(boxes, dtype=float)
        if positions.ndim == 2:
            positions = np.broadcast_to(positions, (self.k, *positions.shape))
        if boxes.ndim == 2:
            boxes = np.broadcast_to(boxes, (self.k, 3, 3))
        self.arrays.pos[self.cur] = positions
        self.arrays.box[self.cur] = boxes
        if velocities is None:
            self.arrays.vel[self.cur] = np.nan
        else:
            v = np.asarray(velocities, dtype=float)
            self.arrays.vel[self.cur] = np.broadcast_to(v, (self.k, *v.shape)) if v.ndim == 2 else v
        if self.spec.gcmc is not None:
            on = self.spec.gcmc.initial_on() if water_on is None else np.asarray(water_on, dtype=bool)
            if on.shape[-1] != self.arrays.won.shape[-1] or on.ndim > 2 or (on.ndim == 2 and len(on) != self.k):
                raise SamplerError("the list of the waters that interact does not match this leg")
            self.arrays.won[self.cur] = np.broadcast_to(on, (self.k, on.shape[-1]))
        if on_start is not None:
            on_start()
        self.checkpoint(must=True)

    def _new_start_number(self, at_least: int) -> int:
        """The number of this start of the leg, which with the number of a worker names its random streams
        (:func:`cufep.sampling.worker.stream_seed`): never one given out before in this directory, whatever its
        checkpoint says (review of 8309f92: a leg started again in a new process before it wrote a checkpoint
        took the number of the start before, and its workers drew the same noise). The numbers given out are kept
        in :data:`STARTS_FILE` beside the samples. A file that is there and cannot be read is refused: the numbers
        it held cannot be known, and one of them could be given out again (review of ed26a1b: it was taken for no
        file)."""
        from cufep.files import publish_text

        path = self.storage.dir / STARTS_FILE
        if not path.exists():
            last = -1
        else:
            try:
                last = int(json.loads(path.read_text())["last"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise StorageError(f"{path} cannot be read ({exc}): the numbers of the starts of this leg given out "
                                   "so far are not known, and its workers could draw the random streams of an "
                                   f"earlier start again; move the file away to start the numbers from "
                                   f"{int(at_least)}, the number the checkpoint gives") from exc
        number = max(int(at_least), last + 1)
        publish_text(path, json.dumps({"last": number}))
        return number

    def restore(self) -> bool:
        """Resume from the checkpoint in the storage directory, if there is one."""
        if self.unrecorded:
            self.storage.refuse_unrecorded()
        self._refuse_with_workers("restore")
        if self.spec.settings.get("charge"):
            from cufep.alchemy.charge import check_charge_checkpoint

            check_charge_checkpoint(self.storage.dir, self.spec.conditions())
        ckpt = self.storage.read_checkpoint()
        if ckpt is None:
            return False
        if ckpt["positions"].shape != self.arrays.pos[0].shape:
            raise SamplerError("the checkpoint does not match this leg (different size or number of states)")
        states = ckpt["state_of_replica"]
        if self.spec.trajectory is not None and (
                states.dtype.kind not in "iu" or states.shape != (self.k,)
                or not np.array_equal(np.sort(states), np.arange(self.k))):
            raise SamplerError("the checkpoint has an invalid window permutation for the trajectory")
        self.arrays.pos[self.cur] = ckpt["positions"]
        self.arrays.vel[self.cur] = ckpt["velocities"]
        self.arrays.box[self.cur] = ckpt["boxes"]
        if self.spec.gcmc is not None:
            on = ckpt.get("water_on")
            if on is None or on.shape != self.arrays.won[0].shape:
                raise SamplerError("the checkpoint does not say which waters of each replica interact, as a leg "
                                   "with grand canonical moves of water needs")
            self.arrays.won[self.cur] = on
        # the rows the checkpoint names: iterations that were run without being stored have none
        # (a checkpoint of an earlier version does not say, and then every iteration had a row)
        extra = ckpt.get("extra") or {}
        if "rows" not in extra:
            # a checkpoint of an earlier version does not say how many of its iterations were stored: one
            # with iterations that were run without being stored (a warm-up) cannot be told from one
            # without, whatever its records show (review of PR 1), so it is not continued from
            from cufep.workflow import old_checkpoint_refusal

            raise StorageError(f"the leg in {self.storage.dir}: {old_checkpoint_refusal(self.storage.dir)}")
        rows = int(extra["rows"])
        if self.storage.n_iterations < rows:
            raise StorageError(
                f"{self.storage.dir} holds {self.storage.n_iterations} iterations, fewer than the "
                f"{rows} that its checkpoint names: the samples were changed after the checkpoint was written. "
                "Nothing was changed; the samples can be analysed (cufep analyze), and --reschedule starts the leg anew"
            )
        self.state_of_replica = states.astype(int)
        self.iteration = ckpt["iteration"]
        self.last_checkpoint = int(ckpt["iteration"])
        # one more start of this leg: its workers get random streams that no earlier start used
        self.start_number = self._new_start_number(int((ckpt.get("extra") or {}).get("start", 0)) + 1)
        self.storage.truncate(rows)
        return True

    def _refuse_with_workers(self, what: str) -> None:
        if self.workers:
            raise SamplerError(f"{what}() after the workers of this sampler were started: their random streams "
                               "belong to the start they were created for; create a new sampler")

    def checkpoint(self, must: bool = False) -> bool:
        """Store the samples that are in memory and the state to restart from
        (:meth:`LegStorage.write_checkpoint`: a new part of the samples, then the checkpoint).

        A reader of the leg (an analysis of the running leg) never holds a file that is written
        here, so nothing waits for it. A write that fails raises StorageError; the earlier
        checkpoint and the samples up to it are kept, and running the leg again resumes from there
        on the same backend. ``must`` (the start and the end of a run) is kept for the callers.
        """
        if self._partial_sample:
            raise SamplerError("Interrupted within a GrandFEP sample. Resume from the last complete checkpoint.")
        self.storage.write_checkpoint(
            self.arrays.pos[self.cur], self.arrays.vel[self.cur], self.arrays.box[self.cur], self.state_of_replica,
            self.iteration, extra={"start": self.start_number, "rows": self.storage.n_iterations},
            water_on=None if self.spec.gcmc is None else self.arrays.won[self.cur] > 0.5)
        self.last_checkpoint = int(self.iteration)
        return True

    def current_configurations(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Copies of (positions, boxes, state_of_replica)."""
        return self.arrays.pos[self.cur].copy(), self.arrays.box[self.cur].copy(), self.state_of_replica.copy()

    # -- iterations ---------------------------------------------------------------------
    def _timeout(self) -> float:
        return 900.0 if self._iter_seconds is None else max(300.0, 30.0 * self._iter_seconds)

    def _assignments(self, w: int) -> list[tuple[int, int]]:
        n = len(self.workers)
        return [(r, int(self.state_of_replica[r])) for r in range(self.k) if r % n == w]

    def _workers_of_replicas(self) -> np.ndarray:
        """(replicas x 2): the worker that runs each replica, as :meth:`_assignments` spreads them, by the pair
        that names a worker process and its random streams: the start of the leg and the number of the worker
        within that start (:func:`cufep.sampling.worker.stream_seed`). The worker is the one that gave the result of
        the iteration just made (``_ran_by``, fixed by :meth:`_advance` when the result came)."""
        n = len(self.workers)
        ran_by = getattr(self, "_ran_by", None)
        ids = ran_by if ran_by is not None and len(ran_by) == n else [worker.worker_id for worker in self.workers]
        return np.array([[self.start_number, ids[r % n]] for r in range(self.k)], dtype="i4")

    def _records_what_replicas_sample(self) -> bool:
        """Whether replicas record the binding site, restraint coordinates or water density. Then every row
        also says which structure they are of (:data:`cufep.sampling.storage.RECORD_ROWS`)."""
        return (self.spec.site is not None or self.spec.group_restraint is not None
                or self.spec.grandfep_equilibration_steps is not None)

    def _restart_worker(self, w: int) -> set[int]:
        """Replace worker ``w`` by a new process on its device. Returns the workers that were replaced: ``w``,
        and with it the other workers of this leg on that device if the MPS server refused the new one. After a
        fatal GPU error on a device the server takes no new client until every client of the device has left;
        a worker of this leg there that had nothing left to compute would stay until it is given work, which
        it is not while its leg waits for the replacement (review of the fix of issue #37). The error has made
        the Contexts of those workers useless, so nothing is lost with them; what they computed in this
        iteration before the error stays."""
        ctx = mp.get_context("spawn")

        def number() -> int:
            self._next_worker_id += 1
            return self._next_worker_id - 1

        return set(replace_worker(
            self.workers, w,
            lambda device, n: _Process(ctx, self.spec, device, self.arrays.names, n, self.start_number),
            number, lambda text: self.log(f"[{self.spec.name}] {text}")))

    def _keep_failure(self, worker, w: int, attempt: int, error: BaseException) -> None:
        """Keep the configurations ``worker`` (at position ``w``) was given in this iteration, from which its replicas
        are run again, with what names it and its failure (:func:`keep_failure`), and tell the log which replicas and
        states it had and its process (the MPS server names its clients by their process: issue #37)."""
        replicas = [r for r, _ in self._assignments(w)]
        states = [int(self.state_of_replica[r]) for r in replicas]
        process = process_of(worker)
        record = {"leg": self.spec.name, "iteration": int(self.iteration), "attempt": int(attempt),
                  "start": int(self.start_number), "worker": int(worker.worker_id), "device": worker.device,
                  "process": process, "replicas": replicas, "states": states, "error": str(error),
                  "mps_log": mps_log_of_this_run()}
        if self.spec.state_ids is not None:
            record["state_ids"] = [int(self.spec.state_ids[s]) for s in states]
        water_on = None if self.spec.gcmc is None else self.arrays.won[self.cur][replicas] > 0.5
        kept = kept_failure(self.failures_dir, f"start{self.start_number}_iteration{self.iteration}_worker"
                            f"{worker.worker_id}", record, self.arrays.pos[self.cur][replicas],
                            self.arrays.box[self.cur][replicas], self.arrays.vel[self.cur][replicas], water_on)
        self.log(f"[{self.spec.name}] iteration {self.iteration}: worker {worker.worker_id} (device {worker.device}, "
                 f"process {process}) failed with replica(s) {replicas} in state(s) {states}; {kept}")

    def _advance(self, record: bool, steps: int | Segment | None, *, capture=False) -> list[dict]:
        """One iteration or exchange segment on every worker.

        Workers read buffer ``cur`` and write the other one, so a worker that fails (a replica that
        became non-finite, a fault of a kernel, a process that died or hung) leaves the iteration's
        input intact. Its replicas are then run again from the same configurations on a new worker of
        its device, with the random stream of the new worker, :data:`WORK_ATTEMPTS` times in all at
        most; only then is the failure raised, and the leg fails with it. It is not repeated on stock
        OpenMM (the owner's decision of 2026-12-15).
        """
        for w, worker in enumerate(self.workers):
            worker.submit(self.cur, self._assignments(w), self.iteration, record, steps, capture)
        timeout = self._timeout()
        results: list[dict | None] = [None] * len(self.workers)
        # the worker that gave each result, fixed when it gave it: a worker that gave its result can be replaced
        # later in this iteration with another of its device (review of b5f706b: the record named the successor)
        ran_by: list[int] = [worker.worker_id for worker in self.workers]
        failed: list[tuple[int, WorkerError, object]] = []
        for w, worker in enumerate(self.workers):
            try:
                results[w], ran_by[w] = worker.result(timeout), worker.worker_id
            except WorkerError as exc:
                failed.append((w, exc, worker))
        # what every worker that failed in this iteration was given is kept before any of them is replaced: a
        # replacement that fails (refused by the MPS server, or work given up) ends the iteration, and the workers
        # after it would not be kept (the owner's review of 1e5f569: the source of a fault may be among them)
        for w, exc, worker in failed:
            self._keep_failure(worker, w, 1, exc)
        replaced: set[int] = set()       # a worker that failed may have been replaced with another of its device
        for w, exc, _worker in failed:
            if self.inline:
                raise exc
            error, new = exc, w in replaced
            for attempt in range(2, WORK_ATTEMPTS + 1):
                self.log(f"[{self.spec.name}] iteration {self.iteration}: {str(error).splitlines()[0][:200]}; "
                         f"restarting worker {w} and repeating its replicas (attempt {attempt} of at most "
                         f"{WORK_ATTEMPTS})")
                self.restarts += 1
                if not new:
                    replaced |= self._restart_worker(w)
                new = False
                self.workers[w].submit(self.cur, self._assignments(w), self.iteration, record, steps, capture)
                try:
                    results[w], ran_by[w] = self.workers[w].result(timeout), self.workers[w].worker_id
                    break
                except WorkerError as again:
                    error = again
                    self._keep_failure(self.workers[w], w, attempt, again)
            else:
                raise WorkerError(f"worker {w} failed {WORK_ATTEMPTS} times from the same configurations at iteration "
                                  f"{self.iteration} ({GIVEN_UP}): {error}") from error
        self._ran_by = ran_by
        return results

    def _advance_grandfep(self, record, swaps, *, capture):
        """Run a whole sample interval, preserving the clock across samples and restarts.

        Only the final state assignment and energy matrix are a sample. Accumulate
        proposals in order, each tagged with the state at the instant of the move.
        A worker retry stays within its segment. Between segments the controller
        must never checkpoint a partial row under the previous iteration number.
        """
        self._partial_sample = True
        initial = self.state_of_replica
        history = []
        elapsed = np.zeros(len(self.workers))
        spec = self.spec
        for segment in segments(self.iteration, spec.steps_per_iteration, spec.grandfep_equilibration_steps,
                                spec.gcmc is not None):
            batch = self._advance(record and segment.sample, segment, capture=capture and segment.sample)
            self.cur = 1 - self.cur
            sampled_states = self.state_of_replica
            if self.exchange and segment.exchange is not None:
                self.state_of_replica = exchange_neighbours(self.arrays.u, sampled_states, segment.exchange,
                                                           spec.seed, swaps)
            for w, res in enumerate(batch):
                elapsed[w] += res.get("seconds", 0.)
                if segment.sample:
                    res["seconds"] = float(elapsed[w])
                elif "ncmc" in res:
                    history.append({k: res[k] for k in ("relocation", "gcmc", "ncmc") if k in res})
        self.attempted += int(swaps[:, 0].sum())
        self.accepted += int(swaps[:, 1].sum())
        return history + batch, sampled_states, self.state_of_replica, float(np.mean(initial != self.state_of_replica))

    def run(self, n_iterations: int, record_stride: int = 4, checkpoint_stride: int = 100,
            store: bool = True, steps: int | None = None, progress_every: int = 0,
            on_iteration=None) -> list[IterationStats]:
        """Run ``n_iterations`` more iterations.

        ``on_iteration(sampler, stats)`` is called after every iteration; it may call
        :meth:`set_devices`.
        """
        if self._partial_sample:
            raise SamplerError("Interrupted within a GrandFEP sample. Resume from the last complete checkpoint.")
        grandfep = self.spec.grandfep_equilibration_steps is not None
        if steps is not None and int(steps) != self.spec.steps_per_iteration:
            if grandfep:
                raise ValueError("A GrandFEP sample must have the configured number of MD steps")
            if self.spec.trajectory is not None:
                raise ValueError("A trajectory sample must have the configured number of MD steps")
        if self.unrecorded and store:
            self.storage.refuse_unrecorded()
        if steps is not None:                        # in this process: never a WorkerError
            self.spec.check_segment(int(steps), f"the MD of one replica in one iteration ({int(steps)} steps asked)")
        self.start()
        stats: list[IterationStats] = []
        for _ in range(int(n_iterations)):
            t0 = time.perf_counter()
            record = store and record_stride > 0 and self.iteration % record_stride == 0
            trajectory = self.spec.trajectory
            capture = store and trajectory is not None and trajectory.due(self.storage.n_iterations)
            swaps = np.zeros((max(0, self.k - 1), 2), dtype="i8")
            if grandfep:
                results, sampled_states, new, frac = self._advance_grandfep(record, swaps, capture=capture)
                u = self.arrays.u.copy()
            else:
                results = self._advance(record, steps, capture=capture)
                self.cur = 1 - self.cur
                u = self.arrays.u.copy()
                sampled_states = self.state_of_replica.copy()
                frac = 0.0
                new = sampled_states
                if self.spec.bar_precalculation:
                    new = exchange_neighbours(u, sampled_states, self.iteration, self.spec.seed, swaps)
                    self.accepted += int(swaps[:, 1].sum())
                    self.attempted += int(swaps[:, 0].sum())
                    frac = float(np.mean(new != sampled_states))
                elif self.exchange:
                    rng = np.random.default_rng([int(self.spec.seed) & 0x7FFFFFFF, self.iteration, 0x5EED])
                    new, acc, att = mix_replicas(u, self.state_of_replica, rng, neighbour_counts=swaps)
                    frac = float(np.mean(new != self.state_of_replica))
                    self.accepted += acc
                    self.attempted += att
            if store:
                # the water relocation moves of this iteration, by the state they were made in:
                # attempted into the sphere, accepted, attempted out of it, accepted
                relocations = None
                if self.spec.relocation is not None:
                    relocations = np.zeros((len(sampled_states), 4), dtype="i8")
                    for res in results:
                        for state_index, direction, accepted in (res or {}).get("relocation", ()):
                            column = 0 if direction == "in" else 2
                            relocations[state_index, column] += 1
                            relocations[state_index, column + 1] += int(accepted)
                # the grand canonical moves of water: cufep.sampling.gcmc.COUNTS by state, the number of
                # waters in the sphere that of the last move of the iteration (-1: no move)
                gcmc = None
                if self.spec.gcmc is not None:
                    gcmc = np.zeros((len(sampled_states), 5), dtype="i8")
                    gcmc[:, 4] = -1
                    for res in results:
                        for state_index, counts in (res or {}).get("gcmc", ()):
                            gcmc[state_index, :4] += np.asarray(counts[:4], dtype="i8")
                            gcmc[state_index, 4] = int(counts[4])
                # records carry the row of their iteration: iterations that are not stored (a warm-up
                # with store=False) have no row
                # the terminal flip moves of this iteration, by the state they were made in: attempted, accepted
                flips = None
                if self.spec.flip is not None:
                    flips = np.zeros((len(sampled_states), 2), dtype="i8")
                    for res in results:
                        for state_index, _group, accepted in (res or {}).get("flip", ()):
                            flips[state_index, 0] += 1
                            flips[state_index, 1] += int(accepted)
                # the numbers of the binding site of every configuration of this iteration, by the state it was
                # simulated in (sampling.record_every_window)
                site = None
                if self.spec.site is not None:
                    site = np.full((len(sampled_states), len(self.spec.site["columns"])), np.nan, dtype="f4")
                    for res in results:
                        for state_index, numbers in (res or {}).get("site", ()):
                            site[state_index] = numbers
                # the six coordinates of the restraint between groups in every configuration of this iteration, by
                # the state it was simulated in (restraints.type: lddm; cufep.analysis.restraint_drift)
                restraint = None
                if self.spec.group_restraint is not None:
                    restraint = np.full((len(sampled_states), 6), np.nan)
                    for res in results:
                        for state_index, coordinates in (res or {}).get("restraint", ()):
                            restraint[state_index] = coordinates
                # which structure the records of this iteration are of, by replica: the cell of its configuration
                # (the buffer the workers have just written), the worker that ran it (the one that gave the
                # result: a worker restarted in this iteration has its new number), and its state after the
                # exchange; its state before it is ``sampled_states``
                followed = {}
                if self.spec.charge_solute:
                    count = len(self.spec.settings["charge"]["atoms"])
                    ions = np.full((len(sampled_states), count, 2), np.nan)
                    for res in results:
                        for state_index, values in (res or {}).get("ion_distances", ()):
                            ions[state_index] = values
                    if not np.isfinite(ions).all():
                        raise ValueError("missing or non-finite charged-site distances")
                    followed["ion_distances"] = ions
                if self._records_what_replicas_sample():
                    followed.update(box=self.arrays.box[self.cur].copy(), workers=self._workers_of_replicas(),
                                    states_after=new)
                if grandfep:
                    # Several exchanges can separate samples. Use each replica's mask at the
                    # sample, since summing state-wise acceptances would mix different replicas.
                    followed["active_waters"] = (np.count_nonzero(self.arrays.won[self.cur], axis=1)
                                                 if self.spec.gcmc is not None
                                                 else np.full(self.k, len(self.spec.relocation.waters)))
                if self.spec.relocation is not None or self.spec.gcmc is not None:
                    from cufep.sampling.swap_spec import trial_row

                    trials = trial_row(self.spec, results)
                    if trials is not None:
                        followed["ncmc"] = trials
                boosts = [entry for res in results for entry in (res or {}).get("gamd_boost", ())]
                if boosts:
                    by_state = np.full((len(sampled_states), len(boosts[0][1])), np.nan)
                    for state_index, values in boosts:
                        by_state[state_index] = values
                    followed["gamd_boost"] = by_state
                if capture:
                    followed["trajectory"] = trajectory.snapshot(
                        self.storage.n_iterations, self.arrays, self.cur, self.spec.gcmc is not None)
                row = self.storage.append(u, sampled_states, self.arrays.vol.copy(), swaps=swaps,
                                          relocations=relocations, gcmc=gcmc, flips=flips, site=site,
                                          restraint=restraint, **followed)
                for res in results:
                    if res.get("recorded"):
                        self.storage.append_record(row, res["recorded"])
            self.state_of_replica = new
            self.iteration += 1
            self._partial_sample = False
            if store and checkpoint_stride > 0 and self.iteration % checkpoint_stride == 0:
                self.checkpoint()
            dt = time.perf_counter() - t0
            self._iter_seconds = dt if self._iter_seconds is None else 0.9 * self._iter_seconds + 0.1 * dt
            worker_seconds = [float(res.get("seconds", 0.0)) for res in results if res]
            stats.append(IterationStats(self.iteration, dt, frac, max(worker_seconds, default=0.0),
                                        float(sum(worker_seconds))))
            self.busy_seconds += float(sum(worker_seconds))
            self.worker_seconds_available += dt * len(self.workers)
            if on_iteration is not None:
                on_iteration(self, stats[-1])
            if progress_every and self.iteration % progress_every == 0:
                self.log(f"[{self.spec.name}] iteration {self.iteration}: {self._iter_seconds:.2f} s/iteration, "
                         f"{100 * frac:.0f}% of replicas changed state")
        if store:
            self.checkpoint(must=True)
        return stats
