"""The steps of a leg that do not depend on its protocol, for the ABFE (:func:`cufep.workflow.run_leg`) and the
relative calculation (:func:`cufep.rbfe.leg.run_hybrid_leg`).

A leg is a System whose lambda states go from one end state to the other (:mod:`cufep.engine.protocol`). Its run:
the pre-equilibration of the System at the first end (:func:`pre_equilibrated`), the backend
(:func:`chosen_backend`), the lambda windows with the start configurations of their replicas (stored, chosen by a
precalculation of adaptive lambda scheduling, :func:`adaptive_windows`, or given and started from a configuration,
:func:`starts_from`, or as a precalculation starts its windows, :func:`starts_as_a_precalculation`), the replica
exchange (:func:`cufep.workflow.sample_leg`; a failure during it is recovered on the backend of the leg and never
repeated on stock OpenMM, the owner's decision of 2026-12-15), and the analysis of its samples
(:func:`path_result`): the free energy along the path of the leg (``delta_g``), its standard error, the checks of
the analysis and the windows. What a protocol adds (the restraint of the ABFE, the hybrid topology of a relative
leg) and how it names its result are its own.
"""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: how the result of a leg tells the user to run it again: the command and its option for the unit of the leg
ABFE_COMMAND = "cufep run CONFIG --ligand NAME"


@dataclass
class LegRun:
    """What the run of one leg carries through its steps."""

    job: object                     # the job of the leg (cufep.engine.jobs)
    cfg: object                     # its configuration (cufep.config.schema.CommonConfig)
    leg_dir: Path
    log: object
    seed: int
    notes: list[str] = field(default_factory=list)
    gamd: dict | None = None
    timing: dict = field(default_factory=lambda: {"phases": {}, "started": time.time()})

    @property
    def device0(self) -> int | None:
        """The GPU the job goes on with: the first of those it holds now (None without GPUs). Read from the job
        each time: the MD for the restraint leaves the job on the first GPU of its grant
        (:func:`cufep.workflow.restraint_trajectories`), which need not be the one the leg began on, and what is
        asked or made on "the GPU of the leg" after it (the question to the plugin of :func:`chosen_backend`) must
        go there, not to a GPU the job has left."""
        devices = self.job.devices
        return devices[0] if devices else None

    def timed(self, name: str, t_start: float) -> None:
        self.timing["phases"][name] = self.timing["phases"].get(name, 0.0) + (time.perf_counter() - t_start)


def open_leg(job, cfg) -> LegRun:
    """The directory and the log of a leg, with what it had set aside when its windows are determined again
    (``--reschedule``)."""
    from cufep.workflow import _Log, archive_leg, leg_seed

    leg_dir = job.leg_dir
    leg_dir.mkdir(parents=True, exist_ok=True)
    log = _Log(leg_dir / "log.txt", prefix=f"[{job.tag}] ")
    if job.reschedule:
        # (set aside once for a start: by the scheduler as it began the leg, where it did, else here)
        done = getattr(job, "set_aside", None)
        previous = archive_leg(leg_dir) if done is None else (leg_dir / done if done else None)
        if previous is not None:
            log(f"the lambda windows are determined again; the windows and samples this leg had are in "
                f"{previous.name}/")
    recoveries = list(getattr(job, "recoveries", None) or [])
    for note in recoveries:
        log(note)
    return LegRun(job=job, cfg=cfg, leg_dir=leg_dir, log=log, seed=leg_seed(cfg, job.repeat, job.leg),
                  notes=recoveries)


def pre_equilibrated(run: LegRun, prep: dict, system, barostat: str, membrane_info: dict, *,
                     timestep_fs: float | None = None, recovery_record: Path | None = None):
    """The pre-equilibration of the leg (``equil.npz``), made if the leg has none, checked against the settings of
    this run: ``(its arrays, whether its file records what it was made with)``."""
    from cufep.workflow import check_equil_file, check_missing_equilibration, kept_time_step, run_pre_equilibration

    equil_file = run.leg_dir / "equil.npz"
    leg = run.job.leg
    if not equil_file.exists():
        check_missing_equilibration(run.cfg, run.leg_dir)
        t0 = time.perf_counter()
        # (a leg that goes on from samples made at the lowered time step is pre-equilibrated at it)
        if timestep_fs is None:
            timestep_fs = kept_time_step(run.cfg, run.leg_dir)
        run_pre_equilibration(run.cfg, leg, prep, system, barostat, membrane_info, run.seed, equil_file, run.device0,
                              run.log, timestep_fs=timestep_fs, recovery_record=recovery_record)
        run.timed("pre_equilibration", t0)
    eq = np.load(equil_file)
    in_membrane = leg == "complex" and barostat == "membrane"
    return eq, check_equil_file(eq, equil_file, run.cfg, leg, in_membrane, run.seed, run.log)


def chosen_backend(run: LegRun, system) -> str:
    """The backend the leg runs on: the one of the configuration (or stock OpenMM where the plugin cannot run the
    System), and the backend of its samples if it has some (samples of two backends are never mixed)."""
    from cufep.sampling.storage import stored_backend
    from cufep.workflow import _choose_backend

    backend_name, notes = _choose_backend(run.cfg, system, run.log, run.device0)
    run.notes += notes
    made_with = stored_backend(run.leg_dir / "hrex")
    if made_with is not None and made_with != backend_name:
        run.log(f"this leg goes on with {made_with}, the backend its samples were made with "
                f"(this run would have chosen {backend_name})")
        run.notes.append(f"the leg was continued on {made_with}, the backend its samples were made with")
        backend_name = made_with
    return backend_name


def start_of_the_process(job) -> int:
    """The number of the start of the process of a leg: 0 as the leg is started, one more for every time the
    scheduler started it again in a new process after a failure (``job.recoveries``, :mod:`cufep.scheduler`). The
    random streams of what this process runs itself (the integrator and barostat of its Context, its water moves)
    and of the workers of its precalculations take it, so that a leg started again does not draw the noise that
    went before the failure; 0 leaves them as they always were (review of ed26a1b and of 7da8871)."""
    return len(getattr(job, "recoveries", None) or [])


def leg_seeds(seed: int, start: int = 0) -> tuple[int, int]:
    """(integrator, barostat) seeds of the Context of the process of a leg: ``seed`` + 6 and + 5 as they always
    were for the first start (``start`` 0), streams of their own of :data:`cufep.sampling.worker.LEG_PROCESS_WORKER`
    for every later start (:func:`start_of_the_process`)."""
    if not start:
        return seed + 6, seed + 5
    from cufep.sampling.worker import BAROSTAT_STREAM, INTEGRATOR_STREAM, LEG_PROCESS_WORKER, stream_seed

    return (stream_seed(seed, start, LEG_PROCESS_WORKER, INTEGRATOR_STREAM),
            stream_seed(seed, start, LEG_PROCESS_WORKER, BAROSTAT_STREAM))


def leg_context(spec, system, box, positions, velocities, device, seed: int, start: int = 0, log=None):
    """A Context of this process for the windows of a leg: the System prepared by the backend of ``spec``, its
    barostat (none for ``spec.barostat`` none), the integrator, and the configuration (``positions`` may be a
    function of the Context, for positions that depend on its molecules). ``seed`` is the seed of the leg, ``start``
    the start of its process (:func:`leg_seeds`). A Context the NVIDIA MPS server does not take yet is made again
    after a while, as a worker is (:func:`cufep.sampling.hrex.context_taken`, told to ``log``)."""
    import openmm as mm
    import openmm.unit as u

    from cufep.sampling.hrex import context_taken
    from cufep.sampling.worker import backend_of, integrator_of

    backend = backend_of(spec)
    integrator_seed, barostat_seed = leg_seeds(seed, start)
    prepared = backend.prepare_system(system, device)
    T = spec.temperature_K * u.kelvin
    if spec.barostat == "membrane":
        prepared.addForce(backend.make_membrane_barostat(spec.pressure_bar * u.bar, T, spec.barostat_frequency,
                                                         seed=barostat_seed))
    elif spec.barostat != "none":
        prepared.addForce(backend.make_isotropic_barostat(spec.pressure_bar * u.bar, T, spec.barostat_frequency,
                                                          seed=barostat_seed))
    def made() -> tuple:
        # an integrator of its own for every attempt: one given to a Context that failed may be bound to it
        integ = integrator_of(spec, backend, integrator_seed)
        return backend.make_context(prepared, integ, device), integ

    ctx, integ = context_taken(made, "the Context of the leg", log)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in box])
    ctx.setPositions(positions(ctx) if callable(positions) else positions)
    ctx.setVelocities(velocities)
    return ctx, integ


def granted_devices(job, n_windows: int, work_per_window: float, what: str) -> list:
    """The GPUs for ``n_windows`` windows that run at the same time: those the scheduler grants (pinned: the job
    cannot move these workers), else those of the job."""
    devices = list(job.devices)
    if job.control is not None:
        granted = job.control.request_devices(n_windows, n_windows * work_per_window / max(1, job.oversubscription),
                                              pinned=True, what=what)
        if granted:
            # The next inline Context must use the current grant. On a
            # return to serial work the scheduler keeps its first GPU.
            job.devices = granted[:1]
            devices = granted
    return devices


def adaptive_windows(run: LegRun, pool_spec, ctx, integ, stages, als, n_atoms: int,
                     decoupled_end: dict | None = None):
    """The lambda windows of a precalculation of adaptive lambda scheduling and the start configurations of their
    replicas, from the configuration of ``ctx``. The windows of an iteration run at the same time on the GPUs the
    scheduler grants; without workers one after another on ``ctx`` (the same windows from the same start
    configurations either way, :func:`cufep.alchemy.schedule.adaptive_schedule`), with the water moves of the leg
    made on ``ctx`` as a worker makes them (:func:`cufep.sampling.worker.window_mover_on`). With ``decoupled_end``
    the decoupled-side windows of its first iteration start from MD at the decoupled end
    (``lambda_schedule.decoupled_end_start`` of an absolute complex leg)."""
    from cufep.alchemy.candidates import initial_window_indices
    from cufep.alchemy.schedule import adaptive_schedule, first_iteration_states

    T, timestep_fs = pool_spec.temperature_K, pool_spec.timestep_fs
    n_first = sum(len(initial_window_indices(als.initial_windows[st], als.candidates)) for st in stages) \
        - (len(stages) - 1)
    first = None if decoupled_end is None else \
        first_iteration_states(stages, als.initial_windows, als.candidates, als.rest2_scale, als.path)
    made, moves = from_both_ends(run, pool_spec, ctx, integ, first, als, decoupled_end)
    window_ps = als.window_ps + als.equilibration_ps
    if run.cfg.sampling.gamd.enabled:
        from cufep.sampling.gamd import settings

        als.gamd = settings(run.cfg.sampling.gamd, timestep_fs, run.gamd)
        window_ps += 1000 * run.cfg.sampling.gamd.calibration_ns
    with window_workers(run, pool_spec, ctx, n_first, window_ps, n_atoms,
                        f"the precalculation of the lambda schedule ({n_first} lambda windows)", moves) as workers:
        return adaptive_schedule(ctx, integ, stages, T, timestep_fs, als, run.log, decoupled_end=made, **workers)


def length_windows(run: LegRun, pool_spec, ctx, integ, stages, als, first: dict, n_atoms: int):
    """The lambda windows of a leg placed by thermodynamic length with their number fixed, and the start
    configurations of their replicas, from the configuration of ``ctx``
    (:func:`cufep.alchemy.schedule.length_schedule`; ``first``: the lambda values each stage starts with). The
    windows of a placement run at the same time on the GPUs the scheduler grants, as those of a precalculation of
    adaptive lambda scheduling do; without workers one after another on ``ctx``."""
    from cufep.alchemy.schedule import length_schedule

    n_first = sum(len(values) for values in first.values()) - (len(stages) - 1)
    with window_workers(run, pool_spec, ctx, n_first, (als.window_ps + als.equilibration_ps) / 2.0, n_atoms,
                        f"the placement of {n_first} lambda windows by thermodynamic length") as workers:
        return length_schedule(ctx, integ, stages, pool_spec.temperature_K, pool_spec.timestep_fs, als, first,
                               run.log, **workers)


def from_both_ends(run: LegRun, pool_spec, ctx, integ, states, als, decoupled_end: dict | None) -> tuple:
    """``lambda_schedule.decoupled_end_start``: the start configurations of the windows ``states`` with those of the
    decoupled side from MD at the decoupled end (:func:`cufep.alchemy.schedule.starts_from_both_ends`), made in this
    process on ``ctx``, which holds one GPU, before workers are taken for the windows: the GPUs the windows will run
    on are free for other jobs while the MD at the end runs. (Until 2026-12-01 it ran on a worker beside the other
    windows, and the workers the leg had been granted waited for it.) The water moves of the leg are made in it as a
    worker makes them (:func:`cufep.sampling.worker.window_mover_on`), and the same mover is the one of ``ctx``
    afterwards (:func:`window_workers`). Returns ``(the starts, (mover, MD steps between its moves))``, or
    ``(None, None)`` without the setting."""
    if decoupled_end is None:
        return None, None
    from cufep.alchemy.schedule import starts_from_both_ends
    from cufep.sampling.worker import LEG_PROCESS_WORKER, window_mover_on

    # (a random stream of its own: workers of a pool may run the windows of this start afterwards)
    moves = window_mover_on(pool_spec, ctx, worker_id=LEG_PROCESS_WORKER, start=start_of_the_process(run.job))
    run.log(f"lambda windows: the walk, the MD at the decoupled end and the walk back in this process, before workers "
            f"are taken for the {len(states)} windows")
    made = starts_from_both_ends(ctx, integ, list(states), pool_spec.temperature_K, pool_spec.timestep_fs, als,
                                 decoupled_end, *moves)
    return made, moves


def context_device(ctx) -> int | None:
    """The GPU a Context runs on, as its platform names it (CUDA's ``DeviceIndex``, the first where it names
    several); None for a Context without one (the CPU platform, no Context)."""
    try:
        platform = ctx.getPlatform()
        if platform.getName() != "CUDA":
            return None
        return int(str(platform.getPropertyValue(ctx, "DeviceIndex")).split(",")[0])
    except Exception:  # noqa: BLE001  a Context that cannot say holds none the pool must know of
        return None


@contextmanager
def window_workers(run: LegRun, pool_spec, ctx, n_windows: int, window_ps: float, n_atoms: int, what: str,
                   moves: tuple | None = None):
    """What runs the windows of a precalculation, as the keyword arguments of
    :func:`cufep.alchemy.schedule.adaptive_schedule` and :func:`cufep.alchemy.schedule.precalculation_starts`: a pool
    of workers on the GPUs the scheduler grants for ``n_windows`` windows of ``window_ps`` at the same time; without
    workers the windows run one after another on ``ctx``, with the water moves of the leg made on it as a worker
    makes them (:func:`cufep.sampling.worker.window_mover_on`). ``moves``: the mover of ``ctx`` and its MD steps
    where this process has one already (:func:`from_both_ends`): a Context has one mover, which knows which waters
    interact in it."""
    from cufep.sampling.hrex import FAILURES_DIR, WindowPool
    from cufep.sampling.worker import window_mover_on
    from cufep.workflow import md_work

    job = run.job
    devices = granted_devices(job, n_windows, md_work(window_ps, n_atoms, run.cfg.sampling.time_per_iteration_ps),
                              what)
    if job.inline or len(devices) < 2:
        mover, interval_steps = (moves if moves is not None
                                 else window_mover_on(pool_spec, ctx, start=start_of_the_process(job)))
        yield {"mover": mover, "interval_steps": interval_steps}
    else:
        # the Context of the leg (ctx), on the GPU it was made on (after the MD for the restraint that need not be
        # run.device0: review of 8309f92): the pool must not wait there for a server that waits for it
        with WindowPool(pool_spec, devices[:n_windows], run.log, holds=context_device(ctx),
                        start=start_of_the_process(job), failures_dir=run.leg_dir / FAILURES_DIR) as pool:
            yield pool_workers(pool, pool_spec, ctx, None if moves is None else moves[0])


def pool_workers(pool, pool_spec, ctx, mover=None) -> dict:
    """The keyword arguments for windows that run on the workers of ``pool`` while ``ctx``, the Context of the leg,
    walks through them: the pool, and what keeps which waters interact in ``ctx`` where the leg makes grand canonical
    moves of water (``mover``, the one ``ctx`` has, else :func:`cufep.sampling.worker.walk_waters_on`), so that a
    walk from a configuration of another Context has the waters of that configuration (review of 7d9b4eb: the walk
    back from the decoupled end had the ghosts of the start, and the windows it started were given those)."""
    from cufep.sampling.worker import walk_waters_on

    return {"pool": pool, "mover": mover if mover is not None else walk_waters_on(pool_spec, ctx)}


#: how windows that a leg does not choose itself get the configurations of their replicas with
#: ``lambda_schedule.start_configurations: precalculation``: as a precalculation of adaptive lambda scheduling
#: starts the windows of its first iteration (:func:`starts_as_a_precalculation`)
PRECALCULATION_START = "walk, then the MD of a window of a precalculation"


def precalculation_start_record(als, timestep_fs: float) -> dict:
    """What the record of start configurations says of windows started by :func:`starts_as_a_precalculation`: the
    start, and the MD each window got as integrated (its part of the walk, and the MD of a window of the
    precalculation). One record for the legs of an absolute and of a relative calculation."""
    from cufep.alchemy.schedule import precalculation_md_ps

    return {"start_configurations": PRECALCULATION_START, **precalculation_md_ps(als, timestep_fs)}


def starts_as_a_precalculation(run: LegRun, pool_spec, ctx, integ, schedule, als, n_atoms: int,
                               decoupled_end: dict | None = None) -> list:
    """The start configurations of windows a leg does not choose itself, made as a precalculation of adaptive
    lambda scheduling makes those of the windows of its first iteration, from the configuration of ``ctx``
    (:func:`cufep.alchemy.schedule.precalculation_starts`): on the backend of the leg, with its water moves, the
    windows at the same time on the GPUs the scheduler grants. With ``decoupled_end`` the last windows start from
    MD at the decoupled end (``lambda_schedule.decoupled_end_start`` of an absolute complex leg)."""
    from cufep.alchemy.schedule import precalculation_starts

    n = len(schedule.states)
    made, moves = from_both_ends(run, pool_spec, ctx, integ, schedule.states, als, decoupled_end)
    with window_workers(run, pool_spec, ctx, n, als.window_ps + als.equilibration_ps, n_atoms,
                        f"the start of {n} lambda windows as a precalculation starts them", moves) as workers:
        return precalculation_starts(ctx, integ, list(schedule.states), pool_spec.temperature_K, pool_spec.timestep_fs,
                                     als, decoupled_end=made, **workers)


def starts_from(run: LegRun, start_spec, schedule, start: tuple | list, system, n_atoms: int, minimize_steps: int,
                md_ps: float) -> list:
    """Start each window from a common tuple (positions, box, velocities) or a list in window order.
    Each window may be minimised (``minimize_steps``) or run MD (``md_ps``) or both. Zero ps means no MD.
    Run all windows at the same time on the GPUs the leg is granted (in this process one after another
    where it has no workers), on the backend of ``start_spec``. The water moves of the leg are made in that MD
    either way (:func:`cufep.sampling.worker.window_mover_on`), and a configuration of a leg with grand canonical
    moves of water comes with the waters that interact in it."""
    from cufep.alchemy.schedule import run_window
    from cufep.backends.base import release_runtime_contexts
    from cufep.sampling.hrex import FAILURES_DIR, WindowPool
    from cufep.sampling.worker import window_mover_on
    from cufep.steps import md_steps
    from cufep.workflow import md_work

    job = run.job
    configs = start if isinstance(start, list) else [start] * len(schedule.states)
    steps = md_steps(md_ps, start_spec.timestep_fs, least=0 if md_ps == 0 else 1)
    tasks = [{"state": state.to_dict(), "protocol": state.protocol, "config": config, "stages": [], "candidates": 2,
              "temperature_K": start_spec.temperature_K, "equilibration_steps": steps,
              "n_samples": 0, "steps_per_sample": 1, "minimize_steps": minimize_steps}
             for state, config in zip(schedule.states, configs, strict=True)]
    # For scheduling only, count one force evaluation per minimiser iteration as one MD step.
    # A minimisation without any MD still competes for workers with the other legs.
    work_ps = md_ps + minimize_steps * start_spec.timestep_fs / 1000.
    devices = granted_devices(job, len(tasks), md_work(work_ps, n_atoms, run.cfg.sampling.time_per_iteration_ps),
                              f"the start of {len(tasks)} lambda windows")
    if not job.inline and len(devices) >= 2:
        with WindowPool(start_spec, devices[:len(tasks)], run.log,
                        start=start_of_the_process(job), failures_dir=run.leg_dir / FAILURES_DIR) as pool:
            done = pool.run(tasks)
    else:
        positions, box, velocities = configs[0][:3]
        ctx, integ = leg_context(start_spec, system, box, positions, velocities, run.device0, start_spec.seed,
                                 start=start_of_the_process(job), log=run.log)
        mover, interval_steps = window_mover_on(start_spec, ctx, start=start_of_the_process(job))
        done = [run_window(ctx, integ, task, mover, interval_steps) for task in tasks]
        del ctx, integ, mover
        release_runtime_contexts(run.log)  # A leg granted one worker can use a pool in the next pass (issue #37).
    return [d["config"] for d in done]


def calibrate_given(run, pool_spec, system, schedule, configs):
    """Use independent streams and a fresh Context whose water switches start in their initial state."""
    from dataclasses import replace

    spec = replace(pool_spec, seed=run.seed + 31)
    positions, box, velocities = configs[0][:3]
    ctx, integ = leg_context(spec, system, box, positions, velocities, run.device0, spec.seed,
                             start=start_of_the_process(run.job), log=run.log)
    return calibrate_windows(run, spec, ctx, integ, schedule, configs, system.getNumParticles())


def calibrate_windows(run, pool_spec, ctx, integ, schedule, configs, n_atoms):
    """Calibrate given windows independently, keeping both endpoints unchanged."""
    from cufep.alchemy.gamd_schedule import freeze, progress, steps
    from cufep.alchemy.schedule import run_tasks
    from cufep.sampling.gamd import settings

    config = run.cfg.sampling.gamd
    spec = settings(config, pool_spec.timestep_fs, run.gamd)
    if pool_spec.gcmc is not None:
        configs = [(*c, pool_spec.gcmc.initial_on()) if len(c) == 3 else c for c in configs]
    tasks = [{"state": state.to_dict(), "protocol": state.protocol, "config": start, "stages": [],
              "temperature_K": pool_spec.temperature_K, "candidates": 2, "equilibration_steps": 0,
              "n_samples": 0, "steps_per_sample": 1, "gamd": spec, "progress": x}
             for state, start, x in zip(schedule.states, configs, progress(schedule), strict=True)]
    with window_workers(run, pool_spec, ctx, len(tasks) - 2, 1000 * config.calibration_ns,
                        n_atoms, "GaMD calibration") as workers:
        interior = run_tasks(ctx, integ, tasks[1:-1], steps(spec), **workers)

    def endpoint(i):
        return {"calibrated_state": schedule.states[i], "statistics": None, "config": configs[i]}

    results = [endpoint(0), *interior, endpoint(-1)]
    freeze(schedule, spec, results)
    return [r["config"] for r in results]


def goes_on_from_its_samples(leg_dir: Path) -> bool:
    """Whether the replica exchange of a leg goes on from what its directory holds (its samples, or the checkpoint
    of its start, which is written before the first sample, :meth:`ReplicaExchangeSampler.initialize`) and not
    from the start configurations of its windows (third review of PR #18)."""
    from cufep.sampling.storage import stored_conditions

    return stored_conditions(Path(leg_dir) / "hrex")[0] > 0 or (Path(leg_dir) / "hrex" / "checkpoint.npz").exists()


def start_conditions(leg_dir: Path) -> dict | None:
    """The conditions recorded with the checkpoint of the start of a leg that has no samples yet (the replica
    exchange records them before it writes that checkpoint); None for a leg without that checkpoint, with
    samples, or whose record holds no conditions. A leg whose start configurations are made again holds them
    against the conditions of the run (:func:`check_kept_windows`); the checks before a run read them here, to
    do so before the run writes anything (third review of PR #21: a relative leg stopped at that checkpoint was
    refused for another System only after the run had replaced its record of the configuration)."""
    from cufep.sampling.storage import stored_attributes

    hrex = Path(leg_dir) / "hrex"
    if not (hrex / "checkpoint.npz").exists():
        return None
    n_stored, attrs = stored_attributes(hrex)
    conditions = attrs.get("conditions")
    return conditions if n_stored == 0 and isinstance(conditions, dict) else None


#: the keys of the record of start configurations that say how they were made (``start_from``: the configuration
#: the windows were started from where it is not the end of the pre-equilibration; ``decoupled_end_start``: the
#: windows that were started from MD at the decoupled end, and that MD)
START_KEYS = ("start_configurations", "walk_ps", "window_md_ps", "start_md_ps", "minimize_steps", "start_backend",
              "start_from", "decoupled_end_start")


def kept_start_record(leg_dir: Path, schedule, settings: dict, made_now: dict, log=print) -> dict:
    """The record of start configurations made again for windows a leg keeps (``made_now``: how they are made now,
    with ``windows``). A leg that has samples (or the checkpoint of their start) keeps their start, the one the
    earlier record gives for these windows (:func:`record_of_kept_windows`; none if it names other windows or there
    is none: the start is not known), with what the earlier record says it does not record, and says how the file
    was made now apart (``start_configurations_made_again``); the record becomes that only when the replica exchange
    initializes from these configurations (:func:`record_the_start_used`, called by
    :func:`cufep.workflow.sample_leg`; it does not when it restores the checkpoint, analyses a complete leg, or
    refuses the leg). A leg without samples starts from them: the record is ``made_now``. One rule for every way a
    leg keeps its windows (reviews of PR #18)."""
    if not goes_on_from_its_samples(leg_dir):
        return dict(made_now)
    earlier = record_of_kept_windows(leg_dir, schedule, settings, log)
    again = {key: made_now[key] for key in START_KEYS if key in made_now}
    rest = {key: value for key, value in made_now.items() if key not in START_KEYS}
    if earlier:
        # the earlier record of these windows says what is not recorded of them; the mark of made_now that their
        # origin is not recorded is of start configurations without a record (sixth review of PR #18)
        rest.pop("origin_not_recorded", None)
    return {**rest, **earlier, "start_configurations_made_again": again}


def record_the_start_used(leg_dir: Path) -> None:
    """Called when the replica exchange of a leg initializes from its start configurations (not from the checkpoint
    of its samples): if their record keeps the start of earlier samples with the start made again apart
    (:func:`kept_start_record`), it becomes the start made again, the one these samples start from (fifth and sixth
    reviews of PR #18: switched before the initialization, the start of the earlier samples was lost when the
    replica exchange refused the leg)."""
    import json as _json

    from cufep.files import publish_npz
    from cufep.workflow import start_record_of

    start_file = Path(leg_dir) / "start_configs.npz"
    if not start_file.exists():
        return
    made = start_record_of(start_file)
    again = made.get("start_configurations_made_again")
    if not isinstance(again, dict):
        return
    record = {**{key: value for key, value in made.items()
                 if key not in START_KEYS and key != "start_configurations_made_again"}, **again}
    # the start of these samples is known now: what is not recorded is at most the origin of the windows (seventh
    # review of PR #18: the mark of an earlier version said the start configurations too)
    from cufep.workflow import WINDOWS_ORIGINS

    if record.get("origin_not_recorded") == WINDOWS_ORIGINS[0]:
        record["origin_not_recorded"] = WINDOWS_ORIGINS[1]
    with np.load(start_file) as start:
        arrays = {key: start[key] for key in start.files if key != "made_with"}
    publish_npz(start_file, made_with=_json.dumps(record), **arrays)


def check_samples_have_their_windows(leg_dir: Path, states, identity: dict | None = None) -> None:
    """Before a run moves or writes anything of a leg (before ``begin_leg``): if its replica exchange goes on from
    samples (or the checkpoint of their start), the leg must have the windows of those samples: ``states`` are the
    states of the schedule it will use (its own, or the one it is given), None if it has none; ``identity`` their
    IDs and the windows its boosted replicas are made from (``state_ids`` and ``parent_state_ids``, in the order of
    the states: :func:`cufep.workflow.replica_state_ids`), which samples that record them are held to as well.
    Samples that do not record their conditions are not compared. Raises WorkflowError (fifth review of PR #18: a
    missing schedule was refused after the result of the leg had been set aside, and the leg counted as failed)."""
    from cufep.sampling.storage import _same, stored_layout
    from cufep.workflow import WorkflowError

    if not goes_on_from_its_samples(leg_dir):
        return
    if states is None:
        refuse_samples_without_windows(leg_dir)
    stored = stored_layout(Path(leg_dir) / "hrex")[1].get("conditions")
    # samples that do not record their states are not compared (their conditions are checked where they are used)
    if isinstance(stored, dict) and "states" in stored and not _same(stored["states"], [dict(s) for s in states]):
        raise WorkflowError(f"the lambda windows {Path(leg_dir)} is to use are not those of its samples in "
                            f"{Path(leg_dir) / 'hrex'}; nothing was changed (--reschedule starts the leg anew and "
                            "keeps what it had)")
    # the same windows by their IDs (samples written before the states had IDs record none: not compared)
    for key, what in (("state_ids", "the IDs of the lambda windows"),
                      ("parent_state_ids", "the windows the boosted replicas are made from")):
        if isinstance(stored, dict) and identity is not None and key in stored \
                and not _same(stored[key], identity.get(key)):
            raise WorkflowError(f"{what} {Path(leg_dir)} is to use ({identity.get(key)}) are not those of its "
                                f"samples in {Path(leg_dir) / 'hrex'} ({stored[key]}); nothing was changed "
                                "(--reschedule starts the leg anew and keeps what it had)")


def check_kept_windows(leg_dir: Path, schedule, conditions: dict, refuse_unrecorded: bool = True) -> None:
    """Before anything of a leg is written for windows it keeps (start configurations made again, a schedule
    taken): if its replica exchange goes on from its samples (:func:`goes_on_from_its_samples`), the windows must
    be those of its samples and every condition they were made under that of the replica exchange of this run
    (``conditions``: ``LegSpec.conditions()``), as the replica exchange compares them when it opens the samples,
    after the files would have been written (reviews of PR #18). Raises WorkflowError or ConditionsError; returns
    for a leg that does not go on from samples. Samples that do not record their conditions (an earlier version of
    the ABFE) are refused with ``refuse_unrecorded``, else left to the checks of their own."""
    from cufep.sampling.storage import _same, conditions_differences, other_conditions, stored_layout
    from cufep.workflow import WorkflowError

    if not goes_on_from_its_samples(leg_dir):
        return
    hrex = Path(leg_dir) / "hrex"
    parts, attrs = stored_layout(hrex)
    stored = attrs.get("conditions")
    if not isinstance(stored, dict):
        if refuse_unrecorded:
            raise WorkflowError(f"the samples in {hrex} do not record their conditions; nothing was changed")
        return
    # (the states of the replica exchange of this run: with boosted replicas more than the windows, review of
    # 110b246)
    if not _same(stored.get("states"), conditions.get("states", [state.to_dict() for state in schedule.states])):
        raise WorkflowError(f"the lambda windows of {Path(leg_dir) / 'schedule.yaml'} are not those of its samples in "
                            f"{hrex}; nothing was changed (--reschedule starts the leg anew and keeps what it had)")
    differing = conditions_differences(stored, conditions)
    if differing:
        raise other_conditions(sum(rows for _path, rows, _tail, _frames in parts), hrex, differing)


def record_of_kept_windows(leg_dir: Path, schedule, settings: dict, log=print) -> dict:
    """What the record of the start configurations of a leg says of how the start configurations of the windows
    it keeps were made, if it names these windows (else empty), after checking that they were made with the
    settings of this run (:func:`cufep.workflow.check_windows_settings`; second review of PR #18). A leg whose
    replica exchange goes on from its samples keeps this as the start of its samples, and records the start
    configurations made again apart."""
    from cufep.sampling.storage import _same
    from cufep.workflow import check_windows_settings, start_record_of

    start_file = Path(leg_dir) / "start_configs.npz"
    try:
        made = start_record_of(start_file) if start_file.exists() else {}
    except (OSError, ValueError, KeyError):
        made = {}
    if made.get("states") is None or not _same(made["states"], [state.to_dict() for state in schedule.states]):
        return {}
    check_windows_settings(made, settings, start_file, log)
    return {key: value for key, value in made.items() if key not in ("settings", "states")}


def refuse_samples_without_windows(leg_dir: Path) -> None:
    """A leg whose replica exchange goes on from samples (or the checkpoint of their start) that has no schedule
    of their windows cannot be continued: refused before new windows are written (review of PR #18)."""
    from cufep.workflow import WorkflowError

    if goes_on_from_its_samples(leg_dir):
        raise WorkflowError(f"{leg_dir} has samples (or the checkpoint of their start) but no schedule.yaml of the "
                            "windows they are of: the leg cannot be continued; nothing was changed (--reschedule "
                            "starts it anew and keeps what it had)")


def finish_leg(run: LegRun, result: dict, backend_name: str, n_atoms: int, identity: dict) -> None:
    """Write the timing of the leg (a diagnostic, which decides nothing) and its result."""
    from cufep.files import publish_text
    from cufep.workflow import as_diagnostic, write_leg_result

    run.timing.update(finished=time.time(), backend=backend_name, atoms=n_atoms, **identity, leg=run.job.leg,
                      repeat=run.job.repeat)
    # (a timing that cannot be written never keeps the result of the leg from being written: review of 499b243)
    as_diagnostic(lambda: publish_text(run.leg_dir / "timing.json", json.dumps(run.timing, indent=1)),
                  "the timing of the leg", run.log)
    write_leg_result(run.leg_dir, result)


def equilibration_files(leg_dir: Path) -> tuple[list[str], dict]:
    """The notes of the pre-equilibration of a leg and what its file says of the bilayer, without verdicts
    (:func:`cufep.workflow.equil_notes`, :func:`cufep.workflow.bilayer_numbers`); a leg without the file gives
    none."""
    from cufep.workflow import bilayer_numbers, equil_notes, leg_files

    equil_file = leg_files(leg_dir)["equil.npz"]
    if equil_file is None:
        return [], {"bilayer": None}
    eq = np.load(equil_file)
    return equil_notes(eq), {"bilayer": bilayer_numbers(eq)}


def path_result(leg_dir: Path, analysis, run: dict, identity: dict, samples: dict | None = None, schedule=None,
                n_equilibration: int | None = None, files=equilibration_files, command: str = ABFE_COMMAND):
    """The analysis of the samples of a leg (needs no GPU): the free energy along the path of the leg from its
    first to its last state (``delta_g``: MBAR minus the tail correction of the same iterations; ``delta_g_error``
    its standard error, :class:`cufep.analysis.mbar.TimeRangeEstimator`), the checks of the analysis, the windows,
    the structure and the notes. Returns ``(result, what a protocol may add from: the attributes of the samples,
    their temperature, the first iteration of the production analysed, the samples)``.

    ``analysis`` gives the settings of :func:`cufep.workflow.analysis_settings` (a whole configuration, or its
    ``analysis`` section alone), and nothing else of a configuration enters: temperature, length of an iteration
    and the end of the equilibration are those of the samples, so that a leg cannot be analysed as if it had been
    run under the settings of another run. ``run`` holds what only the run of the leg knows (its notes among
    them), ``identity`` what the result says the leg is of. ``files(leg_dir)`` gives the notes of the files of the
    leg and what they say as numbers; ``command`` is how the warnings tell the user to run the leg again. One
    function for a leg that has just been sampled, a result made again by an analysis of a run directory, and a
    result made again because the method or the settings of the analysis have changed.
    """
    from cufep.alchemy.schedule import Schedule
    from cufep.analysis.mbar import NoCorrection, analyze_leg
    from cufep.analysis.structure import structural_analysis
    from cufep.sampling.storage import equilibration_boundary, read_samples
    from cufep.workflow import (
        _ANALYSIS_NOTES,
        WorkflowError,
        analysis_problems,
        analysis_record,
        analysis_settings,
        leg_quality,
        pressure_of_samples,
        production_start,
        quality_warnings,
        start_configurations_of,
        windows_origin_of,
        windows_start_of,
    )

    settings = analysis_settings(analysis)
    a = settings.analysis
    if samples is None:
        samples = read_samples(leg_dir / "hrex")
    attrs = samples["attrs"]
    if "temperature_K" not in attrs or "iteration_ps" not in attrs:
        raise WorkflowError(f"the samples in {leg_dir} do not record their temperature and the length of an iteration")
    temperature, iteration_ps = float(attrs["temperature_K"]), float(attrs["iteration_ps"])
    if n_equilibration is None:
        n_equilibration = equilibration_boundary(attrs, leg_dir)
        if n_equilibration is None:
            raise WorkflowError(f"the samples in {leg_dir} are of a run that did not finish and do not record where "
                                "its production begins")
    problems = analysis_problems(attrs, settings)
    if problems:
        raise WorkflowError(f"the samples in {leg_dir} cannot be analysed with these settings: {'; '.join(problems)}")
    if schedule is None and (leg_dir / "schedule.yaml").exists():
        schedule = Schedule.load(leg_dir / "schedule.yaml")
    # the production that is analysed: from the end of the equilibration of the run, or with
    # analysis.detect_equilibration from where the detection puts it; the free energy and the
    # numbers of the structure are of the same iterations
    first, detected = production_start(samples, n_equilibration, a)
    try:
        res = analyze_leg(samples, temperature, n_equilibration=first, n_fractions=a.convergence_points,
                          n_blocks=a.convergence_blocks, error_blocks=a.error_blocks,
                          part_error_blocks=a.part_error_blocks, tail=a.lrc, min_overlap=a.min_overlap)
    except NoCorrection as exc:
        raise WorkflowError(f"the samples in {leg_dir}: {exc}") from exc
    structure = structural_analysis(samples, first)
    conditions = attrs.get("conditions") if isinstance(attrs.get("conditions"), dict) else {}
    # the notes of the files of the leg, and what they say as numbers
    notes, file_numbers = files(leg_dir)
    # what the run noted besides, without the verdicts of earlier versions
    notes += [n for n in (run.get("notes") or []) if n not in notes and not str(n).startswith(_ANALYSIS_NOTES)]
    origin_not_recorded = list(run.get("origin_not_recorded") or [])
    # what the files of the leg say of its windows, whoever asks (review of 8dc042e: `cufep analyze`
    # of a leg that was stopped before its first result did not have the note of its run)
    windows_origin = windows_origin_of(leg_dir)
    if windows_origin and windows_origin not in origin_not_recorded:
        origin_not_recorded.append(windows_origin)
    # the outer radius to which the tail energy of these samples was recorded; the energies cannot
    # be turned into those of another radius
    tail = conditions.get("lrc") if isinstance(conditions.get("lrc"), dict) else {}
    result = {
        **identity, "leg": run.get("leg"), "repeat": run.get("repeat"), "backend": run.get("backend"),
        # the pressure is the one the samples were made under; samples that do not record it have none
        "temperature_K": temperature, "pressure_bar": pressure_of_samples(conditions),
        "prepared_systems_sha256": run.get("prepared_systems_sha256"),
        "timestep_fs": run.get("timestep_fs"), "n_states": res.n_states,
        "production_ns": float(res.n_iterations_used * iteration_ps / 1000.0),
        "n_iterations_stored": int(samples["u"].shape[0]), "n_equilibration_iterations": int(n_equilibration),
        # with analysis.detect_equilibration: the iterations of the production that the detection left
        # out after the equilibration of the run, with the statistical inefficiency and the number of
        # uncorrelated samples of the effective energy from there on (None: the detection is off)
        "equilibration_detected": detected,
        # the free energy along the path of the leg (MBAR minus the tail correction of the same iterations),
        # its standard error (cufep.analysis.mbar.TimeRangeEstimator), and the MBAR part alone
        "delta_g": res.delta_g, "delta_g_error": res.delta_g_error,
        "delta_g_mbar": res.delta_g_mbar, "delta_g_mbar_error": res.delta_g_mbar_error,
        "lrc": res.correction, "lrc_method": a.lrc, "lrc_long_cutoff_nm": tail.get("long_cutoff_nm"),
        "lrc_reweight": res.lrc_reweight,
        "lrc_isotropic": res.lrc_isotropic, "lrc_error": res.correction_error, "structure": structure,
        # numbers of the files of the leg, without a verdict
        **file_numbers,
        "analysis": res.to_dict(), "units": "kJ/mol", "analysis_record": analysis_record(settings), "run": run,
    }
    result["quality"] = leg_quality(result["analysis"], a)
    result["lambda_windows"] = schedule.windows() if schedule is not None else {}
    # what this leg used although an earlier version had written it without saying what it was made from
    result["origin_not_recorded"] = origin_not_recorded
    if origin_not_recorded:
        notes.append("written by an earlier version of cuFEP without a record of what it was made from, and used "
                     f"as it is: {', '.join(origin_not_recorded)}. Nothing in these files contradicts this run; "
                     "that they were made with its settings could not be checked")
    if schedule is not None:
        notes += [n for n in schedule.notes if n not in notes]
    result["notes"] = notes + quality_warnings(result, a, command)
    # windows that adaptive lambda scheduling added to its start, per stage (None: fixed windows)
    placement = schedule.provenance if schedule is not None and schedule.mode == "adaptive" else {}
    start = placement.get("als", placement).get("initial_windows")
    result["lambda_windows_added"] = (
        {name: len(values) - int(start[name]) for name, values in schedule.windows().items() if name in start}
        if start else None)
    # how the windows got the configurations their replicas started from (None: the files do not say)
    result["start_configurations"] = start_configurations_of(leg_dir)
    # where the windows were started from another configuration than the end of the pre-equilibration: which one
    # (lambda_schedule.start_from), with its numbers; and the windows that were started from MD at the decoupled
    # end, with that MD (lambda_schedule.decoupled_end_start). A result of windows started as always has neither key
    for key in ("start_from", "decoupled_end_start"):
        begun = windows_start_of(leg_dir, key)
        if begun is not None:
            result[key] = begun
    if "gamd_boost" in samples:
        from cufep.analysis.gamd import boost_summary

        result["gamd_boost"] = boost_summary(samples["gamd_boost"][first:])
    result["rest2"] = run.get("rest2")
    if schedule is not None and "gamd" in schedule.provenance:
        result["gamd"] = schedule.provenance["gamd"]
    return result, {"attrs": attrs, "temperature": temperature, "first": first, "samples": samples,
                    "conditions": conditions}
