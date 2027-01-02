"""Replica workers: one or several processes per GPU.

A worker time-slices the replicas assigned to it through its live Context.
For NCMC water moves it also holds a trial Context on the same device. Replica
coordinates, velocities and boxes live in shared memory owned by the controller and are
double-buffered: a worker reads buffer ``cur`` and writes buffer ``1 - cur``, and the
controller flips ``cur`` only when every worker has reported. A crashed worker therefore
never leaves a half-updated iteration behind.

Only small messages cross the pipes; reduced potentials go to shared memory too.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import time
import traceback
from dataclasses import dataclass, field

import numpy as np

from cufep.engine.protocol import ABFE, HYBRID, state_from_dict
from cufep.sampling.grandfep_clock import Segment, check_clock


@dataclass
class LegSpec:
    """Everything a worker needs to build its Context (picklable)."""

    name: str
    system_xml: str                      # stock alchemical System, restraint included, no barostat
    states: list[dict]
    n_atoms: int
    #: the protocol of the leg (cufep.engine.protocol): what its states are
    protocol: str = ABFE
    backend: str = "cupotential"
    precision: str = "mixed"
    platform: str = "CUDA"
    integrator: str = "nv"               # nv | stock (LangevinMiddleIntegrator)
    temperature_K: float = 298.15
    pressure_bar: float | None = 1.0     # None -> constant volume
    barostat: str = "isotropic"          # isotropic | membrane | none
    barostat_frequency: int = 25
    #: hrex = Hamiltonian replica exchange between the windows, none = independent windows
    exchange: str = "hrex"
    friction_per_ps: float = 1.0
    timestep_fs: float = 4.0
    steps_per_iteration: int = 625
    seed: int = 0
    cpu_threads: int = 2
    box_safety: float | None = None
    #: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE of the worker processes when several share a GPU under MPS
    mps_thread_percentage: int | None = None
    #: long-range dispersion bookkeeping for the coupled state (see alchemy/lrc.py)
    lrc: dict | None = None
    #: the settings of the configuration that the samples depend on beyond what is listed here
    #: (soft-core, REST2, tail), in the words of the configuration: recorded with the conditions,
    #: so that a later run can be compared with them before any System is built
    settings: dict = field(default_factory=dict)
    #: atoms whose positions are saved for structural analysis (coupled-state replica)
    frame_atoms: list[int] = field(default_factory=list)
    #: positions *within frame_atoms* of the ligand heavy atoms and the protein C-alpha atoms
    frame_ligand: list[int] = field(default_factory=list)
    frame_ca: list[int] = field(default_factory=list)
    #: grand canonical moves of water (:class:`cufep.sampling.gcmc.GcmcSpec`), or None. The System of such a
    #: leg has the ghosts of the start switched off, and the leg has no barostat
    gcmc: object | None = None
    #: water relocation moves (RelocationSpec or WaterSwapSpec), or None
    relocation: object | None = None
    #: terminal flip moves of the ligand (:class:`cufep.sampling.terminal_flip.FlipSpec`), or None
    flip: object | None = None
    #: the numbers of the binding site that every replica records in the state it is simulated in
    #: (``sampling.record_every_window``; :func:`cufep.sampling.site.site_spec`), or None. A record of the
    #: configurations, not a condition of the samples
    site: dict | None = None
    #: the restraint between the centres of groups (``restraints.type: lddm``;
    #: :meth:`cufep.alchemy.lddm.GroupRestraint.to_dict`) whose six coordinates every replica records in the state
    #: it is simulated in, or None. A record of the configurations, not a condition of the samples (the System,
    #: which is one, holds the restraint itself)
    group_restraint: dict | None = None
    #: how many of the last ``states`` are those of boosted replicas at the end states (reduced FEP/(lambda,H)-REMD,
    #: ``sampling.boosted_end_replicas``): they exchange with the others and are not of the alchemical path
    boosted_states: int = 0
    #: the persistent IDs of ``states``, in their order (:func:`cufep.workflow.replica_state_table`: those of the
    #: windows of the schedule, then those of the boosted replicas). None: a leg whose states are named by their
    #: lambda values alone (a relative leg, a leg of the receptor), as every leg was before the IDs existed
    state_ids: list | None = None
    #: per state the ID of the window it was made from (a boosted replica), None for a window of the schedule
    parent_state_ids: list | None = None
    #: per stage of the leg the IDs of its first and of its last window
    #: (:meth:`cufep.alchemy.schedule.Schedule.stage_state_ids`), or None. A record for the analysis, not a
    #: condition of the samples
    stage_state_ids: dict | None = None
    #: All-window recording specification, used by the controller only.
    trajectory: object | None = None
    #: At this ordinary MD step a GrandFEP leg changes from equilibration to production water proposals.
    grandfep_equilibration_steps: int | None = None
    #: One GrandFEP BAR placement round. NPT, adjacent exchanges, potential energies without pV.
    bar_precalculation: bool = False
    #: Restrained NPT omits the System's CMMotionRemover and also disables the plugin's internal one.
    remove_com: bool = True
    #: Heavy solute atoms for the periodic distances to the charge-compensating sites.
    charge_solute: list[int] = field(default_factory=list)
    charge_totals: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.check_segment(self.steps_per_iteration, "the MD of one replica in one iteration")
        if self.bar_precalculation and (
                self.protocol != HYBRID or not self.has_barostat or self.exchange != "hrex"
                or self.gcmc is not None or self.relocation is not None or self.flip is not None
                or self.grandfep_equilibration_steps is not None):
            raise ValueError("BAR placement requires hybrid NPT replica exchange without MC moves")
        if self.grandfep_equilibration_steps is not None:
            check_clock(self)
        for name, ids in (("state_ids", self.state_ids), ("parent_state_ids", self.parent_state_ids)):
            if ids is not None and len(ids) != len(self.states):
                raise ValueError(f"{name}: {len(ids)} for {len(self.states)} states")
        if self.parent_state_ids is not None and self.state_ids is None:
            raise ValueError("parent_state_ids without state_ids")

    @property
    def n_switched_waters(self) -> int:
        """The waters of the leg that grand canonical moves switch (0 without the moves)."""
        return 0 if self.gcmc is None else len(self.gcmc.waters)

    @property
    def has_barostat(self) -> bool:
        return self.pressure_bar is not None and self.barostat != "none"

    def check_segment(self, steps: int, what: str = "a stretch of MD of one configuration") -> None:
        """ValueError if a configuration that is advanced by ``steps`` MD steps in a Context of
        this leg, which other configurations share, would not get a move of the barostat
        (:func:`cufep.steps.barostat_segment_problem`). Checked in the process that plans the
        steps, before a worker is asked for them."""
        from cufep.steps import barostat_segment_problem

        if self.has_barostat:
            problem = barostat_segment_problem(steps, self.barostat_frequency, what)
            if problem:
                raise ValueError(problem)

    @property
    def n_states(self) -> int:
        return len(self.states)

    def lambda_states(self) -> list:
        """The states of the windows, of the protocol of the leg."""
        return [state_from_dict(s, self.protocol) for s in self.states]

    def conditions(self) -> dict:
        """What the samples of this leg are samples of.

        A leg can be continued only under the conditions its samples were made under: the
        lambda states, temperature, pressure and barostat, the dynamics, the length of an
        iteration, the backend, and the System, which holds the force field, the restraint and
        the REST2 region and is represented by a checksum of its XML.
        """
        import hashlib

        from cufep.sampling.swap_spec import WaterSwapSpec

        # Resolved site geometry belongs to this leg. Different edges of the
        # same protocol may follow different atoms and have different boxes.
        site = {}
        if isinstance(self.relocation, WaterSwapSpec):
            site["water_swap_site"] = {"center_atom_index": int(self.relocation.centre),
                                       "reference_volume_nm3": float(self.relocation.reference_volume_nm3)}
        if getattr(self.gcmc, "centre", None) is not None:
            site["gcmc_site"] = {"center_atom_index": int(self.gcmc.centre), "radius_nm": float(self.gcmc.radius_nm)}
        if self.grandfep_equilibration_steps is not None:
            site["grandfep_equilibration_steps"] = int(self.grandfep_equilibration_steps)
        if self.bar_precalculation:
            site["bar_precalculation"] = True
        return {"states": [dict(s) for s in self.states], "temperature_K": float(self.temperature_K),
                **({"charge_totals_e": list(self.charge_totals)} if self.charge_totals else {}),
                "pressure_bar": None if self.pressure_bar is None else float(self.pressure_bar),
                "barostat": self.barostat, "barostat_frequency": int(self.barostat_frequency),
                "exchange": str(self.exchange),
                "friction_per_ps": float(self.friction_per_ps), "timestep_fs": float(self.timestep_fs),
                "steps_per_iteration": int(self.steps_per_iteration), "backend": self.backend,
                "precision": self.precision, "integrator": self.integrator, "n_atoms": int(self.n_atoms),
                "system_sha256": hashlib.sha256(self.system_xml.encode()).hexdigest(),
                "lrc": None if self.lrc is None else tail_summary(self.lrc),
                **site, **({"settings": dict(self.settings)} if self.settings else {}),
                # (only where there are boosted replicas: the conditions of every other leg are as they were)
                **({"boosted_states": int(self.boosted_states)} if self.boosted_states else {}),
                # the IDs of the states, and of a leg with boosted replicas the window each was made from: a leg
                # is continued only in the states its samples name (samples written before the IDs existed name
                # none and are held to the lambda states alone, cufep.sampling.storage.conditions_differences)
                **({"state_ids": [int(i) for i in self.state_ids]} if self.state_ids is not None else {}),
                **({"parent_state_ids": [None if p is None else int(p) for p in self.parent_state_ids]}
                   if self.parent_state_ids is not None and any(p is not None for p in self.parent_state_ids)
                   else {}),
                **({"trajectory": self.trajectory.conditions()} if self.trajectory is not None else {}),
                # the protocol of a leg that is not of the ABFE (the conditions of the ABFE name none)
                **({"protocol": self.protocol} if self.protocol != ABFE else {})}


def _shared_directory(required_bytes: int, fallback: str | None = None) -> str:
    """Directory for the shared replica arrays.

    ``/dev/shm`` is used when it has room (no disk traffic). Docker gives containers only
    64 MB there unless started with ``--shm-size`` or ``--ipc=host``; writing past that
    limit kills the process with SIGBUS, so fall back to an ordinary directory instead.
    """
    override = os.environ.get("CUFEP_SHM_DIR")
    if override:
        return override
    try:
        st = os.statvfs("/dev/shm")
        if st.f_bavail * st.f_frsize > 1.25 * required_bytes + (64 << 20):
            return "/dev/shm"
    except OSError:
        pass
    return fallback or tempfile.gettempdir()


#: the directories of the shared replica arrays, and the lock their owner holds while it lives
ARRAYS_PREFIX = "cufep-replicas-"
OWNER_LOCK = "owner.lock"


def remove_orphaned_arrays(base: str) -> list[str]:
    """Remove the replica arrays under ``base`` whose owner has ended without removing them (killed,
    crashed); returns them. An owner holds the lock ``owner.lock`` of its directory while it lives;
    the lock works across processes and containers on one machine, which a process number would not.
    Directories without the lock (of earlier versions) are left alone. Review of PR 1: every killed
    run left its arrays, 288 MB for 30 replicas of 100,000 atoms, in /dev/shm or its fallback."""
    import fcntl

    removed = []
    try:
        names = os.listdir(base)
    except OSError:
        return removed
    for name in names:
        if not name.startswith(ARRAYS_PREFIX):
            continue
        directory = os.path.join(base, name)
        try:
            fd = os.open(os.path.join(directory, OWNER_LOCK), os.O_RDWR)
        except OSError:
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            continue                                     # its owner lives
        finally:
            os.close(fd)
        shutil.rmtree(directory, ignore_errors=True)
        removed.append(directory)
    return removed


#: the name a directory of replica arrays has until its owner holds its lock: never removed by
#: remove_orphaned_arrays, which looks at ARRAYS_PREFIX only
STAGING_PREFIX = "cufep-staging-"


def owned_directory(base: str, _before_lock=None) -> tuple[str, int]:
    """A new directory for replica arrays under ``base`` and the descriptor of its lock, held.

    The directory is made under a name that :func:`remove_orphaned_arrays` does not look at, its
    lock is taken there, and only then is it renamed to its public name in the same directory: a
    directory under the public name always has a lock that is held while its owner lives (review
    of PR 1: between the creation of the lock file and the lock, another job's removal of
    orphaned arrays found the lock free and removed the directory being made). A directory that
    already has the public name makes the rename fail (it holds a lock file, so it is not empty)
    and a new name is tried. An owner killed in between leaves an empty staging directory.
    ``_before_lock`` is called just before the lock is taken (tests).
    """
    import fcntl

    while True:
        staging = tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=base)
        fd = os.open(os.path.join(staging, OWNER_LOCK), os.O_RDWR | os.O_CREAT, 0o644)
        if _before_lock is not None:
            _before_lock()
        fcntl.flock(fd, fcntl.LOCK_EX)
        public = os.path.join(base, ARRAYS_PREFIX + os.path.basename(staging)[len(STAGING_PREFIX):])
        try:
            os.rename(staging, public)
        except OSError:
            os.close(fd)
            shutil.rmtree(staging, ignore_errors=True)
            continue
        return public, fd


class SharedArrays:
    """Replica state and energies in memory-mapped files shared with the workers."""

    #: ``won``: which waters of each replica interact (1 or 0; legs with grand canonical moves of water)
    FIELDS = ("pos", "vel", "box", "u", "vol", "won")

    def __init__(self, n_replicas: int, n_atoms: int, n_states: int, names: dict | None = None,
                 fallback_dir: str | None = None, n_waters: int = 0, trajectory: bool = False) -> None:
        self.shapes = {"pos": (2, n_replicas, n_atoms, 3), "vel": (2, n_replicas, n_atoms, 3),
                       "box": (2, n_replicas, 3, 3), "u": (n_replicas, n_states), "vol": (n_replicas,),
                       "won": (2, n_replicas, max(1, int(n_waters)))}
        self.owner = names is None
        # Only the coordinates for output need a third, single-precision buffer. A single
        # copy suffices: the controller takes its snapshot before advancing any replica.
        if trajectory or (names is not None and "wrapped" in names):
            self.shapes["wrapped"] = (n_replicas, n_atoms, 3)
        dtypes = {k: np.dtype("f4" if k == "wrapped" else "f8") for k in self.shapes}
        self._owner_lock = None
        if self.owner:
            total = sum(int(np.prod(s)) * dtypes[k].itemsize for k, s in self.shapes.items())
            base = _shared_directory(total, fallback_dir)
            os.makedirs(base, exist_ok=True)
            remove_orphaned_arrays(base)
            self.directory, self._owner_lock = owned_directory(base)
            self._paths = {k: os.path.join(self.directory, f"{k}.f{dt.itemsize}") for k, dt in dtypes.items()}
            mode = "w+"
        else:
            self.directory = None
            self._paths = dict(names)
            mode = "r+"
        self._maps = {k: np.memmap(self._paths[k], dtype=dt, mode=mode, shape=self.shapes[k])
                      for k, dt in dtypes.items()}
        self.wrapped = self._maps.get("wrapped")
        self.pos, self.vel, self.box, self.u, self.vol, self.won = (self._maps[k] for k in self.FIELDS)
        if self.owner:
            self.vel[:] = np.nan          # NaN velocities = "draw from Maxwell-Boltzmann"
            self.won[:] = 1.0

    @property
    def names(self) -> dict:
        return dict(self._paths)

    @property
    def location(self) -> str:
        return os.path.dirname(self._paths["pos"])

    def close(self) -> None:
        self.pos = self.vel = self.box = self.u = self.vol = self.won = self.wrapped = None
        self._maps = {}
        if self.owner and self.directory:
            shutil.rmtree(self.directory, ignore_errors=True)
            self.directory = None
        if self._owner_lock is not None:
            os.close(self._owner_lock)
            self._owner_lock = None


def tail_summary(lrc: dict) -> dict:
    """The record of a tail correction in the conditions of the samples: its summary
    (:meth:`cufep.alchemy.lrc.TailEnergy.summary`), also for a record that is one already."""
    if "sha256" in lrc and "env" not in lrc:
        return dict(lrc)
    from cufep.alchemy.lrc import TailEnergy

    return TailEnergy.from_dict(lrc).summary()


#: what a random stream of a worker is for
INTEGRATOR_STREAM, BAROSTAT_STREAM, RELOCATION_STREAM, GCMC_STREAM, FLIP_STREAM, BAR_STREAM = 0, 1, 2, 3, 4, 5


def water_movers(spec, context, start: int = 0, worker_id: int = 0, *, backend=None, device=None) -> tuple:
    """The water moves of a leg on one Context: ``(mover of the water relocation moves, MD steps of a replica for
    which one move is attempted, mover of the grand canonical moves of water, its MD steps)``, None and 0 for moves
    the leg does not make. Each mover has a random stream of its own (``start`` and ``worker_id`` as for
    :func:`stream_seed`); the mover of the grand canonical moves also holds which waters interact in the Context.
    One function for the Context of a worker and for that of a process that runs windows itself
    (:func:`window_mover_on`)."""
    from cufep.steps import md_steps

    mover, relocation_steps, gcmc, gcmc_steps = None, 0, None, 0
    if spec.relocation is not None:
        from cufep.sampling.relocation_mc import RelocationMover
        from cufep.sampling.swap_spec import SwapAdapter, WaterSwapSpec

        seed = stream_seed(spec.seed, start, worker_id, RELOCATION_STREAM)
        if isinstance(spec.relocation, WaterSwapSpec):
            mover = SwapAdapter(spec, context, seed, backend=backend, device=device)
        else:
            mover = RelocationMover(spec.relocation, context, seed)
        relocation_steps = md_steps(spec.relocation.interval_ps, spec.timestep_fs)
    if spec.gcmc is not None:
        from cufep.sampling.gcmc import GcmcMover

        seed = stream_seed(spec.seed, start, worker_id, GCMC_STREAM)
        if spec.gcmc.ncmc is not None:
            from cufep.sampling.gcncmc import GrandCanonicalMover

            gcmc = GrandCanonicalMover(spec.gcmc, context, seed, spec.system_xml, spec.timestep_fs,
                                       friction_per_ps=spec.friction_per_ps,
                                       backend=backend_of(spec) if backend is None else backend, device=device)
        else:
            gcmc = GcmcMover(spec.gcmc, context, seed)
        gcmc_steps = md_steps(spec.gcmc.interval_ps, spec.timestep_fs)
    return mover, relocation_steps, gcmc, gcmc_steps


def flip_mover(spec, context, start: int = 0, worker_id: int = 0) -> tuple:
    """The terminal flip moves of a leg on one Context: ``(mover, MD steps of a replica for which one move is
    attempted)``, (None, 0) for a leg without them; the mover has a random stream of its own. The moves are made
    by the replica exchange; the windows of a precalculation and the start of given windows make none."""
    if spec.flip is None:
        return None, 0
    from cufep.sampling.terminal_flip import FlipMover
    from cufep.steps import md_steps

    return (FlipMover(spec.flip, context, stream_seed(spec.seed, start, worker_id, FLIP_STREAM)),
            md_steps(spec.flip.interval_ps, spec.timestep_fs))


#: the ``worker_id`` of the random streams of the water moves the process of a leg makes on its own Context while
#: workers of a pool run windows of the same start (the MD at the decoupled end,
#: :func:`cufep.engine.leg.from_both_ends`): no worker has it (a pool numbers its workers from 0, one per window at
#: most). Review of bbad9a1: that mover had the stream of worker 0, and the first window worker 0 ran drew the
#: numbers the MD at the end had drawn.
LEG_PROCESS_WORKER = 1_000_000


def window_mover_on(spec, context, worker_id: int = 0, start: int = 0) -> tuple:
    """(mover, MD steps between its moves) for windows that the process of a leg runs itself on ``context``, where
    it has no workers for them: the moves a worker makes in its windows (:meth:`Worker.window_mover`), with the
    random stream of worker 0, or of ``worker_id`` (:data:`LEG_PROCESS_WORKER` where workers of a pool may run
    windows of the same start), in the start ``start`` of the process of the leg (0 as it is started; one more for
    every start in a new process after a failure, :func:`cufep.engine.leg.start_of_the_process`).
    (None, 0) for a leg without water moves. Whether the windows of a leg run on workers
    or in its own process depends on the GPUs it is granted, and the moves must not (review of PR #21: the start of
    given windows made the grand canonical moves on workers and none in the process of the leg)."""
    mover, relocation_steps, gcmc, gcmc_steps = water_movers(spec, context, start=start, worker_id=worker_id)
    return (gcmc, gcmc_steps) if gcmc is not None else (mover, relocation_steps)


def walk_waters_on(spec, context):
    """What keeps which waters interact in ``context``, the Context of a leg that walks through its lambda windows
    while workers run the windows (:class:`cufep.sampling.gcmc.WatersThatInteract`; it makes no move): a
    configuration a worker made, from which a walk starts, is walked with its own waters, and every configuration of
    the walk says which they are. None for a leg without grand canonical moves of water, whose configurations say
    nothing of that."""
    if spec.gcmc is None:
        return None
    from cufep.sampling.gcmc import WatersThatInteract

    return WatersThatInteract(spec.gcmc, context)


def stream_seed(seed: int, start: int, worker_id: int, purpose: int = INTEGRATOR_STREAM) -> int:
    """The seed of one random stream of a leg, in 1 ... 2**31 - 1.

    A stream belongs to one worker of one start of the leg: ``start`` counts how often the leg
    has been started (0 for a new run, one more each time it is resumed or continued from a
    checkpoint), ``worker_id`` is never used twice within a start, ``purpose`` separates the
    integrator from the barostat. A worker that is created again therefore never draws the
    numbers an earlier one drew: a seed made of the leg's seed and the worker's number alone
    repeated the thermal noise of a leg from its beginning whenever the leg was resumed. Zero is
    avoided because the cuPotential plugin reads it as "a new seed every time".
    """
    entropy = [int(seed) & 0x7FFFFFFF, int(start), int(worker_id), int(purpose)]
    return int(np.random.SeedSequence(entropy).generate_state(1)[0] & 0x7FFFFFFF) or 1


def backend_of(spec: LegSpec):
    """The backend of a Context of this leg. Every process that makes such a Context gets it here:
    the workers of the replica exchange and of the precalculation, and the Context in which a leg
    walks through its windows and runs them when it has no workers for that. A Context that is
    loaded with the configurations of several windows needs the same room for a changing box as a
    worker has (``box_safety``; a bilayer)."""
    from cufep.backends import get_backend

    kwargs = dict(precision=spec.precision, platform=spec.platform, cpu_threads=spec.cpu_threads)
    if spec.backend in ("cupotential", "cupo", "nv"):
        kwargs.update(integrator=spec.integrator, box_safety=spec.box_safety)
    return get_backend(spec.backend, **kwargs)


def integrator_of(spec: LegSpec, backend, seed):
    """Use the same velocity convention in pool workers and inline windows."""
    import openmm.unit as u

    integrator = backend.make_integrator(spec.temperature_K * u.kelvin, spec.friction_per_ps / u.picosecond,
                                         spec.timestep_fs * u.femtosecond, seed=seed)
    if not spec.remove_com:
        from cufep.sampling.grandfep import disable_com_removal

        disable_com_removal(integrator)
    return integrator


class ReplicaWorker:
    """Advance replicas on the selected backend, with separate stock OpenMM trials for NCMC."""

    def __init__(self, spec: LegSpec, device: int | None, arrays: SharedArrays, worker_id: int = 0,
                 start: int = 0) -> None:
        import openmm as mm
        import openmm.unit as u

        from cufep.engine.protocol import make_state_evaluator

        self.spec = spec
        self.arrays = arrays
        self.worker_id = worker_id
        self._mm, self._u = mm, u
        self.backend = backend_of(spec)
        system = self.backend.prepare_system(mm.XmlSerializer.deserialize(spec.system_xml), device)
        temperature = spec.temperature_K * u.kelvin
        self.start = int(start)
        seed = stream_seed(spec.seed, start, worker_id, INTEGRATOR_STREAM)
        barostat_seed = stream_seed(spec.seed, start, worker_id, BAROSTAT_STREAM)
        if spec.pressure_bar is not None and spec.barostat != "none":
            pressure = spec.pressure_bar * u.bar
            if spec.barostat == "membrane":
                system.addForce(self.backend.make_membrane_barostat(pressure, temperature,
                                                                    spec.barostat_frequency, seed=barostat_seed))
            else:
                system.addForce(self.backend.make_isotropic_barostat(pressure, temperature,
                                                                     spec.barostat_frequency, seed=barostat_seed))
        self.integrator = integrator_of(spec, self.backend, seed)
        self.context = self.backend.make_context(system, self.integrator, device)
        self.states = spec.lambda_states()
        # GrandFEP detects equilibration from U/kT in each window. The pV term cancels in
        # exchanges but would change that time series. The barostat itself remains active.
        pressure_for_u = spec.pressure_bar if spec.has_barostat and not spec.bar_precalculation else None
        self.evaluator = make_state_evaluator(self.context, self.states, spec.temperature_K, pressure_for_u)
        self.temperature = temperature
        self.lrc = None
        if spec.lrc is not None:
            from cufep.alchemy.lrc import TailEnergy
            self.lrc = TailEnergy.from_dict(spec.lrc)
        # the water moves of the leg on this Context (water_movers)
        self.mover, self.relocation_steps, self.gcmc, self.gcmc_steps = water_movers(
            spec, self.context, start, worker_id, backend=self.backend, device=device)
        # and its terminal flip moves (flip_mover)
        self.flip, self.flip_steps = flip_mover(spec, self.context, start, worker_id)
        # the restraint between groups whose six coordinates are recorded for every configuration
        self.group_restraint = None
        if spec.group_restraint is not None:
            from cufep.alchemy.lddm import restraint_from_dict

            self.group_restraint = restraint_from_dict(spec.group_restraint)
        #: what the worker is doing: the replica, its state and the step of the iteration (the MD, the moves, the
        #: energies of every state), told with an error (worker_main; the owner's review of 1e5f569: which replica a
        #: worker was at, and in which step, when a fatal GPU error reached it)
        self.doing = "nothing (between iterations)"

    def window_mover(self) -> tuple:
        """(mover, MD steps between its moves) for a window of the precalculation in this Context."""
        if self.gcmc is not None:
            return self.gcmc, self.gcmc_steps
        return self.mover, self.relocation_steps

    def describe(self) -> str:
        platform = self.context.getPlatform()
        names = platform.getPropertyNames()
        device = platform.getPropertyValue(self.context, "DeviceName") if "DeviceName" in names else platform.getName()
        index = platform.getPropertyValue(self.context, "DeviceIndex") if "DeviceIndex" in names else "-"
        moves = "" if self.mover is None else f"; water relocation moves, their trial energies on {self.mover.engine}"
        if self.gcmc is not None:
            moves = f"; grand canonical moves of water, their trial energies on {self.gcmc.engine}"
        return f"{self.spec.backend}/{platform.getName()} on {device} (index {index}){moves}"

    def run(self, cur: int, assignments: list[tuple[int, int]], iteration: int, record: bool,
            steps: int | Segment | None = None, capture: bool = False) -> dict:
        """Advance replicas by one iteration, or to the next exchange/sample in the GrandFEP protocol."""
        from cufep.sampling.relocation_mc import attempts_due
        from cufep.sampling.states import set_state

        u = self._u
        t_start = time.perf_counter()
        arrays, nxt = self.arrays, 1 - cur
        segment = steps if isinstance(steps, Segment) else None
        n_steps = self.spec.steps_per_iteration if steps is None else (segment.steps if segment else int(steps))
        self.spec.check_segment(n_steps)            # the sampler checks it first; this is the last line
        before = segment.water_at if segment and segment.water_at is not None else n_steps
        proposal = {"equilibration": segment.equilibration} if segment else {}
        out: dict = {"recorded": None}
        for replica, state_index in assignments:
            self.doing = f"replica {replica} (state {state_index}), loading it"
            box = arrays.box[cur, replica]
            self.context.setPeriodicBoxVectors(*[self._mm.Vec3(*row) for row in box])
            self.context.setPositions(arrays.pos[cur, replica])
            vel = arrays.vel[cur, replica]
            if np.isnan(vel[0, 0]):
                self.context.setVelocitiesToTemperature(
                    self.temperature, (int(self.spec.seed) + 7919 * replica + 104729 * iteration) % 2147483647)
            else:
                self.context.setVelocities(vel)
            state = self.states[state_index]
            set_state(self.context, state)
            if self.gcmc is not None:                    # the waters that interact in this replica
                self.gcmc.set_on(arrays.won[cur, replica] > 0.5)
            if n_steps > 0:
                self.doing = f"replica {replica} (state {state_index}), the MD of the iteration"
                self.integrator.step(before)
            self.doing = f"replica {replica} (state {state_index}), the moves after the MD"
            if self.mover is not None and n_steps > 0:
                # the water relocation moves in the state the replica is simulated in, before the
                # energies of this iteration are taken (cufep.sampling.relocation_mc)
                tries = int(segment.water_at is not None) if segment else attempts_due(
                    iteration, n_steps, self.relocation_steps)
                for _ in range(tries):
                    move = self.mover.attempt(state, **proposal)
                    out.setdefault("relocation", []).append(
                        (int(state_index), move["direction"], bool(move["accepted"])))
                    if "trial" in move:
                        out.setdefault("ncmc", []).append((int(state_index), move["trial"]))
            if self.gcmc is not None and n_steps > 0:
                # the grand canonical moves in the state the replica is simulated in (cufep.sampling.gcmc)
                from cufep.sampling.gcmc import COUNTS

                tries = int(segment.water_at is not None) if segment else attempts_due(
                    iteration, n_steps, self.gcmc_steps)
                for _ in range(tries):
                    counts = self.gcmc.attempt(state, **proposal)
                    out.setdefault("gcmc", []).append((int(state_index), [int(counts[key]) for key in COUNTS]))
                    if "trial" in counts:
                        out.setdefault("ncmc", []).append((int(state_index), counts["trial"]))
            if before < n_steps:
                self.doing = f"replica {replica} (state {state_index}), the MD after the water proposal"
                self.integrator.step(n_steps - before)
            if self.flip is not None and n_steps > 0 and (not segment or segment.sample):
                # the terminal flip moves in the state the replica is simulated in (cufep.sampling.terminal_flip)
                flip_period = self.spec.steps_per_iteration if segment else n_steps
                for _ in range(attempts_due(iteration, flip_period, self.flip_steps)):
                    move = self.flip.attempt(state)
                    out.setdefault("flip", []).append((int(state_index), int(move["group"]), bool(move["accepted"])))
            self.doing = f"replica {replica} (state {state_index}), its configuration and the energies of every state"
            st = self.context.getState(getPositions=True, getVelocities=True)
            pos = st.getPositions(asNumpy=True).value_in_unit(u.nanometer)
            new_box = st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
            reduced, volume = self.evaluator.reduced_potentials()
            if not (np.isfinite(reduced[state_index]) and np.all(np.isfinite(pos[:1]))):
                raise FloatingPointError(f"replica {replica} (state {state_index}) became non-finite "
                                         f"at iteration {iteration}")
            arrays.pos[nxt, replica] = pos
            arrays.vel[nxt, replica] = st.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
            arrays.box[nxt, replica] = new_box
            arrays.u[replica] = reduced
            arrays.vol[replica] = volume
            # The configuration after all MC moves, in the state that sampled it (before exchange).
            boosts = getattr(self.evaluator, "gamd_boost", None)
            if boosts is not None:
                out.setdefault("gamd_boost", []).append((int(state_index), boosts[state_index].tolist()))
            off = None
            if self.gcmc is not None:
                on = self.gcmc.on
                arrays.won[nxt, replica] = on
                off = self.gcmc.waters[~on].reshape(-1)
            if segment and not segment.sample:
                continue
            if capture:
                # Keep the unwrapped positions above for MD and checkpointing. Let OpenMM
                # translate whole molecules before reducing the output precision.
                frame = self.context.getState(getPositions=True, enforcePeriodicBox=True)
                arrays.wrapped[replica] = frame.getPositions(asNumpy=True).value_in_unit(u.nanometer)
            if self.spec.charge_solute:
                from cufep.alchemy.charge import ion_distances

                distances = ion_distances(pos, new_box, self.spec.charge_solute, self.spec.settings["charge"]["atoms"])
                out.setdefault("ion_distances", []).append((int(state_index), distances))
            if self.spec.site is not None:
                # the numbers of the binding site of this configuration, by the state it was simulated in
                from cufep.sampling.site import site_numbers

                out.setdefault("site", []).append(
                    (int(state_index), site_numbers(np.asarray(pos), np.asarray(new_box), self.spec.site, off)))
            if self.group_restraint is not None:
                # the six coordinates of the restraint in this configuration, of the same groups and in the same
                # cell as its force measures them, by the state it was simulated in
                from cufep.alchemy.lddm import coordinates_in_cell

                out.setdefault("restraint", []).append(
                    (int(state_index), coordinates_in_cell(self.group_restraint, np.asarray(pos), np.asarray(new_box))))
            if record and state_index == 0:
                rec = {"replica": replica}
                if self.lrc is not None:
                    rec["lrc_du"] = float(self.lrc.energy(np.asarray(pos), np.asarray(new_box), off=off))
                if self.spec.frame_atoms:
                    rec["frame"] = np.asarray(pos[self.spec.frame_atoms], dtype=np.float32)
                    rec["box"] = np.asarray(new_box, dtype=np.float32)
                out["recorded"] = rec
        self.doing = "nothing (between iterations)"
        out["seconds"] = time.perf_counter() - t_start
        out["n_replicas"] = len(assignments)
        return out

    def close(self) -> None:
        # The water movers hold the live Context and, for NCMC, a second one.
        self.mover = self.gcmc = None
        del self.context
        del self.integrator


def worker_environment(cpu_threads: int, mps_thread_percentage: int | None = None,
                       parent_pid: int | None = None) -> None:
    """What every process that a job starts for MD on a GPU sets before it makes a Context: it ends
    with the job that started it (cufep.processes), its threads are those of
    ``resources.cpu_threads_per_worker``, and it uses cuFEP's own MPS daemon if the run started one
    (cufep.mps), never somebody else's. One function for the workers of the replica exchange and
    of the lambda precalculation and for the MD from which a restraint is chosen."""
    if parent_pid is not None:
        from cufep.processes import die_with_parent

        die_with_parent(parent_pid)
    os.environ["OPENMM_CPU_THREADS"] = str(cpu_threads)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(cpu_threads)
    os.environ.setdefault("CUDA_MPS_PIPE_DIRECTORY", "/tmp/cufep-no-mps")
    if mps_thread_percentage:
        os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(int(mps_thread_percentage))


def worker_main(conn, spec: LegSpec, device: int | None, shm_names: dict, worker_id: int, start: int = 0,
                parent_pid: int | None = None) -> None:
    """Entry point of a worker process. It ends with the job that started it (cufep.processes)."""
    worker_environment(spec.cpu_threads, spec.mps_thread_percentage, parent_pid)
    arrays = None
    worker = None
    try:
        if shm_names:                                    # none for workers that only run single windows
            arrays = SharedArrays(len(spec.states), spec.n_atoms, len(spec.states), names=shm_names,
                                  n_waters=spec.n_switched_waters)
        worker = ReplicaWorker(spec, device, arrays, worker_id, start)
        conn.send(("ready", worker.describe()))
        while True:
            msg = conn.recv()
            if msg[0] == "stop":
                break
            if msg[0] == "run":
                result = worker.run(*msg[1:])
                conn.send(("done", result))
            elif msg[0] == "window":                     # one window of the adaptive precalculation
                from cufep.alchemy.schedule import run_window

                # (the owner's review of 2728474: an error here was told as one between iterations). The step alone: the
                # state of the window is in the record of the failure (WindowPool._keep_failure), and with it here the
                # retry line of the log, which gives the first 300 characters, lost the error itself (review of 97bd6a7)
                worker.doing = "a window of the lambda precalculation"
                done = run_window(worker.context, worker.integrator, msg[1], *worker.window_mover())
                worker.doing = "nothing (between windows)"
                conn.send(("done", done))
            else:
                conn.send(("error", f"unknown command {msg[0]!r}"))
    except EOFError:
        pass
    except Exception as exc:  # noqa: BLE001 - report every failure to the controller
        # what the water moves of the leg cannot go on with (no ghost water left, a cell too small for the
        # sphere) is not a failure of this worker: the controller stops the leg with the reason
        from cufep.sampling.relocation_mc import RelocationError

        try:
            if isinstance(exc, RelocationError):
                conn.send(("refused", str(exc)))
            else:
                # where the worker was (a replica, its state and the step of the iteration), on the first line
                doing = f" [while at {worker.doing}]" if worker is not None and hasattr(worker, "doing") else ""
                conn.send(("error", f"{type(exc).__name__}{doing}: {exc}\n{traceback.format_exc(limit=6)}"))
        except Exception:  # noqa: BLE001
            pass
    finally:
        try:
            if worker is not None:
                worker.close()
        except Exception:  # noqa: BLE001
            pass
        if arrays is not None:
            arrays.close()
        conn.close()
