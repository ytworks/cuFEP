"""Backend interface.

A backend turns a *stock* OpenMM ``System`` (built only from classes that ship with
OpenMM) into the objects that actually run: a possibly converted System, an integrator,
a barostat and platform properties. The alchemical System is always built once from
stock classes, so both backends evaluate the same Hamiltonian and can be compared
state by state.
"""
from __future__ import annotations

import abc
import ctypes
import gc
import weakref
from typing import Any

import openmm as mm
import openmm.unit as unit


class BackendError(RuntimeError):
    """Raised when a backend cannot run the requested configuration."""


#: every Context this process made through a backend (:meth:`Backend.make_context`) that is still alive
_LIVE_CONTEXTS: weakref.WeakSet = weakref.WeakSet()


def live_contexts() -> int:
    """How many Contexts this process made through a backend are still alive."""
    return len(_LIVE_CONTEXTS)
#: whether this process is one cuFEP owns, in which every use of CUDA is cuFEP's (a job of the scheduler,
#: :func:`own_this_process`); only there does :func:`release_runtime_contexts` reset anything
_OWNED = False
#: the GPUs whose primary context was active when this process made its first Context through a backend: they were
#: made by someone else, and are never reset (None: no Context made yet, or no CUDA driver to ask)
_HELD_BEFORE: frozenset | None = None


def own_this_process() -> None:
    """Mark this process as one cuFEP owns: a job process of the scheduler (:func:`cufep.scheduler._entry`), which runs
    cuFEP's code alone. The owner's review of 1e5f569: a reset in a process of a caller would destroy what the caller
    holds in a primary context."""
    global _OWNED
    _OWNED = True


def _note_held_before(runtime=None) -> None:
    """At the first Context of this process: the GPUs whose primary context someone else made (:data:`_HELD_BEFORE`)."""
    global _HELD_BEFORE
    if _HELD_BEFORE is not None:
        return
    if runtime is None:
        runtime = CudaRuntime.of_this_process()
    _HELD_BEFORE = frozenset() if runtime is None else frozenset(g for g in runtime.devices() if runtime.active(g))


def _loaded(name: str) -> str | None:
    """The path of a shared library of this process whose file name begins with ``name``, if it is loaded."""
    try:
        with open("/proc/self/maps") as maps:
            for line in maps:
                path = line.split()[-1] if line.strip() else ""
                if path.rsplit("/", 1)[-1].startswith(name):
                    return path
    except OSError:
        pass
    return None


class CudaRuntime:
    """The calls of the CUDA driver and of the CUDA runtime this process has loaded that
    :func:`release_runtime_contexts` makes (a stand-in in the unit tests). Made only where the process has loaded
    the driver, so that it makes no connection to the GPUs a process that never used one would not make."""

    def __init__(self, driver_path: str, runtime_path: str | None) -> None:
        self._driver = ctypes.CDLL(driver_path)
        self._runtime = ctypes.CDLL(runtime_path) if runtime_path else None

    @classmethod
    def of_this_process(cls) -> "CudaRuntime | None":
        driver = _loaded("libcuda.so")
        return None if driver is None else cls(driver, _loaded("libcudart.so"))

    def devices(self) -> list[int]:
        count = ctypes.c_int(0)
        if self._driver.cuInit(0) != 0 or self._driver.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return []
        return list(range(count.value))

    def active(self, gpu: int) -> bool:
        flags, active = ctypes.c_uint(), ctypes.c_int()
        return self._driver.cuDevicePrimaryCtxGetState(gpu, ctypes.byref(flags), ctypes.byref(active)) == 0 \
            and bool(active.value)

    def reset(self, gpu: int) -> int:
        """Reset the primary context of ``gpu`` through the CUDA runtime of this process (cudaSetDevice, then
        cudaDeviceReset): 0, or the first error code. Without a runtime loaded: -1, nothing done."""
        if self._runtime is None:
            return -1
        return self._runtime.cudaSetDevice(gpu) or self._runtime.cudaDeviceReset()


def release_runtime_contexts(log=None, runtime=None) -> list[int]:
    """Reset the primary contexts of the CUDA runtime that this process holds while it has no Context alive.

    Stock OpenMM's CUDA platform leaves the primary context of the CUDA runtime on GPU 0 when a process destroys its
    first Context (whatever GPU that Context ran on; the plugin leaves none: ``spikes/m71_context_on_gpu_zero.py``),
    and the process keeps it for its whole life. Under NVIDIA MPS that context is a client of GPU 0: after a fatal GPU
    error there the server takes no new client on GPU 0 until every client has left, and a process that does no more
    GPU work never leaves (issue #37: the process of every leg held GPU 0 through its production, and after such an
    error on GPU 0 the workers of three legs were refused 61 times). Called where a process has made its
    last Context for a while (after the pre-equilibration of a leg, before its replica exchange). Only what cuFEP owns
    is reset (the owner's review of 1e5f569: a reset destroys every allocation and stream of the process in that
    context): nothing in a process cuFEP does not own (:func:`own_this_process`; a caller's process, the process of
    a run itself), nothing in a process that has made no Context through a backend, nothing on a GPU whose primary
    context was active before the process made its first Context (:data:`_HELD_BEFORE`), nothing while a Context of
    this process made through a backend is alive or CuPy is loaded
    (its memory and modules live in a primary context and would not survive a reset), nothing where the process has
    no CUDA driver loaded. Every reset is told to ``log``. Returns the GPUs whose primary context was reset."""
    import sys

    if not _OWNED or _HELD_BEFORE is None:
        # (a process that has made no Context through a backend: what it holds is not known to be cuFEP's, the owner's
        # review of 2728474: a job that reuses its pre-equilibration, restraint and windows comes here without one)
        return []
    gc.collect()                                   # Contexts no longer referenced are destroyed first
    if runtime is None:
        runtime = CudaRuntime.of_this_process()
    if runtime is None:
        return []
    held = [gpu for gpu in runtime.devices() if runtime.active(gpu) and gpu not in _HELD_BEFORE]
    if not held:
        return []
    if len(_LIVE_CONTEXTS) or "cupy" in sys.modules:
        if log is not None:
            why = (f"{len(_LIVE_CONTEXTS)} Context(s) of this process are alive" if len(_LIVE_CONTEXTS)
                   else "CuPy is loaded in this process")
            log(f"the context(s) of the CUDA runtime on GPU {', '.join(map(str, held))} are kept: {why}")
        return []
    released = []
    for gpu in held:
        code = runtime.reset(gpu)
        if code == 0:
            released.append(gpu)
        if log is not None:
            log(f"the context of the CUDA runtime on GPU {gpu}, which this process no longer uses, is "
                + ("released" if code == 0 else f"kept (the reset returned {code})")
                + ": under MPS it would keep the GPU from new clients after a fatal GPU error there (issue #37)")
    return released


#: the module of the cuPotential plugin, as the file names of its Python frames hold it
PLUGIN_MODULE = "nv_openmm_plugin"

#: The CUDA errors after which a process cannot use CUDA again. For each, the CUDA Driver API (enum CUresult) says:
#: "This leaves the process in an inconsistent state and any further CUDA work will return the same error. To
#: continue using CUDA, the process must be terminated and relaunched." Under NVIDIA MPS such an error on a device
#: ends the Contexts of every client process on it.
STICKY_CUDA_ERRORS = ("CUDA_ERROR_ILLEGAL_ADDRESS", "CUDA_ERROR_HARDWARE_STACK_ERROR", "CUDA_ERROR_ILLEGAL_INSTRUCTION",
                      "CUDA_ERROR_MISALIGNED_ADDRESS", "CUDA_ERROR_INVALID_ADDRESS_SPACE", "CUDA_ERROR_INVALID_PC",
                      "CUDA_ERROR_LAUNCH_FAILED")


#: what a worker says when the NVIDIA MPS server of the run does not take it as a client (after a fatal GPU error
#: on its device the server takes no new client until every client of that device has left)
MPS_NOT_READY = "CUDA_ERROR_MPS_SERVER_NOT_READY"

#: what the error says of work that was given to new processes as often as it may be (a worker's iteration or
#: window, a trajectory of the MD for a restraint): the leg is not started again for it
#: (:func:`starts_the_leg_again`; reviews of 8309f92 and ed26a1b)
GIVEN_UP = "it was given to new workers as often as it may be"


def _raised_from(error: BaseException):
    """The exception ``error`` was raised from, as Python shows it: its cause, else the exception being handled when
    it was raised, unless it was raised ``from None`` (review of 7703a82: a trajectory given up, raised from None
    while a refusal of the MPS server ended the stage, was read as that refusal)."""
    if error.__cause__ is not None:
        return error.__cause__
    return None if error.__suppress_context__ else error.__context__


def _texts(error) -> list[str]:
    """The text of ``error`` and of every exception it was raised from (or its text alone)."""
    texts, seen = [], set()
    while isinstance(error, BaseException) and id(error) not in seen:
        seen.add(id(error))
        texts.append(str(error))
        error = _raised_from(error)
    if not isinstance(error, BaseException) and error is not None:
        texts.append(str(error))
    return texts


def needs_a_new_process(error) -> bool:
    """Whether ``error`` (an exception, with the exceptions it was raised from, or its text) is one of
    :data:`STICKY_CUDA_ERRORS`: the process that met it cannot go on on the GPU, and what it was doing is done again
    in a new process (review of b5f706b: a plain MD was repeated at 2 fs in the process whose CUDA had failed)."""
    return any(name in text for text in _texts(error) for name in STICKY_CUDA_ERRORS)

def refused_by_the_mps_server(error) -> bool:
    """Whether ``error`` (an exception, with those it was raised from, or its text) is a Context the NVIDIA MPS
    server did not take (:data:`MPS_NOT_READY`): no step was made; the same work is started again after a while
    (one rule for the workers, the plain MD and the trajectories of the MD for a restraint)."""
    return any(MPS_NOT_READY in text for text in _texts(error))



def starts_the_leg_again(error) -> bool:
    """Whether a leg that failed with ``error`` (the exception, with those it was raised from) is started again in a
    new process (:mod:`cufep.scheduler`): an error after which its process cannot use the GPU again
    (:func:`needs_a_new_process`), or a worker the MPS server would not take; not work given up on new workers or
    processes (:data:`GIVEN_UP`), which is no failure of the process of the leg. Decided from the exception where
    it is raised and recorded with the error of the leg (``new_process``), not read back from its text (review of
    ed26a1b: an error raised from the fault did not name it in its own text). An error that stops the leg for good
    (its class says ``stops_the_leg``: the water moves cannot go on) stops it whatever it was raised from (review
    of 7da8871: a refusal of the water moves raised while a fault and a refusal of the MPS server were handled
    started the leg again three times)."""
    seen, link = set(), error
    while isinstance(link, BaseException) and id(link) not in seen:
        if getattr(type(link), "stops_the_leg", False):
            return False
        seen.add(id(link))
        link = _raised_from(link)
    texts = _texts(error)
    if any(GIVEN_UP in text for text in texts):
        return False
    return needs_a_new_process(error) or refused_by_the_mps_server(error)


def raised_by_a_backend(exc: BaseException) -> bool:
    """Whether an exception is an error of the engine that runs the MD: an ``OpenMMException`` (OpenMM's own
    wrapper raises it), or any exception raised from the module of the cuPotential plugin, whose wrapper raises
    a plain ``Exception`` for an error of its kernels (``Exception: Error invoking kernel:
    CUDA_ERROR_LAUNCH_FAILED`` from the step of its integrator). Such an error of a plain MD is a run that blew up:
    it is repeated at 2 fs on the same backend (:func:`cufep.sampling.equilibrate.with_time_step_recovery`), never
    on stock OpenMM (the owner's decision of 2026-12-15: the faults of the plugin came with NaN, which stock OpenMM
    gave on the same legs)."""
    if isinstance(exc, mm.OpenMMException):
        return True
    tb, last = exc.__traceback__, None
    while tb is not None:
        tb, last = tb.tb_next, tb
    return last is not None and PLUGIN_MODULE in str(last.tb_frame.f_code.co_filename)


def clone_system(system: mm.System) -> mm.System:
    """Deep copy of a System through XML serialization."""
    return mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))


def find_forces(system: mm.System, cls: type) -> list[tuple[int, Any]]:
    """Return ``(index, force)`` for every force that is exactly of type ``cls``."""
    return [(i, f) for i, f in enumerate(system.getForces()) if type(f) is cls]


def remove_forces(system: mm.System, cls: type) -> int:
    """Remove every force of type ``cls``; return how many were removed."""
    idx = [i for i, f in enumerate(system.getForces()) if type(f) is cls]
    for i in reversed(idx):
        system.removeForce(i)
    return len(idx)


class Backend(abc.ABC):
    """Factory for the runtime objects of one compute backend."""

    name: str = "abstract"

    def __init__(self, precision: str = "mixed", platform: str = "CUDA", cpu_threads: int | None = None) -> None:
        self.precision = precision
        self.platform_name = platform
        #: threads of a Context of the CPU platform (resources.cpu_threads_per_worker)
        self.cpu_threads = cpu_threads

    # -- availability -------------------------------------------------------
    @classmethod
    @abc.abstractmethod
    def available(cls) -> tuple[bool, str]:
        """Return ``(ok, reason)``."""

    # -- system / integrator / barostat --------------------------------------
    @abc.abstractmethod
    def prepare_system(self, system: mm.System, device_index: int | None = None) -> mm.System:
        """Return a copy of ``system`` converted for this backend (no barostat added). ``device_index`` is the GPU
        the Context of the System will be made on: a backend that has to ask its plugin about the System asks it
        there (:func:`cufep.backends.cupotential.integrator_solves_ccma`)."""

    @abc.abstractmethod
    def make_integrator(self, temperature, friction, timestep, seed: int = 0) -> mm.Integrator:
        """Langevin-middle integrator."""

    @abc.abstractmethod
    def make_isotropic_barostat(self, pressure, temperature, frequency: int = 25, seed: int = 0) -> mm.Force:
        """Isotropic Monte Carlo barostat."""

    def make_membrane_barostat(self, pressure, temperature, frequency: int = 25, seed: int = 0,
                               surface_tension=0.0 * unit.bar * unit.nanometer) -> mm.Force:
        """Semi-isotropic barostat for bilayers (always the stock OpenMM class)."""
        b = mm.MonteCarloMembraneBarostat(
            pressure, surface_tension, temperature,
            mm.MonteCarloMembraneBarostat.XYIsotropic, mm.MonteCarloMembraneBarostat.ZFree, frequency)
        b.setRandomNumberSeed(int(seed))
        return b

    # -- context --------------------------------------------------------------
    def platform(self) -> mm.Platform:
        return mm.Platform.getPlatformByName(self.platform_name)

    def platform_properties(self, device_index: int | None = None) -> dict[str, str]:
        """The properties of a Context: precision and device on CUDA and OpenCL (review of PR 1: OpenCL
        got none and ran in its default single precision while the result recorded the one asked
        for), threads on the CPU platform (the inline workers of CPU runs got the threads of the
        environment instead of resources.cpu_threads_per_worker)."""
        props: dict[str, str] = {}
        if self.platform_name in ("CUDA", "OpenCL"):
            props["Precision"] = self.precision
            if device_index is not None:
                props["DeviceIndex"] = str(device_index)
        elif self.platform_name == "CPU" and self.cpu_threads:
            props["Threads"] = str(int(self.cpu_threads))
        return props

    def make_context(self, system: mm.System, integrator: mm.Integrator,
                     device_index: int | None = None) -> mm.Context:
        """Create a Context for an already prepared System; the properties asked for are read back
        from it, so that what a result records is what the Context does."""
        props = self.platform_properties(device_index)
        if _OWNED:
            _note_held_before()                      # (what release_runtime_contexts never resets)
        context = mm.Context(system, integrator, self.platform(), props)
        _LIVE_CONTEXTS.add(context)                  # (release_runtime_contexts waits for every one to be gone)
        platform = context.getPlatform()
        for name, wanted in props.items():
            if name in platform.getPropertyNames():
                got = platform.getPropertyValue(context, name)
                if str(got) != str(wanted):
                    raise BackendError(f"the {platform.getName()} Context has {name} = {got}, not {wanted} as asked")
        return context


def backend_precision(name: str, precision: str) -> str:
    """The precision in which the backend ``name`` runs when the configuration asks for
    ``precision``: the cuPotential plugin has no double precision and runs in mixed precision then.
    One rule for the alchemical run and for the plain MD of a leg."""
    if name.lower() in ("cupotential", "cupo", "nv") and precision == "double":
        return "mixed"
    return precision


def get_backend(name: str, **kwargs) -> Backend:
    """Instantiate a backend by name (``cupotential`` or ``openmm``)."""
    key = name.lower()
    if key in ("cupotential", "cupo", "nv"):
        from cufep.backends.cupotential import CuPotentialBackend
        return CuPotentialBackend(**kwargs)
    if key in ("openmm", "stock"):
        from cufep.backends.openmm_stock import StockBackend
        return StockBackend(**kwargs)
    raise BackendError(f"unknown backend '{name}' (expected 'cupotential' or 'openmm')")
