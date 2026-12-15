"""Backend interface.

A backend turns a *stock* OpenMM ``System`` (built only from classes that ship with
OpenMM) into the objects that actually run: a possibly converted System, an integrator,
a barostat and platform properties. The alchemical System is always built once from
stock classes, so both backends evaluate the same Hamiltonian and can be compared
state by state.
"""
from __future__ import annotations

import abc
from typing import Any

import openmm as mm
import openmm.unit as unit


class BackendError(RuntimeError):
    """Raised when a backend cannot run the requested configuration."""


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
    def prepare_system(self, system: mm.System) -> mm.System:
        """Return a copy of ``system`` converted for this backend (no barostat added)."""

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
        context = mm.Context(system, integrator, self.platform(), props)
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
