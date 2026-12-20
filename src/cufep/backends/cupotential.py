"""NVIDIA cuPotential backend.

All calls into ``nv_openmm_plugin`` live in this file. The plugin is early access and
its API may change between releases; keep the surface used here small.

Layout ("split"): the stock ``NonbondedForce`` (PME, with particle parameter offsets
that carry the charge scaling) is replaced by ``nv.NonbondedForce``. Every other force,
including the soft-core ``CustomNonbondedForce`` with its interaction group and all
restraint forces, stays on the stock CUDA kernels in the same System.
"""
from __future__ import annotations

import math
import re

import numpy as np
import openmm as mm
import openmm.unit as unit

from cufep.backends.base import Backend, BackendError, clone_system, find_forces, remove_forces

#: Ewald tolerance the plugin requires on the source force (plugin 0.3.5).
REQUIRED_EWALD_TOLERANCE = 5e-4
#: Each box edge must be at least this many cutoffs (plugin 0.3.5).
MIN_BOX_CUTOFF_RATIO = 3.0


class _Star:
    """A central atom with the outer atoms constrained to it, as ``StarCandidate`` of the plugin."""
    __slots__ = ("usable", "outer", "last_length", "last_outer_inverse_mass")

    def __init__(self) -> None:
        self.usable = True
        self.outer: list[int] = []
        self.last_length = 0.0
        self.last_outer_inverse_mass = 0.0


def _inverse(mass: float) -> float:
    """``1.0 / mass`` in IEEE arithmetic, as C++ computes it: a massless atom gives infinity."""
    return math.copysign(math.inf, mass) if mass == 0.0 else 1.0 / mass


def _differs_relatively(value: float, reference: float) -> bool:
    """``fabs(value - reference) / reference > 1e-8`` in IEEE arithmetic, as the plugin computes it: a NaN
    (infinity minus infinity, two massless outer atoms) is no difference."""
    difference = abs(value - reference)
    if reference == 0.0:
        return difference > 0.0 and math.copysign(1.0, reference) > 0.0
    return difference / reference > 1e-8


def constraints_needing_ccma(system: mm.System) -> int:
    """The number of constraints of ``system`` that are no SETTLE or SHAKE cluster and need CCMA.

    The ``LangevinMiddleIntegrator`` of NVIDIA's plugin 0.3.5 solves only SETTLE and SHAKE clusters and refuses,
    when its Context is created, a System that leaves any constraint to CCMA ("does not support N
    constraint(s) that require CCMA"; ``CudaLangevinMiddleKernel.cu``); whether the installed plugin solves them
    is asked of it (:func:`integrator_solves_ccma`). This is the rule of the plugin, step by step
    (``findConstraintClusters`` in ``plugins/openmm/cpp/platforms/cuda/src/integrator/ConstraintClusters.hpp``
    of v0.3.5, unchanged in ``ytworks/cuPotential`` at 92c0a4f), which is the rule by which OpenMM's
    ``IntegrationUtilities`` (8.4) sorts constraints for its CUDA and OpenCL platforms:

    1. constraints between two massless atoms are dropped; every other one counts in the number of
       constraints of each of its atoms;
    2. SETTLE: three atoms with two constraints each, constrained to each other, two of the three
       lengths equal as float (32 bit); no test of the masses;
    3. SHAKE: a central atom with one to three outer atoms, each outer atom constrained to the central
       atom only, all with the same length and the same mass (relative difference at most 1e-8), every
       constraint of the central atom among them;
    4. every remaining constraint whose first atom is in no SETTLE or SHAKE cluster needs CCMA.
    """
    n_atoms = system.getNumParticles()
    n_constraints = system.getNumConstraints()
    if n_atoms <= 0 or n_constraints <= 0:
        return 0
    masses: dict[int, float] = {}

    def mass(atom: int) -> float:
        if atom not in masses:
            masses[atom] = system.getParticleMass(atom).value_in_unit(unit.dalton)
        return masses[atom]

    # step 1: the constraints with an atom that has mass, and the constraints of each atom (a pair
    # constrained twice counts twice)
    edges: list[tuple[int, int, float]] = []
    for i in range(n_constraints):
        first, second, length = system.getConstraintParameters(i)
        if mass(first) == 0.0 and mass(second) == 0.0:
            continue
        edges.append((first, second, length.value_in_unit(unit.nanometer)))
    degree = [0] * n_atoms
    edges_of_atom: dict[int, list[int]] = {}
    for k, (first, second, _) in enumerate(edges):
        degree[first] += 1
        degree[second] += 1
        edges_of_atom.setdefault(first, []).append(k)
        edges_of_atom.setdefault(second, []).append(k)
    taken = bytearray(n_atoms)

    def other_end(edge: int, atom: int) -> int:
        return edges[edge][1] if edges[edge][0] == atom else edges[edge][0]

    # step 2: rigid triangles (SETTLE), each found from its lowest atom
    for p in sorted(edges_of_atom):
        if degree[p] != 2:
            continue
        e1, e2 = edges_of_atom[p][0], edges_of_atom[p][1]
        q, r = other_end(e1, p), other_end(e2, p)
        length_pq, length_pr = edges[e1][2], edges[e2][2]
        if q == r or q == p or r == p or q < p or r < p:
            continue
        if degree[q] != 2 or degree[r] != 2:
            continue
        edge_qr = -1
        for e in edges_of_atom[q]:
            if e != e1 and other_end(e, q) == r:
                edge_qr = e
        if edge_qr < 0:
            continue
        if q > r:
            q, r = r, q
            length_pq, length_pr = length_pr, length_pq
        f_pq, f_pr, f_qr = np.float32(length_pq), np.float32(length_pr), np.float32(edges[edge_qr][2])
        if not (f_pq == f_pr or f_pq == f_qr or f_pr == f_qr):
            continue        # three different lengths: left to the search for stars
        taken[p] = taken[q] = taken[r] = 1

    # step 3: stars (SHAKE), grown in the order of the System; an atom of a shape that cannot be a star
    # spoils every star reached through it
    stars: dict[int, _Star] = {}
    spoiled = bytearray(n_atoms)

    def abandon(central: int) -> None:
        stars[central].usable = False
        pending = [central]
        while pending:
            key = pending.pop()
            star = stars[key]
            spoiled[key] = 1
            for atom in star.outer:
                spoiled[atom] = 1
            for atom in star.outer:
                other = stars.get(atom)
                if other is not None and other.usable:
                    other.usable = False
                    pending.append(atom)

    for a, b, length in edges:
        if taken[a]:
            continue
        if degree[a] > 1:
            central, outer = a, b
        elif degree[b] > 1:
            central, outer = b, a
        elif a < b:
            central, outer = a, b
        else:
            central, outer = b, a
        star = stars.get(central)
        if star is None:
            star = stars[central] = _Star()
        outer_inverse_mass = _inverse(mass(outer))
        full = len(star.outer) >= 3
        mismatch = bool(star.outer) and (_differs_relatively(length, star.last_length)
                                         or _differs_relatively(outer_inverse_mass, star.last_outer_inverse_mass))
        if full or mismatch:
            star.usable = False
        else:
            star.outer.append(outer)
            star.last_length = length
            star.last_outer_inverse_mass = outer_inverse_mass
        if degree[outer] != 1 or spoiled[a] or spoiled[b]:
            abandon(central)
            other = stars.get(outer)
            if other is not None and other.usable:
                abandon(outer)

    # step 4: the stars that survived
    for central in sorted(stars):
        star = stars[central]
        if not star.usable or spoiled[central] or len(star.outer) != degree[central]:
            continue
        if any(spoiled[atom] for atom in star.outer):
            continue
        taken[central] = 1
        for atom in star.outer:
            taken[atom] = 1

    # step 5: a constraint whose first atom is in no cluster needs CCMA
    return sum(1 for first, _, _ in edges if not taken[first])


def _load():
    try:
        import nv_openmm_plugin as nv
    except Exception as exc:  # noqa: BLE001 - any import failure means "not available"
        raise BackendError(f"cuPotential plugin (nv_openmm_plugin) is not usable: {exc}") from exc
    return nv


class CcmaRefused(BackendError):
    """The System has constraints that need CCMA and the installed plugin answered that its integrator does not
    solve them (NVIDIA's 0.3.5): :meth:`CuPotentialBackend.check_system`. A question that got no answer is a
    ``BackendError`` that is not this one, though its text names the same constraints (review of e68de0d: told
    apart by a part of their text, a question that failed counted as the refusal of the old plugin)."""


#: what the integrator of a plugin that solves only SETTLE and SHAKE clusters says, when its Context is made, of a
#: System with a constraint that needs CCMA: the whole sentence of ``CudaLangevinMiddleKernel.cu`` of NVIDIA's v0.3.5.
#: Only that sentence is the refusal: another failure that names such constraints is no answer (review of e68de0d,
#: for the whole class: a refusal is not told by a part of a text that other errors share)
CCMA_REFUSAL = re.compile(r"LangevinMiddleIntegrator does not support \d+ constraint\(s\) that require CCMA "
                          r"\(only SETTLE and SHAKE constraints are implemented\)")
#: where the answer of :func:`integrator_solves_ccma` is kept for the processes this one starts: "1" or "0"
SOLVES_CCMA_ENV = "CUFEP_PLUGIN_SOLVES_CCMA"
#: how the process that asks the plugin ends (:func:`_ccma_probe`): its Context was made / the integrator refused
#: it for its constraints. Any other end is no answer.
_PROBE_SOLVED, _PROBE_REFUSED = 0, 3
#: (its one argument, if it has one: the number of the GPU its Context is made on)
_PROBE = ("import sys; from cufep.backends.cupotential import _ccma_probe; "
          "sys.exit(_ccma_probe(int(sys.argv[1]) if len(sys.argv) > 1 else None))")

_SOLVES_CCMA: bool | None = None


def _ccma_probe(device_index: int | None = None) -> int:
    """(In a process of its own.) Make the Context of four atoms chained by three constraints, which are no SETTLE
    or SHAKE cluster, with the integrator of the plugin: :data:`_PROBE_SOLVED`, or :data:`_PROBE_REFUSED` if the
    integrator refused it for those constraints (:data:`CCMA_REFUSAL`). Every other failure is raised. The Context
    is made on the GPU ``device_index``, the one of the caller (review of 5ba5c8a: without a number OpenMM chose
    the GPU itself, which with ``resources.gpus: [1]`` can be GPU 0, the GPU of another job; a failure there, as
    of its memory, sent a leg that GPU 1 can run to stock OpenMM). None leaves the choice to OpenMM."""
    cutoff = 0.5
    system = mm.System()
    nonbonded = mm.NonbondedForce()
    nonbonded.setNonbondedMethod(mm.NonbondedForce.PME)
    nonbonded.setCutoffDistance(cutoff)
    nonbonded.setEwaldErrorTolerance(REQUIRED_EWALD_TOLERANCE)
    for _ in range(4):
        system.addParticle(12.0)
        nonbonded.addParticle(0.0, 0.3, 0.0)
    for first in range(3):
        system.addConstraint(first, first + 1, 0.15)
    system.addForce(nonbonded)
    edge = MIN_BOX_CUTOFF_RATIO * cutoff + 0.5
    system.setDefaultPeriodicBoxVectors(mm.Vec3(edge, 0, 0), mm.Vec3(0, edge, 0), mm.Vec3(0, 0, edge))
    if not constraints_needing_ccma(system):
        raise BackendError("the System of the question has no constraint that needs CCMA")
    backend = CuPotentialBackend(precision="mixed")
    integrator = backend.make_integrator(300.0 * unit.kelvin, 1.0 / unit.picosecond, 2.0 * unit.femtoseconds, seed=1)
    try:
        backend.make_context(backend.converted(system), integrator, device_index)
    except Exception as exc:  # noqa: BLE001 - only the refusal for the constraints is an answer
        if CCMA_REFUSAL.search(str(exc)):
            return _PROBE_REFUSED
        raise
    return _PROBE_SOLVED


def _ask_the_plugin(device_index: int | None = None) -> bool:
    """The answer of :func:`_ccma_probe` in a new process, whose Context is made on the GPU ``device_index``;
    ``BackendError`` with what that process said if it gave none."""
    import subprocess
    import sys

    command = [sys.executable, "-c", _PROBE] + ([] if device_index is None else [str(int(device_index))])
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=600.0)
    except (OSError, subprocess.SubprocessError) as exc:
        raise BackendError(f"whether the integrator of the cuPotential plugin solves constraints that need CCMA "
                           f"could not be asked of it: {exc}") from exc
    if done.returncode == _PROBE_SOLVED:
        return True
    if done.returncode == _PROBE_REFUSED:
        return False
    said = " | ".join(line.strip() for line in (done.stderr or "").strip().splitlines()[-3:])
    raise BackendError("whether the integrator of the cuPotential plugin solves constraints that need CCMA could not "
                       f"be asked of it (the process that asks ended with {done.returncode}: {said})")


def integrator_solves_ccma(log=None, device_index: int | None = None) -> bool:
    """Whether the integrator of the installed plugin runs a System with constraints that need CCMA.

    NVIDIA's plugin 0.3.5 refuses such a System when its Context is made. The plugin of the image, built from
    ``ytworks/cuPotential``, gives all constraints of such a System to the CUDA solvers of OpenMM and keeps its own
    SETTLE and SHAKE kernels for every other System. Both call themselves 0.3.5, so the plugin itself is asked: the
    Context of a System with such constraints is made with its integrator (:func:`_ccma_probe`), in a process of
    its own, so that the process that asks gets no CUDA context from the question, and on the GPU ``device_index``:
    the GPU of the one who asks (that of the pre-equilibration, of the leg, of a worker), so that the question
    touches no GPU the run was not given.

    Asked once: the answer is kept in this process and, through :data:`SOLVES_CCMA_ENV`, in the processes it starts
    (the workers of a leg). While the NVIDIA MPS server takes no new client the question is put again as the Context
    of a leg is made again (:func:`cufep.sampling.hrex.context_taken`, told to ``log``). A question that got no
    answer raises ``BackendError`` and is put again the next time."""
    import os

    global _SOLVES_CCMA
    if _SOLVES_CCMA is None:
        kept = os.environ.get(SOLVES_CCMA_ENV)
        if kept in ("0", "1"):
            _SOLVES_CCMA = kept == "1"
        else:
            from cufep.sampling.hrex import context_taken

            _SOLVES_CCMA = bool(context_taken(lambda: _ask_the_plugin(device_index),
                                              "the question whether the plugin solves CCMA", log))
            os.environ[SOLVES_CCMA_ENV] = "1" if _SOLVES_CCMA else "0"
    return _SOLVES_CCMA


class CuPotentialBackend(Backend):
    name = "cupotential"

    def __init__(self, precision: str = "mixed", platform: str = "CUDA",
                 integrator: str = "nv", box_safety: float | None = None, cpu_threads: int | None = None) -> None:
        if platform != "CUDA":
            raise BackendError("the cuPotential backend only runs on the CUDA platform")
        if precision not in ("mixed", "single"):
            raise BackendError("the cuPotential backend supports only 'mixed' or 'single' precision")
        if integrator not in ("nv", "stock"):
            raise BackendError("integrator must be 'nv' or 'stock'")
        super().__init__(precision=precision, platform=platform, cpu_threads=cpu_threads)
        self.integrator_kind = integrator
        self.box_safety = box_safety

    @classmethod
    def available(cls) -> tuple[bool, str]:
        try:
            _load()
            mm.Platform.getPlatformByName("CUDA")
        except Exception as exc:  # noqa: BLE001
            return False, str(exc)
        return True, "nv_openmm_plugin loaded and CUDA platform present"

    # -- checks ----------------------------------------------------------------
    @staticmethod
    def check_system(system: mm.System, integrator: str = "nv", device_index: int | None = None) -> None:
        """Raise ``BackendError`` if the plugin cannot take this System: its nonbonded force and box, and, with the
        integrator of the plugin (``integrator`` "nv", what a configuration runs), constraints that need CCMA where
        that integrator refuses them when its Context is made (NVIDIA's 0.3.5; the installed plugin is asked, and
        only for a System that has such constraints: :func:`integrator_solves_ccma`, on the GPU ``device_index``,
        the one the Context of the System will be made on). The stock integrator of the comparisons (``"stock"``)
        solves them, so they are not checked for it (review of 8309f92). The refusal for those constraints is a
        :class:`CcmaRefused`; a plugin that could not be asked is the ``BackendError`` of the question."""
        nb = find_forces(system, mm.NonbondedForce)
        if len(nb) != 1:
            raise BackendError(f"expected exactly one NonbondedForce, found {len(nb)}")
        force = nb[0][1]
        if force.getNonbondedMethod() not in (mm.NonbondedForce.PME, mm.NonbondedForce.LJPME):
            raise BackendError("cuPotential needs PME or LJPME on the NonbondedForce")
        tol = force.getEwaldErrorTolerance()
        if abs(tol - REQUIRED_EWALD_TOLERANCE) > 1e-12:
            raise BackendError(f"cuPotential needs ewaldErrorTolerance={REQUIRED_EWALD_TOLERANCE}, got {tol}")
        cutoff = force.getCutoffDistance().value_in_unit(unit.nanometer)
        a, b, c = system.getDefaultPeriodicBoxVectors()
        edges = [a[0].value_in_unit(unit.nanometer), b[1].value_in_unit(unit.nanometer),
                 c[2].value_in_unit(unit.nanometer)]
        if min(edges) < MIN_BOX_CUTOFF_RATIO * cutoff:
            raise BackendError(
                f"box edge {min(edges):.3f} nm is below {MIN_BOX_CUTOFF_RATIO:g} x cutoff ({cutoff:.3f} nm)")
        ccma = constraints_needing_ccma(system) if integrator == "nv" else 0
        if ccma and not integrator_solves_ccma(device_index=device_index):
            raise CcmaRefused(
                f"the System has {ccma} constraint(s) that need CCMA, which the integrator of the plugin cannot "
                "solve (it solves only SETTLE and SHAKE clusters)")

    # -- system / integrator / barostat ---------------------------------------------
    def prepare_system(self, system: mm.System, device_index: int | None = None) -> mm.System:
        self.check_system(system, self.integrator_kind, device_index)
        return self.converted(system)

    def converted(self, system: mm.System) -> mm.System:
        """``system`` with its NonbondedForce replaced by that of the plugin, unchecked (:meth:`prepare_system`
        checks it first)."""
        nv = _load()
        out = clone_system(system)
        (index, source), = find_forces(out, mm.NonbondedForce)
        if self.box_safety is None:
            converted = nv.NonbondedForce(source)
        else:
            converted = nv.NonbondedForce(source, float(self.box_safety))
        converted.setForceGroup(source.getForceGroup())
        out.removeForce(index)
        out.addForce(converted)
        if self.integrator_kind == "nv":
            # The plugin integrator removes centre-of-mass motion itself.
            remove_forces(out, mm.CMMotionRemover)
        return out

    def make_integrator(self, temperature, friction, timestep, seed: int = 0) -> mm.Integrator:
        if self.integrator_kind == "stock":
            integrator = mm.LangevinMiddleIntegrator(temperature, friction, timestep)
            integrator.setRandomNumberSeed(int(seed))
        else:
            nv = _load()
            integrator = nv.LangevinMiddleIntegrator(temperature, friction, timestep, seed=int(seed))
        integrator.setConstraintTolerance(1e-6)
        return integrator

    def make_isotropic_barostat(self, pressure, temperature, frequency: int = 25, seed: int = 0) -> mm.Force:
        nv = _load()
        return nv.MonteCarloBarostat(pressure, temperature, int(frequency), int(seed))
