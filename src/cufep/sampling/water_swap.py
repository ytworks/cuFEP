"""Fixed-number NCMC water transfers between ordinary NPT steps.

Hui and de Groot (doi:10.1021/acs.jctc.6c00593, sections 2.2 and 2.5, equations 12 and 13):
pick a water uniformly from source S and place an auxiliary rigid water uniformly in target T.
Decouple the former while coupling the latter over 80 perturbations. GrandFEP 5e94f82,
sampler/NPT.py, propagates only at the 79 interior points, for 40 steps each.
For equally probable directions the log Metropolis ratio is

    log(N_S(start) V_T(start) / (N_T(end) V_S(end))) - work / kT.

The sphere follows a shared ligand atom and its radius scales with the cube root of the
volume ratio. Check both switching waters at the end. A separate stock OpenMM Context
on the same device contains the auxiliary molecule and its own barostat. Evaluate endpoint
corrections in the live Context and commit positions, velocities and cell only on acceptance.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import openmm as mm
import openmm.unit as u

from cufep.alchemy.factory import REST2_DS, SOFTCORE_FORCE_NAME, SOFTCORE_POWERS, softcore_energy
from cufep.alchemy.lrc import nearest_image
from cufep.backends.base import needs_a_new_process, raised_by_a_backend
from cufep.backends.openmm_stock import StockBackend
from cufep.sampling.grandfep import SWAP_PATH, disable_com_removal, switching_integrator
from cufep.sampling.relocation_mc import (
    KB_KJ_PER_MOL_K,
    RelocationError,
    check_cell,
    image_within_half_a_cell,
    random_rotations,
)

_ENERGY = u.kilojoule_per_mole
_VELOCITY = u.nanometer / u.picosecond
_WEIGHT = "ws=1-(1-ws_old_lj)*(wsOld1+wsOld2)-(1-ws_new_lj)*(wsNew1+wsNew2);"
# GrandFEP 5e94f82, sampler/NPT.py and sampler/base.py. Both transferring waters
# interact during a swap. Their LJ amplitude is the product of their individual
# couplings and the soft-core shift uses the mean deficit over switching atoms.
_WATER_PAIR = (
    "ws=c1*c2;"
    "shift=(2-c1-c2)/max(1,wsOld1+wsOld2+wsNew1+wsNew2);"
    "c1=1-(1-ws_old_lj)*wsOld1-(1-ws_new_lj)*wsNew1;"
    "c2=1-(1-ws_old_lj)*wsOld2-(1-ws_new_lj)*wsNew2;"
)

# Indices are stored in trial records. Do not reorder.
REASONS = ("accepted", "Metropolis", "empty source", "region crossing", "nonfinite work")


@dataclass(frozen=True)
class WaterSwapResult:
    into_site: bool
    accepted: bool
    steps: int
    reason: str
    work_kj_mol: float | None = None
    log_ratio: float | None = None


def _check_waters(system, nb, waters, centre):
    """A selected molecule will trade labels with the first water in the proposal Context."""
    n = system.getNumParticles()
    if (waters.ndim != 2 or waters.shape[1] != 3 or not len(waters)
            or not np.issubdtype(waters.dtype, np.integer) or waters.min() < 0 or waters.max() >= n
            or len(np.unique(waters)) != waters.size or centre in waters or not 0 <= centre < n):
        raise ValueError("expected distinct three-site waters (oxygen first) and a separate site atom")
    sites = set(waters.flatten().tolist())
    if any(system.isVirtualSite(i) for i in range(n)):
        raise ValueError("water swap does not support virtual sites")
    pairs = {tuple(sorted(p)) for w in waters.tolist() for p in combinations(w, 2)}
    constraints = {}
    for k in range(system.getNumConstraints()):
        i, j, d = system.getConstraintParameters(k)
        if i in sites or j in sites:
            constraints[tuple(sorted((i, j)))] = d.value_in_unit(u.nanometer)
    if constraints.keys() != pairs:
        raise ValueError("water swap requires three internal distance constraints per rigid water")
    signatures = set()
    for water in waters.tolist():
        distances = tuple(constraints[tuple(sorted(p))] for p in combinations(water, 2))
        atoms = tuple((system.getParticleMass(i).value_in_unit(u.dalton),
                       *(v.value_in_unit_system(u.md_unit_system) for v in nb.getParticleParameters(i))) for i in water)
        signatures.add((distances, atoms))
    if len(signatures) != 1:
        raise ValueError("water swap requires identical masses, parameters and constraints")
    excluded = set()
    for k in range(nb.getNumExceptions()):
        i, j, qq, _, e = nb.getExceptionParameters(k)
        if i in sites or j in sites:
            if qq.value_in_unit(u.elementary_charge**2) or e.value_in_unit(_ENERGY):
                raise ValueError("a water exception has a nonzero interaction")
            excluded.add(tuple(sorted((i, j))))
    if excluded != pairs:
        raise ValueError("expected only the three exclusions within each water")
    epsilon_offsets = np.zeros(n + 3)
    for k in range(nb.getNumParticleParameterOffsets()):
        name, i, _, ds, de = nb.getParticleParameterOffset(k)
        if i in sites or ds or (de and name != REST2_DS):
            raise ValueError("water swap only supports charge and REST2 epsilon offsets outside the waters")
        epsilon_offsets[i] += de
    for k in range(nb.getNumExceptionParameterOffsets()):
        _, index, *_ = nb.getExceptionParameterOffset(k)
        if nb.getExceptionParameters(index)[0] in sites:
            raise ValueError("water swap does not support water exception offsets")
    # Any additional term on a water could distinguish the molecule from its replacement.
    for force in system.getForces():
        if isinstance(force, (mm.NonbondedForce, mm.CustomNonbondedForce, mm.CustomVolumeForce,
                              mm.MonteCarloBarostat, mm.MonteCarloMembraneBarostat)):
            continue
        if isinstance(force, (mm.HarmonicBondForce, mm.CustomBondForce)):
            count, get, width = force.getNumBonds(), force.getBondParameters, 2
        elif isinstance(force, (mm.HarmonicAngleForce, mm.CustomAngleForce)):
            count, get, width = force.getNumAngles(), force.getAngleParameters, 3
        elif isinstance(force, (mm.PeriodicTorsionForce, mm.CustomTorsionForce)):
            count, get, width = force.getNumTorsions(), force.getTorsionParameters, 4
        elif isinstance(force, mm.CMAPTorsionForce):
            # The map index precedes two complete torsions, not necessarily consecutive.
            if any(sites.intersection(force.getTorsionParameters(k)[1:]) for k in range(force.getNumTorsions())):
                raise ValueError(f"{force.getName()} acts on a water")
            continue
        elif isinstance(force, mm.CustomExternalForce):
            count, get, width = force.getNumParticles(), force.getParticleParameters, 1
        elif isinstance(force, mm.CustomCompoundBondForce) and force.getName() == "cufep_boresch_restraint":
            if any(sites.intersection(force.getBondParameters(k)[0]) for k in range(force.getNumBonds())):
                raise ValueError("the Boresch restraint acts on a water")
            continue
        else:
            raise ValueError(f"unsupported water-swap force {force.getName()}")
        if any(sites.intersection(get(k)[:width]) for k in range(count)):
            raise ValueError(f"{force.getName()} acts on a water")
    return constraints, epsilon_offsets


def _add_weights(force, old, new):
    force.addGlobalParameter("ws_old_lj", 1.0)
    force.addGlobalParameter("ws_new_lj", 0.0)
    force.addPerParticleParameter("wsOld")
    force.addPerParticleParameter("wsNew")
    for i in range(force.getNumParticles()):
        force.setParticleParameters(i, [*force.getParticleParameters(i), float(i in old), float(i in new)])


def _ligand_lj(force, waters, old, new):
    """Apply water softening outside the ligand's own LJ path, preserving its REST2 factor."""
    from cufep.rbfe.hybrid import HYBRID_LJ_ENERGY, HYBRID_LJ_ENERGY_REST2, HYBRID_LJ_FORCE_NAME

    energy = force.getEnergyFunction()
    hybrid = force.getName() == HYBRID_LJ_FORCE_NAME and energy in (HYBRID_LJ_ENERGY, HYBRID_LJ_ENERGY_REST2)
    if not hybrid and not (force.getName() == SOFTCORE_FORCE_NAME and energy in {
            softcore_energy(b, rest2) for b in SOFTCORE_POWERS for rest2 in (False, True)}):
        raise ValueError("water swap only supports the stock absolute and relative ligand LJ forces")
    if not force.getNumInteractionGroups():
        raise ValueError("expected ligand-environment interaction groups")
    # The physical backend supplies the dispersion difference at the two actual volumes.
    force.setUseLongRangeCorrection(False)
    sites = set(waters.flatten().tolist())
    for k in range(force.getNumExclusions()):
        i, j = force.getExclusionParticles(k)
        if (i in sites) != (j in sites):
            raise ValueError("water swap does not support ligand-water LJ exclusions")
    for i in old[:len(new)]:
        force.addParticle(force.getParticleParameters(i))
    for k in range(force.getNumInteractionGroups()):
        ligand, env = map(set, force.getInteractionGroupParameters(k))
        if not sites <= env or ligand & sites:
            raise ValueError("water swap requires all waters in the environment")
        force.setInteractionGroupParameters(k, ligand, env.union(new))
    for water in waters.tolist():
        if any(force.getParticleParameters(i) != force.getParticleParameters(j) for i, j in zip(water, old)):
            raise ValueError("water swap requires identical water LJ parameters")
    for i, j in combinations(new, 2):
        force.addExclusion(i, j)
    _add_weights(force, old, new)
    softened = "ws*" + re.sub(r"\br\b", "wsR", energy.rstrip(";"))
    # Use the mixed sigma of the current ligand state and a linear water shift.
    radius = "wsR=select(delta(1-ws),r,(r^6+0.5*(1-ws)*sigma^6)^(1/6))"
    softened = re.sub(r";sigma\s*=", f";{radius};sigma=", softened)
    force.setEnergyFunction(softened + ";" + _WEIGHT)


def _trial_system(live, waters, centre, *, grand, seed, replace_barostat=False):
    system = mm.XmlSerializer.clone(live)
    for i in reversed(range(system.getNumForces())):
        force = system.getForce(i)
        if isinstance(force, mm.CMMotionRemover):
            system.removeForce(i)
        elif isinstance(force, (mm.MonteCarloBarostat, mm.MonteCarloMembraneBarostat)):
            if grand or replace_barostat:
                system.removeForce(i)
            else:
                force.setRandomNumberSeed(int(seed))
    standard = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    if len(standard) != 1 or standard[0].getNonbondedMethod() not in (mm.NonbondedForce.CutoffPeriodic,
                                                                   mm.NonbondedForce.PME, mm.NonbondedForce.Ewald):
        raise ValueError("water swap requires one periodic stock NonbondedForce without LJPME")
    nb = standard[0]
    if not nb.getIncludeDirectSpace():
        raise ValueError("water swap requires direct space")
    constraints, offsets = _check_waters(system, nb, waters, centre)
    old = waters[0].tolist()
    new = [] if grand else [system.addParticle(system.getParticleMass(i)) for i in old]
    for force in system.getForces():
        if isinstance(force, mm.CustomNonbondedForce):
            _ligand_lj(force, waters, old, new)
    for i in old[:len(new)]:
        nb.addParticle(*nb.getParticleParameters(i))
    for (i, j), (a, b) in zip(combinations(old, 2), combinations(new, 2)):
        system.addConstraint(a, b, constraints[tuple(sorted((i, j)))])
        nb.addException(a, b, 0.0, 1.0, 0.0)
    # Retain the bulk dispersion term during pressure moves (GrandFEP NPT.py:911).
    # Its small change from moving the switched LJ sites into a separate force
    # is included in the live/trial differences at the two actual volumes.
    eps = f"(eps1+de1*{REST2_DS})*(eps2+de2*{REST2_DS})" if offsets.any() else "eps1*eps2"
    lj = mm.CustomNonbondedForce(f"4*ws*sqrt({eps})*x*(x-1);"
                                "x=s6/(r^6+0.5*shift*s6);s6=(0.5*(sig1+sig2))^6;" + _WATER_PAIR)
    lj.setNonbondedMethod(mm.CustomNonbondedForce.CutoffPeriodic)
    lj.setCutoffDistance(nb.getCutoffDistance())
    lj.setUseSwitchingFunction(nb.getUseSwitchingFunction())
    lj.setSwitchingDistance(nb.getSwitchingDistance())
    lj.addPerParticleParameter("sig")
    lj.addPerParticleParameter("eps")
    lj.addPerParticleParameter("de")
    if offsets.any():
        k = next(k for k in range(nb.getNumGlobalParameters()) if nb.getGlobalParameterName(k) == REST2_DS)
        lj.addGlobalParameter(REST2_DS, nb.getGlobalParameterDefaultValue(k))
    for i in range(nb.getNumParticles()):
        _, sig, eps = nb.getParticleParameters(i)
        lj.addParticle([sig.value_in_unit(u.nanometer), eps.value_in_unit(_ENERGY), offsets[i]])
    _add_weights(lj, old, new)
    lj.setName("cufep_switching_water_lj")
    both = set(old + new)
    lj.addInteractionGroup(both, set(range(live.getNumParticles())) - both)
    if new:
        lj.addInteractionGroup(set(old), set(new))
    for k in range(nb.getNumExceptions()):
        lj.addExclusion(*nb.getExceptionParameters(k)[:2])
    system.addForce(lj)
    for name, atoms, start in (("ws_old_q", old, 1.0), ("ws_new_q", new, 0.0)):
        nb.addGlobalParameter(name, start)
        for i in atoms:
            q, sig, _ = nb.getParticleParameters(i)
            nb.setParticleParameters(i, 0.0, sig, 0.0)
            nb.addParticleParameterOffset(name, i, q, 0.0, 0.0)
    return system


def _leapfrog(context):
    integrator = context.getIntegrator()
    # The plugin class derives directly from Integrator. No plugin import on stock OpenMM.
    return (isinstance(integrator, (mm.LangevinMiddleIntegrator, mm.VerletIntegrator))
            or type(integrator).__name__ == "LangevinMiddleIntegrator")


def _constraint_tolerance(integrator):
    get = getattr(integrator, "getConstraintTolerance", None)
    return get() if get is not None else 1e-6


def _half_kick(velocities, forces, mass, timestep_fs):
    """Shift velocities in nm/ps by half a signed time step."""
    acceleration = np.divide(forces, mass, out=np.zeros_like(forces), where=mass > 0)
    return velocities + 0.0005 * timestep_fs * acceleration


def on_step_velocities(context, velocities, *, timestep_fs=None, mass=None):
    """Advance leapfrog velocities (nm/ps) by half a kick at the live positions.

    A negative step converts on-step velocities back to the live clock after
    acceptance. Project the result after setting it in the destination Context.
    """
    integrator = context.getIntegrator()
    if timestep_fs is None:
        if not _leapfrog(context):
            return velocities
        timestep_fs = integrator.getStepSize().value_in_unit(u.femtosecond)
    state = context.getState(getForces=True, groups=integrator.getIntegrationForceGroups())
    force = state.getForces(asNumpy=True).value_in_unit(_ENERGY / u.nanometer)
    if mass is None:
        system = context.getSystem()
        mass = np.array([system.getParticleMass(i).value_in_unit(u.dalton) for i in range(len(force))])[:, None]
    return _half_kick(velocities, force, mass, timestep_fs)


class WaterSwapMover:
    """An NPT water transfer kernel. Units are nm, ps and kelvin.

    Supply oxygen-first triples of all interchangeable waters, with constraints already
    satisfied. Keep the physical System fixed after construction. The state parameters and
    current box are read from the live Context for each attempt. When continuing an NPT
    run, pass the original prepared box volume in ``reference_volume_nm3``.
    Workers supply the unconverted System as ``trial_source``. Both water paths
    use stock OpenMM for the trial and the live Hamiltonian at both endpoints.
    """

    def __init__(self, context, waters, centre_atom: int, temperature_K: float, seed: int, *,
                 radius_nm: float = 0.85, timestep_fs: float = 4.0, friction_per_ps: float = 1.0,
                 reference_volume_nm3: float | None = None, trial_source=None, grand=False,
                 trial_backend=None, device=None, barostat: str | None = None,
                 pressure_bar: float | None = None, barostat_frequency: int = 25):
        if timestep_fs != 4:
            raise ValueError("GrandFEP water switching requires 4 fs")
        if not (0 < temperature_K < math.inf and 0 < radius_nm < math.inf):
            raise ValueError("water swap needs a positive finite temperature and radius")
        self.context = context
        self.waters = np.array(waters, copy=True)
        if not isinstance(centre_atom, (int, np.integer)):
            raise ValueError("water swap needs a site atom index")
        self.centre = int(centre_atom)
        self.temperature = temperature_K
        self.rng = np.random.default_rng(seed)
        self.radius = radius_nm
        box = context.getState().getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
        volume = float(np.linalg.det(box))
        self.volume = volume if reference_volume_nm3 is None else float(reference_volume_nm3)
        if not (0 < self.volume < math.inf):
            raise ValueError("water swap needs a positive finite reference volume")
        check_cell(box, self.radius * np.cbrt(volume / self.volume), 0.0)
        self.grand = grand
        source = context.getSystem() if trial_source is None else trial_source
        self.live_endpoints = trial_source is not None or any(
            (isinstance(f, mm.NonbondedForce) and f.getUseDispersionCorrection())
            or (isinstance(f, mm.CustomNonbondedForce) and f.getUseLongRangeCorrection())
            for f in source.getForces())
        barostat_seed = int(self.rng.integers(1, 2**31))
        add_barostat = trial_backend is not None and not grand and barostat not in (None, "none")
        self._system = _trial_system(source, self.waters, self.centre, grand=grand, seed=barostat_seed,
                                     replace_barostat=add_barostat)
        if any(name.startswith("ws_") for name in context.getParameters()):
            raise ValueError("a water-swap parameter is already in use")
        self.mass = np.array([self._system.getParticleMass(i).value_in_unit(u.dalton)
                              for i in range(self._system.getNumParticles())])[:, None]
        if np.any(self.mass <= 0):
            raise ValueError("water swap requires positive masses")
        # Only the trial may have an extra molecule, appended after the physical atoms.
        self.live_mass = self.mass[:source.getNumParticles()]
        md_seed = int(self.rng.integers(1, 2**31))
        platform = context.getPlatform()
        if trial_backend is None:
            self.md = switching_integrator(temperature_K, friction_per_ps, md_seed)
            inherit = {"DeviceIndex", "Precision", "Threads", "DeterministicForces", "OpenCLPlatformIndex"}
            props = {name: platform.getPropertyValue(context, name)
                     for name in platform.getPropertyNames() if name in inherit}
            self.trial = mm.Context(self._system, self.md, platform, props)
        else:
            # A divergent proposal can fault the entire MPS device on cuPotential.
            # Keep its nonbonded force and integrator out of the trial from the start.
            if trial_backend.name == "cupotential":
                trial_backend = StockBackend(platform=trial_backend.platform_name, precision=trial_backend.precision,
                                             cpu_threads=trial_backend.cpu_threads)
            if device is None and "DeviceIndex" in platform.getPropertyNames():
                device = int(platform.getPropertyValue(context, "DeviceIndex").split(",")[0])
            prepared = trial_backend.prepare_system(self._system, device)
            temperature = temperature_K * u.kelvin
            if add_barostat:
                make = (trial_backend.make_membrane_barostat if barostat == "membrane"
                        else trial_backend.make_isotropic_barostat)
                prepared.addForce(make(pressure_bar * u.bar, temperature, barostat_frequency, seed=barostat_seed))
            self.md = trial_backend.make_integrator(temperature, friction_per_ps / u.picosecond,
                                                    timestep_fs * u.femtosecond, seed=md_seed)
            disable_com_removal(self.md)
            self.trial = trial_backend.make_context(prepared, self.md, device)
        self.trial_backend_name = StockBackend.name if trial_backend is None else trial_backend.name

    def _switch(self, stage):
        for side, index in (("old", 80 - stage), ("new", stage)):
            lj, q = SWAP_PATH[index]
            self.trial.setParameter(f"ws_{side}_lj", lj)
            self.trial.setParameter(f"ws_{side}_q", q)

    def _water_velocity(self, rotation):
        # Only the newly placed rigid water gets fresh thermal velocities. The trial
        # integrator projects them onto the constraint manifold after rotation.
        sigma = np.sqrt(KB_KJ_PER_MOL_K * self.temperature / self.mass[self.waters[0]])
        return (self.rng.normal(size=(3, 3)) * sigma) @ rotation

    def _start(self, box, positions, velocities, into_site):
        self.trial.setPeriodicBoxVectors(*box)
        self.into_site = into_site
        params = self.trial.getParameters()
        for name, value in self.context.getParameters().items():
            if name in params:
                self.trial.setParameter(name, value)
        self._switch(0)
        self.trial.setPositions(positions)
        # The live half kick precedes water relabelling. The trial's first
        # half kick needs the new mask and the forces of perturbation 1.
        self.trial.setVelocities(-velocities)
        self.trial.applyVelocityConstraints(_constraint_tolerance(self.md))

    def _shift_trial_velocities(self, sign: float, state=None) -> bool:
        """Convert between on-step and leapfrog using the current block's forces."""
        groups = self.md.getIntegrationForceGroups()
        if state is None or groups != -1:
            state = self.trial.getState(getVelocities=True, getForces=True, groups=groups)
        velocities = state.getVelocities(asNumpy=True).value_in_unit(_VELOCITY)
        forces = state.getForces(asNumpy=True).value_in_unit(_ENERGY / u.nanometer)
        dt_fs = self.md.getStepSize().value_in_unit(u.femtosecond)
        shifted = _half_kick(velocities, forces, self.mass, sign * dt_fs)
        if not np.isfinite(shifted).all():
            return False
        self.trial.setVelocities(shifted)
        self.trial.applyVelocityConstraints(_constraint_tolerance(self.md))
        return True

    def commit_velocities(self, velocities):
        """The proposed box, positions and water mask are already in the live Context."""
        if _leapfrog(self.context):
            integrator = self.context.getIntegrator()
            dt = integrator.getStepSize().value_in_unit(u.femtosecond)
            self.context.setVelocities(on_step_velocities(self.context, velocities, timestep_fs=-dt,
                                                          mass=self.live_mass))
            self.context.applyVelocityConstraints(_constraint_tolerance(integrator))
        else:
            self.context.setVelocities(velocities)

    def _protocol_work(self):
        """Accumulate fixed-coordinate potential changes. Only interior knots propagate.

        The first and last trial energies account for the change of Hamiltonian.
        The caller adds the difference of the live energies at the two endpoint
        configurations, including their actual boxes.
        """
        def energy_and_shift(shift):
            state = self.trial.getState(getEnergy=True, getForces=bool(shift), getVelocities=bool(shift))
            value = state.getPotentialEnergy().value_in_unit(_ENERGY)
            if math.isfinite(value) and shift and not self._shift_trial_velocities(shift, state):
                return math.nan
            return value

        steps, work = 0, 0.
        try:
            for k in range(1, 81):
                # Finish the old block's kick before changing the force at fixed x.
                # Start the next block on its own leapfrog clock. Both endpoints
                # are on-step and have no propagation of their own.
                before = energy_and_shift(1. if k > 1 else 0.)
                if not math.isfinite(before):
                    return steps, math.nan
                self._switch(k)
                after = energy_and_shift(-1. if k < 80 else 0.)
                if not math.isfinite(after):
                    return steps, math.nan
                work += after - before
                if self.live_endpoints and k == 1:
                    work += before
                if k < 80:
                    self.md.step(40)
                    steps += 40
            if self.live_endpoints:
                work -= after
            return steps, work
        except Exception as exc:  # noqa: BLE001  The plugin may raise a plain Exception.
            if ("coordinate is NaN" in str(exc) and "CUDA_ERROR_" not in str(exc)
                    and not needs_a_new_process(exc) and raised_by_a_backend(exc)):
                return steps, math.nan
            raise

    def _anchor(self, box, centre, radius, into_site):
        if into_site:
            direction = self.rng.normal(size=3)
            return centre + radius * np.cbrt(self.rng.random()) * direction / np.linalg.norm(direction)
        while True:
            candidate = self.rng.random(3) @ box
            if np.linalg.norm(image_within_half_a_cell(candidate - centre, box)) >= radius:
                return candidate

    def _inside(self, x, box, radius):
        d = image_within_half_a_cell(x[self.waters[:, 0]] - x[self.centre], box)
        return np.linalg.norm(d, axis=1) < radius

    def attempt(self) -> WaterSwapResult:
        state = self.context.getState(getPositions=True, getVelocities=True)
        x = state.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
        volume = float(np.linalg.det(box))
        radius = self.radius * np.cbrt(volume / self.volume)
        check_cell(box, radius, 0.0)
        into_site = bool(self.rng.random() < 0.5)
        source = np.flatnonzero(self._inside(x, box, radius) != into_site)
        if not len(source):
            return WaterSwapResult(into_site, False, 0, "empty source")

        # Move the selected water to the switching slot. Undo the relabelling for *all*
        # physical atoms after the trial, including the water originally in the slot.
        slot, chosen = self.waters[0], self.waters[self.rng.choice(source)]
        order = np.arange(len(x))
        order[slot], order[chosen] = chosen, slot
        anchor = self._anchor(box, x[self.centre], radius, into_site)
        relative = nearest_image(x[chosen] - x[chosen[0]], box)
        rotation = random_rotations(self.rng, 1)[0]
        new = anchor + relative @ rotation
        coords = x[order]
        coords[slot] = x[chosen[0]] + relative
        velocities = on_step_velocities(self.context, state.getVelocities(asNumpy=True).value_in_unit(_VELOCITY),
                                        mass=self.live_mass)
        self._start(box, np.vstack((coords, new)), np.vstack((velocities[order], self._water_velocity(rotation))),
                    into_site)
        steps, work = self._protocol_work()
        if not math.isfinite(work):
            return WaterSwapResult(into_site, False, steps, "nonfinite work")
        final = self.trial.getState(getPositions=True, getVelocities=True)
        y = final.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        v = final.getVelocities(asNumpy=True).value_in_unit(_VELOCITY)
        box_t = final.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
        volume_t = float(np.linalg.det(box_t))
        if not (np.isfinite(y).all() and np.isfinite(v).all() and 0 < volume_t < math.inf):
            return WaterSwapResult(into_site, False, steps, "nonfinite work")
        radius_t = self.radius * np.cbrt(volume_t / self.volume)
        try:
            check_cell(box_t, radius_t, 0.0)
        except RelocationError:
            # A trial contraction can make the final region ambiguous even
            # when the live cell is valid. No reverse proposal is defined.
            return WaterSwapResult(into_site, False, steps, "region crossing")
        d = image_within_half_a_cell(y[[slot[0], -3]] - y[self.centre], box_t)
        old_inside, new_inside = np.linalg.norm(d, axis=1) < radius_t
        if old_inside == into_site or new_inside != into_site:
            return WaterSwapResult(into_site, False, steps, "region crossing")
        y[slot] = y[-3:]
        v[slot] = v[-3:]
        y = y[order]
        if self.live_endpoints:
            work += endpoint_difference(self.context, x, box, y, box_t)
            if not math.isfinite(work):
                return WaterSwapResult(into_site, False, steps, "nonfinite work")
        count = int(np.sum(self._inside(y, box_t, radius_t) == into_site))
        site = 4 * math.pi / 3 * radius**3
        site_t = 4 * math.pi / 3 * radius_t**3
        target_v = site if into_site else volume - site
        source_v = volume_t - site_t if into_site else site_t
        log_ratio = math.log(len(source) * target_v / (count * source_v)) - work / (KB_KJ_PER_MOL_K * self.temperature)
        if self.rng.random() >= math.exp(min(0.0, log_ratio)):
            return WaterSwapResult(into_site, False, steps, "Metropolis", work, log_ratio)
        try:
            self.context.setPeriodicBoxVectors(*box_t)
            self.context.setPositions(y)
            # GrandFEP NPT.py:1599,1740 reverses again on acceptance.
            self.commit_velocities(-v[order])
        except Exception:
            self.context.setPeriodicBoxVectors(*box)
            self.context.setPositions(state.getPositions())
            self.context.setVelocities(state.getVelocities())
            raise
        return WaterSwapResult(into_site, True, steps, "accepted", work, log_ratio)


def endpoint_difference(context, x, box_0, y, box_t, *, switch=None, proposed=None):
    """Evaluate both endpoints on the production backend and restore it before the decision."""
    before = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(_ENERGY)
    on = switch.on.copy() if switch else None
    try:
        if switch:
            switch.apply(proposed)
        context.setPeriodicBoxVectors(*box_t)
        context.setPositions(y)
        after = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(_ENERGY)
    finally:
        context.setPeriodicBoxVectors(*box_0)
        context.setPositions(x)
        if switch:
            switch.apply(on)
    return float(after - before)
