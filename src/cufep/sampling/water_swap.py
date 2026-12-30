"""Fixed-number NCMC water transfers between ordinary NPT steps.

Hui and de Groot (doi:10.1021/acs.jctc.6c00593, sections 2.2 and 2.5, equations 12 and 13):
pick a water uniformly from source S and place an auxiliary rigid water uniformly in target T.
Decouple the former while coupling the latter over 80 perturbations and 12.8 ps of relaxation.
Reject if either changes region. For equally probable directions the log Metropolis ratio is

    log(N_S(start) V_T(start) / (N_T(end) V_S(end))) - work / kT.

The sphere follows a selected atom. Its radius scales with the cube root of the volume
relative to the prepared box. At fixed volume during a transfer, the pressure term and
any constant dispersion energy cancel. Other waters can change region during the proposal.

cuFEP choices for this kernel:

* A separate stock OpenMM Context has the auxiliary water. The live integrator, barostat,
  clock, parameters and molecule count never participate in switching. Only the final physical
  configuration of an accepted transfer is passed back. No intermediate frame is a sample.
* The original mode uses a deterministic constrained velocity Verlet path, with half relaxation blocks at
  both ends. With momenta drawn anew, the reverse path starts at the negated final momenta.
  The work is the change of the full extended Hamiltonian (protocol plus integrator error).
  All momenta are auxiliary, including those of the old water. Refresh the physical velocities
  independently on acceptance. Rejection leaves the entire live state unchanged.
* The GrandFEP mode uses constrained LangevinMiddle propagation, the published nonuniform
  protocol and the sum of fixed-coordinate perturbation energies. Its trial box is fixed as
  well: ordinary MD provides the NPT volume moves.
* Each water gains Beutler soft-core LJ in the first half of its coupling, then charge. Only
  rigid, interchangeable three-site waters and the stock forces checked below are supported.
  No additional interactions or atoms are added to the NPT System.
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
from cufep.sampling.grandfep import SWAP_PATH, monitored_middle
from cufep.sampling.relocation_mc import (
    KB_KJ_PER_MOL_K,
    check_cell,
    image_within_half_a_cell,
    random_rotations,
)
from cufep.steps import water_switch_step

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
_MONITOR_GROUP = 30

# Indices are stored in trial records. Do not reorder.
REASONS = ("accepted", "Metropolis", "empty source", "region crossing", "nonfinite work", "no ghost")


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
        if isinstance(force, (mm.NonbondedForce, mm.CustomNonbondedForce)):
            continue
        if isinstance(force, (mm.HarmonicBondForce, mm.CustomBondForce)):
            count, get, width = force.getNumBonds(), force.getBondParameters, 2
        elif isinstance(force, (mm.HarmonicAngleForce, mm.CustomAngleForce)):
            count, get, width = force.getNumAngles(), force.getAngleParameters, 3
        elif isinstance(force, (mm.PeriodicTorsionForce, mm.CustomTorsionForce)):
            count, get, width = force.getNumTorsions(), force.getTorsionParameters, 4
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


def _ligand_lj(force, waters, old, new, grandfep):
    """Apply water softening outside the ligand's own LJ path, preserving its REST2 factor."""
    from cufep.rbfe.hybrid import HYBRID_LJ_ENERGY, HYBRID_LJ_ENERGY_REST2, HYBRID_LJ_FORCE_NAME

    energy = force.getEnergyFunction()
    if force.getName() == HYBRID_LJ_FORCE_NAME and energy in (HYBRID_LJ_ENERGY, HYBRID_LJ_ENERGY_REST2):
        sigma = "sigmaA"
    elif force.getName() == SOFTCORE_FORCE_NAME and energy in {
            softcore_energy(b, rest2) for b in SOFTCORE_POWERS for rest2 in (False, True)}:
        sigma = "sigma"
    else:
        raise ValueError("water swap only supports the stock absolute and relative ligand LJ forces")
    if not force.getNumInteractionGroups():
        raise ValueError("expected ligand-environment interaction groups")
    # This volume-dependent constant has no force during a fixed-box proposal.
    # The actual live endpoints include it, also when ghost identities change.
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
    if grandfep:
        # Use the mixed sigma of the current ligand state and a linear water shift.
        # The ligand's own LJ soft core is unchanged at either physical endpoint.
        radius = "wsR=select(delta(1-ws),r,(r^6+0.5*(1-ws)*sigma^6)^(1/6))"
        softened = re.sub(r";sigma\s*=", f";{radius};sigma=", softened)
    else:
        softened += f";wsR=select(delta(1-ws),r,(r^6+0.5*(1-ws)^2*(0.5*({sigma}1+{sigma}2))^6)^(1/6))"
    force.setEnergyFunction(softened + ";" + _WEIGHT)


def _trial_system(live, waters, centre, *, grand=False, grandfep=False):
    system = mm.XmlSerializer.clone(live)
    for i in reversed(range(system.getNumForces())):
        force = system.getForce(i)
        if isinstance(force, (mm.CMMotionRemover, mm.MonteCarloBarostat, mm.MonteCarloMembraneBarostat)):
            system.removeForce(i)
        elif force.getForceGroup() == _MONITOR_GROUP:
            raise ValueError("water swap requires a free force group for region monitoring")
    standard = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    if len(standard) != 1 or standard[0].getNonbondedMethod() not in (mm.NonbondedForce.CutoffPeriodic,
                                                                   mm.NonbondedForce.PME, mm.NonbondedForce.Ewald):
        raise ValueError("water swap requires one periodic stock NonbondedForce without LJPME")
    nb = standard[0]
    if not nb.getIncludeDirectSpace() or nb.getReciprocalSpaceForceGroup() == _MONITOR_GROUP:
        raise ValueError("water swap requires direct space and a free force group for region monitoring")
    constraints, offsets = _check_waters(system, nb, waters, centre)
    old = waters[0].tolist()
    new = [] if grand else [system.addParticle(system.getParticleMass(i)) for i in old]
    for force in system.getForces():
        if isinstance(force, mm.CustomNonbondedForce):
            _ligand_lj(force, waters, old, new, grandfep)
    for i in old[:len(new)]:
        nb.addParticle(*nb.getParticleParameters(i))
    for (i, j), (a, b) in zip(combinations(old, 2), combinations(new, 2)):
        system.addConstraint(a, b, constraints[tuple(sorted((i, j)))])
        nb.addException(a, b, 0.0, 1.0, 0.0)
    # Constant for a swap. For insertion/deletion the live Context supplies both endpoint energies.
    nb.setUseDispersionCorrection(False)
    eps = f"(eps1+de1*{REST2_DS})*(eps2+de2*{REST2_DS})" if offsets.any() else "eps1*eps2"
    weights = _WATER_PAIR if grandfep else "shift=(1-ws)^2;" + _WEIGHT
    lj = mm.CustomNonbondedForce(f"4*ws*sqrt({eps})*x*(x-1);"
                                "x=s6/(r^6+0.5*shift*s6);s6=(0.5*(sig1+sig2))^6;" + weights)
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
    if grandfep and new:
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
    if grand and not grandfep:
        return system
    # A zero-energy reporter. Its derivative counts switching waters on the wrong side
    # without copying the whole configuration from the device at every integration step.
    region = mm.CustomBondForce("ws_monitor*abs(step(r-ws_radius)-abs(ws_in-aux))")
    region.addGlobalParameter("ws_monitor", 0)
    region.addGlobalParameter("ws_radius", 0)
    region.addGlobalParameter("ws_in", 0)
    region.addEnergyParameterDerivative("ws_monitor")
    region.addPerBondParameter("aux")
    region.addBond(centre, old[0], [0.0])
    if not grand:
        region.addBond(centre, new[0], [1.0])
    region.setUsesPeriodicBoundaryConditions(True)
    region.setForceGroup(_MONITOR_GROUP)
    system.addForce(region)
    return system


class WaterSwapMover:
    """An NPT water transfer kernel for a stock OpenMM Context. Units are nm, ps and kelvin.

    Supply oxygen-first triples of all interchangeable waters, with constraints already
    satisfied. Keep the physical System fixed after construction. The state parameters and
    current box are read from the live Context for each attempt. When continuing an NPT
    run, pass the original prepared box volume in ``reference_volume_nm3``.
    """

    def __init__(self, context, waters, centre_atom: int, temperature_K: float, seed: int, *,
                 radius_nm: float = 0.85, timestep_fs: float = 4.0, stages: int = 80,
                 steps_per_stage: int | None = None, reference_volume_nm3: float | None = None,
                 trial_source=None, grand=False, switching_timestep_fs: float | None = None,
                 grandfep: bool = False):
        # Only the private trial integrator changes. Scheduling is by live MD steps.
        timestep_fs = water_switch_step(timestep_fs, switching_timestep_fs)
        if steps_per_stage is None:
            steps_per_stage = 160 // int(timestep_fs)
        if grandfep and (stages, steps_per_stage, timestep_fs) != (80, 40, 4):
            raise ValueError("GrandFEP water switching requires 80 perturbations and 40 steps at 4 fs per stage")
        if (not isinstance(stages, int) or stages < 1 or not isinstance(steps_per_stage, int)
                or steps_per_stage < 2 or steps_per_stage % 2):
            raise ValueError("water swap needs perturbations and even positive propagation blocks")
        if not (0 < temperature_K < math.inf and 0 < radius_nm < math.inf):
            raise ValueError("water swap needs a positive finite temperature and radius")
        self.context = context
        self.waters = np.array(waters, copy=True)
        if not isinstance(centre_atom, (int, np.integer)):
            raise ValueError("water swap needs a site atom index")
        self.centre = int(centre_atom)
        self.temperature = temperature_K
        self.rng = np.random.default_rng(seed)
        self.stages = stages
        self.steps_per_stage = steps_per_stage
        self.radius = radius_nm
        box = context.getState().getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
        volume = float(np.linalg.det(box))
        self.volume = volume if reference_volume_nm3 is None else float(reference_volume_nm3)
        if not (0 < self.volume < math.inf):
            raise ValueError("water swap needs a positive finite reference volume")
        check_cell(box, self.radius * np.cbrt(volume / self.volume), 0.0)
        self.grand = grand
        self.grandfep = grandfep
        self.live_endpoints = trial_source is not None
        source = context.getSystem() if trial_source is None else trial_source
        self._system = _trial_system(source, self.waters, self.centre, grand=grand, grandfep=grandfep)
        if any(name.startswith("ws_") for name in context.getParameters()):
            raise ValueError("a water-swap parameter is already in use")
        self.mass = np.array([self._system.getParticleMass(i).value_in_unit(u.dalton)
                              for i in range(self._system.getNumParticles())])[:, None]
        if np.any(self.mass <= 0):
            raise ValueError("water swap requires positive masses")
        self.dt = 0.001 * timestep_fs
        if grandfep:
            self.md = monitored_middle(self.dt, self.temperature, self.rng.integers(1, 2**31), _MONITOR_GROUP)
        else:
            self.md = mm.VerletIntegrator(self.dt)
            self.md.setConstraintTolerance(1e-9)
        platform = context.getPlatform()
        inherit = {"DeviceIndex", "Precision", "Threads", "DeterministicForces", "OpenCLPlatformIndex"}
        props = {name: platform.getPropertyValue(context, name)
                 for name in platform.getPropertyNames() if name in inherit}
        self.trial = mm.Context(self._system, self.md, platform, props)

    def _switch(self, stage):
        if self.grandfep:
            for side, index in (("old", self.stages - stage), ("new", stage)):
                lj, q = SWAP_PATH[index]
                self.trial.setParameter(f"ws_{side}_lj", lj)
                self.trial.setParameter(f"ws_{side}_q", q)
            return
        for side, fraction in (("old", (self.stages - stage) / self.stages), ("new", stage / self.stages)):
            self.trial.setParameter(f"ws_{side}_lj", min(1.0, 2 * fraction))
            self.trial.setParameter(f"ws_{side}_q", max(0.0, 2 * fraction - 1.0))

    def _start(self, box, positions, radius, into_site, *, full_box=False):
        self.trial.setPeriodicBoxVectors(*box)
        self.into_site = into_site
        if self.grandfep:
            self.md.setGlobalVariableByName("path_count", 0)
            self.md.setGlobalVariableByName("path_crossed", 0)
            self.md.setGlobalVariableByName("path_watch", float(not full_box))
        if not self.grand or self.grandfep:
            self.trial.setParameter("ws_radius", radius)
            # The GC reporter has a single bond and expects the oxygen inside in either direction.
            self.trial.setParameter("ws_in", 0 if self.grand else float(into_site))
        params = self.trial.getParameters()
        for name, value in self.context.getParameters().items():
            if name in params:
                self.trial.setParameter(name, value)
        self._switch(0)
        self.trial.setPositions(positions)
        sigma = np.sqrt(KB_KJ_PER_MOL_K * self.temperature / self.mass)
        self.trial.setVelocities(self.rng.normal(size=positions.shape) * sigma)
        self.trial.applyVelocityConstraints(self.md.getConstraintTolerance())

    def _energy(self):
        # At block boundaries v has been brought to the time of x. Verlet's built-in kinetic
        # energy assumes staggered velocities, so compute K directly at these boundaries.
        state = self.trial.getState(getEnergy=not self.live_endpoints, getVelocities=True)
        v = state.getVelocities(asNumpy=True).value_in_unit(_VELOCITY)
        potential = 0 if self.live_endpoints else state.getPotentialEnergy().value_in_unit(_ENERGY)
        return potential + 0.5 * float(np.sum(self.mass * v**2))

    def _half_kick(self, sign):
        state = self.trial.getState(getForces=True, getVelocities=True)
        f = state.getForces(asNumpy=True).value_in_unit(_ENERGY / u.nanometer)
        v = state.getVelocities(asNumpy=True).value_in_unit(_VELOCITY)
        velocity = v + sign * 0.5 * self.dt * f / self.mass
        if not np.isfinite(velocity).all():
            return False
        self.trial.setVelocities(velocity)
        return True

    def _protocol_work(self):
        """Sum changes of U at fixed coordinates with half propagation blocks at the endpoints.

        For a different live Hamiltonian the work also contains Utrial(0) - Ulive(0)
        and Ulive(1) - Utrial(1). The caller adds the live difference once the physical
        final positions and, for insertion/deletion, the proposed ghost mask are known.
        """
        def energy():
            return self.trial.getState(getEnergy=True).getPotentialEnergy().value_in_unit(_ENERGY)

        steps = 0
        work = energy() if self.live_endpoints else 0.
        if not math.isfinite(work):
            raise ValueError("nonfinite initial NCMC Hamiltonian")
        try:
            for k in range(self.stages + 1):
                if k:
                    before = energy()
                    self._switch(k)
                    work += energy() - before
                    if not math.isfinite(work):
                        return steps, math.nan
                block = self.steps_per_stage // 2 if k in (0, self.stages) else self.steps_per_stage
                self.md.step(block)
                if self.md.getGlobalVariableByName("path_crossed"):
                    return int(self.md.getGlobalVariableByName("path_count")), None
                steps += block
            if self.live_endpoints:
                work -= energy()
            return steps, work
        except mm.OpenMMException as exc:
            if "coordinate is NaN" in str(exc):
                return steps, math.nan
            raise

    def _propagate(self):
        if self.grandfep:
            return self._protocol_work()
        before = self._energy()
        if not math.isfinite(before):
            raise ValueError("nonfinite initial water-swap Hamiltonian")
        steps = 0
        try:
            for k in range(self.stages + 1):
                self._switch(k)
                block = self.steps_per_stage // 2 if k in (0, self.stages) else self.steps_per_stage
                # Convert simultaneous velocities to the Verlet integrator's v(t-dt/2),
                # then back with the force of the *same* Hamiltonian before switching again.
                if not self._half_kick(-1):
                    return steps, math.nan
                for _ in range(1 if self.grand else block):
                    n = block if self.grand else 1
                    self.md.step(n)
                    steps += n
                    if self.grand:
                        continue
                    monitor = self.trial.getState(getParameterDerivatives=True, groups={_MONITOR_GROUP})
                    if monitor.getEnergyParameterDerivatives()["ws_monitor"]:
                        return steps, None
                if not self._half_kick(1):
                    return steps, math.nan
                self.trial.applyVelocityConstraints(self.md.getConstraintTolerance())
            return steps, self._energy() - before
        except mm.OpenMMException as exc:
            # OpenMM may first report a failed trial step on the next force or monitor read.
            # Leave the physical replica unchanged as for any other nonfinite proposal.
            if "coordinate is NaN" in str(exc):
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
        new = anchor + relative @ random_rotations(self.rng, 1)[0]
        coords = x[order]
        coords[slot] = x[chosen[0]] + relative
        self._start(box, np.vstack((coords, new)), radius, into_site)
        steps, work = self._propagate()
        if work is None:
            return WaterSwapResult(into_site, False, steps, "region crossing")
        if not math.isfinite(work):
            return WaterSwapResult(into_site, False, steps, "nonfinite work")
        y = self.trial.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
        if not np.isfinite(y).all():
            return WaterSwapResult(into_site, False, steps, "nonfinite work")
        # Use the same host-side geometry in the reverse selection, also at a boundary
        # where the device and the host may classify a water differently by rounding.
        d = image_within_half_a_cell(y[[slot[0], -3]] - y[self.centre], box)
        old_inside, new_inside = np.linalg.norm(d, axis=1) < radius
        if old_inside == into_site or new_inside != into_site:
            return WaterSwapResult(into_site, False, steps, "region crossing")
        y[slot] = y[-3:]
        y = y[order]
        if self.live_endpoints:
            # A proposal generated with stock forces can run alongside another live
            # backend. Its endpoint energies must be those of the actual replica.
            work += endpoint_difference(self.context, x, y)
            if not math.isfinite(work):
                return WaterSwapResult(into_site, False, steps, "nonfinite work")
        count = int(np.sum(self._inside(y, box, radius) == into_site))
        site = 4 * math.pi / 3 * radius**3
        target_v, source_v = (site, volume - site) if into_site else (volume - site, site)
        log_ratio = math.log(len(source) * target_v / (count * source_v)) - work / (KB_KJ_PER_MOL_K * self.temperature)
        if self.rng.random() >= math.exp(min(0.0, log_ratio)):
            return WaterSwapResult(into_site, False, steps, "Metropolis", work, log_ratio)
        try:
            self.context.setPositions(y)
            self.context.setVelocitiesToTemperature(self.temperature, int(self.rng.integers(1, 2**31)))
        except Exception:
            self.context.setPositions(state.getPositions())
            self.context.setVelocities(state.getVelocities())
            raise
        return WaterSwapResult(into_site, True, steps, "accepted", work, log_ratio)


def endpoint_difference(context, x, y, *, switch=None, proposed=None):
    """Evaluate both endpoints on the production backend and restore it before the decision."""
    before = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(_ENERGY)
    on = switch.on.copy() if switch else None
    try:
        if switch:
            switch.apply(proposed)
        context.setPositions(y)
        after = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(_ENERGY)
    finally:
        context.setPositions(x)
        if switch:
            switch.apply(on)
    return float(after - before)
