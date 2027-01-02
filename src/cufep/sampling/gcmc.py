"""Grand canonical Monte Carlo of water in a sphere around the ligand (``sampling.gcmc``).

Water exchanges slowly between a buried binding site and the bulk, and the water relocation moves
of :mod:`cufep.sampling.relocation_mc`, which keep the number of waters, changed nothing on the
A2A set (plan ``docs/plans/2026-11-24-gcmc-water.md``). Here the number of waters in a sphere around
the ligand changes: the sphere is in equilibrium with a reservoir of bulk water.

The method and its sources
--------------------------
- Ghost waters (grand: Samways, Bruce Macdonald and Essex, J. Chem. Inf. Model. 2020, 60, 4436;
  its ``utils.add_ghosts``: "This is to avoid changing the number of particles throughout a
  simulation. Instead, we can just switch between 'ghost' and 'real' waters"). The System keeps its
  particles. A water that is deleted stays as a ghost: a molecule without nonbonded interactions.
  An insertion puts a ghost at a place in the sphere and gives it its interactions.
- The acceptance (Ross et al., J. Chem. Theory Comput. 2017, 13, 6373, eq 1, 2 and 7; the same in
  grand's ``samplers.py``):

      P(insert) = min[1, exp(B) exp(-beta dE) / (N + 1)]
      P(delete) = min[1, N exp(-B) exp(-beta dE)]
      B = beta mu'_sol + ln(V_sphere / V°)

  mu'_sol is the excess chemical potential of water in bulk water ("the hydration free energy of
  the simulated water model"), V° the standard state volume of bulk water, N the number of waters
  that interact and have their oxygen in the sphere (grand: every water that is not a ghost,
  counted from the positions at every call, so that water which diffused in or out during the MD
  counts). Insertion or deletion with probability 1/2 each; the oxygen of an inserted water is put
  at a point drawn uniformly in the sphere, the molecule turned at random; the water to delete is
  drawn uniformly among the N. A deletion with N = 0 is an attempt that does nothing (grand).
- Constant volume (Ross 2017: "the volume must remain constant. This is so that the simulations
  correctly sample the grand canonical (muVT) ensemble"; grand stops with "GCMC must be used at
  constant volume" if the System has a barostat): the leg that makes these moves has no barostat.
- Batches of trials with an approximate potential (the scheme of Ross et al., J. Chem. Theory
  Comput. 2020, 16, 6061, as the white paper of loch, OpenBioSim, states it; the paper itself
  could not be obtained): a batch of trials is evaluated at once from one configuration, each is
  accepted or not by the rule above, the first accepted one is applied, the rest of the batch is
  thrown away, and the count of attempts goes on from the trial that was applied. The trials are
  evaluated with an approximate potential U' and the one that passed is tested again with the full
  potential U of the simulation, "min(1, exp[-beta((U(j) - U(i)) - (U'(j) - U'(i))])" (loch, after
  Gelb, J. Chem. Phys. 2003, 118, 7747); "If a candidate is found to fail the full potential
  correction criterion, the process continues to the next candidate from the batch". Each trial is
  then one Metropolis step with the full potential in two stages, and what U' is changes how many
  trials pass, not what is sampled.

cuFEP's own (the sources are silent or do it otherwise)
-------------------------------------------------------
- U' is the stand-in energy of :mod:`cufep.sampling.relocation_mc` (Lennard-Jones and
  reaction-field Coulomb within the cutoff, the ligand in its alchemical state, on the GPU of the
  Context), U the potential energy of the Context in the state the replica is simulated in.
- The ghosts are waters of the prepared system: those whose oxygen is farthest from the ligand
  (grand adds molecules; here the prepared system stays as it is, and the box settles without
  them in the pre-equilibration, which runs with a barostat).
- A water with a virtual site (a 4-site model) is switched and placed as one body with it (grand
  takes TIP3P only).
- An inserted water keeps the velocity of its centre of mass that it had as a ghost (a ghost is
  integrated and thermostatted like every other molecule), and its velocities relative to it are
  turned with the molecule (:func:`cufep.sampling.relocation_mc.turn_velocities`, as the water
  relocation moves do). grand's sampler sets positions only; a rigid water whose sites are turned
  and whose velocities are not has velocities along its bonds.
- The sphere is that of the water relocation moves: centred on the geometric centre of the heavy
  atoms of the ligand, radius half the largest distance between two of them in the prepared pose
  plus ``radius_margin_nm``.
- With no ghost left the calculation stops with the reason, as grand does.
- In a leg of a relative calculation (the hybrid System of :mod:`cufep.rbfe.hybrid`) a water is switched
  in the NonbondedForce and in the force of the Lennard-Jones of the hybrid ligand with its environment
  (both of its epsilons, those of A and of B); the sphere is centred on the heavy atoms of the hybrid
  ligand, those of A and of B alike, so that it is one whichever way the edge is run. The stand-in gives
  each atom of the hybrid ligand the charge and Lennard-Jones it has at the lambda of the state (the
  lambda functions of :func:`cufep.rbfe.states.lambda_functions`), with the stand-in's soft-core of a
  unique atom; REST2 is left out of it, as in the absolute calculation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cufep.alchemy.lrc import nearest_image
from cufep.sampling.relocation_mc import (
    KB_KJ_PER_MOL_K,
    RelocationError,
    StandIn,
    check_cell,
    gpu_stand_in,
    image_within_half_a_cell,
    random_rotations,
    relocation_spec,
    turn_velocities,
)

#: what a move reports, in this order in the samples of a leg (``gcmc``): trials of an insertion,
#: insertions made, trials of a deletion, deletions made, waters in the sphere after the move
COUNTS = ("insertions_attempted", "insertions_accepted", "deletions_attempted", "deletions_accepted",
          "waters_in_the_sphere")


#: what the samples of a leg record of how the mover treats an inserted water (:func:`cufep.workflow.gcmc_record`).
#: Samples of a mover of another rule are another sampling procedure and are not continued by this one: versions
#: before 2026-11-28 left the velocities of an inserted water as they were, and their samples, which record no such
#: rule, can be analysed as they are and are not extended (second review of PR #21: 5 ns of the earlier rule
#: extended to 10 ns went into one estimate). A change of how the mover samples changes this value.
INSERTED_WATER_VELOCITIES = "turned with it"


class GcmcError(RelocationError):
    """The moves cannot be made in this system as they are asked for."""


@dataclass
class GcmcSpec:
    """What a mover needs of a leg (picklable; made by the workflow from the prepared system).

    The fields the stand-in energy reads have the names of
    :class:`cufep.sampling.relocation_mc.RelocationSpec`; ``charge``, ``sigma`` and ``epsilon`` are
    those of the system with every water interacting."""

    waters: np.ndarray            # (number of waters, sites per water) atom indices, the oxygen first
    ligand: np.ndarray
    ligand_heavy: np.ndarray
    radius_nm: float
    charge: np.ndarray            # per atom (e)
    sigma: np.ndarray             # nm
    epsilon: np.ndarray           # kJ/mol
    mass: np.ndarray              # amu (0 for a virtual site)
    cutoff_nm: float
    softcore_alpha: float
    softcore_b: int
    temperature_K: float
    interval_ps: float
    attempts: int                 # trials of one move
    batch_size: int               # trials evaluated at once
    excess_chemical_potential_kj_per_mol: float
    standard_volume_nm3: float
    ghosts: np.ndarray            # the waters (rows of ``waters``) that are ghosts at the start
    #: a hybrid ligand (a leg of a relative calculation): per atom of ``ligand``, its charge, sigma and epsilon
    #: in A and in B and what it is (``kind``: 0 mapped, 1 unique to A, 2 unique to B); None otherwise
    hybrid: dict | None = None
    ncmc: dict | None = None
    centre: int | None = None  # common ligand atom in a GrandFEP site

    @property
    def adams(self) -> float:
        """B = beta mu'_sol + ln(V_sphere / V°)."""
        volume = 4.0 / 3.0 * np.pi * float(self.radius_nm) ** 3
        return (float(self.excess_chemical_potential_kj_per_mol) / (KB_KJ_PER_MOL_K * float(self.temperature_K))
                + float(np.log(volume / float(self.standard_volume_nm3))))

    def initial_on(self) -> np.ndarray:
        """Which waters interact at the start (per water)."""
        on = np.ones(len(self.waters), dtype=bool)
        on[np.asarray(self.ghosts, dtype=np.int64)] = False
        return on


def farthest_waters(waters: np.ndarray, positions: np.ndarray, box: np.ndarray, ligand_heavy: np.ndarray,
                    n: int) -> np.ndarray:
    """The ``n`` waters whose oxygen is farthest from the geometric centre of the heavy atoms of the
    ligand (nearest image), in ascending order of their number: the ghosts of the start."""
    x, box = np.asarray(positions, dtype=float), np.asarray(box, dtype=float)
    heavy = x[np.asarray(ligand_heavy)]
    centre = heavy[0] + nearest_image(heavy - heavy[0], box).mean(axis=0)
    distance = np.linalg.norm(nearest_image(x[np.asarray(waters)[:, 0]] - centre, box), axis=1)
    if int(n) > len(distance):
        raise GcmcError(f"{int(n)} ghost waters are asked for and the system has {len(distance)} waters")
    order = np.lexsort((np.arange(len(distance)), -distance))        # farthest first, ties by number
    return np.sort(order[:int(n)])


def hybrid_lj_force(system):
    """The force of the Lennard-Jones of a hybrid ligand with its environment (:mod:`cufep.rbfe.hybrid`) and the
    columns of the two epsilons of a particle in it, or (None, ()) in a System that has none."""
    import openmm as mm

    from cufep.rbfe.hybrid import HYBRID_LJ_FORCE_NAME

    for f in system.getForces():
        if isinstance(f, mm.CustomNonbondedForce) and f.getName() == HYBRID_LJ_FORCE_NAME:
            names = [f.getPerParticleParameterName(k) for k in range(f.getNumPerParticleParameters())]
            return f, (names.index("epsilonA"), names.index("epsilonB"))
    return None, ()


def _set_hybrid_epsilon(force, columns, i: int, epsilon: float) -> None:
    values = list(force.getParticleParameters(i))
    for column in columns:
        values[column] = float(epsilon)
    force.setParticleParameters(i, values)


def ghosts_off(system, atoms) -> None:
    """Take the nonbonded interactions of ``atoms`` out of ``system`` (changed in place): charge 0
    and epsilon 0 in its NonbondedForce, and epsilon 0 in the Lennard-Jones of a hybrid ligand with its
    environment where the System has one. For the System of a leg with the moves before anything
    is made of it, so that its plain MD, its alchemical System and its tail correction all have
    the ghosts of the start."""
    import openmm as mm

    force = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    hybrid, columns = hybrid_lj_force(system)
    for i in (int(a) for a in atoms):
        charge, sigma, epsilon = force.getParticleParameters(i)
        force.setParticleParameters(i, charge * 0.0, sigma, epsilon * 0.0)
        if hybrid is not None:
            _set_hybrid_epsilon(hybrid, columns, i, 0.0)


def every_water_on(system, spec: GcmcSpec) -> None:
    """Give every water of ``system`` (changed in place) the nonbonded parameters it has when it
    interacts: the reverse of :func:`ghosts_off`, for what is made of the system with all its waters
    (the tail correction, which leaves out the ghosts of each configuration itself)."""
    import openmm as mm

    from cufep.alchemy.factory import SOFTCORE_FORCE_NAME

    force = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
    hybrid, columns = hybrid_lj_force(system)
    soft = next((f for f in system.getForces() if f.getName() == SOFTCORE_FORCE_NAME), None)
    if soft is not None:
        names = [soft.getPerParticleParameterName(k) for k in range(soft.getNumPerParticleParameters())]
        column = names.index("epsilon")
    for i in (int(a) for a in np.asarray(spec.waters).reshape(-1)):
        force.setParticleParameters(i, float(spec.charge[i]), float(spec.sigma[i]), float(spec.epsilon[i]))
        if soft is not None:
            _set_hybrid_epsilon(soft, (column,), i, float(spec.epsilon[i]))
        if hybrid is not None:
            _set_hybrid_epsilon(hybrid, columns, i, float(spec.epsilon[i]))


def hybrid_parameters(hybrid, ligand: np.ndarray) -> dict:
    """What the stand-in needs of a hybrid ligand (:attr:`GcmcSpec.hybrid`), from the HybridSystem of
    :mod:`cufep.rbfe.hybrid`: per atom of ``ligand`` (the atoms of the hybrid ligand, in order) its charge,
    sigma and epsilon in A and in B (a unique atom has charge and epsilon 0 at the other end) and its kind."""
    core, old = set(hybrid.core), set(hybrid.unique_old)
    out = {key: np.zeros(len(ligand)) for key in ("charge_a", "sigma_a", "epsilon_a", "charge_b", "sigma_b",
                                                  "epsilon_b")}
    out["kind"] = np.zeros(len(ligand), dtype=np.int64)
    for k, h in enumerate(int(i) for i in ligand):
        a, b = hybrid.parameters_a.get(h), hybrid.parameters_b.get(h)
        out["kind"][k] = 0 if h in core else 1 if h in old else 2
        here = a if a is not None else b
        for end, values in (("a", a), ("b", b)):
            charge, sigma, epsilon = values if values is not None else (0.0, here[1], 0.0)
            out[f"charge_{end}"][k], out[f"sigma_{end}"][k], out[f"epsilon_{end}"][k] = charge, sigma, epsilon
    return out


def hybrid_ligand_parameters(spec: GcmcSpec, x: float, *, three_stage: bool = False) -> tuple:
    """(charge, sigma, epsilon, soft-core term, factor of the Lennard-Jones) of every atom of the hybrid ligand at
    lambda ``x``, for the stand-in: the charges and Lennard-Jones of the hybrid topology at that lambda (mapped
    atoms interpolated, a unique atom of A losing its charge, then its Lennard-Jones, one of B gaining its
    Lennard-Jones, then its charge), with the stand-in's soft-core on a unique atom."""
    from cufep.rbfe.hybrid import (
        LAMBDA_ELECTROSTATICS_CORE,
        LAMBDA_ELECTROSTATICS_DELETE,
        LAMBDA_ELECTROSTATICS_INSERT,
        LAMBDA_STERICS_CORE,
        LAMBDA_STERICS_DELETE,
        LAMBDA_STERICS_INSERT,
    )
    from cufep.rbfe.states import lambda_functions

    h, lf = spec.hybrid, lambda_functions(float(x), three_stage=three_stage)
    kind = np.asarray(h["kind"])
    core, old = kind == 0, kind == 1                         # the others (2) are unique to B
    qa, qb = np.asarray(h["charge_a"], dtype=float), np.asarray(h["charge_b"], dtype=float)
    sa, sb = np.asarray(h["sigma_a"], dtype=float), np.asarray(h["sigma_b"], dtype=float)
    ea, eb = np.asarray(h["epsilon_a"], dtype=float), np.asarray(h["epsilon_b"], dtype=float)
    lc, le = lf[LAMBDA_STERICS_CORE], lf[LAMBDA_ELECTROSTATICS_CORE]
    charge = np.where(core, qa + (qb - qa) * le, np.where(old, qa * (1.0 - lf[LAMBDA_ELECTROSTATICS_DELETE]),
                                                          qb * lf[LAMBDA_ELECTROSTATICS_INSERT]))
    sigma = np.where(core, (1.0 - lc) * sa + lc * sb, np.where(old, sa, sb))
    epsilon = np.where(core, (1.0 - lc) * ea + lc * eb, np.where(old, ea, eb))
    scale = np.where(core, 1.0, np.where(old, 1.0 - lf[LAMBDA_STERICS_DELETE], lf[LAMBDA_STERICS_INSERT]))
    soft = np.where(core, 0.0, float(spec.softcore_alpha) * (1.0 - scale) ** int(spec.softcore_b))
    return charge, sigma, epsilon, soft, scale


def gcmc_spec(system, topology, positions: np.ndarray, box: np.ndarray, ligand, cutoff_nm: float,
              softcore_alpha: float, softcore_b: int, temperature_K: float, interval_ps: float, attempts: int,
              batch_size: int, radius_margin_nm: float, excess_chemical_potential_kcal_per_mol: float,
              standard_volume_nm3: float, ghost_waters: int | None, *,
              ncmc_radius_nm: float | None = None, excluded_waters=()) -> GcmcSpec:
    """What a mover needs, from the ``system`` of a leg with every water interacting, its
    ``topology`` and the pose that was prepared. The waters and the sphere are found as for the
    water relocation moves (:func:`cufep.sampling.relocation_mc.relocation_spec`, with its
    conditions). ``ghost_waters`` None: as many as the sphere would hold if it were all bulk water
    (its volume by the standard volume, rounded up; cuFEP's own: the sources give examples of 10 to
    50 and no rule). Raises GcmcError where the moves cannot be made."""
    try:
        base = relocation_spec(system, topology, positions, box, ligand, cutoff_nm, softcore_alpha, softcore_b,
                               temperature_K, 1, None, interval_ps, radius_margin_nm, fixed_radius_nm=ncmc_radius_nm,
                               excluded_waters=excluded_waters)
    except GcmcError:
        raise
    except RelocationError as exc:
        raise GcmcError(str(exc)) from exc
    if int(attempts) < 1 or int(batch_size) < 1:
        raise GcmcError("attempts and batch_size are at least 1")
    if not float(standard_volume_nm3) > 0.0:
        raise GcmcError("the standard volume is a positive number")
    if ncmc_radius_nm is not None:
        # All waters are real in restrained NPT. Each window supplies a mask after box reduction.
        ghosts = np.empty(0, dtype=np.int64)
    else:
        if ghost_waters is None:
            ghost_waters = int(np.ceil(4.0 / 3.0 * np.pi * base.radius_nm ** 3 / float(standard_volume_nm3)))
        if int(ghost_waters) < 1:
            raise GcmcError("at least one ghost water is needed")
        ghosts = farthest_waters(base.waters, positions, box, base.ligand_heavy, int(ghost_waters))
        x, cell = np.asarray(positions, dtype=float), np.asarray(box, dtype=float)
        inside = np.linalg.norm(nearest_image(x[base.waters[ghosts, 0]] - _centre(x, cell, base.ligand_heavy),
                                              cell), axis=1) < base.radius_nm
        if inside.any():
            raise GcmcError(f"{int(ghost_waters)} ghost waters would take waters of the sphere itself")
    return GcmcSpec(waters=base.waters, ligand=base.ligand, ligand_heavy=base.ligand_heavy,
                    radius_nm=base.radius_nm,
                    charge=base.charge, sigma=base.sigma, epsilon=base.epsilon, mass=base.mass,
                    cutoff_nm=base.cutoff_nm, softcore_alpha=base.softcore_alpha, softcore_b=base.softcore_b,
                    temperature_K=base.temperature_K, interval_ps=float(interval_ps), attempts=int(attempts),
                    batch_size=int(batch_size),
                    excess_chemical_potential_kj_per_mol=4.184 * float(excess_chemical_potential_kcal_per_mol),
                    standard_volume_nm3=float(standard_volume_nm3), ghosts=ghosts)


def _centre(x: np.ndarray, box: np.ndarray, ligand_heavy: np.ndarray) -> np.ndarray:
    heavy = x[np.asarray(ligand_heavy)]
    return heavy[0] + nearest_image(heavy - heavy[0], box).mean(axis=0)


class WaterSwitch:
    """Switches waters off and on in a live Context: for every site of the water, charge and
    epsilon in the force that holds the nonbonded parameters of all atoms (the stock
    NonbondedForce, or the cuPotential plugin's force that took its place) and epsilon in the
    soft-core force of the ligand, if the System has one; then ``updateParametersInContext``.

    A Context that was switched so gives the energies and forces of a System built so, on both
    backends (``spikes/m33_ghost_waters_on_the_backends.py``, the tests). ``on`` is what the
    Context has when this object is made: the System it was made of."""

    def __init__(self, context, spec: GcmcSpec, on: np.ndarray | None = None) -> None:
        import openmm as mm

        from cufep.alchemy.factory import SOFTCORE_FORCE_NAME

        self.context, self.waters = context, np.asarray(spec.waters, dtype=np.int64)
        system = context.getSystem()
        forces = [system.getForce(i) for i in range(system.getNumForces())]
        found = [f for f in forces if type(f).__name__ == "NonbondedForce"]
        if len(found) != 1:
            raise GcmcError(f"the System has {len(found)} forces with the nonbonded parameters of the atoms, not one")
        self.nonbonded = found[0]
        soft = [f for f in forces if isinstance(f, mm.CustomNonbondedForce) and f.getName() == SOFTCORE_FORCE_NAME]
        self.softcore = soft[0] if soft else None
        # the Lennard-Jones of a hybrid ligand with its environment (a leg of a relative calculation)
        self.hybrid, self.hybrid_columns = hybrid_lj_force(system)
        self.water_count = None
        from cufep.alchemy.charge import WATER_COUNT

        self.charge_count = WATER_COUNT if WATER_COUNT in context.getParameters() else None
        if self.hybrid is not None:
            from cufep.rbfe.dispersion import ACTIVE_WATERS

            if ACTIVE_WATERS in context.getParameters():
                self.water_count = ACTIVE_WATERS
        self.switching_lj = next((f for f in forces if f.getName() == "cufep_switching_water_lj"), None)
        self.charge, self.sigma, self.epsilon = (np.asarray(v, dtype=float) for v in
                                                 (spec.charge, spec.sigma, spec.epsilon))
        self.soft_epsilon = None
        if self.softcore is not None:
            names = [self.softcore.getPerParticleParameterName(k)
                     for k in range(self.softcore.getNumPerParticleParameters())]
            self.soft_epsilon = names.index("epsilon")
        self.on = spec.initial_on() if on is None else np.array(on, dtype=bool)

    def apply(self, on: np.ndarray) -> int:
        """Make the Context have the waters ``on`` (per water) and no other; returns how many were
        switched."""
        on = np.asarray(on, dtype=bool)
        changed = np.flatnonzero(on != self.on)
        if not len(changed):
            return 0
        for water in changed:
            keep = 1.0 if on[water] else 0.0
            for i in (int(a) for a in self.waters[water]):
                self.nonbonded.setParticleParameters(i, keep * self.charge[i], self.sigma[i], keep * self.epsilon[i])
                if self.softcore is not None:
                    values = list(self.softcore.getParticleParameters(i))
                    values[self.soft_epsilon] = keep * self.epsilon[i]
                    self.softcore.setParticleParameters(i, values)
                if self.hybrid is not None:
                    _set_hybrid_epsilon(self.hybrid, self.hybrid_columns, i, keep * self.epsilon[i])
                if self.switching_lj is not None:
                    _set_hybrid_epsilon(self.switching_lj, (1,), i, keep * self.epsilon[i])
        self.nonbonded.updateParametersInContext(self.context)
        if self.softcore is not None:
            self.softcore.updateParametersInContext(self.context)
        if self.hybrid is not None:
            self.hybrid.updateParametersInContext(self.context)
        if self.water_count is not None:
            self.context.setParameter(self.water_count, int(on.sum()))
        if self.charge_count is not None:
            self.context.setParameter(self.charge_count, int(on.sum()))
        if self.switching_lj is not None:
            self.switching_lj.updateParametersInContext(self.context)
        self.on = on.copy()
        return len(changed)


class WatersThatInteract:
    """Which waters interact in a Context that runs configurations of a leg with grand canonical moves of water and
    makes no move itself (the Context of a leg that walks through its lambda windows while workers run them): the
    ``on``/``set_on`` of :class:`GcmcMover`, without its moves and without anything on the GPU. A configuration
    loaded there is run with its own waters, and what the walk leaves says which they are."""

    def __init__(self, spec: GcmcSpec, context) -> None:
        self.spec = spec
        self.switch = WaterSwitch(context, spec)
        self._on = spec.initial_on()

    @property
    def on(self) -> np.ndarray:
        return self._on.copy()

    def set_on(self, on: np.ndarray) -> None:
        on = np.asarray(on, dtype=bool)
        if on.shape != self._on.shape:
            raise GcmcError("the list of the waters that interact does not fit this system")
        self.switch.apply(on)
        self._on = on.copy()


class GcmcMover:
    """Makes the moves in one OpenMM Context (the module's docstring). The Context is one whose
    System has the ghosts of the start switched off (:func:`ghosts_off`); which waters interact in
    it at any time is ``on`` (per water), which a worker that loads another replica sets with
    :meth:`set_on`."""

    def __init__(self, spec: GcmcSpec, context, seed: int) -> None:
        self.spec, self.context = spec, context
        self.rng = np.random.default_rng(int(seed))
        self.beta = 1.0 / (KB_KJ_PER_MOL_K * float(spec.temperature_K))
        self.waters = np.asarray(spec.waters, dtype=np.int64)
        self.b = spec.adams
        self.switch = None if context is None else WaterSwitch(context, spec)
        self._on = spec.initial_on()
        self.gpu = gpu_stand_in(spec, context)
        self.engine = "the GPU of the Context" if self.gpu is not None else "the processor"

    # -- which waters interact ---------------------------------------------------------------------
    @property
    def on(self) -> np.ndarray:
        return self._on.copy()

    def set_on(self, on: np.ndarray) -> None:
        on = np.asarray(on, dtype=bool)
        if on.shape != self._on.shape:
            raise GcmcError("the list of the waters that interact does not fit this system")
        if self.switch is not None:
            self.switch.apply(on)
        self._on = on.copy()

    # -- the configuration -------------------------------------------------------------------------
    def centre(self, x: np.ndarray, box: np.ndarray) -> np.ndarray:
        if self.spec.centre is not None:
            return x[self.spec.centre]
        return _centre(x, box, self.spec.ligand_heavy)

    def in_sphere(self, x: np.ndarray, box: np.ndarray, on: np.ndarray | None = None) -> np.ndarray:
        """The waters that interact and have their oxygen in the sphere (their numbers)."""
        on = self._on if on is None else on
        distance = np.linalg.norm(image_within_half_a_cell(x[self.waters[:, 0]] - self.centre(x, box), box), axis=1)
        return np.flatnonzero(on & (distance < float(self.spec.radius_nm)))

    def _potential(self) -> float:
        import openmm.unit as u

        return float(self.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))

    def _stand_in(self, x: np.ndarray, box: np.ndarray, state, on: np.ndarray):
        active = np.ones(len(self.spec.charge), dtype=bool)
        active[self.waters[~on].reshape(-1)] = False
        if self.spec.hybrid is not None:                        # a state of a hybrid ligand: lambda_hybrid
            ligand = hybrid_ligand_parameters(self.spec, state.lambda_hybrid, three_stage=state.three_stage)
            if self.gpu is not None:
                lam = float(state.lambda_hybrid)
                key = ("three_stage", lam) if state.three_stage else round(lam, 12)
                return self.gpu.load(x, box, 1.0, 1.0, active=active, ligand=ligand, state_key=key)
            return StandIn(self.spec, x, box, 1.0, 1.0, active=active, ligand=ligand)
        if self.gpu is not None:
            return self.gpu.load(x, box, state.lambda_electrostatics, state.lambda_sterics, active=active)
        return StandIn(self.spec, x, box, state.lambda_electrostatics, state.lambda_sterics, active=active)

    # -- one batch of trials -------------------------------------------------------------------------
    def configuration(self, x: np.ndarray, box: np.ndarray, state, on: np.ndarray) -> dict:
        """What every batch of trials from one configuration needs, made once for all of them: the
        stand-in energy of the configuration with the waters ``on``, the centre of the sphere, the
        waters in it (``inside``) with the stand-in energy each has with everything else
        (``u_water``: what a deletion takes away), and the ghosts."""
        inside = self.in_sphere(x, box, on)
        energy = self._stand_in(x, box, state, on)
        return {"x": x, "on": on, "energy": energy, "centre": self.centre(x, box), "inside": inside,
                "u_water": energy.water_energies(inside, self.spec.cutoff_nm) if len(inside) else np.zeros(0),
                "ghosts": np.flatnonzero(~on)}

    def trials(self, configuration: dict, k: int) -> dict:
        """``k`` trials from a configuration (:meth:`configuration`), each with the logarithm of its
        acceptance by the stand-in energy: ``insert`` (per trial), ``log_p``, ``u`` (the change of
        the stand-in energy, kJ/mol), ``ghost`` (the water an insertion switches on), ``poses`` (of
        its sites, per insertion) and ``rotations`` (the matrix each pose turns the molecule with),
        ``delete`` (the water of each deletion; -1 where the sphere is empty) and ``uniform`` (the
        number each is accepted by)."""
        spec, rng = self.spec, self.rng
        x, inside = configuration["x"], configuration["inside"]
        n = len(inside)
        insert = rng.integers(2, size=k) == 1
        n_in = int(insert.sum())
        out = {"insert": insert, "log_p": np.full(k, -np.inf), "u": np.zeros(k), "n": n, "ghost": -1,
               "poses": np.zeros((0, self.waters.shape[1], 3)), "rotations": np.zeros((0, 3, 3)),
               "delete": np.full(k, -1, dtype=np.int64)}
        if n_in:
            ghosts = configuration["ghosts"]
            if not len(ghosts):
                raise GcmcError(
                    "no ghost water is left, so no water can be inserted: the calculation needs more of them "
                    "(sampling.gcmc.ghost_waters)")
            ghost = int(rng.choice(ghosts))
            atoms = self.waters[ghost]
            local = x[atoms] - x[atoms[0]]                      # the molecule as it is, about its oxygen
            direction = rng.normal(size=(n_in, 3))
            direction /= np.linalg.norm(direction, axis=1, keepdims=True)
            points = configuration["centre"] + direction * (
                float(spec.radius_nm) * rng.random(n_in) ** (1.0 / 3.0))[:, None]
            rotations = random_rotations(rng, n_in)
            poses = points[:, None, :] + np.einsum("kij,sj->ksi", rotations, local)
            u_in = configuration["energy"].pose_energies(poses, ghost, spec.cutoff_nm)
            out["ghost"], out["poses"], out["rotations"] = ghost, poses, rotations
            out["u"][insert] = u_in
            out["log_p"][insert] = self.b - np.log(n + 1.0) - self.beta * u_in
        n_out = k - n_in
        if n_out and n:
            pick = rng.integers(n, size=n_out)
            u_water = configuration["u_water"]
            out["delete"][~insert] = inside[pick]
            out["u"][~insert] = -u_water[pick]
            out["log_p"][~insert] = np.log(float(n)) - self.b + self.beta * u_water[pick]
        out["uniform"] = rng.random(k)
        return out

    def attempt(self, state) -> dict:
        """One move on the configuration of the Context, in the alchemical state ``state`` (which
        the Context is set to): ``spec.attempts`` trials in batches. Returns the counts
        (:data:`COUNTS`). The Context and :attr:`on` are changed by every trial that is accepted.

        The batches of a move are made from the same configuration until a trial is accepted, so
        what does not depend on the trials (:meth:`configuration`) is made once and again only
        after an accepted trial."""
        import openmm.unit as u

        spec = self.spec
        st = self.context.getState(getPositions=True)
        x = np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer), dtype=float)
        box = np.asarray(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer), dtype=float)
        counts = dict.fromkeys(COUNTS, 0)
        if not (np.isfinite(x).all() and np.isfinite(box).all()):
            return counts                                       # a simulation that failed: the run says so
        check_cell(box, float(spec.radius_nm), float(spec.cutoff_nm))
        on, energy_x, done, configuration = self._on.copy(), None, 0, None
        # a trial that passes the first test is put into the Context for the second one. If it is not
        # accepted the Context is not put back at once: the next such trial replaces it, and the end of the
        # move leaves the Context with the waters and positions of the configuration that was reached
        displaced = False
        try:
            while done < int(spec.attempts):
                k = min(int(spec.batch_size), int(spec.attempts) - done)
                if configuration is None:
                    configuration = self.configuration(x, box, state, on)
                batch = self.trials(configuration, k)
                passed = np.flatnonzero(np.log(batch["uniform"]) < batch["log_p"])
                used, insertion = k, 0
                for j in passed:
                    if energy_x is None:
                        energy_x = self._potential()
                    new_on, y = on.copy(), x
                    which = int(batch["insert"][:j].sum())          # the number of this trial among the insertions
                    if batch["insert"][j]:
                        new_on[batch["ghost"]] = True
                        y = x.copy()
                        y[self.waters[batch["ghost"]]] = batch["poses"][which]
                        self.context.setPositions(y)
                        displaced = True
                    else:
                        new_on[batch["delete"][j]] = False
                    self.switch.apply(new_on)
                    energy_y = self._potential()
                    log_r = -self.beta * ((energy_y - energy_x) - batch["u"][j])
                    if np.isfinite(log_r) and np.log(self.rng.random()) < log_r:
                        if batch["insert"][j]:
                            # the inserted water was turned: its velocities turn with it
                            turn_velocities(self.context, self.waters[batch["ghost"]], spec.mass,
                                            batch["rotations"][which])
                        displaced = displaced and not batch["insert"][j]
                        on, x, energy_x, configuration = new_on, y, energy_y, None
                        self._on = on.copy()
                        used, insertion = int(j) + 1, 1 if batch["insert"][j] else -1
                        break
                tried = batch["insert"][:used]
                counts["insertions_attempted"] += int(tried.sum())
                counts["deletions_attempted"] += int(used - tried.sum())
                counts["insertions_accepted"] += int(insertion == 1)
                counts["deletions_accepted"] += int(insertion == -1)
                done += used
        finally:
            self.switch.apply(on)
            if displaced:
                self.context.setPositions(x)
        counts["waters_in_the_sphere"] = len(self.in_sphere(x, box, on))
        return counts
