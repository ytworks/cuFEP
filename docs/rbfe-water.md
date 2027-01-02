# Water-Swap and GCNCMC in a relative calculation

Choose the water protocol for the **complex leg** in the [RBFE configuration](rbfe.md).
The solvent leg uses ordinary NPT dynamics in all four cases. The choice of water
protocol is independent of [window placement](rbfe-windows.md), the ligand λ path
and the REST2 schedule.

| Complex leg | Minimal YAML | Cell during replica exchange |
| --- | --- | --- |
| Instantaneous GCMC (default) | Omit both water settings | Fixed at the end of pre-equilibration |
| Ordinary MD | `sampling: {gcmc: {enabled: false}}` | NPT |
| Water-Swap | `sampling: {water_swap: {enabled: true}}` | NPT, including during each trial |
| GCNCMC | `sampling: {gcmc: {ncmc: {}}}` | Fixed after restrained NPT in every window |

Water-Swap transfers an existing water between the binding site and the rest
of the cell. GCNCMC changes the number of interacting waters by insertion or
deletion at fixed chemical potential and volume. Both use nonequilibrium
candidate Monte Carlo (NCMC) to switch the interactions of the selected water.

The methods follow [Hui and de Groot, §§2.1, 2.2 and 2.5][paper]. For the
propagation length and the test for crossing the site boundary, cuFEP follows
the [public GrandFEP code at 5e94f82][grandfep].

## Configuration

Use one of these fragments in an RBFE input. Both examples set the same
sampling times so that an HREX iteration lasts one exchange or water slot.
The timing values illustrate a valid equilibration boundary.

### Water-Swap

```yaml
sampling:
  exchange: hrex
  time_per_iteration_ps: 0.8
  equilibration_ns: 0.6144
  production_ns: 5.0
  gcmc: {enabled: false}
  water_swap:
    enabled: true
    radius_nm: 0.85
    ligand_atom: null
```

Enabling Water-Swap disables the default GCMC when the input omits
`sampling.gcmc`. Explicitly enabling both is an error.

### GCNCMC

```yaml
sampling:
  exchange: hrex
  time_per_iteration_ps: 0.8
  equilibration_ns: 0.6144
  production_ns: 5.0
  gcmc:
    enabled: true
    ncmc:
      radius_nm: 0.85
      ligand_atom: null
```

An empty `ncmc: {}` or `ncmc: {enabled: true}` selects these same site defaults.
`ncmc: {enabled: false}` alone is equivalent to omitting `ncmc`. It leaves
instantaneous GCMC and its attempt count, batch size and interval intact.
GCNCMC uses one trial per scheduled move with no preliminary energy screen.
Omit the instantaneous GCMC batch settings. The resolved values are
`attempts: 1`, `batch_size: 1`, `interval_ps: 25.6` and `ghost_waters: auto`.
The sphere radius belongs under `ncmc`. Leave `radius_margin_nm` at its default.

For TIP3P, the [automatic bulk water values](configuration.md) are
−6.09 kcal/mol for the excess chemical potential and 0.030345 nm³ for the
standard volume per molecule. Both instantaneous GCMC and GCNCMC in RBFE
require 298.15 K, 1 bar, a 0.9 nm real-space cutoff and 0.15 M ionic strength
when either value is automatic. For other conditions, supply both
`sampling.gcmc.excess_chemical_potential_kcal_per_mol` and
`sampling.gcmc.standard_volume_nm3` for those conditions.

### Requirements and site selection

Both switching protocols require rigid TIP3P (`forcefield.water: amber14/tip3p.xml`),
`dynamics.timestep_fs: 4`, `dynamics.constraints: hbonds`, hydrogen mass
repartitioning (`dynamics.hmr_mass_amu > 1.01`), HREX and GaMD off. A fallback
to 2 fs during complex pre-equilibration stops the leg before window preparation.
REST2 is supported.

The site follows one ligand heavy atom present at both endpoints. Set
`ligand_atom` to its zero-based index in ligand A. With `null`, cuFEP uses
the mapped heavy atom nearest the geometric centre of A's heavy atoms in
the prepared pose, accounting for periodic images and breaking ties by atom
index. This automatic choice is specific to cuFEP. GrandFEP accepts a
[reference atom supplied by the user][reference]. The resolved centre in
the output uses the atom numbering of the hybrid system.

## Window preparation

1. All waters interact during pre-equilibration and window placement.
   Each final λ window then runs **200 ps of restrained NPT**. The protein
   and ligand heavy atoms have harmonic restraints of 1,000 kJ mol⁻¹ nm⁻²
   to that window's own starting coordinates. As in [GrandFEP][reference],
   this temporary system omits the centre-of-mass motion remover. cuFEP
   limits the restraints to protein and ligand heavy atoms, leaving lipids
   and ions free. The restraints come off before HREX.
2. For **Water-Swap**, each replica retains its window's coordinates, velocities and
   cell and continues under NPT. An isotropic barostat is used in solution. In a membrane
   the two in-plane lengths scale together and the height varies independently.
3. For **GCNCMC**, cuFEP uses a single cell equal to 0.996 times the mean final box
   vectors across windows. This preserves separate in-plane and perpendicular
   dimensions in a membrane. Window *i* starts with
   `round((V_i − V_common) / V_standard)` ghosts, waters whose nonbonded
   interactions are switched off. Each window must have at least one active
   water and one ghost. cuFEP draws the ghosts uniformly **without replacement**
   so each selected water is removed once.

For GCNCMC, [the five minimisations][compression] run on stock OpenMM with
zero MD steps. They use cells interpolated from
the window cell to the common cell at fractions 0, ¼, ½, ¾ and 1. cuFEP
translates whole molecules at each change, projects the positions onto the
constraints after each minimisation and keeps the window's water mask.
It then draws new thermal velocities
and applies velocity constraints. Each replica carries its own water mask
throughout sampling in the common cell.

The start record identifies the restrained NPT integrator as `lfmiddle` and
names its backend. The `water_swap` or `gcmc.ncmc` settings in the windows and
samples separately record `protocol: lfmiddle-blocks-v2` and `trial_backend: openmm`.
These are output fields. Reusing a start or checkpoint requires matching
conditions, including the switching protocol.

In `lfmiddle-blocks-v1`, trials used the replica's backend. Completed v1,
earlier LFMiddle and BAOAB estimates remain readable under their original
protocols. cuFEP keeps them separate from v2 even when the number of steps
agrees. Older 3,200-step records retain their original trial definitions.
Legs without switching keep their original settings.

## Switching and records

### Ordinary MD and water attempts

A slot lasts 200 ordinary MD steps (0.8 ps). At the end of the **first slot**
of each phase, every replica attempts a water move. Later attempts follow the
intervals below. All other slots use alternating even and odd exchanges of
neighbouring λ states. The water clock restarts at production. The exchange
parity continues across the boundary.

| Phase | Water-Swap | GCNCMC | GCNCMC sphere / whole-cell probability |
| --- | --- | --- | --- |
| HREX equilibration | Every 2 slots (1.6 ps) | Every 4 slots (3.2 ps) | 50% / 50% |
| Production | Every 32 slots (25.6 ps) | Every 32 slots (25.6 ps) | 20% / 80% |

The sample interval must be a whole number of MD steps. Complex equilibration
and production must each span whole samples, and equilibration must also end
on a slot boundary. With `time_per_iteration_ps: 0.8`, **0.6144 ns** is
768 slots and 768 samples per window. This gives 384 Water-Swap or 192 GCNCMC
attempts per window before production. A length of 0.614 ns ends halfway
through a slot. The benchmark smoke tier's 50 ps is also a half-slot
boundary. When using a water protocol in that tier, explicitly set a compatible
equilibration duration, for example 0.06 ns with the default 2.5 ps sample interval.
For Water-Swap, the shortest MD segment between samples and
exchanges must allow at least one move of the barostat.

### One switching path

The [GrandFEP coupling tables][tables] have 81 nonuniform points. An insertion
turns on soft-core Lennard-Jones interactions before charging the water.
A deletion traverses the reverse path. In a swap the two switching waters
interact with each other. cuFEP uses the linear water soft-core shift with
the interpolated ligand σ and retains the ligand's own soft-core potential.

The [Water-Swap][swap-work] and [GCNCMC][gc-work] loops apply 80 perturbations
at fixed coordinates. Only the 79 interior points have propagation, each
with 40 steps of 4 fs. A completed trial therefore adds **3,160 steps
(12.64 ps)**. The paper gives a nominal 12.8 ps. Neither endpoint has a
propagation block. Site membership is checked at the endpoints. A switching
oxygen that crosses the boundary and returns during a trial remains eligible.

cuFEP uses [LangevinMiddleIntegrator (LFMiddle)][lfmiddle] for restrained
NPT, HREX equilibration, production and switching. This differs from
[GrandFEP's choice of integrator][integrators]. The friction is
`dynamics.friction_per_ps` and the constraint tolerance is 10⁻⁶.
Restrained NPT and switching both omit centre-of-mass motion removal.

On a cuPotential leg, the plugin runs restrained NPT and ordinary MD.
The worker uses a separate stock OpenMM Context for NCMC trials on the same
CUDA device at the same precision, even with `backend.fallback: none`. With stock OpenMM
selected for the leg, both Contexts use that backend. Water-Swap retains the
barostat type and frequency during the trial, including semi-isotropic
pressure control in membranes. GCNCMC keeps the common cell fixed.

A nonfinite work value or a recoverable `Particle coordinate is NaN` error
during propagation rejects that trial as `nonfinite work`. The live replica
keeps its positions, velocities, cell and water mask. CUDA errors such as
`CUDA_ERROR_LAUNCH_FAILED (719)` still reach the worker's error handler.
When a worker restarts, it repeats its segment from the saved input with a
new random stream. The samples record the successful attempt. Matching
trial counts alone cannot rule out bias if failures depend on the proposal.

LFMiddle stores velocities half a step behind positions. Between ordinary
MD segments and on restart, cuFEP keeps that convention. Each perturbation
changes forces at fixed positions. The velocities at a perturbation must
therefore refer to the time of the positions. cuFEP applies velocity
constraints after each conversion.

1. Advance the physical velocities by `F Δt / (2m)` using the live forces
   before relabelling waters. Only a newly placed water gets a random
   orientation and fresh thermal velocities. Reverse the trial velocities.
2. At each point from 1 through 79, subtract a half step using the new
   **trial** forces and water mask, then propagate for 40 steps.
3. Advance by a half step at the resulting positions, with the forces of
   that same point. Only then change the Hamiltonian at the next perturbation.
   After perturbation 80 the velocities remain at the time of the positions.
4. On acceptance, restore physical atom order. Water-Swap reverses velocities
   again and GCNCMC keeps the single reversal. Subtract the half step using
   the **live** forces at the accepted coordinates, cell and water mask.
   Rejection preserves the original positions, velocities, cell and mask.

The work W sums the potential-energy jumps at the perturbations. cuFEP
also accounts for the difference between the trial and production potentials
at both endpoints, including any live dispersion correction, using each
endpoint's own box. The production backend can be cuPotential or stock
OpenMM. There is no kinetic-energy increment in W. Switching steps do
not advance the ordinary MD clock or supply samples to MBAR.

### Water-Swap acceptance

Choose either direction with probability ½. Pick a water uniformly from the
source S, the sphere or its complement. Place an auxiliary water uniformly
in the target T. An empty source rejects the move. Keep the production
barostat type and frequency during the trial. At the end the outgoing oxygen
must still be in S and the incoming oxygen in T, measured relative to the
current ligand atom in the final box. If the final trial box cannot contain
the sphere, the move is rejected as a region crossing. An invalid live box
still stops the leg.

The trial inherits the [bulk dispersion setting][bulk]. The physical endpoint
energies include any residual difference from the trial, including the ligand
tail if enabled. The barostat belongs to the persistent trial Context. Its
counter and adaptive proposal width continue between attempts. With the
default frequency of 25 steps, 3,160 steps span 126 or 127 pressure attempts
depending on the starting phase. A new Context starts a new counter.

cuFEP scales the radius as `r = radius_nm × (V / V_prepared)^(1/3)`.
This keeps the sphere's volume fraction constant for a rhombic dodecahedron
and for semi-isotropic membrane moves. It agrees with GrandFEP's length
scaling for an isotropically scaled cube.

With β = 1/(kT), the [acceptance probability][swap] from [equations 12–13][paper] is

```text
min(1, exp(−βW) × N_S(start) × V_T(start) / (N_T(end) × V_S(end))).
```

The reverse selection count includes the incoming water. On acceptance,
cuFEP replaces the outgoing water with the incoming one, restores the
physical atom order, reverses the propagated velocities again and commits
the final cell. This second reversal follows [GrandFEP WaterMC][swap].
It differs from GCNCMC, which reverses once. Whether the two reversals
preserve the stationary distribution of interleaved MD and Water-Swap
remains an open question. An isolated acceptance-ratio check cannot
establish that property.

### GCNCMC acceptance

Choose the region with the probabilities above. The whole cell includes
the sphere. Choose insertion or deletion with equal probability. For an
insertion cuFEP selects a ghost uniformly and places it in the region.
For a deletion it selects an active water uniformly from the region.
An empty region rejects a deletion. Exhausting the ghost reservoir stops
the run. Inspect the per-window water inventory and volumes after restrained
NPT and common-cell preparation.

Let `B = βμ_ex + ln(V_region / V_standard)` for the chosen region. The sphere
has a fixed radius in the common cell. For a local move the switching
oxygen must be inside the sphere at the end, even for a deletion. Other
waters can diffuse across the boundary. The [acceptance probabilities][gc]
use active water counts in the chosen region.

```text
insertion    min(1, exp(B − βW) / N_region(end))
deletion     min(1, N_region(start) × exp(−B − βW))
```

On acceptance cuFEP commits the updated water mask and coordinates and
keeps the propagated velocities with the initial reversal still in effect.

## Run, resume and analyse

Use a separate output directory for each protocol. Run the same command
again to resume. Replace `A~B` with the edge name in the output.

```bash
scripts/in_docker.sh cufep rbfe plan config.yaml
scripts/in_docker.sh --gpus all cufep rbfe run config.yaml -o runs/water
scripts/in_docker.sh cufep analyze runs/water/edges/A~B/repeat_0/complex
scripts/in_docker.sh cufep rbfe analyze runs/water
```

`cufep analyze` reads the committed samples of one leg and prints the
analysis without changing its files. It also reads earlier GrandFEP
results from `ad9b6c4` using their recorded 3,200-step completion rule.
`cufep rbfe analyze` assembles the edge ΔΔG and ligand ΔG values from
existing leg results. Repeats or edges with incompatible water protocols
cannot be combined into a single estimate.

Keep `schedule.yaml`, `start_configs.npz` and the `hrex/` directory with the
leg. The start file includes the restrained configurations and, for GCNCMC,
the `water_on` masks. Restart checks their digest and protocol settings.
If the starts for an existing sample or checkpoint are missing, restore
the original file or use `--reschedule` to prepare new windows. This keeps
`equil.npz`. For a cuPotential run whose pre-equilibration predates backend
selection for warming, NVT and NPT, use a new `output.dir`.

### Reading the output

| Complex leg record | Contents |
| --- | --- |
| `result.json` → `water_moves` | Switching protocol and trial backend under `water_swap` or `ncmc`, as recorded in the samples. |
| `result.json` → `grandfep_npt` | Integrator, backend, per-window final boxes, volumes, XY areas, heights, water counts and number densities. GCNCMC also records the common cell, active and ghost counts and the resulting densities. |
| `water_swap_site` or `gcmc_site` | Hybrid centre atom and, respectively, prepared volume or fixed sphere radius. |
| `water_swap` or `gcmc` | Attempts and acceptances by window and direction. |
| `ncmc` | Per-window means of finite work, acceptance probability and occupancy, plus switching steps before and during the analysed interval. A missing mean is null. |
| `ncmc.by_phase` | Attempts, completed paths, acceptances and outcomes by direction and region in each phase. A completed path can be rejected. |

The HREX dataset `ncmc` has axes **stored iteration, λ state at the attempt,
trial within that state and iteration, field**. Several exchanges can occur
before a sample. The eight fields in order are

1. inward transfer or insertion (1) versus outward transfer or deletion (0),
2. acceptance (1 or 0),
3. work in kJ/mol,
4. acceptance probability,
5. active waters in the sphere after the attempt,
6. completed switching steps,
7. whole-cell flag (1 for whole-cell GCNCMC, 0 otherwise),
8. index in `ncmc.reason_codes`.

Unused slots contain NaNs. Trials with no usable work have NaN work and
zero probability. At each sample, `active_waters / volume` gives the active
water number density in nm⁻³ by replica. With `sampling.trajectory_interval_ps`
set, [export the trajectories](rbfe-windows.md) to inspect the λ windows and
their per-frame ghost-water atom lists.

[paper]: https://doi.org/10.1021/acs.jctc.6c00593
[integrators]: https://github.com/deGrootLab/GrandFEP/blob/5e94f82/grandfep/sampler/base.py#L189-L198
[lfmiddle]: https://docs.openmm.org/latest/api-python/generated/openmm.openmm.LangevinMiddleIntegrator.html
[bulk]: https://github.com/deGrootLab/GrandFEP/blob/5e94f82/grandfep/sampler/NPT.py#L911
[grandfep]: https://github.com/deGrootLab/GrandFEP/tree/5e94f82e10c657dbeccace07fe3febd077828524
[reference]: https://github.com/deGrootLab/GrandFEP/blob/5e94f82e10c657dbeccace07fe3febd077828524/grandfep/mdrun/mdrun_re.py#L169-L211
[compression]: https://github.com/deGrootLab/GrandFEP/blob/5e94f82e10c657dbeccace07fe3febd077828524/Script/run_GC_prep_box.py#L162-L195
[tables]: https://github.com/deGrootLab/GrandFEP/tree/5e94f82e10c657dbeccace07fe3febd077828524/test/hspw_tutorial/JOB/tip3p_REST2/protein
[swap-work]: https://github.com/deGrootLab/GrandFEP/blob/5e94f82e10c657dbeccace07fe3febd077828524/grandfep/sampler/NPT.py#L1413-L1459
[gc-work]: https://github.com/deGrootLab/GrandFEP/blob/5e94f82e10c657dbeccace07fe3febd077828524/grandfep/sampler/NoneqSampler.py#L373-L414
[swap]: https://github.com/deGrootLab/GrandFEP/blob/5e94f82e10c657dbeccace07fe3febd077828524/grandfep/sampler/NPT.py#L1496-L1602
[gc]: https://github.com/deGrootLab/GrandFEP/blob/5e94f82e10c657dbeccace07fe3febd077828524/grandfep/sampler/NoneqSampler.py#L679-L845
