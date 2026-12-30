# Water-Swap and GCNCMC in a relative calculation

The [RBFE configuration](rbfe.md) uses instantaneous grand canonical moves
in the complex by default. Choose one of the following alternatives in the
same YAML. The solvent leg continues to run ordinary NPT dynamics.

| Complex protocol | YAML | Cell during window sampling |
| --- | --- | --- |
| Instantaneous GCMC | omit both settings | Fixed |
| Ordinary MD | `sampling: {gcmc: {enabled: false}}` | NPT |
| Water-Swap | `sampling: {water_swap: {enabled: true}}` | NPT |
| GCNCMC | `sampling: {gcmc: {ncmc: {}}}` | Fixed |

With a membrane, NPT uses the existing semi-isotropic barostat. The two
in-plane lengths scale together and the perpendicular length varies
independently. With GCMC or GCNCMC, the last box of the NPT
pre-equilibration is held fixed. Both switching methods require rigid TIP3P
(`amber14/tip3p.xml`), 2 or 4 fs steps and GaMD off. They work with REST2.
An explicit request for Water-Swap and GCMC together is refused.

## Water-Swap

```yaml
sampling:
  gcmc: {enabled: false}
  water_swap:
    enabled: true
    interval_ps: 25.6
    center_atom: auto
    radius_nm: 0.85
    stages: 80
    switching_timestep_fs: null
    steps_per_stage: null
```

The number of physical waters stays constant. The site follows one protein
atom. With `auto`, cuFEP chooses the Cα nearest the heavy-atom centre of
ligand A in the prepared complex, using periodic distances. A selector such
as `"B:123A:CA"` names the input chain, residue number with optional insertion
code, and atom name. For runs that include the complex, cuFEP checks that
an explicit selector identifies exactly one protein atom before recording
the network or preparing any edge. The radius scales
with the cube root of the ratio of current to prepared box volumes. This
keeps the site at a constant fraction of the cell volume, including in
semi-isotropic runs. The choice of centre and volume scaling are cuFEP
conventions. The leg records the resolved zero-based hybrid atom index and
the prepared volume in `water_swap_site`.

Choose the direction with equal probabilities. Pick a water uniformly from
the source region S, either the sphere or its complement. In a private
trial system, place an auxiliary water uniformly in the target T with
random orientation. Couple the auxiliary water while decoupling the
selected water. Reject an empty source or a crossing of the moving sphere
boundary by either switching oxygen at any integration step. Other waters
can diffuse across the boundary. With work W and β = 1/(kT), the acceptance
probability is the smaller of one and

```text
exp(−βW) × N_S(start) × V_T / (N_T(end) × V_S).
```

The reverse count includes the water just transferred. On acceptance, the
physical water takes the auxiliary water's position. The trial box stays
fixed, so the pressure term cancels. See [Hui and de Groot, equations 12 and
13](https://doi.org/10.1021/acs.jctc.6c00593) and the
[GrandFEP implementation](https://github.com/deGrootLab/GrandFEP/blob/5e94f82e10c657dbeccace07fe3febd077828524/grandfep/sampler/NPT.py#L1371-L1748).

## GCNCMC

```yaml
sampling:
  gcmc:
    enabled: true
    interval_ps: 25.6
    attempts: 1
    batch_size: 1
    ncmc:
      stages: 80
      switching_timestep_fs: null
      steps_per_stage: null
```

The GCMC site, ghost reservoir and excess chemical potential use the
[existing water settings](configuration.md). One insertion or deletion
is proposed per interval with equal probability and no preliminary energy
screen. The switching oxygen must lie inside the moving site at both ends.
With Adams parameter B = βμ_ex + ln(V_site/V_standard), accept with the
smaller of one and

```text
insertion   exp(B − βW) / N_site(end)
deletion    N_site(start) × exp(−B − βW).
```

An empty sphere rejects a proposed deletion. Running out of ghosts for
insertion stops the run. See [Melling et al.](https://doi.org/10.1021/acs.jctc.2c00823)
and the [GrandFEP implementation](https://github.com/deGrootLab/GrandFEP/blob/5e94f82e10c657dbeccace07fe3febd077828524/grandfep/sampler/NoneqSampler.py#L645-L853).

## Switching and records

By default each replica attempts one move per 25.6 ps of ordinary MD.
Attempts due during an HREX iteration run at its end, before the energy
evaluation and exchange. The iteration number determines how many attempts
are due, also on restart. A complete trial consists of 80 perturbations
and 12.8 ps of propagation. By default (`switching_timestep_fs: null`),
the trial follows the production time step, including a fallback to 2 fs.
An explicit `switching_timestep_fs` in `sampling.water_swap` or
`sampling.gcmc.ncmc` can be 1, 2 or 4 fs, up to the actual MD step.
A 4 fs trial requires constraints on bonds to hydrogen (`hbonds`) and
hydrogen mass repartitioning (`dynamics.hmr_mass_amu > 1.01`).
If pre-equilibration lowers the MD step to 2 fs, an explicit 4 fs trial
stops the run before window preparation. Choose `null` to follow the MD
step or specify a smaller step. The trial setting leaves production dynamics
and the attempt interval unchanged. With `steps_per_stage: null`, a full block is
160 fs (160 steps at 1 fs, 80 at 2 fs, 40 at 4 fs). An explicit step
count sets the block length to that count times the switching time step.
The first and last propagation
blocks each have half that length. Both `stages` and a specified
`steps_per_stage` must be positive even integers.

cuFEP uses a separate stock OpenMM Context on the production device.
The proposal uses constrained velocity Verlet with freshly drawn momenta.
A water gains soft-core Lennard-Jones interactions in the first half of
coupling, then charge. Decoupling follows the reverse path. Work is the
change in kinetic energy of the trial plus the change in potential energy
of the physical system on the production backend. This includes integrator
error and any enabled live dispersion correction. Accepted moves refresh
the physical velocities. Rejection preserves positions, velocities and the
ghost mask. No switching step advances the production clock or enters MBAR.

The HREX sample dataset `ncmc` has axes iteration, lambda state before
exchange, trial within the iteration, and field. Its six fields are
inward transfer or insertion (1, opposite direction 0), acceptance (1 or 0),
work in kJ/mol, acceptance probability, site occupancy after the attempt,
and completed trial MD steps.
An unused slot has all NaNs. A trial stopped before its work could be
evaluated has NaN work and probability zero.

In the complex leg's `result.json`, `water_swap` or `gcmc` gives counts
by direction and window. The `ncmc` entry gives each window's mean work
over completed paths, mean acceptance probability and mean occupancy over
attempts in the analysed production interval. A missing mean is null.
`switching_steps` and `switching_steps_before_production` count extra
propagation per window during and before the analysed interval of the
stored HREX iterations. These exclude the adaptive precalculation.
These are diagnostics. The settings travel with window starts and samples.
Use a separate output directory for each protocol. Repeats and edges
using different switching protocols cannot be combined into one estimate.

## GrandFEP water protocols

To use the water protocols of [Hui and de Groot, §§2.1–2.2 and
2.5](https://doi.org/10.1021/acs.jctc.6c00593), choose one of these
fragments for the RBFE input. Omitting `grandfep` retains the behaviour
above. Only the complex leg changes. Choose the window schedule, MD lengths
and repeats separately.

**Water-Swap**

```yaml
sampling:
  exchange: hrex
  gcmc: {enabled: false}
  water_swap:
    enabled: true
    grandfep: true
```

**GCNCMC**

```yaml
sampling:
  exchange: hrex
  gcmc:
    enabled: true
    ghost_waters: auto
    ncmc:
      grandfep: true
```

Both require rigid TIP3P, hydrogen mass repartitioning, `hbonds`, GaMD off
and 4 fs for ordinary MD and switching. A fallback to 2 fs stops the leg.
The complex equilibration and production lengths must each span a whole
number of stored iterations. For example, 614 ps of equilibration uses
`sampling.equilibration_ns: 0.614` with `sampling.time_per_iteration_ps: 1.0`.
The automatic TIP3P calibration uses −6.09 kcal/mol and 0.030345 nm³ per
water at 298.15 K, 1 bar and a 0.9 nm real-space cutoff.

### Site and window preparation

Set `ligand_atom` next to `grandfep` to select a zero-based atom of ligand A.
It must be a heavy atom mapped to B. By default cuFEP chooses the mapped
heavy atom closest to the periodic heavy-atom centre of A, breaking ties by
atom index. Leave `water_swap.center_atom` at `auto`.

All waters interact through window selection. Each final window gets
200 ps of NPT with protein and ligand heavy atoms restrained to its own
starting coordinates at 1,000 kJ mol⁻¹ nm⁻². The restraints then come off.
Water-Swap continues from each final configuration under NPT. Its 0.85 nm
radius scales with the cube root of the volume ratio to the prepared box,
including for semi-isotropic membranes.

GCNCMC fixes a common cell at 0.996 times the mean final box vectors,
averaging membrane XY and Z separately. Each window loses one active water
per standard volume removed, rounded to the nearest integer. cuFEP selects
ghosts uniformly without replacement, translates whole molecules and
minimises with that mask. The local sphere has a fixed radius of 0.85 nm.

### Trials and records

Every 200 ordinary MD steps (0.8 ps), all windows attempt a water move
when due. Other slots use alternating even and odd neighbour exchanges.
The water clock restarts at production and runs independently of sample
and checkpoint writes.

| Phase | Water-Swap interval | GCNCMC interval | GCNCMC sphere / whole box |
| --- | --- | --- | --- |
| HREX equilibration | 1.6 ps | 3.2 ps | 50% / 50% |
| Production | 25.6 ps | 25.6 ps | 20% / 80% |

Whole-box GCNCMC includes the sphere. The GC equations above use the
chosen region's volume and active water count. Local trials reject any
crossing by a switching oxygen during propagation.

The [GrandFEP coupling tables at 5e94f82](https://github.com/deGrootLab/GrandFEP/tree/5e94f82e10c657dbeccace07fe3febd077828524/test/hspw_tutorial/JOB/tip3p_REST2/protein)
give 80 nonuniform perturbations. cuFEP adds 20 steps at each endpoint to the 79
interior blocks of 40 constrained LangevinMiddle steps, giving the paper's
12.8 ps per completed path. Work sums potential changes at fixed coordinates,
with live endpoint corrections and no kinetic energy term.

In `result.json`, `grandfep_npt` records the boxes, XY areas, heights,
water counts and densities. `water_swap_site` or `gcmc_site` identifies
the hybrid centre. Keep `start_configs.npz` for restart, including the GC
`water_on` masks. The HREX `ncmc` rows append a whole-box flag and an index
into `ncmc.reason_codes` to the six fields above. `ncmc.by_phase` groups
attempts, completed paths, acceptances and outcomes by region and direction.
For each saved replica, `active_waters / volume` gives the number of active
waters per nm³ of the entire cell.

## Validation

The CPU tests exercise the binomial occupancy of ideal fixed-number waters
and the Poisson occupancy set by the Adams parameter. For a membrane check
independent of the ligand, compare ordinary NPT and Water-Swap on the same
POPC patch with a sphere centred on a lipid phosphorus.

```bash
scripts/in_docker.sh python -m pytest -q tests/unit/test_water_swap.py tests/unit/test_gcncmc.py
scripts/in_docker.sh --gpus 0 python spikes/rbfe_water_membrane.py --output runs/water-popc.json
```

The second command uses 200 trial intervals per arm. It writes area per
lipid, box height, volume, occupancy, potential energy and trial outcomes.
Add `--switching-timestep-fs 1` or `--switching-timestep-fs 2` to test
a shorter trial step while keeping 4 fs for ordinary MD.
Compare the two arms' block means and occupancy histograms, which omit
the first fifth of the records. Keep the raw series for inspection.
Repeat with independent seeds and distinct output paths. This comparison
does not measure ligand affinity or establish a default for a receptor.
