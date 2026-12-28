# Configuration reference

A run is described by one YAML file. The principles:

- every setting can be changed in the YAML;
- every setting has a default, and the default is the recommended value (the basis of each
  one is given below);
- `auto` lets cuFEP derive a value from the inputs or the available hardware.
  For the separate restraint selection methods see [one ligand](#one-ligand-and-optional-water-swap)
  and [separated topologies](septop.md).

Only `system.protein` and `system.ligand` are required. `cufep init --full` writes a file
with the expanded defaults, `cufep plan config.yaml` shows what a run would use, including the
lambda windows, and every run writes the settings it used to `resolved_config.yaml`.

### Generate complete editable inputs

```bash
cufep init protein.pdb pose.sdf --full -o abfe.yaml
cufep rbfe init protein.pdb poses.sdf --full -o rbfe.yaml
cufep plan abfe.yaml
cufep rbfe plan rbfe.yaml
```

For one RBFE edge put two named poses in `poses.sdf`. For one edge of a larger
file, set `system.ligand_names` and `network.edges` as in the
[directed pair example](rbfe.md#one-directed-edge). Leave out `--full` for a minimal input.
Both full templates include the optional controls, even those omitted from old
run records. Commented blocks show alternatives that would otherwise override
automatic selection. Replace the indicated block when choosing an alternative.

| Choice | YAML setting | Scope |
|---|---|---|
| [Window placement](#adaptive-window-placement) | `lambda_schedule.adaptive.method`, `bar_iterations`, `bar_options` | Both |
| [Charge compensation](charged-abfe.md) | `alchemy.charge_change` | ABFE uses `counterion`, RBFE uses [`water_to_ion`](rbfe.md#charge) with `alchemy.ion_min_distance_nm` |
| [Receptor preparation](receptor-parameters.md) | `system.cofactors`, `system.cofactor_chains`, `forcefield.cofactor_charges`, `phosphorylated`, `residue_templates`, `coordination_bonds` | Both |
| [Water proposals](#one-ligand-and-optional-water-swap) | `sampling.water_swap` or `sampling.gcmc` with optional `ncmc` | Both, complex only |
| [Heated atoms](#optional-sampling-and-placement) | `sampling.rest2.region`, `residues`, `atoms` | Both |
| [Binding states and experimental dG](state-populations.md) | `analysis.state_populations`, `analysis.compound_experiment`, `system.experiment`, `system.use_sdf_experiment` | Both |
| [Paired solvent data](solvent-reuse.md) | `output.reuse_solvent_from` | Both |
| [Topology and restraints](septop.md) | `mapping.hydrogen_only`, `alchemy.topology`, `septop_edges`, `septop_restraints` (selection, springs, filters, A and B anchors), `septop_multiplicity` | RBFE |
| [Frozen windows, thermodynamic length and validation](rbfe-validation.md) | `lambda_schedule.file`, `lambda_schedule.mode`, `cufep rbfe validate` | RBFE |
| [Rotation moves](#suggested-terminal-flip-axes) | `sampling.terminal_flip.axes` or `axes_by_edge` | RBFE |

## All settings and their defaults

A unit test keeps the block below identical to the defaults in the code. As input,
omission or `auto` lets cuFEP choose `alchemy.charge_change`, `forcefield.phosphorylated`,
`sampling.rest2.region` and `sampling.gcmc.enabled`. For RBFE this also applies to
`alchemy.topology`. Other GCMC settings such as `attempts` or `ncmc` count as an
explicit protocol. Incompatible explicit choices are errors. In ABFE the GCMC
default is always off. Writing `enabled: auto` reports that choice with a warning.
In RBFE an automatic REST2 region with explicit protein residues or atoms
uses `ligand` plus the requested selections. Otherwise it uses `perturbed`.

`cufep init --full` writes `auto` for the charge method, phosphorylation and REST2 region
so a generated ABFE template retains the same choices as a minimal input. Older templates
with explicit values such as `reject` or `false` retain them. To restore inference, delete
the corresponding field or set it to `auto`. A run saves its resolved choices in
`resolved_config.yaml`. Some optional fields are omitted to keep older sample records compatible.

```yaml
version: 1
system:
  protein: protein.pdb            # required
  ligand: ligand.sdf              # required; several molecules = one calculation each
  cofactors: []
  cofactor_chains: []
  ligand_names: null              # run only these records of the SDF
membrane:
  enabled: false                  # true builds a lipid bilayer; cuFEP never decides this itself
  orientation: auto               # auto | input | transfer | slab | memembed
  lipid: POPC
  padding_nm: 1.5
  equilibration_ns: 10.0          # of a bilayer that was just built; with restraints.selection: interactions the solute is held through it
  complex_leg: bilayer            # bilayer | water: what the alchemical run of the complex leg is made in; with water the bilayer is for the MD of the restraint only
  water: null                     # water model of the system with the bilayer; null: forcefield.water. Another model only with complex_leg: water
forcefield:
  protein: amber14/protein.ff14SB.xml
  phosphorylated: false
  residue_templates: []
  coordination_bonds: []         # explicit metal/donor atom pairs with dedicated ffxml templates
  water: amber14/tip3p.xml        # tip3p, tip3pfb, opc3, spce, tip4pew, tip4pfb or opc of amber14/
  lipid: amber19/lipid21.xml
  ligand: openff-2.2.1
  ligand_charges: am1bcc          # am1bcc | am1bcc-nagl
  cofactor_charges: null          # inherit ligand_charges, or set am1bcc | am1bcc-nagl
backend:
  name: cupotential               # cupotential | openmm
  fallback: openmm                # openmm | none: what runs a System the plugin cannot run (found before the run)
  precision: mixed                # mixed | single | double (the plugin has no double: it runs in mixed then)
  platform: CUDA
thermodynamics:
  temperature_K: 298.15
  pressure_bar: 1.0
  ionic_strength_M: 0.15
  ph: 7.4
dynamics:
  timestep_fs: 4.0
  constraints: hbonds             # hbonds | none
  hmr_mass_amu: 3.0
  friction_per_ps: 1.0
  cutoff_nm: 0.9
  barostat_frequency: 25          # MD steps between barostat moves; no stretch of MD of one replica or window may be shorter
solvation:
  box_shape: auto                 # auto | cube | dodecahedron
  padding_complex_nm: 1.0
  padding_solvent_nm: 1.5
restraints:
  type: boresch                   # boresch (between six atoms) | lddm (between the centres of groups of atoms, fitted to the MD of selection interactions)
  coordinates: group_centres      # of type lddm: group_centres (Boresch's six between the centres of groups) | spherical_euler (the spherical coordinates and Euler angles of the LDDM paper)
  selection: interactions         # interactions (from MD of the complex: the section below) | auto (the search of OpenFE) | manual (give host_atoms and guest_atoms)
  force_constants: openfe         # openfe (the two values below) | auto (from the fluctuations) | custom | fitted (type lddm: every spring from the MD)
  k_r_kcal_per_A2: 10.0
  k_angle_kcal_per_rad2: 80.0
  host_atoms: null
  guest_atoms: null
  rmsf_cutoff_nm: 0.1             # these four: the search of selection auto
  host_min_distance_nm: 0.5
  host_max_distance_nm: 1.5       # also, for every selection: the binding site in which ligand_rmsd_from_input_A is measured
  dssp_filter: true
  interactions:                   # selection interactions only
    trajectories: 4               # unrestrained NPT runs of the complex, each from the pose that was given (held while the solvent settles)
    length_ns: 3.0
    discard_ns: 1.0               # the first part of every trajectory that is not analysed
    frame_interval_ps: 10.0
    min_frame_fraction: 0.4       # an interaction is kept, and the anchor angles are in range, in this fraction of the frames
    angle_range_deg: [45.0, 135.0]
    stable_structure_fraction: 0.5      # a residue of stable secondary structure: in more than this fraction of the frames
    second_interaction_ratio: 0.6       # two interactions of a residue: the second in more than this fraction of the first's frames
    fallback_frame_fraction: 0.15       # without anchors from interactions: the backbone nearest to the ligand
    fallback_cutoff_nm: 1.0
alchemy:
  softcore_alpha: 0.5
  softcore_b: 1                   # 1 | 2: the power of (1 - lambda) in the soft-core radius
  annihilate_electrostatics: false  # true: the electrostatics inside the ligand are switched off with its charges
  restraint_schedule: staged      # sequential | staged | synchronous: how the restraint comes on along the complex leg
  torsion_softening: rotatable    # "off" | rotatable: the proper torsions about the rotatable bonds of the ligand go to zero along both legs
  charge_change: reject           # reject | counterion
lambda_schedule:
  mode: adaptive                  # adaptive | fixed | thermodynamic_length | reference_table; one value, or one per leg: {complex: adaptive, solvent: fixed}
  windows:                        # per stage: a number of lambda windows, or the lambda values
    complex:
      restrain: 6
      discharge: 11
      vanish: [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
    solvent:
      discharge: 5
      vanish: [0.0, 0.12, 0.24, 0.36, 0.48, 0.6, 0.7, 0.77, 0.85, 1.0]
  adaptive:
    overlap_threshold:            # one per leg, or one value; not given: 0.18 where the leg reads stage, 0.3 where pair
      complex: 0.3
      solvent: 0.18
    overlap_matrix:               # stage | pair: the overlap matrix the threshold is compared with; one per leg, or one value
      complex: pair
      solvent: stage
    candidates: 101               # one value, or one per leg
    initial_windows:              # per stage: a number of evenly spaced windows, or the lambda values (candidates)
      complex:                    # the rows of the bound leg of Table S1 of Wu et al. 2025 (the table of path staged)
        restrain: 6
        discharge: 21
        vanish: [0.0, 0.04, 0.08, 0.1, 0.13, 0.15, 0.18, 0.2, 0.22, 0.25, 0.27, 0.29, 0.32, 0.34, 0.37, 0.39, 0.42, 0.44, 0.47, 0.5, 0.52, 0.55, 0.57, 0.59, 0.62, 0.64, 0.66, 0.67, 0.69, 0.71, 0.72, 0.73, 0.74, 0.75, 0.76, 0.77, 0.79, 0.8, 0.81, 0.83, 0.86, 0.89, 0.93, 1.0]
      solvent:
        discharge: 5
        vanish: 9
    window_ps:                    # MD per new window of the precalculation that is recorded; a number = both legs
      complex: 500.0
      solvent: 50.0
    equilibration_ps:             # MD in a new window before that
      complex: 500.0
      solvent: 0.0
    sample_interval_ps: 0.5
    start_configurations: walk    # walk | sequential: what the windows of the first iteration start from
    walk_ps: 5.0                  # walk: MD in each window of the walk through the windows
    max_windows:
      complex: 100
      solvent: 100
  start_configurations: walk      # walk | precalculation: what given windows (mode fixed, file, kept windows) start from
  start_from: pre_equilibration   # pre_equilibration | restraint_md | representative_frame: what the windows are started from
  start_well: null                # start_from representative_frame: {axis: [j, k], angle_deg: a} = the frame of that well of a torsion of the ligand (complex leg)
  decoupled_end_start:            # the decoupled-side windows of the complex leg from MD at its decoupled end
    enabled: false
    sterics_at_most: 0.25         # those windows: electrostatics off and lambda_sterics at most this
    end_md_ps: pooled             # pooled (the equilibration_ps those windows give up) | a number of ps
  fixed_walk_ps: 50.0             # start_configurations walk: MD in each window that gives the replicas their start configurations
  file: null                      # a schedule.yaml of an earlier run of the same leg (or a directory of them), used as it is
receptor_reorganization:
  mode: "off"                     # "off" | confine_release: the complex leg with the receptor confined to a region, and two legs that confine it without and with the ligand
  region_cutoff_nm: 0.6           # the region: the residues with a heavy atom within this distance of a heavy atom of the ligand
  distance_scale_nm: 0.1          # the length a difference of a distance between C-alpha atoms is measured in
  boundary_percentile: 90.0       # the boundary R of the flat bottom: this percentile of the distance from the reference over the frames
  variance_floor: 0.01            # the spring: k = RT / max(variance of that distance, this)
  windows: 8                      # lambda windows of the two legs that switch the restraint on, its coefficient evenly from 0 to 1
sampling:
  pre_equilibration:
    complex: {nvt_ns: 0.25, npt_ns: 0.5, md_ns: 5.0}    # npt_ns: twice as long for a bilayer; md_ns: selection auto and manual (interactions: no free MD here, its trajectories are that MD)
    solvent: {nvt_ns: 0.1, npt_ns: 0.2, md_ns: 0.5}
  exchange: hrex                  # hrex | none
  time_per_iteration_ps: 2.5
  equilibration_ns: 1.0           # a number, or {complex: ..., solvent: ...}
  production_ns: 10.0             # a number, or {complex: ..., solvent: ...}
  repeats: 3                      # independent calculations; the result is their mean
  seed: 20261118
  checkpoint_interval_ps: 250.0
  record_every_window: false      # complex leg: numbers of the binding site of every lambda window in every iteration
  record_torsions: false          # both legs: the torsion angles of the rotatable bonds of the ligand in every lambda window
  boosted_end_replicas: 0         # complex leg: REST2-boosted replicas at each end state (reduced FEP/(lambda,H)-REMD); 0 = none
  record_whole_system_frames: false  # MD 0 for the restraint (with lambda_schedule.start_well: every trajectory) also stores the whole system at its analysed frames
  rest2:
    scale: 1.5                    # temperature of the hot region / temperature of the run, mid-leg; 1.0 = off
    region: pocket                # pocket (also protein residues near the ligand) | ligand | protein | sidechains
    pocket_cutoff_nm: 0.4
    residues: []                  # protein residues added to the hot region, as in the input PDB: ["960", "A:981", "B:898A"]
  gamd:
    enabled: false                # selective dihedral GaMD in intermediate windows, requires rest2.scale: 1
    sigma0_kcal_per_mol: 6.0      # upper limit used to calculate the boost of each region
    calibration_ns: 1.0           # conventional MD per intermediate window, including the first 0.1 ns discarded
    pocket_cutoff_nm: 0.4         # ABFE complex leg only, measured between heavy atoms of the ligand and protein
  relocation_mc:                  # water relocation moves in the complex leg (RelocationMC of Ding et al.)
    enabled: false
    interval_ps: 4.0              # one move is attempted for every interval of MD of a replica
    trial_poses: 16384            # K, the trial poses of a move
    inner_fraction: uniform       # uniform = anchors uniform in the whole cell | a number = that share of them in the sphere
    radius_margin_nm: 0.3         # the sphere: half the largest heavy-atom distance of the ligand plus this
  water_swap:                     # experimental NCMC transfers with a fixed number of waters, complex leg only
    enabled: false
    center_atom: auto             # nearest protein CA to the ligand heavy-atom centroid, or "chain:residue:atom"
    radius_nm: 0.85
    interval_ps: 25.6
  gcmc:                           # grand canonical Monte Carlo of water in a sphere around the ligand, complex leg
    enabled: false
    interval_ps: 4.0              # one move for every interval of MD of a replica
    attempts: 2500                # the trials (insertions and deletions) of one move
    batch_size: 1000              # trials evaluated at once
    radius_margin_nm: 0.3         # the sphere: half the largest heavy-atom distance of the ligand plus this
    ghost_waters: auto            # waters switched off at the start; auto = volume of the sphere / standard volume, rounded up
    excess_chemical_potential_kcal_per_mol: auto   # of water in bulk water; auto = the value of the water model
    standard_volume_nm3: auto     # of a water molecule in bulk water; auto = the value of the water model
analysis:
  estimator: mbar
  lrc: reweight                   # reweight | isotropic | none
  lrc_cutoff_nm: 2.0              # outer radius of the explicit tail; larger than dynamics.cutoff_nm
  min_overlap: 0.03               # NOT RELIABLE below this overlap of two neighbouring lambda windows
  convergence_points: 10          # points of the forward and reverse series
  convergence_blocks: 5           # consecutive blocks of the production with an estimate of their own
  min_effective_samples: 50.0     # message if the lambda window with the fewest uncorrelated samples has fewer
  error_blocks: [40, 20, 10, 5]   # numbers of time blocks for the standard error of a leg; the largest error is reported
  part_error_blocks: 5            # time blocks for the standard error of each part of the production (halves, series, blocks)
  detect_equilibration: false     # true: leave out, after sampling.equilibration_ns, what automatic equilibration detection finds
resources:
  gpus: auto                      # auto | a list of CUDA device numbers (as CUDA_VISIBLE_DEVICES leaves them)
  oversubscription_factor: auto   # auto | 1 | 2 | 4 | ...
  cpu_threads_per_worker: 2
output:
  dir: runs/cufep
```

## One ligand and optional Water-Swap

For a single pose use just the `system` block below. With the default
`restraints.selection: interactions`, MD of the complex identifies interactions
and selects the Boresch anchors and reference geometry. The force constants stay
at `openfe`. To fit them from fluctuations, set `restraints.force_constants: auto`.
The anchors are recorded per repeat in `restraint.json`.

An omitted charge method lets cuFEP choose [counterions for a charged
ligand](charged-abfe.md). Standard [phosphorylated residues](receptor-parameters.md)
with explicit PDB state names select the matching Amber parameters. Inspect the
choices with `cufep plan`. A [single relative edge](rbfe.md#one-directed-edge)
uses `system.ligands` and two poses. The same charge selection works over a network.
Use `cufep rbfe plan` to inspect the directed edges and any proposed [SepTop](septop.md)
endpoint MD before running. The topology of each edge is fixed before simulation.
Manual overrides remain in effect.

For both commands, use [solution populations](state-populations.md) with
`analysis.state_populations` to combine supplied states. To ignore assay tags
on the SDF without grouping states, use `system.use_sdf_experiment: false`.
For matched water sampling comparisons, see [reusing a solvent leg](solvent-reuse.md).

The two fields under `system` still suffice for an absolute calculation. A one-record
SDF selects one ligand. With a larger SDF, add `ligand_names: [ejm_31]` under `system`
to select a title. The example below keeps the three independent repeats and the 10 ns
production length per window. Omit `backend` and `sampling` for the original defaults.

```yaml
system:
  protein: protein.pdb
  ligand: ligand.sdf
backend:
  name: openmm
sampling:
  water_swap:
    enabled: true
```

See [the executable TYK2 example](../examples/kinase_tyk2/config_water_swap.yaml)
and [the corresponding single-edge input](rbfe.md#one-directed-edge).
The following choices apply to both protocols.

| Setting | Default | Meaning |
|---|---|---|
| `sampling.water_swap.enabled` | false | Enable experimental fixed-number NCMC water transfers in the complex only. The solvent leg keeps its existing settings and sample record. |
| `center_atom` | auto | Follow the protein Cα nearest the centroid of the prepared ligand heavy atoms (ligand A for RBFE). To fix a common site across a series, supply a unique input chain, residue number including insertion code and atom name, e.g. `"H:189:CG"`. |
| `radius_nm` | 0.85 | Sphere radius in the prepared cell. It scales with the cube root of the ratio of current to prepared volume, including on restart. |
| `interval_ps` | 25.6 | MD time per replica between proposals, checked at iteration boundaries. Switching trajectories contribute no production time or MBAR frames. |
| `stages` | 80 | Even number of perturbations, at least two. |
| `steps_per_stage` | null | Even number of integration steps per perturbation, at least two. When omitted, use 160 fs per stage (40 steps at 4 fs or 80 at 2 fs). The default proposal lasts 12.8 ps. |

Use soluble protein, rigid `amber14/tip3p.xml` and a 2 or 4 fs time step.
The trial uses stock OpenMM. With cuPotential for the replicas, both endpoint
energies are read from the live replica. GPU equivalence still needs physical validation.
Water-Swap requires GCMC, relocation MC and GaMD to be off. An omitted RBFE GCMC
section is disabled when Water-Swap is selected. ABFE requires a neutral
ligand, Boresch restraints and `receptor_reorganization.mode: "off"`. RBFE requires equal
formal charges and `alchemy.charge_change: reject`. Incompatible combinations fail when
the YAML is read. An explicit site must match exactly one protein atom. Both plan
commands check this and explicit `rest2.atoms` against the prepared receptor before MD.
The result of the complex leg gives counts by window in `water_swap`. A run with this
option cannot reuse complex samples that lack the settings record. The solvent can be
reused after the usual input and restart checks. See
[the switching protocol](protocol.md#water-swap) for validation limits.

## Optional sampling and placement

The same settings work in a [one-ligand input](../examples/kinase_tyk2/config_gcncmc.yaml)
and a [one-edge input](../examples/rbfe_tyk2/one_edge_gcncmc.yaml).
Omitting the three new options preserves previous sample records and defaults.

```yaml
lambda_schedule:
  adaptive:
    bar_iterations: 2
sampling:
  rest2:
    region: sidechains
  gcmc:
    enabled: true
    interval_ps: 5.0
    ncmc: {stages: 80, steps_per_stage: 40}
```

- `sampling.rest2.region` can include the whole ligand plus all protein atoms
  (`protein`) or only the side chains of pocket residues and any additional
  `residues` (`sidechains`). Side chains exclude N, CA, C, O, OXT and hydrogens
  bonded to those atoms. In the complex, `sampling.rest2.atoms: ["H:189:CG"]`
  adds individual atoms by input PDB chain, residue with optional insertion code,
  and atom name. Each must be unique. With `region: ligand` this heats exactly the
  ligand and the extra atoms or residues. The default list is empty. RBFE
  `perturbed` is limited to atoms of the ligand and rejects explicit protein atoms.
  REST2 uses the same state scaling and unheated endpoints in all regions.
- `sampling.gcmc.ncmc` is absent by default. Supplying `{}` enables
  [nonequilibrium insertion and deletion](protocol.md#nonequilibrium-insertion-and-deletion)
  with the stage counts above, provided GCMC is enabled. This selects individual trials
  (one attempt per interval unless specified, `batch_size: 1`). Both integers must be
  positive and even. At 4 fs a trial comprises 12.8 ps, at 2 fs 6.4 ps. Use rigid
  TIP3P, no GaMD and, for ABFE, Boresch restraints without a receptor cycle.
  GCMC, fixed-number Water-Swap and relocation MC are mutually exclusive.

### Adaptive window placement

Both ABFE and RBFE accept this block. It requires at least one adaptive leg
without a supplied schedule.

```yaml
lambda_schedule:
  mode: adaptive
  adaptive:
    method: bar
    bar_iterations: 2
    bar_options:
      ratio_threshold: 1.4
      damping: 0.8
      max_shift: 0.08
      max_relative_shift: 0.8
```

| `method` | How cuFEP chooses windows |
|---|---|
| `auto` (default) | Use overlap. A positive `bar_iterations` in an existing input selects `bar_then_overlap`. |
| `overlap` | Add windows according to `overlap_threshold` and `overlap_matrix`. Reject unused BAR controls. |
| `bar` | Keep the initial window count. Use only neighboring BAR uncertainties for placement. Reevaluate the final grid. Undefined or nonpositive errors stop the precalculation. |
| `bar_then_overlap` | Reallocate first. Then use the usual overlap refinement, including when a BAR error cannot be used. |

`bar_iterations` limits moves per stage. At its default of zero, explicitly choosing
either BAR method requests one move. The four optional coefficients above show
their defaults. Following [LambdaOpt](https://github.com/deGrootLab/GrandFEP/blob/master/grandfep/mdrun/lambda_opt.py),
move when the maximum neighboring standard error divided by its mean exceeds
`ratio_threshold` (at least 1). Target widths are proportional to current width
divided by error. Advance the fraction `damping` (0 < damping ≤ 1) toward the
cumulative target. Limit each displacement to `max_shift` in stage lambda and
`max_relative_shift` times the interval in the direction of travel, using one scale
factor. Both limits must be between 0 and 1, exclusive.

cuFEP rounds onto the candidate grid and keeps distinct windows, the alchemical
path and REST2 schedule. In pure BAR mode moved windows run again, including
returns to earlier points. `schedule.yaml` records errors in kT, indices and
decisions in `bar_history`. A grid limit or move limit is recorded separately
from balance. Use a new output directory or `--reschedule` to replace saved
windows. Production MBAR, overlap, effective sample and connectivity checks
apply unchanged to all methods.

The [charged ligand](../examples/kinase_jnk1/one_ligand_charge.yaml) and
[charge-changing pair](../examples/rbfe_jnk1/one_edge_charge.yaml) examples
pin [counterion](charged-abfe.md) and [water-to-ion](rbfe.md#charge)
compensation explicitly. Both require water moves off.
Use [receptor parameters](receptor-parameters.md) for modified residues, metal
templates, or fixed cofactors. The optional
[`forcefield.coordination_bonds`](receptor-parameters.md#explicit-bonds-between-a-metal-and-other-receptor-residues)
requires explicit metal and donor atom names and dedicated parameters for both.
An empty list leaves inter-residue metal bonds disabled.
See [RBFE](rbfe.md#one-directed-edge) for separated
topologies and ring transformations.

### Suggested terminal flip axes

Set `sampling.terminal_flip.axes: auto` to add the eligible nonaromatic
rotations to the usual aromatic moves on mapped edges. The resolver skips
bonds already covered by the aromatic moves. The default `[]` keeps aromatic
selection alone. Leave `axes_by_edge` empty with `auto`.

Run `cufep rbfe plan input.yaml --suggest-flip-axes` to list nonaromatic
rotation candidates. The final YAML fragment uses `sampling.terminal_flip.axes`
for a single pair or `axes_by_edge` for a network. The endpoint letter and
zero-based atom indices refer to each SDF record including hydrogens.
The command checks the mapped groups and prints the proposed angles. It does
not enable any new move or write files. For manual control, copy the desired
entries into your input. On each named edge these replace automatic aromatic
flips. Other edges keep the aromatic search. Both legs check the selected
axes against the constraints of the prepared system.

## Lambda windows

A leg passes through stages: the complex leg through `restrain`, `discharge` and `vanish`,
the solvent leg through `discharge` and `vanish`. Within a stage lambda runs from 0 at its
start to 1 at its end, as OpenFE's `lambda_restraints`, `lambda_elec` and `lambda_vdw`:

| stage | lambda 0 | lambda 1 |
|---|---|---|
| restrain | no Boresch restraint | full restraint |
| discharge | ligand charges on | ligand charges off |
| vanish | ligand Lennard-Jones on | ligand Lennard-Jones off (soft-core) |

The window at the end of a stage is the window at the start of the next one.

A leg on another path (`alchemy.restraint_schedule: staged` or `synchronous`) has no restrain
stage: the restraint comes on during discharge and vanish ("Paths" below).

`lambda_schedule.mode: reference_table` uses the rows of the reference table of the path of the
leg as its windows ("Paths" below): 48 in the solvent leg, 64 in a complex leg whose restraint is
`staged` or `synchronous`, 69 in a `sequential` one.

`lambda_schedule.mode: fixed` uses `lambda_schedule.windows`. Each stage is given either as
the lambda values, an increasing list from 0.0 to 1.0, or as a number of windows. A number
re-samples the recommended values of that stage, so the relative spacing is kept: evenly
spaced stages stay evenly spaced, and the vanish stage stays denser towards its end.

```yaml
lambda_schedule:
  mode: fixed
  windows:
    complex: {restrain: 4, discharge: 8, vanish: 20}
    solvent: {discharge: 5, vanish: [0.0, 0.2, 0.4, 0.6, 0.75, 0.9, 1.0]}
```

`lambda_schedule.mode: adaptive`, the default, lets a short precalculation decide the
windows; `lambda_schedule.adaptive` holds its parameters. The rule is described in
[protocol.md](protocol.md#adaptive-lambda-scheduling). The windows it chooses are written to
`schedule.yaml` in the leg directory; copying them into `lambda_schedule.windows` reproduces
the schedule in fixed mode.

For [RBFE](rbfe.md#lambda-windows), omitting `lambda_schedule.adaptive.initial_windows` starts
the single morph stage with `min(12, candidates, max_windows)` windows. An explicit count or list
must fit the candidate grid and the cap. In fixed mode, omitting `lambda_schedule.windows`
gives each leg 12 evenly spaced λ values, including 0 and 1. RBFE with REST2 requires
a nonempty hot region and at least one intermediate window with a scale above 1 per leg.

For ABFE the precalculation starts from `lambda_schedule.adaptive.initial_windows`. Each stage is given
either as a number of evenly spaced windows or as its lambda values, an increasing list from
0.0 to 1.0. The values need not be evenly spaced, and each must be one of the `candidates`
(a multiple of 0.01 with 101 candidates). The schedule never has fewer windows than this
start. Where the rule adds a window it spaces the windows of that bad section evenly again, so
values of the start inside a bad section move; those outside every bad section stay as given.
A start the precalculation could not use is refused when the configuration is read: a value
that is no candidate, a number of windows that does not fit on the candidates, more windows
than `max_windows`.

By default the solvent leg starts from 5 and 9 evenly spaced windows and the complex leg from the
rows of the bound leg of Table S1 of Wu, König, Boresch and Cossins 2025, the table the default
path `staged` is read from: 6 evenly spaced windows for restrain, 21 for discharge (the table's
Coul column, in steps of 0.05) and the 44 values of the vanish stage (its vdW column). The default path
`staged` has no restrain stage, so its complex leg starts with the 64 windows of those two stages; a leg on
`sequential` runs the restrain stage as well and starts with 69 (the owner's decision of 2026-12-17; the
recommended windows of mode fixed, 30 in all with the restrain stage and 25 without it, were the start until
then). The start is a setting of its own: it does not follow a change of
`lambda_schedule.windows`. Its vanish stage is given as values, which lie on the 101 candidates of
the default and on 201, and not on 21 (0.04 is no candidate there) or 51 (0.13 is none): with a
number of `candidates` on which they do not lie, or with a `max_windows.complex` below the
windows of the start (64 on the default path, 69 on `sequential`, which runs the restrain stage
as well), the start of the complex leg has to be set as well; the refusal says that it is the
default start.

```yaml
lambda_schedule:
  adaptive:
    initial_windows:
      complex: {restrain: 3, discharge: 5, vanish: [0.0, 0.25, 0.5, 0.7, 0.8, 0.9, 1.0]}
```

`lambda_schedule.adaptive.overlap_matrix` says which overlap the rule compares with
`overlap_threshold`. `stage`, the default of the solvent leg, is the element of the overlap
matrix of all windows of the stage, as in the paper. `pair`, the default of the complex leg, is
the element of the overlap matrix of the two neighbouring windows alone: it lies between 0 and
0.5 and rises as the two windows get closer, whatever other windows the stage has. A threshold means different spacings under the two: the
table of the basis below gives both for harmonic windows. The analysis of a result always
checks the matrix of all windows of the leg (`analysis.min_overlap`), in which windows that are
much closer than they need to be read low: the result of a start with very many windows can
fall below that level and carry its verdict (protocol.md, "Why the threshold cannot go much
higher").

The complex leg and the solvent leg can run different window settings. `initial_windows`,
`max_windows`, `windows` and the two lengths of the precalculation have a value for each leg.
`mode`, `overlap_threshold`, `overlap_matrix` and `candidates` are one value for both legs, or
one for each leg (both legs must then be named). The defaults of `overlap_threshold` and
`overlap_matrix` are one for each leg, and the two belong together, since a threshold means
another spacing under each matrix:

- A leg whose `overlap_threshold` is not given has the threshold of the matrix it reads: 0.18
  for `stage`, 0.30 for `pair`. `overlap_matrix: stage` alone therefore gives both legs the rule
  and the threshold that were the default until 2026-11-22 (the complex leg then started from
  `initial_windows.complex: {restrain: 3, discharge: 5, vanish: 9}`).
- A threshold that is given is compared with the matrix of its leg. Without `overlap_matrix`
  that is the default of the leg: the pair alone in the complex leg. Files written before
  `overlap_matrix` existed meant the matrix of the stage in both legs, so `cufep` says in a note
  what such a file is read as; `overlap_matrix: stage` beside the threshold gives the earlier
  meaning.

```yaml
lambda_schedule:
  mode: {complex: adaptive, solvent: fixed}     # the solvent leg uses lambda_schedule.windows.solvent
  adaptive:
    overlap_threshold: {complex: 0.25, solvent: 0.18}
    candidates: 201                             # both legs
```

A leg keeps the `schedule.yaml` it has: after a change of these settings the precalculation of
a leg that was already scheduled runs again only with `cufep run --reschedule`.

### Paths

A lambda window has, beside what is left of the charges (q) and of the Lennard-Jones interactions
(v) of the ligand with its surroundings, a coefficient for each of the three parts of the Boresch
restraint (the distance, the two angles, the three dihedral terms) and a coefficient a for
the proper torsions about the rotatable bonds of the ligand. The path of a leg says how they
change together from the physical end of the leg to its decoupled end. Two settings choose it:

| setting | value | the path |
|---|---|---|
| `alchemy.restraint_schedule` | `sequential` | the whole restraint comes on first, in the restrain stage, then discharge, then vanish |
| | `staged` (default) | no restrain stage: the dihedral terms and the two angles come on during discharge and the first part of vanish, the distance during the rest of vanish (the angles with the dihedrals since issue #37; version 1 of the path switched them on with the distance) |
| | `synchronous` | no restrain stage: the whole restraint comes on linearly with the progress t of the leg |
| `alchemy.torsion_softening` | `"off"` | a = 1 in every window |
| | `rotatable` (default) | a = 1 - t in both legs: the torsions are gone at the decoupled end of both |

Every path has a reference table, rows from the physical to the decoupled end; row i of N has the
progress t = i / (N - 1). Between two rows every coefficient is linear in t, which within a stage
is linear in the lambda of the stage: a window is still a lambda of a stage, the windows need not
be the rows, and a window put between two rows leaves all others as they are. With
`lambda_schedule.mode: reference_table` the windows are the rows. `schedule.yaml` holds the t and
a persistent ID of every window (`docs/protocol.md`, "State IDs and the progress of a window").

```yaml
alchemy:
  restraint_schedule: staged
  torsion_softening: rotatable
lambda_schedule:
  mode: reference_table            # or fixed, with lambda_schedule.windows (discharge and vanish)
```

The windows of a leg on another path than the default are chosen as on the default one:
given (`reference_table`, `fixed`, `lambda_schedule.file`), or by the precalculation of
`adaptive` or `thermodynamic_length`, whose windows and candidates are then states of the path
(a leg without a restrain stage starts from `adaptive.initial_windows` of its discharge and
vanish stages). The solvent leg has no restraint: its path
depends on `torsion_softening` alone. The two legs of a ligand must agree in
`torsion_softening` (the decoupled ligand is then the same in both); a ligand whose legs differ
in it gets no binding free energy.

A leg on another path than the default writes `path.json` beside its samples (`record_version`
2): the path, its stages, the number of rows of its reference table and every coefficient of
its decoupled end (`decoupled_end.coefficients`). With softened torsions it also holds

- `softened_torsions.bonds`: every rotatable bond in the atom numbers of the prepared ligand and
  in those of the System of the leg, with the number of torsion terms about it that are scaled;
- `softened_torsions.terms`: every such term as the System of the leg has it, written one way
  in both legs: the four atoms in the atom numbers of the prepared ligand with the lower atom of
  the bond second, the periodicity, the phase in radians in [0, 2 pi) and the force constant in
  kJ/mol (`terms_units`), in ascending order of the atoms, the periodicity, the phase and the
  force constant;
- `atom_maps`: `rdkit_without_hydrogens_to_rdkit` (for every atom of the RDKit molecule on which
  the patterns are matched, after its hydrogens are removed, its number before),
  `rdkit_to_ligand` (the atoms of the RDKit molecule are those of the prepared ligand in their
  order) and `ligand_to_system` (the atom of the System of this leg for every atom of the
  prepared ligand; each leg writes its own).

Before the legs of a ligand that soften torsions are combined, their records are compared: term
by term (atoms, periodicity, phase, force constant) and in the coefficients of the decoupled end
that say what is left of the ligand (`lambda_electrostatics`, `lambda_sterics`,
`lambda_torsions`). The atom numbers of the Systems, which differ between the legs, are not
read. Legs that differ give no binding free energy, and the result names the term or the
coefficient with what each leg has. A `path.json` without `record_version` is of the first
version of the file, which held the bonds and the numbers of their terms: if a leg has such a
record, the legs are compared by those alone, and the result of the ligand says so
(`decoupled_end_compared`: `by` is `terms` or `bonds`, with the version of the record of every
leg). A leg that softens torsions and has no record is named under `not_compared`.

## Selecting GaMD

For either protocol, keep the other settings of the run and set these two keys together.

```yaml
sampling:
  rest2: {scale: 1}
  gamd: {enabled: true}
```

The default `sampling.rest2.scale: 1.5` activates REST2. Setting the scale to 1 alone runs the
same path without either enhancement. In all three cases `sampling.exchange` defaults to `hrex`.
GaMD leaves the ABFE restraint schedule and torsion softening unchanged.

GaMD needs at least one intermediate window per leg. Adaptive lambda scheduling starts with
such a window and calibrates each new intermediate window it adds. For fixed windows the
calibration runs at the given values. An ABFE schedule file must identify the stages and
lambda values, with REST2 off and no prior calibration. The rows of `reference_table` can also
be used. Fixed stages require exact endpoints 0 and 1. The complex of an RBFE that takes the
solvent windows takes only their placement and calibrates its own Hamiltonians.
`thermodynamic_length`, `sampling.boosted_end_replicas` above zero and
`receptor_reorganization.mode: confine_release` are unavailable with GaMD.
See [the protocol](protocol.md#selective-dihedral-gamd) for the energy, costs in ns and limits.

The calibration and its per-window statistics are in `schedule.yaml` and the leg's `gamd`
result. A leg keeps the same coefficients on extension. Reuse checks the configuration,
target torsions, window IDs, coefficients and the saved positions, boxes, velocities and
water masks. A change of calibration settings requires new windows (`--reschedule`).
Only the start configurations and schedule together mark a completed precalculation.
A run interrupted before the schedule is saved repeats the precalculation. If a saved GaMD
schedule has lost its `start_configs.npz`, restore the original file or use `--reschedule`
to generate both the calibration and the starts again. A leg without GaMD can still recreate
missing starts for its existing windows.

The recorded `gamd_boost` values (kJ/mol) are the boosts applied to the sampled
configurations just before exchange. The result summarises their production distributions
per window and region, including zeros at both ends. In an ABFE complex,
`record_every_window` also gives `pocket_chi1` for the recorded side chains within 0.8 nm,
with each residue's distance from the ligand in the prepared pose. For χ1 the torsion
sectors have fixed centres at +60, 180 and −60 degrees and borders at 0, 120 and 240.
Ligand torsion wells are inferred from their histograms.

For a backend comparison, `cufep validate` uses a common diagnostic boost at each intermediate
window. On the relaxed configuration, E = V + σ₀ and k = 1/(2σ₀), for a boost of σ₀/4 per
region. This is a probe of backend agreement only. Production uses the calibration above.

## Basis of the recommended values

| settings | recommended value | basis |
|---|---|---|
| force fields, AM1-BCC charges, 4 fs with hydrogen mass repartitioning, 0.9 nm cutoff, 298.15 K, 1 bar, 0.15 M | as listed | defaults of OpenFE's ABFE protocol |
| `sampling.pre_equilibration`, `equilibration_ns`, `time_per_iteration_ps`, `exchange` | 0.25 + 0.5 + 5 ns; 1 ns; 2.5 ps; replica exchange | defaults of OpenFE's ABFE protocol. With 1 ns of MD instead of 5 ns (as SOMD2 uses) TYK2 ejm_31 gave -11.2 ± 1.5 kcal/mol over three repeats against -10.6 ± 1.9, the same within the spread; 5 ns is kept |
| `sampling.production_ns` | 10 ns per lambda window | default of OpenFE's ABFE protocol. A3FE and Boltz-ABFE use 5 ns. With 5 ns the lambda window with the fewest independent samples of a TYK2 complex leg held about 29 (11 of 55 legs reached the 50 that Mey et al. 2020 recommend for MBAR); see protocol.md, "Checks of the analysis". The two examples and the benchmark sets set 5 ns (the owner's choice, 2026-11-20); a set runs with the settings of its example (`src/cufep/benchmarks/registry.yaml`) |
| `sampling.repeats` | 3 | the owner's decision of 2026-12-05, after both full benchmark sets were run with three calculations of 5 ns per compound (plan `docs/plans/2026-11-30-abfe-accuracy.md`, records of 2026-12-03 and 2026-12-04). OpenFE's default is 3 (`protocol_repeats`), and the Felis paper (Ding et al., arXiv:2603.22274 v3) averages three calculations per ligand. Measured, RMSE after removing the mean error, the mean of three against each calculation alone: TYK2 0.88 against 1.00 to 1.43, A2A 1.73 against 1.65 to 2.12; Kendall tau 0.43 against 0.23 to 0.47 and 0.37 against 0.29 to 0.40. The binding free energy of a compound is the mean of its repeats and the reported uncertainty the standard deviation over them; with one repeat it is the standard error of that calculation. A relative calculation runs one per edge (`docs/rbfe.md`); the smoke tier of `cufep benchmark` runs one. Until 2026-12-05 the default was 1 (one calculation per compound) |
| `restraints` search settings and force constants, `alchemy.softcore_alpha` | as listed | defaults of OpenFE's ABFE protocol. `force_constants: auto` takes kT / sigma^2 of each restrained coordinate instead, as A3FE and SOMD2 do: over the frames the restraint is made from, which are those of the pre-equilibration for `selection: auto` and `manual` and the analysed frames of the MD for the restraint for `selection: interactions`. Anchors are held to OpenFE's check_angle_not_flat once, with the force constants the restraint gets (10 kT is 44 degrees from a straight line at 20 kcal/mol/rad^2, 22 at 80, 11 at 320): of every frame, of the configuration the run starts from, of the prepared pose of given anchors and of the reference angles of the restraint themselves. A candidate that breaks it is passed over, and given anchors that do are refused. The six coordinates of a restraint are measured as its force measures them: every displacement between two of its six atoms by OpenMM's periodic rule. On TYK2 ejm_31 (three repeats each) the two gave the same binding free energy within the spread of the repeats (-10.6 ± 1.9 and -10.8 ± 1.2 kcal/mol), so the fixed values of OpenFE stay the default |
| anchors of the Boresch restraint | OpenFE's rules | Two of the conditions of OpenFE's `EvaluateBoreschAtoms`: theta_A and theta_B stay, in every frame, where their restraint energy is at least 10 kT from that at 0 and at 180 degrees (`check_angle_not_flat`, 22 degrees with the default force constant), and anchors whose H2-H1-H0-G0-G1-G2 have three in a row on a straight line (|cos| of their bond vectors above 0.9, `is_collinear` from Yank) in every frame are refused. Rules of cuFEP's own of earlier versions (the same margin for the two other angles; 30 degrees in the last frame) are gone (owner, 2026-11-20). OpenFE's limits on the dihedrals and on the variances were never part of cuFEP |
| `restraints.selection` | interactions | the owner's choice (2026-11-21): the anchors of the restraint are chosen from the interactions between protein and ligand in unrestrained MD of the complex (the rows below). `auto` is the search of OpenFE's protocol, the default until then: the benchmark run of commit 3b45bfe and the example results recorded before 2026-11-21 were made with it, the benchmark results recorded now (`benchmarks/results/` in the tree of commit 773cb0f, the run of commit e77a6c5 of 2026-11-22) with `interactions`. A restraint of one selection is not used by a run of another |
| `restraints.selection: interactions`: the MD (`restraints.interactions.trajectories`, `length_ns`, `discard_ns`, `frame_interval_ps`) | 4 trajectories of 3 ns, the first 1 ns left out, a frame every 10 ps | The method of Ding, Liu, Wang, Xia, Wang and Yan, "Development and large-scale benchmarks of a protein-ligand absolute binding free energy toolkit", arXiv:2603.22274 v3. Sec. 2: "We run an unrestrained molecular dynamics (MD) simulation in the isothermal-isobaric (NPT) ensemble and use the resulting trajectory to determine the anchor atoms and their reference geometries." Sec. 2.4: "Boresch restraint anchors are selected from four concurrent NPT trajectories at the target temperature. Each trajectory is 3 ns long, with frames saved every 10 ps. The first 1 ns of each trajectory is discarded, and the remaining frames are combined for anchor selection." As in the paper, which minimises and starts them at once, the trajectories start from the pose that was given; cuFEP's own is what lies between: the heavy atoms of protein and ligand are held by position restraints while the solvent and the box settle (0.25 ns NVT and 0.5 ns NPT; with a bilayer that cuFEP has just built 0.25 ns NVT, 1.0 ns NPT and then `membrane.equilibration_ns`, 10 ns, all of it with these atoms held), and no free MD precedes the trajectories (the owner's decision of 2026-11-21: the first version of this selection started them from the end of 5 ns, or for a bilayer 10 ns, of free MD, and two runs of the A2A example then chose their restraints from two different states of the ligand, ALA 59 and ASN 253). The trajectories differ by their random numbers only; they are a plain MD of the leg and run by the settings of the YAML that every plain MD of the leg has (`backend`, `thermodynamics`, `dynamics`, `resources`, the seed), on the backend of the leg with its fallback; the frames of the first part are left out by their time, which at 4 fs is 100 of the 300 frames of a trajectory. The alchemical run starts from the end of the pre-equilibration as with every selection, which here is the pose that was given (the source starts it from the minimised input too) |
| `restraints.interactions.min_frame_fraction`, `angle_range_deg`, `fallback_frame_fraction`, `fallback_cutoff_nm` (what decides) | 0.40; 45 to 135 degrees; 0.15; 1.0 nm | Sec. 2.1 of the same paper: "Candidate interactions are grouped by ligand anchor atom, protein residue, and interaction type, and retained if they occur in at least 40% of the analyzed frames." "Candidates are retained only if the L1-L2-L3 and P1-L1-L2 angles each lie within 45 to 135 [degrees] in at least 40% of all analyzed frames. These qualifying frames are counted within the merged interaction frames for the candidate." "If no interaction candidates survive filtering, or if they yield no valid anchor set, the algorithm falls back to a distance-based method. [...] For each frame, the closest pair of a selected ligand atom and a protein backbone atom is identified using minimum-image distances, with a 1.0 nm cutoff. [...] Candidate residues must account for at least 15% of the analyzed frames. Anchor triples undergo the same geometric filtering, using a 15% frame threshold." "Frame-count thresholds are rounded down to integers in both selection methods. If the distance-based method also yields no valid anchor set, the calculation stops with an error." So does cuFEP, before anything is sampled; a ligand without three bonded heavy atoms that can be guest anchors is refused before any MD, because neither method can give it anchors. The atoms: "Protein anchors are drawn from the N, C-alpha, and C backbone atoms of a single candidate residue, with all six orderings evaluated. The first ligand anchor, L1, is selected from the interacting atom or atoms within three bonds of it. Eligible L1 atoms are heavy atoms with at least two heavy-atom neighbors, excluding sulfonyl sulfur and oxygen atoms and carboxyl oxygen atoms. L2 is a nonterminal heavy atom bonded to L1, and L3 is a distinct nonterminal heavy atom bonded to L2." A threshold is the fraction of the frames that are analysed, rounded down, with the fraction taken as the shortest decimal that is the number the configuration holds (0.29 of 800 frames is 232; the source multiplies two binary numbers, which gives 231 there). The distance method looks for the nearest pair among every atom named N, CA or C of the protein, those of caps included, as the source does: a frame whose nearest atom belongs to a residue without the three anchors is a frame of no residue. A configuration in which one of the two thresholds would be no frame (fewer analysed frames than one over the fraction) is refused before anything is written: every interaction that occurs at all would be kept. The paper only rounds down; the refusal is the owner's decision (2026-11-21) |
| the ranking of the candidates (`stable_structure_fraction`, `second_interaction_ratio`, and constants of `cufep.alchemy.interaction_anchors`) | 0.5; 0.6; the constants of the source | The paper gives the order of what counts and two numbers: "We prioritize protein residues that maintain stable secondary structures, specifically alpha-helices, 3-10-helices, pi-helices, extended strands, or beta-bridges, in more than 50% of trajectory frames." "Candidates are ranked by the frequency with which the P1-L1-L2 and L1-P1-P2 angles lie in this range, with penalties for larger mean deviations from 90 [degrees]. The score also favors protein residues with stable secondary structure. A further bonus is applied to residues with at least two retained ionic, cation-pi, hydrogen-bond, or halogen-bond interactions. This bonus requires the second-most-frequent interaction to occur more than 60% as often as the most frequent interaction. Interaction priorities decrease from ionic interactions to cation-pi interactions, hydrogen bonds, halogen bonds, and aromatic stacking interactions. Ties are resolved by sorting based on atom indices." It gives no formula. The numbers are those of the published source of the paper (github.com/ByteDance-Seed/felis at commit d6dff91, `felis/protocols/boresch/anchor_scoring.py`, `anchor_constants.py`, `anchor_ligand.py`, `anchor_expand.py`, `anchor_distance.py`; no code of it is in cuFEP, `docs/LICENSING.md`): the count of frames of each of the two angles, multiplied by 1 while the two mean deviations from 90 degrees add up to 40 degrees or less and by 0.7 from 60 degrees on (a straight line between), raised by 3 levels for a stable residue, in 50 levels of max(10, frames // 50) frames below the largest count; plus the weight of the interaction (ionic 0.9, cation-pi 0.7, hydrogen bond 0.6, halogen bond 0.4, stacking 0.1) and 7 for the bonus; compared in hundredths. The distance method ranks by the two counts together in steps of 2% of the frames, then by the deviations. L1 is the first suitable atom in the order: the interacting atom, then the atoms one, two and three bonds away, those equally far in the order in which a breadth-first walk reaches them (the atoms bonded to an atom by ascending number; the source walks through a set there, whose order is not defined); the atoms that are never L1 are those of the patterns `[#16](=O)=O`, `C(=O)[O!R]` and `C(=O)[O-]` (the second also covers the oxygens of an ester outside a ring); "nonterminal" is an atom with more than one bonded atom, hydrogens counted. These constants order candidates and are no settings; they decide nothing by themselves. cuFEP's own, where the source leaves the order open: among the atoms equally far from an interacting atom, the walk goes through the atoms bonded to each atom by ascending number (the source walks a set there), so that the first suitable one is the first the walk reaches, not the one of the lowest number; and equal scores are ordered by the atoms of the anchors in both methods |
| the interactions (ProLIF) and the secondary structure of `restraints.selection: interactions` | ProLIF 2.2.3; DSSP of MDTraj | "ProLIF is used to characterize specific protein-ligand interactions." As in the source (`felis/external/prolif_tools.py`): the ten interactions HBDonor, HBAcceptor, Anionic, Cationic, XBAcceptor, XBDonor, CationPi, PiCation, EdgeToFace and FaceToFace, every occurrence, for the residues within 6.0 A, with ProLIF's own geometric parameters; an interaction belongs to the first ligand atom ProLIF names for it; the ligand with the chemistry of the SDF and RDKit's aromaticity. Differences, cuFEP's own: the ProLIF of the image is the unpatched release pinned in `docker/environment.yml` (the source patches 2.0.3 so that a charged atom bonded to one of the opposite charge is no ion; 2.2.3 has that in its own patterns, and no longer takes a backbone nitrogen for a hydrogen-bond acceptor); residues are told apart by their index in the topology (the source keys them by name and number, which two chains can share); the angles are measured with the ligand in the periodic image next to the protein, that of its nearest protein atom (the source measures them as the coordinates were written), and the distance method measures to the nearest image in any cell; the five secondary structures of the paper are counted by the DSSP of MDTraj (the source uses the DSSP of MDAnalysis, which tells helix, strand and loop apart only) |
| reference values and force constants of a restraint from interactions | the centre of the fullest of 20 bins; `restraints.force_constants` | The paper says that the trajectory determines "the anchor atoms and their reference geometries" and not how. The source (`filter_mask_histogram_plot.py`, `find_ideal_geometry.py`, `main_boresch_restraints.py`): over the frames in which both anchor angles lie within 45 to 135 degrees, a histogram of 20 bins per coordinate (0 to 180 degrees for the angles, -180 to 180 for the dihedral angles, the range of the data for the distance) and the centre of its fullest bin, rounded to 0.1 degree and 0.001 nm. cuFEP's own: the anchors that are chosen also pass the two rules of OpenFE that every restraint of cuFEP passes (the row above), over the analysed frames and at the configuration the alchemical run starts from; a candidate that does not is passed over and the result says how many were. The force constants and the form of the restraint stay those of `restraints.force_constants` (10 kcal/mol/A^2, 80 kcal/mol/rad^2, harmonic in all six coordinates). The paper: "For the harmonic distance and angle terms, the force constants are 2 kcal/mol/A^2 and 80 kcal/mol/rad^2, respectively. For the cosine-based dihedral term, the force constant is 80 kcal/mol." The distance constant of the paper is set with `force_constants: custom` and `k_r_kcal_per_A2: 2` Where the source is silent, cuFEP's own: a candidate without one frame in which both anchor angles are in range has no reference values and is passed over for the next one, as a candidate that breaks one of OpenFE's two rules is; the configuration the alchemical run starts from is held to the rule of every frame (the flat angle) and must define the dihedral angles, and the rule of a trajectory (not on a line in every frame) is asked of the analysed frames. The force constants stay those of `restraints.force_constants` for this selection too, 10 kcal/mol/A^2 for the distance where the source uses 2 (the owner's decision of 2026-11-21, on these numbers from the free frames of four runs of the examples: the distance fluctuates by 0.18 to 0.23 A, against a width of 0.24 A of the restraint with 10 and 0.54 A with 2; turning on the restraint in the bound state costs 1.5 to 2.5 kcal/mol, of which the distance term is 0.12 to 0.21 with 10 and 0.03 to 0.06 with 2; the angles and dihedral angles, 80 in both, are the rest) |
| distance of the ligand from its input pose | a number, no level | reported with the result of the complex leg (`ligand_rmsd_from_input_A`), as OpenFE reports the ligand RMSD without a limit. It is measured for every `restraints.selection` over the free MD that selection has (the second half of the frames of the pre-equilibration for `auto` and `manual`; for `interactions`, whose pre-equilibration holds the pose, the analysed frames of the four trajectories, of which at most 200 are taken, evenly spaced (800 analysed frames give 200; fewer than 200 are all taken), and all of those counted), superposed on the backbone atoms (N, CA, C) within `restraints.host_max_distance_nm` + 0.5 nm of the centre of the ligand's heavy atoms in the first frame (the binding site of the search of `selection: auto`), or on all C-alpha atoms if those are fewer than 12, so that setting changes this number under every selection. `restraints.pose_rmsd_warning_nm` of earlier versions (a warning above 0.3 nm, a level of cuFEP's own) is read with a notice if it holds 0.3 and refused otherwise |
| `sampling.gamd.enabled` | false | Opt in to selective dihedral Gaussian accelerated molecular dynamics (GaMD). [Miao, Feher and McCammon 2015, Appendix A](https://doi.org/10.1021/acs.jctc.5b00436) gives the dihedral boost option (`igamd = 2`) and lower threshold (`iE = 1`). Applying it independently to these regions and scaling it along the alchemical path are cuFEP choices. |
| `sampling.gamd.sigma0_kcal_per_mol` | 6 kcal/mol | The default for `sigma0D` in the same Appendix A. Equation 9 uses this value to limit the estimated width of the boost distribution in each region. It places no bound on individual boosts. |
| `sampling.gamd.calibration_ns` | 1 ns | cuFEP's choice per intermediate window. Discard 100 ps and take an energy after every complete 0.5 ps interval, rounding times to MD steps. At least two observations are needed for a nonzero variance. The original paper uses 2 ns of initial MD for a single system and updates the statistics during equilibration. cuFEP freezes them before sampling the window. |
| `sampling.gamd.pocket_cutoff_nm` | 0.4 nm | cuFEP's choice matching the radius of the default REST2 region in the ABFE complex. A protein residue joins the pocket if any of its heavy atoms is within that distance of a ligand heavy atom in the prepared structure. The pocket and ligand each have their own boost. |
| `sampling.rest2.scale` | 1.5 (447 K at 298 K) | A torsion barrier E is crossed at a rate proportional to exp(-E / (kT x scale)). With 1.5 a barrier of 6 kcal/mol, which takes nanoseconds to cross at 298 K, is crossed about 30 times as often, while an amide bond (16 kcal/mol or more) stays 18 kT high. The scale must stay below the point where amide bonds isomerise: with 2.5 (745 K) the solvent legs of five TYK2 ligands ended with a cis amide in 6 to 15 of their 21 windows, none without REST2, and three of the five binding free energies moved 4-5 kcal/mol away from experiment (`spikes/m10_amide_isomers.py`). SOMD2's own default is 1.0 (off) |
| `sampling.rest2.residues` | none | named as in the input PDB: residue number, with the chain of the input and the insertion code where needed (`"B:898A"`). The preparation gives every peptide segment a chain of its own (A, B, ... in order) and records which chain of the input it came from (`input_chains` in `prep/prep.json`); a number that two chains of the input have must be given with its chain. Prepared systems of an earlier version have no such record and are refused when residues are named |
| `sampling.rest2.region` | pocket | the owner's choice (2026-11-20), for both examples too. The hot region of the complex leg holds the ligand and the protein residues with a heavy atom within `pocket_cutoff_nm` (0.4 nm, cuFEP's own choice) of a heavy atom of the ligand in the prepared structure; the default of SOMD2 is the ligand alone (`ligand`). One calculation of each example with it (ALS threshold 0.18, 5 ns of production per window) gave -8.94 ± 0.77 kcal/mol for TYK2 ejm_31 (experiment -9.54) and -11.95 ± 0.73 for A2A 4e (experiment -12.07); one run each, and runs of a complex leg differ among themselves by more than these errors (protocol.md, "REST2"): the full benchmark runs of commit 3b45bfe with the same settings gave -9.84 ± 0.33 and -18.91 ± 0.52, those of commit e77a6c5 with the defaults of 2026-11-22 (the restraint from interactions, the complex leg from 30 windows) -10.08 ± 0.37 and -13.50 ± 0.34 (`benchmarks/results/` in the tree of commit 773cb0f) |
| `sampling.relocation_mc.enabled` | false | Water relocation moves, RelocationMC of Ding et al. (arXiv:2603.22274 v3, "RelocationMC water-sampling protocol" and the appendix "RelocationMC workflow and acceptance-ratio derivation"; protocol.md, "Water relocation moves"), in the complex leg as in the paper ("Felis applies RelocationMC only to the protein-ligand leg"). The move, its acceptance ratio and the update of the velocities are the paper's; the energies of the trial poses and the scores are a stand-in of cuFEP's own, because OpenMM gives no energy per molecule, and the acceptance uses the potential energy of the simulation, so that the moves keep the distribution of the state they are made in. A water with a virtual site (OPC) is moved as one body with it. Off by the owner's decision of 2026-11-23, after one calculation each with the moves (4096 trial poses, half of the anchors in the sphere; TIP3P): 4k -16.61 ± 0.37 kcal/mol (without them -14.49, -13.07, -16.50; experiment -11.54) and ejm_49 -11.42 ± 0.52 (without -11.84, -8.92, -9.40; experiment -7.75) (plan `docs/plans/2026-11-22-accuracy-causes-and-fixes.md`) |
| `sampling.relocation_mc.interval_ps`, `trial_poses` | 4 ps; 16384 | The paper: "The production configuration uses K=16384 candidate poses and attempts one relocation every 1000 integration steps, corresponding to 4 ps." cuFEP attempts the move after the MD of the iteration in which a multiple of the interval was passed (an iteration is 2.5 ps): the same number of attempts. The paper evaluates the K poses on the GPU, and so does cuFEP: its stand-in is computed by kernels of its own on the CUDA device of the Context (CuPy; `GpuStandIn` in `src/cufep/sampling/relocation_mc.py`). The first version computed it by NumPy and SciPy on a processor core, 0.9 to 1.4 s for one proposal with 1024 to 4096 trial poses on the stored A2A complex leg of 4k (73 thousand atoms), which made a leg several times slower and was replaced on the owner's order of 2026-11-23; that function stays as the reference of the tests and for platforms without CUDA. The kernels give the same numbers to rounding (`tests/gpu/test_gpu.py`) and take about 14 ms for one proposal with 4096 trial poses in a water box of 70 thousand atoms (the proposal alone, next to a Context of stock OpenMM) |
| `sampling.relocation_mc.inner_fraction` | uniform | The paper: "RelocationMC next draws K independent candidate anchors uniformly from the complete periodic box ... The candidates are classified as inner or outer after they are generated", with the weights "w_i = exp(-beta u_i) / h_0(i), where ... h_0 is the whole-box translation and Haar-orientation proposal density. Because h_0 is constant for all candidates, it cancels". A number is cuFEP's own: that share of the anchors is drawn uniformly in the sphere and the rest uniformly outside it, and h, which then differs between the two regions, stays in the weights. The reason: the sphere of 4k (radius 0.80 nm) is 0.3 % of its cell, so of 16384 uniform anchors about 50 fall into it, and a move into the sphere chooses among those. At the decoupled end of that leg, from the configuration its window started with (16 waters in the sphere), with half of the anchors in the sphere: 3 of 307 moves into the sphere and 0 of 293 out of it were accepted (1024, 2048 and 4096 trial poses together, 200 moves each); with the 16384 uniform anchors of the paper 0 of 102 and 0 of 98 (`spikes/m26_relocation_acceptance.py`, the stand-in on the processor). The same measurement with the kernels on the GPU, 200 moves each: 4096 poses, half in the sphere, 1 of 105 into the sphere and 1 of 95 out of it; 16384 poses, half in the sphere, 2 of 91 and 3 of 109; 16384 uniform, 0 of 110 and 0 of 90. Not established: which share and which number of poses equilibrate the water of a window fastest for their cost |
| `sampling.relocation_mc.radius_margin_nm` | 0.3 nm | The paper: "R_in = 1/2 max abs(r_i - r_j)_MI + 0.3 nm, where i and j are ligand heavy atoms in the minimized bound pose and MI denotes the minimum-image distance. The radius remains fixed during sampling, and the sphere is centered on the minimum-image geometric center of the ligand heavy atoms." cuFEP takes the prepared pose for the radius |
| `sampling.gcmc.enabled` | false | Grand canonical Monte Carlo of water in a sphere around the ligand, in the complex leg (protocol.md, "Grand canonical moves of water"). Water molecules are inserted into the sphere and deleted from it with the acceptance of the Adams formulation (Ross et al., J. Chem. Theory Comput. 2017, 13, 6373, eq 1 and 2: "P_insert = min[1, 1/(N+1) exp(B) exp(-beta dE_insert)]", "P_remove = min[1, N exp(-B) exp(-beta dE_remove)]"), with B at equilibrium with bulk water (eq 7: "B_equil = beta mu'_sol + ln(V_sys / V°)"). The number of particles of the System does not change: a deleted water stays as a ghost without nonbonded interactions (grand, Samways et al., J. Chem. Inf. Model. 2020, 60, 4436; its code: "This is to avoid changing the number of particles throughout a simulation. Instead, we can just switch between 'ghost' and 'real' waters"). The leg has no barostat (Ross 2017: "the volume must remain constant. This is so that the simulations correctly sample the grand canonical (muVT) ensemble"; grand stops with "GCMC must be used at constant volume"). cuFEP's own, where the sources are silent or do it otherwise: the ghosts are waters of the prepared system, those farthest from the ligand, switched off from the pre-equilibration on (grand adds molecules); the cell is fixed at the cell of the last configuration of the pre-equilibration, as grand's examples go on from the last frame of an MD at constant pressure (until 2026-11-28 the mean cell of its second half, every molecule shifted whole into it, in which the molecules of a bilayer whose cell still drifted overlapped; a leg that has run under that rule stays in its cell); an inserted water keeps the velocity of its centre of mass and its velocities relative to it are turned with the molecule (grand sets positions only); a water with a virtual site is switched and placed as one body (grand takes TIP3P only); the leg in each lambda window makes the moves in the state of that window, every replica carries the list of its waters through the exchange, and the term of the chemical potential is the same in every window and cancels in the exchange and in MBAR (the sources read do not treat an alchemical path with the moves). Off: no calculation of a benchmark set with the moves is recorded yet. Not together with `sampling.relocation_mc`, `analysis.lrc: isotropic` or `membrane.complex_leg: water` |
| `sampling.gcmc.interval_ps`, `attempts`, `batch_size` | 4 ps; 2500; 1000 | Melling et al., J. Chem. Theory Comput. 2023, 19, 1050: "GCMC moves were run in batches of 20, with the batches separated by 4 ps of MD sampling", and of single insertions and deletions: about 1 in 10,000 is accepted in bulk water. So that a move changes the sphere, its trials are evaluated in batches with an approximate potential, the scheme of Ross et al., J. Chem. Theory Comput. 2020, 16, 6061, as the white paper of loch (OpenBioSim) states it (the paper itself and Gelb's could not be obtained): "a move consisted of 10000 attempted random insertions and deletions, with a batch size of 1000 trials"; of a batch the first accepted trial is applied and the count of attempts goes on from it; the trial that passed is tested again with the full potential, "min(1, exp[-beta((U(j) - U(i)) - (U'(j) - U'(i))])" (after Gelb, J. Chem. Phys. 2003, 118, 7747), and "If a candidate is found to fail the full potential correction criterion, the process continues to the next candidate from the batch". cuFEP's own: the approximate potential is the stand-in energy of the water relocation moves (Lennard-Jones and reaction-field Coulomb within the cutoff, on the GPU of the Context), the full potential the potential energy of the simulation in the state of the replica; and 2500 trials for a move, a quarter of loch's example. The reason: every trial that is made costs a change of the parameters in the Context, and in the complex leg of 4k (A2A) 10000 trials made 1.3 changes of the sphere per move where the ligand is coupled and 16 where it is decoupled, more than the 14 waters the sphere then holds; a quarter of them still changes the sphere in every third move at the coupled end and four times per move at the decoupled end. Not established: which numbers equilibrate the water of a window fastest for their cost |
| `sampling.gcmc.radius_margin_nm` | 0.3 nm | The sphere of the water relocation moves (`sampling.relocation_mc.radius_margin_nm`): centred on the geometric centre of the heavy atoms of the ligand, which it follows as grand's sphere follows its reference atoms, with half the largest distance between two heavy atoms of the ligand in the prepared pose plus this as radius. The sources give radii for single systems (4.2 to 6 A around two reference atoms) and no rule; the choice is cuFEP's own |
| `sampling.gcmc.ghost_waters` | auto | The number of waters that are ghosts at the start. grand's and loch's examples use 10, 15 and 50 and give no rule; with none left grand stops ("No ghost water molecules left, so insertion moves cannot occur - add more ghost waters"), and so does cuFEP. auto, cuFEP's own: as many as the sphere would hold if it were all bulk water, its volume by the standard volume, rounded up |
| `sampling.gcmc.excess_chemical_potential_kcal_per_mol`, `standard_volume_nm3` | auto | mu'_sol and V° of the Adams value (Ross 2017: "mu'_sol is the excess chemical potential of the water in bulk water. For practical purposes, mu'_sol is the hydration free energy of the simulated water model"). grand's defaults for TIP3P are -6.09 kcal/mol and 30.345 A^3, and its code says the value "may need to be changed for specific simulation parameters": grand runs without a dispersion correction and with Lennard-Jones switched off between 1.0 and 1.2 nm. No value is published for OPC. auto takes the values of the water model (`src/cufep/prep/water.py`): TIP3P -6.09 kcal/mol and 30.345 A^3, OPC -8.05 kcal/mol and 30.000 A^3. They were measured with cuFEP's own settings on the cuPotential backend (PME, cutoff 0.9 nm, dispersion correction, 298.15 K, 1 bar; `spikes/m34_water_chemical_potential.py`: one water of a box of 1,386 or 1,384 decoupled in 25 lambda windows of 3 ns, with the tail of its Lennard-Jones, which is the part of the dispersion correction a switched water has in a run; the volume per molecule from 2 ns at 1 bar), two runs each: TIP3P -6.125 ± 0.053 and -6.129 ± 0.049 kcal/mol, 30.319 ± 0.009 and 30.343 ± 0.005 A^3, which is grand's pair within the errors, so grand's pair is used; OPC -8.051 ± 0.068 and -8.046 ± 0.074 kcal/mol, 29.995 ± 0.009 and 30.003 ± 0.006 A^3, cuFEP's own values. Checked: bulk water with the moves in a sphere of 0.8 nm, in a cell at the density of 1 bar, keeps V_sphere / V° waters in the sphere (`spikes/m35_bulk_water_gcmc.py`, 4 ns: TIP3P with -6.125 kcal/mol 70.34 ± 0.26 of 70.67, OPC 71.48 ± 0.17 of 71.46; the waters of the whole cell stayed within 0.4 % of the start, which is within what that number fluctuates by in the grand canonical ensemble of such a cell, 0.7 %). What the error of mu'_sol means for a result: the free energy of the complex leg changes by the error times the number of waters the sphere gains when the ligand is decoupled (the solvent leg, at constant pressure, has no such term), so 0.05 kcal/mol and 7 waters are 0.35 kcal/mol of the binding free energy. `auto` gives these values only to a run under the conditions they were determined at, 298.15 K, 1 bar and a cutoff of 0.9 nm (`BULK_WATER_CONDITIONS` in `src/cufep/prep/water.py`): both numbers depend on the temperature, the pressure and how the interactions are cut, and enter the acceptance of every insertion and deletion, so a run with another `thermodynamics.temperature_K`, `thermodynamics.pressure_bar` or `dynamics.cutoff_nm` is asked for its own numbers when the configuration is read (determined as above), or to switch the moves off. A water model without values needs both numbers here. The result of a complex leg records the two numbers its samples were made with (`water_moves`), and the repeats of a ligand whose complex legs differ in them, or in whether the moves were made, give no binding free energy (protocol.md, "Running again in the same output directory") |
| `lambda_schedule.mode: thermodynamic_length` | (the default mode is `adaptive`) | The windows of `lambda_schedule.windows`, as many per stage, placed at equal steps of the thermodynamic length of the stage, by the rule of Clark, Robb, Cole and Michel, J. Chem. Theory Comput. 2024, 20, 7806 (A3FE), as the source of that program has it (`a3fe/analyse/process_grads.py`, `calculate_optimal_lam_vals` with `er_type="root_var"` and `n_lam_vals`): the root variance of the gradient of the energy with respect to lambda at every simulated value, its trapezoidal integral over lambda, as many equally spaced values of that integral as there are windows, each mapped back to lambda by linear interpolation and rounded to three decimals. cuFEP's own, where the source does otherwise or is silent: the gradient is a central difference of the reduced energies at the candidate lambda values (so the given values must be candidates, and with REST2 the change of the scale along the leg is in it), taken over all samples of a window (the source thins them by their statistical inefficiency); the two ends of a stage stay; and the MD: a first placement at the given values (a walk with `adaptive.walk_ps`, then half of `adaptive.equilibration_ps` and half of `adaptive.window_ps`, recorded) measures the length, and every window then runs the other half at its new value from the nearest window of the first placement, so that a window gets the MD of a window of a precalculation. No window is added or removed: it is not adaptive lambda scheduling, and it is not the method of pull request #16 (windows added by length after that rule; closed unmerged). Not the default: no calculation with it is recorded (plan of 2026-11-30, issue #26). Refused with `lambda_schedule.file` (its windows are used as they are) and for values that are not candidates |
| `lambda_schedule.windows` | complex 30 windows with the restrain stage (25 on the default path, which has none), solvent 14 | default lambda values of OpenFE's ABFE protocol, which uses the same soft-core form and replica exchange |
| `lambda_schedule.adaptive.overlap_threshold`, `candidates` | 0.30 in the complex leg, 0.18 in the solvent leg; 101 | The method and `candidates`: Midgley et al., J. Chem. Inf. Model. 2025, 65, 512, whose threshold is 0.04. 0.18 of the matrix of the stage is the owner's choice (2026-11-20) for both legs, and the default of the solvent leg: with 0.04 the production of the TYK2 and A2A complex legs had neighbouring windows below the overlap of 0.03 of Klimovich et al. (0.024 at vanish 0.75-0.88, which the precalculation had read as 0.096 and 0.073); with 0.10 to 0.18 the lowest overlap in their production was 0.065 to 0.147. The threshold cannot go much higher: an element of the overlap matrix is shared among all windows that overlap, so windows that are close have elements near 1 / (their number) and no added window can raise them. With 0.20 TYK2 legs added windows until `max_windows`, 48 and 32 then (see protocol.md). The complex leg: 0.30 of the overlap of a pair alone (`overlap_matrix`), the owner's choice (2026-11-22) together with the start of that leg (`initial_windows`, where the runs are given); 0.18 of the matrix of the stage until then. In the three runs of the TYK2 example with it the rule added 3 to 5 windows to the 30 of the start and ended with every pair above the threshold (lowest overlap of a pair per stage 0.305 to 0.418). A leg whose threshold is not given has the threshold of the matrix it reads, 0.18 for `stage` and 0.30 for `pair`: the two numbers are the owner's choices above, and that a leg which is only told another matrix takes the number of that matrix is cuFEP's own (review of 2026-11-22: in the matrix of a stage 26, 26 and 27 of the 29 pairs of the default start of the complex leg read at or below 0.30 in the three runs of the TYK2 example, against 6 by the pair alone; only pairs at an end of a stage read above it, the largest 0.333 among the 784 pairs recorded in the nine runs. From that start, harmonic windows went to `max_windows` with 0.30 on the matrix of the stage: `test_a_leg_that_is_only_told_its_overlap_matrix_gets_the_threshold_of_that_matrix`). The solvent leg with `pair` and 0.30 has not been run. Each of the two settings is one value for both legs or one per leg |
| `alchemy.softcore_b` | 1 | The soft-core of the Lennard-Jones interaction between the ligand and its environment is U = lambda 4 eps x (x - 1) with x = 1 / (alpha (1 - lambda)^b + (r / sigma)^6): the generalised form of Pham and Shirts 2011 (eq. 13) in the parameters of openmmtools, with a = 1 and c = 6. b = 1 with alpha 0.5 is the default of OpenFE's ABFE protocol (`softcore_alpha: float = 0.5`, `softcore_a: float = 1.0`, `softcore_b: float = 1.0`, `softcore_c: float = 6.0` in its `AlchemicalSettings`) and what cuFEP always ran. b = 2 is the radius of Ding et al., arXiv:2603.22274 v3: "r_eff^6 = r_ij^6 + alpha (1 - lambda_vdW)^2 sigma_ij^6", "the softcore parameter is alpha = 1"; set `softcore_alpha: 1.0` with it for their form. The repulsion of a fully overlapping pair, lambda 4 eps (1/a^2 - 1/a) with a = alpha (1 - lambda)^b, then falls faster as lambda falls: for eps 0.12 kcal/mol it is 4.9, 1.6, 0.5, 0.14 and 0.02 kT at lambda 0.5, 0.4, 0.3, 0.2 and 0.1, against 4.9, 2.5, 1.3, 0.6 and 0.2 kT with b = 1 and alpha 0.5. Where cuFEP differs from that paper: there the soft-core is applied "to every non-exception vdW pair that contains at least one ligand atom, including intramolecular ligand pairs"; cuFEP applies it between the ligand and its environment and keeps the Lennard-Jones interactions inside the ligand. Adaptive lambda scheduling places the windows for either form. Not yet run on a benchmark set |
| `alchemy.annihilate_electrostatics` | false | Whether the electrostatics inside the ligand go with its charges. false (decoupled): every pair of ligand atoms keeps its Coulomb energy at all lambda values; cuFEP's own choice from its start. true (annihilated): the rule of openmmtools' `AbsoluteAlchemicalFactory` with `alchemical_pme_treatment='exact'`, which OpenFE's ABFE protocol sets together with `annihilate_electrostatics=True` (both fixed in `openmm_afe/base_afe_units.py`); with exact PME openmmtools has nothing else ("Decoupled electrostatics is not supported with exact treatment of Ewald electrostatics."). Its rule, read in `_alchemically_modify_NonbondedForce`: the charge of every alchemical atom is zero in the `NonbondedForce` and comes back through an offset scaled by `lambda_electrostatics`, so the pairs of alchemical atoms that are not exceptions, and their periodic images, interact with lambda^2; the charge product of an exception between alchemical atoms (the 1-4 pairs) is zero and comes back through an offset scaled by the same parameter, so it is linear in lambda; the Lennard-Jones interactions inside the ligand are not scaled (`annihilate_sterics=False`, OpenFE's default). cuFEP gives the same energies at every lambda (`test_annihilated_electrostatics_follow_the_rule_of_openmmtools`) by another construction, because all its ligand pairs are exceptions: their charge products are zero and a force of the main force group holds the Coulomb energy of each pair, times lambda for an exception of the force field and times lambda^2 for the others. With REST2 each carries the factor of a pair of two hot atoms (cuFEP's own: openmmtools has no REST2). The decoupled ligand then has no electrostatics of its own, in both legs: the two legs of a ligand are run with the same value, and a ligand whose legs differ in it gets no binding free energy. With the electrostatics kept, the decoupled ligand keeps its internal hydrogen bonds, and the barriers they make, in every lambda window. Not yet run on a benchmark set |
| `alchemy.restraint_schedule` | staged | How the Boresch restraint comes on along the complex leg (`src/cufep/alchemy/paths.py`). `sequential`: in a stage of its own before the ligand is decoupled, as OpenFE's ABFE protocol and cuFEP from its start. `staged`: the bound leg of Table S1 of the Supporting Information of Wu, König, Boresch and Cossins, J. Chem. Theory Comput. 2025, 21, 8330 (64 rows; columns Coul, vdW, angle/bond, dihedral). Read from the table: Coul rises from 0 to 1 in rows 0 to 20 in steps of 0.05; vdW from 0 to 1 in rows 20 to 63; the column dihedral is 0.01 in row 1 and rises geometrically to 1 in row 31; the column angle/bond is 0.01 in row 32 and rises geometrically to 1 in row 63. Coul and vdW are what is removed (q = 1 - Coul, v = 1 - vdW); dihedral is the coefficient of the three dihedral terms of the restraint and angle/bond that of its distance. The two angles of the restraint take the column dihedral (cuFEP's own, the owner's decision of 2026-12-17, issue #37; the first version of the path, until PR #39, gave them the column angle/bond): a dihedral is not defined where an angle of its four points is 0 or 180 degrees, and its force grows without bound as an angle comes near a straight line. In ejm_54, in each of the 9 fatal GPU errors of the run the first worker to report the error held the replica nearest to a straight line among the replicas joined to the clients of that GPU (5 to 30 degrees from a line, in states with the dihedrals on and the angles off; the nearest of the other replicas 30 to 56 degrees; in six of them replica 44). Replays showed near-collinear restraint angles (a replica 13 degrees from a line became non-finite in 1 of 4 replays on stock OpenMM; 16 replays on the plugin stopped no kernel). We introduced the angle restraints earlier to reduce this risk. The failing replica and the sequence leading to error 719 remain unconfirmed: NVIDIA's MPS does not say which client caused an error, and a worker runs its replicas one after another (`spikes/m73_fault_events.py`, `spikes/m70_replay_failures.py`, the plan `docs/plans/2026-12-17-plugin-fault.md`; the owner's reviews of 1e5f569 and 2728474). With the angles at the coefficient c of the dihedrals, an angle of reference value theta0 and force constant k is held from 0 degrees by c k theta0^2 / 2 and from 180 degrees by c k (180 - theta0)^2 / 2; with theta0 112.5 degrees the barrier to 180 degrees is 0.36 of that to 0 degrees. For the replica nearest to a line in each of the 9 errors of ejm_54 (k of `restraints.force_constants: openfe`, 298.15 K, `spikes/m73_fault_events.py`) the barrier on the side the angle was near is 12.7 to 92.4 kT (16.4 to 89.0 for the six near 0 degrees, 12.7, 14.9 and 92.4 for the three near 180 degrees), where version 1 had none; on the other side 5.9 to 256.7 kT. That is less than OpenFE's 10 kT for the anchors in some windows only: at 180 degrees where c is below 0.107 (5.9 kT in state 13, c 0.0631), and on both sides where c is below 0.038, as in the first states of discharge. This is no bound for every window, both sides and every ligand. Row 31 is (q, v, dihedrals and angles, distance) = (0, 0.7077, 1, 0), row 32 (0, 0.6836, 1, 0.0100). The solvent leg has the 48 rows of the free leg of the table (Coul in rows 0 to 23, vdW in rows 23 to 47). The force of the restraint is the same in three parts, each with its coefficient: with all equal its energy and forces are those of the one force (`test_the_restraint_in_parts_is_the_restraint_when_all_coefficients_are_equal`). `synchronous`: the whole restraint times the progress t of the leg, on the charges and Lennard-Jones interactions of the same 64 rows; the schedule of the LDDM method (Bian, Shao, Chipot, Cai and Fu, Nat. Comput. Sci. 2025, 5, 621: "the ligand appearing/vanishing in the binding site while restraints ... simultaneously vanish/appear"), whose own lambda ranges (electrostatics over 0 to 0.5, Lennard-Jones over 0.3 to 1) overlap and are not taken, since cuFEP has the charges gone before the soft-core starts. What the sources do not say and cuFEP sets: the Supporting Information of Wu et al. gives neither the length of a window nor a rule for REST2 (the scale along the leg is cuFEP's rule for the stages of the leg), and there is no main text at hand; between two rows every coefficient is linear in t = i / (N - 1); the reference table of a `sequential` leg is six evenly spaced rows of the restrain stage followed by the 64 rows (the table has no stage for the restraint). Not yet run on a benchmark set |
| `alchemy.torsion_softening` | rotatable | `rotatable`: the proper torsions about the rotatable bonds of the ligand are scaled by a = 1 - t in both legs, t the progress of the leg; the column Torsion of the free leg of Table S1 of Wu et al. (i / 47 in row i of 48). The bonds are chosen once on the graph of the heavy atoms of the prepared ligand by the two patterns that issue #34 gives as the rule of Wu et al. (`src/cufep/alchemy/torsions.py`; not checked against the main text, which is not at hand): the bond between the second and third atom of `[!#1]~[!$(*#*)&!D1]-!@[!$(*#*)&!D1]~[!#1]`, without the N-C bond of `[NX3][CX3](=[OX1])[#6]`, each bond once. They select 67 bonds in the 16 TYK2 ligands and 37 in the 17 A2A ligands of the benchmark sets. Every Fourier term of every proper torsion about such a bond, also one that ends in a hydrogen, goes once into a force scaled by a (and by the REST2 factor s, as every proper torsion of the hot region); impropers, bonds of rings and the protein are not touched. cuFEP's own, where the table says nothing: the bound leg of the table has no Torsion column, and a = 1 - t is taken there too, so that both legs end in the same ligand; the Lennard-Jones and 1-4 interactions inside the ligand are kept (the table's method is said by issue #34 to remove more at its decoupled end; without the main text that rule is not implemented). The legs of a ligand must agree in the setting (`CYCLE_CONDITIONS`). Not yet run on a benchmark set |
| `restraints.type` | boresch | `boresch`: six harmonic terms between three atoms of the protein and three of the ligand (Boresch et al. 2003; OpenFE's ABFE protocol). `lddm`: a restraint on the same six degrees of freedom with springs fitted to the unrestrained complex, after LDDM (Bian, Shao, Chipot, Cai and Fu, Nat. Comput. Sci. 2025, 5, 621; read: the submitted manuscript, main text and Methods; the Supplementary Information was not at hand). The paper: the coordinates are "three translational and three orientational components. The translational components are described using spherical coordinates, calculated from the vector connecting the centers of mass of the protein and ligand. The orientational components are represented by Euler angles, based on the optimal rotation of the ligand relative to its reference orientation in the native, bound state"; "free-energy profiles are derived from the probability distributions of the collective variables" of "the preliminary equilibration of the protein-ligand complex", and each harmonic restraint comes from "fitting the curve with a quadratic function"; the restraints appear while the ligand vanishes (`alchemy.restraint_schedule: synchronous`); the contribution of the restraints on the unbound side "can be determined analytically using the formula put forth by Boresch et al.". cuFEP's own (`src/cufep/alchemy/lddm.py`): OpenMM has no force for the Euler angles of an optimal rotation, so the six coordinates are Boresch's (r, theta_A, theta_B, phi_A, phi_B, phi_C) between the centres (plain means of positions) of three groups of receptor atoms and three groups of ligand atoms; L0 is all heavy atoms of the ligand, L1 and L2 the two thirds of them farthest out along the first and along the second principal axis of the prepared pose; P0 is all C-alpha atoms of the chain nearest to the ligand, P1 and P2 the two thirds of them farthest out along that chain's first and second principal axis. Which end is L1 and which L2 (P1 and P2) is the order in which the centres are farther from a straight line in the prepared pose, by the larger of the absolute cosines of the two angles the order decides (at L0 and at L1; at P0 and at P1): with the end of the long axis first, L0, L1 and L2 of a long ligand are nearly on a line, which the rule of the anchors refuses. The MD is the one of `restraints.selection: interactions` (the only selection `lddm` is accepted with), its frames later than `discard_ns`; the centre of every spring is the minimum of the fitted parabola. The six centres are held to the two rules every restraint of cuFEP is held to (the row "anchors of the Boresch restraint"), with the force constants the restraint gets. The release of the restraint is the integral cuFEP has for the Boresch restraint (the coordinates have the same measure). A complex leg with this restraint records, without a setting of its own, the six coordinates of the configuration every replica samples, in every iteration and by lambda window, from the same six groups and in the same cell as the force (the row `restraint` of the samples, iterations x lambda windows x 6 in the order r, theta_A, theta_B, phi_A, phi_B, phi_C, in nm and rad; the attribute `restraint_coordinates` of the samples names the order and the units; the lambda windows are in the order of `schedule.yaml`, and the replica that was in a window is the one whose entry of `states` in that row is the window); with it every row says which structure it is of, as with `sampling.record_torsions`. The result of the leg holds `restraint_drift`: per lambda window the number of iterations of the production that record it and the mean and the standard deviation of q - q0 over them, q0 the centres of the springs stored in `restraint.json`; the difference of a dihedral angle is atan2(sin d, cos d) of d = phi - phi0, and the mean and the spread are those of the differences so taken (issue #34 names the difference, the mean and the spread; taking them of the wrapped differences is cuFEP's own). The numbers carry no verdict, and the record is not a condition of the samples. Samples written before the record hold configurations of the coupled window alone: the drift of that window is made from its stored frames (the atoms of the frames are those of the pre-equilibration of the leg), and every other window, or every window where the frames cannot give the coordinates, says why it has none. Refused with `membrane.complex_leg: water`. Not yet run on a benchmark set |
| `restraints.coordinates` | group_centres | The six coordinates of `restraints.type: lddm` (`src/cufep/alchemy/lddm.py`). `group_centres`: Boresch's six between the centres of groups of atoms, cuFEP's own (the row above), what the type was before there were two. `spherical_euler`: the coordinates of the paper and of its reference program (read in full: BFEE3, github.com/fhh2626/BFEE3, main of 2026-12-12, `templates_namd/configTemplate.py`, `templates_namd/scriptTemplate.py`, `third_party/py_bar.py`, `inputGenerator.py`, `commonTools/fileParser.py`; and Colvars, github.com/Colvars/colvars, master of 2026-12-12, `colvartypes.cpp/.h`, `colvaratoms.cpp`, `colvarcomp_rotations.cpp`, `colvarcomp_distances.cpp`, `colvarcomp_angles.cpp`). Their rule: the heavy atoms of the protein are superposed on their positions in the reference structure by least squares, every atom with the same weight, about the centres of geometry (`centerReference on`, `rotateReference on`, `fittingGroup`; Colvars `calc_apply_roto_translation`); in that frame the vector from the centre of mass of the protein atoms to that of the heavy atoms of the ligand gives r, polar_theta = acos(-y / r) in [0, 180] degrees and polar_phi = atan2(z, x) (`acos(-i2)`, `atan2(i3, i1)` of the unit vector of `distanceDir`; `period 360`); the least-squares rotation of the reference positions of the ligand atoms onto the ligand atoms in that frame, as the quaternion q that Colvars computes (the eigenvector of the largest eigenvalue of the overlap matrix; Coutsias, Seok and Dill 2004), gives euler_theta = asin(2 (q0 q2 - q3 q1)) in [-90, 90] degrees, euler_phi = atan2(2 (q0 q1 + q2 q3), 1 - 2 (q1^2 + q2^2)) and euler_psi = atan2(2 (q0 q3 + q1 q2), 1 - 2 (q2^2 + q3^2)): the rotation is Rz(euler_psi) Ry(euler_theta) Rx(euler_phi), turns about the fixed axes x, then y, then z of the frame. The measure is r^2 sin(polar_theta) cos(euler_theta) (`py_bar.py`: `eulerTheta + 90` and its sine), the whole of the orientations 8 pi^2; the release of the restraint is the integral over it, with the three angles on the whole circle over all of it, and in the limit of stiff springs the formula of `_alchemicalRestraintContributionBulk` (the program has 1661 A^3 for the volume of 1 mol/L; cuFEP 1660.539). The record of a restraint (`restraint.json`) names the coordinates, their version, the order, the units, the conventions and the measure, and holds the atoms, their weights and their reference positions; a record of type `lddm` that names no coordinates is of `group_centres`. Where the sources leave a choice, cuFEP's own: (1) the program has two definitions of the two polar angles; the one with `distanceDir` is taken, the vector between the two centres of mass as the paper says, where the other (what its window sets by default) measures them from the centre of geometry of the protein atoms while r stays between the centres of mass; (2) the protein atoms are the heavy atoms of one chain, the one with the atom nearest to the ligand, where the program takes the user's selection of the protein: OpenMM keeps each molecule in a periodic image of its own, and the superposition is of the atoms as they are written; (3) the weights of the centres of mass are the masses of the prepared System, with `dynamics.hmr_mass_amu` the repartitioned ones (Colvars takes the masses of the engine); (4) the reference structure is the prepared complex (the program: the structure it is given); (5) a distribution with several peaks is fitted at its highest: the samples between the borders of that peak (the rule of the wells of `sampling.record_torsions`), an angle on the whole circle laid out about it; the paper says nothing of such a distribution, and the bins of the fit, half the standard deviation of their samples wide, give the spring of neither peak through the samples of two (0.8 rad and 2.8 kJ/mol/rad^2 for two peaks of 120 kJ/mol/rad^2 3 rad apart, `tests/unit/test_lddm_original.py`); the record of a fit says where the peaks are, which samples were fitted, the fit of every trajectory alone and the largest difference between them; (6) the springs are those of `restraints.force_constants` as for `group_centres`: the reference program's own fit is another rule (`cufep.alchemy.lddm.reference_program_spring`: through three bins of 1 degree or 0.1 A, the fullest and the second on each side, it takes the coefficient of the square of ln(count) / (-kB T) as the force constant, which for exp(-k (q - q0)^2 / 2 kB T) is k / (2 (kB T)^2), kB T in kcal/mol: 1.407 k at 300 K; on 4000 samples it scatters by 1.08 k about 2.97 k, where cuFEP's fit gives 0.98 k with a scatter of 0.03 k); it is not a setting, and its name as one would be `reference_program`. The force (`SphericalEulerRestraint.create_force`) is made of forces of stock OpenMM 8.4: the matrix of a least-squares rotation is made of the ten products q_i q_j of its quaternion, and `OrientationRestraintForce`, whose energy is 2 k (1 - q0^2), gives (q . p)^2 against reference positions turned by a quaternion p; ten of them on the protein atoms and ten on the ligand atoms, with three `CustomCentroidBondForce` for the components of the vector between the centres of mass (from the periodic distances of the two centres and of one centre moved by 0.1 nm along an axis; right in a rectangular cell, and in another cell while the vector is shorter than half the shortest of the three lengths OpenMM rounds a periodic displacement by, less 0.1 nm: a calculation whose frames or start are not stops with the reason, a limit of this force), are the 23 collective variables of one `CustomCVForce` with the energy of the six springs. Its energy and forces are those of the coordinates computed with NumPy, whose derivative is checked against finite differences atom by atom (`tests/unit/test_lddm_original.py`: Reference and CPU platforms, to 1e-9 and 1e-7; `tests/gpu/test_gpu.py` for the GPU backends). The force ties the protein atoms and the ligand into one molecule for OpenMM, so a barostat moves them together. An angle that is not determined in a frame of the MD or at the start (the vector on the polar axis, euler_theta at 90 or -90 degrees, atoms on a line) stops the calculation with the reason; how near the frames come to those places is recorded as numbers (`uniqueness`, `poles`), without a verdict: OpenFE's rule of the flat angle is of Boresch's angles and is not applied to these. Refused with `alchemy.restraint_schedule: staged` (its two parts are of Boresch's coordinates) and with `restraints.type: boresch`. Not yet run on a GPU or on a benchmark set |
| `restraints.force_constants: fitted` | – (the default stays `openfe`) | Only with `restraints.type: lddm`: every spring from the fit, k of -RT ln p(q) = c + k (q - q0)^2 / 2. The paper gives no numbers for the fit and its reference program fits a parabola through three bins of a histogram; cuFEP's own: bins of half the standard deviation of the samples, and a least-squares parabola through the fullest bin and the four bins on each side of it that hold samples (two standard deviations each way; at least three bins, else the calculation stops), every bin weighted by the number of its samples (the variance of the logarithm of a count n is 1 / n); for a harmonic distribution it gives k = RT / sigma^2. Five bins weighted alike, the first rule, gave no spring or one wrong by a factor of two for a fifth of sets of 100 independent samples, and stopped a short run (`tests/unit/test_lddm.py`). A dihedral angle is taken about its circular mean. The record of every fit (`restraint.json`) holds its centre, its force constant, the range and the number of samples it was made of, and how many maxima the distribution of all samples has (the rule of the wells of `sampling.record_torsions`); the spring is that of the fullest one whatever that number is. With `openfe` or `custom` a restraint of type `lddm` has the fitted centres and the two given force constants; `auto` is the rule of the restraint between atoms and is refused with `lddm` |
| `receptor_reorganization.mode` | off | `confine_release`: confine and release (Mobley, Chodera and Dill, J. Chem. Theory Comput. 2007, 3, 1231): "dG_bind = dG_conf + dG_bind,C + dG_rel", with dG_conf "the free energy of confining the protein to this smaller region of configuration space in the unbound state" and dG_rel "the free energy of releasing the protein from conformational confinement in the bound state". The paper confines the rotamer of one side chain and takes the two terms from its potential of mean force. cuFEP (`src/cufep/receptor_cycle.py`): the complex leg of every repeat is run with a flat-bottomed restraint W on the receptor in every lambda window, and two more legs of the repeat switch W on in windows of its coefficient from 0 to 1, analysed by MBAR as every leg: `receptor_holo` in the prepared complex with the ligand fully interacting and no restraint on its pose (C_holo), from the end of the pre-equilibration of the complex leg, and `receptor_apo` in the receptor prepared without the ligand as the complex is prepared, pre-equilibrated by the settings of the complex leg (C_apo). dG_bind = dG_bind(confined) + C_apo - C_holo, per repeat; the result gives the three terms. The lengths of the two legs are `sampling.equilibration_ns` and `sampling.production_ns` of the complex leg. Needs `restraints.selection: interactions` (its MD of the unrestrained complex gives W); refused with `membrane.complex_leg: water` and with `sampling.gcmc`. Not yet run on a benchmark set |
| `receptor_reorganization.region_cutoff_nm`, `distance_scale_nm`, `boundary_percentile`, `variance_floor` | 0.6; 0.1; 90; 0.01 | The region the receptor is confined to (`src/cufep/alchemy/receptor_restraint.py`). Not from a publication: the first rule of issue #34, which calls its numbers initial values for the verification; cuFEP's own. The residues with a C-alpha atom and a heavy atom within 0.6 nm of a heavy atom of the ligand in the prepared pose; their features are the distances between their C-alpha atoms and their side-chain angles chi_1 to chi_4. The distance of two conformations: the square root of [the mean over the C-alpha pairs of (the difference of the distance / 0.1 nm)^2 + the mean over the angles of the squared differences of sin and cos], divided by the number of the two kinds of features that are there. The reference is the frame of the MD of the unrestrained complex (the frames later than `restraints.interactions.discard_ns`) with the smallest sum of distances to the other frames; Q is the distance from it; W = k / 2 max(0, Q - R)^2 with R the 90th percentile of Q over those frames and k = RT / max(variance of Q, 0.01). An addition to that rule, cuFEP's own: an angle about which the end of the side chain is symmetric (chi_2 of PHE, TYR and ASP, chi_3 of GLU) enters with sin and cos of twice the angle, so that a flipped ring is the same conformation |
| `receptor_reorganization.windows` | 8 | The lambda windows of the two legs that switch W on, its coefficient evenly from 0 to 1. cuFEP's own: neither the paper (umbrella sampling of one rotamer) nor issue #34 gives a number. The overlap of neighbouring windows is held to `analysis.min_overlap` as in every leg |
| `lambda_schedule.mode: reference_table` | (the default mode is `adaptive`) | The windows of a leg are the rows of the reference table of its path (the two rows above): the windows of Table S1 of Wu et al. for the charges and the Lennard-Jones interactions. cuFEP's own: the six rows of the restrain stage of a `sequential` complex leg |
| `lambda_schedule.adaptive.overlap_matrix` | pair in the complex leg, stage in the solvent leg | `stage`: the paper's rule, which reads the overlap matrix of the current windows. `pair`: the overlap matrix of the two neighbouring windows alone, cuFEP's own and the owner's decision (2026-11-21), for a start with more windows and a higher threshold: an element of the matrix of a stage is shared among all windows that overlap, so it falls where several windows are close and adding windows there does not raise it (a pair with few close neighbours can read above 0.30: pairs at an end of a stage in the runs of the starts, and 0.35 for a pair 0.03 apart between neighbours 0.13 and 0.04 away in a leg of the A2A benchmark). For unit-width harmonic windows d apart the element in the matrix of the stage is d exp(-d^2/4) / (2 sqrt(pi)) once windows are close: at most 0.242, at d = sqrt(2), and 0.22, 0.13, 0.07 at d = 1, 0.5, 0.25. That of the pair alone is 0.22, 0.40, 0.47, 0.49 at d = 2, 1, 0.5, 0.25, and 0.5 where the windows meet (measured: `test_the_overlap_of_a_pair_alone_rises_as_windows_get_closer_and_the_matrix_of_the_stage_falls`). With 21 such windows 1.5 apart and a threshold of 0.33 the rule ends with every pair above the threshold when it reads the pair, and adds windows until `max_windows` when it reads the stage (`test_many_initial_windows_and_a_raised_threshold_converge_by_the_overlap_of_a_pair_alone`). The complex leg reads `pair` by default since 2026-11-22, the owner's choice with the start of that leg (`initial_windows`); `stage` in both legs until then. The solvent leg reads `stage`, as the paper |
| `lambda_schedule.adaptive.window_ps`, `equilibration_ps` | solvent leg: 50 ps, no equilibration; complex leg: 500 ps after 500 ps of equilibration | Solvent leg: the paper's value, set there for a ligand in solution. Complex leg: cuFEP's own values. The pocket adapts to a partly decoupled ligand over hundreds of picoseconds, and a 50 ps precalculation read the overlap of the affected windows several times too high (protocol.md, "What was measured on TYK2") |
| `lambda_schedule.adaptive.initial_windows` | solvent leg: discharge 5, vanish 9, evenly spaced; complex leg: the rows of the bound leg of Table S1 of Wu et al. 2025 (restrain 6, discharge 21, the 44 values of its vdW column) | Solvent leg: 9 is the paper's number for one lambda coordinate; the discharge energy is quadratic in lambda and starts with fewer (cuFEP's own choice). Complex leg: the owner's decision of 2026-12-17, the start both benchmark sets were run with (`benchmarks/results/`): the rows of the table the default path `staged` is read from, so the windows of the start are those of the path. The recommended windows of mode fixed (restrain 6, discharge 11, the 15 values of `windows.complex.vanish`, 30 in all) were the start until then, the owner's choice of 2026-11-22 from the runs of plan `docs/plans/2026-11-21-als-initial-window-design.md`; restrain 3, discharge 5, vanish 9 before that. The TYK2 example (ejm_31, 5 ns of production per window, one calculation per run, the same file and seed for the runs of a start) was run three times with each of three starts of the complex leg, all with the overlap of a pair alone and the threshold 0.30, the solvent leg as it was. Binding free energies in kcal/mol, each ± its standard error (experiment: -9.54). A, this start (30 windows, the recommended values of OpenFE's ABFE protocol): -9.36 ± 0.56, -9.63 ± 0.37, -9.33 ± 0.51; standard deviation of the three 0.17. B (30 windows, denser where 37 stored complex legs sample slowly, the 33 of the two full benchmark runs and the four runs of ejm_31 named below; half of the vanish windows at lambda 0.7 to 0.9): -10.01 ± 0.34, -9.64 ± 0.52, -11.71 ± 0.53; 1.11. C (59 windows placed as B): -11.43 ± 0.46, -6.41 ± 0.59, -7.64 ± 0.43; 2.62. The start until then, with the threshold 0.18 of the matrix of the stage, four runs: -12.16 ± 0.32, -12.23 ± 0.64, -8.84 ± 0.91, -8.33 ± 0.74; 2.09. Three runs give a standard deviation only roughly, and this is one ligand of one target. Both full benchmark sets ran once with this start (2026-11-22, commit e77a6c5; `benchmarks/results/` in the tree of commit 773cb0f): the complex legs had 31 to 36 windows for TYK2 and 30 to 32 for A2A, 7 of whose 17 kept the 30 of the start. The runs of the three starts are in the plan; protocol.md ("The starts of the complex leg that were compared") gives their windows and checks. A stage can also be given the lambda values of its start, which need not be evenly spaced: cuFEP's own, the owner's order of 2026-11-21 (the paper starts from evenly spaced windows) |
| `lambda_schedule.adaptive.sample_interval_ps`, `max_windows` | 0.5 ps; 100 in both legs | The paper gives neither. The interval is cuFEP's own choice. The limit is the owner's choice (2026-11-21; 48 and 32 until then). With the threshold 0.18 of the matrix of the stage no leg of the two full benchmark runs came near it: 17 to 30 windows in the complex legs, 16 to 21 in the solvent legs; with the defaults of the complex leg since 2026-11-22 that leg of the TYK2 example had 33 to 35 windows (three runs), and in the full benchmark runs of that day the complex legs had 31 to 36 (TYK2) and 30 to 32 (A2A), the solvent legs 16 to 21 and 16 to 20. A leg whose precalculation does not reach the threshold grows until the limit, or until the windows it would refine are one candidate apart, and ends there with a warning |
| `lambda_schedule.adaptive.start_configurations`, `walk_ps` | walk; 5 ps | The paper does not say what the windows of the first iteration start from; both ways and the length of the walk are cuFEP's own. `walk`: from the end of the pre-equilibration a walk goes through the windows in order, with `walk_ps` of MD in each, and every window then runs its precalculation from the configuration the walk left it (30 windows of a complex leg: 150 ps from the coupled to the decoupled end). It is how every leg with two or more workers for its precalculation was started so far, the nine runs behind the default start of the complex leg among them. `sequential`: each window starts from the last configuration of the window before it, after that window's `equilibration_ps` and `window_ps` (30 windows of a complex leg: 29 ns before the last one starts). YANK's thermodynamic trailblazing gives its states their configurations in this order (`run_thermodynamic_trailblazing` in `Yank/pipeline.py`, version 0.25.2: one configuration is carried from state to state, `mcmc_move.apply(thermodynamic_state, sampler_state)`, and stored as the "initial positions and box vectors for each state that are generated while running the algorithm"); the MD per window is cuFEP's. A window that a later iteration adds starts from the last configuration of the nearest window that had been run before that iteration, in both ways. The windows that have their start configurations run at the same time where the leg has workers, and one after another where it has none: what a window starts from is the same. Until 2026-11-22 it was not: a leg whose precalculation got one worker started every window from the end of the one before it, whatever was set, and a leg with more from the walk, so one YAML gave either, by the load of the GPUs. In the full benchmark runs of e77a6c5 4 of the 16 complex legs of TYK2 and 7 of the 17 of A2A were started in the first way; their mean signed errors are -1.42 and -5.85 kcal/mol, those of the other legs -1.12 and -2.95 (other ligands, one calculation each: no cause follows from it). In the A2A legs started that way the bilayer had shrunk further when the last windows started (XY area of the cell 62.05 nm2 in the windows with sterics lambda 0.15 or less against 66.05 in the first three windows of the leg; 66.01 and 66.13 in the legs started by the walk; `spikes/m21_stored_run_measurements.py`). Which way gives the better free energy is not established |
| `lambda_schedule.fixed_walk_ps` | 50 ps | cuFEP's own choice: in fixed mode the replicas get their start configurations from a walk through the windows with this much MD in each |
| `lambda_schedule.start_configurations` | walk | What windows start from that the precalculation of a run does not choose: the windows of mode fixed, those of `lambda_schedule.file`, and windows a leg keeps whose start configurations are made again. `walk` is what such windows always did (`fixed_walk_ps` in each). `precalculation` starts them as the first iteration of adaptive lambda scheduling starts its windows (a walk with `adaptive.walk_ps` in each window, then in each window `adaptive.equilibration_ps` and `adaptive.window_ps` of MD, on the backend of the leg, the windows at the same time on the GPUs of the leg): given windows and windows a precalculation chose then differ in their lambda values alone, which is what a comparison of two ways of starting or placing windows needs (plan of 2026-11-30). It is cuFEP's own, as in a relative calculation (`docs/rbfe.md`), and needs `adaptive.start_configurations: walk` |
| `lambda_schedule.start_from` | pre_equilibration | The configuration the walk through the windows of the complex leg begins at. `pre_equilibration`, what every leg did so far: the end of the pre-equilibration, which with `restraints.selection: interactions` holds the heavy atoms of protein and ligand where they were given (0.25 + 0.5 ns, no free MD), so that the alchemical run starts from the system before the four trajectories for the restraint relaxed it. `restraint_md`: the last configuration of the first of those trajectories (MD 0 in every leg, fixed beforehand and not chosen by what it holds), the whole system with its velocities and its cell, after `restraints.interactions.length_ns` (3 ns) of MD without restraints. OpenFE's ABFE protocol gives every alchemical replica the positions and the cell its unrestrained MD of the fully interacting system ended with (`base_afe_units.py`, v1.13.0: `_pre_equilibrate` returns `equilibrated_positions` and the cell of the Context after its MD, and `_get_states` makes the `SamplerState(positions=positions)` of every replica from them, with `box_vectors`; no velocities). That the MD for the restraint is the MD handed on, that it is trajectory 0, and that its velocities are handed on with it (as those of the pre-equilibration are) is cuFEP's own (plan of 2026-11-30, issue #26: no calculation of a benchmark set with it is recorded yet, so the default is unchanged). The choice of the restraint and the System of the leg are the same with both values. Refused with another `restraints.selection` (no such MD), with `membrane.complex_leg: water` (the MD is of another system), with `sampling.gcmc` (the leg keeps the cell of its pre-equilibration), and for a leg whose trajectory file was written before 2026-11-30 (it holds no such configuration). `representative_frame`: the method of Chen et al. (J. Chem. Inf. Model. 2023, 63, 3171; ChemRxiv 2022-2t0dq-v3, "Simulation details"): "a representative structure from the MD trajectory was used as the input for the following FEP simulations. To select the representative structure, the mean value of each rotatable bond in the ligand sampled during the MD trajectory was calculated, and the representative structure had the ligand torsions closest to the corresponding mean values", and "For the solvent leg FEP, the ligand was extracted from the representative structure selected above and then solvated". Their MD is 1 ns of grand canonical MD at 300 K with the protein backbone restrained, after which the restraint atoms are chosen from the same MD; here it is MD 0 for the restraint (its frames after `discard_ns`, which `sampling.record_whole_system_frames` stores whole), the windows of the complex leg start from the whole system of the chosen frame with its velocities and cell, and the solvent leg starts with the ligand of that frame superposed on the ligand of its pre-equilibrated box and the box minimised (the paper solvates it anew). The rule's open points are cuFEP's own (`cufep.alchemy.representative`): RDKit's rotatable bonds, the torsion through the heavy neighbours of lowest index (bonds without a heavy atom beyond one end left out), circular means, the least sum of squared differences, the last frame for a ligand without such torsions, and a torsion whose ends turn into themselves (the other neighbours of an end, hydrogens counted, all of one class of graph symmetry: a phenyl ring 2, a CF3 or tert-butyl 3) taken modulo 360/m, m the least common multiple of its two ends (without it the frames of a ring flipped by 180 degrees averaged to a perpendicular ring, and the rarest frame was chosen). A solvent leg started so needs the complex leg of its repeat to have run that MD first (refused before a run otherwise, also before a first run of both legs: run `--leg complex`, then the solvent leg); that MD must be of this run, its whole frames stored after the `discard_ns` of this run, and a solvent leg that keeps its start configurations must name the frame its complex leg was started from. Refused as `restraint_md`, and without `sampling.record_whole_system_frames` |
| `lambda_schedule.start_well` | null (no well is named) | With `lambda_schedule.start_from: representative_frame`: the windows of the complex leg start from the representative frame of one well of the torsion about a rotatable bond of the ligand. It is the control of issue #34 for a ligand whose unrestrained MD of the bound state shows two wells of one torsion: the calculation started from the other bound conformation, everything else as it is. `axis`: the two atoms of the bond by their number in the prepared ligand (from 0, hydrogens counted), one of the bonds a leg records with `sampling.record_torsions` (those of `alchemy.torsion_softening`); `angle_deg`: an angle of the torsion that lies in the well, for instance its centre (`spikes/m65_wells_of_the_restraint_md.py` prints the bonds of a finished run with their wells and the frames in each). The wells are those of the frames of all trajectories of the MD for the restraint of the leg after `discard_ns`, by the rule of `sampling.record_torsions` (a histogram of 36 bins smoothed over three, a well a maximum that reaches a tenth of the highest one with a valley on both sides); a frame is of the well between whose borders its angle lies; the frame taken is the one of the frames of the well whose ligand torsions are nearest their means over those frames, the rule of `representative_frame` on one well. The issue asks for a representative frame of each well, with all coordinates, the cell and the frame it came from, and gives no rule for the choice: this one is cuFEP's own. A trajectory that holds the frames of the solute alone (a leg made without `sampling.record_whole_system_frames`, or the files of a finished run copied into a new directory) is run again with the whole system stored, with the start, the seeds and the settings it had, to a file of its own (`restraint_md/whole_system_<k>.npz`); the trajectory files and the restraint chosen from them stay as they are. On a GPU a trajectory run again is another one of the same start and ensemble. The wells are therefore those of the trajectories the leg has, and the frame is chosen among the frames of the whole system that lie between the borders of the named well; if none does, the leg stops with the numbers and nothing is taken in its place. Frames stored without velocities get velocities drawn at `thermodynamics.temperature_K` with the seed of the leg (one per repeat) raised by 43, so that two calculations of one `sampling.seed` draw by the same rule. The record of the start configurations and the result of the leg (`start_from`) name the file, the trajectory, the number and the time of the frame, the time step, the backend and the notes of that trajectory (a repeat at 2 fs or on stock OpenMM), the bond, the well with the centres and borders of the wells, the frames in each well in the trajectories and among the frames of the whole system, and whether the velocities are those of the frame. Refused before a run where the files are there, and before any MD: a bond that is no rotatable bond of the ligand, a torsion with one well in that MD (it shows no other conformation to start from), a leg that has its restraint and lacks a trajectory. A setting of the complex leg: the solvent leg starts from its pre-equilibration, as with `restraint_md` (the wells are those of the bound ligand, and the calculation it is compared with has that solvent leg; without a named well `representative_frame` gives the solvent leg the ligand of the frame). Refused without `start_from: representative_frame`. cuFEP's own |
| `sampling.record_whole_system_frames` | false | A record for `lambda_schedule.start_from: representative_frame`: MD 0 for the restraint also stores the whole system (positions, velocities, cell, float32) at its frames after `restraints.interactions.discard_ns` (200 frames of the default MD). The MD is the same with and without it, and it is not part of what the trajectory is made with; a trajectory made without it is kept and refused only by a start that needs the frames. With `lambda_schedule.start_well` every trajectory stores them (the frame of a well can be of any of them), and a trajectory a leg has without them is not refused: it is run again with them, to a file of its own |
| `lambda_schedule.decoupled_end_start` | off; `sterics_at_most` 0.25; `end_md_ps` pooled | Every window of a leg starts from a walk that begins at the coupled end (5 ps in each window), so the windows in which the ligand has vanished start in the environment of the bound ligand: the protein around the site and the water in it as they are with the ligand there. With this setting the last window (fully decoupled, the Boresch restraint on) runs MD first, from where the walk left it; a second walk goes back from the end of that MD through the decoupled-side windows towards the first of them (`adaptive.walk_ps` in each, the last one starts at that end itself), and each then runs its MD. The windows before them start as always. The walks and the MD at the end run in the process of the leg on one GPU, before workers are taken for the windows, which then all run at the same time: the GPUs they run on are free for other legs meanwhile (until 2026-12-01 the MD at the end ran on a worker beside the other windows, and the workers of the leg waited for it). It is a start beside the walk of a precalculation, in two places. Where adaptive lambda scheduling chooses the windows of the complex leg (the default mode), the windows of its first iteration that are on the decoupled side start so (six of the default start: lambda 0.75 to 1.0 of the vanish stage) and record their energies after that; the rule of the paper is applied to those energies as to any, and a window it adds starts from the nearest window that had been run, as always. Where the windows are given (`file`, mode fixed), they start so if they start as a precalculation starts them (`start_configurations: precalculation`). `end_md_ps: pooled`: the decoupled-side windows give up their `adaptive.equilibration_ps` and the sum is the MD at the end (six windows of the default start: 3 ns), so the leg integrates what it does without the setting but for the walk back; a number: that much MD at the end, and those windows keep their equilibration. All of it is cuFEP's own, proposed in issue #26 and taken from no published protocol: the two sides of one replica exchange started from its two ends, the pooled MD, and the line `sterics_at_most` 0.25, which is the one of an earlier control (plan of 2026-11-22: seven such windows of ejm_49 started from 50 ns at the decoupled end moved the complex leg by 5.65 kcal/mol, eight of 4k by 0.47 ± 0.63). Off; the owner has not decided otherwise. Recorded (plan of 2026-11-30: given windows, `end_md_ps` 20000 with the production of the complex leg shortened so that the leg integrates as much, three repeats per arm, each with its control on the same image): ΔG° of ejm_49 -10.81 (standard deviation 0.80) without and -8.10 (0.29) kcal/mol with it (experiment -7.75), of 4k -14.44 (0.04) and -12.91 (0.69) (experiment -11.54). No calculation in which a precalculation chooses the windows, and none of a whole benchmark set, is recorded. The record of the start configurations and the result of the leg say which windows were started so and with how much MD (`decoupled_end_start`; of a precalculation: the windows of its first iteration, also in the record of its schedule). Refused where it would be on and do nothing: given windows without `start_configurations: precalculation`, a precalculation whose first windows have no walk (`adaptive.start_configurations: sequential`), windows placed by thermodynamic length, `pooled` with no equilibration to pool, windows (given, or those a precalculation starts with) with fewer than two on the decoupled side, and windows a precalculation chose that a leg keeps without their start configurations where those would be made by the walk through them (`start_configurations: walk`) |
| `sampling.boosted_end_replicas` | 0 | The reduced FEP/(λ,H)-REMD of Jiang, Thirman, Jo and Roux (J. Phys. Chem. B 2018, 122, 9435): "a modified version of this algorithm in which only the end-states along the alchemical axis are augmented by boosted replicas", "four boosting replicas are coupled with the apo state and holo state respectively ... The four boosting replicas of each end state adopt identical λ values with the host end state and linearly increasing biasing strengths", and "only λ-windows with zero bias are taken into account" in the free energy. With n: n replicas at the lambda of the decoupled end of the complex leg and n at that of its restrained coupled state (the first window with the restraint on, the end of the restrain stage: the paper's replica exchange ends at "U(λLJ=1, λelec=1, λrstr=1)" and releases the restraint in a stage of its own; a heated replica of the unrestrained first window could let the ligand leave the site), whose REST2 hot region (`sampling.rest2.region`) is scaled more the farther they are from their window: the inverse temperature of the hot region falls linearly from that of the window (1 at the decoupled end, 1.33 at the end of the restrain stage by the rule along the leg) to that of `sampling.rest2.scale` (the paper: REST2 rescaling 0.8125 to 0.25 of Val111 alone; it found REST2 of a whole helix unfolded it, and the largest scale here is the one cuFEP's REST2 already uses, the line below). They exchange with the windows by the mixing of every pair of replicas cuFEP uses (the paper exchanges neighbours along the chain); the samples of the windows alone are analysed (`cufep.sampling.storage.path_samples`), and the round trips are counted from what each replica did, a boosted replica counted at its end. The paper's 4 per end is the number to use; 0 is the default, as nothing with it is recorded (plan of 2026-11-30, hypothesis B: in the TYK2 set the free energy of the vanish stage at lambda_sterics 0.25 or less depended on the start of its windows by up to 2.8 kcal/mol, and REST2 there is 1.08 to 1.0 by its rule along the leg). The complex leg only; refused with `sampling.rest2.scale` 1, with `sampling.exchange: none` (nothing would reach the windows) and in a relative calculation |
| `sampling.record_every_window` | false | A record for looking at a leg, without a verdict and read by nothing of the free energy. By default the production stores the solute of the coupled window alone, so nothing tells what the binding site looks like in the windows in which the ligand has vanished. With it every replica of the complex leg records, in every iteration and by the lambda window it is simulated in: the water molecules within 0.35 nm of a heavy atom of the ligand, the heavy atoms of the pocket within 0.20 nm of one, the distances between the C-alpha atoms of the residues of the pocket and their chi1 angles; the pocket is the residues with a heavy atom within 0.8 nm of the ligand in the prepared structure. The samples hold them (`site`) and `site_record.json` beside them names the columns. The three distances are cuFEP's own, those of the measurements of the plan of 2026-11-22; they are not criteria. The record is not a condition of the samples: a leg can be continued with or without it (samples of which a part lacks it are read without it). Not in a relative calculation |
| `sampling.record_torsions` | false | A record for looking at a leg, without a verdict and read by nothing of the free energy. With it every replica of both legs records, in every iteration and by the lambda window it is simulated in, the torsion angle about each rotatable bond of the ligand (the bonds of `alchemy.torsion_softening`, whether they are softened or not): the torsion i-j-k-l of the bond j-k through the heavy neighbours of j and k of lowest number, named in `site_record.json` by the atom numbers of the prepared ligand, with the number of times it turns into itself in a whole turn (the rule of `lambda_schedule.start_from: representative_frame`). An angle is that of the three bonds of its torsion joined by the minimum image of the triclinic cell of the configuration (`cufep.sampling.site.torsions_in_cell`), so four atoms of which some are written in another periodic image than the others have the angle of the molecule; the angles of the preliminary trajectory are taken by the same function, each in the cell of its frame (the pre-equilibration of an earlier version holds no cells of its frames: its angles are not taken, and the wells are those of the coupled window alone). With this record or that of `sampling.record_every_window`, every row of the samples also says which structure its numbers are of, by replica (the key that follows a structure; a replica keeps its coordinates through every exchange): `states` (the state before the exchange, in which the configuration was sampled) and `states_after` (after it), `box` (the cell of the configuration, nm) and `workers` (the worker that ran the replica: the start of the leg and the number of the worker within it, the pair its random streams are named by); a replica whose worker differs between two rows was given to another worker, and the result of the leg lists those rows (`exchange_tracking.record_of_replicas`). After an interruption the rows go on in their order from the last checkpoint. The rows of a part of the samples written before these were recorded are read as not recorded (NaN; -1 for a worker or a state), and samples of which no part has them are read without them. The samples hold which state every replica was in, so the record tells where the ligand of each replica turned and whether a turn reached the coupled window; issue #34 asks for it to tell the turn of a ligand from an exchange of labels. The columns are those of the record of `sampling.record_every_window`, after the numbers of the site where a complex leg has both; a leg that has samples keeps the columns it has. The result of such a leg holds, as `exchange_tracking`, what its replicas did with every torsion (`src/cufep/analysis/exchange_tracking.py`): the wells of the torsion, those of the physical end of the leg: of its preliminary trajectory (the frames of the MD for its restraint after their discarded part in a complex leg that has that MD, else the frames of its pre-equilibration) and of the configurations of the coupled window of its production together (a histogram of 36 bins smoothed over three, a well a maximum that reaches a tenth of the highest one with a valley on both sides; the preliminary frames alone, the first rule, are a few tens for a solvent leg and hid one of two wells of a torsion of a TYK2 ligand in water), the crossings between wells that one replica made, those made in another window than the coupled one and how many of them were carried to it, and the shares of the wells in the coupled window with the number of independent iterations. The rules of the wells are cuFEP's own; the numbers carry no verdict. cuFEP's own |
| `analysis.min_overlap` | 0.03 | Klimovich, Shirts and Mobley 2015, section 3.5: "values as low as 0.03 [seem] to be tolerable to yield a reliable free energy estimate"; below it the estimate "will likely be substantially incorrect". Also the level of Mey et al. 2020. The first condition for a usable result |
| `analysis.min_effective_samples` | 50 | Mey et al., Best Practices for Alchemical Free Energy Calculations, 2020, section 8.2: "it is recommended that the effective number of uncorrelated samples Neff >= ~50 if the BAR or MBAR estimators ... are used". Counted for each lambda window from the statistical inefficiency of its energy difference to the next window (Klimovich, Shirts and Mobley 2015, section 2.5; alchemlyb's default) |
| (no other level) | | The two settings above are the only levels of a verdict on the analysis, both from the literature; cuFEP has no criteria of its own (owner, 2026-11-20). The forward and reverse series, the two halves, the consecutive blocks and BAR are shown as numbers without a verdict, as OpenFE shows its forward and reverse series. `analysis.halves_tolerance_kT` and `analysis.estimators_tolerance_kcal_mol` of earlier versions are read with a notice if they hold their old default and refused otherwise |
| `analysis.convergence_points`, `convergence_blocks` | 10, 5 | cuFEP's own choice for the number of points of the forward and reverse series and for the number of consecutive blocks |
| `analysis.error_blocks`, `part_error_blocks` | 40, 20, 10, 5; 5 | cuFEP's own choice. The standard error of a leg is that of a delete-one-block jackknife over blocks of time that are the same for all lambda windows, computed for each of these numbers of blocks, of the free energy as it is reported (MBAR minus the tail correction); the largest is reported, unless the analytical one is larger. `part_error_blocks` is the number of blocks within each half, each point of the forward and reverse series and each consecutive block. Grossfield et al. 2018 (sections 7.3.2 and 7.6) ask for blocks longer than the correlation time, for a standard error that no longer grows with their length, and name the jackknife for few blocks; they give no numbers. 5 is the fewest blocks that still give an error, 40 the most that leaves a block of a leg of 10 ns (4000 iterations) 100 iterations long. On a model with slow configurations that travel between the windows the largest of the four was 0.83 of the scatter between independent runs, the error of MBAR 0.28 (protocol.md, "Free energy and uncertainty of a leg") |
| `analysis.detect_equilibration` | false | Automatic equilibration detection (Chodera, J. Chem. Theory Comput. 2016, 12, 1799) as openmmtools applies it to replica exchange (`MultiStateSamplerAnalyzer._get_equilibration_data` and `multistate.utils.get_equilibration_data_per_sample`, main f6fe77a), the analysis OpenFE's protocols run after an equilibration of fixed length. The series is the effective energy of an iteration, the sum over the replicas of the reduced potential of each in the state it was simulated in. For 100 time origins spread evenly over it (`max_subset=100`) the statistical inefficiency g of the series from the origin on is estimated (pymbar, `fast=True`), and the origin that leaves the most uncorrelated samples, (n - t + 1) / g, is the start. The first origin is not taken ("We should never choose data from the first time origin as the equilibrated data because it contains snapshots warming up from minimization"), so at least 1 % of the series goes. cuFEP applies it to the iterations after `sampling.equilibration_ns`, which are never used, and leaves out what the detection finds as well; the free energy, every part of the analysis and the numbers of the structure are of the remaining iterations, and the result records what was left out (`equilibration_detected`). cuFEP's own: only the start is taken from the detection, and the samples are decorrelated window by window as without it (openmmtools subsamples every state with the g of the effective energy); no iteration is dropped before the detection (openmmtools drops the first one, the minimised configuration; here the series begins after the equilibration). Off by default: the fixed length stays the default until the owner decides otherwise. On the 66 stored legs of the full benchmark runs of e77a6c5 the detection left out 1.04 ns (TYK2) and 2.30 ns (A2A) of the 5 ns of the complex leg on average (0.05 to 4.05 ns) and less than 0.1 ns of the solvent leg; with it the mean signed error goes from -1.20 to -1.29 and from -4.14 to -3.79 kcal/mol, the RMSE after removing it from 1.25 to 1.12 and from 2.68 to 2.73, Kendall tau from 0.47 to 0.52 and from 0.34 to 0.38 (the MBAR part of both legs from the detected start; `spikes/m21_stored_run_measurements.py detect`) |
| `analysis.lrc` | reweight | see protocol.md, long-range dispersion |
| `analysis.lrc_cutoff_nm` | 2.0 nm | cuFEP's own choice. The explicit sum runs from `dynamics.cutoff_nm` to this radius (within 0.49 of the shortest height of the cell) and a homogeneous tail is added beyond it; a radius at or inside the cutoff is refused, because the interactions between it and the cutoff are already in the MD |
| `backend.precision` in the plain MD of a leg | the precision asked | the owner's decision (2026-11-21): the pre-equilibration and the MD from which a restraint is chosen run in the precision of the YAML, as the alchemical run does, single too. Earlier versions ran them in mixed precision where single was asked, a rule of their own without a source; a pre-equilibration they made with `backend.precision: single` is not used again. The plugin has no double precision: where double is asked it runs in mixed precision, plain MD and alchemical run alike |
| `dynamics.barostat_frequency` | 25 steps | default of OpenMM and of OpenFE's ABFE protocol. The replicas that share a GPU take turns in one OpenMM Context, and the Monte Carlo barostat counts the steps of the Context, not of a replica (OpenMM 8.4). Every stretch of MD that one configuration gets in one go (an iteration of a replica, `sampling.time_per_iteration_ps`; a window of the precalculation, which starts from a configuration of its own; not the walks through the windows, which are one trajectory) must therefore have at least this many steps, or some replicas would never get a move of the box. A configuration that breaks this is refused before anything is written. The windows of a leg whose alchemical run has no barostat (the complex leg with `sampling.gcmc`, which keeps the cell of its pre-equilibration) are not held to it. The default iteration has 625 steps (2.5 ps at 4 fs) and gives every replica 25 moves |
| `forcefield.water` | amber14/tip3p.xml | default of OpenFE's ABFE protocol. The water box is built with the model whose number of sites matches the file (measured with OpenMM 8.4: tip3p, tip3pfb, opc3 and spce with 3 sites, tip4pew, tip4pfb and opc with 4); other files are refused before anything is prepared. A bilayer (`membrane.enabled`) is built with 3-site waters whatever the model, because `Modeller.addMembrane` makes a System of its lipid patch, whose waters have 3 sites; with a model of more sites the build uses `amber14/tip3p.xml` and every water gets its extra site afterwards, as a crystal water does. That way of building, and Lipid21 with a water model other than TIP3P, are cuFEP's own: the Lipid21 paper validates it with TIP3P ("Water was modeled using the TIP3P water model", Dickson, Walker and Gould 2022) |
| `resources.oversubscription_factor` | from the size of the system: 16 up to 10,000 atoms, 8 up to 60,000, 4 up to 200,000, else 2 (also where the size cannot be read) | measured total throughput per GPU under NVIDIA MPS |
| `membrane.equilibration_ns` | 10 ns | cuFEP's own choice for a freshly built bilayer |
| `membrane.complex_leg` | bilayer | `bilayer`: the alchemical run of the complex leg is made in the bilayer, as every calculation with `membrane.enabled` was before this setting existed. `water` is cuFEP's own, an option to see what the bilayer does to a result; it is not taken from a published method. The preparation then builds two complexes of the pose that was given: one in the bilayer (`prep/complex_bilayer.*`) and one in water as a run without a bilayer builds it (`prep/complex.*`, in the box `solvation.box_shape: auto` gives a complex in water, a dodecahedron). The pre-equilibration of the bilayer and the MD from which the restraint is chosen run in the bilayer; the alchemical run is made on the complex in water, pre-equilibrated as a complex in water is (0.25 ns NVT and 0.5 ns NPT with the heavy atoms of protein and ligand held). The six anchors are the same atoms in both systems, and every candidate is held to the rules of the anchors at the start of the alchemical run too. Nothing holds the protein in place of the bilayer during the alchemical run. Only with `restraints.selection: interactions`, the one selection with such an MD: another selection is refused when the configuration is read. Off by default; not yet run on a benchmark set |
| `membrane.water` | null | The water model of the system with the bilayer; null is `forcefield.water`. cuFEP's own, not taken from a published method. Another model than `forcefield.water` is accepted only with `membrane.complex_leg: water`, where the bilayer is the system of the pre-equilibration of the bilayer and of the MD from which the restraint is chosen and no free energy is computed in it: the complex of the alchemical run and the solvent leg are then both in `forcefield.water`, and the restraint (its six atoms, its reference values and, with `restraints.force_constants: auto`, its force constants) comes from the MD in the bilayer with this water. It is for a water model that Lipid21 was not validated with: the Lipid21 paper validates it with TIP3P ("Water was modeled using the TIP3P water model", Dickson, Walker and Gould 2022), so `forcefield.water: amber14/opc.xml` with `membrane.water: amber14/tip3p.xml` keeps the bilayer in the validated pair. With the alchemical run in the bilayer (`complex_leg: bilayer`) another model is refused when the configuration is read, because the two legs would be sampled in different waters |
| the bilayer at the end of its equilibration | numbers, no level | the relative change of the mean area in the membrane plane and the change of the mean number of water molecules within 0.6 nm of the ligand between the last two quarters of `membrane.equilibration_ns`, reported with the result of the complex leg (`bilayer`); the run is never made longer. `membrane.area_tolerance` and `pocket_water_tolerance` of earlier versions (a warning above 1 % and 1.5 waters, levels of cuFEP's own) are read with a notice if they hold those values and refused otherwise |
