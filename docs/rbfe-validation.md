# Checking an RBFE edge and specifying its lambda windows

For an ordinary pair, give the protein and two poses in the same frame. The
default window placement remains adaptive. `plan` checks the directed edge,
its topology and the requested window settings without running dynamics.

```yaml
system:
  protein: protein.pdb
  ligands: pair.sdf
```

```bash
cufep rbfe plan pair.yaml
cufep rbfe validate pair.yaml --edge 'A~B' --device 0
cufep rbfe validate pair.yaml --stock-only -o diagnostics
```

Use the edge names from the plan. Omitting `--edge` selects the first planned
edge. Validation prepares both legs in a new `rbfe-validation-*` directory
under `output.dir` or the directory given with `-o`. It leaves production
windows and samples alone. SepTop with interaction-based restraint selection
still runs the requested MD of **both physical endpoints**. For a quick
input check use `plan`.

The default comparison requires cuPotential and CUDA. It evaluates the same
positions with OpenMM in double precision, OpenMM at the plugin precision
and cuPotential. The plugin uses mixed precision for a request of double.

Even with `backend.name: openmm`, the two-backend comparison prepares one
system per leg using cuPotential's box requirements. The solvent box is
cubic and the minimum height for water boxes includes the usual margin
above three times the cutoff. This can change the water count relative to
stock OpenMM production. Both backends evaluate the same box and atoms.
`comparison.json` records the sizing rule as `box_built_for_backend`.
The configured backend still applies to SepTop endpoint MD.

`--stock-only` checks the fast energy evaluation against direct OpenMM
evaluation and checks that energies and forces are finite. This option uses
the stock box requirements and the configured OpenMM platform, defaulting
to CPU when the YAML omits it.
It provides no comparison against cuPotential.

The absolute comparison (`cufep validate`) uses the same two-backend box
rule. With a stock configuration or a saved preparation that does not
record cuPotential boxes, it prepares the comparison in a separate
`.abfe-validation-*` directory under `output.dir`, preserving the production
preparation. The absolute command prints the path of its new
`abfe-comparison-*/comparison.json`. Its coordinates are three frames from
each of three states on the unrestrained discharge and vanish path.

See `resolved_config.yaml` and `comparison.json` in the new directory.
Each leg uses the first, middle and last windows for minimization, then
evaluates every state on each resulting configuration. Adaptive and
thermodynamic-length runs use their **initial** grid. A frozen schedule uses
repeat zero. The diagnostic uses a synthetic probe for GaMD and the prepared
water occupancy for GCMC. It does not run production or estimate a binding
free energy.

* `direct_vs_reference_kT` compares differences in reduced potential
  between states against the double precision reference.
* `fast_vs_direct_kT` checks the energy evaluator used during sampling
  against direct calculations on each backend.
* `largest_force_difference_kJ_mol_nm` gives the maximum norm of a difference
  between atomic force vectors in kJ/(mol nm).

For both commands, `legs.<leg>.pairs` keeps the individual comparisons.
Rows are configurations. Columns are the states in `states`, indexed from
zero. Subtract the energy at the row's `own_states` index when comparing
states. `reference_deltas_kT` gives that difference on the double precision
reference. The other two energy matrices give signed differences of those
changes, first direct evaluation minus reference, then fast evaluation
minus direct. The force matrix gives the largest atomwise difference per
configuration and state. Inspect both adjacent and distant windows. Even
extreme energies on recoupling are retained. A null is unavailable.

Unavailable backends, failed legs, nonfinite values or missing comparisons
fail the command. A successful exit means the requested measurements were
made. No accuracy threshold is imposed.

## Redistribute a fixed number of windows by thermodynamic length

Add this block to the pair YAML. Use either a single count, a single list,
or one count or list per leg. A count includes both endpoints.

```yaml
lambda_schedule:
  mode: thermodynamic_length
  windows:
    complex: 12
    solvent: [0, 0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 0.95, 1]
  adaptive:
    candidates: 101
    legs: each
    start_configurations: walk
```

Each leg uses the shared two-pass placement in the single RBFE stage
`morph`. Counts give evenly spaced starting values rounded to the candidate
grid. Lists must already lie on it. The first pass measures thermodynamic
length, the second samples the redistributed windows. Each uses half the
specified `adaptive.equilibration_ps` and `adaptive.window_ps` per window,
with whole sampling and barostat intervals. The number of windows is set
by `windows` (default 12), independent of `adaptive.initial_windows`.
Use this mode without GaMD, BAR placement or a frozen schedule.

## Reuse a frozen schedule

```yaml
lambda_schedule:
  file: frozen
```

A directory holds one cuFEP schedule per directed edge, leg and repeat.
For the first repeat copy each leg's `schedule.yaml` to
`frozen/A~B/complex_r0.yaml` or `frozen/A~B/solvent_r0.yaml`. Repeat indices
start at zero. A single schedule file can instead be shared where its leg
tag permits this. Relative paths resolve from the YAML file. The file supplies
the windows in place of the default adaptive search. Each leg generates
its own start configurations and, when enabled, its own GaMD calibration.

The input must contain the `morph` stage, ordered lambdas from zero to one,
the matching REST2 scale and no saved GaMD calibration. `plan` checks and
prints the supplied windows. A resumed leg rejects conflicting frozen
windows or changed thermodynamic-length placement inputs. To replace existing
windows use `cufep rbfe run pair.yaml --reschedule`. Keep the source outside
the files that rescheduling archives.
