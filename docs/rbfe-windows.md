# RBFE window placement and trajectories

The [RBFE defaults](rbfe.md#all-settings-and-their-defaults) use overlap to
place windows and leave all-window recording off. Either option below can
be used independently.

## Redistribute the initial windows with BAR

```yaml
lambda_schedule:
  mode: adaptive
  adaptive:
    placement: bar
    initial_windows: 12
    bar_iterations: 5
    bar_window_ps: 1000.0
    bar_exchange_ps: 0.8
    bar_options:
      ratio_threshold: 1.4
      damping: 0.8
      max_shift: 0.08
      max_relative_shift: 0.8
```

The [GrandFEP LambdaOpt algorithm](https://github.com/deGrootLab/GrandFEP/blob/5e94f82e10c657dbeccace07fe3febd077828524/grandfep/mdrun/lambda_opt.py)
moves a fixed number of windows on a continuous interval. Start with evenly
spaced λ values or an increasing list from 0 to 1. The overlap method's
candidate grid does not constrain the values. The λ path and REST2 ladder
are [independent choices](rbfe.md#independent-lambda-paths-and-rest2-schedules).

Each round samples **all** windows anew in NPT, all waters active, without
water trials, terminal flips or GaMD boosts. For the initial placement,
cuFEP minimises each window on stock OpenMM. A cuPotential leg transfers the
minimised states before the first MD step. A stock leg reuses the same Context.
The leg's backend runs the 10 ps relaxation in each window and every BAR round.
`schedule.yaml` records the relaxation backend in `provenance.bar_start_backend`.
Each subsequent round starts from the
configurations assigned to the windows after the last exchange. The default
is 1 ns per window per round with alternating even and odd neighbour
exchanges every 0.8 ps. The exchange period must span whole MD steps and
each round must include at least two complete periods. A mapping with
`complex` and `solvent` may set different `bar_window_ps` values.

The RBFE benchmark's `smoke` tier alone uses 12 exchanges of 0.8 ps
(9.6 ps) by default when BAR is selected. A different interval uses
the number of complete exchanges in 10 ps, with a minimum of two.
Explicit lengths and the full benchmark keep the requested duration.

If production uses instantaneous GCMC, the independent all-water
preparation inherits any reduction in the MD time step. Its own GPU
recovery record, `bar_npt.fatal_gpu_error.json`, stays in the leg
directory across process restarts. The exchange interval and barostat
frequency are checked again at the effective step. BAR worker diagnostics
remain in the leg's `failures/` after the temporary samples are removed.

For each window cuFEP records U/kT before exchange, detects equilibration
from its own energy and subsamples the remaining series with PyMBAR.
The two directions of each adjacent pair give a BAR standard error.
A missing error is estimated from the median of error times overlap
over pairs where both numbers are finite and positive, divided by the
missing pair's finite positive overlap. With no eligible reference pair
cuFEP skips that estimate. Any remaining NaNs use 1.3 times
the largest available error or 1 kcal/mol if all are missing. cuFEP uses
full precision and all pairs, including windows 10 and above. It does not
parse rounded text logs.

If the largest error is at most 1.4 times the mean, placement stops.
Otherwise the target widths are proportional to the current widths
divided by the corresponding errors. The update takes 80% of the displacement
towards the normalised cumulative widths. It scales all moves together to
limit any shift to 80% of the gap in its direction of travel and to 0.08 in λ.
The endpoints stay at 0 and 1. The fifth round can update the placement.
There is **no sixth evaluation**. The last measured errors describe the
sampled placement, which may differ from the final λ values.

`schedule.yaml` records the sampled λ values, discarded and retained
counts, overlaps, raw and filled errors, ratio, action and proposed λ in
`provenance.bar_history`. The status is `balanced` or `iteration limit`.
With `adaptive.legs: solvent` the complex takes the solvent schedule and
history. Each production leg prepares its own starts and uses the ordinary
production estimator. Changes to the BAR settings, path or REST2 schedule
require new windows (`--reschedule`). `cufep rbfe plan` reports the selected
placement, time per window, exchange period and iteration limit.

## Choose the count with ALS and then redistribute with BAR

```yaml
lambda_schedule:
  mode: adaptive
  adaptive:
    placement: als_then_bar
    initial_windows: 12
    overlap_threshold: 0.04
```

This cuFEP option combines [adaptive lambda scheduling (ALS)](rbfe.md#lambda-windows)
with the BAR procedure above. Each leg starts on the ALS candidate grid.
It completes the usual overlap checks and insertions, then passes every
final λ value to BAR at full precision. BAR runs even when ALS adds no
windows or stops at a grid or window limit. It preserves the resulting
count and can move the interior windows off the grid. The ALS overlap
criterion applies to the grid placement only. Check production overlaps
separately. With `legs: solvent`, only the solvent performs both steps.

BAR starts its own all-water NPT relaxation. Production prepares fresh
starts at the resulting λ values and uses the same MBAR analysis as before.
In `schedule.yaml`, `provenance.als` records the grid settings, measurements
and decisions. Its `final_lambda` must match `provenance.initial_lambda` for
BAR. Restart checks both histories. Use `--reschedule` to change either
placement procedure. The MD total includes both stages on the source leg.

Before starting ALS, the leg checks the BAR exchange period against its
actual time step and any recorded reduction for the independent all-water
preparation. After ALS, the leg releases the extra GPU slots before that
preparation starts. A smaller BAR step is possible only for the separate
all-water preparation of a conventional GCMC complex.

With [selective dihedral GaMD](protocol.md#selective-dihedral-gamd), ALS
calibrates the interior grid windows for its overlap measurements. BAR
runs without a boost. Each production leg calibrates its own final windows
again, even if BAR left their positions unchanged. The source leg records
the ALS calibration in `provenance.als.gamd` and the production calibration
in `provenance.gamd`. Both count towards its MD total. A complex that
inherits solvent windows retains neither solvent calibration. Its own
production calibration is the only one recorded on that leg.

## Record every window, including water

```yaml
sampling:
  trajectory_interval_ps: 100
```

Use a positive integer multiple of `sampling.time_per_iteration_ps`. The
first snapshot comes after one such interval. Times reflect the actual
whole MD steps per iteration. The clock includes HREX equilibration
and production and excludes the precalculation and pre-equilibration. Resume
with the same interval and topology. With 100,000 atoms, 12 windows and 60
snapshots per window, coordinates alone occupy 864 MB before compression.

Each HDF5 sample segment with snapshots in the leg's `hrex/` directory
contains a `trajectory` group. Its `row` values are zero-based indices across
the whole leg. `positions_nm` and `box_nm` are ordered by snapshot, then by
replica. The segment's `states` row maps replicas to windows **before** the
exchange. For GCMC and GCNCMC, `water_on` gives the active mask in the water
order stored with the topology in the first snapshot segment. Snapshots
are committed with the energy rows and follow checkpoint truncation.
Workers wrap whole molecules into the periodic box before converting the
coordinates to float32. The dynamics and checkpoints use the original
coordinates. Legacy unwrapped snapshots are wrapped using the stored bonds
during export.
The controller writes the compressed topology with the first snapshot.
Workers receive no trajectory topology. Export requires a known end of
equilibration and a hybrid λ for each window. The saved `timestep_fs` times
`steps_per_iteration` divided by 1000 must equal `iteration_ps`. A completed
legacy run can still establish a zero equilibration length from its result record.

Export a leg to a new directory with

```sh
cufep rbfe export-trajectory path/to/edge/repeat_0/complex -o complex-windows
```

Load `topology.cif` and a window's `window_000.dcd` (or another index) for
coordinates and periodic boxes. Each line of `window_000.jsonl` describes
the corresponding frame in order, including `row`, `time_ps`, `equilibration`,
`state`, `lambda` and `replica`. A window can switch replicas between frames.
The DCD header gives the actual MD step and the number of MD steps
between frames. Half-cell tilts of a rhombic dodecahedron use the equivalent
obtuse angles. General triclinic lattices are preserved. JSONL also gives
`three_stage`, the per-term couplings in `lambda_terms` before tempering,
and `rest2_scale`. The atom order is that of the hybrid system, including dummy atoms and ghost
waters. **Exclude the zero-based atom indices in each frame's
`ghost_water_atoms` before measuring water occupancy.** The list contains
one group per inactive water and is empty when all waters are active.
