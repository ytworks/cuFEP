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
    candidates: 101
    bar_iterations: 2
    bar_options:
      ratio_threshold: 1.4
      damping: 0.8
      max_shift: 0.08
      max_relative_shift: 0.8
```

The window count and the two endpoints stay fixed. Each leg starts on its
usual rounded candidate grid. The precalculation evaluates each neighbouring
pair in both directions and obtains a BAR standard error in units of kT.
When the largest error exceeds 1.4 times their mean, each interval gets a
target width proportional to its current width divided by its error. Thus
the less precise intervals shrink. The cumulative widths give the target
positions after normalization.

The update follows [GrandFEP's lambda optimization](https://github.com/deGrootLab/GrandFEP/blob/5e94f82e10c657dbeccace07fe3febd077828524/grandfep/mdrun/lambda_opt.py).
cuFEP takes 80% of the proposed displacement and scales the whole update
down if a window would move by more than 0.08 in λ or 80% of the gap in its
direction of travel. Rounding to a candidate respects both limits. The
precalculation samples new and returning windows, reuses the samples of
unchanged windows and recomputes **all** neighbouring errors on the final
grid. No overlap insertion follows. The production estimator is unchanged.

Each entry in `provenance.bar_history` in the leg's `schedule.yaml` records
the sampled candidate indices, errors, ratio and action. The final status
is `balanced` when the ratio meets the target, `grid limited` when the
rounded move would leave the grid unchanged or merge windows, or
`iteration limit` after the last allowed redistribution if another move
would be possible. These describe the placement step only. An undefined
or nonpositive uncertainty stops placement and identifies the candidate
pair. Changing the placement method, BAR grid, precalculation times,
starting procedure or source leg on a saved BAR schedule requires
`--reschedule`, which starts sampling again. When `adaptive.legs: solvent`
is used, the complex copies the solvent grid and its placement history.
`cufep rbfe plan` shows the window count, maximum number of BAR
redistributions and error ratio threshold when this method is selected.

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
The controller writes the compressed topology with the first snapshot.
Workers receive no trajectory topology. Export requires a known end of
equilibration and a hybrid λ for each window. A completed legacy run can
still establish a zero equilibration length from its result record.

Export a leg to a new directory with

```sh
cufep rbfe export-trajectory path/to/edge/repeat_0/complex -o complex-windows
```

Load `topology.cif` and a window's `window_000.dcd` (or another index) for
coordinates and periodic boxes. Each line of `window_000.jsonl` describes
the corresponding frame in order, including `row`, `time_ps`, `equilibration`,
`state`, `lambda` and `replica`. A window can switch replicas between frames.
The atom order is that of the hybrid system, including dummy atoms and ghost
waters. **Exclude the zero-based atom indices in each frame's
`ghost_water_atoms` before measuring water occupancy.** The list contains
one group per inactive water and is empty when all waters are active.
