# Reusing a solvent leg in ABFE and RBFE

Use `output.reuse_solvent_from` to compare two calculations that differ only
in complex water sampling. Leave it unset for an ordinary calculation. In a
new output directory cuFEP copies the preparation and completed solvent data
of every selected ligand or directed edge and repeat. Only complex jobs are
scheduled. This is optional for both `cufep run` and `cufep rbfe run`.

## A matched pair

Run a control first. This example uses a neutral one-record SDF with the two
YAML files in the current directory.

```yaml
# control.yaml
system: {protein: protein.pdb, ligand: ligand.sdf}
output: {dir: runs/control}
```

```yaml
# swap.yaml
system: {protein: protein.pdb, ligand: ligand.sdf}
sampling:
  water_swap: {enabled: true}
output:
  dir: runs/swap
  reuse_solvent_from: runs/control
```

```bash
cufep run control.yaml
cufep run swap.yaml
```

For a relative pair use `system.ligands` with a two-pose SDF in both files,
set `sampling.gcmc.enabled: false` in both for an NPT versus Water-Swap
comparison, and use `cufep rbfe run`. Use separate directories for each
protocol. A relative `reuse_solvent_from` path starts at the YAML file's
directory. A relative `output.dir` starts at the working directory.

## Conditions and restart

- Use the same cuFEP code and OpenMM version, input paths and file contents,
  selected states and edges, backend and precision, seeds, length, repeats,
  and analysis settings. The `resources` section can change both on transfer
  and on restart, including when `gpus: auto` finds different free devices.
  The two runs can differ in their output paths and in `sampling.gcmc` and
  `sampling.water_swap`. Each run keeps its own water settings on restart.
  The water moves must satisfy
  their own [compatibility rules](configuration.md#one-ligand-and-optional-water-swap).
- A source must be a complete ordinary calculation with its original
  `.cufep-inputs.json`, resolved configuration, preparation, leg results,
  samples, schedules and checkpoints. An older run without provenance or
  a run that already reused solvent cannot serve as the control. For public
  benchmark maps use [the benchmark command](../benchmarks/README.md#published-maps).
- For ABFE, a solvent start tied to a new complex representative frame
  cannot be shared. Use the default pre-equilibration start for both runs.
- Use a new or empty directory for the target. Files, symbolic links and
  broken links cannot serve as transfer destinations.
- Use the full selection. A reschedule or a solvent job would break the pairing.
  The initial transfer holds both directory locks and publishes the copy
  by renaming a staged directory. Keep `solvent_source.json` and the same
  YAML on resume. cuFEP checks the stored source identity and the local data
  before continuing. The original run directory can be offline after transfer.

## Interpreting the comparison

`solvent_comparison.json` reports the new estimate minus the control per
ligand or directed edge, in kcal/mol. For ABFE the paired term includes
restraint release. The identical solvent contribution cancels.
`shared_solvent_variance` is the solvent contribution to the covariance of
the two means, in (kcal/mol)². With multiple repeats, `difference_se` is
the sample standard deviation of the paired differences divided by the
square root of the repeat count. A single pair gives `null` because it
cannot establish the covariance of the two complex simulations. Each
run retains its own results and uncertainties. An incomplete pair yields
no comparison.
