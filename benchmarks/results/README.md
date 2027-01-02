# Recorded benchmark results

The [GrandFEP options](../../docs/rbfe-grandfep-audit.md) are opt-in.
The tables below use the settings of the recorded commits. They exclude
the earlier Stage 1a runs on `ad9b6c4`. No accuracy results from the
[revised protocols](../../docs/plans/2026-12-30-rbfe-grandfep-revision.md) are reported here.

These full absolute and relative runs used the defaults at the recorded commits. All ligands and their original
values are included. In the absolute records, legs that had no result, and
one that had a result on the other backend, were run again so that every leg of them is on the plugin (below); in
the relative records both legs of six edges are on stock OpenMM, which the report names (below). The figures and the comparison with experiment,
FEP+, OpenFE and another ABFE method are in the wiki:
[overview](../../docs/wiki/Accuracy.md), [absolute](../../docs/wiki/Accuracy-ABFE.md),
[relative](../../docs/wiki/Accuracy-RBFE.md) (Japanese: [概要](../../docs/wiki/Accuracy-ja.md),
[絶対](../../docs/wiki/Accuracy-ABFE-ja.md), [相対](../../docs/wiki/Accuracy-RBFE-ja.md)).

- Every run used an image built from the commit named (`docker/Dockerfile`, with NVIDIA's cuPotential plugin), on one
  machine with eight GPUs, and the settings of the set's example (5 ns of production per lambda window; for A2A the
  POPC bilayer, `membrane.enabled`). `resolved_config.yaml` holds every setting of the run, as the run
  wrote it (`solvation.box_shape: auto` is recorded as what it became: `dodecahedron` in water, `cube` in the
  bilayer). For the relative records, read by the loader of commit 773cb0f, each is the setting that commit writes
  for its set (`cufep benchmark configs`), and the settings added after the run take their defaults, which are the
  behaviour of the run.

## Absolute binding free energies

`cufep benchmark run <set> --tier full --repeats 3`: three independent calculations per ligand, the default of
`sampling.repeats` since 2026-12-05. A ligand's binding free energy is the mean of its three calculations.

| set | directory | ligands with a result | calculation | report |
|---|---|---|---|---|
| TYK2 (`tyk2`) | [tyk2](tyk2) | 16 of 16 | 2026-12-16, 3 calculations per ligand, the images below (502b183 put the set together) | the one the run wrote |
| A2A (`a2a`) | [a2a](a2a) | 17 of 17 | 2026-12-17, 3 calculations per ligand, the images below (502b183 put the set together) | the one the run wrote |

- Report: `cufep benchmark report <set> <directory>` of the commit that made these records (502b183), from the run's
  `summary.json`; the same command gives `benchmark_report.md` and `benchmark_report.csv` again.
- Files: `benchmark_report.md` (statistics and tables), `benchmark_report.csv` (per ligand),
  `benchmark_report.png` (calculated against experiment, error bars the standard deviation over the three
  calculations), `benchmark_report_ligands.png` (each ligand, and the signed errors), `summary.csv` and
  `summary.json` (the result of every ligand and of each of its calculations, with their legs, checks and messages),
  `resolved_config.yaml`.
- No ligand of either set is NOT RELIABLE.
- Which versions ran what: the calculations were made with the images of commits `e9fc5fe`, `b5f706b` and
  `502b183`, which differ in the recovery of a stopped run and in what a result records, not in the alchemical path,
  the windows, the sampling or the analysis; `502b183` finished the last legs and put every set together. Eight
  complex legs of TYK2 were run again so that every leg of this record is on the cuPotential backend; what each
  held when it was set aside is in `<ligand>/repeat_<n>/complex/previous_1/` of the run:

  | complex leg | repeats | what it held when it was set aside |
  |---|---|---|
  | `ejm_46` | 0, 1, 2 | no result: the job process ended without one (exit code 143) |
  | `ejm_54` | 0 | a finished result on stock OpenMM, run again on cuPotential |
  | `ejm_54` | 2 | no result: a worker failed twice from the same configurations at iteration 1832 (a particle coordinate was NaN) |
  | `ejm_55` | 0, 1, 2 | no result: the CUDA device could not be loaded |

  The log records the backend and these legs before they were run again. In A2A, 4o was resumed after the fault of
  its GPU and 4j was run once more on its own. Every leg of both of these absolute records is on cuPotential, each
  with 5 ns of production per window.
- To make the records again: `cufep benchmark run <set> --tier full --repeats 3` (the configuration of the set, not
  of one ligand: the `ligand_names` of the kept `resolved_config.yaml` are those of the last single run, `ejm_54`
  and `4j`).
- These runs are the defaults of 2026-12-17: the Boresch restraint comes on by the table of the path `staged`
  (`alchemy.restraint_schedule`), the proper torsions about the rotatable bonds are softened
  (`alchemy.torsion_softening: rotatable`), and the complex leg of adaptive lambda scheduling starts from the rows
  of that table (`lambda_schedule.adaptive.initial_windows.complex`). The records before these (the defaults until
  then, commit 8465a80, 2026-12-03 and 2026-12-04) are in the tree of commit e997e87; the one-calculation records
  before them (commit e77a6c5) in the tree of commit 773cb0f.

## Relative binding free energies

`cufep benchmark run <set> --tier full --protocol rbfe`: every compound of the set on the LOMAP network of
`cufep rbfe`, one calculation per edge, with the defaults at the recorded commits (REST2 on the atoms the transformation
changes, `sampling.rest2.region: perturbed`; terminal flip moves; the bonded terms of dummies at junctions separated,
`alchemy.dummy_bonded_terms: separated`; adaptive lambda scheduling from 9 windows per leg, grand canonical moves of water in the
complex leg). The report compares the run with experiment, FEP+ (Ross et al. 2023) and OpenFE (IndustryBenchmarks2024,
TYK2 only); the uncertainty of an OpenFE edge is the published one, the standard deviation propagated from the three
repeats of its complex and of its solvent leg.

| set | directory | edges with a ddG | compounds with a dG | calculation | report |
|---|---|---|---|---|---|
| TYK2 (`tyk2`) | [tyk2_rbfe](tyk2_rbfe) | 22 of 22 | 16 of 16 | 2026-12-09, commit 172ef9f | made again by commit 773cb0f |
| A2A (`a2a`) | [a2a_rbfe](a2a_rbfe) | 21 of 21 | 17 of 17 | 2026-12-10, commit 773cb0f | made again by commit 773cb0f |

- Report: `cufep benchmark report <set> <directory> --protocol rbfe` of commit 773cb0f, from the files kept here (a unit
  test holds the recorded reports to that). The tables are those the runs wrote; the line that names the settings of
  cuFEP names the ligand force field instead of "the settings of the set's relative example", because the
  configuration files of the run are not kept here.
- Files: `rbfe_report.md` (statistics and tables), `rbfe_report_ligands.csv`, `rbfe_report_edges.csv`,
  `rbfe_report.png` (dG of the compounds, each method centred), `rbfe_report_edges.png` (ddG of the edges), and the
  run's `summary.json`, `edges.csv`, `ligands.csv`, `network.json`, `resolved_config.yaml`.
- Legs on stock OpenMM: their hybrid has hydrogens whose constraints the plugin's integrator cannot make (CCMA), so
  both legs of these edges ran on stock OpenMM; the report names them. TYK2: ejm_31~ejm_45, ejm_42~ejm_54, ejm_43~ejm_42, ejm_50~ejm_42, ejm_50~ejm_55. A2A: 4d~4f.
- The records before these (commit 957a9cf, 2026-11-28, with the defaults a relative run had before 2026-11-30) are in
  the tree of commit 773cb0f.
