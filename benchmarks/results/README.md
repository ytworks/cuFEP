# Recorded benchmark results

The latest run of each full set with the defaults of cuFEP, by absolute and by relative calculations, recorded as it
came out: nothing was left out, rerun or adjusted. How to read them, with figures and the comparison with experiment,
FEP+, OpenFE and another ABFE method, is in the wiki:
[overview](../../docs/wiki/Accuracy.md), [absolute](../../docs/wiki/Accuracy-ABFE.md),
[relative](../../docs/wiki/Accuracy-RBFE.md) (Japanese: [概要](../../docs/wiki/Accuracy-ja.md),
[絶対](../../docs/wiki/Accuracy-ABFE-ja.md), [相対](../../docs/wiki/Accuracy-RBFE-ja.md)).

- Every run used an image built from the commit named (`docker/Dockerfile`, with NVIDIA's cuPotential plugin), on one
  machine with eight GPUs, and the settings of the set's example (5 ns of production per lambda window; for A2A the
  POPC bilayer, `membrane.enabled`). `resolved_config.yaml` holds every setting of the run. Read by the loader of
  commit 773cb0f, each is the setting that commit writes for its set (`cufep benchmark configs`): the settings added
  after the run take their defaults, which are the behaviour of the run, and `solvation.box_shape: auto` is recorded
  as what it became (`dodecahedron` in water, `cube` in the bilayer).
- No run time is recorded here (`docs/LICENSING.md`): the files of the runs that give it (`timing.json`, the logs) are
  left out.

## Absolute binding free energies

`cufep benchmark run <set> --tier full --repeats 3`: three independent calculations per ligand, the default of
`sampling.repeats` since 2026-12-05. A ligand's binding free energy is the mean of its three calculations.

| set | directory | ligands with a result | calculation | report |
|---|---|---|---|---|
| TYK2 (`tyk2`) | [tyk2](tyk2) | 16 of 16 | 2026-12-03, commit 8465a80, 3 calculations per ligand | the one the run wrote |
| A2A (`a2a`) | [a2a](a2a) | 17 of 17 | 2026-12-04, commit 8465a80, 3 calculations per ligand | the one the run wrote |

- Report: the one the run wrote at its end; `cufep benchmark report <set> <directory>` of commit 773cb0f gives the same
  `benchmark_report.md` and `benchmark_report.csv` again from the run's `summary.json`.
- Files: `benchmark_report.md` (statistics and tables), `benchmark_report.csv` (per ligand),
  `benchmark_report.png` (calculated against experiment, error bars the standard deviation over the three
  calculations), `benchmark_report_ligands.png` (each ligand, and the signed errors), `summary.csv` and
  `summary.json` (the result of every ligand and of each of its calculations, with their legs, checks and messages),
  `resolved_config.yaml`.
- A2A 4m is NOT RELIABLE: in the complex leg of its third calculation the first two lambda windows of the restrain
  stage overlap by 0.019. It is compared with experiment like the others.
- The records before these (one calculation per ligand, commit e77a6c5, 2026-11-22) are in the tree of commit
  773cb0f; the wiki puts their statistics beside these.

## Relative binding free energies

`cufep benchmark run <set> --tier full --protocol rbfe`: every compound of the set on the LOMAP network of
`cufep rbfe`, one calculation per edge, with the defaults of a relative run (REST2 on the atoms the transformation
changes, `sampling.rest2.region: perturbed`; terminal flip moves; the bonded terms of dummies at junctions separated,
`alchemy.dummy_bonded_terms: separated`; adaptive lambda scheduling of each leg; grand canonical moves of water in the
complex leg). The report compares the run with experiment, FEP+ (Ross et al. 2023) and OpenFE (IndustryBenchmarks2024,
TYK2 only); the uncertainty of an OpenFE edge is the published one, the standard deviation propagated from the three
repeats of its complex and of its solvent leg.

| set | directory | edges with a ddG | compounds with a dG | calculation | report |
|---|---|---|---|---|---|
| TYK2 (`tyk2`) | [tyk2_rbfe](tyk2_rbfe) | 22 of 22 | 16 of 16 | 2026-12-09, commit 172ef9f | made again by commit 773cb0f |
| A2A (`a2a`) | [a2a_rbfe](a2a_rbfe) | 21 of 21 | 17 of 17 | 2026-12-10, commit 773cb0f | made again by commit 773cb0f |

- Commit 172ef9f is the head of pull request #31 that measured the ligand force field
  (`docs/plans/2026-12-07-gaff-ligand-benchmarks.md`); this is its control arm, `forcefield.ligand: openff-2.2.1`.
  The code of that run that the pull request kept is the code of main (773cb0f).
- Report: `cufep benchmark report <set> <directory> --protocol rbfe` of commit 773cb0f, from the files kept here (a unit
  test holds the recorded reports to that). The tables are those the runs wrote; the line that names the settings of
  cuFEP names the ligand force field instead of "the settings of the set's relative example", because the
  configuration files of the run are not kept here.
- Files: `rbfe_report.md` (statistics and tables), `rbfe_report_ligands.csv`, `rbfe_report_edges.csv`,
  `rbfe_report.png` (dG of the compounds, each method centred), `rbfe_report_edges.png` (ddG of the edges), and the
  run's `summary.json`, `edges.csv`, `ligands.csv`, `network.json`, `resolved_config.yaml`.
- Legs on stock OpenMM: their hybrid has hydrogens whose constraints the plugin's integrator cannot make (CCMA), so
  both legs of these edges ran on stock OpenMM (the owner's decision of 2026-11-27 to keep the fallback); the report
  names them. TYK2: ejm_31~ejm_45, ejm_42~ejm_54, ejm_43~ejm_42, ejm_50~ejm_42, ejm_50~ejm_55. A2A: 4d~4f.
- The records before these (commit 957a9cf, 2026-11-28, with the defaults a relative run had before 2026-11-30) are in
  the tree of commit 773cb0f; the wiki puts their statistics beside these.
