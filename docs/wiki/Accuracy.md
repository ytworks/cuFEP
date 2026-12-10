# Accuracy of cuFEP on TYK2 and A2A

[日本語](https://github.com/ytworks/cuFEP/wiki/Accuracy-ja)

This page compares the binding free energies of cuFEP with experiment on the two benchmark sets of the project,
TYK2 (a kinase in water, 16 ligands) and A2A (a GPCR in a lipid bilayer, 17 compounds), by both of its protocols:
absolute calculations (ABFE, `cufep run`) and relative calculations over a network of edges (RBFE,
`cufep rbfe`). Beside it are the published predictions of FEP+ and OpenFE for the same sets and the published
statistics of Felis, another ABFE method. The details of each protocol are on their own pages:

- [Absolute binding free energies (ABFE)](https://github.com/ytworks/cuFEP/wiki/Accuracy-ABFE)
- [Relative binding free energies (RBFE)](https://github.com/ytworks/cuFEP/wiki/Accuracy-RBFE)

Every number comes from the latest run of each full set with the defaults of cuFEP, recorded in the repository under
[benchmarks/results](https://github.com/ytworks/cuFEP/tree/main/benchmarks/results). Nothing was left out, rerun or
adjusted after the runs: a result that did not pass a check of the analysis is compared like the others and marked.
The pages give numbers, not verdicts.

- [Summary](#summary)
- [What was run](#what-was-run)
- [How to read the comparison](#how-to-read-the-comparison)
- [What these results do not say](#what-these-results-do-not-say)
- [Sources](#sources)

## Summary

Each method against experiment over all compounds of a set, each method centred on them (its mean set to the mean
of the experimental values, so that a constant offset does not count). In brackets: 95 % bootstrap intervals over
compounds; Felis's paper gives none.

<!-- table: overview -->

| set | method | compounds | RMSE after centring (kcal/mol) | Kendall tau | Pearson R^2 |
|---|---|---|---|---|---|
| TYK2 | cuFEP, absolute (mean of 3 calculations of 5 ns) | 16 | 0.88 [0.55, 1.12] | 0.43 [0.07, 0.76] | 0.55 [0.20, 0.85] |
| TYK2 | cuFEP, relative (1 calculation of 5 ns per edge) | 16 | 0.59 [0.41, 0.70] | 0.68 [0.42, 0.89] | 0.80 [0.60, 0.92] |
| TYK2 | FEP+ (published, relative) | 16 | 0.47 [0.28, 0.63] | 0.81 [0.61, 0.96] | 0.86 [0.73, 0.96] |
| TYK2 | OpenFE 1.0.1 (published, relative, 3 repeats of 5 ns) | 16 | 0.59 [0.38, 0.72] | 0.68 [0.43, 0.88] | 0.80 [0.65, 0.93] |
| TYK2 | Felis (the paper, absolute, 3 calculations of 5 ns) |  | 0.82 | 0.68 | 0.69 |
| A2A | cuFEP, absolute (mean of 3 calculations of 5 ns) | 17 | 1.73 [0.89, 2.30] | 0.37 [0.02, 0.66] | 0.27 [0.00, 0.68] |
| A2A | cuFEP, relative (1 calculation of 5 ns per edge) | 17 | 1.58 [0.77, 2.03] | 0.62 [0.36, 0.84] | 0.53 [0.09, 0.83] |
| A2A | FEP+ (published, relative) | 17 | 1.08 [0.58, 1.40] | 0.59 [0.28, 0.86] | 0.50 [0.08, 0.81] |
| A2A | Felis (the paper, absolute, 3 calculations of 5 ns) |  | 1.16 | 0.65 | 0.55 |

<!-- /table -->

![Each method against experiment: RMSE after centring and Kendall tau](images/overview_statistics.png)

The absolute calculations of the two methods that give them also have an offset common to all compounds, b =
mean(experiment - prediction), which the centring above removes (FEP+ and OpenFE are relative, so theirs is set
by their reference):

<!-- table: offset -->

| set | method | offset b (kcal/mol) |
|---|---|---|
| TYK2 | cuFEP, absolute (mean of 3 calculations of 5 ns) | 1.04 |
| TYK2 | Felis (the paper, absolute, 3 calculations of 5 ns) | 0.04 |
| A2A | cuFEP, absolute (mean of 3 calculations of 5 ns) | 3.94 |
| A2A | Felis (the paper, absolute, 3 calculations of 5 ns) | 2.74 |

<!-- /table -->

Both protocols of cuFEP on the same compounds, each centred on the compounds of its set:

![The dG of the same compounds by the absolute and the relative protocol](images/overview_abfe_rbfe.png)

What the numbers show, without a verdict:

- TYK2: the relative calculations of cuFEP have an RMSE after centring of 0.59 kcal/mol and a Kendall tau of
  0.68, the values of OpenFE on the same network (0.59, 0.68); FEP+ has 0.47 and 0.81. The absolute calculations
  have 0.88 and 0.43; Felis's paper gives 0.82 and 0.68 for its absolute calculations of the same length.
- A2A: the relative calculations have 1.58 and 0.62, FEP+ 1.08 and 0.59; the absolute calculations 1.73 and
  0.37, Felis 1.16 and 0.65.
- The absolute calculations of cuFEP come out more strongly bound than experiment by 1.04 kcal/mol on average on
  TYK2 (14 of 16 ligands) and by 3.94 on A2A (16 of 17); Felis's offsets are 0.04 and 2.74 in the same direction.
- After centring, the absolute minus the relative dG of a compound is 0.92 kcal/mol RMS on TYK2 (largest
  ejm_54, -1.96) and by 1.12 on A2A (largest 4m, -2.59, the one NOT RELIABLE result of all four runs).
- Three independent absolute calculations of a ligand have a standard deviation of 0.83 kcal/mol in the median on
  TYK2 (0.26 to 2.23) and 0.85 on A2A (0.39 to 1.35); the uncertainties are on the
  [ABFE page](https://github.com/ytworks/cuFEP/wiki/Accuracy-ABFE).

## What was run

cuFEP version 0.1, from Docker images built from the commits named, on one machine with eight GPUs, with NVIDIA's
cuPotential plugin for OpenMM as the compute backend. Each set ran with the settings of its example (5 ns of
production per lambda window; for A2A the receptor in a POPC bilayer) and every other setting at the defaults of
cuFEP; read by the code of commit 773cb0f, each run's recorded configuration is the one that commit writes for its
set. Force fields: ff14SB (protein), TIP3P (water), OpenFF 2.2.1 with AM1-BCC charges (ligand), Lipid21 POPC
(bilayer).

| set | protocol | commit | finished | calculations | results | legs on stock OpenMM |
|---|---|---|---|---|---|---|
| TYK2 | absolute | 8465a80 | 2026-12-03 | 3 per ligand | 16 of 16 ligands | none |
| A2A | absolute | 8465a80 | 2026-12-04 | 3 per ligand | 17 of 17 compounds | none |
| TYK2 | relative | 172ef9f | 2026-12-09 | 1 per edge | 22 of 22 edges, 16 compounds | both legs of 5 edges |
| A2A | relative | 773cb0f | 2026-12-10 | 1 per edge | 21 of 21 edges, 17 compounds | both legs of 1 edge |

- Absolute: three independent calculations per ligand, the default of cuFEP (`sampling.repeats: 3`); a ligand's
  value is their mean. Relative: one calculation per edge, the default of a relative run, on the LOMAP network that
  `cufep rbfe` plans for the set (TYK2: the 22 edges of the OpenFE benchmark).
- Commit 172ef9f is the head of the pull request that measured the ligand force field (#31); this run is its
  control arm with the default OpenFF 2.2.1, and the code of that run that the pull request kept is that of main.
- Stock OpenMM: the hybrid of these edges has hydrogens whose constraints the plugin's integrator cannot make, so
  both legs ran on stock OpenMM (the ABFE and RBFE pages name them).

## How to read the comparison

- Centring: an absolute calculation gives each compound a free energy of its own, with any offset common to all of
  them; a relative calculation gives differences, and its dG take their constant from a reference (cuFEP: the mean
  of the experimental values of the compounds of the run; the published FEP+ and OpenFE values: that of their own
  sets). Centring every method on the compounds compared makes the RMSE compare like with like; Kendall tau and
  R^2 do not depend on it. The RMSE after centring is the "RMSE after removing the mean error" of the absolute report
  and the "RMSE after offset" of the Felis paper.
- FEP+: the predictions published with the benchmark (Ross et al. 2023). OpenFE: the published results of the OpenFE
  benchmark (Baumann et al. 2026, IndustryBenchmarks2024, OpenFE 1.0.1, three repeats per edge), TYK2 only. Felis: the
  per-target statistics of its paper (Ding et al., arXiv:2603.22274 v3; ByteFF25 with AM1-BCC charges, three
  calculations of 5 ns averaged); its per-ligand values are not published. None of them was run for these pages.
- Error bars: of the absolute calculations, the standard deviation over the three calculations of a ligand; of the
  relative ones, the standard error of the estimate of the network. The intervals in brackets are 95 % bootstrap
  intervals over compounds; with 16 and 17 compounds they are wide.
- The checks of the analysis are those of the literature, made on every leg: NOT RELIABLE where two neighbouring
  lambda windows overlap by less than 0.03 (Klimovich et al. 2015); few independent samples where a window gives
  MBAR fewer than 50 uncorrelated samples (Mey et al. 2020).

## What these results do not say

- Two targets and 33 compounds; the intervals are wide, and the narrow experimental range of A2A (3.19 kcal/mol)
  leaves little room for rank correlations.
- One calculation per edge for the relative runs: a second run gives other numbers. Two relative calculations of
  one edge with the same settings have differed by 0.04 to 0.60 kcal/mol (`docs/plans/2026-11-28-rbfe-accuracy.md`).
- The published methods differ from cuFEP in force field, protocol and sampling; a difference between them mixes
  all of these.
- MD on GPUs is not reproducible to the bit. Nothing here concerns charged ligands, cofactors or other targets.
  No run time is given ([docs/LICENSING.md](https://github.com/ytworks/cuFEP/blob/main/docs/LICENSING.md)).

## Sources

- Ross et al., "The maximal and current accuracy of rigorous protein-ligand binding free energy calculations",
  Commun. Chem. 2023, 6, 222; the benchmark: https://github.com/schrodinger/public_binding_free_energy_benchmark
  (MIT licence).
- Baumann et al. 2026, the OpenFE industry benchmark (IndustryBenchmarks2024, v1.0.0):
  https://github.com/OpenFreeEnergy/IndustryBenchmarks2024.
- Ding, Liu, Wang, Xia, Wang and Yan, "Development and large-scale benchmarks of a protein-ligand absolute binding
  free energy toolkit", arXiv:2603.22274 (version 3, 9 November 2026); https://github.com/ByteDance-Seed/felis.
- Klimovich, Shirts and Mobley, "Guidelines for the analysis of free energy calculations", J. Comput. Aided Mol.
  Des. 2015, 29, 397.
- Mey et al., "Best Practices for Alchemical Free Energy Calculations", Living J. Comput. Mol. Sci. 2020, 2, 18378.
