# Accuracy of cuFEP: absolute binding free energies

[日本語](https://github.com/ytworks/cuFEP/wiki/Accuracy-ABFE-ja) ·
[Overview](https://github.com/ytworks/cuFEP/wiki/Accuracy) ·
[Relative binding free energies](https://github.com/ytworks/cuFEP/wiki/Accuracy-RBFE)

This page reports how close the absolute binding free energies of cuFEP (`cufep run`) come to experiment on the
full TYK2 and A2A sets, side by side with the FEP+ predictions published with the same sets and with the published
statistics of Felis, another ABFE method. Every number comes from one run of each set with three independent
calculations per ligand, recorded in the repository under
[benchmarks/results](https://github.com/ytworks/cuFEP/tree/main/benchmarks/results) (`tyk2`, `a2a`). Nothing was
left out, rerun or adjusted after the run: a ligand whose result did not pass a check of the analysis is compared
like all others, and marked. The page gives numbers, not verdicts.

- [Summary](#summary)
- [What was calculated](#what-was-calculated)
- [The reference data](#the-reference-data)
- [How to read the comparison](#how-to-read-the-comparison)
- [TYK2](#tyk2)
- [A2A](#a2a)
- [Comparison with Felis](#comparison-with-felis)
- [Compared with the record before](#compared-with-the-record-before)
- [What these results do not say](#what-these-results-do-not-say)
- [Reproducing the results](#reproducing-the-results)
- [Sources](#sources)

## Summary

- TYK2, 16 ligands: RMSE after removing the mean error 0.88 kcal/mol [0.55, 1.12], Kendall tau 0.43 [0.07, 0.76],
  mean signed error -1.04 [-1.46, -0.60]; FEP+ 0.47, 0.81 and 0.00.
- A2A, 17 compounds: 1.73 [0.89, 2.30], 0.37 [0.02, 0.66] and -3.94 [-4.71, -3.10]; FEP+ 1.08, 0.59 and -0.16.
- By the definitions of the Felis paper, which also averages three calculations of 5 ns: RMSE after the offset 0.88
  (Felis 0.82) and 1.73 (1.16), Kendall tau 0.43 (0.68) and 0.37 (0.65), offset 1.04 (0.04) and 3.94 (2.74).
- 14 of the 16 TYK2 ligands and 16 of the 17 A2A compounds come out more strongly bound than experiment.
- One result is NOT RELIABLE: A2A 4m, where two lambda windows of the complex leg of one of its three calculations
  overlap by 0.019. Every ligand has a leg with a lambda window of fewer than 50 independent samples.
- The three calculations of a ligand have a standard deviation of 0.26 to 2.23 kcal/mol on TYK2 (median 0.83) and
  0.39 to 1.35 on A2A (median 0.85). One calculation alone gives an RMSE after the offset of 1.00 to 1.43 (TYK2) and
  1.65 to 2.12 (A2A), their mean 0.88 and 1.73.

## What was calculated

cuFEP version 0.1 at commit `8465a80`, from a Docker image built from that commit on one machine with eight GPUs,
with NVIDIA's cuPotential plugin for OpenMM as the compute backend (all 198 legs ran on it). Each set ran with the
settings of its example
([examples/kinase_tyk2/config.yaml](https://github.com/ytworks/cuFEP/blob/main/examples/kinase_tyk2/config.yaml),
[examples/membrane_a2a/config.yaml](https://github.com/ytworks/cuFEP/blob/main/examples/membrane_a2a/config.yaml))
and three calculations per ligand, which is the default of cuFEP since 5 December 2026; read by the code of commit
773cb0f, the recorded configuration of each run is the one that commit writes for its set. Every setting and its
basis is in [docs/configuration.md](https://github.com/ytworks/cuFEP/blob/main/docs/configuration.md); the method
is in [docs/protocol.md](https://github.com/ytworks/cuFEP/blob/main/docs/protocol.md).

| setting | value |
|---|---|
| method | absolute binding free energy by double decoupling; Boresch restraints, anchor atoms chosen from the protein-ligand interactions of unrestrained MD of the complex (`restraints.selection: interactions`: four runs of 3 ns from the input pose, the last 2 ns of each analysed, 800 frames) |
| force fields | ff14SB (protein), TIP3P (water), OpenFF 2.2.1 with AM1-BCC charges (ligand), Lipid21 POPC (the A2A bilayer) |
| conditions | 298.15 K, 1 bar, ionic strength 0.15 M; time step 4 fs with hydrogen mass repartitioning (3 amu) |
| before the alchemical run | complex leg 0.25 ns NVT, 0.5 ns NPT and 5 ns of MD; solvent leg 0.1, 0.2 and 0.5 ns; A2A: 10 ns of equilibration of the bilayer |
| lambda windows | adaptive lambda scheduling (Midgley et al. 2025). Complex leg: from 30 windows (restrain 6, discharge 11, vanish 15), a window added where two neighbouring windows alone overlap by 0.30 or less. Solvent leg: from 5 and 9 windows, threshold 0.18 of the overlap matrix of a stage. The windows start from a walk of 5 ps |
| sampling | Hamiltonian replica exchange, 2.5 ps per iteration; REST2 on the ligand and the residues within 0.4 nm of it, scale 1.5 |
| per lambda window | 1 ns of equilibration and 5 ns of production (the default of cuFEP is 10 ns; the examples and the benchmarks set 5 ns) |
| calculations | three independent calculations per ligand, each with its own pre-equilibration, restraint and lambda windows; the binding free energy of a ligand is their mean and its uncertainty their standard deviation |
| analysis | MBAR minus the long-range dispersion correction; standard error of a calculation from blocks of time, not below the analytical one; version 10 of the analysis |

## The reference data

The sets come from the Schrödinger public binding free energy benchmark (Ross et al. 2023, MIT licence); cuFEP uses
its input files unmodified ([benchmarks/README.md](https://github.com/ytworks/cuFEP/blob/main/benchmarks/README.md)).

| set | target | ligands | experimental range (kcal/mol) | source of the set |
|---|---|---|---|---|
| `tyk2` (`jacs_set/tyk2`) | TYK2 kinase (PDB 4GIH), in water | 16 | -11.70 to -7.42 (4.28) | doi:10.1021/ja512751q |
| `a2a` (`gpcrs/a2a_hip278`) | adenosine A2A receptor (PDB 5OLZ), in a POPC bilayer | 17 compounds | -12.07 to -8.89 (3.19) | doi:10.1021/acs.jcim.0c00449 |

- Experiment: the experimental binding free energy of each ligand given with the set (`r_exp_dg` in its SDF, the
  same as `Exp. dG` in the FEP+ results file).
- FEP+: `Pred. dG` of the FEP+ results file published with the set (`tyk2_out.csv`; for A2A
  `a2a_hip278_sbpkacorr_out.csv`). These come from relative calculations over a map of perturbations, shifted as a
  whole to the experimental mean of the published set. They are taken as published; FEP+ was not run for this page.
- The states of the ligands: TYK2 has one neutral record per compound. The A2A source holds 29 records for its 17
  compounds (rotamers, enantiomers, deprotonated forms); cuFEP 0.1 treats neutral ligands only, and the record used
  is the one the FEP+ results file reports, which is neutral for every compound
  ([benchmarks/a2a/ligands.csv](https://github.com/ytworks/cuFEP/blob/main/benchmarks/a2a/ligands.csv)).

## How to read the comparison

- cuFEP computes absolute binding free energies; the FEP+ values are relative ones shifted to the experimental mean.
  The raw mean signed error, RMSE and MUE of cuFEP therefore include any offset common to all its values, while
  those of FEP+ have the offset removed by the shift. These three rows are not like for like. The rows that compare
  the two methods like for like are the RMSE after removing each method's mean error, the pairwise ddG RMSE,
  Kendall tau, Spearman rho, Pearson r and Pearson R^2.
- The values in brackets are 95 % bootstrap intervals over ligands (2000 resamples). With 16 and 17 ligands they are
  wide.
- The value of a ligand is the mean of its three calculations; its error bar in the figures is their standard
  deviation. The calculations are numbered 1 to 3 here; the files of the run number them from 0 (`repeat_0` ...).
- Two checks of the literature are made on every leg. NOT RELIABLE: two neighbouring lambda windows overlap by less
  than 0.03 (Klimovich et al. 2015). Few independent samples: a lambda window gives MBAR fewer than 50 uncorrelated
  samples (Mey et al. 2020). Every ligand with a result is in the statistics, NOT RELIABLE ones included; they are
  drawn as open circles, and a second table compares them and the other ligands apart.

## TYK2

16 of 16 ligands have a binding free energy from three calculations each. No result is NOT RELIABLE: the lowest
overlap of neighbouring lambda windows in a calculation is 0.100 to 0.164. Every ligand has a leg with a lambda
window of fewer than 50 independent samples. Adaptive lambda scheduling ended the complex legs with 32 to 36
windows and the solvent legs with 16 to 19. Every one of the 48 restraints was chosen from the hydrogen bond of the
ligand with the backbone of VAL 981, present in 734 to 783 of the 800 frames analysed.

![TYK2: calculated against experiment](images/abfe_tyk2_scatter.png)

![TYK2: each ligand, and the signed errors](images/abfe_tyk2_ligands.png)

Statistics over all 16 ligands (kcal/mol; 95 % bootstrap intervals in brackets):

<!-- table: abfe_tyk2_statistics -->

| statistic | cuFEP | FEP+ |
|---|---|---|
| mean signed error (kcal/mol) | -1.04 [-1.46, -0.60] | 0.00 [-0.23, 0.23] |
| RMSE, raw (kcal/mol) | 1.36 [0.97, 1.70] | 0.47 [0.29, 0.65] |
| MUE, raw (kcal/mol) | 1.17 [0.83, 1.51] | 0.37 [0.24, 0.53] |
| RMSE after removing the mean error (kcal/mol) | 0.88 [0.55, 1.12] | 0.47 [0.28, 0.63] |
| pairwise ddG RMSE (kcal/mol) | 1.28 [0.81, 1.64] | 0.69 [0.41, 0.92] |
| Kendall tau | 0.43 [0.07, 0.76] | 0.81 [0.61, 0.96] |
| Spearman rho | 0.62 [0.18, 0.88] | 0.93 [0.75, 0.99] |
| Pearson r | 0.74 [0.44, 0.92] | 0.93 [0.85, 0.98] |
| Pearson R^2 | 0.55 [0.20, 0.85] | 0.86 [0.73, 0.96] |

<!-- /table -->

Every ligand, its three calculations, their mean and standard deviation (kcal/mol):

<!-- table: abfe_tyk2_ligands -->

| ligand | experiment | calculation 1 | calculation 2 | calculation 3 | mean | SD | mean - experiment | FEP+ | FEP+ - experiment |
|---|---|---|---|---|---|---|---|---|---|
| jmc_23 | -11.70 | -12.14 | -12.80 | -11.23 | -12.06 | 0.79 | -0.36 | -11.27 | +0.43 |
| ejm_46 | -11.31 | -11.76 | -10.24 | -13.04 | -11.68 | 1.40 | -0.37 | -10.82 | +0.49 |
| jmc_27 | -11.28 | -11.25 | -11.12 | -13.66 | -12.01 | 1.43 | -0.73 | -11.10 | +0.18 |
| jmc_28 | -10.98 | -11.60 | -8.21 | -12.41 | -10.74 | 2.23 | +0.24 | -10.34 | +0.64 |
| jmc_30 | -10.94 | -12.61 | -11.68 | -12.37 | -12.22 | 0.48 | -1.28 | -11.13 | -0.19 |
| ejm_54 | -10.53 | -12.85 | -11.00 | -14.18 | -12.67 | 1.60 | -2.14 | -10.38 | +0.15 |
| ejm_42 | -9.78 | -9.62 | -8.30 | -8.99 | -8.97 | 0.66 | +0.81 | -9.95 | -0.17 |
| ejm_47 | -9.70 | -10.25 | -11.04 | -9.61 | -10.30 | 0.71 | -0.60 | -9.94 | -0.24 |
| ejm_45 | -9.56 | -11.59 | -10.75 | -10.61 | -10.98 | 0.53 | -1.42 | -9.66 | -0.10 |
| ejm_31 | -9.54 | -10.31 | -9.65 | -9.92 | -9.96 | 0.33 | -0.42 | -9.91 | -0.37 |
| ejm_55 | -9.21 | -9.37 | -12.22 | -10.81 | -10.80 | 1.43 | -1.59 | -10.34 | -1.13 |
| ejm_48 | -9.00 | -10.85 | -9.60 | -12.36 | -10.94 | 1.38 | -1.94 | -8.86 | +0.14 |
| ejm_50 | -8.98 | -11.99 | -11.23 | -11.83 | -11.68 | 0.40 | -2.70 | -9.40 | -0.42 |
| ejm_43 | -8.26 | -9.56 | -9.69 | -9.18 | -9.48 | 0.26 | -1.22 | -8.30 | -0.04 |
| ejm_49 | -7.75 | -10.03 | -9.68 | -8.37 | -9.36 | 0.87 | -1.61 | -8.05 | -0.30 |
| ejm_44 | -7.42 | -10.25 | -9.25 | -6.59 | -8.70 | 1.89 | -1.28 | -6.48 | +0.94 |

<!-- /table -->

The lambda windows of each calculation after adaptive scheduling, the lowest overlap of neighbouring windows over the
three, the interaction the restraint was chosen from, and the flags of the checks:

<!-- table: abfe_tyk2_checks -->

| ligand | windows complex | windows solvent | lowest overlap | restraint (interaction) | flags |
|---|---|---|---|---|---|
| jmc_23 | 35, 34, 34 | 19, 18, 17 | 0.142 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, solvent leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3 |
| ejm_46 | 33, 36, 33 | 17, 18, 17 | 0.131 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3, solvent leg of calculation 3 |
| jmc_27 | 33, 32, 34 | 18, 17, 19 | 0.150 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, solvent leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3 |
| jmc_28 | 35, 35, 36 | 17, 17, 18 | 0.138 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, solvent leg of calculation 1, complex leg of calculation 2, solvent leg of calculation 2, solvent leg of calculation 3 |
| jmc_30 | 36, 34, 35 | 18, 18, 18 | 0.100 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3, solvent leg of calculation 3 |
| ejm_54 | 33, 35, 35 | 17, 18, 17 | 0.144 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 2, complex leg of calculation 3, solvent leg of calculation 3 |
| ejm_42 | 34, 32, 34 | 18, 16, 17 | 0.142 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, solvent leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3, solvent leg of calculation 3 |
| ejm_47 | 34, 35, 33 | 18, 17, 19 | 0.150 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, solvent leg of calculation 1, complex leg of calculation 2, solvent leg of calculation 2, complex leg of calculation 3 |
| ejm_45 | 34, 34, 35 | 18, 18, 18 | 0.130 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, solvent leg of calculation 1, solvent leg of calculation 2, solvent leg of calculation 3 |
| ejm_31 | 33, 35, 34 | 18, 17, 18 | 0.149 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, solvent leg of calculation 2, complex leg of calculation 3 |
| ejm_55 | 33, 33, 33 | 18, 17, 19 | 0.140 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, solvent leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3, solvent leg of calculation 3 |
| ejm_48 | 36, 34, 35 | 18, 17, 18 | 0.147 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, solvent leg of calculation 2 |
| ejm_50 | 34, 33, 34 | 18, 18, 19 | 0.146 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, complex leg of calculation 3 |
| ejm_43 | 34, 34, 35 | 18, 19, 18 | 0.128 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3 |
| ejm_49 | 34, 34, 36 | 17, 17, 17 | 0.158 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, solvent leg of calculation 2, complex leg of calculation 3 |
| ejm_44 | 35, 35, 35 | 17, 18, 18 | 0.147 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3 |

<!-- /table -->

What the numbers show, without a verdict:

- 14 of 16 ligands come out more strongly bound than experiment; the mean signed error is -1.04 kcal/mol.
- The largest deviations are ejm_50 (-2.70), ejm_54 (-2.14), ejm_48 (-1.94), ejm_49 (-1.61) and ejm_55 (-1.59).
- The three calculations differ most for jmc_28 (standard deviation 2.23), ejm_44 (1.89) and ejm_54 (1.60).
- The example ligand ejm_31 came out at -9.96 kcal/mol (calculations -10.31, -9.65 and -9.92; experiment -9.54).

## A2A

17 of 17 compounds have a binding free energy from three calculations each. One is NOT RELIABLE: 4m, where lambda
windows 0 and 1 of the restrain stage (lambda 0 and 0.2) of the complex leg of its third calculation overlap by 0.019
among all iterations and 0.029 among the samples of the estimate. In the other 50 calculations the lowest overlap is
0.049 (the complex leg of the second calculation of 4m) to 0.175. Every compound has a complex leg with a lambda window of fewer than 50 independent samples.
Adaptive lambda scheduling ended the complex legs with 30 to 34 windows and the solvent legs with 16 to 20. Of the
51 restraints, 30 were chosen from the hydrogen bond with ASN 253, 13 from the stacking with PHE 168 and 8 from the
hydrogen bond with GLU 169, present in 736 to 798 of the 800 frames analysed; the three calculations of 10 compounds
chose more than one of them.

![A2A: calculated against experiment](images/abfe_a2a_scatter.png)

![A2A: each compound, and the signed errors](images/abfe_a2a_ligands.png)

Statistics over all 17 compounds (kcal/mol; 95 % bootstrap intervals in brackets):

<!-- table: abfe_a2a_statistics -->

| statistic | cuFEP | FEP+ |
|---|---|---|
| mean signed error (kcal/mol) | -3.94 [-4.71, -3.10] | -0.16 [-0.68, 0.36] |
| RMSE, raw (kcal/mol) | 4.30 [3.61, 4.94] | 1.09 [0.68, 1.43] |
| MUE, raw (kcal/mol) | 3.96 [3.16, 4.71] | 0.84 [0.53, 1.18] |
| RMSE after removing the mean error (kcal/mol) | 1.73 [0.89, 2.30] | 1.08 [0.58, 1.40] |
| pairwise ddG RMSE (kcal/mol) | 2.53 [1.29, 3.35] | 1.58 [0.85, 2.05] |
| Kendall tau | 0.37 [0.02, 0.66] | 0.59 [0.28, 0.86] |
| Spearman rho | 0.53 [0.05, 0.82] | 0.73 [0.35, 0.95] |
| Pearson r | 0.52 [0.02, 0.83] | 0.71 [0.28, 0.90] |
| Pearson R^2 | 0.27 [0.00, 0.68] | 0.50 [0.08, 0.81] |

<!-- /table -->

The NOT RELIABLE compound and the others apart (kcal/mol):

<!-- table: abfe_a2a_breakdown -->

| statistic | cuFEP, NOT RELIABLE (1) | FEP+, the same ligands | cuFEP, the others (16) | FEP+, the same ligands |
|---|---|---|---|---|
| mean signed error (kcal/mol) | -7.36 | -1.16 | -3.72 | -0.09 |
| RMSE, raw (kcal/mol) | 7.36 | 1.16 | 4.03 | 1.09 |
| MUE, raw (kcal/mol) | 7.36 | 1.16 | 3.75 | 0.82 |
| RMSE after removing the mean error (kcal/mol) | N/A | N/A | 1.55 | 1.08 |

<!-- /table -->

Every compound, its three calculations, their mean and standard deviation (kcal/mol):

<!-- table: abfe_a2a_ligands -->

| ligand | experiment | calculation 1 | calculation 2 | calculation 3 | mean | SD | mean - experiment | FEP+ | FEP+ - experiment |
|---|---|---|---|---|---|---|---|---|---|
| 4e | -12.07 | -15.49 | -16.07 | -16.63 | -16.06 | 0.57 | -3.99 | -11.01 | +1.06 |
| 4n | -11.55 | -15.81 | -15.47 | -16.41 | -15.89 | 0.48 | -4.34 | -13.93 | -2.38 |
| 4k | -11.54 | -16.09 | -16.86 | -15.17 | -16.04 | 0.85 | -4.49 | -12.00 | -0.46 |
| 4r | -11.46 | -15.81 | -15.33 | -14.58 | -15.24 | 0.62 | -3.78 | -12.31 | -0.85 |
| 4c | -11.46 | -13.80 | -14.80 | -16.47 | -15.02 | 1.35 | -3.56 | -12.09 | -0.63 |
| 4f | -11.45 | -15.93 | -17.18 | -17.92 | -17.01 | 1.00 | -5.56 | -11.72 | -0.27 |
| 4l | -11.38 | -15.33 | -15.09 | -15.91 | -15.45 | 0.42 | -4.07 | -11.32 | +0.06 |
| 4o | -11.36 | -12.44 | -12.63 | -10.81 | -11.96 | 1.00 | -0.61 | -9.44 | +1.92 |
| 4g | -11.06 | -14.66 | -16.05 | -16.37 | -15.69 | 0.91 | -4.63 | -11.83 | -0.77 |
| 4j | -10.89 | -15.71 | -16.34 | -14.57 | -15.54 | 0.90 | -4.66 | -11.54 | -0.65 |
| 4h | -10.65 | -13.93 | -14.02 | -16.07 | -14.67 | 1.21 | -4.02 | -11.13 | -0.48 |
| 4m (NOT RELIABLE) | -10.55 | -17.47 | -17.88 | -18.38 | -17.91 | 0.46 | -7.36 | -11.71 | -1.16 |
| 4d | -10.51 | -12.32 | -13.17 | -12.89 | -12.79 | 0.44 | -2.29 | -9.98 | +0.53 |
| 4i | -10.31 | -14.97 | -15.64 | -17.01 | -15.87 | 1.04 | -5.56 | -10.97 | -0.66 |
| 4b | -9.96 | -12.22 | -13.22 | -14.35 | -13.26 | 1.07 | -3.30 | -10.06 | -0.10 |
| 4a | -9.41 | -8.76 | -9.71 | -9.13 | -9.20 | 0.48 | +0.21 | -7.15 | +2.26 |
| 4q | -8.89 | -14.12 | -13.89 | -13.36 | -13.79 | 0.39 | -4.90 | -8.96 | -0.07 |

<!-- /table -->

The lambda windows of each calculation, the lowest overlap, the restraint and the flags:

<!-- table: abfe_a2a_checks -->

| ligand | windows complex | windows solvent | lowest overlap | restraint (interaction) | flags |
|---|---|---|---|---|---|
| 4e | 30, 30, 30 | 18, 19, 18 | 0.163 | PHE168 FaceToFace x2, GLU169 HBDonor | few independent samples: complex leg of calculation 1, complex leg of calculation 2 |
| 4n | 31, 31, 31 | 17, 20, 18 | 0.147 | ASN253 HBDonor x3 | few independent samples: complex leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3 |
| 4k | 32, 30, 32 | 16, 18, 18 | 0.148 | ASN253 HBDonor x2, GLU169 HBDonor | few independent samples: complex leg of calculation 2, complex leg of calculation 3 |
| 4r | 32, 32, 31 | 17, 18, 17 | 0.144 | GLU169 HBDonor x2, ASN253 HBDonor | few independent samples: complex leg of calculation 2, complex leg of calculation 3 |
| 4c | 31, 31, 30 | 18, 18, 18 | 0.141 | ASN253 HBDonor x2, GLU169 HBDonor | few independent samples: complex leg of calculation 1, complex leg of calculation 2 |
| 4f | 30, 31, 30 | 20, 17, 18 | 0.150 | ASN253 HBDonor x2, PHE168 FaceToFace | few independent samples: complex leg of calculation 1, complex leg of calculation 3 |
| 4l | 31, 31, 32 | 19, 17, 18 | 0.130 | ASN253 HBDonor x2, GLU169 HBDonor | few independent samples: complex leg of calculation 3 |
| 4o | 32, 31, 30 | 17, 17, 16 | 0.138 | PHE168 FaceToFace x3 | few independent samples: complex leg of calculation 2, complex leg of calculation 3 |
| 4g | 31, 31, 32 | 19, 17, 19 | 0.143 | ASN253 HBDonor x3 | few independent samples: complex leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3 |
| 4j | 30, 31, 33 | 19, 18, 18 | 0.087 | PHE168 FaceToFace x2, ASN253 HBDonor | few independent samples: complex leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3 |
| 4h | 30, 30, 31 | 17, 17, 20 | 0.128 | ASN253 HBDonor x2, GLU169 HBDonor | few independent samples: complex leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3 |
| 4m | 31, 32, 31 | 17, 18, 17 | 0.019 | GLU169 HBDonor, PHE168 FaceToFace, ASN253 HBDonor | NOT RELIABLE (overlap): complex leg of calculation 3; few independent samples: complex leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3; complex leg of calculation 3, lambda windows 0 and 1 (restrain stage, lambda 0 and 0.2): 0.019 among all iterations, 0.029 among the samples of the estimate |
| 4d | 30, 30, 30 | 20, 19, 20 | 0.142 | ASN253 HBDonor x3 | few independent samples: complex leg of calculation 2, complex leg of calculation 3 |
| 4i | 31, 34, 30 | 19, 16, 17 | 0.121 | PHE168 FaceToFace x3 | few independent samples: complex leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3 |
| 4b | 30, 31, 30 | 18, 16, 18 | 0.140 | ASN253 HBDonor x3 | few independent samples: complex leg of calculation 2 |
| 4a | 30, 30, 30 | 18, 17, 19 | 0.143 | ASN253 HBDonor x3 | few independent samples: complex leg of calculation 1, complex leg of calculation 2 |
| 4q | 31, 32, 31 | 16, 17, 19 | 0.123 | PHE168 FaceToFace, ASN253 HBDonor x2 | few independent samples: complex leg of calculation 3 |

<!-- /table -->

What the numbers show, without a verdict:

- 16 of 17 compounds come out more strongly bound than experiment; the mean signed error is -3.94 kcal/mol, -3.72
  without 4m. The Felis paper reports an offset in the same direction for this target, of 2.74.
- The largest deviations are 4m (-7.36, NOT RELIABLE), 4f (-5.56), 4i (-5.56), 4q (-4.90) and 4j (-4.66). 4a
  (+0.21) and 4o (-0.61) are the compounds nearest experiment.
- The three calculations differ most for 4c (standard deviation 1.35), 4h (1.21) and 4b (1.07).
- The example ligand 4e came out at -16.06 kcal/mol (calculations -15.49, -16.07 and -16.63; experiment -12.07).

## Comparison with Felis

Felis (ByteDance Seed) computes absolute binding free energies on OpenMM and was benchmarked on the same public sets
(Ding et al., arXiv:2603.22274, version 3 of 9 November 2026). Its per-ligand values are not published, so the
comparison is made per target, with the statistics as that paper defines them: R^2 (Pearson), Spearman rho, Kendall
tau, the offset b = <experiment - prediction>, the RMSE and MAE of the predictions shifted by b, and the fraction of
correctly ranked pairs among those whose experimental values differ by more than 2 kcal/mol. The cuFEP and FEP+
rows are computed here by those definitions; applied to the published FEP+ predictions they give the FEP+ rows of the
paper exactly, for both targets. The Felis rows are copied from the paper. Like Felis, cuFEP's main row is the mean of
three calculations of 5 ns; the rows of each calculation alone show how much one calculation gives.

| | cuFEP (this page) | Felis (the paper) |
|---|---|---|
| calculations per ligand | 3 calculations, averaged | 3 calculations, averaged |
| lambda states, complex / solvent | adaptive: TYK2 32-36 / 16-19, A2A 30-34 / 16-20 | 80 / 24 for neutral ligands (96 / 32 for charged ones) |
| Boresch restraint | anchor atoms from the protein-ligand interactions of four unrestrained MD runs of 3 ns of the complex (the rule of the Felis paper, section 2.1) | anchor atoms from the protein-ligand interactions of four unrestrained MD runs of 3 ns of the complex |
| sampling per state | 5 ns after 1 ns of equilibration | 5 ns (or its first 3 ns), nothing discarded |
| enhanced sampling | Hamiltonian replica exchange, REST2 on the pocket | Hamiltonian replica exchange, RelocationMC for water near the ligand |
| ligand force field | OpenFF 2.2.1, AM1-BCC | ByteFF25, AM1-BCC (or ABCG2) |
| estimator | MBAR | BAR between neighbouring states |
| states of a ligand | one record per compound: for A2A the neutral record that the FEP+ results file reports (17 of the 29 records) | every record of the benchmark (alternative poses and protonation states, 998 configurations for 857 entries), combined per compound with symmetry and pKa/tautomer corrections |
| crystallographic waters | those in the input; the TYK2 and A2A protein files used here hold none | kept as provided in the benchmark repository |
| A2A environment | the receptor in a POPC bilayer built by cuFEP | not described in the paper |

TYK2:

<!-- table: abfe_tyk2_felis -->

| method | ligands | R^2 | Spearman rho | Kendall tau | offset b | RMSE after offset | MAE after offset | correct order ratio |
|---|---|---|---|---|---|---|---|---|
| cuFEP, mean of 3 calculations (5 ns x 3) | 16 | 0.55 | 0.62 | 0.43 | 1.04 | 0.88 | 0.73 | 0.94 |
| cuFEP, calculation 1 alone (5 ns x 1) | 16 | 0.41 | 0.60 | 0.38 | 1.26 | 1.00 | 0.90 | 0.88 |
| cuFEP, calculation 2 alone (5 ns x 1) | 16 | 0.12 | 0.30 | 0.23 | 0.66 | 1.43 | 1.11 | 0.74 |
| cuFEP, calculation 3 alone (5 ns x 1) | 16 | 0.57 | 0.68 | 0.47 | 1.20 | 1.35 | 1.10 | 0.94 |
| FEP+, computed here from the published predictions | 16 | 0.86 | 0.93 | 0.81 | 0.00 | 0.47 | 0.37 | 1.00 |
| Felis, 5 ns x 3, ByteFF25 AM1-BCC |  | 0.69 | 0.82 | 0.68 | 0.04 | 0.82 | 0.56 | 0.97 |
| Felis, 3 ns x 3, ByteFF25 AM1-BCC |  | 0.64 | 0.83 | 0.67 | 0.23 | 0.89 | 0.64 | 0.97 |
| Felis, 5 ns x 3, ByteFF25 ABCG2 |  | 0.39 | 0.66 | 0.48 | 0.09 | 1.06 | 0.76 | 0.91 |
| FEP+ as the paper gives it |  | 0.86 | 0.93 | 0.81 | 0.00 | 0.47 | 0.37 | 1.00 |

<!-- /table -->

A2A:

<!-- table: abfe_a2a_felis -->

| method | ligands | R^2 | Spearman rho | Kendall tau | offset b | RMSE after offset | MAE after offset | correct order ratio |
|---|---|---|---|---|---|---|---|---|
| cuFEP, mean of 3 calculations (5 ns x 3) | 17 | 0.27 | 0.53 | 0.37 | 3.94 | 1.73 | 1.21 | 0.94 |
| cuFEP, calculation 1 alone (5 ns x 1) | 17 | 0.28 | 0.56 | 0.40 | 3.55 | 1.72 | 1.33 | 0.88 |
| cuFEP, calculation 2 alone (5 ns x 1) | 17 | 0.29 | 0.46 | 0.32 | 4.05 | 1.65 | 1.27 | 0.94 |
| cuFEP, calculation 3 alone (5 ns x 1) | 17 | 0.20 | 0.41 | 0.29 | 4.21 | 2.12 | 1.56 | 0.94 |
| FEP+, computed here from the published predictions | 17 | 0.50 | 0.73 | 0.59 | 0.16 | 1.08 | 0.79 | 1.00 |
| Felis, 5 ns x 3, ByteFF25 AM1-BCC |  | 0.55 | 0.81 | 0.65 | 2.74 | 1.16 | 0.88 | 1.00 |
| Felis, 3 ns x 3, ByteFF25 AM1-BCC |  | 0.53 | 0.75 | 0.57 | 2.98 | 1.20 | 0.92 | 1.00 |
| Felis, 5 ns x 3, ByteFF25 ABCG2 |  | 0.57 | 0.87 | 0.72 | 2.04 | 1.07 | 0.75 | 0.94 |
| FEP+ as the paper gives it |  | 0.50 | 0.73 | 0.59 | 0.16 | 1.08 | 0.79 | 1.00 |

<!-- /table -->

## Compared with the record before

The record before this one was one calculation per ligand at commit `e77a6c5` (22 November 2026; its files are in
[benchmarks/results at commit 773cb0f](https://github.com/ytworks/cuFEP/tree/773cb0f/benchmarks/results)). Its
recorded settings differ from these in the number of calculations (1, now 3) and in settings added since, at defaults
that keep the behaviour of then; the code differs in one way that changes the sampling: since pull request #9 the
windows of a leg start from a walk whatever the number of its workers, where a leg of e77a6c5 with one worker started
each window from the end of the one before. By the definitions of the Felis paper (kcal/mol):

TYK2:

<!-- table: abfe_tyk2_previous -->

| method | ligands | R^2 | Spearman rho | Kendall tau | offset b | RMSE after offset | MAE after offset | correct order ratio |
|---|---|---|---|---|---|---|---|---|
| this record (8465a80, mean of 3 calculations) | 16 | 0.55 | 0.62 | 0.43 | 1.04 | 0.88 | 0.73 | 0.94 |
| the record before (e77a6c5, 1 calculation) | 16 | 0.35 | 0.65 | 0.47 | 1.20 | 1.25 | 0.94 | 0.91 |

<!-- /table -->

A2A:

<!-- table: abfe_a2a_previous -->

| method | ligands | R^2 | Spearman rho | Kendall tau | offset b | RMSE after offset | MAE after offset | correct order ratio |
|---|---|---|---|---|---|---|---|---|
| this record (8465a80, mean of 3 calculations) | 17 | 0.27 | 0.53 | 0.37 | 3.94 | 1.73 | 1.21 | 0.94 |
| the record before (e77a6c5, 1 calculation) | 17 | 0.19 | 0.43 | 0.34 | 4.14 | 2.68 | 2.16 | 0.81 |

<!-- /table -->

The two runs differ in more than one thing at once (the number of calculations, the start of the windows, the
scatter of single calculations), so the difference between them does not by itself show the effect of any one.

## What these results do not say

- Three calculations per ligand: a second run of the same set gives other means, within the spread of the
  calculations shown above. MD on GPUs is not reproducible to the bit.
- Two targets and 33 ligands: the intervals are wide, and the narrow experimental range of A2A leaves little room
  for rank correlations.
- The FEP+ values come from another force field and protocol and from relative calculations; differences between the
  two methods mix force field, sampling and protocol.
- Nothing here concerns charged ligands, cofactors or other targets. The page gives no run times
  ([docs/LICENSING.md](https://github.com/ytworks/cuFEP/blob/main/docs/LICENSING.md)).

## Reproducing the results

With an image built from `docker/Dockerfile`, on all GPUs of the machine (three calculations per ligand are the
default):

```bash
cufep benchmark run tyk2 --tier full -o runs/benchmark_tyk2_full
cufep benchmark run a2a --tier full -o runs/benchmark_a2a_full
cufep benchmark report tyk2 runs/benchmark_tyk2_full
cufep benchmark report a2a runs/benchmark_a2a_full
```

`cufep benchmark run` writes a configuration file for every ligand and runs them one after another, the next ligand
prepared while one runs; the same command again continues a set that was stopped. The report writes
`benchmark_report.md`, `benchmark_report.csv`, `benchmark_report.png` and `benchmark_report_ligands.png` into the run
directory; the recorded ones are in
[benchmarks/results](https://github.com/ytworks/cuFEP/tree/main/benchmarks/results). The tables of this page are made
from those files by
[spikes/wiki_tables.py](https://github.com/ytworks/cuFEP/blob/main/spikes/wiki_tables.py).

## Sources

- Ross et al., "The maximal and current accuracy of rigorous protein-ligand binding free energy calculations",
  Commun. Chem. 2023, 6, 222; the benchmark: https://github.com/schrodinger/public_binding_free_energy_benchmark
  (MIT licence).
- The sources of the two sets, as the benchmark gives them: doi:10.1021/ja512751q (TYK2) and
  doi:10.1021/acs.jcim.0c00449 (A2A).
- Klimovich, Shirts and Mobley, "Guidelines for the analysis of free energy calculations", J. Comput. Aided Mol. Des.
  2015, 29, 397.
- Mey et al., "Best Practices for Alchemical Free Energy Calculations", Living J. Comput. Mol. Sci. 2020, 2, 18378.
- Ding, Liu, Wang, Xia, Wang and Yan, "Development and large-scale benchmarks of a protein-ligand absolute binding
  free energy toolkit", arXiv:2603.22274 (version 3, 9 November 2026); https://github.com/ByteDance-Seed/felis.
- Midgley, Bariami, Habgood and Mackey, "Adaptive Lambda Scheduling: A Method for Computational Efficiency in Free
  Energy Perturbation Simulations", J. Chem. Inf. Model. 2025, 65, 512.
