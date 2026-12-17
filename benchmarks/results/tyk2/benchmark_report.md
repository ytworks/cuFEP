# cuFEP benchmark report: tyk2

TYK2 kinase (PDB 4GIH), Schrödinger public benchmark jacs_set/tyk2

Ligands with a result: 16 of 16 run (16 in the set).

## Per ligand (kcal/mol)

Every ligand with a binding free energy, NOT RELIABLE ones included (marked). Standard error: of one calculation, from its own trajectories (- for a result of an earlier version that did not record it). SD over repeats: only where several independent calculations were run. The last two columns are the signed errors against experiment.

| ligand | experiment | cuFEP | standard error | SD over repeats | repeats | FEP+ | cuFEP - experiment | FEP+ - experiment |
|---|---|---|---|---|---|---|---|---|
| jmc_23 | -11.70 | -10.71 | 0.44 | 1.36 | 3 | -11.27 | +0.99 | +0.43 |
| ejm_46 | -11.31 | -12.76 | 0.38 | 0.79 | 3 | -10.82 | -1.45 | +0.49 |
| jmc_27 | -11.28 | -11.86 | 0.37 | 0.80 | 3 | -11.10 | -0.58 | +0.18 |
| jmc_28 | -10.98 | -11.38 | 0.35 | 0.83 | 3 | -10.34 | -0.40 | +0.64 |
| jmc_30 | -10.94 | -12.40 | 0.32 | 0.82 | 3 | -11.13 | -1.46 | -0.19 |
| ejm_54 | -10.53 | -9.10 | 0.42 | 2.38 | 3 | -10.38 | +1.43 | +0.15 |
| ejm_42 | -9.78 | -10.94 | 0.35 | 0.46 | 3 | -9.95 | -1.16 | -0.17 |
| ejm_47 | -9.70 | -11.36 | 0.28 | 0.19 | 3 | -9.94 | -1.66 | -0.24 |
| ejm_45 | -9.56 | -10.67 | 0.38 | 1.60 | 3 | -9.66 | -1.11 | -0.10 |
| ejm_31 | -9.54 | -10.61 | 0.34 | 0.69 | 3 | -9.91 | -1.07 | -0.37 |
| ejm_55 | -9.21 | -10.53 | 0.34 | 0.95 | 3 | -10.34 | -1.32 | -1.13 |
| ejm_48 | -9.00 | -10.92 | 0.32 | 0.83 | 3 | -8.86 | -1.92 | +0.14 |
| ejm_50 | -8.98 | -10.09 | 0.42 | 1.15 | 3 | -9.40 | -1.11 | -0.42 |
| ejm_43 | -8.26 | -9.31 | 0.33 | 0.91 | 3 | -8.30 | -1.05 | -0.04 |
| ejm_49 | -7.75 | -9.40 | 0.49 | 0.95 | 3 | -8.05 | -1.65 | -0.30 |
| ejm_44 | -7.42 | -8.80 | 0.33 | 0.76 | 3 | -6.48 | -1.38 | +0.94 |

## Lambda windows and checks of the analysis

Windows per leg, how many of them adaptive lambda scheduling added to its start, the lowest overlap of neighbouring windows in the production (from all iterations with equal numbers of samples per window, and among the samples the free energy is estimated from), and the legs that do not meet a level of the checks (first repeat). The checks are the two of the literature: NOT RELIABLE (overlap below 0.03, Klimovich et al. 2015) says that the free energy of a leg rests on too little overlap of neighbouring windows; few independent samples (fewer than 50 in a window, Mey et al. 2020) says that more sampling is advisable. A result that an earlier version of cuFEP analysed carries the flag that the checks of this version were not made; they are made when its legs are analysed again. The last column says where a NOT RELIABLE result is below the level: leg, pair of lambda windows, stage, lambda values and overlap.

| ligand | windows complex (added) | windows solvent (added) | lowest overlap | of the samples used | flags | overlap below the level |
|---|---|---|---|---|---|---|
| jmc_23 | 64 (0) | 18 (5) | 0.103 | 0.103 | few independent samples: complex leg of repeat 0, solvent leg of repeat 0 |  |
| ejm_46 | 64 (0) | 18 (5) | 0.101 | 0.101 | few independent samples: complex leg of repeat 0, solvent leg of repeat 2 |  |
| jmc_27 | 64 (0) | 17 (4) | 0.103 | 0.103 | few independent samples: solvent leg of repeat 0, complex leg of repeat 2 |  |
| jmc_28 | 64 (0) | 17 (4) | 0.101 | 0.103 | few independent samples: complex leg of repeat 0, solvent leg of repeat 0, complex leg of repeat 1 |  |
| jmc_30 | 64 (0) | 18 (5) | 0.105 | 0.106 | few independent samples: complex leg of repeat 0, complex leg of repeat 2 |  |
| ejm_54 | 64 (0) | 22 (9) | 0.105 | 0.105 | few independent samples: complex leg of repeat 1, complex leg of repeat 2 |  |
| ejm_42 | 64 (0) | 21 (8) | 0.099 | 0.099 | few independent samples: solvent leg of repeat 0, solvent leg of repeat 1, solvent leg of repeat 2 |  |
| ejm_47 | 65 (1) | 17 (4) | 0.102 | 0.101 | few independent samples: complex leg of repeat 0, solvent leg of repeat 0, complex leg of repeat 2, solvent leg of repeat 2 |  |
| ejm_45 | 64 (0) | 17 (4) | 0.102 | 0.103 | few independent samples: solvent leg of repeat 2 |  |
| ejm_31 | 64 (0) | 19 (6) | 0.095 | 0.097 | few independent samples: complex leg of repeat 2, solvent leg of repeat 2 |  |
| ejm_55 | 64 (0) | 19 (6) | 0.099 | 0.099 | few independent samples: solvent leg of repeat 0 |  |
| ejm_48 | 64 (0) | 17 (4) | 0.102 | 0.101 | few independent samples: solvent leg of repeat 0, complex leg of repeat 1, solvent leg of repeat 2 |  |
| ejm_50 | 64 (0) | 17 (4) | 0.099 | 0.099 | few independent samples: solvent leg of repeat 0, complex leg of repeat 1 |  |
| ejm_43 | 64 (0) | 19 (6) | 0.101 | 0.103 | few independent samples: complex leg of repeat 0 |  |
| ejm_49 | 64 (0) | 18 (5) | 0.103 | 0.103 | few independent samples: complex leg of repeat 1 |  |
| ejm_44 | 64 (0) | 17 (4) | 0.102 | 0.102 | few independent samples: solvent leg of repeat 2 |  |

Adaptive lambda scheduling added windows in 17 of 32 legs. 16 of 16 ligands have a flag.

## Agreement with experiment

Values in brackets are 95 % bootstrap intervals over ligands. All numbers are for the ligands of this report: every ligand with a binding free energy, NOT RELIABLE ones included. FEP+ values come from relative calculations that were shifted as a whole to the experimental mean of the published set; over a part of that set their mean signed error is not zero. Only the rows below the first three compare the two methods like for like.

| statistic | cuFEP | FEP+ |
|---|---|---|
| mean signed error (kcal/mol) | -0.93 [-1.33, -0.45] | 0.00 [-0.23, 0.23] |
| RMSE, raw (kcal/mol) | 1.29 [1.12, 1.45] | 0.47 [0.29, 0.65] |
| MUE, raw (kcal/mol) | 1.23 [1.05, 1.41] | 0.37 [0.24, 0.53] |
| RMSE after removing the mean error (kcal/mol) | 0.89 [0.33, 1.21] | 0.47 [0.28, 0.63] |
| pairwise ddG RMSE (kcal/mol) | 1.30 [0.48, 1.77] | 0.69 [0.41, 0.92] |
| Kendall tau | 0.62 [0.29, 0.91] | 0.81 [0.61, 0.96] |
| Spearman rho | 0.74 [0.34, 0.97] | 0.93 [0.75, 0.99] |
| Pearson r | 0.72 [0.36, 0.96] | 0.93 [0.85, 0.98] |
| Pearson R^2 | 0.52 [0.13, 0.93] | 0.86 [0.73, 0.96] |

## Agreement with experiment by the check of overlap

No ligand with a binding free energy is NOT RELIABLE.
