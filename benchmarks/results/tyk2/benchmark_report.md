# cuFEP benchmark report: tyk2

TYK2 kinase (PDB 4GIH), Schrödinger public benchmark jacs_set/tyk2

Ligands with a result: 16 of 16 run (16 in the set).

## Per ligand (kcal/mol)

Every ligand with a binding free energy, NOT RELIABLE ones included (marked). Standard error: of one calculation, from its own trajectories (- for a result of an earlier version that did not record it). SD over repeats: only where several independent calculations were run. The last two columns are the signed errors against experiment.

| ligand | experiment | cuFEP | standard error | SD over repeats | repeats | FEP+ | cuFEP - experiment | FEP+ - experiment |
|---|---|---|---|---|---|---|---|---|
| jmc_23 | -11.70 | -12.06 | 0.61 | 0.79 | 3 | -11.27 | -0.36 | +0.43 |
| ejm_46 | -11.31 | -11.68 | 0.44 | 1.40 | 3 | -10.82 | -0.37 | +0.49 |
| jmc_27 | -11.28 | -12.01 | 0.52 | 1.43 | 3 | -11.10 | -0.73 | +0.18 |
| jmc_28 | -10.98 | -10.74 | 0.37 | 2.23 | 3 | -10.34 | +0.24 | +0.64 |
| jmc_30 | -10.94 | -12.22 | 0.60 | 0.48 | 3 | -11.13 | -1.28 | -0.19 |
| ejm_54 | -10.53 | -12.67 | 0.51 | 1.60 | 3 | -10.38 | -2.14 | +0.15 |
| ejm_42 | -9.78 | -8.97 | 0.54 | 0.66 | 3 | -9.95 | +0.81 | -0.17 |
| ejm_47 | -9.70 | -10.30 | 0.86 | 0.71 | 3 | -9.94 | -0.60 | -0.24 |
| ejm_45 | -9.56 | -10.98 | 0.36 | 0.53 | 3 | -9.66 | -1.42 | -0.10 |
| ejm_31 | -9.54 | -9.96 | 0.52 | 0.33 | 3 | -9.91 | -0.42 | -0.37 |
| ejm_55 | -9.21 | -10.80 | 0.47 | 1.43 | 3 | -10.34 | -1.59 | -1.13 |
| ejm_48 | -9.00 | -10.94 | 0.47 | 1.38 | 3 | -8.86 | -1.94 | +0.14 |
| ejm_50 | -8.98 | -11.68 | 0.50 | 0.40 | 3 | -9.40 | -2.70 | -0.42 |
| ejm_43 | -8.26 | -9.48 | 0.61 | 0.26 | 3 | -8.30 | -1.22 | -0.04 |
| ejm_49 | -7.75 | -9.36 | 0.48 | 0.87 | 3 | -8.05 | -1.61 | -0.30 |
| ejm_44 | -7.42 | -8.70 | 0.77 | 1.89 | 3 | -6.48 | -1.28 | +0.94 |

## Lambda windows and checks of the analysis

Windows per leg, how many of them adaptive lambda scheduling added to its start, the lowest overlap of neighbouring windows in the production (from all iterations with equal numbers of samples per window, and among the samples the free energy is estimated from), and the legs that do not meet a level of the checks (first repeat). The checks are the two of the literature: NOT RELIABLE (overlap below 0.03, Klimovich et al. 2015) says that the free energy of a leg rests on too little overlap of neighbouring windows; few independent samples (fewer than 50 in a window, Mey et al. 2020) says that more sampling is advisable. A result that an earlier version of cuFEP analysed carries the flag that the checks of this version were not made; they are made when its legs are analysed again. The last column says where a NOT RELIABLE result is below the level: leg, pair of lambda windows, stage, lambda values and overlap.

| ligand | windows complex (added) | windows solvent (added) | lowest overlap | of the samples used | flags | overlap below the level |
|---|---|---|---|---|---|---|
| jmc_23 | 35 (5) | 19 (6) | 0.142 | 0.152 | few independent samples: complex leg of repeat 0, solvent leg of repeat 0, complex leg of repeat 1, complex leg of repeat 2 |  |
| ejm_46 | 33 (3) | 17 (4) | 0.131 | 0.141 | few independent samples: complex leg of repeat 0, complex leg of repeat 1, complex leg of repeat 2, solvent leg of repeat 2 |  |
| jmc_27 | 33 (3) | 18 (5) | 0.150 | 0.150 | few independent samples: complex leg of repeat 0, solvent leg of repeat 0, complex leg of repeat 1, complex leg of repeat 2 |  |
| jmc_28 | 35 (5) | 17 (4) | 0.138 | 0.125 | few independent samples: complex leg of repeat 0, solvent leg of repeat 0, complex leg of repeat 1, solvent leg of repeat 1, solvent leg of repeat 2 |  |
| jmc_30 | 36 (6) | 18 (5) | 0.100 | 0.124 | few independent samples: complex leg of repeat 0, complex leg of repeat 1, complex leg of repeat 2, solvent leg of repeat 2 |  |
| ejm_54 | 33 (3) | 17 (4) | 0.144 | 0.144 | few independent samples: complex leg of repeat 1, complex leg of repeat 2, solvent leg of repeat 2 |  |
| ejm_42 | 34 (4) | 18 (5) | 0.142 | 0.138 | few independent samples: complex leg of repeat 0, solvent leg of repeat 0, complex leg of repeat 1, complex leg of repeat 2, solvent leg of repeat 2 |  |
| ejm_47 | 34 (4) | 18 (5) | 0.150 | 0.151 | few independent samples: complex leg of repeat 0, solvent leg of repeat 0, complex leg of repeat 1, solvent leg of repeat 1, complex leg of repeat 2 |  |
| ejm_45 | 34 (4) | 18 (5) | 0.130 | 0.139 | few independent samples: complex leg of repeat 0, solvent leg of repeat 0, solvent leg of repeat 1, solvent leg of repeat 2 |  |
| ejm_31 | 33 (3) | 18 (5) | 0.149 | 0.151 | few independent samples: complex leg of repeat 0, solvent leg of repeat 1, complex leg of repeat 2 |  |
| ejm_55 | 33 (3) | 18 (5) | 0.140 | 0.134 | few independent samples: complex leg of repeat 0, solvent leg of repeat 0, complex leg of repeat 1, complex leg of repeat 2, solvent leg of repeat 2 |  |
| ejm_48 | 36 (6) | 18 (5) | 0.147 | 0.146 | few independent samples: complex leg of repeat 0, solvent leg of repeat 1 |  |
| ejm_50 | 34 (4) | 18 (5) | 0.146 | 0.145 | few independent samples: complex leg of repeat 0, complex leg of repeat 2 |  |
| ejm_43 | 34 (4) | 18 (5) | 0.128 | 0.139 | few independent samples: complex leg of repeat 0, complex leg of repeat 1, complex leg of repeat 2 |  |
| ejm_49 | 34 (4) | 17 (4) | 0.158 | 0.151 | few independent samples: complex leg of repeat 0, solvent leg of repeat 1, complex leg of repeat 2 |  |
| ejm_44 | 35 (5) | 17 (4) | 0.147 | 0.149 | few independent samples: complex leg of repeat 0, complex leg of repeat 1, complex leg of repeat 2 |  |

Adaptive lambda scheduling added windows in 32 of 32 legs. 16 of 16 ligands have a flag.

## Agreement with experiment

Values in brackets are 95 % bootstrap intervals over ligands. All numbers are for the ligands of this report: every ligand with a binding free energy, NOT RELIABLE ones included. FEP+ values come from relative calculations that were shifted as a whole to the experimental mean of the published set; over a part of that set their mean signed error is not zero. Only the rows below the first three compare the two methods like for like.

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

## Agreement with experiment by the check of overlap

No ligand with a binding free energy is NOT RELIABLE.
