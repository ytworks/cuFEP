# cuFEP benchmark report: a2a

Adenosine A2A receptor (PDB 5OLZ) in a POPC bilayer, Schrödinger public benchmark gpcrs/a2a_hip278

Ligands with a result: 17 of 17 run (17 in the set).

## Per ligand (kcal/mol)

Every ligand with a binding free energy, NOT RELIABLE ones included (marked). Standard error: of one calculation, from its own trajectories (- for a result of an earlier version that did not record it). SD over repeats: only where several independent calculations were run. The last two columns are the signed errors against experiment.

| ligand | experiment | cuFEP | standard error | SD over repeats | repeats | FEP+ | cuFEP - experiment | FEP+ - experiment |
|---|---|---|---|---|---|---|---|---|
| 4e | -12.07 | -16.06 | 0.34 | 0.57 | 3 | -11.01 | -3.99 | +1.06 |
| 4n | -11.55 | -15.89 | 0.48 | 0.48 | 3 | -13.93 | -4.34 | -2.38 |
| 4k | -11.54 | -16.04 | 0.62 | 0.85 | 3 | -12.00 | -4.49 | -0.46 |
| 4r | -11.46 | -15.24 | 0.41 | 0.62 | 3 | -12.31 | -3.78 | -0.85 |
| 4c | -11.46 | -15.02 | 0.41 | 1.35 | 3 | -12.09 | -3.56 | -0.63 |
| 4f | -11.45 | -17.01 | 0.59 | 1.00 | 3 | -11.72 | -5.56 | -0.27 |
| 4l | -11.38 | -15.45 | 0.42 | 0.42 | 3 | -11.32 | -4.07 | +0.06 |
| 4o | -11.36 | -11.96 | 0.49 | 1.00 | 3 | -9.44 | -0.61 | +1.92 |
| 4g | -11.06 | -15.69 | 0.46 | 0.91 | 3 | -11.83 | -4.63 | -0.77 |
| 4j | -10.89 | -15.54 | 0.42 | 0.90 | 3 | -11.54 | -4.66 | -0.65 |
| 4h | -10.65 | -14.67 | 0.61 | 1.21 | 3 | -11.13 | -4.02 | -0.48 |
| 4m (NOT RELIABLE) | -10.55 | -17.91 | 0.73 | 0.46 | 3 | -11.71 | -7.36 | -1.16 |
| 4d | -10.51 | -12.79 | 0.56 | 0.44 | 3 | -9.98 | -2.29 | +0.53 |
| 4i | -10.31 | -15.87 | 0.86 | 1.04 | 3 | -10.97 | -5.56 | -0.66 |
| 4b | -9.96 | -13.26 | 0.54 | 1.07 | 3 | -10.06 | -3.30 | -0.10 |
| 4a | -9.41 | -9.20 | 0.32 | 0.48 | 3 | -7.15 | +0.21 | +2.26 |
| 4q | -8.89 | -13.79 | 0.38 | 0.39 | 3 | -8.96 | -4.90 | -0.07 |

## Lambda windows and checks of the analysis

Windows per leg, how many of them adaptive lambda scheduling added to its start, the lowest overlap of neighbouring windows in the production (from all iterations with equal numbers of samples per window, and among the samples the free energy is estimated from), and the legs that do not meet a level of the checks (first repeat). The checks are the two of the literature: NOT RELIABLE (overlap below 0.03, Klimovich et al. 2015) says that the free energy of a leg rests on too little overlap of neighbouring windows; few independent samples (fewer than 50 in a window, Mey et al. 2020) says that more sampling is advisable. A result that an earlier version of cuFEP analysed carries the flag that the checks of this version were not made; they are made when its legs are analysed again. The last column says where a NOT RELIABLE result is below the level: leg, pair of lambda windows, stage, lambda values and overlap.

| ligand | windows complex (added) | windows solvent (added) | lowest overlap | of the samples used | flags | overlap below the level |
|---|---|---|---|---|---|---|
| 4e | 30 (0) | 18 (5) | 0.163 | 0.164 | few independent samples: complex leg of repeat 0, complex leg of repeat 1 |  |
| 4n | 31 (1) | 17 (4) | 0.147 | 0.147 | few independent samples: complex leg of repeat 0, complex leg of repeat 1, complex leg of repeat 2 |  |
| 4k | 32 (2) | 16 (3) | 0.148 | 0.148 | few independent samples: complex leg of repeat 1, complex leg of repeat 2 |  |
| 4r | 32 (2) | 17 (4) | 0.144 | 0.149 | few independent samples: complex leg of repeat 1, complex leg of repeat 2 |  |
| 4c | 31 (1) | 18 (5) | 0.141 | 0.144 | few independent samples: complex leg of repeat 0, complex leg of repeat 1 |  |
| 4f | 30 (0) | 20 (7) | 0.150 | 0.150 | few independent samples: complex leg of repeat 0, complex leg of repeat 2 |  |
| 4l | 31 (1) | 19 (6) | 0.130 | 0.140 | few independent samples: complex leg of repeat 2 |  |
| 4o | 32 (2) | 17 (4) | 0.138 | 0.112 | few independent samples: complex leg of repeat 1, complex leg of repeat 2 |  |
| 4g | 31 (1) | 19 (6) | 0.143 | 0.144 | few independent samples: complex leg of repeat 0, complex leg of repeat 1, complex leg of repeat 2 |  |
| 4j | 30 (0) | 19 (6) | 0.087 | 0.116 | few independent samples: complex leg of repeat 0, complex leg of repeat 1, complex leg of repeat 2 |  |
| 4h | 30 (0) | 17 (4) | 0.128 | 0.115 | few independent samples: complex leg of repeat 0, complex leg of repeat 1, complex leg of repeat 2 |  |
| 4m | 31 (1) | 17 (4) | 0.019 | 0.029 | NOT RELIABLE (overlap): complex leg of repeat 2; few independent samples: complex leg of repeat 0, complex leg of repeat 1, complex leg of repeat 2 | complex leg of repeat 2, lambda windows 0 and 1 (restrain stage, lambda 0 and 0.2): 0.019 among all iterations, 0.029 among the samples of the estimate |
| 4d | 30 (0) | 20 (7) | 0.142 | 0.145 | few independent samples: complex leg of repeat 1, complex leg of repeat 2 |  |
| 4i | 31 (1) | 19 (6) | 0.121 | 0.124 | few independent samples: complex leg of repeat 0, complex leg of repeat 1, complex leg of repeat 2 |  |
| 4b | 30 (0) | 18 (5) | 0.140 | 0.140 | few independent samples: complex leg of repeat 1 |  |
| 4a | 30 (0) | 18 (5) | 0.143 | 0.141 | few independent samples: complex leg of repeat 0, complex leg of repeat 1 |  |
| 4q | 31 (1) | 16 (3) | 0.123 | 0.143 | few independent samples: complex leg of repeat 2 |  |

Adaptive lambda scheduling added windows in 27 of 34 legs. 17 of 17 ligands have a flag.

## Agreement with experiment

Values in brackets are 95 % bootstrap intervals over ligands. All numbers are for the ligands of this report: every ligand with a binding free energy, NOT RELIABLE ones included. FEP+ values come from relative calculations that were shifted as a whole to the experimental mean of the published set; over a part of that set their mean signed error is not zero. Only the rows below the first three compare the two methods like for like.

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

## Agreement with experiment by the check of overlap

NOT RELIABLE (overlap below 0.03 in a leg, Klimovich et al. 2015): 4m. They are counted in the statistics above; here they and the other ligands are compared with experiment apart, cuFEP and FEP+ on the same ligands (N/A: not defined for so few ligands). As above, the raw FEP+ statistics are not like for like; the RMSE after removing the mean error is.

| statistic | cuFEP, NOT RELIABLE (1) | FEP+, the same ligands | cuFEP, the others (16) | FEP+, the same ligands |
|---|---|---|---|---|
| mean signed error (kcal/mol) | -7.36 | -1.16 | -3.72 | -0.09 |
| RMSE, raw (kcal/mol) | 7.36 | 1.16 | 4.03 | 1.09 |
| MUE, raw (kcal/mol) | 7.36 | 1.16 | 3.75 | 0.82 |
| RMSE after removing the mean error (kcal/mol) | N/A | N/A | 1.55 | 1.08 |
