# cuFEP benchmark report: a2a

Adenosine A2A receptor (PDB 5OLZ) in a POPC bilayer, Schrödinger public benchmark gpcrs/a2a_hip278

Ligands with a result: 17 of 17 run (17 in the set).

## Per ligand (kcal/mol)

Every ligand with a binding free energy, NOT RELIABLE ones included (marked). Standard error: of one calculation, from its own trajectories (- for a result of an earlier version that did not record it). SD over repeats: only where several independent calculations were run. The last two columns are the signed errors against experiment.

| ligand | experiment | cuFEP | standard error | SD over repeats | repeats | FEP+ | cuFEP - experiment | FEP+ - experiment |
|---|---|---|---|---|---|---|---|---|
| 4e | -12.07 | -16.43 | 0.36 | 0.15 | 3 | -11.01 | -4.36 | +1.06 |
| 4n | -11.55 | -17.30 | 0.28 | 1.13 | 3 | -13.93 | -5.75 | -2.38 |
| 4k | -11.54 | -14.40 | 0.27 | 1.52 | 3 | -12.00 | -2.86 | -0.46 |
| 4r | -11.46 | -14.76 | 0.24 | 0.54 | 3 | -12.31 | -3.30 | -0.85 |
| 4c | -11.46 | -14.81 | 0.30 | 0.73 | 3 | -12.09 | -3.35 | -0.63 |
| 4f | -11.45 | -16.36 | 0.40 | 1.64 | 3 | -11.72 | -4.91 | -0.27 |
| 4l | -11.38 | -15.27 | 0.31 | 0.25 | 3 | -11.32 | -3.89 | +0.06 |
| 4o | -11.36 | -11.97 | 0.35 | 0.64 | 3 | -9.44 | -0.62 | +1.92 |
| 4g | -11.06 | -15.19 | 0.39 | 0.55 | 3 | -11.83 | -4.13 | -0.77 |
| 4j | -10.89 | -15.94 | 0.35 | 0.93 | 3 | -11.54 | -5.05 | -0.65 |
| 4h | -10.65 | -14.08 | 0.47 | 0.32 | 3 | -11.13 | -3.43 | -0.48 |
| 4m | -10.55 | -16.24 | 0.27 | 0.07 | 3 | -11.71 | -5.69 | -1.16 |
| 4d | -10.51 | -12.84 | 0.31 | 0.45 | 3 | -9.98 | -2.34 | +0.53 |
| 4i | -10.31 | -15.45 | 0.31 | 0.53 | 3 | -10.97 | -5.14 | -0.66 |
| 4b | -9.96 | -14.17 | 0.27 | 1.07 | 3 | -10.06 | -4.21 | -0.10 |
| 4a | -9.41 | -9.79 | 0.29 | 0.78 | 3 | -7.15 | -0.38 | +2.26 |
| 4q | -8.89 | -13.96 | 0.23 | 1.11 | 3 | -8.96 | -5.07 | -0.07 |

## Lambda windows and checks of the analysis

Windows per leg, how many of them adaptive lambda scheduling added to its start, the lowest overlap of neighbouring windows in the production (from all iterations with equal numbers of samples per window, and among the samples the free energy is estimated from), and the legs that do not meet a level of the checks (first repeat). The checks are the two of the literature: NOT RELIABLE (overlap below 0.03, Klimovich et al. 2015) says that the free energy of a leg rests on too little overlap of neighbouring windows; few independent samples (fewer than 50 in a window, Mey et al. 2020) says that more sampling is advisable. A result that an earlier version of cuFEP analysed carries the flag that the checks of this version were not made; they are made when its legs are analysed again. The last column says where a NOT RELIABLE result is below the level: leg, pair of lambda windows, stage, lambda values and overlap.

| ligand | windows complex (added) | windows solvent (added) | lowest overlap | of the samples used | flags | overlap below the level |
|---|---|---|---|---|---|---|
| 4e | 64 (0) | 18 (5) | 0.084 | 0.084 |  |  |
| 4n | 64 (0) | 16 (3) | 0.082 | 0.084 |  |  |
| 4k | 64 (0) | 17 (4) | 0.087 | 0.091 | few independent samples: complex leg of repeat 1 |  |
| 4r | 64 (0) | 19 (6) | 0.086 | 0.086 | few independent samples: complex leg of repeat 2 |  |
| 4c | 64 (0) | 18 (5) | 0.083 | 0.085 |  |  |
| 4f | 64 (0) | 17 (4) | 0.086 | 0.086 | few independent samples: complex leg of repeat 1 |  |
| 4l | 64 (0) | 17 (4) | 0.083 | 0.082 |  |  |
| 4o | 64 (0) | 18 (5) | 0.084 | 0.083 | few independent samples: complex leg of repeat 1, complex leg of repeat 2 |  |
| 4g | 64 (0) | 18 (5) | 0.086 | 0.086 | few independent samples: complex leg of repeat 1 |  |
| 4j | 65 (1) | 17 (4) | 0.087 | 0.088 |  |  |
| 4h | 64 (0) | 17 (4) | 0.086 | 0.087 | few independent samples: complex leg of repeat 0 |  |
| 4m | 64 (0) | 16 (3) | 0.081 | 0.082 | few independent samples: complex leg of repeat 1 |  |
| 4d | 64 (0) | 18 (5) | 0.083 | 0.083 |  |  |
| 4i | 64 (0) | 19 (6) | 0.091 | 0.090 | few independent samples: complex leg of repeat 0 |  |
| 4b | 65 (1) | 17 (4) | 0.080 | 0.083 |  |  |
| 4a | 64 (0) | 17 (4) | 0.081 | 0.083 |  |  |
| 4q | 64 (0) | 16 (3) | 0.085 | 0.084 |  |  |

Adaptive lambda scheduling added windows in 19 of 34 legs. 8 of 17 ligands have a flag.

## Agreement with experiment

Values in brackets are 95 % bootstrap intervals over ligands. All numbers are for the ligands of this report: every ligand with a binding free energy, NOT RELIABLE ones included. FEP+ values come from relative calculations that were shifted as a whole to the experimental mean of the published set; over a part of that set their mean signed error is not zero. Only the rows below the first three compare the two methods like for like.

| statistic | cuFEP | FEP+ |
|---|---|---|
| mean signed error (kcal/mol) | -3.79 [-4.47, -3.07] | -0.16 [-0.68, 0.36] |
| RMSE, raw (kcal/mol) | 4.09 [3.49, 4.63] | 1.09 [0.68, 1.43] |
| MUE, raw (kcal/mol) | 3.79 [3.07, 4.47] | 0.84 [0.53, 1.18] |
| RMSE after removing the mean error (kcal/mol) | 1.53 [0.86, 1.93] | 1.08 [0.58, 1.40] |
| pairwise ddG RMSE (kcal/mol) | 2.23 [1.26, 2.81] | 1.58 [0.85, 2.05] |
| Kendall tau | 0.35 [-0.03, 0.66] | 0.59 [0.28, 0.86] |
| Spearman rho | 0.54 [0.03, 0.83] | 0.73 [0.35, 0.95] |
| Pearson r | 0.52 [0.04, 0.81] | 0.71 [0.28, 0.90] |
| Pearson R^2 | 0.27 [0.01, 0.65] | 0.50 [0.08, 0.81] |

## Agreement with experiment by the check of overlap

No ligand with a binding free energy is NOT RELIABLE.
