# Accuracy of cuFEP: ABFE

[日本語](https://github.com/ytworks/cuFEP/wiki/Accuracy-ABFE-ja) ·
[Overview](https://github.com/ytworks/cuFEP/wiki/Accuracy) ·
[RBFE](https://github.com/ytworks/cuFEP/wiki/Accuracy-RBFE)

Absolute binding free energies (`cufep run`), commit 8465a80, the default settings with 5 ns of production per lambda
window. The value of a ligand is the mean of three independent calculations; SD is their standard deviation
(kcal/mol). 95 % bootstrap intervals in brackets.

## TYK2

<!-- table: abfe_tyk2_statistics -->

| statistic | cuFEP | FEP+ | Felis (paper) |
|---|---|---|---|
| RMSE after centring (kcal/mol) | 0.88 [0.55, 1.12] | 0.47 [0.28, 0.63] | 0.82 |
| Kendall tau | 0.43 [0.07, 0.76] | 0.81 [0.61, 0.96] | 0.68 |
| Pearson R^2 | 0.55 [0.20, 0.85] | 0.86 [0.73, 0.96] | 0.69 |
| mean signed error (kcal/mol) | -1.04 [-1.46, -0.60] | 0.00 [-0.23, 0.23] | -0.04 |

<!-- /table -->

![TYK2: calculated against experiment](images/abfe_tyk2_scatter.png)

![TYK2: each ligand](images/abfe_tyk2_ligands.png)

<!-- table: abfe_tyk2_ligands -->

| ligand | experiment | cuFEP | SD | FEP+ | cuFEP - experiment | FEP+ - experiment |
|---|---|---|---|---|---|---|
| jmc_23 | -11.70 | -12.06 | 0.79 | -11.27 | -0.36 | +0.43 |
| ejm_46 | -11.31 | -11.68 | 1.40 | -10.82 | -0.37 | +0.49 |
| jmc_27 | -11.28 | -12.01 | 1.43 | -11.10 | -0.73 | +0.18 |
| jmc_28 | -10.98 | -10.74 | 2.23 | -10.34 | +0.24 | +0.64 |
| jmc_30 | -10.94 | -12.22 | 0.48 | -11.13 | -1.28 | -0.19 |
| ejm_54 | -10.53 | -12.67 | 1.60 | -10.38 | -2.14 | +0.15 |
| ejm_42 | -9.78 | -8.97 | 0.66 | -9.95 | +0.81 | -0.17 |
| ejm_47 | -9.70 | -10.30 | 0.71 | -9.94 | -0.60 | -0.24 |
| ejm_45 | -9.56 | -10.98 | 0.53 | -9.66 | -1.42 | -0.10 |
| ejm_31 | -9.54 | -9.96 | 0.33 | -9.91 | -0.42 | -0.37 |
| ejm_55 | -9.21 | -10.80 | 1.43 | -10.34 | -1.59 | -1.13 |
| ejm_48 | -9.00 | -10.94 | 1.38 | -8.86 | -1.94 | +0.14 |
| ejm_50 | -8.98 | -11.68 | 0.40 | -9.40 | -2.70 | -0.42 |
| ejm_43 | -8.26 | -9.48 | 0.26 | -8.30 | -1.22 | -0.04 |
| ejm_49 | -7.75 | -9.36 | 0.87 | -8.05 | -1.61 | -0.30 |
| ejm_44 | -7.42 | -8.70 | 1.89 | -6.48 | -1.28 | +0.94 |

<!-- /table -->

## A2A

<!-- table: abfe_a2a_statistics -->

| statistic | cuFEP | FEP+ | Felis (paper) |
|---|---|---|---|
| RMSE after centring (kcal/mol) | 1.73 [0.89, 2.30] | 1.08 [0.58, 1.40] | 1.16 |
| Kendall tau | 0.37 [0.02, 0.66] | 0.59 [0.28, 0.86] | 0.65 |
| Pearson R^2 | 0.27 [0.00, 0.68] | 0.50 [0.08, 0.81] | 0.55 |
| mean signed error (kcal/mol) | -3.94 [-4.71, -3.10] | -0.16 [-0.68, 0.36] | -2.74 |

<!-- /table -->

![A2A: calculated against experiment](images/abfe_a2a_scatter.png)

![A2A: each compound](images/abfe_a2a_ligands.png)

<!-- table: abfe_a2a_ligands -->

| ligand | experiment | cuFEP | SD | FEP+ | cuFEP - experiment | FEP+ - experiment |
|---|---|---|---|---|---|---|
| 4e | -12.07 | -16.06 | 0.57 | -11.01 | -3.99 | +1.06 |
| 4n | -11.55 | -15.89 | 0.48 | -13.93 | -4.34 | -2.38 |
| 4k | -11.54 | -16.04 | 0.85 | -12.00 | -4.49 | -0.46 |
| 4r | -11.46 | -15.24 | 0.62 | -12.31 | -3.78 | -0.85 |
| 4c | -11.46 | -15.02 | 1.35 | -12.09 | -3.56 | -0.63 |
| 4f | -11.45 | -17.01 | 1.00 | -11.72 | -5.56 | -0.27 |
| 4l | -11.38 | -15.45 | 0.42 | -11.32 | -4.07 | +0.06 |
| 4o | -11.36 | -11.96 | 1.00 | -9.44 | -0.61 | +1.92 |
| 4g | -11.06 | -15.69 | 0.91 | -11.83 | -4.63 | -0.77 |
| 4j | -10.89 | -15.54 | 0.90 | -11.54 | -4.66 | -0.65 |
| 4h | -10.65 | -14.67 | 1.21 | -11.13 | -4.02 | -0.48 |
| 4m (NOT RELIABLE) | -10.55 | -17.91 | 0.46 | -11.71 | -7.36 | -1.16 |
| 4d | -10.51 | -12.79 | 0.44 | -9.98 | -2.29 | +0.53 |
| 4i | -10.31 | -15.87 | 1.04 | -10.97 | -5.56 | -0.66 |
| 4b | -9.96 | -13.26 | 1.07 | -10.06 | -3.30 | -0.10 |
| 4a | -9.41 | -9.20 | 0.48 | -7.15 | +0.21 | +2.26 |
| 4q | -8.89 | -13.79 | 0.39 | -8.96 | -4.90 | -0.07 |

<!-- /table -->

NOT RELIABLE: two neighbouring lambda windows overlap by less than 0.03 (Klimovich et al. 2015); the result is
included in the statistics.

## Sources

- Experiment and FEP+: Schrödinger public binding free energy benchmark (Ross et al., Commun. Chem. 2023, 6, 222;
  MIT licence).
- Felis: Ding et al., arXiv:2603.22274 v3 (ByteFF25, AM1-BCC, three calculations of 5 ns).
