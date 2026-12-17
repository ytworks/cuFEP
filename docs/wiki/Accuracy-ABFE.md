# Accuracy of cuFEP: ABFE

[日本語](https://github.com/ytworks/cuFEP/wiki/Accuracy-ABFE-ja) ·
[Overview](https://github.com/ytworks/cuFEP/wiki/Accuracy) ·
[RBFE](https://github.com/ytworks/cuFEP/wiki/Accuracy-RBFE)

Absolute binding free energies (`cufep run`), the images of commits e9fc5fe, b5f706b and 502b183 (502b183 put the
sets together), the default settings with 5 ns of production per lambda
window. The value of a ligand is the mean of three independent calculations; SD is their standard deviation
(kcal/mol). 95 % bootstrap intervals in brackets.

## TYK2

<!-- table: abfe_tyk2_statistics -->

| statistic | cuFEP | FEP+ | Felis (paper) |
|---|---|---|---|
| RMSE after centring (kcal/mol) | 0.89 [0.33, 1.21] | 0.47 [0.28, 0.63] | 0.82 |
| Kendall tau | 0.62 [0.29, 0.91] | 0.81 [0.61, 0.96] | 0.68 |
| Pearson R^2 | 0.52 [0.13, 0.93] | 0.86 [0.73, 0.96] | 0.69 |
| mean signed error (kcal/mol) | -0.93 [-1.33, -0.45] | 0.00 [-0.23, 0.23] | -0.04 |

<!-- /table -->

![TYK2: calculated against experiment](images/abfe_tyk2_scatter.png)

![TYK2: each ligand](images/abfe_tyk2_ligands.png)

<!-- table: abfe_tyk2_ligands -->

| ligand | experiment | cuFEP | SD | FEP+ | cuFEP - experiment | FEP+ - experiment |
|---|---|---|---|---|---|---|
| jmc_23 | -11.70 | -10.71 | 1.36 | -11.27 | +0.99 | +0.43 |
| ejm_46 | -11.31 | -12.76 | 0.79 | -10.82 | -1.45 | +0.49 |
| jmc_27 | -11.28 | -11.86 | 0.80 | -11.10 | -0.58 | +0.18 |
| jmc_28 | -10.98 | -11.38 | 0.83 | -10.34 | -0.40 | +0.64 |
| jmc_30 | -10.94 | -12.40 | 0.82 | -11.13 | -1.46 | -0.19 |
| ejm_54 | -10.53 | -9.10 | 2.38 | -10.38 | +1.43 | +0.15 |
| ejm_42 | -9.78 | -10.94 | 0.46 | -9.95 | -1.16 | -0.17 |
| ejm_47 | -9.70 | -11.36 | 0.19 | -9.94 | -1.66 | -0.24 |
| ejm_45 | -9.56 | -10.67 | 1.60 | -9.66 | -1.11 | -0.10 |
| ejm_31 | -9.54 | -10.61 | 0.69 | -9.91 | -1.07 | -0.37 |
| ejm_55 | -9.21 | -10.53 | 0.95 | -10.34 | -1.32 | -1.13 |
| ejm_48 | -9.00 | -10.92 | 0.83 | -8.86 | -1.92 | +0.14 |
| ejm_50 | -8.98 | -10.09 | 1.15 | -9.40 | -1.11 | -0.42 |
| ejm_43 | -8.26 | -9.31 | 0.91 | -8.30 | -1.05 | -0.04 |
| ejm_49 | -7.75 | -9.40 | 0.95 | -8.05 | -1.65 | -0.30 |
| ejm_44 | -7.42 | -8.80 | 0.76 | -6.48 | -1.38 | +0.94 |

<!-- /table -->

## A2A

<!-- table: abfe_a2a_statistics -->

| statistic | cuFEP | FEP+ | Felis (paper) |
|---|---|---|---|
| RMSE after centring (kcal/mol) | 1.53 [0.86, 1.93] | 1.08 [0.58, 1.40] | 1.16 |
| Kendall tau | 0.35 [-0.03, 0.66] | 0.59 [0.28, 0.86] | 0.65 |
| Pearson R^2 | 0.27 [0.01, 0.65] | 0.50 [0.08, 0.81] | 0.55 |
| mean signed error (kcal/mol) | -3.79 [-4.47, -3.07] | -0.16 [-0.68, 0.36] | -2.74 |

<!-- /table -->

![A2A: calculated against experiment](images/abfe_a2a_scatter.png)

![A2A: each compound](images/abfe_a2a_ligands.png)

<!-- table: abfe_a2a_ligands -->

| ligand | experiment | cuFEP | SD | FEP+ | cuFEP - experiment | FEP+ - experiment |
|---|---|---|---|---|---|---|
| 4e | -12.07 | -16.43 | 0.15 | -11.01 | -4.36 | +1.06 |
| 4n | -11.55 | -17.30 | 1.13 | -13.93 | -5.75 | -2.38 |
| 4k | -11.54 | -14.40 | 1.52 | -12.00 | -2.86 | -0.46 |
| 4r | -11.46 | -14.76 | 0.54 | -12.31 | -3.30 | -0.85 |
| 4c | -11.46 | -14.81 | 0.73 | -12.09 | -3.35 | -0.63 |
| 4f | -11.45 | -16.36 | 1.64 | -11.72 | -4.91 | -0.27 |
| 4l | -11.38 | -15.27 | 0.25 | -11.32 | -3.89 | +0.06 |
| 4o | -11.36 | -11.97 | 0.64 | -9.44 | -0.62 | +1.92 |
| 4g | -11.06 | -15.19 | 0.55 | -11.83 | -4.13 | -0.77 |
| 4j | -10.89 | -15.94 | 0.93 | -11.54 | -5.05 | -0.65 |
| 4h | -10.65 | -14.08 | 0.32 | -11.13 | -3.43 | -0.48 |
| 4m | -10.55 | -16.24 | 0.07 | -11.71 | -5.69 | -1.16 |
| 4d | -10.51 | -12.84 | 0.45 | -9.98 | -2.34 | +0.53 |
| 4i | -10.31 | -15.45 | 0.53 | -10.97 | -5.14 | -0.66 |
| 4b | -9.96 | -14.17 | 1.07 | -10.06 | -4.21 | -0.10 |
| 4a | -9.41 | -9.79 | 0.78 | -7.15 | -0.38 | +2.26 |
| 4q | -8.89 | -13.96 | 1.11 | -8.96 | -5.07 | -0.07 |

<!-- /table -->

NOT RELIABLE: two neighbouring lambda windows overlap by less than 0.03 (Klimovich et al. 2015); the result is
included in the statistics.

## Sources

- Experiment and FEP+: Schrödinger public binding free energy benchmark (Ross et al., Commun. Chem. 2023, 6, 222;
  MIT licence).
- Felis: Ding et al., arXiv:2603.22274 v3 (ByteFF25, AM1-BCC, three calculations of 5 ns).
