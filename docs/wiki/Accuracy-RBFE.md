# Accuracy of cuFEP: RBFE

[日本語](https://github.com/ytworks/cuFEP/wiki/Accuracy-RBFE-ja) ·
[Overview](https://github.com/ytworks/cuFEP/wiki/Accuracy) ·
[ABFE](https://github.com/ytworks/cuFEP/wiki/Accuracy-ABFE)

The [four-target study](https://github.com/ytworks/cuFEP/blob/main/docs/plans/2026-12-29-rbfe-grandfep-accuracy.md)
selects a protocol on TYK2 and A2A before confirming it on these two targets plus HSP90 Kung and BRD4 ASH106.
The new targets use the published directed maps. Short smoke runs are excluded from the accuracy tables.

Relative binding free energies (`cufep rbfe`) on the LOMAP network of each set used the defaults at the
recorded commits, with 9 initial windows per leg and 5 ns of
production per lambda window, one calculation per edge: TYK2 commit 172ef9f, A2A commit 773cb0f. dG of the compounds
from the network; SE is the standard error (kcal/mol). 95 % bootstrap intervals in brackets.

## TYK2

<!-- table: rbfe_tyk2_statistics -->

| statistic | cuFEP | FEP+ | OpenFE |
|---|---|---|---|
| dG: RMSE after centring (kcal/mol) | 0.59 [0.41, 0.70] | 0.47 [0.28, 0.63] | 0.59 [0.38, 0.72] |
| dG: Kendall tau | 0.68 [0.42, 0.89] | 0.81 [0.61, 0.96] | 0.68 [0.43, 0.88] |
| dG: Pearson R^2 | 0.80 [0.60, 0.92] | 0.86 [0.73, 0.96] | 0.80 [0.65, 0.93] |
| ddG: RMSE, the 22 edges of the run (kcal/mol) | 0.69 [0.51, 0.89] |  | 0.61 [0.48, 0.72] |
| ddG: RMSE, the 11 edges of the FEP+ map (kcal/mol) | 0.81 [0.48, 1.12] | 0.58 [0.27, 0.81] |  |

<!-- /table -->

![TYK2: dG of the compounds, each method centred](images/rbfe_tyk2_dg.png)

![TYK2: ddG of the edges](images/rbfe_tyk2_edges.png)

<!-- table: rbfe_tyk2_compounds -->

| compound | experiment | cuFEP | SE | FEP+ | OpenFE |
|---|---|---|---|---|---|
| jmc_23 | -11.70 | -11.31 | 0.09 | -11.27 | -11.10 |
| ejm_46 | -11.31 | -11.15 | 0.09 | -10.82 | -11.02 |
| jmc_27 | -11.28 | -11.09 | 0.10 | -11.10 | -11.19 |
| jmc_28 | -10.98 | -10.28 | 0.11 | -10.34 | -10.40 |
| jmc_30 | -10.94 | -11.44 | 0.11 | -11.13 | -11.43 |
| ejm_54 | -10.53 | -9.68 | 0.17 | -10.38 | -10.33 |
| ejm_42 | -9.78 | -9.62 | 0.06 | -9.95 | -9.34 |
| ejm_47 | -9.70 | -10.00 | 0.12 | -9.94 | -9.77 |
| ejm_45 | -9.56 | -10.30 | 0.18 | -9.66 | -9.56 |
| ejm_31 | -9.54 | -9.69 | 0.05 | -9.91 | -9.83 |
| ejm_55 | -9.21 | -10.15 | 0.15 | -10.34 | -10.33 |
| ejm_48 | -9.00 | -8.61 | 0.17 | -8.86 | -9.13 |
| ejm_50 | -8.98 | -9.53 | 0.09 | -9.40 | -9.66 |
| ejm_43 | -8.26 | -7.91 | 0.09 | -8.30 | -7.62 |
| ejm_49 | -7.75 | -8.67 | 0.13 | -8.05 | -8.79 |
| ejm_44 | -7.42 | -6.49 | 0.11 | -6.48 | -6.45 |

<!-- /table -->

<!-- table: rbfe_tyk2_edges -->

| edge | experiment | cuFEP | SE | FEP+ | OpenFE |
|---|---|---|---|---|---|
| ejm_31 → ejm_42 | -0.24 | +0.10 | 0.07 | - | +0.55 |
| ejm_31 → ejm_44 | +2.12 | +3.01 | 0.18 | - | +2.71 |
| ejm_31 → ejm_45 | -0.02 | -0.61 | 0.18 | +0.21 | +0.27 |
| ejm_31 → ejm_46 | -1.77 | -1.54 | 0.14 | -0.84 | -1.38 |
| ejm_31 → ejm_48 | +0.54 | +1.16 | 0.22 | +1.03 | +0.65 |
| ejm_42 → ejm_54 | -0.75 | -0.04 | 0.27 | -0.44 | -0.92 |
| ejm_43 → ejm_42 | -1.52 | -1.76 | 0.09 | - | -1.96 |
| ejm_44 → ejm_43 | -0.84 | -1.48 | 0.10 | - | -1.27 |
| ejm_47 → ejm_31 | +0.16 | +0.38 | 0.13 | +0.06 | -0.10 |
| ejm_47 → ejm_50 | +0.72 | +0.28 | 0.23 | - | +0.12 |
| ejm_49 → ejm_31 | -1.79 | -1.05 | 0.17 | -1.84 | -0.84 |
| ejm_49 → ejm_50 | -1.23 | -0.81 | 0.20 | -1.38 | -1.08 |
| ejm_50 → ejm_42 | -0.80 | -0.11 | 0.13 | -0.58 | -0.06 |
| ejm_50 → ejm_48 | -0.02 | +0.76 | 0.32 | - | +0.56 |
| ejm_50 → ejm_55 | -0.23 | -0.63 | 0.17 | - | -0.82 |
| ejm_55 → ejm_54 | -1.32 | +0.47 | 0.16 | -0.03 | -0.30 |
| jmc_23 → ejm_31 | +2.16 | +1.56 | 0.13 | - | +1.24 |
| jmc_23 → jmc_27 | +0.42 | +0.22 | 0.13 | +0.19 | -0.02 |
| jmc_23 → jmc_28 | +0.72 | +1.08 | 0.11 | - | +0.76 |
| jmc_27 → ejm_46 | -0.03 | -0.06 | 0.07 | - | +0.18 |
| jmc_28 → jmc_30 | +0.04 | -1.15 | 0.06 | -0.78 | -1.01 |
| jmc_30 → ejm_46 | -0.37 | +0.34 | 0.10 | - | +0.53 |

<!-- /table -->

## A2A

<!-- table: rbfe_a2a_statistics -->

| statistic | cuFEP | FEP+ |
|---|---|---|
| dG: RMSE after centring (kcal/mol) | 1.58 [0.77, 2.03] | 1.08 [0.58, 1.40] |
| dG: Kendall tau | 0.62 [0.36, 0.84] | 0.59 [0.28, 0.86] |
| dG: Pearson R^2 | 0.53 [0.09, 0.83] | 0.50 [0.08, 0.81] |
| ddG: RMSE, the 21 edges of the run (kcal/mol) | 1.48 [1.00, 1.87] |  |
| ddG: RMSE, the 10 edges of the FEP+ map (kcal/mol) | 1.96 [1.35, 2.46] | 1.42 [0.97, 1.81] |

<!-- /table -->

![A2A: dG of the compounds, each method centred](images/rbfe_a2a_dg.png)

![A2A: ddG of the edges](images/rbfe_a2a_edges.png)

<!-- table: rbfe_a2a_compounds -->

| compound | experiment | cuFEP | SE | FEP+ |
|---|---|---|---|---|
| 4e | -12.07 | -12.03 | 0.13 | -11.01 |
| 4n | -11.55 | -13.28 | 0.07 | -13.93 |
| 4k | -11.54 | -12.75 | 0.10 | -12.00 |
| 4r | -11.46 | -13.56 | 0.11 | -12.31 |
| 4c | -11.46 | -11.27 | 0.09 | -12.09 |
| 4f | -11.45 | -11.84 | 0.15 | -11.72 |
| 4l | -11.38 | -11.88 | 0.13 | -11.32 |
| 4o | -11.36 | -7.99 | 0.13 | -9.44 |
| 4g | -11.06 | -11.80 | 0.06 | -11.83 |
| 4j | -10.89 | -12.12 | 0.07 | -11.54 |
| 4h | -10.65 | -11.49 | 0.14 | -11.13 |
| 4m | -10.55 | -11.39 | 0.08 | -11.71 |
| 4d | -10.51 | -8.85 | 0.08 | -9.98 |
| 4i | -10.31 | -11.10 | 0.08 | -10.97 |
| 4b | -9.96 | -9.58 | 0.11 | -10.06 |
| 4a | -9.41 | -5.65 | 0.10 | -7.15 |
| 4q | -8.89 | -7.92 | 0.09 | -8.96 |

<!-- /table -->

<!-- table: rbfe_a2a_edges -->

| edge | experiment | cuFEP | SE | FEP+ |
|---|---|---|---|---|
| 4a → 4o | -1.94 | -2.30 | 0.14 | -1.37 |
| 4a → 4q | +0.53 | -2.28 | 0.07 | -1.87 |
| 4b → 4e | -2.12 | -2.21 | 0.45 | -1.03 |
| 4b → 4m | -0.59 | -1.81 | 0.08 | -1.70 |
| 4c → 4d | +0.96 | +2.53 | 0.13 | +2.00 |
| 4c → 4n | -0.09 | -2.07 | 0.09 | -1.74 |
| 4d → 4f | -0.94 | -3.24 | 0.27 | -0.58 |
| 4f → 4e | -0.63 | -0.26 | 0.14 | - |
| 4g → 4d | +0.56 | +2.89 | 0.07 | +1.82 |
| 4g → 4i | +0.75 | +0.80 | 0.08 | - |
| 4g → 4j | +0.18 | -0.35 | 0.04 | - |
| 4g → 4k | -0.48 | -0.96 | 0.10 | - |
| 4g → 4l | -0.31 | -0.04 | 0.15 | - |
| 4g → 4n | -0.49 | -1.34 | 0.11 | - |
| 4h → 4l | -0.72 | -0.41 | 0.12 | - |
| 4h → 4r | -0.81 | -2.01 | 0.19 | - |
| 4j → 4i | +0.57 | +0.97 | 0.06 | - |
| 4k → 4r | +0.08 | -0.82 | 0.07 | - |
| 4m → 4n | -1.00 | -1.92 | 0.09 | -1.94 |
| 4m → 4q | +1.66 | +3.47 | 0.05 | - |
| 4o → 4e | -0.72 | -4.03 | 0.08 | -2.99 |

<!-- /table -->

## Sources

- Experiment and FEP+: Schrödinger public binding free energy benchmark (Ross et al., Commun. Chem. 2023, 6, 222;
  MIT licence).
- OpenFE: IndustryBenchmarks2024 v1.0.0 (Baumann et al. 2026).
