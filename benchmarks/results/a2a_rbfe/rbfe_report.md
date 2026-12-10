# cuFEP relative benchmark report: a2a

Adenosine A2A receptor (PDB 5OLZ) in a POPC bilayer, Schrödinger public benchmark gpcrs/a2a_hip278

Edges with a ddG: 21 of 21 (planned by LOMAP); compounds with a dG: 17 of 17.

Compared with:

- cuFEP: `cufep rbfe` in a POPC bilayer, ligand force field openff-2.2.1 with am1bcc charges, 5.0 ns of production per lambda window, calculations per edge: 1, lambda windows adaptive, backend cupotential (`resolved_config.yaml`)
- FEP+: the published FEP+ predictions of the public benchmark (Ross et al., Commun. Chem. 2023; `ligands.csv` and `edge_predictions_*_out.csv` of the set)
- OpenFE: the OpenFE benchmark published no result for this set; its columns are empty

The table of the compounds gives the dG as estimated and as published: cuFEP's maximum likelihood estimate from its edges referenced to the mean of the experimental values of the compounds of this run, FEP+ and OpenFE referenced to that of their own sets. The statistics and the figure of the dG centre every method on the compounds compared. The numbers are given without a verdict.

## dG of the compounds against experiment

The same 17 compounds for every method, each method centred on them (its mean set to the mean of their experimental values, as cinnabar's plots of dG centre them), so that RMSE and MUE compare like with like; pairwise RMSE, R^2 and Kendall tau do not depend on it. 95 % bootstrap intervals over compounds in brackets, each resample centred on its own compounds.

| statistic | cuFEP | FEP+ |
|---|---|---|
| RMSE (kcal/mol) | 1.58 [0.77, 2.03] | 1.08 [0.58, 1.40] |
| MUE (kcal/mol) | 1.22 [0.59, 1.78] | 0.79 [0.41, 1.17] |
| pairwise ddG RMSE (kcal/mol) | 2.31 [1.13, 2.96] | 1.58 [0.85, 2.05] |
| Pearson R^2 | 0.53 [0.09, 0.83] | 0.50 [0.08, 0.81] |
| Kendall tau | 0.62 [0.36, 0.84] | 0.59 [0.28, 0.86] |

## ddG of the edges against experiment

cuFEP: the ddG of the edge itself; from the network: the difference of the two dG of the estimate. FEP+ Bennett: the ddG of the edge as published; cycle closure: the published ddG after the correction of the cycles. OpenFE: the mean of its three repeats (± the standard deviation propagated from the three repeats of the complex and of the solvent leg, as published). Every ddG in the direction of the edge of this run; 95 % bootstrap intervals over edges in brackets.

| edges | n | statistic | cuFEP | cuFEP from the network | FEP+ Bennett | FEP+ cycle closure | OpenFE |
|---|---|---|---|---|---|---|---|
| all 21 edges of the run | 21 | RMSE (kcal/mol) | 1.48 [1.00, 1.87] | 1.46 [0.99, 1.86] |  |  |  |
| all 21 edges of the run | 21 | MUE (kcal/mol) | 1.15 [0.74, 1.55] | 1.15 [0.76, 1.55] |  |  |  |
| the 10 edges also in the published map | 10 | RMSE (kcal/mol) | 1.96 [1.35, 2.46] |  | 1.42 [0.97, 1.81] | 1.39 [0.97, 1.76] |  |
| the 10 edges also in the published map | 10 | MUE (kcal/mol) | 1.69 [1.05, 2.30] |  | 1.27 [0.89, 1.67] | 1.26 [0.89, 1.64] |  |

## Compounds (kcal/mol)

| compound | experiment | cuFEP | SE | FEP+ | OpenFE | cuFEP - exp | FEP+ - exp | OpenFE - exp |
|---|---|---|---|---|---|---|---|---|
| 4e | -12.07 | -12.03 | 0.13 | -11.01 | - | +0.04 | +1.06 | - |
| 4n | -11.55 | -13.28 | 0.07 | -13.93 | - | -1.73 | -2.38 | - |
| 4k | -11.54 | -12.75 | 0.10 | -12.00 | - | -1.20 | -0.46 | - |
| 4r | -11.46 | -13.56 | 0.11 | -12.31 | - | -2.10 | -0.85 | - |
| 4c | -11.46 | -11.27 | 0.09 | -12.09 | - | +0.19 | -0.63 | - |
| 4f | -11.45 | -11.84 | 0.15 | -11.72 | - | -0.40 | -0.27 | - |
| 4l | -11.38 | -11.88 | 0.13 | -11.32 | - | -0.50 | +0.06 | - |
| 4o | -11.36 | -7.99 | 0.13 | -9.44 | - | +3.36 | +1.92 | - |
| 4g | -11.06 | -11.80 | 0.06 | -11.83 | - | -0.74 | -0.77 | - |
| 4j | -10.89 | -12.12 | 0.07 | -11.54 | - | -1.23 | -0.65 | - |
| 4h | -10.65 | -11.49 | 0.14 | -11.13 | - | -0.84 | -0.48 | - |
| 4m | -10.55 | -11.39 | 0.08 | -11.71 | - | -0.84 | -1.16 | - |
| 4d | -10.51 | -8.85 | 0.08 | -9.98 | - | +1.65 | +0.53 | - |
| 4i | -10.31 | -11.10 | 0.08 | -10.97 | - | -0.78 | -0.66 | - |
| 4b | -9.96 | -9.58 | 0.11 | -10.06 | - | +0.38 | -0.10 | - |
| 4a | -9.41 | -5.65 | 0.10 | -7.15 | - | +3.76 | +2.26 | - |
| 4q | -8.89 | -7.92 | 0.09 | -8.96 | - | +0.97 | -0.07 | - |

## Edges (kcal/mol)

Windows, lowest overlap of neighbouring windows (all iterations), fewest independent samples in a window and backend, each of the complex and the solvent leg; SE: standard error of cuFEP's ddG; OpenFE: mean of its three repeats ± the standard deviation propagated from the three repeats of the complex and of the solvent leg. Flags, the two checks of the analysis: NOT RELIABLE names a leg whose overlap is below its level (Klimovich et al. 2015); few independent samples names a leg with a window below the level of the analysis (50 by default, Mey et al. 2020), for which more sampling is advisable. `-`: the edge is not in that network.

| edge | LOMAP score | experiment | cuFEP | SE | from the network | FEP+ Bennett | FEP+ cycle closure | OpenFE | windows | lowest overlap | fewest independent samples | backend | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4a -> 4o | 0.90 | -1.94 | -2.30 | 0.14 | -2.34 | -1.37 | -1.51 |  | 9, 9 | 0.143, 0.162 | 49, 1000 | cupotential, cupotential | few independent samples: complex |
| 4a -> 4q | 0.95 | +0.53 | -2.28 | 0.07 | -2.27 | -1.87 | -1.83 |  | 9, 9 | 0.120, 0.158 | 1000, 1000 | cupotential, cupotential |  |
| 4b -> 4e | 0.90 | -2.12 | -2.21 | 0.45 | -2.45 | -1.03 | -1.02 |  | 9, 9 | 0.124, 0.161 | 59, 1000 | cupotential, cupotential |  |
| 4b -> 4m | 0.95 | -0.59 | -1.81 | 0.08 | -1.81 | -1.70 | -1.66 |  | 9, 9 | 0.127, 0.157 | 1000, 1000 | cupotential, cupotential |  |
| 4c -> 4d | 0.90 | +0.96 | +2.53 | 0.13 | +2.42 | +2.00 | +2.11 |  | 9, 9 | 0.199, 0.178 | 667, 1000 | cupotential, cupotential |  |
| 4c -> 4n | 0.95 | -0.09 | -2.07 | 0.09 | -2.01 | -1.74 | -1.84 |  | 9, 9 | 0.114, 0.162 | 1000, 1000 | cupotential, cupotential |  |
| 4d -> 4f | 0.90 | -0.94 | -3.24 | 0.27 | -2.99 | -0.58 | -0.43 |  | 9, 9 | 0.134, 0.150 | 84, 1000 | openmm, openmm |  |
| 4f -> 4e | 0.86 | -0.63 | -0.26 | 0.14 | -0.19 | - | - |  | 9, 9 | 0.130, 0.125 | 400, 1000 | cupotential, cupotential |  |
| 4g -> 4d | 0.95 | +0.56 | +2.89 | 0.07 | +2.95 | +1.82 | +1.85 |  | 9, 9 | 0.103, 0.160 | 1000, 1000 | cupotential, cupotential |  |
| 4g -> 4i | 0.82 | +0.75 | +0.80 | 0.08 | +0.70 | - | - |  | 9, 9 | 0.120, 0.126 | 1000, 1000 | cupotential, cupotential |  |
| 4g -> 4j | 0.90 | +0.18 | -0.35 | 0.04 | -0.32 | - | - |  | 9, 9 | 0.120, 0.123 | 1000, 1000 | cupotential, cupotential |  |
| 4g -> 4k | 0.74 | -0.48 | -0.96 | 0.10 | -0.95 | - | - |  | 9, 9 | 0.117, 0.113 | 667, 1000 | cupotential, cupotential |  |
| 4g -> 4l | 0.67 | -0.31 | -0.04 | 0.15 | -0.08 | - | - |  | 9, 9 | 0.113, 0.115 | 400, 1000 | cupotential, cupotential |  |
| 4g -> 4n | 0.90 | -0.49 | -1.34 | 0.11 | -1.48 | - | - |  | 9, 9 | 0.210, 0.181 | 1000, 1000 | cupotential, cupotential |  |
| 4h -> 4l | 0.74 | -0.72 | -0.41 | 0.12 | -0.38 | - | - |  | 9, 9 | 0.110, 0.114 | 118, 1000 | cupotential, cupotential |  |
| 4h -> 4r | 0.70 | -0.81 | -2.01 | 0.19 | -2.07 | - | - |  | 9, 9 | 0.114, 0.158 | 400, 1000 | cupotential, cupotential |  |
| 4j -> 4i | 0.90 | +0.57 | +0.97 | 0.06 | +1.02 | - | - |  | 9, 9 | 0.118, 0.120 | 667, 1000 | cupotential, cupotential |  |
| 4k -> 4r | 0.86 | +0.08 | -0.82 | 0.07 | -0.81 | - | - |  | 9, 9 | 0.204, 0.182 | 1000, 1000 | cupotential, cupotential |  |
| 4m -> 4n | 0.90 | -1.00 | -1.92 | 0.09 | -1.89 | -1.94 | -1.85 |  | 9, 9 | 0.136, 0.136 | 334, 1000 | cupotential, cupotential |  |
| 4m -> 4q | 0.90 | +1.66 | +3.47 | 0.05 | +3.47 | - | - |  | 9, 9 | 0.132, 0.136 | 667, 1000 | cupotential, cupotential |  |
| 4o -> 4e | 0.90 | -0.72 | -4.03 | 0.08 | -4.04 | -2.99 | -2.79 |  | 9, 9 | 0.134, 0.132 | 125, 1000 | cupotential, cupotential |  |

Edges with a flag: NOT RELIABLE: none; few independent samples: 4a~4o.

Legs on another backend than the cuPotential plugin (the fallback to stock OpenMM, whose reason the log of the leg gives): 4d~4f.

## Cycle closures (kcal/mol)

| cycle | sum of ddG | standard error |
|---|---|---|
| 4b -> 4e -> 4o -> 4a -> 4q -> 4m | +0.17 | 0.49 |
| 4d -> 4f -> 4e -> 4o -> 4a -> 4q -> 4m -> 4n -> 4g | -0.62 | 0.39 |
| 4d -> 4c -> 4n -> 4g | -0.36 | 0.21 |
| 4h -> 4l -> 4g -> 4k -> 4r | -0.13 | 0.29 |
| 4i -> 4j -> 4g | +0.17 | 0.10 |
