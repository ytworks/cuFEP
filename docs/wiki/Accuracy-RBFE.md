# Accuracy of cuFEP: relative binding free energies

[日本語](https://github.com/ytworks/cuFEP/wiki/Accuracy-RBFE-ja) ·
[Overview](https://github.com/ytworks/cuFEP/wiki/Accuracy) ·
[Absolute binding free energies](https://github.com/ytworks/cuFEP/wiki/Accuracy-ABFE)

This page reports how close the relative binding free energies of cuFEP (`cufep rbfe`) come to experiment on the
full TYK2 and A2A sets: the ddG of every edge of the network and the dG of every compound estimated from it, side by
side with the FEP+ predictions published with the same sets and, for TYK2, the results of the OpenFE benchmark. Every
number comes from one run of each set, one calculation per edge, recorded in the repository under
[benchmarks/results](https://github.com/ytworks/cuFEP/tree/main/benchmarks/results) (`tyk2_rbfe`, `a2a_rbfe`).
Nothing was left out, rerun or adjusted after the run. The page gives numbers, not verdicts.

- [Summary](#summary)
- [What was calculated](#what-was-calculated)
- [The reference data](#the-reference-data)
- [How to read the comparison](#how-to-read-the-comparison)
- [TYK2](#tyk2)
- [A2A](#a2a)
- [Compared with the record before](#compared-with-the-record-before)
- [What these results do not say](#what-these-results-do-not-say)
- [Reproducing the results](#reproducing-the-results)
- [Sources](#sources)

## Summary

- TYK2, 22 edges and 16 compounds: dG of the compounds, each method centred on them, RMSE 0.59 kcal/mol [0.41,
  0.70], Pearson R^2 0.80, Kendall tau 0.68; FEP+ 0.47, 0.86 and 0.81; OpenFE 0.59, 0.80 and 0.68. ddG of the 22
  edges: RMSE 0.69 [0.51, 0.89]; OpenFE on the same 22 edges 0.61.
- A2A, 21 edges and 17 compounds: dG RMSE 1.58 [0.77, 2.03], R^2 0.53, Kendall tau 0.62; FEP+ 1.08, 0.50 and 0.59.
  ddG of the 21 edges: RMSE 1.48 [1.00, 1.87]; on the 10 edges that are also in the published FEP+ map 1.96, FEP+
  1.42.
- No leg is NOT RELIABLE; one A2A leg has a lambda window with fewer than 50 independent samples (4a~4o, 49). Every
  leg ended with 9 or 10 lambda windows.
- The cycles of the network close to within -0.33 to +0.32 kcal/mol (TYK2, 7 cycles) and -0.62 to +0.17 (A2A, 5).

## What was calculated

`cufep rbfe` with the settings of the set's relative example and the defaults of a relative run: TYK2 at commit
`172ef9f` (the control arm, OpenFF 2.2.1, of the pull request that measured the ligand force field, #31; the code of
that run that the pull request kept is that of main), A2A at commit `773cb0f` (main), each from a Docker image built
from that commit on one machine with eight GPUs, with NVIDIA's cuPotential plugin for OpenMM as the compute backend.
Read by the code of commit 773cb0f, the recorded configuration of each run is the one that commit writes for its set.
The method is in [docs/rbfe.md](https://github.com/ytworks/cuFEP/blob/main/docs/rbfe.md).

| setting | value |
|---|---|
| method | the ddG of each edge from a complex and a solvent leg that transform ligand A into B through a hybrid topology (OpenFE's rules); the dG of every compound by maximum likelihood over the network, referenced to the mean of the experimental values of the compounds |
| network | the LOMAP network (lomap2's defaults: score 0.4, every ligand in a cycle, paths of at most 6 edges), atoms mapped by Kartograf; TYK2: the 22 edges of the OpenFE benchmark |
| force fields | ff14SB (protein), TIP3P (water), OpenFF 2.2.1 with AM1-BCC charges (ligands), Lipid21 POPC (the A2A bilayer) |
| conditions | 298.15 K, 1 bar, ionic strength 0.15 M; time step 4 fs with hydrogen mass repartitioning (3 amu) |
| before the alchemical run | complex leg 0.25 ns NVT, 0.5 ns NPT and 5 ns of MD; solvent leg 0.1, 0.2 and 0.5 ns; A2A: 10 ns of equilibration of the bilayer |
| lambda windows | adaptive lambda scheduling (Midgley et al. 2025): from 9 windows, a window added where neighbouring windows overlap by 0.04 or less; each leg by its own precalculation |
| sampling | Hamiltonian replica exchange, 2.5 ps per iteration; REST2 on the atoms the transformation changes (`sampling.rest2.region: perturbed`), scale 1.5; terminal flip moves of rings; grand canonical moves of water in the complex leg |
| dummy atoms | the bonded terms of dummies at junctions separated (Fleck, Wieder and Boresch 2021; `alchemy.dummy_bonded_terms: separated`) |
| per lambda window | 1 ns of equilibration and 5 ns of production |
| calculations | one per edge, the default of a relative run |
| analysis | MBAR, without a long-range correction of the dispersion (as OpenFE); standard error from blocks of time, not below the analytical one |

## The reference data

The sets and the experimental values are those of the absolute page
([Accuracy-ABFE](https://github.com/ytworks/cuFEP/wiki/Accuracy-ABFE#the-reference-data)).

- FEP+: the predictions published with the benchmark (Ross et al. 2023): the dG of the compounds, the ddG of the
  edges of the published map by Bennett and after the correction of the cycles. The published maps hold other edges
  than the LOMAP network of cuFEP: 11 of the 22 TYK2 edges and 10 of the 21 A2A edges are in both.
- OpenFE: the published results of the OpenFE benchmark (Baumann et al. 2026, IndustryBenchmarks2024 v1.0.0):
  OpenFE 1.0.1, its relative hybrid topology protocol, 11 lambda windows of 5 ns, three repeats per edge averaged, on
  the LOMAP network of the set. TYK2 only: the benchmark published no result for A2A.
- None of them was run for this page.

## How to read the comparison

- dG of the compounds: cuFEP's are referenced to the mean of the experimental values of the compounds of the run,
  those of FEP+ and OpenFE to that of their own sets. The statistics and the figure of the dG centre every method on
  the compounds compared, so that RMSE and MUE compare like with like; pairwise RMSE, R^2 and Kendall tau do not
  depend on it. The table of the compounds gives the values as estimated and as published.
- ddG of the edges: every ddG in the direction of the edge of this run. cuFEP's own ddG of an edge and the one its
  two dG give ("from the network") are both shown. FEP+ and OpenFE have values only for the edges in their maps.
- The values in brackets are 95 % bootstrap intervals over compounds or edges. One calculation per edge: two
  calculations of one edge with the same settings have differed by 0.04 to 0.60 kcal/mol (the record of
  `docs/plans/2026-11-28-rbfe-accuracy.md`).
- The two checks of the analysis, made on every leg: NOT RELIABLE where two neighbouring lambda windows overlap by
  less than 0.03 (Klimovich et al. 2015); few independent samples where a window gives MBAR fewer than 50
  uncorrelated samples (Mey et al. 2020).
- Stock OpenMM: the hybrid of some edges has hydrogens whose constraints the plugin's integrator cannot make (CCMA);
  both legs of these edges ran on stock OpenMM, and the column "backend" names them.

## TYK2

22 of 22 edges have a ddG and 16 of 16 compounds a dG. No leg is NOT RELIABLE and none has a window with fewer than
50 independent samples; the lowest overlap of neighbouring windows in a leg is 0.043 to 0.226. Both legs of 5 edges
ran on stock OpenMM: ejm_31~ejm_45, ejm_42~ejm_54, ejm_43~ejm_42, ejm_50~ejm_42 and ejm_50~ejm_55.

![TYK2: dG of the compounds against experiment, each method centred](images/rbfe_tyk2_dg.png)

![TYK2: ddG of the edges against experiment](images/rbfe_tyk2_edges.png)

dG of the compounds against experiment, each method centred on the 16 compounds (95 % bootstrap intervals):

<!-- table: rbfe_tyk2_dg -->

| statistic | cuFEP | FEP+ | OpenFE |
|---|---|---|---|
| RMSE (kcal/mol) | 0.59 [0.41, 0.70] | 0.47 [0.28, 0.63] | 0.59 [0.38, 0.72] |
| MUE (kcal/mol) | 0.51 [0.32, 0.64] | 0.37 [0.22, 0.51] | 0.48 [0.30, 0.63] |
| pairwise ddG RMSE (kcal/mol) | 0.86 [0.60, 1.02] | 0.69 [0.41, 0.92] | 0.86 [0.56, 1.06] |
| Pearson R^2 | 0.80 [0.60, 0.92] | 0.86 [0.73, 0.96] | 0.80 [0.65, 0.93] |
| Kendall tau | 0.68 [0.42, 0.89] | 0.81 [0.61, 0.96] | 0.68 [0.43, 0.88] |

<!-- /table -->

ddG of the edges against experiment:

<!-- table: rbfe_tyk2_edge_statistics -->

| edges | n | statistic | cuFEP | cuFEP from the network | FEP+ Bennett | FEP+ cycle closure | OpenFE |
|---|---|---|---|---|---|---|---|
| all 22 edges of the run | 22 | RMSE (kcal/mol) | 0.69 [0.51, 0.89] | 0.70 [0.50, 0.90] |  |  |  |
| all 22 edges of the run | 22 | MUE (kcal/mol) | 0.58 [0.45, 0.75] | 0.57 [0.42, 0.75] |  |  |  |
| the 11 edges also in the published map | 11 | RMSE (kcal/mol) | 0.81 [0.48, 1.12] |  | 0.58 [0.27, 0.81] | 0.58 [0.29, 0.81] |  |
| the 11 edges also in the published map | 11 | MUE (kcal/mol) | 0.67 [0.42, 0.96] |  | 0.44 [0.23, 0.68] | 0.45 [0.24, 0.68] |  |
| the 22 edges also in OpenFE's network | 22 | RMSE (kcal/mol) | 0.69 [0.51, 0.89] |  |  |  | 0.61 [0.48, 0.72] |
| the 22 edges also in OpenFE's network | 22 | MUE (kcal/mol) | 0.58 [0.45, 0.75] |  |  |  | 0.53 [0.40, 0.66] |

<!-- /table -->

Every compound (kcal/mol; dG as estimated and as published):

<!-- table: rbfe_tyk2_compounds -->

| compound | experiment | cuFEP | SE | FEP+ | OpenFE | cuFEP - exp | FEP+ - exp | OpenFE - exp |
|---|---|---|---|---|---|---|---|---|
| jmc_23 | -11.70 | -11.31 | 0.09 | -11.27 | -11.10 | +0.39 | +0.43 | +0.60 |
| ejm_46 | -11.31 | -11.15 | 0.09 | -10.82 | -11.02 | +0.16 | +0.49 | +0.29 |
| jmc_27 | -11.28 | -11.09 | 0.10 | -11.10 | -11.19 | +0.19 | +0.18 | +0.09 |
| jmc_28 | -10.98 | -10.28 | 0.11 | -10.34 | -10.40 | +0.70 | +0.64 | +0.58 |
| jmc_30 | -10.94 | -11.44 | 0.11 | -11.13 | -11.43 | -0.50 | -0.19 | -0.49 |
| ejm_54 | -10.53 | -9.68 | 0.17 | -10.38 | -10.33 | +0.85 | +0.15 | +0.20 |
| ejm_42 | -9.78 | -9.62 | 0.06 | -9.95 | -9.34 | +0.16 | -0.17 | +0.44 |
| ejm_47 | -9.70 | -10.00 | 0.12 | -9.94 | -9.77 | -0.30 | -0.24 | -0.07 |
| ejm_45 | -9.56 | -10.30 | 0.18 | -9.66 | -9.56 | -0.74 | -0.10 | +0.00 |
| ejm_31 | -9.54 | -9.69 | 0.05 | -9.91 | -9.83 | -0.15 | -0.37 | -0.29 |
| ejm_55 | -9.21 | -10.15 | 0.15 | -10.34 | -10.33 | -0.94 | -1.13 | -1.12 |
| ejm_48 | -9.00 | -8.61 | 0.17 | -8.86 | -9.13 | +0.39 | +0.14 | -0.13 |
| ejm_50 | -8.98 | -9.53 | 0.09 | -9.40 | -9.66 | -0.55 | -0.42 | -0.68 |
| ejm_43 | -8.26 | -7.91 | 0.09 | -8.30 | -7.62 | +0.35 | -0.04 | +0.64 |
| ejm_49 | -7.75 | -8.67 | 0.13 | -8.05 | -8.79 | -0.92 | -0.30 | -1.04 |
| ejm_44 | -7.42 | -6.49 | 0.11 | -6.48 | -6.45 | +0.93 | +0.94 | +0.97 |

<!-- /table -->

Every edge (kcal/mol; windows, lowest overlap, fewest independent samples and backend of the complex and of the
solvent leg; SE: standard error of cuFEP's ddG; OpenFE: mean of its three repeats ± the standard deviation propagated
from them; `-`: the edge is not in that network):

<!-- table: rbfe_tyk2_edges -->

| edge | LOMAP score | experiment | cuFEP | SE | from the network | FEP+ Bennett | FEP+ cycle closure | OpenFE | windows | lowest overlap | fewest independent samples | backend | flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ejm_31 -> ejm_42 | 0.90 | -0.24 | +0.10 | 0.07 | +0.07 | - | - | +0.55 ± 0.05 | 9, 9 | 0.118, 0.111 | 1000, 1000 | cupotential, cupotential |  |
| ejm_31 -> ejm_44 | 0.61 | +2.12 | +3.01 | 0.18 | +3.20 | - | - | +2.71 ± 0.26 | 10, 9 | 0.053, 0.064 | 667, 1000 | cupotential, cupotential |  |
| ejm_31 -> ejm_45 | 0.74 | -0.02 | -0.61 | 0.18 | -0.61 | +0.21 | +0.25 | +0.27 ± 0.11 | 9, 9 | 0.053, 0.066 | 667, 1000 | openmm, openmm |  |
| ejm_31 -> ejm_46 | 0.37 | -1.77 | -1.54 | 0.14 | -1.46 | -0.84 | -0.91 | -1.38 ± 0.12 | 9, 9 | 0.115, 0.108 | 1000, 1000 | cupotential, cupotential |  |
| ejm_31 -> ejm_48 | 0.30 | +0.54 | +1.16 | 0.22 | +1.08 | +1.03 | +1.05 | +0.65 ± 0.19 | 9, 9 | 0.044, 0.065 | 500, 1000 | cupotential, cupotential |  |
| ejm_42 -> ejm_54 | 0.86 | -0.75 | -0.04 | 0.27 | -0.05 | -0.44 | -0.43 | -0.92 ± 0.11 | 9, 9 | 0.155, 0.171 | 1000, 55 | openmm, openmm |  |
| ejm_43 -> ejm_42 | 0.90 | -1.52 | -1.76 | 0.09 | -1.71 | - | - | -1.96 ± 0.15 | 9, 9 | 0.107, 0.115 | 1000, 1000 | openmm, openmm |  |
| ejm_44 -> ejm_43 | 0.74 | -0.84 | -1.48 | 0.10 | -1.42 | - | - | -1.27 ± 0.10 | 9, 9 | 0.068, 0.102 | 286, 1000 | cupotential, cupotential |  |
| ejm_47 -> ejm_31 | 0.33 | +0.16 | +0.38 | 0.13 | +0.31 | +0.06 | +0.03 | -0.10 ± 0.37 | 9, 9 | 0.082, 0.090 | 667, 1000 | cupotential, cupotential |  |
| ejm_47 -> ejm_50 | 0.30 | +0.72 | +0.28 | 0.23 | +0.48 | - | - | +0.12 ± 0.21 | 9, 9 | 0.057, 0.085 | 500, 1000 | cupotential, cupotential |  |
| ejm_49 -> ejm_31 | 0.27 | -1.79 | -1.05 | 0.17 | -1.02 | -1.84 | -1.86 | -0.84 ± 0.14 | 10, 9 | 0.068, 0.061 | 667, 1000 | cupotential, cupotential |  |
| ejm_49 -> ejm_50 | 0.25 | -1.23 | -0.81 | 0.20 | -0.85 | -1.38 | -1.35 | -1.08 ± 0.14 | 10, 9 | 0.074, 0.043 | 500, 1000 | cupotential, cupotential |  |
| ejm_50 -> ejm_42 | 0.95 | -0.80 | -0.11 | 0.13 | -0.10 | -0.58 | -0.55 | -0.06 ± 0.24 | 9, 9 | 0.127, 0.132 | 1000, 1000 | openmm, openmm |  |
| ejm_50 -> ejm_48 | 0.27 | -0.02 | +0.76 | 0.32 | +0.92 | - | - | +0.56 ± 0.15 | 10, 9 | 0.060, 0.046 | 500, 1000 | cupotential, cupotential |  |
| ejm_50 -> ejm_55 | 0.90 | -0.23 | -0.63 | 0.17 | -0.63 | - | - | -0.82 ± 0.17 | 9, 9 | 0.158, 0.152 | 1000, 667 | openmm, openmm |  |
| ejm_55 -> ejm_54 | 0.86 | -1.32 | +0.47 | 0.16 | +0.48 | -0.03 | -0.04 | -0.30 ± 0.23 | 9, 9 | 0.134, 0.151 | 667, 286 | cupotential, cupotential |  |
| jmc_23 -> ejm_31 | 0.33 | +2.16 | +1.56 | 0.13 | +1.62 | - | - | +1.24 ± 0.04 | 9, 9 | 0.093, 0.093 | 1000, 1000 | cupotential, cupotential |  |
| jmc_23 -> jmc_27 | 0.95 | +0.42 | +0.22 | 0.13 | +0.22 | +0.19 | +0.17 | -0.02 ± 0.14 | 9, 9 | 0.217, 0.226 | 1000, 1000 | cupotential, cupotential |  |
| jmc_23 -> jmc_28 | 0.95 | +0.72 | +1.08 | 0.11 | +1.03 | - | - | +0.76 ± 0.08 | 9, 9 | 0.144, 0.148 | 1000, 1000 | cupotential, cupotential |  |
| jmc_27 -> ejm_46 | 0.90 | -0.03 | -0.06 | 0.07 | -0.06 | - | - | +0.18 ± 0.06 | 9, 9 | 0.111, 0.127 | 1000, 1000 | cupotential, cupotential |  |
| jmc_28 -> jmc_30 | 0.78 | +0.04 | -1.15 | 0.06 | -1.16 | -0.78 | -0.80 | -1.01 ± 0.05 | 9, 9 | 0.158, 0.162 | 334, 1000 | cupotential, cupotential |  |
| jmc_30 -> ejm_46 | 0.82 | -0.37 | +0.34 | 0.10 | +0.30 | - | - | +0.53 ± 0.12 | 9, 9 | 0.132, 0.139 | 250, 1000 | cupotential, cupotential |  |

<!-- /table -->

The cycles of the network (the sum of the ddG around a cycle, zero for exact values):

<!-- table: rbfe_tyk2_cycles -->

| cycle | sum of ddG | standard error |
|---|---|---|
| ejm_31 -> jmc_23 -> jmc_27 -> ejm_46 | +0.14 | 0.24 |
| jmc_28 -> jmc_23 -> jmc_27 -> ejm_46 -> jmc_30 | -0.11 | 0.22 |
| ejm_47 -> ejm_50 -> ejm_49 -> ejm_31 | -0.33 | 0.38 |
| ejm_42 -> ejm_50 -> ejm_49 -> ejm_31 | -0.03 | 0.30 |
| ejm_48 -> ejm_50 -> ejm_49 -> ejm_31 | +0.16 | 0.46 |
| ejm_42 -> ejm_54 -> ejm_55 -> ejm_50 | +0.01 | 0.39 |
| ejm_42 -> ejm_43 -> ejm_44 -> ejm_31 | +0.32 | 0.24 |

<!-- /table -->

What the numbers show, without a verdict:

- The largest differences of a ddG from experiment are ejm_55~ejm_54 (+1.79), jmc_28~jmc_30 (-1.19) and
  ejm_31~ejm_44 (+0.89); of a dG as estimated, ejm_55 (-0.94), ejm_44 (+0.93) and ejm_49 (-0.92).
- On the 22 edges the RMSE is 0.69 for cuFEP and 0.61 for OpenFE; on the 11 edges of the published map 0.81 for
  cuFEP and 0.58 for FEP+.

## A2A

21 of 21 edges have a ddG and 17 of 17 compounds a dG. No leg is NOT RELIABLE; the complex leg of 4a~4o has a window
with 49 independent samples, below the level of 50. Every leg ended with 9 lambda windows; the lowest overlap of
neighbouring windows in a leg is 0.103 to 0.210. Both legs of 4d~4f ran on stock OpenMM.

![A2A: dG of the compounds against experiment, each method centred](images/rbfe_a2a_dg.png)

![A2A: ddG of the edges against experiment](images/rbfe_a2a_edges.png)

dG of the compounds against experiment, each method centred on the 17 compounds (95 % bootstrap intervals):

<!-- table: rbfe_a2a_dg -->

| statistic | cuFEP | FEP+ |
|---|---|---|
| RMSE (kcal/mol) | 1.58 [0.77, 2.03] | 1.08 [0.58, 1.40] |
| MUE (kcal/mol) | 1.22 [0.59, 1.78] | 0.79 [0.41, 1.17] |
| pairwise ddG RMSE (kcal/mol) | 2.31 [1.13, 2.96] | 1.58 [0.85, 2.05] |
| Pearson R^2 | 0.53 [0.09, 0.83] | 0.50 [0.08, 0.81] |
| Kendall tau | 0.62 [0.36, 0.84] | 0.59 [0.28, 0.86] |

<!-- /table -->

ddG of the edges against experiment:

<!-- table: rbfe_a2a_edge_statistics -->

| edges | n | statistic | cuFEP | cuFEP from the network | FEP+ Bennett | FEP+ cycle closure | OpenFE |
|---|---|---|---|---|---|---|---|
| all 21 edges of the run | 21 | RMSE (kcal/mol) | 1.48 [1.00, 1.87] | 1.46 [0.99, 1.86] |  |  |  |
| all 21 edges of the run | 21 | MUE (kcal/mol) | 1.15 [0.74, 1.55] | 1.15 [0.76, 1.55] |  |  |  |
| the 10 edges also in the published map | 10 | RMSE (kcal/mol) | 1.96 [1.35, 2.46] |  | 1.42 [0.97, 1.81] | 1.39 [0.97, 1.76] |  |
| the 10 edges also in the published map | 10 | MUE (kcal/mol) | 1.69 [1.05, 2.30] |  | 1.27 [0.89, 1.67] | 1.26 [0.89, 1.64] |  |

<!-- /table -->

Every compound (kcal/mol; dG as estimated and as published):

<!-- table: rbfe_a2a_compounds -->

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

<!-- /table -->

Every edge (kcal/mol; the columns as for TYK2):

<!-- table: rbfe_a2a_edges -->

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

<!-- /table -->

The cycles of the network:

<!-- table: rbfe_a2a_cycles -->

| cycle | sum of ddG | standard error |
|---|---|---|
| 4b -> 4e -> 4o -> 4a -> 4q -> 4m | +0.17 | 0.49 |
| 4d -> 4f -> 4e -> 4o -> 4a -> 4q -> 4m -> 4n -> 4g | -0.62 | 0.39 |
| 4d -> 4c -> 4n -> 4g | -0.36 | 0.21 |
| 4h -> 4l -> 4g -> 4k -> 4r | -0.13 | 0.29 |
| 4i -> 4j -> 4g | +0.17 | 0.10 |

<!-- /table -->

What the numbers show, without a verdict:

- The largest differences of a ddG from experiment are 4o~4e (-3.31), 4a~4q (-2.81), 4g~4d (+2.33), 4d~4f (-2.30)
  and 4c~4n (-1.98); of a dG as estimated, 4a (+3.76), 4o (+3.36) and 4r (-2.10). FEP+ also gives 4a and 4o less
  bound than experiment (+2.26 and +1.92).
- On the 10 edges of the published map the RMSE is 1.96 for cuFEP and 1.42 for FEP+ (Bennett).

## Compared with the record before

The record before this one was made at commit `957a9cf` (28 November 2026; its files are in
[benchmarks/results at commit 773cb0f](https://github.com/ytworks/cuFEP/tree/773cb0f/benchmarks/results)), one
calculation per edge on the same networks, with the defaults a relative run had until 30 November 2026: REST2 on
the hybrid ligand and the residues around it (`region: pocket`), no terminal flip moves, and every bonded term of a
dummy kept (`dummy_bonded_terms: all`). These are the three defaults that differ; the statistics of the two records
(kcal/mol, 95 % bootstrap intervals):

TYK2:

<!-- table: rbfe_tyk2_previous -->

| statistic | this record | the record before (957a9cf) |
|---|---|---|
| dG of the compounds, RMSE (kcal/mol) | 0.59 [0.41, 0.70] | 0.72 [0.42, 0.89] |
| dG of the compounds, Pearson R^2 | 0.80 [0.60, 0.92] | 0.72 [0.42, 0.93] |
| dG of the compounds, Kendall tau | 0.68 [0.42, 0.89] | 0.65 [0.35, 0.89] |
| ddG of all edges, RMSE (kcal/mol) | 0.69 [0.51, 0.89] | 0.89 [0.61, 1.15] |
| ddG of the edges also in the published map, RMSE (kcal/mol) | 0.81 [0.48, 1.12] | 0.97 [0.48, 1.39] |

<!-- /table -->

A2A:

<!-- table: rbfe_a2a_previous -->

| statistic | this record | the record before (957a9cf) |
|---|---|---|
| dG of the compounds, RMSE (kcal/mol) | 1.58 [0.77, 2.03] | 1.51 [0.79, 1.98] |
| dG of the compounds, Pearson R^2 | 0.53 [0.09, 0.83] | 0.68 [0.29, 0.90] |
| dG of the compounds, Kendall tau | 0.62 [0.36, 0.84] | 0.69 [0.44, 0.89] |
| ddG of all edges, RMSE (kcal/mol) | 1.48 [1.00, 1.87] | 1.66 [1.19, 2.11] |
| ddG of the edges also in the published map, RMSE (kcal/mol) | 1.96 [1.35, 2.46] | 2.16 [1.53, 2.80] |

<!-- /table -->

Each record is one calculation per edge and the two differ in three settings at once, so the difference between them
does not by itself show the effect of any one; the measurements of each setting are in
[docs/plans/2026-11-28-rbfe-accuracy.md](https://github.com/ytworks/cuFEP/blob/main/docs/plans/2026-11-28-rbfe-accuracy.md).

## What these results do not say

- One calculation per edge: a second run gives other numbers, by about the spread named above.
- Two targets, 43 edges and 33 compounds: the intervals are wide.
- The FEP+ and OpenFE values come from other force fields, protocols and maps; differences between the methods mix
  all of these.
- Nothing here concerns edges that change the net charge, cofactors or other targets. The page gives no run times
  ([docs/LICENSING.md](https://github.com/ytworks/cuFEP/blob/main/docs/LICENSING.md)).

## Reproducing the results

With an image built from `docker/Dockerfile`, on all GPUs of the machine:

```bash
cufep benchmark run tyk2 --tier full --protocol rbfe -o runs/benchmark_rbfe_tyk2_full
cufep benchmark run a2a --tier full --protocol rbfe -o runs/benchmark_rbfe_a2a_full
cufep benchmark report tyk2 runs/benchmark_rbfe_tyk2_full --protocol rbfe
cufep benchmark report a2a runs/benchmark_rbfe_a2a_full --protocol rbfe
```

`cufep benchmark run` writes a configuration file for every edge and runs them one after another, the next edge
prepared while one runs; the same command again continues a set that was stopped. The report writes
`rbfe_report.md`, `rbfe_report_ligands.csv`, `rbfe_report_edges.csv`, `rbfe_report.png` and `rbfe_report_edges.png`
into the run directory; the recorded ones are in
[benchmarks/results](https://github.com/ytworks/cuFEP/tree/main/benchmarks/results). The tables of this page are made
from those files by
[spikes/wiki_tables.py](https://github.com/ytworks/cuFEP/blob/main/spikes/wiki_tables.py).

## Sources

- Ross et al., "The maximal and current accuracy of rigorous protein-ligand binding free energy calculations",
  Commun. Chem. 2023, 6, 222; the benchmark: https://github.com/schrodinger/public_binding_free_energy_benchmark
  (MIT licence).
- Baumann et al. 2026, the OpenFE industry benchmark (IndustryBenchmarks2024, v1.0.0):
  https://github.com/OpenFreeEnergy/IndustryBenchmarks2024.
- Midgley, Bariami, Habgood and Mackey, "Adaptive Lambda Scheduling: A Method for Computational Efficiency in Free
  Energy Perturbation Simulations", J. Chem. Inf. Model. 2025, 65, 512.
- Fleck, Wieder and Boresch, "Dummy Atoms in Alchemical Free Energy Calculations", J. Chem. Theory Comput. 2021, 17,
  4403.
- Klimovich, Shirts and Mobley, "Guidelines for the analysis of free energy calculations", J. Comput. Aided Mol. Des.
  2015, 29, 397.
- Mey et al., "Best Practices for Alchemical Free Energy Calculations", Living J. Comput. Mol. Sci. 2020, 2, 18378.
