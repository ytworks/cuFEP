# Accuracy of cuFEP

[日本語](https://github.com/ytworks/cuFEP/wiki/Accuracy-ja) ·
[ABFE](https://github.com/ytworks/cuFEP/wiki/Accuracy-ABFE) ·
[RBFE](https://github.com/ytworks/cuFEP/wiki/Accuracy-RBFE)

These tables compare the recorded TYK2 (16 compounds) and A2A (17 compounds) benchmarks with experiment.
ABFE averages three 5 ns calculations per ligand (commits e9fc5fe, b5f706b and 502b183). RBFE used
9 initial windows per leg and one 5 ns calculation per edge (TYK2 commit 172ef9f, A2A commit 773cb0f).
Each method is centred on the compounds of the set. Brackets show 95 % bootstrap intervals.

<!-- table: overview -->

| set | method | compounds | RMSE after centring (kcal/mol) | Kendall tau | Pearson R^2 |
|---|---|---|---|---|---|
| TYK2 | cuFEP ABFE (5 ns x 3) | 16 | 0.89 [0.33, 1.21] | 0.62 [0.29, 0.91] | 0.52 [0.13, 0.93] |
| TYK2 | cuFEP RBFE (5 ns x 1 per edge) | 16 | 0.59 [0.41, 0.70] | 0.68 [0.42, 0.89] | 0.80 [0.60, 0.92] |
| TYK2 | FEP+ (published) | 16 | 0.47 [0.28, 0.63] | 0.81 [0.61, 0.96] | 0.86 [0.73, 0.96] |
| TYK2 | OpenFE (published) | 16 | 0.59 [0.38, 0.72] | 0.68 [0.43, 0.88] | 0.80 [0.65, 0.93] |
| TYK2 | Felis ABFE (paper, 5 ns x 3) |  | 0.82 | 0.68 | 0.69 |
| A2A | cuFEP ABFE (5 ns x 3) | 17 | 1.53 [0.86, 1.93] | 0.35 [-0.03, 0.66] | 0.27 [0.01, 0.65] |
| A2A | cuFEP RBFE (5 ns x 1 per edge) | 17 | 1.58 [0.77, 2.03] | 0.62 [0.36, 0.84] | 0.53 [0.09, 0.83] |
| A2A | FEP+ (published) | 17 | 1.08 [0.58, 1.40] | 0.59 [0.28, 0.86] | 0.50 [0.08, 0.81] |
| A2A | Felis ABFE (paper, 5 ns x 3) |  | 1.16 | 0.65 | 0.55 |

<!-- /table -->

![RMSE after centring and Kendall tau of each method](images/overview_statistics.png)

## Sources

- Experiment and FEP+: Schrödinger public binding free energy benchmark (Ross et al., Commun. Chem. 2023, 6, 222;
  MIT licence).
- OpenFE: IndustryBenchmarks2024 v1.0.0 (Baumann et al. 2026).
- Felis: Ding et al., arXiv:2603.22274 v3 (ByteFF25, AM1-BCC).
