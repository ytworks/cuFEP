# cuFEP の精度

[English](https://github.com/ytworks/cuFEP/wiki/Accuracy) ·
[ABFE](https://github.com/ytworks/cuFEP/wiki/Accuracy-ABFE-ja) ·
[RBFE](https://github.com/ytworks/cuFEP/wiki/Accuracy-RBFE-ja)

TYK2 (16 化合物) と A2A (17 化合物) のベンチマーク記録を実験値と比べます。ABFE はリガンドごとに
5 ns の計算 3 回の平均です (コミット e9fc5fe・b5f706b・502b183)。RBFE は各 leg の初期窓数を 9 とし、
edge ごとに 5 ns の計算を 1 回行いました (TYK2 はコミット 172ef9f、A2A はコミット 773cb0f)。
各手法をセットの化合物で中心化しています。括弧内は 95 % ブートストラップ区間です。

<!-- table: overview -->

| セット | 手法 | 化合物 | 中心化後の RMSE (kcal/mol) | Kendall τ | Pearson R² |
|---|---|---|---|---|---|
| TYK2 | cuFEP ABFE (5 ns × 3 回) | 16 | 0.89 [0.33, 1.21] | 0.62 [0.29, 0.91] | 0.52 [0.13, 0.93] |
| TYK2 | cuFEP RBFE (edge ごとに 5 ns × 1 回) | 16 | 0.59 [0.41, 0.70] | 0.68 [0.42, 0.89] | 0.80 [0.60, 0.92] |
| TYK2 | FEP+ (公開値) | 16 | 0.47 [0.28, 0.63] | 0.81 [0.61, 0.96] | 0.86 [0.73, 0.96] |
| TYK2 | OpenFE (公開値) | 16 | 0.59 [0.38, 0.72] | 0.68 [0.43, 0.88] | 0.80 [0.65, 0.93] |
| TYK2 | Felis ABFE (論文値、5 ns × 3 回) |  | 0.82 | 0.68 | 0.69 |
| A2A | cuFEP ABFE (5 ns × 3 回) | 17 | 1.53 [0.86, 1.93] | 0.35 [-0.03, 0.66] | 0.27 [0.01, 0.65] |
| A2A | cuFEP RBFE (edge ごとに 5 ns × 1 回) | 17 | 1.58 [0.77, 2.03] | 0.62 [0.36, 0.84] | 0.53 [0.09, 0.83] |
| A2A | FEP+ (公開値) | 17 | 1.08 [0.58, 1.40] | 0.59 [0.28, 0.86] | 0.50 [0.08, 0.81] |
| A2A | Felis ABFE (論文値、5 ns × 3 回) |  | 1.16 | 0.65 | 0.55 |

<!-- /table -->

![各手法の中心化後の RMSE と Kendall τ](images/overview_statistics.png)

## 出典

- 実験値と FEP+: Schrödinger の公開結合自由エネルギーベンチマーク (Ross et al., Commun. Chem. 2023, 6, 222。MIT
  ライセンス)。
- OpenFE: IndustryBenchmarks2024 v1.0.0 (Baumann et al. 2026)。
- Felis: Ding et al., arXiv:2603.22274 v3 (ByteFF25、AM1-BCC)。
