# cuFEP の精度: 相対結合自由エネルギー

[English](https://github.com/ytworks/cuFEP/wiki/Accuracy-RBFE) ·
[概要](https://github.com/ytworks/cuFEP/wiki/Accuracy-ja) ·
[絶対結合自由エネルギー](https://github.com/ytworks/cuFEP/wiki/Accuracy-ABFE-ja)

このページは、cuFEP の相対結合自由エネルギー (`cufep rbfe`) が TYK2 と A2A のフルセットで実験値にどれだけ近いかを
示します。ネットワークのすべての edge の ddG と、そこから推定したすべての化合物の dG を、同じセットとともに公開された
FEP+ の予測値、TYK2 では OpenFE ベンチマークの結果と並べます。数値はすべて、edge ごとに 1 回の計算で各セットを 1 度
流した結果から取り、リポジトリの
[benchmarks/results](https://github.com/ytworks/cuFEP/tree/main/benchmarks/results) (`tyk2_rbfe`、`a2a_rbfe`) に記録して
あります。計算の後で除外・再計算・調整したものはありません。ページは数値を示し、判定はしません。

- [要約](#要約)
- [計算したもの](#計算したもの)
- [参照データ](#参照データ)
- [比較の読み方](#比較の読み方)
- [TYK2](#tyk2)
- [A2A](#a2a)
- [前の記録との比較](#前の記録との比較)
- [この結果が言っていないこと](#この結果が言っていないこと)
- [結果の再現](#結果の再現)
- [出典](#出典)

## 要約

- TYK2、22 edge と 16 化合物: 化合物の dG (各手法をそれらの化合物で中心化) の RMSE 0.59 kcal/mol [0.41, 0.70]、
  Pearson R² 0.80、Kendall τ 0.68。FEP+ は 0.47、0.86、0.81、OpenFE は 0.59、0.80、0.68。22 edge の ddG: RMSE 0.69
  [0.51, 0.89]。同じ 22 edge で OpenFE は 0.61。
- A2A、21 edge と 17 化合物: dG の RMSE 1.58 [0.77, 2.03]、R² 0.53、Kendall τ 0.62。FEP+ は 1.08、0.50、0.59。21 edge
  の ddG: RMSE 1.48 [1.00, 1.87]。公開された FEP+ のマップにもある 10 edge では 1.96、FEP+ は 1.42。
- NOT RELIABLE の leg はありません。A2A の 1 つの leg に独立サンプルが 50 未満の lambda window があります (4a~4o、49)。
  すべての leg は 9 または 10 の lambda window で終わりました。
- ネットワークのサイクルは -0.33 から +0.32 kcal/mol (TYK2、7 サイクル)、-0.62 から +0.17 (A2A、5) で閉じています。

## 計算したもの

セットの相対計算の例題の設定と、相対計算の既定値による `cufep rbfe` です。TYK2 はコミット `172ef9f` (リガンドの力場を
測った pull request #31 の対照群、OpenFF 2.2.1。その pull request が残したこの計算のコードは main のコード)、A2A は
コミット `773cb0f` (main) です。それぞれそのコミットから作った Docker イメージで、8 GPU の 1 台のマシンで、計算
バックエンドは NVIDIA の OpenMM 用 cuPotential プラグインです。コミット 773cb0f のコードで読むと、各計算の記録された
設定はそのコミットがそのセットに書き出す設定と同じです。方法は
[docs/rbfe.md](https://github.com/ytworks/cuFEP/blob/main/docs/rbfe.md) にあります。

| 設定 | 値 |
|---|---|
| 方法 | 各 edge の ddG を、ハイブリッドトポロジー (OpenFE の規則) でリガンド A を B に変える complex leg と solvent leg から求める。各化合物の dG はネットワーク上の最尤推定で、化合物の実験値の平均を基準にする |
| ネットワーク | LOMAP ネットワーク (lomap2 の既定: スコア 0.4、すべてのリガンドがサイクルに入る、経路は 6 edge まで)、原子の対応は Kartograf。TYK2: OpenFE ベンチマークの 22 edge |
| 力場 | ff14SB (タンパク質)、TIP3P (水)、OpenFF 2.2.1 と AM1-BCC 電荷 (リガンド)、Lipid21 POPC (A2A の二重膜) |
| 条件 | 298.15 K、1 bar、イオン強度 0.15 M。時間刻み 4 fs、水素質量再配分 (3 amu) |
| アルケミカル計算の前 | complex leg は 0.25 ns NVT、0.5 ns NPT、5 ns の MD。solvent leg は 0.1、0.2、0.5 ns。A2A: 二重膜の平衡化 10 ns |
| lambda window | adaptive lambda scheduling (Midgley et al. 2025): 9 window から始め、隣り合う window の overlap が 0.04 以下のところに window を足す。leg ごとにそれぞれの前計算 |
| サンプリング | Hamiltonian replica exchange、1 iteration 2.5 ps。REST2 は変換で変わる原子 (`sampling.rest2.region: perturbed`)、scale 1.5。環の末端反転 (terminal flip) の move。complex leg で水のグランドカノニカル move |
| ダミー原子 | 接合部のダミーの結合項を分ける (Fleck, Wieder and Boresch 2021、`alchemy.dummy_bonded_terms: separated`) |
| lambda window ごと | 平衡化 1 ns と production 5 ns |
| 計算 | edge ごとに 1 回 (相対計算の既定) |
| 解析 | MBAR、分散の長距離補正なし (OpenFE と同じ)。標準誤差は時間ブロックから (解析的な値を下回らない) |

## 参照データ

セットと実験値は絶対計算のページと同じです
([Accuracy-ABFE](https://github.com/ytworks/cuFEP/wiki/Accuracy-ABFE-ja#参照データ))。

- FEP+: ベンチマークとともに公開された予測値 (Ross et al. 2023): 化合物の dG と、公開マップの edge の ddG (Bennett
  によるものとサイクル補正後のもの)。公開マップは cuFEP の LOMAP ネットワークとは別の edge をもち、両方にあるのは TYK2 の
  22 edge 中 11、A2A の 21 edge 中 10 です。
- OpenFE: OpenFE ベンチマークの公開結果 (Baumann et al. 2026、IndustryBenchmarks2024 v1.0.0): OpenFE 1.0.1、その相対
  ハイブリッドトポロジープロトコル、5 ns の lambda window 11 個、edge ごとに 3 回の平均、そのセットの LOMAP
  ネットワーク上。TYK2 のみで、A2A の結果は公開されていません。
- いずれもこのページのために計算してはいません。

## 比較の読み方

- 化合物の dG: cuFEP の値はその計算の化合物の実験値の平均を基準とし、FEP+ と OpenFE の値はそれぞれのセットの平均を
  基準としています。dG の統計量と図は、比べる化合物で各手法を中心化しているので、RMSE と MUE は同じものどうしの比較
  です。ペアワイズ RMSE、R²、Kendall τ は中心化によりません。化合物の表は、推定されたままの値と公開されたままの値を
  示します。
- edge の ddG: すべての ddG はこの計算の edge の向きです。cuFEP の edge そのものの ddG と、その 2 つの dG から得られる
  ddG (「ネットワークから」) の両方を示します。FEP+ と OpenFE はそれぞれのマップにある edge だけ値をもちます。
- 括弧内は化合物または edge についての 95 % ブートストラップ区間です。edge ごとに 1 回の計算: 同じ edge の 2 回の計算は
  同じ設定で 0.04 から 0.60 kcal/mol 違ったことがあります (`docs/plans/2026-11-28-rbfe-accuracy.md` の記録)。
- 解析の 2 つのチェックをすべての leg に行います: NOT RELIABLE は隣り合う lambda window の overlap が 0.03 未満
  (Klimovich et al. 2015)、few independent samples はある window が MBAR に与える無相関サンプルが 50 未満
  (Mey et al. 2020)。
- stock OpenMM: いくつかの edge のハイブリッドには、プラグインの積分器が拘束できない (CCMA が要る) 水素があります。
  これらの edge は両 leg を stock OpenMM で計算し、「バックエンド」の列がそれを示します。

## TYK2

22 edge 中 22 に ddG、16 化合物中 16 に dG があります。NOT RELIABLE の leg はなく、独立サンプルが 50 未満の window を
もつ leg もありません。leg の中の隣り合う window の最小 overlap は 0.043 から 0.226 です。5 edge は両 leg を stock
OpenMM で計算しました: ejm_31~ejm_45、ejm_42~ejm_54、ejm_43~ejm_42、ejm_50~ejm_42、ejm_50~ejm_55。

![TYK2: 化合物の dG と実験値 (各手法を中心化)](images/rbfe_tyk2_dg.png)

![TYK2: edge の ddG と実験値](images/rbfe_tyk2_edges.png)

化合物の dG と実験値 (各手法を 16 化合物で中心化、95 % ブートストラップ区間):

<!-- table: rbfe_tyk2_dg -->

| 統計量 | cuFEP | FEP+ | OpenFE |
|---|---|---|---|
| RMSE (kcal/mol) | 0.59 [0.41, 0.70] | 0.47 [0.28, 0.63] | 0.59 [0.38, 0.72] |
| MUE (kcal/mol) | 0.51 [0.32, 0.64] | 0.37 [0.22, 0.51] | 0.48 [0.30, 0.63] |
| ペアワイズ ddG RMSE (kcal/mol) | 0.86 [0.60, 1.02] | 0.69 [0.41, 0.92] | 0.86 [0.56, 1.06] |
| Pearson R² | 0.80 [0.60, 0.92] | 0.86 [0.73, 0.96] | 0.80 [0.65, 0.93] |
| Kendall τ | 0.68 [0.42, 0.89] | 0.81 [0.61, 0.96] | 0.68 [0.43, 0.88] |

<!-- /table -->

edge の ddG と実験値:

<!-- table: rbfe_tyk2_edge_statistics -->

| edge | n | 統計量 | cuFEP | cuFEP、ネットワークから | FEP+ Bennett | FEP+ サイクル補正後 | OpenFE |
|---|---|---|---|---|---|---|---|
| この計算の全 22 edge | 22 | RMSE (kcal/mol) | 0.69 [0.51, 0.89] | 0.70 [0.50, 0.90] |  |  |  |
| この計算の全 22 edge | 22 | MUE (kcal/mol) | 0.58 [0.45, 0.75] | 0.57 [0.42, 0.75] |  |  |  |
| 公開マップにもある 11 edge | 11 | RMSE (kcal/mol) | 0.81 [0.48, 1.12] |  | 0.58 [0.27, 0.81] | 0.58 [0.29, 0.81] |  |
| 公開マップにもある 11 edge | 11 | MUE (kcal/mol) | 0.67 [0.42, 0.96] |  | 0.44 [0.23, 0.68] | 0.45 [0.24, 0.68] |  |
| OpenFE のネットワークにもある 22 edge | 22 | RMSE (kcal/mol) | 0.69 [0.51, 0.89] |  |  |  | 0.61 [0.48, 0.72] |
| OpenFE のネットワークにもある 22 edge | 22 | MUE (kcal/mol) | 0.58 [0.45, 0.75] |  |  |  | 0.53 [0.40, 0.66] |

<!-- /table -->

各化合物 (kcal/mol。推定されたままの dG と公開されたままの dG):

<!-- table: rbfe_tyk2_compounds -->

| 化合物 | 実験値 | cuFEP | 標準誤差 | FEP+ | OpenFE | cuFEP − 実験値 | FEP+ − 実験値 | OpenFE − 実験値 |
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

各 edge (kcal/mol。complex leg と solvent leg の window 数、最小 overlap、最少の独立サンプル、バックエンド。標準誤差:
cuFEP の ddG の標準誤差。OpenFE: 3 回の平均 ± そこから伝播した標準偏差。`-`: その edge がそのネットワークにない):

<!-- table: rbfe_tyk2_edges -->

| edge | LOMAP スコア | 実験値 | cuFEP | 標準誤差 | ネットワークから | FEP+ Bennett | FEP+ サイクル補正後 | OpenFE | 窓 | 最小 overlap | 最少の独立サンプル | バックエンド | フラグ |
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

ネットワークのサイクル (サイクルを一周する ddG の和。正確な値なら 0):

<!-- table: rbfe_tyk2_cycles -->

| サイクル | ddG の和 | 標準誤差 |
|---|---|---|
| ejm_31 -> jmc_23 -> jmc_27 -> ejm_46 | +0.14 | 0.24 |
| jmc_28 -> jmc_23 -> jmc_27 -> ejm_46 -> jmc_30 | -0.11 | 0.22 |
| ejm_47 -> ejm_50 -> ejm_49 -> ejm_31 | -0.33 | 0.38 |
| ejm_42 -> ejm_50 -> ejm_49 -> ejm_31 | -0.03 | 0.30 |
| ejm_48 -> ejm_50 -> ejm_49 -> ejm_31 | +0.16 | 0.46 |
| ejm_42 -> ejm_54 -> ejm_55 -> ejm_50 | +0.01 | 0.39 |
| ejm_42 -> ejm_43 -> ejm_44 -> ejm_31 | +0.32 | 0.24 |

<!-- /table -->

数値が示すこと (判定はしません):

- ddG の実験値からの差が大きいのは ejm_55~ejm_54 (+1.79)、jmc_28~jmc_30 (-1.19)、ejm_31~ejm_44 (+0.89)、推定された
  dG では ejm_55 (-0.94)、ejm_44 (+0.93)、ejm_49 (-0.92) です。
- 22 edge での RMSE は cuFEP 0.69、OpenFE 0.61、公開マップの 11 edge では cuFEP 0.81、FEP+ 0.58 です。

## A2A

21 edge 中 21 に ddG、17 化合物中 17 に dG があります。NOT RELIABLE の leg はありません。4a~4o の complex leg に、
独立サンプルが 49 で水準の 50 を下回る window があります。すべての leg は 9 の lambda window で終わり、leg の中の隣り
合う window の最小 overlap は 0.103 から 0.210 です。4d~4f は両 leg を stock OpenMM で計算しました。

![A2A: 化合物の dG と実験値 (各手法を中心化)](images/rbfe_a2a_dg.png)

![A2A: edge の ddG と実験値](images/rbfe_a2a_edges.png)

化合物の dG と実験値 (各手法を 17 化合物で中心化、95 % ブートストラップ区間):

<!-- table: rbfe_a2a_dg -->

| 統計量 | cuFEP | FEP+ |
|---|---|---|
| RMSE (kcal/mol) | 1.58 [0.77, 2.03] | 1.08 [0.58, 1.40] |
| MUE (kcal/mol) | 1.22 [0.59, 1.78] | 0.79 [0.41, 1.17] |
| ペアワイズ ddG RMSE (kcal/mol) | 2.31 [1.13, 2.96] | 1.58 [0.85, 2.05] |
| Pearson R² | 0.53 [0.09, 0.83] | 0.50 [0.08, 0.81] |
| Kendall τ | 0.62 [0.36, 0.84] | 0.59 [0.28, 0.86] |

<!-- /table -->

edge の ddG と実験値:

<!-- table: rbfe_a2a_edge_statistics -->

| edge | n | 統計量 | cuFEP | cuFEP、ネットワークから | FEP+ Bennett | FEP+ サイクル補正後 | OpenFE |
|---|---|---|---|---|---|---|---|
| この計算の全 21 edge | 21 | RMSE (kcal/mol) | 1.48 [1.00, 1.87] | 1.46 [0.99, 1.86] |  |  |  |
| この計算の全 21 edge | 21 | MUE (kcal/mol) | 1.15 [0.74, 1.55] | 1.15 [0.76, 1.55] |  |  |  |
| 公開マップにもある 10 edge | 10 | RMSE (kcal/mol) | 1.96 [1.35, 2.46] |  | 1.42 [0.97, 1.81] | 1.39 [0.97, 1.76] |  |
| 公開マップにもある 10 edge | 10 | MUE (kcal/mol) | 1.69 [1.05, 2.30] |  | 1.27 [0.89, 1.67] | 1.26 [0.89, 1.64] |  |

<!-- /table -->

各化合物 (kcal/mol。推定されたままの dG と公開されたままの dG):

<!-- table: rbfe_a2a_compounds -->

| 化合物 | 実験値 | cuFEP | 標準誤差 | FEP+ | OpenFE | cuFEP − 実験値 | FEP+ − 実験値 | OpenFE − 実験値 |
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

各 edge (kcal/mol。列は TYK2 と同じ):

<!-- table: rbfe_a2a_edges -->

| edge | LOMAP スコア | 実験値 | cuFEP | 標準誤差 | ネットワークから | FEP+ Bennett | FEP+ サイクル補正後 | OpenFE | 窓 | 最小 overlap | 最少の独立サンプル | バックエンド | フラグ |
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

ネットワークのサイクル:

<!-- table: rbfe_a2a_cycles -->

| サイクル | ddG の和 | 標準誤差 |
|---|---|---|
| 4b -> 4e -> 4o -> 4a -> 4q -> 4m | +0.17 | 0.49 |
| 4d -> 4f -> 4e -> 4o -> 4a -> 4q -> 4m -> 4n -> 4g | -0.62 | 0.39 |
| 4d -> 4c -> 4n -> 4g | -0.36 | 0.21 |
| 4h -> 4l -> 4g -> 4k -> 4r | -0.13 | 0.29 |
| 4i -> 4j -> 4g | +0.17 | 0.10 |

<!-- /table -->

数値が示すこと (判定はしません):

- ddG の実験値からの差が大きいのは 4o~4e (-3.31)、4a~4q (-2.81)、4g~4d (+2.33)、4d~4f (-2.30)、4c~4n (-1.98)、推定
  された dG では 4a (+3.76)、4o (+3.36)、4r (-2.10) です。FEP+ も 4a と 4o を実験値より弱い結合に出しています (+2.26 と
  +1.92)。
- 公開マップの 10 edge での RMSE は cuFEP 1.96、FEP+ 1.42 (Bennett) です。

## 前の記録との比較

この前の記録はコミット `957a9cf` で作りました (2026 年 11 月 28 日。ファイルは
[コミット 773cb0f の benchmarks/results](https://github.com/ytworks/cuFEP/tree/773cb0f/benchmarks/results) にあります)。
同じネットワーク上の edge ごとに 1 回の計算で、2026 年 11 月 30 日までの相対計算の既定値によるものです: REST2 はハイ
ブリッドリガンドとその周りの残基 (`region: pocket`)、末端反転の move なし、ダミーの結合項はすべて残す
(`dummy_bonded_terms: all`)。違う既定値はこの 3 つです。2 つの記録の統計量 (kcal/mol、95 % ブートストラップ区間):

TYK2:

<!-- table: rbfe_tyk2_previous -->

| 統計量 | この記録 | 前の記録 (957a9cf) |
|---|---|---|
| 化合物の dG、RMSE (kcal/mol) | 0.59 [0.41, 0.70] | 0.72 [0.42, 0.89] |
| 化合物の dG、Pearson R² | 0.80 [0.60, 0.92] | 0.72 [0.42, 0.93] |
| 化合物の dG、Kendall τ | 0.68 [0.42, 0.89] | 0.65 [0.35, 0.89] |
| 全 edge の ddG、RMSE (kcal/mol) | 0.69 [0.51, 0.89] | 0.89 [0.61, 1.15] |
| 公開マップにもある edge の ddG、RMSE (kcal/mol) | 0.81 [0.48, 1.12] | 0.97 [0.48, 1.39] |

<!-- /table -->

A2A:

<!-- table: rbfe_a2a_previous -->

| 統計量 | この記録 | 前の記録 (957a9cf) |
|---|---|---|
| 化合物の dG、RMSE (kcal/mol) | 1.58 [0.77, 2.03] | 1.51 [0.79, 1.98] |
| 化合物の dG、Pearson R² | 0.53 [0.09, 0.83] | 0.68 [0.29, 0.90] |
| 化合物の dG、Kendall τ | 0.62 [0.36, 0.84] | 0.69 [0.44, 0.89] |
| 全 edge の ddG、RMSE (kcal/mol) | 1.48 [1.00, 1.87] | 1.66 [1.19, 2.11] |
| 公開マップにもある edge の ddG、RMSE (kcal/mol) | 1.96 [1.35, 2.46] | 2.16 [1.53, 2.80] |

<!-- /table -->

どちらの記録も edge ごとに 1 回の計算で、一度に 3 つの設定が違うので、その差だけからどれか 1 つの効果はわかりません。
各設定の測定は
[docs/plans/2026-11-28-rbfe-accuracy.md](https://github.com/ytworks/cuFEP/blob/main/docs/plans/2026-11-28-rbfe-accuracy.md)
にあります。

## この結果が言っていないこと

- edge ごとに 1 回の計算: もう一度流せば、上に書いた程度のばらつきで別の数値になります。
- 2 標的、43 edge、33 化合物: 区間は広くなります。
- FEP+ と OpenFE の値は別の力場、プロトコル、マップから得られたものです。手法の間の差にはそのすべてが混ざっています。
- 正味の電荷が変わる edge、補因子、他の標的については何も言いません。実行時間は示しません
  ([docs/LICENSING.md](https://github.com/ytworks/cuFEP/blob/main/docs/LICENSING.md))。

## 結果の再現

`docker/Dockerfile` から作ったイメージで、マシンのすべての GPU を使って:

```bash
cufep benchmark run tyk2 --tier full --protocol rbfe -o runs/benchmark_rbfe_tyk2_full
cufep benchmark run a2a --tier full --protocol rbfe -o runs/benchmark_rbfe_a2a_full
cufep benchmark report tyk2 runs/benchmark_rbfe_tyk2_full --protocol rbfe
cufep benchmark report a2a runs/benchmark_rbfe_a2a_full --protocol rbfe
```

`cufep benchmark run` は edge ごとに設定ファイルを書き、それを順に流します。1 つを流している間に次の edge を準備
します。止めたセットは同じコマンドでもう一度続きから流れます。レポートは `rbfe_report.md`、`rbfe_report_ligands.csv`、
`rbfe_report_edges.csv`、`rbfe_report.png`、`rbfe_report_edges.png` を計算のディレクトリに書きます。記録したものは
[benchmarks/results](https://github.com/ytworks/cuFEP/tree/main/benchmarks/results) にあります。このページの表はそれらの
ファイルから [spikes/wiki_tables.py](https://github.com/ytworks/cuFEP/blob/main/spikes/wiki_tables.py) で作りました。

## 出典

- Ross et al., "The maximal and current accuracy of rigorous protein-ligand binding free energy calculations",
  Commun. Chem. 2023, 6, 222。ベンチマーク: https://github.com/schrodinger/public_binding_free_energy_benchmark
  (MIT ライセンス)。
- Baumann et al. 2026、OpenFE の産業ベンチマーク (IndustryBenchmarks2024、v1.0.0):
  https://github.com/OpenFreeEnergy/IndustryBenchmarks2024。
- Midgley, Bariami, Habgood and Mackey, "Adaptive Lambda Scheduling: A Method for Computational Efficiency in Free
  Energy Perturbation Simulations", J. Chem. Inf. Model. 2025, 65, 512。
- Fleck, Wieder and Boresch, "Dummy Atoms in Alchemical Free Energy Calculations", J. Chem. Theory Comput. 2021, 17,
  4403。
- Klimovich, Shirts and Mobley, "Guidelines for the analysis of free energy calculations", J. Comput. Aided Mol. Des.
  2015, 29, 397。
- Mey et al., "Best Practices for Alchemical Free Energy Calculations", Living J. Comput. Mol. Sci. 2020, 2, 18378。
