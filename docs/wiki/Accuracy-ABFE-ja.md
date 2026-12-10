# cuFEP の精度: 絶対結合自由エネルギー

[English](https://github.com/ytworks/cuFEP/wiki/Accuracy-ABFE) ·
[概要](https://github.com/ytworks/cuFEP/wiki/Accuracy-ja) ·
[相対結合自由エネルギー](https://github.com/ytworks/cuFEP/wiki/Accuracy-RBFE-ja)

このページは、cuFEP の絶対結合自由エネルギー (`cufep run`) が TYK2 と A2A のフルセットで実験値にどれだけ近いかを、
同じセットとともに公開された FEP+ の予測値、別の ABFE 手法 Felis の公開統計量と並べて示します。数値はすべて、
リガンドごとに独立な計算 3 回で各セットを 1 度流した結果から取り、リポジトリの
[benchmarks/results](https://github.com/ytworks/cuFEP/tree/main/benchmarks/results) (`tyk2`、`a2a`) に記録してあります。
計算の後で除外・再計算・調整したものはありません。解析のチェックを通らなかったリガンドも他と同じく比較し、印を
付けます。ページは数値を示し、判定はしません。

- [要約](#要約)
- [計算したもの](#計算したもの)
- [参照データ](#参照データ)
- [比較の読み方](#比較の読み方)
- [TYK2](#tyk2)
- [A2A](#a2a)
- [Felis との比較](#felis-との比較)
- [前の記録との比較](#前の記録との比較)
- [この結果が言っていないこと](#この結果が言っていないこと)
- [結果の再現](#結果の再現)
- [出典](#出典)

## 要約

- TYK2、16 リガンド: 平均誤差を除いた RMSE 0.88 kcal/mol [0.55, 1.12]、Kendall τ 0.43 [0.07, 0.76]、平均符号誤差
  -1.04 [-1.46, -0.60]。FEP+ は 0.47、0.81、0.00。
- A2A、17 化合物: 1.73 [0.89, 2.30]、0.37 [0.02, 0.66]、-3.94 [-4.71, -3.10]。FEP+ は 1.08、0.59、-0.16。
- 5 ns の計算 3 回を平均する Felis の論文の定義で: オフセット補正後の RMSE 0.88 (Felis 0.82) と 1.73 (1.16)、
  Kendall τ 0.43 (0.68) と 0.37 (0.65)、オフセット 1.04 (0.04) と 3.94 (2.74)。
- TYK2 の 16 リガンド中 14、A2A の 17 化合物中 16 が、実験値より強く結合する側に出ています。
- NOT RELIABLE は 1 つ: A2A の 4m で、3 回の計算のうち 1 回の complex leg で 2 つの lambda window の overlap が 0.019
  でした。すべてのリガンドに、独立サンプルが 50 未満の lambda window をもつ leg があります。
- 1 つのリガンドの 3 回の計算の標準偏差は TYK2 で 0.26 から 2.23 kcal/mol (中央値 0.83)、A2A で 0.39 から 1.35
  (中央値 0.85) です。1 回の計算だけでは、オフセット補正後の RMSE は 1.00 から 1.43 (TYK2)、1.65 から 2.12 (A2A) で、
  3 回の平均では 0.88 と 1.73 です。

## 計算したもの

cuFEP バージョン 0.1、コミット `8465a80`。そのコミットから作った Docker イメージで、8 GPU の 1 台のマシンで、計算
バックエンドは NVIDIA の OpenMM 用 cuPotential プラグインです (198 の leg すべてがこれで動きました)。各セットはその
例題の設定
([examples/kinase_tyk2/config.yaml](https://github.com/ytworks/cuFEP/blob/main/examples/kinase_tyk2/config.yaml)、
[examples/membrane_a2a/config.yaml](https://github.com/ytworks/cuFEP/blob/main/examples/membrane_a2a/config.yaml))
と、リガンドごとに 3 回の計算 (2026 年 12 月 5 日からの cuFEP の既定) で流しました。コミット 773cb0f のコードで
読むと、各計算の記録された設定はそのコミットがそのセットに書き出す設定と同じです。すべての設定とその根拠は
[docs/configuration.md](https://github.com/ytworks/cuFEP/blob/main/docs/configuration.md)、方法は
[docs/protocol.md](https://github.com/ytworks/cuFEP/blob/main/docs/protocol.md) にあります。

| 設定 | 値 |
|---|---|
| 方法 | 二重脱結合 (double decoupling) による絶対結合自由エネルギー。Boresch 拘束のアンカー原子は、複合体の拘束なし MD のタンパク質-リガンド相互作用から選ぶ (`restraints.selection: interactions`: 入力ポーズからの 3 ns の MD 4 本、各後半 2 ns を解析、800 フレーム) |
| 力場 | ff14SB (タンパク質)、TIP3P (水)、OpenFF 2.2.1 と AM1-BCC 電荷 (リガンド)、Lipid21 POPC (A2A の二重膜) |
| 条件 | 298.15 K、1 bar、イオン強度 0.15 M。時間刻み 4 fs、水素質量再配分 (3 amu) |
| アルケミカル計算の前 | complex leg は 0.25 ns NVT、0.5 ns NPT、5 ns の MD。solvent leg は 0.1、0.2、0.5 ns。A2A: 二重膜の平衡化 10 ns |
| lambda window | adaptive lambda scheduling (Midgley et al. 2025)。complex leg: 30 window (restrain 6、discharge 11、vanish 15) から始め、隣り合う 2 つの window だけの overlap が 0.30 以下のところに window を足す。solvent leg: 5 と 9 window から、stage の overlap 行列で閾値 0.18。window は 5 ps の walk から始める |
| サンプリング | Hamiltonian replica exchange、1 iteration 2.5 ps。REST2 はリガンドと 0.4 nm 以内の残基、scale 1.5 |
| lambda window ごと | 平衡化 1 ns と production 5 ns (cuFEP の既定は 10 ns。例題とベンチマークは 5 ns) |
| 計算 | リガンドごとに独立な計算 3 回。それぞれに前平衡化・拘束・lambda window がある。リガンドの結合自由エネルギーはその平均、不確かさはその標準偏差 |
| 解析 | MBAR から長距離分散補正を引いたもの。計算 1 回の標準誤差は時間ブロックから (解析的な値を下回らない)。解析のバージョン 10 |

## 参照データ

セットは Schrödinger の公開結合自由エネルギーベンチマーク (Ross et al. 2023、MIT ライセンス) のもので、cuFEP は
その入力ファイルを変更せずに使います
([benchmarks/README.md](https://github.com/ytworks/cuFEP/blob/main/benchmarks/README.md))。

| セット | 標的 | リガンド | 実験値の範囲 (kcal/mol) | セットの出典 |
|---|---|---|---|---|
| `tyk2` (`jacs_set/tyk2`) | TYK2 キナーゼ (PDB 4GIH)、水中 | 16 | -11.70 to -7.42 (4.28) | doi:10.1021/ja512751q |
| `a2a` (`gpcrs/a2a_hip278`) | アデノシン A2A 受容体 (PDB 5OLZ)、POPC 二重膜中 | 17 化合物 | -12.07 to -8.89 (3.19) | doi:10.1021/acs.jcim.0c00449 |

- 実験値: セットに付いている各リガンドの実験の結合自由エネルギー (SDF の `r_exp_dg`。FEP+ の結果ファイルの
  `Exp. dG` と同じ)。
- FEP+: セットとともに公開された FEP+ の結果ファイルの `Pred. dG` (`tyk2_out.csv`、A2A は
  `a2a_hip278_sbpkacorr_out.csv`)。摂動マップ上の相対計算から得られ、公開セットの実験値の平均に全体としてずらして
  あります。公開されたまま使い、このページのために FEP+ を計算してはいません。
- リガンドの状態: TYK2 は化合物ごとに中性のレコードが 1 つです。A2A の元データは 17 化合物に 29 レコード (回転異性体、
  鏡像異性体、脱プロトン化体) をもちます。cuFEP 0.1 は中性リガンドだけを扱い、FEP+ の結果ファイルが報告している
  レコードを使います。これはすべての化合物で中性です
  ([benchmarks/a2a/ligands.csv](https://github.com/ytworks/cuFEP/blob/main/benchmarks/a2a/ligands.csv))。

## 比較の読み方

- cuFEP は絶対結合自由エネルギーを計算し、FEP+ の値は実験値の平均にずらした相対値です。そのため cuFEP の生の平均符号
  誤差、RMSE、MUE は全値に共通のずれを含み、FEP+ のものはずらしによってそれが除かれています。この 3 行は同じもの
  どうしの比較ではありません。同じものどうしで比べる行は、各手法の平均誤差を除いた RMSE、ペアワイズ ddG RMSE、
  Kendall τ、Spearman ρ、Pearson r、Pearson R² です。
- 括弧内はリガンドについての 95 % ブートストラップ区間 (2000 回の再標本化) です。16 と 17 リガンドでは幅が広く
  なります。
- リガンドの値は 3 回の計算の平均で、図の誤差棒はその標準偏差です。ここでは計算を 1 から 3 と番号付けます。計算の
  ファイルでは 0 から番号が付いています (`repeat_0` ...)。
- 文献の 2 つのチェックをすべての leg に行います。NOT RELIABLE: 隣り合う lambda window の overlap が 0.03 未満
  (Klimovich et al. 2015)。few independent samples: ある lambda window が MBAR に与える無相関サンプルが 50 未満
  (Mey et al. 2020)。結果のあるリガンドはすべて統計に入れ、NOT RELIABLE のものも含みます。図では白抜きの丸で描き、
  2 つ目の表でそれ以外のリガンドと分けて比べます。

## TYK2

16 リガンド中 16 に、3 回ずつの計算から結合自由エネルギーがあります。NOT RELIABLE の結果はありません。計算ごとの
隣り合う lambda window の最小 overlap は 0.100 から 0.164 です。すべてのリガンドに、独立サンプルが 50 未満の lambda
window をもつ leg があります。adaptive lambda scheduling の後、complex leg は 32 から 36 window、solvent leg は 16 から
19 window でした。48 の拘束はすべて、リガンドと VAL 981 の主鎖の水素結合から選ばれ、その水素結合は解析した 800
フレーム中 734 から 783 フレームにありました。

![TYK2: 計算値と実験値](images/abfe_tyk2_scatter.png)

![TYK2: 各リガンドと符号付き誤差](images/abfe_tyk2_ligands.png)

16 リガンドすべての統計量 (kcal/mol、括弧内は 95 % ブートストラップ区間):

<!-- table: abfe_tyk2_statistics -->

| 統計量 | cuFEP | FEP+ |
|---|---|---|
| 平均符号誤差 (kcal/mol) | -1.04 [-1.46, -0.60] | 0.00 [-0.23, 0.23] |
| RMSE、生 (kcal/mol) | 1.36 [0.97, 1.70] | 0.47 [0.29, 0.65] |
| MUE、生 (kcal/mol) | 1.17 [0.83, 1.51] | 0.37 [0.24, 0.53] |
| 平均誤差を除いた RMSE (kcal/mol) | 0.88 [0.55, 1.12] | 0.47 [0.28, 0.63] |
| ペアワイズ ddG RMSE (kcal/mol) | 1.28 [0.81, 1.64] | 0.69 [0.41, 0.92] |
| Kendall τ | 0.43 [0.07, 0.76] | 0.81 [0.61, 0.96] |
| Spearman ρ | 0.62 [0.18, 0.88] | 0.93 [0.75, 0.99] |
| Pearson r | 0.74 [0.44, 0.92] | 0.93 [0.85, 0.98] |
| Pearson R² | 0.55 [0.20, 0.85] | 0.86 [0.73, 0.96] |

<!-- /table -->

各リガンドの 3 回の計算、その平均と標準偏差 (kcal/mol):

<!-- table: abfe_tyk2_ligands -->

| リガンド | 実験値 | 計算 1 | 計算 2 | 計算 3 | 平均 | SD | 平均 − 実験値 | FEP+ | FEP+ − 実験値 |
|---|---|---|---|---|---|---|---|---|---|
| jmc_23 | -11.70 | -12.14 | -12.80 | -11.23 | -12.06 | 0.79 | -0.36 | -11.27 | +0.43 |
| ejm_46 | -11.31 | -11.76 | -10.24 | -13.04 | -11.68 | 1.40 | -0.37 | -10.82 | +0.49 |
| jmc_27 | -11.28 | -11.25 | -11.12 | -13.66 | -12.01 | 1.43 | -0.73 | -11.10 | +0.18 |
| jmc_28 | -10.98 | -11.60 | -8.21 | -12.41 | -10.74 | 2.23 | +0.24 | -10.34 | +0.64 |
| jmc_30 | -10.94 | -12.61 | -11.68 | -12.37 | -12.22 | 0.48 | -1.28 | -11.13 | -0.19 |
| ejm_54 | -10.53 | -12.85 | -11.00 | -14.18 | -12.67 | 1.60 | -2.14 | -10.38 | +0.15 |
| ejm_42 | -9.78 | -9.62 | -8.30 | -8.99 | -8.97 | 0.66 | +0.81 | -9.95 | -0.17 |
| ejm_47 | -9.70 | -10.25 | -11.04 | -9.61 | -10.30 | 0.71 | -0.60 | -9.94 | -0.24 |
| ejm_45 | -9.56 | -11.59 | -10.75 | -10.61 | -10.98 | 0.53 | -1.42 | -9.66 | -0.10 |
| ejm_31 | -9.54 | -10.31 | -9.65 | -9.92 | -9.96 | 0.33 | -0.42 | -9.91 | -0.37 |
| ejm_55 | -9.21 | -9.37 | -12.22 | -10.81 | -10.80 | 1.43 | -1.59 | -10.34 | -1.13 |
| ejm_48 | -9.00 | -10.85 | -9.60 | -12.36 | -10.94 | 1.38 | -1.94 | -8.86 | +0.14 |
| ejm_50 | -8.98 | -11.99 | -11.23 | -11.83 | -11.68 | 0.40 | -2.70 | -9.40 | -0.42 |
| ejm_43 | -8.26 | -9.56 | -9.69 | -9.18 | -9.48 | 0.26 | -1.22 | -8.30 | -0.04 |
| ejm_49 | -7.75 | -10.03 | -9.68 | -8.37 | -9.36 | 0.87 | -1.61 | -8.05 | -0.30 |
| ejm_44 | -7.42 | -10.25 | -9.25 | -6.59 | -8.70 | 1.89 | -1.28 | -6.48 | +0.94 |

<!-- /table -->

adaptive scheduling の後の各計算の lambda window 数、3 回を通じた隣り合う window の最小 overlap、拘束を選んだ相互作用、
チェックのフラグ:

<!-- table: abfe_tyk2_checks -->

| リガンド | 窓 complex | 窓 solvent | 最小 overlap | 拘束 (相互作用) | フラグ |
|---|---|---|---|---|---|
| jmc_23 | 35, 34, 34 | 19, 18, 17 | 0.142 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, solvent leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3 |
| ejm_46 | 33, 36, 33 | 17, 18, 17 | 0.131 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3, solvent leg of calculation 3 |
| jmc_27 | 33, 32, 34 | 18, 17, 19 | 0.150 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, solvent leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3 |
| jmc_28 | 35, 35, 36 | 17, 17, 18 | 0.138 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, solvent leg of calculation 1, complex leg of calculation 2, solvent leg of calculation 2, solvent leg of calculation 3 |
| jmc_30 | 36, 34, 35 | 18, 18, 18 | 0.100 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3, solvent leg of calculation 3 |
| ejm_54 | 33, 35, 35 | 17, 18, 17 | 0.144 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 2, complex leg of calculation 3, solvent leg of calculation 3 |
| ejm_42 | 34, 32, 34 | 18, 16, 17 | 0.142 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, solvent leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3, solvent leg of calculation 3 |
| ejm_47 | 34, 35, 33 | 18, 17, 19 | 0.150 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, solvent leg of calculation 1, complex leg of calculation 2, solvent leg of calculation 2, complex leg of calculation 3 |
| ejm_45 | 34, 34, 35 | 18, 18, 18 | 0.130 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, solvent leg of calculation 1, solvent leg of calculation 2, solvent leg of calculation 3 |
| ejm_31 | 33, 35, 34 | 18, 17, 18 | 0.149 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, solvent leg of calculation 2, complex leg of calculation 3 |
| ejm_55 | 33, 33, 33 | 18, 17, 19 | 0.140 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, solvent leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3, solvent leg of calculation 3 |
| ejm_48 | 36, 34, 35 | 18, 17, 18 | 0.147 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, solvent leg of calculation 2 |
| ejm_50 | 34, 33, 34 | 18, 18, 19 | 0.146 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, complex leg of calculation 3 |
| ejm_43 | 34, 34, 35 | 18, 19, 18 | 0.128 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3 |
| ejm_49 | 34, 34, 36 | 17, 17, 17 | 0.158 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, solvent leg of calculation 2, complex leg of calculation 3 |
| ejm_44 | 35, 35, 35 | 17, 18, 18 | 0.147 | VAL981 HBAcceptor x3 | few independent samples: complex leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3 |

<!-- /table -->

数値が示すこと (判定はしません):

- 16 リガンド中 14 が実験値より強く結合する側に出ています。平均符号誤差は -1.04 kcal/mol です。
- ずれが大きいのは ejm_50 (-2.70)、ejm_54 (-2.14)、ejm_48 (-1.94)、ejm_49 (-1.61)、ejm_55 (-1.59) です。
- 3 回の計算の差が大きいのは jmc_28 (標準偏差 2.23)、ejm_44 (1.89)、ejm_54 (1.60) です。
- 例題のリガンド ejm_31 は -9.96 kcal/mol でした (計算 -10.31、-9.65、-9.92。実験値 -9.54)。

## A2A

17 化合物中 17 に、3 回ずつの計算から結合自由エネルギーがあります。NOT RELIABLE は 1 つ: 4m で、3 回目の計算の
complex leg の restrain stage の lambda window 0 と 1 (lambda 0 と 0.2) の overlap が、全 iteration で 0.019、推定に
使ったサンプルで 0.029 でした。他の 50 回の計算の最小 overlap は 0.049 (4m の 2 回目の計算の complex leg) から 0.175 です。すべての化合物に、独立サンプルが
50 未満の lambda window をもつ complex leg があります。adaptive lambda scheduling の後、complex leg は 30 から 34
window、solvent leg は 16 から 20 window でした。51 の拘束のうち 30 は ASN 253 との水素結合、13 は PHE 168 との
スタッキング、8 は GLU 169 との水素結合から選ばれ、それらは解析した 800 フレーム中 736 から 798 フレームにありました。
10 化合物では 3 回の計算が複数の相互作用を選びました。

![A2A: 計算値と実験値](images/abfe_a2a_scatter.png)

![A2A: 各化合物と符号付き誤差](images/abfe_a2a_ligands.png)

17 化合物すべての統計量 (kcal/mol、括弧内は 95 % ブートストラップ区間):

<!-- table: abfe_a2a_statistics -->

| 統計量 | cuFEP | FEP+ |
|---|---|---|
| 平均符号誤差 (kcal/mol) | -3.94 [-4.71, -3.10] | -0.16 [-0.68, 0.36] |
| RMSE、生 (kcal/mol) | 4.30 [3.61, 4.94] | 1.09 [0.68, 1.43] |
| MUE、生 (kcal/mol) | 3.96 [3.16, 4.71] | 0.84 [0.53, 1.18] |
| 平均誤差を除いた RMSE (kcal/mol) | 1.73 [0.89, 2.30] | 1.08 [0.58, 1.40] |
| ペアワイズ ddG RMSE (kcal/mol) | 2.53 [1.29, 3.35] | 1.58 [0.85, 2.05] |
| Kendall τ | 0.37 [0.02, 0.66] | 0.59 [0.28, 0.86] |
| Spearman ρ | 0.53 [0.05, 0.82] | 0.73 [0.35, 0.95] |
| Pearson r | 0.52 [0.02, 0.83] | 0.71 [0.28, 0.90] |
| Pearson R² | 0.27 [0.00, 0.68] | 0.50 [0.08, 0.81] |

<!-- /table -->

NOT RELIABLE の化合物とそれ以外を分けて (kcal/mol):

<!-- table: abfe_a2a_breakdown -->

| 統計量 | cuFEP、NOT RELIABLE (1) | FEP+、同じリガンド | cuFEP、それ以外 (16) | FEP+、同じリガンド |
|---|---|---|---|---|
| 平均符号誤差 (kcal/mol) | -7.36 | -1.16 | -3.72 | -0.09 |
| RMSE、生 (kcal/mol) | 7.36 | 1.16 | 4.03 | 1.09 |
| MUE、生 (kcal/mol) | 7.36 | 1.16 | 3.75 | 0.82 |
| 平均誤差を除いた RMSE (kcal/mol) | N/A | N/A | 1.55 | 1.08 |

<!-- /table -->

各化合物の 3 回の計算、その平均と標準偏差 (kcal/mol):

<!-- table: abfe_a2a_ligands -->

| リガンド | 実験値 | 計算 1 | 計算 2 | 計算 3 | 平均 | SD | 平均 − 実験値 | FEP+ | FEP+ − 実験値 |
|---|---|---|---|---|---|---|---|---|---|
| 4e | -12.07 | -15.49 | -16.07 | -16.63 | -16.06 | 0.57 | -3.99 | -11.01 | +1.06 |
| 4n | -11.55 | -15.81 | -15.47 | -16.41 | -15.89 | 0.48 | -4.34 | -13.93 | -2.38 |
| 4k | -11.54 | -16.09 | -16.86 | -15.17 | -16.04 | 0.85 | -4.49 | -12.00 | -0.46 |
| 4r | -11.46 | -15.81 | -15.33 | -14.58 | -15.24 | 0.62 | -3.78 | -12.31 | -0.85 |
| 4c | -11.46 | -13.80 | -14.80 | -16.47 | -15.02 | 1.35 | -3.56 | -12.09 | -0.63 |
| 4f | -11.45 | -15.93 | -17.18 | -17.92 | -17.01 | 1.00 | -5.56 | -11.72 | -0.27 |
| 4l | -11.38 | -15.33 | -15.09 | -15.91 | -15.45 | 0.42 | -4.07 | -11.32 | +0.06 |
| 4o | -11.36 | -12.44 | -12.63 | -10.81 | -11.96 | 1.00 | -0.61 | -9.44 | +1.92 |
| 4g | -11.06 | -14.66 | -16.05 | -16.37 | -15.69 | 0.91 | -4.63 | -11.83 | -0.77 |
| 4j | -10.89 | -15.71 | -16.34 | -14.57 | -15.54 | 0.90 | -4.66 | -11.54 | -0.65 |
| 4h | -10.65 | -13.93 | -14.02 | -16.07 | -14.67 | 1.21 | -4.02 | -11.13 | -0.48 |
| 4m (NOT RELIABLE) | -10.55 | -17.47 | -17.88 | -18.38 | -17.91 | 0.46 | -7.36 | -11.71 | -1.16 |
| 4d | -10.51 | -12.32 | -13.17 | -12.89 | -12.79 | 0.44 | -2.29 | -9.98 | +0.53 |
| 4i | -10.31 | -14.97 | -15.64 | -17.01 | -15.87 | 1.04 | -5.56 | -10.97 | -0.66 |
| 4b | -9.96 | -12.22 | -13.22 | -14.35 | -13.26 | 1.07 | -3.30 | -10.06 | -0.10 |
| 4a | -9.41 | -8.76 | -9.71 | -9.13 | -9.20 | 0.48 | +0.21 | -7.15 | +2.26 |
| 4q | -8.89 | -14.12 | -13.89 | -13.36 | -13.79 | 0.39 | -4.90 | -8.96 | -0.07 |

<!-- /table -->

各計算の lambda window 数、最小 overlap、拘束、フラグ:

<!-- table: abfe_a2a_checks -->

| リガンド | 窓 complex | 窓 solvent | 最小 overlap | 拘束 (相互作用) | フラグ |
|---|---|---|---|---|---|
| 4e | 30, 30, 30 | 18, 19, 18 | 0.163 | PHE168 FaceToFace x2, GLU169 HBDonor | few independent samples: complex leg of calculation 1, complex leg of calculation 2 |
| 4n | 31, 31, 31 | 17, 20, 18 | 0.147 | ASN253 HBDonor x3 | few independent samples: complex leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3 |
| 4k | 32, 30, 32 | 16, 18, 18 | 0.148 | ASN253 HBDonor x2, GLU169 HBDonor | few independent samples: complex leg of calculation 2, complex leg of calculation 3 |
| 4r | 32, 32, 31 | 17, 18, 17 | 0.144 | GLU169 HBDonor x2, ASN253 HBDonor | few independent samples: complex leg of calculation 2, complex leg of calculation 3 |
| 4c | 31, 31, 30 | 18, 18, 18 | 0.141 | ASN253 HBDonor x2, GLU169 HBDonor | few independent samples: complex leg of calculation 1, complex leg of calculation 2 |
| 4f | 30, 31, 30 | 20, 17, 18 | 0.150 | ASN253 HBDonor x2, PHE168 FaceToFace | few independent samples: complex leg of calculation 1, complex leg of calculation 3 |
| 4l | 31, 31, 32 | 19, 17, 18 | 0.130 | ASN253 HBDonor x2, GLU169 HBDonor | few independent samples: complex leg of calculation 3 |
| 4o | 32, 31, 30 | 17, 17, 16 | 0.138 | PHE168 FaceToFace x3 | few independent samples: complex leg of calculation 2, complex leg of calculation 3 |
| 4g | 31, 31, 32 | 19, 17, 19 | 0.143 | ASN253 HBDonor x3 | few independent samples: complex leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3 |
| 4j | 30, 31, 33 | 19, 18, 18 | 0.087 | PHE168 FaceToFace x2, ASN253 HBDonor | few independent samples: complex leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3 |
| 4h | 30, 30, 31 | 17, 17, 20 | 0.128 | ASN253 HBDonor x2, GLU169 HBDonor | few independent samples: complex leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3 |
| 4m | 31, 32, 31 | 17, 18, 17 | 0.019 | GLU169 HBDonor, PHE168 FaceToFace, ASN253 HBDonor | NOT RELIABLE (overlap): complex leg of calculation 3; few independent samples: complex leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3; complex leg of calculation 3, lambda windows 0 and 1 (restrain stage, lambda 0 and 0.2): 0.019 among all iterations, 0.029 among the samples of the estimate |
| 4d | 30, 30, 30 | 20, 19, 20 | 0.142 | ASN253 HBDonor x3 | few independent samples: complex leg of calculation 2, complex leg of calculation 3 |
| 4i | 31, 34, 30 | 19, 16, 17 | 0.121 | PHE168 FaceToFace x3 | few independent samples: complex leg of calculation 1, complex leg of calculation 2, complex leg of calculation 3 |
| 4b | 30, 31, 30 | 18, 16, 18 | 0.140 | ASN253 HBDonor x3 | few independent samples: complex leg of calculation 2 |
| 4a | 30, 30, 30 | 18, 17, 19 | 0.143 | ASN253 HBDonor x3 | few independent samples: complex leg of calculation 1, complex leg of calculation 2 |
| 4q | 31, 32, 31 | 16, 17, 19 | 0.123 | PHE168 FaceToFace, ASN253 HBDonor x2 | few independent samples: complex leg of calculation 3 |

<!-- /table -->

数値が示すこと (判定はしません):

- 17 化合物中 16 が実験値より強く結合する側に出ています。平均符号誤差は -3.94 kcal/mol、4m を除くと -3.72 です。
  Felis の論文もこの標的で同じ向きに 2.74 のオフセットを報告しています。
- ずれが大きいのは 4m (-7.36、NOT RELIABLE)、4f (-5.56)、4i (-5.56)、4q (-4.90)、4j (-4.66) です。実験値に最も近いのは
  4a (+0.21) と 4o (-0.61) です。
- 3 回の計算の差が大きいのは 4c (標準偏差 1.35)、4h (1.21)、4b (1.07) です。
- 例題のリガンド 4e は -16.06 kcal/mol でした (計算 -15.49、-16.07、-16.63。実験値 -12.07)。

## Felis との比較

Felis (ByteDance Seed) は OpenMM で絶対結合自由エネルギーを計算し、同じ公開セットでベンチマークされています
(Ding et al.、arXiv:2603.22274、2026 年 11 月 9 日の version 3)。リガンドごとの値は公開されていないので、標的ごとに、
その論文が定義する統計量で比べます: R² (Pearson)、Spearman ρ、Kendall τ、オフセット b = <実験値 − 予測値>、b だけ
ずらした予測値の RMSE と MAE、実験値の差が 2 kcal/mol を超える組のうち順序が正しい組の割合。cuFEP と FEP+ の行は
その定義でここで計算しました。公開された FEP+ の予測値に当てはめると、両標的で論文の FEP+ の行と一致します。Felis の
行は論文から写しました。Felis と同じく、cuFEP の主な行は 5 ns の計算 3 回の平均です。計算 1 回ずつの行は、1 回の
計算で得られる幅を示します。

| | cuFEP (このページ) | Felis (論文) |
|---|---|---|
| リガンドあたりの計算 | 3 回の計算の平均 | 3 回の計算の平均 |
| lambda 状態、complex / solvent | adaptive: TYK2 32-36 / 16-19、A2A 30-34 / 16-20 | 中性リガンドで 80 / 24 (荷電リガンドで 96 / 32) |
| Boresch 拘束 | 複合体の拘束なし MD 3 ns × 4 本のタンパク質-リガンド相互作用からアンカー原子を選ぶ (Felis の論文の 2.1 節の規則) | 複合体の拘束なし MD 3 ns × 4 本のタンパク質-リガンド相互作用からアンカー原子を選ぶ |
| 状態あたりのサンプリング | 平衡化 1 ns の後に 5 ns | 5 ns (またはその最初の 3 ns)、捨てる部分なし |
| 拡張サンプリング | Hamiltonian replica exchange、ポケットに REST2 | Hamiltonian replica exchange、リガンド近傍の水に RelocationMC |
| リガンドの力場 | OpenFF 2.2.1、AM1-BCC | ByteFF25、AM1-BCC (または ABCG2) |
| 推定法 | MBAR | 隣り合う状態間の BAR |
| リガンドの状態 | 化合物ごとに 1 レコード。A2A は FEP+ の結果ファイルが報告する中性レコード (29 レコード中 17) | ベンチマークの全レコード (別のポーズとプロトン化状態、857 エントリに 998 配置) を、対称性と pKa/互変異性の補正で化合物ごとにまとめる |
| 結晶水 | 入力にあるもの。ここで使った TYK2 と A2A のタンパク質ファイルにはない | ベンチマークのリポジトリにあるまま保持 |
| A2A の環境 | cuFEP が作った POPC 二重膜中の受容体 | 論文に記述なし |

TYK2:

<!-- table: abfe_tyk2_felis -->

| 手法 | リガンド | R² | Spearman ρ | Kendall τ | オフセット b | 補正後 RMSE | 補正後 MAE | 順序正解率 |
|---|---|---|---|---|---|---|---|---|
| cuFEP、3 回の計算の平均 (5 ns × 3 回) | 16 | 0.55 | 0.62 | 0.43 | 1.04 | 0.88 | 0.73 | 0.94 |
| cuFEP、計算 1 のみ (5 ns × 1 回) | 16 | 0.41 | 0.60 | 0.38 | 1.26 | 1.00 | 0.90 | 0.88 |
| cuFEP、計算 2 のみ (5 ns × 1 回) | 16 | 0.12 | 0.30 | 0.23 | 0.66 | 1.43 | 1.11 | 0.74 |
| cuFEP、計算 3 のみ (5 ns × 1 回) | 16 | 0.57 | 0.68 | 0.47 | 1.20 | 1.35 | 1.10 | 0.94 |
| FEP+、公開予測値からここで計算 | 16 | 0.86 | 0.93 | 0.81 | 0.00 | 0.47 | 0.37 | 1.00 |
| Felis、5 ns × 3 回、ByteFF25 AM1-BCC |  | 0.69 | 0.82 | 0.68 | 0.04 | 0.82 | 0.56 | 0.97 |
| Felis、3 ns × 3 回、ByteFF25 AM1-BCC |  | 0.64 | 0.83 | 0.67 | 0.23 | 0.89 | 0.64 | 0.97 |
| Felis、5 ns × 3 回、ByteFF25 ABCG2 |  | 0.39 | 0.66 | 0.48 | 0.09 | 1.06 | 0.76 | 0.91 |
| FEP+ (論文の表の値) |  | 0.86 | 0.93 | 0.81 | 0.00 | 0.47 | 0.37 | 1.00 |

<!-- /table -->

A2A:

<!-- table: abfe_a2a_felis -->

| 手法 | リガンド | R² | Spearman ρ | Kendall τ | オフセット b | 補正後 RMSE | 補正後 MAE | 順序正解率 |
|---|---|---|---|---|---|---|---|---|
| cuFEP、3 回の計算の平均 (5 ns × 3 回) | 17 | 0.27 | 0.53 | 0.37 | 3.94 | 1.73 | 1.21 | 0.94 |
| cuFEP、計算 1 のみ (5 ns × 1 回) | 17 | 0.28 | 0.56 | 0.40 | 3.55 | 1.72 | 1.33 | 0.88 |
| cuFEP、計算 2 のみ (5 ns × 1 回) | 17 | 0.29 | 0.46 | 0.32 | 4.05 | 1.65 | 1.27 | 0.94 |
| cuFEP、計算 3 のみ (5 ns × 1 回) | 17 | 0.20 | 0.41 | 0.29 | 4.21 | 2.12 | 1.56 | 0.94 |
| FEP+、公開予測値からここで計算 | 17 | 0.50 | 0.73 | 0.59 | 0.16 | 1.08 | 0.79 | 1.00 |
| Felis、5 ns × 3 回、ByteFF25 AM1-BCC |  | 0.55 | 0.81 | 0.65 | 2.74 | 1.16 | 0.88 | 1.00 |
| Felis、3 ns × 3 回、ByteFF25 AM1-BCC |  | 0.53 | 0.75 | 0.57 | 2.98 | 1.20 | 0.92 | 1.00 |
| Felis、5 ns × 3 回、ByteFF25 ABCG2 |  | 0.57 | 0.87 | 0.72 | 2.04 | 1.07 | 0.75 | 0.94 |
| FEP+ (論文の表の値) |  | 0.50 | 0.73 | 0.59 | 0.16 | 1.08 | 0.79 | 1.00 |

<!-- /table -->

## 前の記録との比較

この前の記録は、コミット `e77a6c5` でのリガンドごとに 1 回の計算でした (2026 年 11 月 22 日。ファイルは
[コミット 773cb0f の benchmarks/results](https://github.com/ytworks/cuFEP/tree/773cb0f/benchmarks/results) にあります)。
記録された設定の違いは、計算の回数 (1 回、今は 3 回) と、その後に加わった設定 (当時の動作を保つ既定値) です。
コードにはサンプリングを変える違いが 1 つあります: pull request #9 から、leg の window はワーカーの数によらず walk から
始まります。e77a6c5 ではワーカーが 1 つの leg は各 window を 1 つ前の window の終わりから始めていました。Felis の論文の
定義で (kcal/mol):

TYK2:

<!-- table: abfe_tyk2_previous -->

| 手法 | リガンド | R² | Spearman ρ | Kendall τ | オフセット b | 補正後 RMSE | 補正後 MAE | 順序正解率 |
|---|---|---|---|---|---|---|---|---|
| この記録 (8465a80、3 回の計算の平均) | 16 | 0.55 | 0.62 | 0.43 | 1.04 | 0.88 | 0.73 | 0.94 |
| 前の記録 (e77a6c5、1 回の計算) | 16 | 0.35 | 0.65 | 0.47 | 1.20 | 1.25 | 0.94 | 0.91 |

<!-- /table -->

A2A:

<!-- table: abfe_a2a_previous -->

| 手法 | リガンド | R² | Spearman ρ | Kendall τ | オフセット b | 補正後 RMSE | 補正後 MAE | 順序正解率 |
|---|---|---|---|---|---|---|---|---|
| この記録 (8465a80、3 回の計算の平均) | 17 | 0.27 | 0.53 | 0.37 | 3.94 | 1.73 | 1.21 | 0.94 |
| 前の記録 (e77a6c5、1 回の計算) | 17 | 0.19 | 0.43 | 0.34 | 4.14 | 2.68 | 2.16 | 0.81 |

<!-- /table -->

2 つの計算は一度に複数の点 (計算の回数、window の始め方、1 回の計算のばらつき) で違うので、その差だけからどれか 1 つの
効果はわかりません。

## この結果が言っていないこと

- リガンドごとに 3 回の計算: 同じセットをもう一度流せば、上に示した計算のばらつきの範囲で別の平均になります。GPU
  上の MD はビット単位では再現しません。
- 2 標的、33 リガンド: 区間は広く、A2A の実験値の幅が狭いため順位相関の余地は小さくなります。
- FEP+ の値は別の力場とプロトコル、相対計算から得られたものです。2 つの手法の差には力場、サンプリング、プロトコルが
  混ざっています。
- 荷電リガンド、補因子、他の標的については何も言いません。実行時間は示しません
  ([docs/LICENSING.md](https://github.com/ytworks/cuFEP/blob/main/docs/LICENSING.md))。

## 結果の再現

`docker/Dockerfile` から作ったイメージで、マシンのすべての GPU を使って (リガンドごとに 3 回の計算が既定です):

```bash
cufep benchmark run tyk2 --tier full -o runs/benchmark_tyk2_full
cufep benchmark run a2a --tier full -o runs/benchmark_a2a_full
cufep benchmark report tyk2 runs/benchmark_tyk2_full
cufep benchmark report a2a runs/benchmark_a2a_full
```

`cufep benchmark run` はリガンドごとに設定ファイルを書き、それを順に流します。1 つを流している間に次のリガンドを
準備します。止めたセットは同じコマンドでもう一度続きから流れます。レポートは `benchmark_report.md`、
`benchmark_report.csv`、`benchmark_report.png`、`benchmark_report_ligands.png` を計算のディレクトリに書きます。記録した
ものは [benchmarks/results](https://github.com/ytworks/cuFEP/tree/main/benchmarks/results) にあります。このページの表は
それらのファイルから
[spikes/wiki_tables.py](https://github.com/ytworks/cuFEP/blob/main/spikes/wiki_tables.py) で作りました。

## 出典

- Ross et al., "The maximal and current accuracy of rigorous protein-ligand binding free energy calculations",
  Commun. Chem. 2023, 6, 222。ベンチマーク: https://github.com/schrodinger/public_binding_free_energy_benchmark
  (MIT ライセンス)。
- ベンチマークが示す 2 つのセットの出典: doi:10.1021/ja512751q (TYK2)、doi:10.1021/acs.jcim.0c00449 (A2A)。
- Klimovich, Shirts and Mobley, "Guidelines for the analysis of free energy calculations", J. Comput. Aided Mol. Des.
  2015, 29, 397。
- Mey et al., "Best Practices for Alchemical Free Energy Calculations", Living J. Comput. Mol. Sci. 2020, 2, 18378。
- Ding, Liu, Wang, Xia, Wang and Yan, "Development and large-scale benchmarks of a protein-ligand absolute binding
  free energy toolkit", arXiv:2603.22274 (version 3, 2026 年 11 月 9 日); https://github.com/ByteDance-Seed/felis。
- Midgley, Bariami, Habgood and Mackey, "Adaptive Lambda Scheduling: A Method for Computational Efficiency in Free
  Energy Perturbation Simulations", J. Chem. Inf. Model. 2025, 65, 512。
