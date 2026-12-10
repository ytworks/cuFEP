# cuFEP の精度: TYK2 と A2A

[English](https://github.com/ytworks/cuFEP/wiki/Accuracy)

このページは、プロジェクトの 2 つのベンチマークセット、TYK2 (水中のキナーゼ、16 リガンド) と A2A (脂質二重膜中の
GPCR、17 化合物) で、cuFEP の結合自由エネルギーを実験値と比べます。cuFEP の 2 つのプロトコル、絶対計算 (ABFE、
`cufep run`) と edge のネットワークによる相対計算 (RBFE、`cufep rbfe`) の両方です。同じセットについて公開されている
FEP+ と OpenFE の予測値、別の ABFE 手法 Felis の公開統計量を並べます。各プロトコルの詳細はそれぞれのページにあります。

- [絶対結合自由エネルギー (ABFE)](https://github.com/ytworks/cuFEP/wiki/Accuracy-ABFE-ja)
- [相対結合自由エネルギー (RBFE)](https://github.com/ytworks/cuFEP/wiki/Accuracy-RBFE-ja)

数値はすべて、cuFEP の既定の設定で各フルセットを流した最新の計算から取り、リポジトリの
[benchmarks/results](https://github.com/ytworks/cuFEP/tree/main/benchmarks/results) に記録してあります。計算の後で
除外・再計算・調整したものはありません。解析のチェックを通らなかった結果も他と同じく比較し、印を付けます。ページは
数値を示し、判定はしません。

- [要約](#要約)
- [実行したもの](#実行したもの)
- [比較の読み方](#比較の読み方)
- [この結果が言っていないこと](#この結果が言っていないこと)
- [出典](#出典)

## 要約

各手法をセットの全化合物で実験値と比べます。各手法はそれらの化合物で中心化してあります (平均を実験値の平均に合わせ、
全化合物に共通のずれを数えない)。括弧内は化合物についての 95 % ブートストラップ区間です。Felis の論文は区間を
示していません。

<!-- table: overview -->

| セット | 手法 | 化合物 | 中心化後の RMSE (kcal/mol) | Kendall τ | Pearson R² |
|---|---|---|---|---|---|
| TYK2 | cuFEP、絶対 (5 ns の計算 3 回の平均) | 16 | 0.88 [0.55, 1.12] | 0.43 [0.07, 0.76] | 0.55 [0.20, 0.85] |
| TYK2 | cuFEP、相対 (edge ごとに 5 ns の計算 1 回) | 16 | 0.59 [0.41, 0.70] | 0.68 [0.42, 0.89] | 0.80 [0.60, 0.92] |
| TYK2 | FEP+ (公開値、相対) | 16 | 0.47 [0.28, 0.63] | 0.81 [0.61, 0.96] | 0.86 [0.73, 0.96] |
| TYK2 | OpenFE 1.0.1 (公開値、相対、5 ns × 3 回) | 16 | 0.59 [0.38, 0.72] | 0.68 [0.43, 0.88] | 0.80 [0.65, 0.93] |
| TYK2 | Felis (論文、絶対、5 ns の計算 3 回) |  | 0.82 | 0.68 | 0.69 |
| A2A | cuFEP、絶対 (5 ns の計算 3 回の平均) | 17 | 1.73 [0.89, 2.30] | 0.37 [0.02, 0.66] | 0.27 [0.00, 0.68] |
| A2A | cuFEP、相対 (edge ごとに 5 ns の計算 1 回) | 17 | 1.58 [0.77, 2.03] | 0.62 [0.36, 0.84] | 0.53 [0.09, 0.83] |
| A2A | FEP+ (公開値、相対) | 17 | 1.08 [0.58, 1.40] | 0.59 [0.28, 0.86] | 0.50 [0.08, 0.81] |
| A2A | Felis (論文、絶対、5 ns の計算 3 回) |  | 1.16 | 0.65 | 0.55 |

<!-- /table -->

![各手法と実験値: 中心化後の RMSE と Kendall τ](images/overview_statistics.png)

絶対計算をする 2 つの手法には、全化合物に共通のずれ (オフセット) b = 平均 (実験値 − 予測値) もあります。上の中心化は
これを除いています (FEP+ と OpenFE は相対計算なので、そのずれは基準の取り方で決まります)。

<!-- table: offset -->

| セット | 手法 | オフセット b (kcal/mol) |
|---|---|---|
| TYK2 | cuFEP、絶対 (5 ns の計算 3 回の平均) | 1.04 |
| TYK2 | Felis (論文、絶対、5 ns の計算 3 回) | 0.04 |
| A2A | cuFEP、絶対 (5 ns の計算 3 回の平均) | 3.94 |
| A2A | Felis (論文、絶対、5 ns の計算 3 回) | 2.74 |

<!-- /table -->

同じ化合物での cuFEP の 2 つのプロトコル (それぞれのセットの化合物で中心化):

![絶対計算と相対計算による同じ化合物の dG](images/overview_abfe_rbfe.png)

数値が示すこと (判定はしません):

- TYK2: cuFEP の相対計算は中心化後の RMSE 0.59 kcal/mol、Kendall τ 0.68 で、同じネットワークでの OpenFE の値
  (0.59、0.68) と同じです。FEP+ は 0.47 と 0.81。絶対計算は 0.88 と 0.43 で、Felis の論文は同じ長さの絶対計算に
  0.82 と 0.68 を示しています。
- A2A: 相対計算は 1.58 と 0.62、FEP+ は 1.08 と 0.59。絶対計算は 1.73 と 0.37、Felis は 1.16 と 0.65。
- cuFEP の絶対計算は実験値より強く結合する側に、TYK2 で平均 1.04 kcal/mol (16 リガンド中 14)、A2A で 3.94
  (17 中 16) ずれています。Felis のオフセットは同じ向きに 0.04 と 2.74 です。
- 中心化の後、ある化合物の絶対計算の dG から相対計算の dG を引いた差は、TYK2 で RMS 0.92 kcal/mol (最大 ejm_54、-1.96)、A2A で
  1.12 (最大 4m、-2.59。4 つの計算全体で唯一の NOT RELIABLE の結果) です。
- 1 つのリガンドの独立な絶対計算 3 回の標準偏差は、中央値で TYK2 0.83 kcal/mol (0.26 から 2.23)、A2A 0.85 (0.39
  から 1.35) です。不確かさの詳細は [ABFE のページ](https://github.com/ytworks/cuFEP/wiki/Accuracy-ABFE-ja) にあります。

## 実行したもの

cuFEP バージョン 0.1。それぞれのコミットから作った Docker イメージで、8 GPU の 1 台のマシンで、計算バックエンドは
NVIDIA の OpenMM 用 cuPotential プラグインです。各セットはその例題の設定 (lambda window あたり 5 ns の
production、A2A は POPC 二重膜中の受容体) で、他の設定は cuFEP の既定値で流しました。コミット 773cb0f のコードで
読むと、各計算の記録された設定は、そのコミットがそのセットに書き出す設定と同じです。力場: ff14SB (タンパク質)、
TIP3P (水)、OpenFF 2.2.1 と AM1-BCC 電荷 (リガンド)、Lipid21 POPC (二重膜)。

| セット | プロトコル | コミット | 終了 | 計算 | 結果 | stock OpenMM の leg |
|---|---|---|---|---|---|---|
| TYK2 | 絶対 | 8465a80 | 2026-12-03 | リガンドごとに 3 回 | 16 リガンド中 16 | なし |
| A2A | 絶対 | 8465a80 | 2026-12-04 | リガンドごとに 3 回 | 17 化合物中 17 | なし |
| TYK2 | 相対 | 172ef9f | 2026-12-09 | edge ごとに 1 回 | 22 edge 中 22、16 化合物 | 5 edge の両 leg |
| A2A | 相対 | 773cb0f | 2026-12-10 | edge ごとに 1 回 | 21 edge 中 21、17 化合物 | 1 edge の両 leg |

- 絶対計算: リガンドごとに独立な計算 3 回 (cuFEP の既定、`sampling.repeats: 3`)。リガンドの値はその平均です。
  相対計算: edge ごとに 1 回 (相対計算の既定)。`cufep rbfe` がそのセットに立てる LOMAP ネットワーク上で計算します
  (TYK2: OpenFE ベンチマークの 22 edge)。
- コミット 172ef9f は、リガンドの力場を測った pull request (#31) の先頭です。この計算はその対照群 (既定の OpenFF
  2.2.1) で、その pull request が残したこの計算のコードは main のコードです。
- stock OpenMM: これらの edge のハイブリッドには、プラグインの積分器が拘束できない水素があるため、両 leg を stock
  OpenMM で計算しました (ABFE と RBFE のページに edge 名があります)。

## 比較の読み方

- 中心化: 絶対計算は各化合物にそれぞれの自由エネルギーを与え、全化合物に共通のずれを含みます。相対計算は差を与え、
  その dG の定数は基準から決まります (cuFEP: その計算の化合物の実験値の平均。公開された FEP+ と OpenFE の値: それぞれの
  セットの平均)。比べる化合物で各手法を中心化すると、RMSE が同じものどうしの比較になります。Kendall τ と R² は
  中心化によりません。中心化後の RMSE は、絶対計算のレポートの「平均誤差を除いた RMSE」、Felis の論文の
  「オフセット補正後の RMSE」と同じものです。
- FEP+: ベンチマークとともに公開された予測値 (Ross et al. 2023)。OpenFE: OpenFE ベンチマークの公開結果
  (Baumann et al. 2026、IndustryBenchmarks2024、OpenFE 1.0.1、edge ごとに 3 回)、TYK2 のみ。Felis: その論文の
  標的ごとの統計量 (Ding et al.、arXiv:2603.22274 v3。ByteFF25 と AM1-BCC 電荷、5 ns の計算 3 回の平均)。リガンドごとの
  値は公開されていません。いずれもこのページのために計算してはいません。
- 誤差棒: 絶対計算はリガンドの 3 回の計算の標準偏差、相対計算はネットワークによる推定の標準誤差です。括弧内の区間は
  化合物についての 95 % ブートストラップ区間で、16 と 17 化合物では幅が広くなります。
- 解析のチェックは文献のもので、すべての leg に行います。NOT RELIABLE: 隣り合う lambda window の overlap が 0.03 未満
  (Klimovich et al. 2015)。few independent samples: ある window が MBAR に与える無相関サンプルが 50 未満
  (Mey et al. 2020)。

## この結果が言っていないこと

- 2 標的、33 化合物です。区間は広く、A2A の実験値の幅が狭い (3.19 kcal/mol) ため、順位相関の余地は小さくなります。
- 相対計算は edge ごとに 1 回です。もう一度流せば別の数値になります。同じ設定での同じ edge の 2 回の相対計算は 0.04 から 0.60
  kcal/mol 違ったことがあります (`docs/plans/2026-11-28-rbfe-accuracy.md`)。
- 公開された手法は、力場・プロトコル・サンプリングが cuFEP と違います。手法の間の差にはそのすべてが混ざっています。
- GPU 上の MD はビット単位では再現しません。荷電リガンド、補因子、他の標的については何も言いません。実行時間は
  示しません ([docs/LICENSING.md](https://github.com/ytworks/cuFEP/blob/main/docs/LICENSING.md))。

## 出典

- Ross et al., "The maximal and current accuracy of rigorous protein-ligand binding free energy calculations",
  Commun. Chem. 2023, 6, 222。ベンチマーク: https://github.com/schrodinger/public_binding_free_energy_benchmark
  (MIT ライセンス)。
- Baumann et al. 2026、OpenFE の産業ベンチマーク (IndustryBenchmarks2024、v1.0.0):
  https://github.com/OpenFreeEnergy/IndustryBenchmarks2024。
- Ding, Liu, Wang, Xia, Wang and Yan, "Development and large-scale benchmarks of a protein-ligand absolute binding
  free energy toolkit", arXiv:2603.22274 (version 3, 2026 年 11 月 9 日); https://github.com/ByteDance-Seed/felis。
- Klimovich, Shirts and Mobley, "Guidelines for the analysis of free energy calculations", J. Comput. Aided Mol.
  Des. 2015, 29, 397。
- Mey et al., "Best Practices for Alchemical Free Energy Calculations", Living J. Comput. Mol. Sci. 2020, 2, 18378。
