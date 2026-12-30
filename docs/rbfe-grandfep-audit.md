# PR #102　GrandFEP との比較と確認方法

[確定した変更範囲](https://github.com/ytworks/cuFEP/pull/102#issuecomment-8215859773)を
[Hui & de Groot (2026)](https://doi.org/10.1021/acs.jctc.6c00593) と
[GrandFEP 公開版 5e94f82](https://github.com/deGrootLab/GrandFEP/tree/5e94f82e10c657dbeccace07fe3febd077828524)
に照らして整理した。コードの参照先は `src/cufep/` 以下。各設定の入力例は
[RBFE 設定一覧](rbfe.md#all-settings-and-their-defaults)にある。

## 既定値と選択肢

通常の複合体は瞬時 GCMC の固定セル、溶媒は NPT。複合体で GCMC を無効にし、
Water-Swap も指定しなければ通常の NPT になる。水法、窓配置、λ経路、REST2 ラダーは個別に指定できる。

| 項目 | cuFEP の既定値 | 選択した場合の処理 | 実装 |
|---|---|---|---|
| λ経路 | OpenFE の2段階 | `grandfep` で A の電荷消去、LJ の切替、B の電荷生成を順に各 1/3 で実施。共通部は全区間で補間 | [rbfe/states.py](../src/cufep/rbfe/states.py) |
| REST2 | λ位置に従う `lambda_linear` | `index_square_h` と `index_linear_h` は窓番号から相互作用の倍率を決める。窓追加時には全窓を再構成 | [alchemy/schedule.py](../src/cufep/alchemy/schedule.py) |
| Water-Swap | 無効 | 複合体の水数を固定し、切替中も NPT。通常と膜のバロスタットに対応 | [sampling/water_swap.py](../src/cufep/sampling/water_swap.py) |
| GCNCMC | 無効 | 全水を有効にして窓別に拘束 NPT。圧縮後の共通セルを固定し、局所球と全箱で挿入・削除 | [rbfe/water_start.py](../src/cufep/rbfe/water_start.py)、[sampling/gcncmc.py](../src/cufep/sampling/gcncmc.py) |
| BAR 配置 | overlap 法 | 窓数を保ち、隣接 BAR 標準誤差に応じて連続 λ を再配置 | [rbfe/bar_sampling.py](../src/cufep/rbfe/bar_sampling.py)、[alchemy/bar_placement.py](../src/cufep/alchemy/bar_placement.py) |
| 境界二面角 | 無効 | 加熱原子数 n、逆温度倍率 s に対し proper を s^(n/4) 倍する。タンパク質境界を含む全領域で使用可能。improper は加熱しない | [rbfe/hybrid.py](../src/cufep/rbfe/hybrid.py) |
| リガンド LJ 分散補正 | 無効 | `alchemy.ligand_lj_lrc` が計算中に作用。NPT は体積依存の積分、固定セルでは有効な水数を反映した解析式 | [rbfe/dispersion.py](../src/cufep/rbfe/dispersion.py) |
| 全窓軌跡 | 無効 | 分子単位で周期箱に戻して保存。DCD に実 MD 刻みと歩数間隔、JSONL に状態、項別 λ、倍率、ゴースト水を記録 | [sampling/trajectory.py](../src/cufep/sampling/trajectory.py) |

## 水移動の参照先と差異

[水法の設定、受理式、原典へのリンク](rbfe-water.md)を参照。切替の長さと越境判定は公開コードに合わせた。
両方式とも 80 摂動、端点を除く 79 点で各 40 歩、4 fs、合計 12.64 ps。
[積分器の変更](https://github.com/ytworks/cuFEP/pull/102#issuecomment-8219427595)により、
窓別拘束 NPT、通常の MD、切替のすべてで LFMiddle を使う。
[試行用 Context の変更](https://github.com/ytworks/cuFEP/pull/102#issuecomment-8225344882)により、
cuPotential 使用時も水の切替は同じ GPU・同じ精度の stock OpenMM CUDA で行う。
拘束 NPT、通常 MD、両端での物理系のエネルギー評価には引き続き cuPotential を使う。
Water-Swap の切替では溶液で等方圧、膜で半等方圧を保ち、GCNCMC ではセルを固定する。
切替条件に `protocol: lfmiddle-blocks-v2` と `trial_backend: openmm` を記録し、
旧版の水法とは別に集計する。

試行開始時は水の並べ替え前の力で速度を半歩進め、座標と時刻をそろえて反転する。
摂動 1～79 の各点で、新しい試行系の力で半歩戻して 40 歩伝播する。
同じ点で伝播後の力を使って半歩進め、速度と座標の時刻を合わせて次の摂動に移る。
採択時は Water-Swap のみ再反転して箱も更新し、GCNCMC は水の有効・無効を更新する。
どちらも更新後の物理系の力で速度を半歩戻す。各変換後に速度拘束を適用する。
棄却時には試行前の座標、速度、箱、水の状態を維持する。
領域を越えたかは終点で判定する。各フェーズの最初の試行は通常 MD 200 歩後。
平衡化では Swap は 1.6 ps、GC は 3.2 ps ごと、本計算では両方式とも 25.6 ps ごとに試行する。
GC の局所球と全箱の選択比は平衡化 50/50、本計算 20/80。

- 球の中心は両端に共通のリガンド重原子。Swap の半径は体積比の立方根に比例させる。
- 200 ps 拘束 NPT では重心運動を除去せず、タンパク質とリガンドの重原子を拘束する。GC では平均格子の各軸を
  0.996 倍して共通セルにする。5段階で最小化し、速度を再生成する。ゴースト水は重複なく選ぶ。
- 瞬時 GCMC と GCNCMC の RBFE 校正値は 0.15 M で使用する。異なる条件では化学ポテンシャルと
  標準体積を明示する。ABFE の条件は従来どおり。
- 旧方式の選択フラグ、任意の切替刻み、タンパク質中心の指定は廃止した。2 fs に低下した場合は
  水の切替を始める前に停止する。試料またはチェックポイントがあり窓開始ファイルがない場合は再開を拒否する。
- 開始記録の `grandfep_npt` は `integrator: lfmiddle` とバックエンドを記録する。積分器が未記録の
  開始構造や BAOAB の開始構造は引き継がない。旧版の完走結果は解析できる。
- ABFE・RBFE 共通の前平衡化は昇温 5,000 歩から選択したバックエンドで行う。初期 MD の
  バックエンドの記録がない旧版の `equil.npz` がある場合、cuPotential での計算には別の
  `output.dir` を指定する。`--reschedule` では前平衡化を更新できない。

## BAR の評価回数と補完

[LambdaOpt](https://github.com/deGrootLab/GrandFEP/blob/5e94f82/grandfep/mdrun/lambda_opt.py)
に従い各反復で全水有効の NPT と隣接交換を行う。既定では各窓 1 ns、交換間隔 0.8 ps。
BAR 初期窓と本計算用の窓を最小化から始める場合、stock OpenMM での最小化は MD 0 歩とし、
各窓の 10 ps 緩和はその脚のバックエンドで行う。GC の共通セルへの 5 段階の最小化も MD 0 歩。
各窓の自己エネルギーから平衡化終了を検出し、相関を考慮して間引く。交換前の U/kT から
隣接 BAR 標準誤差を計算する。最大値と平均値の比が 1.4 を超えれば窓を動かす。
次の反復に引き継ぐのは交換後の配置であり、全窓で新しい試料を採る。上限は既定で5回。
5回目の更新先を再評価しない。最終 λ と最後に測った λ は [履歴](rbfe-windows.md)で区別する。

公開実装の文字列丸めと2桁の窓番号の解釈に依存せず、float64 と全ペアの重なりを直接使う。
正かつ有限の誤差と重なりがそろうペアだけで「誤差×重なり」の中央値を計算し、
当該重なりで割って欠損誤差を補う。
残る欠損には最大値の 1.3 倍、全欠損なら 1 kcal/mol を用いる。
`adaptive.legs: solvent` は窓配置とその履歴を引き継ぎ、両脚で独自に開始構造を準備する。

## 既存機能で維持した差異

- [GrandFEP](https://github.com/deGrootLab/GrandFEP/blob/5e94f82/grandfep/relative.py#L4507-L4572)
  は片方のリガンドだけに存在する improper も加熱する。cuFEP は全 improper を加熱の対象外とする。
- [TerminalFlipMC](https://github.com/deGrootLab/GrandFEP/blob/5e94f82/grandfep/sampler/base.py#L2175)
  は手動指定の回転と速度の再生成に対応する。cuFEP は末端芳香環を自動選択し半回転する。
- [scale_dihe](https://github.com/deGrootLab/GrandFEP/blob/5e94f82/Script/hybrid.py#L106)
  は周期数でダミー二面角を区別し、周期数2と improper を残す。cuFEP は従来のダミー結合項の分離を維持する。

## 撤去した処理と旧結果

RBFE の両端 LJ 事後再重み付け、収集設定、対応する出力、旧試験ドライバー、
脚のコピーと自動選抜、Docker イメージへの試験コードの同梱を削除した。
`analysis.lrc` は RBFE では `none` のみ。古いハイブリッド試料に `lrc_s6` があっても
解析記録がなければ `none` として扱う。既存の ABFE 解析、末端反転、ダミー二面角は維持した。
固定マップの HSP90 Kung と BRD4 ASH106、辺の並列実行はベンチマーク・実行管理機能として維持する。

[旧 Stage 1a](plans/2026-12-30-rbfe-grandfep-water-bar5.md) は `ad9b6c4` の条件で実施した。
その結果を現行版の実測値として扱わない。[前回の計画](plans/2026-12-30-rbfe-grandfep-revision.md)
と今回の再レビューは実装と回帰検証まで。実験値との比較、再試験の条件と各段階の判断は別途オーナーが決める。

## PR #102 の再レビュー時点の記録（`4042734`）

[指摘23項目と対応表](plans/2026-12-30-rbfe-review-8217466921.md)を参照。
Water-Swap の試行系に元の分散補正設定を引き継ぎ、終点で物理系との差を補正した。
等方圧と膜の圧力制御、直接 API の両端の仕事、越境棄却後の復元を検査した。
BAR の全水 NPT での GPU 障害記録を一時領域から分離し、再開時にも刻みと交換間隔を検査する。
当時の BAOAB と旧 LFMiddle は同じ 3,160 歩でも開始記録と完走結果を区別した。

**P0-2 の定常性の懸念は未解決。** オーナーの決定で公開コードの2回反転を維持した。
以下は [BAOAB 版の理想系での試験](https://github.com/ytworks/cuFEP/blob/4042734/tests/unit/test_grandfep_switching.py)で、通常 MD と切替を交互に行い、
各試行後の球内水分子数を測った。OpenMM Reference、固定セル（一辺 2 nm）、300 K、半径 0.75 nm、
4 fs、固定乱数種。各方式96試行を8試行ずつ12組に分け、組平均から標準誤差を算出した。

| 方式 | 初期水数 | 通常 MD の間隔 | 球内水分子数の理論平均 | 観測平均 ± 標準誤差 | 採択 |
|---|---|---|---:|---:|---:|
| Water-Swap | 4 | 400 歩 | 0.8836 | 0.8542 ± 0.0882 | 6/96 |
| GCNCMC | 1 有効、7 ゴースト | 800 歩 | 0.2209 | 0.1250 ± 0.0435 | 38/96 |

このとき GCNCMC の観測平均は理論平均を約2.2標準誤差下回った。

## LFMiddle の理想系

[同じ条件での試験](../tests/unit/test_grandfep_switching.py)を OpenMM Reference で実行した。
試行の両端だけで変換した版（`6221ef9`）と、全 79 ブロックの前後で変換した版を分けて示す。

| 速度変換 | 方式 | 球内水分子数の理論平均 | 観測平均 ± 標準誤差 | 採択 |
|---|---|---:|---:|---:|
| 両端のみ | Water-Swap | 0.8836 | 0.9479 ± 0.1114 | 19/96 |
| 両端のみ | GCNCMC | 0.2209 | 0.1771 ± 0.0498 | 41/96 |
| 各ブロック | Water-Swap | 0.8836 | 0.8750 ± 0.0829 | 8/96 |
| 各ブロック | GCNCMC | 0.2209 | 0.1146 ± 0.0447 | 35/96 |

各ブロックで変換した GCNCMC の観測平均は理論平均を約 2.4 標準誤差下回った。
いずれも単一の短い系列であり、定常性や詳細釣り合いは実証できない。
特に Water-Swap の2回反転に関する P0-2 の懸念は引き続き未解決。

## 検証範囲

- [摩擦ゼロでの往復試験](../tests/conftest.py)では、換算質量 3 Da の結合の平衡距離を切り替えた。
  `6221ef9` で往復位置誤差は約 0.0121 nm、往復仕事の和は約 −7.05 kJ/mol だった。
  各ブロックの前後で速度を変換すると、OpenMM Reference で 6.66×10⁻¹⁵ nm と 2.86×10⁻¹² kJ/mol、
  cuPotential で 2.34×10⁻¹³ nm と 0 kJ/mol になった。これは `lfmiddle-blocks-v1` で
  切替にも本計算と同じバックエンドを使ったときの測定値である。
- [BAR](../tests/unit/test_grandfep_bar.py) の補完を、重なりが 0 または非有限の例と、
  補完の根拠になるペアがない例で検証した。GPU 障害を模した[再開試験](../tests/unit/test_bar_method.py)では、
  4 fs から 2 fs への降格が次のプロセスに引き継がれた。3 fs で 25 歩の交換間隔が 2 fs で
  37.5 歩になる例は書き込み前に拒否した。
- [境界二面角と計算中 LRC の併用](../tests/conftest.py)では、加熱原子数が1～4のタンパク質
  proper と improper を含む系を用いた。ゴースト水の有無を変え、各状態を設定した参照系に対して
  CPU と cuPotential でエネルギーと力を照合した。
- 公式 Docker 内の合成系で `d2fe912` と同じ入力を使い、ABFE・RBFE 双方の複合体と溶媒で
  System XML、初期窓、λ状態とパラメータを比較した。解析設定、記録、`ANALYSIS_VERSION`（10）、
  `analysis_golden.json` を含む30項目が一致した。この照合では Context を作成せず、MD は実行しない。
  前平衡化のバックエンド、生成される軌道、実標的の推定値の一致は検査範囲に含まれない。
- HSP90 Kung と BRD4 ASH106 に対し、水法2種、λ経路2種、REST2 ラダー3種、窓配置2種の
  各24通り、計48通りで設定の保存と復元の一致を確認した。両標的の各1辺で水法を切り替え、
  `cufep rbfe plan` でマッピングと BAR の表示を4通り確認した。12窓、最大5反復、各窓1 ns、
  交換間隔0.8 ps。計算用の出力ディレクトリは作成されなかった。
- 理想系では Water-Swap の二項分布、GCNCMC のポアソン分布に対する遷移比を検査した。
  通常の積分器で切替を完走させ、変動セルの体積比と採択後の速度を照合する試験も含む。
  これらは受理則と実装の回帰検査であり、実標的の結合自由エネルギーの精度は評価していない。
