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
試行開始時に速度を反転する。Water-Swap は採択時に再度反転して箱も更新し、GCNCMC は伝播後の速度を使う。
領域を越えたかは終点で判定する。各フェーズの最初の試行は通常 MD 200 歩後。
平衡化では Swap は 1.6 ps、GC は 3.2 ps ごと、本計算では両方式とも 25.6 ps ごとに試行する。
GC の局所球と全箱の選択比は平衡化 50/50、本計算 20/80。

- 球の中心は両端に共通のリガンド重原子。Swap の半径は体積比の立方根に比例させる。
- 200 ps 拘束 NPT ではタンパク質とリガンドの重原子を拘束する。GC では平均格子の各軸を
  0.996 倍して共通セルにする。5段階で最小化し、速度を再生成する。ゴースト水は重複なく選ぶ。
- 瞬時 GCMC と GCNCMC の RBFE 校正値は 0.15 M で使用する。異なる条件では化学ポテンシャルと
  標準体積を明示する。ABFE の条件は従来どおり。
- 旧方式の選択フラグ、任意の切替刻み、タンパク質中心の指定は廃止した。2 fs に低下した場合は
  水の切替を始める前に停止する。試料またはチェックポイントがあり窓開始ファイルがない場合は再開を拒否する。

## BAR の評価回数と補完

[LambdaOpt](https://github.com/deGrootLab/GrandFEP/blob/5e94f82/grandfep/mdrun/lambda_opt.py)
に従い各反復で全水有効の NPT と隣接交換を行う。既定では各窓 1 ns、交換間隔 0.8 ps。
各窓の自己エネルギーから平衡化終了を検出し、相関を考慮して間引く。交換前の U/kT から
隣接 BAR 標準誤差を計算する。最大値と平均値の比が 1.4 を超えれば窓を動かす。
次の反復に引き継ぐのは交換後の配置であり、全窓で新しい試料を採る。上限は既定で5回。
5回目の更新先を再評価しない。最終 λ と最後に測った λ は [履歴](rbfe-windows.md)で区別する。

公開実装の文字列丸めと2桁の窓番号の解釈に依存せず、float64 と全ペアの重なりを直接使う。
欠損誤差は「誤差×重なり」の中央値を当該重なりで割って補う。
残る欠損には最大値の 1.3 倍、全欠損なら 1 kcal/mol を用いる。
`adaptive.legs: solvent` は窓配置とその履歴を引き継ぎ、両脚で独自に開始構造を準備する。

## 撤去した処理と旧結果

RBFE の両端 LJ 事後再重み付け、収集設定、対応する出力、旧試験ドライバー、
脚のコピーと自動選抜、Docker イメージへの試験コードの同梱を削除した。
`analysis.lrc` は RBFE では `none` のみ。古いハイブリッド試料に `lrc_s6` があっても
解析記録がなければ `none` として扱う。既存の ABFE 解析、末端反転、ダミー二面角は維持した。
固定マップの HSP90 Kung と BRD4 ASH106、辺の並列実行はベンチマーク・実行管理機能として維持する。

[旧 Stage 1a](plans/2026-12-30-rbfe-grandfep-water-bar5.md) は `ad9b6c4` の条件で実施した。
その結果を現行版の実測値として扱わない。[今回の計画](plans/2026-12-30-rbfe-grandfep-revision.md)
は実装と回帰検証まで。実験値との比較、再試験の条件と各段階の判断は別途オーナーが決める。

## 検証範囲

- 公式 Docker 内の合成系で `d2fe912` と同じ入力を使い、ABFE・RBFE 双方の複合体と溶媒で
  System XML、初期窓、λ状態とパラメータを比較した。解析設定、記録、`ANALYSIS_VERSION`（10）、
  `analysis_golden.json` を含む30項目が一致した。
- 設定例を再読込し、水法2種、λ経路2種、REST2 ラダー3種、窓配置2種の24通りで
  保存と復元の一致を確認した。HSP90 Kung と BRD4 ASH106 の各1辺は `cufep rbfe plan` で
  マッピングと BAR の表示まで確認した。
- 理想系では Water-Swap の二項分布、GCNCMC のポアソン分布に対する遷移比を検査した。
  通常の積分器で切替を完走させ、変動セルの体積比と採択後の速度を照合する試験も含む。
  これらは受理則と実装の回帰検査であり、実標的の結合自由エネルギーの精度は評価していない。
