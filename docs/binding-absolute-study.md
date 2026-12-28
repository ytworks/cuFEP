# ABFE の既定値を選ぶための比較

**通常の 1 分子の結果は 3 反復の平均 ΔG。** その生の値を実験と比較する。
最初に TYK2 の全 16 分子で窓の選び方だけを変え、改善を再確認する候補を 1 つに絞る。
水の扱い、REST2、拘束選択、補因子の電荷はそれぞれ別の仮説として扱う。条件の作成だけで MD は開始しない。
本計算の保留中は既定値を維持する。

## 先に決める比較単位と費用

| 系列 | 分子数 | 公開比較 5 ns × 3 | 通常 10 ns × 3 の片群 | 通常の対照＋候補 |
|---|---:|---:|---:|---:|
| `tyk2` | 16 | 18.480 µs | 36.960 µs | 73.920 µs |
| `a2a` 膜中 | 17 | 19.635 µs | 39.270 µs | 78.540 µs |
| `thrombin_abfep_holo` 荷電 | 11 | 12.705 µs | 25.410 µs | 50.820 µs |
| 全系列 | 44 | 50.820 µs | 101.640 µs | 203.280 µs |

時間は積算した初期窓の本計算部分。各反復で複合体 64 窓、溶媒 13 窓。
各段階の境界を一度だけ数える。適応配置での追加窓、窓を決める前計算、平衡化、
拘束選択の MD、非平衡切替、失敗分は別に集計する。溶媒の転用による短縮は見込まない。
本計算を短縮する場合の精度はここでは評価しない。

1. **公開比較**は系列の登録条件をそのまま使う。holo は OpenMM、鎖 I を保持。
   TYK2 と A2A の既存の 5 ns 結果は履歴として扱う。公開の相対計算に由来する値と
   holo の絶対計算に由来する値は分ける。5 ns の成績を通常設定の判定に流用しない。
2. **探索**は TYK2、ブロック 0。現行 overlap、BAR、BAR 後の overlap、
   熱力学的長さの 4 方式を同じ基準で選抜する。対照の条件と seed が完全に同じなら
   計算は 1 回で良く、4 群で 147.840 µs。
   追加の調整は機序を確かめる必要がある項目に限り、全条件の直積は作らない。
3. **確認**は候補を固定し、ブロック 1 以降で TYK2、A2A、holo の順に全件を比較する。
   全系列を 5 対まで実施すると 1,016.400 µs、9 対なら 1,829.520 µs。結果を見て
   確認用の標的を減らさない。適用外の条件は下表で先に区別する。開始した系列は完走させ、
   判定に必要な費用が出せないときは次の比較を保留する。

通常条件は cuPotential 指定と通常の OpenMM フォールバック、4 fs、REST2 1.5、
相互作用を使う拘束選択 MD を共通にする。A2A は膜中。TYK2 と A2A は全分子が中性。
holo は全分子が +1 e で、対イオンを用い、REST2 は ligand、水移動は無効とする。
通常の自動設定でこの組が選ばれることも照合する。電荷を補償せずに計算した値や
入力を拒否した結果は精度の対照に使えない。

## 一つずつ変更するパラメータ

表中の名前は `--candidate` に渡す。各行の調整で用いた対照と現行既定が異なる場合は、
その差を機序の検討に使う。既定値の変更には、採用する組合せを現行既定と改めて比較する。

| 名前 | 対照と変更点 | 適用系列 |
|---|---|---|
| `bar`、`bar_then_overlap` | overlap から、各段階最大 2 回の BAR 単独またはその後に overlap | 3 系列 |
| `thermodynamic_length` | overlap から、同じ初期位置・窓数を使い 2 回の配置で熱力学的長さを均等化する方式へ | 3 系列 |
| `bar_iterations` | BAR 単独で最大 2 回から 1 回へ | 3 系列 |
| `bar_ratio_threshold`、`bar_damping` | BAR 単独の比の閾値 1.4 → 1.2、または減衰係数 0.8 → 0.5 | 3 系列 |
| `bar_max_shift`、`bar_max_relative_shift` | 同じ BAR で最大移動量 0.08 → 0.04、または近傍間隔に対する上限 0.8 → 0.4 | 3 系列 |
| `rest2_ligand`、`rest2_protein`、`rest2_sidechains` | pocket からリガンドのみ、タンパク質全体を追加、またはポケットの側鎖を追加 | TYK2、A2A |
| `rest2_atom`、`rest2_residue` | ligand を基準に下記の 1 原子またはその残基を追加 | TYK2、A2A |
| `gcmc`、`water_swap`、`gcncmc` | 追加の水移動なしから各方式へ。GCMC と GCNCMC は体積固定。Water-Swap は NPT | TYK2 |
| `gcncmc_matched` | 4 ps ごとに 1 試行ずつの GCMC と GCNCMC。通常の GCMC 群との比較も残す | TYK2 |
| `swap_center`、`swap_radius`、`swap_interval` | Water-Swap 自動中心を指定原子へ、半径 0.85 → 1.0 nm、または間隔 25.6 → 12.8 ps | TYK2 |
| `swap_stages`、`gcncmc_stages` | 各方式で 80 段階 × 40 ステップから 40 × 80 へ。合計 3,200 ステップを保つ | TYK2 |
| `swap_steps`、`gcncmc_steps` | 各方式で 80 × 40 から 80 × 20 へ。段階数を固定し、積分量を半減 | TYK2 |
| `cofactor_am1bcc` | 鎖 I の部分電荷のみ NAGL AM1-BCC から AmberTools AM1-BCC へ | holo |

原子は入力 PDB の N、O、S について、各ポーズの最近接リガンド重原子までの距離を求め、
その全ポーズでの最大値が最も小さいものを事前に固定した。TYK2 は `A:981:O`（0.311 nm）、
A2A は `A:253:OD1`（0.296 nm）。TYK2 の固定中心も同じ酸素を使う。
REST2 では実際に加温した原子、交換と往復、水移動では試行数、受理数、
切替中の積分量と結合部位の水占有率を確認する。手指定が必要な案は既定候補から外す。
Water-Swap の段階あたりの既定ステップ数は 4 fs で 40、2 fs で 80。
2 fs に回復した場合は通常計算の記録に残し、4 fs 同士の切替長の比較からは区別する。
同一刻みでの全件対が得られない場合は、段階数だけの影響は判定しない。
水に使える独立な第 2 の中性可溶性系列がないため、TYK2 の結果だけで一般化しない。

holo の鎖 I は [入力通りの 160 原子、−4 e](receptor-parameters.md#the-absolute-thrombin-input)。
両群とも 11 分子のリガンド電荷には AmberTools AM1-BCC を使う。鎖 I の AmberTools 計算は
未検証で、実行前に収束と全電荷を確認できた場合のみ比較する。鎖の除去、置換、末端処理は行わない。
鎖の電荷法を変えた群は公式の holo 公開比較の対象外。公開条件の検査は保ち、別の感度解析として
両群で鎖の電荷法以外の設定を照合し、`check_absolute_results` で全分子の両脚・反復を検査し、
各分子の 3 反復平均から RMSE と対応差を計算する。
3 系列にはリン酸化残基パラメータが適用される残基や、既知の係数で比較できる配位結合の
対照がない。そのような設定を有効にするだけでは精度の検証にならない。

## 拘束選択に使う MD と力定数

3 系列とも Boresch 拘束と `selection: interactions` を維持し、以下の各入力を一つずつ変更する。
優先する比較は現行の 4 本 × 3 ns に対する 2 本 × 3 ns と 4 本 × 2 ns。
後者は各軌道の先頭 1 ns を従来通り除くため、どちらも解析対象は計 4 ns となる。
この 2 案で、初速度の違う軌道本数と 1 本の持続時間が結果にどう影響するかを確認する。

| `--candidate` | 対照 → 候補 |
|---|---|
| `restraint_trajectories` | 軌道数 4 → 2 |
| `restraint_length_ns` | 各軌道 3 → 2 ns |
| `restraint_discard_ns` | 各軌道の冒頭で除く時間 1 → 0.5 ns |
| `restraint_frame_interval_ps` | フレーム間隔 10 → 20 ps |
| `restraint_min_frame_fraction` | 相互作用と角度判定に必要なフレーム比率 0.4 → 0.5 |
| `restraint_angle_range_deg` | 角度の範囲 45–135° → 50–130° |
| `restraint_stable_structure_fraction` | 二次構造の安定性の閾値 0.5 → 0.6 |
| `restraint_second_interaction_ratio` | 同一残基の第 2 相互作用の採用比 0.6 → 0.7 |
| `restraint_fallback_frame_fraction` | 相互作用で選べない場合の距離条件を満たすフレーム比率 0.15 → 0.2 |
| `restraint_fallback_cutoff_nm` | 同じ距離条件の上限 1.0 → 0.8 nm |
| `restraint_force_constants` | 固定値から各座標の揺らぎに基づく `auto` へ |
| `restraint_k_r_kcal_per_A2` | 距離のばね定数 10 → 12 kcal mol⁻¹ Å⁻² |
| `restraint_k_angle_kcal_per_rad2` | 角・二面角のばね定数 80 → 90 kcal mol⁻¹ rad⁻² |

全 44 分子・3 反復の片群で、拘束選択 MD は現行 1.584 µs、2 本なら 0.792 µs、
2 ns なら 1.056 µs。他の変更は 1.584 µs のまま。3 群の全件で共通の対照を 1 回だけ使えば、
初期窓の本計算 304.920 µs に拘束選択 3.432 µs が加わる。まず TYK2 のみで同じ比較を行うと、
本計算 110.880 µs に拘束選択 1.248 µs が加わる。短縮の利点はこの差と実際の追加窓・再試行を
合わせて評価する。精度、拘束失敗率、実行量を別々に記録する。

拘束の候補原子、実効ばね定数、参照距離と角度、ポーズの移動量、距離法への移行、
標準状態への解放補正を反復ごとに記録する。力定数を変える場合は、その群の値で幾何を
再検査し補正を計算する。直線に近い拘束の拒否条件は緩めない。距離法に移行しなかった分子は
全件の集計に含め、その閾値が実際に効いた分子数も別に示す。全件で選択結果が同じなら、
その系列から閾値の優劣を決めない。

## 選んだ 2 因子の組合せを確認する

単独で残った候補を同時に適用する必要がある場合に限り、組合せを 1 つ指定して新しい
ブロックで 4 群を作る。以下の順で `--candidate` と `--cross` を指定する。

| 第 1 因子 | 第 2 因子 | 系列 |
|---|---|---|
| 窓配置 | REST2 | TYK2、A2A |
| 水の扱い | 窓配置 | TYK2 |
| 拘束の表から 1 項目 | REST2 | TYK2、A2A |

窓配置は `bar`、`bar_then_overlap`、`thermodynamic_length`。水は `gcmc`、
`water_swap`、`gcncmc`。REST2 は `rest2_ligand`、`rest2_protein`、`rest2_sidechains`。
holo は荷電系のため、水移動と REST2 の範囲を固定する。

4 群は現行 `control`、第 1 因子のみ `candidate`、第 2 因子のみ `second`、両方 `combined`。
群ごとの生の ΔG RMSE について、`(combined − second) − (candidate − control)` で
第 2 因子による第 1 因子の効果の変化を調べる。同時適用を提案するには、
`combined − control` も別に判定し、品質・費用を確認する。4 群での初期窓の本計算は
TYK2 が 147.840 µs、A2A が 157.080 µs。1 群でも欠けたら交互作用は判定しない。

## 条件を生成して確認する

[Thrombin の取込手順](../benchmarks/THIRD_PARTY/thrombin.md)に従い、リポジトリ直下で実行する。
例は TYK2 の探索、A2A での確認用の仮の対、holo の公開比較。BAR の採用は未決定。

```bash
scripts/in_docker.sh python spikes/binding_absolute_plans.py runs/abfe/tyk2-bar-0 \
  --target tyk2 --candidate bar --block 0
scripts/in_docker.sh python spikes/binding_absolute_plans.py runs/abfe/a2a-bar-1 \
  --target a2a --candidate bar --block 1
scripts/in_docker.sh python spikes/binding_absolute_plans.py runs/abfe/tyk2-md-0 \
  --target tyk2 --candidate restraint_trajectories --block 0
scripts/in_docker.sh python spikes/binding_absolute_plans.py runs/abfe/tyk2-md-rest2-1 \
  --target tyk2 --candidate restraint_trajectories --cross rest2_sidechains --block 1
scripts/in_docker.sh python spikes/binding_absolute_plans.py runs/abfe/holo-5ns \
  --target thrombin_abfep_holo --publication
scripts/in_docker.sh cufep benchmark plan tyk2 --protocol abfe --tier full \
  --settings runs/abfe/tyk2-bar-0/candidate.yaml
```

新しいディレクトリを指定する。`control.yaml` と `candidate.yaml`、公開比較なら
`publication.yaml` は `benchmark plan` と `benchmark configs` の `--settings` 用。
2 因子では `second.yaml` と `combined.yaml` も同じ形式で作る。
`ligands.json` は全分子名、`matrix.csv` は条件ごとの seed、初期本計算量、拘束選択 MD の
積算 ns、設定の SHA-256。1 因子のブロック b では両群に
`100000000 × b + 10000000 × i + 200000 × j` を使う。
i は TYK2、A2A、holo の順に 5、6、7。探索の j は 0、確認の j は生成器の標的別の
比較順を 1 から数えた `contrast_id`。探索で共通の対照を再利用しても反復数は増えない。
2 因子は b = 1..9 で 4 群共通の `100000000 × b + 10000000 × i + 150000 × j` を使う。
i は TYK2 で 8、A2A で 9、j は標的別の 2 因子の組を 1 から数えた `contrast_id`。
異なる候補を同じ確認ブロックの結果で選び直さない。

1 ブロックで各分子の 3 反復を平均し、系列内の生の ΔG RMSE の差（候補 − 対照）を求める。
平均符号誤差、中心化 RMSE、順位、反復のばらつき、1 分子ずつ除いた感度、
完走率と品質警告も確認する。欠測、反復不足、未接続の窓があれば精度の判定を保留する。
採否と打ち切りは[全体計画](plans/2026-12-29-binding-defaults.md)に従う。
