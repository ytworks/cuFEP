# ABFE の精度改善(issue #26): 複合体脚の開始状態と、窓数を固定した λ の配置
Status: In progress
Refs: issue #26; this pull request; `docs/protocol.md` ("Steps of one leg", "Lambda windows"); `docs/configuration.md`; `docs/plans/2026-11-22-accuracy-causes-and-fixes.md`(E3 の対照); `docs/plans/2026-11-28-rbfe-accuracy.md`(検証の枠の前例)

## Context

- オーナーの依頼(2026-11-30): issue #26 を読んで、ABFE の精度の改善計画を立てる。issue は、標準結合自由エネルギーの誤差を
  1 予測の時間を増やさずに下げる仮説を、優先順に並べている。
- いまの複合体脚(main 8465a80、`restraints.selection: interactions`): 溶質を入力位置に保持した事前平衡化の終わり
  (`equil.npz`)から、拘束を選ぶための 4 本 × 3 ns の MD を始める。λ 窓の開始構造を作る walk も、同じ `equil.npz` から
  始める。4 本の MD が緩和した全系(ポケットの側鎖、水、リガンドのねじれ)は、終点が計算されるが保存されず、
  本計算に渡らない(保存するのは溶質のフレームだけ)。
- 以前の対照(計画 2026-11-22、E3): 消去側の 7 窓を、消去端で 50 ns 緩和した構造から始めると、ejm_49 の複合体脚が
  5.65 kcal/mol 動いた(10 ns でも 5.35)。4k では 0.47 ± 0.63。
- オーナーの決定(2026-11-30): 項目 1 の最初の検証は ejm_49、次に 4k。反復は対照と変更側で 3 回ずつ。GPU は 0〜5。
  未見の標的は、既定の候補になる変更が出たときに決める。ドラフト PR を最初に作り、こまめに push する。
- 用語: **対照** = その設定が off(いまの経路)。**変更側** = その設定だけ on。**消去端** = 複合体脚の最後の窓(リガンドの
  電荷も LJ も消え、Boresch 拘束だけが掛かった状態)。**消去側の窓** = 消去端に近い窓(項目 2 の線引きは下の表)。
  **軌跡 0** = 拘束を選ぶための 4 本の MD の 1 本目(番号は全リガンドで同じ規則。選び直さない)。

## Approach

issue の項目は、どれも設定として実装し、既定はオーナーが決めるまで変えない(既定 = いまの動作)。一因子ずつ、対照と比べる。

| 順 | issue の項目 | 扱い | 設定(既定 = いまの動作) |
|---|---|---|---|
| 0 | 検証の枠 | 与えた窓の開始構造を、予備計算の最初の反復と同じ MD(walk 5 ps と、窓ごとの 500 + 500 ps)で作る。relative の脚が持つ開始方法(`starts_as_a_precalculation`)を absolute の脚にも付ける | `lambda_schedule.start_configurations: walk \| precalculation` |
| 1 | 優先 1: 緩和した結合状態から始める | 4 本の MD の終点の全系(座標、速度、箱)を軌跡のファイルに保存し、複合体脚の窓を軌跡 0 の終点から始める。拘束の選定は変えない。System の既定の箱も変えない(System の checksum は対照と同じ)。開始状態の拘束エネルギーを数値で記録する。`restraints.selection` が `interactions` 以外、`membrane.complex_leg: water`(粒子構成が違う)、`sampling.gcmc`(箱が固定)、終点を持たない以前の軌跡ファイルは、何も書く前に断る | `lambda_schedule.start_from: pre_equilibration \| restraint_md` |
| 2 | 優先 2: 消去端からも緩和する | 消去側の窓(電荷が 0 で `lambda_sterics` が 0.25 以下。E3 の対照と同じ線引きで、出典はなく cuFEP 独自)が、予備計算の平衡化 500 ps を出し合い、その合計を消去端の MD に使う(ejm_49 は 7 窓で 3.5 ns、4k は 8 窓で 4 ns)。その終わりから 5 ps ずつ結合側へ戻り、各窓の開始にする。結合側の窓はいまのまま。脚の MD の増加は、戻りの walk(窓あたり 5 ps)だけ | `lambda_schedule.decoupled_end_start`(off) |
| 2' | 優先 2 の測定 | 全部の窓について、リガンドの場所の水と蛋白質原子の数、ポケットの Cα 間距離と χ1 を、反復ごとに記録する(いまは窓 0 の溶質だけ)。両方向から始めた窓の分布を比べる。(承認時の案は「全窓の溶質フレーム」。実装では worker が数値にして記録する形にした: 下の記録) | `sampling.record_every_window: false` |
| 3 | λ: 窓数を固定して間隔を動かす | 予備計算の 500 ps で熱力学長 √Var(∂u/∂λ) を測り、段階ごとの窓数と両端を固定したまま、隣どうしの長さが等しくなる位置へ内側の窓を置き直し、残りの 500 ps を新しい位置で行う。adaptive lambda scheduling とは別のモードにする。PR #16(規則のあとに窓を足す方式、不採用)とは別の対照で、そのブランチの長さの測定の関数だけを使う | `lambda_schedule.mode: thermodynamic_length` |
| 4 | 原子群ごとに LJ を消す経路 | 条件付き。2' の測定で「蛋白質の分布は両方向で一致し、水の数だけが開始方向に依存する」系が出たときだけ、別の計画にする(LJ の λ が 1 つという前提が、9 つのモジュールと保存形式にある) | – |
| – | 分子内静電の一律消去 | 実装済みで、測定済み(TYK2 16 件: 平均符号誤差 -1.20 → -0.43、平均誤差を除いた RMSE 1.25 → 1.77、Kendall τ 0.47 → 0.20)。新しい run はしない | 既定 off のまま |
| – | 拘束の一律強化 | しない(精度が広く上がることを示す出典がない) | – |
| – | 本計算全体での水の grand canonical moves | 測定済み(4k と 4e で、水が入っても結合が強すぎるまま)。新しい run はしない | 既定 off のまま |

- 項目 2 の線引きと予算、項目 3 の予備計算の分け方は cuFEP 独自で、`docs/configuration.md` にそう書く。項目 3 の配置の規則は、
  出典(Clark et al. 2024)を全文読んでから実装し、出典が言わないところを明記する。
- 項目 2 と 3 の検証の対象、反復、両側の条件は、それぞれの run の前にオーナーに確認する。

### 手順

PR と push: 最初にブランチ `feat/abfe-accuracy` を作り、この計画を push して、ドラフト PR(Refs #26)をその時点で作る。
以後はこまめに push する: 項目、修正、run の記録の 1 単位ごとに、その単位のテストが通ったらすぐコミットして push する
(全体のテストと GPU テストは push のあとに並行して行う)。各手順の前と push のたびに PR のレビューを読む。

1. ブランチ、この計画、`PROGRESS.md` → push → ドラフト PR。
2. 項目 0 を実装 → テスト → push。項目 1 を実装 → テスト → push → イメージ → ejm_49(対照、変更側)→ 記録を push →
   報告 → 4k → 記録を push → 報告。
3. run の間に項目 2 と 2' を実装する。run の前に、保存済みの消去端 50 ns の系列(計画 2026-11-22 の手順 3)から、最初の
   3.5 ns で何が動くかを読み、線引き、予算、対象、反復をオーナーに確認する。
4. 項目 3 も同じ順(実装 → 設計の確認 → run)。イメージが変わるときは、対照の反復 0 の複合体脚を、同じ開始構造から
   新しいイメージで計算し、数値が一致することを先に示す。
5. 項目ごとの表(効果、時間、推奨、足りないもの)で報告する。既定の候補が出たら、未見の標的と、両セットの全系列
   (対照と変更側、同じイメージ)をそのとき決める。

### 項目 1 の検証 run の条件

- 対象と順: ejm_49(TYK2)、次に 4k(A2A)。1 リガンドずつ GPU 0〜5 で実行し、終わるたびに報告する。反復は両側 3 回ずつ
  (`sampling.repeats: 3`。プロトコルの検証としての反復で、既定の 1 化合物 1 計算は変えない)。
- イメージ: PR のコミットから作った 1 つ(`cufep:<commit>`)を両側に使う。run の前に、設定 off の木が、保存済みの leg
  (`runs/acc_base_tyk2_ejm_49_1`、`runs/acc_base_a2a_4k_1`。イメージ e77a6c5)と同じ System と条件を作ることを、コードで示す。
- 対照: 窓は上の保存済み run の `schedule.yaml` を、両脚と 3 つの反復に与える。開始は `start_configurations: precalculation`。
- 変更側: 対照のディレクトリから、準備した系、各反復の `equil.npz`、4 本の軌跡、`restraint.json`、溶媒脚を写し、
  `start_from: restraint_md` で複合体脚だけを計算する。アンカー、参照値、力定数、窓、種、MD の量は対照と同じ。
- 報告する数値(両側): 複合体脚と ΔG° の 3 反復の値と標準偏差、restrain 段階の ΔG の反復差、複合体脚の前半と後半、
  1 ns ごとのブロック、リガンドの RMSD、実験値との差、overlap と独立サンプル数、開始状態の拘束エネルギー。壁時計と
  GPU 時間は `timing.json` から読み、オーナーに報告する(このファイルには書かない)。
- 既定の候補にしない場合: 反復のばらつきと初期のドリフトが減らない、実験値との差が悪化する、時間が対照を超える。

## Invariants

- 判定は文献の水準だけ(overlap 0.03、独立サンプル 50)。新しく記録する量(開始状態の拘束エネルギー、水と蛋白質原子の数、
  熱力学長)は数値で、判定を付けない。
- 新しい設定は、既定でいまの動作を再現する: 既定のままの run は、記録、条件、System がいまと同じ(軌跡のファイルに
  終点の配列が加わるだけ)。保存済みの run は、設定を足しただけでは「別の設定」にならない。
- 解析の数値は変えない(`ANALYSIS_VERSION` はそのまま)。
- 1 化合物 1 計算が既定。反復は検証の道具で、結果の対処にしない。
- 自動の動作を足さない: 終点のない軌跡ファイルを、事前平衡化の終わりで黙って代用しない(断る)。
- 項目 3 は adaptive lambda scheduling を「on のまま働かない」設定にしない(別のモード)。
- cuPotential の速度と実行時間は、追跡するファイル、コミット、GitHub の文章に書かない。

## Verification

- 単体(CPU): 設定 off で、軌跡以外のファイル、samples の条件、窓の記録がいまと同じ。軌跡のファイルが終点の全系を持つ。
  終点から始めた窓の記録(由来と digest)。各書き込みの段階で止めて再開。断る組み合わせは、何も書く前に断る。
  与えた窓の `precalculation` の開始が、予備計算の最初の反復と同じ MD の量になる。
- GPU: 軌跡と窓の開始が脚のバックエンドで動く(`tests/gpu`)。
- run: 上の「項目 1 の検証 run の条件」。項目 2 と 3 は、確認した設計をここに追記する。

## 記録

### 2026-11-30: 計画の承認
オーナーが計画を承認した(回答: ejm_49 → 4k、3 回ずつ、GPU 0〜5、未見の標的は既定の候補が出たとき。指示: ドラフト PR を
作り、こまめに push する)。実装も run もまだない。

### 2026-11-30: 項目 0 と 1 の実装(e70dcc5、62f18a0)
- 項目 0: `lambda_schedule.start_configurations: walk | precalculation`(既定 `walk`)。与えた窓(mode fixed、
  `lambda_schedule.file`、窓を保ったまま開始構造を作り直す脚)の開始を、予備計算の最初の反復と同じ MD で作れる。開始と
  その記録は engine のもの(`starts_as_a_precalculation`、`precalculation_start_record`)で、relative の脚と共有する。
- 項目 1: `lambda_schedule.start_from: pre_equilibration | restraint_md`(既定 `pre_equilibration`)。拘束用の MD の
  軌跡ファイルは、今後どれも終点の全系(座標、速度、箱)を持つ。`restraint_md` では、複合体脚の窓を MD 0 の終点から
  始める(箱もその構造のもの)。拘束の選定は変えない(`measure_anchors` に渡す開始は事前平衡化の終わりのまま。変えると
  力定数と `start_values` が両群で変わるため)。System は事前平衡化の箱を既定の箱として持ち続けるので、checksum と
  samples の条件は対照と同じ。開始構造の記録と脚の結果に `start_from`(構造の名前、digest、軌跡の終わりの time step と
  バックエンド、その構造での拘束エネルギー)が入る。既定の脚の記録と結果には、このキーが無い。
- 断るもの: 設定を読んだ時点で、`restraints.selection` が `interactions` 以外、`membrane.complex_leg: water`、
  `sampling.gcmc`。run の前と構造を読む場所で、MD 0 が無い脚、この脚のものでない MD 0、終点を持たない以前の版の MD 0。
  事前平衡化の終わりで代用しない。
- 出典の確認: OpenFE v1.13.0 の `base_afe_units.py` を読んだ。`_pre_equilibrate` が MD のあとの Context から
  `equilibrated_positions` と箱を返し、`_get_states` がそれで全 replica の `SamplerState(positions=positions)` を作る
  (`box_vectors` 付き。速度は渡さない)。拘束用の MD をその MD として使うこと、軌跡 0 であること、速度も渡すことは
  cuFEP 独自で、`docs/configuration.md` にそう書いた。
- テスト: 項目 0 は触れたファイルの単体テスト 86 passed(absolute の solvent leg を CPU で端から端まで、両方の開始)。
  項目 1 は触れたファイルの速い組 72 passed(軌跡ファイルと終点、TYK2 の脚での検査と記録、周期像をまたぐ拘束エネルギー、
  断る場合、結果の文言)。`run_leg` の中で終点を Context に渡す 3 行は、単体テストではなく下の smoke run で確かめる。

### 2026-11-30: ベースラインの確認(コードによる。run の前)
`spikes/m52_same_system_as_an_abfe_record.py`(新規。読むだけ): 記録の `resolved_config.yaml` の設定で、この木が
脚のファイル(準備した系、事前平衡化、拘束、schedule)から System と samples の条件を作り直し、記録の samples が持つ
条件(λ 窓、熱力学と動力学の設定、バックエンド、alchemical System の checksum、tail、System の元の設定)と比べる。
木は 62f18a0。

| 記録(イメージ e77a6c5) | 脚 | 窓 | 結果 |
|---|---|---|---|
| `runs/acc_base_tyk2_ejm_49_1` | complex | 35 | System と条件が同じ(System 89920bebf1e9) |
| | solvent | 20 | 同じ(c024a9e8c006) |
| `runs/acc_base_a2a_4k_1` | complex | 33 | 同じ(a5ba629531cd) |
| | solvent | 18 | 同じ(74d5bc8eec6a) |

記録に無い設定は `lambda_schedule.adaptive.start_configurations` だけ(この木の既定 `walk` で読んだ。System には関係しない)。
比べていないもの: 窓の開始の作り方と sampler(samples の条件に入らない)。これは同じイメージの対照で比べる。

### 2026-11-30: smoke run(イメージ `cufep:62f18a0`、GPU 1・2、短い長さ、2 本とも exit 0)
検証 run と同じ手順を、短い長さで 1 度通した(ejm_49、反復 1、拘束用の MD 2 本 × 0.3 ns、窓の MD 20 + 20 ps、
production 0.05 ns。数値は結果として読まない)。設定は記録の `resolved_config.yaml` から作り、準備した系と電荷は
`runs/acc_base_tyk2_ejm_49_1` のものを写した。窓は同じ run の `schedule.yaml`(complex 35、solvent 20)を与えた。

| 確かめたこと | 対照 `runs/abfe_acc_smoke_ejm_49_62f18a0_control` | 変更側 `..._restraint_md`(対照のファイルから作成、`--leg complex`) |
|---|---|---|
| 窓の開始(結果の `start_configurations`) | walk, then the MD of a window of a precalculation, 5 ps …, then 40 ps … | 同じ文言 + `, from the last configuration of MD 0 for the restraint` |
| `start_from`(開始構造の記録と結果) | キーが無い | 構造の名前、digest(MD 0 の終点の配列の digest と一致)、time step 4 fs、cupotential、拘束エネルギー |
| `restraint.json` | – | 対照とバイト単位で同じ |
| 窓(`schedule.yaml`) | 35 窓 | 対照と同じファイル内容 |
| System の checksum、samples の条件 | 0d5894e67c6a | 同じ checksum、条件は全項目が同じ |
| 開始の箱(対角、nm) | 事前平衡化の終わり 7.8129、7.8129、5.5245 | MD 0 の終点 7.8184、7.8184、5.5285 |

道具: `spikes/m53_arms_of_a_ligand.py`(新規。両群の反復ごとの表)。run の設定と両群の作り方は、追跡しない
`runs/configs/abfe_acc_item1_{configs.py,arm_b.sh,chain.sh}` にある(設定の差は下の表のとおり)。

| 設定 | 記録(`acc_base_tyk2_ejm_49_1`) | 対照 | 変更側 |
|---|---|---|---|
| `lambda_schedule.file` | null(予備計算が窓を選んだ) | 記録の 2 脚の `schedule.yaml`(3 反復に同じもの) | 対照と同じ |
| `lambda_schedule.start_configurations` | (設定が無い版) | precalculation | precalculation |
| `lambda_schedule.start_from` | (設定が無い版) | pre_equilibration | restraint_md |
| `sampling.repeats` | 1 | 3 | 3 |
| GPU | 0〜3 | 0〜5 | 0〜5 |
| ほかの設定 | – | 記録と同じ | 記録と同じ |

GPU テスト: 87 passed(GPU 0、ソースは 62f18a0)。そのあと ejm_49 の検証 run を開始した(2026-11-30T15:04:43Z、
`runs/abfe_acc_item1_ejm_49_62f18a0_{control,restraint_md}`、進行は `runs/abfe_acc_item1_ejm_49_62f18a0.chain.log`)。

### 2026-12-01: 項目 2 と 2' の実装(d25340c と、この記録のコミット)
- 項目 2: `lambda_schedule.decoupled_end_start`(`enabled: false`、`sterics_at_most: 0.25`、`end_md_ps: pooled`)。
  与えた窓を precalculation と同じ MD で始める複合体脚で、電荷が 0 かつ `lambda_sterics` が `sterics_at_most` 以下の
  最後の窓たち(消去側の窓)を、消去端から始める。順序: (1) 全部の窓を通る walk(いまと同じ)。(2) 結合側の窓は
  いまと同じ MD。同時に、最後の窓が walk の終わりから消去端の MD を行う。(3) その終わりから、消去側の窓を結合側へ
  5 ps ずつ戻る(最後の窓は消去端の MD の終わりそのもの)。(4) 消去側の各窓が自分の MD を行う。
  `end_md_ps: pooled` は、消去側の窓が出し合う `adaptive.equilibration_ps` の合計(その窓は `window_ps` だけ行う。
  脚の MD の増加は戻りの walk だけ)。数値を与えると、消去端の MD はその長さで、消去側の窓は平衡化を保つ。
- 断るもの(on なのに何もしない場合): `start_configurations: precalculation` でない、複合体脚の窓をこの run の
  予備計算が選ぶ、`pooled` なのに平衡化が 0、消去側の窓が 2 つ未満(run が何か書く前に)。
- 開始構造の記録と脚の結果に `decoupled_end_start`(窓の数、線引き、消去端の MD、戻りの walk、各窓の MD)。設定なしの
  脚にはキーが無い。全部 cuFEP 独自で、`docs/configuration.md` にそう書いた。
- 項目 2': `sampling.record_every_window`(false)。複合体脚の各 replica が、毎反復、自分がいる窓について次を記録する:
  リガンドの重原子から 0.35 nm 以内の水(酸素で数える)、0.20 nm 以内のポケットの重原子、ポケットの残基
  (準備した構造でリガンドの重原子から 0.8 nm 以内に重原子を持つ残基)の Cα 間距離と χ1。samples の `site`
  (反復 × 窓 × 列)に入り、列の意味は脚の `site_record.json`。3 つの距離は計画 2026-11-22 の測定と同じもので
  cuFEP 独自。判定には使わない。samples の条件には入らない。relative の計算では断る。
- 計画との違い: 承認時の表は「全窓の溶質フレーム」だった。フレームを全窓で保存すると samples が 1 脚で 1 GB 前後に
  なり、水の数はフレームからは出せないので、worker で数値にして記録する形にした(比べたい量は同じ)。
- テスト: 項目 2 は触れたファイルの単体テスト 88 passed(窓に渡る状態・開始構造・ステップ数、pool の有無、断る場合、
  記録の文言)。項目 2' は、数値の関数(周期像、ghost の水、Cα 距離、χ1)、小さな replica exchange(窓 0 の記録が
  保存フレームからの再計算と一致、再開、記録なしの脚には dataset が無い)、そして absolute の複合体脚を CPU で
  端から端まで(7 窓のうち消去側 3 窓を消去端から開始 + 全窓の記録)。GPU ではまだ動かしていない。

### 2026-12-01: 項目 3 の実装(この記録のコミット)
- 設定: `lambda_schedule.mode: thermodynamic_length`(脚ごとにも指定できる。既定は `adaptive` のまま)。
  `lambda_schedule.windows` の窓を最初の配置にし、段階ごとの窓数と両端を保って、内側の窓を熱力学長の等間隔に置き直す。
- 出典の規則(A3FE のソース `a3fe/analyse/process_grads.py` を読んだ。`calculate_optimal_lam_vals` の
  `er_type="root_var"`、`n_lam_vals` 指定): 計算した各 λ での勾配 ∂U/∂λ の標準偏差を、λ について台形則で積分し、
  0 から全長までを等分した値を、線形補間で λ に戻す(小数 3 桁に丸める)。窓数を与えた場合はその数をそのまま使う。
- cuFEP 独自の点(`docs/configuration.md` に明記): 勾配は、候補 λ での換算エネルギーの中心差分(だから与える窓は
  候補でなければならない。REST2 の scale の変化も含まれる)。標準偏差は窓の全サンプルから取る(出典は統計的非効率で
  間引いてから取る)。段階の両端は動かさない。MD は 2 回の配置に分ける: 最初の配置(walk 5 ps のあと、予備計算の
  窓の MD の半分。エネルギーを記録)で長さを測り、新しい位置で残りの半分を行う(最初の配置で最も近い窓の終わりから)。
  1 窓の MD は、与えた窓を precalculation と同じに始めた場合と同じ(複合体脚で 250 + 250 ps を 2 回)。
- 窓は足さない・取らない。adaptive lambda scheduling ではなく、PR #16(規則のあとに長さで窓を足す。不採用)とも別。
  overlap が水準を下回れば、固定窓と同じく解析がそう言う。
- 断るもの: `lambda_schedule.file` との併用(ファイルの窓がそのまま使われ、モードが何もしないため)、候補でない λ、
  `decoupled_end_start` との併用(与えた窓のための設定)。2 回の配置それぞれの MD は barostat の規則に掛ける。
- schedule.yaml に、最初の λ、各窓の勾配の標準偏差、段階の長さを記録する(`first_lambda`、`gradient_sd_kT`、`length_kT`)。
- テスト: 出典の規則の数値例、長さが分かっている調和ポテンシャル(λ² で動く井戸: 等間隔の長さは √ の位置)、
  窓に渡る状態・開始構造・ステップ数(pool の有無)、設定の拒否、absolute の solvent leg を CPU で端から端まで。
  GPU ではまだ動かしていない。検証の対象・反復・両群の条件は run の前にオーナーに確認する。

### 2026-12-01: 項目 2 の予算について(保存済みの消去端 50 ns の系列。run なし)
計画 2026-11-22 の手順 3 の系列(`spikes/out/m22/end_{ejm_49,4k}/series.npz`。消去端、Boresch 拘束あり、10 ps ごと)を、
項目 2 の予算(`pooled` で 3.5〜4 ns)の区切りで読み直した。値は区間の平均。

| 区間(ns) | ejm_49: 水 | 蛋白質原子 | 差(kT) | 4k: 水 | 蛋白質原子 | 差(kT) |
|---|---|---|---|---|---|---|
| 0〜0.5 | 21.2 | 0.42 | 77.4 | 12.0 | 2.68 | 38.4 |
| 0.5〜1 | 21.3 | 0.84 | 76.8 | 9.3 | 3.74 | 35.4 |
| 1〜2 | 20.3 | 1.90 | 78.4 | 9.6 | 3.82 | 36.2 |
| 2〜3.5 | 21.3 | 0.61 | 78.0 | 12.9 | 3.75 | 38.6 |
| 3.5〜5 | 21.3 | 0.62 | 78.3 | 13.8 | 5.25 | 39.0 |
| 5〜10 | 21.6 | 0.54 | 78.3 | 11.9 | 6.57 | 38.8 |
| 10〜20 | 22.2 | 1.29 | 77.9 | 13.4 | 5.50 | 39.3 |
| 20〜30 | 21.2 | 2.06 | 78.7 | 15.7 | 4.29 | 39.6 |
| 30〜50 | 22.1 | 1.82 | 80.4 | 15.3 | 4.71 | 39.7 |

水 = リガンドの場所から 0.35 nm 以内の水、蛋白質原子 = 0.20 nm 以内の蛋白質の重原子、差 = 3 つ隣の窓との換算
ポテンシャルの差。ejm_49 は最初の 3.5 ns ではどれも系統的に動かず、蛋白質原子と差が動くのは 10〜30 ns 以降。
4k は蛋白質原子が 1 ns で 2.7 → 3.8、3.5〜10 ns で 5.3〜6.6 になる。つまり `pooled`(3.5 ns)の予算では、50 ns の
対照が ejm_49 で示した大きさ(5.65 kcal/mol)は期待できない。予算(`pooled` か、production を削って長くするか)は、
項目 2 の run の前にオーナーに確認する。
