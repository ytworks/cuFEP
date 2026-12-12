# ABFE の精度改善(issue #34): 拘束の経路、内部ねじれ、交換の追跡、LDDM、受容体の再編成 — 実装と、採否を決める精度検証
Status: In progress (2026-12-12: オーナーが計画を承認。実装は作業 1 から)
Refs: issue #34(コードの参照は cca2f0f); issue #26(`docs/plans/2026-11-30-abfe-accuracy.md`)、issue #5; `docs/protocol.md`("Thermodynamic cycle", "Lambda windows", "REST2", "Checks of the analysis"); `docs/configuration.md`

## Context

- オーナーの依頼(2026-12-12): issue #34 に従って ABFE の改善計画を立てる。ドラフト PR を作り、こまめに push する。仕組みごとに採否を
  決められる精度検証を入れ、計算は必要十分にする。
- issue の依頼: 単一リガンドの ABFE に、標的名も実験値も使わずに精度を上げる計算経路を実装し、同じ予算でいまの方法と比べる。
  仕組みは 4 つ(分割拘束、内部ねじれの軟化、LDDM、受容体の再編成)と、交換の追跡解析。どれも設定として入れ、既定はオーナーが
  決めるまで今のまま(設定のない以前の入力と保存済みの run はそのまま読める)。
- いまの経路(main cca2f0f): 状態は `lambda_restraints`、`lambda_electrostatics`、`lambda_sterics` と REST2 のスケール。複合体脚は
  restrain → discharge → vanish の 3 段階。Boresch の 6 項は 1 つの力で、係数も 1 つ。リガンド内部のねじれは経路で変えない。
  受容体の拘束も、apo の計算もない。
- 用語: **単位** = 既定の 1 化合物の計算(3 反復 × 両脚、記録と同じ 5 ns)。**対照** = 設定がすべて既定。**群** = 設定を 1 つ変えた
  計算。**物理端** = リガンドが完全に相互作用し、拘束のない窓。**消去端** = 脚の最後の窓。**t** = 物理端 0 から消去端 1 までの脚の
  進み。係数は issue のとおり: q、v(静電と LJ の残り)、bφ(Boresch の二面角 3 個)、brθ(距離 1 本と角度 2 個)、a(選んだリガンド
  内部の proper の残り)。**holo** = 結合した複合体、**apo** = リガンドのない受容体。**W** = 受容体だけで決まる拘束、**η** = W の
  係数(0 → 1)。**逆開始** = 消去端側の窓を、消去端での MD 20 ns のあとから始める計算(既存の
  `lambda_schedule.decoupled_end_start`)。issue #26 の検証で既定の経路の値が 1〜3.5 kcal/mol 動いた量で、開始への依存を測る
  物差しに使う。

## Approach

### 実装(作業 1〜4。issue の順)

| 作業 | 設定(既定 = いまの動作) | 中身 | 主なファイル |
|---|---|---|---|
| 1 分割拘束 | `alchemy.restraint_schedule: sequential \| staged \| synchronous` | Boresch の力を「二面角 3 個」(係数 bφ)と「距離 + 角度 2 個」(brθ)に分ける。係数が等しければ今のエネルギーと力に一致。`staged` は Wu らの補足表 S1(複合体 64 行、溶媒 48 行)を t = i/(N−1) の表として持ち、窓を足すときは t で補間する。`v < 1 ⇒ q = 0` は保つ(表もそうなっている) | `alchemy/restraints.py`、`alchemy/paths.py`(新)、`alchemy/schedule.py`、`sampling/states.py` |
| 1 内部ねじれの軟化 | `alchemy.torsion_softening: "off" \| rotatable` | issue の SMARTS で、両脚共通のリガンドの重原子グラフから回転軸を 1 度だけ選ぶ(回帰値: TYK2 16 化合物 67 軸、A2A 17 化合物 37 軸。イメージ 773cb0f の RDKit で再現)。その中心結合の proper の全 Fourier 項を係数 a(REST2 の高温領域では a × s)の力へ 1 回ずつ移す。improper、環内、蛋白質は動かさない。両脚で a = 1 − t。分子内の LJ と 1–4 は今のまま | `alchemy/torsions.py`(新)、`alchemy/factory.py`(`_move_hot_torsions` と同じ段) |
| 1C 同じハミルトニアン | – | `StateEnergyEvaluator` に拘束 2 項と軟化した proper の項を足し、MD・交換・MBAR が同じ行列を使う。脚、t、全係数、軸の局所 ID、経路の版を保存して再開時に照合する。`path_samples` と `boosted_windows` は親の窓の ID で対応させる(3 係数の一致をやめる)。区間の集計は保存した経路から。解放項は、終端で 2 係数が 1 のとき今の 6 項の数値積分。両脚の照合に消去端の内部ハミルトニアンを足す。以前の状態は bφ = brθ = `lambda_restraints`、a = 1 と読む(1 つの関数)。表のままの固定窓が通ったら、与えた窓と adaptive lambda scheduling も同じ状態生成関数を通す | `sampling/states.py`、`sampling/storage.py`、`analysis/mbar.py`(`stage_boundaries`)、`workflow.py`、`config/schema.py` |
| 2B 交換の追跡 | `sampling.record_torsions: false` | worker が毎反復、各レプリカの回転軸の角度を記録する(`sampling/site.py` の仕組み)。解析はレプリカ(座標が続いている単位)を追い、井戸間の遷移、弱い窓で井戸を渡った構造の物理端への到達、物理端の井戸の占有率と有効サンプル数を出す。井戸の境界と分子の対称性は予備の MD で決めて固定する(cuFEP 独自) | `sampling/site.py`、`analysis/exchange_tracking.py`(新) |
| 3 LDDM | `restraints.type: boresch \| lddm`、ばねは適合 / 固定 | 既存の拘束用 MD(拘束なしの結合状態、4 本 × 3 ns)から 6 座標(位置の距離・極角・方位角と、向きの Euler 角 3 つ)の分布を取り、ピーク付近で −RT ln p ≈ c + ½k(q − q0)² をあてはめる。中心、曲率、範囲、標本数を保存。`synchronous` は U(t) = U消去(t) + t × U拘束、`sequential` は同じ拘束を先に入れる対照。解放項は 6 拘束を測度 r² sin θ cos Θ で数値積分(1 M、8π²) | `alchemy/lddm.py`(新) |
| 4 受容体の再編成 | `receptor_reorganization.mode: "off" \| confine_release` | W は issue の初版の規則: 入力ポーズのリガンド重原子から 0.6 nm 以内の残基、Cα 間距離(0.1 nm で割る)と側鎖角の sin・cos、holo の予備軌跡の medoid からの距離 Q、R = Q の 90 パーセンタイル、W = ½k max(0, Q − R)²、k = RT / max[Var(Q), 0.01]。W を複合体脚の全窓に掛ける(制限下の ABFE)。apo の系(`prep.solvate.combine(protein, None)`、独立に平衡化)と holo(完全相互作用、姿勢拘束なし)で η を 0 → 1 に動かす脚(新しいプロトコルを `engine/protocol.py` に登録)。`dg_bind = dg_bind_confined + c_apo − c_holo` | `alchemy/receptor_restraint.py`(新)、`prep/`、`engine/protocol.py`、`run.py`、`workflow.py`(`combine_ligand`) |

提出物は既存のファイルを広げる: 状態表(`schedule.yaml`: 経路の版、親の窓、t、q、v、bφ、brθ、a、REST2)、拘束と軸の定義
(`restraint.json`)、脚・反復別の表(`result.json`、`summary.json`: 制限下の ΔG、c_apo、c_holo を含む)、混合の解析。設定例は
`examples/` に置く。

### 精度検証(3 段。前の段を通ったものだけ次へ)

共通の条件:
- イメージはコミットから作って固定する。比べる群は同じイメージで計算する。対照は既定のまま最初から計算し、群は対照のファイル
  (準備した系、平衡化、拘束用の MD、拘束)から作る。違うのは仕組みだけになる。
- 各群 3 反復。予算は脚の MD の合計 ns を対照に合わせる(64 窓の経路は窓あたりの ns が減る)。費用は ns で記録する(実行時間は
  追跡するファイルに書かない: `docs/LICENSING.md`)。
- 1 化合物ずつ 8 GPU で流し、終わるたびに表で報告する。化合物選びにも調整にも実験値は使わない。全群で
  `sampling.record_every_window` と `sampling.record_torsions` を on にする。

**検証 A: 仕組みが仮説どおりに働くか(ejm_49 と 4k)。** issue #26 の検証で使った 2 化合物で、1 計算のばらつき(標準偏差 1.6、1.7
kcal/mol)と逆開始の差が測ってある。

| 群(1 化合物あたり) | 比べる相手 | 単位 |
|---|---|---|
| 対照(既定の経路) | – | 1.0 |
| A、B、C、D = 拘束順(sequential / staged)× 軟化(off / on)。表 S1 の q・v と窓を共有。溶媒脚は A = B、C = D で共有 | 互い(B − A、C − A、D − B − C + A)と対照 | 3.8 |
| 逆開始: 対照、A、D、L-syn | 同じ群の通常の開始 | 4.0 |
| 交換なし(`sampling.exchange: none`): A と D、複合体脚、1 反復 | 交換あり | 0.6 |
| L-syn = LDDM(適合ばね、同期) | A | 0.9 |
| 受容体サイクル: 既定の経路 + W、c_holo、c_apo(apo は反復ごとに独立に平衡化) | 対照 | 1.6 |

1 化合物 11.9 単位。ejm_49 は作業 2 までの群を作業 1・2B の実装後すぐ流し、残りを作業 3・4 の実装後のイメージで流す(そのイメージで
対照と A を計算し直す: +1.9)。4k は全群を後のイメージで 1 度に流す。合計 25.7 単位。

次の段に残す条件。実験との誤差は表に出すが、ここでは使わない: 既定は結合を強く出しているので、サンプル不足で値が上がるだけでも
誤差は減り、2 化合物では区別できない(issue #26 の項目 2 は 2 化合物で良く見え、TYK2 の全セットで悪化した)。

| 仕組み | 見る量 | 残す条件 |
|---|---|---|
| 経路(分割拘束、軟化、LDDM) | 逆開始との差、反復間の標準偏差、隣の窓の重なり(公開基準 0.03)、6 座標のドリフト、物理端に届いた井戸間の遷移と占有率 | 対照・A・D・L-syn のうち、公開基準を満たし、逆開始との差が 2 化合物とも対照より小さく、反復間の標準偏差が対照より大きくないもの。複数あれば差が最小の 1 つ。D が残ったとき、B・C との比較で動きのない因子は外す。無ければ経路は不採用 |
| 受容体サイクル | c_apo − c_holo とその不確かさ、η の窓の重なり | 補正が不確かさの 2 倍を超え、窓がつながる化合物で、別の境界 R でも計算する(+1.6)。総 ΔG° が不確かさの中で一致すれば残す |

**検証 B: 開発セットで精度が上がるか(検証 A で残ったものだけ)。**
- 候補の設定 1 つ(残った経路、受容体サイクルが残ればそれも)を TYK2 16 化合物 → A2A 17 化合物で 3 反復。対照は同じイメージで
  各化合物 1 反復(記録の 3 回と並べ、差の平均が標準誤差の 2 倍以内なら記録と合わせて対照にする。超えたら対照を 3 反復にする)。
  化合物の順は SDF の順。44 単位(受容体サイクルを含むと +23)。
- 止める規則: TYK2 が終わった時点で、化合物ごとの「|候補 − 実験| − |対照 − 実験|」の平均が 0 以上なら、A2A は流さずに報告する。
- 出す量: 標的ごとの無中心化 RMSE(主)、平均符号誤差、中心化 RMSE、Kendall τ、反復間の標準偏差、公開基準に掛かった数と失敗の数、
  費用(ns)。
- 検証 C に進む条件: 無中心化 RMSE の差(候補 − 対照、2 セットの等重み平均、ブートストラップ 95 % 区間)が 0 より下で、中心化 RMSE と
  τ が悪くなっていない。区間が 0 をまたげば「未確定」として止める。

**検証 C: 未使用の標的で再現するか(検証 B を通ったものだけ)。**
- 非キナーゼ 1 つとキナーゼ 1 つ、中性の化合物、各 10〜16。対照と候補の 2 群 × 3 反復(約 52 単位)。
- 入力・化学状態・測定条件・データの版・採点対象のマニフェストを作り、オーナーの承認のあとに固定する。予測を確定してから実験値と
  比べる。候補: CDK2(16 化合物、電荷 0 を確認済み)、cyclophilin D(10、非キナーゼ、電荷は未確認)。MCL1 と thrombin は電荷を持つ
  化合物があり(León らの記述)、0.1 では扱えない。
- 出す量は検証 B と同じ(issue の作業 5.4 の表)。

**採否の出し方(決めるのはオーナー)。**

| 結果 | 提案する扱い |
|---|---|
| 検証 A の条件を満たさない | 不採用(設定は既定 off のまま残す) |
| 検証 A は満たすが、検証 B で誤差が下がらない | 選択設定(混合だけの改善) |
| 検証 B で下がり、検証 C で再現する | 既定化の候補 |
| 差の区間が 0 をまたぐ | 未確定と報告し、追加の計算はしない |

計算量(単位): 検証 A 25.7、B 44(TYK2 で止まれば 21)、C 約 52。記録を取ったときの両セットは 33 単位。検証 A で何も残らなければ
25.7 単位で終わる。

### 条件が付くもの、まだ確かめていないもの

- LDDM の切り分け(拘束を先に入れる群、固定ばねの群): L-syn が検証 A の条件を満たしたときだけ(+1.8 単位/化合物)。
- 別の開始配座(A と D): 拘束用の MD で、結合状態の回転軸に井戸が 2 つ見えた化合物があるときだけ(+1.9)。
- 経路と受容体サイクルの併用: 両方が残ったときだけ(複合体脚 1 本、+0.9)。機能ごとの群を検証 B・C に足すかは、検証 A の報告の
  ときにオーナーが決める。
- 1–4 LJ の消去の対照: Wu らの本文は無い(オーナー、2026-12-12)。規則が本文にしか無いので、出典の規則としては作れない。
  軟化が検証 A で残ったときに、cuFEP 独自の規則(軟化した軸をまたぐ 1–4 の LJ を a で弱める)で測るかどうかを、検証 A の
  報告のときにオーナーが決める。それまでは作らない。
- 水(TIP3P / OPC × 水の移動 off / on): 反復や開始で埋没部位の水の数が合わない化合物が出たら数値を報告し、指示があれば実行する
  (設定は既存: `forcefield.water`、`sampling.relocation_mc`)。
- LDDM の座標: 論文の座標(受容体を重ねたあとの重心間ベクトルの球座標と、リガンドの最適回転の Euler 角)の力を OpenMM と plugin の
  上で作れるかは未確認。作業 3 の最初に確かめる。作れなければ、同じ 6 自由度を原子群の重心で取り、cuFEP 独自の点として記録する。
  どちらになったかを報告して進む。
- W の力(`CustomCVForce`、特徴量の和を 2 つの変数にまとめる)が plugin の上で動くかは未確認。作業 4 の最初に GPU テストで確かめる。
- 検証 B に出す候補の窓の決め方(表のままの固定か、adaptive lambda scheduling か)は、検証 A の報告のときにオーナーが決める。
- W の規則の値(0.6 nm、0.1 nm、90 %、分散の下限 0.01)と井戸の境界は cuFEP 独自の構成の規則として `docs/configuration.md` に書く
  (判定には使わない)。

### 出典(読んだもの、読めていないもの)

- Wu, König, Boresch, Cossins, J. Chem. Theory Comput. 2025, 21, 8330: 補足情報を読んだ(オーナーが置いた PDF)。表 S1 の複合体の列は
  coul、vdw、angle/bond、dihedral の 64 行: 行 0〜20 で coul が 0.05 刻みで 1 に、行 21〜63 で vdw が 1 に、dihedral は行 1 の 0.01 から
  行 31 の 1 へ等比、angle/bond は行 32 の 0.01 から行 63 の 1 へ等比。溶媒の列は coul(行 0〜23)、vdw(行 23〜47)、Torsion(48 行で
  線形)。表の coul・vdw は消去率で、cuFEP の残りは 1 − 表の値。窓あたりの長さと拘束の選び方は補足情報に無い。本文は無い
  (オーナー、2026-12-12)。回転軸の 2 つの SMARTS は issue #34 が Wu らの規則として引くもので、本文とは照合できない。
- LDDM: Bian, Shao, Chipot, Cai, Fu, Nat. Comput. Sci. 2025, 5, 621(投稿版の本文と Methods)。"The translational components are
  described using spherical coordinates, calculated from the vector connecting the centers of mass of the protein and ligand. The
  orientational components are represented by Euler angles, based on the optimal rotation of the ligand relative to its reference
  orientation in the native, bound state"。ばねは予備の平衡化での座標の分布から得た自由エネルギーの形を二次関数にあてはめる。
  リガンドが現れるのと同時に拘束が消える。静電は λ 0〜0.5、LJ は 0.3〜1.0(cuFEP は `v < 1 ⇒ q = 0` を保つので、この重なりは
  採らない)。Euler 角の規約、窓の数と長さ(Supplementary Table 6)は本文に無い。
- BFEE3 の参照コード(`scriptTemplate.py` の `parseDat`、`py_bar.py` の `_alchemicalRestraintContributionBulk`): ばねは、ヒストグラムの
  ピークの bin とその ±2 bin の 3 点で y = ln(count) / (−k_B T) に二次式をあてはめ、x² の係数を返す。issue の式の k とは一致しない
  (コードの式どおりなら k / (2 (RT)²))。cuFEP は issue の式を使い、既知の調和分布で検算する。解放項は解析式で、Euler 角 Θ に 90° を
  足した sin と sin θ、r²、8π²、1661 Å³。
- confine-and-release: Mobley, Chodera, Dill, J. Chem. Theory Comput. 2007, 3, 1231。"ΔG°bind = ΔGconf + ΔG°bind,C + ΔGrel"。
  issue の `c_apo − c_holo` と同じ形。
- Anand ら, J. Chem. Theory Comput. 2026, 22, 10428: リガンドから 6 Å 以内の残基の Cα 間距離を PCA にかけた 1 次元の座標で REUS。
  issue の W(medoid からの距離と平底の拘束)はこれとは別の作りで、cuFEP 独自。
- 未使用の標的の候補: Martínez León, Andersen, Hub, J. Chem. Theory Comput. 2026, 22, 1198 の検証セット(cyclophilin D 10、MCL1 25、
  thrombin 23、TYK2 13、PTP1B 22、P38 29、A2A 10、SAMPL6-OA 7)。"Some ligands binding to PTP1B, thrombin, MCL1, or SAMPL6-OA are
  charged"。

### 手順

各単位(項目、修正、run の記録)のテストが通ったらすぐコミットして push する。各手順の前と push のたびに PR のレビューを読む。

1. この計画と `PROGRESS.md` → push → ドラフト PR(Refs #34)。
2. 作業 1(力と軸 → 状態と経路 → 評価・保存・解析・再開 → 受け入れ試験 → 設定例、`docs/configuration.md`、`docs/protocol.md`)、
   作業 2B。短い GPU run で通す。
3. イメージを作り、検証 A の ejm_49(対照、A〜D、逆開始の対照・A・D、交換なし)を流して報告。並行して作業 3、作業 4 を実装する。
4. 後のイメージで ejm_49 の残り → 報告 → 4k の全群 → 報告 → 検証 A の採否表。ここでオーナーの判断を待つ。
5. 検証 B → 報告 → マニフェストの承認 → 検証 C → issue の作業 5.4 の採否表。
6. 設定例、マニフェスト、集計コマンド、`PROGRESS.md`、`docs/`。既定の変更はオーナーの決定のあと。

## Invariants

- 判定は増やさない: 公開基準(重なり 0.03、独立サンプル 50、つながった窓)だけ。新しい量は数値で出し、"converged" などの語は
  使わない。上の「残す条件」は検証の進め方で、結果のファイルには書かない。
- 解析の数値: いまの経路の結果は変えない(golden はそのまま)。変わるなら `ANALYSIS_VERSION` を上げる。
- 状態のエネルギーは、その状態に設定した System のエネルギーに等しい(`test_evaluator_matches_setting_each_state`、
  `test_rest2_backends_agree` を新しい係数に広げる)。
- 頼まれていない自動の動作はない: どれも設定で、apo の計算は `confine_release` のときだけ。旗艦機能(plugin、adaptive lambda
  scheduling、REST2)は新しい経路でも働く。
- 出典: 実装の前にその出典を読み、規則と、出典が言わないところを `docs/configuration.md` に書く。issue の「初期値」は cuFEP 独自と書く。
- plugin の速度と実行時間は、追跡するファイルと GitHub に書かない。

## Verification

- CPU(Reference): 係数が等しいとき、いまのエネルギーと各原子の力に一致。中間の窓、複数の Fourier 項、improper、軸 0 件、REST2 on / off で
  直接の評価と高速の評価が一致。箱をまたぐ構造と格子ベクトルの平行移動で、エネルギー、力、拘束の座標、井戸が同じ。以前の結果の
  再解析、新しい経路の中断と再開(書き込みの各段階)、両脚の消去端が違うときの拒否。軸の選択は TYK2 67、A2A 37。LDDM: 既知の
  調和分布での係数 ½ と温度と単位、力の有限差分、剛体の一様回転、並進と回転の不変性、強い拘束の極限の解析式。受容体: 二状態
  モデルの符号(占有が等しければ 0、holo に多く apo に少なければ正)。
- GPU(`tests/gpu`、plugin): 同じ照合を運用の GPU で。差、環境、単位、許容値を結果に残す。
- 既定の設定では、記録の run と同じ System と条件を作る(`spikes/m52_same_system_as_an_abfe_record.py`)。
- run はコミットのイメージで(`spikes/run_frozen.sh`)。群の表は `spikes/m53_arms_of_a_ligand.py`、セットの表は
  `cufep benchmark report` と `spikes/m57_benchmark_repeats.py`。

## 記録

### 2026-12-12: 作業 1 と 2B の実装、既定の経路の照合、スモーク

- 実装(PR #36): Boresch の力の 2 分割と二面角の係数、回転軸の選択と軟化の力、経路 `LegPath`(表 S1 を参照表として持つ)、
  設定 `alchemy.restraint_schedule`・`alchemy.torsion_softening`・`lambda_schedule.mode: reference_table`、脚の `path.json`、
  サイクルの条件 `torsion_softening`、`sampling.record_torsions`(両脚、`site` の列として記録)、交換の追跡
  (`cufep.analysis.exchange_tracking`、群の表 `spikes/m62_exchange_tracking.py`)。
- 計画と違うところ: 追跡の数値はまだ脚の結果に入っていない(表のスクリプトで出す)。adaptive lambda scheduling と
  thermodynamic_length は、既定以外の経路ではまだ断る(検証 A の群は表の窓なので使わない)。Wu らの本文は無い
  (オーナー)ので、1–4 LJ の対照は出典からは作らない。
- 既定の経路の照合: この木に記録の設定を与えると、記録(`runs/bench3_tyk2_full_8465a80`、イメージ 8465a80)の ejm_49 の
  6 脚と同じ System と条件を作る(`spikes/m52_same_system_as_an_abfe_record.py`: 6 脚を比較、違い 0)。
- テスト: 変更箇所の単体テスト(alchemy、REST2、ねじれ、経路、スケジュール、設定、workflow、sampling、site、追跡)は通過。
  GPU テストは 99283eb で 87 passed、2 skipped(1 GPU)。経路の状態の GPU テスト 3 件(分割した拘束 + 軟化 + REST2 を
  stock OpenMM と plugin で、状態ごとの設定との一致、セルのベクトルだけ動かしたリガンド、厳しい Ewald 和との一致)は通過。
  全体の単体テストは bc2d68a で 1 件失敗(相対計算の状態を同じ関数で設定する箇所)、52fea24 で修正。修正後の全体は実行中。
- スモーク(イメージ dc2293b、ejm_49、1 反復、`staged` + `rotatable`、表の窓、本計算 0.1 ns。値は判定に使わない): 両脚とも
  plugin で最後まで走り、結合自由エネルギーまで出た。複合体脚 64 窓、溶媒脚 48 窓、軟化した項は 4 結合の 16 項。軟化を
  入れると両脚の値がそれぞれ十数 kcal/mol 下がる(溶媒脚 2.4、複合体脚 25.1)。結合自由エネルギーはその差が両脚で
  打ち消し合うことに依る。

### 2026-12-12: 作業 3 と 4 の実装、検証 A(ejm_49)の開始

- 検証 A の ejm_49(作業 1・2 の群: 対照、A〜D、逆開始 3 群、交換なし 2 群)を、イメージ ed20142 で開始した。その前に
  同じ連鎖を短い長さで通した(10 群とも最後まで走り、結合自由エネルギーまで出た。値は判定に使わない)。
- 作業 3(`restraints.type: lddm`、`restraints.force_constants: fitted`):
  - 座標は計画の「作れなければ」の側になった。OpenMM 8.4 には最適回転の Euler 角を与える力が無い
    (`OrientationRestraintForce` は 1 つの群の回転角を空間に固定した参照に対して拘束するもので、受容体に対する
    3 つの角ではない)。同じ 6 自由度を、受容体の原子群 3 つとリガンドの原子群 3 つの重心の間の Boresch の 6 座標
    (距離、角度 2、二面角 3)で取る(`CustomCentroidBondForce`)。座標の測度が Boresch と同じなので、解放項は既存の
    数値積分を使う。cuFEP 独自の点として `docs/configuration.md` に書いた。
  - 群: L0 = リガンドの全重原子、L1・L2 = 第 1・第 2 主軸の端の 1/3。P0 = リガンドに最も近い鎖の全 Cα、P1・P2 = その
    第 1・第 2 主軸の端の 1/3。どちらの端を先にするかは、準備した姿勢で重心の並びが直線から遠い方にする。長軸の端を
    先にすると、細長いリガンドでは L0–L1–L2 がほぼ一直線になり、すべての拘束に掛けている公開基準(3 点の |cos| > 0.9 が
    全フレーム)で拒否される(実装中にテストで見つけた)。TYK2 と ejm_31 の入力構造では θA 73°、θB 84°。
  - ばね: `selection: interactions` の MD(拘束なし)の `discard_ns` より後のフレームで、座標ごとに −RT ln p を最頻の
    ビンとその両側 4 ビン(幅 σ/2、つまり ±2σ)で、ビンの標本数を重みにして二次にあてはめる(最初は両側 2 ビンを同じ重みで
    あてはめていたが、短い実行で「極小が無い」と止まった。独立な 100 標本の 300 組で調べると、その規則は 2 組でばねが
    出ず、53 組で 0.4 倍未満か 2 倍超だった。新しい規則は 300 組とも 0.4〜2 倍の中)。`fitted` 以外では中心だけあてはめ、ばねは与えた 2 つの値。
    6 つの重心は、得られたばねの強さで公開基準(平らな角 10 kT、直線)に掛ける。
  - 多峰の分布: あてはめは最頻のピーク 1 つ。あてはめの記録に、分布の極大の数を入れた(`maxima`、判定には使わない)。
- 作業 4(`receptor_reorganization.mode: confine_release`):
  - W(`src/cufep/alchemy/receptor_restraint.py`): issue の初版の規則(リガンドの重原子から 0.6 nm 以内の残基、Cα 間距離
    と側鎖の χ 角、medoid、R = Q の 90 パーセンタイル、k = RT / max(Var(Q), 0.01))。cuFEP 独自の追加が 1 つ: 側鎖の
    末端が半回転で同じになる角(PHE・TYR・ASP の χ2、GLU の χ3)は周期 π で入れる(環の反転を別の構造にしない)。
    力は `CustomCVForce`。計画で未確認だった「plugin の上で動くか」は GPU テストで確認した(両バックエンドで、Context の
    エネルギーが座標からの値と一致)。
  - サイクル(`src/cufep/receptor_cycle.py`): 複合体脚は拘束用の MD から W を作って全窓に掛ける
    (`receptor_restraint.json`)。同じ反復に脚が 2 本増える: `receptor_holo`(準備した複合体、リガンドは完全に相互作用、
    姿勢の拘束なし。複合体脚の平衡化の終わりから)と `receptor_apo`(リガンドなしで複合体と同じに準備した受容体。
    複合体脚の設定で平衡化)。どちらも W の係数を 0 → 1 に動かす窓(既定 8)の交換と MBAR で、エンジンの脚として走る
    (再開、解析は他の脚と同じ)。結果は反復ごとに `dg_bind = dg_bind_confined + c_apo − c_holo` と 3 項。W を掛けた
    複合体脚に、同じ W の 2 項が無ければ結合自由エネルギーは出さない。
  - テスト: issue の二状態モデル(領域内の占有が holo 0.95、apo 0.5 → 補正は正で、厳密値と一致。占有が同じなら 0)を、
    解析と合成を通して確認。
  - 計画と違うところ: apo の平衡化は反復ごとに独立だが、holo の脚は複合体脚と同じ平衡化の終わりから始める。
  - 書いていない側の目での短いレビュー(作業 3・4 の差分、8266aef まで)で 4 件: (1) 受容体の脚が失敗しても警告だけで、
    コマンドが 0 で終わった(他の反復の平均が結果になった)。(2) 受容体の拘束や 2 脚の窓の照合が、書き込みの前ではなく
    ジョブの中で行われた(`--reschedule` で複合体脚の窓と標本を退避したあとに断る、など)。(3) 解析の設定が変わっても
    受容体の 2 脚の結果は作り直されず、古い解析の項が黙って合成された。(4) `cufep analyze` が受容体の脚を ABFE の脚として
    扱って止まった。4 件とも再現するテストを書いて 7862be2 で直した。誤った結合自由エネルギーが検査を通って出る経路は
    見つかっていない。
- 単体テスト全体は 7bc84e0 で 3 件失敗した。3 件ともテスト側の原因(拘束の解放に、拘束が入っていない終状態を渡していた
  2 件。CPU プラットフォームを複数スレッドのまま 2 回の評価を比べていた 1 件)で、e26ab7d で直した。
- 短い GPU 実行(作業中の木から、ejm_49、1 反復、本計算 0.05 ns、1 GPU。値は判定に使わない): LDDM の同期経路は準備から
  結合自由エネルギーまで plugin で走った。受容体サイクルは 4 脚(W を掛けた複合体脚、溶媒脚、`receptor_holo`、
  `receptor_apo`)が走り、結果に `dg_bind = dg_bind_confined + c_apo − c_holo` の 3 項が入った(検算で一致)。
  `cufep analyze` で受容体の脚の結果が出ることも確認した。
- 検証 A、ejm_49 の対照(イメージ ed20142、3 反復): −10.48、−10.76、−10.14、平均 −10.46、反復間の標準偏差 0.31
  kcal/mol(記録の 8465a80 は −10.03、−9.68、−8.37、平均 −9.36、標準偏差 0.87。実験値 −7.75)。平均の差 1.10 は、
  issue #26 で測った 1 計算のばらつき(標準偏差 1.6)から出る 3 反復の平均の差の標準誤差(約 1.3)の中。
  記録は `runs/i34_a_ejm_49_ed20142_control`。群 A 以降は計算中。
- 作業 2B の残り: 追跡の数値を脚の結果に入れた(`exchange_tracking`。ねじれを記録した脚だけ)。井戸はその脚自身の予備の
  軌跡(複合体脚は拘束用の MD、溶媒脚は平衡化のフレーム)から取る。群どうしを同じ井戸で比べる表は、これまでどおり
  `spikes/m62`(対照の予備の軌跡から井戸を 1 度作る)。
- GPU テスト全体: 7862be2 で 96 passed、2 skipped(1 GPU)。
- 検証 A、ejm_49 の群 A(逐次の拘束、表 S1 の窓 69 / 48、脚の MD の合計は対照と同じ。イメージ ed20142、3 反復):
  −9.87、−11.17、−9.49、平均 −10.18、反復間の標準偏差 0.88 kcal/mol(対照は −10.46、0.31)。複合体脚の隣の窓の
  重なりの最小は 0.080〜0.082(対照は 0.154〜0.157)。記録は `runs/i34_a_ejm_49_ed20142_A`。
- 交換の追跡(`spikes/m62`、井戸は対照の予備の軌跡から): ejm_49 で記録した 4 本のねじれは、複合体の拘束用 MD でも
  水中の平衡化でも井戸が 1 つずつしか無い。井戸間の遷移は、対照でも群 A でも両脚とも 0(定義上、数えるものが無い)。
