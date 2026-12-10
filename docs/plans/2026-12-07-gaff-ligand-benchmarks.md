# リガンド力場を GAFF 2.11 にした ABFE・RBFE ベンチマークの測り直し
Status: Done (PR #31, merged into main as 773cb0f on 2026-12-09 without the GAFF code: the benchmark run method and the GPU fix of the water moves; the calculations stopped on the owner's word of 2026-12-09, defaults unchanged; the control of RBFE TYK2 is the record of `benchmarks/results/tyk2_rbfe` since PR #32)
Refs: this pull request; `docs/configuration.md` (`forcefield.ligand`); `docs/protocol.md` ("Systems");
`docs/plans/2026-11-30-abfe-accuracy.md`(ABFE の対照: 2026-12-03/04 の記録); `docs/plans/2026-11-28-rbfe-accuracy.md`

## Context

- オーナーの依頼(2026-12-07): リガンドに GAFF 2.11 を適用し、この力場の変更以外は既定値のままで、ABFE と RBFE の
  ベンチマーク(TYK2、A2A)を測り直す。
- いまのリガンドの力場は OpenFF 2.2.1(SMIRNOFF)、電荷は AM1-BCC。`forcefield.ligand` は SMIRNOFF のテンプレート生成器
  にしか渡らず、GAFF の名前を書くと準備の途中で止まる。
- オーナーの決定(2026-12-07): ABFE の対照は 2026-12-03/04 の記録(イメージ 8465a80、両セット 3 回 × 5 ns、
  `runs/bench3_{tyk2,a2a}_full_8465a80`)。RBFE はいまの既定で両セットを流した記録がないので、同じイメージで
  OpenFF の対照も流す。順序は ABFE(TYK2、A2A)、次に RBFE。GAFF の系が cuPotential で動くことも、この計画の範囲。
- 用語: **対照** = 力場だけ OpenFF 2.2.1 のまま、ほかは同じ設定の計算。**GAFF 側** = `forcefield.ligand: gaff-2.11`
  だけを変えた計算。

## Approach

- `forcefield.ligand` が `gaff-` で始まれば openmmforcefields の `GAFFTemplateGenerator` で(原子タイプは AmberTools の
  antechamber、足りないパラメータは parmchk2)、それ以外はいまの SMIRNOFF で、リガンドのテンプレートを作る
  (`make_forcefield`、`src/cufep/prep/forcefield.py`)。ABFE と RBFE のリガンドのパラメータはすべてこの関数を通る。
  電荷はいまと同じ、cuFEP が計算した AM1-BCC をそのまま使う。
- 既定値は変えない(`openff-2.2.1`)。知らない名前は、何も書く前に断る。
- 準備済みの系は力場ごとに別(`prep_made_from` と `edge_made_from` は `forcefield` 節を全部記録する)。

## Invariants

- 判定の基準は変えない。GAFF 2.11 は選べる値で、その出典(AmberTools、openmmforcefields)を `docs/configuration.md` に書く。
- 解析の数値は変わらない(`ANALYSIS_VERSION` はそのまま)。
- cuPotential と stock OpenMM の各状態のエネルギーが、GAFF のリガンドでも一致すること(`tests/gpu/test_gpu.py`)。

## Verification

- CPU: GAFF 2.11 のリガンドの System が、openmmforcefields だけで作ったものと同じエネルギーと同じ電荷になる。
  知らない名前は何も書く前に断られる。
- GPU: 両バックエンドの比較に GAFF 2.11 のリガンドを足す(ABFE の λ 状態と REST2 状態、RBFE のハイブリッドの状態)。
- 計算の前に、このコミットのイメージが OpenFF で ABFE の対照の記録と同じ系と条件を作ることを GPU なしで確かめる
  (`spikes/m52`)。
- 計算(このコミットのイメージ、順に): 0. 両セットで 1 化合物と 1 辺の短い試行(全脚が cuPotential で終わること)。
  1–2. ABFE TYK2、A2A の GAFF 側(対照の設定ファイルの `forcefield.ligand` だけを変える、3 回 × 5 ns)。
  3–6. RBFE TYK2 の対照と GAFF 側、A2A の対照と GAFF 側(1 辺 1 回)。GAFF の脚が cuPotential で失敗して stock OpenMM
  に回ったら、原因を報告し、cuPotential で動くように直して流し直す。
- 報告(数値のみ): ABFE は化合物ごとの 3 回平均(標準偏差)と Felis 論文の定義の統計(`spikes/m57`)、RBFE は辺ごとの
  ddG、辺 RMSE、中心化 dG RMSE、Kendall τ(`cufep benchmark report --protocol rbfe`)と REST2 で加熱される原子の数。
  どちらも cuPotential と stock OpenMM で走った脚の数。`benchmarks/results/` の記録は上書きしない。
- GPU: オーナーの指示(2026-12-07)で 4 枚(GPU 0〜3)、同じ日のうちに 8 枚(GPU 0〜7)。

## 記録

### 2026-12-07 実装と、計算の前の確認(コミット 1c288b3)
- CPU: `tests/unit/test_forcefield.py` の 5 件(GAFF 2.11 のリガンドの System が openmmforcefields の
  `SystemGenerator` と項ごとに同じエネルギー(1e-6 kJ/mol 以内)で、電荷は cuFEP が与えたもの; 作業ディレクトリが
  残る; 知らない名前は両方の設定で断られる)は、変更前のコードで 5 件とも落ちることを確かめた。
- GPU: 一式 103 passed(GPU 2 枚)。REST2 と RBFE のハイブリッドの fixture に GAFF 2.11 のリガンドを足した 16 件を含む
  (両バックエンドが各状態で密な Ewald 和と同じエネルギーの差を与える; replica exchange が両バックエンドで走る)。
  足した REST2 の fixture(水の中のトルエン)は、組んだままの箱では 1 つの水に 52,000 kJ/mol/nm の力があり、
  cuPotential での replica exchange が CUDA launch failure で終わった。OpenFF 2.2.1 でも GAFF 2.11 でも 2 回とも同じで、
  stock OpenMM で最小化した構造からは両方とも 2 回とも走った(`spikes/m58_gaff_rest2_on_the_plugin.py`)。
  計算の各脚は事前平衡化の初めに最小化するので、fixture を最小化した構造から始めるようにした。
- イメージ `cufep:1c288b3`: conda パッケージの一覧(320 行)は `cufep:8465a80` と同じ。
- このイメージは OpenFF 2.2.1 で、ABFE の対照の記録と同じ System と条件を作る(`spikes/m52`): TYK2 96 脚、
  A2A 102 脚、違い 0。
- 短い試行(イメージ 1c288b3、GAFF 2.11、1 回、平衡化 0.05 ns と本計算 0.1 ns、予備計算の窓 50 ps、事前平衡化と
  拘束の MD を短く、膜の平衡化 0.1 ns、ほかは既定): ABFE TYK2 ejm_31 と A2A 4e(膜)、RBFE TYK2 ejm_31~ejm_46 と
  A2A 4e~4b(膜)。4 つとも exit 0、8 脚すべて cuPotential(stock OpenMM に回った脚なし)。数値は長さが短いので
  結果としては扱わない(`runs/gaff_smoke_{abfe,rbfe}_{tyk2,a2a}_1c288b3`)。
- ABFE の GAFF 側: 対照の `resolved_config.yaml` と違うのは `forcefield.ligand` と出力先だけ
  (`runs/configs/gaff_arm_config.py`)。TYK2、A2A の順に実行中(`runs/gaff_abfe_{tyk2,a2a}_1c288b3`): GPU 0〜3 で
  始め、準備の途中で止めて、同じイメージと出力先で GPU 0〜7 で流し直した(続きから再開)。

### 2026-12-07 ABFE TYK2、GAFF 2.11(イメージ 1c288b3、16 化合物 × 3 回 × 5 ns)
- 96 脚すべて cuPotential、失敗なし、NOT RELIABLE なし(`runs/gaff_abfe_tyk2_1c288b3`、`spikes/m57`)。
- 3 回平均、Felis 論文の定義(対照 OpenFF 2.2.1、イメージ 8465a80 → GAFF 2.11): R^2 0.55 → 0.75、Kendall τ 0.43 → 0.78
  (95 % bootstrap 区間 [0.07, 0.76] → [0.53, 0.95])、offset b +1.04 → -0.68、offset 後 RMSE 0.88 → 0.64
  ([0.55, 1.12] → [0.46, 0.76])、offset 後 MAE 0.73 → 0.57、順序正解率 0.94 → 1.00(FEP+ 0.86, 0.81, 0.00, 0.47, 0.37,
  1.00; OpenFE 0.80, 0.68, 0.00, 0.59, 0.48, 1.00; Felis 5 ns × 3 0.69, 0.68, 0.04, 0.82, 0.56, 0.97)。平均符号誤差
  -1.04 [-1.46, -0.60] → +0.68 [0.36, 0.99] kcal/mol。1 回だけの計算の Kendall τ: 0.70, 0.00, 0.65(OpenFF 0.38, 0.23,
  0.47)。3 回の標準偏差の中央値 0.77(OpenFF 0.83)、最大 1.96(jmc_23)。
- 化合物ごとの GAFF − OpenFF(3 回平均の差): 16 のうち 15 が正(+0.68〜+3.08)、ejm_42 だけ -0.47; 平均 +1.72 kcal/mol。

### 2026-12-07 RBFE の順序(オーナーの指示: 対照は後回し、先に GAFF の結果)
- ABFE A2A のあと、RBFE は GAFF 側(TYK2、A2A)を先に、OpenFF の対照(TYK2、A2A)をその後に流す(GPU 0〜7)。
- GAFF 側の設定は `cufep benchmark run SET --tier full --protocol rbfe` が作るもの(セットの例の設定、全化合物、LOMAP の
  ネットワーク)と `forcefield.ligand` だけが違う(`runs/configs/gaff_rbfe_config.py`; 入力はイメージ内の同じファイル)。
  REST2 の加熱領域 perturbed、terminal flip、complex 脚の水の grand canonical moves、ダミーの結合項 separated、1 辺 1 回、
  5 ns。対照は `cufep benchmark run` そのもの。

### 2026-12-08 ABFE A2A、GAFF 2.11(イメージ 1c288b3、17 化合物 × 3 回 × 5 ns)
- 102 脚すべて cuPotential、失敗なし、NOT RELIABLE なし(対照で NOT RELIABLE だった 4m も基準を満たす)
  (`runs/gaff_abfe_a2a_1c288b3`)。
- 3 回平均、Felis 論文の定義(対照 OpenFF → GAFF): R^2 0.27 → 0.19、Kendall τ 0.37 → 0.32、offset b 3.94 → 2.87、
  offset 後 RMSE 1.73 → 1.68、offset 後 MAE 1.21 → 1.21、順序正解率 0.94 → 0.94(FEP+ 0.50, 0.59, 0.16, 1.08, 0.79, 1.00;
  Felis 5 ns × 3 0.55, 0.65, 2.74, 1.16, 0.88, 1.00)。平均符号誤差 -2.87 [-3.59, -2.07](対照 -3.94)。3 回の標準偏差の
  中央値 0.79、最大 1.75(4k)。
- 化合物ごとの GAFF − OpenFF: 平均 +1.07 kcal/mol、17 のうち 14 が正。

### 2026-12-08 RBFE の 1 回目(イメージ 1c288b3)で起きた失敗と、その修正(ae49535)
- RBFE TYK2(GAFF、GPU 0〜7)の 1 回目: 10 辺の複合体の脚が、ワーカーの起動時に `cudaErrorDevicesUnavailable`
  (水の grand canonical moves の GPU 処理、CuPy の初期化)で失敗した。11/30 の OpenFF の run(4eaee31、GPU 6 枚)でも 1 脚。
- 原因(run の MPS サーバーのログ): GPU 0 が MPS の上限(デバイスあたり 60 の client context)に達していた。そのとき
  GPU 1〜7 は 11〜16。GPU 0 の 58 の内訳は、GPU 0 のワーカー 8 本の 15 と、GPU 1〜7 のワーカーが 1 つずつ置いた 43。
  CuPy の `with cp.cuda.Device(n)` は終わりに前の device(スレッドに無ければ 0)を戻し、設定された device には context が
  できるため、複合体の脚のワーカーはどれも自分の GPU のほかに GPU 0 にも context を持った(`spikes/m59`、`spikes/m60`)。
  GPU が多いほど GPU 0 に集まる数が増える。
- 修正(オーナーの承認、2026-12-08): stand-in は自分の device を current にしてそのままにする(`on_device`)。GPU テスト:
  GPU 1 の stand-in は GPU 0 に context を作らない(修正前のコードでは失敗: 1 == 0)。ABFE は既定で CuPy を使わないので、
  1c288b3 の ABFE の結果はこの修正と関係がない。1c288b3 の RBFE の途中結果は使わず、RBFE(GAFF と OpenFF の対照)は
  ae49535 で初めから流す。イメージの conda パッケージは 1c288b3 と同じ。
- 標準 OpenMM に回った辺(CCMA、プラグインの積分器が解けない拘束): GAFF で 7 辺、OpenFF の 3 つの記録で同じ 5 辺(GAFF で
  増えたのは jmc_23~jmc_28 と jmc_27~ejm_46)。オーナーの指示(2026-12-08): いまは扱わない。

### 2026-12-08 ベンチマークを化合物ごとの設定ファイルにし、次の化合物を先に準備する(4b40bcb、c116bc3、b11bf48)
- オーナーの指示: バルクでも 1 化合物の実行(準備 → その化合物の計算)を守る。ベンチマークは化合物ごとの設定ファイル。
  それまでの `cufep benchmark run` は全化合物を準備してから計算を始め、その間 GPU が空いていた(1 回の実行あたり 10〜37 分)。
- `cufep benchmark configs` が化合物(RBFE は辺)ごとの設定ファイルを `<dir>/configs` に書く(セットの例の設定に
  `--settings` を重ねる; 出力先は絶対パス; 1 ファイルずつ丸ごと書き、索引を最後に書く)。`cufep benchmark run` がそれを
  そのまま流す。
- 4b40bcb のレビュー(オーナー経由、2026-12-08)の手順どおりに直した: セットのプロセスがロックを最初の検査から報告まで
  持つ; 書く前の検査をセットの全化合物(RBFE は全ネットワーク)に先にする; セットの記録を書く; 化合物は順に GPU で、
  それぞれ単独の実行と同じ処理(`_run(..., part_of_set=...)`)で流す; その間に CPU のプロセス 1 本が次の化合物を準備する。
  水の系は準備を全部、膜の系は電荷だけを先に準備し、膜の組み立て(`addMembrane` の緩和は GPU)はその化合物の番に行う
  (オーナーの選択: 計算条件を変えない)。P1 の 3 件(ロック、`--edge` の全ネットワークの検査、反復数のそろい)と P2 の
  5 件(tier・protocol の照合、絶対パス、アトミックな書き込み、準備に失敗した化合物の行、セットの timing.json)も直した。
- 確認: 順番をイベントで確かめるテスト(A の計算中に B が準備され、B は A の後にだけ始まる; B の準備が終わるまで B は
  始まらない)。短い GPU の実行(TYK2 の 2 化合物、長さを短く、1 回): 2 化合物目は 1 化合物目の計算中に準備され、1 化合物目が
  終わるとすぐ計算に入った(`runs/accept_pipeline_c116bc3`; 時間は記録しない)。化合物ごとの結果からまとめたセットの
  summary は、全体を 1 回で流した実行のものと同じ(`spikes/m61`: TYK2 ABFE 16 化合物、TYK2 RBFE 22 辺と 16 の dG)。
- レビュー用の設定ファイル(イメージ b11bf48): ABFE TYK2・A2A の GAFF、RBFE TYK2・A2A の GAFF と OpenFF の対照
  (`runs/benchmark_*_full_{gaff,openff}_b11bf48/configs`)。RBFE の GAFF と OpenFF のファイルは `forcefield.ligand` と出力先
  だけが違う。オーナーのレビューの後に流す。

### 2026-12-08 GAFF 2.11 の RBFE を止め、問いを「力場を変えると精度が上がるか」に改める
- RBFE TYK2 の GAFF 2.11(イメージ ede248d)は、22 辺のうち 4 辺まで終えて止めた(オーナーの指示: 今の計算は全て止める)。
  終わった 4 辺(kcal/mol、実験との差): 31→42 +0.26、31→44 +2.47、31→45 −0.66、31→46 +0.96(1 辺 1 回の値、
  `runs/benchmark_rbfe_tyk2_full_gaff_ede248d`)。この計画の GAFF 2.11 の計算はここまで。
- オーナーの決定(2026-12-08): 今の設定から、リガンドの力場を変えると精度が上がるかを確かめる。3 本、違いは
  `forcefield.ligand` だけ: 対照 `openff-2.2.1`(今の既定)、`gaff-2.2.30`(GAFF2 の最新 2.30、2025 年 10 月)、
  `openff-2.3.0`(OpenFF の最新リリース、2026 年 1 月; 3.0.0 は rc1 のみ)。電荷は 3 本とも AM1-BCC(sqm)、ほかも
  すべて今の設定。順番は RBFE TYK2 → ABFE TYK2 → RBFE A2A → ABFE A2A、各セットで対照 → GAFF2 2.30 → OpenFF 2.3.0。
  設定ファイルは流す前にオーナーが確認する。
- GAFF2 2.30 は AmberTools 26.0 の gaff2.dat にしかない。26.0 を入れられる openmmforcefields 0.16.0 は OpenMM 8.5.1 以上を
  要り、cuPotential の配布パッケージ 0.3.5 は OpenMM 8.4 向け(`openmm >=8.4,<8.5`。プラグインのソースは Apache-2.0 で
  公開されているが、新しい OpenMM でのビルドは試していない)。この検証では OpenMM を変えない: openmmforcefields の GAFF の
  生成器は、渡した gaff.dat から parmchk2 が書く frcmod の値だけでパラメータを付ける(0.14.1 以降)ので、26.0 の gaff2.dat
  を今の AmberTools 24.8 の parmchk2 に渡す。antechamber のデータ(原子タイプ、parmchk2 の表、BCC のパラメータ、32 ファイル)
  は 24.8 と 26.0 で同じファイル。
- 実装: `scripts/install_gaff2_dat.py` がイメージを作るときと CI で 26.0 のパッケージ(sha256 固定)から gaff2.dat を
  取り出す(1 行目が 2.2.30 であることを確かめる); `cufep.prep.forcefield.gaff_generator` が `gaff-2.2.30` にその dat を
  渡す。2.30 で 45 リガンドすべての frcmod が変わる(主に芳香環の improper、例えば `c -ca-ca-ca` 1.1 → 10.5 kcal/mol)。
- 確認: リガンドの系が、項ごとに、tleap が同じ 2.30 の dat と frcmod から作る系と同じで、2.30 で変わった improper 3 本が
  2.30 の値を持つ(`tests/unit/test_forcefield.py`)。GPU のバックエンド一致と、対照が今の設定どおりの系を作ることは、
  計算の前に確かめる。

### 2026-12-08 GAFF2 2.30 は AmberTools 26.0 のプログラムで(e7fc6e3 の独立レビュー)
- 指摘(再現つき): 同じ 2.30 の gaff2.dat を渡しても、AmberTools 24.8 の parmchk2 は一部の improper を 2.30 で加わった一般項
  `X -X -cc-X`(10.5 kcal/mol)に当て、26.0 の parmchk2 は 1.1 を当てる(例 `c -ca-ca-ca`)。原子タイプは 34 化合物すべてで
  同じ、frcmod は A2A の 17 化合物すべてとテストの分子で違い、TYK2 では同じ。e7fc6e3 の単体テストは基準も 24.8 の parmchk2
  で作っていたので捕まえられなかった。上の記録の「45 リガンドすべての frcmod が変わる」にはこの差が入っている。
- 直し方(オーナーの指示「まず進めて」): AmberTools 26.0 をイメージの別の conda 環境(`/opt/conda/envs/ambertools26`、CI も
  同じ)に入れ、`gaff-2.2.30` の antechamber と parmchk2 をその環境のものにする(gaff2.dat もその環境のもの)。
  `scripts/install_gaff2_dat.py` はなくした。電荷(AM1-BCC、sqm)、OpenMM 8.4、cuPotential は変えない。
- 確認: リガンドの系が、項ごとに、AmberTools 26.0 自身(antechamber、parmchk2、tleap)が作る系と同じで、`c -ca-ca-ca` は
  1.1 kcal/mol(e7fc6e3 の経路では 10.5 だった)。
- 確認(イメージ 172ef9f): unit 992 件、GPU 135 件(2 件は GPU 2 枚が要るので飛ばした)、CI 成功。独立レビュー: TYK2 と
  A2A の 45 リガンドすべてで、`gaff-2.2.30` の系の項が AmberTools 26.0 単独(antechamber、parmchk2、tleap)のものと同じ;
  電荷は openff-2.2.1、gaff-2.2.20、gaff-2.2.30 で同じ。以前からの性質: 外側の 2 原子が同じタイプの improper は、
  openmmforcefields と tleap で並べ方が逆(1 リガンドあたり 3〜5 本、パラメータは同じ; 入力の形で 0.02 kJ/mol、0.01 nm
  乱した形で最大 17 kJ/mol; GAFF のどの版でも同じ、#29 と同じ種類; この検証では変えない)。対照は記録と同じ系を作る
  (`spikes/m39` RBFE 6 脚、`spikes/m52` ABFE 12 脚)。設定ファイル: `runs/benchmark_rbfe_tyk2_full_{openff221,gaff230,
  openff230}_172ef9f/configs`(違いは `forcefield.ligand` と出力先だけ)。

### 2026-12-09 RBFE TYK2 の結果と、GAFF を外した PR
- RBFE TYK2(イメージ 172ef9f、22 辺、16 化合物、1 辺 1 回、`runs/benchmark_rbfe_tyk2_full_*_172ef9f`):

  | 指標 | 対照 openff-2.2.1 | GAFF2 2.30 | FEP+ | OpenFE |
  |---|---|---|---|---|
  | 辺 RMSE | 0.69 | 0.71 | 0.62 | 0.61 |
  | 中心化 dG RMSE | 0.59 | 0.76 | 0.47 | 0.59 |
  | R^2 | 0.80 | 0.65 | 0.86 | 0.80 |
  | Kendall τ | 0.68 | 0.60 | 0.81 | 0.68 |

  FEP+ の辺の値は公表された化合物の dG の差。GAFF2 2.30 は ejm_54、ejm_55 で実験から 1.4〜1.6 離れた(辺 42→54)。
  overlap は全脚で 0.03 を上回り、独立サンプルが 50 未満の窓は対照になく、GAFF2 2.30 の 3 辺にあった。
- オーナーの決定(2026-12-09): GAFF2 は以後流さない(ABFE、A2A)。PR #31 は流し方(化合物ごとの設定ファイル、次の
  化合物を先に準備)と水の移動の GPU 指定の修正だけにし、GAFF のコード(`forcefield.ligand: gaff-...`、知らない力場名の
  拒否、AmberTools 26.0 の環境、そのテスト、`spikes/m58`)は外した。計算はイメージ 172ef9f のまま続ける(OpenFF の経路は
  main と同じ: 系は記録と同じ、cuFEP の環境は 8465a80 と同じ 315 パッケージ)。続き: ABFE TYK2、RBFE A2A、ABFE A2A、
  それぞれ対照 → openff-2.3.0。

### 2026-12-09 OpenFF 2.3.0 を 11 辺で止める(オーナーの指示)
- RBFE TYK2 の `openff-2.3.0`(イメージ 172ef9f)は 22 辺のうち 11 辺で止めた(オーナー: 対照が良さそうなので一旦止める)。
  ABFE TYK2、RBFE A2A、ABFE A2A は流していない。
- 11 辺での実験との差(kcal/mol): RMSE は対照 0.56、`openff-2.3.0` 0.77、FEP+ 0.60、OpenFE 0.52(MUE 0.51、0.75、0.45、
  0.46)。11 辺のうち 8 辺で `openff-2.3.0` は対照より実験から離れた(大きいのは 47→31: 対照 +0.22、2.3.0 −0.88; 47→50:
  −0.44、−0.91)。`runs/benchmark_rbfe_tyk2_full_openff230_172ef9f`(止めた実行; 結果のまとめは書かれていない)。
- この計画の計算はここで止める。既定値は変えない(リガンドは `openff-2.2.1` のまま)。
