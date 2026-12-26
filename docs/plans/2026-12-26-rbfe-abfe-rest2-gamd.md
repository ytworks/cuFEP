# RBFE・ABFE における REST2 と選択的二面角 GaMD の併用と精度比較
Status: In progress
Refs: PR #44、#39、#41、#42、#43、docs/{configuration,protocol,rbfe}.md、
2026-12-23-gamd-accuracy.md、2026-12-25-rbfe-initial-windows.md

## Context

調査基準は origin/main の d2fe912b2a01f69135640e07753b3e1c7ebd88b8。更新時は SHA と全設定を再照合する。
TYK2 と A2A で既定の REST2 に選択的二面角 GaMD を加え、全件の対実験 RMSE を過去の保存値と比較する。
中間状態の配座遷移が改善する可能性と、過度の加熱で重なりや精度が悪化する可能性の両方を検証する。
既定化の可否と値は検証後にオーナーが決定する。

## Approach

検証時の実効設定差はこの一項目だけとする。

```diff
 sampling:
   gamd:
-    enabled: false
+    enabled: true
```

| 変更箇所 | 実装と試験 |
|---|---|
| common_problems、check_state、progress | 一律の排他を状態・経路・倍率の検証に変更。端点、中間窓、校正、既存の非対応設定を検査 |
| factory、hybrid、build_leg、alchemical_leg、install_gamd | 加熱領域と結合グラフから実際の proper torsion を追跡。移動済みのゼロ項、improper、拘束を除外 |
| region_energies、calibrate、weighted_boost | REST2 適用後の対象窓ごとに校正。試料を推定から除外し E と k を固定 |
| adaptive_schedule、cross_energies、add_bias、両方式の reduced_potentials | 既存フレームを含む交差評価で対象窓の非線形ブーストだけを一度加算。Context を復元 |
| freeze、validate、check_reuse、LegSpec、checkpoint、restore | 併用のみ状態 ID、開始構造、校正・領域・基底の識別情報を拘束し誤再開を防ぐ |
| worker、MC、HREX、MBAR、解析 | 交換前の状態割当で同じ Hamiltonian を使う。既存推定器に再重み付けを追加しない |

脚の進行度 x=(段階番号+段階内 λ)/段階数、w=2 min(x,1−x)、s=1/rest2_scale=1/(1+0.5w)。
RBFE は z=x、ABFE は参照表上の t を使い z=1−t。段階境界で x=0.5、s=2/3、w=1。
discharge 終点と vanish 始点は同じ係数・同じ状態 ID を一度だけ使う。
RBFE の group 4 には非加熱の proper も入る。3 結合のグラフ、全 4 原子の所属、周期性、
位相、多重度、dummy 端での切替を調べる。固定項は両列、軟化項は 0 から元の項、
加熱項は group 3、5、7 の倍率適用前の値を基底に入れる。

```text
V = (1-z)(C0+s H0) + z(C1+s H1)
E = max(V), k = min(1/(E-min(V)), sigma0/(sd(V)*(E-mean(V))))
k_eff = w k
U_i = U_base,i + sum_r k_eff,i,r max(E_i,r-V_i,r,0)^2/2
F_i = F_base,i - sum_r k_eff,i,r max(E_i,r-V_i,r,0) F_V,i,r

load(frame including box, velocities and water mask)
try:
    refresh_neighbors()
    base = evaluate_existing_groups_except_9()
    basis = read_basis_once()
    for i in targets:
        V_i = reconstruct(basis, z_i, s_i)
        u_in = beta * (base_i + boost(V_i, E_i, k_eff_i) + applicable_pV)
finally:
    restore(source_state)
```

内部単位は kJ/mol、mol/kJ、nm。σ₀=6 kcal/mol（換算係数 4.184）。両端で s=1、boost=0。
各中間窓は λ、REST2、水移動を維持してブーストだけを切り、1 ns 校正の冒頭 0.1 ns を除外し
0.5 ps 間隔で記録。追加窓も独自に校正し、同じノードの係数は再利用。開始時の位置、箱、
速度、マスクと校正の対応を保存する。途中で外れた窓も費用に含める。

RBFE の ΔΔG(A→B)=D_complex−D_solvent。逆向きは合成系で検証。末端反転は全 U の差を使う。
GCMC は事前 NPT 後の固定箱、298.15 K、TIP3P の μex=−6.09 kcal/mol、V°w=0.030345 nm³。
B=βμex+ln(Vsphere/V°w)。球内実水数 n で一次選別の対数比は挿入 B−ln(n+1)−βΔU′、
削除 ln(n)−B−βΔU′。二次は −β(ΔU−ΔU′)。水だけの変更では Δboost=0。
全系の実水数はマスクの和。共通の μ と温度なら交換時に μN は相殺する。
交換の対数比は u_i(X)+u_j(Y)−u_j(X)−u_i(Y)。状態間のブースト差が両配置で同じ時だけ相殺する。

ABFE の拘束は複合体の段階内で付加しブースト対象外。軟化項は z s 倍。
M=RT(f_last−f_first)、C=−RT ln〈exp(−βΔUtail)〉coupled、D=M−C。
標準状態での拘束解除 R°=−RT ln(8π²V°/Zrest)。ΔG_bind=D_solvent−D_complex−R°。

## Invariants

- 通常・単独・旧データの挙動、既定 YAML、例、CLI、ベンチマーク定義、解析版 10 と golden を維持。
  既定側の計算、延長、再開、欠損補完、既存軌跡の再解析、指標の再算出は 0 件。保留中の ABFE 186 件も再開しない。
- 全設定を上書き解決後と投入直前に型・配列順を含め照合。保存先・ID は別管理。main と実装の通常設定は差ゼロ。
  併用の差が上記 1 キー以外なら投入を止めて報告する。事前に保存済みの入力、実験値、向き、対象、環境、
  解析定義を照合し、実効差と未使用項目を区別。未確認・欠測・条件違いなら比較を保留する。
- adaptive、各段階候補 101、上限 100 窓/脚、HREX 2.5 ps、平衡化 1 ns/窓、seed 20261118、MBAR。
  ff14SB、TIP3P、OpenFF 2.2.1、AM1-BCC、298.15 K、4 fs、調製、膜、圧力、出力、精度、復旧と乱数派生も維持。
- RBFE は両脚 each、stage 0.04、初期 [0,.09,.18,.27,.36,.45,.55,.64,.73,.82,.91,1]。
  1.5 perturbed（初期最大 1.45）、GaMD は全ハイブリッドリガンド、5 ns/窓、1 回。
  複合体のみ GCMC 4 ps ごと 2500 試行、terminal_flip ON、separated、lrc none。0.5 は強制しない。
- ABFE は staged v2、複合体 21+44−1 窓（pair 0.30）、溶媒 5+9−1 窓（stage 0.18）。
  1.5 pocket、GaMD はリガンドと複合体のみ別領域の 0.4 nm ポケット、10 ns/窓、3 回。
  GCMC と relocation_mc は OFF。Boresch、interactions、rotatable、lrc reweight。

## Verification

合成系で解析解、有限差分、全窓直接評価、詳細釣り合い、MC 棄却復元、pymbar、追加窓、中断再開を検証。
既存の判定基準を維持。既存ベンチマークの再集計試験は除外する。

```bash
scripts/lint.sh
scripts/in_docker.sh python -m pytest -q tests/unit/test_{config,rbfe_config,gamd_config,gamd_force,gamd_legs,gamd_sampling,gamd_runs,gamd_diagnostics,rest2,paths,rbfe_hybrid,rbfe_gcmc,gcmc,terminal_flip,schedule,sampling,rest2_gamd*}.py
scripts/in_docker.sh --gpus 0 cufep check-env
scripts/in_docker.sh --gpus 0,1 python -m pytest tests/gpu -q
```

| 方式 | 標的 | 件数 | 過去 RMSE（kcal/mol） | 併用 | 差（併用−過去） | 条件と出典 |
|---|---|---:|---:|---|---|---|
| RBFE | TYK2 | 22 辺 | 0.652 | 先行辺実行中 | 未確定 | #43 full.json の scores.w12 |
| RBFE | A2A | 21 辺 | 1.556 | 順番待ち | 未確定 | #43 complete_arms.scores.w12（通常欄は 2 辺） |
| ABFE | TYK2 | 16 化合物 | 1.18（参考） | 順番待ち | 比較不可 | #39 5 ns・旧環境 |
| ABFE | A2A | 17 化合物 | 4.18（参考） | 順番待ち | 比較不可 | #39 5 ns・旧環境 |

RBFE は全有向辺の ΔΔG。runs/rbfe_initial_3c78d37f317e の w12 を照合する。固定用 11 窓は未使用。
ABFE は各 3 反復平均の未中心化 ΔG_bind。GPU ホストの runs/benchmark_{tyk2,a2a}_full_i37-bb37263
で全件完了と 5 ns を確認した。10 ns 同条件の保存値がなければ併用の対実験 RMSE だけを報告する。
初期 9 窓、GaMD 単独、成功例の部分集合は対照にしない。平均合わせは化合物別の相対精度に限る。
失敗、警告、SD、SE、overlap、有効標本数、往復、閉合、拘束補正、水占有率は記録の範囲で報告する。

新規は併用 43 辺＋33 化合物×3 反復、両脚 284 件。各群の先頭を一度だけ含める。
脚ごとの MD（ns）は事前 MD＋0.005×初期窓数＋（複合体 1、溶媒 0.05）×予備計算窓数
＋校正窓数＋（1＋本計算 ns）×最終窓数。各群の先行分の両脚・全反復で工程別 MD 量を記録し、
確保 GPU 数×全経過時間×群の件数を GPU 時間の概算とする。並行処理は重複計上しない。
全件が先行分と同じ負荷と仮定した概算で、確保中の待機も含む。記録は各群の非公開の
`pilot_cost.json` に限る。先行分を中断・再開したときは部分的な計時から外挿しない。
全設定、両バックエンド、再開試験、独立レビューと全件比較表を完了条件にする。過加熱、実効条件の差、
再開の不整合があれば原因を記録し、問題のある併用ジョブを停止・隔離する。撤回時は併用実装のみを戻し、
従来の単独使用と保存データを維持する。

### 2026-12-26 の検証

CPU の小規模試験で実際の校正、再開、保存済みの脚の設定検査まで通した。別の反復に
結果一式をコピーした場合は再開時と結果集約時の両方で拒否した。GPU 試験は 142 件通過。
初回の CPU 検証環境に設定資料がなく失敗した既定値照合 2 件は、同じ資料を配置して再試験で通過。
過去の 10 ns の保存設定のうち確認できたものは各 1 反復。#39 では両標的とも 3 反復、
5 ns/窓で、OpenMM 8.4.0。#43 の保存イメージでは OpenMM 8.6.1、cuPotential 92c0a4f を確認した。

投入前に固定イメージで次の照合だけを行う。通常設定の経路では入力と設定だけを読む。

```bash
export IMAGE=cufep:681a3bc4858d
spikes/run_frozen.sh python spikes/rest2_gamd_jobs.py --main-source runs/main-d2fe912 --id 681a3bc4858d
```

`--run --image <Docker image ID> --phase full` を加えた場合のみ、4 群の先頭 16 脚を順に扱う。
設定、実際のバックエンド、刻み、窓、校正、解析、全反復を検査してから残り 268 脚を処理する。
途中停止時は当該群の起動記録を調べ、同一実行の未完了分だけ `--only <方式/標的>` と
`--phase pilot` または `--phase remaining`、`--resume` を明示する。自動再投入は行わない。
各群の全件が揃ったかは `spikes/rest2_gamd_report.py` で確認し、実行先の
`comparison.json` と `comparison.md` に数値または保留理由を残す。

### 2026-12-26 の投入記録

実行 ID は `681a3bc4858d`、イメージは
`sha256:4a7870aedc758e089b51a472d0ca24df8eafd96f46bea073583625eaf9f2568b`。
固定イメージの環境検査と両バックエンドの併用試験 4 件を通過。main は d2fe912 のまま。
通常設定は差ゼロ、併用は 1 キー差。RBFE 44＋42 脚、ABFE 96＋102 脚、既定条件 0 脚、
ABFE の GCMC 有効 0 脚。先行辺 ejm_31 → ejm_42 の溶媒脚と複合体脚の起動を確認した。
`runs/rest2_gamd_681a3bc4858d.log` に進行を、同名ディレクトリの `origin.json` に条件を保存。
全件の完了と精度は未確認。

GPU 側の #43 旧版には A2A の `complete_arms` がない。両標的の w12 の `summary.json` と
実行元の `origin.json` が手元とバイト単位で一致したため、手元に保存された #43 最終版
`runs/rbfe_initial_3c78d37f317e/full.json`（SHA-256
`f05b5bae95d994a96122987baa5a88abd6192b64c7d02212b48cc998d24b6acb`）の値を採用。
投入前の GPU 側で `main_snapshot`、通常・併用の `snapshot` を照合し、M・A・B、入力、
環境を手元の `runs/preflight_681a3bc4858d.json` に取得した。これはキュー一覧とは別の記録。
`rest2_gamd_local.py --preflight` で 43 辺の保存値と照合し、投入前に
`runs/reference_681a3bc4858d.json` を固定。起動後の `origin.json` にも全項目が一致した。
GPU 側では A2A の差が保留となる。終了後、今回の `comparison.json` を手元にある同じ ID の
`origin.json` と並べ、次のコマンドで `local/comparison.md` を作る。過去の集計は行わない。

```bash
scripts/in_docker.sh python spikes/rest2_gamd_local.py runs/reference_681a3bc4858d.json \
  --import-results runs/rest2_gamd_681a3bc4858d
```

### 2026-12-26 の中間報告と FEP+ 比較

オーナーの指定により、FEP+ との比較は化合物別 ΔG と順位を中心に報告する。
標的ごとに同じ化合物の実験平均にそろえ、#43 の最終版にある `dg.w12` の予測と指標を使う。
保存済みの `dg.fepplus` と公表値についても化合物 ID、実験値、平均合わせ後の予測を照合する。
全件が揃った方式・標的だけ併用の列と差を示す。過去の予測から指標を再算出しない。
以下の数値は併用計算中に確認した比較対象。誤差の単位は kcal/mol、角括弧は 95% 区間。

| 標的 | 化合物数 | 手法 | ΔG RMSE [95% 区間] | MAE | Kendall τ-b | Spearman ρ | r² |
|---|---:|---|---:|---:|---:|---:|---:|
| A2A | 17 | REST2 初期 12 窓 | 1.521 [0.683, 1.990] | 1.182 | 0.691 | 0.843 | 0.573 |
| A2A | 17 | FEP+ | 1.082 [0.585, 1.403] | 0.793 | 0.588 | 0.730 | 0.502 |
| TYK2 | 16 | REST2 初期 12 窓 | 0.524 [0.355, 0.638] | 0.441 | 0.700 | 0.853 | 0.828 |
| TYK2 | 16 | FEP+ | 0.475 [0.279, 0.628] | 0.371 | 0.812 | 0.929 | 0.862 |

A2A では REST2 の τ が高く、FEP+ の RMSE が小さい。4a と 4o の誤差はそれぞれ
REST2 が +3.782、+3.277、FEP+ が +2.419、+2.073。TYK2 では FEP+ の RMSE が小さく τ も高い。
#43 の `dg_differences["fepplus - w12"]` に保存された RMSE 差（FEP+ − 初期 12 窓）は
A2A で −0.440 [−0.685, 0.049]、TYK2 で −0.049 [−0.183, 0.080]。両方とも区間は 0 を含む。

#### 補足資料　RBFE の ΔΔG

| 標的 | 共通辺 | 手法 | RMSE | MAE | Kendall τ-b |
|---|---:|---|---:|---:|---:|
| TYK2 | 11 | REST2 初期 12 窓（#43 保存値） | 0.690 [0.449, 0.889] | 0.590 | 0.564 |
| TYK2 | 11 | FEP+ Bennett | 0.580 [0.273, 0.813] | 0.436 | 0.636 [0.208, 0.959] |
| TYK2 | 11 | FEP+ CCC | 0.578 [0.293, 0.810] | 0.445 | 0.636 [0.208, 0.959] |
| A2A | 10 | FEP+ Bennett | 1.416 [0.968, 1.807] | 1.269 | 0.156 [−0.514, 0.707] |
| A2A | 10 | FEP+ CCC | 1.394 [0.969, 1.757] | 1.258 | 0.200 [−0.436, 0.750] |

TYK2 の共通辺では公表 2 手法の RMSE が保存済み REST2 より小さく、τ は高い。
区間は広く、これだけで差の確実性は判断できない。A2A の #43 の共通辺集計は 2 辺で、
上表の 10 辺には適用できない。A2A 全 21 辺と TYK2 全 22 辺の保存済み τ は各 0.610 と 0.555。
全辺の指標と共通辺の指標を引き算しない。

- [公表データ](../../benchmarks/README.md) の選択済み SDF レコードで両端を照合。
  `edge_predictions_*_out.csv` の Bennett とサイクル閉合補正後の CCC は B−A に合わせ、
  逆向きの SE は符号を変えない。実験値は同じ `ligands.csv` の差を使う。
- 化合物別比較は TYK2 16 件、A2A 17 件。公表 FEP+ は相対法のため実験平均にそろえる。
  併用 RBFE は全辺からの最尤推定、併用 ABFE は 3 反復平均を用いる。全組合せのペア RMSE、
  Kendall τ-b、Spearman ρ、Pearson r と r² も表示。新規値と公表予測の 95% 区間は
  2,000 回の復元抽出。差は同じ対象を抽出し、平均合わせは毎回行う。ネットワークには
  共有化合物があるため、対象の構成に対する感度として読む。
- 旧 5 ns の #39 は `reference_5ns/{tyk2,a2a}/` の `resolved_config.yaml` と
  `benchmark_report.{md,csv}` をハッシュで照合。旧 ABFE と公表 FEP+ の平均誤差除去後の
  RMSE、順位相関は当時の保存済み両列を参考表に転記。新規 10 ns の精度差には使わない。

```bash
scripts/in_docker.sh python spikes/rest2_gamd_local.py runs/reference_681a3bc4858d.json \
  --preview runs/rest2_gamd_681a3bc4858d
scripts/in_docker.sh python -m pytest -q tests/unit/test_rest2_gamd*.py tests/unit/test_harness.py
```

中間報告は実行ディレクトリの `preview/`、取り込み後の報告は `local/`。
`ligands.md` に化合物別 ΔG の集計表と全化合物の実験値・予測・誤差を並べる。
`edges/` に ΔΔG の図表を分ける。ABFE の未中心化 ΔG_bind は別に評価する。
`accuracy.html` は実験対予測の散布図と符号付き誤差、記録のある SE と SD、
指標と差を含み単体で開ける。`metrics.csv`、`predictions.csv`、`accuracy.json`、
各図の PNG と SVG も保存。詳細な脚別診断は `local/comparison.json` に残す。
