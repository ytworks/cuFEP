# PR #102　4e2ae5b の RBFE 精度検証計画（8 GPU）

Status: In progress (Stage 1a, PR #102)
Refs: [オーナーの最終改訂版](https://github.com/ytworks/cuFEP/pull/102#issuecomment-8222165932)、
[LFMiddle の修正と検証](2026-12-30-lfmiddle-review.md)、[水法の仕様](../rbfe-water.md)、
[RBFE の仕様](../rbfe.md)

## Context

既定の初期12窓（`w12`）に対する各機能の効果を、選抜6辺、旧標的の全43辺、
未開封の2標的30辺の順に調べる。対象は `codex/rbfe-grand-pilot` の
`4e2ae5b0c91c2e47f37a0bfb43b9d55b15e2d701`。旧版の Stage 0 と水法継続の承認は引き継がない。
Stage 0 の報告後、オーナーが **Stage 1a の水法先行4件と非水法18件** を承認した。
各段階の報告後に停止し、次段階の開始、各水法の継続、
組合せ、候補の選定と凍結、既定値の採否をオーナーが決める。

## Invariants

- PR 中は製品の既定値、最終 MBAR、`ANALYSIS_VERSION = 10`、重なり0.03、独立試料50、
  窓の接続性に関する判定を固定する。警告辺も集計し、水・膜・BAR の診断に新しい閾値を設けない。
- 各辺1反復。複合体・溶媒とも独立に初期12窓から配置する（`lambda_schedule.adaptive.legs: each`）。
  HMR、`hbonds`、通常 MD 4 fs、各窓で平衡化1 ns＋本計算5 ns、試料間隔2.5 ps。
  バロスタット周期は25歩。旧標的の seed は `20261118`。水切替の伝播歩数は通常 MD 時間に含めない。
- 新規計算は `backend: {name: cupotential, fallback: none}`。昇温から BAR の窓初期緩和10 ps、
  BAR、拘束 NPT、HREX、NCMC まで cuPotential LFMiddle を使う。stock OpenMM は
  エネルギー最小化と静的比較に限り、MD は0歩。`sampling.record_lrc` と事後 LRC 再重み付けは使わない。
- 流用単位は同一条件の両脚が完走した有向辺。新規計算には確認済みの `prep/` だけを実コピーする。
  旧前平衡化、窓、開始構造、チェックポイント、軌跡、別条件の溶媒脚は使わない。
  旧水法全版、旧 BAR、旧 Stage 1b・2（`stage2_bar5` と旧 `balanced` も含む）は参考資料に限る。

## Approach

### 公式イメージと実行単位

GPU 機の `/mnt/nvme/cuFEP/pr102-4e2ae5b0c91c/runs/` に `stage0`、`stage1a`、`stage1b`、
`stage2`、`stage3` を分ける。各段階の新規出力先は条件・標的ごとに一つとし、同じ出力先に
複数の `run` を同時投入しない。物性・精度計算は製品 CLI を通し、サンプラーを直接呼ばない。
全網の採点だけに対象コミットの `spikes/rbfe_grand_scores.py` の `score()` を使う。

`ID` は台帳の固定イメージ ID。`scripts/in_docker.sh` が設定する `/work/src` を検索パスから外し、
イメージ内の cuFEP を使う。`CFG` は対象標的の全網を定義した YAML、`DIR` は解析対象。

```bash
frozen=(env -u PYTHONPATH CUFEP_DATA=/opt/cufep)
scripts/in_docker.sh --image "$ID" "${frozen[@]}" cufep rbfe plan "$CFG"
scripts/in_docker.sh --image "$ID" "${frozen[@]}" cufep rbfe analyze "$DIR"
```

### Stage 0　CI・環境と流用台帳（新規 RBFE 計算0辺）

1. 2026年12月30日のオーナー指示により、対象 SHA の CI（`harness` と `unit tests`）を
   並行監視しながら Stage 0 を先行する。CI が失敗した場合は検証を止めて原因調査・修正に戻る。
   同じコミットのクリーンなソースと `docker/Dockerfile` で公式イメージをビルドする。
   CI URL、SHA、ローカルイメージ ID
   （`sha256:…`）、利用可能な manifest digest、採点モジュールのハッシュを記録する。公開はしない。
   既存の CPU 1,958件、GPU 160件、設定48通り、lint、ハーネス4件と合成回帰30項目の検証記録を紐付ける。
   合成回帰は Context 構築・MD を含まない。
2. GPU 0〜7の UUID と利用状況、NVMe の空き容量を確認する。イメージ内で
   `CuPotentialBackend.available()` を先に照合し、利用不可なら停止する。8台を渡し、
   各 `i` に対して次を実行する。終了コードに加えてプラグインの動作確認、stock の
   `static reference` を記録する。環境試験の水箱は cuPotential で1,000歩進める。

   ```bash
   scripts/in_docker.sh --image "$ID" --gpus 0,1,2,3,4,5,6,7 \
     "${frozen[@]}" cufep check-env --device "$i"
   ```

3. NVMe の原本を読取専用でマウントし、次の61辺・122脚の向き、実験値、両脚の完走、
   設定、解析版、ΔΔG ± SE、警告と集計を照合する。`rbfe analyze` は原本に `--write` を付けない。
   再集計ファイルは作業用の実コピーでのみ `--write` を使う。シンボリックリンクは禁止。

   | 流用元 | 対象 | 照合方法 |
   |---|---|---|
   | `3c78d37f317e` の `w12` | TYK2 22辺、A2A 21辺 | `rbfe analyze` と全網の `score()`。対照同士で Δτ = 0 を確認し、PR の標的別指標も照合 |
   | `0b0cbec` の `npt`、`boundary`、`lrc_hamiltonian` | 各6辺 | 最初の2条件は無補正、最後は計算中補正の主結果を `rbfe analyze` で照合。部分網は辺の誤差から MAE、RMSE を求め、警告も照合する。`score()` は使わない |

   `rbfe-initial-20261225/runs/rbfe_initial_3c78d37f317e/rbfe/<標的>/w12` と
   `pr102-0b0cbeceb9c0/runs/stage1a/reports/audit.json` を `/mnt/nvme/cuFEP/` から辿る。
   後者は `arms/` と `split/` を辺ごとに区別する。旧条件は stock で昇温・NVT・NPT、
   cuPotential で本計算した履歴を Stage 1a・2 に明記する。
4. `boundary` と `lrc_hamiltonian` は `record_lrc` のない新設定の解析用ディレクトリにも完走辺を
   コピーし、数値の一致と `inconsistent_edges` が空であることを確認する。旧水法は
   `ad9b6c4` の12件を個別に読み、現行版との混在拒否は既存の回帰試験
   `test_switching_edges_from_earlier_velocity_conventions_stay_separate` で確認する。
5. `prep.json` の `made_from` から求めた `prepared_systems_sha256` と両脚の記録を照合する。
   これは設定の短縮ハッシュなので、両リガンドと両脚の A/B の座標、箱、トポロジー、System XML
   も原本と個別に照合する。欠落や不一致なら再調製せず報告する。
6. `w12` の `network.json` から全有向辺・リガンドを固定し、実験値を丸めず `ligand,dg` の
   CSV に転記して `system.experiment` に明示する。新設5条件×2標的の `rbfe plan` で
   選抜6辺×5条件の30件のマッピング、窓数、BAR、各窓の設定と出力先未作成を確認する。
   表示外の設定は YAML と照合する。GCNCMC は瞬時 GCMC の試行数・バッチ数・間隔を
   持ち込まず、各1回・1件・25.6 ps に解決されることを確かめる。
   `grandfep_centre` を既存の複合体の入力に読取専用で適用し、選抜6辺の共通重原子の
   A/B 対応と中心番号を両水法で固定する。

CI・イメージ・8 GPU の記録、61辺の照合表、5条件の計画出力、水中心6件と未確認事項を提出する。
**オーナーの承認まで Stage 1a を投入しない。**

#### 2026年12月30日の照合記録

[CI](https://github.com/ytworks/cuFEP/actions/runs/52757125793) と並行して公式イメージ
`sha256:f0057820a6784e6727ea855c1955fec393f28b0f04d51b00beaed0ae9e098a46` を固定した。
8台で `check-env` が成功し、stock は静的参照のみ。61辺・122脚、調製ファイル1,159件、
全網の対照値、部分網の各辺の ΔΔG ± SE と警告が過去台帳と一致した。旧水法12件は独立に読み、
4件の混在拒否試験を確認した。新規 RBFE 計算は0辺。10設定で選抜30件と水中心6件を照合した。
詳細は GPU 機の上記作業先の `stage0/stage0.md` と `stage0/archives.json` に保存した。

旧窓初期化の記述を実記録に合わせて訂正する。旧122脚の `start_configs.npz` は全件
`start_configurations: walk`、`walk_ps: 5`。両脚の適応窓を独立に決めたため、
既に与えられた窓に使う10 psの緩和を一律に経たという扱いはしない。

### Stage 1a　単因子比較（新規22〜30辺、44〜60脚）

| 標的 | 水法の先行辺 | 残り2辺（右端は回帰監視） |
|---|---|---|
| TYK2 | `ejm_50~ejm_48` | `ejm_42~ejm_54`、`ejm_49~ejm_50` |
| A2A | `4a~4o` | `4d~4f`、`4f~4e` |

選抜6辺の `w12`、GCMC 無効の `npt`、`perturbed` の境界二面角を有効にした `boundary`、
`alchemy.ligand_lj_lrc: true` の `lrc_hamiltonian` を解析流用する。新設条件は次の一因子ずつ変える。

| 条件 | `w12` からの変更 | 新規辺 |
|---|---|---:|
| `swap` | `sampling: {gcmc: {enabled: false}, water_swap: {enabled: true}}` | 2 → 6 |
| `gcncmc` | `sampling: {gcmc: {enabled: true, ncmc: {}}}` | 2 → 6 |
| `bar` | `lambda_schedule.adaptive: {placement: bar, bar_iterations: 5, bar_window_ps: 1000.0, bar_exchange_ps: 0.8}`。連続 λ、全水 NPT と交互隣接 HREX。6回目の評価なし | 6 |
| `lambda_path_grandfep` | `alchemy.lambda_path: grandfep`（A 電荷 → LJ → B 電荷の3段階） | 6 |
| `rest2_index_square_h` | `sampling.rest2.schedule: index_square_h` | 6 |

先行4組は GPU `0,1` に TYK2 swap、`2,3` に A2A swap、`4,5` に TYK2 gcncmc、
`6,7` に A2A gcncmc。各コンテナ内は `0,1`、MPS は製品の自動管理に任せる。
承認後の TYK2 swap の例で、`OUT` は当該辺の `prep/` だけを配置した新規出力先。

```bash
scripts/in_docker.sh --image "$ID" --gpus 0,1 --detach --name "$NAME" \
  "${frozen[@]}" cufep rbfe run "$CFG" -o "$OUT" --gpus 0,1 --edge 'ejm_50~ejm_48'
test "$(docker wait "$NAME")" = 0
```

空いたペアに `bar`、`lambda_path_grandfep`、`rest2_index_square_h` の順で、各条件 A2A、
TYK2 の順に投入する。標的別に `--edge` を3回指定し、両脚を製品のスケジューラーに配分させる。
水法は各方式の先行2辺を下記の診断とともに報告し、**継続承認のある方式だけ**残り4辺を
標的ごとに `--edge` 2回で追加する。先行終了の方式を6辺集計に含めない。
`index_linear_h` の比較（追加6辺）と `region: pocket` での境界二面角あり・なし（追加12辺）は
オーナー指定時のみ実行する。

### Stage 1b・2・3　各段階で承認を待つ

| 段階 | 新規辺数 | 8 GPU への配分と判断 |
|---|---:|---|
| 1b | 0〜18 | 独立した機構が2つ以上残った時だけ、オーナー指定の最大3組合せを各6辺で新規比較する。条件×標的を2 GPU ずつ最大4並列。単独候補が一つなら省略 |
| 2 | 1候補37または43 | 1候補ずつ最大2候補。TYK2 に `0,1,2,3`、A2A に `4,5,6,7` を渡し、両コンテナ内で `cufep rbfe run` に `--gpus 0,1,2,3` を指定。全43辺を `w12` と比較 |
| 3 | 60 | 候補を一つ凍結してから初めて開封。HSP90 Kung 19辺は `0,1` に対照、`2,3` に候補。BRD4 ASH106 11辺は `4,5` に対照、`6,7` に候補 |

- 1b は例えば BAR＋境界二面角、そこに計算中 LRC を追加する組合せ、BAR と λ パス・REST2
  または通過した水法の併用を比較する。構成する単独条件との精度差と警告・ばらつきを示す。
- 2 は同一条件の6辺を解析用に実コピーし、新規の TYK2 19辺と A2A 18辺だけを `--edge` で指定する。
  `0b0cbec` の単独条件なら、旧6辺を解析用に実コピーして新37辺と結合するか、全43辺を
  新規に揃えるかを事前にオーナーが選ぶ。旧辺を `run` に渡さない。前平衡化履歴を区別する。
  A2A を含む両標的で重大な劣化がなく、総合で対照を上回る候補がなければ既定値を維持して終了する。
- 3 は対照 `w12` と凍結候補とも `4e2ae5b`、同じ `prep/`、seed `20261229`、新しい前平衡化で両脚を計算する。
  開封後の再選択・条件調整は禁止。4標的73辺について報告し、採用なら別 PR で既定値を変更する。
  標準経路は 30＋12＋37＋60 = **139辺・278脚**。各脚12窓換算で本計算16.68 µs、
  平衡化込み20.016 µs。追加窓、前平衡化、BAR、拘束 NPT、NCMC 切替は別集計とする。

## Verification

- 終了コード、両脚の結果、`equil.npz` の `made_with.initial_md_backend`、`backend`、`timestep_fs`、
  `notes`、`result.json`、`cufep.log`、`mps_log/` を突き合わせる。stock への切替、刻み変更、
  障害によるワーカー再起動や欠落があれば自動再投入せず、原因と影響範囲をオーナーに報告する。
  中断の再開は今回の同一条件・同一出力先で同じコマンドを使い、`--reschedule` は使わない。
- **水法先行2辺**では中心を `water_swap_site` / `gcmc_site` と照合し、複合体の `water_moves` で
  `lfmiddle-blocks-v1`、`grandfep_npt` で `lfmiddle`・`cupotential`・200 ps を確認する。
  平衡化は0.8 ps × 1,250区間。試料間隔625歩と区間200歩の最大公約数はバロスタット周期の25歩。
  各窓の試行数は平衡化時に Swap 625回、GCNCMC 313回、本計算時に各196回。
  切替は全79ブロックの前後に速度変換と制約投影を行い、越境は端点で判定する。完遂試行は
  79×40 = 3,160歩。`ncmc.by_phase`、`ncmc.reason_codes` と HREX の試行記録から、
  段階・方向・領域別の試行、完遂、採択率、棄却理由、仕事分布、水占有の時系列を報告する。
- Water-Swap はバルク分散補正を保ち、旧版 `ad9b6c4` からの採択率の変化と
  二重速度反転による偏りの可能性を占有数・ドリフト・順逆差から調べる。
  GCNCMC は局所球と全箱を分け、活性水密度とゴースト残数を追う。短い理想系試験だけで
  定常性を判断しない。A2A は膜前平衡化の `box_safety=1.3`、拘束中の COM 除去抑止、
  NPT 後のセル再検査（有限性とカットオフの3倍）、XY 面積、Z 高さ、体積、水密度を確認し、共通セルは各軸で平均箱の
  0.996倍、XY と Z の比と窓別ゴースト配分を記録する。
- 6辺は実験値（B−A）、予測 ± SE、符号付き誤差、対照との絶対誤差差、標的別・全体の MAE と
  RMSE（kcal/mol）、警告辺数、最小重なり、独立試料数、往復数、隣接交換率、BAR の終了理由と
  最終 λ を併記する。水法は `npt` とも比較する。両誤差の悪化と診断の改善の有無、標的ごとの
  改善、回帰監視辺と膜・水の挙動を判断材料にし、自動採択しない。
- 全網は `rbfe analyze` で `inconsistent_edges` と `not_run` が空で、全有向辺と全化合物が
  揃うことを確認し、サイクル閉鎖誤差 ± SE を記録する。`score(候補, 対照)` で標的別と標的等重みの
  ΔG Kendall τ-b（主指標）、中心化 ΔG RMSE、Spearman ρ、辺 ΔΔG RMSE、候補−対照の Δτ と
  95%区間（標的内で化合物を対応付けて2,000回、seed 0）を算出する。`not_reliable` と
  `few_samples` は重複を除いた警告辺数も示し、`md_ps` と `switching_steps` を分ける。
  cuPotential の実行時間や速度は追跡ファイル・コミット・GitHub に記録しない。
- 各段階で設定、ハッシュ、実行台帳、辺別 CSV、診断 JSON、日本語の報告書を保存する。
  進捗報告には新規完走辺と実験値の比較、全条件の集計、GPU の稼働状況、待機・失敗件数を載せる。
