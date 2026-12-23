# 局所二面角 GaMD と ABFE・RBFE の精度比較
Status: In progress
Refs: main 092d9ef、docs/protocol.md、docs/configuration.md、docs/rbfe.md

## Context

現行の ABFE は既に REST2 を使う。ABFE は REST2 なし、現行の REST2、GaMD の 3 群、
RBFE は現行の REST2 と GaMD の 2 群を比較する。局所加速が有限長のサンプリングを改善し、
実験値との誤差を減らすかを調べる。精度の改善は未検証。既定値は変更しない。

## Approach

- [GaMD 原著](https://pmc.ncbi.nlm.nih.gov/articles/PMC4535365/)の下限方式と
  [局所加速](https://doi.org/10.1021/acs.jctc.3c00619)を使う。ABFE はリガンドと複合体の
  ポケット（0.4 nm）を別々に、RBFE は両脚で hybrid リガンド全体を加速する。対象は領域内の
  proper torsion。improper、姿勢拘束、水と膜は除く。ねじれ軟化と hybrid の λ 依存性を保つ。
- 新しい中間窓ごとに通常 MD 1 ns の最初の 0.1 ns を捨て、0.5 ps ごとに各領域のエネルギー V
  を採る。E = max V、k = min(1/(E − min V), σ₀/(SD(V) × (E − mean V)))、σ₀ = 6 kcal/mol。
  以後は固定し、ΔV = k max(E − V, 0)² / 2。校正時間と間隔は cuFEP の選択。
  中間窓がない、対象の proper がない、分散がゼロ、統計が非有限の場合は理由を付けて断る。
- [Replica exchange GaMD](https://pmc.ncbi.nlm.nih.gov/articles/PMC6747702/)を参考に、各段階を
  等分した脚の進行度 x に対し (1 − |2x − 1|) ΣΔV を加える（cuFEP 独自）。両端でゼロ。
  OpenMM CustomCVForce で力を与え、全候補状態で非線形項を評価する。
- sampling.gamd.enabled は既定 false。有効時は sampling.rest2.scale を 1 にする。
  他の群は現行の scale 1.5（ABFE pocket、RBFE perturbed）、または ABFE のみ scale 1 の対照。
  HREX と各群の自動窓配置、ABFE staged/rotatable、RBFE GCMC・末端反転・separated は維持する。

## Invariants

MD、圧力制御、MC、窓の重なり、交換、保存、MBAR に同じ状態のエネルギーを使う。
校正を推定から除外し、終端間の MBAR に追加の再重み付けは行わない。窓、係数、統計、
対象原子、開始配置を一緒に照合して再開する。無効時は旧計算と解析の数値を保つ。

## Verification

1. 設定・力、ABFE、RBFE、保存と再開、比較集計の順に検証する。直接評価と有限差分、
   合成系の真値と pymbar、旧データ、書き込み中断、CPU と GPU の全テスト、両バックエンドを確認。
2. 同じコミットの公式イメージ、GPU 1〜7、同じ入力、seed、反復 ID、辺の向きで実行。
   5 ns/窓。ABFE は ejm_49 と 4k の 3 群 × 3 反復、RBFE は ejm_55 → ejm_54、4o → 4e の
   2 群 × 1 回。**許可されたパイロットはこの 22 計算（44 脚）に限る。**
3. **ここで必ず停止し、全件比較の許可をオーナーに求める。** 全件の投入、予約、自動開始はしない。
   差分、原著との差、テスト、各予測・誤差・SD、boost の分布、ねじれと側鎖の配座、交換・往復、
   重なりと独立標本、障害と回復、残件と総 MD 見積もり、続行・修正・中止の提案を出す。修正後は再レビュー。
4. 明示的な承認後のみ TYK2（16 化合物・22 辺）、次に膜系 A2A（17 化合物・21 辺）。
   全 383 計算で、条件とコードが同じなら先行 22 計算を含む。実験値でパラメータを選ばない。
   主指標は ABFE の 3 反復平均の無補正 ΔG RMSE と RBFE の各辺の ΔΔG RMSE。標的別に
   MAE、平均符号誤差、中心化 ΔG RMSE、Kendall τ、Pearson R²、反復 SD または閉合誤差、
   対応付き bootstrap（2,000 回、seed 0、95% 区間）を報告。NOT RELIABLE も含めて、欠測を明記する。
   1 辺 1 回での比較の限界も示す。既存記録とは別に結果を保存する。マージと既定変更は別途判断。
