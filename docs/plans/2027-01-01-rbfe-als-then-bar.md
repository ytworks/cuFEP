# ALS の窓追加後に LambdaOpt で窓位置を調整する
Status: In progress (implementation and Stage 1, PR #102)
Refs: [PR #102](https://github.com/ytworks/cuFEP/pull/102), [RBFE accuracy](2026-12-30-rbfe-accuracy-4e2ae5b.md), [LambdaOpt](https://github.com/deGrootLab/GrandFEP/blob/5e94f82e10c657dbeccace07fe3febd077828524/grandfep/mdrun/lambda_opt.py)

## Context
既存の BAR は初期窓数を保つ。各脚の重なりから ALS が必要な窓を追加し、その配置から
連続 λ の最適化を始める選択肢を設ける。二手法の直列適用は cuFEP での検証案。

## Approach
1. RBFE の adaptive に `placement: als_then_bar` を追加。ALS の最終 λ 配列を
   全精度で BAR に渡す。窓を追加しなかった場合も BAR を行う。座標と試料は渡さない。
2. 両段階の設定と履歴、追加窓数、MD 量を保存し、既存方式との取り違えを再開前に検出。
3. 現行 Stage 2 は継続。新 Stage 1 は w12 の窓配置だけを変更して TYK2 22 辺、A2A 21 辺。
   全43辺の ΔΔG MAE または RMSE が w12 より小さいかを記録する。改善の有無にかかわらず
   Stage 2 の3候補をすべて計算する。旧標的の seed は 20261118。
4. 現行の3段階 λ＋境界二面角＋BAR に、境界二面角のみと、3段階 λ＋境界二面角＋
   ALS → BAR を追加する。境界二面角のみは Stage 1-a2 の TYK2 22辺と Stage 1a の
   A2A 3辺を流用し、残りの A2A 18辺を計算する。流用したうち各標的3辺の前平衡化は
   旧版の OpenMM。ALS 併用は TYK2 22辺、A2A 21辺を新規計算する。
5. 3候補を標的等重みの ΔG Kendall τ-b で比較する。同値なら全辺の MAE、RMSE が
   小さい順とし、完全同点では現行、ALS 併用、境界二面角のみの順を優先する。
   判定は丸める前の値で行う。w12 との優劣にかかわらず首位を Stage 3 に進める。
6. 事前に全計算設定を表示し、選択を記録してから新標的を開封する。起動時に設定を照合し、
   同じ版の首位候補と w12 で HSP90 Kung 19 辺と BRD4 ASH106 11 辺を自動計算する
   （seed 20261229）。承認待ちは設けない。

## Invariants
既定の overlap と単独 BAR、固定窓、MBAR と解析 v10 は維持。実験値による判断は検証用の
集計に限定し、製品に組み込まない。異なる条件の前平衡化・試料は共有しない。

## Verification
公式イメージで ALS の窓追加あり・なし、飽和、BAR の早期終了・上限、履歴破損、
再開、溶媒脚の配置共有、3段階 λ と境界二面角の併用を確認する。既存 CPU と GPU 試験、
lint、開発用検査も実施。各段階で両脚の結果、警告、窓数、λ、診断と入力の対応を照合する。

## [レビュー 8259497195](https://github.com/ytworks/cuFEP/pull/102#issuecomment-8259497195)

ALS の開始前に本脚と全水 NPT の回復後の刻み幅を検査する。ALS の並列処理が
終わったら単一 GPU に戻し、残りの枠を返す。再開時は ALS の刻み幅が設定値以下で、
独立の全水 NPT を持つ通常 GCMC 複合体脚以外では BAR と同じであることを求める。
重なりの NaN は不足として扱い、無限大を拒否する。

GaMD 使用時は ALS の内部窓と本計算の最終窓で独立に較正し、BAR は通常の NPT で行う。
溶媒から複合体へは両較正を渡さない。再開時には設定、較正記録、MD 量を検査する。
本検証の設定では GaMD を使わない。修正前に開始した TYK2 の先行1辺は、
修正版で履歴、刻み幅、MD 量と結果の互換性を照合してから集計する。
