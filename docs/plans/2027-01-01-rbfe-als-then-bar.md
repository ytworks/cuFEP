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
   実験値に対する全43辺の ΔΔG MAE と RMSE が既存 w12 をともに下回れば、新 Stage 2 で
   3段階 λ と境界二面角を追加し、同じ43辺を新規計算。旧標的の seed は 20261118。
4. 両 Stage 2 を標的等重みの ΔG Kendall τ-b で比較。同値なら辺 MAE、RMSE、現行候補の順。
   新 Stage 2 に進まなければ現行候補を使用。選択を記録してから新標的を開封し、
   同じ版の候補と w12 で HSP90 Kung 19 辺と BRD4 ASH106 11 辺を計算（seed 20261229）。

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

## 先行1辺の照合

`spikes/alsopt/adopt-first.py` は、先行辺 `ejm_31~ejm_42` の両脚を読み取り専用で検査する。
ALS の最終値はステージ別の辞書、BAR の初回入力は配列なので、
`als.final_lambda.morph` と `bar_history[0].lambda` を丸めずに比較する。
照合は残りの辺の投入前に、`76960f4` の公式イメージと当時の `runs/` を使って行う。
出力は検査記録の JSON。計算、再解析、ファイルの更新は行わない。

```sh
scripts/in_docker.sh --image "$(cat runs/alsopt/image-id.txt)" \
    --mount "$PWD/runs:/work/runs:ro" env -u PYTHONPATH CUFEP_DATA=/opt/cufep \
    python -B spikes/alsopt/adopt-first.py
```
