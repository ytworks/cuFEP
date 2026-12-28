# 既定値の比較前に行う GPU 結合試験

通常の 1 辺・1 分子の入力で、系の構築から HREX、MBAR に至る処理を確認する。
この短縮試験の ΔG、順位、水の受理率は[既定値の判定](plans/2026-12-29-binding-defaults.md)に使わない。

[Thrombin の入力を取り込み](../benchmarks/THIRD_PARTY/thrombin.md)、リポジトリ直下から新しい
ディレクトリを指定する。次のコマンドは YAML のみを作成する。

```bash
scripts/in_docker.sh python spikes/binding_smoke_plans.py runs/binding-smoke
```

| ファイル | 確認する条件 |
|---|---|
| `tyk2.yaml` | ejm_31 → ejm_46 の hybrid、BAR 最大 1 回、REST2 sidechains |
| `a2a.yaml` | 4b → 4e、POPC 二重膜中の複合体 |
| `jnk1.yaml` | 19b_charg → 19a_charg、+2 e、pH 7.2、自動の水からイオンへの変換 |
| `thrombin-W.yaml`、`thrombin-C.yaml`、`thrombin-G.yaml` | 同じ 5 → 2d pose 2 で Water-Swap（中心 H:189:CG）、GCNCMC、GCMC |
| `septop.yaml` | TYK2 の同じ辺で SepTop、両端それぞれの MD による拘束選択 |
| `holo.yaml` | Thrombin 6a、鎖 I、+1 e の自動対イオン、REST2 ligand、拘束選択 MD |

GPU 試験時は同じ作業ディレクトリで、`holo.yaml` のみ `cufep run`、残りは
`cufep rbfe run` にファイルを渡す。入力は YAML の場所からの相対パスで指定する。
結果は作業ディレクトリから見て `runs/binding-smoke/results/<名前>` に分かれる。
各試験には CUDA からデバイス 0 として見える GPU を 1 枚割り当て、stock OpenMM を使う。

各脚 1 反復、seed 20261229、2 fs。窓ごとに 0.2 ps × 10 回の平衡化と 40 回の本計算。
RBFE は 5 窓、ABFE は複合体 9 窓と溶媒 6 窓。拘束選択は 1 本 40 ps のうち先頭
10 ps を除く。Water-Swap と GCNCMC は 1 ps 間隔で 8 段階 × 4 ステップ。
これらは動作確認専用で、実運用の長さと異なる。

両脚の実際のバックエンド、拘束、補償イオン、試行・受理・棄却数、試料数と解析結果を残す。
短い切替で受理がなければ、受理経路は未確認とする。窓の非連結や拘束選択の失敗を記録し、
品質条件を外して値を出したり、短縮試験を系列全件の代わりに集計したりしない。
