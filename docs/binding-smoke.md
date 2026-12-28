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

## 窓がつながらないときの再検査

```bash
scripts/in_docker.sh python spikes/binding_smoke_plans.py runs/binding-dense --dense
```

最初の記録は残し、別の場所で該当する入力だけ再検査する。TYK2 は12窓と候補101点、
窓の前計算は平衡化1 ps と採取5 ps。JNK1 は32窓、SepTop は40窓。holo は両脚とも
21＋44−1＝64窓。膜と水交換の設定は変わらない。すべて短縮試験に限った値である。

最初の5窓では TYK2 複合体脚の BAR 不確かさが求まらず、JNK1 と SepTop は両脚で
推定できなかった。上記の別設定では3件とも完走した。holo は9/6窓で両脚が非連結、
64/13窓で複合体脚のみ有限の推定値を得た。Thrombin の GCNCMC では棄却した試行の
非有限な座標が次のゴースト水の更新に残る問題を確認し、新しい試行の座標を先に渡すよう変更した。
修正後は同じ5窓の GCNCMC で両脚を完走した。短縮した切替では本計算区間の挿入26回、
削除14回の受理はともに0。これだけでは実系での水交換の有効性を示せない。
