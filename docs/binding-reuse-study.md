# Thrombin 全21辺で溶媒脚の転送前後を比較する

**同じ複合体脚から、転送元の溶媒脚を引いても、転送先の溶媒脚を引いても同じ ΔΔG が得られるか**を調べる。
[既定値の比較計画](plans/2026-12-29-binding-defaults.md)の overlap 群の試料を使う。
この照合のために追加する本計算は **0 脚**。別に採取した溶媒試料によるばらつきや、水移動の精度はこの比較からは分からない。

| 条件 | 複合体脚 | 溶媒脚 |
|---|---|---|
| O-N | 水移動なしの NPT | 全21辺を計算し、4群の転送元にする |
| O-H | Water-Swap、中心 `H:189:CG` | O-N から直接転送 |
| O-W | Water-Swap、自動中心 | O-N から直接転送 |
| O-G | GCMC | O-N から直接転送 |
| O-C | GCNCMC | O-N から直接転送 |

全群で同じ有向21辺、各1反復、seed 20261118、stock OpenMM、hybrid、REST2 perturbed 1.5、
脚ごとに初期12窓、各窓5 ns。転送元は O-N、既定値の精度比較の対照は O-G と区別する。
5群を個別に走らせると210脚、共有すると複合体105脚と溶媒21脚で計126脚。
省く84脚は初期窓の本計算で 5.04 µs に相当する。追加窓、平衡化、切替の積分は別に集計する。

## どこまで確認したか

全21辺の入力と5群の転送計画を生成した。実系で済んだのは[調製とエネルギー・力の検査](plans/2026-12-28-binding-benchmark-coverage.md)まで。
同じ記録にある stock OpenMM CPU の小系では、トルエン → フェノールの30反復の試料を使い、
転送先で複合体脚だけを計算した。再開前後で比較値は一致した。独立計算は1回だった。
[転送テスト](../tests/unit/test_reuse_solvent.py)は合成試料で2反復の転送、部分的な完了、
古いチェックポイント、転送中の破損を扱う。[対応差のテスト](../tests/unit/test_published_maps.py)は共有分散と試料不一致時の比較保留を扱う。
**Thrombin の全5群の本計算と以下の84組の照合は未実施**。準備済みの系だけから差をゼロと報告しない。

## 転送と照合の順序

[公開入力の取込](../benchmarks/THIRD_PARTY/thrombin.md)と GPU 検査を済ませ、リポジトリ直下で
[同一コミットの固定イメージ](../benchmarks/README.md#published-maps)を `IMAGE` に指定して使う。
以下は比較計画の計算自体を準備する例。既に完走した群は再実行せず、対応する保存先で後述の照合だけを行う。

```bash
set -eu
export IMAGE="${IMAGE:?set IMAGE to the frozen cuFEP image}"
plan=runs/default-study/plan-01
root=runs/default-study/overlap-01
scripts/in_docker.sh python spikes/binding_default_plans.py "$plan"
for arm in O-N O-H O-W O-G O-C
do
  spikes/run_frozen.sh --work-data benchmark configs thrombin_grandfep --protocol rbfe \
    --tier full --settings "$plan/$arm.yaml" -o "$root/$arm"
done
spikes/run_frozen.sh --work-data benchmark run thrombin_grandfep --protocol rbfe --tier full -o "$root/O-N"
for arm in O-H O-W O-G O-C
do
  spikes/run_frozen.sh --work-data benchmark reuse-solvent "$root/O-N" "$root/$arm" --dry-run
  spikes/run_frozen.sh --work-data benchmark reuse-solvent "$root/O-N" "$root/$arm"
done
```

1. **転送前**に O-N の `rbfe_report.json` の `complete`、全21辺の向き、両脚の完了と解析版を確認する。
   `--dry-run` は転送元の溶媒脚21件を検証する。転送先には設定だけを用意し、`edges/` がまだないことを確認する。
2. **転送直後**に各転送先の `edges/solvent_source.json` で元のパスと
   `shared_solvent` の全21件を照合する。各辺の `prep/`、溶媒脚の `equil.npz`、`schedule.yaml`、
   `start_configs.npz`、`hrex/checkpoint.npz`、`result.json` は元とバイト単位で比較する。
   `repeat_0/complex/` はまだない。元の `started.json` や `error.json` は転送しない。
3. **複合体脚の計算後**にもう一度、次節の照合を行う。各群の `rbfe_report.json` で
   `complete` と `shared_solvent.verified` がともに true であることを確認する。
   受理数や複合体の窓数は水条件により変わり得る。溶媒の試料数、窓、解析条件と推定値の変化は個別に調べる。

```bash
for arm in O-H O-W O-G O-C
do
  spikes/run_frozen.sh --work-data benchmark run thrombin_grandfep --protocol rbfe --tier full -o "$root/$arm"
  spikes/run_frozen.sh --work-data rbfe analyze "$root/$arm"
done
```

## 同じ試料から推定値を再計算する

`rbfe analyze` は脚の結果からネットワークを再集計する。試料からの再計算には
[RBFE の脚の解析](../src/cufep/rbfe/leg.py)を使う。次の例は転送直後と複合体脚の完了後に使える。
元の21脚を各1回、転送した84脚を各1回読み、保存済みの解析条件で MBAR と長距離補正を再計算する。
試料のハッシュには順序、確定した行数、計算条件、各 HDF5 セグメントの内容が入る。
脚の出力の単位は kJ/mol、下の差の単位は kcal/mol。

```bash
spikes/run_frozen.sh --work-data python - "$root" <<'PY'
import json
import sys
from pathlib import Path
from cufep.analysis.mbar import KCAL
from cufep.benchmarks.reuse import samples_digest
from cufep.rbfe.leg import hybrid_leg_result
from cufep.workflow import analysis_settings_of

root = Path(sys.argv[1])
source = root / "O-N" / "edges"
arms = ("O-H", "O-W", "O-G", "O-C")
def read(path):
    return json.loads(path.read_text())

def replay(folder):
    old = read(folder / "result.json")
    new = hybrid_leg_result(folder, analysis_settings_of(old["analysis_record"]), old["run"])
    return old, new, samples_digest(folder / "hrex")

network = read(source.parent / "network.json")
edges = [f"{a}~{b}" for a, b in network["edges"]]
assert len(set(edges)) == len(edges) == 21
fields = ("delta_g_mbar", "lrc", "delta_g", "delta_g_error")
original = {e: replay(source / e / "repeat_0/solvent") for e in edges}
for arm in arms:
    dest = root / arm / "edges"
    receipt = read(dest / "solvent_source.json")
    assert Path(receipt["source"]) == source.parent.resolve()
    rows = {(r["edge"], r["repeat"]): r for r in receipt["shared_solvent"]}
    assert len(receipt["shared_solvent"]) == 21 and set(rows) == {(e, 0) for e in edges}
    for edge in edges:
        base, direct, digest = original[edge]
        saved, copied, installed = replay(dest / edge / "repeat_0/solvent")
        assert digest == installed == rows[edge, 0]["samples_sha256"]
        for key in ("analysis_record", "n_states", "lambda_windows", "n_iterations_stored",
                    "n_equilibration_iterations", "equilibration_detected", "lrc_method"):
            assert base[key] == saved[key] == copied[key] == direct[key], (arm, edge, key)
        for label, x, y in (("source", direct, base), ("target", copied, saved), ("transfer", copied, direct)):
            print(arm, edge, label, {k: (x[k] - y[k]) / KCAL for k in fields})
PY
```

各辺ごとに再解析と保存値の差、転送先と元の差を残し、各項目の最大絶対差とその辺を示す。
使用した反復数、窓間の重なり、独立試料数、連結性と警告も比較する。丸めた CSV の一致だけで判断しない。
試料が違う、未完、未接続、解析条件が違う、または差の理由が説明できない場合は対応比較を保留する。

複合体脚の値を C、元と転送先の溶媒脚の値を S₀、S₁ とする。各転送先で同じ C を使って
`C − S₀` と `C − S₁` を求め、それぞれの標準誤差 `√(SE(C)² + SE(S)²)` とともに
`summary.json` の対応する辺と比較する。両経路の差は再解析の `transfer` 行の `delta_g` の符号を反転した値になる。
同じ向きと重みでネットワークを再推定し、サイクル閉鎖、化合物平均を実験平均に合わせた ΔG、共分散、RMSE と順位への影響も残す。

水条件と O-N の対応差では共有溶媒が相殺され、`difference_from_control = C − C₀`。
1反復での `shared_solvent_variance` は `SE(S₀)²`、単位は (kcal/mol)²。
複合体間の共分散を1対から推定できないので `difference_se` は null のままとする。
同じ試料の4つのコピーや再解析を独立な反復として数えない。

## 中断時と入力変更時の確認

- 転送中断の試験は別の新規転送先で行う。転送途中で停止したら、不完全な `edges/` が公開されず、
  元の試料と結果が保たれることを確かめる。公開前なら再び事前検査と転送を行う。
  公開済みなら二重転送が拒否されることを確認し、転送直後の照合に戻る。
- 複合体脚の途中で停止した場合は同じ設定、同じ出力先で `benchmark run` を再開する。
  完了済みの溶媒脚には行が追加されず、試料のハッシュが同じであることを検査する。
  完走後に同じ再解析を行う。継続した GPU 軌跡が中断のない別計算とビット単位で一致することは前提にしない。
- 入力の検査は補助とする。公開 CSV、構造、実装、設定の記録を保存する。異なる seed や窓配置、
  変更された入力、短いチェックポイントは試験用の複製だけで検査し、元の公開データは変更しない。
  通常 YAML の実験値 CSV と保存値の照合は[通常計算の溶媒再利用](solvent-reuse.md)と
  [状態の統合](state-populations.md)を参照する。
