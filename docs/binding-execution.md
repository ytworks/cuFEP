# 通常入力の照合から系列の実行まで

[比較計画](plans/2026-12-29-binding-defaults.md)の手順を再現する。
[公開入力の取込](../benchmarks/THIRD_PARTY/thrombin.md)を済ませ、リポジトリ直下で
コミットを固定する。コード、Docker イメージ、入力と出力の対応を記録する。
本計算には同じ版をビルドした `IMAGE` を指定する。調製・最小化・試験の結果は精度集計から除く。

## 通常入力を全件照合する

```bash
scripts/in_docker.sh python spikes/binding_preflight.py runs/preflight
scripts/in_docker.sh python spikes/binding_minimize.py runs/preflight runs/phase1 --dry-run
```

最初のコマンドは新規ディレクトリに RBFE 72 辺と ABFE 44 分子の通常 YAML を出力し、
公開の向き、状態、形式電荷と照合する。膜、JNK1 の pH 7.2、holo の鎖 I と電荷計算法は
入力条件として残す。明示した対照の YAML も読み直し、解決後の設定をすべて比較する。
`matrix.csv` に設定とマッピング数、`inputs.json` に入力のハッシュを保存する。
`--dry-run` は両脚の調製前に全件の構成を点検する。

次は最小化を2分割する例。別々の端末で最初の2行を実行し、両方の終了後に3行目を実行する。

```bash
GPUS=0 spikes/run_frozen.sh --work-data python spikes/binding_minimize.py runs/preflight runs/phase1 --worker 0 --workers 2
GPUS=1 spikes/run_frozen.sh --work-data python spikes/binding_minimize.py runs/preflight runs/phase1 --worker 1 --workers 2
scripts/in_docker.sh python spikes/binding_minimize.py runs/preflight runs/phase1 --verify
```

同じ引数で再開できる。全116入力について複合体・溶媒両脚の系と座標を保存する。
CUDA 上の OpenMM 倍精度で許容値 10 kJ/(mol nm)、最大2,000回の最小化を行う。
RBFE は初期格子の両端と中央、ABFE は結合状態。原子、補償イオン、REST2、反転、
最小化前後のエネルギーと残留力を記録する。有限値だけで収束を認定しない。
`--verify` は調製ファイルと両脚の座標・記録を照合する。拘束選択 MD と採取は別の試験で扱う。

### 2026-12-29 の全件検査

`1c52867` の調製・最小化コードを GPU ホストで実行し、同じコミットから
ビルドしたイメージで116入力・232脚の検査を繰り返した。各入力で最小 YAML と
明示設定が一致した。全72辺が hybrid。荷電差のある5辺には水からイオンへの
変換を適用し、残り67辺は通常の GCMC を使用する設定になった。中性33分子で
REST2 pocket、荷電11分子で REST2 ligand と対イオンを確認した。

| 系列 | RBFE 辺 | ABFE 分子 | 両脚の合計 | 最小化した座標数 |
|---|---:|---:|---:|---:|
| TYK2 | 22 | 16 | 76 | 164 |
| A2A | 21 | 17 | 76 | 160 |
| Thrombin GrandFEP | 21 | — | 42 | 126 |
| JNK1 | 8 | — | 16 | 48 |
| Thrombin holo | — | 11 | 22 | 22 |
| 合計 | 72 | 44 | 232 | 520 |

全520回でエネルギーと最終座標・力は有限、エネルギーの増加は0回。最大原子力は
2,881.08 kJ/(mol nm)。この値は拘束を含む系での原子別の力で、最小化器の収束判定とは異なる。
A2A では鎖 A の LEU208 と GLU219 の間が切れ、両端にキャップを付加した。
A2A と Thrombin では水素のない PDB に対するプロトン化状態の自動割当ても記録した。
この検査で欠損ループの補完や、実験との親和性の比較は行っていない。

## 1条件の全件実行を検査する

```bash
scripts/in_docker.sh python spikes/binding_default_plans.py runs/screen
scripts/in_docker.sh python spikes/binding_study_run.py runs/screen runs/results O-N
```

最後の引数は各 `matrix.csv` の `arm` 列。既定の動作はコマンドの表示だけ。
展開前後の設定のハッシュと全件の向きを確認する。生成した行列ごとに別の結果ディレクトリを使う。
溶媒共有なら元を先に完走させる。共有先で設定作成、転用の予行、転用、計算の順に進む。
混合 topology は通常の `rbfe run` を使う。[単辺の独立確認](binding-study-scores.md)は別集計とする。
実行すると各条件の `binding_study.json` に入力、展開後の設定、実装と共有元を記録する。
再開時は保存設定とその指紋、共有する各試料と反復を照合する。実行完了後に全件が
揃っていても、公開比較や共有溶媒の検査が保留された場合は計画の完了と数えない。
許可された OpenMM への切替は採点時に脚ごとに記録する。

## 本計算の開始条件

下記は**未承認**の記録例。パスはコンテナの作業ディレクトリから指定する。
`unit` と `gpu` は pytest の `--junitxml` による記録。分割時は全ファイルを列挙する。
実際に収集したテスト名を照合し、失敗と未実施を拒否する。単一 GPU のスキップは
複数 GPU で同じ試験が成功した場合に限り補える。`smoke` は
[8件の短縮試験](binding-smoke.md)の各 `summary.json` があるディレクトリ。
調製、両脚の結果、水移動の試行回数、試料の設定と集計を再照合する。

```json
{
  "implementation_sha256": "",
  "environment": "runs/env.log",
  "unit": ["runs/unit.xml"],
  "gpu": ["runs/gpu.xml"],
  "real_system_numerics": {
    "passed": false, "report": "runs/numerics.md",
    "directory": "runs/comparison", "summary": "runs/numerics.json"
  },
  "multi_gpu_exchange": {"passed": false, "report": "runs/multi-gpu.md"},
  "restarts": {"passed": false, "report": "runs/restarts.md"},
  "full_inputs": {
    "passed": false, "report": "runs/phase1.md",
    "inputs": "runs/preflight", "directory": "runs/phase1"
  },
  "abfe_released": false,
  "smoke": {
    "tyk2": "runs/dense/results/tyk2",
    "a2a": "runs/smoke/results/a2a",
    "jnk1": "runs/dense/results/jnk1",
    "septop": "runs/dense/results/septop",
    "thrombin-W": "runs/smoke/results/thrombin-W",
    "thrombin-G": "runs/smoke/results/thrombin-G",
    "thrombin-C": "runs/smoke/results/thrombin-C",
    "holo": "runs/dense/results/holo"
  }
}
```

数値検査では各入力を1回ずつ `cufep rbfe validate`（holo は `cufep validate`）で実行する。
たとえば `runs/smoke/tyk2.yaml` の出力先は `-o runs/comparison/tyk2` とする。
比較結果が複数ある場合は試験ごとに親ディレクトリを分ける。全状態・全フレームの行列に
欠測があれば集計は失敗する。確認した JSON を保存し、実装の指紋を取得する。

```bash
spikes/run_frozen.sh --work-data python spikes/binding_numerics.py runs/comparison > runs/numerics.json
spikes/run_frozen.sh --work-data python -c 'from cufep.benchmarks.reuse import implementation_digest; print(implementation_digest())'
```

4件の `passed` は人が根拠を確認する項目。実系での差の理由、複数 GPU での交換、
中断復旧、全件の調製・最小化を別々に記録する。ツールは肯定の記録と報告ファイルの
存在を確認し、数値検査の再集計と最小化全件の再照合を行う。数値の妥当性は
自動判定しない。未解決の差があれば保留を維持する。
ABFE は別に保留解除が必要。条件が整った場合だけ次のように実行する。

```bash
spikes/run_frozen.sh --work-data python spikes/binding_study_run.py runs/screen runs/results O-N --execute runs/phase0.json
```

<a id="rbfe-20261229"></a>

## 2026-12-29 に開始した RBFE 全系列

固定イメージ `1c52867` で4系列を同時に開始し、それぞれに GPU を2枚割り当てた。
各群の `network.json` の全辺の向きと順序を生成時の記録と照合した。
`resolved_config.yaml` で OpenMM、seed 20261118、1辺1回、初期12窓、
複合体・溶媒とも本計算は各窓5 ns と確認した。

| 条件 | 公開マップ | 辺数 | 複合体脚 | REST2 |
|---|---|---:|---|---|
| J-L | JNK1 | 8 | pH 7.2、水移動なし | ligand |
| O-N | Thrombin | 21 | 水移動なし NPT | perturbed |
| Y-perturbed | TYK2 | 22 | GCMC | perturbed |
| A-perturbed | A2A | 21 | POPC 膜、GCMC | perturbed |

開始時の数値検査では、[短縮試験](binding-smoke.md)の RBFE 7件14脚について
同じ座標・窓の「高速再評価 − 直接評価」と「直接評価 − 倍精度の参照」を符号付きで
加えた。OpenMM 混合精度と倍精度参照の差の絶対最大値は全組で約 0.0005241 kT、
隣接組で約 0.0003572 kT。自己状態の原子別の力の差は最大約 0.7855 kJ/(mol nm)。
この数値を新しい合否基準には使わない。今回の hybrid 群はタンパク質の ε を変更せず、
荷電 ABFE の完全切離しからの再結合も経由しない。元の検査記録を保存し、
上記条件と同じ範囲の後続群に限定して別の実行記録を作った。今回の待機処理が
後続群の指定をこの記録と照合する。汎用の実行コマンドは群名の制限を課さないため、
別の条件にこの記録を流用しない。

後続の J-P と Thrombin の残り16条件も各マップ全件を対象とする。
同一入力の AM1-BCC 電荷を別々に算出すると、事前検査と本計算の部分電荷に
差が見られた。今回の待機処理は J-L または O-N の本計算の電荷を各分子の構造・
座標の指紋、計算法、名称、原子数、電荷の合計と照合して後続の比較に使用する。溶媒脚を再利用する場合は
元の群の完走を確認し、同一の元データに対する転送を順番に行う。
各群の全件が揃ってから精度を集計する。JNK1 の実験値との比較は親化合物3件で行う。
