"""Owner report for the combined arm. Only new predictions and published FEP+ data are scored."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math

import numpy as np
from gamd_report import BOOTSTRAPS, SEED, reference
from rest2_gamd_archive import load_5ns
from rest2_gamd_charts import write_chart
from rest2_gamd_html import ligand_tables, write_html
from rest2_gamd_jobs import MAIN, check_inputs, same

from cufep.benchmarks.relative import FEPPLUS_SETTINGS, oriented, published_edges
from cufep.benchmarks.runner import read_reference
from cufep.benchmarks.stats import bootstrap, centred, metrics
from cufep.files import publish_text

NEW = "REST2 + GaMD"
SAVED = "REST2 (#43)"
KEYS = ("rmse", "mae", "kendall_tau", "mean_signed_error", "spearman", "pearson_r", "pearson_r2", "pairwise_rmse")


def common_edges(target, names):
    """Use selected SDF records. Orient energies, never SE, to B minus A."""
    public = published_edges(target)
    common = {}
    for name in names:
        a, b = name.split("~")
        edge = public.get(frozenset((a, b)))
        if edge:
            common[name] = {method: oriented(edge[method + "_ddg"], edge, a, b) for method in ("bennett", "ccc")}
            common[name].update(bennett_se=edge["bennett_se"], ccc_se=edge["ccc_se"], reversed=edge["ligand_a"] != a)
    return common


def checked(group, truth):
    """No successful subset and no independent sorting of the observations."""
    if not group or group["problems"] or group["rmse"] is None:
        return None
    same(len(truth), group["expected"], "expected coverage")
    same(list(truth), [r["id"] for r in group["rows"]], "ordered identifiers")
    same(list(truth.values()), [r["experiment"] for r in group["rows"]], "experiment")
    if any(r.get("failed_legs") or not math.isfinite(r["prediction"]) for r in group["rows"]):
        raise ValueError("incomplete prediction")
    err = np.asarray([r["prediction"] - r["experiment"] for r in group["rows"]])
    same(group["rmse"], float(np.sqrt(np.mean(err ** 2))), "published combined RMSE")
    return {r["id"]: r for r in group["rows"]}


def series(role, label, values, exp, se=None, sd=None, *, centre=False, saved=None):
    if len(values) != len(exp) or not np.isfinite(values).all():
        raise ValueError(f"{label}: missing or non-finite prediction")
    if role == "past":
        if centre:
            raise ValueError("a historical control cannot be refitted")
        m = dict(saved) if saved else {}
        if m:
            same(float(len(exp)), m["n"], "saved coverage")
    else:
        if centre:
            values = centred(np.asarray(values), np.asarray(exp)).tolist()
        m = metrics(values, exp)
        ci = bootstrap(values, exp, n_boot=BOOTSTRAPS, seed=SEED, centre=centre)
        m.update(rmse_ci95=ci["rmse"], tau_ci95=ci.get("kendall_tau"))
    if m:
        m["mae"] = m["mue"]
    return dict(role=role, label=label, values=values, metrics=m, se=se, sd=sd)


def row_series(rows, truth, *, past=False, saved=None):
    keys = list(truth)
    return series("past" if past else "combined", SAVED if past else NEW,
                  [rows[k]["prediction"] for k in keys], list(truth.values()),
                  [rows[k]["se"] for k in keys], [rows[k].get("sd") for k in keys], saved=saved)


def difference(new, other, exp, centred_dg):
    m, ref = new["metrics"], other["metrics"]
    delta = {key: m[key] - ref[key] if m.get(key) is not None and ref.get(key) is not None else None
             for key in ("rmse", "mae", "kendall_tau")}
    # Resample the same units for both methods. Historical controls are never resampled.
    ci = None
    if other["role"] != "past":
        idx = np.random.default_rng(SEED).integers(0, len(exp), size=(BOOTSTRAPS, len(exp)))

        def draws(s):
            err = (np.array(s["values"]) - exp)[idx]
            return np.std(err, axis=1) if centred_dg else np.sqrt(np.mean(err ** 2, axis=1))

        ci = np.percentile(draws(new) - draws(other), [2.5, 97.5]).tolist()
    return dict(label=other["label"], rmse_ci95=ci, **delta)


def panel(target, key, title, heading, subtitle, note, truth, data, *, edge=False, centre=False):
    exp = list(truth.values())
    if edge:
        for s in data:
            s["metrics"].pop("pairwise_rmse", None)
    delta = []
    if data[0]["role"] == "combined":
        delta = [difference(data[0], s, exp, centre) for s in data[1:] if s["metrics"]]
    return dict(key=f"{target}_{key}", title=f"{target.upper()}  /  {title}", heading=f"{target.upper()}　{heading}",
                subtitle=subtitle, note=note, quantity="ΔΔG" if edge else "ΔG",
                ids=[k.replace("~", " → ") for k in truth], experiment=exp, series=data, deltas=delta)


def edge_panels(target, truth, archived, history, new):
    """Keep the all-edge result and the intersection with the published map on different pages."""
    past = {}
    complete = target == "a2a"
    if not history["problems"]:
        past = {r["id"]: r for r in history["rows"]}
        same(list(truth), list(past), "stored edge directions")
        same(list(truth.values()), [r["experiment"] for r in past.values()], "stored experiment")
    public = common_edges(target, truth)
    previous = archived["fepplus"]
    same(previous["edges"], public, "published directed map")
    both = {k: truth[k] for k in public}
    total = [row_series(new, truth)] if new else []
    shared = [row_series(new, both)] if new else []
    if past:
        primary = (archived["complete_arms"] if complete else archived)["scores"]["w12"]
        same(history["rmse"], primary["rmse"], "frozen w12 RMSE")
        total.append(row_series(past, truth, past=True, saved=primary))
        if previous["common"] == list(both):
            shared.append(row_series(past, both, past=True, saved=previous["scores"]["w12"]))
    if total:
        yield panel(target, "edges", "RBFE · all directed edges", "RBFE 全有向辺",
                    "Raw B minus A. The complete network is required for the combined estimate.",
                    "主評価。全辺を元の向き B−A で実験と比較。旧 REST2 の数値は初期 12 窓の保存値。",
                    truth, total, edge=True)
    for role, method, label in (("fepplus", "bennett", "FEP+ Bennett"), ("ccc", "ccc", "FEP+ CCC")):
        shared.append(series(role, label, [v[method] for v in public.values()], list(both.values()),
                             [v[method + "_se"] for v in public.values()]))
    note = (f"全 {len(truth)} 辺のうち公表マップと両端の化合物が一致した {len(both)} 辺。"
            "Bennett は公表辺、CCC はサイクル閉合補正後。各予測の向きを実験値 B−A に統一。")
    if previous["common"] != list(both):
        note += f" 過去の共通辺集計は {len(previous['common'])} 辺だけのため旧 REST2 の列は省略。"
    yield panel(target, "shared", "RBFE · matched edges", "FEP+ と共通の有向辺",
                "Bennett and cycle-closure corrected predictions on identical directed edges.", note, both, shared,
                edge=True)


def saved_ligands(archive, truth, public):
    """Use the saved #43 network fit and its paired comparison, without fitting the control again."""
    dg = archive["dg"]
    same("mean of the experimental values", dg["w12"]["reference"], "w12 ΔG reference")
    for arm in ("w12", "fepplus"):
        rows = dg[arm]["rows"]
        same(list(truth), [r["id"] for r in rows], f"{arm} ΔG identifiers")
        same(list(truth.values()), [r["experiment"] for r in rows], f"{arm} ΔG experiment")
    same(public["values"], [r["prediction"] for r in dg["fepplus"]["rows"]], "published ΔG")
    past = dg["w12"]
    if not past["scores"]:
        raise ValueError("missing w12 ΔG scores")
    saved = row_series({r["id"]: r for r in past["rows"]}, truth, past=True, saved=past["scores"])
    saved["label"] = "REST2 (12 initial windows)"
    diff = archive["dg_differences"]["fepplus - w12"]
    return saved, {k: diff[k] for k in ("rmse", "rmse_ci95")}


def ligand_panels(target, ref, rbfe, abfe, archive=None):
    truth = {k: r["exp"] for k, r in ref.items()}
    exp = list(truth.values())
    pub = series("fepplus", "FEP+", [r["fepplus"] for r in ref.values()], exp, centre=True)
    subtitle = "Predictions aligned to the experimental mean on the same compounds."
    note = "同じ化合物の実験平均にそろえた ΔG。"
    curves = []
    if rbfe:
        from cufep.rbfe.network import Edge, ligand_dg

        edges = [Edge(*name.split("~"), row["prediction"], row["se"]) for name, row in rbfe.items()]
        values = ligand_dg(list(ref), edges, truth)["values"]
        curves.append(series("combined", NEW, [values[k][0] for k in ref], exp,
                             [values[k][1] for k in ref], centre=True))
    if curves or archive is not None:
        explanation = note + "RBFE は全ネットワークを使い、各予測の SE で重み付けした最尤推定。"
        if archive is not None:
            saved, diff = saved_ligands(archive, truth, pub)
            curves.append(saved)
            lo, hi = diff["rmse_ci95"]
            explanation += (f" #43 保存値の RMSE 差（FEP+ − REST2 初期 12 窓）は {diff['rmse']:+.3f} "
                            f"kcal/mol、95% 区間は [{lo:.3f}, {hi:.3f}]。")
        comparison = panel(target, "rbfe_ligands", "RBFE · ligand ΔG", "RBFE と FEP+ の化合物別 ΔG",
                           subtitle, explanation, truth, [*curves, pub], centre=True)
        if archive is not None:
            comparison["published_minus_w12"] = diff
        yield comparison
    if abfe:
        yield panel(target, "absolute", "ABFE · absolute binding", "ABFE 10 ns/窓の未中心化 ΔG",
                    "Three repeats per ligand. No mean offset fitted.",
                    "3 反復平均の絶対値。FEP+ の相対予測との比較では別途、実験平均にそろえる。",
                    truth, [row_series(abfe, truth)])
        relative = series("combined", NEW, [abfe[k]["prediction"] for k in ref], exp, centre=True)
        yield panel(target, "abfe_ligands", "ABFE · ligand ΔG", "ABFE と FEP+ の化合物別 ΔG",
                    subtitle, note + "ABFE は各化合物の 3 反復平均。", truth, [relative, pub], centre=True)
    elif not curves:
        yield panel(target, "public_ligands", "FEP+ · ligand ΔG", "FEP+ 化合物別 ΔG",
                    subtitle, note, truth, [pub], centre=True)


def historical(target, legacy, ids):
    """Copy both matched columns from the archive. Never centre the old predictions ourselves."""
    curves = []
    for role, label, raw in [("past", legacy["label"], legacy["metrics"]),
                             ("fepplus", "FEP+ (#39)", legacy["published"])]:
        m = {k: raw[k] for k in ("kendall_tau", "tau_ci95", "pairwise_rmse", "spearman", "pearson_r", "pearson_r2")}
        m.update(rmse=raw["centred_rmse"], rmse_ci95=raw["centred_rmse_ci95"])
        curves.append(dict(role=role, label=label, metrics=m))
    return dict(heading=f"{target.upper()}　旧 ABFE と FEP+（平均誤差を除いた RMSE）",
                key=target + "_archived_relative", ids=ids, series=curves)


def build(frozen, origin, groups, history, root):
    check_inputs()
    same(MAIN, origin["main"], "base commit")
    full = (history / "full.json").read_bytes()
    same(frozen["full_sha256"], hashlib.sha256(full).hexdigest(), "final w12 archive")
    archive = {g["target"]: g for g in json.loads(full)["groups"]}
    lookup = {g["case"]: g for g in groups}
    panels, holds, old, archived_scores, edges = [], [], [], [], []
    for target in ("tyk2", "a2a"):
        case = f"rbfe/{target}"
        rb, ab = lookup.get(case), lookup.get(f"abfe/{target}")
        truth = reference("rbfe", target, "full")
        ref = read_reference(target)
        exp = {k: v["exp"] for k, v in ref.items()}
        edge_rows, ligand_rows = checked(rb, truth), checked(ab, exp)
        for g, rows, name in ((rb, edge_rows, "RBFE"), (ab, ligand_rows, "ABFE")):
            if not rows:
                why = g["problems"][0] if g and g["problems"] else "全件の併用結果待ち"
                holds.append(f"{target.upper()} {name}　{why}")
        prior = frozen["history"][case]
        if prior["problems"]:
            holds.append(f"{target.upper()} 旧 REST2　{prior['problems'][0]}")
        edges.extend(edge_panels(target, truth, archive[target], prior, edge_rows))
        if edge_rows and any(not r.get("se") or not math.isfinite(r["se"]) or r["se"] < 0
                             for r in edge_rows.values()):
            holds.append(f"{target.upper()} RBFE の化合物別 ΔG　正の SE がない辺があり最尤推定を保留")
            edge_rows = None
        saved = None if prior["problems"] else archive[target]
        panels.extend(ligand_panels(target, ref, edge_rows, ligand_rows, saved))
        folder = root / "reference_5ns" / target
        if folder.is_dir():
            try:
                legacy = load_5ns(folder, target)
            except ValueError as exc:
                holds.append(f"{target.upper()} 旧 ABFE　{exc}")
            else:
                archived_scores.append(historical(target, legacy, list(exp)))
                old.append(panel(target, "legacy", "ABFE · archived results only", "旧 ABFE 5 ns/窓（参考）",
                                 "Archived uncentred estimates only. Different protocol from the new 10 ns runs.",
                                 "旧環境の保存値。新規 10 ns との RMSE 差は算出しない。", exp, [legacy]))
    panels.sort(key=lambda p: not p["key"].endswith("_rbfe_ligands"))
    intro = ["FEP+ との比較には、標的ごとに同じ化合物の実験平均にそろえた ΔG を使います。"]
    if not groups:
        intro.append("併用計算は進行中です。初期 12 窓の REST2 は #43 の保存値です。")
    for p in panels:
        if p["key"].endswith(("_rbfe_ligands", "_abfe_ligands")):
            values = []
            for s in p["series"]:
                tau = s["metrics"]["kendall_tau"]
                rank = "—" if tau is None else f"{tau:.3f}"
                values.append(f"{s['label']} {s['metrics']['rmse']:.3f}（τ {rank}）")
            intro.append(f"{p['heading']}　{len(p['ids'])} 化合物の RMSE（kcal/mol）は、" + "、".join(values) + "。")
        for d in p["deltas"]:
            if d["rmse"] is not None and d["kendall_tau"] is not None:
                intro.append(f"{p['heading']}　併用 − {d['label']} は RMSE {d['rmse']:+.3f} kcal/mol、"
                             f"Kendall τ {d['kendall_tau']:+.3f}。")
    return dict(run_id=root.name, panels=panels + old, holds=holds, intro=intro, historical=archived_scores,
                title="化合物別 ΔG と順位の比較", edges=edges,
                status="集計待ち" if not groups else "一部保留" if holds else "全件集計済み",
                notes=["Kendall τ-b は同順位を考慮します。τ と Spearman ρ は順位相関、r² は Pearson r の二乗です。",
                       "MAE は平均絶対誤差。ペア RMSE は化合物の全組合せでの ΔΔG 誤差です。"
                       "併用 − 比較対象で RMSE と MAE は負、τ は正のとき併用の値が実験に近くなります。",
                       "新規予測と FEP+ は 2,000 回の復元抽出による 95% 区間。RMSE 差は同じ対象を対応させ、"
                       "平均合わせは抽出ごとに行います。ネットワーク推定値には依存があるため、"
                       "区間は対象の構成に対する感度を表します。",
                       "RBFE の旧 REST2 の指標と区間、FEP+ との RMSE 差は #43 の保存値です。"
                       "併用と旧 REST2 の差は、対照を再集計せずに点推定だけを示します。",
                       "ABFE の誤差棒は 1 反復の SE の二乗平均平方根。SD は 3 反復のばらつきです。"
                       "旧 ABFE の指標と区間は元の報告書で小数第 2 位に丸められています。",
                       "ABFE の 10 ns/窓、3 反復に一致する過去の全件記録は未確認です。"],
                sources=[FEPPLUS_SETTINGS, "benchmarks/{tyk2,a2a}/ligands.csv",
                         "PR #43　" + str(history / "full.json") + "　初期 12 窓の dg.w12 と dg_differences。",
                         "PR #39　benchmark_{tyk2,a2a}_full_i37-bb37263/benchmark_report.md と同 CSV。OpenMM 8.4.0。",
                         f"PR #44　{root.name}/origin.json と同実行の併用結果。基準 {MAIN}。"])


def export(dest, report):
    """Keep edge diagnostics out of the ligand report and its CSV files."""
    data = dict(report)
    edges = data.pop("edges", [])
    if edges:
        appendix = dest / "edges"
        appendix.mkdir(exist_ok=True)
        write_bundle(appendix, dict(data, panels=edges, historical=[], title="補足資料　RBFE の ΔΔG",
                                    intro=["化合物別 ΔG の評価とは分けて、全有向辺と共通辺の診断を示します。"],
                                    sources=[*data["sources"], "各 inputs/edge_predictions_*_out.csv。"
                                             "全辺は #43 の scores.w12、A2A は complete_arms。"]))
    write_bundle(dest, data)
    if any(p["key"].endswith("_ligands") for p in data["panels"]):
        publish_text(dest / "ligands.md", ligand_tables(data))


def write_bundle(dest, report):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["panel", "method", "n", *KEYS, "rmse_lo", "rmse_hi", "tau_lo", "tau_hi"])
    table = io.StringIO()
    points = csv.writer(table)
    points.writerow(["panel", "method", "id", "experiment", "prediction", "prediction_minus_experiment", "SE", "SD"])
    for p in report["panels"] + report.get("historical", []):
        if "experiment" in p:
            write_chart(p, dest / p["key"])
        for s in p["series"]:
            m = s["metrics"]
            writer.writerow([p["key"], s["label"], len(p["ids"]), *(m.get(k) for k in KEYS),
                             *(m.get("rmse_ci95") or [None, None]), *(m.get("tau_ci95") or [None, None])])
            if "experiment" not in p:
                continue
            for i, name in enumerate(p["ids"]):
                y, pred = p["experiment"][i], s["values"][i]
                points.writerow([p["key"], s["label"], name, y, pred, pred - y,
                                 *(s[k][i] if s.get(k) is not None else None for k in ("se", "sd"))])
    publish_text(dest / "accuracy.json", json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    publish_text(dest / "metrics.csv", buffer.getvalue())
    publish_text(dest / "predictions.csv", table.getvalue())
    write_html(dest, report)
