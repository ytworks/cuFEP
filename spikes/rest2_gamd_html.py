"""Standalone Japanese accuracy report. All tables and plots use the same comparison panels."""
from __future__ import annotations

from base64 import b64encode
from html import escape
from pathlib import Path

from cufep.files import publish_text

_CSS = """
*{box-sizing:border-box}
body{margin:0;background:#eff4f7;color:#14283f;font:15px/1.75 system-ui,"Hiragino Sans",sans-serif}
main{max-width:1160px;margin:auto;padding:26px 18px}
header,section,footer{padding:clamp(16px,3vw,38px);margin-bottom:20px;background:white;border-radius:12px}
header{background:#14283f;color:white;border-top:6px solid #4bc8af}
header div,.heading{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px}
header div{color:#91e7d5;letter-spacing:.06em;font-weight:700}
code{font-size:13px;color:#cfdfeb}
h1,h2,h3,p,ul{margin:0}
h1{margin-top:24px;font-size:clamp(22px,3vw,32px);line-height:1.4}
h2{font-size:21px;line-height:1.5}
h3{font-size:15px;margin-top:20px}
p,ul{margin-top:9px}
ul{padding-left:20px}
li+li{margin-top:4px}
section p,footer,small{color:#475e74}
footer,section p{font-size:14px}
li,code{overflow-wrap:anywhere}
a,summary{color:#006e66;text-underline-offset:4px;cursor:pointer}
.heading a{font-size:13px}
.index{color:#006e66;margin-right:.7em;font-variant-numeric:tabular-nums}
.scroll{overflow-x:auto;margin-top:14px}
table{width:100%;font-size:14px;border-collapse:collapse;line-height:1.45;font-variant-numeric:tabular-nums}
td,th{padding:10px 8px;white-space:nowrap;text-align:right;border-bottom:1px solid #dbe4ec}
th:first-child{text-align:left}
th[scope=row]{position:sticky;left:0;background:white}
thead th{background:#f1f5f8;color:#475e74;font-size:13px}
.group th{background:#e3f3f0;padding:10px}
.group a{white-space:normal;display:inline-block}
.combined{--series:#006e66}.past{--series:#365eac}.fepplus{--series:#bc4e08}.ccc{--series:#7e4995}
.metrics th[scope=row],svg{color:var(--series,#14283f)}
svg{display:block;width:120px;height:14px;margin:3px 0 0 auto}
tr:hover td{background:#f2f8fb}
small{font-size:.84em;display:block}
img{width:100%;display:block}
details{border-top:1px solid #dbe4ec;padding-top:14px;margin-top:18px}
summary{font-weight:600}
aside{padding:16px 20px;background:#fff6e6;border-left:3px solid #b97517;margin-top:20px;font-size:14px}
@media(max-width:760px){
 main{padding:10px}h2{font-size:18px}.plot img{min-width:790px}th,td{padding:8px;font-size:13px}
 .group a{max-width:70vw}th:first-child{max-width:38vw;white-space:normal;overflow-wrap:anywhere}
}
@media print{
 @page{size:A4 portrait;margin:12mm}
 main,header,section,footer{padding:0}body,header,header div,code{background:white;color:#14283f}
 body,section p,footer,aside{font-size:9pt}h1{font-size:18pt;margin-top:10px}h2{font-size:13pt}
 .heading a{display:none}.scroll{overflow:visible}.plot img{min-width:0;max-height:120mm;object-fit:contain}
 th,td,thead th{font-size:8pt;padding:4px 2px}th:first-child{max-width:30mm;white-space:normal}
 svg{width:22mm;height:3mm}
 tr,.plot,tbody.metrics{break-inside:avoid}.panel{break-before:page}h2,h3,summary{break-after:avoid}
 details::details-content{display:block;content-visibility:visible}
}
"""


def _number(value, signed=False):
    if value is None:
        return "—"
    return f"{value:+.3f}" if signed else f"{value:.3f}"


def _scale(panels):
    """One RMSE axis across all panels, including both point estimates and interval endpoints."""
    scores = [s["metrics"] for p in panels for s in p["series"]]
    return max((max(m["rmse"], *(m.get("rmse_ci95") or [0])) for m in scores if m.get("rmse") is not None),
               default=1) or 1


def _mark(key, value, ci, limit):
    tau = key == "kendall_tau"

    def x(v):
        return f"{5 + 110 * ((v + 1) / 2 if tau else v / limit):.2f}"

    tick = '<path d="M60 1V13" stroke="#74869a"/>' if tau else ""
    bar = (f'<path d="M{x(ci[0])} 7H{x(ci[1])}" stroke="currentColor" stroke-width="3" stroke-linecap="round"/>'
           if ci is not None else "")
    return ('<svg viewBox="0 0 120 14" aria-hidden="true"><path d="M5 7H115" stroke="#c2ceda" stroke-width="2"/>'
            f'{tick}{bar}<circle cx="{x(value)}" cy="7" r="4.2" fill="currentColor" stroke="white"/></svg>')


def _cells(record, keys=("rmse", "mae", "kendall_tau"), limit=None):
    delta = limit is None
    intervals = {"rmse": "rmse_ci95", "kendall_tau": "tau_ci95"}
    for key in keys:
        value = _number(record.get(key), delta or key == "mean_signed_error")
        ci = record.get(intervals[key]) if key in intervals else None
        if ci is not None:
            lo, hi = ci
            value += f"<small>[{_number(lo)}, {_number(hi)}]</small>"
        if not delta and key in intervals and record.get(key) is not None:
            value += _mark(key, record[key], ci, limit)
        yield f"<td>{value}</td>"


def _table(columns, body):
    headings = "".join(f'<th scope="col">{escape(c)}</th>' for c in columns)
    return (f'<div class="scroll" tabindex="0"><table><thead><tr>{headings}</tr></thead>'
            f'{"".join(body)}</table></div>')


def _overview(panels, limit, historical=False):
    names = dict(rmse="RMSE", mae="MAE", kendall_tau="Kendall τ", mean_signed_error="平均誤差",
                 spearman="Spearman ρ", pearson_r="Pearson r", pearson_r2="r²", pairwise_rmse="ペア RMSE")
    if historical:
        del names["mae"], names["mean_signed_error"]
    columns = ["手法", *names.values()]
    body = []
    for i, panel in enumerate(panels, 1):
        title = f'{escape(panel["heading"])}　·　{len(panel["ids"])} 件'
        if not historical:
            title = f'<a href="#p{i}">{i:02}　{title} ↓</a>'
        body.append(f'<tbody class="metrics"><tr class="group"><th colspan="{len(columns)}">{title}</th></tr>')
        for s in panel["series"]:
            body.append(f'<tr class="{escape(s["role"])}"><th scope="row">{escape(s["label"])}</th>'
                        f'{"".join(_cells(s["metrics"], names, limit))}</tr>')
        body.append("</tbody>")
    return _table(columns, body)


def _details(panel):
    series = panel["series"]
    ligand = panel["quantity"] == "ΔG"
    columns = ["化合物" if ligand else "対象", "実験値", *(s["label"] for s in series)]
    rows = ["<tbody>"]
    for i, (name, exp) in enumerate(zip(panel["ids"], panel["experiment"], strict=True)):
        rows.append(f'<tr><th scope="row">{escape(name)}</th><td>{_number(exp)}</td>')
        for s in series:
            v = s["values"][i]
            se = None if s.get("se") is None else s["se"][i]
            uncertainty = "" if se is None else f" ± {_number(se)}"
            sd = None if s.get("sd") is None else s["sd"][i]
            scatter = "" if sd is None else f"　SD {_number(sd)}"
            rows.append(f"<td>{_number(v)}{uncertainty}<small>誤差 {_number(v - exp, True)}{scatter}</small></td>")
        rows.append("</tr>")
    rows.append("</tbody>")
    body = ('<p>単位は kcal/mol。記録がある場合は ±1 SE と反復間の SD を併記しています。</p>'
            + _table(columns, rows))
    if ligand:
        return '<h3>化合物別の実験値・予測 ΔG・誤差</h3>' + body
    return '<details><summary>個別の予測値と誤差を表示</summary>' + body + "</details>"


def _panel(dest, i, panel):
    key = panel["key"]
    if Path(key).name != key:
        raise ValueError("expected a chart file stem")
    image = b64encode((dest / f"{key}.png").read_bytes()).decode("ascii")
    title = escape(panel["heading"])
    body = [f'<section class="panel" id="p{i}"><div class="heading"><h2><span class="index">{i:02}</span>{title}</h2>',
            f'<a href="#summary">比較表へ ↑</a></div><p>{escape(panel["note"])}</p>',
            f'<div class="scroll plot" tabindex="0"><img alt="{title} の実験対予測と符号付き誤差" '
            f'src="data:image/png;base64,{image}"></div>']
    if panel["deltas"]:
        rows = [f'<tr><th scope="row">{escape(d["label"])}</th>{"".join(_cells(d))}</tr>'
                for d in panel["deltas"]]
        body += ["<h3>差（併用 − 比較対象）</h3>",
                 _table(["比較対象", "Δ RMSE", "Δ MAE", "Δ Kendall τ"], ["<tbody>", *rows, "</tbody>"])]
    return "".join(body) + _details(panel) + "</section>"


def _list(items):
    return "<ul>" + "".join(f"<li>{escape(line)}</li>" for line in items) + "</ul>"


def ligand_tables(report):
    """The same ligand comparisons as the plots, in a portable Markdown table."""
    panels = [p for p in report["panels"] if p["key"].endswith("_ligands")]
    lines = ["# 化合物別 ΔG と順位の比較", "", *report["intro"], ""]
    if report["holds"]:
        lines += ["## 比較を保留した項目", "", *("- " + why for why in report["holds"]), ""]
    lines += ["## 集計表", "", "実験平均にそろえた ΔG。単位は kcal/mol。誤差は予測値 − 実験値。", "",
              "| 標的・方式 | 化合物数 | 手法 | RMSE [95% 区間] | MAE | Kendall τ | Spearman ρ | r² |",
              "|---|---:|---|---:|---:|---:|---:|---:|"]
    for p in panels:
        for s in p["series"]:
            m = s["metrics"]
            rmse = _number(m["rmse"])
            if m.get("rmse_ci95"):
                lo, hi = m["rmse_ci95"]
                rmse += f" [{lo:.3f}, {hi:.3f}]"
            stats = " | ".join(_number(m.get(k)) for k in ("mae", "kendall_tau", "spearman", "pearson_r2"))
            lines.append(f"| {p['heading']} | {len(p['ids'])} | {s['label']} | {rmse} | {stats} |")
    for p in panels:
        columns = [item for s in p["series"] for item in (s["label"] + " ΔG", "誤差")]
        lines += ["", "## " + p["heading"], "", p["note"], "",
                  "| 化合物 | 実験値 | " + " | ".join(columns) + " |", "|---|---:|" + "---:|" * len(columns)]
        for i, (name, y) in enumerate(zip(p["ids"], p["experiment"], strict=True)):
            cells = [name, _number(y)]
            for s in p["series"]:
                pred = s["values"][i]
                se = None if s.get("se") is None else s["se"][i]
                cells.extend([_number(pred) + (f" ± {_number(se)}" if se is not None else ""), _number(pred - y, True)])
            lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "± は 1 SE。記録がある場合だけ示します。[図と比較条件](accuracy.html)", ""]
    return "\n".join(lines)


def write_html(dest: Path, report: dict) -> None:
    """Publish a self-contained report that can be read without a server or network."""
    panels = report["panels"]
    historical = report.get("historical", [])
    limit = _scale([*panels, *historical])
    title = escape(report.get("title", "REST2 と選択的二面角 GaMD の併用精度"))
    parts = ['<!doctype html><html lang="ja"><head><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width,initial-scale=1">',
             f'<title>{title}</title><style>{_CSS}</style></head><body><main>',
             f'<header><div>cuFEP　/　{escape(report["status"])}<code>{escape(report["run_id"])}</code></div>',
             f'<h1>{title}</h1>', *(f'<p>{escape(s)}</p>' for s in report["intro"]), '</header>',
             '<section id="summary"><h2>実験値との比較</h2>',
             '<p>誤差は予測値から実験値を引いた値です。'
             'エネルギーの単位は kcal/mol、角括弧内は 95% 区間です。'
             '「—」は記録なし、対象外、または定義できない値を表します。</p>',
             f'<p>点は推定値、色付きの横線は 95% 区間です。RMSE の目盛りは 0 から {limit:.3f}、'
             'Kendall τ は −1 から 1 で、中央の縦線が 0 です。</p>']
    if report["holds"]:
        parts += ["<aside><strong>比較を保留した項目</strong>", _list(report["holds"]), "</aside>"]
    parts += [_overview(panels, limit), "</section>"]
    parts.extend(_panel(dest, i, p) for i, p in enumerate(panels, 1))
    if historical:
        parts += ["<section><h2>参考　旧 ABFE と公表値の比較</h2>",
                  "<p>PR #39 の 5 ns/窓の保存記録です。各手法の平均を実験平均にそろえた RMSE を示します。"
                  "今回の 10 ns/窓の未中心化 ΔG とは比較条件が異なります。</p>",
                  _overview(historical, limit, historical=True), "</section>"]
    parts += ["<footer><h2>指標と比較条件</h2>", _list(report["notes"]), "<h3>出典</h3>",
              _list(report["sources"]), "</footer></main></body></html>"]
    publish_text(dest / "accuracy.html", "\n".join(parts))
