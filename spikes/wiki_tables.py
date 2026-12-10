"""Tables and figures of the accuracy pages of the wiki (docs/wiki/Accuracy*.md) from the recorded benchmark runs:
absolute calculations in benchmarks/results/<set>, relative ones in benchmarks/results/<set>_rbfe. English and
Japanese get the same numbers; only headers and labels are translated.

The statistics are those of the reports the records hold (`cufep benchmark report`, the same functions and bootstrap
seed): their tables are taken as they are, and what the reports do not give is computed here from the recorded files
with the functions of cuFEP (`cufep.benchmarks.stats`) or, for the comparison with Felis, by the definitions of that
paper. The figures of each run are those of its report, copied unchanged; the two figures of the overview are drawn
here from the same records. Run inside the image:

    scripts/in_docker.sh python spikes/wiki_tables.py [--previous DIR]

DIR holds the records that these replaced (<set>/benchmark_report.csv and <set>_rbfe/rbfe_report.md, e.g. as
`git show 773cb0f:benchmarks/results/...` gives them); without it the comparisons with them are not written.
Output: spikes/out/wiki_tables/<table>.<lang>.md and facts.txt (numbers the text of the pages quotes); the figures
in docs/wiki/images/; and the tables put into the pages docs/wiki/Accuracy*.md, between `<!-- table: KEY -->` and
`<!-- /table -->`, so that a page holds the tables of the records it describes.
"""
from __future__ import annotations

import csv
import json
import re
import shutil
import statistics
import sys
from collections import Counter
from pathlib import Path

from cufep.benchmarks.runner import STATISTICS
from cufep.benchmarks.stats import metrics

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"
OUT = ROOT / "spikes" / "out" / "wiki_tables"
IMAGES = ROOT / "docs" / "wiki" / "images"
SETS = ("tyk2", "a2a")
TITLE = {"tyk2": "TYK2", "a2a": "A2A"}

#: the published per-target results of Felis (ByteDance Seed), arXiv:2603.22274 version 3
#: (2026-11-09), appendix tables "Felis ABFE statistics ..." and "FEP+ 20 ns RBFE prediction metrics":
#: R^2, Spearman rho, Kendall tau, offset b = <exp - pred>, offset-adjusted RMSE and MAE (kcal/mol),
#: correct order ratio (pairs whose experimental values differ by more than 2 kcal/mol). Each Felis
#: value per ligand is the mean of three independent calculations; per-ligand values are not published.
FELIS = {
    "tyk2": {"Felis, 5 ns x 3, ByteFF25 AM1-BCC": (0.69, 0.82, 0.68, 0.04, 0.82, 0.56, 0.97),
             "Felis, 3 ns x 3, ByteFF25 AM1-BCC": (0.64, 0.83, 0.67, 0.23, 0.89, 0.64, 0.97),
             "Felis, 5 ns x 3, ByteFF25 ABCG2": (0.39, 0.66, 0.48, 0.09, 1.06, 0.76, 0.91),
             "FEP+ as the paper gives it": (0.86, 0.93, 0.81, 0.00, 0.47, 0.37, 1.00)},
    "a2a": {"Felis, 5 ns x 3, ByteFF25 AM1-BCC": (0.55, 0.81, 0.65, 2.74, 1.16, 0.88, 1.00),
            "Felis, 3 ns x 3, ByteFF25 AM1-BCC": (0.53, 0.75, 0.57, 2.98, 1.20, 0.92, 1.00),
            "Felis, 5 ns x 3, ByteFF25 ABCG2": (0.57, 0.87, 0.72, 2.04, 1.07, 0.75, 0.94),
            "FEP+ as the paper gives it": (0.50, 0.73, 0.59, 0.16, 1.08, 0.79, 1.00)},
}
#: the row of Felis the overview compares with: the same length of production and number of calculations
FELIS_MAIN = "Felis, 5 ns x 3, ByteFF25 AM1-BCC"
FELIS_HEADER = {"en": ("method", "ligands", "R^2", "Spearman rho", "Kendall tau", "offset b", "RMSE after offset",
                       "MAE after offset", "correct order ratio"),
                "ja": ("手法", "リガンド", "R²", "Spearman ρ", "Kendall τ", "オフセット b", "補正後 RMSE",
                       "補正後 MAE", "順序正解率")}

#: Japanese for the cells of the tables (exact text of a cell)
JA = {
    # the statistics of the absolute report
    **dict(zip((label for _, label in STATISTICS),
               ("平均符号誤差 (kcal/mol)", "RMSE、生 (kcal/mol)", "MUE、生 (kcal/mol)",
                "平均誤差を除いた RMSE (kcal/mol)",
                "ペアワイズ ddG RMSE (kcal/mol)", "Kendall τ", "Spearman ρ", "Pearson r", "Pearson R²"))),
    "statistic": "統計量", "FEP+, the same ligands": "FEP+、同じリガンド",
    # the relative report
    "RMSE (kcal/mol)": "RMSE (kcal/mol)", "MUE (kcal/mol)": "MUE (kcal/mol)", "Pearson R^2": "Pearson R²",
    "edges": "edge", "cuFEP from the network": "cuFEP、ネットワークから", "FEP+ Bennett": "FEP+ Bennett",
    "FEP+ cycle closure": "FEP+ サイクル補正後", "compound": "化合物", "experiment": "実験値", "SE": "標準誤差",
    "cuFEP - exp": "cuFEP − 実験値", "FEP+ - exp": "FEP+ − 実験値", "OpenFE - exp": "OpenFE − 実験値",
    "edge": "edge", "LOMAP score": "LOMAP スコア", "from the network": "ネットワークから", "windows": "窓",
    "lowest overlap": "最小 overlap", "fewest independent samples": "最少の独立サンプル", "backend": "バックエンド",
    "flags": "フラグ", "cycle": "サイクル", "sum of ddG": "ddG の和", "standard error": "標準誤差",
    "Kendall tau": "Kendall τ",
}
JA_PATTERNS = (
    (re.compile(r"^all (\d+) edges of the run$"), r"この計算の全 \1 edge"),
    (re.compile(r"^the (\d+) edges also in the published map$"), r"公開マップにもある \1 edge"),
    (re.compile(r"^the (\d+) edges also in OpenFE's network$"), r"OpenFE のネットワークにもある \1 edge"),
    (re.compile(r"^cuFEP, NOT RELIABLE \((\d+)\)$"), r"cuFEP、NOT RELIABLE (\1)"),
    (re.compile(r"^cuFEP, the others \((\d+)\)$"), r"cuFEP、それ以外 (\1)"),
)

#: the colours of the overview figures: cuFEP's two protocols in the first and the third slot of the reference
#: palette of the dataviz method (blue, aqua; validated all-pairs), the published methods in one neutral grey,
#: named by their labels
ABFE_COLOUR, RBFE_COLOUR, PUBLISHED_COLOUR, INK, GUIDE = "#2a78d6", "#1baf7a", "#9a9993", "#1f1f1e", "#8a8a84"


def read_csv(path: Path) -> list[dict]:
    with open(path) as fh:
        return list(csv.DictReader(fh))


def number(text) -> float | None:
    return None if text in ("", None) else float(text)


def fmt(value, digits: int = 2, sign: bool = False) -> str:
    if value is None:
        return "N/A"
    text = f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"
    return text.replace("-0.00", "0.00").replace("+-", "-")


def cells_of(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def row(cells) -> str:
    return "| " + " | ".join(cells) + " |"


def translate(cell: str, lang: str) -> str:
    if lang == "en":
        return cell
    if cell in JA:
        return JA[cell]
    for pattern, repl in JA_PATTERNS:
        if pattern.match(cell):
            return pattern.sub(repl, cell)
    return cell


def report_tables(path: Path) -> dict[str, list[list[str]]]:
    """The tables of a report (markdown), by the heading of their section: the first table of a section under its
    heading, a second one under `heading#2`. Each table is a list of rows of cells, the header first (no rule)."""
    tables, heading, current = {}, None, None
    for line in path.read_text().splitlines():
        if line.startswith("## "):
            heading, current = line[3:].strip(), None
        elif line.startswith("|") and heading is not None:
            if current is None:
                key = heading if heading not in tables else f"{heading}#2"
                current = tables.setdefault(key, [])
            if not re.fullmatch(r"\|(-+\|)+", line.strip()):
                current.append(cells_of(line))
        else:
            current = None
    return tables


def markdown(table: list[list[str]], lang: str) -> str:
    out = [row(translate(c, lang) for c in table[0]), "|" + "---|" * len(table[0])]
    out += [row(translate(c, lang) for c in r) for r in table[1:]]
    return "\n".join(out) + "\n"


def parse_cell(text: str) -> tuple[float | None, tuple | None]:
    """A value and its interval from a cell of a table of statistics ("0.59 [0.41, 0.70]")."""
    m = re.fullmatch(r"(-?[\d.]+)(?: \[(-?[\d.]+), (-?[\d.]+)\])?", text)
    if not m:
        return None, None
    return float(m.group(1)), (float(m.group(2)), float(m.group(3))) if m.group(2) else None


def statistic(table: list[list[str]], label: str, column: str) -> tuple[float | None, tuple | None]:
    """A value and its interval from a table of statistics of a report, by the label of its row."""
    col = table[0].index(column)
    for r in table[1:]:
        if r[0] == label:
            return parse_cell(r[col])
    raise KeyError(label)


# ----- absolute calculations -----

def abfe(name: str) -> tuple[list[dict], dict[str, dict]]:
    """The rows of the report (benchmark_report.csv) and the summary of every ligand, by ligand."""
    rows = [r for r in read_csv(RESULTS / name / "benchmark_report.csv") if r["cufep"] != ""]
    summary = {s["ligand"]: s for s in json.loads((RESULTS / name / "summary.json").read_text())}
    return sorted(rows, key=lambda r: float(r["exp"])), summary


def felis_metrics(pred: list[float], exp: list[float]) -> tuple:
    """The statistics of the Felis paper, by its definitions: R^2, Spearman rho, Kendall tau, the
    offset b = <exp - pred>, RMSE and MAE of pred + b, and the fraction of correctly ranked pairs
    among those whose experimental values differ by more than 2 kcal/mol (None if there is none)."""
    import numpy as np

    pred, exp = np.asarray(pred, dtype=float), np.asarray(exp, dtype=float)
    m = metrics(pred, exp)
    b = float(np.mean(exp - pred))
    err = pred + b - exp
    pairs = [(i, j) for i in range(len(exp)) for j in range(i + 1, len(exp)) if abs(exp[i] - exp[j]) > 2.0]
    correct = [np.sign(pred[i] - pred[j]) == np.sign(exp[i] - exp[j]) for i, j in pairs]
    return (m["pearson_r2"], m["spearman"], m["kendall_tau"], b, float(np.sqrt(np.mean(err ** 2))),
            float(np.mean(np.abs(err))), float(np.mean(correct)) if pairs else None)


def repeat_values(s: dict) -> list[float]:
    return [r["dg_bind"] for r in sorted(s["repeats"], key=lambda r: r["repeat"])]


def abfe_ligands(name: str, lang: str) -> str:
    """Every ligand: the three calculations, their mean and standard deviation, experiment and FEP+."""
    rows, summary = abfe(name)
    n = max(len(s["repeats"]) for s in summary.values())
    head = {"en": ["ligand", "experiment"] + [f"calculation {k + 1}" for k in range(n)]
            + ["mean", "SD", "mean - experiment", "FEP+", "FEP+ - experiment"],
            "ja": ["リガンド", "実験値"] + [f"計算 {k + 1}" for k in range(n)]
            + ["平均", "SD", "平均 − 実験値", "FEP+", "FEP+ − 実験値"]}[lang]
    out = [row(head), "|" + "---|" * len(head)]
    for r in rows:
        values = repeat_values(summary[r["ligand"]])
        ligand = r["ligand"] + (" (NOT RELIABLE)" if "NOT RELIABLE" in r["flags"] else "")
        out.append(row([ligand, fmt(float(r["exp"]))] + [fmt(v) for v in values]
                       + [fmt(float(r["cufep"])), fmt(float(r["cufep_std"])),
                          fmt(float(r["cufep_minus_exp"]), sign=True),
                          fmt(float(r["fepplus"])), fmt(float(r["fepplus_minus_exp"]), sign=True)]))
    return "\n".join(out) + "\n"


def restraint_of(rep: dict) -> str:
    choice = rep.get("restraint_choice") or {}
    interaction = choice.get("interaction") or {}
    return f"{interaction.get('residue', '?')} {interaction.get('type', '')}".strip()


def abfe_checks(name: str, lang: str) -> str:
    """Every ligand: windows of each calculation, the lowest overlap, the restraint and the flags of the checks."""
    rows, summary = abfe(name)
    head = {"en": ["ligand", "windows complex", "windows solvent", "lowest overlap", "restraint (interaction)",
                   "flags"],
            "ja": ["リガンド", "窓 complex", "窓 solvent", "最小 overlap", "拘束 (相互作用)", "フラグ"]}[lang]
    out = [row(head), "|" + "---|" * len(head)]
    for r in rows:
        reps = sorted(summary[r["ligand"]]["repeats"], key=lambda x: x["repeat"])
        complex_ = ", ".join(str(x["lambda_windows"]["complex"]) for x in reps)
        solvent = ", ".join(str(x["lambda_windows"]["solvent"]) for x in reps)
        restraints = Counter(restraint_of(x) for x in reps)
        restraint = ", ".join(k if v == 1 else f"{k} x{v}" for k, v in restraints.items())
        # the files of a run number the calculations from 0 (repeat_0 ...); the pages from 1
        flags = re.sub(r"repeat (\d+)", lambda m: f"calculation {int(m.group(1)) + 1}",
                       "; ".join(x for x in (r["flags"], r["overlap_below_level"]) if x))
        out.append(row([r["ligand"], complex_, solvent, fmt(float(r["lowest_overlap"]), 3), restraint, flags]))
    return "\n".join(out) + "\n"


def abfe_felis(name: str, lang: str) -> str:
    """cuFEP (the mean of the calculations, and each calculation alone) and FEP+ by the definitions of the Felis
    paper, beside the rows that paper publishes for the same target."""
    rows, summary = abfe(name)
    exp = [float(r["exp"]) for r in rows]
    n = max(len(s["repeats"]) for s in summary.values())

    def line(label: str, count, values) -> str:
        return row([label, str(count)] + [fmt(v) for v in values])

    labels = {"en": (f"cuFEP, mean of {n} calculations (5 ns x {n})", "cuFEP, calculation {k} alone (5 ns x 1)",
                     "FEP+, computed here from the published predictions"),
              "ja": (f"cuFEP、{n} 回の計算の平均 (5 ns × {n} 回)", "cuFEP、計算 {k} のみ (5 ns × 1 回)",
                     "FEP+、公開予測値からここで計算")}[lang]
    out = [row(FELIS_HEADER[lang]), "|" + "---|" * len(FELIS_HEADER[lang])]
    out.append(line(labels[0], len(rows), felis_metrics([float(r["cufep"]) for r in rows], exp)))
    for k in range(n):
        out.append(line(labels[1].format(k=k + 1), len(rows),
                        felis_metrics([repeat_values(summary[r["ligand"]])[k] for r in rows], exp)))
    out.append(line(labels[2], len(rows), felis_metrics([float(r["fepplus"]) for r in rows], exp)))
    ja = {"Felis, 5 ns x 3, ByteFF25 AM1-BCC": "Felis、5 ns × 3 回、ByteFF25 AM1-BCC",
          "Felis, 3 ns x 3, ByteFF25 AM1-BCC": "Felis、3 ns × 3 回、ByteFF25 AM1-BCC",
          "Felis, 5 ns x 3, ByteFF25 ABCG2": "Felis、5 ns × 3 回、ByteFF25 ABCG2",
          "FEP+ as the paper gives it": "FEP+ (論文の表の値)"}
    for label, values in FELIS[name].items():
        out.append(row([ja.get(label, label) if lang == "ja" else label, ""] + [fmt(v) for v in values]))
    return "\n".join(out) + "\n"


def abfe_previous(name: str, previous: Path, lang: str) -> str:
    """This record and the one it replaced, by the definitions of the Felis paper (the same as the overview)."""
    rows, _ = abfe(name)
    old = sorted((r for r in read_csv(previous / name / "benchmark_report.csv") if r["cufep"] != ""),
                 key=lambda r: float(r["exp"]))
    labels = {"en": ("this record (8465a80, mean of 3 calculations)", "the record before (e77a6c5, 1 calculation)"),
              "ja": ("この記録 (8465a80、3 回の計算の平均)", "前の記録 (e77a6c5、1 回の計算)")}[lang]
    out = [row(FELIS_HEADER[lang]), "|" + "---|" * len(FELIS_HEADER[lang])]
    for label, part in zip(labels, (rows, old)):
        values = felis_metrics([float(r["cufep"]) for r in part], [float(r["exp"]) for r in part])
        out.append(row([label, str(len(part))] + [fmt(v) for v in values]))
    return "\n".join(out) + "\n"


# ----- relative calculations -----

def rbfe_tables(name: str) -> dict[str, list[list[str]]]:
    return report_tables(RESULTS / f"{name}_rbfe" / "rbfe_report.md")


def rbfe_previous(name: str, previous: Path, lang: str) -> str:
    """The statistics of this record beside those of the record it replaced, from the two reports."""
    new, old = rbfe_tables(name), report_tables(previous / f"{name}_rbfe" / "rbfe_report.md")
    head = {"en": ["statistic", "this record", "the record before (957a9cf)"],
            "ja": ["統計量", "この記録", "前の記録 (957a9cf)"]}[lang]
    labels = {"en": ("dG of the compounds, RMSE (kcal/mol)", "dG of the compounds, Pearson R^2",
                     "dG of the compounds, Kendall tau", "ddG of all edges, RMSE (kcal/mol)",
                     "ddG of the edges also in the published map, RMSE (kcal/mol)"),
              "ja": ("化合物の dG、RMSE (kcal/mol)", "化合物の dG、Pearson R²", "化合物の dG、Kendall τ",
                     "全 edge の ddG、RMSE (kcal/mol)", "公開マップにもある edge の ddG、RMSE (kcal/mol)")}[lang]
    out = [row(head), "|---|---|---|"]
    keys = (("RMSE (kcal/mol)", "dG"), ("Pearson R^2", "dG"), ("Kendall tau", "dG"), ("all", "edges"),
            ("map", "edges"))
    for label, (key, kind) in zip(labels, keys):
        cells = []
        for tables in (new, old):
            if kind == "dG":
                value, ci = statistic(tables["dG of the compounds against experiment"], key, "cuFEP")
            else:
                table = tables["ddG of the edges against experiment"]
                pick = "edges of the run" if key == "all" else "published map"
                r = next(x for x in table[1:] if pick in x[0] and x[2] == "RMSE (kcal/mol)")
                value, ci = parse_cell(r[table[0].index("cuFEP")])
            cells.append(fmt(value) + (f" [{fmt(ci[0])}, {fmt(ci[1])}]" if ci else ""))
        out.append(row([label] + cells))
    return "\n".join(out) + "\n"


# ----- the overview -----

def overview_values(name: str) -> dict[str, dict]:
    """Per method: centred dG RMSE, Kendall tau and Pearson R^2, each with its interval (None where there is none),
    and the number of compounds. From the two reports of the set and the published rows of Felis."""
    a = report_tables(RESULTS / name / "benchmark_report.md")["Agreement with experiment"]
    r = rbfe_tables(name)["dG of the compounds against experiment"]
    n_abfe = len(abfe(name)[0])
    n_rbfe = len(read_csv(RESULTS / f"{name}_rbfe" / "rbfe_report_ligands.csv"))
    labels = dict(STATISTICS)
    out = {
        "cuFEP ABFE": {"rmse": statistic(a, labels["centred_rmse"], "cuFEP"),
                       "tau": statistic(a, "Kendall tau", "cuFEP"), "r2": statistic(a, "Pearson R^2", "cuFEP"),
                       "n": n_abfe},
        "cuFEP RBFE": {"rmse": statistic(r, "RMSE (kcal/mol)", "cuFEP"), "tau": statistic(r, "Kendall tau", "cuFEP"),
                       "r2": statistic(r, "Pearson R^2", "cuFEP"), "n": n_rbfe},
        "FEP+": {"rmse": statistic(r, "RMSE (kcal/mol)", "FEP+"), "tau": statistic(r, "Kendall tau", "FEP+"),
                 "r2": statistic(r, "Pearson R^2", "FEP+"), "n": n_rbfe},
    }
    if "OpenFE" in r[0]:
        out["OpenFE"] = {"rmse": statistic(r, "RMSE (kcal/mol)", "OpenFE"),
                         "tau": statistic(r, "Kendall tau", "OpenFE"), "r2": statistic(r, "Pearson R^2", "OpenFE"),
                         "n": n_rbfe}
    f = FELIS[name][FELIS_MAIN]
    out["Felis"] = {"rmse": (f[4], None), "tau": (f[2], None), "r2": (f[0], None), "n": None}
    return out


METHOD_WORDS = {
    "en": {"cuFEP ABFE": "cuFEP, absolute (mean of 3 calculations of 5 ns)",
           "cuFEP RBFE": "cuFEP, relative (1 calculation of 5 ns per edge)",
           "FEP+": "FEP+ (published, relative)", "OpenFE": "OpenFE 1.0.1 (published, relative, 3 repeats of 5 ns)",
           "Felis": "Felis (the paper, absolute, 3 calculations of 5 ns)"},
    "ja": {"cuFEP ABFE": "cuFEP、絶対 (5 ns の計算 3 回の平均)",
           "cuFEP RBFE": "cuFEP、相対 (edge ごとに 5 ns の計算 1 回)",
           "FEP+": "FEP+ (公開値、相対)", "OpenFE": "OpenFE 1.0.1 (公開値、相対、5 ns × 3 回)",
           "Felis": "Felis (論文、絶対、5 ns の計算 3 回)"},
}


def overview_table(lang: str) -> str:
    head = {"en": ["set", "method", "compounds", "RMSE after centring (kcal/mol)", "Kendall tau", "Pearson R^2"],
            "ja": ["セット", "手法", "化合物", "中心化後の RMSE (kcal/mol)", "Kendall τ", "Pearson R²"]}[lang]
    out = [row(head), "|" + "---|" * len(head)]
    for name in SETS:
        for method, v in overview_values(name).items():
            cells = []
            for key in ("rmse", "tau", "r2"):
                value, ci = v[key]
                cells.append(fmt(value) + (f" [{fmt(ci[0])}, {fmt(ci[1])}]" if ci else ""))
            out.append(row([TITLE[name], METHOD_WORDS[lang][method], "" if v["n"] is None else str(v["n"])] + cells))
    return "\n".join(out) + "\n"


def offset_table(lang: str) -> str:
    """The offset of the two absolute methods, b = <experiment - prediction> (the Felis paper's definition)."""
    head = {"en": ["set", "method", "offset b (kcal/mol)"], "ja": ["セット", "手法", "オフセット b (kcal/mol)"]}[lang]
    out = [row(head), "|---|---|---|"]
    for name in SETS:
        rows, _ = abfe(name)
        b = felis_metrics([float(r["cufep"]) for r in rows], [float(r["exp"]) for r in rows])[3]
        out.append(row([TITLE[name], METHOD_WORDS[lang]["cuFEP ABFE"], fmt(b)]))
        out.append(row([TITLE[name], METHOD_WORDS[lang]["Felis"], fmt(FELIS[name][FELIS_MAIN][3])]))
    return "\n".join(out) + "\n"


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GUIDE, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "text.color": INK})
    return plt


def overview_statistics_figure(path: Path) -> None:
    """Two rows (RMSE after centring, Kendall tau), one column per set; one bar per method with its 95 % interval
    where the source gives one, and the value at its end."""
    plt = _pyplot()
    methods = ("cuFEP ABFE", "cuFEP RBFE", "FEP+", "OpenFE", "Felis")
    names = {"cuFEP ABFE": "cuFEP absolute\n(mean of 3)", "cuFEP RBFE": "cuFEP relative", "FEP+": "FEP+",
             "OpenFE": "OpenFE", "Felis": "Felis (paper)"}
    colours = {"cuFEP ABFE": ABFE_COLOUR, "cuFEP RBFE": RBFE_COLOUR}
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.8), dpi=150)
    for col, name in enumerate(SETS):
        values = overview_values(name)
        for rowi, (key, label, top) in enumerate((("rmse", "RMSE after centring (kcal/mol)", 2.5),
                                                  ("tau", "Kendall τ", 1.0))):
            ax = axes[rowi][col]
            for y, method in enumerate(methods):
                if method not in values:
                    ax.text(0.02, y, "no published result", va="center", fontsize=8, color=GUIDE)
                    continue
                value, ci = values[method][key]
                ax.barh(y, value, height=0.6, color=colours.get(method, PUBLISHED_COLOUR), zorder=2)
                end = value
                if ci:
                    ax.plot([ci[0], ci[1]], [y, y], color=INK, lw=1, zorder=3)
                    ax.plot([ci[0], ci[0]], [y - 0.12, y + 0.12], color=INK, lw=1, zorder=3)
                    ax.plot([ci[1], ci[1]], [y - 0.12, y + 0.12], color=INK, lw=1, zorder=3)
                    end = max(value, ci[1])
                ax.text(end + top * 0.02, y, f"{value:.2f}", va="center", fontsize=8)
            ax.set_xlim(0, top)
            ax.set_yticks(range(len(methods)), [names[m] for m in methods] if col == 0 else [])
            ax.set_ylim(len(methods) - 0.5, -0.5)
            ax.grid(axis="x", color="0.9", lw=0.8, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlabel(label)
            if rowi == 0:
                ax.set_title(f"{TITLE[name]} ({values['cuFEP RBFE']['n']} compounds)")
    fig.text(0.01, 0.005, "Bars: the value over all compounds of the set, each method centred on them; lines: 95 % "
             "bootstrap intervals over compounds\n(none published for Felis). Felis: 5 ns x 3, ByteFF25 AM1-BCC, "
             "as its paper gives it.", fontsize=7, color=GUIDE)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def overview_abfe_rbfe_figure(path: Path) -> list[str]:
    """The dG of the same compounds by both protocols of cuFEP, each centred on the compounds of the set, against
    experiment; one panel per set. Returns lines of facts."""
    import numpy as np

    plt = _pyplot()
    facts = []
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.2), dpi=150)
    for ax, name in zip(axes, SETS):
        rows, _ = abfe(name)
        rel = {r["ligand"]: r for r in read_csv(RESULTS / f"{name}_rbfe" / "rbfe_report_ligands.csv")}
        common = [r for r in rows if r["ligand"] in rel and rel[r["ligand"]]["cufep"] != ""]
        exp = np.array([float(r["exp"]) for r in common])
        a = np.array([float(r["cufep"]) for r in common])
        a_err = np.array([float(r["cufep_std"]) for r in common])
        b = np.array([float(rel[r["ligand"]]["cufep"]) for r in common])
        b_err = np.array([float(rel[r["ligand"]]["cufep_error"]) for r in common])
        a_c, b_c = a - a.mean() + exp.mean(), b - b.mean() + exp.mean()
        lo = min(exp.min(), (a_c - a_err).min(), (b_c - b_err).min()) - 0.8
        hi = max(exp.max(), (a_c + a_err).max(), (b_c + b_err).max()) + 0.8
        ax.fill_between([lo, hi], [lo - 1, hi - 1], [lo + 1, hi + 1], color="0.93", zorder=0, lw=0)
        ax.plot([lo, hi], [lo, hi], color=GUIDE, lw=1, zorder=1)
        # a NOT RELIABLE result is drawn open, as the figures of the reports draw it; it counts like the others
        a_open = np.array(["NOT RELIABLE" in r["flags"] for r in common])
        b_open = np.zeros(len(common), dtype=bool)
        for values, err, open_, colour, marker, label in (
                (a_c, a_err, a_open, ABFE_COLOUR, "o", "absolute, mean of 3"),
                (b_c, b_err, b_open, RBFE_COLOUR, "^", "relative")):
            m = metrics(list(values), list(exp))
            ax.errorbar(exp[~open_], values[~open_], yerr=err[~open_], fmt=marker, ms=6, color=colour, mec="white",
                        mew=1, capsize=2, elinewidth=1, zorder=3,
                        label=f"cuFEP {label}: RMSE {m['rmse']:.2f}, Kendall τ {m['kendall_tau']:.2f}")
            if open_.any():
                ax.errorbar(exp[open_], values[open_], yerr=err[open_], fmt=marker, ms=6, color=colour, mfc="white",
                            mew=1.5, capsize=2, elinewidth=1, zorder=4)
            facts.append(f"{name} {label}: n {len(values)}, centred RMSE {m['rmse']:.3f}, tau {m['kendall_tau']:.3f}")
        diff = a_c - b_c
        facts.append(f"{name} absolute - relative after centring: RMS {np.sqrt(np.mean(diff ** 2)):.3f}, largest "
                     + ", ".join(f"{common[i]['ligand']} {diff[i]:+.2f}" for i in np.argsort(-np.abs(diff))[:4]))
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("experiment dG (kcal/mol)")
        ax.set_ylabel("calculated dG, centred (kcal/mol)")
        ax.set_title(f"{TITLE[name]}: the same {len(common)} compounds")
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.text(0.01, 0.0, "Each protocol centred on the compounds of the set. Error bars: absolute, the standard "
             "deviation of the three calculations; relative, the standard error.\nOpen circle: a NOT RELIABLE result "
             "(counted like the others).", fontsize=7, color=GUIDE)
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return facts


# ----- facts for the text -----

def facts() -> list[str]:
    out = []
    for name in SETS:
        rows, summary = abfe(name)
        reps = [x for s in summary.values() for x in s["repeats"]]
        complex_ = [x["lambda_windows"]["complex"] for x in reps]
        solvent = [x["lambda_windows"]["solvent"] for x in reps]
        overlaps = [min(x["min_overlap"].values()) for x in reps]
        backends = Counter(x["backend_complex"] for x in reps) + Counter(x["backend_solvent"] for x in reps)
        restraints = Counter(restraint_of(x) for x in reps)
        frames = [((x.get("restraint_choice") or {}).get("interaction") or {}).get("frames") for x in reps]
        sds = sorted(float(r["cufep_std"]) for r in rows)
        out += [f"ABFE {name}: ligands {len(rows)}, calculations {len(reps)}, complex windows {min(complex_)}-"
                f"{max(complex_)}, solvent windows {min(solvent)}-{max(solvent)}, lowest overlap per calculation "
                f"{min(overlaps):.3f}-{max(overlaps):.3f}, legs by backend {dict(backends)}",
                f"ABFE {name}: restraints {dict(restraints)}, frames {min(f for f in frames if f)}-"
                f"{max(f for f in frames if f)} of 800",
                f"ABFE {name}: SD over calculations median {statistics.median(sds):.2f} (sorted {sds}), largest "
                + max(rows, key=lambda r: float(r["cufep_std"]))["ligand"],
                f"ABFE {name}: few independent samples in {sum('few independent samples' in r['flags'] for r in rows)}"
                f" ligands; NOT RELIABLE: {[r['ligand'] for r in rows if 'NOT RELIABLE' in r['flags']]}",
                f"ABFE {name}: largest |mean - exp|: " + ", ".join(
                    f"{r['ligand']} {float(r['cufep_minus_exp']):+.2f}"
                    for r in sorted(rows, key=lambda r: -abs(float(r["cufep_minus_exp"])))[:5]),
                f"ABFE {name}: more strongly bound than experiment: "
                f"{sum(float(r['cufep_minus_exp']) < 0 for r in rows)}"
                f" of {len(rows)}"]
        edges = read_csv(RESULTS / f"{name}_rbfe" / "rbfe_report_edges.csv")
        stock = [e["edge"] for e in edges if "openmm" in (e["backend_complex"], e["backend_solvent"])]
        windows = [int(e[k]) for e in edges for k in ("windows_complex", "windows_solvent") if e[k]]
        overl = [float(e[k]) for e in edges for k in ("lowest_overlap_complex", "lowest_overlap_solvent") if e[k]]
        err = sorted(edges, key=lambda e: -abs(float(e["cufep_ddg"]) - float(e["exp_ddg"])))[:5]
        out += [f"RBFE {name}: edges {len(edges)}, windows {min(windows)}-{max(windows)}, lowest overlap "
                f"{min(overl):.3f}-{max(overl):.3f}, on stock OpenMM {stock}, "
                f"few samples {[e['edge'] for e in edges if e['few_independent_samples']]}, "
                f"NOT RELIABLE {[e['edge'] for e in edges if e['not_reliable']]}",
                f"RBFE {name}: largest |ddG - exp|: " + ", ".join(
                    f"{e['edge']} {float(e['cufep_ddg']) - float(e['exp_ddg']):+.2f}" for e in err)]
        lig = read_csv(RESULTS / f"{name}_rbfe" / "rbfe_report_ligands.csv")
        out.append(f"RBFE {name}: largest |dG - exp| (as estimated): " + ", ".join(
            f"{r['ligand']} {float(r['cufep_minus_exp']):+.2f}"
            for r in sorted(lig, key=lambda r: -abs(float(r["cufep_minus_exp"])))[:5]))
    return out


TABLE_BLOCK = re.compile(r"(<!-- table: (\S+) -->\n).*?(<!-- /table -->)", re.DOTALL)


def fill_pages(written: dict[str, str]) -> None:
    """Put the tables into the pages of the wiki: the text between `<!-- table: KEY -->` and `<!-- /table -->` of a
    page becomes the table KEY in the language of the page (Japanese for a name that ends in -ja)."""
    for page in sorted((ROOT / "docs" / "wiki").glob("Accuracy*.md")):
        lang = "ja" if page.stem.endswith("-ja") else "en"
        text = page.read_text()

        def table(m: re.Match, lang: str = lang) -> str:
            # blank lines around the table: a line right after a table would be read as a row of it
            return m.group(1) + "\n" + written[f"{m.group(2)}.{lang}"] + "\n" + m.group(3)

        filled = TABLE_BLOCK.sub(table, text)
        if filled != text:
            page.write_text(filled)
            print(f"tables filled in {page}")


def main(argv: list[str]) -> None:
    previous = Path(argv[argv.index("--previous") + 1]) if "--previous" in argv else None
    OUT.mkdir(parents=True, exist_ok=True)
    IMAGES.mkdir(parents=True, exist_ok=True)
    written = {}
    for lang in ("en", "ja"):
        written[f"overview.{lang}"] = overview_table(lang)
        written[f"offset.{lang}"] = offset_table(lang)
        for name in SETS:
            a = report_tables(RESULTS / name / "benchmark_report.md")
            written[f"abfe_{name}_statistics.{lang}"] = markdown(a["Agreement with experiment"], lang)
            if "Agreement with experiment by the check of overlap" in a:
                written[f"abfe_{name}_breakdown.{lang}"] = markdown(
                    a["Agreement with experiment by the check of overlap"], lang)
            written[f"abfe_{name}_ligands.{lang}"] = abfe_ligands(name, lang)
            written[f"abfe_{name}_checks.{lang}"] = abfe_checks(name, lang)
            written[f"abfe_{name}_felis.{lang}"] = abfe_felis(name, lang)
            r = rbfe_tables(name)
            for key, title in (("dg", "dG of the compounds against experiment"),
                               ("edge_statistics", "ddG of the edges against experiment"),
                               ("compounds", "Compounds (kcal/mol)"), ("edges", "Edges (kcal/mol)"),
                               ("cycles", "Cycle closures (kcal/mol)")):
                if title in r:
                    written[f"rbfe_{name}_{key}.{lang}"] = markdown(r[title], lang)
            if previous:
                written[f"abfe_{name}_previous.{lang}"] = abfe_previous(name, previous, lang)
                written[f"rbfe_{name}_previous.{lang}"] = rbfe_previous(name, previous, lang)
    for key, text in written.items():
        (OUT / f"{key}.md").write_text(text)
    fill_pages(written)
    for name in SETS:
        for source, target in ((RESULTS / name / "benchmark_report.png", f"abfe_{name}_scatter.png"),
                               (RESULTS / name / "benchmark_report_ligands.png", f"abfe_{name}_ligands.png"),
                               (RESULTS / f"{name}_rbfe" / "rbfe_report.png", f"rbfe_{name}_dg.png"),
                               (RESULTS / f"{name}_rbfe" / "rbfe_report_edges.png", f"rbfe_{name}_edges.png")):
            shutil.copyfile(source, IMAGES / target)
    overview_statistics_figure(IMAGES / "overview_statistics.png")
    lines = facts() + overview_abfe_rbfe_figure(IMAGES / "overview_abfe_rbfe.png")
    (OUT / "facts.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"{len(written)} tables in {OUT}; figures in {IMAGES}")


if __name__ == "__main__":
    main(sys.argv[1:])
