"""Tables and figures of the accuracy pages of the wiki (docs/wiki/Accuracy*.md) from the recorded benchmark runs:
absolute calculations in benchmarks/results/<set>, relative ones in benchmarks/results/<set>_rbfe. English and
Japanese get the same numbers.

The statistics are those of the reports of the records (`cufep benchmark report`), taken from their tables; the
values of Felis are those its paper publishes. The figures of each run are those of its report, copied unchanged;
the figure of the overview is drawn here from the same numbers. Run inside the image:

    scripts/in_docker.sh python spikes/wiki_tables.py

The tables go into the pages between `<!-- table: KEY -->` and `<!-- /table -->`; the figures into docs/wiki/images/.
"""
from __future__ import annotations

import csv
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"
WIKI = ROOT / "docs" / "wiki"
IMAGES = WIKI / "images"
SETS = ("tyk2", "a2a")
TITLE = {"tyk2": "TYK2", "a2a": "A2A"}

#: Felis (ByteDance Seed), arXiv:2603.22274 version 3, ByteFF25 with AM1-BCC charges, three calculations of 5 ns
#: averaged: R^2, Kendall tau, offset b = <experiment - prediction>, RMSE after the offset (kcal/mol)
FELIS = {"tyk2": {"r2": 0.69, "tau": 0.68, "b": 0.04, "rmse": 0.82},
         "a2a": {"r2": 0.55, "tau": 0.65, "b": 2.74, "rmse": 1.16}}

WORDS = {
    "en": {"set": "set", "method": "method", "compounds": "compounds", "rmse": "RMSE after centring (kcal/mol)",
           "tau": "Kendall tau", "r2": "Pearson R^2", "mse": "mean signed error (kcal/mol)", "statistic": "statistic",
           "ligand": "ligand", "compound": "compound", "edge": "edge", "exp": "experiment", "sd": "SD",
           "se": "SE", "calc_exp": "cuFEP - experiment", "fep_exp": "FEP+ - experiment",
           "abfe": "cuFEP ABFE (5 ns x 3)", "rbfe": "cuFEP RBFE (5 ns x 1 per edge)", "fep": "FEP+ (published)",
           "openfe": "OpenFE (published)", "felis": "Felis ABFE (paper, 5 ns x 3)", "felis_col": "Felis (paper)",
           "dg_rmse": "dG: RMSE after centring (kcal/mol)", "dg_tau": "dG: Kendall tau", "dg_r2": "dG: Pearson R^2",
           "edges_all": "ddG: RMSE, the {n} edges of the run (kcal/mol)",
           "edges_map": "ddG: RMSE, the {n} edges of the FEP+ map (kcal/mol)"},
    "ja": {"set": "セット", "method": "手法", "compounds": "化合物", "rmse": "中心化後の RMSE (kcal/mol)",
           "tau": "Kendall τ", "r2": "Pearson R²", "mse": "平均符号誤差 (kcal/mol)", "statistic": "統計量",
           "ligand": "リガンド", "compound": "化合物", "edge": "edge", "exp": "実験値", "sd": "SD",
           "se": "標準誤差", "calc_exp": "cuFEP − 実験値", "fep_exp": "FEP+ − 実験値",
           "abfe": "cuFEP ABFE (5 ns × 3 回)", "rbfe": "cuFEP RBFE (edge ごとに 5 ns × 1 回)", "fep": "FEP+ (公開値)",
           "openfe": "OpenFE (公開値)", "felis": "Felis ABFE (論文値、5 ns × 3 回)", "felis_col": "Felis (論文値)",
           "dg_rmse": "dG: 中心化後の RMSE (kcal/mol)", "dg_tau": "dG: Kendall τ", "dg_r2": "dG: Pearson R²",
           "edges_all": "ddG: RMSE、この計算の {n} edge (kcal/mol)",
           "edges_map": "ddG: RMSE、FEP+ のマップにある {n} edge (kcal/mol)"},
}


def read_csv(path: Path) -> list[dict]:
    with open(path) as fh:
        return list(csv.DictReader(fh))


def fmt(value, sign: bool = False) -> str:
    if value is None:
        return ""
    return (f"{value:+.2f}" if sign else f"{value:.2f}").replace("-0.00", "0.00").replace("+-", "-")


def with_ci(value, ci) -> str:
    return fmt(value) + (f" [{fmt(ci[0])}, {fmt(ci[1])}]" if ci else "")


def table(head: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def report_tables(path: Path) -> dict[str, list[list[str]]]:
    """The first table under each `## ` heading of a report (markdown): rows of cells, the header first."""
    tables, heading, current = {}, None, None
    for line in path.read_text().splitlines():
        if line.startswith("## "):
            heading, current = line[3:].strip(), None
        elif line.startswith("|") and heading is not None:
            if current is None and heading not in tables:
                current = tables.setdefault(heading, [])
            if current is not None and not re.fullmatch(r"\|(-+\|)+", line.strip()):
                current.append([c.strip() for c in line.strip().strip("|").split("|")])
        else:
            current = None
    return tables


def parse(cell: str) -> tuple[float | None, tuple | None]:
    m = re.fullmatch(r"(-?[\d.]+)(?: \[(-?[\d.]+), (-?[\d.]+)\])?", cell)
    if not m:
        return None, None
    return float(m.group(1)), (float(m.group(2)), float(m.group(3))) if m.group(2) else None


def stat(tab: list[list[str]], label: str, column: str) -> tuple[float | None, tuple | None]:
    if column not in tab[0]:
        return None, None
    col = tab[0].index(column)
    return parse(next(r for r in tab[1:] if r[0] == label)[col])


# ----- absolute -----

def abfe_report(name: str) -> list[list[str]]:
    return report_tables(RESULTS / name / "benchmark_report.md")["Agreement with experiment"]


def abfe_statistics(name: str, lang: str) -> str:
    w, a, f = WORDS[lang], abfe_report(name), FELIS[name]
    rows = []
    for key, label, felis in (("rmse", "RMSE after removing the mean error (kcal/mol)", f["rmse"]),
                              ("tau", "Kendall tau", f["tau"]), ("r2", "Pearson R^2", f["r2"]),
                              ("mse", "mean signed error (kcal/mol)", -f["b"])):
        rows.append([w[key], with_ci(*stat(a, label, "cuFEP")), with_ci(*stat(a, label, "FEP+")), fmt(felis)])
    return table([w["statistic"], "cuFEP", "FEP+", w["felis_col"]], rows)


def abfe_ligands(name: str, lang: str) -> str:
    w = WORDS[lang]
    rows = sorted((r for r in read_csv(RESULTS / name / "benchmark_report.csv") if r["cufep"] != ""),
                  key=lambda r: float(r["exp"]))
    out = []
    for r in rows:
        ligand = r["ligand"] + (" (NOT RELIABLE)" if "NOT RELIABLE" in r["flags"] else "")
        out.append([ligand, fmt(float(r["exp"])), fmt(float(r["cufep"])), fmt(float(r["cufep_std"])),
                    fmt(float(r["fepplus"])), fmt(float(r["cufep_minus_exp"]), True),
                    fmt(float(r["fepplus_minus_exp"]), True)])
    return table([w["ligand"], w["exp"], "cuFEP", w["sd"], "FEP+", w["calc_exp"], w["fep_exp"]], out)


# ----- relative -----

def rbfe_report(name: str) -> dict[str, list[list[str]]]:
    return report_tables(RESULTS / f"{name}_rbfe" / "rbfe_report.md")


def rbfe_statistics(name: str, lang: str) -> str:
    w, r = WORDS[lang], rbfe_report(name)
    dg, edges = r["dG of the compounds against experiment"], r["ddG of the edges against experiment"]
    openfe = "OpenFE" in dg[0]
    head = [w["statistic"], "cuFEP", "FEP+"] + (["OpenFE"] if openfe else [])
    rows = []
    for key, label in (("dg_rmse", "RMSE (kcal/mol)"), ("dg_tau", "Kendall tau"), ("dg_r2", "Pearson R^2")):
        rows.append([w[key]] + [with_ci(*stat(dg, label, m)) for m in head[1:]])
    col = {m: edges[0].index(m) for m in ("cuFEP", "FEP+ Bennett", "OpenFE")}
    rmse = [e for e in edges[1:] if e[2] == "RMSE (kcal/mol)"]
    every = next(e for e in rmse if "edges of the run" in e[0])
    in_openfe = next((e for e in rmse if "OpenFE's network" in e[0]), None)
    in_map = next(e for e in rmse if "published map" in e[0])
    row = [w["edges_all"].format(n=every[1]), with_ci(*parse(every[col["cuFEP"]])), ""]
    if openfe:
        row.append(with_ci(*parse(in_openfe[col["OpenFE"]])) if in_openfe and in_openfe[1] == every[1] else "")
    rows.append(row)
    row = [w["edges_map"].format(n=in_map[1]), with_ci(*parse(in_map[col["cuFEP"]])),
           with_ci(*parse(in_map[col["FEP+ Bennett"]]))]
    rows.append(row + ([""] if openfe else []))
    return table(head, rows)


def rbfe_compounds(name: str, lang: str) -> str:
    w = WORDS[lang]
    rows = sorted(read_csv(RESULTS / f"{name}_rbfe" / "rbfe_report_ligands.csv"), key=lambda r: float(r["exp"]))
    openfe = any(r["openfe"] for r in rows)
    out = [[r["ligand"], fmt(float(r["exp"])), fmt(float(r["cufep"])), fmt(float(r["cufep_error"])),
            fmt(float(r["fepplus"]))] + ([fmt(float(r["openfe"])) if r["openfe"] else "-"] if openfe else [])
           for r in rows]
    return table([w["compound"], w["exp"], "cuFEP", w["se"], "FEP+"] + (["OpenFE"] if openfe else []), out)


def rbfe_edges(name: str, lang: str) -> str:
    w = WORDS[lang]
    rows = read_csv(RESULTS / f"{name}_rbfe" / "rbfe_report_edges.csv")
    openfe = any(r["openfe_ddg"] for r in rows)
    out = []
    for r in rows:
        fep = fmt(float(r["fepplus_bennett_ddg"]), True) if r["fepplus_bennett_ddg"] else "-"
        cells = [f"{r['ligand_a']} → {r['ligand_b']}", fmt(float(r["exp_ddg"]), True), fmt(float(r["cufep_ddg"]), True),
                 fmt(float(r["cufep_error"])), fep]
        if openfe:
            cells.append(fmt(float(r["openfe_ddg"]), True) if r["openfe_ddg"] else "-")
        out.append(cells)
    return table([w["edge"], w["exp"], "cuFEP", w["se"], "FEP+"] + (["OpenFE"] if openfe else []), out)


# ----- overview -----

def overview_values(name: str) -> dict[str, dict]:
    a, dg = abfe_report(name), rbfe_report(name)["dG of the compounds against experiment"]
    out = {"abfe": {k: stat(a, label, "cuFEP") for k, label in
                    (("rmse", "RMSE after removing the mean error (kcal/mol)"), ("tau", "Kendall tau"),
                     ("r2", "Pearson R^2"))}}
    for key, column in (("rbfe", "cuFEP"), ("fep", "FEP+"), ("openfe", "OpenFE")):
        if column in dg[0]:
            out[key] = {k: stat(dg, label, column) for k, label in
                        (("rmse", "RMSE (kcal/mol)"), ("tau", "Kendall tau"), ("r2", "Pearson R^2"))}
    f = FELIS[name]
    out["felis"] = {"rmse": (f["rmse"], None), "tau": (f["tau"], None), "r2": (f["r2"], None)}
    return out


def overview(lang: str) -> str:
    w = WORDS[lang]
    rows = []
    for name in SETS:
        n = len(json.loads((RESULTS / name / "summary.json").read_text()))
        for method, v in overview_values(name).items():
            rows.append([TITLE[name], w[method], "" if method == "felis" else str(n)]
                        + [with_ci(*v[k]) for k in ("rmse", "tau", "r2")])
    return table([w["set"], w["method"], w["compounds"], w["rmse"], w["tau"], w["r2"]], rows)


def overview_figure(path: Path) -> None:
    """One bar per method, RMSE after centring and Kendall tau, one column per set; 95 % intervals where given."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, guide, grey = "#1f1f1e", "#8a8a84", "#9a9993"
    colours = {"abfe": "#2a78d6", "rbfe": "#1baf7a"}
    names = {"abfe": "cuFEP ABFE", "rbfe": "cuFEP RBFE", "fep": "FEP+", "openfe": "OpenFE", "felis": "Felis (paper)"}
    methods = list(names)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": guide, "text.color": ink})
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.6), dpi=150)
    for col, name in enumerate(SETS):
        values = overview_values(name)
        for row, (key, label, top) in enumerate((("rmse", "RMSE after centring (kcal/mol)", 2.5),
                                                 ("tau", "Kendall τ", 1.0))):
            ax = axes[row][col]
            for y, method in enumerate(methods):
                if method not in values:
                    ax.text(0.02, y, "no published result", va="center", fontsize=8, color=guide)
                    continue
                value, ci = values[method][key]
                ax.barh(y, value, height=0.6, color=colours.get(method, grey), zorder=2)
                end = value
                if ci:
                    ax.errorbar(value, y, xerr=[[value - ci[0]], [ci[1] - value]], color=ink, lw=1, capsize=3,
                                zorder=3)
                    end = ci[1]
                ax.text(end + top * 0.02, y, f"{value:.2f}", va="center", fontsize=8)
            ax.set_xlim(0, top)
            ax.set_yticks(range(len(methods)), [names[m] for m in methods] if col == 0 else [])
            ax.set_ylim(len(methods) - 0.5, -0.5)
            ax.grid(axis="x", color="0.9", lw=0.8, zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlabel(label)
            if row == 0:
                ax.set_title(TITLE[name])
    fig.text(0.01, 0.005, "Each method centred on the compounds of the set; lines: 95 % bootstrap intervals over "
             "compounds (none published for Felis).", fontsize=7, color=guide)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, facecolor="white")
    plt.close(fig)


TABLE_BLOCK = re.compile(r"(<!-- table: (\S+) -->\n).*?(<!-- /table -->)", re.DOTALL)


def main() -> None:
    written = {}
    for lang in ("en", "ja"):
        written[f"overview.{lang}"] = overview(lang)
        for name in SETS:
            written[f"abfe_{name}_statistics.{lang}"] = abfe_statistics(name, lang)
            written[f"abfe_{name}_ligands.{lang}"] = abfe_ligands(name, lang)
            written[f"rbfe_{name}_statistics.{lang}"] = rbfe_statistics(name, lang)
            written[f"rbfe_{name}_compounds.{lang}"] = rbfe_compounds(name, lang)
            written[f"rbfe_{name}_edges.{lang}"] = rbfe_edges(name, lang)
    for page in sorted(WIKI.glob("Accuracy*.md")):
        lang = "ja" if page.stem.endswith("-ja") else "en"
        text = page.read_text()
        # blank lines around a table: a line right after a table would be read as a row of it
        filled = TABLE_BLOCK.sub(lambda m, lang=lang: m.group(1) + "\n" + written[f"{m.group(2)}.{lang}"] + "\n"
                                 + m.group(3), text)
        if filled != text:
            page.write_text(filled)
            print(f"tables filled in {page}")
    IMAGES.mkdir(parents=True, exist_ok=True)
    for name in SETS:
        for source, target in ((RESULTS / name / "benchmark_report.png", f"abfe_{name}_scatter.png"),
                               (RESULTS / name / "benchmark_report_ligands.png", f"abfe_{name}_ligands.png"),
                               (RESULTS / f"{name}_rbfe" / "rbfe_report.png", f"rbfe_{name}_dg.png"),
                               (RESULTS / f"{name}_rbfe" / "rbfe_report_edges.png", f"rbfe_{name}_edges.png")):
            shutil.copyfile(source, IMAGES / target)
    overview_figure(IMAGES / "overview_statistics.png")


if __name__ == "__main__":
    main()
