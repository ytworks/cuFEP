"""Render a pilot or full JSON report to a PNG beside it, without reading run directories.

    scripts/in_docker.sh python spikes/rbfe_window_plot.py ROOT/pilot.json
    scripts/in_docker.sh python spikes/rbfe_window_plot.py ROOT/full.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from cufep.files import publish

ARMS = ("w9", "w12", "w16")
INK, GREY, PURPLE = "#172c42", "#4c6174", "#765696"
STYLE = {"exp": ("Experiment", INK, "|"), "w9": ("9 windows", "#1568a3", "o"),
         "w12": ("12 windows", "#c35511", "^"), "w16": ("16 windows", "#008374", "s"),
         "bennett": ("Bennett", PURPLE, "D"), "ccc": ("CCC", PURPLE, "D"),
         "fepplus": ("Published", PURPLE, "D")}


def panel(ax, title, labels):
    ax.set_title(title, loc="left", color=INK, weight="bold", fontsize=12, pad=10)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=GREY, pad=7)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dbe2e8", lw=0.7)
    ax.locator_params(axis="x", nbins=6)
    for i in range(1, len(labels), 2):
        ax.axhspan(i - 0.5, i + 0.5, color="#f4f7fa", lw=0, zorder=0)


def point(arm):
    label, colour, marker = STYLE[arm]
    return dict(label=label, color=colour, marker=marker, ls="none", mfc="white" if marker == "D" else colour)


def estimate(ax, y, arm, value, limits=None, flags=""):
    _, colour, marker = STYLE[arm]
    text = "—"
    if value is not None:
        text = f"{value:.2f}" + flags
        if limits is not None:
            ax.hlines(y, *limits, color=colour, lw=1.7)
            ax.plot(limits, [y, y], "|", color=colour)
        ax.plot(value, y, ms=10 if marker == "|" else 5, **point(arm))
    ax.text(1.04, y, text, transform=ax.get_yaxis_transform(), va="center", color=colour, weight="bold")


def pilot(fig, groups):
    axes = fig.subplots(2, 2, sharex="col")
    fig.subplots_adjust(left=0.13, right=0.91, top=0.82, bottom=0.15, wspace=0.58, hspace=0.36)
    fig.text(0.04, 0.9, "Four selected edges   /   ΔΔG = G(B) − G(A) in kcal/mol   /   Bars show ±1 SE", color=GREY)
    for panels, group in zip(axes.T, groups, strict=True):
        for ax, edge in zip(panels, group["expected"], strict=True):
            rows = {r["arm"]: r for r in group["rows"] if r["id"] == edge}
            public = group["fepplus"]["edges"].get(edge, {})
            methods = (*ARMS, "bennett", "ccc")
            title = group["target"].upper() + "   ·   " + edge.replace("~", " → ")
            panel(ax, title, [STYLE[k][0] for k in ("exp", *methods)])
            exp = rows["w9"]["experiment"]
            ax.axvline(exp, color=INK, lw=1, ls="--")
            estimate(ax, 0, "exp", exp)
            for y, arm in enumerate(methods, 1):
                flags = ""
                if arm in ARMS:
                    r = rows[arm]
                    value, se = (r["prediction"], r["se"]) if r["complete"] else (None, None)
                    flags = ("*" if r["not_reliable"] else "") + ("†" if r["few_samples"] else "")
                else:
                    value, se = public.get(arm), public.get(arm + "_se")
                limits = (value - se, value + se) if value is not None and se is not None else None
                estimate(ax, y, arm, value, limits, flags)
    fig.text(0.04, 0.055, "* NOT RELIABLE     † Few samples     — Unavailable     ◇ Published Bennett and CCC "
             "(Ross et al., 2023)", color=GREY)


def full(fig, groups):
    panels = fig.subplots(2, 2, sharex="row", height_ratios=(1, 5))
    fig.subplots_adjust(left=0.11, right=0.93, top=0.83, bottom=0.1, wspace=0.4, hspace=0.27)
    handles = [Line2D([], [], ms=13 if k == "exp" else 6, **point(k)) for k in ("exp", *ARMS, "fepplus")]
    fig.legend(handles=handles, ncols=5, loc="upper left", bbox_to_anchor=(0.03, 0.93),
               frameon=False, labelcolor=INK, handletextpad=0.3)
    for (ax, lig), group in zip(panels.T, groups, strict=True):
        target = group["target"].upper()
        paired = group.get("complete_arms", group)
        n = f"{len(paired['common'])}/{len(group['expected'])}"
        panel(ax, f"{target}   ·   ΔΔG RMSE   ·   {n} paired edges", [STYLE[k][0] for k in ARMS])
        if not paired["common"]:
            ax.xaxis.set_visible(False)
            ax.text(0.5, 0.5, "No paired edges yet", ha="center", va="center", color=GREY, transform=ax.transAxes)
        for i, arm in enumerate(ARMS):
            score = paired["scores"].get(arm, {})
            estimate(ax, i, arm, score.get("rmse"), score.get("rmse_ci95"))
        data = group["dg"]
        ligands = sorted(data["fepplus"]["rows"], key=lambda r: r["experiment"])
        names = [r["id"] for r in ligands]
        panel(lig, f"{target}   ·   Ligand ΔG", names)
        for y, r in enumerate(ligands):
            lig.vlines(r["experiment"], y - 0.38, y + 0.38, color=INK, lw=1.7)
        for i, arm in enumerate((*ARMS, "fepplus")):
            rows = data[arm]["rows"]
            lig.plot([r["prediction"] for r in rows], [names.index(r["id"]) + 0.2 * (i - 1.5) for r in rows],
                     ms=4.5, **point(arm))
    panels[0, 0].set_xlim(left=0)
    fig.text(0.04, 0.03, "Units in kcal/mol. Bars show 95% bootstrap intervals across paired edges, including flags.\n"
             "Ligand ΔG uses complete networks aligned to the experimental mean. ◇ Published by Ross et al. (2023).",
             color=GREY, linespacing=1.5)


def ligand_table(group, path):
    """Predictions and signed errors side by side on the common experimental scale."""
    arms = (*ARMS, "fepplus")
    fits = group["dg"]
    if sum(bool(fits[a]["scores"]) for a in ARMS) < 2:
        return
    rows = {a: {r["id"]: r for r in fits[a]["rows"]} for a in arms}
    names = sorted(rows["w9"], key=lambda k: rows["w9"][k]["experiment"])
    fig = Figure(figsize=(10, 9))
    ax = fig.add_axes([0.04, 0.085, 0.92, 0.75])
    ax.set(xlim=(0, 10), ylim=(len(names) + 2.35, -1.9))
    ax.axis("off")
    fig.text(0.04, 0.947, f"{group['target'].upper()}    /    Ligand ΔG vs experiment", color=INK,
             fontsize=17, weight="bold")
    fig.text(0.04, 0.905, f"{len(names)} ligands    ·    Mean aligned to experiment    ·    kcal/mol", color=GREY)

    def label(x, y, text, bold=False, color=INK, align="center"):
        ax.text(x, y, text, va="center", ha=align, fontsize=10, color=color, weight="bold" if bold else "normal")

    label(0.05, -0.9, "Ligand", True, align="left")
    label(1.54, -0.9, "Exp.", True)
    for i, key in enumerate(names):
        if i % 2 == 0:
            ax.axhspan(i - 0.5, i + 0.5, color="#f3f6fa", lw=0)
        label(0.05, i, key, align="left")
        label(1.54, i, f"{rows['w9'][key]['experiment']:.2f}", True)
    for j, title in enumerate(("RMSE", "MAE", "Kendall τ")):
        label(0.05, len(names) + j, title, True, align="left")
    for i, arm in enumerate(arms):
        x = 3.0 + 2 * i
        label(x, -1.5, STYLE[arm][0], True, STYLE[arm][1])
        if not fits[arm]["scores"]:
            label(x, -0.88, "Incomplete", color=GREY)
            continue
        label(x - 0.45, -0.88, "ΔG", color=GREY)
        label(x + 0.45, -0.88, "Error", color=GREY)
        for y, key in enumerate(names):
            row = rows[arm][key]
            err = row["error"]
            ax.barh(y, 0.86, height=0.90, left=x + 0.02, color="#bd5315" if err > 0 else "#126899",
                    alpha=min(0.42, 0.26 * abs(err)), lw=0)
            label(x - 0.45, y, f"{row['prediction']:.2f}")
            label(x + 0.45, y, f"{err:+.2f}")
        for j, metric in enumerate(("rmse", "mue", "kendall_tau")):
            stat = fits[arm]["scores"][metric]
            label(x, len(names) + j, "—" if stat is None else f"{stat:.3f}", True, STYLE[arm][1])
    ax.axhline(len(names) - 0.5, color=INK, lw=0.8)
    fig.text(0.04, 0.024, "Error = prediction − experiment. Blue indicates a more negative ΔG, orange a more positive "
             "ΔG.\nPublished values from Ross et al. (2023).", color=GREY, fontsize=9)
    publish(path, lambda tmp: fig.savefig(tmp, format="png", dpi=150))


def plot(report, path):
    if report["scope"] == "full":
        for group in report["groups"]:
            ligand_table(group, path.with_name(f"{path.stem}_dg_{group['target']}.png"))
    draw, height = {"pilot": (pilot, 7), "full": (full, 11)}[report["scope"]]
    fig = Figure(figsize=(12, height))
    fig.text(0.04, 0.95, "RBFE   /   REST2 initial windows", color=INK, fontsize=18, weight="bold", va="center")
    fig.text(0.96, 0.95, "One run per edge   ·   9-window results reused", ha="right", va="center", color=GREY)
    draw(fig, report["groups"])
    return publish(path, lambda tmp: fig.savefig(tmp, format="png", dpi=150))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    source = parser.parse_args().report
    plot(json.loads(source.read_text()), source.with_suffix(".png"))
