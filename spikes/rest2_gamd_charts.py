"""Plot the comparison record as supplied. No fitting, recentering or scoring here."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from cufep.files import publish

INK, MUTED, GRID = "#14283f", "#475e74", "#dbe4ec"
STYLE = {"combined": ("#006e66", "o"), "past": ("#365eac", "s"),
         "fepplus": ("#bc4e08", "D"), "ccc": ("#7e4995", "^")}


def _figure(panel):
    labels, series = panel["ids"], panel["series"]
    n = len(labels)
    x = np.asarray(panel["experiment"], dtype=float)
    values = np.asarray([s["values"] for s in series], dtype=float)
    if (not n or not series or x.shape != (n,) or values.shape != (len(series), n)
            or not np.isfinite(x).all() or not np.isfinite(values).all()):
        raise ValueError("a chart requires complete, aligned predictions")
    width, height = 12.8, max(7.9, 2.2 + 0.31 * n)
    fig = Figure(figsize=(width, height), facecolor="white")

    def text(left, top, label, size=10, color=INK, align="left", weight="normal"):
        fig.text(left / width, 1 - top / height, label, fontsize=size, color=color, ha=align, va="center",
                 weight=weight)

    text(0.35, 0.38, panel["title"], 18, weight="bold")
    text(12.45, 0.38, f"n = {n}", 12, MUTED, "right")
    text(0.35, 0.77, panel["subtitle"], 10, MUTED)
    size = min(4.6, height - 3.75)
    scatter = fig.add_axes([0.85 / width, 1 - (1.18 + size) / height, size / width, size / height])
    errors = fig.add_axes([7.6 / width, 0.92 / height, 4.85 / width, 1 - 2.10 / height])
    for ax in (scatter, errors):
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=MUTED, pad=6, labelsize=9)
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6))

    # Matching limits and a square canvas make the diagonal the identity even for large offsets.
    lo, hi = min(x.min(), values.min()), max(x.max(), values.max())
    pad = max(0.1, (hi - lo) * 0.07)
    limits = (lo - pad, hi + pad)
    scatter.set(xlim=limits, ylim=limits)
    scatter.grid(axis="y", color=GRID, lw=0.7)
    scatter.yaxis.set_major_locator(MaxNLocator(nbins=6))
    scatter.plot(limits, limits, ls="--", color=MUTED, lw=1.1)
    quantity = panel["quantity"]
    scatter.set_xlabel(f"Experimental {quantity} (kcal/mol)", color=INK, labelpad=8)
    scatter.set_ylabel(f"Predicted {quantity} (kcal/mol)", color=INK, labelpad=8)
    rows = np.arange(n)
    errors.set_yticks(rows, labels)
    errors.set_ylim(n - 0.5, -0.5)
    for i in rows[1::2]:
        errors.axhspan(i - 0.5, i + 0.5, color="#f3f7fa", zorder=0, lw=0)
    errors.axvline(0, color=MUTED, lw=1.2)
    errors.set_xlabel("Prediction − experiment (kcal/mol)", color=INK, labelpad=8)

    # The key doubles as a table. A missing archived statistic stays missing.
    top = 1.98 + size
    columns = [(3.45, "RMSE", "rmse"), (4.23, "MAE", "mae"), (5.45, "Kendall τ", "kendall_tau")]
    text(0.46, top, "Method", 9, MUTED, weight="bold")
    for left, heading, _ in columns:
        text(left, top, heading, 9, MUTED, "right", "bold")
    extent, has_se = 0.1, False
    for j, (s, y) in enumerate(zip(series, values, strict=True)):
        color, marker = STYLE[s["role"]]
        style = dict(marker=marker, color=color, mec="white", mew=0.65, ls="none")
        scatter.plot(x, y, **style, ms=7.8, alpha=0.87)
        delta = y - x
        ypos = rows + (j - (len(series) - 1) / 2) * 0.215
        se = np.zeros(n) if s.get("se") is None else np.asarray(s["se"], dtype=float)
        if se.shape != (n,) or np.isinf(se).any() or (se < 0).any():
            raise ValueError("invalid standard errors")
        have = np.isfinite(se) & (se > 0)
        if have.any():
            has_se = True
            errors.hlines(ypos[have], delta[have] - se[have], delta[have] + se[have], color=color, lw=1.1)
        errors.plot(delta, ypos, **style, ms=5.3)
        extent = max(extent, (np.abs(delta) + np.nan_to_num(se)).max())
        pos = top + 0.31 * (j + 1)
        fig.add_artist(Line2D([0.52 / width], [1 - pos / height], transform=fig.transFigure, **style, ms=8))
        text(0.68, pos, s["label"], 9.5, color, weight="bold")
        for left, _, key in columns:
            v = s["metrics"].get(key)
            text(left, pos, "—" if v is None else f"{v:.3f}", 10, INK, "right")
    errors.set_xlim(-extent * 1.07, extent * 1.07)
    note = "Dashed line = experiment" + ("     ·     Horizontal bars = ±1 SE where available" if has_se else "")
    text(12.45, height - 0.23, note, 9, MUTED, "right")
    return fig


def write_chart(panel, stem: Path) -> None:
    """Write matching raster and vector figures for one target and one comparison set."""
    with rc_context({"svg.fonttype": "none", "svg.hashsalt": "cufep"}):
        fig = _figure(panel)
        for fmt in ("png", "svg"):
            metadata = {"Date": None} if fmt == "svg" else {}
            publish(stem.with_suffix("." + fmt), lambda tmp, fmt=fmt, meta=metadata:
                    fig.savefig(tmp, format=fmt, metadata=meta, dpi=160))
