"""Render the Phase 1 pilot comparisons from rbfe_accuracy.py, without running MD.

    scripts/in_docker.sh python spikes/rbfe_pilot_report.py runs/rbfe_accuracy/<commit-prefix> a2a p1_geometric25

Every comparison uses the directed edges of the requested arm. Its control may have extra edges.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from gamd_report import BOOTSTRAPS, SEED, reference
from rbfe_window_report import write_csv

from cufep.files import publish, publish_text

METRICS = {"rmse": "RMSE", "mue": "MAE", "mean_signed_error": "Mean signed error",
           "max_abs_error": "Maximum absolute error", "kendall_tau": "Kendall τ", "pearson_r2": "Pearson r²"}
COLUMNS = ("target arm edge repeat leg seed backend timestep_fs iteration_ps ddg se not_reliable few_samples "
           "first_lambda final_lambda new_lambda removed_lambda net_added windows_simulated placement_ps_per_window "
           "md_ps_after_pre_equilibration production_ns_per_window min_overlap min_overlap_used min_swap min_swap_pair "
           "swap_acceptance_neighbour round_trips window_effective_samples window_kept_samples "
           "rest2_peak hot_ligand_atoms scale_of_window amides observed_moves gcmc terminal_flip notes")


def _read(path):
    return json.loads(path.read_text())


def _check_pair(edge, pair, experiment):
    """The rows' ddg and se lists already match the three verified repeats exactly."""
    means, variances = [], []
    for row in pair:
        values = row["ddg"]
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=1))
        if (not math.isfinite(mean) or not math.isfinite(sd) or any(not 0 < se < math.inf for se in row["se"])
                or row["experiment"] != experiment or row["mean"] != mean or row["sd"] != sd
                or row["error"] != mean - experiment or row["r0_minus_mean"] != values[0] - mean):
            raise ValueError(f"{edge} {row['arm']}: inconsistent three-run estimates")
        means.append(mean)
        variances.append(sd**2 / 3)
    if len(pair) == 2 and (pair[1]["change"] != means[1] - means[0]
                           or pair[1]["change_se"] != math.sqrt(sum(variances))):
        raise ValueError(f"{edge}: inconsistent shift or SE of independent runs")


def _collect(folder, labels, report):
    """Match the three verified runs to the published means by identity, never by row order."""
    by_edge, legs, missing, flagged = {}, [], [], set()
    origin = folder.parent / "origin.json"
    if origin.exists():
        for job in _read(origin)["jobs"]:
            if job["target"] == folder.name and job["arm"] == labels[-1]:
                for name in job["names"]:
                    by_edge.setdefault(name, {})
    for row in report["rows"]:
        key = row["edge"]
        if row["arm"] not in labels or row["arm"] in by_edge.setdefault(key, {}):
            raise ValueError(f"{folder}: unexpected or duplicate result for {key}")
        by_edge[key][row["arm"]] = row
    repeats = {}
    for label in labels:
        for r in range(3):
            file = folder / label / f"r{r}" / "verified.json"
            repeats[label, r] = _read(file) if file.is_file() else {}
            if label == labels[-1]:
                for key in repeats[label, r]:
                    by_edge.setdefault(key, {})
    pairs = {}
    truth = reference("rbfe", folder.name, "full")
    for edge, group in by_edge.items():
        before = len(missing)
        for label in labels:
            row = group.get(label)
            if not row or len(row["ddg"]) != 3 or len(row["se"]) != 3:
                missing.append(f"{edge} · {label} has no complete three-run summary")
                continue
            for r in range(3):
                record = repeats[label, r].get(edge)
                if not record or record.get("ddg") is None or record.get("se") is None:
                    missing.append(f"{edge} · {label} r{r} has no verified estimate and SE")
                    continue
                if (record["edge"] != edge or record["ddg"] != row["ddg"][r] or record["se"] != row["se"][r]):
                    raise ValueError(f"{edge} {label} r{r}: summary differs from verified result")
                if record["not_reliable"] or record["few_samples"]:
                    flagged.add(edge)
                for leg in ("complex", "solvent"):
                    data = record["legs"].get(leg)
                    if data is None:
                        missing.append(f"{edge} · {label} r{r} lacks the {leg} leg")
                        continue
                    spacing, rest = data["spacing"], data["rest2"]
                    if (spacing["edge"], spacing["leg"]) != (edge, leg):
                        raise ValueError(f"{edge} {label} r{r}: diagnostic of another edge or leg")
                    # The spacing label of a charge or REST2 arm is w12. Keep the condition of the run.
                    legs.append(dict(spacing, target=folder.name, arm=label, repeat=r, ddg=record["ddg"],
                                     se=record["se"], not_reliable=leg in record["not_reliable"],
                                     few_samples=leg in record["few_samples"], seed=data["seed"],
                                     backend=data["backend"], notes=data.get("notes"), rest2_peak=data["peak"],
                                     hot_ligand_atoms=rest["hot_ligand_atoms"], scale_of_window=rest["scale_of_window"],
                                     amides=data["amides"]))
        if len(missing) == before:
            pair = [group[label] for label in labels]
            _check_pair(edge, pair, truth[edge])
            pairs[edge] = pair
    if not missing and flagged != set(report["flagged"]):
        raise ValueError(f"{folder}: summary flags differ from verified results")
    return pairs, legs, missing, flagged


def _number(x):
    return "undefined" if x is None or not math.isfinite(x) else f"{x:.3f}"


def _statistic(entry):
    interval = entry["ci95"]
    bounds = " [" + ", ".join(map(_number, interval)) + "]" if interval else ""
    count = entry["undefined"]
    return _number(entry["value"]) + bounds + (f" ({count:,} undefined draws)" if count else "")


def _absolute_change(pair):
    return abs(pair[-1]["error"]) - abs(pair[0]["error"])


def _markdown(title, prefix, labels, report, pairs, missing, flagged):
    lines = [f"# {title}", "", f"{len(pairs)} complete directed edges, three independent runs per condition. "
             "These selected edges cannot establish accuracy on the full network. No all-edge or ligand ΔG "
             "estimates are reported.", "",
             "Energies are in kcal/mol. Experimental ΔΔG is B − A. The predicted value uses complex − solvent. "
             "Error is the three-run mean minus experiment. † marks a warning in any run of either condition.", "",
             f"![Pilot ΔΔG and errors]({prefix}.png)", ""]
    if missing:
        lines += ["## Missing results", "", *[f"- {why}" for why in missing], "",
                  "Incomplete edges are omitted from both conditions. Summary metrics are withheld until "
                  "the records are complete.", ""]
    if len(labels) > 1:
        lines += ["## Paired edges", "", f"Changes are {labels[-1]} − {labels[0]}. A negative change in absolute "
                  "error means a smaller error. The SE of the ΔΔG shift is √((SD₁² + SD₂²)/3).", "",
                  "| Edge | Experiment | Control mean | Trial mean | ΔΔG shift ± SE | Change in absolute error |",
                  "|---|---:|---:|---:|---:|---:|"]
        for edge, pair in pairs.items():
            a, b = pair
            lines.append(f"| {edge}{' †' if edge in flagged else ''} | {a['experiment']:.3f} | {a['mean']:.3f} | "
                         f"{b['mean']:.3f} | {b['change']:+.3f} ± {b['change_se']:.3f} | "
                         f"{_absolute_change(pair):+.3f} |")
        lines.append("")
    lines += ["## Individual estimates", "", "Each run shows its own SE. SD is the sample standard deviation "
              "of the three ΔΔG estimates.", "",
              "| Edge | Condition | Experiment | r0 | r1 | r2 | Mean | SD | Error | r0 − mean |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for edge, pair in pairs.items():
        for row in pair:
            runs = " | ".join(f"{v:.3f} ± {se:.3f}" for v, se in zip(row["ddg"], row["se"], strict=True))
            lines.append(f"| {edge}{' †' if edge in flagged else ''} | {row['arm']} | {row['experiment']:.3f} | "
                         f"{runs} | {row['mean']:.3f} | {row['sd']:.3f} | {row['error']:+.3f} | "
                         f"{row['r0_minus_mean']:+.3f} |")
    if pairs and not missing:
        lines += ["", "## Sensitivity to the selected edges", "",
                  f"Brackets give 95% intervals over {BOOTSTRAPS:,} paired bootstrap draws of edges (seed {SEED}). "
                  "They describe sensitivity to edge composition. Variation between runs is shown above. "
                  "The main analysis includes warnings. Sensitivity excludes each marked edge from both arms."]
        for key, heading, n in (("main", "Main", len(pairs)),
                                ("without_flags", "Without warnings", len(pairs) - len(flagged))):
            stats = report[key]
            lines += ["", f"### {heading} · {n} edges", ""]
            if not stats:
                lines.append("No remaining edges. Metrics are undefined.")
                continue
            lines += ["| Metric | " + " | ".join(stats) + " |", "|---|" + "---:|" * len(stats)]
            for metric, name in METRICS.items():
                cells = [_statistic(s[metric]) for s in stats.values()]
                lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["", f"[Summary]({prefix}.json) · [Edge estimates]({prefix}.csv) · "
              f"[Leg diagnostics]({prefix}_legs.csv)", "",
              "The leg table lists verified runs. Per-window diagnostics follow production window order. "
              "Empty fields indicate unavailable diagnostics. A null acceptance rate means no attempts.", ""]
    return "\n".join(lines)


def _plot(path, title, labels, pairs, flagged):
    from matplotlib.figure import Figure

    paired = len(labels) > 1
    fig = Figure(figsize=(13 if paired else 10, 5), layout="constrained")
    fig.suptitle(title, fontsize=14, fontweight="bold", color="#18344a")
    if not pairs:
        fig.text(.5, .5, "No complete three-run estimates", ha="center")
    else:
        axes = fig.subplots(1, 3 if paired else 2)
        left, right = axes[0], axes[-1]
        for i, label in enumerate(labels):
            rows = [pair[i] for pair in pairs.values()]
            left.errorbar([r["experiment"] for r in rows], [r["mean"] for r in rows],
                          yerr=[r["sd"]/math.sqrt(3) for r in rows], fmt=("o", "s")[i], capsize=3,
                          ms=5, color=("#215b88", "#c45419")[i], label=label)
        lo, hi = left.get_xlim(), left.get_ylim()
        bounds = (min(lo[0], hi[0]), max(lo[1], hi[1]))
        left.plot(bounds, bounds, "--", color="#829097", lw=1)
        left.set(xlim=bounds, ylim=bounds, xlabel="Experiment (kcal/mol)", ylabel="Predicted ΔΔG (kcal/mol)",
                 title="Three-run mean ± SE")
        left.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.16), ncols=len(labels))
        names = [name + (" †" if name in flagged else "") for name in pairs]
        if paired:
            changes = [pair[-1] for pair in pairs.values()]
            axes[1].errorbar([r["change"] for r in changes], names, xerr=[r["change_se"] for r in changes],
                             fmt="o", color="#215b88", capsize=4)
            axes[1].set_title("ΔΔG shift ± SE")
            right.set_yticks([])
        errors = [_absolute_change(p) if paired else p[0]["error"] for p in pairs.values()]
        right.barh(range(len(names)), errors, height=.48, color="#167970")
        right.set_title("Change in absolute error" if paired else "Signed error")
        for ax in axes[1:]:
            if ax == axes[1]:
                ax.set_yticks(range(len(names)), names)
            ax.set(ylim=(len(names)-.5, -.5), xlabel="kcal/mol")
            ax.axvline(0, color="#627381", lw=.9)
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
        fig.supxlabel("Selected edges only   ·   † warning in at least one run", fontsize=9)
    publish(path, lambda tmp: fig.savefig(tmp, format="png", dpi=150))


def write_report(root, target, arm):
    """Write the w12 comparison, then any matched controls already summarized by the runner."""
    folder = Path(root) / target
    out = folder / arm
    for file in (out / "pilot.json", *sorted(out.glob("against_*.json"))):
        prefix = file.stem
        control = "w12" if prefix == "pilot" else prefix.removeprefix("against_")
        labels = list(dict.fromkeys((control, arm)))
        title = f"{target.upper()} pilot · " + " − ".join(reversed(labels))
        report = _read(file)
        pairs, legs, missing, flagged = _collect(folder, labels, report)
        write_csv(out / f"{prefix}_legs.csv", COLUMNS, legs)
        _plot(out / f"{prefix}.png", title, labels, pairs, flagged)
        text = _markdown(title, prefix, labels, report, pairs, missing, flagged)
        publish_text(out / f"{prefix}.md", text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("target", choices=("tyk2", "a2a"))
    parser.add_argument("arm")
    args = parser.parse_args()
    write_report(args.root, args.target, args.arm)
