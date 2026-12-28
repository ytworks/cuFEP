"""Read only the two saved w12 sets and the six selected comparisons for #45.

    python spikes/rbfe_first8_report.py --controls-only
    python spikes/rbfe_first8_report.py

All estimates are in kcal/mol. The 11 between-image differences are descriptive only.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median

from gamd_report import reference
from rbfe_spacing import P2_EXTRA
from rbfe_weighting import PILOT
from rbfe_window_report import write_csv
from rbfe_windows import ORIGIN, ROOT

from cufep.files import publish, publish_text
from cufep.workflow import KCAL

BASE = Path("runs/rbfe_accuracy")
CONTROL = dict(commit="8ae10a274fb8a3b269cbb127f05a843f878ae2b6",
               image="sha256:7ad6ea8a9d87484e59d21bca32d61b1947ef0caf0b712ec0c7ea90a3223bd2ee")
CHARGES = {"tyk2": "ejm_55~ejm_54", "a2a": "4o~4e"}
MECHANISMS = (("a2a", "4a~4o", "p1_linear15"), ("tyk2", "ejm_50~ejm_48", "p1_linear25"),
              ("tyk2", "ejm_49~ejm_50", "p2_pair20"), ("tyk2", "ejm_49~ejm_50", "p2_1ps"))


def _read(path):
    return json.loads(path.read_text())


def _verified(path, names, legs):
    rows = _read(path)
    if set(rows) != set(names):
        raise ValueError(f"{path}: wrong directed edges")
    for name, row in rows.items():
        if row["edge"] != name or set(row["legs"]) != set(legs):
            raise ValueError(f"{path}: wrong edge or legs for {name}")
        if len(legs) == 1 and (row.get("ddg") is not None or row.get("se") is not None):
            raise ValueError(f"{path}: estimate from a single leg")
    return rows


def _pair(target, name, old, new):
    if any(row["edge"] != name or not math.isfinite(row["ddg"]) or not 0 < row["se"] < math.inf
           for row in (old, new)):
        raise ValueError(f"{name}: invalid estimate")
    shift = new["ddg"] - old["ddg"]
    return dict(target=target, edge=name, w12=old["ddg"], w12_se=old["se"],
                w12_not_reliable=old["not_reliable"], w12_few_samples=old["few_samples"],
                ddg=new["ddg"], se=new["se"], not_reliable=new["not_reliable"], few_samples=new["few_samples"],
                shift=shift, abs_shift=abs(shift))


def _check_origin(path, expected):
    origin = _read(path / "origin.json")
    if any(origin[key] != expected[key] for key in ("commit", "image")):
        raise ValueError(f"{path}: wrong image")


def _controls(history, control):
    _check_origin(history, ORIGIN)
    _check_origin(control, CONTROL)
    old, saved, shifts = {}, {}, []
    for target, names in PILOT.items():
        if target == "tyk2":
            names += P2_EXTRA
        edges = _read(history / "rbfe" / target / "w12" / "summary.json")["edges"]
        old[target] = {row["edge"]: row for row in edges}
        if len(edges) != len(old[target]):
            raise ValueError(f"{target}: duplicate #43 edge")
        saved[target] = _verified(control / target / "w12/r0/verified.json", names, ("complex", "solvent"))
        for name in names:
            row = old[target][name]
            if len(row["repeats"]) != 1 or row["repeats"][0]["repeat"] != 0:
                raise ValueError(f"expected only r0 for #43 {name}")
            shifts.append(_pair(target, name, row, saved[target][name]))
    stats = []
    for target in (*PILOT, "all"):
        values = [r["abs_shift"] for r in shifts if target in ("all", r["target"])]
        stats.append(dict(target=target, count=len(values), median=median(values), low=min(values), high=max(values)))
    return old, saved, shifts, stats


def _charge(folder, target, name, baseline):
    row = _verified(folder / target / "verified.json", [name], ("complex", "solvent"))[name]
    result = _pair(target, name, baseline, row)
    truth = reference("rbfe", target, "full")[name]
    before, after = baseline["ddg"] - truth, row["ddg"] - truth
    result.update(experiment=truth, w12_error=before, error=after, abs_error_change=abs(after) - abs(before))
    for leg in ("complex", "solvent"):
        observed = row["legs"][leg]
        dg = observed["dg"] / KCAL
        result[leg + "_dg"] = dg
        result[leg + "_se"] = observed["se"] / KCAL
        result[leg + "_shift"] = dg - baseline[leg + "_dg"]
    if (not math.isclose(result["complex_dg"] - result["solvent_dg"], row["ddg"], abs_tol=1e-10)
            or not math.isclose(result["complex_shift"] - result["solvent_shift"], result["shift"], abs_tol=1e-10)):
        raise ValueError(f"{name}: leg free energies disagree with ΔΔG")
    return result


def _complex(target, edge, arm, row):
    data = row["legs"]["complex"]
    spacing, rest = data["spacing"], data["rest2"]
    if (spacing["edge"], spacing["leg"], spacing["arm"]) != (edge, "complex", arm if arm.startswith("p2") else "w12"):
        raise ValueError(f"{arm} {edge}: wrong complex record")
    if (rest.get("normalize_improper_order", False) != arm.startswith("p1")
            or rest["scale"] != (2.5 if arm == "p1_linear25" else 1.5)):
        raise ValueError(f"{arm} {edge}: wrong REST2 condition")
    amides = data["amides"]
    return dict(spacing, target=target, arm=arm, seed=data["seed"], backend=data["backend"],
                hot_ligand_atoms=rest["hot_ligand_atoms"], peak=data["peak"], pair_decisions=data.get("pair_decisions"),
                min_effective=min(spacing["window_effective_samples"]), amides=amides,
                crossings=[sum(a["transitions_by_replica"]) for a in amides],
                not_reliable="complex" in row["not_reliable"], few_samples="complex" in row["few_samples"],
                notes=data.get("notes"))


def _mechanisms(folder, saved):
    rows, contrasts = {}, []
    for target, name, arm in MECHANISMS:
        key = (target, name)
        if (*key, "w12") not in rows:
            rows[*key, "w12"] = _complex(*key, "w12", saved[target][name])
        changed = _verified(folder / target / arm / "r0/verified.json", [name], ("complex",))
        trial = _complex(*key, arm, changed[name])
        rows[*key, arm] = trial
        for label in (("w12", "p2_pair20") if arm == "p2_1ps" else ("w12",)):
            baseline = rows[*key, label]
            diff = dict(target=target, edge=name, arm=arm, relative_to=label,
                        same_lambda=baseline["final_lambda"] == trial["final_lambda"])
            for field in ("net_added", "min_swap", "round_trips", "min_effective"):
                a, b = baseline[field], trial[field]
                diff[field] = None if a is None or b is None else b - a
            contrasts.append(diff)
    return list(rows.values()), contrasts


def _plot(path, charges):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 3.2), layout="constrained")
    ax = fig.subplots()
    for field, color, label in (("w12", "#00766b", "w12"), ("ddg", "#b44828", "NAGL")):
        ax.errorbar([r["experiment"] for r in charges], [r[field] for r in charges], fmt="o", color=color,
                    yerr=[r["w12_se" if field == "w12" else "se"] for r in charges], label=label, capsize=4)
    ax.axline((0, 0), slope=1, color="#7d8589", linestyle="--", linewidth=.8)
    ax.set_xticks([r["experiment"] for r in charges],
                  [f'{r["target"].upper()} {r["edge"]}\n{r["experiment"]:.3f}' for r in charges])
    ax.set(xlabel="Experimental ΔΔG (kcal/mol)", ylabel="Predicted ΔΔG ± SE (kcal/mol)")
    ax.legend(frameon=False)
    publish(path, lambda f: fig.savefig(f, format="png", dpi=150))


def _write(out, label, payload, text):
    out.mkdir(parents=True, exist_ok=True)
    publish_text(out / f"{label}.json", json.dumps(payload, indent=2, allow_nan=False))
    for kind, rows in payload.items():
        if isinstance(rows, list):
            write_csv(out / f"{kind}.csv", " ".join(rows[0]), rows)
    publish_text(out / f"{label}.md", "\n".join(text) + "\n")


def report(base=BASE, history=ROOT, *, controls_only=False):
    control, first = base / CONTROL["commit"][:12], base / "first8"
    out = first / "report"
    old, saved, shifts, stats = _controls(history, control)
    summary = ["# Matched w12 records", "",
               f"Signed shift = {control.name} r0 − #43 w12. Values in kcal/mol. "
               "Differences include image and preparation effects. No repeat variance or treatment effect is inferred.",
               "", "| Target | Edges | Median absolute shift | Range |", "|---|---:|---:|---:|"]
    for s in stats:
        summary.append(f'| {s["target"]} | {s["count"]} | {s["median"]:.3f} | {s["low"]:.3f}–{s["high"]:.3f} |')
    sources = dict(history=str(history), control=str(control), history_image=ORIGIN["image"], image=CONTROL["image"])
    _write(out, "controls", dict(sources=sources, control_shifts=shifts, absolute_shifts=stats), summary)
    print("\n".join(summary))
    if controls_only:
        return
    _check_origin(first / "p3_nagl", ORIGIN)
    _check_origin(first / "mechanism", CONTROL)
    sources.update(nagl=str(first / "p3_nagl"), mechanism=str(first / "mechanism"))
    charges = [_charge(first / "p3_nagl", t, edge, old[t][edge]) for t, edge in CHARGES.items()]
    legs, changes = _mechanisms(first / "mechanism", saved)
    summary = ["# First eight RBFE legs", "", "## NAGL vs #43 w12", "",
               "One edge per target, one run per condition. Energies in kcal/mol. "
               "Errors are predictions minus experiment. The A2A edge adds Cl to an existing phenol.",
               "", "![Predicted and experimental ΔΔG](first8.png)", "",
               "| Target | Edge | Experiment | w12 ± SE | NAGL ± SE | Shift | Change in absolute error |",
               "|---|---|---:|---:|---:|---:|---:|"]
    for r in charges:
        summary.append(f'| {r["target"]} | {r["edge"]} | {r["experiment"]:.3f} | {r["w12"]:.3f} ± {r["w12_se"]:.3f} '
                       f'| {r["ddg"]:.3f} ± {r["se"]:.3f} | {r["shift"]:+.3f} | {r["abs_error_change"]:+.3f} |')
    summary += ["", f"## Complex legs with {control.name}", "",
                "Each w12 control appears once. No binding free energy is inferred from a complex leg. "
                "See mechanisms.csv for window and move diagnostics, contrasts.csv for pairwise changes, "
                "and charges.csv and mechanisms.csv for warnings.", "",
                "| Edge | Arm | Added windows (net) | Min swap | Trips | Min effective samples | Amide crossings |",
                "|---|---|---:|---:|---:|---:|---|"]
    for r in legs:
        swap = "undefined" if r["min_swap"] is None else f'{r["min_swap"]:.4f}'
        summary.append(f'| {r["edge"]} | {r["arm"]} | {r["net_added"]} | {swap} | {r["round_trips"]} '
                       f'| {r["min_effective"]:.2f} | {r["crossings"]} |')
    _plot(out / "first8.png", charges)
    _write(out, "first8", dict(sources=sources, charges=charges, mechanisms=legs, contrasts=changes), summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls-only", action="store_true")
    report(controls_only=parser.parse_args().controls_only)
