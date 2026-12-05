"""A benchmark run with several calculations per ligand (`cufep benchmark run SET --repeats N`), beside experiment,
FEP+, OpenFE and the published rows of the Felis paper. The owner's order of 2026-12-03 ("5nsを3回リピートで
全ベンチマークを流し直して FEP+ や FELIS と比較表を作って"). Reads only.

Per ligand, in the order of experiment: experiment, the binding free energy of every calculation, their mean and
standard deviation, the mean minus experiment, FEP+ (the published predictions of the set) and, where the set has
them, the dG of the published OpenFE benchmark (from its relative calculations); a ligand without a result shows
how many of its legs are finished. A ligand's result is the run's own ``<ligand>/result.json``; where the run has not
written it yet, its finished repeats are combined as the run will combine them (``combine_ligand``, nothing written).

Below, over the ligands whose calculations are all finished: the statistics of the Felis paper (arXiv:2603.22274 v3;
its definitions and published rows: ``spikes/wiki_tables.py``; Felis averages three calculations of 5 ns per ligand)
for the mean of the calculations, for each calculation alone, for FEP+ and OpenFE on the same ligands, and the
statistics of ``cufep benchmark report`` (mean signed error, RMSE, MUE, RMSE after removing the mean error, Pearson r,
Kendall tau).

    scripts/in_docker.sh python spikes/m57_benchmark_repeats.py tyk2 runs/bench3_tyk2_full_8465a80
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from wiki_tables import FELIS, FELIS_HEADER, felis_metrics  # noqa: E402

from cufep.benchmarks.relative import openfe_results  # noqa: E402
from cufep.benchmarks.runner import read_reference  # noqa: E402
from cufep.benchmarks.stats import metrics  # noqa: E402
from cufep.config.schema import load_config  # noqa: E402
from cufep.workflow import combine_ligand  # noqa: E402


def fmt(v, signed: bool = False) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "N/A"
    return (f"{v:+.2f}" if signed else f"{v:.2f}").replace("-0.00", "0.00").replace("+-", "-")


def ligand_values(run: Path, lig: str, repeats: int, analysis) -> tuple[list[float | None], str]:
    """The binding free energy of every calculation of a ligand (None where it is not finished) and the number of
    finished legs."""
    path = run / lig / "result.json"
    legs = sum((run / lig / f"repeat_{r}" / leg / "result.json").exists()
               for r in range(repeats) for leg in ("complex", "solvent"))
    if path.exists():
        res = json.loads(path.read_text())
    elif legs:
        res = combine_ligand(run / lig, lig, repeats, analysis, publish=False)
    else:
        return [None] * repeats, f"0/{2 * repeats} legs"
    values: list[float | None] = [None] * repeats
    for rep in res.get("repeats") or []:
        if isinstance(rep.get("dg_bind"), (int, float)):
            values[int(rep["repeat"])] = float(rep["dg_bind"])
    return values, f"{legs}/{2 * repeats} legs"


def main(name: str, run_dir: str) -> None:
    run = Path(run_dir)
    cfg = load_config(run / "resolved_config.yaml")
    n = int(cfg.sampling.repeats)
    ref = read_reference(name)
    openfe, _edges = openfe_results(name)
    order = sorted(ref, key=lambda c: ref[c]["exp"])
    heads = ["ligand", "experiment"] + [f"calc {r + 1}" for r in range(n)] + \
        ["mean", "SD", "mean - exp", "FEP+", "FEP+ - exp"] + (["OpenFE", "OpenFE - exp"] if openfe else []) + ["legs"]
    print("| " + " | ".join(heads) + " |")
    print("|" + "---|" * len(heads))
    rows = []
    for lig in order:
        exp, fep = ref[lig]["exp"], ref[lig]["fepplus"]
        values, legs = ligand_values(run, lig, n, cfg.analysis)
        done = [v for v in values if v is not None]
        mean = float(np.mean(done)) if done else None
        sd = float(np.std(done, ddof=1)) if len(done) > 1 else None
        cells = [lig, fmt(exp)] + [fmt(v) for v in values] + \
            [fmt(mean), fmt(sd), fmt(None if mean is None else mean - exp, True), fmt(fep), fmt(fep - exp, True)]
        if openfe:
            o = openfe.get(lig, {}).get("dg")
            cells += [fmt(o), fmt(None if o is None else o - exp, True)]
        print("| " + " | ".join(cells + [legs]) + " |")
        if len(done) == n:
            rows.append({"lig": lig, "exp": exp, "fep": fep, "values": values, "mean": mean, "sd": sd,
                         "openfe": openfe.get(lig, {}).get("dg")})
    print(f"\n{len(rows)} of {len(order)} ligands have all {n} calculations.")
    if len(rows) < 3:
        return
    exps = [r["exp"] for r in rows]
    if n > 1:
        print(f"Standard deviation of the {n} calculations of a ligand: median "
              f"{np.median([r['sd'] for r in rows]):.2f}, largest {max(r['sd'] for r in rows):.2f} "
              f"({max(rows, key=lambda r: r['sd'])['lig']}).")

    def line(label: str, count, values) -> str:
        return f"| {label} | {count} | " + " | ".join(fmt(v) for v in values) + " |"

    print("\nBy the definitions of the Felis paper (arXiv:2603.22274 v3; its rows are of the whole set, three "
          "calculations of 5 ns averaged per ligand):")
    print("| " + " | ".join(FELIS_HEADER["en"]) + " |")
    print("|" + "---|" * len(FELIS_HEADER["en"]))
    print(line(f"cuFEP, mean of {n} calculations", len(rows), felis_metrics([r["mean"] for r in rows], exps)))
    for k in range(n):
        print(line(f"cuFEP, calculation {k + 1} alone", len(rows), felis_metrics([r["values"][k] for r in rows], exps)))
    print(line("FEP+, the same ligands", len(rows), felis_metrics([r["fep"] for r in rows], exps)))
    with_openfe = [r for r in rows if r["openfe"] is not None]
    if with_openfe:
        print(line("OpenFE benchmark (dG from its relative calculations), the same ligands", len(with_openfe),
                   felis_metrics([r["openfe"] for r in with_openfe], [r["exp"] for r in with_openfe])))
    for label, values in FELIS.get(name, {}).items():
        print(line(label, "", values))

    keys = ("mean_signed_error", "rmse", "mue", "centred_rmse", "pearson_r", "kendall_tau")
    print("\nThe statistics of `cufep benchmark report`:")
    print("| method | ligands | mean signed error | RMSE | MUE | RMSE after removing the mean error | Pearson r "
          "| Kendall tau |")
    print("|" + "---|" * 8)
    sets = [(f"cuFEP, mean of {n} calculations", [r["mean"] for r in rows], exps)]
    sets += [(f"cuFEP, calculation {k + 1} alone", [r["values"][k] for r in rows], exps) for k in range(n)]
    sets.append(("FEP+, the same ligands", [r["fep"] for r in rows], exps))
    if with_openfe:
        sets.append(("OpenFE benchmark, the same ligands", [r["openfe"] for r in with_openfe],
                     [r["exp"] for r in with_openfe]))
    for label, pred, ex in sets:
        m = metrics(pred, ex)
        print(line(label, len(pred), [m[k] for k in keys]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
