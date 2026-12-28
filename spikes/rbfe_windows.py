"""Compare initial adaptive window counts using the frozen REST2 benchmark image.

Run bash spikes/rbfe_windows.sh to validate inputs and print the queue, or add --run to launch.
The historical pilot and remainder supply all 43 nine-window results, never jobs.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import yaml
from gamd_pilot import keep

from cufep.alchemy.candidates import initial_indices
from cufep.benchmarks.configs import INDEX, SET_FILE, config_dir, read_index, set_configuration, write_files
from cufep.benchmarks.runner import data_root
from cufep.engine.protocol import rest2_scale_along_leg
from cufep.rbfe.run import edge_result
from cufep.workflow import units_not_run

COMMIT = "3c78d37f317e22e89eed4fb65b148709c284e43c"
IMAGE = "sha256:e50ae4ef7de0ee0b0e9cff6be685c1c9a19d25424eda40cf53820a1187c7031f"
ROOT = Path("runs") / f"rbfe_initial_{COMMIT[:12]}"
PILOT = {"tyk2": ("ejm_55~ejm_54", "ejm_31~ejm_48"), "a2a": ("4o~4e", "4a~4o")}
ORIGIN = {"commit": COMMIT, "image": IMAGE, "host_gpus": list(range(8))}


def baseline_dirs(root):
    return root.with_name(f"gamd_{COMMIT[:12]}"), root.with_name(f"gamd_full_{COMMIT[:12]}")


def check_origin(root, *, starting=False):
    pilot, full = baseline_dirs(root)
    for source in (pilot, full, root):
        if source == root and starting and not root.exists():
            continue
        origin = json.loads((source / "origin.json").read_text())
        expected = {**ORIGIN, "host_gpus": list(range(1, 8))} if source == pilot else ORIGIN
        if any(origin[k] != v for k, v in expected.items()):
            raise ValueError(f"{source}: wrong image, commit or GPUs")


def edges(target):
    path = data_root() / "benchmarks" / "results" / f"{target}_rbfe" / "network.json"
    names = ["~".join(pair) for pair in json.loads(path.read_text())["edges"]]
    if (len(names) != {"tyk2": 22, "a2a": 21}[target] or len(set(names)) != len(names)
            or not set(PILOT[target]) <= set(names)):
        raise ValueError(f"{path}: unexpected directed network")
    return names


def settings(names, n):
    return {"network": {"edges": [name.split("~") for name in names]},
            "resources": {"gpus": ORIGIN["host_gpus"]},
            "sampling": {"production_ns": 5.0, "repeats": 1, "rest2": {"scale": 1.5}, "gamd": {"enabled": False},
                         "record_every_window": False, "record_torsions": False},
            "lambda_schedule": {"adaptive": {"initial_windows": n}}}


def expected_config(target, directory, names, n, recorded):
    expected = set_configuration(target, "rbfe", "full", directory, settings(names, n))
    # The frozen image wrote 11 for the unused fixed grid. Check the adaptive settings in full.
    if recorded.get("lambda_schedule", {}).get("windows") == 11:
        expected["lambda_schedule"]["windows"] = 11
    return expected


def check_config(cfg, target, n):
    """Reconstruct the full-tier settings, allowing just the historical split and resolved auto values."""
    names = edges(target)
    pilot = n == 9 and cfg["system"]["ligand_names"] is not None
    if n == 9:
        names = [name for name in names if (name == PILOT[target][0]) == pilot]
    expected = expected_config(target, cfg["output"]["dir"], names, n, cfg)
    if pilot:
        expected["system"]["ligand_names"] = names[0].split("~")
    for key in ("protein", "ligands"):
        # The frozen image has its own copy of the benchmark data under /opt/cufep.
        path = Path(expected["system"][key])
        if Path(cfg["system"][key]) == Path("/opt/cufep") / path.relative_to(data_root()):
            expected["system"][key] = cfg["system"][key]
    expected["resources"]["gpus"] = list(range(7 if pilot else 8))
    expected["solvation"]["box_shape"] = "cube" if target == "a2a" else "dodecahedron"
    if cfg != expected:
        diff = sorted(k for k in cfg.keys() | expected.keys() if cfg.get(k) != expected.get(k))
        raise ValueError(f"{target} w{n}: unexpected resolved settings in {diff}")


def check_schedule(schedule, edge, leg, n):
    p = schedule["provenance"]
    start = [i / 100 for i in initial_indices(n)]
    values = schedule["windows"]["morph"]
    # Redistribution can move an interior initial window. Compare each grid
    # with the recorded iteration that actually used it.
    steps = p.get("iterations")
    seed = 20261118 + (104729 if leg == "solvent" else 0)
    scales = [rest2_scale_along_leg(["morph"], "morph", x, 1.5) for x in values]
    if (schedule["mode"] != "adaptive" or schedule["rest2_scale"] != 1.5
            or (schedule["edge"], schedule["leg"], schedule["repeat"], schedule["seed"]) != (edge, leg, 0, seed)
            or (p["candidates"], p["overlap_threshold"], p["overlap_matrix"]) != (101, 0.04, "stage")
            or p["initial_windows"] != {"morph": n} or p["initial_lambda"] != {"morph": start}
            or not steps or steps[0]["lambda"] != start or steps[-1]["lambda"] != values
            or len(values) < n or values != sorted(set(values)) or values[0] != 0 or values[-1] != 1
            or [s["lambda_hybrid"] for s in schedule["states"]] != values
            or [s["rest2_scale"] for s in schedule["states"]] != scales):
        raise ValueError(f"{edge} {leg}: schedule differs from w{n}")
    return scales


def validate_legs(directory, edge, n):
    unit = directory / "edges" / edge
    summary = json.loads((directory / "summary.json").read_text())
    rows = [r for r in summary["edges"] if r["edge"] == edge]
    if len(rows) != 1 or edge in units_not_run(directory, summary):
        raise ValueError(f"{edge}: missing, duplicate or not run")
    row = rows[0]
    computed = edge_result(unit, *edge.split("~"), repeats=1)
    if (row.get("ddg") is None or row.get("failed_legs") or row.get("not_run")
            or not all(math.isfinite(row[k]) for k in ("ddg", "se"))
            or any(row.get(k) != computed.get(k)
                   for k in ("ligand_a", "ligand_b", "ddg", "se", "repeats", "not_reliable", "few_samples"))):
        raise ValueError(f"{edge}: summary differs from the legs")
    pairs = {}
    for leg in ("complex", "solvent"):
        folder = unit / "repeat_0" / leg
        schedule = yaml.safe_load((folder / "schedule.yaml").read_text())
        scales = check_schedule(schedule, edge, leg, n)
        r = json.loads((folder / "result.json").read_text())
        if ((r["edge"], r["leg"], r["repeat"]) != (edge, leg, 0) or r["backend"] != "cupotential"
                or (r["production_ns"], r["n_equilibration_iterations"], r["n_iterations_stored"]) != (5, 400, 2400)
                or r["analysis_record"]["version"] != 10 or r.get("gamd") or r.get("gamd_boost")
                or r["lambda_windows"] != schedule["windows"] or r["n_states"] != len(scales)
                or r["run"]["rest2"]["scale_of_window"] != scales):
            raise ValueError(f"{edge} {leg}: result differs from the scheduled calculation")
        pairs[leg] = schedule, r
    return pairs


def baseline(root):
    for target in PILOT:
        expected = edges(target)
        for i, source in enumerate(baseline_dirs(root)):
            directory = source / "rbfe" / target / "rest2"
            cfg = yaml.safe_load((directory / "resolved_config.yaml").read_text())
            check_config(cfg, target, 9)
            names = [name for name in expected if (name != PILOT[target][0]) == bool(i)]
            summary = json.loads((directory / "summary.json").read_text())
            if sorted(r["edge"] for r in summary["edges"]) != sorted(names):
                raise ValueError(f"{directory}: unexpected edge selection")
            for name in names:
                validate_legs(directory, name, 9)
        print(f"{target} w9: reuse {len(expected)} checked edges", flush=True)


def jobs():
    for first in (True, False):
        for target, pilot in PILOT.items():
            names = [k for k in edges(target) if (k in pilot) == first]
            for n in (12, 16):
                yield target, n, names


def check_files(directory, target, n):
    names = edges(target)
    folder = config_dir(directory)
    index = read_index(directory)
    recorded = yaml.safe_load((folder / SET_FILE).read_text())
    cfg = expected_config(target, directory, names, n, recorded)
    files = [{"name": k, "file": f"{k}.yaml"} for k in names]
    if (index["set"] != SET_FILE or index["compounds"] != files or index["settings"] != settings(names, n)
            or recorded != cfg):
        raise ValueError(f"{directory}: wrong benchmark configuration")
    for name in names:
        cfg["network"]["edges"] = [name.split("~")]
        cfg["system"]["ligand_names"] = name.split("~")
        if yaml.safe_load((folder / f"{name}.yaml").read_text()) != cfg:
            raise ValueError(f"{directory}: wrong edge configuration for {name}")
    for path in (directory / "edges").glob("*/repeat_*/[cs]*/schedule.yaml"):
        check_schedule(yaml.safe_load(path.read_text()), path.parents[2].name, path.parent.name, n)


def batch(directory, target, n, names):
    if not (config_dir(directory) / INDEX).exists():
        if (directory / "edges").exists():
            raise ValueError(f"{directory}: cannot identify existing results")
        write_files(target, "rbfe", "full", directory, settings=settings(edges(target), n))
    check_files(directory, target, n)
    completed = set()
    if (directory / "resolved_config.yaml").exists() or (directory / "summary.json").exists():
        check_config(yaml.safe_load((directory / "resolved_config.yaml").read_text()), target, n)
    if (directory / "summary.json").exists():
        summary = json.loads((directory / "summary.json").read_text())
        stopped = units_not_run(directory, summary)
        for row in summary["edges"]:
            if row.get("ddg") is not None and row["edge"] not in stopped:
                validate_legs(directory, row["edge"], n)
                completed.add(row["edge"])
    todo = [name for name in names if name not in completed]
    if todo:
        command = ["cufep", "benchmark", "run", target, "--tier", "full", "--protocol", "rbfe",
                   "--output", str(directory)]
        for name in todo:
            command.extend(["--edge", name])
        subprocess.run(command, check=True)
    check_config(yaml.safe_load((directory / "resolved_config.yaml").read_text()), target, n)
    for name in set(names) | completed:
        validate_legs(directory, name, n)


def write_report(root, scope):
    from rbfe_window_plot import plot
    from rbfe_window_report import report

    data = report(root, scope)
    plot(data, root / f"{scope}.png")
    print(f"Published {scope} report in {root}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("image", choices=[IMAGE])
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    root = ROOT.resolve()
    check_origin(root, starting=True)
    baseline(root)
    if args.run:
        root.mkdir(parents=True, exist_ok=True)
        keep(root / "origin.json", json.dumps(ORIGIN))
    for index, (target, n, names) in enumerate(jobs(), 1):
        directory = root / "rbfe" / target / f"w{n}"
        print(f"{target} w{n}: {len(names)} edges {', '.join(names)}", flush=True)
        if args.run:
            batch(directory, target, n, names)
            print(f"Validated {target} w{n}: {len(names)} edges", flush=True)
            if index >= 2 * len(PILOT):
                write_report(root, "pilot" if index == 2 * len(PILOT) else "full")


if __name__ == "__main__":
    main()
