"""Read a combined run's published results and its frozen comparison record. Never reanalyse samples."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import yaml
from gamd_report import md_ns, reference
from rest2_gamd_jobs import CASES, INPUTS, MAIN, MODELS, audit, check_inputs, jobs, same

from cufep.alchemy.gamd import REST2_BASIS
from cufep.alchemy.schedule import Schedule
from cufep.files import publish_text
from cufep.workflow import analysis_record, leg_state


def leg_record(unit, item, cfg):
    """Only the new sampling arm has a result file inspected for diagnostics."""
    name, repeat, leg = item["name"], item["repeat"], item["leg"]
    path = unit / f"repeat_{repeat}" / leg
    status, result = leg_state(path)
    if not result or status in ("missing", "failed"):
        raise ValueError(f"{path}: {(result or {}).get('error', status)}")
    schedule = Schedule.load(path / "schedule.yaml")
    boost = schedule.provenance["gamd"]
    spec = boost["settings"]
    sampling = cfg.sampling
    for key, expected in {
        "edge" if "network" in type(cfg).model_fields else "ligand": name,
        "repeat": repeat, "leg": leg, "production_ns": item["production_ns"],
        "backend": cfg.backend.name, "timestep_fs": cfg.dynamics.timestep_fs,
        "analysis_record": analysis_record(cfg), "gamd": boost, "n_states": len(schedule.states),
        "origin_not_recorded": [], "lrc_method": cfg.analysis.lrc,
    }.items():
        same(expected, result[key], f"{path}.{key}")
    same(item["gcmc"], result["water_moves"]["enabled"], f"{path}.gcmc")
    same(sampling.gamd.model_dump(), spec["config"], f"{path}.gamd")
    same(REST2_BASIS, spec["system"]["basis"], f"{path}.basis")
    same(sampling.rest2.scale, schedule.rest2_scale, f"{path}.scale")
    fields = ("backend", "timestep_fs", "n_states", "production_ns", "restraint_release", "lrc",
              "quality", "notes", "rest2", "terminal_flip", "gcmc", "gamd_boost", "exchange_tracking",
              "pocket_chi1", "structure", "recovery")
    analysis = result["analysis"]
    return {**{key: result.get(key) for key in fields},
            **{key: analysis.get(key) for key in ("min_overlap", "min_overlap_used", "round_trips",
                                                   "swap_acceptance_neighbour")},
            "md_ns": md_ns(path, result, cfg.model_dump()), "windows": schedule.windows(),
            "initial_windows": schedule.provenance["initial_windows"],
            "simulated": schedule.provenance["windows_simulated"], "calibrations": boost["n_calibrated"]}


def scores(rows, history, problems):
    if problems or not rows:
        return {"rmse": None, "difference": None}
    # Only combined observations enter this calculation. The saved score is a scalar.
    errors = np.array([r["prediction"] - r["experiment"] for r in rows])
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    draws = np.random.default_rng(0).choice(errors, (2000, len(errors)))
    ci = np.quantile(np.sqrt(np.mean(draws ** 2, axis=1)), [0.025, 0.975])
    comparable = history.get("rmse") is not None and not history["problems"]
    return {"rmse": rmse, "ci95": ci.tolist(),
            "difference": rmse - history["rmse"] if comparable else None}


def check_summary(row, relative, name, repeats):
    field = "ddg" if relative else "dg_bind"
    if relative and f"{row['ligand_a']}~{row['ligand_b']}" != name:
        raise ValueError("edge direction differs")
    if any(row.get(k) for k in ("failed_legs", "not_combined", "inconsistent_legs", "not_run", "not_run_reason")):
        raise ValueError("failed or excluded calculation")
    same(list(range(repeats)), [r["repeat"] for r in row["repeats"]], name)
    if not math.isfinite(row[field]) or not all(math.isfinite(r[field]) for r in row["repeats"]):
        raise ValueError("missing or non-finite prediction")
    return row[field]


def group(root, case, origin):
    protocol, target = case.split("/")
    relative = protocol == "rbfe"
    history = origin["history"][case] if relative else {
        "rmse": None, "reference_only": {"tyk2": 1.18, "a2a": 4.18}[target],
        "source": f"benchmark_{target}_full_i37-bb37263/benchmark_report.md",
        "problems": ["5 ns/window and OpenMM 8.4.0. No matched 10 ns/window record verified."]}
    exp = reference(protocol, target, "full")
    config = origin["B"][case]
    cfg = MODELS[protocol].model_validate(config["resolved"])
    directory = root / case
    problems, rows = [], []
    report = dict(case=case, expected=len(exp), source=str(directory), history=history, rows=rows, problems=problems)
    try:
        same(list(exp), config["names"], f"{case}.names")
        same(config["resolved"], yaml.safe_load((directory / "resolved_config.yaml").read_text()), case)
        summary = (directory / "summary.json").read_bytes()
        data = json.loads(summary)
        if relative:
            report["cycle_closures"] = data.get("cycle_closures")
            if data.get("inconsistent_edges") or data.get("failed_in_this_run"):
                problems.append("inconsistent or failed edges")
        records = data["edges"] if relative else data
        by_name = {r["edge" if relative else "ligand"]: r for r in records}
        if len(records) != len(by_name) or by_name.keys() != exp.keys():
            problems.append("duplicate, missing or unexpected units")
        if (not (directory / "remaining.done").is_file()
                or (directory / "remaining.done").read_text() != hashlib.sha256(summary).hexdigest()):
            problems.append("full run not published or summary changed")
        batch = jobs(case, config, "full")
        for name, truth in exp.items():
            record = by_name.get(name, {})
            row = dict(id=name, experiment=truth, legs={}, prediction=None,
                       sd=record.get("dg_bind_std"), se=record.get("se" if relative else "dg_bind_error"),
                       **{k: record.get(k) for k in ("warnings", "not_reliable", "few_samples", "failed_legs")})
            rows.append(row)
            unit = directory / "edges" / name if relative else directory / name
            for job in batch:
                if job["name"] == name:
                    key = f"{job['repeat']}/{job['leg']}"
                    try:
                        row["legs"][key] = leg_record(unit, job, cfg)
                    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
                        problems.append(f"{name}/{key}: {exc}")
            try:
                row["prediction"] = check_summary(record, relative, name, cfg.sampling.repeats)
            except (KeyError, ValueError, TypeError) as exc:
                problems.append(f"{name}: {exc}")
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
        problems.append(str(exc))
    return {**report, **scores(rows, history, problems)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    root = parser.parse_args().root.resolve()
    origin = json.loads((root / "origin.json").read_text())
    same(MAIN, origin["main"], "main")
    same(INPUTS, origin["inputs"], "inputs")
    check_inputs()
    audit(origin["M"], origin["A"], origin["B"])
    groups = [group(root, case, origin) for case in CASES]
    publish_text(root / "comparison.json", json.dumps(groups, indent=2, allow_nan=False))
    for g in groups:
        print(g["case"], g["expected"], "stored", g["history"]["rmse"], "combined", g["rmse"],
              "difference", g["difference"], "holds", g["history"]["problems"] + g["problems"])


if __name__ == "__main__":
    main()
