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
from cufep.alchemy.gamd_schedule import check_job, validate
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
    schedule.check_arrays()
    validate(schedule)
    check_job(schedule, path, cfg, result)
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


def markdown(groups):
    """Render published scores and holds without estimating anything from historical rows."""
    lines = [
        "# REST2 と選択的二面角 GaMD の併用精度",
        "",
        "対実験 RMSE と差の単位は kcal/mol。差が負なら併用で誤差が小さくなっています。",
        "",
        "| 方式 | 標的 | 併用予測数 / 対象 | 過去 RMSE | 併用 RMSE | 併用の 95% 区間 | 差（併用−過去） |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    sources, holds = [], []
    for g in groups:
        method, target = g["case"].upper().split("/")
        label = f"{method} {target}"
        history = g["history"]
        count = sum(row["prediction"] is not None for row in g["rows"])
        unit = "辺" if method == "RBFE" else "化合物"
        past = "—" if history["rmse"] is None else f'{history["rmse"]:.3f}'
        delta = "保留" if g["difference"] is None else f'{g["difference"]:+.3f}'
        combined = interval = "—"
        if g["rmse"] is not None:
            combined = f'{g["rmse"]:.3f}'
            lo, hi = g["ci95"]
            interval = f"{lo:.3f}–{hi:.3f}"
        reasons = []
        if "reference_only" in history:
            past, delta = f'{history["reference_only"]:.2f}（参考）', "比較不可"
            reasons.append("過去は 5 ns/窓・OpenMM 8.4.0。現行の 10 ns/窓に一致する全件記録は未確認です。")
        elif history["problems"]:
            reasons.append(f'過去記録の照合を保留しました（{history["problems"][0]}）。')
        if g["problems"]:
            reasons.append(f'併用の全件を確認できません（{g["problems"][0]}）。')
        if reasons:
            holds.append(f"- **{label}**　" + " ".join(reasons))
        lines.append(f'| {method} | {target} | {count} / {g["expected"]} {unit} | {past} | {combined} | '
                     f'{interval} | {delta} |')
        field = f' の `{history["field"]}`' if history.get("field") else ""
        sources.append(f'- **{label}**　過去は `{history["source"]}`{field}、併用は `{g["source"]}/summary.json`。')
    lines += [
        "",
        "RBFE は全有向辺の ΔΔG、ABFE は化合物ごとに 3 反復を平均した未中心化 ΔG_bind を使います。",
        "併用の 95% 区間は、辺または化合物を復元抽出して得た 2,000 個の RMSE の 2.5～97.5 パーセンタイルです。",
        "全件を検証できた群だけ併用 RMSE を示し、過去との条件一致を確認できた群だけ差を示します。",
    ]
    if holds:
        lines += ["", "## 比較を保留した理由", "", *holds]
    lines += ["", "## 出典", "", *sources, "",
              "警告、脚別の診断と全照合結果は [comparison.json](comparison.json) に記録しています。", ""]
    return "\n".join(lines)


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
    publish_text(root / "comparison.md", markdown(groups))
    for g in groups:
        print(g["case"], g["expected"], "stored", g["history"]["rmse"], "combined", g["rmse"],
              "difference", g["difference"], "holds", g["history"]["problems"] + g["problems"])


if __name__ == "__main__":
    main()
