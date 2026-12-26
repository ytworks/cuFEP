"""Read only the saved w12 scores, predictions and provenance of the initial-window study."""
from __future__ import annotations

import json
import math
from pathlib import Path

import yaml

from cufep.benchmarks.runner import data_root, load_registry, read_reference
from cufep.rbfe.config import RbfeConfig
from cufep.workflow import analysis_record

ORIGIN = {
    "commit": "3c78d37f317e22e89eed4fb65b148709c284e43c",
    "image": "sha256:e50ae4ef7de0ee0b0e9cff6be685c1c9a19d25424eda40cf53820a1187c7031f",
    "host_gpus": list(range(8)),
}
INITIAL = [0.0, 0.09, 0.18, 0.27, 0.36, 0.45, 0.55, 0.64, 0.73, 0.82, 0.91, 1.0]


def _read(path):
    try:
        return json.loads(path.read_text())
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _compare(problems, where, expected, found):
    """All keys, including nulls, types and list order. Keep independent mismatch reasons."""
    if isinstance(expected, dict) and isinstance(found, dict):
        for key in sorted(expected.keys() ^ found.keys()):
            problems.append(f"{where}.{key}: missing or unexpected key")
        for key in sorted(expected.keys() & found.keys()):
            _compare(problems, f"{where}.{key}", expected[key], found[key])
    elif json.dumps(expected, allow_nan=False) != json.dumps(found, allow_nan=False):
        problems.append(f"{where}: expected {expected!r}, found {found!r}")


def _settings(directory, target, main, problems):
    old = yaml.safe_load((directory / "resolved_config.yaml").read_text())
    registry = load_registry()[target]
    for key in ("protein", "ligands"):
        path = registry[key]
        if (old["system"][key] == str(Path("/opt/cufep") / path)
                and main["system"][key] in {str(data_root() / path), f"/opt/cufep/{path}", f"/work/{path}"}):
            old["system"][key] = main["system"][key]
    if old["output"]["dir"]:
        old["output"]["dir"] = main["output"]["dir"]
    schedule = old["lambda_schedule"]
    if (schedule["mode"] == main["lambda_schedule"]["mode"] == "adaptive"
            and schedule["windows"] == 11 and main["lambda_schedule"]["windows"] == 12):
        schedule["windows"] = 12  # the fixed schedule was unused
    _compare(problems, "resolved_config", main, old)


def _leg(directory, name, leg, metadata, analysis, problems):
    where = f"{name}/repeat_0/{leg}"
    result = _read(directory / "edges" / where / "result.json")
    expected = dict(backend="cupotential", production_ns=5.0, timestep_fs=4.0)
    initial = dict(initial_windows=12, initial_peak=1.45, initial_lambdas=INITIAL, gamd=None, gamd_boost=None)
    for key, value in {**expected, **initial}.items():
        _compare(problems, f"full.json/{where}.{key}", value, metadata[key])
    expected.update(edge=name, leg=leg, repeat=0, analysis_record=analysis, n_states=metadata["n_states"],
                    origin_not_recorded=[], n_iterations_stored=2400, n_equilibration_iterations=400,
                    dummy_bonded_terms="separated", lrc_method="none")
    for key, value in expected.items():
        _compare(problems, f"{where}.{key}", value, result[key])
    _compare(problems, f"{where}.water_moves.enabled", leg == "complex", result["water_moves"]["enabled"])
    _compare(problems, f"{where}.rest2.scale", 1.5, result["rest2"]["scale"])
    _compare(problems, f"{where}.rest2.region", "perturbed", result["rest2"]["region"])
    _compare(problems, f"{where}.gamd", None, result.get("gamd"))


def saved(target, historical_root, main_case):
    """Return a candidate only. A nonempty problems list vetoes comparison even if rmse is present."""
    root = Path(historical_root)
    directory = root / "rbfe" / target / "w12"
    source = root / "full.json"
    field = "complete_arms.scores.w12" if target == "a2a" else "scores.w12"
    problems, rows = [], []
    out = dict(rmse=None, source=str(source), field=field, problems=problems, rows=rows)
    try:
        full = _read(source)
        if full["scope"] != "full":
            raise ValueError(f"{source}: expected full study")
        group, = [g for g in full["groups"] if g["target"] == target]
        # For A2A the ordinary common set has only two edges. Never fall back to it.
        arm = group["complete_arms"] if target == "a2a" else group
        score = arm["scores"]["w12"]
        count = {"tyk2": 22, "a2a": 21}[target]
        if (score["n"] != count or type(score["rmse"]) is not float
                or not math.isfinite(score["rmse"]) or score["rmse"] < 0):
            raise ValueError(f"{source}: incomplete or invalid {field}")
        out["rmse"] = score["rmse"]
        out["origin"] = _read(root / "origin.json")
        _compare(problems, "origin", ORIGIN, out["origin"])
        main = main_case["resolved"]
        _settings(directory, target, main, problems)
        analysis = analysis_record(RbfeConfig.model_validate(main))  # settings and version only
        network = _read(directory / "network.json")
        summary = _read(directory / "summary.json")
        exp = {k: v["exp"] for k, v in read_reference(target).items()}
        for file, data in (("network", network), ("summary", summary)):
            _compare(problems, f"{file}.ligands", list(exp), data["ligands"])
            _compare(problems, f"{file}.experiment_kcal_mol", exp, data["experiment_kcal_mol"])
        _compare(problems, "summary.failed_in_this_run", [], summary["failed_in_this_run"])
        edges = main["network"]["edges"]
        _compare(problems, "network.edges", edges, network["edges"])
        names = ["~".join(edge) for edge in edges]
        records = [r for r in group["rows"] if r["arm"] == "w12"]
        if (len(names) != count or len(set(names)) != count or group["coverage"]["w12"] != count
                or not all(ids == names for ids in (main_case["names"], group["expected"], arm["common"],
                                                    [r["id"] for r in records],
                                                    [r["edge"] for r in summary["edges"]]))):
            raise ValueError("incomplete or different directed w12 edges")
        for record, edge in zip(records, summary["edges"]):
            name = edge["edge"]
            repeat, = edge["repeats"]
            row = {k: record[k] for k in ("id", "prediction", "experiment", "se", "few_samples", "not_reliable")}
            rows.append(dict(**row, warnings=repeat["warnings"]))
            if (record["complete"] is not True or record["n"] != 1 or record["failures"]
                    or record["inconsistent_edges"] or repeat["repeat"] != 0
                    or name != f'{edge["ligand_a"]}~{edge["ligand_b"]}'
                    or not all(math.isfinite(row[key]) for key in ("prediction", "experiment", "se"))):
                problems.append(f"{name}: incomplete or inconsistent saved prediction")
            for key, item in (("prediction", "ddg"), ("experiment", "exp_ddg"), ("se", "se"),
                              ("few_samples", "few_samples"), ("not_reliable", "not_reliable")):
                _compare(problems, f"{name}.{key}", edge[item], row[key])
            for leg in ("complex", "solvent"):
                _leg(directory, name, leg, record["legs"][f"0/{leg}"], analysis, problems)
    except (OSError, KeyError, ValueError, TypeError, AttributeError, yaml.YAMLError) as exc:
        problems.append(f"{target} {field}: missing or invalid saved data ({exc})")
    return out
