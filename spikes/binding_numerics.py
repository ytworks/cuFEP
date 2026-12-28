"""Summarize the eight paired backend comparisons without numerical acceptance thresholds.

Run `python spikes/binding_numerics.py runs/comparison`. Each frame starts at its
own state. Adjacent means one index away from it, in either direction. Force
errors include the own state, energy comparisons exclude the trivial diagonal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import yaml

if __package__:
    from .binding_smoke_plans import HOLO, PAIRS
else:
    from binding_smoke_plans import HOLO, PAIRS


def unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate JSON field")
    return obj


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def comparison(root, label, absolute):
    directory = root / label
    patterns = (("abfe-comparison-*/comparison.json", ".abfe-validation-*/abfe-comparison-*/comparison.json")
                if absolute else ("rbfe-validation-*/comparison.json",))
    paths = [p for pattern in patterns for p in directory.glob(pattern)]
    require(len(paths) == 1, f"{directory}: expected one comparison, found {len(paths)}")
    path = paths[0]
    raw = path.read_bytes()
    data = json.loads(raw, object_pairs_hook=unique)
    names = PAIRS[label][1]
    record = dict(path=str(path.relative_to(root)), sha256=hashlib.sha256(raw).hexdigest(), legs={})
    require(set(data["legs"]) == {"complex", "solvent"} and not data.get("not_compared"),
            f"{path}: incomplete comparison")
    if absolute:
        require(data["ligand"] == names[0] and data["not_compared"] == {}, f"{path}: wrong ligand")
        record["ligand"] = data["ligand"]
    else:
        require(data["edge"] == "~".join(names) and type(data["repeat"]) is int and data["repeat"] == 0
                and data["stock_only"] is False and data["gamd_probe"] is False
                and data["box_built_for_backend"] == "cupotential", f"{path}: wrong edge or comparison mode")
        record["edge"] = data["edge"]
        # Several probes have the same endpoints. Check the protocol too when its record is available.
        cfg = path.with_name("resolved_config.yaml")
        if cfg.exists():
            blob = cfg.read_bytes()
            info = yaml.safe_load(blob)
            sampling = info["sampling"]
            gcmc = sampling["gcmc"]
            require(info["network"]["edges"] == [names]
                    and info["alchemy"].get("topology", "hybrid") == ("septop" if label == "septop" else "hybrid")
                    and gcmc["enabled"] == (label in ("tyk2", "a2a", "thrombin-C", "thrombin-G"))
                    and bool(gcmc.get("ncmc")) == (label == "thrombin-C")
                    and sampling.get("water_swap", {}).get("enabled", False) == (label == "thrombin-W"),
                    f"{cfg}: wrong probe protocol")
            record["config_sha256"] = hashlib.sha256(blob).hexdigest()
    return record, data["legs"]


def inspect_leg(label, leg, data, absolute, maxima):
    ref, mixed, plugin = (("stock double", "stock mixed", "cuPotential") if absolute else
                          ("OpenMM CUDA double", "OpenMM mixed", "cuPotential mixed"))
    names = {ref: "OpenMM double", mixed: "OpenMM mixed", plugin: "cuPotential mixed"}
    states, pairs = data["states"], data["pairs"]
    n = len(states)
    where = f"{label}/{leg}"
    require(n >= 3 and data["reference"] == ref and all(finite(x) for s in states for x in s.values()),
            f"{where}: invalid reference or states")
    if absolute:
        path = [(s["lambda_electrostatics"], s["lambda_sterics"]) for s in states]
        ordered = (path[0] == (1, 1) and path[-1] == (0, 0) and (0, 1) in path
                   and all(0 <= e <= 1 and 0 <= v <= 1 and (e == 0 or v == 1) for e, v in path)
                   and all(a > b for a, b in zip(path, path[1:])))
    else:
        path = [s["lambda_hybrid"] for s in states]
        ordered = path[0] == 0 and path[-1] == 1 and all(a < b for a, b in zip(path, path[1:]))
    own = pairs["own_states"]
    expected = [i for i in (0, n // 2, n - 1) for _ in range(3 if absolute else 1)]
    require(ordered and all(type(k) is int for k in own) and own == expected
            and (absolute or data["minimized_at"] == own), f"{where}: unexpected state direction or frame order")

    def matrix(rows, force=False):
        require(isinstance(rows, list) and len(rows) == len(own)
                and all(isinstance(row, list) and len(row) == n and all(finite(x) for x in row)
                        and (all(x >= 0 for x in row) if force else row[k] == 0) for k, row in zip(own, rows)),
                f"{where}: malformed, incomplete or non-finite matrix, or invalid diagonal")

    reference = pairs["reference_deltas_kT"]
    matrix(reference)
    for metric in ("direct_minus_reference_kT", "fast_minus_direct_kT", "max_atom_force_error_kJ_mol_nm"):
        force = metric.startswith("max_atom")
        group = pairs[metric]
        required = set(names) if metric.startswith("fast") else {mixed, plugin}
        require(set(group) == required, f"{where}: wrong backends for {metric}")
        for backend, rows in group.items():
            matrix(rows, force)
            stats = maxima.setdefault(metric, {}).setdefault(names[backend], {})
            for i, (k, row) in enumerate(zip(own, rows, strict=True)):
                for j, x in enumerate(row):
                    if not force and j == k:
                        continue
                    subset = "own" if force else "adjacent"
                    groups = ("all", subset) if (j == k if force else abs(j - k) == 1) else ("all",)
                    for name in groups:
                        stat = stats.setdefault(name, {"count": 0})
                        stat["count"] += 1
                        if stat["count"] == 1 or abs(x) > stat["max_abs"]:
                            stat.update(max_abs=abs(x), signed=x, reference_delta_kT=reference[i][j],
                                        case=label, leg=leg, frame=i, from_state=k, to_state=j)
    return dict(states=n, frames=len(own), pairs=len(own) * (n - 1),
                adjacent=sum(int(k > 0) + int(k < n - 1) for k in own))


def summarize(root):
    cases, maxima = {}, {}
    for label, (target, _) in PAIRS.items():
        absolute = target == HOLO
        record, legs = comparison(root, label, absolute)
        for leg in ("complex", "solvent"):
            record["legs"][leg] = inspect_leg(label, leg, legs[leg], absolute, maxima)
        cases[label] = record
    rows = [leg for case in cases.values() for leg in case["legs"].values()]
    counts = {k: sum(row[k] for row in rows) for k in ("frames", "pairs", "adjacent")}
    counts.update(cases=len(cases), legs=len(rows))
    return dict(reference="OpenMM double", counts=counts, cases=cases, maxima=maxima)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(args.root), indent=2, allow_nan=False))
    except (OSError, TypeError, ValueError, OverflowError, AttributeError, KeyError, yaml.YAMLError) as exc:
        parser.exit(2, f"Cannot summarize comparisons: {exc}\n")
