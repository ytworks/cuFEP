"""Write full-map RBFE --settings files for the default study. Never launch MD.

See docs/plans/2026-12-29-binding-defaults.md. Run in the stock image with
the imported Thrombin files. Give a fresh directory under runs/ each time.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import yaml

from cufep.benchmarks.configs import compound_configurations, read_settings_file, set_configuration
from cufep.benchmarks.reuse import _settings
from cufep.benchmarks.runner import data_root
from cufep.rbfe.config import RbfeConfig
from cufep.rbfe.run import ligands_of, resolve_single_edge

T, J = "thrombin_grandfep", "jnk1_charge"
COUNTS = {T: 21, J: 8, "tyk2": 22, "a2a": 21}
ALS = {"O": "overlap", "B": "bar", "X": "bar_then_overlap"}
SEED_OFFSET = {T: 0, J: 1, "tyk2": 2, "a2a": 3}
WATER = {
    "G": {"gcmc": {"enabled": True}},
    "N": {"gcmc": {"enabled": False}},
    "W": {"gcmc": {"enabled": False}, "water_swap": {"enabled": True, "center_atom": "auto"}},
    "C": {"gcmc": {"enabled": True, "attempts": 1, "batch_size": 1,
                   "ncmc": {"stages": 80, "steps_per_stage": 40}}},
}


def screen():
    """Each group has one independent solvent source. Only water settings differ."""
    yield J, "J-L", "O", "N", None
    yield J, "J-P", "O", "N", None
    for method in ALS:
        source = "N" if method == "O" else "G"
        moves = [source, *(w for w in WATER if w != source)]
        if method == "O":
            moves.append("H")
        for move in moves:
            yield T, f"{method}-{move}", method, move, None if move == source else f"{method}-{source}"


def confirmation(candidate):
    method, move = candidate.split("-")
    for name in ("tyk2", T, "a2a", J):
        baseline = "N" if name == J else "G"
        selected = move if name in ("tyk2", T) else baseline
        if method == "O" and selected == baseline:
            continue
        control = f"{name}-control"
        yield name, control, "O", baseline, None
        source = control if name == T and method == "O" else None
        yield name, f"{name}-candidate", method, selected, source


def settings(name, label, method, move, block):
    top = {"sampling": {}}
    if move == "H":
        top = read_settings_file(data_root() / "benchmarks/protocols/water_swap.yaml")
    else:
        top["sampling"].update(WATER[move])
    if name == J and label != "J-L":
        top["sampling"]["rest2"] = {"region": "perturbed"}
    if method != "O":
        top["lambda_schedule"] = {"adaptive": {"method": ALS[method], "bar_iterations": 2}}
    if block:
        top["backend"] = {"name": "cupotential"}
        top["sampling"]["seed"] = 100_000_000 * block + 10_000_000 * SEED_OFFSET[name]
        if name in ("tyk2", "a2a"):
            network = data_root() / f"benchmarks/results/{name}_rbfe/network.json"
            top["network"] = {"edges": json.loads(network.read_text())["edges"]}
    return top


def check_design(cfg, name, label, method, move, block):
    """Catch changes to benchmark examples that would relabel an arm or change the control."""
    s, a = cfg.sampling, cfg.lambda_schedule.adaptive
    water = s.gcmc
    centre = {"W": "auto", "H": "H:189:CG"}.get(move)
    if (water.enabled != (move in ("G", "C")) or bool(water.ncmc) != (move == "C")
            or (s.water_swap.center_atom if s.water_swap.enabled else None) != centre):
        raise ValueError(f"{label}: wrong water move or centre")
    if water.ncmc and (water.attempts, water.batch_size, water.ncmc.stages,
                       water.ncmc.steps_per_stage) != (1, 1, 80, 40):
        raise ValueError(f"{label}: wrong switching protocol")
    if (cfg.lambda_schedule.mode != "adaptive" or a.placement_method != ALS[method]
            or a.bar_rounds != (0 if method == "O" else 2) or a.legs != "each"
            or a.initial_windows != 12 or s.repeats != 1
            or any(s.production(leg) != 5 for leg in ("complex", "solvent"))):
        raise ValueError(f"{label}: placement, repeats or duration differs from the design")
    seed = 100_000_000 * block + 10_000_000 * SEED_OFFSET[name] if block else 20261118
    if (s.seed != seed or cfg.backend.name != ("cupotential" if block else "openmm")
            or s.rest2.region != ("ligand" if label == "J-L" else "perturbed")
            or s.rest2.scale != 1.5 or not s.terminal_flip.enabled or cfg.membrane.enabled != (name == "a2a")
            or (name == J and (cfg.thermodynamics.ph != 7.2 or cfg.alchemy.charge_change != "water_to_ion"))):
        raise ValueError(f"{label}: control conditions changed")


def single_edges(directory, candidate, block):
    """JNK1 as eight isolated pairs. Equal-charge edges have their own implicit water choice."""
    method, move = candidate.split("-")
    data = set_configuration(J, "rbfe", "full", directory, {})
    system = {key: os.path.relpath(data["system"][key], directory) for key in ("protein", "ligands")}
    charges = {lig.name: lig.formal_charge for lig in ligands_of(RbfeConfig.model_validate(data))}
    seed = 100_000_000 * block + 40_000_000
    files = {}
    changed = 0
    for a, b in data["network"]["edges"]:
        change = charges[a] != charges[b]
        changed += int(change)
        single = {"system": {**system, "ligand_names": [a, b], "use_sdf_experiment": False},
                  "network": {"edges": [[a, b]]}, "thermodynamics": {"ph": 7.2}}
        for arm in ("control", "candidate"):
            request = {"sampling": {"seed": seed}}
            if arm == "candidate":
                if method != "O":
                    request["lambda_schedule"] = {"adaptive": {"method": ALS[method], "bar_iterations": 2}}
                if not change and move != "G":
                    request["sampling"].update(WATER[move])
            label = f"{arm}-{a}~{b}"
            raw = {**single, **request, "output": {"dir": str(directory / "results" / label)}}
            absolute = {**raw, "system": {**single["system"], **{k: data["system"][k] for k in system}}}
            cfg = resolve_single_edge(RbfeConfig.model_validate(absolute), log=None)
            expected = "N" if change else ("G" if arm == "control" else move)
            s = cfg.sampling
            if ((cfg.alchemy.charge_change == "water_to_ion") != change
                    or s.gcmc.enabled != (expected in ("C", "G")) or bool(s.gcmc.ncmc) != (expected == "C")
                    or s.water_swap.enabled != (expected == "W") or s.rest2.region != "perturbed"):
                raise ValueError(f"{label}: ordinary water or REST2 setting changed")
            files[f"{label}.yaml"] = yaml.safe_dump(raw, sort_keys=False)
    if len(files) != 16 or changed != 5:
        raise ValueError("unexpected single-edge JNK1 selection")
    return files


def generate(out, candidate=None, block=None):
    if bool(candidate) != bool(block):
        raise ValueError("specify both --candidate and --block for confirmation")
    arms = confirmation(candidate) if candidate else screen()
    rows, overlays, sources, maps = [], {}, {}, {}
    for name, label, method, move, source in arms:
        top = settings(name, label, method, move, block)
        data = set_configuration(name, "rbfe", "full", out / label, top)
        whole, members, _ = compound_configurations("rbfe", data)
        cfg = RbfeConfig.model_validate(whole)
        edges = [key for key, _ in members]
        if len(set(edges)) != COUNTS[name] or len(edges) != COUNTS[name] or edges != maps.setdefault(name, edges):
            raise ValueError(f"{label}: incomplete or inconsistent directed map")
        for _, member in members:
            RbfeConfig.model_validate(member)
        s, a = cfg.sampling, cfg.lambda_schedule.adaptive
        check_design(cfg, name, label, method, move, block)
        if source and (name, _settings(cfg)) != sources[source]:
            raise ValueError(f"{label}: incompatible planned solvent source")
        if not source:
            sources[label] = (name, _settings(cfg))
        blob = yaml.safe_dump(top, sort_keys=False)
        overlays[label] = blob
        condition = cfg.model_dump(mode="json", exclude={"output"})
        digest = hashlib.sha256(json.dumps(condition, sort_keys=True).encode()).hexdigest()
        rows.append(dict(benchmark=name, arm=label, candidate=candidate or "", block=block or 0,
                         seed=s.seed, backend=cfg.backend.name,
                         method=a.placement_method, bar_rounds=a.bar_rounds, region=s.rest2.region,
                         gcmc=s.gcmc.enabled, ncmc=bool(s.gcmc.ncmc),
                         swap=s.water_swap.center_atom if s.water_swap.enabled else "-",
                         edges=len(edges), source=source or "", legs=len(edges) * (1 if source else 2),
                         settings_sha256=hashlib.sha256(blob.encode()).hexdigest(), config_sha256=digest))
    singles = single_edges(out / "single", candidate, block) if block in (1, 2) else {}
    out.mkdir(parents=True, exist_ok=False)
    if singles:
        (out / "single").mkdir()
        for filename, blob in singles.items():
            (out / "single" / filename).write_text(blob)
        print("Additional single-edge check: 8 JNK1 pairs per arm, 32 legs, 1.92 us initial production")
    for label, blob in overlays.items():
        (out / f"{label}.yaml").write_text(blob)
    (out / "edges.json").write_text(json.dumps(maps, indent=2) + "\n")
    with (out / "matrix.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    legs = sum(row["legs"] for row in rows)
    print(f"{out}: {len(rows)} arms, {legs} planned legs, {legs * 12 * 5 / 1000:.2f} us initial production")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--candidate", choices=[f"{a}-{w}" for a in ALS for w in WATER if (a, w) != ("O", "G")])
    parser.add_argument("--block", type=int, choices=range(1, 10))
    args = parser.parse_args()
    generate(args.out, args.candidate, args.block)
