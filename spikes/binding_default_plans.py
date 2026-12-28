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

from cufep.alchemy.candidates import initial_window_indices
from cufep.benchmarks.configs import compound_configurations, merged, read_settings_file, set_configuration
from cufep.benchmarks.reuse import _settings
from cufep.benchmarks.runner import data_root
from cufep.rbfe.config import RbfeConfig
from cufep.rbfe.run import ligands_of, resolve_single_edge

T, J = "thrombin_grandfep", "jnk1_charge"
COUNTS = {T: 21, J: 8, "tyk2": 22, "a2a": 21}
ALS = {"O": "overlap", "B": "bar", "X": "bar_then_overlap", "L": "thermodynamic_length"}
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


def placement(method):
    if method == "L":
        return {"mode": "thermodynamic_length", "windows": 12}
    return {"adaptive": {"method": ALS[method], "bar_iterations": 2}}


def settings(name, label, method, move, block):
    top = {"sampling": {}}
    if move == "H":
        top = read_settings_file(data_root() / "benchmarks/protocols/water_swap.yaml")
    else:
        top["sampling"].update(WATER[move])
    if name == J and label != "J-L":
        top["sampling"]["rest2"] = {"region": "perturbed"}
    if method != "O":
        top["lambda_schedule"] = placement(method)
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
    ls = cfg.lambda_schedule
    if ((ls.mode if ls.mode != "adaptive" else a.placement_method) != ALS[method]
            or a.bar_rounds != (2 if method in ("B", "X") else 0) or a.legs != "each"
            or a.candidates != 101 or (method == "L" and ls.windows != 12)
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
    files, shared = {}, {}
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
                    request["lambda_schedule"] = placement(method)
                if not change and move != "G":
                    request["sampling"].update(WATER[move])
            label = f"{arm}-{a}~{b}"
            raw = {**single, **request, "output": {"dir": str(directory / "results" / label)}}
            absolute = {**raw, "system": {**single["system"], **{k: data["system"][k] for k in system}}}
            cfg = resolve_single_edge(RbfeConfig.model_validate(absolute), log=None)
            expected = "N" if change else ("G" if arm == "control" else move)
            s = cfg.sampling
            ls = cfg.lambda_schedule
            actual = ls.mode if ls.mode != "adaptive" else ls.adaptive.placement_method
            if (actual != ALS["O" if arm == "control" else method]
                    or (cfg.alchemy.charge_change == "water_to_ion") != change
                    or s.gcmc.enabled != (expected in ("C", "G")) or bool(s.gcmc.ncmc) != (expected == "C")
                    or s.water_swap.enabled != (expected == "W") or s.rest2.region != "perturbed"):
                raise ValueError(f"{label}: ordinary water or REST2 setting changed")
            filename = f"{label}.yaml"
            if arm == "candidate" and method == "O" and change:
                control = f"control-{a}~{b}.yaml"
                if yaml.safe_load(files[control])["sampling"] != request["sampling"]:
                    raise ValueError(f"{label}: changed settings on an inactive edge")
                shared[filename] = control
            else:
                files[filename] = yaml.safe_dump(raw, sort_keys=False)
    if len(files) + len(shared) != 16 or changed != 5:
        raise ValueError("unexpected single-edge JNK1 selection")
    if shared:
        files["shared.json"] = json.dumps(shared, indent=2) + "\n"
    return files


def directed_axes():
    """Freeze the eligible nonaromatic bonds using only the two poses, before scoring."""
    from cufep.rbfe.mapping import edge_mapping
    from cufep.sampling.terminal_flip import suggested_axes

    cfg = RbfeConfig.model_validate(set_configuration(T, "rbfe", "full", None, {}))
    by_name = {lig.name: lig for lig in ligands_of(cfg)}
    entries = []
    for left, right in cfg.network.edges:
        a, b = by_name[left], by_name[right]
        mapping, _ = edge_mapping(cfg, a, b)
        choices = suggested_axes(a.to_rdkit(), b.to_rdkit(), mapping)
        if not choices:
            raise ValueError(f"{left}~{right}: no eligible explicit axis for the replacement comparison")
        entries.append({"edge": [left, right], "axes": [list(axis) for axis, _ in choices]})
    return entries


def contrasts():
    """IDs, matched controls and changes. These are hypotheses, never cuFEP defaults."""
    grid = [i / 100 for i in initial_window_indices(12, 101)]
    yield "F-G", "O-G", {"lambda_schedule": {"mode": "fixed", "windows": grid,
                                              "start_configurations": "precalculation"}}
    for key, value in (("bar_iterations", 1), ("ratio_threshold", 1.2), ("damping", .5),
                       ("max_shift", .04), ("max_relative_shift", .4)):
        option = {key: value}
        if key != "bar_iterations":
            option = {"bar_options": option}
        yield "B-" + key, "B-G", {"lambda_schedule": {"adaptive": option}}
    yield "G-one", "O-G", {"sampling": {"gcmc": {"attempts": 1, "batch_size": 1}}}
    for prefix, key in (("W", "water_swap"), ("C", "gcmc")):
        for tag, n, m in (("short", 80, 20), ("stages", 40, 80)):
            p = {"stages": n, "steps_per_stage": m}
            yield f"{prefix}-{tag}", "O-" + prefix, {"sampling": {key: p if prefix == "W" else {"ncmc": p}}}
    for key, value in (("radius_nm", 1.0), ("interval_ps", 12.8)):
        yield "W-" + key, "O-W", {"sampling": {"water_swap": {key: value}}}
    for region in ("ligand", "pocket", "sidechains", "protein"):
        yield "R-" + region, "O-G", {"sampling": {"rest2": {"region": region}}}
    yield "R-atom", "R-ligand", {"sampling": {"rest2": {"atoms": ["H:189:CG"]}}}
    yield "R-residue", "R-ligand", {"sampling": {"rest2": {"residues": ["H:189"]}}}
    for tag, change in (("off", {"enabled": False}), ("auto", {"axes": "auto"}), ("axes", {})):
        yield "F-" + tag, "O-G", {"sampling": {"terminal_flip": change}}
    yield "J-distance", "J-P", {"alchemy": {"ion_min_distance_nm": 1.0}}
    # In SepTop the entire ligand is perturbed. Match the actual hot region and
    # disable moves that require a shared core in all three comparison arms.
    yield "S-hybrid", "O-N", {"sampling": {"rest2": {"region": "ligand"}, "terminal_flip": {"enabled": False}}}
    yield "S-pose", "S-hybrid", {"alchemy": {"topology": "septop", "septop_restraints": {"selection": "pose"}}}
    for bound, value in (("min", .4), ("max", 1.4)):
        yield "S-pose-" + bound, "S-pose", {"alchemy": {"septop_restraints": {f"host_{bound}_distance_nm": value}}}
    yield "S-md", "S-pose", {"alchemy": {"septop_restraints": {"selection": "interactions"}}}
    for key, val in (("force_constants", "auto"), ("k_r_kcal_per_A2", 12.0), ("k_angle_kcal_per_rad2", 90.0),
                     ("host_min_distance_nm", .4), ("host_max_distance_nm", 1.4), ("dssp_filter", True),
                     ("dssp_filter", False)):
        tag = key + ("-on" if val else "-off") if key == "dssp_filter" else key
        yield "S-" + tag, "S-md", {"alchemy": {"septop_restraints": {key: val}}}
    for key, val in (("trajectories", 2), ("length_ns", 2.0), ("discard_ns", .5), ("frame_interval_ps", 20.0),
                     ("min_frame_fraction", .5), ("angle_range_deg", [50., 130.]), ("stable_structure_fraction", .6),
                     ("second_interaction_ratio", .7), ("fallback_frame_fraction", .2), ("fallback_cutoff_nm", .8)):
        yield "S-" + key, "S-md", {"alchemy": {"septop_restraints": {"interactions": {key: val}}}}


def panel():
    """Resolve each arm from its named control. No secondary condition enters the 4 by 4 selection."""
    base = {}
    for name, label, method, move, source in screen():
        base[label] = settings(name, label, method, move, None)
        ref = {"J-L": "J-P", "O-H": "O-W", "O-G": "", "J-P": ""}.get(label, "O-G")
        yield name, label, source, ref, base[label], (method, move)
    # Independent of any placement/water winner. Preserve the published TYK2 edge directions.
    for region in ("perturbed", "ligand", "pocket", "sidechains", "protein"):
        top = settings("tyk2", "Y-" + region, "O", "G", 1)
        top["backend"] = {"name": "openmm"}
        top["sampling"].update(seed=20261118, rest2={"region": region})
        ref = "" if region == "perturbed" else "Y-perturbed"
        yield "tyk2", "Y-" + region, None, ref, top, None
    # Ring-substituent changes are present in TYK2, absent in Thrombin.
    y = settings("tyk2", "Y-hybrid", "O", "N", 1)
    y["backend"] = {"name": "openmm"}
    y["sampling"].update(seed=20261118, rest2={"region": "ligand"}, terminal_flip={"enabled": False})
    yield "tyk2", "Y-hybrid", None, "", y, None
    for selection, ref in (("pose", "Y-hybrid"), ("interactions", "Y-pose")):
        sep = {"topology": "septop", "septop_restraints": {"selection": selection}}
        yield "tyk2", "Y-" + selection, None, ref, merged(y, {"alchemy": sep}), None
    for label, ref, change in contrasts():
        if label == "F-axes":
            change["sampling"]["terminal_flip"]["axes_by_edge"] = directed_axes()
        top = base[label] = merged(base[ref], change)
        source = "O-N" if label.startswith(("G-", "W-", "C-")) else None
        yield J if label.startswith("J-") else T, label, source, ref, top, None


def paired(parameter, target, block):
    """Repeat a specified contrast on its full applicable map with a distinct seed series."""
    changes = {label: (ref, delta) for label, ref, delta in contrasts()}
    if parameter in DIAGNOSTIC:
        raise ValueError("manual selections and matched controls are diagnostic only")
    if parameter == "J-distance":
        targets = [J]
    elif parameter.startswith(("W-", "C-", "G-", "S-")):
        targets = [T, "tyk2"]
    elif parameter.startswith("R-") and parameter != "R-ligand":
        targets = [T, "tyk2", "a2a"]
    else:
        targets = list(COUNTS)
    if target not in targets:
        raise ValueError(f"{parameter} applies to {targets}")

    def overlay(label):
        if label in changes:
            ref, delta = changes[label]
            return merged(overlay(ref), delta)
        method, move = label.split("-")
        if target == J:
            method, move = ("O" if method == "J" else method), "N"
        top = settings(target, label, method, move, block)
        top["sampling"]["seed"] += (list(changes).index(parameter) + 1 if parameter in changes
                                    else len(changes) + 1) * 100_000
        return top

    ref, comparison = ("G-one", "O-C") if parameter == "G-matched" else (changes[parameter][0], parameter)
    for key in (ref, comparison):
        yield target, key, None, "" if key == ref else ref, overlay(key), None


DIAGNOSTIC = {"F-axes", "R-atom", "R-residue", "S-hybrid", "F-G"}


def supplementary():
    """Complete checks that do not depend on the Thrombin winner."""
    for name in ("a2a", "tyk2", J):
        prefix = {"a2a": "A", "tyk2": "Y", J: "J"}[name]
        ref = {"a2a": "A-perturbed", "tyk2": "Y-perturbed", J: "J-P"}[name]
        top = settings(name, ref, "O", "N" if name == J else "G", 1)
        top["backend"] = {"name": "openmm"}
        top["sampling"].update(seed=20261118, rest2={"region": "perturbed"})
        if name == "a2a":
            for region in ("perturbed", "ligand", "pocket", "sidechains", "protein"):
                change = {"sampling": {"rest2": {"region": region}}}
                label = f"A-{region}"
                yield name, label, None, "" if label == ref else ref, merged(top, change), None
        for key, change in (("auto", {"axes": "auto"}), ("off", {"enabled": False})):
            delta = {"sampling": {"terminal_flip": change}}
            yield name, f"{prefix}-flip-{key}", None, ref, merged(top, delta), None

    # Same map, selectively replace the nine ring-count changes. No activity-based selection.
    cfg = RbfeConfig.model_validate(set_configuration("tyk2", "rbfe", "full", None, {}))
    rings = {}
    for ligand in ligands_of(cfg):
        mol = ligand.to_rdkit()
        rings[ligand.name] = mol.GetNumBonds() - mol.GetNumAtoms() + 1
    y = settings("tyk2", "Y-hybrid", "O", "N", 1)
    y["backend"] = {"name": "openmm"}
    y["sampling"].update(seed=20261118, rest2={"region": "ligand"}, terminal_flip={"enabled": False})
    edges = [[a, b] for a, b in y["network"]["edges"] if rings[a] != rings[b]]
    if len(edges) != 9:
        raise ValueError("unexpected TYK2 ring changes")
    for method in ("pose", "interactions"):
        change = {"alchemy": {"septop_edges": edges, "septop_restraints": {"selection": method}}}
        yield "tyk2", f"Y-mixed-{method}", None, "Y-hybrid", merged(y, change), None


def factors(target):
    """Two-level factors. Each tuple gives a family, a control and a treatment overlay."""
    def item(key, family, section, field, old, new):
        return key, (family, {"sampling": {section: {field: old}}}, {"sampling": {section: {field: new}}})

    for key in ("B", "X", "L"):
        yield key, ("als", {}, {"lambda_schedule": placement(key)})
    for region in (["ligand"] if target == J else ["ligand", "pocket", "sidechains", "protein"]):
        yield item("R-" + region, "rest", "rest2", "region", "perturbed", region)
    yield item("F-auto", "flip", "terminal_flip", "axes", [], "auto")
    yield item("F-off", "flip", "terminal_flip", "enabled", True, False)
    if target == J:
        yield "J-distance", ("ion", {}, {"alchemy": {"ion_min_distance_nm": 1.0}})
    if target in (T, "tyk2"):
        for move in ("N", "W", "C"):
            yield move, ("water", {"sampling": WATER["G"]}, {"sampling": WATER[move]})
        yield "S-pose", ("topology", {}, {"alchemy": {"topology": "septop",
                                                       "septop_restraints": {"selection": "pose"}}})
        yield "S-md", ("selection", {"alchemy": {"septop_restraints": {"selection": "pose"}}},
                       {"alchemy": {"septop_restraints": {"selection": "interactions"}}})
        yield "S-springs", ("spring", {}, {"alchemy": {"septop_restraints": {"k_r_kcal_per_A2": 12.0}}})


def factorial(target, cross, block):
    """Use the same seed for all four cells, unique to this target, contrast and block."""
    from itertools import combinations

    choices = dict(factors(target))
    valid = {"als-rest", "flip-rest", "rest-water", "ion-rest", "als-ion", "rest-topology",
             "rest-selection", "selection-spring"}
    pairs = []
    for a, b in combinations(choices, 2):
        families = "-".join(sorted([choices[a][0], choices[b][0]]))
        if families in valid and not ("R-ligand" in (a, b) and "S-" in (a[:2], b[:2])):
            pairs.append((a, b))
    pair = next((p for p in pairs if set(p) == set(cross)), None)
    if pair is None:
        raise ValueError(f"unsupported cross for {target}: {cross}")
    sep = any(k.startswith("S-") for k in pair)
    base = settings(target, "", "O", "N" if target == J or sep else "G", block)
    base["sampling"]["seed"] += 5_000_000 + 50_000 * pairs.index(pair)
    if sep:
        base["sampling"].update(rest2={"region": "ligand"}, terminal_flip={"enabled": False})
        if "S-md" in pair:
            base["alchemy"] = {"topology": "septop"}
    for label, i, j in (("control", 1, 1), ("first", 2, 1), ("second", 1, 2), ("combined", 2, 2)):
        top = merged(merged(base, choices[cross[0]][i]), choices[cross[1]][j])
        if sep and top["sampling"]["rest2"]["region"] == "perturbed":
            top["sampling"]["rest2"]["region"] = "ligand"
        yield target, label, None, "" if label == "control" else "control", top, None


def frozen_pair(target, folder, block):
    """Read a fully materialised per-edge, per-leg grid from a previous independent block."""
    from cufep.rbfe.leg import external_windows

    base = settings(target, "control", "O", "N" if target == J else "G", block)
    base["sampling"]["seed"] += 9_000_000
    cfg = RbfeConfig.model_validate(set_configuration(target, "rbfe", "full", None, base))
    cfg.lambda_schedule.file = folder.resolve()
    for a, b in cfg.network.edges:
        for leg in ("complex", "solvent"):
            external_windows(cfg, f"{a}~{b}", leg, 0)
    yield target, "control", None, "", base, None
    overlay = {"lambda_schedule": {"file": str(folder.resolve())}}
    yield target, "frozen", None, "control", merged(base, overlay), None


def arms(candidate, block, parameter, target):
    if parameter:
        yield from paired(parameter, target, block)
    elif candidate:
        for name, label, method, move, source in confirmation(candidate):
            ref = name + "-control" if label.endswith("-candidate") else ""
            yield name, label, source, ref, settings(name, label, method, move, block), (method, move)
    else:
        yield from panel()


def generate(out, candidate=None, block=None, *, parameter=None, target=None, supplement=False,
             cross=None, frozen=None):
    selected = [x for x in (candidate, parameter, supplement, cross, frozen) if x]
    if (len(selected) > 1 or bool(candidate or parameter or cross or frozen) != bool(block)
            or bool(parameter or cross or frozen) != bool(target)
            or (block is not None and block not in range(1, 10))):
        raise ValueError("choose a panel or give --block and exactly one trial, with --target except for --candidate")
    trials = arms(candidate, block, parameter, target)
    if supplement:
        trials = supplementary()
    elif cross:
        trials = factorial(target, cross, block)
    elif frozen:
        trials = frozen_pair(target, frozen, block)
    rows, overlays, sources, maps = [], {}, {}, {}
    for name, label, source, ref, top, core in trials:
        ordinary = bool(top.get("alchemy", {}).get("septop_edges"))
        if ordinary:
            # Mixed topologies are ordinary networks, never published-map benchmarks.
            top = merged(set_configuration(name, "rbfe", "full", out / label, {}), top)
            cfg = RbfeConfig.model_validate(top)
            edges = [f"{a}~{b}" for a, b in cfg.network.edges]
            members = []
        else:
            data = set_configuration(name, "rbfe", "full", out / label, top)
            whole, members, _ = compound_configurations("rbfe", data)
            cfg = RbfeConfig.model_validate(whole)
            edges = [key for key, _ in members]
        if len(set(edges)) != COUNTS[name] or len(edges) != COUNTS[name] or edges != maps.setdefault(name, edges):
            raise ValueError(f"{label}: incomplete or inconsistent directed map")
        for _, member in members:
            RbfeConfig.model_validate(member)
        s, a = cfg.sampling, cfg.lambda_schedule.adaptive
        if core:
            check_design(cfg, name, label, *core, block)
        if s.repeats != 1 or any(s.production(leg) != 5 for leg in ("complex", "solvent")):
            raise ValueError(f"{label}: duration or repeat count changed")
        if source and (name, _settings(cfg)) != sources[source]:
            raise ValueError(f"{label}: incompatible planned solvent source")
        if not source:
            sources[label] = (name, _settings(cfg))
        blob = yaml.safe_dump(top, sort_keys=False)
        overlays[label] = blob
        condition = cfg.model_dump(mode="json", exclude={"output"})
        digest = hashlib.sha256(json.dumps(condition, sort_keys=True).encode()).hexdigest()
        ls, rc = cfg.lambda_schedule, cfg.alchemy.septop_restraints
        count = len(cfg.alchemy.septop_edges) if cfg.alchemy.topology == "hybrid" else len(edges)
        md_ns = 2 * count * rc.interactions.trajectories * rc.interactions.length_ns
        phase = "confirm" if block else "screen" if core else "tyk2" if label.startswith("Y-") else "contrast"
        variant = "x".join(cross) if cross else "frozen" if frozen else candidate or parameter or ""
        if supplement:
            phase = "supplement"
        elif block and not candidate:
            phase = "diagnostic"
        elif core and not block and (name == J or label == "O-H"):
            phase = "reference"
        rows.append(dict(benchmark=name, arm=label, reference=ref, candidate=variant,
                         entrypoint="rbfe run" if ordinary else "benchmark",
                         phase=phase, block=block or 0,
                         seed=s.seed, backend=cfg.backend.name,
                         method=a.placement_method if ls.mode == "adaptive" else ls.mode,
                         bar_rounds=a.bar_rounds, region=s.rest2.region,
                         topology="mixed" if cfg.alchemy.septop_edges else cfg.alchemy.topology,
                         restraint_md_ns=md_ns if rc.selection == "interactions" else 0,
                         gcmc=s.gcmc.enabled, ncmc=bool(s.gcmc.ncmc),
                         swap=s.water_swap.center_atom if s.water_swap.enabled else "-",
                         edges=len(edges), source=source or "", legs=len(edges) * (1 if source else 2),
                         settings_sha256=hashlib.sha256(blob.encode()).hexdigest(), config_sha256=digest))
    if len(overlays) != len(rows) or len({r["config_sha256"] for r in rows}) != len(rows):
        raise ValueError("duplicate labels or identical resolved conditions")
    singles = single_edges(out / "single", candidate, block) if candidate and block in (1, 2) else {}
    out.mkdir(parents=True, exist_ok=False)
    if singles:
        (out / "single").mkdir()
        for filename, blob in singles.items():
            (out / "single" / filename).write_text(blob)
        legs = 2 * sum(key.endswith(".yaml") for key in singles)
        print(f"JNK1 single-edge check: 8 pairs per arm, {legs} legs, {legs * .06:.2f} us initial production")
    for label, blob in overlays.items():
        (out / f"{label}.yaml").write_text(blob)
    (out / "edges.json").write_text(json.dumps(maps, indent=2) + "\n")
    with (out / "matrix.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for phase in ("screen", "reference", "tyk2", "contrast", "supplement", "diagnostic", "confirm"):
        subset = [r for r in rows if r["phase"] == phase]
        if subset:
            legs = sum(r["legs"] for r in subset)
            md = sum(r["restraint_md_ns"] for r in subset)
            print(f"{phase}: {len(subset)} arms, {legs} legs, {legs * .06:.2f} us initial production "
                  f"plus {md / 1000:g} us restraint MD before any additional windows or equilibration")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--candidate", choices=[f"{a}-{w}" for a in ALS for w in WATER if (a, w) != ("O", "G")])
    parser.add_argument("--block", type=int, choices=range(1, 10))
    parser.add_argument("--parameter", choices=[key for key, _, _ in contrasts() if key not in DIAGNOSTIC]
                        + ["G-matched"])
    parser.add_argument("--target", choices=COUNTS)
    parser.add_argument("--cross", nargs=2, metavar=("FIRST", "SECOND"))
    parser.add_argument("--supplement", action="store_true")
    parser.add_argument("--frozen", type=Path)
    args = parser.parse_args()
    generate(args.out, args.candidate, args.block, parameter=args.parameter, target=args.target,
             supplement=args.supplement, cross=args.cross, frozen=args.frozen)
