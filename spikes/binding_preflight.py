"""Check ordinary one-edge and one-ligand YAML against explicit controls, without MD.

Run in the official image: python spikes/binding_preflight.py OUT
Validate individual files later with cufep [rbfe] validate PATH.yaml.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from cufep.benchmarks.published import directed_map, files, fingerprints, inputs
from cufep.benchmarks.runner import data_root
from cufep.config.schema import load_config
from cufep.config.template import full_template
from cufep.prep.cofactors import load_cofactors
from cufep.rbfe.config import load_rbfe_config
from cufep.rbfe.run import ligands_of, mapped_edges, resolve_single_edge
from cufep.run import _automatic_absolute
from cufep.workflow import check_interaction_inputs, check_ligand, ligands_of_run

JNK, HOLO = "jnk1_charge", "thrombin_abfep_holo"
SERIES = {"rbfe": {"tyk2": 22, "a2a": 21, "thrombin_grandfep": 21, JNK: 8},
          "abfe": {"tyk2": 16, "a2a": 17, HOLO: 11}}


def members(target, protocol, count, entry, source):
    with files(entry)["reference"].open(newline="") as stream:
        table = list(csv.DictReader(stream))
    states = {r["compound"]: r for r in table}
    if protocol == "abfe":
        groups = [[state] for state in states]
    elif "published_edges" in entry:
        groups = [list(pair) for pair in directed_map(entry)]
    else:
        network = data_root() / "benchmarks/results" / (target + "_rbfe") / "network.json"
        content = network.read_bytes()
        groups = json.loads(content)["edges"]
        source["network"] = hashlib.sha256(content).hexdigest()
    if (len(table) != len(states) or len(groups) != count or len({frozenset(g) for g in groups}) != count
            or set(states) != {name for g in groups for name in g}):
        raise ValueError(f"{target}: inconsistent state list or incomplete series")
    for names in groups:
        yield names, [states[name] for name in names]


def minimal(directory, target, relative, paths, names):
    system = {"protein": os.path.relpath(paths["protein"], directory),
              "ligands" if relative else "ligand": os.path.relpath(paths["ligands"], directory),
              "ligand_names": names}
    data = {"system": system, "output": {"dir": os.path.relpath(directory / "results" / "~".join(names))}}
    if relative:
        data["network"] = {"edges": [names.copy()]}
    if target == "a2a":
        data["membrane"] = {"enabled": True}
    if target == JNK:
        data["thermodynamics"] = {"ph": 7.2}
        system["use_sdf_experiment"] = False
    if target == HOLO:
        system["cofactor_chains"] = ["I"]
        data["forcefield"] = {"cofactor_charges": "am1bcc-nagl"}
    return data


def explicit(raw, relative, charges):
    """Pin choices from the public charges and ordinary protocol, independent of the auto resolver."""
    cfg = raw.model_copy(deep=True)
    s = cfg.sampling
    cfg.forcefield.phosphorylated = False
    cfg.lambda_schedule.mode = "adaptive"
    cfg.lambda_schedule.adaptive.method = "overlap"
    s.rest2.scale = 1.5
    if relative:
        changed = charges[0] != charges[1]
        cfg.alchemy.topology = "hybrid"
        cfg.alchemy.charge_change = "water_to_ion" if changed else "reject"
        s.gcmc.enabled = not changed
        s.rest2.region = "perturbed"
        s.production_ns, s.repeats = 5.0, 1
    else:
        cfg.alchemy.charge_change = "counterion" if charges[0] else "reject"
        cfg.restraints.selection = "interactions"
        s.gcmc.enabled = False
        s.rest2.region = "ligand" if charges[0] else "pocket"
        s.production_ns, s.repeats = 10.0, 3
    return cfg


def check(path, control, relative, names, charges):
    load = load_rbfe_config if relative else load_config
    raw = load(path)
    ligands = ligands_of(raw) if relative else ligands_of_run(raw)
    if {lig.name: lig.formal_charge for lig in ligands} != dict(zip(names, charges, strict=True)):
        raise ValueError(f"{path}: SDF identities or charges differ from the reference")
    control.write_text(full_template(explicit(raw, relative, charges)))
    expected = load(control)
    if relative:
        actual = resolve_single_edge(raw, log=None)
        expected = resolve_single_edge(expected, log=None)
        if actual.network.edges != [tuple(names)]:
            raise ValueError(f"{path}: direction changed")
        mapped, = mapped_edges(actual, ligands, actual.network.edges)
        n = mapped["mapped"]
    else:
        actual = _automatic_absolute(raw, ligands, log=None)
        expected = _automatic_absolute(expected, ligands, log=None)
        check_ligand(ligands[0], actual)
        check_interaction_inputs(actual, ligands)
        n = None
    fields = actual.model_dump(mode="json")
    other = expected.model_dump(mode="json")
    # The default 'auto' is overlap with zero BAR rounds. Match its actual placement.
    for model, values in ((actual, fields), (expected, other)):
        values["lambda_schedule"]["adaptive"]["method"] = model.lambda_schedule.adaptive.placement_method
    if fields != other:
        differences = [k for k in fields.keys() | other.keys() if fields.get(k) != other.get(k)]
        raise ValueError(f"{path}: minimal and explicit inputs differ in {differences}")
    return actual, n


def generate(out):
    out.mkdir(parents=True, exist_ok=False)
    rows, sources = [], {}
    with TemporaryDirectory() as tmp:
        control = Path(tmp) / "explicit.yaml"
        for protocol, series in SERIES.items():
            relative = protocol == "rbfe"
            for target, count in series.items():
                directory = out / target / protocol
                directory.mkdir(parents=True)
                entry = inputs(target, protocol)
                source = sources.setdefault(target, fingerprints(entry))
                for names, states in members(target, protocol, count, entry, source):
                    key = "~".join(names)
                    path = directory / f"{key}.yaml"
                    data = minimal(directory, target, relative, files(entry), names)
                    path.write_text(yaml.safe_dump(data, sort_keys=False))
                    charges = [int(r["formal_charge"]) for r in states]
                    cfg, mapped = check(path, control, relative, names, charges)
                    if target == HOLO:
                        cofactor, = load_cofactors(cfg.system)
                        if (cofactor.n_atoms, cofactor.formal_charge) != (160, -4):
                            raise ValueError(f"{path}: unexpected cofactor in chain I")
                    s, a = cfg.sampling, cfg.lambda_schedule.adaptive
                    rows.append(dict(target=target, protocol=protocol, member=key, yaml=str(path.relative_to(out)),
                                     sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                     parents="~".join(r.get("parent", r["compound"]) for r in states),
                                     ph=cfg.thermodynamics.ph, temperature_K=cfg.thermodynamics.temperature_K,
                                     charge_a=charges[0], charge_b=charges[1] if relative else None,
                                     charge_change=cfg.alchemy.charge_change,
                                     phosphorylated=cfg.forcefield.phosphorylated,
                                     membrane=cfg.membrane.enabled, topology=cfg.alchemy.topology if relative else None,
                                     mapped=mapped, restraint=None if relative else cfg.restraints.selection,
                                     rest2=s.rest2.region, scale=s.rest2.scale, gcmc=s.gcmc.enabled,
                                     water_swap=s.water_swap.enabled, lambda_mode=cfg.lambda_schedule.mode,
                                     placement=a.placement_method, bar_rounds=a.bar_rounds,
                                     production_ns=s.production("complex"), repeats=s.repeats, seed=s.seed,
                                     backend=cfg.backend.name))
                print(f"{target} {protocol}: {count} minimal and explicit inputs agree", flush=True)
    with (out / "matrix.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "inputs.json").write_text(json.dumps(sources, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    generate(parser.parse_args().out)
