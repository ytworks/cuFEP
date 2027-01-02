"""Versioned benchmark inputs. A state ID is the SDF title throughout the calculation."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import yaml

from cufep.benchmarks.runner import benchmark_entry, data_root, load_registry


def verify_inputs(name: str, entry: dict) -> None:
    """Authenticate raw and curated inputs before planning or combining the published map."""
    if "origin_sha256" in entry:
        folder = files(entry)["protein"].parent
        origin = folder / "origin.json"
        if not origin.is_file():
            raise ValueError(f"{name}: import with python -m cufep.benchmarks.import_thrombin {name}")
        if hashlib.sha256(origin.read_bytes()).hexdigest() != entry["origin_sha256"]:
            raise ValueError(f"{name}: origin.json differs from the pinned import")
        pinned = {folder / f: value for f, value in json.loads(origin.read_text())["outputs"].items()}
    else:
        base = data_root() / "benchmarks"
        manifest = (base / "THIRD_PARTY/SHA256SUMS").read_text().splitlines()
        pinned = {base / f: value for value, f in (s.split(maxsplit=1) for s in manifest if s.strip())}
    for path in files(entry).values():
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != pinned.get(path):
            raise ValueError(f"{path}: input differs from its published or imported checksum")


def files(entry: dict) -> dict[str, Path]:
    root = data_root()
    return {key: root / entry[key] for key in ("protein", "ligands", "reference", "rbfe_edges", "pka", "predictions",
                                                "original_sdf", "original_edges", "fepplus_edges", "grandfep_dg",
                                                "grandfep_ddg") if key in entry}


def fingerprints(entry: dict) -> dict[str, str]:
    return {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in files(entry).items()}


def state_table(entry: dict) -> dict[str, dict]:
    """One row per physical state. Parent is the experimentally measured compound."""
    with files(entry)["reference"].open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    table = {r["compound"]: r for r in rows}
    if len(rows) != len(table) or len(table) != entry["states"]:
        raise ValueError(f"expected {entry['states']} distinct state IDs in {entry['reference']}")
    for state, row in table.items():
        if not state or not math.isfinite(float(row["exp_dg_kcal_mol"])):
            raise ValueError(f"invalid reference for state {state!r}")
    return table


def read_edges(path: Path) -> dict[tuple[str, str], float | None]:
    """Read raw directed edges, retaining unmeasured edges and refusing accidental duplicates."""
    edges = {}
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            a, b = (row[f"Ligand {i}"].strip() for i in (1, 2))
            if not a or not b or a == b or (a, b) in edges or (b, a) in edges:
                raise ValueError(f"{path}: invalid or duplicate edge {a!r} -> {b!r}")
            value = row["ddG (kcal/mol)"].strip()
            edges[a, b] = None if value.lower() in ("", "nan", "none") else float(value)
            if edges[a, b] is not None and not math.isfinite(edges[a, b]):
                raise ValueError(f"{path}: invalid ddG for {a} -> {b}")
    return edges


def directed_map(entry: dict) -> dict[tuple[str, str], float | None]:
    edges = read_edges(files(entry)["rbfe_edges"])
    if len(edges) != entry["edges"] or {s for pair in edges for s in pair} != set(state_table(entry)):
        raise ValueError(f"{entry['rbfe_edges']}: need {entry['edges']} edges covering {entry['states']} states")
    if "original_edges" in entry and not edges.keys() <= read_edges(files(entry)["original_edges"]).keys():
        raise ValueError("pilot is absent from the published directed map")
    return edges


def check_settings(entry: dict, cfg, protocol: str) -> None:
    """Preserve the receptor's chemical identity and keep assays out of the state network."""
    example = entry["example" if protocol == "abfe" else "rbfe_example"]
    source = yaml.safe_load((data_root() / example).read_text()).get("forcefield", {})
    if (cfg.forcefield.cofactor_chains != source.get("cofactor_chains", [])
            or cfg.forcefield.cofactor_charges != source.get("cofactor_charges")
            or cfg.forcefield.phosphorylated != source.get("phosphorylated", False)):
        raise ValueError("the published receptor requires the original cofactor chains and phosphorylation")
    if entry.get("pilot") and not cfg.membrane.in_complex_leg:
        raise ValueError("the A2A deprotonation pilot requires a membrane in the complex leg")
    if "pka" in entry:
        from cufep.benchmarks.populations import log_populations

        log_populations(state_table(entry), files(entry)["pka"], ph=cfg.thermodynamics.ph)
    if "pka" in entry or entry.get("pilot"):
        if cfg.system.experiment is not None or cfg.alchemy.charge_change != "water_to_ion":
            raise ValueError("the published state network needs water_to_ion and no per-state assay")
    if protocol == "abfe" and cfg.alchemy.charge_change != "counterion":
        raise ValueError("the charged absolute benchmark needs counterion")


def validate_selection(index: dict, whole) -> None:
    """Recheck the pinned inputs on resume, including the set file itself."""
    if "input_sha256" not in index:
        if "states" in load_registry().get(index["benchmark"], {}):
            raise ValueError("published benchmark is missing its input checksums")
        return
    entry = benchmark_entry(index["benchmark"], index["protocol"])
    check_settings(entry, whole, index["protocol"])
    paths = files(entry)
    ligand_file = whole.system.ligands if index["protocol"] == "rbfe" else whole.system.ligand
    if (paths["protein"].resolve() != whole.system.protein.resolve()
            or paths["ligands"].resolve() != ligand_file.resolve()
            or fingerprints(entry) != index["input_sha256"]):
        raise ValueError("published benchmark inputs changed since the configuration files were written")
    if index["tier"] != "full":
        return
    if whole.system.ligand_names is not None:
        raise ValueError("the full benchmark requires every state")
    if index["protocol"] == "rbfe" and list(whole.network.edges or []) != list(directed_map(entry)):
        raise ValueError("the full benchmark requires the complete directed published map")
