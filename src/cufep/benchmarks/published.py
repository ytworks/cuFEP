"""Versioned benchmark inputs. A state ID is the SDF title throughout the calculation."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

from cufep.benchmarks.runner import data_root, load_registry


def inputs(name: str, protocol: str) -> dict:
    entry = load_registry()[name]
    if ("example" if protocol == "abfe" else "rbfe_example") not in entry:
        raise ValueError(f"{name} has no {protocol} benchmark")
    if "states" in entry:
        missing = [p for p in files(entry).values() if not p.is_file()]
        if missing:
            how = f". Import with python -m cufep.benchmarks.import_thrombin {name}" if name.startswith(
                "thrombin_") else ""
            raise ValueError(f"{name}: missing benchmark input {missing[0]}{how}")
        if name == "jnk1_charge":
            base = data_root() / "benchmarks"
            manifest = (base / "THIRD_PARTY/SHA256SUMS").read_text().splitlines()
            pinned = {base / f: value for value, f in (s.split(maxsplit=1) for s in manifest if s.strip())}
            _verify_files(entry, pinned)
        elif name.startswith("thrombin_"):
            folder = files(entry)["protein"].parent
            origin = json.loads((folder / "origin.json").read_text())
            if origin["set"] != name:
                raise ValueError(f"{name}: imported set identity differs from origin.json")
            _verify_files(entry, {folder / f: value for f, value in origin["outputs"].items()})
    return entry


def _verify_files(entry: dict, pinned: dict) -> None:
    for path in files(entry).values():
        if hashlib.sha256(path.read_bytes()).hexdigest() != pinned.get(path):
            raise ValueError(f"{path}: input differs from its published or imported checksum")


def files(entry: dict) -> dict[str, Path]:
    root = data_root()
    return {key: root / entry[key] for key in ("protein", "ligands", "reference", "published_edges", "pka",
                                                "fepplus_edges", "grandfep_dg", "grandfep_ddg") if key in entry}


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
    edges = read_edges(files(entry)["published_edges"])
    if len(edges) != entry["edges"] or {s for pair in edges for s in pair} != set(state_table(entry)):
        raise ValueError(f"{entry['published_edges']}: need {entry['edges']} edges covering {entry['states']} states")
    return edges


def validate_selection(index: dict, whole) -> None:
    """Recheck the pinned inputs on resume, including the set file itself."""
    if "input_sha256" not in index:
        if "states" in load_registry().get(index["benchmark"], {}):
            raise ValueError("published benchmark is missing its input checksums")
        return
    entry = inputs(index["benchmark"], index["protocol"])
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
    if "repeats" in entry and whole.sampling.repeats != entry["repeats"]:
        raise ValueError(f"full {index['benchmark']} requires {entry['repeats']} repeats")
