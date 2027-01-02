"""Scan raw public structure_inputs without converting the ligands or running simulations."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from cufep.benchmarks.published import read_edges

_AMINO = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())
_STANDARD = _AMINO | set("ACE NME HID HIE HIP ASH GLH CYX CYM LYN HOH WAT NA CL".split())


def _ligands(path: Path) -> dict[str, dict]:
    from rdkit import Chem

    states = {}
    for i, mol in enumerate(Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False), 1):
        if mol is None or not mol.HasProp("_Name"):
            raise ValueError(f"{path}: unreadable SDF record {i}")
        name = mol.GetProp("_Name").strip()
        if not name or name in states:
            raise ValueError(f"{path}: empty or repeated SDF title {name!r}")
        charges = [atom.GetFormalCharge() for atom in mol.GetAtoms()]
        states[name] = {
            "charge": sum(charges),
            "both_charge_signs": min(charges) < 0 < max(charges),
            "cycle_rank": mol.GetNumBonds() - mol.GetNumAtoms() + len(Chem.GetMolFrags(mol)),
            "has_exp_tag": mol.HasProp("r_exp_dg") == 1,
        }
    return states


def _protein(path: Path) -> dict:
    residues = {s[17:27] for s in path.read_text().splitlines() if s.startswith(("ATOM  ", "HETATM"))}
    if not residues:
        raise ValueError(f"{path}: no protein atoms")
    counts = Counter(r[:3].strip() for r in residues)
    return {"waters": counts["HOH"] + counts["WAT"],
            "other_residues": {r: counts[r] for r in sorted(set(counts) - _STANDARD)}}


def audit(root: Path) -> dict:
    """Count all states and all directed edges. A changed cycle rank does not imply a broken bond."""
    import networkx as nx

    if (root / "fep_benchmark_inputs/structure_inputs").is_dir():
        root = root / "fep_benchmark_inputs/structure_inputs"
    parts = ("ligands.sdf", "edges.csv", "protein.pdb")
    maps = {p.parent / p.name.removesuffix(part) for part in parts for p in root.glob(f"*/*_{part}")}
    if not maps:
        raise ValueError(f"no public structure_inputs found under {root}")
    totals = Counter(maps=len(maps))
    results = {}
    for prefix in sorted(maps):
        sdf, csv, protein = [prefix.with_name(prefix.name + part) for part in parts]
        states = _ligands(sdf)
        graph = nx.Graph()
        graph.add_nodes_from(states)
        edges = []
        for (a, b), exp in read_edges(csv).items():
            if a not in states or b not in states:
                raise ValueError(f"{csv}: edge {a} -> {b} names a state absent from the SDF")
            graph.add_edge(a, b)
            q1, q2 = states[a]["charge"], states[b]["charge"]
            category = "neutral" if not q1 and not q2 else "charged_equal" if q1 == q2 else "charge_change"
            totals[category] += 1
            changed = states[a]["cycle_rank"] != states[b]["cycle_rank"]
            totals["cycle_rank_change"] += changed
            totals["missing_measurement"] += exp is None
            edges.append({"from": a, "to": b, "delta_q": q2 - q1, "cycle_rank_change": changed, "exp_ddg": exp})
        if not states or not nx.is_connected(graph):
            raise ValueError(f"{csv}: disconnected map")
        charged = sum(s["charge"] != 0 for s in states.values())
        totals.update(states=len(states), edges=len(edges), charged_states=charged)
        results[str(prefix.relative_to(root))[:-1]] = {"states": states, "edges": edges, "protein": _protein(protein)}
    return {"totals": dict(totals), "maps": results}


def audit_report(root: Path, output: Path | None) -> str:
    from cufep.files import publish_text

    result = audit(root)
    if output:
        publish_text(output, json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return json.dumps(result["totals"], sort_keys=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    print(audit_report(args.root, args.output))
