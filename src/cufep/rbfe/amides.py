"""Amide angles of both end ligands during replica exchange.

The raw angles are by window before exchange (the HREX site array). Keep one column per endpoint
and O=C-N-C match, so the same four atoms can have different references in the two input ligands.
An endpoint at which a match contains dummies or is no longer an amide is excluded from counts.
Intermediate windows describe the geometry of the hybrid, including partially coupled atoms.
"""
from __future__ import annotations

import numpy as np


def amide_columns(mol_a, mol_b, mapping) -> list[dict]:
    """m10's selection and input-pose references, with atom indices local to each ligand."""
    from rdkit import Chem
    from rdkit.Chem.rdMolTransforms import GetDihedralRad

    pattern = Chem.MolFromSmarts("[OX1]=[CX3]-[NX3]-[#6]")
    matches = {end: set(mol.GetSubstructMatches(pattern)) for end, mol in (("a", mol_a), ("b", mol_b))}
    columns = []
    inverse = {v: k for k, v in mapping.items()}
    for end, mol, other, to_other in (("a", mol_a, "b", mapping), ("b", mol_b, "a", inverse)):
        for quad in sorted(matches[end]):
            status = "dummy"
            if all(i in to_other for i in quad):
                mapped = tuple(to_other[i] for i in quad)
                status = "amide" if mapped in matches[other] else "other_chemistry"
            ref = GetDihedralRad(mol.GetConformer(), *quad)
            if not np.isfinite(ref):
                raise ValueError(f"undefined amide dihedral of ligand {end}: {quad}")
            columns.append({"end": end, "atoms": list(quad), "reference_rad": round(ref, 12), "opposite_end": status})
    return columns


def amide_site(columns, built):
    """Convert endpoint-local atom indices via each end System into hybrid indices for site_numbers."""
    if not columns:
        return None
    hybrid = built.hybrid
    systems = {"a": (built.ligand_a, hybrid.a_to_hybrid), "b": (built.ligand_b, hybrid.b_to_hybrid)}
    quads, names = [], []
    for column in columns:
        indices, to_hybrid = systems[column["end"]]
        quads.append([to_hybrid[indices[i]] for i in column["atoms"]])
        names.append(f"amide_rad {column['end']} " + "-".join(map(str, column["atoms"])))
    return {"columns": names, "torsions": quads}


def amide_numbers(samples, first, conditions):
    """Production occupancy relative to each input isomer, and crossings on consecutive valid replica frames."""
    columns = (conditions.get("settings") or {}).get("sampling.record_amides")
    if columns is None:
        return None
    if not columns:
        return []
    x = np.asarray([state["lambda_hybrid"] for state in conditions["states"]])
    states = np.asarray(samples["states"][first:])
    angles = np.asarray(samples["site"][first:], dtype=float)
    if (states.ndim != 2 or not len(states) or states.shape[1] != len(x)
            or not np.array_equal(np.sort(states, axis=1), np.broadcast_to(np.arange(len(x)), states.shape))
            or angles.shape != (*states.shape, len(columns)) or not np.all(np.isfinite(angles))):
        raise ValueError("incomplete amide angles or pre-exchange states")
    out = []
    for index, column in enumerate(columns):
        # m10's circular displacement of more than a quarter turn from the starting isomer.
        delta = (angles[:, :, index] - column["reference_rad"] + np.pi) % (2 * np.pi) - np.pi
        flipped = np.abs(delta) > np.pi / 2
        opposite = 1.0 if column["end"] == "a" else 0.0
        valid = (x != opposite) | (column["opposite_end"] == "amide")
        seen = valid[states]
        trajectory = np.take_along_axis(flipped, states, axis=1)
        crossed = (trajectory[1:] != trajectory[:-1]) & seen[1:] & seen[:-1]
        out.append({**column,
                    "flipped_fraction_by_window": [float(frac) if ok else None
                                                   for frac, ok in zip(flipped.mean(axis=0), valid, strict=True)],
                    "transitions_by_replica": crossed.sum(axis=0).tolist(),
                    "valid_pairs_by_replica": (seen[1:] & seen[:-1]).sum(axis=0).tolist()})
    return out
