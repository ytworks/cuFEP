"""Partial charges for a relative calculation, including the saved averages of the P3 comparison."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

TRIAL = "am1bcc-multiconformer"
SEED = 20261118


def identity(ligand, target):
    """Atom order and precise input pose, besides the usual digest of the rounded coordinates."""
    return {"target": target, "ligand": ligand.name, "digest": ligand.digest(),
            "mapped_smiles": ligand.offmol.to_smiles(mapped=True), "pose_nm": ligand.positions_nm().tolist(),
            "formal_charge": ligand.formal_charge}


def check_charges(ligand, values):
    q = np.asarray(values, dtype=float)
    if q.shape != (ligand.n_atoms,) or not np.isfinite(q).all() or abs(q.sum() - ligand.formal_charge) > 1e-6:
        raise ValueError(f"{ligand.name}: invalid charge vector or total")
    # Same check as SMIRNOFFTemplateGenerator._molecule_has_user_charges. Otherwise the generator
    # treats a zero charge vector as missing and silently supplies new values during preparation.
    if np.allclose(q, 0):
        raise ValueError(f"{ligand.name}: the template generator would recompute the zero charges")
    return q


def recorded_charges(ligand, target, method, record):
    """Use the charges only for their original, atom-mapped input and for the indicated method."""
    from cufep.prep.ligand import NAGL_DEFAULT_MODEL

    if any(record[k] != v for k, v in identity(ligand, target).items()):
        raise ValueError(f"{ligand.name}: charges for a different input")
    if method not in record["methods"] or method in record["errors"]:
        raise ValueError(f"{ligand.name}: no complete {method} charges")
    if method == "am1bcc-nagl" and record["nagl"] != NAGL_DEFAULT_MODEL:
        raise ValueError(f"{ligand.name}: unexpected NAGL model")
    q = check_charges(ligand, record["methods"][method])
    if method == TRIAL:
        trial = record["trial"]
        selected = trial["selected"]
        ids = [row["id"] for row in selected]
        if ((trial["generator"], trial["seed"], trial["requested"]) != ("ETKDGv3", SEED, 100)
                or not 1 <= trial["generated"] <= 100 or not 1 <= len(ids) <= 10 or len(set(ids)) != len(ids)
                or not all(0 <= i < trial["generated"] for i in ids)):
            raise ValueError(f"{ligand.name}: invalid conformer selection")
        rows = [check_charges(ligand, r["charges_e"]) for r in selected]
        if not np.array_equal(q, np.mean(rows, axis=0)):
            raise ValueError(f"{ligand.name}: charges differ from the selected conformer mean")
    return q


def charge_inputs(field, ligands):
    """Return the force-field record and any supplied charges from the very same bytes."""
    from cufep.workflow import WorkflowError

    record = field.model_dump(mode="json")
    if field.ligand_charges != TRIAL:
        return record, None
    path = field.multiconformer_file
    try:
        data = path.read_bytes()
        bundle = json.loads(data)
        if bundle["method"] != TRIAL:
            raise ValueError("wrong charge method")
        charges = {lig.name: recorded_charges(lig, bundle["target"], TRIAL, bundle["ligands"][lig.name])
                   for lig in ligands}
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        raise WorkflowError(f"cannot use {TRIAL} charges in {path}: {exc}") from exc
    del record["multiconformer_file"]
    record["multiconformer_sha256"] = hashlib.sha256(data).hexdigest()
    return record, charges


def assign_charges(cfg, ligands, charges):
    """Both preparation and benchmark prefetch use the requested source. No trial values enter a pose cache."""
    from openff.units import unit

    from cufep.prep.ligand import assign_partial_charges

    for lig in ligands:
        if cfg.forcefield.ligand_charges == TRIAL:
            lig.offmol.partial_charges = charges[lig.name] * unit.elementary_charge
        else:
            assign_partial_charges(lig, cfg.forcefield.ligand_charges, cache_dir=Path(cfg.output.dir) / "cache")
