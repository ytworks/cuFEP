"""Compare charges on the 33 RBFE poses (issue #45, P3), without starting MD.

    scripts/in_docker.sh python spikes/rbfe_charges.py --workers 2

Each worker processes one ligand at a time. Every AmberTools calculation uses one
conformer, keyed by its actual coordinates. The experimental average is never
written to a cache of charges of an individual pose.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, rdMolAlign

from cufep.benchmarks.runner import data_root, load_registry, read_reference
from cufep.files import publish_text
from cufep.prep.ligand import NAGL_DEFAULT_MODEL, Ligand, assign_partial_charges, load_ligands
from cufep.rbfe.charges import SEED, TRIAL, check_charges, identity, recorded_charges

ROOT = Path("runs/rbfe_accuracy/charges")
METHODS = ("am1bcc", "am1bcc-nagl", TRIAL)
DEBYE_PER_E_NM = 48.0321


def contact_scores(mol, charges):
    """Absolute MMFF94 Coulomb sum in e²/Å including H, excluding 1–2 and 1–3 pairs."""
    i, j = np.where(np.triu(Chem.GetDistanceMatrix(mol) >= 3))
    products = np.abs(charges[i] * charges[j])
    scores = {}
    for conf in mol.GetConformers():
        x = conf.GetPositions()
        r = np.linalg.norm(x[i] - x[j], axis=1)
        if not np.all(np.isfinite(r) & (r > 0)):
            raise ValueError(f"invalid pair distances in conformer {conf.GetId()}")
        scores[conf.GetId()] = float(np.sum(products / r))
    return scores


def diverse(mol, scores):
    """Greedy selection in ascending score order, retaining original atom order and positions."""
    heavy = Chem.RemoveHs(mol)
    selected = []
    for i in sorted(scores, key=lambda k: (scores[k], k)):
        if all(rdMolAlign.GetBestAlignmentTransform(heavy, heavy, i, j)[0] >= 0.50 for j in selected):
            selected.append(i)
            if len(selected) == 10:
                break
    return selected


def single(ligand, method, cache, xyz=None):
    from openff.units import unit

    mol = type(ligand.offmol)(ligand.offmol)
    if xyz is not None:
        mol._conformers = [xyz * unit.angstrom]
    copy = Ligand(name=ligand.name, offmol=mol)
    assign_partial_charges(copy, method, cache_dir=cache)
    return check_charges(ligand, mol.partial_charges.m_as("elementary_charge"))


def select_conformers(ligand, details):
    mol = ligand.to_rdkit()
    if ([a.GetAtomicNum() for a in mol.GetAtoms()] != [a.atomic_number for a in ligand.offmol.atoms]
            or not np.allclose(mol.GetConformer().GetPositions(), 10 * ligand.positions_nm(), rtol=0, atol=1e-10)):
        raise ValueError("RDKit atom order differs from the input")
    params = AllChem.ETKDGv3()
    params.randomSeed, params.numThreads, params.pruneRmsThresh = SEED, 1, -1.0
    ids = AllChem.EmbedMultipleConfs(mol, numConfs=100, params=params)
    details.update(generator="ETKDGv3", seed=SEED, requested=100, generated=len(ids))
    if not len(ids):
        raise ValueError("ETKDGv3 generated no conformers")
    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94")
    if props is None:
        raise ValueError("MMFF94 unavailable")
    q = np.array([props.GetMMFFPartialCharge(i) for i in range(ligand.n_atoms)])
    scores = contact_scores(mol, q)
    details.update(mmff94_e=q.tolist(), scores_e2_per_A=scores,
                   selected=[{"id": i, "positions_A": mol.GetConformer(i).GetPositions().tolist()}
                             for i in diverse(mol, scores)])


def trial(ligand, cache, details):
    select_conformers(ligand, details)
    for row in details["selected"]:
        row["charges_e"] = single(ligand, "am1bcc", cache, np.array(row["positions_A"])).tolist()
    return check_charges(ligand, np.mean([row["charges_e"] for row in details["selected"]], axis=0))


def charges_for(ligand, target, method, root=ROOT):
    """Return charges in SDF order, requiring the exact pose and method in the diagnostic."""
    record = json.loads((Path(root) / target / f"{ligand.name}.json").read_text())
    return recorded_charges(ligand, target, method, record)


def calculate(ligand, target, method, root):
    cache = root / target / "cache"
    details = {}
    try:
        q = trial(ligand, cache, details) if method == TRIAL else single(ligand, method, cache)
    except Exception as exc:
        return None, details, f"{type(exc).__name__}: {exc}"
    print(target, ligand.name, method, "done", flush=True)
    return q.tolist(), details, None


def run(root, workers):
    inputs = []
    for target in ("tyk2", "a2a"):
        (root / target).mkdir(parents=True, exist_ok=True)
        ligands = load_ligands(data_root() / load_registry()[target]["ligands"])
        if sorted(lig.name for lig in ligands) != sorted(read_reference(target)):
            raise ValueError(f"{target}: compounds differ from the reference set")
        inputs.extend((lig, target) for lig in ligands)
    records = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        amber = {m: [pool.submit(calculate, lig, t, m, root) for lig, t in inputs] for m in ("am1bcc", TRIAL)}
        # Load NAGL only once and keep it out of the AmberTools workers.
        nagl = [calculate(lig, t, "am1bcc-nagl", root) for lig, t in inputs]
        for i, (lig, target) in enumerate(inputs):
            record = dict(identity(lig, target), rdkit=rdBase.rdkitVersion, nagl=NAGL_DEFAULT_MODEL,
                          methods={}, trial={}, errors={})
            for method in METHODS:
                q, details, error = amber[method][i].result() if method in amber else nagl[i]
                if method == TRIAL:
                    record["trial"] = details
                if error:
                    record["errors"][method] = error
                else:
                    record["methods"][method] = q
            publish_text(root / target / f"{lig.name}.json", json.dumps(record, indent=1, allow_nan=False))
            records.append(record)
    for target in ("tyk2", "a2a"):
        bundle = {"method": TRIAL, "target": target,
                  "ligands": {r["ligand"]: r for r in records if r["target"] == target}}
        publish_text(root / target / "multiconformer.json", json.dumps(bundle, indent=1, allow_nan=False))
    return records


def summarize(records, root):
    rows = []
    for record in records:
        x = np.array(record["pose_nm"])
        x -= x.mean(axis=0)
        for method, values in record["methods"].items():
            q = np.array(values)
            row = {"target": record["target"], "ligand": record["ligand"], "method": method, "net_e": q.sum(),
                   "dipole_D": np.linalg.norm(q @ x) * DEBYE_PER_E_NM, "max_abs_dq_e": None, "rms_dq_e": None,
                   "delta_dipole_D": None}
            if "am1bcc" in record["methods"]:
                q0 = np.array(record["methods"]["am1bcc"])
                row.update(max_abs_dq_e=np.max(abs(q - q0)), rms_dq_e=np.sqrt(np.mean((q - q0) ** 2)),
                           delta_dipole_D=row["dipole_D"] - np.linalg.norm(q0 @ x) * DEBYE_PER_E_NM)
            rows.append(row)
    errors = {f"{r['target']}/{r['ligand']}": r["errors"] for r in records if r["errors"]}
    publish_text(root / "summary.json", json.dumps({"rows": rows, "errors": errors}, indent=1, allow_nan=False))
    if rows:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
        publish_text(root / "summary.csv", buf.getvalue())
    if errors:
        raise SystemExit(f"Incomplete charges for {len(errors)} ligands, see {root / 'summary.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OPENMM_CPU_THREADS"):
        os.environ[key] = "1"
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp")
    summarize(run(args.output, args.workers), args.output)


if __name__ == "__main__":
    main()
