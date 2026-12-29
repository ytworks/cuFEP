"""Prepare and minimise the four benchmark maps once. Run inside the official GPU image."""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from cufep.benchmarks import configs
from cufep.files import publish_text
from cufep.jsonio import dumps
from cufep.rbfe.prep import edge_name, prepare_edge

SETS = {"tyk2": (16, 22), "a2a": (17, 21), "hsp90_kung": (11, 19), "brd41_ash106": (8, 11)}
ROOT = Path("runs/rbfe-grand").resolve()


def digests(folder):
    """Pin every atom, charge, position and mapping of both physical systems."""
    result = {}
    for p in sorted(folder.iterdir()):
        if p.is_file():
            with p.open("rb") as fh:
                result[p.name] = hashlib.file_digest(fh, "sha256").hexdigest()
    return result


def minimize(cfg, edge_dir, leg):
    import openmm as mm
    import openmm.unit as u

    from cufep.rbfe.leg import build_leg, hybrid_gcmc
    from cufep.rbfe.states import HybridState
    from cufep.sampling.states import set_state

    built = build_leg(cfg, edge_dir, leg)
    hybrid_gcmc(cfg, built, leg, lambda _: None)
    h = built.hybrid
    ctx = mm.Context(h.system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CUDA"),
                     {"DeviceIndex": "0", "Precision": "mixed"})
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in built.prep["box"]])
    ctx.setPositions(h.positions)
    set_state(ctx, HybridState(0.0))
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 5000)
    result = ctx.getState(getEnergy=True, getForces=True)
    energy = result.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    forces = result.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
    if not np.isfinite(energy) or not np.isfinite(forces).all():
        raise ValueError(f"{edge_dir} {leg}: non-finite minimum")
    return {"energy_kj_mol": energy, "atoms": len(forces), "max_force_kj_mol_nm": np.linalg.norm(forces, axis=1).max()}


def one_edge(out, cfg, protein, ligand_a, ligand_b):
    a, b = ligand_a.name, ligand_b.name
    name = edge_name(a, b)
    edge = out / "edges" / name
    info = prepare_edge(cfg, ligand_a, ligand_b, protein, edge, cfg.solvation.box_shape)
    evidence = edge / "minimum.json"
    hashes = digests(edge / "prep")
    if evidence.exists():
        record = json.loads(evidence.read_text())
        if record["inputs"] != hashes:
            raise ValueError(f"{edge}: inputs changed")
    else:
        record = {"inputs": hashes, "mapping": info["mapping_kartograf"],
                  "minima": {leg: minimize(cfg, edge, leg) for leg in ("solvent", "complex")}}
        publish_text(evidence, dumps(record, indent=2))
    return name, record


def charge(ligand, method, cache):
    from cufep.prep.ligand import assign_partial_charges

    assign_partial_charges(ligand, method, cache_dir=cache)


def prepare(target, root=ROOT, workers=1):
    from cufep.rbfe.run import ligands_of
    from cufep.run import lock_output_directory, prepare_protein_and_settings

    out = root / "inputs" / target
    if not (configs.config_dir(out) / configs.INDEX).exists():
        configs.write_files(target, "rbfe", "full", out)
    with lock_output_directory(out):
        whole, edges, errors = configs.load_files(out, configs.read_index(out))
        cfg, _, protein = prepare_protein_and_settings(whole, whole.system.protein)
        ligands = {lig.name: lig for lig in ligands_of(cfg)}
        if errors or (len(ligands), len(edges)) != SETS[target]:
            raise ValueError(f"{target}: unexpected map {errors}")
        rows = {}
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            # Compute each charge vector once, before any two edges ask for the same molecule.
            for job in as_completed([pool.submit(charge, lig, cfg.forcefield.ligand_charges, out / "cache")
                                     for lig in ligands.values()]):
                job.result()
            jobs = [pool.submit(one_edge, out, cfg, protein, ligands[a], ligands[b]) for a, b in cfg.network.edges]
            for job in as_completed(jobs):
                name, record = job.result()
                rows[name] = record
                print(f"{target} {len(rows)}/{len(edges)} {name} prepared and minimized", flush=True)
        publish_text(out / "inputs.json", dumps({name: rows[name] for name, _ in edges}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=SETS)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    prepare(args.target, workers=args.workers)
