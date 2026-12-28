"""Prepare and minimize the two legs of each ordinary binding input. No MD or free energies.

Run binding_preflight.py first. Use the same INPUT, OUT and filters on all workers,
with --worker 0 through --workers minus one. Repeat after interruption. --verify
checks saved evidence without needing a GPU. Omitting filters checks all 116 inputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import openmm as mm
import openmm.unit as u
import yaml
from binding_preflight import SERIES, check, members, minimal

from cufep import jsonio
from cufep.backends import get_backend
from cufep.benchmarks.published import files, fingerprints, inputs
from cufep.benchmarks.reuse import implementation_digest
from cufep.files import publish_npz, publish_text
from cufep.rbfe.charge import charge_record
from cufep.rbfe.leg import build_leg, hybrid_gcmc
from cufep.rbfe.prep import prepare_edge
from cufep.rbfe.run import ligands_of
from cufep.run import check_protein_selectors, lock_output_directory, prepare_protein_and_settings
from cufep.sampling.states import set_state
from cufep.validate import _hybrid_states, validation_system
from cufep.workflow import leg_system, ligands_of_run, load_prepared, prepare_ligand

LEGS = ("complex", "solvent")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def preparation(folder):
    return {p.name: digest(p) for p in (folder / "prep").iterdir() if p.is_file()}


def manifest(directory):
    """Require the complete directed input list, even for a target or a worker subset."""
    with (directory / "matrix.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    index = {(r["target"], r["protocol"], r["member"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("duplicate input")
    sources, jobs = {}, []
    for protocol, series in SERIES.items():
        for target, count in series.items():
            entry = inputs(target, protocol)
            source = sources.setdefault(target, fingerprints(entry))
            for names, states in members(target, protocol, count, entry, source):
                key = "~".join(names)
                row = index.pop((target, protocol, key))
                path = directory / target / protocol / (key + ".yaml")
                want = minimal(path.parent, target, protocol == "rbfe", files(entry), names)
                data = yaml.safe_load(path.read_text())
                # The output path is relative to the original invocation and never used here.
                data["output"] = want["output"]
                if (path != directory / row["yaml"] or digest(path) != row["sha256"] or data != want):
                    raise ValueError(f"{path}: ordinary input differs from preflight")
                jobs.append((row, path, names, [int(r["formal_charge"]) for r in states]))
    if index or sources != json.loads((directory / "inputs.json").read_text()):
        raise ValueError("unexpected input, reference or map changed since preflight")
    return jobs


def minimize(system, prep, states, device, *, platform="CUDA"):
    """Stock OpenMM in double precision. No integrator steps. Keep the poses and measured residual forces."""
    backend = get_backend("openmm", platform=platform, precision="double", cpu_threads=1)
    integrator = mm.VerletIntegrator(0.001)
    integrator.setConstraintTolerance(1e-6)
    ctx = backend.make_context(backend.prepare_system(system, device), integrator, device)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in prep["box"]])
    ctx.setPositions(prep["positions"])
    poses, observations = [], []
    for state in states:
        if state is not None:
            set_state(ctx, state)
        before = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 2000)
        final = ctx.getState(getEnergy=True, getForces=True, getPositions=True)
        xyz = final.getPositions(asNumpy=True).value_in_unit(u.nanometer)
        forces = final.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
        after = final.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        if (not np.isfinite([before, after]).all() or not np.isfinite(xyz).all()
                or not np.isfinite(forces).all() or ctx.getStepCount() != 0):
            raise ValueError("non-finite minimization or unexpected MD steps")
        poses.append(xyz)
        observations.append(dict(state=state.to_dict() if state is not None else "coupled",
                                 before_kJ_mol=before, after_kJ_mol=after,
                                 max_force_kJ_mol_nm=np.linalg.norm(forces, axis=1).max()))
    return observations, np.array(poses)


def leg_data(cfg, folder, leg, relative, device):
    if relative:
        built = build_leg(cfg, folder, leg)
        moves = hybrid_gcmc(cfg, built, leg)
        hybrid, prep = built.hybrid, built.prep
        system = hybrid.system
        grid = _hybrid_states(cfg, folder.name, leg)
        states = [grid[0], grid[len(grid) // 2], grid[-1]]
        info = built.info["legs"][leg]
        details = dict(core=hybrid.core, unique_a=hybrid.unique_old, unique_b=hybrid.unique_new,
                       rest2_ligand=hybrid.rest2_ligand_atoms, flips=built.flip.record() if built.flip else None,
                       alchemical_waters=info.get("alchemical_waters", []), ion=info.get("ion"),
                       initial_grid_charge=charge_record(system, grid))
        if cfg.alchemy.charge_change == "water_to_ion":
            if not details["alchemical_waters"] or any(
                    abs(r["total_charge_e"]) > 1e-8 for r in details["initial_grid_charge"]):
                raise ValueError(f"{folder}/{leg}: inconsistent compensated charges")
    else:
        prep = load_prepared(folder / "prep", leg)
        system, moves = leg_system(cfg, prep, leg)
        # Build the validation Hamiltonian to verify counterion installation and find the REST2 atoms.
        # Only the coupled physical system is minimized. No restraint is chosen without its MD.
        built, _ = validation_system(cfg, system, prep, prep["box"], leg)
        states = [None]
        details = dict(counterion=prep.get("counterion"), rest2_ligand=prep["ligand"])
    observations, xyz = minimize(system, prep, states, device)
    details.update(n_atoms=system.getNumParticles(), ligand=prep["ligand"], protein_atoms=len(prep["protein"]),
                   rest2_protein=built.hot_atoms, hot_residues=built.hot_residues,
                   ghost_waters=moves.waters[moves.ghosts] if moves is not None else [],
                   minimizations=observations, device=device)
    return details, dict(positions_nm=xyz, box_nm=prep["box"])


def complete(folder, identity):
    """Read back pinned evidence. Missing or changed files cannot count as a completed input."""
    path = folder / "minimized.json"
    if not path.exists():
        return False
    result = json.loads(path.read_text())
    if result["identity"] != identity or set(result["legs"]) != set(LEGS):
        raise ValueError(f"{folder}: different calculation, use a new output directory")
    prepared = preparation(folder)
    for leg in LEGS:
        if digest(folder / f"{leg}.json") != result["legs"][leg]:
            raise ValueError(f"{folder}/{leg}: changed evidence")
        record = json.loads((folder / f"{leg}.json").read_text())
        if (record["identity"] != identity or record["leg"] != leg or record["prep"] != prepared
                or record["pose_sha256"] != digest(folder / f"{leg}.npz")):
            raise ValueError(f"{folder}/{leg}: changed preparation, leg or coordinates")
    return True


def run_member(job, folder, identity, proteins, device):
    row, path, names, charges = job
    relative = row["protocol"] == "rbfe"
    with TemporaryDirectory() as tmp:
        cfg, _ = check(path, Path(tmp) / "explicit.yaml", relative, names, charges)
    cfg.output.dir = folder.parent  # charge cache shared within one target and protocol only
    cfg.resources.gpus = [device]
    receptor = row["target"], row["protocol"]
    log = print
    cfg, report, protein = prepare_protein_and_settings(cfg, cfg.system.protein, log, protein=proteins.get(receptor))
    proteins[receptor] = protein
    check_protein_selectors(cfg, protein)
    if relative:
        ligands = {lig.name: lig for lig in ligands_of(cfg)}
        prepare_edge(cfg, ligands[names[0]], ligands[names[1]], protein, folder, cfg.solvation.box_shape, log)
    else:
        ligand, = ligands_of_run(cfg)
        prepare_ligand(cfg, ligand, protein, folder, cfg.membrane.enabled, cfg.solvation.box_shape, log)
    prepared = preparation(folder)
    legs = {}
    for leg in LEGS:
        evidence, poses = folder / f"{leg}.json", folder / f"{leg}.npz"
        if evidence.exists():
            saved = json.loads(evidence.read_text())
            if (saved["identity"] != identity or saved["prep"] != prepared or saved["leg"] != leg
                    or saved["pose_sha256"] != digest(poses)):
                raise ValueError(f"{evidence}: changed conditions or evidence")
        else:
            details, arrays = leg_data(cfg, folder, leg, relative, device)
            publish_npz(poses, **arrays)
            details.update(identity=identity, leg=leg, prep=prepared, pose_sha256=digest(poses))
            publish_text(evidence, jsonio.dumps(details, indent=2))
        legs[leg] = digest(evidence)
    result = dict(identity=identity, legs=legs, configuration=cfg.model_dump(mode="json"),
                  formal_charges_e=charges, protein=asdict(protein.report), warnings=report.warnings,
                  minimizer={"backend": "openmm", "platform": "CUDA", "precision": "double",
                             "tolerance_kJ_mol_nm": 10, "max_iterations": 2000, "md_steps": 0})
    publish_text(folder / "minimized.json", jsonio.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--target")
    parser.add_argument("--protocol", choices=list(SERIES))
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", type=int, default=0)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.worker < args.workers or args.device < 0 or args.inputs.resolve() == args.out.resolve():
        parser.error("need distinct directories, 0 <= worker < workers and a nonnegative device")
    jobs = [job for job in manifest(args.inputs) if (not args.target or args.target == job[0]["target"])
            and (not args.protocol or args.protocol == job[0]["protocol"])][args.worker::args.workers]
    if not jobs:
        parser.error("empty selection")
    origin = dict(implementation=implementation_digest(), script=digest(Path(__file__)),
                  preflight=digest(Path(__file__).with_name("binding_preflight.py")),
                  matrix=digest(args.inputs / "matrix.csv"), sources=digest(args.inputs / "inputs.json"))
    proteins = {}
    for job in jobs:
        row = job[0]
        folder = args.out / row["target"] / row["protocol"] / row["member"]
        identity = dict(**origin, member=row["member"], protocol=row["protocol"], target=row["target"],
                        yaml=row["sha256"])
        print(folder, flush=True)
        if args.dry_run:
            continue
        if not args.verify:
            folder.mkdir(parents=True, exist_ok=True)
            with lock_output_directory(folder):
                if complete(folder, identity):
                    continue
                run_member(job, folder, identity, proteins, args.device)
        if not complete(folder, identity):
            raise ValueError(f"{folder}: missing complete pair")
    print(f"{len(jobs)} inputs, {2 * len(jobs)} legs: " + ("planned" if args.dry_run else "verified"))


if __name__ == "__main__":
    main()
