"""P3 of #45. Four legs in the original w12 image, using the current runner from /work.

Print the jobs by default. --prepare-only checks both controls and prepares both NAGL
edges without MD. --run validates those preparations again and runs only missing legs.
This file and rbfe_windows must import against 3c78d37f317e.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import re
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from gamd_pilot import keep
from rbfe_windows import ORIGIN, ROOT, check_config, validate_legs

from cufep.files import publish_text
from cufep.prep.ligand import NAGL_DEFAULT_MODEL
from cufep.rbfe.config import RbfeConfig
from cufep.rbfe.leg import hybrid_settings
from cufep.rbfe.prep import edge_made_from, prepare_edge, prepared_edge
from cufep.rbfe.run import finished_leg_result, ligands_of
from cufep.run import lock_output_directory, prepare_protein_and_settings
from cufep.sampling.storage import stored_conditions
from cufep.workflow import analysis_record, record_digest

JOBS = {"tyk2": "ejm_55~ejm_54", "a2a": "4o~4e"}
LEGS = ("complex", "solvent")
METHOD = "am1bcc-nagl"
BASE = Path("runs/rbfe_accuracy")
OUTPUT = BASE / "first8" / "p3_nagl"


def read(path):
    return json.loads(path.read_text())


def fingerprints(paths):
    result = {}
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing or linked input: {path}")
        with path.open("rb") as f:
            result[str(path)] = hashlib.file_digest(f, "sha256").hexdigest()
    return result


def control(target):
    return ROOT / "rbfe" / target / "w12"


def charges(target, ligand):
    # The current recorded_charges helper postdates the frozen image.
    folder = BASE / "charges" / target
    diagnostic = folder / f"{ligand.name}.json"
    cache = folder / "cache" / f"charges_{METHOD}_{ligand.digest()}.json"
    identity = dict(target=target, ligand=ligand.name, digest=ligand.digest(), nagl=NAGL_DEFAULT_MODEL,
                    mapped_smiles=ligand.offmol.to_smiles(mapped=True), pose_nm=ligand.positions_nm().tolist(),
                    formal_charge=ligand.formal_charge)
    record, saved = read(diagnostic), read(cache)
    q = np.asarray(record["methods"][METHOD])
    if (METHOD in record["errors"] or any(record[k] != v for k, v in identity.items())
            or saved["method"] != METHOD or saved["digest"] != ligand.digest()
            or not np.array_equal(q, saved["charges"]) or q.shape != (ligand.n_atoms,)
            or not np.isfinite(q).all() or abs(q.sum() - ligand.formal_charge) > 1e-6 or np.allclose(q, 0)):
        raise ValueError(f"{target} {ligand.name}: NAGL model, pose or charges differ")
    return q, diagnostic, cache


def inputs(target, edge, directory):
    old = control(target)
    config = old / "resolved_config.yaml"
    data = yaml.safe_load(config.read_text())
    check_config(data, target, 12)
    cfg = RbfeConfig.model_validate(data)
    unit = old / "edges" / edge
    prep = unit / "prep" / "prep.json"
    files = [config, prep, old / "summary.json", cfg.system.protein, cfg.system.ligands]
    ligands = {lig.name: lig for lig in ligands_of(cfg)}
    a, b = (ligands[name] for name in edge.split("~"))
    made = edge_made_from(cfg, a, b, cfg.solvation.box_shape)
    if read(prep)["made_from"] != made:
        raise ValueError(f"{edge}: inputs differ from w12")
    for leg, (_, result) in validate_legs(old, edge, 12).items():
        if result["prepared_systems_sha256"] != record_digest(made):
            raise ValueError(f"{edge}: w12 preparation digest differs")
        files.extend(unit / "repeat_0" / leg / name for name in ("schedule.yaml", "result.json"))
    for ligand in (a, b):
        files.extend(charges(target, ligand)[1:])
    cfg.forcefield.ligand_charges = METHOD
    cfg.output.dir = directory
    return cfg.model_dump(mode="json"), files


def check_system(folder, label, q):
    import openmm as mm
    import openmm.unit as unit

    system = mm.XmlSerializer.deserialize((folder / f"{label}_system.xml").read_text())
    force, = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    with np.load(folder / f"{label}.npz") as arrays:
        box = arrays["box"].tolist()
        actual = [force.getParticleParameters(int(i))[0].value_in_unit(unit.elementary_charge)
                  for i in arrays["ligand"]]
    np.testing.assert_allclose(actual, q, rtol=0, atol=1e-12)
    topology = read(folder / f"{label}_topology.json")
    waters = sum(r["name"] == "HOH" for c in topology["chains"] for r in c["residues"])
    return dict(box_nm=box, waters=waters, max_abs_charge_difference=float(np.max(np.abs(actual - q))))


def prepare(target, edge, config):
    cfg = RbfeConfig.model_validate(config)
    directory = cfg.output.dir
    unit = directory / "edges" / edge
    cache = directory / "cache"
    cache.mkdir(exist_ok=True)
    ligands = {lig.name: lig for lig in ligands_of(cfg)}
    pair = [ligands[name] for name in edge.split("~")]
    qs = []
    for ligand in pair:
        q, _, source = charges(target, ligand)
        keep(cache / source.name, source.read_text())
        qs.append(q)
    shape = cfg.solvation.box_shape
    info = prepared_edge(cfg, *pair, unit, shape)
    if info is None:
        if (directory / "systems.json").exists() or (unit / "repeat_0").exists():
            raise ValueError(f"{edge}: preparation lost")
        cfg, _, protein = prepare_protein_and_settings(cfg, cfg.system.protein)
        if cfg.model_dump(mode="json") != config:
            raise ValueError(f"{edge}: settings changed during preparation")
        info = prepare_edge(cfg, *pair, protein, unit, shape)
    old = read(control(target) / "edges" / edge / "prep" / "prep.json")
    if (info["mapping_kartograf"] != old["mapping_kartograf"]
            or any(info["legs"][leg]["mapping"] != old["legs"][leg]["mapping"] for leg in LEGS)):
        raise ValueError(f"{edge}: mapping differs from w12")
    prep = unit / "prep"
    records = {}
    for end, ligand, q in zip(("a", "b"), pair, qs):
        mol = type(ligand.offmol).from_json((prep / f"ligand_{end}.json").read_text())
        if not np.array_equal(mol.partial_charges.m_as("elementary_charge"), q):
            raise ValueError(f"{edge}: prepared charges differ")
        for leg in LEGS:
            label = f"{leg}_{end}"
            records[label] = check_system(prep, label, q)
            membrane = info["legs"][leg]["membrane_info"]
            records[label]["lipids"] = membrane["lipids_upper"] + membrane["lipids_lower"] if membrane else 0
    records["sha256"] = fingerprints(sorted(prep.iterdir()))
    keep(directory / "systems.json", json.dumps(records, sort_keys=True))


def command(directory, edge):
    """A finished leg, including one of a partially run pair, never goes back into the queue."""
    unit = directory / "edges" / edge
    if any(path.name != "repeat_0" for path in unit.glob("repeat_*")):
        raise ValueError(f"{edge}: unexpected repeat")
    missing = [leg for leg in LEGS if finished_leg_result(unit / "repeat_0" / leg) is None]
    if not missing:
        return []
    if (directory / "verified.json").exists():
        raise ValueError(f"{edge}: a verified leg is missing")
    cmd = ["cufep", "rbfe", "run", str(directory / "nagl.yaml"), "--edge", edge]
    for leg in missing:
        cmd.extend(["--leg", leg])
    return cmd


def run(directory, edge, config):
    resolved = directory / "resolved_config.yaml"
    if resolved.exists() and yaml.safe_load(resolved.read_text()) != config:
        raise ValueError(f"{edge}: changed resolved settings")
    cmd = command(directory, edge)
    if cmd:
        subprocess.run(cmd, check=True)
    elif not (directory / "summary.json").exists() and resolved.exists():
        subprocess.run(["cufep", "rbfe", "analyze", str(directory), "--write"], check=True)
    if yaml.safe_load(resolved.read_text()) != config:
        raise ValueError(f"{edge}: wrong resolved settings")
    cfg = RbfeConfig.model_validate(config)
    unit = directory / "edges" / edge
    prep = unit / "prep"
    if fingerprints(sorted(prep.iterdir())) != read(directory / "systems.json")["sha256"]:
        raise ValueError(f"{edge}: preparation changed")
    made = read(prep / "prep.json")["made_from"]
    legs = {}
    for leg, (schedule, result) in validate_legs(directory, edge, 12).items():
        n, protocol = stored_conditions(unit / "repeat_0" / leg / "hrex")
        if (result["prepared_systems_sha256"] != record_digest(made)
                or result["analysis_record"] != analysis_record(cfg)
                or n != result["n_iterations_stored"] or not protocol or protocol["states"] != schedule["states"]
                or protocol["settings"] != hybrid_settings(cfg, leg, unit)
                or protocol["backend"] != cfg.backend.name or schedule["backend"] != cfg.backend.name):
            raise ValueError(f"{edge} {leg}: inconsistent result or sample provenance")
        legs[leg] = dict(dg=result["delta_g"], se=result["delta_g_error"], seed=schedule["seed"],
                         backend=result["backend"])
    row, = [r for r in read(directory / "summary.json")["edges"] if r["edge"] == edge]
    record = {k: row[k] for k in ("edge", "ddg", "se", "few_samples", "not_reliable")}
    keep(directory / "verified.json", json.dumps({edge: dict(record, legs=legs)}, allow_nan=False))


def execute(root, origin, launch):
    if not (root / "origin.json").exists() and any(p.name != ".cufep.lock" for p in root.iterdir()):
        raise ValueError("missing NAGL origin")
    keep(root / "origin.json", json.dumps(origin, sort_keys=True))
    state = root / "state.json"
    progress = dict(phase="preparing")
    try:
        # Release the CUDA context used by bilayer preparation before starting any scheduler.
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as worker:
            for target, edge in JOBS.items():
                progress.update(target=target, edge=edge)
                publish_text(state, json.dumps(progress))
                directory = root / target
                directory.mkdir(exist_ok=True)
                cfg = origin["configs"][target]
                keep(directory / "nagl.yaml", yaml.safe_dump(cfg))
                worker.submit(prepare, target, edge, cfg).result()
                print(f"Prepared {target} {edge} NAGL with both legs checked", flush=True)
        if launch:
            for target, edge in JOBS.items():
                progress.update(phase="running", target=target, edge=edge)
                publish_text(state, json.dumps(progress))
                run(root / target, edge, origin["configs"][target])
                print(f"Verified {target} {edge} NAGL", flush=True)
    except Exception as exc:
        publish_text(state, json.dumps(dict(progress, phase="stopped", error=str(exc))))
        raise
    publish_text(state, json.dumps(dict(phase="review" if launch else "prepared")))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("runner_commit")
    parser.add_argument("image")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    source = ROOT / "origin.json"
    if (not re.fullmatch(r"[0-9a-f]{40}", args.runner_commit) or args.image != ORIGIN["image"]
            or read(source) != ORIGIN):
        parser.error("requires the original #43 w12 image, GPU list and a full runner commit")
    root = OUTPUT.resolve()
    paths = [source, *(Path(__file__).parent / name for name in ("rbfe_windows.py", "gamd_pilot.py",
                                                                 "rbfe_initial_nagl.py"))]
    configs = {}
    for target, edge in JOBS.items():
        configs[target], files = inputs(target, edge, root / target)
        paths.extend(files)
        print(f"{target} {edge} NAGL r0 complex + solvent", flush=True)
    if args.run or args.prepare_only:
        origin = dict(ORIGIN, runner_commit=args.runner_commit, jobs=JOBS, configs=configs, sha256=fingerprints(paths))
        root.mkdir(parents=True, exist_ok=True)
        with lock_output_directory(root):
            execute(root, origin, args.run)


if __name__ == "__main__":
    main()
