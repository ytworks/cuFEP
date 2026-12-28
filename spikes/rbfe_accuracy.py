"""Four complex legs of the first eight (#45). See rbfe_accuracy.sh for the two-image queue."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml
from gamd_pilot import keep
from rbfe_spacing import P2_ARMS, P2_EXTRA, observed_moves, spacing_record
from rbfe_weighting import PILOT
from rbfe_windows import edges

from cufep.alchemy.schedule import bad_sections
from cufep.benchmarks.configs import merged, set_configuration
from cufep.files import publish_text
from cufep.rbfe.amides import amide_columns
from cufep.rbfe.config import RbfeConfig
from cufep.rbfe.leg import edge_ligands, hybrid_settings
from cufep.rbfe.prep import prepared_edge
from cufep.rbfe.run import edge_result, finished_leg_result, ligands_of
from cufep.run import lock_output_directory
from cufep.sampling.storage import stored_conditions
from cufep.workflow import analysis_record, leg_seed, record_digest

COMMIT = "8ae10a274fb8a3b269cbb127f05a843f878ae2b6"
IMAGE = "sha256:7ad6ea8a9d87484e59d21bca32d61b1947ef0caf0b712ec0c7ea90a3223bd2ee"
BASE = Path("runs/rbfe_accuracy")
SOURCE = BASE / COMMIT[:12]
ROOT = BASE / "first8" / "mechanism"
JOBS = (("a2a", "p1_linear15", "4a~4o"), ("tyk2", "p1_linear25", "ejm_50~ejm_48"),
        ("tyk2", "p2_pair20", "ejm_49~ejm_50"), ("tyk2", "p2_1ps", "ejm_49~ejm_50"))
P1 = {"p1_linear15": 1.5, "p1_linear25": 2.5}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hashes(folder):
    files = ["prep.json", "ligand_a.json", "ligand_b.json"]
    files += [leg + "_" + end + suffix for leg in ("complex", "solvent") for end in "ab"
              for suffix in ("_system.xml", "_topology.json", ".npz", ".pdb")]
    if folder.is_symlink() or any((folder / f).is_symlink() or not (folder / f).is_file() for f in files):
        raise ValueError(f"incomplete or linked preparation: {folder}")
    return {f: digest(folder / f) for f in files}


def copy_prep(source, destination, expected):
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        if list(destination.parent.glob("repeat_*")):
            raise ValueError(f"missing preparation of an existing run: {destination}")
        with tempfile.TemporaryDirectory(dir=destination.parent) as scratch:
            temp = Path(scratch) / "prep"
            temp.mkdir()
            for name in expected:
                shutil.copyfile(source / name, temp / name)
            if hashes(temp) != expected:
                raise ValueError(f"changed preparation: {source}")
            temp.rename(destination)
    if hashes(destination) != expected:
        raise ValueError(f"preparation differs: {destination}")


def settings(target, arm):
    base = {"network": {"edges": [name.split("~") for name in edges(target)]},
            "resources": {"gpus": list(range(8))},
            "sampling": {"repeats": 1, "seed": 20261118, "production_ns": 5.0, "record_amides": True,
                         "rest2": {"scale": 1.5, "region": "perturbed"}, "gamd": {"enabled": False}},
            "lambda_schedule": {"adaptive": {"initial_windows": 12}}}
    if arm in P1:
        base["sampling"]["rest2"].update(scale=P1[arm], normalize_improper_order=True)
    elif arm != "w12":
        base = merged(base, P2_ARMS[arm])
    return base


def config(target, arm, directory):
    cfg = RbfeConfig.model_validate(set_configuration(target, "rbfe", "full", directory, settings(target, arm)))
    cfg.solvation.box_shape = "cube" if target == "a2a" else "dodecahedron"
    return cfg


def pair_decisions(iterations):
    """How far can the saved 0.20 decisions also answer the question about 0.25?"""
    steps = []
    for row in iterations:
        values, grid = row["pair_overlap"], row["lambda"]
        if len(values) != len(grid) - 1:
            raise ValueError("missing pair overlaps")
        # Four-decimal output cannot resolve a threshold tie. A new bad section may
        # change subsequent grids, even when it would not change the very next grid.
        other = None if 0.25 in values else [[grid[a], grid[b]] for a, b in bad_sections(values, 0.25)]
        steps.append(dict(grid=grid, pair_overlap=values, sections20=row["bad_sections"], sections25=other))
        if other != row["bad_sections"]:
            break
    return steps


def leg_result(unit, name, cfg, arm, leg):
    prep = read(unit / "prep" / "prep.json")
    folder = unit / "repeat_0" / leg
    schedule = yaml.safe_load((folder / "schedule.yaml").read_text())
    data = finished_leg_result(folder)
    if data is None or data.get("delta_g") is None or data.get("delta_g_error") is None:
        raise ValueError(f"{name} {leg}: missing or incomplete result")
    rest = data["run"]["rest2"]
    columns = amide_columns(*edge_ligands(unit, leg))
    n, conditions = stored_conditions(folder / "hrex")
    expected = hybrid_settings(cfg, leg, unit)
    if (n != data["n_iterations_stored"] or not conditions or conditions["states"] != schedule["states"]
            or conditions["settings"] != expected
            or ("terminal_flip" in expected) != (data["terminal_flip"] is not None)):
        raise ValueError(f"{name} {leg}: samples and configured protocol differ")
    if any(record["backend"] != cfg.backend.name for record in (data, data["run"], schedule, conditions)):
        raise ValueError(f"{name} {leg}: review backend change before comparison")
    if ((data["edge"], data["leg"], data["repeat"]) != (name, leg, 0)
            or data["analysis_record"] != analysis_record(cfg) or data.get("gamd")
            or data.get("amides") is None or rest["scale"] != cfg.sampling.rest2.scale
            or rest["region"] != "perturbed" or rest["hot_protein_atoms"] or not rest["hot_ligand_atoms"]
            or len(data["amides"]) != len(columns)
            or any(record[k] != v for record, column in zip(data["amides"], columns)
                   for k, v in column.items())
            or schedule["seed"] != leg_seed(cfg, 0, leg)
            or data["prepared_systems_sha256"] != record_digest(prep["made_from"])):
        raise ValueError(f"{name} {leg}: wrong provenance")
    spacing = spacing_record(schedule, data, arm if arm in P2_ARMS else "w12",
                             **({"rest2": cfg.sampling.rest2} if arm in P1 else {}))
    spacing["observed_moves"] = observed_moves(folder / "hrex", data, spacing)
    record = dict(spacing=spacing, rest2=rest, peak=max(rest["scale_of_window"]), amides=data["amides"],
                  backend=data["backend"], notes=data.get("notes"), seed=schedule["seed"])
    if arm == "p2_pair20":
        record["pair_decisions"] = pair_decisions(schedule["provenance"]["iterations"])
    return record, data["quality"]


def control(target):
    return SOURCE / target / "w12" / "r0"


def sources():
    """Read, never regenerate, all 22 r0 legs. Check origin and the stored estimates against the samples."""
    origin = read(SOURCE / "origin.json")
    if (origin["commit"], origin["image"]) != (COMMIT, IMAGE):
        raise ValueError("wrong w12 provenance")
    files = [SOURCE / "origin.json", *Path(__file__).resolve().parent.glob("*.py")]
    for target, basic in PILOT.items():
        directory = control(target).resolve()
        cfg = config(target, "w12", directory)
        resolved = directory / "resolved_config.yaml"
        if yaml.safe_load(resolved.read_text()) != cfg.model_dump(mode="json"):
            raise ValueError(f"{directory}: wrong control settings")
        names = [*basic, *(P2_EXTRA if target == "tyk2" else ())]
        records = read(directory / "verified.json")
        if set(records) != set(names):
            raise ValueError(f"{target}: missing or unexpected controls")
        files.extend([resolved, directory / "verified.json", cfg.system.protein, cfg.system.ligands])
        for name in names:
            unit = directory / "edges" / name
            expected = SOURCE / "systems" / target / "am1bcc" / name / "hashes.json"
            if hashes(unit / "prep") != read(expected):
                raise ValueError(f"{name}: w12 preparation differs")
            files.append(expected)
            legs = {leg: leg_result(unit, name, cfg, "w12", leg)[0] for leg in ("complex", "solvent")}
            pair = edge_result(unit, *name.split("~"), repeats=1)
            saved = records[name]
            if (saved["legs"] != json.loads(json.dumps(legs)) or pair.get("ddg") is None
                    or any(pair[k] != saved[k] for k in ("edge", "ddg", "se", "few_samples", "not_reliable"))):
                raise ValueError(f"{name}: stale control")
    return {str(f): digest(f) for f in files}


def prepare(root, job):
    target, arm, name = job
    if job not in JOBS:
        raise ValueError(f"unplanned leg {job}")
    directory = root / target / arm / "r0"
    cfg = config(target, arm, directory)
    unit = directory / "edges" / name
    source = control(target) / "edges" / name / "prep"
    expected = read(SOURCE / "systems" / target / "am1bcc" / name / "hashes.json")
    if hashes(source) != expected:
        raise ValueError(f"{source}: changed control preparation")
    directory.mkdir(parents=True, exist_ok=True)
    keep(directory / "planned.yaml", yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False))
    copy_prep(source, unit / "prep", expected)
    ligands = {lig.name: lig for lig in ligands_of(cfg)}
    a, b = (ligands[k] for k in name.split("~"))
    if prepared_edge(cfg, a, b, unit, cfg.solvation.box_shape) is None:
        raise ValueError("missing prepared systems")
    return directory, cfg


def verify(directory, name, cfg, arm):
    unit = directory / "edges" / name
    repeat = unit / "repeat_0"
    if (any(k.name != name for k in (directory / "edges").iterdir())
            or any(k != repeat for k in unit.glob("repeat_*")) or (repeat / "solvent").exists()):
        raise ValueError(f"{unit}: unplanned edge, repeat or solvent leg")
    resolved = directory / "resolved_config.yaml"
    if resolved.exists() and yaml.safe_load(resolved.read_text()) != cfg.model_dump(mode="json"):
        raise ValueError(f"{unit}: changed resolved settings")
    if not (repeat / "complex" / "result.json").exists():
        if (directory / "verified.json").exists():
            raise ValueError(f"{unit}: verified result lost")
        return None
    if not resolved.exists():
        raise ValueError(f"{unit}: missing resolved settings")
    result, quality = leg_result(unit, name, cfg, arm, "complex")
    return {name: dict(edge=name, legs={"complex": result},
                       not_reliable=[] if quality["overlap"]["ok"] else ["complex"],
                       few_samples=["complex"] if quality["samples"].get("ok") is False else [])}


def batch(job, directory, cfg):
    _, arm, name = job
    done = verify(directory, name, cfg, arm)
    if done is None:
        subprocess.run(["cufep", "rbfe", "run", str(directory / "planned.yaml"),
                        "--edge", name, "--leg", "complex"], check=True)
        done = verify(directory, name, cfg, arm)
    if done is None:
        raise ValueError(f"{directory}: complex result missing")
    keep(directory / "verified.json", json.dumps(done, allow_nan=False, sort_keys=True))


def execute(root, origin, run):
    if not (root / "origin.json").exists() and any(p.name != ".cufep.lock" for p in root.iterdir()):
        raise ValueError(f"{root}: missing pilot origin")
    keep(root / "origin.json", json.dumps(origin, sort_keys=True))
    planned = [(job, *prepare(root, job)) for job in JOBS]
    for job, directory, cfg in planned:
        verify(directory, job[2], cfg, job[1])
        print(*job, "complex only", flush=True)
    if not run:
        return
    for index, (job, directory, cfg) in enumerate(planned):
        target, arm, name = job
        state = dict(validated_legs=index, target=target, arm=arm, edge=name, phase="running")
        publish_text(root / "state.json", json.dumps(state))
        print("Checking or starting", *job, flush=True)
        try:
            batch(job, directory, cfg)
        except Exception as exc:
            state.update(phase="stopped", error=str(exc))
            publish_text(root / "state.json", json.dumps(state))
            raise
    publish_text(root / "state.json", json.dumps(dict(phase="review", validated_legs=len(JOBS))))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("runner_commit")
    parser.add_argument("image")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.runner_commit) or args.image != IMAGE:
        parser.error("expected full runner commit and the frozen 8ae10a274fb8 image ID")
    root = ROOT.resolve()
    jobs = [dict(target=t, arm=arm, edge=name, leg="complex", repeat=0, settings=settings(t, arm))
            for t, arm, name in JOBS]
    origin = dict(commit=COMMIT, image=IMAGE, runner_commit=args.runner_commit, jobs=jobs, sha256=sources())
    root.mkdir(parents=True, exist_ok=True)
    with lock_output_directory(root):
        execute(root, origin, args.run)


if __name__ == "__main__":
    main()
