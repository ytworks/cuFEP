"""Phase 1 pilot only (#45). Print the queue by default. Use a frozen image for --run.

    IMAGE=cufep:<sha> spikes/run_frozen.sh python spikes/rbfe_accuracy.py <sha> <image-id> --run

Each repeat is a full benchmark configuration restricted by --edge, never the smoke tier.
Keep only preparation in common. The run directories do not share equilibration or samples.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml
from gamd_pilot import keep
from gamd_report import reference
from rbfe_charges import METHODS, charges_for
from rbfe_pilot_report import write_report
from rbfe_spacing import P2_ARMS, P2_EXTRA, observed_moves, spacing_record
from rbfe_weighting import PILOT, compare
from rbfe_window_report import write_csv
from rbfe_windows import ROOT as HISTORY
from rbfe_windows import edges

from cufep.benchmarks.configs import (
    INDEX,
    SET_FILE,
    compound_configurations,
    config_dir,
    merged,
    read_index,
    set_configuration,
    write_files,
)
from cufep.benchmarks.runner import data_root, load_registry
from cufep.files import publish_text
from cufep.rbfe.amides import amide_columns
from cufep.rbfe.charges import charge_inputs
from cufep.rbfe.config import RbfeConfig
from cufep.rbfe.leg import edge_ligands, hybrid_settings
from cufep.rbfe.prep import prepare_edge, prepared_edge
from cufep.rbfe.run import edge_result, ligands_of
from cufep.run import lock_output_directory, prepare_protein_and_settings
from cufep.sampling.storage import stored_conditions
from cufep.workflow import analysis_record, leg_seed, record_digest, units_not_run

BASE = Path("runs/rbfe_accuracy")
GPUS = list(range(8))
CHARGES = {"p3_nagl": "am1bcc-nagl", "p3_multi": "am1bcc-multiconformer"}
P1 = {f"p1_{profile}{int(scale * 10)}": (profile, scale) for profile, peaks in
      (("linear", (1.5, 2.0, 2.5, 3.0)), ("geometric", (2.5, 3.0))) for scale in peaks}
ARMS = ["w12", *CHARGES, *P1, *P2_ARMS]
CONTRASTS = {
    "p3_multi": ["p3_nagl"],
    "p1_linear20": ["p1_linear15"], "p1_linear25": ["p1_linear15"], "p1_linear30": ["p1_linear15"],
    "p1_geometric25": ["p1_linear25"], "p1_geometric30": ["p1_linear30"],
    "p2_length12": ["p2_fixed12"],
    "p2_pair20_1ps": ["p2_pair20", "p2_1ps"], "p2_pair25_1ps": ["p2_pair25", "p2_1ps"],
}


def selection(target, arm):
    names = PILOT[target]
    if target == "tyk2" and (arm == "w12" or arm in P2_ARMS):
        names += P2_EXTRA
    return names


def settings(target, arm, r):
    if arm not in ARMS or r not in range(3):
        raise ValueError((arm, r))
    base = {"network": {"edges": [name.split("~") for name in edges(target)]}, "resources": {"gpus": GPUS},
            "sampling": {"repeats": 1, "seed": 20261118 + 7919 * r, "production_ns": 5.0, "record_amides": True,
                         "rest2": {"scale": 1.5, "region": "perturbed"}, "gamd": {"enabled": False}},
            "lambda_schedule": {"adaptive": {"initial_windows": 12}}}
    if arm in P1:
        profile, scale = P1[arm]
        rest = base["sampling"]["rest2"]
        rest.update(scale=scale, normalize_improper_order=True)
        if profile == "geometric":
            rest["ladder"] = profile
    if arm in CHARGES:
        base["forcefield"] = {"ligand_charges": CHARGES[arm]}
        if arm == "p3_multi":
            file = BASE / "charges" / target / "multiconformer.json"
            base["forcefield"]["multiconformer_file"] = str(file.resolve())
    return merged(base, P2_ARMS.get(arm, {}))


def queue():
    for arm in ARMS:
        for r in range(3):
            for target in PILOT:
                yield target, arm, r, selection(target, arm)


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


def check_mapping(info, previous):
    if (any(info[k] != previous[k] for k in ("ligand_a", "ligand_b", "mapping_kartograf"))
            or any(info["legs"][leg]["mapping"] != previous["legs"][leg]["mapping"]
                   for leg in ("complex", "solvent"))
            or any(info["made_from"][k] != previous["made_from"][k]
                   for k in ("protein_sha256", "ligand_a", "ligand_b", "mapping", "membrane"))):
        raise ValueError("mapping or input differs from #43")


def system_record(folder, label, expected):
    import openmm as mm
    import openmm.unit as unit

    system = mm.XmlSerializer.deserialize((folder / f"{label}_system.xml").read_text())
    force, = [f for f in system.getForces() if isinstance(f, mm.NonbondedForce)]
    with np.load(folder / f"{label}.npz") as arrays:
        box = arrays["box"].tolist()
        q = [force.getParticleParameters(int(i))[0].value_in_unit(unit.elementary_charge) for i in arrays["ligand"]]
    if not np.allclose(q, expected, rtol=0, atol=1e-12):
        raise ValueError(f"{label}: prepared System charges differ from the input")
    top = read(folder / f"{label}_topology.json")
    residues = [r["name"] for chain in top["chains"] for r in chain["residues"]]
    membrane = read(folder / "prep.json")["legs"][label.split("_")[0]]["membrane_info"]
    lipids = membrane["lipids_upper"] + membrane["lipids_lower"] if membrane else 0
    return dict(box_nm=box, waters=residues.count("HOH"), lipids=lipids,
                max_abs_charge_difference=float(np.max(np.abs(np.subtract(q, expected)))))


def prepare(root, target, names, directory, cfg):
    """Share even membrane coordinates. The cache key only groups candidates.
    prepared_edge checks the full made_from before reuse, hashes check all actual files.
    """
    method = cfg.forcefield.ligand_charges
    pool = root / "systems" / target / method
    cache = pool / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    ligands = {l.name: l for l in ligands_of(cfg)}
    protein = None
    cfg = cfg.model_copy(deep=True)
    cfg.output.dir = pool
    shape = "cube" if target == "a2a" else "dodecahedron"
    cfg.solvation.box_shape = shape
    systems = []
    for name in names:
        a, b = (ligands[k] for k in name.split("~"))
        for ligand in (a, b):
            if method != CHARGES["p3_multi"]:
                file = f"charges_{method}_{ligand.digest()}.json"
                keep(cache / file, (BASE / "charges" / target / "cache" / file).read_text())
        edge = pool / name
        info = prepared_edge(cfg, a, b, edge, shape)
        if info is None:
            if (edge / "hashes.json").exists():
                raise ValueError(f"{name}: preparation lost")
            if protein is None:
                cfg, _, protein = prepare_protein_and_settings(cfg, cfg.system.protein)
            info = prepare_edge(cfg, a, b, protein, edge, shape)
        previous = HISTORY / "rbfe" / target / "w12" / "edges" / name / "prep" / "prep.json"
        check_mapping(info, read(previous))
        files = hashes(edge / "prep")
        keep(edge / "hashes.json", json.dumps(files, sort_keys=True))
        records = {}
        for label, ligand in (("a", a), ("b", b)):
            mol = type(ligand.offmol).from_json((edge / "prep" / f"ligand_{label}.json").read_text())
            q = charges_for(ligand, target, method)
            if not np.array_equal(mol.partial_charges.m_as("elementary_charge"), q):
                raise ValueError(f"{name}: {label} differs from the charge diagnostic")
            if not (edge / "systems.json").exists():
                for leg in ("complex", "solvent"):
                    key = f"{leg}_{label}"
                    records[key] = system_record(edge / "prep", key, q)
        if records:
            publish_text(edge / "systems.json", json.dumps(records, indent=2))
        for label, record in read(edge / "systems.json").items():
            leg, end = label.split("_")
            systems.append(dict(edge=name, method=method, leg=leg, end=end, **record))
        copy_prep(edge / "prep", directory / "edges" / name / "prep", files)
    write_csv(directory / "systems.csv", "edge method leg end box_nm waters lipids max_abs_charge_difference", systems)


def check_files(directory, target, overrides):
    data = set_configuration(target, "rbfe", "full", directory, overrides)
    data, configs, _ = compound_configurations("rbfe", data)
    folder = config_dir(directory)
    if not (folder / INDEX).exists():
        if (directory / "edges").exists():
            raise ValueError(f"missing settings for {directory}")
        write_files(target, "rbfe", "full", directory, settings=overrides)
    index = read_index(directory)
    if (index["settings"] != overrides or index["set"] != SET_FILE
            or index["compounds"] != [{"name": k, "file": f"{k}.yaml"} for k, c in configs]):
        raise ValueError(f"{directory}: unexpected index")
    for file, wanted in [(SET_FILE, data), *((f"{k}.yaml", c) for k, c in configs)]:
        if yaml.safe_load((folder / file).read_text()) != wanted:
            raise ValueError(f"{directory}: changed {file}")
    cfg = RbfeConfig.model_validate(data)
    cfg.solvation.box_shape = "cube" if target == "a2a" else "dodecahedron"
    resolved = directory / "resolved_config.yaml"
    if (directory / "summary.json").exists() and not resolved.is_file():
        raise ValueError(f"{directory}: missing resolved settings")
    if resolved.exists() and yaml.safe_load(resolved.read_text()) != cfg.model_dump(mode="json"):
        raise ValueError(f"{directory}: changed resolved settings")
    return cfg


def validate(unit, name, cfg, arm, row):
    result = edge_result(unit, *name.split("~"), repeats=1)
    if (row["edge"] != name or result.get("ddg") is None or result.get("failed_legs")
            or not math.isfinite(result["ddg"]) or not 0 < result["se"] < math.inf
            or any(row.get(k) != result.get(k) for k in
                   ("ligand_a", "ligand_b", "ddg", "se", "repeats", "conditions", "not_reliable", "few_samples"))):
        raise ValueError(f"{name}: stale or incomplete summary")
    prep = read(unit / "prep" / "prep.json")
    records = {}
    for leg in ("complex", "solvent"):
        folder = unit / "repeat_0" / leg
        schedule = yaml.safe_load((folder / "schedule.yaml").read_text())
        data = read(folder / "result.json")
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
        records[leg] = dict(spacing=spacing, rest2=rest, peak=max(rest["scale_of_window"]), amides=data["amides"],
                            backend=data["backend"], notes=data.get("notes"), seed=schedule["seed"])
    return dict(edge=name, ddg=result["ddg"], se=result["se"], legs=records,
                not_reliable=row["not_reliable"], few_samples=row["few_samples"])


def batch(root, target, arm, r, names):
    directory = root / target / arm / f"r{r}"
    overrides = settings(target, arm, r)
    cfg = check_files(directory, target, overrides)
    # Release any CUDA context used in membrane preparation before starting the scheduler.
    with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as worker:
        worker.submit(prepare, root, target, names, directory, cfg).result()
    summary = directory / "summary.json"

    def completed():
        if not summary.exists():
            return {}
        saved = read(summary)
        stopped = units_not_run(directory, saved)
        rows = {e["edge"]: e for e in saved["edges"]}
        if len(rows) != len(saved["edges"]) or set(rows) != set(edges(target)):
            raise ValueError(f"{directory}: wrong directed network")
        return {k: validate(directory / "edges" / k, k, cfg, arm, rows[k])
                for k in names if k not in stopped and rows[k].get("ddg") is not None}

    done = completed()
    if set(done) != set(names):
        command = ["cufep", "benchmark", "run", target, "--tier", "full", "--protocol", "rbfe",
                   "--output", str(directory)]
        for name in names:
            if name not in done:
                command.extend(["--edge", name])
        subprocess.run(command, check=True)
        check_files(directory, target, overrides)
        done = completed()
    if set(done) != set(names):
        raise ValueError(f"{directory}: incomplete batch")
    publish_text(directory / "verified.json", json.dumps(done, allow_nan=False))
    return done


def summarize(root, target, arm, control="w12"):
    """Independent repeats, paired edges. No network estimates from the selected edges."""
    truth = reference("rbfe", target, "full")
    names = selection(target, arm)
    runs = {k: [read(root / target / k / f"r{r}" / "verified.json") for r in range(3)]
            for k in dict.fromkeys((control, arm))}
    rows, flagged = [], set()
    for name in names:
        means, variances = {}, []
        for k, repeats in runs.items():
            records = [rep[name] for rep in repeats]
            if any(row["not_reliable"] or row["few_samples"] for row in records):
                flagged.add(name)
            values = [row["ddg"] for row in records]
            sd = float(np.std(values, ddof=1))
            mean = float(np.mean(values))
            means[k] = mean
            variances.append(sd**2 / len(values))
            rows.append(dict(edge=name, arm=k, experiment=truth[name], ddg=values, se=[row["se"] for row in records],
                             mean=mean, error=mean - truth[name], sd=sd, r0_minus_mean=values[0] - mean))
        if arm != control:
            rows[-1].update(change=means[arm] - means[control], change_se=math.sqrt(sum(variances)))

    def scores(ids):
        if not ids:
            return None
        pred = {k: [row["mean"] for row in rows if row["arm"] == k and row["edge"] in ids] for k in runs}
        return compare(pred, [truth[name] for name in ids], centre=False)

    out = root / target / arm
    report = dict(rows=rows, flagged=sorted(flagged), main=scores(names),
                  without_flags=scores([name for name in names if name not in flagged]))
    prefix = "pilot" if control == "w12" else f"against_{control}"
    publish_text(out / f"{prefix}.json", json.dumps(report, indent=2, allow_nan=False))
    write_csv(out / f"{prefix}.csv", "edge arm experiment ddg se mean error sd r0_minus_mean change change_se", rows)
    return report


def inputs(root):
    files = list(Path(__file__).resolve().parent.glob("*.py"))
    for target in PILOT:
        data = set_configuration(target, "rbfe", "full", root, settings(target, "p3_multi", 0))
        cfg = RbfeConfig.model_validate(data)
        ligands = ligands_of(cfg)
        files.extend([cfg.system.ligands, cfg.system.protein, data_root() / load_registry()[target]["reference"],
                      cfg.forcefield.multiconformer_file])
        _, bundle = charge_inputs(cfg.forcefield, ligands)
        for ligand in ligands:
            files.append(BASE / "charges" / target / f"{ligand.name}.json")
            for method in METHODS:
                q = charges_for(ligand, target, method)
                if method == CHARGES["p3_multi"]:
                    if not np.array_equal(bundle[ligand.name], q):
                        raise ValueError(f"{target} {ligand.name}: inconsistent conformer averages")
                else:
                    files.append(BASE / "charges" / target / "cache" / f"charges_{method}_{ligand.digest()}.json")
        for name in selection(target, "w12"):
            files.append(HISTORY / "rbfe" / target / "w12" / "edges" / name / "prep" / "prep.json")
    return {str(file): digest(file) for file in files}


def execute(root, origin):
    if not (root / "origin.json").exists() and any(p.name != ".cufep.lock" for p in root.iterdir()):
        raise ValueError(f"{root}: missing pilot origin")
    keep(root / "origin.json", json.dumps(origin, sort_keys=True))
    for index, job in enumerate(origin["jobs"]):
        target, arm, r, names = (job[k] for k in ("target", "arm", "repeat", "names"))
        state = dict(validated_batches=index, target=target, arm=arm, repeat=r, phase="running")
        publish_text(root / "state.json", json.dumps(state))
        print(f"Starting {target} {arm} r{r}: {', '.join(names)}", flush=True)
        try:
            batch(root, target, arm, r, names)
            if r == 2:
                summarize(root, target, arm)
                for control in CONTRASTS.get(arm, []):
                    summarize(root, target, arm, control)
                write_report(root, target, arm)
        except Exception as exc:
            state.update(phase="stopped", error=str(exc))
            publish_text(root / "state.json", json.dumps(state))
            raise
        print(f"Validated {target} {arm} r{r}", flush=True)
    publish_text(root / "state.json", json.dumps(dict(phase="review", validated_batches=len(origin["jobs"]))))
    print("Pilot complete. Stop for review.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("commit")
    parser.add_argument("image")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{40}", args.commit) or not re.fullmatch("sha256:[0-9a-f]{64}", args.image):
        parser.error("provide full commit and image digests")
    root = (BASE / args.commit[:12]).resolve()
    jobs = list(queue())
    plan = [dict(target=t, arm=a, repeat=r, names=names, settings=settings(t, a, r)) for t, a, r, names in jobs]
    for item in plan:
        t, a, r = item["target"], item["arm"], item["repeat"]
        set_configuration(t, "rbfe", "full", root / t / a / f"r{r}", item["settings"])
    print(f"Pilot: {len(plan)} batches, {sum(len(item['names']) for item in plan)} edge calculations", flush=True)
    if not args.run:
        return
    root.mkdir(parents=True, exist_ok=True)
    with lock_output_directory(root):
        execute(root, dict(commit=args.commit, image=args.image, jobs=plan, sha256=inputs(root)))


if __name__ == "__main__":
    main()
