"""Full-length RBFE contrasts on the four edges of the previous window pilot."""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from rbfe_grand_prepare import ROOT, digests
from rbfe_grand_study import Arm, pin, read

from cufep.benchmarks import configs
from cufep.benchmarks.relative import experiment
from cufep.rbfe.config import load_rbfe_config
from cufep.rbfe.run import finished_leg_result, run_rbfe
from cufep.run import lock_output_directory

HISTORY = ROOT / "history" / "3c78d37f317e"
PILOT = ROOT / "pilot"
EDGES = {"tyk2": ["ejm_55~ejm_54", "ejm_31~ejm_48"], "a2a": ["4o~4e", "4a~4o"]}
ARMS = {"bar": Arm(placement="bar"), "boundary": Arm(boundary=True), "gcncmc": Arm("gcncmc"),
        "npt": Arm("npt"), "swap": Arm("swap"), "live": Arm("npt", correction="hamiltonian")}
COMPLEX_ONLY = {"swap", "gcncmc"}


def protocol(arm):
    # Inherit the full benchmark durations, including membrane and window preparation.
    settings = ARMS[arm].settings("screen")
    settings["sampling"].update(record_lrc=arm == "npt", trajectory_interval_ps=100 if arm == "swap" else None)
    return settings


def check_durations(cfg):
    for leg in ("complex", "solvent"):
        if (cfg.sampling.equilibration(leg) != 1 or cfg.sampling.production(leg) != 5
                or cfg.sampling.time_per_iteration_ps != 2.5):
            raise ValueError("the pilot requires the full 1 ns equilibration and 5 ns production per window")


def reference(target):
    src = HISTORY / target
    cfg = load_rbfe_config(src / "resolved_config.yaml")
    check_durations(cfg)
    record = read(src / "summary.json")
    edges = {e["edge"] for e in record["edges"] if "ddg" in e}
    if (record["experiment_kcal_mol"] != experiment(target) or set(EDGES[target]) - edges
            or cfg.sampling.seed != 20261118 or cfg.sampling.repeats != 1 or not cfg.sampling.gcmc.enabled
            or cfg.sampling.gcmc.ncmc or cfg.sampling.rest2.boundary_torsions or cfg.sampling.gamd.enabled
            or cfg.lambda_schedule.mode != "adaptive" or cfg.lambda_schedule.adaptive.initial_windows != 12
            or cfg.analysis.lrc != "none" or cfg.alchemy.ligand_lj_lrc):
        raise ValueError(f"{src}: expected the complete w12 reference")
    for name in EDGES[target]:
        for leg in ("complex", "solvent"):
            old = finished_leg_result(src / "edges" / name / "repeat_0" / leg)
            if not old or old["n_iterations_stored"] != 2400 or old["lrc_method"] != "none":
                raise ValueError(f"{src}: incomplete control for {name} {leg}")
    return cfg


def stage_inputs(target, arm, out):
    source = HISTORY / target
    hashes = {}
    for name in EDGES[target]:
        old = source / "edges" / name
        new = out / "edges" / name
        new.mkdir(parents=True, exist_ok=True)
        prep = new / "prep"
        if not prep.exists():
            with TemporaryDirectory(dir=new) as tmp:
                shutil.copytree(old / "prep", Path(tmp) / "prep").rename(prep)
        hashes[name] = digests(old / "prep")
        if digests(prep) != hashes[name]:
            raise ValueError(f"{new}: inputs differ from the historical control")
        for leg in ("complex", "solvent"):
            part = Path("repeat_0") / leg
            for filename in ("result.json", "hrex/manifest.json"):
                hashes[name][f"{leg}/{filename}"] = hashlib.sha256((old / part / filename).read_bytes()).hexdigest()
            if arm not in ("bar", "boundary", "gcncmc") or (arm in COMPLEX_ONLY and leg == "solvent"):
                continue
            eq = new / part / "equil.npz"
            eq.parent.mkdir(parents=True, exist_ok=True)
            original = old / part / "equil.npz"
            if not eq.exists():
                with TemporaryDirectory(dir=eq.parent) as tmp:
                    shutil.copyfile(original, Path(tmp) / eq.name).rename(eq)
            if eq.read_bytes() != original.read_bytes():
                raise ValueError(f"{eq}: equilibration differs from the reference")
    pin(out / "historical_inputs.json", hashes)


def run(target, arm, devices):
    original = reference(target)
    out = PILOT / target / arm
    settings = protocol(arm)
    settings["network"] = {"edges": [list(e) for e in original.network.edges]}
    if not (configs.config_dir(out) / configs.INDEX).exists():
        configs.write_files(target, "rbfe", "full", out, settings=settings)
    with lock_output_directory(out):
        index = configs.read_index(out)
        cfg, _, errors = configs.load_files(out, index)
        check_durations(cfg)
        if errors or index["settings"] != settings or index["benchmark"] != target:
            raise ValueError(f"{out}: changed pilot settings")
        stage_inputs(target, arm, out)
    if arm in COMPLEX_ONLY:
        # Water moves affect only the complex. Pair with the matching existing
        # solvent estimate at report time, without dispatching another solvent job.
        cfg.resources.gpus = devices
        summary = run_rbfe(cfg, only_edges=EDGES[target], only_legs=["complex"], experiment=experiment(target))
        failed = summary["failed_in_this_run"]
    else:
        _, failed, _ = configs.run_benchmark(target, "rbfe", "full", out, settings=settings, only=EDGES[target],
                                              parallel_edges=True, runtime_gpus=devices)
    if failed:
        raise RuntimeError(f"{target} {arm}: {failed}")
    for name in EDGES[target]:
        for leg in (["complex"] if arm in COMPLEX_ONLY else ["complex", "solvent"]):
            result = finished_leg_result(out / "edges" / name / "repeat_0" / leg)
            if not result or result["n_iterations_stored"] != 2400:
                raise RuntimeError(f"{target} {name} {arm} {leg} incomplete")
    print(f"Pilot finished {target} {arm}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=EDGES)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--gpus", required=True)
    args = parser.parse_args()
    run(args.target, args.arm, [int(i) for i in args.gpus.split(",")])
