"""Queue only combined REST2 + GaMD calculations. No output or simulation without --run.

Extract the reference with git archive d2fe912 src/cufep into runs/main-d2fe912.
Use python spikes/rest2_gamd_jobs.py --main-source runs/main-d2fe912 --id NAME
in the image. For production pass --image sha256:... --run --phase pilot, then remaining
under the same ID. The first entry of each set is counted exactly once.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import yaml

import cufep
from cufep.benchmarks.configs import set_configuration
from cufep.benchmarks.runner import data_root, load_registry, read_reference
from cufep.config.auto import resolve
from cufep.config.schema import Config, makes_water_moves
from cufep.files import publish_new
from cufep.rbfe.config import RbfeConfig

MAIN = "d2fe912b2a01f69135640e07753b3e1c7ebd88b8"
SOURCE = "836ed041d8edc26a7d7312f0a53dc14470ca2ec1"  # git rev-parse d2fe912:src/cufep
# Inputs, including the directed map only. No historical predictions or trajectories are read.
INPUTS = {
    "examples": "c56585254e0a489fce780dede0bbdd5dd5425734",
    "benchmarks/tyk2": "4773407d20c33117d9e6ec6880eddb590dab295b",
    "benchmarks/a2a": "73915b9f8e88dbdc0fe69c845681a195ecaa03e8",
    "benchmarks/results/tyk2_rbfe/network.json": "4c7ddacb852dd0a76ecb4fbdf1dad0fc262ae825",
    "benchmarks/results/a2a_rbfe/network.json": "71b5785031324529f1437947ceb79155b6c61573",
}
MODELS = {"rbfe": RbfeConfig, "abfe": Config}
CASES = [f"{p}/{t}" for p in MODELS for t in ("tyk2", "a2a")]


def git_id(path):
    """Verify a plain exported Git tree even in the runtime image, which has no Git CLI."""
    if path.is_symlink():
        raise ValueError(f"{path} is a link")
    if path.is_dir():
        entries = sorted(path.iterdir(), key=lambda f: f.name + ("/" if f.is_dir() else ""))
        kind = "tree"
        data = b"".join((b"40000 " if f.is_dir() else b"100644 ") + f.name.encode() + b"\0"
                        + bytes.fromhex(git_id(f)) for f in entries)
    else:
        kind, data = "blob", path.read_bytes()
    return hashlib.sha1(f"{kind} {len(data)}\0".encode() + data).hexdigest()


def check_inputs():
    for path, expected in INPUTS.items():
        if git_id(data_root() / path) != expected:
            raise ValueError(f"{path} differs from {MAIN}")


def snapshot(root, combined=False):
    """Only resolve settings and read the set definitions. No protein, System, MD or jobs."""
    settings = {"sampling": {"gamd": {"enabled": True}}} if combined else {}
    cases = {}
    for case in CASES:
        protocol, target = case.split("/")
        output = root / case
        entry = load_registry()[target]
        reference = read_reference(target)
        names = list(reference)
        standard = set_configuration(target, protocol, "full", output, settings)
        if protocol == "rbfe":
            network = data_root() / f"benchmarks/results/{target}_rbfe/network.json"
            mapping = json.loads(network.read_text())
            same(names, mapping["ligands"], f"{case}.ligands")
            same({k: v["exp"] for k, v in reference.items()}, mapping["experiment_kcal_mol"], f"{case}.experiment")
            edges = mapping["edges"]
            if {name for edge in edges for name in edge} != set(names):
                raise ValueError(f"{case}: the network and reference differ")
            names = ["~".join(edge) for edge in edges]
            cfg = RbfeConfig.model_validate({**standard, "network": {**standard["network"], "edges": edges}})
        else:
            # The standard benchmark inherits 5 ns. Take only its inputs and the explicit
            # membrane choice for an ordinary ABFE run, leaving the production length unset.
            cfg = Config(system={"protein": data_root() / entry["protein"], "ligand": data_root() / entry["ligands"]},
                         membrane={"enabled": target == "a2a"}, output={"dir": output}, **settings)
        cases[case] = dict(names=names, benchmark=standard, requested=cfg.model_dump(mode="json"),
                           resolved=resolve(cfg)[0].model_dump(mode="json"))
    return cases


def main_snapshot(source, root):
    """Import only the archived package for M, in a fresh interpreter on the same devices."""
    source = (source / "src").resolve()
    if git_id(source / "cufep") != SOURCE:
        raise ValueError(f"--main-source must contain src/cufep from {MAIN}")
    code = """
import json, sys
from pathlib import Path
sys.path[:0] = sys.argv[1:3]
import cufep
if Path(cufep.__file__).resolve().parent != Path(sys.argv[1]) / 'cufep':
    raise RuntimeError('wrong main source')
from rest2_gamd_jobs import snapshot
print(json.dumps(snapshot(Path(sys.argv[3])), allow_nan=False))
"""
    return json.loads(subprocess.check_output([sys.executable, "-IB", "-c", code, str(source),
                                               str(Path(__file__).resolve().parent), str(root)]))


def same(expected, actual, where):
    """Require exactly the same JSON including types, absent vs null and list order."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        if expected.keys() != actual.keys():
            raise ValueError(f"{where}: different keys {sorted(expected.keys() ^ actual.keys())}")
        for name, value in expected.items():
            same(value, actual[name], f"{where}.{name}")
    elif isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            raise ValueError(f"{where}: expected {len(expected)} entries, got {len(actual)}")
        for i, (first, second) in enumerate(zip(expected, actual)):
            same(first, second, f"{where}[{i}]")
    elif json.dumps(expected, allow_nan=False) != json.dumps(actual, allow_nan=False):
        raise ValueError(f"{where}: expected {expected!r}, got {actual!r}")


def audit(reference, ordinary, combined):
    same(reference, ordinary, "main vs ordinary")
    expected = copy.deepcopy(reference)
    for case in CASES:
        for stage in ("benchmark", "requested", "resolved"):
            gamd = expected[case][stage]["sampling"]["gamd"]
            same(False, gamd["enabled"], f"{case}.{stage}.sampling.gamd.enabled")
            gamd["enabled"] = True
    same(expected, combined, "main + sampling.gamd.enabled vs combined")


def jobs(case, record, phase):
    """The sole allowlist for the dry queue and for the real scheduler payload."""
    protocol, target = case.split("/")
    cfg = MODELS[protocol].model_validate(record["resolved"])
    names = record["names"]
    relative = protocol == "rbfe"
    expected = ({"tyk2": 22, "a2a": 21} if relative else {"tyk2": 16, "a2a": 17})[target]
    if len(names) != expected or len(set(names)) != expected:
        raise ValueError(f"{case}: duplicate or incomplete set")
    if relative:
        same(names, ["~".join(e) for e in cfg.network.edges], f"{case}.edges")
    sampling = cfg.sampling
    if (not sampling.gamd.enabled or sampling.rest2.scale != 1.5 or sampling.repeats != (1 if relative else 3)
            or sampling.relocation_mc.enabled or cfg.lambda_schedule.mode != "adaptive"):
        raise ValueError(f"{case}: only combined calculations at the defaults are allowed")
    selected = {"pilot": names[:1], "remaining": names[1:], "full": names}[phase]
    rows = []
    for name in selected:
        for repeat in range(sampling.repeats):
            for leg in ("complex", "solvent"):
                gcmc = makes_water_moves(cfg, leg)
                if gcmc != (relative and leg == "complex") or sampling.production(leg) != (5 if relative else 10):
                    raise ValueError(f"{case}/{name}/{leg}: wrong GCMC or production")
                rows.append(dict(name=name, repeat=repeat, leg=leg, gcmc=gcmc, production_ns=sampling.production(leg),
                                 rest2_scale=sampling.rest2.scale, gamd=sampling.gamd.enabled))
    return rows


def guard(case, record, rows, batch, gpus, factor, out_dir):
    """Last check before calling execute_jobs, including the actual per-leg config dictionary."""
    from cufep.rbfe.leg import EdgeLegJob
    from cufep.workflow import LegJob

    cfg = record["resolved"]
    output = Path(cfg["output"]["dir"])
    same(str(output), str(out_dir), f"{case}.output")
    same(cfg["resources"]["gpus"] or [None], gpus, f"{case}.gpus")
    same(cfg["resources"]["oversubscription_factor"], factor, f"{case}.oversubscription")
    relative = case.startswith("rbfe/")
    actual = []
    for job in batch:
        if type(job) is not (EdgeLegJob if relative else LegJob) or job.reschedule or job.set_aside is not None:
            raise ValueError(f"{case}: unexpected job or reschedule")
        same(cfg, job.config, f"{case}/{job.tag}")
        directory = output / "edges" / job.name if relative else output / job.name
        same(str(directory), str(job.unit_dir), f"{case}/{job.tag}.unit_dir")
        model = MODELS[case.split("/")[0]].model_validate(job.config)
        actual.append(dict(name=job.name, repeat=job.repeat, leg=job.leg, gcmc=makes_water_moves(model, job.leg),
                           production_ns=job.production_ns, rest2_scale=model.sampling.rest2.scale,
                           gamd=model.sampling.gamd.enabled))
    same(sorted(rows, key=str), sorted(actual, key=str), f"{case}.queue")


def dispatch(case, record, rows):
    from cufep import run
    from cufep.rbfe.run import run_rbfe

    protocol, target = case.split("/")
    cfg = MODELS[protocol].model_validate(copy.deepcopy(record["requested"]))
    names = list(dict.fromkeys(r["name"] for r in rows))
    execute = run.execute_jobs
    called = False

    def checked(batch, gpus, factor, log, out_dir):
        nonlocal called
        if called:
            raise ValueError(f"{case}: duplicate submission")
        check_inputs()
        guard(case, record, rows, batch, gpus, factor, out_dir)
        called = True
        return execute(batch, gpus, factor, log, out_dir)

    with patch.object(run, "execute_jobs", checked):
        if protocol == "rbfe":
            experiment = {k: v["exp"] for k, v in read_reference(target).items()}
            summary = run_rbfe(cfg, only_edges=names, experiment=experiment)
            failed = summary.get("failed_in_this_run")
            results, field, value = summary["edges"], "edge", "ddg"
        else:
            results = run.run(cfg, only_ligands=names)
            failed = run.failed_legs(results)
            field, value = "ligand", "dg_bind"
    done = [r[field] for r in results if r[field] in names and not r.get("failed_legs")
            and [p.get("repeat") for p in r.get("repeats", [])] == list(range(cfg.sampling.repeats))
            and all(p.get(value) is not None and math.isfinite(p[value]) for p in r["repeats"])
            and r.get(value) is not None and math.isfinite(r[value])]
    if not called or failed or sorted(done) != sorted(names):
        raise ValueError(f"{case}: incomplete batch, inspect {cfg.output.dir}")


def verify_legs(out, case, record, rows):
    """Require actual published leg settings to match the queue, even after a recovery."""
    from rest2_gamd_report import leg_record

    cfg = MODELS[case.split("/")[0]].model_validate(record["resolved"])
    units = out / "edges" if case.startswith("rbfe/") else out
    return [leg_record(units / item["name"], item, cfg) for item in rows]


def pilot_cost(out, case, record, legs):
    """Private allocation estimate. Count overlapping workers on a device only once."""
    file = "timing.json" if case.startswith("rbfe/") else "timing_rerun.json"
    timing = json.loads((out / file).read_text())
    if len(legs) != 2 * record["resolved"]["sampling"]["repeats"]:
        raise ValueError("incomplete pilot")
    allocated = len(timing["gpus"]) * timing["wall_seconds"] / 3600
    count = len(record["names"])
    result = dict(pilot_gpu_hours=allocated, estimated_group_gpu_hours=allocated * count,
                  units_including_pilot=count, pilot_md_ns_per_leg=[leg["md_ns"] for leg in legs],
                  assumption="All units like the first, both legs and all repeats. Includes preparation, "
                             "adaptive placement, calibration, equilibration, production and idle allocation.")
    publish_new(out / "pilot_cost.json", json.dumps(result, indent=2, allow_nan=False))


def run_phase(root, case, record, phase, resume=False):
    out = root / case
    if out.resolve() != out or any(p.is_symlink() for p in out.rglob("*")):
        raise ValueError(f"{out}: link in output")
    for stage in ("requested", "resolved"):
        same(str(out), record[stage]["output"]["dir"], f"{case}.{stage}.output")
    rows = jobs(case, record, phase)
    queue = out / f"{phase}.json"
    done = out / f"{phase}.done"
    if resume:
        if done.exists() or (phase == "pilot" and (out / "remaining.json").exists()):
            raise ValueError(f"{out}: cannot resume a completed phase")
        same(rows, json.loads(queue.read_text()), str(queue))
        if (out / "resolved_config.yaml").exists():
            same(record["resolved"], yaml.safe_load((out / "resolved_config.yaml").read_text()), str(out))
    elif phase == "pilot":
        out.mkdir(parents=True, exist_ok=False)
    else:
        if queue.exists():
            raise ValueError(f"{out}: {phase} already started")
        same(record["resolved"], yaml.safe_load((out / "resolved_config.yaml").read_text()), str(out))
        digest = (out / "pilot.done").read_text()
        same(digest, hashlib.sha256((out / "summary.json").read_bytes()).hexdigest(), str(out / "summary.json"))
        units = out / "edges" if case.startswith("rbfe/") else out
        if any((units / row["name"]).exists() for row in rows):
            raise ValueError(f"{out}: refusing to reuse a previous calculation")
    if phase == "remaining":
        same(jobs(case, record, "pilot"), json.loads((out / "pilot.json").read_text()), str(out / "pilot.json"))
        if not (out / "pilot.done").is_file():
            raise ValueError(f"{out}: pilot incomplete")
        verify_legs(out, case, record, jobs(case, record, "pilot"))
    if not resume and not publish_new(queue, json.dumps(rows, indent=2)):
        raise ValueError(f"{out}: {phase} already started")
    dispatch(case, record, rows)
    verified = verify_legs(out, case, record, rows)
    if phase == "pilot" and not resume:
        from cufep.workflow import as_diagnostic

        as_diagnostic(lambda: pilot_cost(out, case, record, verified), "private pilot estimate")
    elif phase == "pilot":
        print(f"{case}: no allocation estimate from a partial pilot timing", file=sys.stderr)
    if not publish_new(done, hashlib.sha256((out / "summary.json").read_bytes()).hexdigest()):
        raise ValueError(f"{out}: duplicate completion")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--main-source", type=Path, required=True)
    parser.add_argument("--history", type=Path, default=Path("runs/rbfe_initial_3c78d37f317e"),
                        help="read-only copy of the w12 metadata and saved predictions")
    parser.add_argument("--id", required=True)
    parser.add_argument("--only", choices=CASES)
    parser.add_argument("--phase", choices=("pilot", "remaining", "full"), default="full")
    parser.add_argument("--image", help="frozen image ID (required with --run)")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--resume", action="store_true", help="continue one interrupted combined phase")
    args = parser.parse_args()
    if args.resume and (not args.run or not args.only or args.phase == "full"):
        parser.error("--resume needs --run, --only and an explicit pilot or remaining phase")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.id):
        parser.error("use a new alphanumeric ID")
    root = Path.cwd() / "runs" / f"rest2_gamd_{args.id}"
    if root.resolve() != root:
        parser.error("output is a link")
    check_inputs()
    reference = main_snapshot(args.main_source, root)
    ordinary, combined = snapshot(root), snapshot(root, True)
    audit(reference, ordinary, combined)
    from rest2_gamd_reference import ORIGIN, saved

    history = {case: saved(case.split("/")[1], args.history, reference[case])
               for case in CASES if case.startswith("rbfe/")}
    for case, record in history.items():
        print(f"{case} w12: {record['rmse']}, comparison holds: {record['problems']}", file=sys.stderr)
    selected = [args.only] if args.only else CASES
    queue = [dict(case=case, **row) for case in selected for row in jobs(case, combined[case], args.phase)]
    print(json.dumps(dict(main=MAIN, changes=["sampling.gamd.enabled"], legs=len(queue), jobs=queue)), flush=True)
    if not args.run:
        return
    if (not re.fullmatch("sha256:[0-9a-f]{64}", args.image or "") or data_root() != Path("/opt/cufep")
            or not Path(cufep.__file__).resolve().is_relative_to(sys.prefix)):
        parser.error("use the frozen image and pass its ID")
    for case in selected:
        resolved = combined[case]["resolved"]
        same(ORIGIN["host_gpus"], resolved["resources"]["gpus"], f"{case}.gpus")
        same("cupotential", resolved["backend"]["name"], f"{case}.backend")
    import openmm

    origin = {"main": MAIN, "image": args.image, "harness": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "inputs": INPUTS, "M": reference, "A": ordinary, "B": combined, "history": history,
              "openmm": openmm.version.short_version,
              "cupotential": Path("/licenses/cuPotential-COMMIT").read_text().strip()}
    # Read from the original 3c78d37f317e image identified by ORIGIN, before dispatch.
    same("8.6.1", origin["openmm"], "OpenMM")
    same("92c0a4f298c44a612e984cd0143cce025c6406dc", origin["cupotential"], "cuPotential")
    if not root.exists():
        if args.phase == "remaining" or args.resume:
            parser.error("no pilot for this ID")
        root.mkdir(parents=True)
        if not publish_new(root / "origin.json", json.dumps(origin, indent=2)):
            raise ValueError(f"{root}: duplicate origin")
    else:
        same(origin, json.loads((root / "origin.json").read_text()), str(root / "origin.json"))
    for phase in (("pilot", "remaining") if args.phase == "full" else [args.phase]):
        for case in selected:
            run_phase(root, case, combined[case], phase, resume=args.resume)


if __name__ == "__main__":
    main()
