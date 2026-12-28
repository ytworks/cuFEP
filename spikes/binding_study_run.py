"""Inspect or launch one complete arm inside a frozen cuFEP image after Phase 0."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml
from binding_smoke_plans import PAIRS

from cufep.benchmarks.configs import compound_configurations, load_files, read_index, set_configuration
from cufep.benchmarks.reuse import implementation_digest, samples_digest
from cufep.benchmarks.runner import load_registry
from cufep.config.schema import Config
from cufep.files import publish_text
from cufep.rbfe.config import RbfeConfig
from cufep.run import lock_output_directory
from cufep.solvent_reuse import RECEIPT, _inputs

ROOT = Path(__file__).resolve().parents[1]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_tests(reports, suite):
    """Match actual collected test IDs, allowing a two-device pass to cover a single-device skip."""
    expected = set()
    collected = subprocess.run(["python", "-m", "pytest", "--collect-only", "-q", "tests/" + suite],
                               capture_output=True, text=True, check=True, cwd=ROOT,
                               env={**os.environ, "PYTEST_ADDOPTS": ""})
    for line in collected.stdout.splitlines():
        if not line.startswith(f"tests/{suite}/") or "::" not in line:
            continue
        path, name = line.split("::", 1)
        expected.add((path[:-3].replace("/", "."), name.replace("::", ".")))
    passed = set()
    for report in reports:
        for case in ET.parse(report).iter("testcase"):
            identity = (case.attrib["classname"], case.attrib["name"])
            require(case.find("failure") is None and case.find("error") is None, f"{report}: {identity} failed")
            if case.find("skipped") is None:
                passed.add(identity)
    missing = expected - passed
    require(expected and not missing, f"{suite}: missing or skipped tests: {sorted(missing)[:4]}")
    return len(expected)


def check_evidence(path, protocol):
    """Never infer numerical or physical approval from a finite summary alone."""
    from binding_numerics import summarize

    evidence = json.loads(path.read_text())
    require(implementation_digest() == evidence["implementation_sha256"], "different implementation")
    for step in ("real_system_numerics", "multi_gpu_exchange", "restarts", "full_inputs"):
        record = evidence[step]
        require(record["passed"] is True and Path(record["report"]).is_file()
                and Path(record["report"]).stat().st_size > 0, f"{step}: missing reviewed evidence")
    if protocol == "abfe":
        require(evidence.get("abfe_released") is True, "absolute production is paused")
    check = Path(evidence["environment"]).read_text()
    require(all(k in check for k in ("stock OpenMM on GPU 0: OK", "cuPotential on GPU 0: OK")),
            "missing two-backend check-env result")
    for suite in ("gpu", "unit"):
        check_tests(evidence[suite], suite)
    check_smoke(evidence["smoke"])
    numerics = evidence["real_system_numerics"]
    directory = Path(numerics["directory"])
    actual = summarize(directory)
    match_probes(directory, actual["cases"], evidence["smoke"])
    require(actual == json.loads(Path(numerics["summary"]).read_text()), "numerical observations changed")
    phase1 = evidence["full_inputs"]
    require(all(Path(phase1[k]).is_dir() for k in ("inputs", "directory")), "missing minimization directories")
    subprocess.run(["python", str(ROOT / "spikes/binding_minimize.py"), "--verify", "--",
                    phase1["inputs"], phase1["directory"]], check=True)


def match_probes(directory, cases, smoke):
    """The two comparisons may use different solvent padding and different grids, but the same inputs."""
    from cufep.alchemy.schedule import fixed_schedule
    from cufep.validate import _hybrid_states

    for arm, case in cases.items():
        root = Path(smoke[arm])
        path = directory / case["path"]
        legs = json.loads(path.read_text())["legs"]
        if arm == "holo":
            base, member = path.parent.parent, Path(case["ligand"])
            grid = fixed_schedule(["discharge", "vanish"], {"discharge": 4, "vanish": 6}, 1.5)
            for leg in legs.values():
                states = leg["states"]
                require(len(states) == len(grid.states) and all(
                    all(s[k] == v for k, v in ref.to_dict().items())
                    for s, ref in zip(states, grid.states, strict=True)), "wrong absolute comparison path")
        else:
            base, member = path.parent, Path("edges") / case["edge"]
            cfg = RbfeConfig.model_validate(yaml.safe_load((base / "resolved_config.yaml").read_text()))
            probe = RbfeConfig.model_validate(yaml.safe_load((root / "resolved_config.yaml").read_text()))
            for key in ("sampling", "membrane", "thermodynamics", "alchemy"):
                require(getattr(cfg, key) == getattr(probe, key), f"{arm}: comparison {key} changed")
            schedule, saved = cfg.lambda_schedule, probe.lambda_schedule
            require(schedule.mode == saved.mode
                    and schedule.adaptive.placement_method == saved.adaptive.placement_method,
                    f"{arm}: comparison placement changed")
            for name, leg in legs.items():
                want = _hybrid_states(cfg, case["edge"], name)
                require([s.to_dict() for s in want] == leg["states"], f"{arm}/{name}: different grid")
        actual = json.loads((base / member / "prep/prep.json").read_text())
        expected = json.loads((root / member / "prep/prep.json").read_text())["made_from"]
        if arm != "holo":
            expected["backend"] = "cupotential"
        require(actual["box_built_for_backend"] == "cupotential" and actual["made_from"] == expected,
                f"{arm}: comparison prepared from different inputs")


def check_smoke(smoke):
    from cufep.benchmarks.map_report import check_absolute_results, check_edge
    from cufep.rbfe.run import ligands_of
    from cufep.workflow import read_not_run_record

    require(set(smoke) == set(PAIRS), "need all eight short probes")
    for arm, (_, names) in PAIRS.items():
        root = Path(smoke[arm])
        require(not any(read_not_run_record(root)), f"{arm}: unfinished calculation")
        cfg = yaml.safe_load((root / "resolved_config.yaml").read_text())
        require(cfg["system"]["ligand_names"] == names, f"{arm}: wrong input")
        require(cfg["backend"]["platform"] == "CUDA" and cfg["backend"]["name"] == "openmm"
                and cfg["resources"]["gpus"] == [0] and cfg["sampling"]["repeats"] == 1,
                f"{arm}: requires a single GPU smoke run")
        data = json.loads((root / "summary.json").read_text())
        if arm == "holo":
            require(len(data) == 1 and data[0]["ligand"] == names[0] and data[0]["n_repeats"] == 1
                    and not data[0].get("failed_in_this_run"),
                    "holo probe missing")
            model = Config.model_validate(cfg)
            require(model.alchemy.charge_change == "counterion" and model.system.cofactor_chains == ["I"]
                    and model.restraints.selection == "interactions", "wrong holo settings")
            check_absolute_results(root, data, model)
            result = data[0]["dg_bind"]
        else:
            s = cfg["sampling"]
            model = RbfeConfig.model_validate(cfg)
            if arm == "tyk2":
                require(model.lambda_schedule.mode == "adaptive"
                        and model.lambda_schedule.adaptive.placement_method == "bar"
                        and model.sampling.rest2.region == "sidechains", "wrong TYK2 settings")
            if arm == "jnk1":
                require(model.alchemy.charge_change == "water_to_ion" and model.thermodynamics.ph == 7.2,
                        "wrong JNK1 settings")
            if arm == "a2a":
                require(model.membrane.enabled, "A2A probe without membrane")
            if arm == "septop":
                require(model.alchemy.septop_restraints.selection == "interactions", "missing endpoint MD")
            if arm.startswith("thrombin-"):
                move = "W" if s["water_swap"]["enabled"] else "N" if not s["gcmc"]["enabled"] else (
                    "C" if s["gcmc"].get("ncmc") else "G")
                require(arm.endswith(move), f"{arm}: water method differs")
                if move == "W":
                    require(s["water_swap"]["center_atom"] == "H:189:CG", "wrong swap center")
                if move in ("W", "C"):
                    options = s["water_swap"] if move == "W" else s["gcmc"]["ncmc"]
                    require((options["stages"], options["steps_per_stage"]) == (8, 4), "wrong switch")
            if arm in ("tyk2", "septop"):
                topology = cfg["alchemy"]["topology"]
                require(topology == ("hybrid" if arm == "tyk2" else "septop"), f"{arm}: wrong topology")
            require(len(data["edges"]) == 1 and data["edges"][0]["edge"] == "~".join(names)
                    and not any(data.get(k) for k in ("not_run", "inconsistent_edges", "failed_in_this_run")),
                    f"{arm}: incomplete edge")
            current = check_edge(root, data["edges"][0], model, {lig.name: lig for lig in ligands_of(model)})
            result = current["ddg"]
        require(result is not None and math.isfinite(result), f"{arm}: no finite result")


def check_transfer(destination, previous, members, repeats):
    """A receipt alone does not make a copied leg resumable. Check the installed samples, not a live source."""
    from cufep.rbfe.run import finished_leg_result
    from cufep.workflow import KCAL, leg_is_complete, refuse_links_on_the_way

    index = read_index(destination)
    record = destination / "edges/solvent_source.json"
    receipt = json.loads(record.read_text())
    require(Path(receipt["source"]).resolve() == previous.resolve()
            and all(receipt[k] == index[k] for k in ("benchmark", "input_sha256", "implementation_sha256")),
            "different solvent source or provenance on restart")
    expected = {(name, i) for name in members for i in range(repeats)}
    rows = receipt["shared_solvent"]
    require(len(rows) == len(expected) and all(type(r["repeat"]) is int for r in rows)
            and {(r["edge"], r["repeat"]) for r in rows} == expected,
            "missing or duplicate solvent transfers")
    for row in rows:
        folder = destination / "edges" / row["edge"] / f"repeat_{row['repeat']}" / "solvent"
        refuse_links_on_the_way(destination, [folder])
        result = finished_leg_result(folder)
        hrex = folder / "hrex"
        require(result and (result["edge"], result["repeat"], result["leg"]) == (row["edge"], row["repeat"], "solvent")
                and result["n_iterations_stored"] == row["iterations"] and leg_is_complete(hrex, row["iterations"])
                and result["delta_g"] / KCAL == row["solvent_dg_kcal_mol"]
                and result["delta_g_error"] / KCAL == row["solvent_se_kcal_mol"]
                and samples_digest(hrex) == row["samples_sha256"], f"{folder}: incomplete or changed solvent")


def check_arm(destination, identity, *, start=False):
    """The benchmark index alone has no implementation fingerprint for TYK2, A2A or ordinary runs."""
    path = destination / "binding_study.json"
    if path.exists():
        require(json.loads(path.read_text()) == identity, f"{destination}: study conditions or implementation changed")
    elif start:
        if (any((destination / key).exists() for key in ("resolved_config.yaml", "edges", "summary.json"))
                or any(destination.glob("*/prep"))):
            require((destination / "configs/benchmark.yaml").is_file()
                    and read_index(destination).get("implementation_sha256") == identity["implementation_sha256"],
                    f"{destination}: cannot verify the implementation of earlier work")
        publish_text(path, json.dumps(identity, indent=2) + "\n")


def check_complete(destination, row, cfg, members):
    """The CLI may exit successfully while withholding a comparison or a paired difference."""
    from cufep.benchmarks.map_report import _check_protocol, check_absolute, check_absolute_results, check_edge
    from cufep.rbfe.run import ligands_of
    from cufep.workflow import read_not_run_record

    summary = json.loads((destination / "summary.json").read_text())
    require(not any(read_not_run_record(destination)), "outstanding work in the run directory")
    resolved = type(cfg).model_validate(yaml.safe_load((destination / "resolved_config.yaml").read_text()))
    _check_protocol(cfg, resolved)
    target = row["benchmark"]
    entry = load_registry()[target]
    if isinstance(cfg, Config):
        require(len(summary) == len(members) and {r["ligand"] for r in summary} == set(members)
                and not any(r.get("failed_in_this_run") for r in summary), "incomplete absolute series")
        if "states" in entry:
            check_absolute(target, destination, summary)
        else:
            check_absolute_results(destination, summary, resolved)
        return
    edges = summary["edges"]
    require(len(edges) == len(members) and {r["edge"] for r in edges} == set(members)
            and not any(summary.get(k) for k in ("not_run", "inconsistent_edges", "failed_in_this_run")),
            "incomplete relative series")
    if "published_edges" in entry:
        report = json.loads((destination / "rbfe_report.json").read_text())
        require(report["complete"] is True, f"comparison withheld: {report.get('comparison_withheld')}")
        require(all(math.isfinite(r["ddg"]) and 0 < r["se"] < math.inf
                    and len(r["repeats"]) == cfg.sampling.repeats for r in edges),
                "missing or invalid edge estimates")
        shared = report.get("shared_solvent")
        if row.get("source"):
            require(shared and shared.get("verified") is True, "unverified paired solvent comparison")
        else:
            require(shared is None, "unexpected solvent reuse")
    else:
        ligands = {lig.name: lig for lig in ligands_of(resolved)}
        for edge in edges:
            check_edge(destination, edge, resolved, ligands)


def plan(directory, root, arm, *, execute=None):
    """Rebuild the effective settings and all members. Without evidence, never launch or write."""
    with (directory / "matrix.csv").open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    lookup = {row["arm"]: row for row in rows}
    require(len(rows) == len(lookup) and arm in lookup, "unknown or duplicate arm")
    row = lookup[arm]
    target, source = row["benchmark"], row.get("source")
    for key in (arm, source):
        if key:
            require(key in lookup and re.fullmatch("[A-Za-z0-9_-]+", key), "invalid arm or source")
            require(not (root / key).is_symlink() and (root / key).resolve().parent == root.resolve(),
                    "arm or source links outside study")
    settings = directory / (arm + ".yaml")
    require(hashlib.sha256(settings.read_bytes()).hexdigest() == row["settings_sha256"], "settings changed")
    protocol = "rbfe" if "edges" in row else "abfe"
    destination = root / arm
    top = yaml.safe_load(settings.read_text())
    ordinary = row.get("entrypoint") == "rbfe run"
    if ordinary:
        cfg = RbfeConfig.model_validate(top)
        members = [f"{a}~{b}" for a, b in cfg.network.edges]
        require(cfg.alchemy.septop_edges and not source, "expected mixed ordinary network")
    else:
        data = set_configuration(target, protocol, "full", destination, top)
        whole, files, _ = compound_configurations(protocol, data)
        members = [name for name, _ in files]
        cfg = (Config if protocol == "abfe" else RbfeConfig).model_validate(whole)
    fields = cfg.model_dump(mode="json", exclude={"output"})
    require(hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest() == row["config_sha256"],
            "resolved conditions changed")
    manifest = "edges.json" if protocol == "rbfe" else "ligands.json"
    expected = json.loads((directory / manifest).read_text())
    if protocol == "rbfe":
        expected = expected[target]
    require(members == expected and len(members) == int(row["edges" if protocol == "rbfe" else "ligands"]),
            "incomplete or inconsistent series")
    identity = {**_inputs(cfg), "arm": row}
    if source:
        identity["control_config_sha256"] = lookup[source]["config_sha256"]
    check_arm(destination, identity)
    record = destination / "edges/solvent_source.json"
    require(not os.path.lexists(destination / RECEIPT) and not record.is_symlink() and (source or not record.exists()),
            "unexpected solvent receipt")
    common = [target, "--protocol", protocol, "--tier", "full", "-o", str(destination)]
    commands = []
    if ordinary:
        require(not (destination / "configs/benchmark.yaml").exists(), "mixed network in a benchmark directory")
    elif not (destination / "configs/benchmark.yaml").exists():
        commands.append(["benchmark", "configs", *common, "--settings", str(settings)])
    else:
        index = read_index(destination)
        stored, copies, errors = load_files(destination, index)
        require(not errors and members == [name for name, _ in copies]
                and (index["benchmark"], index["protocol"], index["tier"]) == (target, protocol, "full")
                and index["settings"] == top
                and stored.model_dump(mode="json", exclude={"output"}) == fields,
                "saved configuration differs from the matrix")
        if "states" in load_registry()[target]:
            require(index.get("implementation_sha256") == identity["implementation_sha256"],
                    "implementation changed on resume")
    if source:
        previous = root / source
        require(source != arm and lookup[source]["benchmark"] == target and not lookup[source]["source"],
                "expected an independent control on the same map")
        if record.exists():
            check_transfer(destination, previous, members, cfg.sampling.repeats)
        else:
            require(not (destination / "edges").exists(), "cannot resume a reused arm without its solvent receipt")
            if execute:
                # The transfer command checks solvent compatibility, but permits differing complex moves.
                plan(directory, root, source)
                require((previous / "configs/benchmark.yaml").is_file(), "missing control configurations")
            reuse = ["benchmark", "reuse-solvent", str(previous), str(destination)]
            commands.extend([reuse + ["--dry-run"], reuse])
    commands.append(["rbfe", "run", str(settings), "-o", str(destination)] if ordinary else
                    ["benchmark", "run", *common, "--settings", str(settings)])
    if execute:
        check_evidence(execute, protocol)
        destination.mkdir(parents=True, exist_ok=True)
        with lock_output_directory(destination):
            check_arm(destination, identity, start=True)
        for command in commands:
            print(json.dumps(["cufep", *command]), flush=True)
            subprocess.run(["cufep", *command], check=True)
        with lock_output_directory(destination):
            check_complete(destination, row, cfg, members)
    return protocol, commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="generated matrix directory")
    parser.add_argument("root", type=Path, help="different result directory for each matrix")
    parser.add_argument("arm")
    parser.add_argument("--execute", type=Path, metavar="PHASE0_JSON", help="without this, print commands only")
    args = parser.parse_args()
    _, commands = plan(args.directory, args.root, args.arm, execute=args.execute)
    if not args.execute:
        for command in commands:
            print(json.dumps(["cufep", *command]))


if __name__ == "__main__":
    main()
