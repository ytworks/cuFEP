"""Run the two approved arms of each benchmark, excluding the cases already in the pilot.

    bash spikes/gamd_full.sh [--run] [--only rbfe/tyk2/rest2]

The stored network fixes edge directions. Use the pilot image, with each compound prepared
and run by the ordinary benchmark driver. No calculation is submitted without --run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import yaml
from gamd_pilot import PILOT, jobs, keep

from cufep.benchmarks.configs import INDEX, SET_FILE, config_dir, read_index, set_configuration, write_files
from cufep.benchmarks.runner import data_root, read_reference

FULL_ARMS = {"rbfe": ("rest2", "gamd"), "abfe": ("no_rest2", "rest2")}


def remaining(root: Path):
    """Each yielded selection is used for both the saved config and the actual benchmark files."""
    pilot = {case: cfg for case, cfg, _, _ in jobs(root)}
    for protocol, arms in FULL_ARMS.items():
        for target, done in PILOT[protocol].items():
            if protocol == "rbfe":
                path = data_root() / "benchmarks" / "results" / f"{target}_rbfe" / "network.json"
                edges = json.loads(path.read_text())["edges"]
                edges.remove(done.split("~"))
                selection = {"network": {"edges": edges}}
                count = len(edges)
            else:
                names = list(read_reference(target))
                names.remove(done)
                selection = {"system": {"ligand_names": names}}
                count = len(names)
            for arm in arms:
                case = f"{protocol}/{target}/{arm}"
                settings = {**selection, "sampling": pilot[case]["sampling"]}
                cfg = set_configuration(target, protocol, "full", root / case, settings)
                yield case, settings, cfg, count * cfg["sampling"]["repeats"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("commit")
    parser.add_argument("image")
    parser.add_argument("--only", help="one arm to resume, e.g. rbfe/tyk2/rest2")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    root = Path.cwd() / "runs" / f"gamd_full_{args.commit[:12]}"
    pilot = root.with_name(f"gamd_{args.commit[:12]}")
    origin = json.loads((pilot / "origin.json").read_text())
    if (origin["commit"], origin["image"]) != (args.commit, args.image):
        parser.error("the image or commit differs from the pilot")
    selected = [job for job in remaining(root) if args.only is None or job[0] == args.only]
    if not selected:
        parser.error(f"unknown comparison arm {args.only!r}")
    for case, _, cfg, count in selected:
        name = case.replace("/", "_") + ".yaml"
        original = yaml.safe_load((pilot / "configs" / name).read_text())
        protocol, target, _arm = case.split("/")
        done = PILOT[protocol][target].split("~")
        # The only differences allowed are the new destination and the cases being run.
        if original["system"]["ligand_names"] != done or (
            protocol == "rbfe" and original["network"]["edges"] != [done]
        ):
            parser.error(f"{case}: unexpected pilot selection")
        original["system"]["ligand_names"] = cfg["system"]["ligand_names"]
        if protocol == "rbfe":
            original["network"]["edges"] = cfg["network"]["edges"]
        original["output"]["dir"] = cfg["output"]["dir"]
        if original != cfg:
            parser.error(f"{case}: settings differ from the pilot")
        print(f"{case}: {count} calculations", flush=True)
    if not args.run:
        return

    (root / "configs").mkdir(parents=True, exist_ok=True)
    origin.update(host_gpus=list(range(8)), launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    keep(root / "origin.json", json.dumps(origin))
    failed = []
    for case, settings, cfg, _ in selected:
        protocol, target, _arm = case.split("/")
        out = root / case
        keep(root / "configs" / (case.replace("/", "_") + ".yaml"), yaml.safe_dump(cfg, sort_keys=False))
        if not (config_dir(out) / INDEX).exists():
            write_files(target, protocol, "full", out, settings=settings)
        if read_index(out)["set"] != SET_FILE or yaml.safe_load((config_dir(out) / SET_FILE).read_text()) != cfg:
            raise ValueError(f"{case}: benchmark configurations differ from the requested selection")
        print(f"Starting {case}", flush=True)
        result = subprocess.run(["cufep", "benchmark", "run", target, "--protocol", protocol,
                                 "--tier", "full", "--output", str(out)], check=False)
        print(f"Finished {case} with status {result.returncode}", flush=True)
        if result.returncode:
            failed.append(case)
    if failed:
        raise SystemExit(f"Check failures in {', '.join(failed)}")


if __name__ == "__main__":
    main()
