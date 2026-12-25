"""The four cases of the GaMD pilot. Use bash spikes/gamd_pilot.sh COMMIT [--only CASE] [--run].

The image supplies the example, input structures and defaults. Each command runs just its own
ligand or edge and can resume in its own directory. No set is submitted or prepared ahead.
"""
from __future__ import annotations

import argparse
import json
import shlex
import subprocess
from pathlib import Path

import yaml

from cufep.benchmarks.configs import set_configuration
from cufep.files import publish_new

PILOT = {"abfe": {"tyk2": "ejm_49", "a2a": "4k"}, "rbfe": {"tyk2": "ejm_55~ejm_54", "a2a": "4o~4e"}}
ARMS = {"abfe": ("no_rest2", "rest2", "gamd"), "rbfe": ("rest2", "gamd")}
REPEATS = {"abfe": 3, "rbfe": 1}


def jobs(root: Path):
    for protocol, targets in PILOT.items():
        for target, name in targets.items():
            for arm in ARMS[protocol]:
                case = f"{protocol}/{target}/{arm}"
                sampling = {"production_ns": 5.0, "repeats": REPEATS[protocol],
                            "rest2": {"scale": 1.5 if arm == "rest2" else 1.0}, "gamd": {"enabled": arm == "gamd"},
                            "record_torsions": protocol == "abfe", "record_every_window": protocol == "abfe"}
                # Only the full tier has the standard lengths. Restrict the inputs before writing any files.
                cfg = set_configuration(target, protocol, "full", root / case, {"sampling": sampling})
                cfg["system"]["ligand_names"] = name.split("~")
                path = root / "configs" / f"{case.replace('/', '_')}.yaml"
                if protocol == "rbfe":
                    cfg["network"]["edges"] = [name.split("~")]
                    command = ["cufep", "rbfe", "run", str(path), "--edge", name]
                else:
                    command = ["cufep", "run", str(path), "--ligand", name]
                yield case, cfg, path, command


def keep(path: Path, text: str) -> None:
    if not publish_new(path, text) and path.read_text() != text:
        raise ValueError(f"{path} differs from this pilot. Existing files were left in place.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("commit")
    parser.add_argument("image")
    parser.add_argument("--only", help="one arm, e.g. rbfe/a2a/gamd")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    root = Path.cwd() / "runs" / f"gamd_{args.commit[:12]}"
    selected = [job for job in jobs(root) if args.only is None or job[0] == args.only]
    if not selected:
        parser.error(f"unknown pilot case {args.only!r}")
    if args.run:
        (root / "configs").mkdir(parents=True, exist_ok=True)
        origin = {"commit": args.commit, "image": args.image, "host_gpus": list(range(1, 8))}
        keep(root / "origin.json", json.dumps(origin))
        for _, cfg, path, _ in selected:
            keep(path, yaml.safe_dump(cfg, sort_keys=False))
    for case, _, _, command in selected:
        print(case, shlex.join(command), flush=True)
        if args.run:
            subprocess.run(command, check=True)
    if args.run:
        print(f"Pilot results in {root}. Stop here for review before any further calculations.")


if __name__ == "__main__":
    main()
