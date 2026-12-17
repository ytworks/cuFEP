"""The machine-readable ledger of issue #34: what every calculation of a comparison was run with and what it gave.

    python spikes/m67_ledger.py TARGET LIGAND IMAGE ARM=RUN_DIR [ARM=RUN_DIR ...] > ledger.json

One row for every arm, repeat and leg, made from the files of the run directories as they are (nothing is computed
again): the settings (`resolved_config.yaml`), the inputs the arm started from with their checksums (the record of the
kit, `.issue34-start.json`, where there is one, else the checksums of the files themselves), the seed, temperature
and pressure, the lambda windows with their coefficients (`schedule.yaml`), the path and the torsions it softens with
their atom maps (`path.json`), the restraint (`restraint.json`: the six atoms of Boresch or the groups of a restraint
between group centres, the springs, the release term), the restraint on the receptor (`receptor_restraint.json`), the
result of the leg (free energy, uncertainty, overlap, independent samples, the exchange tracking, the drift of the
restraint) and why a leg failed (`error.json`); and per repeat the terms of the binding free energy. The amount of MD
is given in ns, from the settings and the number of windows. Times of day and durations are left out (the licence of
the cuPotential plugin: no run time in a published file); so are bulky series of the analysis.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

#: keys that hold a time of day, a duration or a speed: never in the ledger
TIMES = re.compile(r"(?i)(wall|second|elapsed|started|finished|timestamp|speed|per_day|per_iteration|date|duration)")
#: keys of a leg's result that are long series of the analysis, left in the run directory
SERIES = {"analysis", "structure", "bilayer", "equilibration_detected"}
START_FILES = ("equil.npz", "restraint_equil.npz", "restraint.json", "start_configs.npz")


def clean(value):
    """``value`` without the keys of ``TIMES``."""
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items() if not TIMES.search(str(k))}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value


def read(path: Path):
    """The content of a JSON or YAML file, None if it is not there."""
    if not path.exists():
        return None
    text = path.read_text()
    return clean(json.loads(text) if path.suffix == ".json" else yaml.safe_load(text))


def digest(path: Path) -> str | None:
    if not path.is_file():
        return None
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def start_of(lig_dir: Path, repeat_dir: Path, leg_dir: Path) -> dict:
    """What a leg started from: the kit's record of the copied inputs, or the checksums of the files."""
    record = read(lig_dir / ".issue34-start.json")
    files = {name: digest(leg_dir / name) for name in START_FILES if (leg_dir / name).exists()}
    trajectories = sorted((leg_dir / "restraint_md").glob("trajectory_*.npz"))
    files.update({f"restraint_md/{p.name}": digest(p) for p in trajectories})
    prep = {p.name: digest(p) for p in sorted((lig_dir / "prep").glob("*")) if p.is_file()}
    return {"kit_record": record, "files_sha256": files, "prep_sha256": prep}


def md_ns(config: dict, leg: str, n_windows: int | None) -> dict:
    """The MD of a leg in ns, from the settings: per window and in all (None where a number is not known)."""
    sampling = config.get("sampling", {})

    def of(key):
        value = sampling.get(key)
        return value.get(leg) if isinstance(value, dict) else value

    production, equilibration = of("production_ns"), of("equilibration_ns")
    out = {"production_ns_per_window": production, "equilibration_ns_per_window": equilibration, "windows": n_windows}
    if n_windows and production is not None and leg in ("complex", "solvent"):
        out["production_ns"] = production * n_windows
        out["equilibration_ns"] = None if equilibration is None else equilibration * n_windows
    interactions = config.get("restraints", {}).get("interactions", {})
    if leg == "complex" and config.get("restraints", {}).get("selection") == "interactions":
        out["restraint_md_ns"] = interactions.get("trajectories", 0) * interactions.get("length_ns", 0.0)
    end = config.get("lambda_schedule", {}).get("decoupled_end_start", {})
    if end.get("enabled"):
        out["decoupled_end_md_ps"] = end.get("end_md_ps")
    return out


def rows_of(target: str, ligand: str, image: str, arm: str, run: Path) -> list[dict]:
    from cufep.workflow import ligand_dir_name

    config = read(run / "resolved_config.yaml") or {}
    summary = [r for r in (read(run / "summary.json") or []) if r.get("ligand") == ligand]
    by_repeat = {r.get("repeat"): r for r in (summary[0].get("repeats", []) if summary else [])}
    lig_dir = run / ligand_dir_name(ligand)
    rows = []
    for repeat_dir in sorted(lig_dir.glob("repeat_*")):
        repeat = int(repeat_dir.name.split("_")[1])
        for leg_dir in sorted(p for p in repeat_dir.iterdir() if p.is_dir()):
            result = read(leg_dir / "result.json")
            schedule = read(leg_dir / "schedule.yaml")
            states = (schedule or {}).get("states")
            rows.append({
                "target": target, "ligand": ligand, "arm": arm, "repeat": repeat, "leg": leg_dir.name, "image": image,
                "run_directory": str(run), "config_sha256": digest(run / "resolved_config.yaml"),
                "start": start_of(lig_dir, repeat_dir, leg_dir),
                "seed": (schedule or {}).get("seed"),
                "schedule": schedule, "path": read(leg_dir / "path.json"),
                "restraint": read(leg_dir / "restraint.json"),
                "receptor_restraint": read(leg_dir / "receptor_restraint.json"),
                "md": md_ns(config, leg_dir.name, len(states) if states else None),
                "result": None if result is None else {k: v for k, v in result.items() if k not in SERIES},
                "failure": read(leg_dir / "error.json"),
                "binding": by_repeat.get(repeat),
            })
    return [{"target": target, "ligand": ligand, "arm": arm, "image": image, "run_directory": str(run),
             "config": config, "summary": summary[0] if summary else None, "legs": rows}]


def main() -> None:
    target, ligand, image, *arms = sys.argv[1:]
    units = {"free_energy": "kcal/mol in summary and binding; in result as the units field of the leg says",
             "md": "ns", "length": "nm", "angle": "rad"}
    ledger = {"issue": 34, "units": units, "arms": []}
    for item in arms:
        arm, run = item.split("=", 1)
        ledger["arms"] += rows_of(target, ligand, image, arm, Path(run))
    json.dump(ledger, sys.stdout, indent=1)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
