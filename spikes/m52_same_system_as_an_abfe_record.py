"""Whether this tree, with the settings a recorded absolute run was made with, builds the Systems and the
conditions the samples of that run record: every condition of the samples of a leg (its lambda windows, the
thermodynamic and dynamic settings, the backend, the checksum of the alchemical System, the tail energy, the
settings behind the System), from the files of the leg (the prepared system, the pre-equilibration, the restraint,
the schedule) and :func:`cufep.workflow.conditions_of_this_run`, without running anything. Reads only.

Before a comparison of a change with a control (plan of 2026-11-30, issue #26): with the change switched off, the
code that builds a leg is the code of the record as far as its samples can tell. What the samples cannot tell
(how the windows were started, the sampler) is not compared here.

The settings are those of the record: its ``resolved_config.yaml``, and for a setting that file does not have
what the code did before the setting (``cufep.workflow.SETTINGS_ADDED``). A setting the file lacks that is not in
that table is read with the default of this tree and named. The exit status is 0 if every leg with samples was
compared and none differs, 1 if one differs, 2 if none differs and a leg was not compared.

    scripts/in_docker.sh python spikes/m52_same_system_as_an_abfe_record.py runs/acc_base_tyk2_ejm_49_1 [LIGAND ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def absent(record: dict, now: dict, path: str = "") -> list[str]:
    """The settings ``now`` has and ``record`` does not, as dotted names."""
    out = []
    for key, value in now.items():
        name = f"{path}.{key}" if path else key
        if key not in record:
            out.append(name)
        elif isinstance(value, dict) and isinstance(record[key], dict):
            out += absent(record[key], value, name)
    return out


def main(run_dir: str, *ligands: str) -> int:
    from cufep.config.schema import Config, read_settings
    from cufep.sampling.storage import conditions_differences, stored_conditions
    from cufep.workflow import SETTINGS_ADDED, conditions_of_this_run

    run = Path(run_dir)
    record = read_settings(run / "resolved_config.yaml")
    if record is None:
        print(f"{run / 'resolved_config.yaml'} cannot be read")
        return 2
    # as a run reads the record of an earlier version (cufep.run.write_run_record)
    data = dict(record, **{section: {**added, **record[section]} for section, added in SETTINGS_ADDED.items()
                           if isinstance(record.get(section), dict)})
    cfg = Config.model_validate(data)
    by_default = absent(data, cfg.model_dump(mode="json"))
    if by_default:
        print("settings the record does not have, read with the defaults of this tree: " + ", ".join(by_default))
    compared = differing = skipped = 0
    for lig_dir in sorted(path for path in run.iterdir() if (path / "prep" / "prep.json").exists()):
        if ligands and lig_dir.name not in ligands:
            continue
        prep_info = json.loads((lig_dir / "prep" / "prep.json").read_text())
        for leg_dir in sorted(lig_dir.glob("repeat_*/*")):
            if leg_dir.name not in ("complex", "solvent"):
                continue
            name = f"{lig_dir.name}/{leg_dir.parent.name}/{leg_dir.name}"
            n_stored, stored = stored_conditions(leg_dir / "hrex")
            if not stored:
                print(f"{name}: not compared (no samples that record their conditions)")
                skipped += 1
                continue
            try:
                current = conditions_of_this_run(cfg, lig_dir, leg_dir.name, int(leg_dir.parent.name.split("_")[1]),
                                                 prep_info, str(stored.get("backend") or cfg.backend.name), n_stored)
            except Exception as exc:                                    # noqa: BLE001  said per leg, the others go on
                print(f"{name}: not compared ({type(exc).__name__}: {exc})")
                skipped += 1
                continue
            differences = conditions_differences(stored, current)
            compared += 1
            if differences:
                differing += 1
                print(f"{name}: DIFFERS: " + "; ".join(differences))
            else:
                checksum = str(stored.get("system_sha256"))[:12]
                print(f"{name}: the same System and conditions ({n_stored} iterations of samples, "
                      f"{len(stored.get('states') or [])} lambda windows, System {checksum})")
    print(f"{compared} legs compared, {differing} differ, {skipped} not compared")
    return 1 if differing else (2 if skipped or not compared else 0)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
