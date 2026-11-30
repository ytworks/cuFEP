"""Whether this tree, with the settings a recorded relative run was made with, builds the hybrid Systems and the
conditions the samples of that run record: the check a run makes before it goes on from a leg
(:func:`cufep.rbfe.leg.check_leg_reuse`: the settings, the lambda windows, every condition of the samples and the
checksum of the System), made for the legs of a run directory without running anything. Reads only.

Before a comparison of a change with a record: with the change switched off, the code of the comparison is the
code of the record as far as the samples can tell (plan of 2026-11-28, issue #27).

The settings are those the record was made with: its ``resolved_config.yaml``, and for a setting that file does
not have (one that did not exist when the record was made) what the code did before the setting
(``BEFORE_THE_SETTING``), not the default of this tree. A leg without lambda windows or without samples cannot
be compared and is said so; the exit status is 0 only if every leg asked for was compared and none differs, 1 if
one differs, 2 if none differs and a leg was not compared or an edge named is not in the run.

    scripts/in_docker.sh python spikes/m39_same_system_as_a_record.py runs/rbfe_bench_tyk2_957a9cf [EDGE ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

#: what the code did before a setting existed, for a record whose resolved configuration does not have it (review
#: of f3559f6: read with the defaults of this tree, the records of 957a9cf were held against separated terms and
#: terminal flip moves, which they were not made with)
BEFORE_THE_SETTING = (
    (("alchemy", "dummy_bonded_terms"), "all"),
    (("sampling", "terminal_flip"), {"enabled": False}),
    (("sampling", "terminal_flip", "opposite_substituent_stays"), False),
    (("sampling", "rest2", "region"), "pocket"),
    (("lambda_schedule", "start_configurations"), "pre_equilibration"),
)


def settings_of_the_record(data: dict) -> tuple[dict, list[str]]:
    """``data`` (a resolved configuration) with the settings it does not have set to what the code did before them,
    and the names of those that were filled in."""
    filled = []
    for path, value in BEFORE_THE_SETTING:
        section = data
        for key in path[:-1]:
            section = section.setdefault(key, {})
        if path[-1] not in section:
            section[path[-1]] = value
            filled.append(".".join(path))
    return data, filled


def main(run_dir: str, *edges: str) -> int:
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.leg import check_leg_reuse
    from cufep.sampling.storage import stored_conditions

    run = Path(run_dir)
    data, filled = settings_of_the_record(yaml.safe_load((run / "resolved_config.yaml").read_text()))
    if filled:
        print("settings the record does not have, as the code was before them: " + ", ".join(filled))
    rcfg = RbfeConfig.model_validate(data)
    there = sorted(path.name for path in (run / "edges").iterdir() if path.is_dir())
    unknown = [edge for edge in edges if edge not in there]
    for edge in unknown:
        print(f"{edge}: NOT COMPARED: no such edge in {run}")
    different, not_compared, compared = 0, len(unknown), 0
    for name in there:
        if edges and name not in edges:
            continue
        edge_dir = run / "edges" / name
        for leg in ("complex", "solvent"):
            leg_dir = edge_dir / "repeat_0" / leg
            # check_leg_reuse returns without a comparison for a leg that has nothing to go on from
            if not (leg_dir / "schedule.yaml").exists():
                not_compared += 1
                print(f"{name} {leg}: NOT COMPARED: the leg has no lambda windows", flush=True)
                continue
            if stored_conditions(leg_dir / "hrex")[0] == 0:
                not_compared += 1
                print(f"{name} {leg}: NOT COMPARED: the leg has no samples", flush=True)
                continue
            try:
                check_leg_reuse(rcfg, edge_dir, leg, 0)
            except Exception as exc:  # noqa: BLE001  every refusal is a difference to report
                different += 1
                print(f"{name} {leg}: DIFFERENT: {type(exc).__name__}: {str(exc)[:400]}", flush=True)
            else:
                compared += 1
                print(f"{name} {leg}: the System and the conditions of the samples", flush=True)
    print(f"legs compared and the same: {compared}; legs that differ: {different}; not compared: {not_compared}")
    return 1 if different else 2 if not_compared or not compared else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
