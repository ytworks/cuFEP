"""The junctions of the prepared edges of a run as ``alchemy.dummy_bonded_terms: separated`` treats them: for each
edge the hybrid of its solvent leg is built with the setting, and its junctions are printed with what the rule does
(kinds, treated or left, torsion and angle terms that go to zero at an end, dihedrals added). Reads only.

    scripts/in_docker.sh python spikes/m45_junctions_of_a_run.py runs/rbfe_bench_tyk2_957a9cf [OUT.json]
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import yaml


def main(run_dir: str, out: str | None = None) -> None:
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.leg import build_leg

    run = Path(run_dir)
    data = yaml.safe_load((run / "resolved_config.yaml").read_text())
    data["alchemy"] = {**(data.get("alchemy") or {}), "dummy_bonded_terms": "separated"}
    rcfg = RbfeConfig.model_validate(data)
    rows, kinds, left = [], Counter(), Counter()
    for edge_dir in sorted(path for path in (run / "edges").iterdir() if (path / "prep" / "prep.json").exists()):
        hybrid = build_leg(rcfg, edge_dir, "solvent").hybrid
        mine = Counter(j["kind"] for j in hybrid.junctions)
        kinds.update(mine)
        left.update(j["kind"] for j in hybrid.junctions if not j["separated"])
        rows.append({"edge": edge_dir.name, "junctions": list(hybrid.junctions),
                     "torsions_off_at_an_end": hybrid.torsions_off_at_an_end,
                     "angles_off_at_an_end": hybrid.angles_off_at_an_end,
                     "torsions_added_at_an_end": hybrid.torsions_added_at_an_end})
        print(f"{edge_dir.name}: {dict(mine)}; off at an end: {hybrid.torsions_off_at_an_end} torsions, "
              f"{hybrid.angles_off_at_an_end} angles; added: {hybrid.torsions_added_at_an_end} dihedrals"
              + (f"; left: {[j['kind'] for j in hybrid.junctions if not j['separated']]}"
                 if any(not j["separated"] for j in hybrid.junctions) else ""), flush=True)
    print(f"junctions (bridge atoms with dummies): {dict(kinds)}; left as they are: {dict(left)}")
    if out:
        Path(out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
