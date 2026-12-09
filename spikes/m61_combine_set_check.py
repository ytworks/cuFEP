"""Whether the results of a set put together from the results of its compounds (`cufep.benchmarks.configs.combine_set`)
are those a run of the whole set wrote (plan of 2026-12-07; owner, 2026-12-08: a benchmark is a configuration file for
each compound, run one after another). COPY is a copy of a finished run of a whole set (hard links: `cp -al RUN COPY`),
without configs/: the configuration files of the set are written into it, its results are put together as
`cufep benchmark run` puts them together after the last compound, and the summary is compared with that of RUN.

    scripts/in_docker.sh python spikes/m61_combine_set_check.py abfe|rbfe NAME RUN COPY [SETTINGS_FILE]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

from cufep.benchmarks.configs import combine_set, read_index, write_files


def same(a, b) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        return a is not None and b is not None and math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)
    return a == b


def differences(protocol: str, before, after) -> list[str]:
    """What differs between the summary a run of the whole set wrote (``before``) and the one put together from its
    compounds (``after``): of an absolute set every ligand's result; of a relative set every edge's ddG and its
    standard error (``se``, as `edge_result` writes it), its legs and flags, and every ligand's dG."""
    differ = []
    if protocol == "abfe":
        keys = ("dg_bind", "dg_bind_std", "dg_bind_error", "n_repeats", "min_overlap", "min_overlap_used",
                "not_reliable", "few_samples", "failed_legs", "inconsistent_legs")
        a = {s["ligand"]: s for s in before}
        b = {s["ligand"]: s for s in after}
        if sorted(a) != sorted(b):
            differ.append(f"ligands {sorted(a)} / {sorted(b)}")
        for lig in sorted(set(a) & set(b)):
            for k in keys:
                if not same(a[lig].get(k), b[lig].get(k)):
                    differ.append(f"{lig} {k}: {a[lig].get(k)} / {b[lig].get(k)}")
        return differ
    ea = {e["edge"]: e for e in before["edges"]}
    eb = {e["edge"]: e for e in after["edges"]}
    if sorted(ea) != sorted(eb):
        differ.append(f"edges {sorted(ea)} / {sorted(eb)}")
    for edge in sorted(set(ea) & set(eb)):
        for k in ("ddg", "se", "complex_dg", "solvent_dg", "not_reliable"):
            if not same(ea[edge].get(k), eb[edge].get(k)):
                differ.append(f"{edge} {k}: {ea[edge].get(k)} / {eb[edge].get(k)}")
    da, db = (before.get("dg") or {}).get("values") or {}, (after.get("dg") or {}).get("values") or {}
    for lig in sorted(set(da) | set(db)):
        for k in ("dg", "se"):
            x, y = (da.get(lig) or {}).get(k), (db.get(lig) or {}).get(k)
            if not same(x, y):
                differ.append(f"dG {lig} {k}: {x} / {y}")
    if (before.get("dg") or {}).get("reference") != (after.get("dg") or {}).get("reference"):
        differ.append("the reference of the dG differs")
    return differ


def main() -> int:
    protocol, name, run, copy = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
    settings = sys.argv[5] if len(sys.argv) > 5 else None
    before = json.loads((run / "summary.json").read_text())
    write_files(name, protocol, "full", copy, settings)
    index = read_index(copy)
    combine_set(copy, index, [])
    after = json.loads((copy / "summary.json").read_text())
    differ = differences(protocol, before, after)
    print(f"{len(after) if protocol == 'abfe' else len(after['edges'])} compounds compared")
    print("\n".join(differ) if differ else "the same")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
