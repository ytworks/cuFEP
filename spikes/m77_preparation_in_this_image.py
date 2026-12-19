"""Whether this image prepares a compound of a recorded run as the record has it: the protein, the charges of the
ligand, the solvated Systems and their coordinates, made again from the input files on the processor and held
against the files of the record (plan of 2026-12-20, check A3: what ``spikes/m39`` and ``spikes/m52`` do not see,
since they build a leg from the prepared files).

The preparation is made by the function a set uses to prepare a compound ahead of its run
(:func:`cufep.benchmarks.configs.prefetch`), with the resolved configuration of the record and a new output
directory. Only compounds in water: a bilayer is built with MD on a GPU and is not the same twice.

Compared, file by file of the ``prep`` directory of the compound: the XML of a System as text with the version of
OpenMM in its first element left out (the one thing two versions of OpenMM write differently in a System that is
the same); arrays by their largest absolute difference; JSON by the keys whose values differ; other files as
text. The script reports what differs; it decides nothing. Exit status 0 if nothing differs, 1 otherwise.

    scripts/in_docker.sh python spikes/m77_preparation_in_this_image.py abfe RECORD LIGAND OUT
    scripts/in_docker.sh python spikes/m77_preparation_in_this_image.py rbfe RECORD EDGE OUT
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml

VERSION = re.compile(r'(<System\b[^>]*?\bopenmmVersion=")[^"]*(")')


def configuration(protocol: str, record: Path, compound: str, out: Path) -> dict:
    """The resolved configuration of the record for one compound, with the settings the record does not have as the
    code was before them (as ``spikes/m39`` and ``spikes/m52`` read a record), written to ``out``."""
    data = yaml.safe_load((record / "resolved_config.yaml").read_text())
    if protocol == "abfe":
        from cufep.workflow import SETTINGS_ADDED

        data = dict(data, **{section: {**added, **data[section]} for section, added in SETTINGS_ADDED.items()
                             if isinstance(data.get(section), dict)})
        data["system"]["ligand_names"] = [compound]
    else:
        spec = importlib.util.spec_from_file_location("m39", Path(__file__).with_name("m39_same_system_as_a_record.py"))
        m39 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m39)
        data, _filled = m39.settings_of_the_record(data)
        data["network"]["edges"] = [compound.split("~")]
    data["output"] = dict(data.get("output") or {}, dir=str(out))
    return data


def json_differences(one, other, path: str = "") -> list[str]:
    if isinstance(one, dict) and isinstance(other, dict):
        out = []
        for key in sorted(set(one) | set(other)):
            name = f"{path}.{key}" if path else str(key)
            if key not in one or key not in other:
                out.append(f"{name} (only on one side)")
            else:
                out += json_differences(one[key], other[key], name)
        return out
    if isinstance(one, list) and isinstance(other, list) and len(one) == len(other):
        return [d for i, (a, b) in enumerate(zip(one, other)) for d in json_differences(a, b, f"{path}[{i}]")]
    if isinstance(one, float) and isinstance(other, float):
        return [] if one == other else [f"{path}: {one!r} -> {other!r}"]
    return [] if one == other else [f"{path}: {str(one)[:60]!r} -> {str(other)[:60]!r}"]


def file_differences(recorded: Path, made: Path) -> list[str]:
    if not made.exists():
        return ["not made here"]
    if recorded.suffix == ".xml":
        a, b = (VERSION.sub(r"\g<1>-\g<2>", path.read_text(), count=1) for path in (recorded, made))
        return [] if a == b else [f"the XML differs ({len(a)} and {len(b)} characters)"]
    if recorded.suffix == ".npz":
        out = []
        with np.load(recorded, allow_pickle=False) as a, np.load(made, allow_pickle=False) as b:
            for key in sorted(set(a.files) | set(b.files)):
                if key not in a.files or key not in b.files:
                    out.append(f"{key} (only on one side)")
                elif a[key].shape != b[key].shape:
                    out.append(f"{key}: shape {a[key].shape} -> {b[key].shape}")
                elif a[key].dtype.kind in "fiub":
                    largest = float(np.max(np.abs(a[key].astype(float) - b[key].astype(float)))) if a[key].size else 0.0
                    if largest:
                        out.append(f"{key}: largest difference {largest:.3e}")
                elif not np.array_equal(a[key], b[key]):
                    out.append(f"{key}: differs")
        return out
    if recorded.suffix == ".json":
        return json_differences(json.loads(recorded.read_text()), json.loads(made.read_text()))[:12]
    return [] if recorded.read_bytes() == made.read_bytes() else ["the text differs"]


def main(protocol: str, record: str, compound: str, out: str) -> int:
    from cufep.benchmarks.configs import prefetch

    record_dir, out_dir = Path(record), Path(out)
    done = prefetch(protocol, configuration(protocol, record_dir, compound, out_dir), lambda _line: None)
    where = (Path(compound) if protocol == "abfe" else Path("edges") / compound) / "prep"
    differing = 0
    for recorded in sorted((record_dir / where).iterdir()):
        differences = file_differences(recorded, out_dir / where / recorded.name)
        differing += bool(differences)
        print(f"{recorded.name}: " + ("the same" if not differences else "DIFFERS: " + "; ".join(differences)),
              flush=True)
    protein = "protein_prepared.pdb"
    if (record_dir / protein).exists() and (out_dir / protein).exists():
        same = (record_dir / protein).read_bytes() == (out_dir / protein).read_bytes()
        differing += not same
        print(f"{protein}: " + ("the same" if same else "DIFFERS: the text differs"))
    print(f"{compound}: {done}; files that differ: {differing}")
    return 1 if differing else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
