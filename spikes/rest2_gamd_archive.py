"""Read the two archived #39 ABFE reports as a separate 5 ns reference, without rescoring."""

import csv
import hashlib
import math
import re
from pathlib import Path

from cufep.benchmarks.runner import STATISTICS, read_reference

# The complete resolved settings (staged, REST2 pocket 1.5, 5 ns, 3 repeats), raw predictions
# and published scores belong together. A newer or partial report cannot replace any of them.
FILES = ("resolved_config.yaml", "benchmark_report.csv", "benchmark_report.md")
ARCHIVE = {
    "tyk2": ("159288b15dcbf9499fccf79954c187cbf53959bb93effca19b40bb70dd48dbf3",
             "605bc83f4f882ef91a3b9dcf7ea3687673be22327ea4cb22daaf608a4405ff9f",
             "3be2fdb259d48e1adb1ab57cd4e47bc5314496a1836bc6e9199f1d6800115fd7"),
    "a2a": ("148c818bcc9fab2e19fa9e8265a8d4c9e30d0df56d42492411ac49181b519a5f",
            "811463b8b1e18bd7dbcaecc9c0dcf91bb21c813495d4bf1086ac72b0981cc41c",
            "1f923210ff0f8934b7caf0beb11cd8635af0aa6f462811627229d588d236e433"),
}


def _read(folder, target, name, digest):
    data = (folder / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{target}: {name} differs from the #39 archive")
    return data.decode()


def _scores(report, column=2):
    table = report.split("## Agreement with experiment\n", 1)[-1].split("\n## ", 1)[0]
    fields = {label: key for key, label in STATISTICS}
    out = {}
    for line in table.splitlines():
        cells = [cell.strip() for cell in line.split("|")]
        if len(cells) != 5 or cells[1] not in fields:
            continue
        key = fields[cells[1]]
        value, low, high = map(float, re.split(r" \[|, ", cells[column].removesuffix("]")))
        out["mae" if key == "mue" else key] = value
        if key in ("rmse", "centred_rmse", "kendall_tau"):
            out["tau_ci95" if key == "kendall_tau" else key + "_ci95"] = [low, high]
    if len(out) != len(fields) + 3:
        raise ValueError("missing stored statistics in #39 report")
    return out


def load_5ns(folder: Path, target: str) -> dict:
    """Return the archived binding energies in the order of the current input compounds."""
    try:
        _, predictions, report = (_read(folder, target, name, digest)
                                  for name, digest in zip(FILES, ARCHIVE[target], strict=True))
        reference = read_reference(target)
        raw = list(csv.DictReader(predictions.splitlines()))
        by_id = {row["ligand"]: row for row in raw}
        if len(raw) != len(by_id) or by_id.keys() != reference.keys():
            raise ValueError(f"{target}: different or duplicate compounds in #39")
        result = dict(label="REST2 5 ns (#39)", role="past", values=[], se=[], sd=[], metrics=_scores(report),
                      published=_scores(report, column=3))
        for name, expected in reference.items():
            row = by_id[name]
            if (row["n_repeats"] != "3" or float(row["exp"]) != expected["exp"]
                    or float(row["fepplus"]) != expected["fepplus"]):
                raise ValueError(f"{target}/{name}: repeats or experiment differ in #39")
            for key, field in (("values", "cufep"), ("se", "cufep_error"), ("sd", "cufep_std")):
                value = float(row[field])
                if not math.isfinite(value):
                    raise ValueError(f"{target}/{name}: invalid {field}")
                result[key].append(value)
        return result
    except (OSError, KeyError, TypeError, csv.Error) as exc:
        raise ValueError(f"{target}: incomplete #39 archive ({exc})") from exc
