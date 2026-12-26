"""Keep the final w12 report on its original machine. Import only new summaries for comparison."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from rest2_gamd_jobs import CASES, INPUTS, MAIN, audit, check_inputs, same
from rest2_gamd_reference import saved
from rest2_gamd_report import markdown

from cufep.files import publish_new, publish_text


def freeze(preflight, history, image):
    """Use the GPU image's effective configurations even on a CPU-only host."""
    same(MAIN, preflight["main"], "main")
    same(INPUTS, preflight["inputs"], "inputs")
    check_inputs()
    audit(preflight["M"], preflight["A"], preflight["B"])
    past = {case: saved(case.split("/")[1], history, preflight["M"][case])
            for case in CASES if case.startswith("rbfe/")}
    return dict(preflight=preflight, image=image, history=past,
                full_sha256=hashlib.sha256((history / "full.json").read_bytes()).hexdigest())


def check_origin(frozen, origin):
    same(frozen["image"], origin["image"], "image")
    for key, value in frozen["preflight"].items():
        same(value, origin[key], key)


def compare(frozen, origin, groups):
    """No trajectory, sample, estimation or rescoring. Read the published combined RMSE."""
    check_origin(frozen, origin)
    same(CASES, [g["case"] for g in groups], "groups")
    for group in groups:
        case = group["case"]
        cfg = origin["B"][case]
        same(cfg["resolved"]["output"]["dir"], group["source"], f"{case}.output")
        if case not in frozen["history"]:
            continue
        prior = frozen["history"][case]
        same(origin["history"][case], group["history"], f"{case}.history")
        if group["history"]["rmse"] is not None:
            same(prior["rmse"], group["history"]["rmse"], f"{case}.saved_rmse")
        group["history"] = prior
        group["difference"] = None
        if group["problems"] or group["rmse"] is None or prior["problems"] or prior["rmse"] is None:
            continue
        names = cfg["names"]
        same(names, [r["id"] for r in group["rows"]], case)
        same(len(names), group["expected"], case)
        same([r["experiment"] for r in prior["rows"]], [r["experiment"] for r in group["rows"]], case)
        group["difference"] = group["rmse"] - prior["rmse"]
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", type=Path)
    mode.add_argument("--preview", type=Path, help="show saved comparisons while the new jobs run")
    mode.add_argument("--import-results", type=Path, help="directory with new origin.json and comparison.json")
    parser.add_argument("--image")
    parser.add_argument("--history", type=Path, default=Path("runs/rbfe_initial_3c78d37f317e"))
    args = parser.parse_args()
    if args.preflight:
        if not args.image:
            parser.error("--preflight needs --image")
        frozen = freeze(json.loads(args.preflight.read_text()), args.history, args.image)
        for case, entry in frozen["history"].items():
            print(case, entry["rmse"], entry["problems"])
        if not publish_new(args.record, json.dumps(frozen, allow_nan=False, indent=2)):
            parser.error("record already exists")
        return
    from rest2_gamd_accuracy import build, export

    root = args.import_results or args.preview
    frozen = json.loads(args.record.read_text())
    origin = json.loads((root / "origin.json").read_text())
    check_origin(frozen, origin)
    groups = [] if args.preview else compare(frozen, origin, json.loads((root / "comparison.json").read_text()))
    dest = root / ("preview" if args.preview else "local")
    dest.mkdir(exist_ok=True)
    report = build(frozen, origin, groups, args.history, root)
    export(dest, report)
    if groups:
        publish_text(dest / "comparison.json", json.dumps(groups, indent=2, allow_nan=False))
        summary = "\n\n".join(report["intro"])
        publish_text(dest / "comparison.md", "[化合物別 ΔG、順位相関、チャート](accuracy.html)　"
                     + "[化合物別の表](ligands.md)\n\n" + summary
                     + "\n\n[補足資料　RBFE の ΔΔG](edges/accuracy.html)\n\n" + markdown(groups))


if __name__ == "__main__":
    main()
