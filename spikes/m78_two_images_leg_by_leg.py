"""Two images on the same legs, run by the product from the same prepared files: whether their samples are the same,
their free energies, and their time per iteration (plan of 2026-12-20, checks B and C4).

Reads a directory of measurements ``DIR/NAME/{old,new}_rN/`` (``runs/configs/omm86_queue.sh``: each a run directory
of one leg alone, made by ``cufep run`` or ``cufep rbfe run`` from the prepared files of a recorded leg). For every
leg:

* the backend each image ran it on, its lambda windows and iterations;
* the samples of the old and the new image of each round side by side: every array the same, or the largest
  difference of the reduced potentials and the first iteration that differs;
* the free energy of the leg in each image (kcal/mol, with its standard error);
* the seconds per iteration of each round (``timing.json`` of the leg), the median of each image, and old over new.

The times are diagnostics of this machine and go nowhere but the terminal and ``spikes/out/``: no speed or run time
of the cuPotential plugin is written to a tracked file (``docs/LICENSING.md``). The script reports numbers; it
decides nothing.

    scripts/in_docker.sh python spikes/m78_two_images_leg_by_leg.py runs/omm86_speed [--times]
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

import numpy as np

KJ = 4.184


def leg_directory(run: Path) -> Path | None:
    found = sorted(run.glob("**/repeat_0/*/timing.json"))
    return found[0].parent if found else None


def numbers(run: Path) -> dict | None:
    leg = leg_directory(run)
    if leg is None or not (leg / "result.json").exists():
        return None
    timing = json.loads((leg / "timing.json").read_text())
    result = json.loads((leg / "result.json").read_text())
    dg = result.get("delta_g_decouple", result.get("delta_g"))
    return {"leg": leg, "backend": timing.get("backend"), "windows": timing["sampling"]["lambda_windows"],
            "iterations": timing["sampling"]["iterations"],
            "seconds_per_iteration": timing["sampling"]["seconds_per_iteration"],
            "dg": None if dg is None else dg / KJ, "dg_error": result.get("delta_g_error", float("nan")) / KJ}


def samples_differences(old: Path, new: Path) -> str:
    from cufep.sampling.storage import read_samples

    a, b = read_samples(old / "hrex"), read_samples(new / "hrex")
    differing = [key for key in a if hasattr(a[key], "shape")
                 and not (key in b and a[key].shape == b[key].shape and np.array_equal(a[key], b[key]))]
    if not differing:
        return f"the same ({', '.join(k for k in a if hasattr(a[k], 'shape'))})"
    if a["u"].shape != b["u"].shape:
        return f"other shapes of u: {a['u'].shape} and {b['u'].shape}"
    difference = np.abs(a["u"] - b["u"])
    rows = np.nonzero(difference.reshape(difference.shape[0], -1).max(axis=1) > 0)[0]
    first = int(rows[0]) if rows.size else -1
    return (f"differ ({', '.join(differing)}); u: largest difference {float(np.nanmax(difference)):.3e} kT, first "
            f"iteration that differs {first}")


def main(directory: str, *options: str) -> int:
    times = "--times" in options
    for leg in sorted(path for path in Path(directory).iterdir() if path.is_dir()):
        rounds = sorted({path.name.split("_r")[1] for path in leg.glob("*_r*") if path.is_dir()})
        got = {(arm, r): numbers(leg / f"{arm}_r{r}") for arm in ("old", "new") for r in rounds}
        done = {key: value for key, value in got.items() if value is not None}
        if not done:
            print(f"{leg.name}: no finished measurement")
            continue
        one = next(iter(done.values()))
        backends = {arm: sorted({v['backend'] for (a, _r), v in done.items() if a == arm}) for arm in ("old", "new")}
        print(f"{leg.name}: {one['windows']} lambda windows, {one['iterations']} iterations; backend old "
              f"{'/'.join(backends['old']) or '-'}, new {'/'.join(backends['new']) or '-'}")
        for r in rounds:
            old, new = got.get(("old", r)), got.get(("new", r))
            if old is None or new is None:
                print(f"  round {r}: not finished in both images")
                continue
            print(f"  round {r}: samples {samples_differences(old['leg'], new['leg'])}")
            print(f"  round {r}: free energy of the leg old {old['dg']:.3f} +- {old['dg_error']:.3f}, new "
                  f"{new['dg']:.3f} +- {new['dg_error']:.3f} kcal/mol (difference {new['dg'] - old['dg']:+.3f})")
        if times:
            per_arm = {arm: [v["seconds_per_iteration"] for (a, _r), v in sorted(done.items()) if a == arm]
                       for arm in ("old", "new")}
            for arm, values in per_arm.items():
                print(f"  seconds per iteration, {arm}: " + ", ".join(f"{v:.4f}" for v in values)
                      + (f"; median {statistics.median(values):.4f}" if values else ""))
            if per_arm["old"] and per_arm["new"]:
                ratio = statistics.median(per_arm["old"]) / statistics.median(per_arm["new"])
                print(f"  old over new (medians): {ratio:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
