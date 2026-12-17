"""Where the ligand turned in the replicas of the arms of a ligand, and whether the turns reached the coupled window
(plan of 2026-12-12, issue #34, work 2B): the numbers of :mod:`cufep.analysis.exchange_tracking` for every torsion
that the legs recorded (``sampling.record_torsions``), arm by arm, leg by leg, repeat by repeat. Reads only.

    scripts/in_docker.sh python spikes/m62_exchange_tracking.py LIGAND WELLS_RUN NAME=RUN_DIR [NAME=RUN_DIR ...]

The wells of every torsion are made once per leg, from the physical end of that leg in WELLS_RUN (the control):
its preliminary trajectory (the frames of the MD for the restraint of the complex legs after their discarded
part; the frames of the pre-equilibration of the solvent legs) and the configurations of the coupled window of
its production, of all repeats together; they are the same for every arm. (The preliminary frames of both legs
pooled, the first rule here, hid the wells of the ligand in water: a few frames of water beside thousands of
the complex.) These wells, fixed for the comparison, are not the wells in the result of a leg, which are those of
its own samples; the first table therefore holds, per leg and torsion, what the wells of the comparison are: the
control they come from, the leg, the axis (the bond and the four atoms of the torsion, atoms of the prepared
ligand), the period of the torsion (a whole turn over the number of times it turns into itself) and the source of
the borders (the trajectories and the numbers of their frames). Every angle is taken with the bonds of its
torsion joined across the periodic boundary (:func:`cufep.sampling.site.torsions_in_cell`).

Then for every arm (NAME=RUN_DIR): per leg and torsion, summed over the repeats, the crossings
between wells that one replica made, those made outside the coupled window and how many of them were carried to
it; per repeat the shares of the wells in the coupled window with the number of independent iterations; and
the spread of every torsion in the windows of the leg. Numbers without a verdict.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

from cufep.analysis.exchange_tracking import find_wells, torsion_angles, track_torsions
from cufep.sampling.restraint_md import read_trajectories
from cufep.sampling.site import TORSION_COLUMN
from cufep.sampling.storage import read_samples
from cufep.workflow import load_prepared

DEG = 180.0 / np.pi


def record_of(leg_dir: Path) -> dict | None:
    """The record of the torsions of a leg (site_record.json), None for a leg that recorded none."""
    file = leg_dir / "site_record.json"
    if not file.exists():
        return None
    record = json.loads(file.read_text())
    return record if "ligand_torsions" in record else None


#: the preliminary trajectory of each leg, from which (with the coupled window of its production) its wells come
PRELIMINARY = {"complex": "MD for the restraint after its discarded part", "solvent": "pre-equilibration"}


def preliminary_angles(run: Path, ligand: str) -> tuple[list, list, dict]:
    """The torsions of the ligand (atoms of the prepared ligand), their symmetry, and per leg the angles of the
    preliminary trajectories of all repeats of ``run`` (:data:`PRELIMINARY`), each in the cell of its frame."""
    lig_dir = run / ligand
    interactions = yaml.safe_load((run / "resolved_config.yaml").read_text())["restraints"]["interactions"]
    torsions = symmetry = None
    angles = {"complex": [], "solvent": []}
    for repeat in sorted(lig_dir.glob("repeat_*")):
        for leg in ("complex", "solvent"):
            record = record_of(repeat / leg)
            if record is None:
                continue
            torsions, symmetry = record["ligand_torsions"]["atoms"], record["ligand_torsions"]["symmetry"]
            prep = load_prepared(lig_dir / "prep", leg)
            quads = [[prep["ligand"][i] for i in quad] for quad in torsions]
            if leg == "complex" and (repeat / leg / "restraint_md").exists():
                md = read_trajectories(repeat / leg, int(interactions["trajectories"])).after(
                    float(interactions["discard_ns"]))
                angles[leg].append(torsion_angles(md.frames, md.frame_atoms, quads, md.boxes))
            elif leg == "solvent":
                with np.load(repeat / leg / "equil.npz") as eq:
                    angles[leg].append(torsion_angles(np.asarray(eq["frames"]), eq["frame_atoms"], quads,
                                                      eq["frame_boxes"]))
    if torsions is None:
        raise SystemExit(f"no leg of {run} recorded the torsions of {ligand} (sampling.record_torsions)")
    return torsions, symmetry, {leg: np.concatenate(a) if a else np.zeros((0, len(torsions)))
                                for leg, a in angles.items()}


def wells_rows(control: Path, torsions: list, symmetry: list[int], wells: dict, preliminary: dict, coupled: dict,
               of_leg: dict) -> list[dict]:
    """The wells the arms are compared by, a row per leg and torsion: the control they come from, the leg, the
    axis (the bond j-k and the torsion i-j-k-l, atoms of the prepared ligand), the period of the torsion, the
    wells and their borders, the source of the borders, and the shares of the wells among the angles they were
    made from."""
    rows = []
    for leg in ("complex", "solvent"):
        source = (f"{PRELIMINARY[leg]} ({len(preliminary[leg])} frames) and the coupled window of the production "
                  f"({len(coupled[leg])} configurations)")
        for t, (quad, n) in enumerate(zip(torsions, symmetry, strict=True)):
            well = wells[leg][t]
            shares = [float(np.mean(_shares(of_leg[leg][:, t], well) == w)) for w in range(len(well["centres"]))] \
                if len(of_leg[leg]) else []
            rows.append({"control": str(control), "leg": leg, "torsion": t,
                         "axis": f"{quad[1]}-{quad[2]} ({'-'.join(map(str, quad))})",
                         "period_deg": float(well["period"] * DEG), "symmetry": int(n),
                         "wells_deg": [float(c * DEG) for c in well["centres"]],
                         "borders_deg": [float(b * DEG) for b in well["borders"]], "borders_from": source,
                         "shares": shares})
    return rows


def tracked(leg_dir: Path, wells: list[dict]) -> list[dict] | None:
    """The numbers of every torsion of the production of one leg; None for a leg without the record or samples."""
    record = record_of(leg_dir)
    if record is None or not (leg_dir / "hrex").exists():
        return None
    samples = read_samples(leg_dir / "hrex")
    if "site" not in samples or "replica_states" in samples:
        return None
    columns = [i for i, name in enumerate(record["columns"]) if name.startswith(TORSION_COLUMN)]
    first = int(samples.get("attrs", {}).get("n_equilibration_iterations", 0))
    states = np.asarray(samples["states"])[first:]
    return track_torsions(np.asarray(samples["site"], dtype=float)[first:][:, :, columns], states, wells)


def spreads(leg_dir: Path, symmetry: list[int]) -> np.ndarray | None:
    """(lambda windows, torsions): the circular standard deviation (deg, on the circle of the torsion) of every
    torsion among the configurations sampled in each window over the production of one leg; None for a leg
    without the record or samples. A torsion with one well has no crossing to count; this says how far it moved
    in each window all the same."""
    record = record_of(leg_dir)
    if record is None or not (leg_dir / "hrex").exists():
        return None
    samples = read_samples(leg_dir / "hrex")
    if "site" not in samples or "replica_states" in samples:
        return None
    columns = [i for i, name in enumerate(record["columns"]) if name.startswith(TORSION_COLUMN)]
    first = int(samples.get("attrs", {}).get("n_equilibration_iterations", 0))
    angles = np.asarray(samples["site"], dtype=float)[first:][:, :, columns]           # iterations, windows, torsions
    n = np.asarray(symmetry, dtype=float)
    on_circle = angles * n                                   # (the circle of the torsion laid on a whole turn)
    length = np.hypot(np.sin(on_circle).mean(axis=0), np.cos(on_circle).mean(axis=0))
    return np.sqrt(-2.0 * np.log(np.clip(length, 1e-12, 1.0))) / n * DEG


def coupled_angles(run: Path, ligand: str, n_torsions: int) -> dict:
    """Per leg, the torsion angles of the configurations sampled in the coupled window over the production of all
    repeats of ``run`` (frames x torsions)."""
    out = {"complex": [], "solvent": []}
    for repeat in sorted((run / ligand).glob("repeat_*")):
        for leg in out:
            record = record_of(repeat / leg)
            if record is None or not (repeat / leg / "hrex").exists():
                continue
            samples = read_samples(repeat / leg / "hrex")
            if "site" not in samples or "replica_states" in samples:
                continue
            columns = [i for i, name in enumerate(record["columns"]) if name.startswith(TORSION_COLUMN)]
            first = int(samples.get("attrs", {}).get("n_equilibration_iterations", 0))
            out[leg].append(np.asarray(samples["site"], dtype=float)[first:][:, 0, columns])
    return {leg: np.concatenate(a) if a else np.zeros((0, n_torsions)) for leg, a in out.items()}


def main() -> None:
    ligand, wells_run = sys.argv[1], Path(sys.argv[2])
    arms = [(arg.split("=", 1)[0], Path(arg.split("=", 1)[1])) for arg in sys.argv[3:]]
    torsions, symmetry, preliminary = preliminary_angles(wells_run, ligand)
    coupled = coupled_angles(wells_run, ligand, len(torsions))
    # the wells of each leg: of the physical end of that leg in WELLS_RUN (its preliminary trajectory and the
    # coupled window of its production); the ligand in water and the bound ligand need not have the same wells
    of_leg = {leg: np.concatenate([preliminary[leg], coupled[leg]]) for leg in preliminary}
    wells = {leg: [find_wells(of_leg[leg][:, t], symmetry[t]) for t in range(len(torsions))] for leg in of_leg}
    print(f"# {ligand}: {len(torsions)} torsions; the wells of the comparison, the same for every arm, are those of "
          f"each leg of the control {wells_run}")
    print("| control | leg | torsion | axis (bond, and the atoms of the torsion; prepared ligand) | period (deg) | "
          "turns into itself | wells (deg) | borders (deg) | source of the borders | shares there |")
    print("|" + "---|" * 10)
    for row in wells_rows(wells_run, torsions, symmetry, wells, preliminary, coupled, of_leg):
        print("| " + " | ".join([
            row["control"], row["leg"], str(row["torsion"]), row["axis"], f"{row['period_deg']:.0f}",
            str(row["symmetry"]), ", ".join(f"{c:.0f}" for c in row["wells_deg"]) or "-",
            ", ".join(f"{b:.0f}" for b in row["borders_deg"]) or "-", row["borders_from"],
            _fractions(row["shares"])]) + " |")
    for name, run in arms:
        print(f"\n## {name} ({run})")
        for leg in ("complex", "solvent"):
            per_repeat = [tracked(repeat / leg, wells[leg]) for repeat in sorted((run / ligand).glob("repeat_*"))]
            per_repeat = [numbers for numbers in per_repeat if numbers is not None]
            if not per_repeat:
                print(f"{leg}: no record of the torsions")
                continue
            print(f"{leg} leg, {len(per_repeat)} repeat(s), {per_repeat[0][0]['occupancy']['iterations']} iterations "
                  "of production each:")
            print("  torsion  wells  crossings  outside the coupled window  carried to it  shares in the coupled "
                  "window per repeat (independent iterations)")
            for t in range(len(torsions)):
                rows = [numbers[t] for numbers in per_repeat]
                total = {key: sum(r[key] for r in rows) for key in (
                    "crossings", "crossings_outside_the_coupled_window", "arrivals")}
                shares = "; ".join(_fractions(r["occupancy"]["shares"]) + f" ({r['occupancy']['independent']:.0f})"
                                   for r in rows)
                print(f"  {t:7d}  {rows[0]['wells']:5d}  {total['crossings']:9d}  "
                      f"{total['crossings_outside_the_coupled_window']:26d}  {total['arrivals']:13d}  {shares}")
            wide = [s for s in (spreads(repeat / leg, symmetry) for repeat in sorted((run / ligand).glob("repeat_*")))
                    if s is not None]
            if wide and len({s.shape for s in wide}) == 1:
                mean = np.mean(wide, axis=0)                 # over the repeats (the same windows in each)
                print("  spread of each torsion (circular standard deviation, deg; mean of the repeats): in the "
                      "coupled window, the largest of any window (and that window), in the last window")
                for t in range(len(torsions)):
                    print(f"  {t:7d}  {mean[0, t]:6.1f}  {mean[:, t].max():6.1f} ({int(np.argmax(mean[:, t]))})  "
                          f"{mean[-1, t]:6.1f}")
            elif wide:
                print("  spread of each torsion in the coupled and in the last window (deg), repeat by repeat: "
                      + "; ".join("/".join(f"{s[0, t]:.0f}-{s[-1, t]:.0f}" for t in range(len(torsions)))
                                  for s in wide))


def _shares(angles: np.ndarray, well: dict) -> np.ndarray:
    """The sector of every angle (no cores: independent frames, not a trajectory of one replica)."""
    from cufep.analysis.exchange_tracking import wells_of_angles

    return np.array([wells_of_angles(np.array([a]), well)[0] for a in angles])


def _fractions(shares: list[float]) -> str:
    return "/".join(f"{s:.2f}" for s in shares) if shares else "-"


if __name__ == "__main__":
    main()
