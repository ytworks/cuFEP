"""Where the ligand turned in the replicas of the arms of a ligand, and whether the turns reached the coupled window
(plan of 2026-12-12, issue #34, work 2B): the numbers of :mod:`cufep.analysis.exchange_tracking` for every torsion
that the legs recorded (``sampling.record_torsions``), arm by arm, leg by leg, repeat by repeat. Reads only.

    scripts/in_docker.sh python spikes/m62_exchange_tracking.py LIGAND WELLS_RUN NAME=RUN_DIR [NAME=RUN_DIR ...]

The wells of every torsion are made once, from the preliminary trajectories of WELLS_RUN (the control): the
frames of the MD for the restraint of its complex legs after their discarded part, and the frames of the
pre-equilibration of its solvent legs, of all repeats together; they are the same for every arm and leg. Then for
every arm (NAME=RUN_DIR): per leg and torsion, summed over the repeats, the crossings between wells that one
replica made, those made outside the coupled window and how many of them were carried to it; and per repeat the
shares of the wells in the coupled window with the number of independent iterations. Numbers without a verdict.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import yaml

from cufep.alchemy.restraints import _dihedral
from cufep.analysis.exchange_tracking import find_wells, replica_series, track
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


def angles_of_frames(frames: np.ndarray, frame_atoms, quads) -> np.ndarray:
    """(frames, torsions): the torsion angles of frames that hold the atoms ``frame_atoms`` of the System."""
    where = {int(a): i for i, a in enumerate(frame_atoms)}
    q = np.array([[where[a] for a in quad] for quad in quads], dtype=int)
    return np.stack([_dihedral(frames[:, i], frames[:, j], frames[:, k], frames[:, m]) for i, j, k, m in q], axis=1)


def preliminary_angles(run: Path, ligand: str) -> tuple[list, list, dict]:
    """The torsions of the ligand (atoms of the prepared ligand), their symmetry, and per leg the angles of the
    preliminary trajectories of all repeats of ``run``."""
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
                angles[leg].append(angles_of_frames(md.frames, md.frame_atoms, quads))
            elif leg == "solvent":
                with np.load(repeat / leg / "equil.npz") as eq:
                    angles[leg].append(angles_of_frames(np.asarray(eq["frames"]), eq["frame_atoms"], quads))
    if torsions is None:
        raise SystemExit(f"no leg of {run} recorded the torsions of {ligand} (sampling.record_torsions)")
    return torsions, symmetry, {leg: np.concatenate(a) if a else np.zeros((0, len(torsions)))
                                for leg, a in angles.items()}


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
    by_replica = replica_series(np.asarray(samples["site"], dtype=float)[first:][:, :, columns], states)
    return [track(by_replica[:, :, t], states, wells[t]) for t in range(len(columns))]


def main() -> None:
    ligand, wells_run = sys.argv[1], Path(sys.argv[2])
    arms = [(arg.split("=", 1)[0], Path(arg.split("=", 1)[1])) for arg in sys.argv[3:]]
    torsions, symmetry, preliminary = preliminary_angles(wells_run, ligand)
    pooled = np.concatenate([preliminary["complex"], preliminary["solvent"]])
    wells = [find_wells(pooled[:, t], symmetry[t]) for t in range(len(torsions))]
    print(f"# {ligand}: {len(torsions)} torsions; wells from the preliminary trajectories of {wells_run} "
          f"({len(preliminary['complex'])} frames of the complex, {len(preliminary['solvent'])} of the ligand in "
          "water)")
    for t, (quad, n, well) in enumerate(zip(torsions, symmetry, wells, strict=True)):
        shares = {leg: [float(np.mean(_shares(preliminary[leg][:, t], well) == w)) for w in range(len(
            well["centres"]))] if len(preliminary[leg]) else [] for leg in preliminary}
        print(f"torsion {t} (atoms {'-'.join(map(str, quad))}, turns into itself {n} time(s) in a turn): wells at "
              + ", ".join(f"{c * DEG:.0f}" for c in well["centres"]) + " deg"
              + (", borders at " + ", ".join(f"{b * DEG:.0f}" for b in well["borders"]) if well["borders"] else "")
              + "; shares in the preliminary MD: complex " + _fractions(shares["complex"])
              + ", water " + _fractions(shares["solvent"]))
    for name, run in arms:
        print(f"\n## {name} ({run})")
        for leg in ("complex", "solvent"):
            per_repeat = [tracked(repeat / leg, wells) for repeat in sorted((run / ligand).glob("repeat_*"))]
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


def _shares(angles: np.ndarray, well: dict) -> np.ndarray:
    """The sector of every angle (no cores: independent frames, not a trajectory of one replica)."""
    from cufep.analysis.exchange_tracking import wells_of_angles

    return np.array([wells_of_angles(np.array([a]), well)[0] for a in angles])


def _fractions(shares: list[float]) -> str:
    return "/".join(f"{s:.2f}" for s in shares) if shares else "-"


if __name__ == "__main__":
    main()
