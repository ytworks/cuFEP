"""Whether the dummies of a hybrid change the physical ligand at an end: MD of the solvent leg of an edge at each end
with the ligand alone (the prepared end state), with the hybrid that keeps every bonded term of its dummies
(``alchemy.dummy_bonded_terms: all``) and with the hybrid with separated terms, and the distributions of the angles
and dihedrals of the physical atoms at the junctions in the three. Numbers, without a verdict: the mean of an angle
and the shares of a dihedral in ranges of 30 degrees, each from several independent MD runs (other seeds) with the
standard error from their spread, and the differences of the two hybrids from the ligand alone in standard errors
of the difference. A second set of runs of the ligand alone, with other seeds, is compared in the same way: what the
numbers are when nothing differs. (Standard errors from blocks of one run were too small here: two runs of the same
comparison disagreed, and equivalent atoms, such as the hydrogens of a methyl group, stay in one place for long.)

The check of item 3 of the plan of 2026-11-28 (issue #27) that the owner chose on 2026-11-29 in place of a relative
solvation cycle (cuFEP has no leg in the gas phase): if the dummies contribute a constant, the physical atoms of
the hybrid at an end have the distribution they have in the ligand alone.

The coordinates: for every junction of the end (bridge atom X with dummies, :mod:`cufep.rbfe.junctions`), among the
atoms of the ligand of that end (the core and its own unique atoms, which are physical there), the angles centred on
X and on each core atom R bonded to X, and the dihedrals about the bonds X-R.

    scripts/in_docker.sh --gpus 0 python spikes/m47_core_distributions.py RUN_DIR EDGE [NS] [OUT.json]

NS is the length of one run (1). Further arguments: the platform (CUDA), its device (0), the ps before the samples
(100) and the number of runs of each set (6).
"""
from __future__ import annotations

import json
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np


def coordinates_of(junctions: list[dict], bonds, physical: dict[str, set[int]]) -> dict[str, list[tuple]]:
    """Per end ("A", "B") the angles and dihedrals of the physical atoms of that end (``physical``: the atoms of its
    ligand) at its junctions, in atoms of the hybrid."""
    out: dict[str, list[tuple]] = {"A": [], "B": []}
    for junction in junctions:
        x = junction["bridge"]
        atoms = physical[junction["end"]]
        neighbours: dict[int, set[int]] = {}
        for i, j in bonds:
            if i in atoms and j in atoms:
                neighbours.setdefault(i, set()).add(j)
                neighbours.setdefault(j, set()).add(i)
        mine = set()
        for centre in (x, *junction["core_neighbours"]):
            for i, m in combinations(sorted(neighbours.get(centre, ())), 2):
                mine.add((i, centre, m))
        for r in junction["core_neighbours"]:
            for q in sorted(neighbours.get(r, set()) - {x}):
                for other in sorted(neighbours.get(x, set()) - {r}):
                    # one dihedral once, whichever of its two middle atoms is the bridge of a junction
                    mine.add(min((q, r, x, other), (other, x, r, q)))
        out[junction["end"]] += sorted(mine, key=lambda t: (len(t), t))
    return {end: list(dict.fromkeys(terms)) for end, terms in out.items()}


def values(positions: np.ndarray, atoms: tuple) -> float:
    """An angle (three atoms) or a dihedral (four) in degrees."""
    p = positions[list(atoms)]
    if len(atoms) == 3:
        a, b = p[0] - p[1], p[2] - p[1]
        return math.degrees(math.acos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1.0, 1.0)))
    b0, b1, b2 = p[1] - p[0], p[2] - p[1], p[3] - p[2]
    n1, n2 = np.cross(b0, b1), np.cross(b1, b2)
    return math.degrees(math.atan2(np.cross(n1, n2) @ b1 / np.linalg.norm(b1), n1 @ n2))


def statistics(runs: list[np.ndarray], dihedral: bool) -> list[tuple[str, float, float]]:
    """What is compared of a coordinate, as (name, value, standard error): the mean over independent runs of, for an
    angle, its mean (degrees) and, for a dihedral, the share of the samples in each of the twelve ranges of 30
    degrees (a dihedral has several wells, so its mean says little); the standard error from the spread of the
    runs."""
    def with_error(of) -> tuple[float, float]:
        each = [float(of(run)) for run in runs]
        return float(np.mean(each)), float(np.std(each, ddof=1) / math.sqrt(len(each)))

    if not dihedral:
        return [("mean", *with_error(np.mean))]
    return [(f"share of {low:+d} to {low + 30:+d}",
             *with_error(lambda v, low=low: np.mean((v >= low) & (v < low + 30)))) for low in range(-180, 180, 30)]


def run_md(system, positions, box, parameters: dict, atoms_of: list[list[int]], ns: float, platform: str, device: str,
           seed: int, before_ps: float = 100.0) -> np.ndarray:
    """MD of ``system`` at 298.15 K and 1 bar (4 fs, the constraints and masses of the prepared system); the
    coordinates ``atoms_of`` every ps after ``before_ps``: an array (samples, coordinates)."""
    import openmm as mm
    import openmm.unit as u

    system = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    system.addForce(mm.MonteCarloBarostat(1.0 * u.bar, 298.15 * u.kelvin, 25))
    integrator = mm.LangevinMiddleIntegrator(298.15 * u.kelvin, 1.0 / u.picosecond, 0.004 * u.picoseconds)
    integrator.setRandomNumberSeed(seed)
    properties = {"DeviceIndex": device, "Precision": "mixed"} if platform == "CUDA" else {}
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName(platform), properties)
    context.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in box])
    context.setPositions(positions)
    for name, value in parameters.items():
        if name in context.getParameters():
            context.setParameter(name, value)
    mm.LocalEnergyMinimizer.minimize(context, 10.0, 500)
    context.setVelocitiesToTemperature(298.15 * u.kelvin, seed + 1)
    integrator.step(int(round(before_ps * 250)))
    rows = []
    for _ in range(int(round(ns * 1000))):
        integrator.step(250)
        x = context.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
        rows.append([values(x, tuple(atoms)) for atoms in atoms_of])
    return np.array(rows)


def main(run_dir: str, edge: str, ns: str = "1", out: str | None = None, platform: str = "CUDA",
         device: str = "0", before_ps: str = "100", runs: str = "6") -> None:
    import openmm as mm

    from cufep.rbfe.hybrid import make_hybrid_system
    from cufep.rbfe.prep import load_end_states
    from cufep.rbfe.states import HybridState

    end = load_end_states(Path(run_dir) / "edges" / edge, "solvent")
    a, b = end["a"], end["b"]
    system_a, system_b = (mm.XmlSerializer.deserialize(x["system_xml"]) for x in (a, b))
    hybrids = {terms: make_hybrid_system(system_a, a["positions"], a["ligand"], system_b, b["positions"], b["ligand"],
                                         end["core_map"], dummy_bonded_terms=terms) for terms in ("all", "separated")}
    separated = hybrids["separated"]
    coordinates = coordinates_of(list(separated.junctions), separated.bonds,
                                 {"A": set(separated.atoms_a), "B": set(separated.atoms_b)})
    h_to_a = {h: i for i, h in separated.a_to_hybrid.items()}
    h_to_b = {h: j for j, h in separated.b_to_hybrid.items()}
    n_runs, length = int(runs), float(ns)
    report = {"edge": edge, "ns": length, "runs": n_runs, "junctions": list(separated.junctions), "ends": {}}
    compared_with_alone = ("ligand alone, other seeds", "hybrid, all", "hybrid, separated")
    for which, lam, alone, state, to_alone in (("A", 0.0, system_a, a, h_to_a), ("B", 1.0, system_b, b, h_to_b)):
        atoms = coordinates[which]
        if not atoms:
            continue
        in_alone = [[to_alone[h] for h in t] for t in atoms]
        in_hybrid = [list(t) for t in atoms]
        parameters = HybridState(lam).as_parameters()

        def of(system, positions, box, values_, indices, first_seed) -> list[np.ndarray]:
            return [run_md(system, positions, box, values_, indices, length, platform, device, first_seed + 2 * k,
                           float(before_ps)) for k in range(n_runs)]

        series = {"ligand alone": of(alone, state["positions"], state["box"], {}, in_alone, 11),
                  "ligand alone, other seeds": of(alone, state["positions"], state["box"], {}, in_alone, 1011)}
        for terms, hybrid in hybrids.items():
            series[f"hybrid, {terms}"] = of(hybrid.system, hybrid.positions, a["box"], parameters, in_hybrid, 11)
        print(f"== {edge}, end {which} (lambda {lam:g}), solvent leg, {n_runs} runs of {length:g} ns in each set. An "
              "angle: its mean in degrees; a dihedral: the share of the samples in a range of 30 degrees. For each "
              "set the number that differs most from the ligand alone, in standard errors of the difference")
        print("| atoms | " + " | ".join(f"{name}: what | difference ± se | in se" for name in compared_with_alone)
              + " |")
        print("|---|" + "---|" * (3 * len(compared_with_alone)))
        rows = []
        for k, t in enumerate(atoms):
            stats = {name: statistics([run[:, k] for run in runs_], len(t) == 4) for name, runs_ in series.items()}
            row = {"atoms": list(t), "alone": stats["ligand alone"]}
            cells = []
            for name in compared_with_alone:
                # a number whose runs do not spread in either set has no standard error to divide by (a range of a
                # dihedral that every run of both sets stays in, or stays out of): its difference is kept beside
                # the others (review of f3559f6: it was left out, also where one set stayed in a range in every run
                # and the other in another, a difference of the share of 1)
                compared, without_se = [], []
                for (what, v0, se0), (_what, v, se) in zip(stats["ligand alone"], stats[name]):
                    both = math.hypot(se, se0)
                    if both > 0:
                        compared.append((abs(v - v0) / both, what, v0, v - v0, both))
                    else:
                        without_se.append((abs(v - v0), what, v0, v - v0))
                row[name] = [list(c) for c in compared]
                row[name + ", no standard error"] = [list(c) for c in without_se]
                if compared:
                    ratio, what, v0, diff, both = max(compared)
                    cells += [what, f"{diff:+.3f} ± {both:.3f}", f"{diff / both:+.1f}"]
                else:
                    cells += ["-"] * 3
                if without_se and max(without_se)[0] > 0:
                    size, what, v0, diff = max(without_se)
                    cells[-1] += f"; no se: {what} {diff:+.3f}"
            rows.append(row)
            print(f"| {'-'.join(str(i) for i in t)} | " + " | ".join(cells) + " |", flush=True)
        report["ends"][which] = rows
        for name in compared_with_alone:
            ratios = [c[0] for r in rows for c in r[name]]
            without_se = [c for r in rows for c in r[name + ", no standard error"]]
            # the largest differences are those of every number, with or without a standard error
            every = [(c[1], abs(c[3])) for r in rows for c in r[name]] + [(c[1], c[0]) for c in without_se]
            angles = [size for what, size in every if what == "mean"]
            shares = [size for what, size in every if what != "mean"]
            largest = f"{max(ratios):.1f} se" if ratios else "none"
            print(f"   {name}: {len(ratios)} numbers compared in standard errors, of {len(rows)} coordinates; "
                  f"differences above 2 se: {sum(x > 2 for x in ratios)}, above 3 se: {sum(x > 3 for x in ratios)}, "
                  f"the largest {largest}; {len(without_se)} numbers without a standard error (no spread among the "
                  f"runs of either set), {sum(c[0] > 0 for c in without_se)} of them differ, by at most "
                  f"{max((c[0] for c in without_se), default=0.0):.3f}; over all numbers the largest difference of "
                  f"an angle {max(angles, default=0.0):.2f} degrees, of a share {max(shares, default=0.0):.3f}")
    if out:
        Path(out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
