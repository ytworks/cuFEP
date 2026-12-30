"""Compare ordinary NPT and Water-Swap on OpenMM's pre-equilibrated POPC patch.

    scripts/in_docker.sh --gpus 0 python spikes/rbfe_water_membrane.py --output runs/water-popc.json

The two runs start at the same configuration with identical barostat and
integrator seeds. Report distributions and block means without a verdict.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import openmm as mm
import openmm.unit as u
from m0_04_membrane_barostat import N_LIPIDS_PER_LEAFLET, build

from cufep.sampling.swap_spec import water_swap_spec
from cufep.sampling.water_swap import WaterSwapMover
from cufep.steps import md_steps


def measure(args):
    temp, dt = 298.15, 4
    topology, pos, system = build()
    # A lipid headgroup defines a site at the water interface for both arms.
    phosphates = [a for a in topology.atoms() if a.element.symbol == "P"]
    centre = phosphates[0]
    box = np.array(topology.getPeriodicBoxVectors().value_in_unit(u.nanometer))
    # OpenMM's patch starts with the two leaflets separated along z within one cell.
    indices = [a.index for a in phosphates]
    initial_z = np.asarray(pos.value_in_unit(u.nanometer))[indices, 2] / box[2, 2]
    lower = initial_z < 0.5
    if lower.sum() != N_LIPIDS_PER_LEAFLET or (~lower).sum() != N_LIPIDS_PER_LEAFLET:
        raise ValueError("unexpected POPC leaflet assignment")
    choice = SimpleNamespace(center_atom=f"P:{centre.residue.id}:{centre.name}", radius_nm=0.85,
                             switching_timestep_fs=args.switching_timestep_fs,
                             interval_ps=args.interval_ps, stages=args.stages, steps_per_stage=args.steps_per_stage)
    spec = water_swap_spec(choice, {"topology": topology, "box": box, "protein": [centre.index],
                                   "input_chains": {centre.residue.chain.id: "P"}})
    barostat = mm.MonteCarloMembraneBarostat
    piston = barostat(1., 0., temp, barostat.XYIsotropic, barostat.ZFree, 25)
    piston.setRandomNumberSeed(args.seed)
    system.addForce(piston)
    platform = mm.Platform.getPlatformByName(args.platform)
    props = {"Precision": "mixed"} if args.platform == "CUDA" else {"Threads": "2"}
    interval = md_steps(args.interval_ps, dt)
    result = {"seed": args.seed, "temperature_K": temp, "timestep_fs": dt, "site_atom_index": centre.index,
              "interval_steps": interval, "stages": spec.stages}
    for arm in ("npt", "water_swap"):
        integ = mm.LangevinMiddleIntegrator(temp, 1., dt * 0.001)
        integ.setRandomNumberSeed(args.seed + 1)
        ctx = mm.Context(system, integ, platform, props)
        ctx.setPositions(pos)
        ctx.applyConstraints(1e-6)
        ctx.setVelocitiesToTemperature(temp, args.seed + 2)
        mover = WaterSwapMover(ctx, spec.waters, spec.centre, temp, args.seed + 3,
                                reference_volume_nm3=spec.reference_volume_nm3, timestep_fs=dt,
                                switching_timestep_fs=spec.switching_timestep_fs,
                                stages=spec.stages, steps_per_stage=spec.steps_per_stage, grandfep=args.grandfep)
        result["grandfep"] = args.grandfep
        result.update(switching_timestep_fs=1000 * mover.dt, steps_per_stage=mover.steps_per_stage)
        rows, reasons = [], Counter()
        z = initial_z.copy()
        for _ in range(args.attempts):
            integ.step(interval)
            if arm == "water_swap":
                reasons[mover.attempt().reason] += 1
            state = ctx.getState(getPositions=True, getEnergy=True)
            cell = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
            xyz = state.getPositions(asNumpy=True).value_in_unit(u.nanometer)
            area = np.linalg.norm(np.cross(*cell[:2]))
            volume = np.linalg.det(cell)
            radius = spec.radius_nm * np.cbrt(volume / spec.reference_volume_nm3)
            count = mover._inside(xyz, cell, radius).sum()
            # Unwrap each phosphate between observations in fractional coordinates.
            # A minimum image between leaflet centres could measure the water layer.
            dz = xyz[indices, 2] / cell[2, 2] - z
            z += dz - np.rint(dz)
            thickness = cell[2, 2] * (z[~lower].mean() - z[lower].mean())
            rows.append([area / N_LIPIDS_PER_LEAFLET, volume / area, volume, count,
                         state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole), thickness])
        del mover, ctx, integ
        rows = np.array(rows)
        if not np.isfinite(rows).all():
            raise ValueError(f"non-finite values during {arm}")
        retained = rows[args.attempts // 5:]
        blocks = np.array_split(retained, min(5, len(retained)))
        result[arm] = {"columns": ["area_per_lipid_nm2", "height_nm", "volume_nm3", "occupancy", "energy_kj_mol",
                                   "phosphate_thickness_nm"],
                       "rows": rows.tolist(), "outcomes": dict(reasons),
                       "retained_mean": retained.mean(axis=0).tolist(),
                       "block_means": [b.mean(axis=0).tolist() for b in blocks],
                       "occupancy_histogram": dict(Counter(map(int, retained[:, 3])))}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("CUDA", "CPU"), default="CUDA")
    parser.add_argument("--grandfep", action="store_true", help="Run the reference 80-stage, 4 fs water switch")
    parser.add_argument("--attempts", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--interval-ps", type=float, default=25.6)
    parser.add_argument("--stages", type=int, default=80)
    parser.add_argument("--steps-per-stage", type=int)
    parser.add_argument("--switching-timestep-fs", type=float, choices=(1., 2., 4.))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.attempts < 1 or args.interval_ps <= 0:
        parser.error("attempts and interval-ps must be positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = measure(args)
    with args.output.open("x") as fh:
        json.dump(data, fh, indent=2, allow_nan=False)
