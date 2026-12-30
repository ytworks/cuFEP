"""Bulk TIP3P NPT and GrandFEP local/whole-cell proposals on the same water box.

Use scripts/in_docker.sh --gpus 1 python spikes/rbfe_grand_bulk.py OUTPUT.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import openmm as mm
import openmm.unit as u
from m35_bulk_water_gcmc import build

from cufep.backends import get_backend
from cufep.sampling.gcmc import gcmc_spec, ghosts_off
from cufep.sampling.gcncmc import GrandCanonicalMover
from cufep.sampling.water_swap import REASONS
from cufep.workflow import positions_in_cell


def measure(seed):
    temp = 298.15 * u.kelvin
    system, top, x, box, centre = build("amber14/tip3p.xml", 3.8)
    backend = get_backend("cupotential")

    def context_for(source, offset, npt=False):
        prepared = backend.prepare_system(mm.XmlSerializer.clone(source))
        if npt:
            prepared.addForce(backend.make_isotropic_barostat(1. * u.bar, temp, 25, seed=seed + 1))
        integrator = backend.make_integrator(temp, 1 / u.picosecond, 4 * u.femtoseconds, seed=seed + offset)
        return backend.make_context(prepared, integrator, 0)

    ctx = context_for(system, 0, True)
    ctx.setPeriodicBoxVectors(*box)
    ctx.setPositions(x)
    mm.LocalEnergyMinimizer.minimize(ctx, 10., 500)
    ctx.setVelocitiesToTemperature(temp, seed)
    npt_volumes = []
    for _ in range(200):
        ctx.getIntegrator().step(250)
        npt_volumes.append(float(ctx.getState().getPeriodicBoxVolume().value_in_unit(u.nanometer**3)))
    last = ctx.getState(getPositions=True, getVelocities=True)
    box = last.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)
    x = last.getPositions(asNumpy=True).value_in_unit(u.nanometer)
    molecules = ctx.getMolecules()
    del ctx

    moves = gcmc_spec(system, top, x, box, [centre], 0.9, 0.5, 1, 298.15, 25.6, 1, 1, 0.3, -6.09,
                      0.030345, None, grandfep=True)
    moves.centre = centre
    moves.ncmc = dict(grandfep=True, steps_per_stage=40, switching_timestep_fs=4, stages=80)
    fixed = box * 0.996
    volume = float(np.linalg.det(fixed))
    n = len(moves.waters)
    ghosts = round((npt_volumes[-1] - volume) / moves.standard_volume_nm3)
    moves.ghosts = np.random.default_rng(seed).choice(n, ghosts, replace=False)
    ghosts_off(system, moves.waters[moves.ghosts].ravel())
    ctx = context_for(system, 2)
    ctx.setPeriodicBoxVectors(*fixed)
    ctx.setPositions(positions_in_cell(x, box, fixed, molecules))
    ctx.setVelocities(last.getVelocities(asNumpy=True))
    mover = GrandCanonicalMover(moves, ctx, seed + 3, mm.XmlSerializer.serialize(system), 4)
    data = dict(seed=seed, waters=n, ghosts=ghosts, fixed_volume_nm3=volume,
                npt_per_nm3=(n / np.array(npt_volumes)).tolist(), trials=[])
    for phase, attempts, steps in (("equilibration", 64, 800), ("production", 136, 6400)):
        for _ in range(attempts):
            ctx.getIntegrator().step(steps)
            trial = mover.attempt(None, equilibration=phase == "equilibration")["trial"]
            direction, accepted, work, probability, inside, count, full, reason = trial
            density = int(mover.on.sum()) / volume
            data["trials"].append(dict(phase=phase, box=bool(full), insert=bool(direction),
                                       accepted=bool(accepted), probability=float(probability), work=work,
                                       count=int(inside), steps=int(count), reason=REASONS[reason], per_nm3=density))
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=20261118)
    args = parser.parse_args()
    data = measure(args.seed)
    with args.output.open("x") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
