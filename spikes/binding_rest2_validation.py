"""Isolate the protein REST2 dispersion term at fixed coordinates on the TYK2 GPU probe."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import openmm as mm
import openmm.unit as u
import yaml

from cufep.backends import get_backend
from cufep.rbfe.config import RbfeConfig
from cufep.rbfe.leg import build_leg, hybrid_gcmc
from cufep.sampling.states import R_GAS, set_state
from cufep.validate import _hybrid_states


def compare(directory):
    """Return changes from window zero. Never write into the preparation or change a sampled system."""
    cfg = RbfeConfig.model_validate(yaml.safe_load((directory / "resolved_config.yaml").read_text()))
    edge = directory / "edges/ejm_31~ejm_46"
    if cfg.network.edges != [("ejm_31", "ejm_46")] or cfg.alchemy.topology != "hybrid" or cfg.sampling.gamd.enabled:
        raise ValueError("expected the TYK2 hybrid GPU probe")
    states = _hybrid_states(cfg, edge.name, "complex")
    if len(states) != 5 or states[2].rest2_scale != 1.5:
        raise ValueError("expected the five-state diagnostic grid with a REST2 peak of 1.5")
    temperature = cfg.thermodynamics.temperature_K
    positions = None
    ghosts = None
    table = {}
    for region in ("sidechains", "pocket"):
        cfg.sampling.rest2.region = region
        leg = build_leg(cfg, edge, "complex")
        moves = hybrid_gcmc(cfg, leg, "complex")
        if moves is None:
            raise ValueError("expected the GCMC probe")
        indices = moves.waters[moves.ghosts].tolist()
        if ghosts is not None and ghosts != indices:
            raise ValueError("different ghost waters for the two regions")
        ghosts = indices
        if not leg.hot_atoms:
            raise ValueError(f"{region}: no hot protein atoms")
        rows = []
        for backend, precision in (("openmm", "double"), ("cupotential", "mixed")):
            be = get_backend(backend, precision=precision, platform="CUDA")
            changes = {}
            for enabled in (True, False):
                system = mm.XmlSerializer.clone(leg.hybrid.system)
                nb, = (f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
                if not nb.getUseDispersionCorrection():
                    raise ValueError("dispersion correction is already disabled")
                nb.setUseDispersionCorrection(enabled)
                integrator = be.make_integrator(temperature * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds, seed=1)
                ctx = be.make_context(be.prepare_system(system, 0), integrator, 0)
                box = np.asarray(leg.prep["box"])
                ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in box])
                set_state(ctx, states[0])
                if positions is None:
                    ctx.setPositions(leg.prep["positions"])
                    mm.LocalEnergyMinimizer.minimize(ctx, 10, 2000)
                    positions = ctx.getState(getPositions=True).getPositions(asNumpy=True)
                ctx.setPositions(positions)
                for scale in (1.0, 1.01):
                    ctx.setPeriodicBoxVectors(*[mm.Vec3(*v) for v in box * scale])
                    energies = []
                    for state in states:
                        set_state(ctx, state)
                        e = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
                        energies.append(e / (R_GAS * temperature))
                    changes[enabled, scale] = np.asarray(energies) - energies[0]
                del ctx, integrator
            for scale in (1.0, 1.01):
                on, off = changes[True, scale], changes[False, scale]
                rows.append(dict(backend=backend, precision=precision, scale=scale, volume_ratio=scale**3,
                                 with_tail_kT=on.tolist(), without_tail_kT=off.tolist(),
                                 tail_contribution_kT=(on - off).tolist()))
        table[region] = dict(hot_protein_atoms=len(leg.hot_atoms), rows=rows)
    return dict(states=[s.to_dict() for s in states], temperature_K=temperature, regions=table,
                ghost_water_atoms=ghosts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="TYK2 rbfe-validation-* directory")
    parser.add_argument("output", type=Path, help="new JSON file")
    args = parser.parse_args()
    report = json.dumps(compare(args.directory), indent=2, allow_nan=False)
    with args.output.open("x") as stream:
        stream.write(report + "\n")
