"""Whether the replica exchange of an absolute leg with REST2 runs on the cuPotential plugin with the ligand in
GAFF 2.11 and in OpenFF 2.2.1 (plan of 2026-12-07): toluene in 3.2 nm of TIP3P as
`tests/gpu/test_gpu.py::rest2_leg` builds it (a dozen water atoms hot), the windows of that test, 10 iterations of 50
steps. Per force field: the largest force and
the energy of each state at the start on stock OpenMM (CUDA), and whether the plugin runs it, from the raw start and
from a start minimised on stock OpenMM. Reads nothing of the repository's runs; writes only into spikes/out/gaff/.

    scripts/in_docker.sh --gpus 0 python spikes/m58_gaff_rest2_on_the_plugin.py [REPEATS]
"""
from __future__ import annotations

import shutil
import sys
import traceback
from pathlib import Path

import numpy as np
import openmm as mm
import openmm.unit as u

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from conftest import build_hybrid_edge  # noqa: E402

from cufep.alchemy.factory import make_alchemical_system  # noqa: E402
from cufep.alchemy.schedule import fixed_schedule  # noqa: E402
from cufep.backends import get_backend  # noqa: E402
from cufep.sampling.hrex import ReplicaExchangeSampler  # noqa: E402
from cufep.sampling.states import set_state  # noqa: E402
from cufep.sampling.worker import LegSpec  # noqa: E402

OUT = Path("spikes/out/gaff/m58")


def leg(ligand_forcefield):
    system, pos, ligand, *_b, box = build_hybrid_edge(box_nm=3.2, ligand_forcefield=ligand_forcefield)
    alch = make_alchemical_system(system, ligand, rest2=True, rest2_atoms=list(range(len(ligand), len(ligand) + 12)))
    schedule = fixed_schedule(["discharge", "vanish"], {"discharge": 3, "vanish": 4}, rest2_scale=3.0)
    return alch, schedule, pos, box, ligand


def start_numbers(alch, schedule, pos, box, minimise: bool):
    be = get_backend("openmm")
    integ = be.make_integrator(300 * u.kelvin, 1 / u.picosecond, 4 * u.femtoseconds, seed=3)
    ctx = be.make_context(be.prepare_system(alch.system), integ, 0)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx.setPositions(pos)
    if minimise:
        set_state(ctx, schedule.states[0])
        mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
        pos = np.asarray(ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer))
    rows = []
    for state in schedule.states:
        set_state(ctx, state)
        st = ctx.getState(getEnergy=True, getForces=True)
        f = np.linalg.norm(st.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer), axis=1)
        rows.append((st.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole), f.max(), int(f.argmax())))
    return pos, rows


def run_plugin(alch, schedule, pos, box, ligand, where: Path):
    spec = LegSpec(name="m58", system_xml=mm.XmlSerializer.serialize(alch.system),
                   states=[s.to_dict() for s in schedule.states], n_atoms=alch.system.getNumParticles(),
                   backend="cupotential", temperature_K=300.0, pressure_bar=1.0, barostat="isotropic", timestep_fs=4.0,
                   steps_per_iteration=50, seed=3, frame_atoms=list(ligand))
    shutil.rmtree(where, ignore_errors=True)
    try:
        with ReplicaExchangeSampler(spec, where, devices=[0], log=lambda m: None) as s:
            s.initialize(pos, box)
            s.run(10, record_stride=2, checkpoint_stride=5)
        return "ran"
    except Exception as exc:  # noqa: BLE001
        return f"FAILED: {str(exc).splitlines()[0][:200]}"


def main():
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    OUT.mkdir(parents=True, exist_ok=True)
    for ff in ("openff-2.2.1", "gaff-2.11"):
        alch, schedule, pos, box, ligand = leg(ff)
        for minimise in (False, True):
            start, rows = start_numbers(alch, schedule, pos, box, minimise)
            print(f"{ff} {'minimised' if minimise else 'raw'} start: largest force per state (kJ/mol/nm, atom): "
                  + ", ".join(f"{f:.0f}@{i}" for _e, f, i in rows), flush=True)
            for k in range(repeats):
                outcome = run_plugin(alch, schedule, start, box, ligand, OUT / f"{ff}_{minimise}_{k}")
                print(f"  plugin run {k}: {outcome}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
