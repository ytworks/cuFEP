"""Whether a process that makes and destroys Contexts on GPU d (not 0) is left with a CUDA context on GPU 0 (issue #37,
plan of 2026-12-17, step 5).

Seen in the run of ejm_54 (runs/i37_diag_ejm_54/mps_log/1): every process of a complex leg connected a context on GPU 0
between the first and the second Context of its pre-equilibration (both on its own GPU), and kept it for its whole life,
also in production, where it does no GPU work. After a fatal GPU error on GPU 0 the MPS server takes no new client
there until every client of GPU 0 has left, so these processes held GPU 0 for every leg (4q of the A2A benchmark of
issue #34: 61 refused starts).

Per case, in a process of its own and without MPS, at each point: the GPUs on which nvidia-smi lists the process (every
kind of context) and whether the primary context of GPU 0 and of GPU d is active (cuDevicePrimaryCtxGetState).

* ``stock OpenMM as the pre-equilibration``: a Context of stock OpenMM (CUDA) on GPU d, destroyed, then another.
* ``plugin``: the same with the cuPotential backend.

    scripts/in_docker.sh --gpus 6,7 python spikes/m71_context_on_gpu_zero.py 1

The device given is a CUDA device number of the process (with --gpus 6,7: 1 is host GPU 7, 0 is host GPU 6).
"""
from __future__ import annotations

import ctypes
import gc
import multiprocessing as mp
import os
import subprocess
import sys


def state(cuda, device: int) -> int:
    flags, active = ctypes.c_uint(), ctypes.c_int()
    cuda.cuDevicePrimaryCtxGetState(device, ctypes.byref(flags), ctypes.byref(active))
    return active.value


def gpus_of_this_process() -> list[int]:
    """The CUDA device numbers (as this process numbers them) on which nvidia-smi lists this process."""
    uuids = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True,
                           text=True).stdout.split("\n")
    index = {line.split(", ")[1]: int(line.split(", ")[0]) for line in uuids if line.strip()}
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.split("\n")
    pid = str(os.getpid())
    return sorted(index[line.split(", ")[1]] for line in apps if line.strip() and line.split(", ")[0] == pid)


def water_box():
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u

    ff = app.ForceField("amber14/tip3p.xml")
    modeller = app.Modeller(app.Topology(), [])
    modeller.addSolvent(ff, boxSize=mm.Vec3(3.0, 3.0, 3.0) * u.nanometer)
    system = ff.createSystem(modeller.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                             constraints=app.HBonds)
    return system, modeller.positions


def case(name: str, device: int, queue) -> None:
    os.environ["CUDA_MPS_PIPE_DIRECTORY"] = "/tmp/cufep-no-mps"
    cuda = ctypes.CDLL("libcuda.so.1")
    cuda.cuInit(0)
    import openmm.unit as u

    from cufep.backends import get_backend

    def look() -> tuple:
        return {"listed on GPU": gpus_of_this_process(), "primary (0, d)": (state(cuda, 0), state(cuda, device))}

    states = {"before": look()}
    backend = get_backend("openmm" if name.startswith("stock") else "cupotential", precision="mixed",
                          platform="CUDA")
    system, positions = water_box()
    for k in (1, 2):
        integrator = backend.make_integrator(300 * u.kelvin, 1.0 / u.picosecond, 2.0 * u.femtoseconds, seed=k)
        context = backend.make_context(backend.prepare_system(system), integrator, device)
        context.setPositions(positions)
        integrator.step(10)
        energy = context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        states[f"with Context {k}"] = {**look(), "energy finite": bool(energy == energy)}
        del context, integrator
        gc.collect()
        if name.endswith("reset"):
            cudart = ctypes.CDLL("libcudart.so.13")
            reset = []
            for gpu in (0, device):
                if state(cuda, gpu):
                    reset.append((gpu, cudart.cudaSetDevice(gpu), cudart.cudaDeviceReset()))
            states[f"reset after Context {k} (gpu, cudaSetDevice, cudaDeviceReset)"] = reset
        states[f"after Context {k} is destroyed"] = look()
    queue.put((name, states))


def main() -> None:
    device = int(sys.argv[1])
    ctx = mp.get_context("spawn")
    print(f"GPU d = {device}")
    for name in ("stock OpenMM as the pre-equilibration", "plugin", "stock OpenMM, primary contexts reset"):
        q = ctx.Queue()
        p = ctx.Process(target=case, args=(name, device, q))
        p.start()
        p.join(300)
        name, states = q.get(timeout=5) if not q.empty() else (name, {"failed, exit code": p.exitcode})
        print(name)
        for point, value in states.items():
            print(f"  {point}: {value}")


if __name__ == "__main__":
    main()
