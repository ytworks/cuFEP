"""Whether the GPU processing of the water moves (`cufep.sampling.relocation_mc.GpuStandIn`, CuPy) leaves a CUDA context
on GPU 0 when it works on another GPU (plan of 2026-12-07: the RBFE run of GAFF 2.11 on eight GPUs; the MPS server of
the run refused new contexts on GPU 0 at its limit of 60 while the other GPUs had 11 to 16, and nearly every worker of a
complex leg had a context on GPU 0 besides its own GPU). Per case, in a process of its own: whether the primary context
of GPU 0 and of the GPU worked on are active (cuDevicePrimaryCtxGetState) before and after `with cp.cuda.Device(n)`.

    scripts/in_docker.sh --gpus 0,7 python spikes/m60_cupy_device_zero.py 1

The device given is a CUDA device number of the process (with --gpus 0,7: 1 is host GPU 7). Without MPS (the process
uses no daemon), so the contexts are those of the process alone.
"""
from __future__ import annotations

import ctypes
import multiprocessing as mp
import os
import sys


def state(cuda, device: int) -> int:
    flags, active = ctypes.c_uint(), ctypes.c_int()
    cuda.cuDevicePrimaryCtxGetState(device, ctypes.byref(flags), ctypes.byref(active))
    return active.value


def case(name: str, device: int, queue) -> None:
    os.environ["CUDA_MPS_PIPE_DIRECTORY"] = "/tmp/cufep-no-mps"
    cuda = ctypes.CDLL("libcuda.so.1")
    cuda.cuInit(0)
    import cupy as cp

    before = (state(cuda, 0), state(cuda, device))
    if name == "use first":
        cp.cuda.Device(device).use()
    with cp.cuda.Device(device):
        cp.zeros(1).sum()
    inside = (state(cuda, 0), state(cuda, device))
    with cp.cuda.Device(device):
        cp.zeros(1).sum()
    queue.put((name, before, inside, (state(cuda, 0), state(cuda, device)), cp.cuda.runtime.getDevice()))


def main() -> None:
    device = int(sys.argv[1])
    ctx = mp.get_context("spawn")
    print(f"primary context active (GPU 0, GPU {device}): before / after the first block / after a second block; "
          "current device at the end")
    for name in ("as GpuStandIn does", "use first"):
        q = ctx.Queue()
        p = ctx.Process(target=case, args=(name, device, q))
        p.start()
        print(q.get(timeout=120))
        p.join()


if __name__ == "__main__":
    main()
