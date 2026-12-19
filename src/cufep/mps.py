"""A private NVIDIA MPS daemon, so that several worker processes can share a GPU concurrently.

Without MPS, processes on the same GPU take turns. Small systems leave most of a modern GPU
idle, so running several replicas of a leg on one GPU at the same time raises the total
throughput (SOMD2 calls this the oversubscription factor).

cuFEP starts its own daemon with its own pipe directory and never attaches to a daemon that
was started by somebody else. If the daemon cannot be started, cuFEP runs one worker per
GPU, as without MPS.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

CONTROL = "nvidia-cuda-mps-control"


class MpsDaemon:
    """Handle of a running daemon; ``stop()`` shuts it down."""

    def __init__(self, directory: str, previous: dict[str, str | None]) -> None:
        self.directory = directory
        self._previous = previous
        self.running = True

    def stop(self) -> None:
        if not self.running:
            return
        self.running = False
        try:
            subprocess.run([CONTROL], input="quit\n", text=True, capture_output=True, timeout=60, env=os.environ.copy())
        except Exception:  # noqa: BLE001 - nothing more can be done at shutdown
            pass
        for key, value in self._previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        shutil.rmtree(self.directory, ignore_errors=True)


#: the directory of a run's output that keeps the logs of the MPS daemons of its runs, one numbered directory for
#: each start of a daemon (issue #37: the server's log names the clients of a device torn down after a fatal GPU
#: error by their process, and it was in a temporary directory that went with the container)
LOG_DIR = "mps_log"


def log_directory(out_dir) -> str:
    """A new directory for the logs of one daemon under ``out_dir/LOG_DIR``: the first number not taken. A
    ``LOG_DIR`` that is a link or no directory is not written into (OSError; the run refuses it before it writes
    anything, :func:`cufep.workflow.refuse_links_on_the_way`), nor is a numbered entry that is there: only a directory
    this call makes holds the logs."""
    base = os.path.abspath(os.path.join(os.fspath(out_dir), LOG_DIR))
    if os.path.islink(base) or (os.path.lexists(base) and not os.path.isdir(base)):
        raise OSError(f"{base} is a link or no directory")
    os.makedirs(base, exist_ok=True)
    n = 1
    while True:
        path = os.path.join(base, str(n))
        try:
            os.mkdir(path)
            return path
        except FileExistsError:
            n += 1


def start(log=print, out_dir=None) -> MpsDaemon | None:
    """Start a daemon for this process tree and point the environment at it.

    Must be called before any process of the run creates a CUDA context. Returns ``None``
    (and logs why) if MPS is not available. The daemon serves the GPUs this process can see;
    device indices stay the same. With ``out_dir`` (the output directory of the run) its logs are kept there
    (:func:`log_directory`); without, in its temporary directory, which goes when it stops.
    """
    if shutil.which(CONTROL) is None:
        log("NVIDIA MPS is not available (nvidia-cuda-mps-control not found): one worker per GPU")
        return None
    directory = tempfile.mkdtemp(prefix="cufep-mps-")
    keys = ("CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY")
    previous = {k: os.environ.get(k) for k in keys}
    os.environ["CUDA_MPS_PIPE_DIRECTORY"] = os.path.join(directory, "pipe")
    try:
        logs = os.path.join(directory, "log") if out_dir is None else log_directory(out_dir)
    except OSError as exc:
        # a record of the daemon, not a part of the calculation: told, and kept where it would be without it
        log(f"the logs of the MPS daemon cannot be kept in {out_dir} ({exc}); they are in {directory}/log until it "
            "stops")
        logs = os.path.join(directory, "log")
    os.environ["CUDA_MPS_LOG_DIRECTORY"] = logs
    for k in keys:
        os.makedirs(os.environ[k], exist_ok=True)
    env = os.environ.copy()
    try:
        done = subprocess.run([CONTROL, "-d"], capture_output=True, text=True, timeout=60, env=env)
        ok = done.returncode == 0
        why = (done.stderr or done.stdout).strip()
    except Exception as exc:  # noqa: BLE001
        ok, why = False, str(exc)
    if not ok:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        shutil.rmtree(directory, ignore_errors=True)
        log(f"NVIDIA MPS could not be started ({why[:200]}): one worker per GPU")
        return None
    # The server sees the GPUs of CUDA_VISIBLE_DEVICES; its clients number those GPUs 0, 1, ... in
    # that order, and a client that keeps the mask looks for its GPUs among the server's and finds
    # none (measured: server and client with CUDA_VISIBLE_DEVICES=5, CUDA_ERROR_NO_DEVICE; client
    # without the mask, the GPU 5). The processes of the run therefore drop the mask while the daemon
    # runs; their device numbers stay the CUDA device numbers of the run.
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        previous["CUDA_VISIBLE_DEVICES"] = os.environ.pop("CUDA_VISIBLE_DEVICES")
    if out_dir is not None and not logs.startswith(directory):
        log(f"the logs of the MPS daemon are kept in {logs}")
    return MpsDaemon(directory, previous)


def thread_percentage(factor: int) -> int | None:
    """CUDA_MPS_ACTIVE_THREAD_PERCENTAGE for a worker when ``factor`` workers share a GPU.

    NVIDIA recommends 200 / (number of processes) for OpenMM; the value is kept within 10-100.
    """
    if factor <= 1:
        return None
    return int(max(10, min(100, round(200.0 / factor))))
