"""Where and with what else on the GPU a worker of a run failed to start with cudaErrorDevicesUnavailable (plan of
2026-12-07, RBFE TYK2 with GAFF 2.11: 10 complex legs; the same error once in the OpenFF run of 4eaee31). From the
log of the run (`<run>/cufep.log` and `<run>.log`) only, nothing is run: for every failure, the GPU of the worker that
failed (its index in the allocation line of its leg) and, on that GPU at that moment, the workers of every leg that was
running (the last allocation line of each leg before the failure), split by leg kind (complex legs have the grand
canonical moves of water and with them a CuPy context in every worker) and by backend (legs repeated on stock OpenMM
after a failure of the plugin). The same numbers at every other allocation line of a complex leg are the comparison:
how many workers a GPU had when a worker did start.

What it showed: no level of workers on the GPU of the failing worker separates failures from starts; the cause was in
the log of the MPS server of the run (GPU 0 at its limit of 60 client contexts, the stand-in of every worker leaving a
context on GPU 0: `spikes/m60_cupy_device_zero.py`).

    scripts/in_docker.sh python spikes/m59_gpu_unavailable.py runs/gaff_rbfe_tyk2_1c288b3 [runs/... ...]
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

ALLOC = re.compile(r"^(\d\d:\d\d:\d\d) (\S+/r\d+/(complex|solvent)): (\d+) worker\(s\) on GPU ([0-9x, ]+) \(")
END = re.compile(r"^(\d\d:\d\d:\d\d) (\S+/r\d+/(?:complex|solvent)) (finished|FAILED)")
ENDED = re.compile(r"^(\d\d:\d\d:\d\d) .*\((\S+/r\d+/(?:complex|solvent)) ended\)$")
FAIL = re.compile(r"^(\d\d:\d\d:\d\d) \[(\S+/r\d+/(?:complex|solvent))\] cuPotential run failed "
                  r"\((?:worker (\d+) failed "
                  r"to start: CUDARuntimeError: cudaErrorDevicesUnavailable|(.*CCMA))")
FAIL2 = re.compile(r"^(\d\d:\d\d:\d\d) (\S+/r\d+/(?:complex|solvent)) FAILED: WorkerError: worker (\d+) "
                   r"failed to start: CUDARuntimeError: cudaErrorDevicesUnavailable")


def gpus_of(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        part = part.strip()
        if "x" in part:
            g, n = part.split("x")
            out += [int(g)] * int(n)
        elif part:
            out.append(int(part))
    return out


def stamped(lines: list[str]) -> list[tuple[int, str]]:
    """(seconds from midnight of the first day, line) of the timed lines of one log, in the order of the log: a time
    earlier than the one before it is of the next day (review of cd337cf: sorted by the time of day alone, a worker
    that failed at 00:00:01 came before its assignment at 23:59:59 of the day before)."""
    out, day, last = [], 0, None
    for ln in lines:
        if not re.match(r"^\d\d:\d\d:\d\d ", ln):
            continue
        h, m, s = (int(x) for x in ln[:8].split(":"))
        t = 3600 * h + 60 * m + s
        if last is not None and t < last:
            day += 1
        last = t
        out.append((86400 * day + t, ln))
    return out


def events(run: Path):
    """The timed lines of the run's log and of the log of its command, merged in time. The run's log (cufep.log) is
    appended to by every command that runs the directory; the log of the command (``> RUN.log``) holds the last one
    alone, and its lines are also in the run's log: the days of the command's log are those of the last place where
    its first such line is in the run's log (review of fa29a2b: a run resumed the next day had its new lines laid over
    the day before)."""
    inner = stamped((run / "cufep.log").read_text().splitlines())
    outer_path = Path(f"{run}.log")
    if not outer_path.exists():
        return [ln for _t, ln in inner]
    outer = stamped(outer_path.read_text().splitlines())
    last = {}
    for t, ln in inner:
        last[ln] = t
    shift = next((last[ln] - t for t, ln in outer if ln in last), None)
    if shift is None:
        print(f"note: {outer_path} has no line of {run}/cufep.log; both are taken to begin the same day")
        shift = 0
    return [ln for _t, ln in sorted(inner + [(t + shift, ln) for t, ln in outer], key=lambda item: item[0])]


def main(run: Path) -> None:
    alloc: dict[str, tuple[str, list[int]]] = {}      # leg -> (time, gpus of its workers), legs running now
    stock: set[str] = set()                            # legs repeated on stock OpenMM
    seen_fail = set()
    rows, starts = [], []

    def load(exclude: str | None = None) -> dict[int, Counter]:
        per: dict[int, Counter] = {}
        for leg, (_t, gpus) in alloc.items():
            if leg == exclude:
                continue
            kind = leg.rsplit("/", 1)[1] + ("-stock" if leg in stock else "")
            for g in gpus:
                per.setdefault(g, Counter())[kind] += 1
        return per

    for ln in events(run):
        m = ALLOC.match(ln)
        if m:
            t, leg, kind, _n, text = m.groups()
            gpus = gpus_of(text)
            if kind == "complex" and leg not in alloc:
                per = load(exclude=leg)
                starts.append((t, leg, max(sum(per.get(g, Counter()).values()) + gpus.count(g) for g in set(gpus))))
            alloc[leg] = (t, gpus)
            continue
        m = FAIL.match(ln) or FAIL2.match(ln)
        if m:
            t, leg = m.group(1), m.group(2)
            if m.re is FAIL and m.group(4):
                stock.add(leg)                         # CCMA: the leg is repeated on stock OpenMM
                continue
            worker = int(m.group(3))
            if (t, leg) in seen_fail:
                continue
            seen_fail.add((t, leg))
            gpus = alloc.get(leg, ("", []))[1]
            g = gpus[worker] if worker < len(gpus) else None
            per = load()
            rows.append((t, leg, "stock" if leg in stock else "plugin", worker, g, dict(per.get(g, Counter())),
                         sum(per.get(g, Counter()).values())))
            if m.re is FAIL:
                stock.add(leg)                         # repeated on stock OpenMM after this failure
            continue
        m = END.match(ln) or ENDED.match(ln)
        if m:
            alloc.pop(m.group(2), None)
    print(f"== {run}")
    print("| time | leg | backend of the attempt | worker | GPU | workers on that GPU by leg kind | total |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")
    tot = [s[2] for s in starts]
    if tot:
        print(f"complex legs that took workers: {len(tot)}; the most workers on one of their GPUs as they started: "
              f"median {sorted(tot)[len(tot) // 2]}, largest {max(tot)}")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        main(Path(arg))
