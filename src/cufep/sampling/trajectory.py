"""Sparse all-window snapshots stored alongside their HREX energy rows.

Coordinates and masks are by replica. The state of each replica is the
pre-exchange permutation in the same segment's states dataset. Only rows
committed in the manifest are visible, including after a partial truncation.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import zlib
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from cufep.sampling.storage import StorageError, equilibration_boundary, open_samples, stored_layout


@dataclass(frozen=True)
class TrajectorySpec:
    stride: int
    topology_json: bytes
    topology_sha256: str

    @classmethod
    def from_topology(cls, stride, topology, gcmc=None, hybrid_bonds=()):
        """Keep atom order and the GCMC water index, including all dummy atoms."""
        bonds = {tuple(sorted((a.index, b.index))) for a, b in topology.bonds()}
        bonds.update(tuple(sorted((int(i), int(j)))) for i, j in hybrid_bonds)
        table = {
            "chains": [c.id for c in topology.chains()],
            "residues": [(r.name, r.chain.index, r.id, r.insertionCode) for r in topology.residues()],
            "atoms": [(a.name, a.element.symbol if a.element else None, a.residue.index) for a in topology.atoms()],
            "bonds": sorted(bonds),
            "waters": [] if gcmc is None else np.asarray(gcmc.waters, dtype=int).tolist(),
        }
        data = json.dumps(table, separators=(",", ":")).encode()
        return cls(stride, data, hashlib.sha256(data).hexdigest())

    def conditions(self):
        return {"stride": self.stride, "topology_sha256": self.topology_sha256}

    def snapshot(self, row, arrays, current, has_ghosts):
        """Copy from the completed buffer before workers can reuse it."""
        if (row + 1) % self.stride:
            return None
        # A restart needs the checksum, but only the first frame ever writes the topology.
        topology = zlib.compress(self.topology_json, level=1) if row + 1 == self.stride else None
        return (row, np.array(arrays.pos[current], dtype="f4"), np.array(arrays.box[current], dtype="f8"),
                arrays.won[current] > 0.5 if has_ghosts else None, topology)


def write_snapshots(h5, frames):
    """Part of the same commit as the energies. Avoid stacking a checkpoint's worth of coordinates."""
    group = h5.create_group("trajectory")
    group.create_dataset("row", data=np.array([frame[0] for frame in frames], dtype="i8"))
    if frames[0][4] is not None:
        group.create_dataset("topology_zlib", data=np.frombuffer(frames[0][4], dtype="u1"))
    for key, index in (("positions_nm", 1), ("box_nm", 2), ("water_on", 3)):
        first = frames[0][index]
        if first is None:
            continue
        ds = group.create_dataset(key, shape=(len(frames), *first.shape), dtype=first.dtype,
                                  chunks=(1, 1, *first.shape[1:]), compression="lzf", shuffle=True)
        for i, frame in enumerate(frames):
            ds[i] = frame[index]


def _topology(group, expected):
    import openmm.app as app

    data = zlib.decompress(group["topology_zlib"][:].tobytes())
    if hashlib.sha256(data).hexdigest() != expected:
        raise StorageError("trajectory topology differs from the recorded atom order")
    table = json.loads(data)
    top = app.Topology()
    chains = [top.addChain(c) for c in table["chains"]]
    residues = [top.addResidue(n, chains[c], i, code) for n, c, i, code in table["residues"]]
    atoms = [top.addAtom(n, app.Element.getBySymbol(e) if e else None, residues[r]) for n, e, r in table["atoms"]]
    for i, j in table["bonds"]:
        top.addBond(atoms[i], atoms[j])
    return top, np.asarray(table["waters"], dtype=int)


def _snapshots(parts, info):
    """Yield each committed frame in order, without loading a whole trajectory into memory."""
    start, stride = 0, int(info["stride"])
    top = waters = None
    for path, count, _, _ in parts:
        stop = start + count
        first = (start // stride + 1) * stride - 1
        if first < stop:
            with open_samples(path) as h5:
                if "trajectory" not in h5:
                    raise StorageError(f"{path}: missing trajectory")
                group = h5["trajectory"]
                if top is None:
                    top, waters = _topology(group, info["topology_sha256"])
                for i, row in enumerate(range(first, stop, stride)):
                    if i >= len(group["row"]) or group["row"][i] != row:
                        raise StorageError(f"{path}: missing trajectory frame at row {row}")
                    states = h5["states"][row - start]
                    if not np.array_equal(np.sort(states), np.arange(len(states))):
                        raise StorageError(f"{path}: invalid state permutation at row {row}")
                    on = group["water_on"][i] if len(waters) else None
                    if on is not None and on.shape != (len(states), len(waters)):
                        raise StorageError(f"{path}: water mask disagrees with trajectory topology")
                    yield row, top, waters, states, group["positions_nm"][i], group["box_nm"][i], on
        start = stop


def export_trajectory(leg, output):
    """Write one DCD and one frame index per window, plus the common hybrid topology."""
    import openmm as mm
    import openmm.app as app
    import openmm.unit as unit

    parts, attrs = stored_layout(Path(leg) / "hrex")
    info = (attrs.get("conditions") or {}).get("trajectory")
    if not info or sum(part[1] for part in parts) < info["stride"]:
        raise StorageError(f"{leg}: no stored all-window trajectory (sampling.trajectory_interval_ps)")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise StorageError(f"{output} already exists. Choose a new directory")
    boundary = equilibration_boundary(attrs, leg)
    if boundary is None:
        raise StorageError(f"{leg}: these samples do not record the end of equilibration")
    windows = attrs.get("states") or []
    if not windows or any(not isinstance(w, dict) or w.get("lambda_hybrid") is None for w in windows):
        raise StorageError(f"{leg}: the stored windows must record lambda_hybrid for an RBFE trajectory")
    output.parent.mkdir(parents=True, exist_ok=True)
    dt, stride = float(attrs["iteration_ps"]), int(info["stride"])
    writers, frames = [], 0
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        with ExitStack() as files:
            for row, top, waters, states, xyz, boxes, on in _snapshots(parts, info):
                if len(states) != len(windows):
                    raise StorageError(f"{leg}: trajectory state count differs from the stored windows at row {row}")
                for state, replica in enumerate(np.argsort(states)):
                    box = tuple(mm.Vec3(*v) for v in boxes[replica]) * unit.nanometer
                    if not frames:
                        top.setPeriodicBoxVectors(box)
                        if state == 0:
                            with (Path(tmp) / "topology.cif").open("w") as fh:
                                app.PDBxFile.writeFile(top, xyz[replica] * unit.nanometer, fh)
                        stem = Path(tmp) / f"window_{state:03d}"
                        dcd = files.enter_context(stem.with_suffix(".dcd").open("wb"))
                        index = files.enter_context(stem.with_suffix(".jsonl").open("w"))
                        writers.append((app.DCDFile(dcd, top, dt * unit.picosecond, stride, stride), index))
                    writer, index = writers[state]
                    writer.writeModel(xyz[replica] * unit.nanometer, periodicBoxVectors=box)
                    ghosts = [] if on is None else waters[~on[replica]].tolist()
                    meta = {"row": row, "time_ps": (row + 1) * dt, "replica": int(replica), "state": state,
                            "lambda": windows[state]["lambda_hybrid"], "ghost_water_atoms": ghosts,
                            "equilibration": row < boundary}
                    index.write(json.dumps(meta, allow_nan=False) + "\n")
                frames += 1
        Path(tmp).rename(output)
    return frames, len(writers)
