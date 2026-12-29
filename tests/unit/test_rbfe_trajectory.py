"""Per-window trajectories follow the same committed HREX rows as their energies."""
import json
import struct
from types import SimpleNamespace

import h5py
import numpy as np
import openmm as mm
import openmm.app as app
import pytest
from click.testing import CliRunner

from cufep.cli import main
from cufep.rbfe.config import RbfeConfig
from cufep.sampling.hrex import ReplicaExchangeSampler
from cufep.sampling.states import AlchemicalState
from cufep.sampling.storage import ConditionsError, LegStorage, StorageError, read_samples, stored_layout
from cufep.sampling.trajectory import TrajectorySpec, export_trajectory
from cufep.sampling.worker import LegSpec


def _topology():
    top = app.Topology()
    chain = top.addChain()
    for _ in range(2):
        water = top.addResidue("HOH", chain)
        oxygen = top.addAtom("O", app.element.oxygen, water)
        for name in ("H1", "H2"):
            top.addBond(oxygen, top.addAtom(name, app.element.hydrogen, water))
    return top


def test_synchronised_export_after_truncation_and_mixing(tmp_path):
    hrex = tmp_path / "complex" / "hrex"
    store = LegStorage(hrex, 2, 2)
    gcmc = SimpleNamespace(waters=np.arange(6).reshape(2, 3))
    spec = TrajectorySpec.from_topology(2, _topology(), gcmc)
    store.check_conditions({"trajectory": spec.conditions()})
    store.set_meta(states=[{"lambda_hybrid": x} for x in [0., 1.]], iteration_ps=2.5)
    store.set_plan(2, 6)
    arrays = SimpleNamespace(pos=np.zeros((1, 2, 6, 3)), won=np.zeros((1, 2, 2)),
                             box=np.array([[np.eye(3) * 3, np.eye(3) * 4]]))

    def add(states, first):
        arrays.pos[0, 0] = first
        arrays.pos[0, 1] = first + 0.5
        arrays.won[0] = [[1, 0], [0, 1]]
        store.append(np.zeros((2, 2)), states, [27., 64.],
                     trajectory=spec.snapshot(store.n_iterations, arrays, 0, True))

    for i in range(6):
        add([1, 0], i)
    store.flush()
    store.truncate(3)  # two uncommitted frames remain on disk
    add([0, 1], 9.)
    store.close()
    out = tmp_path / "export"
    result = CliRunner().invoke(main, ["rbfe", "export-trajectory", str(hrex.parent), "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert app.PDBxFile(str(out / "topology.cif")).topology.getNumAtoms() == 6
    for w in range(2):
        records = [json.loads(line) for line in (out / f"window_{w:03d}.jsonl").read_text().splitlines()]
        assert [r["time_ps"] for r in records] == [5., 10.]
        assert [r["row"] for r in records] == [1, 3]
        assert [r["equilibration"] for r in records] == [True, False]
        assert [r["replica"] for r in records] == [1 - w, w]
        for r in records:
            assert r["state"] == r["lambda"] == w
            assert r["ghost_water_atoms"] == [gcmc.waters[1 - r["replica"]].tolist()]
        dcd = (out / f"window_{w:03d}.dcd").read_bytes()
        assert struct.unpack_from("<i", dcd, 8)[0] == 2
        # DCD positions are in Angstrom. Skip header/title/atom count records and each periodic unit cell.
        offset = 0
        for _ in range(3):
            offset += struct.unpack_from("<i", dcd, offset)[0] + 8
        for x, r in zip([1., 9.], records, strict=True):
            assert struct.unpack_from("<d", dcd, offset + 4)[0] == 10 * (3 + r["replica"])
            offset += 56
            assert struct.unpack_from("<f", dcd, offset + 4)[0] == 10 * (x + 0.5 * r["replica"])
            offset += 3 * (8 + 4 * 6)
    with pytest.raises(StorageError, match="already exists"):
        export_trajectory(hrex.parent, out)
    with h5py.File(stored_layout(hrex)[0][-1][0], "r+") as h5:
        del h5["trajectory"]
    with pytest.raises(StorageError, match="missing trajectory"):
        export_trajectory(hrex.parent, tmp_path / "partial")
    assert not (tmp_path / "partial").exists()


def test_recording_does_not_change_the_dynamics_and_survives_resume(tmp_path):
    system = mm.System()
    for _ in range(6):
        system.addParticle(12.)
    states = [AlchemicalState(lambda_sterics=v).to_dict() for v in (0., 1.)]
    recorded = TrajectorySpec.from_topology(2, _topology())

    def sampler(name, trajectory):
        spec = LegSpec(name="free", system_xml=mm.XmlSerializer.serialize(system), states=states, n_atoms=6,
                       backend="openmm", platform="CPU", cpu_threads=1, pressure_bar=None, barostat="none",
                       timestep_fs=2., steps_per_iteration=1, seed=11, trajectory=trajectory)
        return ReplicaExchangeSampler(spec, tmp_path / name, inline=True, log=lambda _: None)

    end = []
    for name, info in (("plain", None), ("all", recorded)):
        with sampler(name, info) as smp:
            smp.initialize(np.zeros((6, 3)), 3.0 * np.eye(3), velocities=np.zeros((6, 3)))
            smp.run(3, record_stride=0)
        with sampler(name, info) as smp:
            assert smp.restore()
            smp.run(3, record_stride=0)
            end.append(smp.current_configurations())
    for a, b in zip(*end, strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(read_samples(tmp_path / "plain")["states"], read_samples(tmp_path / "all")["states"])
    rows = []
    for part, *_ in stored_layout(tmp_path / "all")[0]:
        with h5py.File(part) as h5:
            if "trajectory" in h5:
                rows.extend(h5["trajectory/row"][:])
                assert "water_on" not in h5["trajectory"]
    assert rows == [1, 3, 5]
    for name, changed in (("plain", recorded), ("all", None)):
        with pytest.raises(ConditionsError, match="trajectory"):
            sampler(name, changed)


def test_trajectory_stride_is_a_whole_number_of_iterations():
    with pytest.raises(ValueError, match="trajectory_interval_ps"):
        RbfeConfig.model_validate({"system": {"protein": "p.pdb", "ligands": "l.sdf"},
                                   "sampling": {"trajectory_interval_ps": 3.}})
