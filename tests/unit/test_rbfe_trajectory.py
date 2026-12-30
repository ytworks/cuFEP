"""Per-window trajectories follow the same committed HREX rows as their energies."""
import json
import struct
from types import SimpleNamespace
from unittest.mock import Mock

import h5py
import numpy as np
import openmm as mm
import openmm.app as app
import pytest
from click.testing import CliRunner

from cufep.cli import main
from cufep.rbfe.config import RbfeConfig
from cufep.sampling.hrex import ReplicaExchangeSampler, SamplerError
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


@pytest.mark.parametrize("missing", ["equilibration", "lambda_hybrid", "timestep_fs", "steps_per_iteration"])
def test_export_refuses_unknown_frame_metadata_before_creating_the_directory(tmp_path, missing):
    leg = tmp_path / "complex"
    store = LegStorage(leg / "hrex", 1, 1)
    spec = TrajectorySpec.from_topology(1, _topology())
    conditions = {"trajectory": spec.conditions(), "timestep_fs": 4., "steps_per_iteration": 625}
    conditions.pop(missing, None)
    store.check_conditions(conditions)
    store.set_meta(states=[{} if missing == "lambda_hybrid" else {"lambda_hybrid": 0.}], iteration_ps=2.5)
    if missing != "equilibration":
        store.set_plan(0, 1)
    arrays = SimpleNamespace(wrapped=np.zeros((1, 6, 3)), box=np.array([[3 * np.eye(3)]]))
    store.append(np.zeros((1, 1)), [0], [27.], trajectory=spec.snapshot(0, arrays, 0, False))
    store.close()
    out = tmp_path / "new" / "windows"
    with pytest.raises(StorageError, match=missing):
        export_trajectory(leg, out)
    assert not out.parent.exists()
    if missing == "equilibration":
        manifest = leg / "hrex" / "manifest.json"
        data = json.loads(manifest.read_text())
        del data["attrs"]["n_equilibration_iterations"]
        manifest.write_text(json.dumps(data))
        with pytest.raises(StorageError, match="equilibration"):
            export_trajectory(leg, out)
        # A zero boundary without a plan is known for a finished legacy run.
        (leg / "result.json").write_text("{}")
        assert export_trajectory(leg, out) == (1, 1)
        assert not json.loads((out / "window_000.jsonl").read_text())["equilibration"]


@pytest.mark.parametrize("field,bad", [("iteration_ps", None), ("iteration_ps", True), ("iteration_ps", np.inf),
                                       ("timestep_fs", True), ("steps_per_iteration", True), ("stride", True)])
def test_export_refuses_corrupt_clock_before_creating_the_directory(tmp_path, monkeypatch, field, bad):
    from cufep.sampling import trajectory

    info = {"stride": 1}
    conditions = {"trajectory": info, "timestep_fs": 1., "steps_per_iteration": 1000}
    attrs = {"conditions": conditions, "iteration_ps": 1., "states": [{"lambda_hybrid": 0.}],
             "n_equilibration_iterations": 0, "n_planned_iterations": 1}
    if field == "steps_per_iteration":
        attrs["iteration_ps"] = .001
    target = info if field == "stride" else attrs if field == "iteration_ps" else conditions
    target[field] = bad
    monkeypatch.setattr(trajectory, "stored_layout", lambda _: ([(None, 1, 0, 0)], attrs))
    with pytest.raises(StorageError, match=field):
        export_trajectory(tmp_path, tmp_path / "new" / "frames")
    assert not (tmp_path / "new").exists()


def test_legacy_wrapping_keeps_the_virtual_site_with_its_water():
    from cufep.sampling.trajectory import _legacy_context

    top = app.Topology()
    water = top.addResidue("HOH", top.addChain())
    oxygen = top.addAtom("O", app.element.oxygen, water)
    for name in ("H1", "H2"):
        top.addBond(oxygen, top.addAtom(name, app.element.hydrogen, water))
    top.addAtom("M", None, water)
    ctx = _legacy_context(top)
    ctx.setPeriodicBoxVectors(*np.eye(3) * 3.)
    xyz = np.array([[2.98, 1., 1.], [3.06, 1., 1.05], [3.06, 1., .95], [2.995, 1., 1.]])
    ctx.setPositions(xyz)
    x = ctx.getState(getPositions=True, enforcePeriodicBox=True).getPositions(asNumpy=True)
    np.testing.assert_allclose(x.value_in_unit(mm.unit.nanometer), xyz - [3., 0., 0.])


def test_trajectory_is_not_sent_to_workers_and_the_controller_keeps_it(monkeypatch):
    from cufep.sampling import hrex

    trajectory = TrajectorySpec.from_topology(2, _topology())
    controller = LegSpec("complex", "", [], 6, trajectory=trajectory)
    ctx = Mock()
    ctx.Pipe.return_value = (Mock(), Mock())
    hrex._Process(ctx, controller, None, {}, 1)
    sent = ctx.Process.call_args.kwargs["args"][1]
    assert sent.trajectory is None
    worker = Mock()
    monkeypatch.setattr(hrex, "ReplicaWorker", worker)
    hrex._Inline(controller, None, Mock(), 1)
    assert worker.call_args.args[0].trajectory is None
    assert controller.conditions()["trajectory"] == trajectory.conditions()


def test_window_precalculation_does_not_build_the_hrex_trajectory():
    from cufep.rbfe.leg import HybridLeg, hybrid_leg_spec

    config = RbfeConfig.model_validate({"system": {"protein": "p.pdb", "ligands": "l.sdf"},
                                        "sampling": {"trajectory_interval_ps": 5.}})
    system = mm.System()
    for _ in range(6):
        system.addParticle(12.)
    built = HybridLeg(SimpleNamespace(system=system, bonds=[]), mm.XmlSerializer.serialize(system),
                      {"topology": _topology()}, [], [], "isotropic", {}, {})
    pool = hybrid_leg_spec(config, built, None, "solvent", "test", [], "openmm", 4., 625)
    assert pool.trajectory is None


def test_synchronised_export_after_truncation_and_mixing(tmp_path):
    hrex = tmp_path / "complex" / "hrex"
    store = LegStorage(hrex, 2, 2)
    gcmc = SimpleNamespace(waters=np.arange(6).reshape(2, 3))
    spec = TrajectorySpec.from_topology(2, _topology(), gcmc)
    store.check_conditions({"trajectory": spec.conditions(), "timestep_fs": 4., "steps_per_iteration": 625})
    store.set_meta(states=[{"lambda_hybrid": x} for x in [0., 1.]], iteration_ps=2.5)
    store.set_plan(2, 6)
    arrays = SimpleNamespace(wrapped=np.zeros((2, 6, 3)), won=np.zeros((1, 2, 2)),
                             box=np.array([[np.eye(3) * 3, np.eye(3) * 4]]))

    def add(states, first):
        arrays.wrapped[0] = first % 3
        arrays.wrapped[1] = (first + 0.5) % 4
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
            assert r["three_stage"] is False and r["rest2_scale"] == 1.
            assert r["ghost_water_atoms"] == [gcmc.waters[1 - r["replica"]].tolist()]
        dcd = (out / f"window_{w:03d}.dcd").read_bytes()
        # Two iterations of 625 * 4 fs each between frames.
        assert struct.unpack_from("<4i", dcd, 8) == (2, 1250, 1250, 2500)
        assert struct.unpack_from("<f", dcd, 44)[0] * .04888821 == pytest.approx(.004)
        # DCD positions are in Angstrom. Skip header/title/atom count records and each periodic unit cell.
        offset = 0
        for _ in range(3):
            offset += struct.unpack_from("<i", dcd, offset)[0] + 8
        for x, r in zip([1., 9.], records, strict=True):
            assert struct.unpack_from("<d", dcd, offset + 4)[0] == 10 * (3 + r["replica"])
            offset += 56
            expected_x = (x + .5 * r["replica"]) % (3 + r["replica"])
            assert struct.unpack_from("<f", dcd, offset + 4)[0] == 10 * expected_x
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
    bonds = mm.HarmonicBondForce()
    for a, b in _topology().bonds():
        bonds.addBond(a.index, b.index, .1, 0.)
    system.addForce(bonds)
    # One atom straddles a cell face. Wrapping the atoms separately would break this molecule.
    box = np.array([[3., 0., 0.], [0., 3., 0.], [1.5, 1.5, 3. / np.sqrt(2)]])
    xyz = np.array([[.05, 1., .2], [-.05, 1., .2], [.15, 1., .2], [2., .1, 1.], [2.1, .1, 1.], [1.9, .1, 1.]])
    initial = xyz.copy()
    initial[:3] += 8 * box[2]
    initial[3:] -= 4 * box[0]
    states = [AlchemicalState(lambda_sterics=v).to_dict() for v in (0., 1.)]
    recorded = TrajectorySpec.from_topology(2, _topology())

    def sampler(name, trajectory):
        spec = LegSpec(name="free", system_xml=mm.XmlSerializer.serialize(system), states=states, n_atoms=6,
                       backend="openmm", platform="CPU", cpu_threads=1, pressure_bar=None, barostat="none",
                       timestep_fs=2., steps_per_iteration=1, seed=11, trajectory=trajectory)
        return ReplicaExchangeSampler(spec, tmp_path / name, inline=True, log=lambda _: None)

    with sampler("warmup", recorded) as smp:
        smp.initialize(initial, box, velocities=np.zeros((6, 3)))
        smp.run(1)
        smp.arrays.wrapped.fill(np.nan)
        smp.run(1, store=False)
        assert np.isnan(smp.arrays.wrapped).all()
    end = []
    for name, info in (("plain", None), ("all", recorded)):
        with sampler(name, info) as smp:
            assert (smp.arrays.wrapped is None) == (info is None)
            smp.initialize(initial, box, velocities=np.zeros((6, 3)))
            if info is not None:
                with pytest.raises(ValueError, match="trajectory"):
                    smp.run(1, steps=2)
            smp.run(3, record_stride=0)
        with sampler(name, info) as smp:
            assert smp.restore()
            smp.run(3, record_stride=0)
            end.append(smp.current_configurations())
            # Coordinates used for the next integration and checkpoint are still unwrapped.
            for pos in end[-1][0]:
                np.testing.assert_allclose(pos, initial, atol=.02)
    for a, b in zip(*end, strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(read_samples(tmp_path / "plain")["states"], read_samples(tmp_path / "all")["states"])
    rows = []
    for part, *_ in stored_layout(tmp_path / "all")[0]:
        with h5py.File(part) as h5:
            if "trajectory" in h5:
                rows.extend(h5["trajectory/row"][:])
                assert "water_on" not in h5["trajectory"]
                assert h5["trajectory"].attrs["wrapped"]
                data = h5["trajectory/positions_nm"]
                assert data.dtype == np.float32
                for frame in data:
                    for pos in frame:
                        np.testing.assert_allclose(pos, xyz, atol=.02)
    assert rows == [1, 3, 5]
    # A duplicate assignment would send two replicas to the same exported window.
    with sampler("all", recorded) as smp:
        with np.load(smp.storage.ckpt_path) as data:
            checkpoint = dict(data)
        checkpoint["state_of_replica"] = [0, 0]
        np.savez(smp.storage.ckpt_path, **checkpoint)
        with pytest.raises(SamplerError, match="permutation"):
            smp.restore()
    other = TrajectorySpec.from_topology(2, _topology(), hybrid_bonds=[(0, 5)])
    for name, changed in (("plain", recorded), ("all", None), ("all", other)):
        with pytest.raises(ConditionsError, match="trajectory"):
            sampler(name, changed)


@pytest.mark.parametrize("legacy", [False, True])
def test_export_uses_the_hybrid_path_and_a_consistent_triclinic_cell(tmp_path, legacy):
    from cufep.rbfe.states import HybridState

    leg = tmp_path / "solvent"
    store = LegStorage(leg / "hrex", 1, 1)
    spec = TrajectorySpec.from_topology(1, _topology())
    store.check_conditions({"trajectory": spec.conditions(), "timestep_fs": 2., "steps_per_iteration": 1250})
    state = HybridState(.5, rest2_scale=1.5, three_stage=True)
    store.set_meta(states=[state.to_dict()], iteration_ps=2.5)
    store.set_plan(0, 2)
    # The second, more general cell has no equivalent negative half-cell convention.
    boxes = np.array([[[3., 0., 0.], [1.e-14, 3., 0.], [np.nextafter(1.5, 0.), 1.5, 3. / np.sqrt(2)]],
                      [[3., 0., 0.], [.1, 3., 0.], [.7, -.5, 3.]]])
    xyz = np.array([[.05, 1., .2], [-.05, 1., .2], [.15, 1., .2], [2., .1, 1.], [2.1, .1, 1.], [1.9, .1, 1.]])
    for row, box in enumerate(boxes):
        arrays = SimpleNamespace(wrapped=xyz[None], box=box[None, None])
        store.append(np.zeros((1, 1)), [0], [np.linalg.det(box)], trajectory=spec.snapshot(row, arrays, 0, False))
    store.close()
    if legacy:
        # A trajectory made before workers captured enforcePeriodicBox=True frames.
        for part, *_ in stored_layout(leg / "hrex")[0]:
            with h5py.File(part, "r+") as h5:
                if "trajectory" not in h5:
                    continue
                del h5["trajectory"].attrs["wrapped"]
                for i, row in enumerate(h5["trajectory/row"]):
                    h5["trajectory/positions_nm"][i, 0] = xyz + boxes[row, 2]
    out = tmp_path / "dcd"
    assert export_trajectory(leg, out) == (2, 1)
    meta = json.loads((out / "window_000.jsonl").read_text().splitlines()[0])
    assert meta["three_stage"] is True and meta["rest2_scale"] == 1.5
    assert meta["lambda_terms"]["lambda_electrostatics_delete"] == 1.
    assert meta["lambda_terms"]["lambda_electrostatics_insert"] == 0.
    assert meta["lambda_terms"]["lambda_sterics_delete"] == meta["lambda_terms"]["lambda_sterics_insert"] == .5
    dcd = (out / "window_000.dcd").read_bytes()
    assert struct.unpack_from("<4i", dcd, 8) == (2, 1250, 1250, 2500)
    assert struct.unpack_from("<f", dcd, 44)[0] * .04888821 == pytest.approx(.002)
    offset = 0
    for _ in range(3):
        offset += struct.unpack_from("<i", dcd, offset)[0] + 8
    for i, box in enumerate(boxes):
        a, b, c = box
        if i == 0:
            c = c - a - b
        x, y, z = np.linalg.norm([a, b, c], axis=1)
        expected = [10 * x, a @ b / (x * y), 10 * y, a @ c / (x * z), b @ c / (y * z), 10 * z]
        assert struct.unpack_from("<6d", dcd, offset + 4) == pytest.approx(expected)
        offset += 56
        for coord in xyz.T:
            assert struct.unpack_from("<6f", dcd, offset + 4) == pytest.approx(coord * 10, abs=1.e-5)
            offset += 8 + 4 * 6


def test_trajectory_stride_is_a_whole_number_of_iterations():
    with pytest.raises(ValueError, match="trajectory_interval_ps"):
        RbfeConfig.model_validate({"system": {"protein": "p.pdb", "ligands": "l.sdf"},
                                   "sampling": {"trajectory_interval_ps": 3.}})
