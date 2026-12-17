"""The numbers of the binding site that a complex leg records for every lambda window
(``sampling.record_every_window``, :mod:`cufep.sampling.site`)."""
import numpy as np
import openmm as mm
import pytest

from cufep.sampling.site import PROTEIN_NM, WATER_NM, site_numbers, site_spec


def test_the_numbers_of_a_configuration_count_across_the_periodic_boundary_and_leave_out_ghost_waters():
    """Two heavy atoms of a ligand at the origin of a cubic cell of 3 nm. Of five waters one is 0.30 nm from an
    atom of the ligand, one 0.40 nm, one 0.30 nm but written a whole cell away, one 0.30 nm and a ghost, one in
    the middle of the cell: two are at the ligand. Of the atoms of the pocket one is 0.15 nm from the ligand and
    one 0.25 nm: one is in its place. The C-alpha distance and the chi1 angle are those of the atoms as written."""
    box = 3.0 * np.eye(3)
    ligand = [[0.0, 0.0, 0.0], [0.14, 0.0, 0.0]]
    waters = [[0.0, 0.30, 0.0], [0.0, 0.40, 0.0], [0.14 + 3.0, -0.30, 0.0], [0.0, 0.0, 0.30], [1.5, 1.5, 1.5]]
    protein = [[0.0, 0.0, -0.15], [0.0, 0.0, -0.25]]
    # N, CA, CB and a gamma atom with a dihedral angle of -60 degrees, and a second C-alpha 0.5 nm from the first
    chi1 = [[1.0, 1.1, 1.0], [1.0, 1.0, 1.0], [1.1, 1.0, 1.0],
            [1.1, 1.0 + 0.1 * np.cos(np.radians(-60.0)), 1.0 + 0.1 * np.sin(np.radians(-60.0))]]
    other_ca = [[1.0, 1.0, 1.5]]
    x = np.array(ligand + waters + protein + chi1 + other_ca)
    spec = {"ligand": [0, 1], "waters": [2, 3, 4, 5, 6], "protein": [7, 8], "ca_pairs": [[10, 13]],
            "chi1": [[9, 10, 11, 12]], "water_nm": WATER_NM, "protein_nm": PROTEIN_NM,
            "columns": ["waters", "protein_atoms", "ca_nm A-B", "chi1_rad A"]}
    numbers = site_numbers(x, box, spec, off=[5])
    assert numbers.dtype == np.float32 and numbers.shape == (4,)
    assert numbers[:2].tolist() == [2.0, 1.0]
    assert numbers[2] == pytest.approx(0.5) and abs(np.degrees(numbers[3])) == pytest.approx(60.0, abs=1e-4)
    assert site_numbers(x, box, spec)[0] == 3.0                               # the ghost counted where it interacts
    # the same configuration with every molecule written in another cell: the same counts
    shifted = x.copy()
    shifted[[0, 1]] += box[1]
    shifted[[7, 8]] -= box[2]
    assert site_numbers(shifted, box, spec, off=[5])[:2].tolist() == [2.0, 1.0]
    # a system without water or pocket (nothing to count) and without C-alpha pairs: two zeros
    bare = dict(spec, waters=[], protein=[], ca_pairs=[], chi1=[])
    assert site_numbers(x, box, bare).tolist() == [0.0, 0.0]


def test_the_record_is_of_the_pocket_of_the_prepared_complex():
    """From a prepared complex: the heavy atoms of the ligand, the oxygens of the water, the heavy atoms of the
    residues of the protein that have one within 0.8 nm of the ligand, their C-alpha pairs, and chi1 of those
    that have a gamma atom. A residue further away is not of the pocket; the columns are named by the residues."""
    import openmm.app as app

    top, pos = app.Topology(), []
    chain = top.addChain("A")

    def residue(name, number, atoms):
        res = top.addResidue(name, chain, str(number))
        for atom_name, element, xyz in atoms:
            top.addAtom(atom_name, app.Element.getBySymbol(element), res)
            pos.append(xyz)

    residue("SER", 10, [("N", "N", (0.5, 0.1, 0.0)), ("CA", "C", (0.5, 0.0, 0.0)), ("CB", "C", (0.6, 0.0, 0.0)),
                        ("OG", "O", (0.6, 0.1, 0.0)), ("HG", "H", (0.7, 0.1, 0.0))])
    residue("ALA", 11, [("N", "N", (0.5, 0.4, 0.0)), ("CA", "C", (0.5, 0.5, 0.0)), ("CB", "C", (0.6, 0.5, 0.0))])
    residue("VAL", 99, [("N", "N", (3.0, 3.0, 3.0)), ("CA", "C", (3.1, 3.0, 3.0)), ("CB", "C", (3.2, 3.0, 3.0)),
                        ("CG1", "C", (3.3, 3.0, 3.0))])
    residue("LIG", 1, [("C1", "C", (0.0, 0.0, 0.0)), ("C2", "C", (0.14, 0.0, 0.0)), ("H1", "H", (-0.1, 0.0, 0.0))])
    for number in (1, 2):
        residue("HOH", number, [("O", "O", (1.0, 1.0, float(number))), ("H1", "H", (1.1, 1.0, float(number))),
                                ("H2", "H", (1.0, 1.1, float(number)))])
    spec = site_spec(top, np.array(pos), ligand_atoms=[12, 13, 14], protein_atoms=list(range(12)))
    assert spec["ligand"] == [12, 13] and spec["waters"] == [15, 18]
    assert spec["pocket"] == ["A:SER10", "A:ALA11"] and spec["protein"] == [0, 1, 2, 3, 5, 6, 7]
    assert spec["ca_pairs"] == [[1, 6]] and spec["chi1"] == [[0, 1, 2, 3]]
    assert spec["columns"] == ["waters", "protein_atoms", "ca_nm A:SER10-A:ALA11", "chi1_rad A:SER10"]
    numbers = site_numbers(np.array(pos), 10.0 * np.eye(3), spec)
    assert numbers[:2].tolist() == [0.0, 0.0] and numbers[2] == pytest.approx(0.5)
    assert abs(np.degrees(numbers[3])) == pytest.approx(0.0, abs=1e-4)


def water_leg(water_ligand_system):
    """A small leg (one water as the ligand, stock OpenMM on the CPU platform) of a few lambda windows, without a
    record and with the record of its site: ``(spec without, spec with, site)``."""
    from dataclasses import replace

    from cufep.alchemy.factory import make_alchemical_system
    from cufep.alchemy.schedule import fixed_schedule
    from cufep.sampling.worker import LegSpec

    system, _pos, _box, ligand = water_ligand_system
    n = system.getNumParticles()
    alch = make_alchemical_system(system, ligand)
    schedule = fixed_schedule(["discharge", "vanish"], {"discharge": 1, "vanish": 2})
    # every molecule is a water of three atoms, the oxygen first; the "ligand" is one of them
    site = {"ligand": [ligand[0]], "waters": [i for i in range(0, n, 3) if i != ligand[0]], "protein": [],
            "ca_pairs": [], "chi1": [], "water_nm": WATER_NM, "protein_nm": PROTEIN_NM,
            "columns": ["waters", "protein_atoms"]}
    plain = LegSpec(name="site", system_xml=mm.XmlSerializer.serialize(alch.system),
                    states=[s.to_dict() for s in schedule.states], n_atoms=n, backend="openmm", platform="CPU",
                    precision="mixed", temperature_K=300.0, pressure_bar=1.0, barostat="isotropic",
                    barostat_frequency=5, timestep_fs=2.0, steps_per_iteration=10, seed=5,
                    frame_atoms=list(range(n)))
    return plain, replace(plain, site=site), site


def test_every_replica_records_the_site_in_the_state_it_is_simulated_in(water_ligand_system, tmp_path):
    """Replica exchange of a small leg (one water as the ligand, stock OpenMM on the CPU platform) with the record:
    the samples hold, per iteration and lambda window, the numbers of the configuration that was sampled there.
    Those of the coupled window are the numbers of the frame the leg stores of it. A leg that is resumed goes on
    recording; the record is no condition of the samples, and a leg without it has no such dataset."""
    from cufep.sampling.hrex import ReplicaExchangeSampler
    from cufep.sampling.storage import read_samples

    _system, pos, box, _ligand = water_ligand_system
    plain, spec, site = water_leg(water_ligand_system)
    k = len(spec.states)
    assert spec.conditions() == plain.conditions()

    def sampler(leg_spec, name):
        return ReplicaExchangeSampler(leg_spec, tmp_path / name, devices=[None], inline=True, log=lambda m: None)

    with sampler(spec, "hrex") as s:
        s.initialize(pos, box)
        s.run(4, record_stride=1, checkpoint_stride=4)
    with sampler(spec, "hrex") as s:
        assert s.restore()
        s.run(3, record_stride=1, checkpoint_stride=3)
    samples = read_samples(tmp_path / "hrex")
    recorded = samples["site"]
    assert recorded.shape == (7, k, 2) and recorded.dtype == np.float32 and np.isfinite(recorded).all()
    # the first shell of a water molecule in water: a few molecules, and none where there is no pocket
    assert (recorded[:, :, 0] >= 1).all() and (recorded[:, :, 0] <= 12).all() and (recorded[:, :, 1] == 0).all()
    # the coupled window: the numbers of the frame that is stored of it, iteration by iteration
    assert samples["frame_iter"].tolist() == list(range(7))
    for row, frame, cell in zip(samples["frame_iter"], samples["frames"], samples["frame_box"]):
        assert recorded[row, 0].tolist() == site_numbers(frame, cell, site).tolist()
    # (one number in every window of every iteration would be no record of the configurations)
    assert len(set(recorded[:, :, 0].ravel().tolist())) > 1

    with sampler(plain, "plain") as s:
        s.initialize(pos, box)
        s.run(2, record_stride=1, checkpoint_stride=2)
    assert not {"site", "box", "workers", "states_after"} & set(read_samples(tmp_path / "plain"))


def test_every_row_of_the_record_says_which_structure_it_is_of(water_ligand_system, tmp_path, monkeypatch):
    """Issue #34: with the numbers of every lambda window, a row of the samples holds by replica the state before
    the exchange and after it, the cell of the configuration and the worker that ran it. The replica is the key
    of a structure, the same through an interruption: a leg on two workers is interrupted after its fourth
    iteration (two more rows were stored, their checkpoint was not), and resumed on one worker. The rows go on
    in their order, the state after an exchange is the state of the next row, and the change of the workers
    shows where it happened. (The exchange is replaced by one that is the same in every run: every replica gets
    the state of the replica before it.)"""
    from cufep.analysis.exchange_tracking import record_of_replicas, replica_series
    from cufep.sampling import hrex
    from cufep.sampling.hrex import ReplicaExchangeSampler
    from cufep.sampling.storage import read_samples

    monkeypatch.setattr(hrex, "mix_replicas", lambda u, states, rng, neighbour_counts=None: (np.roll(states, 1), 1, 1))
    _system, pos, box, _ligand = water_ligand_system
    _plain, spec, _site = water_leg(water_ligand_system)
    k = len(spec.states)
    leg = tmp_path / "hrex"

    def sampler(workers: int):
        return ReplicaExchangeSampler(spec, leg, devices=[None] * workers, inline=True, log=lambda m: None)

    with sampler(2) as s:
        s.initialize(pos, box)
        s.run(4, record_stride=1, checkpoint_stride=4)
        at_four = (leg / "checkpoint.npz").read_bytes()
        s.run(2, record_stride=1, checkpoint_stride=0)
    abandoned = read_samples(leg)
    assert abandoned["states"].shape[0] == 6
    (leg / "checkpoint.npz").write_bytes(at_four)             # the leg as an interruption after these rows leaves it
    with sampler(1) as s:
        assert s.restore()
        s.run(3, record_stride=1, checkpoint_stride=3)
    samples = read_samples(leg)
    states, after, workers, cells = samples["states"], samples["states_after"], samples["workers"], samples["box"]
    assert states.shape == after.shape == (7, k) and after.dtype == np.int32
    assert workers.shape == (7, k, 2) and workers.dtype == np.int32
    assert cells.shape == (7, k, 3, 3) and cells.dtype == np.float32
    assert samples["frame_iter"].tolist() == list(range(7))
    # the rows before the interruption are those the leg had, the rows after it follow them in their order
    for name in ("states", "states_after", "workers", "box", "site"):
        assert samples[name][:4].tolist() == abandoned[name][:4].tolist()
    # the states before and after every exchange, and the state after it is that of the next row
    assert states.tolist() == [np.roll(np.arange(k), t).tolist() for t in range(7)]
    assert after.tolist() == [np.roll(np.arange(k), t + 1).tolist() for t in range(7)]
    # the workers: the replicas by turns on workers 0 and 1 of the first start, then all on worker 0 of the second
    assert workers[:4].tolist() == [[[0, r % 2] for r in range(k)]] * 4
    assert workers[4:].tolist() == [[[1, 0]] * k] * 3
    assert record_of_replicas(samples) == {"key": "replica", "rows": 7, "rows_recorded": 7, "worker_changes": [
        {"row": 4, "replicas": k, "start": 1, "resumed": True}]}
    # the cell of every replica: its volume is the one stored, and that of the replica in the coupled window is the
    # cell of the frame stored of that window
    assert np.linalg.det(cells.astype(float)) == pytest.approx(samples["volume"], rel=1e-5)
    coupled = np.argmax(states == 0, axis=1)
    assert cells[np.arange(7), coupled].tolist() == samples["frame_box"].tolist()
    # ... and the numbers of one replica along the rows are those of its configurations, whatever state it is in
    by_replica = replica_series(samples["site"], states)
    assert by_replica.shape == (7, k, 2)
    assert by_replica[np.arange(7), coupled].tolist() == samples["site"][:, 0].tolist()


def test_rows_written_before_the_record_are_read_as_not_recorded(tmp_path):
    """Samples of which a part was written before every row said which structure it is of (a leg of an earlier
    version that is continued): the rows of that part are read as not recorded (NaN; -1 for a worker and a
    state), the rows of the later parts as they are. Samples of which no part has them are read without them."""
    from cufep.analysis.exchange_tracking import record_of_replicas, worker_changes
    from cufep.sampling.storage import LegStorage, read_samples

    k, site = 3, np.zeros((3, 2), dtype=np.float32)
    cell = np.broadcast_to(2.0 * np.eye(3), (k, 3, 3))
    storage = LegStorage(tmp_path / "old", k, k)
    for _ in range(2):                                        # as an earlier version wrote a row
        storage.append(np.zeros((k, k)), np.arange(k), np.ones(k), site=site)
    storage.flush()
    assert not {"box", "workers", "states_after"} & set(read_samples(tmp_path / "old"))
    assert record_of_replicas(read_samples(tmp_path / "old")) is None
    order = [[0, 1, 2], [1, 0, 2], [1, 2, 0]]
    for t in range(3):
        storage.append(np.zeros((k, k)), order[t], np.ones(k), site=site, box=cell,
                       workers=[[2, r % 2] for r in range(k)] if t < 2 else [[2, 0]] * k,
                       states_after=order[min(t + 1, 2)])
    storage.close()
    samples = read_samples(tmp_path / "old")
    assert samples["site"].shape == (5, k, 2)
    assert np.isnan(samples["box"][:2]).all() and samples["box"][2:].tolist() == [cell.tolist()] * 3
    assert (samples["workers"][:2] == -1).all() and (samples["states_after"][:2] == -1).all()
    assert samples["states_after"][2:].tolist() == [order[1], order[2], order[2]]
    # the last row has one worker where the rows before had two: replica 1 was given to worker 0
    assert worker_changes(samples["workers"]) == [{"row": 4, "replicas": 1, "start": 2, "resumed": False}]
    assert record_of_replicas(samples) == {"key": "replica", "rows": 5, "rows_recorded": 3, "worker_changes": [
        {"row": 4, "replicas": 1, "start": 2, "resumed": False}]}


# ----------------------------------------------------------------------------- the torsions of the ligand
def _with_hydrogens(smiles: str):
    from rdkit import Chem

    return Chem.AddHs(Chem.MolFromSmiles(smiles))


def test_the_torsions_of_the_rotatable_bonds_are_named_by_the_atoms_of_the_ligand():
    """``sampling.record_torsions``: one torsion per rotatable bond, through the heavy neighbours of lowest number,
    in the atoms of the System; its column holds the atom numbers of the prepared ligand."""
    from cufep.sampling.site import TORSION_COLUMN, torsion_spec, with_torsions

    # ethylbenzene bound to a methyl: C0-C1-C2-c3(ring): the bonds C1-C2 and C2-c3 turn
    mol = _with_hydrogens("CCCc1ccccc1")
    atoms = list(range(100, 100 + mol.GetNumAtoms()))            # the ligand is not the first molecule of the System
    spec = torsion_spec(mol, atoms)
    assert spec["torsion_ligand_atoms"] == [[0, 1, 2, 3], [1, 2, 3, 4]]
    assert spec["torsions"] == [[100, 101, 102, 103], [101, 102, 103, 104]]
    assert spec["columns"] == [TORSION_COLUMN + "0-1-2-3", TORSION_COLUMN + "1-2-3-4"]
    # the phenyl ring turns into itself after half a turn, the chain after a whole one
    assert spec["torsion_symmetry"] == [1, 2]
    assert torsion_spec(_with_hydrogens("CC"), [0] * 8) == {"torsions": [], "torsion_ligand_atoms": [],
                                                            "torsion_symmetry": [], "columns": []}
    site = {"ligand": [0], "waters": [], "protein": [], "ca_pairs": [], "chi1": [], "water_nm": WATER_NM,
            "protein_nm": PROTEIN_NM, "columns": ["waters", "protein_atoms"]}
    both = with_torsions(site, spec)
    assert both["columns"] == ["waters", "protein_atoms", *spec["columns"]] and both["waters"] == []
    assert both["torsions"] == spec["torsions"] and with_torsions(None, spec) == spec


def test_the_torsion_angles_follow_the_numbers_of_the_site():
    """Four atoms with a dihedral angle of 60 degrees, and its mirror image: the angle and its sign, after the
    numbers of the site where the record has both, alone where it has the torsions alone."""
    def quad(angle: float):
        a = np.radians(angle)
        return [[1.0, 1.1, 1.0], [1.0, 1.0, 1.0], [1.1, 1.0, 1.0], [1.1, 1.0 + 0.1 * np.cos(a), 1.0 + 0.1 * np.sin(a)]]

    x = np.array([[0.0, 0.0, 0.0], [0.0, 0.3, 0.0]] + quad(60.0) + quad(-60.0))
    torsions = {"torsions": [[2, 3, 4, 5], [6, 7, 8, 9]], "columns": ["ligand_torsion_rad a", "ligand_torsion_rad b"]}
    alone = site_numbers(x, 3.0 * np.eye(3), torsions)
    assert alone.dtype == np.float32 and alone.shape == (2,)
    assert abs(np.degrees(alone[0])) == pytest.approx(60.0, abs=1e-4) and alone[1] == pytest.approx(-alone[0])
    site = {"ligand": [0], "waters": [1], "protein": [], "ca_pairs": [], "chi1": [], "water_nm": WATER_NM,
            "protein_nm": PROTEIN_NM, "columns": ["waters", "protein_atoms"], **torsions}
    site["columns"] = ["waters", "protein_atoms", *torsions["columns"]]
    assert site_numbers(x, 3.0 * np.eye(3), site).tolist() == [1.0, 0.0, *alone.tolist()]


# ----------------------------------------------------------------------------- torsions across the periodic boundary
#: a reduced triclinic cell as OpenMM writes one (rows a, b, c; nm)
CELL = np.array([[3.0, 0.0, 0.0], [0.6, 2.8, 0.0], [-0.4, 0.9, 2.5]])


def four_atoms(angle: float, origin=(1.2, 1.1, 0.9)) -> np.ndarray:
    """Four atoms i, j, k, l with bonds of 0.15 nm whose torsion about j-k is ``angle`` (rad)."""
    return np.asarray(origin, dtype=float) + 0.15 * np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [np.cos(angle), np.sin(angle), 1.0]])


def written(x: np.ndarray, how: str, rng, cell=CELL) -> np.ndarray:
    """The atoms ``x`` of one molecule as a file may hold them: ``whole`` (as they are), ``moved`` (the whole
    molecule a lattice vector away) or ``wrapped`` (one to all but one of its atoms, each a lattice vector of its
    own away from the others: single atoms wrapped into another periodic image)."""
    def lattice_vectors(n: int) -> np.ndarray:
        steps = rng.integers(-2, 3, size=(n, 3))
        steps[~steps.any(axis=1)] = [1, -1, 1]
        return steps @ np.asarray(cell, dtype=float)

    out = np.array(x, dtype=float)
    if how == "moved":
        out += lattice_vectors(1)[0]
    elif how == "wrapped":
        some = rng.choice(len(out), size=int(rng.integers(1, len(out))), replace=False)
        out[some] += lattice_vectors(len(some))
    else:
        assert how == "whole"
    return out


def test_a_torsion_is_that_of_its_bonds_joined_across_the_periodic_boundary():
    """Issue #34: four atoms of which some are written in another periodic image than the others have the
    torsion of the molecule, as a molecule written a lattice vector away has: the three bonds are joined by the
    minimum image of the triclinic cell before the angle is taken, in the running record (the torsions of the
    ligand and the chi1 angles) and for the frames of a trajectory. Atoms written whole give the angle of the
    atoms as written, to the last bit."""
    from cufep.alchemy.restraints import _dihedral
    from cufep.analysis.exchange_tracking import torsion_angles
    from cufep.sampling.site import torsions_in_cell

    def apart(a, b) -> float:
        """The largest difference between angles, on the circle (180 and -180 degrees are one angle)."""
        return float(np.abs(np.angle(np.exp(1j * (np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))).max())

    rng = np.random.default_rng(34)
    spec = {"torsions": [[0, 1, 2, 3]], "columns": ["ligand_torsion_rad 0-1-2-3"]}
    for degrees in (60.0, -60.0, 180.0, 5.0, -175.0):
        x = four_atoms(np.radians(degrees))
        as_written = float(_dihedral(*x))
        assert apart(as_written, np.radians(degrees)) < 1e-12
        assert torsions_in_cell(x, CELL, [[0, 1, 2, 3]]).tolist() == [as_written]          # whole: the same bits
        for how in ("moved", "wrapped"):
            for _ in range(40):
                image = written(x, how, rng)
                assert apart(torsions_in_cell(image, CELL, [[0, 1, 2, 3]]), as_written) < 1e-9
                assert apart(site_numbers(image, CELL, spec), as_written) < 1e-6
    # the chi1 angle of the pocket is taken the same way (atom 0 is also the atom of the pocket at the ligand,
    # 0.15 nm from it across the boundary, as it was counted before)
    x = np.concatenate([four_atoms(np.radians(-60.0)), [[1.35, 1.1, 0.75]]])
    site = {"ligand": [4], "waters": [], "protein": [0], "ca_pairs": [], "chi1": [[0, 1, 2, 3]], "water_nm": WATER_NM,
            "protein_nm": PROTEIN_NM, "columns": ["waters", "protein_atoms", "chi1_rad A"]}
    image = x.copy()
    image[[0, 3]] += CELL[2] - CELL[1]
    for positions in (x, image):
        assert site_numbers(positions, CELL, site).tolist() == pytest.approx([0.0, 1.0, np.radians(-60.0)], abs=1e-6)
    # frames of a trajectory, each in its own cell (a barostat changes it), the atoms 10 to 13 of the System
    angles = np.radians(rng.uniform(-180.0, 180.0, 50))
    cells = CELL[None] * (1.0 + 0.02 * rng.uniform(-1.0, 1.0, 50))[:, None, None]
    whole = np.stack([four_atoms(a) for a in angles])
    wrapped = np.stack([written(frame, "wrapped", rng, cell) for frame, cell in zip(whole, cells, strict=True)])
    for frames in (whole, wrapped):
        taken = torsion_angles(frames, [10, 11, 12, 13], [[10, 11, 12, 13]], cells)
        assert taken.shape == (50, 1) and apart(taken[:, 0], angles) < 1e-9
    assert torsion_angles(whole[:0], [10, 11, 12, 13], [[10, 11, 12, 13]], cells[:0]).shape == (0, 1)
    assert torsion_angles(whole, [10, 11, 12, 13], [], CELL).shape == (50, 0)              # one cell for all frames
