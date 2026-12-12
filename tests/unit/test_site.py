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


def test_every_replica_records_the_site_in_the_state_it_is_simulated_in(water_ligand_system, tmp_path):
    """Replica exchange of a small leg (one water as the ligand, stock OpenMM on the CPU platform) with the record:
    the samples hold, per iteration and lambda window, the numbers of the configuration that was sampled there.
    Those of the coupled window are the numbers of the frame the leg stores of it. A leg that is resumed goes on
    recording; the record is no condition of the samples, and a leg without it has no such dataset."""
    from dataclasses import replace

    from cufep.alchemy.factory import make_alchemical_system
    from cufep.alchemy.schedule import fixed_schedule
    from cufep.sampling.hrex import ReplicaExchangeSampler
    from cufep.sampling.storage import read_samples
    from cufep.sampling.worker import LegSpec

    system, pos, box, ligand = water_ligand_system
    n = system.getNumParticles()
    alch = make_alchemical_system(system, ligand)
    schedule = fixed_schedule(["discharge", "vanish"], {"discharge": 1, "vanish": 2})
    k = len(schedule.states)
    # every molecule is a water of three atoms, the oxygen first; the "ligand" is one of them
    site = {"ligand": [ligand[0]], "waters": [i for i in range(0, n, 3) if i != ligand[0]], "protein": [],
            "ca_pairs": [], "chi1": [], "water_nm": WATER_NM, "protein_nm": PROTEIN_NM,
            "columns": ["waters", "protein_atoms"]}
    plain = LegSpec(name="site", system_xml=mm.XmlSerializer.serialize(alch.system),
                    states=[s.to_dict() for s in schedule.states], n_atoms=n, backend="openmm", platform="CPU",
                    precision="mixed", temperature_K=300.0, pressure_bar=1.0, barostat="isotropic",
                    barostat_frequency=5, timestep_fs=2.0, steps_per_iteration=10, seed=5,
                    frame_atoms=list(range(n)))
    spec = replace(plain, site=site)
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
    assert "site" not in read_samples(tmp_path / "plain")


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
