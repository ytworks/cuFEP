"""The representative frame of MD 0 for the restraint (``lambda_schedule.start_from: representative_frame``; Chen et
al., J. Chem. Inf. Model. 2023, 63, 3171: "the representative structure had the ligand torsions closest to the
corresponding mean values"), hypothesis A of the owner's order of 2026-12-01 (issue #26)."""
from __future__ import annotations

import numpy as np
import pytest
from test_restraint_md import tasks_in

from cufep.alchemy.representative import representative_frame, rotatable_torsions, torsion_angles
from cufep.sampling import restraint_md


def _with_torsion(degrees: float) -> np.ndarray:
    """Four atoms whose torsion 0-1-2-3 is ``degrees``."""
    a = np.radians(degrees)
    return np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [np.cos(a), np.sin(a), 1.0]])


def test_the_frame_with_the_torsions_nearest_their_means_is_chosen():
    """Torsions measured as the usual dihedral; the circular mean of each torsion (frames at 170 and -170 degrees
    have the mean 180, not 0); the frame with the least sum of squared differences from the means, wrapped; the
    first of equal ones; the last frame where the ligand has no torsion to compare."""
    frames = np.array([_with_torsion(d) for d in (170.0, -170.0, 175.0)])
    assert np.degrees(torsion_angles(frames, [(0, 1, 2, 3)])[:, 0]) == pytest.approx([170.0, -170.0, 175.0])
    chosen = representative_frame(frames, [(0, 1, 2, 3)])
    # the circular mean is 178.3 degrees, 3.3 from 175 (an arithmetic mean, 58.3, would choose 170)
    assert chosen["index"] == 2 and chosen["torsions"] == 1
    assert chosen["means"][0] == pytest.approx(178.32, abs=0.02)
    assert chosen["distance_deg"] == pytest.approx(3.32, abs=0.02)
    two = np.array([_with_torsion(d) for d in (10.0, -10.0)])
    assert representative_frame(two, [(0, 1, 2, 3)])["index"] == 0                    # equal: the first
    assert representative_frame(two, [])["index"] == 1                                  # none: the last


def test_the_rotatable_bonds_are_those_of_rdkit_with_heavy_atoms_beyond_both_ends():
    """n-butylbenzene: the three bonds of the chain between heavy atoms and the bond to the ring are rotatable by
    RDKit; the bond to the terminal methyl has no heavy atom beyond it and gives no torsion of heavy atoms."""
    from rdkit import Chem

    mol = Chem.AddHs(Chem.MolFromSmiles("CCCCc1ccccc1"))
    torsions = rotatable_torsions(mol)
    assert len(torsions) == 3
    assert all(all(mol.GetAtomWithIdx(i).GetAtomicNum() > 1 for i in t) for t in torsions)
    assert rotatable_torsions(Chem.AddHs(Chem.MolFromSmiles("c1ccccc1"))) == []


def test_md_0_stores_the_whole_system_at_its_analysed_frames_and_the_md_is_the_same(tmp_path):
    """``sampling.record_whole_system_frames``: the trajectory also holds the whole system (positions, velocities,
    cell) at its frames later than the part left out, float32, with their times; the frames of the solute, the
    end and the MD are those of a trajectory made without the record (Reference platform, the same seeds). A file
    without them gives none."""
    (plain,) = tasks_in(tmp_path / "plain", n=1)
    (whole,) = tasks_in(tmp_path / "whole", n=1, whole_frames_after_ps=0.3)
    restraint_md.run_trajectories([plain], [None], lambda line: None)
    restraint_md.run_trajectories([whole], [None], lambda line: None)
    assert restraint_md.whole_frames(tmp_path / "plain", 0) is None
    frames = restraint_md.whole_frames(tmp_path / "whole", 0)
    assert frames["time_ps"].tolist() == pytest.approx([0.4, 0.5])                    # after 0.3 ps: two of three
    assert frames["positions"].shape == (2, 8, 3) and frames["positions"].dtype == np.float32
    assert frames["velocities"].shape == (2, 8, 3) and frames["boxes"].shape == (2, 3, 3)
    with np.load(restraint_md.trajectory_file(tmp_path / "plain", 0)) as a, \
            np.load(restraint_md.trajectory_file(tmp_path / "whole", 0)) as b:
        assert np.array_equal(a["frames"], b["frames"]) and np.array_equal(a["end_positions"], b["end_positions"])
        assert np.allclose(b["whole_positions"][-1], b["end_positions"], atol=1e-5)
        assert np.allclose(b["whole_positions"][:, 1:8], b["frames"][1:], atol=1e-6)
