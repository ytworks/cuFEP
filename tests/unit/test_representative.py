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


def test_a_symmetric_end_is_compared_modulo_its_symmetry():
    """Review of 1c2ce58: a phenyl ring flipped by 180 degrees is the same conformation. For
    FC(F)(F)c1ccc(cc1)CCO the torsions are those of the CF3 on the ring (3-fold at one end, 2-fold at the other:
    6-fold), of the ring to its CH2 (2-fold) and of C-C-C-O (none); 100 frames of a ring torsion at 30 and 100
    at 210 degrees with one at 120 (the ring
    perpendicular): the plain circular mean, 120 degrees, chose that one frame; taken modulo 180 the mean is 30 and a
    frame of the two populated ones is chosen."""
    from rdkit import Chem

    mol = Chem.AddHs(Chem.MolFromSmiles("FC(F)(F)c1ccc(cc1)CCO"))
    torsions = rotatable_torsions(mol)
    from cufep.alchemy.representative import torsion_symmetries

    by_bond = dict(zip([(t[1], t[2]) for t in torsions], torsion_symmetries(mol, torsions)))
    assert sorted(by_bond.values()) == [1, 2, 6]
    degrees = np.concatenate([np.full(100, 30.0), np.full(100, 210.0), [120.0]])
    frames = np.array([_with_torsion(d) for d in degrees])
    plain = representative_frame(frames, [(0, 1, 2, 3)])
    assert plain["index"] == 200 and plain["means"][0] == pytest.approx(120.0, abs=0.01)   # the rare frame
    folded = representative_frame(frames, [(0, 1, 2, 3)], [2])
    assert folded["index"] < 200 and folded["symmetries"] == [2]          # one of the two populated: the same
    assert folded["means"][0] == pytest.approx(30.0, abs=0.5)


def test_the_frame_of_a_well_is_the_representative_frame_among_the_frames_of_that_well():
    """Issue #34, the start from the other bound conformation (``lambda_schedule.start_well``): 60 frames of a
    torsion about 60 degrees and 30 about 180 are two wells, with their centres, the border between them, the
    frames in each and their shares; a frame is of the well between whose borders its angle lies; the
    representative frame of a well is the one nearest the mean of the frames of that well alone (of all 90 frames
    the mean is 87 degrees, and the frame nearest to it is of neither centre). One well: every frame is of it, and
    there is no second one to take a frame from."""
    from cufep.alchemy.representative import frames_in_wells, representative_frame_among, wells_of_frames

    rng = np.random.default_rng(3)
    degrees = np.concatenate([60.0 + rng.normal(0.0, 8.0, 60), 180.0 + rng.normal(0.0, 8.0, 30)])
    frames = np.array([_with_torsion(d) for d in degrees])
    angles = torsion_angles(frames, [(0, 1, 2, 3)])[:, 0]
    seen = wells_of_frames(angles)
    assert seen["wells"] == 2 and seen["frames"] == 90 and seen["frames_in_wells"] == [60, 30]
    assert seen["wells_deg"] == pytest.approx([60.0, 180.0], abs=10.0)
    assert seen["shares"] == pytest.approx([2 / 3, 1 / 3])
    assert len(seen["borders_deg"]) == 2 and 90.0 < seen["borders_deg"][0] < 150.0
    assert seen["member"].tolist() == [0] * 60 + [1] * 30
    # an angle of another MD is of the well between whose borders it lies, however far from the centre
    assert frames_in_wells(np.radians([70.0, 175.0, -170.0, 30.0]), seen["found"]).tolist() == [0, 1, 1, 0]

    other = representative_frame_among(frames, [(0, 1, 2, 3)], None, seen["member"] == 1)
    alone = representative_frame(frames[60:], [(0, 1, 2, 3)])
    assert other["index"] == 60 + alone["index"] and other["frames_compared"] == 30
    assert other["means"] == alone["means"] == pytest.approx([np.mean(degrees[60:])], abs=0.1)
    assert other["index"] == 60 + int(np.argmin(np.abs(degrees[60:] - np.mean(degrees[60:]))))
    # (the rule on all frames takes a frame between the two conformations, of the edge of a well)
    whole = representative_frame(frames, [(0, 1, 2, 3)])
    assert abs(degrees[whole["index"]] - 60.0) > 15.0 and abs(degrees[whole["index"]] - 180.0) > 15.0
    assert representative_frame_among(frames, [(0, 1, 2, 3)], None, np.arange(60))["index"] < 60
    with pytest.raises(ValueError, match="no frame to choose from"):
        representative_frame_among(frames, [(0, 1, 2, 3)], None, seen["member"] == 2)

    one = wells_of_frames(angles[:60])
    assert one["wells"] == 1 and one["frames_in_wells"] == [60] and one["shares"] == [1.0] and one["borders_deg"] == []
    assert one["member"].tolist() == [0] * 60
    # a torsion that turns into itself twice in a turn: 30 and 210 degrees are one well of its circle of 180
    folded = wells_of_frames(np.radians(np.concatenate([30.0 + rng.normal(0.0, 5.0, 40),
                                                        210.0 + rng.normal(0.0, 5.0, 40)])), 2)
    assert folded["wells"] == 1 and folded["period_deg"] == 180.0
    assert folded["wells_deg"] == pytest.approx([30.0], abs=6.0)


def test_a_start_stored_without_velocities_gets_them_drawn_as_its_record_says(water_ligand_system):
    """``lambda_schedule.start_well``: the Context of a leg at a frame of the whole system has the velocities of
    the frame; a frame stored without velocities gets them drawn at the temperature and with the seed its record
    names, the same ones in every Context of that seed (two calculations of one seed and repeat draw by one rule)
    and others with the seed of another repeat. Reference platform."""
    import openmm as mm
    import openmm.unit as unit

    from cufep.config.schema import Config
    from cufep.sampling.worker import LegSpec
    from cufep.workflow import START_VELOCITY_SEED, leg_context_at, leg_seed

    system, pos, box, _ligand = water_ligand_system
    n = system.getNumParticles()
    spec = LegSpec(name="start", system_xml=mm.XmlSerializer.serialize(system), states=[], n_atoms=n,
                   backend="openmm", platform="Reference", precision="double", temperature_K=300.0, pressure_bar=1.0,
                   barostat="isotropic", barostat_frequency=5, timestep_fs=2.0, steps_per_iteration=10, seed=5,
                   frame_atoms=list(range(n)))

    def velocities(of_the_frame, record) -> np.ndarray:
        begin = {"positions": np.asarray(pos, dtype=float), "velocities": of_the_frame, "box": np.asarray(box)}
        ctx, _integ = leg_context_at(spec, system, begin, record, None, 5)
        return np.asarray(ctx.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(
            unit.nanometer / unit.picosecond))

    stored = np.random.default_rng(2).normal(0.0, 0.3, size=(n, 3))
    assert np.array_equal(velocities(stored, {"velocities": "of the frame"}), stored)
    cfg = Config.model_validate({"system": {"protein": "protein.pdb", "ligand": "ligand.sdf"}})
    seeds = [leg_seed(cfg, repeat, "complex") + START_VELOCITY_SEED for repeat in range(2)]
    drawn = [velocities(None, {"velocities": {"drawn_at_K": 300.0, "seed": seed}}) for seed in (*seeds, seeds[0])]
    assert np.array_equal(drawn[0], drawn[2]) and not np.allclose(drawn[0], drawn[1])
    # of the temperature: 3 kT of kinetic energy per rigid water in the mean, to the scatter of the waters of the box
    masses = np.array([system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(n)])
    kinetic = 0.5 * float((masses[:, None] * drawn[0] ** 2).sum())
    assert kinetic == pytest.approx(0.5 * (2 * n - 3) * 0.0083144626 * 300.0, rel=0.2)


def test_the_ligand_is_put_in_place_and_the_box_minimised_on_the_processor(water_ligand_system):
    """The solvent leg of ``start_from: representative_frame``: another conformation of the ligand is superposed on
    the ligand of the box (all its atoms), the box is minimised on the processor with the ligand's interactions
    switched on in stages, and the Context of the leg gets the minimised configuration: the ligand where the
    superposition put it, within what the minimisation of a strained conformation moves it, and a finite energy
    lower than that of the conformation dropped in.

    How far the minimisation moves it depends on the waters around it and on the threads of the minimisation:
    0.043 to 0.078 nm in six runs with the box OpenMM 8.4 gives the fixture, 0.094 to 0.124 nm with that of OpenMM
    8.6.1 (the 200 steps of Langevin dynamics of the fixture take another course there; its water box and its
    minimisation are the same). Held to 0.2 nm, less than the 0.28 nm between neighbouring waters: the ligand has
    not left its place."""
    import openmm as mm
    import openmm.unit as unit

    from cufep.alchemy.factory import make_alchemical_system
    from cufep.workflow import place_ligand, superposed

    system, pos, box, ligand = water_ligand_system
    alch = make_alchemical_system(system, ligand)
    ctx = mm.Context(alch.system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("Reference"))
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx.setPositions(pos)
    rng = np.random.default_rng(9)
    other = np.asarray(pos)[ligand] + rng.normal(0.0, 0.03, size=(len(ligand), 3))      # another conformation
    dropped, _rmsd = superposed(other, np.asarray(pos)[ligand])
    naive = np.asarray(pos, dtype=float).copy()
    naive[ligand] = dropped
    ctx.setPositions(naive)
    before = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    ctx.setPositions(pos)
    rmsd = place_ligand(ctx, alch.system, ["discharge", "vanish"], other, list(ligand))
    after = ctx.getState(getEnergy=True, getPositions=True)
    energy = after.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    placed = np.asarray(after.getPositions(asNumpy=True).value_in_unit(unit.nanometer))[ligand]
    assert rmsd > 0.0 and np.isfinite(energy) and energy < before
    assert float(np.sqrt(((placed - dropped) ** 2).sum(axis=1).mean())) < 0.2
