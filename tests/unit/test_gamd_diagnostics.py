"""The boosts and pocket side chains of the configurations sampled in production."""
from dataclasses import replace

import numpy as np
import openmm as mm
import pytest
from conftest import path_check_case, reference_context

from cufep.alchemy.factory import bonded_pairs
from cufep.alchemy.gamd import basis_values, install_gamd, region_energies
from cufep.analysis.gamd import boost_summary, pocket_chi1
from cufep.sampling import hrex
from cufep.sampling.storage import read_samples
from cufep.sampling.worker import LegSpec


def test_boost_of_each_configuration_before_exchange_and_after_resume(dipeptides_in_water, tmp_path, monkeypatch):
    monkeypatch.setattr(hrex, "mix_replicas", lambda u, states, rng, neighbour_counts=None: (np.roll(states, 1), 1, 1))
    original, _, pos, box, ligand, pocket = dipeptides_in_water
    case = path_check_case(dipeptides_in_water, False, "different", "impropers")
    system = case["system"]
    install_gamd(system, ligand, pocket, bonded_pairs(original), hybrid=False)
    ctx = reference_context(system, pos, box)
    middle = case["states"][1]
    threshold = region_energies(basis_values(ctx), middle) + [20, 30]
    k = [0.02, 0.03]
    middle = replace(middle, gamd=tuple(zip(threshold, k, strict=True)))
    states = [case["states"][0], middle, case["states"][-1]]
    leg = tmp_path / "hrex"
    spec = LegSpec(name="boost", system_xml=mm.XmlSerializer.serialize(system),
                   states=[s.to_dict() for s in states], n_atoms=len(pos), backend="openmm", platform="Reference",
                   temperature_K=300.0, pressure_bar=None, barostat="none", timestep_fs=1.0,
                   steps_per_iteration=1, seed=5)
    frames = []
    for run in range(2):
        with hrex.ReplicaExchangeSampler(spec, leg, devices=[None], inline=True, log=lambda m: None) as sampler:
            if run:
                assert sampler.restore()
            else:
                sampler.initialize(pos, box)
            for _ in range(2):
                sampler.run(1, checkpoint_stride=1)
                frames.append(sampler.current_configurations()[0])
    samples = read_samples(leg)
    boosts = samples["gamd_boost"]
    assert boosts.shape == (4, 3, 2)
    assert np.all(boosts[:, [0, -1]] == 0)
    for i, positions in enumerate(frames):
        replica = np.flatnonzero(samples["states"][i] == 1).item()
        ctx.setPositions(positions[replica])
        energy = region_energies(basis_values(ctx), middle)
        expected = 0.5 * np.asarray(k) * np.maximum(threshold - energy, 0.0) ** 2
        assert boosts[i, 1] == pytest.approx(expected, abs=1e-6)
    summary = boost_summary(boosts[1:])["windows"]
    assert summary[0]["total"]["fraction_positive"] == 0
    assert summary[1]["total"]["mean"] == pytest.approx(boosts[1:, 1].sum(axis=1).mean())
    assert summary[1]["pocket"]["count"] == 3
    assert summary[1]["ligand"]["missing"] == 0


def test_chi1_follows_a_replica_and_only_counts_turns_in_production():
    # Replica 0 turns from +60 to -60 in window 1, then returns to 0. Replica 1 stays at 180.
    states = np.array([[0, 1], [0, 1], [1, 0], [0, 1]])
    site = np.zeros((4, 2, 2), dtype=np.float32)
    site[:, :, 1] = np.radians([[180, 60], [60, 180], [180, -60], [-60, 180]])
    samples = {"site": site, "states": states}
    record = {"columns": ["waters", "chi1_rad A:SER3"], "pocket_nm": 0.8}
    assert pocket_chi1(samples, 1, record) is None  # old site record
    record["chi1_nearest_ligand_nm"] = [0.34]
    row, = pocket_chi1(samples, 1, record)["residues"]
    assert row["residue"] == "A:SER3" and row["nearest_ligand_nm"] == 0.34
    assert row["crossings_by_window"] == [0, 1] and row["arrivals"] == 1
    assert row["occupancy"]["shares"] == pytest.approx([1 / 3] * 3)
    site[2, 1, 1] = np.nan
    assert pocket_chi1(samples, 1, record) is None
