"""Pilot reuses preparation alone, with independent repeats and no automatic rollout."""
import json
import math
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def pilot(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "spikes"))
    import rbfe_accuracy

    return rbfe_accuracy


def test_only_preselected_edges_repeated_and_conditions_are_separate(pilot):
    jobs = list(pilot.queue())
    for target in pilot.PILOT:
        for arm in pilot.ARMS:
            selected = [(r, names) for t, k, r, names in jobs if (t, k) == (target, arm)]
            assert [r for r, names in selected] == [0, 1, 2]
            for r, names in selected:
                assert set(names) < set(pilot.edges(target))
                assert set(names) <= set(pilot.selection(target, "w12"))
                assert set(pilot.PILOT[target]) <= set(names)
                cfg = pilot.settings(target, arm, r)
                assert cfg["sampling"]["seed"] == 20261118 + 7919 * r and cfg["sampling"]["repeats"] == 1
                assert set("~".join(ab) for ab in cfg["network"]["edges"]) == set(pilot.edges(target))
                assert ("forcefield" in cfg) == (arm in pilot.CHARGES)
                assert cfg["sampling"]["rest2"].get("normalize_improper_order", False) == (arm in pilot.P1)


def test_changed_edge_settings_rejected_before_reusing_a_directory(pilot, tmp_path):
    target, arm = "tyk2", "p1_geometric25"
    cfg = pilot.settings(target, arm, 2)
    full = pilot.check_files(tmp_path, target, cfg)
    assert full.sampling.rest2.scale == 2.5 and full.sampling.rest2.ladder == "geometric"
    assert full.sampling.record_amides
    edge = pilot.config_dir(tmp_path) / (pilot.PILOT[target][0] + ".yaml")
    data = yaml.safe_load(edge.read_text())
    data["sampling"]["seed"] = 1
    edge.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="changed"):
        pilot.check_files(tmp_path, target, cfg)


def test_prep_copy_is_complete_independent_and_never_repaired_silently(pilot, tmp_path):
    src, dst = tmp_path / "original", tmp_path / "edge" / "prep"
    src.mkdir()
    (src / "prep.json").write_text("{}")
    with pytest.raises(ValueError, match="incomplete"):
        pilot.hashes(src)
    for leg in ("complex", "solvent"):
        for end in "ab":
            (src / f"ligand_{end}.json").write_text(end)
            for suffix in ("_system.xml", "_topology.json", ".npz", ".pdb"):
                (src / f"{leg}_{end}{suffix}").write_text(leg)
    hashes = pilot.hashes(src)
    pilot.copy_prep(src, dst, hashes)
    (dst / "complex_b.npz").write_text("different position")
    with pytest.raises(ValueError, match="differs"):
        pilot.copy_prep(src, dst, hashes)
    assert pilot.hashes(src) == hashes


def test_uncertainty_uses_independent_runs_and_flags_exclude_both_arms(pilot, tmp_path):
    target, variant = "a2a", "p3_nagl"
    names = pilot.selection(target, variant)
    for label, values in (("w12", [1, 2, 3]), (variant, [1, 3, 5])):
        for r, value in enumerate(values):
            path = tmp_path / target / label / f"r{r}"
            path.mkdir(parents=True)
            rows = {name: dict(ddg=value+i, se=0.01, not_reliable=[],
                               few_samples=["complex"] if label == variant and r == 2 and i == 0 else [])
                    for i, name in enumerate(names)}
            (path / "verified.json").write_text(json.dumps(rows))
    summary = pilot.summarize(tmp_path, target, variant)
    first = summary["rows"][1]
    assert first["change"] == 1 and first["change_se"] == pytest.approx(math.sqrt(5/3))
    assert first["r0_minus_mean"] == -2
    assert summary["flagged"] == [names[0]]
    assert summary["without_flags"]["w12"]["rmse"] != summary["main"]["w12"]["rmse"]


def test_interruption_keeps_the_original_inputs_and_stops_before_the_next_batch(pilot, tmp_path, monkeypatch):
    jobs = [dict(target=t, arm=a, repeat=r, names=names) for t, a, r, names in list(pilot.queue())[:2]]
    origin = dict(sha256={"ligands.sdf": "original"}, jobs=jobs)
    started = []

    def stop(root, target, arm, r, names):
        started.append(target)
        raise ValueError("missing leg")

    monkeypatch.setattr(pilot, "batch", stop)
    with pytest.raises(ValueError, match="missing leg"):
        pilot.execute(tmp_path, origin)
    assert pilot.read(tmp_path / "state.json")["phase"] == "stopped"
    with pytest.raises(ValueError, match="differs"):
        pilot.execute(tmp_path, dict(origin, sha256={"ligands.sdf": "different"}))
    assert started == [jobs[0]["target"]]
    (tmp_path / "origin.json").unlink()
    with pytest.raises(ValueError, match="missing pilot origin"):
        pilot.execute(tmp_path, origin)
