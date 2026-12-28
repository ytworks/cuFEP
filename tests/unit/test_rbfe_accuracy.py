"""The four diagnostics cannot submit controls or produce a one-leg ddG."""
from pathlib import Path

import pytest
import yaml


@pytest.fixture
def pilot(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "spikes"))
    import rbfe_accuracy

    return rbfe_accuracy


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


def test_exactly_four_complex_jobs_and_no_relaunch_after_completion(pilot, tmp_path, monkeypatch):
    done, commands = set(), []

    def run(cmd, check):
        commands.append(cmd)
        done.add(Path(cmd[3]).parent)

    def verify(directory, name, cfg, arm):
        return {name: {"legs": {"complex": {}}}} if directory in done else None

    monkeypatch.setattr(pilot.subprocess, "run", run)
    monkeypatch.setattr(pilot, "verify", verify)
    for job in pilot.JOBS:
        target, arm, name = job
        directory = tmp_path / arm
        directory.mkdir()
        cfg = pilot.config(target, arm, directory)
        assert cfg.sampling.repeats == 1 and cfg.sampling.seed == 20261118
        assert cfg.sampling.record_amides and name in pilot.edges(target)
        for _ in range(2):
            pilot.batch(job, directory, cfg)
    assert [(Path(c[3]).parent.name, c[4:]) for c in commands] == [
        ("p1_linear15", ["--edge", "4a~4o", "--leg", "complex"]),
        ("p1_linear25", ["--edge", "ejm_50~ejm_48", "--leg", "complex"]),
        ("p2_pair20", ["--edge", "ejm_49~ejm_50", "--leg", "complex"]),
        ("p2_1ps", ["--edge", "ejm_49~ejm_50", "--leg", "complex"]),
    ]
    with pytest.raises(ValueError, match="unplanned"):
        pilot.prepare(tmp_path, ("tyk2", "w12", "ejm_49~ejm_50"))


def test_reject_mixed_repeats_extra_legs_and_a_missing_verified_result(pilot, tmp_path):
    name = "4a~4o"
    cfg = pilot.config("a2a", "p1_linear15", tmp_path)
    unit = tmp_path / "edges" / name
    for path in (unit / "repeat_1", unit / "repeat_0" / "solvent"):
        path.mkdir(parents=True)
        with pytest.raises(ValueError, match="unplanned"):
            pilot.verify(tmp_path, name, cfg, "p1_linear15")
        path.rmdir()
    (tmp_path / "verified.json").write_text("{}")
    with pytest.raises(ValueError, match="lost"):
        pilot.verify(tmp_path, name, cfg, "p1_linear15")


def test_control_sample_cannot_produce_a_diagnostic_ddg(pilot, tmp_path, monkeypatch):
    name = "ejm_50~ejm_48"
    cfg = pilot.config("tyk2", "p1_linear25", tmp_path)
    folder = tmp_path / "edges" / name / "repeat_0" / "complex"
    folder.mkdir(parents=True)
    (folder / "result.json").write_text("{}")
    file = tmp_path / "resolved_config.yaml"
    file.write_text(yaml.safe_dump(pilot.config("tyk2", "w12", tmp_path).model_dump(mode="json")))
    with pytest.raises(ValueError, match="changed resolved"):
        pilot.verify(tmp_path, name, cfg, "p1_linear25")
    file.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    quality = {"samples": {"ok": False}, "overlap": {"ok": True}}
    monkeypatch.setattr(pilot, "leg_result", lambda *args: ({"spacing": {}}, quality))
    row = pilot.verify(tmp_path, name, cfg, "p1_linear25")[name]
    assert "ddg" not in row and "se" not in row
    assert row["few_samples"] == ["complex"] and row["not_reliable"] == []


def test_interrupted_job_preserves_origin_and_stops_before_the_next_leg(pilot, tmp_path, monkeypatch):
    started = []

    def stop(job, directory, cfg):
        started.append(job)
        raise ValueError("missing result")

    monkeypatch.setattr(pilot, "batch", stop)
    monkeypatch.setattr(pilot, "prepare", lambda root, job: (root, None))
    monkeypatch.setattr(pilot, "verify", lambda *args: None)
    with pytest.raises(ValueError, match="missing result"):
        pilot.execute(tmp_path, {"image": "first"}, True)
    assert pilot.read(tmp_path / "state.json")["phase"] == "stopped"
    with pytest.raises(ValueError, match="differs"):
        pilot.execute(tmp_path, {"image": "changed"}, True)
    assert started == [pilot.JOBS[0]]
    (tmp_path / "origin.json").unlink()
    with pytest.raises(ValueError, match="missing pilot origin"):
        pilot.execute(tmp_path, {}, True)


def test_threshold_counterfactual_stops_at_first_divergence_or_rounding_tie(pilot):
    same = {"lambda": [0, .5, 1], "pair_overlap": [.1, .28], "bad_sections": [[0, .5]]}
    different = dict(same, pair_overlap=[.1, .23])
    tie = dict(same, pair_overlap=[.1, .25])
    rows = pilot.pair_decisions([same, different, tie])
    assert [r["sections25"] for r in rows] == [[[0, .5]], [[0, 1]]]
    assert pilot.pair_decisions([tie, same])[0]["sections25"] is None
