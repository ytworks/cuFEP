"""Solvent transfer uses the same prepared edge, leg records and stored HREX conditions as a restart."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
import yaml

from cufep.benchmarks import configs, published, relative, reuse, runner

pytestmark = pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields", "kartograf", "lomap", "cinnabar")
EDGE = "toluene~phenol"


@pytest.fixture
def control(tmp_path, monkeypatch):
    """Prepare a real hybrid and synthesize its samples and the two results per repeat without MD."""
    from test_rbfe_network import _leg_result, _write_legs
    from test_rbfe_run import _config, _ligands, _protein

    from cufep.alchemy.schedule import fixed_schedule
    from cufep.rbfe.leg import build_leg, hybrid_leg_spec
    from cufep.rbfe.prep import prepare_edge
    from cufep.rbfe.run import edge_result, write_run_files
    from cufep.sampling.storage import LegStorage
    from cufep.workflow import analysis_record, equil_made_with, leg_seed, planned_iterations, record_digest

    source, target = tmp_path / "control", tmp_path / "target"
    ligands = _ligands(tmp_path, source)
    cfg = _config(tmp_path, source, "fixed")
    cfg.sampling.repeats = 2
    cfg.sampling.gcmc.enabled = False
    cfg.dynamics.timestep_fs = 3.0
    (tmp_path / "example.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    (tmp_path / "ref.csv").write_text("compound,exp_dg_kcal_mol\ntoluene,-5\nphenol,-5.6\n")
    (tmp_path / "edges.csv").write_text("Ligand 1,Ligand 2,ddG (kcal/mol)\ntoluene,phenol,-0.6\n")
    entry = {"states": 2, "edges": 1, "repeats": 2, "protein": str(tmp_path / "protein.pdb"),
             "ligands": str(tmp_path / "ligands.sdf"), "published_edges": str(tmp_path / "edges.csv"),
             "reference": str(tmp_path / "ref.csv"), "rbfe_example": str(tmp_path / "example.yaml")}
    for module in (runner, published, relative):
        monkeypatch.setattr(module, "load_registry", lambda: {"case": entry})
    configs.write_files("case", "rbfe", "full", source)
    configs.write_files("case", "rbfe", "full", target, settings={"sampling": {"gcmc": {"enabled": True}}})
    cfg, _, _ = configs.load_files(source, configs.read_index(source))
    write_run_files(source, cfg, ["toluene", "phenol"], cfg.network.edges, "published directed map", {})
    edge = source / "edges" / EDGE
    info = prepare_edge(cfg, *ligands, _protein(), edge, "cube")
    built = build_leg(cfg, edge, "solvent")
    schedule = fixed_schedule(["morph"], {"morph": 3}, rest2_scale=cfg.sampling.rest2.scale)
    s = cfg.sampling
    plan = planned_iterations(s.time_per_iteration_ps, 3.0, s.equilibration("solvent"), s.production("solvent"))
    n = plan.n_equilibration + plan.n_production
    for r in range(2):
        base = {**_leg_result(-1), "edge": EDGE, "repeat": r, "n_states": 3, "timestep_fs": 3.0,
                "production_ns": plan.n_production * plan.iteration_ps / 1000,
                "n_equilibration_iterations": plan.n_equilibration, "n_iterations_stored": n,
                "prepared_systems_sha256": record_digest(info["made_from"]), "water_moves": {"enabled": False},
                "dummy_bonded_terms": "separated", "analysis_record": analysis_record(cfg),
                "analysis": {"n_iterations_used": plan.n_production}, "equilibration_detected": None}
        _write_legs(source, EDGE, r, dict(base, leg="complex", delta_g=1.0 + r), dict(base, leg="solvent"))
        solvent = edge / f"repeat_{r}/solvent"
        schedule.save(solvent / "schedule.yaml", leg="solvent")
        made = equil_made_with(cfg, "solvent", False, leg_seed(cfg, r, "solvent"))
        np.savez(solvent / "equil.npz", timestep_fs=3.0, made_with=json.dumps(made))
        spec = hybrid_leg_spec(cfg, built, None, "solvent", f"{EDGE}/r{r}/solvent",
                               [st.to_dict() for st in schedule.states], "openmm", 3.0, plan.steps_per_iteration)
        store = LegStorage(solvent / "hrex", 3, 3)
        store.check_conditions(spec.conditions())
        store.set_plan(plan.n_equilibration, n, analysis_record(cfg))
        for _ in range(n):
            store.append(np.ones((3, 3)) * r, np.arange(3), np.ones(3))
        store.close()
        np.savez(solvent / "hrex/checkpoint.npz", iteration=n, extra=json.dumps({"rows": n}))
    summary = {"edges": [edge_result(edge, "toluene", "phenol", 2)], "ligands": ["toluene", "phenol"]}
    (source / "summary.json").write_text(json.dumps(summary))
    return source, target


def test_whole_map_reuses_all_repeats_despite_rounding_to_whole_md_steps(control):
    source, target = control
    records = reuse.reuse_solvent(source, target, dry_run=True)
    assert not (target / "edges").exists()
    assert reuse.reuse_solvent(source, target) == records
    receipt = json.loads((target / "edges/solvent_source.json").read_text())
    assert receipt["shared_solvent"] == records
    assert receipt["input_sha256"] == configs.read_index(source)["input_sha256"]
    assert [r["repeat"] for r in records] == [0, 1]
    for r in records:
        path = f"edges/{EDGE}/repeat_{r['repeat']}"
        assert not (target / path / "complex").exists()
        copied = target / path / "solvent"
        assert not (copied / "result.json").samefile(source / path / "solvent/result.json")
        assert r["samples_sha256"] == reuse.samples_digest(copied / "hrex")
        assert r["solvent_se_kcal_mol"] == pytest.approx(0.3)
        assert r["complex_dg_kcal_mol"] == pytest.approx((1 + r["repeat"]) / 4.184)
    with pytest.raises(ValueError, match="fresh"):
        reuse.reuse_solvent(source, target)


def test_partial_control_cannot_supply_samples_even_with_a_complete_old_summary(control):
    source, target = control
    solvent = source / f"edges/{EDGE}/repeat_1/solvent"
    (solvent / "started.json").write_text(json.dumps({"start_id": "new-run"}))
    with pytest.raises(ValueError, match="incomplete"):
        reuse.reuse_solvent(source, target)
    assert not (target / "edges").exists()


def test_rejects_a_different_implementation_and_changed_inputs_or_solvent_settings(control):
    source, target = control
    folder = configs.config_dir(target)
    index = configs.read_index(target)
    (folder / configs.INDEX).write_text(yaml.safe_dump(dict(index, implementation_sha256="other")))
    with pytest.raises(ValueError, match="implementation"):
        reuse.reuse_solvent(source, target)
    (folder / configs.INDEX).write_text(yaml.safe_dump(index))
    for name in (index["set"], index["compounds"][0]["file"]):
        data = yaml.safe_load((folder / name).read_text())
        data["sampling"]["production_ns"] *= 2
        (folder / name).write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="solvent settings"):
        reuse.reuse_solvent(source, target)
    (source.parent / "protein.pdb").write_text("REMARK updated\n")
    with pytest.raises(ValueError, match="inputs changed"):
        reuse.reuse_solvent(source, target)
    assert not (target / "edges").exists()


def test_a_consistent_but_wrong_prep_digest_does_not_identify_this_control(control):
    from cufep.workflow import WorkflowError, record_digest

    source, target = control
    edge = source / "edges" / EDGE
    path = edge / "prep/prep.json"
    info = json.loads(path.read_text())
    info["made_from"]["protein_sha256"] = "other"
    path.write_text(json.dumps(info))
    for file in edge.glob("repeat_*/*/result.json"):
        result = json.loads(file.read_text())
        result["prepared_systems_sha256"] = record_digest(info["made_from"])
        file.write_text(json.dumps(result))
    with pytest.raises(WorkflowError, match="other inputs"):
        reuse.reuse_solvent(source, target)
    assert not (target / "edges").exists()


def test_checkpoint_shorter_than_stored_samples_would_resume_and_change_the_paired_data(control):
    source, target = control
    file = source / f"edges/{EDGE}/repeat_1/solvent/hrex/checkpoint.npz"
    np.savez(file, iteration=1, extra=json.dumps({"rows": 1}))
    with pytest.raises(ValueError, match="incomplete"):
        reuse.reuse_solvent(source, target)
    assert not (target / "edges").exists()


def test_links_in_a_prepared_system_are_refused_even_for_a_dry_run(control):
    from cufep.workflow import WorkflowError

    source, target = control
    file = source / f"edges/{EDGE}/prep/complex_b_system.xml"
    file.rename(source / "elsewhere.xml")
    file.symlink_to(source / "elsewhere.xml")
    with pytest.raises(WorkflowError, match="link"):
        reuse.reuse_solvent(source, target, dry_run=True)
    assert not (target / "edges").exists()


def test_transfer_is_atomic_and_rechecks_the_digest_before_publishing_any_repeat(control, monkeypatch):
    source, target = control
    copy = reuse._copy_tree

    def corrupt(src, dst, **kwargs):
        copy(src, dst, **kwargs)
        if src.name == "solvent" and src.parent.name == "repeat_1":
            with next((dst / "hrex").glob("segment_*.h5")).open("ab") as fh:
                fh.write(b"damaged")

    monkeypatch.setattr(reuse, "_copy_tree", corrupt)
    with pytest.raises(ValueError, match="changed during transfer"):
        reuse.reuse_solvent(source, target)
    assert not (target / "edges").exists() and not list(target.glob(".reuse-*"))


def test_ordinary_relative_transfer_and_paired_resume(control, tmp_path):
    from cufep import solvent_reuse as ordinary
    from cufep.analysis.mbar import KCAL
    from cufep.rbfe.run import edge_result
    from cufep.workflow import WorkflowError

    source, _ = control
    cfg, _, _ = configs.load_files(source, configs.read_index(source))
    dest = tmp_path / "ordinary"
    cfg.output.dir, cfg.output.reuse_solvent_from = dest, source
    with pytest.raises(WorkflowError, match="implementation"):
        with ordinary.ordinary_run(cfg, False, None, None):
            pytest.fail("no proof of identical inputs")
    assert not dest.exists()
    (source / ordinary.ORIGIN).write_text(json.dumps(ordinary._inputs(cfg)))
    changed = cfg.model_copy(deep=True)
    changed.sampling.repeats = 1
    with pytest.raises(WorkflowError, match="different inputs"):
        with ordinary.ordinary_run(changed, False, None, None):
            pytest.fail("requested a different protocol")
    assert not dest.exists()
    cfg.resources.oversubscription_factor = 3
    cfg.resources.cpu_threads_per_worker = 4
    with ordinary.ordinary_run(cfg, False, None, None) as legs:
        assert legs == ["complex"]
        edge = dest / "edges" / EDGE
        for i in range(2):
            path = f"edges/{EDGE}/repeat_{i}/complex"
            assert not (dest / path).exists()
            shutil.copytree(source / path, dest / path)
            file = dest / path / "result.json"
            data = json.loads(file.read_text())
            data["delta_g"] += KCAL * (1 + i)
            file.write_text(json.dumps(data))
        shutil.copyfile(source / "network.json", dest / "network.json")
        row = edge_result(edge, "toluene", "phenol", 2)
        (dest / "summary.json").write_text(json.dumps({"edges": [row], "ligands": ["toluene", "phenol"]}))
    comparison = dest / ordinary.COMPARISON
    diff = json.loads(comparison.read_text())["differences"][EDGE]
    assert diff == pytest.approx({"difference_from_control": 1.5, "difference_se": .5, "shared_solvent_variance": .045})
    source.rename(tmp_path / "offline")
    changed = cfg.model_copy(deep=True)
    changed.sampling.gcmc.enabled = True
    with pytest.raises(WorkflowError, match="changed"):
        with ordinary.ordinary_run(changed, False, None, None):
            pytest.fail("a resume must use the original complex protocol")
    assert comparison.is_file()
    cfg.resources.cpu_threads_per_worker = 2
    cfg.resources.oversubscription_factor = "auto"
    with pytest.raises(InterruptedError):
        with ordinary.ordinary_run(cfg, False, None, None):
            raise InterruptedError
    assert not comparison.exists()
    data["delta_g_error"] = None
    file.write_text(json.dumps(data))
    with ordinary.ordinary_run(cfg, False, None, None):
        pass
    assert not comparison.exists()
    manifest = edge / "repeat_0/solvent/hrex/manifest.json"
    saved = manifest.read_bytes()
    attrs = json.loads(saved)
    attrs["attrs"]["n_equilibration_iterations"] += 1
    manifest.write_text(json.dumps(attrs))
    with pytest.raises(WorkflowError, match="changed"):
        with ordinary.ordinary_run(cfg, False, None, None):
            pytest.fail("changed equilibration length")
    manifest.write_bytes(saved)
    (edge / "repeat_0/solvent/schedule.yaml").write_text("changed")
    with pytest.raises(WorkflowError, match="changed"):
        with ordinary.ordinary_run(cfg, False, None, None):
            pytest.fail("changed schedule")


@pytest.mark.parametrize("protocol", ["abfe", "rbfe"])
def test_transfer_and_resume_compare_physics_independently_of_gpu_availability(protocol, tmp_path):
    from cufep import solvent_reuse as ordinary
    from cufep.config.schema import Config
    from cufep.rbfe.config import RbfeConfig
    from cufep.workflow import WorkflowError

    cfg = (Config if protocol == "abfe" else RbfeConfig).model_validate({
        "system": {"protein": "protein.pdb", "ligand" if protocol == "abfe" else "ligands": "poses.sdf"},
        "resources": {"gpus": [0]}})
    for digest in (reuse._settings, ordinary._target_digest):
        other = cfg.model_copy(deep=True)
        other.resources.gpus = [2, 3]
        assert digest(cfg) == digest(other)
        other.backend.precision = "double"
        assert digest(cfg) != digest(other)
    cfg.output.reuse_solvent_from = tmp_path / "control"
    dest = tmp_path / "file"
    dest.write_text("keep")
    link = tmp_path / "dangling"
    link.symlink_to(tmp_path / "absent")
    for target in (dest, link):
        cfg.output.dir = target
        with pytest.raises(WorkflowError, match="directory"):
            with ordinary.ordinary_run(cfg, False, None, None):
                pytest.fail("refuse before copying anything")
    assert dest.read_text() == "keep" and link.is_symlink() and not link.exists()
