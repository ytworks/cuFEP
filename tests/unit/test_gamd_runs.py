"""Calibrate intermediate windows, run replica exchange and continue it from disk on stock OpenMM."""
from __future__ import annotations

import json
import shutil

import numpy as np
import pytest
import test_paths
import test_rbfe_run

from cufep.alchemy.schedule import Schedule
from cufep.config.schema import Config, GamdConfig
from cufep.sampling.storage import read_samples
from cufep.workflow import LegJob, WorkflowError

prepared_ligand = test_paths.prepared_ligand
deterministic_cpu = test_rbfe_run.deterministic_cpu
pytestmark = pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields")


@pytest.fixture(autouse=True)
def short_calibration(monkeypatch, deterministic_cpu):
    # Shorten only the lengths of the ordinary MD. The statistics, coefficients, boosted
    # dynamics, all-state energies, analysis and checkpoint handling are the production code.
    monkeypatch.setattr(GamdConfig, "calibration_steps", lambda self, timestep_fs: (25, 8, 25))


def _check_run_and_restart(job, preflight, monkeypatch):
    from cufep.sampling import gamd

    result = job.runner()(job)
    assert "error" not in result, result
    path = job.leg_dir / "schedule.yaml"
    saved = path.read_bytes()
    schedule = Schedule.load(path)
    calibration = schedule.provenance["gamd"]
    assert calibration == result["gamd"]
    assert calibration["settings"]["n_samples"] == 8
    n = len(schedule.states)
    assert n >= 3
    assert schedule.states[0].gamd is schedule.states[-1].gamd is None
    assert schedule.rest2_scale == job.config["sampling"]["rest2"]["scale"]
    if schedule.rest2_scale > 1:
        assert all(s.rest2_scale > 1 for s in schedule.states[1:-1])
        assert calibration["settings"]["system"]["basis"] == "rest2-v1"
    for i, state in enumerate(schedule.states[1:-1], 1):
        (threshold, k), = state.gamd
        stats, = calibration["windows"][i]["statistics"]
        assert threshold == stats["max"] and stats["sd"] > 0 and k > 0

    samples = read_samples(job.leg_dir / "hrex")
    boost = samples["gamd_boost"]
    assert boost.shape == (result["n_iterations_stored"], n, 1)
    assert np.all(boost[:, (0, -1)] == 0)
    assert np.all(np.isfinite(boost)) and np.any(boost[:, 1:-1] > 0)
    assert np.all(np.isfinite(samples["u"]))
    first = result["n_equilibration_iterations"]
    for i, window in enumerate(result["gamd_boost"]["windows"]):
        assert window["ligand"]["count"] == len(boost) - first
        assert window["ligand"]["mean"] == pytest.approx(boost[first:, i, 0].mean())

    def no_more_calibration(*args, **kwargs):
        pytest.fail("a continuation must use the saved GaMD coefficients")

    monkeypatch.setattr(gamd, "calibrate", no_more_calibration)
    job.production_ns += 0.001
    job.config["sampling"]["production_ns"] = job.production_ns
    preflight()
    again = job.runner()(job)
    assert "error" not in again, again
    assert path.read_bytes() == saved and again["gamd"] == calibration
    after = read_samples(job.leg_dir / "hrex")
    assert len(after["u"]) > len(samples["u"])
    for key in ("u", "gamd_boost", "states"):
        np.testing.assert_array_equal(after[key][:len(boost)], samples[key])

    result_file = job.leg_dir / "result.json"
    saved_result = result_file.read_bytes()
    job.config["sampling"]["gamd"]["sigma0_kcal_per_mol"] = 5
    with pytest.raises(WorkflowError, match="GaMD"):
        preflight()
    assert path.read_bytes() == saved and result_file.read_bytes() == saved_result


@pytest.mark.parametrize("scale", [1, 1.5])
def test_abfe_adaptive_solvent_leg(tmp_path, prepared_ligand, monkeypatch, scale, repo):
    from cufep.workflow import check_leg_reuse

    lig = tmp_path / "ether"
    shutil.copytree(prepared_ligand[0], lig / "prep")
    (lig / "prep" / "prep.json").write_text(json.dumps({"made_from": {"ligand": lig.name}}))
    cfg = Config.model_validate({
        "system": {"protein": "p.pdb", "ligand": "l.sdf"},
        "backend": {"name": "openmm", "platform": "CPU"},
        "sampling": {"rest2": {"scale": scale}, "gamd": {"enabled": True},
                     "pre_equilibration": {"solvent": {"nvt_ns": 0.002, "npt_ns": 0.002, "md_ns": 0.004}},
                     "time_per_iteration_ps": 0.25, "checkpoint_interval_ps": 1.0,
                     "equilibration_ns": 0.001, "production_ns": 0.003},
        "analysis": {"lrc": "none", "error_blocks": [2], "part_error_blocks": 2,
                     "convergence_points": 2, "convergence_blocks": 2},
        "lambda_schedule": {"mode": "adaptive", "adaptive": {
            "initial_windows": {"solvent": {"discharge": 3, "vanish": 4}}, "max_windows": {"solvent": 7},
            "window_ps": 0.5, "sample_interval_ps": 0.1, "equilibration_ps": 0.0, "walk_ps": 0.2}},
        "resources": {"gpus": [], "cpu_threads_per_worker": 1}})
    job = LegJob(ligand=lig.name, leg="solvent", repeat=0, lig_dir=str(lig), devices=[None], inline=True,
                 config=cfg.model_dump(mode="json"), production_ns=cfg.sampling.production_ns)

    def preflight():
        check_leg_reuse(Config.model_validate(job.config), lig, job.leg, 0, {}, job.production_ns)

    _check_run_and_restart(job, preflight, monkeypatch)
    if scale > 1:
        monkeypatch.syspath_prepend(str(repo / "spikes"))
        from rest2_gamd_report import leg_record

        actual = Config.model_validate(job.config)
        actual.sampling.gamd.sigma0_kcal_per_mol = cfg.sampling.gamd.sigma0_kcal_per_mol
        # This toy uses 0.25 ps iterations, rounded to 62 steps of 4 fs. The real
        # 2.5 ps interval is exactly 625 steps and requires no such adjustment.
        item = dict(name=job.ligand, repeat=0, leg="solvent", production_ns=16 * 62 * 4 / 1e6, gcmc=False)
        stats = leg_record(lig, item, actual)
        assert stats["calibrations"] == stats["simulated"] - 2
        assert stats["md_ns"]["calibration"] > 0
        actual.backend.name = "cupotential"
        with pytest.raises(ValueError, match="backend"):
            leg_record(lig, item, actual)


@pytest.mark.needs("kartograf", "lomap", "cinnabar")
@pytest.mark.parametrize("scale", [1, 1.5])
def test_rbfe_fixed_solvent_leg(tmp_path, monkeypatch, scale):
    from cufep.rbfe import leg
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.prep import prepare_edge

    monkeypatch.setattr(leg, "MINIMIZE_STEPS", 100)
    monkeypatch.setattr(leg, "START_MD_PS", 0.2)
    out = tmp_path / "run"
    a, b = test_rbfe_run._ligands(tmp_path, out)
    cfg = test_rbfe_run._config(tmp_path, out, "fixed", windows=5)
    cfg.sampling.rest2.scale = scale
    cfg.sampling.gamd.enabled = True
    edge = out / "edges" / "toluene~phenol"
    prepare_edge(cfg, a, b, test_rbfe_run._protein(), edge, "cube", print)
    job = leg.EdgeLegJob(edge=edge.name, leg="solvent", repeat=0, edge_dir=str(edge), devices=[None], inline=True,
                         config=cfg.model_dump(mode="json"), production_ns=cfg.sampling.production_ns)

    def preflight():
        leg.check_leg_reuse(RbfeConfig.model_validate(job.config), edge, job.leg, 0)

    _check_run_and_restart(job, preflight, monkeypatch)
