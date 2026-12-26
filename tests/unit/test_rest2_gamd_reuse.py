"""A saved combined leg must keep the same windows, calibration, starts and checkpoint."""
import json
import shutil
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cufep.alchemy.gamd import REST2_BASIS
from cufep.alchemy.gamd_schedule import check_job, freeze, replica_identity, without_calibration
from cufep.alchemy.schedule import Schedule, fixed_schedule
from cufep.config.schema import Config, GamdConfig
from cufep.sampling.gamd import settings
from cufep.sampling.hrex import ReplicaExchangeSampler
from cufep.sampling.storage import ConditionsError, check_gamd_restart
from cufep.sampling.worker import LegSpec
from cufep.workflow import WorkflowError, has_starts_of, leg_seed, publish_windows


def frozen_leg(directory, hybrid, other_start=False):
    directory.mkdir()
    counts = {"morph": 2} if hybrid else {"discharge": 1, "vanish": 1}
    schedule = fixed_schedule(list(counts), counts, rest2_scale=1.5)
    schedule.state_ids = [0, 2, 1]  # The middle window was added last.
    spec = settings(GamdConfig(enabled=True), 4.0,
                    {"regions": [{"name": "ligand"}], "basis": REST2_BASIS, "sha256": "force"})
    runs = [{"calibrated_state": s, "statistics": None} for s in schedule.states]
    runs[1] = {"calibrated_state": replace(schedule.states[1], gamd=((2.0, 0.5),)),
               "statistics": [{"min": 0.0, "max": 2.0, "mean": 1.0, "sd": 1.0}]}
    freeze(schedule, spec, runs)
    configs = []
    for i in range(3):
        start = (np.full((4, 3), float(i)), np.eye(3), np.zeros((4, 3)))
        if hybrid:
            start += (np.array([i != 1, other_start]),)
        elif other_start:
            start[2][0, 0] += 1.0
        configs.append(start)
    origin = {"edge": "a~b", "leg": "complex"} if hybrid else {"ligand": "lig", "leg": "solvent"}
    seed = leg_seed(SimpleNamespace(sampling=SimpleNamespace(seed=20261118)), 0, origin["leg"])
    arrays = publish_windows(directory, schedule, configs, {}, repeat=0, seed=seed, **origin)
    saved = Schedule.load(directory / "schedule.yaml")
    leg = LegSpec(name="combined", protocol=saved.protocol, system_xml="synthetic", n_atoms=4,
                  states=[s.to_dict() for s in saved.states], gcmc=SimpleNamespace(waters=[0, 1]) if hybrid else None,
                  **replica_identity(saved))
    return saved, leg, arrays


@pytest.mark.parametrize("hybrid", [True, False])
def test_a_whole_calibrated_leg_cannot_be_moved_to_another_repeat(tmp_path, hybrid):
    from cufep import workflow
    from cufep.engine.leg import path_result
    from cufep.rbfe import leg as relative
    from cufep.rbfe.config import RbfeConfig

    sampling = {"repeats": 2, "gamd": {"enabled": True}}
    if hybrid:
        unit, leg = tmp_path / "a~b", "complex"
        cfg = RbfeConfig.model_validate({"system": {"protein": "p.pdb", "ligands": "l.sdf"},
                                         "sampling": {**sampling, "terminal_flip": {"enabled": False}}})
    else:
        unit, leg = tmp_path / "lig", "solvent"
        cfg = Config.model_validate({"system": {"protein": "p.pdb", "ligand": "l.sdf"},
                                     "alchemy": {"torsion_softening": "off"}, "sampling": sampling,
                                     "analysis": {"lrc": "none"}})
    original, foreign = (unit / f"repeat_{r}" / leg for r in range(2))
    original.parent.mkdir(parents=True)
    schedule, spec, starts = frozen_leg(original, hybrid)
    with ReplicaExchangeSampler(spec, original / "hrex", inline=True) as sampler:
        sampler.initialize(*starts)
        sampler.storage.set_plan(0, 1)
        sampler.storage.append(np.eye(3), np.arange(3), np.ones(3))
        sampler.iteration = 1
        sampler.checkpoint()
    check_job(schedule, original, cfg)
    shutil.copytree(original, foreign)
    made = workflow.equil_made_with(cfg, leg, False, leg_seed(cfg, 1, leg))
    np.savez(foreign / "equil.npz", made_with=json.dumps(made), timestep_fs=4.0)
    with pytest.raises(WorkflowError, match="GaMD.*different job"):
        if hybrid:
            relative.check_leg_reuse(cfg, unit, leg, 1)
        else:
            workflow.check_leg_reuse(cfg, unit, leg, 1, {}, 10.0)
    with pytest.raises(WorkflowError, match="GaMD.*different job"):
        path_result(foreign, cfg, {"leg": leg, "repeat": 1}, {})


@pytest.mark.parametrize("hybrid", [False, True])
def test_saved_result_alone_cannot_count_for_a_different_job(tmp_path, hybrid):
    from cufep.rbfe.run import finished_leg_result
    from cufep.workflow import leg_state

    schedule, _, _ = frozen_leg(tmp_path / "source", hybrid)
    calibration = schedule.provenance["gamd"]
    identity = {k: v for k, v in calibration["job"].items() if k != "seed"}
    unit = tmp_path / identity["edge" if hybrid else "ligand"]
    here = unit / "repeat_0" / identity["leg"]
    here.mkdir(parents=True)
    result = dict(identity, gamd=calibration, n_states=3, delta_g=1.0, delta_g_error=0.1,
                  quality={"overlap": {"lowest": 0.5, "ok": True}, "samples": {}})
    (here / "result.json").write_text(json.dumps(result))
    assert leg_state(here) == ("finished", result)
    if hybrid:
        assert finished_leg_result(here) == result
    for other in (unit / "repeat_1" / here.name, unit / "repeat_0" / ("solvent" if hybrid else "complex"),
                  tmp_path / "other" / "repeat_0" / here.name):
        shutil.copytree(here, other)
        state, error = leg_state(other)
        assert state == "failed" and "different job" in error["error"]
        if hybrid:
            with pytest.raises(WorkflowError, match="GaMD.*different job"):
                finished_leg_result(other)
    # Even a valid directory cannot take a relabelled result or a damaged calibration.
    (here / "result.json").write_text(json.dumps(dict(result, repeat=1)))
    assert leg_state(here)[0] == "failed"
    del calibration["job"]
    (here / "result.json").write_text(json.dumps(result))
    assert leg_state(here)[0] == "failed"
    # Earlier standalone results have neither a REST2 basis nor a job in the calibration.
    old = dict(result, gamd={"settings": {"system": {}}})
    (here / "result.json").write_text(json.dumps(old))
    assert leg_state(here) == ("finished", old)


@pytest.mark.parametrize("hybrid", [False, True])
def test_a_different_start_cannot_be_substituted_even_with_identical_coefficients(tmp_path, hybrid):
    first, other = tmp_path / "one", tmp_path / "two"
    schedule, _, _ = frozen_leg(first, hybrid)
    frozen_leg(other, hybrid, other_start=True)
    assert has_starts_of(first, schedule)
    assert not replica_identity(without_calibration(schedule))
    with pytest.raises(WorkflowError, match="does not match the GaMD calibration"):
        has_starts_of(other, schedule)


@pytest.mark.parametrize("sampled", [False, True])
def test_the_start_checkpoint_and_the_samples_are_checked_before_any_write(tmp_path, sampled):
    first, second = tmp_path / "one", tmp_path / "two"
    _, spec, starts = frozen_leg(first, True)
    _, other, different = frozen_leg(second, True, other_start=True)
    for path, leg, arrays in ((first, spec, starts), (second, other, different)):
        with ReplicaExchangeSampler(leg, path / "hrex", inline=True) as sampler:
            sampler.initialize(*arrays)
            if sampled:
                sampler.storage.append(np.eye(3), np.arange(3), np.ones(3))
                sampler.state_of_replica = np.array([1, 2, 0])
                sampler.iteration = 1
                sampler.checkpoint()
    hrex = first / "hrex"
    with ReplicaExchangeSampler(spec, hrex, inline=True) as sampler:
        assert sampler.restore()
        np.testing.assert_array_equal(sampler.arrays.won[sampler.cur], starts[3])
        assert list(sampler.state_of_replica) == ([1, 2, 0] if sampled else [0, 1, 2])

    def refused(leg):
        before = {f.name: f.read_bytes() for f in hrex.iterdir()}
        with pytest.raises(ConditionsError, match="GaMD"):
            with ReplicaExchangeSampler(leg, hrex, inline=True):
                pytest.fail("a mismatched leg was opened for writing")
        assert before == {f.name: f.read_bytes() for f in hrex.iterdir()}

    refused(other)
    refused(replace(spec, state_ids=[0, 1, 2]))
    refused(replace(spec, system_xml="changed torsions"))
    (hrex / "checkpoint.npz").write_bytes((second / "hrex" / "checkpoint.npz").read_bytes())
    refused(spec)


@pytest.mark.parametrize("field", ["positions", "velocities", "boxes", "water_on", "state_of_replica",
                                   "extra", "iteration", "skipped", "missing"])
def test_a_damaged_checkpoint_cannot_broadcast_or_truncate_samples(tmp_path, field):
    leg = tmp_path / "leg"
    _, spec, starts = frozen_leg(leg, True)
    hrex = leg / "hrex"
    with ReplicaExchangeSampler(spec, hrex, inline=True) as sampler:
        sampler.initialize(*starts)
        sampler.storage.set_plan(0, 2)
        sampler.storage.append(np.eye(3), np.arange(3), np.ones(3))
        sampler.iteration = 1
        sampler.checkpoint()
    path = hrex / "checkpoint.npz"
    with np.load(path, allow_pickle=False) as checkpoint:
        data = dict(checkpoint)
    if field in {"iteration", "skipped"}:
        data["iteration"] = 0 if field == "iteration" else 2
    elif field in {"extra", "missing"}:
        del data["extra" if field == "extra" else "velocities"]
    else:
        data[field] = data[field][:1]
    np.savez(path, **data)
    before = {f.name: f.read_bytes() for f in hrex.iterdir()}
    with pytest.raises(ConditionsError, match="GaMD"):
        with ReplicaExchangeSampler(spec, hrex, inline=True):
            pytest.fail("a malformed checkpoint was opened for writing")
    assert before == {f.name: f.read_bytes() for f in hrex.iterdir()}


def test_abfe_start_checkpoint_uses_the_backend_the_run_would_choose(tmp_path, monkeypatch):
    from cufep import workflow

    cfg = Config.model_validate({"system": {"protein": "p.pdb", "ligand": "l.sdf"},
                                 "resources": {"gpus": [2]}, "sampling": {"gamd": {"enabled": True}}})
    (tmp_path / "prep").mkdir()
    (tmp_path / "prep" / "solvent_system.xml").touch()
    (tmp_path / "repeat_0").mkdir()
    leg = tmp_path / "repeat_0" / "solvent"
    schedule, spec, starts = frozen_leg(leg, False)
    np.savez(leg / "equil.npz", timestep_fs=4.0, box=np.eye(3))
    built = SimpleNamespace(alch=SimpleNamespace(system=object()),
                            gamd=schedule.provenance["gamd"]["settings"]["system"])
    monkeypatch.setattr(workflow, "load_prepared", lambda *_args: {})
    monkeypatch.setattr(workflow, "leg_system", lambda *_args: (None, None))
    monkeypatch.setattr(workflow, "alchemical_leg", lambda *_args: built)
    monkeypatch.setattr(workflow, "leg_spec", lambda *args, **_kw: replace(spec, backend=args[5]))

    def choose(_cfg, system, _log, device):
        assert system is built.alch.system and device == 2
        return "openmm", []

    monkeypatch.setattr(workflow, "_choose_backend", choose)
    with ReplicaExchangeSampler(replace(spec, backend="cupotential"), leg / "hrex", inline=True) as sampler:
        sampler.initialize(*starts)
    current = workflow.conditions_of_this_run(cfg, tmp_path, "solvent", 0, {}, "cupotential", 0)
    assert current["backend"] == "openmm"
    with pytest.raises(ConditionsError, match="conditions differ"):
        check_gamd_restart(leg / "hrex", current)
