"""The combined comparison cannot submit a control or silently change another setting."""
import copy
import json
from types import SimpleNamespace

import pytest
import yaml


@pytest.fixture
def runner(monkeypatch, repo):
    monkeypatch.syspath_prepend(str(repo / "spikes"))
    monkeypatch.setenv("CUFEP_DATA", str(repo))
    monkeypatch.setattr("cufep.scheduler.detect_gpus", lambda: [0, 1])
    import rest2_gamd_jobs

    return rest2_gamd_jobs


def test_dry_queue_has_all_cases_once_and_never_launches(runner, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "main_snapshot", lambda _source, root: runner.snapshot(root))
    monkeypatch.setattr(runner, "dispatch", lambda *_: pytest.fail("dry run submitted a job"))
    monkeypatch.setattr("sys.argv", ["jobs", "--main-source", "unused", "--id", "test"])
    runner.main()
    queue = json.loads(capsys.readouterr().out)["jobs"]
    assert len(queue) == len({(r["case"], r["name"], r["repeat"], r["leg"]) for r in queue}) == 284
    assert sum(r["gcmc"] for r in queue) == 43
    for row in queue:
        assert row["gamd"] and row["rest2_scale"] == 1.5
        if row["case"].startswith("abfe/"):
            assert row["production_ns"] == 10 and not row["gcmc"]
        else:
            assert row["production_ns"] == 5 and row["gcmc"] == (row["leg"] == "complex")
    assert not list(tmp_path.iterdir())


def test_modified_reference_is_refused_before_import(runner, tmp_path):
    (tmp_path / "src" / "cufep").mkdir(parents=True)
    with pytest.raises(ValueError, match="main-source"):
        runner.main_snapshot(tmp_path, tmp_path)


@pytest.mark.parametrize("case,file,repeats", [("rbfe/tyk2", "timing.json", 1),
                                                ("abfe/a2a", "timing_rerun.json", 3)])
def test_pilot_cost_counts_the_allocation_once_including_both_legs(runner, tmp_path, case, file, repeats):
    record = runner.snapshot(tmp_path, True)[case]
    (tmp_path / file).write_text(json.dumps(dict(wall_seconds=1800, gpus=[0, 1])))
    legs = [{"md_ns": {"adaptive": i, "calibration": 2}} for i in range(2 * repeats)]
    runner.pilot_cost(tmp_path, case, record, legs)
    cost = json.loads((tmp_path / "pilot_cost.json").read_text())
    assert cost["pilot_gpu_hours"] == 1
    assert cost["estimated_group_gpu_hours"] == len(record["names"])
    assert cost["pilot_md_ns_per_leg"] == [leg["md_ns"] for leg in legs]


def test_audit_rejects_an_ordinary_change_and_hidden_or_ill_typed_overrides(runner, tmp_path):
    m, b = runner.snapshot(tmp_path), runner.snapshot(tmp_path, True)
    assert b["abfe/tyk2"]["benchmark"]["sampling"]["production_ns"] == 5
    a = copy.deepcopy(m)
    a["rbfe/tyk2"]["requested"]["sampling"]["gcmc"]["enabled"] = 1
    with pytest.raises(ValueError, match="gcmc.enabled"):
        runner.audit(m, a, b)
    b["abfe/a2a"]["resolved"]["resources"]["gpus"].reverse()
    with pytest.raises(ValueError, match="resources.gpus"):
        runner.audit(m, m, b)
    with pytest.raises(ValueError, match="only combined"):
        runner.jobs("rbfe/a2a", m["rbfe/a2a"], "pilot")


@pytest.mark.parametrize("case", ["rbfe/tyk2", "abfe/a2a"])
def test_dispatch_checks_the_actual_leg_batch_before_the_scheduler(runner, tmp_path, monkeypatch, case):
    from cufep import run
    from cufep.rbfe import run as rbfe
    from cufep.rbfe.leg import EdgeLegJob
    from cufep.workflow import LegJob

    record = runner.snapshot(tmp_path, True)[case]
    rows = runner.jobs(case, record, "pilot")
    out = tmp_path / case
    name = rows[0]["name"]
    payload = copy.deepcopy(record["resolved"])
    batch = []
    for row in rows:
        args = dict(config=payload, devices=[], leg=row["leg"], repeat=row["repeat"],
                    production_ns=row["production_ns"])
        if case.startswith("rbfe/"):
            batch.append(EdgeLegJob(edge=name, edge_dir=str(out / "edges" / name), **args))
        else:
            batch.append(LegJob(ligand=name, lig_dir=str(out / name), **args))
    launches = []

    def submit(cfg, **selection):
        run.execute_jobs(batch, [0, 1], "auto", None, out)
        repeats = [{"repeat": i, "ddg": 0.0, "dg_bind": 0.0} for i in range(cfg.sampling.repeats)]
        if case.startswith("rbfe/"):
            assert selection["only_edges"] == [name]
            return {"edges": [dict(edge=name, ddg=0.0, repeats=repeats)]}
        assert selection["only_ligands"] == [name]
        return [dict(ligand=name, dg_bind=0.0, repeats=repeats)]

    monkeypatch.setattr(run, "run", submit)
    monkeypatch.setattr(rbfe, "run_rbfe", submit)
    monkeypatch.setattr(run, "execute_jobs", lambda *args: launches.append(args))
    payload["sampling"]["gamd"]["enabled"] = False
    with pytest.raises(ValueError, match="gamd.enabled"):
        runner.dispatch(case, record, rows)
    payload["sampling"]["gamd"]["enabled"] = True
    batch.append(batch[0])
    with pytest.raises(ValueError, match="queue"):
        runner.dispatch(case, record, rows)
    batch.pop()
    assert not launches
    runner.dispatch(case, record, rows)
    assert len(launches) == 1


@pytest.mark.needs("openff.toolkit", "rdkit")
@pytest.mark.parametrize("case,pilot", [("rbfe/tyk2", "ejm_31~ejm_42"), ("rbfe/a2a", "4a~4o"),
                                        ("abfe/tyk2", "jmc_23"), ("abfe/a2a", "4g")])
def test_real_drivers_and_sdf_reach_the_guard_without_md(runner, tmp_path, monkeypatch, case, pilot):
    from cufep import run
    from cufep.rbfe import prep

    record = runner.snapshot(tmp_path, True)[case]
    rows = runner.jobs(case, record, "pilot")
    protein = SimpleNamespace(write_pdb=lambda path: None)
    monkeypatch.setattr(run, "prepare_protein_and_settings", lambda cfg, *_: (*runner.resolve(cfg), protein))
    monkeypatch.setattr(run, "prepare_ligand", lambda *_: None)
    monkeypatch.setattr(run, "prepared_record", lambda *_: {})
    monkeypatch.setattr(run, "check_interaction_inputs", lambda *_: None)
    monkeypatch.setattr(run, "check_before_jobs", lambda *_: None)
    monkeypatch.setattr(prep, "prepare_edge", lambda *_: {"legs": {r["leg"]: {"n_atoms_a": 3} for r in rows}})
    guard = runner.guard
    checked = []

    def inspect(*args):
        guard(*args)
        checked.append(args[3])

    def stop(batch, *_):
        assert checked == [batch] and {job.name for job in batch} == {pilot}
        raise RuntimeError("stopped before scheduling")

    monkeypatch.setattr(runner, "guard", inspect)
    monkeypatch.setattr(run, "execute_jobs", stop)
    with pytest.raises(RuntimeError, match="stopped before scheduling"):
        runner.dispatch(case, record, rows)


def test_remaining_batch_reuses_the_pilot_once_and_refuses_mismatches(runner, tmp_path, monkeypatch):
    case = "abfe/tyk2"
    record = runner.snapshot(tmp_path, True)[case]
    out = tmp_path / case
    history = []

    def dispatch(_case, _record, rows):
        history.extend(rows)
        (out / "summary.json").write_text("[]")
        (out / "resolved_config.yaml").write_text(yaml.safe_dump(record["resolved"]))

    monkeypatch.setattr(runner, "dispatch", dispatch)
    monkeypatch.setattr(runner, "verify_legs", lambda *_: None)
    runner.run_phase(tmp_path, case, record, "pilot")
    with pytest.raises(FileExistsError):
        runner.run_phase(tmp_path, case, record, "pilot")
    (out / "summary.json").write_text("[{}]")
    with pytest.raises(ValueError, match="summary.json"):
        runner.run_phase(tmp_path, case, record, "remaining")
    (out / "summary.json").write_text("[]")
    stale = out / record["names"][1]
    stale.mkdir()
    with pytest.raises(ValueError, match="previous calculation"):
        runner.run_phase(tmp_path, case, record, "remaining")
    stale.rmdir()
    runner.run_phase(tmp_path, case, record, "remaining")
    with pytest.raises(ValueError, match="already started"):
        runner.run_phase(tmp_path, case, record, "remaining")
    assert history == runner.jobs(case, record, "full")
    link = tmp_path / "elsewhere"
    link.symlink_to(out, target_is_directory=True)
    with pytest.raises(ValueError, match="link"):
        runner.run_phase(link, case, record, "pilot")


def test_combined_restart_must_match_the_queue_and_pilot_recovery_stops_later_jobs(runner, tmp_path, monkeypatch):
    case = "rbfe/tyk2"
    record = runner.snapshot(tmp_path, True)[case]
    out = tmp_path / case
    calls = []

    def start(_case, _record, batch):
        calls.append(batch)
        (out / "summary.json").write_text("{}")
        (out / "resolved_config.yaml").write_text(yaml.safe_dump(record["resolved"]))

    def recovered(*_):
        raise ValueError("backend changed")

    monkeypatch.setattr(runner, "dispatch", start)
    monkeypatch.setattr(runner, "verify_legs", recovered)
    with pytest.raises(ValueError, match="backend changed"):
        runner.run_phase(tmp_path, case, record, "pilot")
    queue = out / "pilot.json"
    assert not (out / "pilot.done").exists()
    queue.write_text("[]")
    with pytest.raises(ValueError, match="pilot.json"):
        runner.run_phase(tmp_path, case, record, "pilot", resume=True)
    assert len(calls) == 1
    queue.write_text(json.dumps(calls[0]))
    monkeypatch.setattr(runner, "verify_legs", lambda *_: None)
    runner.run_phase(tmp_path, case, record, "pilot", resume=True)
    assert calls[0] == calls[1]
    with pytest.raises(ValueError, match="completed"):
        runner.run_phase(tmp_path, case, record, "pilot", resume=True)
    monkeypatch.setattr(runner, "verify_legs", recovered)
    with pytest.raises(ValueError, match="backend changed"):
        runner.run_phase(tmp_path, case, record, "remaining")
    assert len(calls) == 2 and not (out / "remaining.json").exists()
