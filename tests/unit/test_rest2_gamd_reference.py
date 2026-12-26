"""The only eligible baseline is the full stored directed-edge w12 score."""
import copy
import json

import pytest
import yaml


@pytest.fixture
def archive(tmp_path, monkeypatch, repo):
    monkeypatch.syspath_prepend(str(repo / "spikes"))
    monkeypatch.setenv("CUFEP_DATA", str(repo))
    monkeypatch.setattr("cufep.scheduler.detect_gpus", lambda: list(range(8)))
    import rest2_gamd_jobs as jobs
    import rest2_gamd_reference as reference

    def create(target):
        case = jobs.snapshot(tmp_path / "new")[f"rbfe/{target}"]
        cfg = case["resolved"]
        cfg["backend"]["name"] = "cupotential"
        old = copy.deepcopy(cfg)
        old["lambda_schedule"]["windows"] = 11
        registry = reference.load_registry()[target]
        for key in ("protein", "ligands"):
            old["system"][key] = f"/opt/cufep/{registry[key]}"
        old["output"]["dir"] = "/work/old"
        directory = tmp_path / "rbfe" / target / "w12"
        directory.mkdir(parents=True)
        (directory / "resolved_config.yaml").write_text(yaml.safe_dump(old))
        (tmp_path / "origin.json").write_text(json.dumps(reference.ORIGIN))
        exp = {k: v["exp"] for k, v in reference.read_reference(target).items()}
        inputs = dict(ligands=list(exp), experiment_kcal_mol=exp)
        (directory / "network.json").write_text(json.dumps(dict(inputs, edges=cfg["network"]["edges"])))
        analysis = reference.analysis_record(reference.RbfeConfig.model_validate(cfg))
        names = case["names"]
        summary = dict(inputs, edges=[], failed_in_this_run=[])
        score = dict(common=names, scores={"w12": dict(n=len(names), rmse=7.125)})
        group = dict(target=target, expected=names, coverage={"w12": len(names)}, rows=[])
        if target == "a2a":
            group.update(common=names[:2], scores={"w12": dict(n=2, rmse=0.0)}, complete_arms=score)
        else:
            group.update(score)
        for name in names:
            a, b = name.split("~")
            flags = dict(few_samples=["complex"], not_reliable=[])
            summary["edges"].append(dict(flags, edge=name, ligand_a=a, ligand_b=b, ddg=1.0, exp_ddg=2.0, se=0.1,
                                         repeats=[dict(repeat=0, warnings=["kept"])]))
            legs = {}
            for leg in ("complex", "solvent"):
                common = dict(n_states=12, production_ns=5.0, backend="cupotential", timestep_fs=4.0)
                legs[f"0/{leg}"] = dict(common, initial_windows=12, initial_peak=1.45,
                                        initial_lambdas=reference.INITIAL, gamd=None, gamd_boost=None)
                result = dict(common, edge=name, leg=leg, repeat=0, analysis_record=analysis, origin_not_recorded=[],
                              n_iterations_stored=2400, n_equilibration_iterations=400, dummy_bonded_terms="separated",
                              lrc_method="none", water_moves=dict(enabled=leg == "complex"),
                              rest2=dict(scale=1.5, region="perturbed"))
                path = directory / "edges" / name / "repeat_0" / leg
                path.mkdir(parents=True)
                (path / "result.json").write_text(json.dumps(result))
            group["rows"].append(dict(flags, id=name, arm="w12", n=1, complete=True, failures=None,
                                      inconsistent_edges=[], prediction=1.0, experiment=2.0, se=0.1, legs=legs))
        (directory / "summary.json").write_text(json.dumps(summary))
        (tmp_path / "full.json").write_text(json.dumps(dict(scope="full", groups=[group])))
        return case, directory

    return reference.saved, create


@pytest.mark.parametrize("target", ["tyk2", "a2a"])
def test_reads_full_stored_score_without_rescoring_or_excluding_warnings(archive, tmp_path, target):
    saved, create = archive
    case, _ = create(target)
    found = saved(target, tmp_path, case)
    assert not found["problems"]
    assert found["rmse"] == 7.125  # deliberately inconsistent with the synthetic predictions
    assert [r["id"] for r in found["rows"]] == case["names"]
    assert found["rows"][0]["warnings"] == ["kept"]
    path = tmp_path / "full.json"
    data = json.loads(path.read_text())
    del data["groups"][0]["complete_arms" if target == "a2a" else "scores"]
    path.write_text(json.dumps(data))
    missing = saved(target, tmp_path, case)
    assert missing["rmse"] is None and missing["problems"]


def test_settings_inputs_and_leg_identity_veto_comparisons(archive, tmp_path):
    saved, create = archive
    case, directory = create("tyk2")
    case["resolved"]["sampling"]["seed"] += 1
    path = directory / "network.json"
    network = json.loads(path.read_text())
    network["edges"][0].reverse()
    path.write_text(json.dumps(network))
    path = directory / "edges" / case["names"][0] / "repeat_0" / "solvent" / "result.json"
    leg = json.loads(path.read_text())
    leg["analysis_record"]["version"] -= 1
    leg["backend"] = "openmm"
    path.write_text(json.dumps(leg))
    reasons = "\n".join(saved("tyk2", tmp_path, case)["problems"])
    for text in ("sampling.seed", "network.edges", "analysis_record.version", "solvent.backend"):
        assert text in reasons
    path.unlink()
    assert "result.json" in "\n".join(saved("tyk2", tmp_path, case)["problems"])
