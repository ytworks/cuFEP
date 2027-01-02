"""Benchmark registry, statistics and report; structural analysis."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from cufep.analysis.structure import structural_analysis
from cufep.benchmarks.curate import compound_id, evenly_spaced_subset
from cufep.benchmarks.runner import (
    benchmark_config,
    data_root,
    example_notices,
    load_registry,
    overlap_places,
    read_reference,
    report,
)
from cufep.benchmarks.stats import bootstrap, metrics
from cufep.config.schema import load_config
from cufep.prep.ligand import load_ligands


def test_a_benchmark_run_says_of_the_file_of_its_example_what_cufep_run_says(tmp_path, monkeypatch):
    """Review of the defaults of 2026-11-22 (Codex): a benchmark reads the configuration of its
    example and dropped the notices about it, so an example with a threshold and no overlap matrix
    was read otherwise than by earlier versions without a word."""
    import yaml
    from click.testing import CliRunner

    from cufep import cli
    from cufep import run as driver

    assert example_notices("tyk2")[1] == [] and example_notices("a2a")[1] == []
    relative = load_registry()["tyk2"]["example"]
    settings = yaml.safe_load((data_root() / relative).read_text())
    settings["lambda_schedule"] = {"adaptive": {"overlap_threshold": 0.18}}
    (tmp_path / "benchmarks").mkdir()
    example = tmp_path / relative
    example.parent.mkdir(parents=True)
    example.write_text(yaml.safe_dump(settings))
    monkeypatch.setenv("CUFEP_DATA", str(tmp_path))
    path, notices = example_notices("tyk2")
    assert path == example and len(notices) == 1
    assert notices[0].startswith("lambda_schedule.adaptive.overlap_threshold is given without overlap_matrix: in "
                                 "the complex leg the threshold (0.18) is compared with the overlap of the two windows")

    from cufep.benchmarks import configs

    def not_run(*args, **kwargs):
        raise RuntimeError("not run in this test")

    monkeypatch.setattr(configs, "run_benchmark", not_run)
    monkeypatch.setattr(driver, "run", not_run)
    result = CliRunner().invoke(cli.main, ["benchmark", "run", "tyk2", "--tier", "smoke", "-o", str(tmp_path / "out")])
    printed = result.output + (result.stderr if getattr(result, "stderr_bytes", None) is not None else "")
    assert result.exit_code != 0 and "not run in this test" in printed
    assert f"note: {example}: lambda_schedule.adaptive.overlap_threshold is given without overlap_matrix" in printed


def test_metrics_on_known_numbers():
    exp = np.array([-10.0, -9.0, -8.0, -7.0])
    pred = exp + 2.0                                   # perfect ranking, constant offset
    m = metrics(pred, exp)
    assert m["mean_signed_error"] == pytest.approx(2.0) and m["rmse"] == pytest.approx(2.0)
    assert m["centred_rmse"] == pytest.approx(0.0, abs=1e-12) and m["pairwise_rmse"] == pytest.approx(0.0, abs=1e-12)
    assert m["kendall_tau"] == pytest.approx(1.0) and m["spearman"] == pytest.approx(1.0)
    assert m["pearson_r"] == pytest.approx(1.0) and m["pearson_r2"] == pytest.approx(1.0)
    m = metrics(exp[::-1], exp)
    assert m["kendall_tau"] == pytest.approx(-1.0) and m["pearson_r"] == pytest.approx(-1.0)
    assert m["pearson_r2"] == pytest.approx(1.0)
    # pairwise RMSE equals sqrt(2 N / (N - 1)) times the centred RMSE
    rng = np.random.default_rng(0)
    pred = exp + rng.normal(size=4)
    m = metrics(pred, exp)
    assert m["pairwise_rmse"] == pytest.approx(m["centred_rmse"] * np.sqrt(2 * 4 / 3))


def test_bootstrap_interval_brackets_the_estimate():
    rng = np.random.default_rng(1)
    exp = rng.uniform(-12, -7, 16)
    pred = exp + rng.normal(0.5, 0.8, 16)
    m, ci = metrics(pred, exp), bootstrap(pred, exp, n_boot=400, seed=2)
    for key in ("rmse", "mue", "centred_rmse", "kendall_tau"):
        assert ci[key][0] <= m[key] <= ci[key][1]


@pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")
def test_registry_and_curated_files_are_consistent():
    registry = load_registry()
    assert {k for k, entry in registry.items() if "states" not in entry} == {
        "tyk2", "a2a", "hsp90_kung", "brd41_ash106"}
    for name, n in (("tyk2", 16), ("a2a", 17), ("hsp90_kung", 11), ("brd41_ash106", 8)):
        entry, ref = registry[name], read_reference(name)
        assert len(ref) == n
        ligands = load_ligands(data_root() / entry["ligands"])
        assert sorted(l.name for l in ligands) == sorted(ref)
        assert all(l.formal_charge == 0 for l in ligands)
        for lig in ligands:
            assert float(lig.properties["r_exp_dg"]) == pytest.approx(ref[lig.name]["exp"], abs=2e-3)
        with open(data_root() / entry["reference"]) as fh:
            rows = list(csv.DictReader(fh))
        if "example" in entry:
            assert entry["subset"] == evenly_spaced_subset(rows)
        else:
            assert [compound_id(row["sdf_record"]) for row in rows] == list(ref)


def test_compound_names():
    assert compound_id("4b D") == "4b" and compound_id("4jS") == "4j" and compound_id("4kU") == "4k"
    assert compound_id("4g") == "4g" and compound_id("ejm_31") == "ejm_31"


def test_benchmark_tiers(tmp_path):
    smoke = benchmark_config("tyk2", "smoke", tmp_path / "s")
    assert smoke.system.ligand_names == ["jmc_23"] and smoke.sampling.repeats == 1
    assert smoke.sampling.production_ns == 0.1
    assert smoke.lambda_schedule.adaptive.window("complex") == smoke.lambda_schedule.adaptive.window("solvent") == 10
    assert smoke.lambda_schedule.adaptive.equilibration("complex") == 0.0
    a2a_smoke = benchmark_config("a2a", "smoke", tmp_path / "m")
    assert a2a_smoke.membrane.enabled is True and a2a_smoke.membrane.equilibration_ns == 0.5
    assert benchmark_config("a2a", "subset", tmp_path / "x").system.ligand_names == load_registry()["a2a"]["subset"]
    assert benchmark_config("tyk2", "full").system.ligand_names is None
    with pytest.raises(KeyError):
        benchmark_config("nope", "full")
    with pytest.raises(KeyError):
        benchmark_config("tyk2", "huge")


def _sdf_records(path) -> dict[str, str]:
    return {r.split("\n")[0].strip(): r for r in path.read_text().split("$$$$\n") if r.strip()}


@pytest.mark.parametrize("name", ["tyk2", "a2a"])
def test_a_benchmark_set_runs_with_the_settings_of_its_example(name, tmp_path):
    """A set runs as its example runs: the same settings, only the input files and the output
    directory differ; and the example is a member of the set (the same protein file, its ligand's
    record in the set), so the set's result for that ligand is the example's calculation."""
    entry, root = load_registry()[name], data_root()
    example = load_config(root / entry["example"])

    def settings(cfg) -> dict:
        data = cfg.model_dump(mode="json")
        data["system"].pop("protein"), data["system"].pop("ligand"), data["system"].pop("ligand_names")
        data.pop("output")
        return data

    for tier, names in (("subset", entry["subset"]), ("full", None)):
        cfg = benchmark_config(name, tier, tmp_path / tier)
        assert settings(cfg) == settings(example)
        assert cfg.system.ligand_names == names
        assert cfg.system.protein == root / entry["protein"] and cfg.system.ligand == root / entry["ligands"]
    assert example.system.protein.read_bytes() == (root / entry["protein"]).read_bytes()
    (ligand, record), = _sdf_records(example.system.ligand).items()
    assert _sdf_records(root / entry["ligands"])[ligand] == record


def test_the_tiers_choose_the_ligands_and_smoke_never_lengthens_a_setting_of_the_example(tmp_path, monkeypatch):
    """Independent review of PR 4: an example that selects ligands made the full tier run only those, and the
    smoke tier set 0.5 ns of membrane equilibration where the example had 0.2."""
    (tmp_path / "benchmarks").mkdir()
    (tmp_path / "examples" / "membrane_a2a").mkdir(parents=True)
    (tmp_path / "examples" / "membrane_a2a" / "config.yaml").write_text(
        "system: {protein: protein.pdb, ligand: ligand.sdf, ligand_names: [4e]}\n"
        "membrane: {enabled: true, equilibration_ns: 0.2}\n"
        "sampling: {production_ns: {complex: 0.05, solvent: 5.0}, rest2: {region: ligand}}\n")
    monkeypatch.setenv("CUFEP_DATA", str(tmp_path))
    example = load_config(tmp_path / "examples" / "membrane_a2a" / "config.yaml")
    assert benchmark_config("a2a", "full").system.ligand_names is None
    smoke = benchmark_config("a2a", "smoke", tmp_path / "s")
    assert smoke.system.ligand_names == ["4e"] and smoke.membrane.equilibration_ns == 0.2
    assert smoke.sampling.production_ns.complex == 0.05 and smoke.sampling.production_ns.solvent == 0.1
    assert smoke.sampling.rest2 == example.sampling.rest2 and smoke.membrane.enabled is True
    assert smoke.analysis == example.analysis
    # the MD from which the restraint is chosen is shortened too, and nothing else of the restraint
    assert (smoke.restraints.interactions.length_ns, smoke.restraints.interactions.discard_ns) == (0.3, 0.1)
    shortened = example.restraints.model_dump(mode="json")
    shortened["interactions"].update(length_ns=0.3, discard_ns=0.1)
    assert smoke.restraints.model_dump(mode="json") == shortened
    (tmp_path / "examples" / "membrane_a2a" / "config.yaml").write_text(
        "system: {protein: protein.pdb, ligand: ligand.sdf}\nmembrane: {enabled: true}\n"
        "restraints: {interactions: {length_ns: 0.2, discard_ns: 0.05}}\n")
    shorter = benchmark_config("a2a", "smoke", tmp_path / "s").restraints.interactions
    assert (shorter.length_ns, shorter.discard_ns) == (0.2, 0.05)


def test_report_from_a_synthetic_run(tmp_path):
    ref = read_reference("tyk2")
    rng = np.random.default_rng(4)
    summary = [{"ligand": name, "dg_bind": v["exp"] - 1.5 + rng.normal(0, 0.6), "dg_bind_std": 0.4, "n_repeats": 3,
                "warnings": []} for name, v in ref.items()]
    summary.append({"ligand": "unfinished", "n_repeats": 0, "warnings": ["repeat 0 is incomplete"]})
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    text = report("tyk2", tmp_path)
    assert "Ligands with a result: 16 of 17 run (16 in the set)." in text
    assert "| mean signed error (kcal/mol) | -1." in text and "0 by construction" not in text
    # over the whole curated TYK2 set the FEP+ values have no mean error ...
    assert [
        line.split("|")[3].split("[")[0].strip() for line in text.splitlines() if line.startswith("| mean signed")
    ] == ["0.00"]
    # ... over the five ligands of the subset they have (review of PR 1: the table said "0 by construction")
    subset = {"jmc_23", "jmc_30", "ejm_45", "ejm_48", "ejm_44"}
    part = tmp_path / "subset"
    part.mkdir()
    (part / "summary.json").write_text(json.dumps([s for s in summary if s["ligand"] in subset]))
    text = report("tyk2", part)
    expected = np.mean([ref[name]["fepplus"] - ref[name]["exp"] for name in subset])
    assert expected == pytest.approx(0.244, abs=0.001)
    assert [
        line.split("|")[3].split("[")[0].strip() for line in text.splitlines() if line.startswith("| mean signed")
    ] == ["0.24"]
    assert "over a part of that set their mean signed error is not zero" in text
    assert (tmp_path / "benchmark_report.md").exists() and (tmp_path / "benchmark_report.csv").exists()
    with open(tmp_path / "benchmark_report.csv") as fh:
        assert len(list(csv.DictReader(fh))) == 16


def test_not_reliable_ligands_are_compared_with_experiment_and_fepplus_like_the_others(tmp_path):
    """The owner, 2026-11-20: NOT RELIABLE results are compared properly, not left out. They count in the
    statistics of all ligands, have their signed errors and the place below the level of overlap, and the
    breakdown compares them and the others with experiment, FEP+ on the same ligands."""
    ref = read_reference("tyk2")
    dg = {"jmc_23": -12.5, "ejm_47": -9.2, "ejm_49": -10.75, "ejm_31": -13.04}
    place = {"leg": "complex leg", "windows": [13, 14], "stage": "vanish", "lambda": [0.75, 0.88]}
    unreliable = {
        "ejm_31": [dict(place, of="all iterations", overlap=0.024), dict(place, of="the samples of the estimate",
                                                                           overlap=0.021)],
        "ejm_49": [{"leg": "solvent leg", "of": "all iterations", "overlap": 0.011, "windows": [0, 1],
                    "stage": "discharge", "lambda": [0.0, 0.25]}],
    }
    summary = [{"ligand": name, "dg_bind": value, "dg_bind_error": 0.5, "dg_bind_std": None, "n_repeats": 1,
                "warnings": [], "min_overlap": 0.08, "not_reliable": [p["leg"] for p in unreliable.get(name, [])][:1],
                "overlap_below_level": unreliable.get(name, [])} for name, value in dg.items()]
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    text = report("tyk2", tmp_path)

    def err(names, method):
        values = [(dg[n] if method == "cufep" else ref[n]["fepplus"]) - ref[n]["exp"] for n in names]
        return np.mean(values), np.sqrt(np.mean(np.square(values)))

    # every ligand is in the statistics of all ligands
    mse_all = err(dg, "cufep")[0]
    assert [line.split("|")[2].split("[")[0].strip() for line in text.splitlines()
            if line.startswith("| mean signed")][0] == f"{mse_all:.2f}"
    # ... with its signed errors, marked, and the place below the level
    assert (f"| ejm_31 (NOT RELIABLE) | -9.54 | -13.04 | 0.50 |  | 1 | {ref['ejm_31']['fepplus']:.2f} | -3.50 | "
            f"{ref['ejm_31']['fepplus'] + 9.54:+.2f} |") in text
    assert ("| complex leg, lambda windows 13 and 14 (vanish stage, lambda 0.75 and 0.88): 0.024 among all "
            "iterations, 0.021 among the samples of the estimate |") in text
    # the breakdown: both groups, cuFEP and FEP+ on the same ligands
    assert ("| statistic | cuFEP, NOT RELIABLE (2) | FEP+, the same ligands | cuFEP, the others (2) | FEP+, the same "
            "ligands |") in text
    row = [line for line in text.splitlines() if line.startswith("| RMSE, raw")][-1]
    expected = [err(["ejm_31", "ejm_49"], "cufep")[1], err(["ejm_31", "ejm_49"], "fepplus")[1],
                err(["jmc_23", "ejm_47"], "cufep")[1], err(["jmc_23", "ejm_47"], "fepplus")[1]]
    assert [float(x) for x in row.split("|")[2:6]] == pytest.approx(expected, abs=0.005)
    assert "NOT RELIABLE (overlap below 0.03 in a leg, Klimovich et al. 2015): ejm_31, ejm_49." in text
    with open(tmp_path / "benchmark_report.csv") as fh:
        rows = {r["ligand"]: r for r in csv.DictReader(fh)}
    assert float(rows["ejm_31"]["cufep_minus_exp"]) == pytest.approx(-3.5)
    assert rows["ejm_49"]["overlap_below_level"].startswith("solvent leg, lambda windows 0 and 1 (discharge stage")
    assert rows["jmc_23"]["overlap_below_level"] == "" and (tmp_path / "benchmark_report.png").exists()
    # a group of one ligand has no error around its mean; no NOT RELIABLE ligand: said so
    (tmp_path / "summary.json").write_text(json.dumps([s for s in summary if s["ligand"] != "ejm_49"]))
    row = [line for line in report("tyk2", tmp_path).splitlines() if line.startswith("| RMSE after")][-1]
    assert row.split("|")[2:4] == [" N/A ", " N/A "]
    (tmp_path / "summary.json").write_text(json.dumps([s for s in summary if s["ligand"] not in unreliable]))
    text = report("tyk2", tmp_path)
    assert "No ligand with a binding free energy is NOT RELIABLE." in text and "meet the level" not in text
    # the level is the one the analysis of the run recorded
    level = [dict(s, analysis_record={"min_overlap": 0.05}) for s in summary]
    (tmp_path / "summary.json").write_text(json.dumps(level))
    text = report("tyk2", tmp_path)
    assert "NOT RELIABLE (overlap below 0.05, Klimovich" in text and "below 0.03" not in text
    # a summary of an earlier version names the legs only
    assert overlap_places({"not_reliable": ["complex leg"]}) == "complex leg (the windows are not in this summary.json)"
    # the figures carry the correlation coefficients and the errors of both methods over all their ligands
    from cufep.benchmarks.runner import figure_statistics

    lines = figure_statistics([{"ligand": n, "exp": ref[n]["exp"], "cufep": v, "fepplus": ref[n]["fepplus"]}
                               for n, v in dg.items()])
    r = np.corrcoef(list(dg.values()), [ref[n]["exp"] for n in dg])[0, 1]
    assert lines[0].startswith(f"cuFEP, 4 ligands: Pearson r {r:.2f}, Kendall")
    assert lines[1].startswith("FEP+, 4 ligands")
    assert figure_statistics([{"ligand": "x", "exp": -9.0, "cufep": -10.0, "fepplus": -9.5}])[0] == (
        "cuFEP, 1 ligands: Pearson r N/A, Kendall \u03c4 N/A, RMSE 1.00, RMSE after removing the mean error N/A "
        "kcal/mol")


def test_ligands_an_earlier_version_analysed_are_not_said_to_meet_the_level(tmp_path):
    """Independent review of PR 4: for a summary of an earlier version (no checks of this version) the breakdown
    said that the ligands "meet the level of overlap"; a binding free energy written as null stopped the report."""
    old = [{"ligand": name, "dg_bind": value, "dg_bind_mbar_error": 0.3, "dg_bind_std": None, "n_repeats": 1}
           for name, value in (("jmc_23", -12.0), ("jmc_30", -11.0))]
    old.append({"ligand": "ejm_31", "dg_bind": None, "n_repeats": 1, "not_reliable": ["solvent leg"], "warnings": []})
    (tmp_path / "summary.json").write_text(json.dumps(old))
    text = report("tyk2", tmp_path)
    assert ("No ligand with a binding free energy is NOT RELIABLE. The checks of this version were not made for "
            "jmc_23, jmc_30 (analysed by an earlier version).") in text
    assert "| ejm_31 | -9.54 | NOT RELIABLE (overlap): solvent leg" in text and "Ligands with a result: 2 of 3" in text


def _samples(shift):
    rng = np.random.default_rng(0)
    ca = rng.normal(scale=1.0, size=(30, 3))
    lig = rng.normal(scale=0.2, size=(8, 3)) + np.array([0.3, 0.0, 0.0])
    frames = []
    for f in range(12):
        rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(rot) < 0:
            rot[:, 0] *= -1
        moved = lig + (shift * f / 11.0)
        xyz = np.vstack([ca, moved]) + rng.normal(scale=0.005, size=(38, 3))
        frames.append(xyz @ rot.T + rng.normal(size=3))            # arbitrary rigid motion of the whole complex
    return {"frames": np.array(frames, dtype=np.float32), "frame_iter": np.arange(12) * 4,
            "attrs": {"frame_ca": list(range(30)), "frame_ligand": list(range(30, 38))}}


def test_structural_analysis_ignores_tumbling_and_measures_a_leaving_ligand():
    """The RMSD and the drift of the centre of the ligand are numbers without a verdict (the owner, 2026-11-20:
    the warnings above 3 A and 5 A, levels of cuFEP's own, are gone)."""
    still = structural_analysis(_samples(np.zeros(3)))
    assert still["ligand_rmsd_max_A"] < 0.5 and "warnings" not in still
    gone = structural_analysis(_samples(np.array([1.2, 0.0, 0.0])))
    assert gone["ligand_com_drift_last_half_A"] > 5.0 and "warnings" not in gone
    assert structural_analysis({"attrs": {}}) is None


def test_a_report_is_that_of_the_run_as_it_is_now(tmp_path):
    """Review of PR 1: after every extension had failed, the report, table and figure of the earlier,
    successful state still showed the old binding free energy."""
    ref = read_reference("tyk2")
    good = {"ligand": "jmc_23", "dg_bind": -12.34, "dg_bind_std": None, "n_repeats": 1, "warnings": []}
    (tmp_path / "summary.json").write_text(json.dumps([good]))
    assert "-12.34" in report("tyk2", tmp_path)
    assert "-12.34" in (tmp_path / "benchmark_report.csv").read_text()
    assert (tmp_path / "benchmark_report_ligands.png").exists()            # the figure ligand by ligand
    (tmp_path / "benchmark_report.png").write_text("the figure of that state")      # also where no figure can be made
    (tmp_path / "benchmark_report_ligands.png").write_text("the figure of that state")

    failed = {"ligand": "jmc_23", "n_repeats": 0, "failed_legs": ["complex leg"],
              "warnings": ["repeat 0 complex: FAILED: the GPU was lost.", "repeat 0 is incomplete"]}
    (tmp_path / "summary.json").write_text(json.dumps([failed]))
    text = report("tyk2", tmp_path)
    assert "Ligands with a result: 0 of 1 run" in text and "No ligand has a binding free energy." in text
    assert f"| jmc_23 | {ref['jmc_23']['exp']:.2f} | FAILED: complex leg |" in text
    assert (tmp_path / "benchmark_report.md").read_text() == text and "-12.34" not in text
    with open(tmp_path / "benchmark_report.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 1 and rows[0]["cufep"] == "" and rows[0]["flags"] == "FAILED: complex leg"
    assert not (tmp_path / "benchmark_report.png").exists() and not (tmp_path / "benchmark_report_ligands.png").exists()

    # some ligands with a result and some without: both are in the report and in the table
    (tmp_path / "summary.json").write_text(json.dumps([
        failed, dict(good, ligand="jmc_30"), {"ligand": "ejm_45", "n_repeats": 0, "warnings": []}]))
    text = report("tyk2", tmp_path)
    assert "Ligands with a result: 1 of 3 run" in text and "## Ligands without a binding free energy" in text
    assert "| ejm_45 |" in text and "no complete repeat" in text
    with open(tmp_path / "benchmark_report.csv") as fh:
        assert [row["ligand"] for row in csv.DictReader(fh)] == ["jmc_30", "jmc_23", "ejm_45"]


def test_a_summary_of_an_earlier_version_is_not_shown_as_if_it_had_passed_the_checks(tmp_path):
    """Review of PR 1: `benchmark report` on a summary.json of an earlier version (not_converged:
    ["complex leg"], convergence_not_assessed: ["solvent leg"]) gave empty flags in the table and the CSV:
    that version's verdicts were dropped and the checks of this version, which it had not made, looked passed."""
    from types import SimpleNamespace

    from cufep.benchmarks.runner import LEG_FLAGS, NOT_CHECKED, flags_of
    from cufep.run import result_line, write_summary

    assert NOT_CHECKED == "checks of this version not made"
    earlier_version = f"{NOT_CHECKED} (analysed by an earlier version of cuFEP)"
    # as the versions before the corrected analysis wrote it
    earlier = {
        "ligand": "jmc_23",
        "units": "kcal/mol",
        "dg_bind": -11.0,
        "dg_bind_std": None,
        "dg_bind_mbar_error": 0.3,
        "n_repeats": 1,
        "warnings": [],
        "failed_legs": [],
        "not_reliable": [],
        "not_converged": ["complex leg"],
        "convergence_not_assessed": ["solvent leg"],
        "estimators_disagree": [],
        "min_overlap": 0.08,
        "repeats": [{"lambda_windows": {"complex": 16, "solvent": 13}}],
    }
    # the owner, 2026-11-20: the verdicts of checks of cuFEP's own (NOT CONVERGED, halves, BAR against MBAR) are not
    # shown, also not from summaries of the versions that made them; the flag says the checks of this version are not
    # made
    said = [earlier_version]
    assert flags_of(earlier) == said
    (tmp_path / "summary.json").write_text(json.dumps([earlier]))
    text = report("tyk2", tmp_path)
    assert f"| 16 | 13 | 0.080 |  | {'; '.join(said)} |" in text
    assert "NOT CONVERGED" not in text and "carries the flag that the checks of this version were not made" in text
    with open(tmp_path / "benchmark_report.csv") as fh:
        assert list(csv.DictReader(fh))[0]["flags"] == "; ".join(said)
    assert result_line(earlier).endswith("(MBAR uncertainty, 1 repeat); " + "; ".join(said))
    # a result of the first versions, with no key of any check, and one of the analysis before the time blocks
    oldest = {"ligand": "jmc_23", "dg_bind": -11.0, "dg_bind_std": None, "dg_bind_mbar_error": 0.3, "n_repeats": 1}
    assert flags_of(oldest) == [earlier_version]
    before_blocks = dict(oldest, few_samples=["complex leg"], halves_differ=[], estimators_disagree=[], not_reliable=[])
    assert flags_of(before_blocks) == ["few independent samples: complex leg", earlier_version]
    # a result of this version with nothing to say has no flag, and a ligand without a result is not "checked" either
    from cufep.analysis.mbar import ANALYSIS_VERSION
    current = dict(before_blocks, few_samples=[], dg_bind_error=0.5, dg_bind_error_from_time_blocks=True,
                   analysis_versions=[ANALYSIS_VERSION])
    assert flags_of(current) == [] and flags_of({"ligand": "x", "n_repeats": 0, "warnings": ["not run"]}) == []
    # the keys of earlier versions are no columns of the table this version writes
    write_summary(tmp_path, [current], [SimpleNamespace(name="jmc_23", properties={})])
    with open(tmp_path / "summary.csv") as fh:
        columns = list(csv.DictReader(fh).fieldnames)
    assert "not_converged" not in columns and all(key in columns for key, _name in LEG_FLAGS)


def test_the_report_shows_the_standard_error_of_one_calculation(tmp_path):
    """Review of PR 1: with dg_bind -11.00, dg_bind_error 0.75 and one repeat the Markdown table and the CSV of
    the benchmark report had no error and the figure an error bar of 0."""
    from cufep.benchmarks.runner import error_bar, error_bar_label

    one = {"ligand": "jmc_23", "dg_bind": -11.0, "dg_bind_error": 0.75, "dg_bind_std": None, "n_repeats": 1,
           "warnings": [], "min_overlap": 0.08}
    older = {"ligand": "jmc_30", "dg_bind": -10.5, "dg_bind_std": None, "dg_bind_mbar_error": 0.3, "n_repeats": 1,
             "warnings": [], "min_overlap": 0.08}
    three = {"ligand": "ejm_31", "dg_bind": -9.0, "dg_bind_error": 0.5, "dg_bind_std": 1.2, "n_repeats": 3,
             "warnings": [], "min_overlap": 0.08}
    (tmp_path / "summary.json").write_text(json.dumps([one, older, three]))
    text = report("tyk2", tmp_path)
    assert "| ligand | experiment | cuFEP | standard error | SD over repeats | repeats | FEP+ |" in text
    assert (
        "| -11.00 | 0.75 |  | 1 |" in text and "| -10.50 | - |  | 1 |" in text and "| -9.00 | 0.50 | 1.20 | 3 |" in text
    )
    with open(tmp_path / "benchmark_report.csv") as fh:
        rows = {row["ligand"]: row for row in csv.DictReader(fh)}
    assert rows["jmc_23"]["cufep_error"] == "0.75" and rows["jmc_23"]["cufep_std"] == ""
    assert rows["jmc_30"]["cufep_error"] == "" and rows["ejm_31"]["cufep_std"] == "1.2"
    bars = {r["ligand"]: error_bar(r) for r in rows.values() for r in [dict(r, n_repeats=int(r["n_repeats"]),
            cufep_error=float(r["cufep_error"]) if r["cufep_error"] else None,
            cufep_std=float(r["cufep_std"]) if r["cufep_std"] else None)]}
    assert bars == {"jmc_23": 0.75, "jmc_30": 0.0, "ejm_31": 1.2}
    assert error_bar_label([{"n_repeats": 1, "cufep_error": 0.75}, {"n_repeats": 1, "cufep_error": None}]) == \
        "error bars: none recorded, standard error"


def test_a_summary_names_the_version_of_the_analysis_of_its_legs():
    """Review of PR 1: a summary of version 4 has dg_bind_error, which was taken for the mark of this version:
    its results were shown as checked, though version 4 could not see the halves of the corrected value."""
    from cufep.analysis.mbar import ANALYSIS_VERSION
    from cufep.benchmarks.runner import NOT_CHECKED, flags_of

    base = {"ligand": "jmc_23", "dg_bind": -11.0, "dg_bind_error": 0.5, "dg_bind_std": None, "n_repeats": 1}
    assert flags_of(dict(base)) == [f"{NOT_CHECKED} (analysed by an earlier version of cuFEP)"]
    assert flags_of(dict(base, analysis_versions=[4])) == [f"{NOT_CHECKED} (analysed by version 4 of the analysis)"]
    assert flags_of(dict(base, analysis_versions=[None, ANALYSIS_VERSION])) == [
        f"{NOT_CHECKED} (analysed by versions not recorded, {ANALYSIS_VERSION} of the analysis)"]
    assert flags_of(dict(base, analysis_versions=[ANALYSIS_VERSION])) == []


def test_the_figure_shows_a_prediction_far_from_experiment_with_its_whole_error_bar():
    """Review of PR 1: ejm_31, experiment -9.54, prediction -13.00 +- 1.25 kcal/mol: the axes were set from
    the experimental values ([-12.04, -7.04]) and the point and its error bar were outside."""
    from cufep.benchmarks.runner import figure_range

    rows = [{"exp": -9.54, "fepplus": -9.2, "cufep": -13.0, "cufep_error": 1.25, "cufep_std": None, "n_repeats": 1}]
    lo, hi = figure_range(rows)
    assert lo <= -14.25 and hi >= -9.2 and lo <= -9.54 <= hi


def test_every_check_reaches_the_report_the_summary_and_the_result_line(tmp_path):
    """Review of PR 1: a leg whose only failed check was named in summary.json and nowhere a person looks: not in the
    flags of the report, not in summary.csv, not in the result line. The checks are the two of the literature (the
    owner, 2026-11-20): the keys of the checks of cuFEP's own that earlier versions wrote are no flags and no
    columns."""
    from types import SimpleNamespace

    from cufep.analysis.mbar import ANALYSIS_VERSION, QUALITY_CHECKS
    from cufep.benchmarks.runner import LEG_FLAGS, flags_of
    from cufep.run import result_line, write_summary

    assert QUALITY_CHECKS == ("overlap", "samples")
    assert [key for key, _name in LEG_FLAGS] == ["failed_legs", "inconsistent_legs", "not_reliable", "old_analysis",
                                                 "few_samples", "origin_not_recorded"]
    only_samples = {
        "ligand": "jmc_23",
        "dg_bind": -11.0,
        "dg_bind_std": None,
        "dg_bind_mbar_error": 0.3,
        "dg_bind_error": 0.5,
        "dg_bind_error_from_time_blocks": True,
        "analysis_versions": [ANALYSIS_VERSION],
        "n_repeats": 1,
        "warnings": ["repeat 0 complex: few independent samples: ..."],
        "failed_legs": [],
        "not_reliable": [],
        "few_samples": ["complex leg"],
        "min_overlap": 0.08,
        # keys of an earlier version, for checks that are no longer made: shown nowhere
        "halves_differ": ["complex leg"],
        "estimators_disagree": ["complex leg"],
    }
    assert flags_of(only_samples) == ["few independent samples: complex leg"]
    (tmp_path / "summary.json").write_text(json.dumps([only_samples]))
    text = report("tyk2", tmp_path)
    assert "| few independent samples: complex leg |" in text and "halves" not in text and "BAR and MBAR" not in text
    with open(tmp_path / "benchmark_report.csv") as fh:
        assert list(csv.DictReader(fh))[0]["flags"] == "few independent samples: complex leg"
    assert result_line(only_samples) == ("RESULT jmc_23: dG_bind = -11.00 ± 0.50 kcal/mol (standard error from time "
                                         "blocks, 1 repeat); few independent samples: complex leg; 1 warning(s):")
    write_summary(tmp_path, [only_samples], [SimpleNamespace(name="jmc_23", properties={})])
    with open(tmp_path / "summary.csv") as fh:
        row = list(csv.DictReader(fh))[0]
    assert row["few_samples"] == "complex leg" and "halves_differ" not in row and "estimators_disagree" not in row
    assert all(key in row for key, _name in LEG_FLAGS)                       # one column per thing that can be said
    assert row["mbar_error"] == "0.300" and row["standard_error"] == "0.500"
    # the standard error of one calculation is the one from time blocks; that of MBAR stays in its column
    blocks = dict(only_samples, dg_bind_error=0.9, dg_bind_error_from_time_blocks=True)
    assert result_line(blocks).startswith("RESULT jmc_23: dG_bind = -11.00 ± 0.90 kcal/mol (standard error from time "
                                          "blocks, 1 repeat); few independent samples")
    assert " ± 0.90 kcal/mol (standard error, 1 repeat);" in result_line(
        dict(blocks, dg_bind_error_from_time_blocks=False)
    )
    write_summary(tmp_path, [blocks], [SimpleNamespace(name="jmc_23", properties={})])
    with open(tmp_path / "summary.csv") as fh:
        row = list(csv.DictReader(fh))[0]
    assert row["standard_error"] == "0.900" and row["mbar_error"] == "0.300"

    # all of them at once, in the order of their weight; the overlap is given with the number
    everything = dict(
        only_samples,
        failed_legs=["solvent leg of repeat 1"],
        not_reliable=["complex leg"],
        inconsistent_legs=[],
        old_analysis=["solvent leg: version 2 of the analysis; this run uses version 3"],
        few_samples=["complex leg"],
        halves_not_compared=["solvent leg"],
        halves_below_level=["complex leg"],
        origin_not_recorded=["complex leg: the samples"],
        min_overlap=0.02,
        min_overlap_used=0.012,
    )
    assert flags_of(everything) == [
        "FAILED: solvent leg of repeat 1", "NOT RELIABLE (overlap): complex leg", "old analysis: solvent leg",
        "few independent samples: complex leg", "origin of files not recorded: complex leg"]
    assert "; NOT RELIABLE (overlap): complex leg (neighbouring lambda windows overlap by only 0.012);" in result_line(
        everything
    )
    nothing = {"ligand": "x", "n_repeats": 0, "warnings": []}
    assert result_line(nothing) == "RESULT x: no binding free energy; no complete repeat"
    assert result_line(dict(nothing, inconsistent_legs=["temperature (K): complex leg 315.0, solvent leg 298.15"])) \
        == ("RESULT x: no binding free energy; LEGS MADE UNDER DIFFERENT CONDITIONS: temperature (K): complex leg "
            "315.0, solvent leg 298.15")


def test_frozen_schedules_go_to_the_run_directory_by_default(tmp_path, monkeypatch):
    """Review of PR 1 (P2): in the official image CUFEP_DATA=/opt/cufep belongs to root and the user of the image
    could not write the default benchmarks/<name>/schedules there. The default is the run directory."""
    from cufep.benchmarks.runner import freeze_schedules

    data = tmp_path / "data"
    (data / "benchmarks").mkdir(parents=True)
    (data / "benchmarks").chmod(0o555)                 # read only, as in the image
    monkeypatch.setenv("CUFEP_DATA", str(data))
    run = tmp_path / "run"
    for leg in ("complex", "solvent"):
        d = run / "ejm_31" / "repeat_0" / leg
        d.mkdir(parents=True)
        (d / "schedule.yaml").write_text(f"leg: {leg}\n")
    try:
        dest = freeze_schedules("tyk2", run)
    finally:
        (data / "benchmarks").chmod(0o755)
    assert dest == run / "frozen_schedules"
    assert sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*.yaml")) == ["ejm_31/complex_r0.yaml",
                                                                                     "ejm_31/solvent_r0.yaml"]
    assert not list((data / "benchmarks").iterdir())


def _subset_files(tmp_path, settings: str | None = None):
    """`cufep benchmark configs tyk2 --tier subset` into tmp_path/out, with a settings file if given."""
    from click.testing import CliRunner

    from cufep import cli

    args = ["benchmark", "configs", "tyk2", "--tier", "subset", "-o", str(tmp_path / "out")]
    if settings is not None:
        (tmp_path / "settings.yaml").write_text(settings)
        args += ["--settings", str(tmp_path / "settings.yaml")]
    return CliRunner().invoke(cli.main, args)


@pytest.mark.needs("openff.toolkit", "rdkit")
@pytest.mark.parametrize("sampling,enabled", [
    ({}, False), ({"gcmc": {"enabled": True}}, True), ({"gcmc": {"ncmc": {}}}, True),
    ({"water_swap": {"enabled": True}}, False),
])
def test_water_to_ion_benchmark_writes_the_same_moves_for_neutral_and_charged_edges(tmp_path, sampling, enabled):
    import yaml

    from cufep.benchmarks import configs

    folder = configs.write_files("jnk1_charge", "rbfe", "full", tmp_path, settings={"sampling": sampling})
    index = configs.read_index(tmp_path)
    whole, parts, errors = configs.load_files(tmp_path, index)
    assert not errors and len(parts) == 8
    assert whole.sampling.gcmc.enabled is enabled
    assert (whole.sampling.gcmc.ncmc is not None) == ("ncmc" in sampling.get("gcmc", {}))
    assert whole.sampling.water_swap.enabled == ("water_swap" in sampling)
    assert all(part.sampling == whole.sampling for _, part in parts)
    for file in [index["set"], *(item["file"] for item in index["compounds"])]:
        assert yaml.safe_load((folder / file).read_text())["sampling"]["gcmc"]["enabled"] is enabled


def test_water_to_ion_overlay_recomputes_only_implicit_gcmc(tmp_path):
    from cufep.benchmarks.configs import set_configuration

    def enabled(**settings):
        data = set_configuration("tyk2", "rbfe", "full", tmp_path, settings)
        return data["sampling"]["gcmc"]["enabled"]

    assert enabled()
    assert not enabled(alchemy={"charge_change": "water_to_ion"})
    assert enabled(alchemy={"charge_change": "water_to_ion"}, sampling={"gcmc": {"enabled": True}})


@pytest.mark.needs("openff.toolkit", "rdkit")
def test_a_benchmark_is_a_configuration_file_for_each_compound_with_the_settings_given_on_top(tmp_path):
    """Owner, 2026-12-08: a benchmark is configuration files, one for each compound, each an ordinary configuration of
    `cufep run`; a benchmark run with another setting (here the ligand force field) is that setting in a settings
    file, put on top of the settings of the set's example, and nothing else differs."""
    result = _subset_files(tmp_path, "forcefield: {ligand: openff-2.3.0}\n")
    assert result.exit_code == 0, result.output
    folder = tmp_path / "out" / "configs"
    subset = load_registry()["tyk2"]["subset"]
    names = [lig.name for lig in load_ligands(data_root() / "benchmarks" / "tyk2" / "ligands.sdf")]
    expected = [n for n in names if n in subset]                      # the order of the set
    files = [folder / f"{n}.yaml" for n in expected]
    assert all(f.exists() for f in files)
    whole = benchmark_config("tyk2", "subset", tmp_path / "out").model_dump(mode="json")
    for name, path in zip(expected, files):
        cfg = load_config(path)
        assert cfg.system.ligand_names == [name] and cfg.forcefield.ligand == "openff-2.3.0"
        assert cfg.output.dir == (tmp_path / "out").resolve()      # absolute: the same directory from anywhere
        data = cfg.model_dump(mode="json")
        data["system"]["ligand_names"], data["forcefield"]["ligand"] = whole["system"]["ligand_names"], "openff-2.2.1"
        data["output"]["dir"] = whole["output"]["dir"]
        assert data == whole
    # written once: files that are there are run as they are
    again = _subset_files(tmp_path)
    assert again.exit_code != 0 and "holds the configuration files of a benchmark already" in again.output


@pytest.mark.parametrize("settings", ["system: {ligand_names: [jmc_23]}\n", "output: {dir: elsewhere}\n"])
def test_a_settings_file_that_names_the_inputs_or_the_output_is_refused_before_anything_is_written(tmp_path,
                                                                                                   settings):
    result = _subset_files(tmp_path, settings)
    assert result.exit_code != 0 and "is given by the benchmark" in result.output
    assert not (tmp_path / "out").exists()


@pytest.mark.needs("openff.toolkit", "rdkit")
@pytest.mark.parametrize("protocol", ["abfe", "rbfe"])
def test_the_inputs_of_the_files_are_found_when_the_data_root_was_given_relative(protocol, tmp_path, monkeypatch):
    """Review of cd337cf (P2): with ``CUFEP_DATA=.`` the files named the inputs of the set relative to the working
    directory (benchmarks/tyk2/...), and a file is read against its own directory, <out>/configs: the inputs were not
    found and the set stopped before it ran. Every input path in the files is absolute."""
    from cufep.benchmarks import configs
    from cufep.rbfe.config import load_rbfe_config

    monkeypatch.chdir(data_root())
    monkeypatch.setenv("CUFEP_DATA", ".")
    folder = configs.write_files("tyk2", protocol, "smoke", tmp_path / "out")
    for path in [folder / configs.SET_FILE] + sorted(folder.glob("*.yaml")):
        if path.name == configs.INDEX:
            continue
        system = (load_config(path) if protocol == "abfe" else load_rbfe_config(path)).system
        inputs = [system.protein, system.ligand] if protocol == "abfe" else [system.protein, system.ligands]
        assert all(p.is_absolute() and p.exists() for p in inputs), (path.name, inputs)


@pytest.mark.needs("openff.toolkit", "rdkit")
def test_a_relative_path_of_a_settings_file_is_read_against_the_directory_of_that_file(tmp_path, monkeypatch):
    """Review of cd337cf (P2): ``lambda_schedule: {mode: fixed, file: frozen_schedules}`` in a settings file, the
    frozen schedules beside it: the files of the set named ``frozen_schedules`` relative, read against <out>/configs,
    not the schedules that were meant. Read against the settings file, as a configuration file's own paths are."""
    from cufep.benchmarks import configs

    study = tmp_path / "study"
    (study / "frozen_schedules").mkdir(parents=True)
    (study / "settings.yaml").write_text("lambda_schedule: {mode: fixed, file: frozen_schedules}\n")
    monkeypatch.chdir(tmp_path)
    folder = configs.write_files("tyk2", "abfe", "smoke", tmp_path / "out", settings_file=study / "settings.yaml")
    for path in [folder / configs.SET_FILE] + [p for p in folder.glob("*.yaml") if p.name != configs.INDEX]:
        assert load_config(path).lambda_schedule.file == (study / "frozen_schedules").resolve(), path.name


@pytest.mark.needs("openff.toolkit", "rdkit")
def test_the_same_command_again_continues_a_set_and_other_settings_are_refused_with_what_differs(tmp_path,
                                                                                                 monkeypatch):
    """Review of cd337cf (P2): `cufep benchmark run tyk2 --repeats 3 -o DIR` sent again after a stop was refused
    because it had settings, although they were those the files were written with; it continues the set. Other
    settings are refused before anything runs, with the setting that differs."""
    from click.testing import CliRunner

    from cufep import cli
    from cufep.benchmarks import configs, runner

    out = (tmp_path / "out").resolve()
    runs = []
    monkeypatch.setattr(configs, "_run_files", lambda out_dir, index, only, log: runs.append(index) or ([], []))
    monkeypatch.setattr(runner, "report", lambda name, out_dir: "the report")
    command = ["benchmark", "run", "tyk2", "--tier", "subset", "--repeats", "3", "-o", str(out)]
    first = CliRunner().invoke(cli.main, command)
    again = CliRunner().invoke(cli.main, command)
    assert first.exit_code == 0 and again.exit_code == 0, (first.output, again.output)
    assert len(runs) == 2 and runs[1]["settings"] == {"sampling": {"repeats": 3}}
    other = CliRunner().invoke(cli.main, command[:-4] + ["--repeats", "2", "-o", str(out)])
    assert other.exit_code != 0 and len(runs) == 2
    assert "sampling.repeats: 3 (the files) -> 2 (this command)" in other.output


@pytest.fixture
def set_of_two(tmp_path, monkeypatch):
    """The files of the TYK2 subset; its first two ligands run with stand-ins for the preparation ahead (in the
    worker process) and for the run of a compound (here: it writes started_<ligand>, waits for release_<ligand>, writes
    finished_<ligand>; a compound named in fail_<ligand> raises)."""
    import job_doubles

    from cufep.benchmarks import configs

    assert _subset_files(tmp_path).exit_code == 0
    out = (tmp_path / "out").resolve()
    names = [c["name"] for c in configs.read_index(out)["compounds"]][:2]
    calls = []

    def run_compound(protocol, name, cfg, out_dir, experiment, log, planned=None):
        calls.append(name)
        assert cfg.system.ligand_names == [name] and Path(out_dir) == out
        (out / f"started_{name}").write_text("")
        assert _wait_for(lambda: (out / f"release_{name}").exists()), f"{name} was not released"
        (out / f"finished_{name}").write_text("")
        if (out / f"fail_{name}").exists():
            raise RuntimeError("the run failed")
        return []

    monkeypatch.setattr(configs, "PREFETCH", job_doubles.prefetch_double)
    monkeypatch.setattr(configs, "RUN_COMPOUND", run_compound)
    return out, names, calls


def _wait_for(condition, timeout: float = 120.0) -> bool:
    import time

    end = time.time() + timeout
    while time.time() < end:
        if condition():
            return True
        time.sleep(0.02)
    return False


def _in_a_thread(out, names):
    import threading

    from cufep.benchmarks import configs

    box = {}

    def target():
        try:
            box["result"] = configs.run_files(out, only=names, log=lambda line: None)
        except BaseException as exc:  # noqa: BLE001
            box["error"] = exc

    thread = threading.Thread(target=target)
    thread.start()
    return thread, box



@pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")
def test_the_next_compound_is_prepared_while_one_runs_and_runs_only_after_it(set_of_two):
    """Review of 4b40bcb (acceptance): A held on the GPUs, B is prepared meanwhile, and its run has not started;
    released, A gives way to B. The order is told by events, not by times."""
    out, (a, b), calls = set_of_two
    thread, box = _in_a_thread(out, [a, b])
    assert _wait_for(lambda: (out / f"started_{a}").exists())
    assert _wait_for(lambda: (out / f"prefetched_{b}").exists())       # prepared while A runs
    assert not (out / f"started_{b}").exists()                          # and not run while A runs
    (out / f"release_{a}").write_text("")
    assert _wait_for(lambda: (out / f"started_{b}").exists())
    (out / f"release_{b}").write_text("")
    thread.join(120)
    assert "error" not in box, box.get("error")
    summary, failed = box["result"]
    assert calls == [a, b] and failed == []
    timing = json.loads((out / "timing.json").read_text())
    assert [t["compound"] for t in timing["compounds"]] == [a, b] and timing["wall_seconds"] > 0


@pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")
def test_a_compound_runs_only_once_it_is_prepared_even_when_the_one_before_has_ended(set_of_two):
    """Review of 4b40bcb (acceptance, the other way round): B held in its preparation, A released first: B does not
    run until it is prepared."""
    out, (a, b), _calls = set_of_two
    (out / f"hold_prefetch_{b}").write_text("")
    thread, box = _in_a_thread(out, [a, b])
    assert _wait_for(lambda: (out / f"started_{a}").exists())
    (out / f"release_{a}").write_text("")
    assert _wait_for(lambda: (out / f"finished_{a}").exists())
    (out / f"release_{b}").write_text("")                              # B may go once it is prepared
    assert not (out / f"prefetched_{b}").exists() and not (out / f"started_{b}").exists()
    (out / f"hold_prefetch_{b}").unlink()
    assert _wait_for(lambda: (out / f"started_{b}").exists())
    assert (out / f"prefetched_{b}").exists()
    thread.join(120)
    assert "error" not in box, box.get("error")


@pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")
def test_a_compound_whose_preparation_or_run_fails_is_a_row_of_the_set_with_its_reason(set_of_two):
    """Review of 4b40bcb (P2): a compound that failed before it had a directory broke the results of the set
    (combine_ligand wrote into a directory that is not there). Its preparation failed: it is not run, the next goes on,
    and the summary of the set has a row with the reason; the command ends with an error."""
    from click.testing import CliRunner

    from cufep import cli
    from cufep.benchmarks import configs

    out, (a, b), calls = set_of_two
    (out / f"fail_prefetch_{a}").write_text("")
    (out / f"release_{b}").write_text("")
    names = [c["name"] for c in configs.read_index(out)["compounds"]]
    for name in names[2:]:
        (out / f"release_{name}").write_text("")
    result = CliRunner().invoke(cli.main, ["benchmark", "run", "tyk2", "-o", str(out)])
    assert result.exit_code == 1
    assert f"{a}: the preparation failed: RuntimeError: the preparation failed" in result.output
    assert calls == names[1:]                                          # a was not run, every other was
    rows = {s["ligand"]: s for s in json.loads((out / "summary.json").read_text())}
    assert "the preparation failed" in "; ".join(rows[a]["failed_legs"]) and rows[a].get("dg_bind") is None
    assert (out / "benchmark_report.md").exists()


@pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")
def test_files_that_are_not_of_one_set_or_a_set_whose_lock_is_held_run_nothing(set_of_two, tmp_path):
    """Reviews of 4b40bcb and be20e03: a second run of the same directory wrote the records of the set while the
    first ran, and the files were written and the report published outside the lock (P1); one compound's file with
    another ligand force field was prepared with that of the set and run with its own (P1); a file with another number
    of repeats was combined with that of the last file, one of another directory ran elsewhere, `run --tier full` ran
    the files of another tier, and an index without a compound of the set ran as if it were all (P2). Each is refused
    before a compound runs."""
    import yaml
    from click.testing import CliRunner

    from cufep import cli
    from cufep.benchmarks import configs
    from cufep.run import lock_output_directory

    out, (a, _b), calls = set_of_two
    lock = lock_output_directory(out)
    try:
        held = CliRunner().invoke(cli.main, ["benchmark", "run", "tyk2", "-o", str(out)])
        fresh = (tmp_path / "fresh").resolve()
        fresh.mkdir()
        fresh_lock = lock_output_directory(fresh)
        try:
            new = CliRunner().invoke(cli.main, ["benchmark", "run", "tyk2", "--tier", "subset", "-o", str(fresh)])
            written = CliRunner().invoke(cli.main, ["benchmark", "configs", "tyk2", "--tier", "subset", "-o",
                                                    str(fresh)])
        finally:
            fresh_lock.close()
    finally:
        lock.close()
    assert held.exit_code != 0 and calls == [] and not (out / "summary.json").exists()
    assert new.exit_code != 0 and written.exit_code != 0 and not (fresh / "configs").exists()
    wrong_tier = CliRunner().invoke(cli.main, ["benchmark", "run", "tyk2", "--tier", "full", "-o", str(out)])
    assert wrong_tier.exit_code != 0 and "tier full (the files: subset)" in wrong_tier.output
    path = out / "configs" / f"{a}.yaml"
    original = path.read_text()
    for change, message in (({"sampling": {"repeats": 1}}, "differs from the set in sampling.repeats"),
                            ({"forcefield": {"ligand": "openff-2.3.0"}}, "differs from the set in forcefield.ligand"),
                            ({"output": {"dir": str(out.parent / "elsewhere")}}, "differs from the set in output.dir")):
        data = yaml.safe_load(original)
        for section, values in change.items():
            data[section].update(values)
        path.write_text(yaml.safe_dump(data))
        refused = CliRunner().invoke(cli.main, ["benchmark", "run", "tyk2", "-o", str(out)])
        assert refused.exit_code != 0 and message in refused.output and calls == [], refused.output
    path.write_text(original)
    index_path = out / "configs" / "benchmark.yaml"
    index = yaml.safe_load(index_path.read_text())
    for compounds, message in ((index["compounds"][1:], f"missing {a}"),
                               (index["compounds"] + index["compounds"][:1], f"listed twice {a}")):
        index_path.write_text(yaml.safe_dump({**index, "compounds": compounds}))
        refused = CliRunner().invoke(cli.main, ["benchmark", "run", "tyk2", "-o", str(out)])
        assert refused.exit_code != 0 and message in refused.output and calls == [], refused.output
    index_path.write_text(yaml.safe_dump(index))
    assert configs.load_files(out, configs.read_index(out))[2] == {}


@pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")
def test_a_file_that_cannot_be_read_is_that_compounds_failure_alone(set_of_two):
    """Review of be20e03 (P2): one compound's file that could not be read stopped every compound of the set."""
    from click.testing import CliRunner

    from cufep import cli
    from cufep.benchmarks import configs

    out, (a, b), calls = set_of_two
    names = [c["name"] for c in configs.read_index(out)["compounds"]]
    for name in names:
        (out / f"release_{name}").write_text("")
    (out / "configs" / f"{a}.yaml").unlink()
    result = CliRunner().invoke(cli.main, ["benchmark", "run", "tyk2", "-o", str(out)])
    assert result.exit_code == 1 and f"{a}: {a}.yaml cannot be read" in result.output
    assert calls == names[1:]


@pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")
def test_the_timing_of_a_set_is_of_this_run_alone(set_of_two):
    """Review of be20e03 (P2): a compound that did not run in this run had the timing of its run before."""
    from cufep.benchmarks import configs

    out, (a, b), _calls = set_of_two
    (out / "timing").mkdir()
    (out / "timing" / f"{a}.json").write_text(json.dumps({"wall_seconds": 123}))
    (out / f"fail_prefetch_{a}").write_text("")
    (out / f"release_{b}").write_text("")
    _summary, failed = configs.run_files(out, only=[a, b], log=lambda line: None)
    rows = {r["compound"]: r for r in json.loads((out / "timing.json").read_text())["compounds"]}
    assert rows[a]["run"] is None and rows[a]["run_seconds"] is None and "the preparation failed" in failed[0]
    assert rows[b]["run_seconds"] is not None


@pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")
def test_a_compound_is_not_prepared_again_between_its_preparation_and_its_jobs(set_of_two, monkeypatch):
    """Review of be20e03 (P2): a compound prepared ahead prepared the protein again (`plan`) in its run before its jobs
    started, while the GPUs waited. The run of a compound gets what the process of the set made: `plan` once, every
    compound reaches its jobs; a compound with prepared systems is not prepared ahead at all (not even its charges)."""
    from cufep import run as driver
    from cufep.benchmarks import configs

    out, (a, b), _calls = set_of_two
    monkeypatch.setattr(configs, "RUN_COMPOUND", configs._run_compound)
    plans, reached = [], []
    real_plan = driver.plan

    def counted(*args, **kwargs):
        plans.append(1)
        return real_plan(*args, **kwargs)

    def prepared(cfg, ligand, protein, lig_dir, membrane, box_shape, log):
        (lig_dir / "prep").mkdir(parents=True, exist_ok=True)
        (lig_dir / "prep" / "prep.json").write_text(json.dumps({"n_atoms_complex": 100, "n_atoms_solvent": 50}))

    def the_gpus(jobs, gpus, factor, log, out_dir=None):
        reached.append(sorted({job.ligand for job in jobs}))
        raise RuntimeError("the jobs are reached")

    monkeypatch.setattr(driver, "plan", counted)
    monkeypatch.setattr(driver, "prepare_ligand", prepared)
    monkeypatch.setattr(driver, "execute_jobs", the_gpus)
    monkeypatch.setattr(configs, "prepared_already", lambda protocol, cfg, ligands, out_dir:
                        cfg.system.ligand_names == [b])
    _summary, failed = configs.run_files(out, only=[a, b], log=lambda line: None)
    assert reached == [[a], [b]] and len(plans) == 1
    assert (out / f"prefetched_{a}").exists() and not (out / f"prefetched_{b}").exists()
    assert all("the jobs are reached" in f for f in failed)


@pytest.mark.parametrize("text", ["[]\n", "false\n", "0\n"])
def test_a_settings_file_that_is_not_a_mapping_is_refused(tmp_path, text):
    """Review of be20e03 (P2): [], false and 0 were read as no settings; only an empty file is."""
    from cufep.benchmarks.configs import BenchmarkFilesError, read_settings_file

    (tmp_path / "s.yaml").write_text(text)
    with pytest.raises(BenchmarkFilesError, match="must be a mapping of settings"):
        read_settings_file(tmp_path / "s.yaml")
    (tmp_path / "empty.yaml").write_text("")
    assert read_settings_file(tmp_path / "empty.yaml") == {}


def test_the_directories_of_a_set_are_reserved_names():
    """Review of be20e03 (P2): `configs` and `timing` at the root of a set's directory could be the directory of a
    ligand of that name."""
    from cufep.benchmarks.configs import CONFIG_DIR
    from cufep.workflow import OUTPUT_ROOT_NAMES

    assert {CONFIG_DIR, "timing"} <= OUTPUT_ROOT_NAMES


def test_the_check_of_a_set_put_together_tells_a_known_difference(repo):
    """Review of be20e03 (P2): spikes/m61 read the standard error of an edge under another key than it is written
    (`se`), so two summaries that differ in it were the same."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("m61", repo / "spikes" / "m61_combine_set_check.py")
    m61 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m61)
    edge = {"edge": "a~b", "ddg": 1.0, "se": 0.1, "complex_dg": 2.0, "solvent_dg": 1.0, "not_reliable": False}
    before = {"edges": [edge], "dg": {}}
    assert m61.differences("rbfe", before, before) == []
    assert m61.differences("rbfe", before, {"edges": [{**edge, "se": 0.7}], "dg": {}}) == ["a~b se: 0.1 / 0.7"]


@pytest.mark.needs("openff.toolkit", "rdkit", "pdbfixer")
def test_a_ligand_that_did_not_run_in_this_run_gives_no_earlier_result_to_the_statistics(set_of_two, monkeypatch):
    """Review of 36d0dcc (P1): a ligand whose file could not be read in this run had its directory from an earlier run
    (another production) and its earlier dG entered this run's statistics. It is a row with the reason, without a dG,
    and its directory is not combined."""
    from cufep import workflow
    from cufep.benchmarks import configs

    out, (a, b), _calls = set_of_two
    (out / a).mkdir()                                       # the directory of an earlier run
    (out / "configs" / f"{a}.yaml").unlink()
    (out / f"release_{b}").write_text("")
    combined = []
    real = workflow.combine_ligand
    monkeypatch.setattr(workflow, "combine_ligand", lambda lig_dir, name, *args, **kwargs:
                        combined.append(name) or real(lig_dir, name, *args, **kwargs))
    configs.run_files(out, only=[a, b], log=lambda line: None)
    rows = {s["ligand"]: s for s in json.loads((out / "summary.json").read_text())}
    assert a not in combined and rows[a].get("dg_bind") is None
    assert rows[a]["failed_legs"] == [f"not run in this run: {a}.yaml cannot be read: FileNotFoundError: "
                                      + rows[a]["failed_legs"][0].split("FileNotFoundError: ", 1)[1]]
    assert rows[a]["failed_legs"][0].endswith("its directory holds an earlier result, not used here")


def test_the_timing_readers_read_a_run_and_both_forms_of_a_set(repo, monkeypatch):
    """Review of 36d0dcc (P2): the timing.json of a set as be20e03 wrote it (rows, no "kind", no sums) broke m9 and
    showed nothing prepared and nothing run in m44."""
    import importlib.util
    import sys as _sys

    def load(name):
        spec = importlib.util.spec_from_file_location(name, repo / "spikes" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    monkeypatch.setattr(_sys, "argv", ["m9"])
    m9, m44 = load("m9_validation_report"), load("m44_runs_side_by_side")
    rows = [{"compound": "a", "prepared_ahead_seconds": 12.0, "run_seconds": 20.0, "run": None}]
    earlier = {"wall_seconds": 40.0, "compounds": rows}
    now = {"kind": "benchmark set", "wall_seconds": 40.0, "prepared_ahead_seconds": 12.0, "runs_seconds": 20.0,
           "compounds": rows}
    for t in (earlier, now):
        assert "prepared ahead 12 s" in m44.timing_text(t) and "runs 20 s" in m44.timing_text(t)
        assert "prepared ahead 0.2 min" in m9.timing_line(t) and "runs 0.3 min" in m9.timing_line(t)
    run = {"wall_seconds": 60.0, "preparation_seconds": 6.0, "jobs_seconds": 54.0, "gpus": [0], "mps": True,
           "gpu_utilization_percent": {"while_sampling": {"0": 90.0}}}
    assert m44.timing_text(run).startswith("run: wall 60 s") and m9.timing_line(run).startswith("timing: wall 1.0 min")
