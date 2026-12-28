"""RBFE window inputs and backend diagnostics use the same directed hybrid as production."""
import json

import numpy as np
import pytest
import yaml
from click.testing import CliRunner

from cufep.alchemy.schedule import Schedule, fixed_schedule
from cufep.cli import main
from cufep.rbfe.config import RbfeConfig, load_rbfe_config
from cufep.workflow import WorkflowError


def _cfg(**schedule):
    return RbfeConfig(system={"protein": "p", "ligands": "l"}, lambda_schedule=schedule)


def test_length_requires_a_walk_at_grid_candidates_and_the_two_half_md_segments():
    cfg = _cfg(mode="thermodynamic_length", windows={"solvent": 4, "complex": [0, .05, .8, 1]})
    assert cfg.lambda_schedule.length_start("solvent") == [0, .33, .67, 1]
    assert cfg.lambda_schedule.length_start("complex") == [0, .05, .8, 1]
    for bad, reason in [({"windows": [0, .125, 1]}, "candidate"), ({"file": "x"}, "file"),
                        ({"adaptive": {"start_configurations": "sequential"}}, "walk"),
                        ({"adaptive": {"legs": "solvent"}}, "each"),
                        ({"adaptive": {"window_ps": .1, "equilibration_ps": 0, "sample_interval_ps": .01}},
                         "barostat")]:
        with pytest.raises(ValueError, match=reason):
            _cfg(mode="thermodynamic_length", **bad)


def test_files_are_checked_before_archiving_and_cannot_silently_replace_saved_windows(tmp_path):
    from cufep.rbfe.leg import check_schedule_inputs

    name = "A~B"
    folder = tmp_path / "frozen" / name
    folder.mkdir(parents=True)
    config = tmp_path / "input.yaml"
    config.write_text("system: {protein: p, ligands: l}\nlambda_schedule: {file: frozen}\n")
    cfg = load_rbfe_config(config)
    assert cfg.lambda_schedule.file == folder.parent
    assert not cfg.lambda_schedule.precalculated_legs()
    out = tmp_path / "run"
    selected = [(name, 0, leg) for leg in ("complex", "solvent")]
    with pytest.raises(WorkflowError, match="complex_r0"):
        check_schedule_inputs(cfg, selected, out, reschedule=True)
    complex_file = folder / "complex_r0.yaml"
    solvent_file = folder / "solvent_r0.yaml"
    s = fixed_schedule(["morph"], {"morph": 4}, 1.5)
    s.save(complex_file, leg="complex")
    s.save(solvent_file, leg="complex")
    with pytest.raises(WorkflowError, match="written for the complex"):
        check_schedule_inputs(cfg, selected, out)
    fixed_schedule(["morph"], {"morph": 4}, 1.0).save(solvent_file)
    with pytest.raises(WorkflowError, match="REST2"):
        check_schedule_inputs(cfg, selected, out)
    s.save(solvent_file)
    check_schedule_inputs(cfg, selected, out)
    assert not out.exists()
    old = out / "edges" / name / "repeat_0" / "solvent" / "schedule.yaml"
    old.parent.mkdir(parents=True)
    fixed_schedule(["morph"], {"morph": 3}, 1.5).save(old)
    with pytest.raises(WorkflowError, match="reschedule"):
        check_schedule_inputs(cfg, selected, out)
    check_schedule_inputs(cfg, selected, out, reschedule=True)
    cfg.lambda_schedule.file = old
    with pytest.raises(WorkflowError, match="reschedule"):
        check_schedule_inputs(cfg, selected, out, reschedule=True)
    assert len(Schedule.load(old).states) == 4


def test_validation_fails_without_a_real_comparison(tmp_path, monkeypatch):
    from cufep.backends.cupotential import CuPotentialBackend

    monkeypatch.setattr(CuPotentialBackend, "available", lambda: (False, "not installed"))
    config = tmp_path / "input.yaml"
    config.write_text(yaml.safe_dump({"system": {"protein": "p", "ligands": "l"}}))
    result = CliRunner().invoke(main, ["rbfe", "validate", str(config), "--edge", "A~B"])
    assert result.exit_code == 1 and "not installed" in result.output


@pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields", "kartograf", "lomap", "cinnabar")
@pytest.mark.parametrize("protocol", ["rbfe", "abfe"])
def test_two_backend_validation_of_stock_input_prepares_compatible_boxes(tmp_path, monkeypatch, protocol):
    """The stock solvent dodecahedron (2.121 nm high) fails the plugin's 0.9 nm cutoff check."""
    from test_rbfe_run import _config, _ligands, _protein

    from cufep import run, validate, workflow
    from cufep.backends.cupotential import CuPotentialBackend
    from cufep.config.auto import AutoReport
    from cufep.config.schema import Config
    from cufep.prep import ligand

    root = tmp_path / "out"
    ligands = _ligands(tmp_path, root)
    pair = _config(tmp_path, root, "fixed")
    pair.dynamics.cutoff_nm = 0.9
    pair.solvation.box_shape = "dodecahedron"
    pair.solvation.padding_complex_nm = 2.0
    pair.solvation.padding_solvent_nm = 1.5
    monkeypatch.setattr(CuPotentialBackend, "available", staticmethod(lambda: (True, "")))
    monkeypatch.setattr(run, "prepare_protein_and_settings", lambda c, *a: (c, AutoReport(), _protein()))
    assign = ligand.assign_partial_charges
    monkeypatch.setattr(ligand, "assign_partial_charges",
                        lambda mol, method, **kw: assign(mol, method, cache_dir=root / "cache"))
    checked = []

    def check(system):
        CuPotentialBackend.check_system(system, integrator="stock")
        checked.append(system.getNumParticles())

    if protocol == "rbfe":
        def compare(cfg, built, states, device, stock_only):
            check(built.hybrid.system)
            return {}

        monkeypatch.setattr(validate, "_hybrid_comparison", compare)
        assert validate.validate_rbfe(pair)
        report = json.loads(next(root.glob("rbfe-validation-*/comparison.json")).read_text())
        assert report["box_built_for_backend"] == "cupotential"
        assert pair.backend.name == "openmm" and pair.backend.platform == "CPU"
        assert not (root / "edges").exists()
    else:
        cfg = Config(system={"protein": pair.system.protein, "ligand": pair.system.ligands},
                     backend=pair.backend, solvation=pair.solvation, output={"dir": root})
        monkeypatch.setattr(workflow, "ligands_of_run", lambda *args: ligands)

        def compare_absolute(resolved, mol, protein, directory, device, echo):
            import openmm as mm

            workflow.prepare_ligand(resolved, mol, protein, directory, False, resolved.solvation.box_shape, echo)
            for leg in ("complex", "solvent"):
                check(mm.XmlSerializer.deserialize(workflow.load_prepared(directory / "prep", leg)["system_xml"]))
            return True

        monkeypatch.setattr(validate, "_compare", compare_absolute)
        assert validate.validate(cfg)
        assert cfg.backend.name == "openmm" and cfg.backend.platform == "CPU"
        assert not (root / ligands[0].name / "prep").exists()
    assert len(checked) == 2


def test_comparison_detects_known_energy_and_force_differences_on_identical_coordinates(monkeypatch):
    """Exercise the three-context comparison on stock OpenMM with one deliberately perturbed backend."""
    from types import SimpleNamespace

    import openmm as mm

    from cufep import backends
    from cufep.backends.openmm_stock import StockBackend
    from cufep.rbfe.states import LAMBDA_ELECTROSTATICS_CORE, HybridState, lambda_functions
    from cufep.sampling.states import R_GAS
    from cufep.validate import _hybrid_comparison

    class Perturbed(StockBackend):
        def prepare_system(self, system, device_index=None):
            changed = super().prepare_system(system, device_index)
            original = changed.getForce(0)
            original.setEnergyFunction(original.getEnergyFunction() + f"+3*x+4*y+2*{LAMBDA_ELECTROSTATICS_CORE}")
            return changed

    def cpu_backend(name, **kwargs):
        backend = Perturbed if name == "cupotential" else StockBackend
        return backend(platform="CPU", cpu_threads=1)

    monkeypatch.setattr(backends, "get_backend", cpu_backend)
    cfg = _cfg()
    system = mm.System()
    system.addParticle(12.0)
    force = mm.CustomExternalForce("10*(x*x+y*y+z*z)")
    for key, value in lambda_functions(0).items():
        force.addGlobalParameter(key, value)
    force.addParticle(0, [])
    system.addForce(force)
    built = SimpleNamespace(hybrid=SimpleNamespace(system=system),
                            prep={"box": np.eye(3) * 2, "positions": np.zeros((1, 3))})
    row = _hybrid_comparison(cfg, built, [HybridState(v) for v in (0, .5, 1)], 0, False)
    assert row["largest_force_difference_kJ_mol_nm"] == {"OpenMM mixed": 0, "cuPotential mixed": 5}
    expected = 2 / (R_GAS * cfg.thermodynamics.temperature_K)
    assert row["direct_vs_reference_kT"]["cuPotential mixed"]["worst"] == pytest.approx(expected)
    assert all(r["worst"] == pytest.approx(0) for r in row["fast_vs_direct_kT"].values())
    pairs = row["pairs"]
    deltas = np.array(pairs["direct_minus_reference_kT"]["cuPotential mixed"])
    np.testing.assert_allclose(np.diag(deltas), 0)
    assert abs(deltas[0, -1]) == pytest.approx(expected)
    assert deltas[-1, 0] == pytest.approx(-deltas[0, -1])
    assert np.max(pairs["max_atom_force_error_kJ_mol_nm"]["cuPotential mixed"]) == pytest.approx(5)


@pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields", "kartograf", "lomap", "cinnabar")
def test_plan_reads_frozen_windows_and_reports_invalid_files_without_preparing(tmp_path):
    from test_rbfe_run import _config, _ligands

    out = tmp_path / "run"
    _ligands(tmp_path, tmp_path / "fixtures")
    cfg = _config(tmp_path, out, "adaptive")
    source = tmp_path / "frozen.yaml"
    cfg.lambda_schedule.file = source
    config = tmp_path / "pair.yaml"
    config.write_text(yaml.safe_dump(cfg.model_dump(mode="json")))
    runner = CliRunner()
    for command in (["plan"], ["validate", "--stock-only"], ["run", "--reschedule"]):
        result = runner.invoke(main, ["rbfe", *command, str(config)])
        assert result.exit_code == 1 and "frozen.yaml" in result.output, result.output
        assert not out.exists()
    fixed_schedule(["morph"], {"morph": 4}, 1.5).save(source)
    data = source.read_bytes()
    result = runner.invoke(main, ["rbfe", "plan", str(config)])
    assert result.exit_code == 0, result.output
    for leg in ("complex", "solvent"):
        assert f"toluene~phenol repeat 0 {leg}: [0.0, 0.25, 0.5, 0.75, 1.0]" in result.output
    assert not out.exists() and source.read_bytes() == data


@pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields", "kartograf", "lomap", "cinnabar")
def test_validate_stock_uses_both_prepared_hybrids_and_the_requested_grid(tmp_path, monkeypatch):
    import openmm as mm
    from test_rbfe_run import _config, _ligands, _protein

    from cufep import run
    from cufep.prep import ligand

    out = tmp_path / "out"
    _ligands(tmp_path, out)
    cfg = _config(tmp_path, out, "fixed")
    config = tmp_path / "pair.yaml"
    data = cfg.model_dump(mode="json")
    del data["backend"]["platform"]
    config.write_text(yaml.safe_dump(data))
    monkeypatch.setattr(run, "prepare_protein_and_settings", lambda c, *args: (c, None, _protein()))
    assign = ligand.assign_partial_charges
    monkeypatch.setattr(ligand, "assign_partial_charges",
                        lambda mol, method, **kw: assign(mol, method, cache_dir=out / "cache"))
    minimize = mm.LocalEnergyMinimizer.minimize
    monkeypatch.setattr(mm.LocalEnergyMinimizer, "minimize", lambda ctx, *args: minimize(ctx, 10, 5))
    base = ["rbfe", "validate", str(config), "--stock-only", "--edge"]
    bad = CliRunner().invoke(main, [*base, "phenol~toluene"])
    assert bad.exit_code == 1 and "not a directed edge" in bad.output
    assert not list(out.glob("rbfe-validation-*"))
    result = CliRunner().invoke(main, [*base, "toluene~phenol"])
    assert result.exit_code == 0, result.output
    data = json.loads(next(out.glob("rbfe-validation-*/comparison.json")).read_text())
    assert data["stock_only"] and set(data["legs"]) == {"complex", "solvent"}
    assert data["box_built_for_backend"] == "openmm"
    for row in data["legs"].values():
        assert [s["lambda_hybrid"] for s in row["states"]] == [0, .5, 1]
        stats = row["fast_vs_direct_kT"][row["reference"]]
        assert stats["compared"] == 6 and np.isfinite(stats["worst"])
        assert not row["direct_vs_reference_kT"]
    assert not (out / "edges").exists()


@pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields", "kartograf", "lomap", "cinnabar")
def test_hybrid_length_and_frozen_leg_in_one_edge_resume(tmp_path, monkeypatch):
    from test_rbfe_run import _config, _ligands, _protein

    from cufep.rbfe import leg as legs
    from cufep.rbfe.prep import prepare_edge

    monkeypatch.setattr(legs, "MINIMIZE_STEPS", 100)
    monkeypatch.setattr(legs, "START_MD_PS", 0.2)
    out = tmp_path / "out"
    ligands = _ligands(tmp_path, out)
    cfg = _config(tmp_path, out, "thermodynamic_length", windows=5)
    edge = out / "edges/toluene~phenol"
    prepare_edge(cfg, *ligands, _protein(), edge, "cube", print)
    for leg in ("solvent", "complex"):
        if leg == "complex":
            cfg.lambda_schedule.mode = "fixed"
            cfg.lambda_schedule.file = tmp_path / "morph.yaml"
            fixed_schedule(["morph"], {"morph": 4}, 1.5).save(cfg.lambda_schedule.file)
        job = legs.EdgeLegJob(edge=edge.name, leg=leg, repeat=0, edge_dir=str(edge), devices=[None],
                              config=cfg.model_dump(mode="json"), production_ns=cfg.sampling.production_ns, inline=True)
        result = legs.run_hybrid_leg_safe(job)
        assert "error" not in result, result
        path = job.leg_dir / "schedule.yaml"
        s = Schedule.load(path)
        if leg == "solvent":
            assert s.mode == "thermodynamic_length" and s.provenance["length_kT"]["morph"] > 0
            assert result["md_ps"]["lambda_windows"] == pytest.approx(5 * (.2 + .4))
            altered = cfg.model_copy(deep=True)
            altered.lambda_schedule.windows = 4
            with pytest.raises(WorkflowError, match="reschedule"):
                legs.check_leg_reuse(altered, edge, leg, 0)
        else:
            assert [w.lambda_hybrid for w in s.states] == [0, .25, .5, .75, 1]
        legs.check_leg_reuse(cfg, edge, leg, 0)
        states = path.read_bytes()
        assert "error" not in legs.run_hybrid_leg_safe(job)
        assert path.read_bytes() == states
