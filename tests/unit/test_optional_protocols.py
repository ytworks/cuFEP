"""Optional initial placement, hot atoms and nonequilibrium water moves."""
from __future__ import annotations

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest
import yaml
from conftest import reference_context
from pydantic import ValidationError
from test_gcmc import ideal_spec, spec_of
from test_water_swap import _small, _snapshot

from cufep.alchemy.factory import make_alchemical_system
from cufep.alchemy.schedule import AlsSettings, adaptive_schedule
from cufep.config.schema import Config
from cufep.rbfe.config import RbfeConfig
from cufep.sampling.gcmc import ghosts_off
from cufep.sampling.gcncmc import GrandCanonicalMover
from cufep.sampling.worker import LegSpec, water_movers
from cufep.workflow import WorkflowError, gcmc_record, rest2_region, water_moves_of


@pytest.mark.parametrize("cls,key", [(Config, "ligand"), (RbfeConfig, "ligands")])
def test_selection_from_yaml_and_legacy_records(cls, key):
    data = {"system": {"protein": "a.pdb", key: "l.sdf"}}
    before = cls.model_validate(data)
    assert "ncmc" not in gcmc_record(before)
    assert "bar_iterations" not in before.lambda_schedule.adaptive.model_dump()
    data.update(yaml.safe_load("""
sampling:
  gcmc: {enabled: true, ncmc: {stages: 32, steps_per_stage: 20}}
  rest2: {region: sidechains, atoms: ["A:19:CA"]}
lambda_schedule:
  adaptive: {bar_iterations: 2}
"""))
    cfg = cls.model_validate(data)
    moves = gcmc_record(cfg)
    assert moves["attempts"] == moves["batch_size"] == 1
    assert water_moves_of({"settings": {"gcmc": moves}})["ncmc"] == data["sampling"]["gcmc"]["ncmc"]
    assert cls.model_validate(cfg.model_dump(mode="json")) == cfg
    data["sampling"]["gcmc"]["batch_size"] = 10
    with pytest.raises(ValidationError, match="ncmc"):
        cls.model_validate(data)
    data["sampling"]["gcmc"]["batch_size"] = 1
    data["lambda_schedule"]["mode"] = "fixed"
    with pytest.raises(ValidationError, match="bar_iterations"):
        cls.model_validate(data)


def test_selected_protein_atoms_and_sidechains(dipeptides_in_water):
    _, top, x, _, ligand, protein = dipeptides_in_water
    atoms = list(top.atoms())
    ca = next(atoms[i] for i in protein if atoms[i].name == "CA")
    chains = {ca.residue.chain.id: "R"}
    named = f"R:{ca.residue.id}:CA"
    cfg = Config.model_validate({"system": {"protein": "a.pdb", "ligand": "b.sdf"},
                                 "sampling": {"rest2": {"region": "ligand", "atoms": [named]}}})
    hot = cfg.sampling.rest2

    def indices():
        return rest2_region(hot, top, x, ligand, protein, chains)[0]

    assert indices() == [ca.index]
    hot.atoms = ["R:12345:CA"]
    with pytest.raises(WorkflowError, match="matches 0"):
        indices()
    hot.atoms = []
    hot.region = "protein"
    assert indices() == sorted(protein)
    hot.region = "sidechains"
    hot.pocket_cutoff_nm = 20.0
    chosen = indices()
    assert "CB" in {atoms[i].name for i in chosen}
    assert not {atoms[i].name for i in chosen}.intersection({"N", "C", "CA", "O", "HA", "H"})


def test_bar_moves_and_resamples_before_overlap(water_ligand_system):
    system, pos, box, ligand = water_ligand_system
    ctx = reference_context(make_alchemical_system(system, ligand).system, pos, box)
    ctx.setVelocitiesToTemperature(300, 5)

    class Pool:
        def run(self, tasks):
            out = []
            for task in tasks:
                lam = 1.0 - task["state"]["lambda_sterics"]
                grid = np.linspace(0.0, 1.0, task["candidates"])
                x = np.random.default_rng(9).normal(4 * lam**2, 1.0, task["n_samples"])
                out.append({"energies": {"vanish": 0.5 * (x[:, None] - 4 * grid**2) ** 2},
                            "config": task["config"]})
            return out

    settings = AlsSettings(overlap_threshold=0.03, initial_windows={"vanish": 5}, bar_iterations=1,
                           window_ps=4.0, sample_interval_ps=0.002, walk_ps=0.004, max_windows=5)
    result, configs = adaptive_schedule(ctx, ctx.getIntegrator(), ["vanish"], 300.0, 2.0, settings,
                                        lambda m: None, pool=Pool())
    first, = result.provenance["bar_history"]
    assert first["status"] == "redistributed"
    assert first["new_indices"][-2] > 75
    assert result.provenance["windows_simulated"] > 5
    assert result.provenance["iterations"][-1]["status"] == "converged"
    assert len(configs) == len(set(result.state_ids)) == 5
    np.testing.assert_allclose(result.windows()["vanish"], np.array(first["new_indices"]) / 100)


def test_undefined_bar_preserves_the_grid_for_overlap_refinement(monkeypatch):
    from cufep.alchemy.bar_placement import bar_placement
    from cufep.analysis import mbar

    pymbar, _ = mbar._pymbar()

    def missing(*args):
        raise pymbar.utils.ConvergenceError("no solution")

    monkeypatch.setattr(mbar, "bar_between_neighbours", missing)
    grid = [0, 3, 10]
    windows, info = bar_placement([np.ones((4, 11))] * 3, grid)
    assert windows == grid and info["status"] == "no usable ratio"
    assert info["errors_kT"] == [None, None]


def _ideal_mover():
    old, x, box = _small(n=16)
    system = mm.XmlSerializer.clone(old.context.getSystem())
    system.removeForce(system.getNumForces() - 1)
    moves = ideal_spec(system, 16, 3, 0.75, 1.5, attempts=1, batch_size=1,
                       ncmc={"stages": 2, "steps_per_stage": 2})
    ctx = reference_context(system, x, box)
    ctx.setVelocitiesToTemperature(300.0, 15)
    spec = LegSpec("complex", mm.XmlSerializer.serialize(system), [], len(x), gcmc=moves,
                   backend="openmm", timestep_fs=2.0)
    return water_movers(spec, ctx)[2]


def test_gcncmc_replaces_failed_trial_positions_before_updating_ghosts(monkeypatch):
    """CUDA can check positions while updating nonbonded parameters for the next proposal."""
    mover = _ideal_mover()
    trial = mover.path.trial
    x, _, box, *_ = _snapshot(mover.context)
    active = mover.on
    active[0] = True  # swap a live water out of the switching slot on each insertion
    mover.set_on(active)
    water = int(np.flatnonzero(~mover.on)[0])
    before = mover.on.copy()

    def failed_step():
        trial.setPositions(np.full_like(x, np.nan))
        return 1, np.nan

    with monkeypatch.context() as patch:
        patch.setattr(mover.path, "_propagate", failed_step)
        assert mover._proposal(x, box, water, True) is None

    apply = mover.trial_switch.apply

    def check_and_apply(mask):
        # The Reference platform tolerates stale NaNs at this point. CUDA does not.
        assert np.isfinite(_snapshot(trial)[0]).all()
        changed = apply(mask)
        assert changed > 0
        return changed

    monkeypatch.setattr(mover.trial_switch, "apply", check_and_apply)
    assert mover._proposal(x, box, water + 1, True) is not None
    np.testing.assert_array_equal(mover.on, before)
    np.testing.assert_array_equal(_snapshot(mover.context)[0], x)


def test_gcncmc_ideal_gas_has_the_adams_occupancy():
    """The switched path must sample the same Poisson law as an instantaneous move."""
    mover = _ideal_mover()
    counts = [mover.attempt(None)["waters_in_the_sphere"] for _ in range(4200)][200:]
    expected = np.exp(mover.spec.adams)
    # Six streams of 4,000 observations on Reference gave SDs of 0.09 and
    # 0.13 for mean and variance. Allow about three times the measured scatter.
    assert np.mean(counts) == pytest.approx(expected, abs=0.27)
    assert np.var(counts) == pytest.approx(expected, abs=0.40)


def test_insertion_and_reverse_deletion_have_opposite_work():
    from cufep.sampling.water_swap import endpoint_difference

    old, x, box = _small(n=1, interactions=True)
    system = mm.XmlSerializer.clone(old.context.getSystem())
    system.removeForce(system.getNumForces() - 1)
    spec = ideal_spec(system, 1, 3, 0.75, 1.5, attempts=1, batch_size=1,
                      ncmc={"stages": 8, "steps_per_stage": 4})
    ghosts_off(system, spec.waters.ravel())
    x[1:] += np.array([1.45, 1.0, 1.0]) - x[1]
    ctx = reference_context(system, x, box)
    mover = GrandCanonicalMover(spec, ctx, 1, mm.XmlSerializer.serialize(system), 2.0)
    path = mover.path

    def trial(start, velocity, insert):
        path._start(box, start, spec.radius_nm, insert)
        path.trial.setVelocities(velocity)
        _, kinetic = path._propagate()
        end, v = _snapshot(path.trial)[:2]
        work = kinetic + endpoint_difference(ctx, start, end, switch=mover.switch, proposed=np.array([insert]))
        mover.set_on(np.array([insert]))
        ctx.setPositions(end)
        return end, v, work

    y, velocity, forward = trial(x, np.zeros_like(x), True)
    z, _, reverse = trial(y, -velocity, False)
    assert abs(forward) > 1e-4
    assert reverse == pytest.approx(-forward, abs=2e-7)
    np.testing.assert_allclose(z, x, atol=1e-6)


def test_ideal_gc_trials_rejected_moves_and_ghost_masks():
    mover = _ideal_mover()
    assert isinstance(mover, GrandCanonicalMover)
    accepted = set()
    for _ in range(60):
        x, v, _, _, step = _snapshot(mover.context)
        on = mover.on
        report = mover.attempt(None)
        y, w, _, _, end = _snapshot(mover.context)
        assert end == step
        assert report["insertions_attempted"] + report["deletions_attempted"] == 1
        delta = report["insertions_accepted"] - report["deletions_accepted"]
        accepted.add(delta)
        assert sum(mover.on) == sum(on) + delta
        np.testing.assert_array_equal(mover.switch.on, mover.on)
        if delta == 0:
            np.testing.assert_array_equal(y, x)
            np.testing.assert_array_equal(w, v)
    assert accepted == {-1, 0, 1}


def test_real_water_endpoints_include_the_live_dispersion_correction(dipeptides_in_water):
    source, top, x, box, ligand, _ = dipeptides_in_water
    system = mm.XmlSerializer.clone(source)
    spec = spec_of(system, top, x, box, ligand, 3)
    spec.ncmc = {"stages": 4, "steps_per_stage": 2}
    ghosts_off(system, spec.waters[spec.ghosts].ravel())
    live = make_alchemical_system(system, ligand, rest2=True).system
    ctx = reference_context(live, x, box)
    mover = GrandCanonicalMover(spec, ctx, 2, mm.XmlSerializer.serialize(live), 2.0)
    old = mover.on
    selected = mover.in_sphere(x, box)[-1]
    before = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    kin = []
    energy = mover.path._energy

    def kinetic():
        kin.append(energy())
        return kin[-1]

    mover.path._energy = kinetic
    y, proposed, work, _ = mover._proposal(x, box, selected, False)
    np.testing.assert_array_equal(_snapshot(ctx)[0], x)
    np.testing.assert_array_equal(mover.switch.on, old)
    mover.set_on(proposed)
    ctx.setPositions(y)
    after = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    assert work == pytest.approx(after - before + kin[1] - kin[0], abs=1e-7)


@pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields")
def test_relative_switching_trial_obeys_the_current_hybrid_state():
    from conftest import build_hybrid_edge
    from test_rbfe_gcmc import _hybrid, _spec

    from cufep.rbfe.states import HybridState
    from cufep.sampling.states import set_state

    edge = build_hybrid_edge(with_topologies=True)
    hybrid, top = _hybrid(edge, rest2=True)
    spec = _spec(edge, hybrid, top)
    spec.ncmc = {"stages": 4, "steps_per_stage": 2}
    ghosts_off(hybrid.system, spec.waters[spec.ghosts].ravel())
    x, box = hybrid.positions, edge[-2]
    ctx = reference_context(hybrid.system, x, box)
    mover = GrandCanonicalMover(spec, ctx, 14, mm.XmlSerializer.serialize(hybrid.system), 2.0)
    for lam in (0.0, 0.51, 1.0):
        set_state(ctx, HybridState(lam, rest2_scale=1.3))
        selected = mover.in_sphere(x, box)[0]
        y, proposed, work, _ = mover._proposal(x, box, selected, False)
        assert not proposed[selected] and np.isfinite(work) and mover.on[selected]
        for key, val in ctx.getParameters().items():
            assert mover.path.trial.getParameter(key) == val
        np.testing.assert_array_equal(_snapshot(ctx)[0], x)
        assert np.isfinite(y).all()


def test_switching_protocol_is_distinct_on_resume_and_across_repeats():
    from cufep.benchmarks.configs import merged, settings_differences
    from cufep.sampling.storage import conditions_differences
    from cufep.workflow import water_moves_differ

    plain = RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"}})
    data = merged(plain.model_dump(), {"sampling": {"gcmc": {"ncmc": {}}}})
    switched = RbfeConfig.model_validate(data)
    a, b = [{"settings": {"gcmc": gcmc_record(cfg)}} for cfg in (plain, switched)]
    assert b["settings"]["gcmc"]["attempts"] == 1
    assert conditions_differences({}, b) and conditions_differences(a, b)
    assert water_moves_differ(water_moves_of(a), water_moves_of(b))
    assert settings_differences({}, {"sampling": {"gcmc": {"ncmc": {}}}})
    assert settings_differences({"sampling": {"gcmc": {"ncmc": None}}}, {})


@pytest.mark.parametrize("change", [{"water_swap": {"enabled": True}},
                                    {"gcmc": {"enabled": True, "ncmc": {}}}])
def test_water_protocol_change_after_window_selection_requires_new_complex_starts(tmp_path, change):
    from cufep.workflow import check_windows_settings, windows_settings

    system = {"protein": "p", "ligand": "l"}
    previous = Config.model_validate({"system": system, "sampling": {"gcmc": {"enabled": "gcmc" in change}}})
    current = Config.model_validate({"system": system, "sampling": change})
    for old, new in ((previous, current), (current, previous)):
        with pytest.raises(WorkflowError, match="reschedule"):
            check_windows_settings({"settings": windows_settings(old, "complex")},
                                   windows_settings(new, "complex"), tmp_path)
        assert windows_settings(old, "solvent") == windows_settings(new, "solvent")


def test_charged_ligand_and_both_gcncmc_examples(repo):
    from cufep.config.schema import load_config
    from cufep.rbfe.config import load_rbfe_config
    from cufep.workflow import als_settings

    cfg = load_config(repo / "examples/kinase_jnk1/one_ligand_charge.yaml")
    assert cfg.alchemy.charge_change == "counterion" and cfg.system.ligand_names == ["19a_charg"]
    a = load_config(repo / "examples/kinase_tyk2/config_gcncmc.yaml")
    b = load_rbfe_config(repo / "examples/rbfe_tyk2/one_edge_gcncmc.yaml")
    assert als_settings(a, "complex").bar_iterations == b.lambda_schedule.adaptive.bar_iterations == 2
    assert b.network.edges == [("ejm_31", "ejm_46")]
    assert a.sampling.gcmc.model_dump() == b.sampling.gcmc.model_dump()
