"""The unrestrained MD of the fully interacting system: which backend runs it and how it recovers."""
import numpy as np
import openmm.unit as unit
import pytest
from conftest import lj_particles

from cufep.backends.base import BackendError
from cufep.sampling import equilibrate


def settings(**changes):
    values = dict(nvt_ns=0.0001, npt_ns=0.0001, production_ns=0.0004, frame_interval_ps=0.1, platform="Reference",
                  precision="double", timestep_fs=4.0, seed=3, md_backend="cupotential", minimize_iterations=20)
    values.update(changes)
    return equilibrate.EquilibrationSettings(**values)


@pytest.mark.parametrize("production", [0., .0004])
def test_all_pre_equilibration_steps_run_on_the_backend_of_the_leg(other_backend, monkeypatch, production):
    """A held complex can finish at NPT. The stock minimiser must advance neither kind of leg."""
    from cufep.backends.openmm_stock import StockBackend

    steps = []
    make = StockBackend.make_integrator

    def instrument(self, *args, **kwargs):
        integrator = make(self, *args, **kwargs)
        advance = integrator.step

        def counted(n):
            steps.append((self.name, n, integrator.getStepSize().value_in_unit(unit.femtosecond)))
            advance(n)

        integrator.step = counted
        return integrator

    monkeypatch.setattr(StockBackend, "make_integrator", instrument)
    system, positions, box = lj_particles()
    lines = []
    result = equilibrate.pre_equilibrate(system, positions, box, list(range(8)),
                                         settings(production_ns=production), None, lines.append)
    assert steps == [("cupotential", 5000, 1.)] + [("cupotential", 25, 4.)] * (6 if production else 2)
    assert result.backend == "cupotential"
    assert set(other_backend.asked) == {"openmm", "cupotential"}
    assert result.notes == [] and result.timestep_fs == 4.0
    assert result.frames.shape == (4 if production else 1, 8, 3) and result.simulated_ns == pytest.approx(production)
    assert not [line for line in lines if "stock OpenMM" in line]


@pytest.mark.parametrize("leg,filename", [("solvent", "equil.npz"), ("complex", "restraint_equil.npz")])
def test_missing_preparation_cannot_hide_an_old_abfe_equilibration(tmp_path, leg, filename):
    from types import SimpleNamespace

    from cufep.config.schema import Config
    from cufep.run import check_before_writing
    from cufep.workflow import WorkflowError

    cfg = Config.model_validate({"system": {"protein": "protein.pdb", "ligand": "ligand.sdf"},
                                 "membrane": {"enabled": True, "complex_leg": "water"}})
    path = tmp_path / "lig" / "repeat_0" / leg / filename
    path.parent.mkdir(parents=True)
    np.savez(path, backend="cupotential")
    with pytest.raises(WorkflowError, match="prep/prep.json"):
        check_before_writing(cfg, [SimpleNamespace(name="lig")], [("lig", 0, leg)], tmp_path, True, print)
    assert not (tmp_path / "resolved_config.yaml").exists()


def test_retained_abfe_restraint_needs_its_original_equilibration_even_on_reschedule(tmp_path):
    from types import SimpleNamespace

    from cufep.config.schema import Config
    from cufep.run import check_before_writing
    from cufep.workflow import WorkflowError

    cfg = Config.model_validate({"system": {"protein": "protein.pdb", "ligand": "ligand.sdf"},
                                 "restraints": {"selection": "auto"}})
    path = tmp_path / "lig" / "repeat_0" / "complex" / "restraint.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    for reschedule in (False, True):
        with pytest.raises(WorkflowError, match="equil.npz.*new output.dir"):
            check_before_writing(cfg, [SimpleNamespace(name="lig")], [("lig", 0, "complex")], tmp_path,
                                 reschedule, print)
    assert path.read_text() == "{}" and not (tmp_path / "resolved_config.yaml").exists()


def test_explicit_stock_pre_equilibration_reports_the_backend_change(tmp_path):
    import json

    from cufep.config.schema import Config
    from cufep.workflow import WorkflowError, check_equil_file, equil_made_with

    data = {"system": {"protein": "p", "ligand": "l"}}
    stock = Config.model_validate({**data, "backend": {"name": "openmm"}})
    path = tmp_path / "equil.npz"
    np.savez(path, made_with=json.dumps(equil_made_with(stock, "solvent", False, 7)))
    with np.load(path) as eq, pytest.raises(WorkflowError, match="backend: openmm -> cupotential"):
        check_equil_file(eq, path, Config.model_validate(data), "solvent", False, 7)


def test_initial_md_rejection_of_gcncmc_does_not_advise_disabling_gcmc(tmp_path):
    import json

    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.run import check_pre_equilibrations
    from cufep.workflow import WorkflowError, equil_made_with, leg_seed

    cfg = RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"},
                                     "sampling": {"gcmc": {"ncmc": {}}}})
    path = tmp_path / "edges" / "a~b" / "repeat_0" / "complex" / "equil.npz"
    path.parent.mkdir(parents=True)
    made = equil_made_with(cfg, "complex", False, leg_seed(cfg, 0, "complex"))
    del made["initial_md_backend"]
    np.savez(path, made_with=json.dumps(made))
    info = {"legs": {"complex": {"barostat": "isotropic"}}}
    with pytest.raises(WorkflowError, match="predates backend") as error:
        check_pre_equilibrations(cfg, tmp_path, [("a", "b")], {"a~b": info}, ["complex"])
    assert "sampling.gcmc.enabled" not in str(error.value)


def test_old_stock_nvt_cannot_seed_a_new_plugin_run(tmp_path):
    import json

    from cufep.config.schema import Config
    from cufep.workflow import WorkflowError, check_equil_file, equil_made_with

    cfg = Config.model_validate({"system": {"protein": "protein.pdb", "ligand": "ligand.sdf"}})
    original = equil_made_with(cfg, "solvent", False, 7)
    original.pop("initial_md_backend", None)
    path = tmp_path / "equil.npz"
    # Older versions only identified the backend of the MD *after* NPT.
    np.savez(path, made_with=json.dumps(original), backend="cupotential")
    before = path.read_bytes()
    with np.load(path) as eq, pytest.raises(WorkflowError, match="new output.dir"):
        check_equil_file(eq, path, cfg, "solvent", False, 7)
    assert path.read_bytes() == before


@pytest.mark.parametrize("keep", [None, "schedule.yaml", "start_configs.npz"])
def test_removing_old_equilibration_cannot_admit_its_stock_window_starts(tmp_path, keep):
    from cufep.alchemy.schedule import fixed_schedule
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.leg import STAGES, hybrid_settings
    from cufep.rbfe.run import check_pre_equilibrations
    from cufep.workflow import WorkflowError, publish_windows

    cfg = RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"}})
    leg = tmp_path / "edges" / "a~b" / "repeat_0" / "solvent"
    leg.mkdir(parents=True)
    schedule = fixed_schedule(STAGES, {"morph": 2}, rest2_scale=cfg.sampling.rest2.scale)
    xyz = np.zeros((1, 3))
    record = {"settings": hybrid_settings(cfg, "solvent"), "start_backend": "openmm"}
    publish_windows(leg, schedule, [(xyz, 3 * np.eye(3), xyz)] * len(schedule.states), record, leg="solvent")
    if keep:
        for name in ("schedule.yaml", "start_configs.npz"):
            if name != keep:
                (leg / name).unlink()
    args = (cfg, tmp_path, [("a", "b")], {"a~b": {}}, ["solvent"])
    before = {p.name: p.read_bytes() for p in leg.iterdir()}
    with pytest.raises(WorkflowError, match=r"equil.npz.*--reschedule"):
        check_pre_equilibrations(*args)
    check_pre_equilibrations(*args, reschedule=True)
    assert {p.name: p.read_bytes() for p in leg.iterdir()} == before


def test_a_backend_that_cannot_run_the_system_leaves_the_md_to_stock_openmm(other_backend):
    system, positions, box = lj_particles()
    other_backend.refuse = True
    lines = []
    result = equilibrate.pre_equilibrate(system, positions, box, list(range(8)), settings(), None, lines.append)
    assert other_backend.contexts == 0 and result.frames.shape[0] == 4 and result.backend == "openmm"
    assert lines == ["pre-equilibration MD on stock OpenMM (cupotential cannot run it: this System is not for the "
                     "plugin)"]
    # the result says so too, as it does for a run that failed (a recovery is in the log and the result)
    assert result.notes == ["the pre-equilibration MD ran on stock OpenMM: cupotential cannot run it (this System is "
                            "not for the plugin)"]


def test_an_md_that_fails_on_the_backend_is_repeated_at_2_fs_on_it_and_never_on_stock_openmm(other_backend):
    """The owner's decision of 2026-12-15 (issue #37): a run that fails on the plugin is not one of the plugin (its
    faults came with NaN, which stock OpenMM gave on the same legs), so it is not repeated on stock OpenMM; it is
    repeated at 2 fs on the same backend, and a run that fails there too is an error that names both."""
    system, positions, box = lj_particles()
    other_backend.fail = True
    lines = []
    with pytest.raises(equilibrate.EquilibrationError, match=r"failed at every time step tried .*the plugin stopped"):
        equilibrate.pre_equilibrate(system, positions, box, list(range(8)), settings(), None, lines.append)
    assert lines == ["pre-equilibration at 4 fs failed: the plugin stopped",
                     "pre-equilibration at 2 fs failed: the plugin stopped"]   # stock OpenMM would have run it


def test_an_unstable_md_is_repeated_once_at_2_fs_and_says_so(monkeypatch):
    """A run that fails at the time step of the configuration is made again from the start at 2 fs;
    one that fails there too is an error that names both."""
    system, positions, box = lj_particles()
    run = equilibrate._production
    failing = {4.0}

    def production(system, backend, start, frame_atoms, settings, dt_fs, *args, **kwargs):
        if dt_fs in failing:
            raise equilibrate.EquilibrationError("energy became non-finite during the pre-equilibration MD")
        return run(system, backend, start, frame_atoms, settings, dt_fs, *args, **kwargs)

    monkeypatch.setattr(equilibrate, "_production", production)
    lines = []
    result = equilibrate.pre_equilibrate(system, positions, box, list(range(8)), settings(md_backend="openmm"), None,
                                         lines.append)
    assert result.timestep_fs == 2.0
    assert result.notes == ["time step lowered automatically to 2 fs after an unstable run at 4 fs"]
    assert lines == ["pre-equilibration at 4 fs failed: energy became non-finite during the pre-equilibration MD"]
    failing.add(2.0)
    with pytest.raises(equilibrate.EquilibrationError, match=r"failed at every time step tried \(\[4.0, 2.0\]\)"):
        equilibrate.pre_equilibrate(system, positions, box, list(range(8)), settings(md_backend="openmm"), None,
                                    lines.append)


def test_the_plain_md_of_a_leg_takes_its_settings_from_the_configuration():
    """Temperature, pressure, friction, the frequency of the barostat, the backend, its platform and
    its precision are those of the YAML for every plain MD of a leg."""
    from cufep.config.schema import Config
    from cufep.workflow import plain_md_settings

    cfg = Config.model_validate({
        "system": {"protein": "protein.pdb", "ligand": "ligand.sdf"},
        "thermodynamics": {"temperature_K": 310.0, "pressure_bar": 2.0},
        "dynamics": {"friction_per_ps": 0.5, "barostat_frequency": 50},
        "backend": {"name": "openmm", "platform": "CPU", "precision": "double"}})
    made = plain_md_settings(cfg, 3.0, "membrane", 17, production_ns=1.5, frame_interval_ps=10.0)
    assert (made.temperature_K, made.pressure_bar) == (310.0, 2.0)
    assert (made.friction_per_ps, made.barostat_frequency) == (0.5, 50)
    assert (made.md_backend, made.platform, made.precision) == ("openmm", "CPU", "double")
    assert (made.timestep_fs, made.barostat, made.seed, made.production_ns, made.frame_interval_ps) == \
        (3.0, "membrane", 17, 1.5, 10.0)
    single = Config.model_validate({"system": {"protein": "protein.pdb", "ligand": "ligand.sdf"},
                                    "backend": {"precision": "single"}})
    # single precision too (the owner's decision of 2026-11-21 after the review of f5a77ce: plain MD ran in
    # mixed precision where single was asked, which no document said and the log did not show)
    assert plain_md_settings(single, 4.0, "isotropic", 1).precision == "single"
    assert plain_md_settings(single, 4.0, "isotropic", 1).md_backend == "cupotential"


def configured(fallback="openmm", precision="mixed"):
    """The settings of a short plain MD as a configuration with this ``backend`` section gives them."""
    from cufep.config.schema import Config
    from cufep.workflow import plain_md_settings

    cfg = Config.model_validate({"system": {"protein": "protein.pdb", "ligand": "ligand.sdf"},
                                 "backend": {"name": "cupotential", "fallback": fallback, "precision": precision}})
    made = plain_md_settings(cfg, 4.0, "isotropic", 3, nvt_ns=0.0001, npt_ns=0.0001, production_ns=0.0004,
                             frame_interval_ps=0.1, minimize_iterations=20)
    made.platform = "Reference"                 # the tests have no GPU; the backend is other_backend
    return made


def test_without_a_fallback_a_backend_that_cannot_run_the_md_stops_the_leg(other_backend):
    """``backend.fallback: none`` holds for the plain MD of a leg as for its alchemical run: stock
    OpenMM does not take over. Before this was so, the MD moved to stock OpenMM whatever the
    setting, and only the log said so."""
    system, positions, box = lj_particles()
    other_backend.refuse = True
    lines = []
    with pytest.raises(BackendError, match="cannot run the pre-equilibration MD .* and backend.fallback is none"):
        equilibrate.pre_equilibrate(system, positions, box, list(range(8)), configured("none"), None, lines.append)
    assert lines == [] and other_backend.contexts == 0
    # with the fallback of the default, stock OpenMM runs it
    assert equilibrate.pre_equilibrate(system, positions, box, list(range(8)), configured(), None,
                                       lines.append).backend == "openmm"


def test_the_plain_md_runs_the_backend_in_the_precision_of_the_alchemical_run(other_backend):
    """The plugin has no double precision: asked for it, the alchemical run of a leg uses the plugin
    in mixed precision. So does its plain MD (it gave the plugin "double", which the plugin refuses,
    and ran on stock OpenMM instead)."""
    system, positions, box = lj_particles()
    result = equilibrate.pre_equilibrate(system, positions, box, list(range(8)), configured(precision="double"),
                                         None, lambda line: None)
    assert other_backend.precisions == ["mixed"] and result.backend == "cupotential"
    from cufep.backends.base import backend_precision

    assert [backend_precision("cupotential", p) for p in ("mixed", "single", "double")] == ["mixed", "single", "mixed"]
    assert [backend_precision("openmm", p) for p in ("mixed", "single", "double")] == ["mixed", "single", "double"]


@pytest.mark.parametrize("fallback", ["openmm", "none"])
def test_the_box_after_restrained_npt_can_require_a_new_fallback(other_backend, monkeypatch, fallback):
    """The 1 nm cutoff fits at 3.01 nm. A contraction to 2.99 nm still fits stock OpenMM."""
    system, positions, box = lj_particles(edge=3.01)
    state_arrays = equilibrate._state_arrays
    prepare = other_backend.prepare_system

    def shrink(ctx):
        x, v, cell = state_arrays(ctx)
        if other_backend.contexts == 2:  # NPT
            cell[2, 2] = 2.99
        return x, v, cell

    def check(self, system, device_index=None):
        if system.getDefaultPeriodicBoxVectors()[2][2].value_in_unit(unit.nanometer) < 3.:
            raise BackendError("box below 3 x cutoff")

    def checked(self, system, device_index=None):
        self.check_system(system, device_index=device_index)  # as the plugin does again at Context creation
        return prepare(self, system, device_index)

    monkeypatch.setattr(equilibrate, "_state_arrays", shrink)
    monkeypatch.setattr(other_backend, "check_system", check)
    monkeypatch.setattr(other_backend, "prepare_system", checked)
    lines = []
    args = (system, positions, box, [0], settings(fallback=fallback, barostat_frequency=1000), None, lines.append)
    if fallback == "none":
        with pytest.raises(BackendError, match="box below 3 x cutoff.*backend.fallback is none"):
            equilibrate.pre_equilibrate(*args)
        assert not lines
    else:
        result = equilibrate.pre_equilibrate(*args)
        assert result.backend == "openmm" and result.frame_boxes[0, 2, 2] == pytest.approx(2.99)
        assert "box below 3 x cutoff" in lines[0] and "box below 3 x cutoff" in result.notes[0]
    assert other_backend.contexts == 2


@pytest.mark.parametrize("part", ["positions", "velocities", "box"])
def test_a_nonfinite_npt_state_cannot_be_the_only_frame_of_equilibration(monkeypatch, part):
    system, positions, box = lj_particles()
    state_arrays = equilibrate._state_arrays

    def corrupt(ctx):
        import openmm as mm

        x, v, cell = state_arrays(ctx)
        if any(isinstance(f, mm.MonteCarloBarostat) for f in ctx.getSystem().getForces()):
            dict(positions=x, velocities=v, box=cell)[part][0, 0] = np.nan
        return x, v, cell

    monkeypatch.setattr(equilibrate, "_state_arrays", corrupt)
    with pytest.raises(equilibrate.EquilibrationError, match="non-finite.*NPT"):
        equilibrate.pre_equilibrate(system, positions, box, [0],
                                    settings(md_backend="openmm", production_ns=0., timestep_fs=2.))


@pytest.mark.parametrize("restraints", [dict(restrained_atoms=[0]), dict(wall_atoms=[1], wall_half_width_nm=.2)])
def test_membrane_contexts_reserve_box_space_and_only_free_md_removes_com(other_backend, monkeypatch, restraints):
    import openmm as mm

    system, positions, box = lj_particles()
    system.addForce(mm.CMMotionRemover())
    make, init = other_backend.make_context, other_backend.__init__
    integrate = other_backend.make_integrator
    seen = []

    def plugin(self, box_safety=None, **kwargs):
        init(self, **kwargs)
        self.box_safety = box_safety

    def integrator(self, *args, **kwargs):
        obj = integrate(self, *args, **kwargs)
        obj.frequency = []
        obj.setComFrequency = obj.frequency.append
        return obj

    def context(self, system, integrator, device_index=None):
        remover = any(isinstance(f, mm.CMMotionRemover) for f in system.getForces())
        seen.append((self.box_safety, remover, integrator.frequency))
        return make(self, system, integrator, device_index)

    monkeypatch.setattr(other_backend, "__init__", plugin)
    monkeypatch.setattr(other_backend, "make_integrator", integrator)
    monkeypatch.setattr(other_backend, "make_context", context)
    equilibrate.pre_equilibrate(system, positions, box, [0], settings(barostat="membrane", **restraints))
    assert seen == [(1.3, False, [0]), (1.3, False, [0]), (1.3, True, [])]


def test_the_backend_is_asked_about_the_box_the_md_starts_in_and_gets_the_system_in_that_box(other_backend,
                                                                                            monkeypatch):
    """Review of eb6f89f (P2). The backend was asked whether it can run a copy of the System in the box the MD
    starts in, and then made its Context of the System as it was prepared, whose box can be another one: a
    plugin that needs 3 x the cutoff found 2.71 nm enough and then refused the 2.69 nm of the prepared System,
    outside the fallback, and the leg stopped. Both are the System in the box of the start; the threads of
    the CPU platform are those of the configuration."""
    system, positions, box = lj_particles()
    started_in = np.asarray(box, dtype=float) * 1.01
    seen, threads = [], []

    def edge(of):
        return round(of.getDefaultPeriodicBoxVectors()[0][0].value_in_unit(unit.nanometer), 6)

    prepare = other_backend.prepare_system

    def asked(self, checked, integrator="nv", device_index=None):
        seen.append(("asked", edge(checked)))
        devices.append(device_index)

    def given(self, to_run, device_index=None):
        seen.append(("given", edge(to_run)))
        devices.append(device_index)
        threads.append(self.cpu_threads)
        return prepare(self, to_run)

    devices = []
    monkeypatch.setattr(other_backend, "check_system", asked)
    monkeypatch.setattr(other_backend, "prepare_system", given)
    start = (positions, np.zeros_like(positions), started_in)
    equilibrate.unrestrained_md(system, start, list(range(8)), settings(cpu_threads=3), 4.0, 1, lambda line: None)
    assert {kind for kind, _edge in seen} == {"asked", "given"}
    # and it is asked on the GPU of the MD (review of 5ba5c8a: what the plugin has to be asked about a System was
    # asked on a GPU OpenMM chose)
    assert set(devices) == {1}
    assert {length for _kind, length in seen} == {round(float(started_in[0][0]), 6)}
    assert set(threads) == {3}
    assert edge(system) == round(float(np.asarray(box)[0][0]), 6)         # the System of the caller is as it was

    # the settings of the YAML give the threads (resources.cpu_threads_per_worker) to every plain MD of a leg
    from cufep.config.schema import Config
    from cufep.workflow import plain_md_settings

    cfg = Config.model_validate({"system": {"protein": "protein.pdb", "ligand": "ligand.sdf"},
                                 "resources": {"cpu_threads_per_worker": 4}})
    assert plain_md_settings(cfg, 4.0, "isotropic", 1).cpu_threads == 4


def test_a_pre_equilibration_can_hold_the_solute_where_it_was_given(monkeypatch):
    """``restraints.selection: interactions`` chooses the restraint from MD that starts from the pose that was
    given, as the method of Ding et al. starts it from the minimised input (the owner's decision of 2026-11-21:
    after 10 ns of free MD two runs of the A2A example had the ligand in two states and chose two restraints).
    The pre-equilibration of such a leg holds the solute through NVT and NPT and ends there; that of a bilayer
    goes on with the solute still held, without the wall of the first two parts. The other selections are as
    they were: free MD after NVT and NPT."""
    from cufep.config.schema import Config
    from cufep.workflow import equil_made_with, pre_equilibration_parts, settings_differences

    def config(**sections):
        return Config.model_validate({"system": {"protein": "protein.pdb", "ligand": "ligand.sdf"}, **sections})

    default, searched = config(), config(restraints={"selection": "auto"})
    assert pre_equilibration_parts(default, "complex", False) == (0.0, True)
    assert pre_equilibration_parts(default, "complex", True) == (10.0, True)
    assert pre_equilibration_parts(default, "solvent", False) == (0.5, False)
    assert pre_equilibration_parts(searched, "complex", False) == (5.0, False)
    assert pre_equilibration_parts(searched, "complex", True) == (10.0, False)
    # the two are different pre-equilibrations, and a file of an earlier version is one of free MD
    held, free = equil_made_with(default, "complex", False, 7), equil_made_with(searched, "complex", False, 7)
    assert settings_differences(free, held) == ["pre_equilibration.md_ns: 5.0 -> not given",
                                                "solute_held: not recorded -> True"]
    assert "solute_held" not in equil_made_with(default, "solvent", False, 7)
    # md_ns is the free MD of the other selections: a change of it is no other pre-equilibration of this one (the
    # fourth pass of Codex: a run with the default selection was refused for it), and it is one of theirs
    other = {"sampling": {"pre_equilibration": {"complex": {"md_ns": 1.0}}}}
    assert settings_differences(held, equil_made_with(config(**other), "complex", False, 7)) == []
    assert settings_differences(held, equil_made_with(config(**other), "complex", True, 7)) == [
        "membrane_equilibration_ns: None -> 10.0"]
    assert settings_differences(free, equil_made_with(config(restraints={"selection": "auto"}, **other), "complex",
                                                      False, 7)) == ["pre_equilibration.md_ns: 5.0 -> 1.0"]

    system, positions, box = lj_particles()
    made = []
    context = equilibrate._context

    def seen(system, backend, settings, dt_fs, device, barostat, restraint_reference, seed, barostat_seed=None,
             wall=True):
        made.append((barostat, restraint_reference is not None, wall))
        return context(system, backend, settings, dt_fs, device, barostat, restraint_reference, seed, barostat_seed,
                       wall)

    monkeypatch.setattr(equilibrate, "_context", seen)
    held_atoms = [0, 1, 2, 3]
    # no MD after the NPT: the result is its end, with the one frame of it
    ends = equilibrate.pre_equilibrate(system, positions, box, list(range(8)),
                                       settings(md_backend="openmm", production_ns=0.0, hold_solute=True,
                                                restrained_atoms=held_atoms), None, lambda line: None)
    assert made == [(False, True, True), (False, True, True), (True, True, True)]  # minimisation, NVT, NPT
    assert ends.simulated_ns == 0.0 and ends.frames.shape == (1, 8, 3) and ends.backend == "openmm"
    assert np.allclose(ends.frames[0], ends.positions[list(range(8))], atol=1e-6) and ends.notes == []
    moved = np.linalg.norm(ends.positions - np.asarray(positions), axis=1)
    assert moved[held_atoms].max() < 0.12 and np.all(np.isfinite(ends.velocities))
    # MD after the NPT with the solute held: its Context has the position restraints and no wall
    made.clear()
    goes_on = equilibrate.pre_equilibrate(system, positions, box, list(range(8)),
                                          settings(md_backend="openmm", hold_solute=True, restrained_atoms=held_atoms),
                                          None, lambda line: None)
    assert made[-1] == (True, True, False) and goes_on.simulated_ns == pytest.approx(0.0004)
    made.clear()
    equilibrate.pre_equilibrate(system, positions, box, list(range(8)),
                                settings(md_backend="openmm", restrained_atoms=held_atoms), None, lambda line: None)
    assert made[-1] == (True, False, False)                                   # the free MD of the other selections



def _raised_in_the_plugin(message: str) -> Exception:
    """An exception as the Python wrapper of the cuPotential plugin raises one for an error of its kernels: a plain
    ``Exception`` from a frame of the plugin's module."""
    scope: dict = {}
    exec(compile(f"def step():\n    raise Exception({message!r})\n",
                 "/opt/conda/envs/cufep/lib/python3.12/site-packages/nv_openmm_plugin/nvplugin.py", "exec"), scope)
    try:
        scope["step"]()
    except Exception as exc:  # noqa: BLE001
        return exc
    raise AssertionError("no exception")


def test_a_fault_after_which_the_process_cannot_use_the_gpu_is_not_repeated_in_that_process(other_backend, monkeypatch):
    """Stage A of issue #34, the owner's decision of 2026-12-15 and the review of b5f706b (P1): a kernel of the plugin
    died (``Exception: Error invoking kernel: CUDA_ERROR_LAUNCH_FAILED (719)``, raised by the step of the plugin's
    integrator). It is an error of the engine, and after it CUDA's process must be terminated and relaunched: the
    repeat at 2 fs in the same process met the same fault again. Here, as in such a process, every run after the
    fault fails: the MD is not repeated in it; NewProcessNeeded says to make it again in a new process at 2 fs.
    Never on stock OpenMM."""
    import openmm as mm

    from cufep.backends.base import needs_a_new_process, raised_by_a_backend

    died = _raised_in_the_plugin("Error invoking kernel: CUDA_ERROR_LAUNCH_FAILED (719)")
    assert type(died) is Exception and raised_by_a_backend(died) and raised_by_a_backend(mm.OpenMMException("x"))
    assert not raised_by_a_backend(Exception("Error invoking kernel")) and not raised_by_a_backend(OSError("disk"))
    assert not raised_by_a_backend(ValueError("a mistake of cuFEP"))
    assert needs_a_new_process(died) and not needs_a_new_process(equilibrate.EquilibrationError("energy is NaN"))
    system, positions, box = lj_particles()
    ran_on: list[tuple[str, float]] = []
    process = {"broken": False}

    def production(system, backend, start, frame_atoms, settings, dt_fs, *args, **kwargs):
        ran_on.append((backend.name, dt_fs))
        process["broken"] = True              # from here on every CUDA call of this process fails
        raise _raised_in_the_plugin("Error invoking kernel: CUDA_ERROR_LAUNCH_FAILED (719)")

    monkeypatch.setattr(equilibrate, "_production", production)
    lines = []
    with pytest.raises(equilibrate.NewProcessNeeded, match="made again in a new process at 2 fs") as caught:
        equilibrate.pre_equilibrate(system, positions, box, list(range(8)), settings(), None, lines.append)
    assert ran_on == [("cupotential", 4.0)] and caught.value.timestep_fs == 2.0
    assert needs_a_new_process(caught.value) and "CUDA_ERROR_LAUNCH_FAILED" in lines[0]
    # an exception that is neither of the engine nor of the MD is raised as it is

    def mistaken(system, backend, *args, **kwargs):
        raise KeyError("a mistake of cuFEP")

    monkeypatch.setattr(equilibrate, "_production", mistaken)
    with pytest.raises(KeyError, match="a mistake of cuFEP"):
        equilibrate.pre_equilibrate(system, positions, box, list(range(8)), settings(), None, lines.append)


def test_a_pre_equilibration_begins_at_2_fs_in_a_new_process_only_where_its_record_is_of_the_same_md(tmp_path,
                                                                                                    monkeypatch):
    """Reviews of b5f706b (P1) and 8309f92 (P2): a pre-equilibration whose process met an error after which it could
    not use the GPU again records, beside its file, the time step it is made at in the new process (2 fs). The record
    holds for the same MD alone (its settings and seed, the time step it began with): it changed the time step of
    an MD of other settings (made at 1 fs after a record of 1 fs with seed 12, where 4 fs and seed 13 were asked).
    It goes once the MD is made, and the file says how it was made."""
    import json

    from cufep.workflow import fatal_gpu_error_record

    began: list[tuple[float, int]] = []

    def pre_equilibrate(system, positions, box, frame_atoms, settings, device, log, on_lowered=None):
        began.append((settings.timestep_fs, settings.seed))
        if len(began) == 1:
            raise equilibrate.NewProcessNeeded("pre-equilibration at 4 fs failed with an error after which this "
                                               "process cannot use the GPU again (CUDA_ERROR_LAUNCH_FAILED)", 2.0)
        return made(positions, box, settings)

    monkeypatch.setattr(equilibrate, "pre_equilibrate", pre_equilibrate)
    equil = tmp_path / "equil.npz"
    record = fatal_gpu_error_record(equil)
    run = pre_equilibration_of_eight_atoms(equil)

    with pytest.raises(equilibrate.NewProcessNeeded):
        run(12)
    assert json.loads(record.read_text())["timestep_fs"] == 2.0
    run(13)                                        # another seed: another MD, made at the time step asked
    assert began[-1][0] == 4.0 and record.exists()
    run(12)                                        # the same MD again, in a new process: at 2 fs
    assert began[-1][0] == 2.0 and not record.exists()
    with np.load(equil) as data:
        assert float(data["timestep_fs"]) == 2.0
        assert "made at 2 fs in a new process" in json.loads(str(data["notes"]))[0]


def made(positions, box, settings):
    """The result of a plain MD of eight atoms at the time step of ``settings``."""
    return equilibrate.EquilibrationResult(
        positions=np.asarray(positions), velocities=np.zeros((8, 3)), box=np.asarray(box),
        frames=np.zeros((4, 8, 3)), frame_boxes=np.repeat(np.asarray(box)[None], 4, axis=0),
        frame_atoms=list(range(8)), timestep_fs=settings.timestep_fs, notes=[], pocket_waters=np.array([]),
        area_nm2=np.array([]))


def pre_equilibration_of_eight_atoms(equil):
    """``run(seed)``: the pre-equilibration of the solvent leg of eight atoms (:func:`run_pre_equilibration`) into
    ``equil``."""
    import openmm.app as app

    from cufep.config.schema import Config
    from cufep.workflow import run_pre_equilibration

    system, positions, box = lj_particles()
    topology = app.Topology()
    chain = topology.addChain()
    for _ in range(8):
        topology.addAtom("C", app.element.carbon, topology.addResidue("LIG", chain))
    prep = {"topology": topology, "positions": np.asarray(positions), "box": np.asarray(box),
            "solute": list(range(8)), "ligand": list(range(8))}
    cfg = Config.model_validate({"system": {"protein": "protein.pdb", "ligand": "ligand.sdf"},
                                 "backend": {"platform": "Reference"}})

    def run(seed):
        run_pre_equilibration(cfg, "solvent", prep, system, "isotropic", {}, seed, equil, None, lambda line: None)

    return run


def test_a_pre_equilibration_keeps_its_lowered_time_step_as_it_is_lowered(tmp_path, monkeypatch):
    """Review of 2f195c1 (P2, the same rule as the MD for the restraint): the time step lowered to 2 fs after an
    unstable run at 4 fs was recorded only where the process then raised NewProcessNeeded; a process that ended
    otherwise during the MD at 2 fs left no record, and the new process began at 4 fs again. It is kept as it is
    lowered, and it goes once the MD is made."""
    import json

    from cufep.workflow import fatal_gpu_error_record

    began: list[float] = []

    def pre_equilibrate(system, positions, box, frame_atoms, settings, device, log, on_lowered=None):
        began.append(settings.timestep_fs)
        if len(began) == 1:                      # unstable at 4 fs, lowered; the process ends during the MD at 2 fs
            on_lowered(2.0, "EquilibrationError: energy became non-finite")
            raise SystemExit(143)
        return made(positions, box, settings)

    monkeypatch.setattr(equilibrate, "pre_equilibrate", pre_equilibrate)
    equil = tmp_path / "equil.npz"
    record = fatal_gpu_error_record(equil)
    run = pre_equilibration_of_eight_atoms(equil)
    with pytest.raises(SystemExit):
        run(12)
    assert json.loads(record.read_text())["timestep_fs"] == 2.0
    run(12)                                        # the new process
    assert began == [4.0, 2.0] and not record.exists()
    with np.load(equil) as data:
        assert float(data["timestep_fs"]) == 2.0


def test_a_context_the_mps_server_does_not_take_is_made_again_at_the_same_time_step(other_backend, monkeypatch):
    """Review of 502b183 (P1): the first Context of the pre-equilibration was refused by the MPS server (807: it takes
    no new client while it clears a device), before any step; the recovery took it for an unstable run, made the MD
    at 2 fs, and the leg went on at 2 fs. A refusal is made again at the same time step after a while, a limited
    number of times; the last one is raised, and the leg is started again in a new process for it."""
    from cufep.backends.base import starts_the_leg_again
    from cufep.sampling import hrex

    monkeypatch.setattr(hrex, "START_WAIT_S", 0.0)
    monkeypatch.setattr(hrex, "START_ATTEMPTS", 3)
    refused = mm_exception("Error initializing CUDA: CUDA_ERROR_MPS_SERVER_NOT_READY (807)")
    system, positions, box = lj_particles()
    run = equilibrate._production
    asked: list[float] = []
    refusals = {"left": 1}

    def production(system, backend, start, frame_atoms, settings, dt_fs, *args, **kwargs):
        asked.append(dt_fs)
        if refusals["left"] > 0:
            refusals["left"] -= 1
            raise refused
        return run(system, backend, start, frame_atoms, settings, dt_fs, *args, **kwargs)

    monkeypatch.setattr(equilibrate, "_production", production)
    lines = []
    result = equilibrate.pre_equilibrate(system, positions, box, list(range(8)), settings(), None, lines.append)
    assert asked == [4.0, 4.0] and result.timestep_fs == 4.0 and result.notes == []
    assert sum("the MPS server did not take its Context" in line for line in lines) == 1
    refusals["left"], asked[:] = 99, []
    with pytest.raises(equilibrate.EquilibrationError, match="took no Context of it in 3 attempts") as caught:
        equilibrate.pre_equilibrate(system, positions, box, list(range(8)), settings(), None, lines.append)
    assert asked == [4.0, 4.0, 4.0] and starts_the_leg_again(caught.value)       # never at 2 fs


def mm_exception(message: str):
    import openmm as mm

    return mm.OpenMMException(message)


def test_a_time_step_lowered_after_an_unstable_run_stays_lowered_when_the_mps_server_then_refuses(monkeypatch):
    """Review of a0b838d (P2): the MD was unstable at 4 fs and lowered to 2 fs, where the MPS server refused every
    Context; the last refusal was an ordinary error, the record of the lowered step was not written, and every new
    process of the leg began at 4 fs again (4, 2, 2, 2 fs three times). The last refusal says the time step reached
    (2 fs), which a new process begins with."""
    from cufep.backends.base import starts_the_leg_again
    from cufep.sampling import hrex

    monkeypatch.setattr(hrex, "START_WAIT_S", 0.0)
    monkeypatch.setattr(hrex, "START_ATTEMPTS", 3)
    asked: list[float] = []

    def run(dt):
        asked.append(dt)
        if dt > 2.0:
            raise equilibrate.EquilibrationError("energy became non-finite during the pre-equilibration MD")
        raise mm_exception("Error initializing CUDA: CUDA_ERROR_MPS_SERVER_NOT_READY (807)")

    with pytest.raises(equilibrate.NewProcessNeeded, match="took no Context of it in 3 attempts") as caught:
        equilibrate.with_time_step_recovery(run, 4.0, lambda line: None)
    assert asked == [4.0, 2.0, 2.0, 2.0] and caught.value.timestep_fs == 2.0 and starts_the_leg_again(caught.value)


# ---- issue #37 (plan of 2026-12-17, step 5): what stock OpenMM leaves of the CUDA runtime is released ------------

class _Runtime:
    """A stand-in for :class:`cufep.backends.base.CudaRuntime`: four GPUs, the primary contexts active on
    ``active``, a reset that returns ``codes[gpu]`` (0 by default) and ends the context where it returns 0."""

    def __init__(self, active, codes=None):
        self.held, self.codes, self.resets = set(active), dict(codes or {}), []

    def devices(self):
        return [0, 1, 2, 3]

    def active(self, gpu):
        return gpu in self.held

    def reset(self, gpu):
        self.resets.append(gpu)
        code = self.codes.get(gpu, 0)
        if code == 0:
            self.held.discard(gpu)
        return code


def test_a_context_of_the_cuda_runtime_the_process_no_longer_uses_is_released_and_one_in_use_is_kept(monkeypatch):
    """Issue #37: stock OpenMM leaves the primary context of the CUDA runtime on GPU 0 when a process destroys its
    first Context (spikes/m71_context_on_gpu_zero.py), and the process of every leg kept it through its production;
    after a fatal GPU error on GPU 0 the MPS server took no new client there until such processes ended (4q: 61 refused
    starts). It is reset where the process has no Context alive; it is kept, and that is told, while one is alive
    or CuPy is loaded; a reset that fails is told and not counted."""
    import sys
    import types

    import openmm as mm

    from cufep.backends import base, get_backend
    from cufep.backends.base import release_runtime_contexts

    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    # a process of a job of the scheduler, the one kind of process where anything is reset
    monkeypatch.setattr(base, "_OWNED", True)
    monkeypatch.setattr(base, "_HELD_BEFORE", frozenset())
    lines: list[str] = []
    assert release_runtime_contexts(lines.append, _Runtime([])) == [] and lines == []          # nothing held
    runtime = _Runtime([0])
    assert release_runtime_contexts(lines.append, runtime) == [0] and runtime.resets == [0]
    assert "GPU 0" in lines[-1] and "released" in lines[-1]

    stock = get_backend("openmm", platform="Reference")
    system = mm.System()
    system.addParticle(1.0)
    context = stock.make_context(system, mm.VerletIntegrator(0.001))
    runtime = _Runtime([0])
    assert release_runtime_contexts(lines.append, runtime) == [] and runtime.resets == []
    assert "1 Context(s) of this process are alive" in lines[-1]
    del context
    runtime = _Runtime([0])
    assert release_runtime_contexts(lines.append, runtime) == [0]                            # gone: released

    monkeypatch.setitem(sys.modules, "cupy", types.ModuleType("cupy"))
    runtime = _Runtime([0])
    assert release_runtime_contexts(lines.append, runtime) == [] and "CuPy" in lines[-1]
    monkeypatch.delitem(sys.modules, "cupy")

    runtime = _Runtime([0, 2], codes={2: 999})
    assert release_runtime_contexts(lines.append, runtime) == [0] and runtime.resets == [0, 2]
    assert "returned 999" in lines[-1]


def test_the_pre_equilibration_releases_the_cuda_runtime_after_every_context_it_destroys(monkeypatch):
    """Issue #37: the release is made where the pre-equilibration has destroyed a Context (after the NVT, the NPT and
    the MD), each time with no Context of the process alive, so that it can act."""
    import gc

    from cufep.backends import base

    alive: list[int] = []

    def release(log=None, runtime=None):
        gc.collect()
        alive.append(len(base._LIVE_CONTEXTS))
        return []

    monkeypatch.setattr(equilibrate, "release_runtime_contexts", release)
    system, positions, box = lj_particles()
    equilibrate.pre_equilibrate(system, positions, box, list(range(8)), settings(md_backend="openmm"), None,
                                lambda line: None)
    assert alive == [0, 0, 0, 0]  # after minimisation, NVT, NPT and final MD


def test_only_what_a_process_of_cufep_made_is_released(monkeypatch, tmp_path):
    """The owner's review of 1e5f569: the release reset every primary context of the process, and a process of a
    caller that holds CUDA memory on a GPU and runs a pre-equilibration on the CPU would lose it. Nothing is reset in a
    process cuFEP does not own (here, the test's own: also after a pre-equilibration on the CPU); in a process of a job
    of the scheduler, nothing on a GPU whose primary context was active before its first Context."""
    import sys

    from cufep import scheduler
    from cufep.backends import base
    from cufep.backends.base import release_runtime_contexts

    monkeypatch.delitem(sys.modules, "cupy", raising=False)
    monkeypatch.setattr(base, "_OWNED", False)
    monkeypatch.setattr(base, "_HELD_BEFORE", None)
    callers = _Runtime([1])                      # the caller's memory on GPU 1
    monkeypatch.setattr(base.CudaRuntime, "of_this_process", classmethod(lambda cls: callers))
    system, positions, box = lj_particles()
    equilibrate.pre_equilibrate(system, positions, box, list(range(8)), settings(md_backend="openmm"), None,
                                lambda line: None)
    assert release_runtime_contexts() == [] and callers.resets == [] and callers.held == {1}

    # a process of a job that has made no Context through a backend (one that reuses its pre-equilibration, restraint
    # and windows): nothing is known to be cuFEP's, nothing is reset (the owner's review of 2728474)
    monkeypatch.setattr(base, "_OWNED", True)
    assert base._HELD_BEFORE is None
    assert release_runtime_contexts() == [] and callers.resets == [] and callers.held == {1}
    # a process of a job: GPU 1 was held before its first Context, GPU 0 after (what stock OpenMM leaves)
    import openmm as mm

    from cufep.backends import get_backend

    single = mm.System()
    single.addParticle(1.0)
    context = get_backend("openmm", platform="Reference").make_context(single, mm.VerletIntegrator(0.001))
    assert base._HELD_BEFORE == frozenset({1})
    del context
    callers.held.add(0)
    assert release_runtime_contexts() == [0] and callers.resets == [0] and callers.held == {1}

    # the job processes of the scheduler are the processes that are owned
    import signal
    from types import SimpleNamespace

    import cufep.processes as processes

    monkeypatch.setattr(base, "_OWNED", False)
    monkeypatch.setattr(scheduler.os, "setpgrp", lambda: None)            # (the test's process stays as it is)
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    monkeypatch.setattr(processes, "hold_job_lock", lambda leg_dir: None)
    seen = []
    scheduler._entry(SimpleNamespace(leg_dir=tmp_path), None, None, function=lambda job: seen.append(base._OWNED))
    assert seen == [True]
