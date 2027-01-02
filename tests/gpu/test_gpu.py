"""Checks that need an NVIDIA GPU (and, where marked, the cuPotential plugin).

    spikes/run.sh -m pytest tests/gpu -m gpu -q
"""
import re
from pathlib import Path

import numpy as np
import openmm as mm
import pytest
from conftest import PATH_CHECK_CASES

from cufep.alchemy.factory import make_alchemical_system
from cufep.alchemy.schedule import fixed_schedule
from cufep.backends import get_backend
from cufep.backends.cupotential import CuPotentialBackend
from cufep.engine.protocol import make_state_evaluator
from cufep.envcheck import check_environment
from cufep.sampling.hrex import ReplicaExchangeSampler
from cufep.sampling.states import StateEnergyEvaluator
from cufep.sampling.storage import read_samples
from cufep.sampling.worker import LegSpec

pytestmark = pytest.mark.gpu

HAS_CUDA = "CUDA" in [mm.Platform.getPlatform(i).getName() for i in range(mm.Platform.getNumPlatforms())]
HAS_PLUGIN = CuPotentialBackend.available()[0]
needs_cuda = pytest.mark.skipif(not HAS_CUDA, reason="no CUDA platform")
needs_plugin = pytest.mark.skipif(not (HAS_CUDA and HAS_PLUGIN), reason="cuPotential plugin not available")
#: where an image built with the plugin (WITH_CUPOTENTIAL=1, the default) records the commit of the source it was
#: built from (docker/Dockerfile); an image of stock OpenMM alone has no such file
PLUGIN_COMMIT_FILE = Path("/licenses/cuPotential-COMMIT")
DOCKERFILE = Path(__file__).resolve().parents[2] / "docker" / "Dockerfile"


def test_an_image_built_with_the_plugin_has_the_plugin_of_the_dockerfile_and_it_solves_ccma():
    """Review of 5ba5c8a (P2): every test of the plugin is skipped where the plugin does not load, and
    ``cufep check-env`` says there that cuFEP falls back to stock OpenMM and passes: a GPU verification of the
    default image would pass without its plugin (a wheel that no longer loads after an update of OpenMM, say). In an
    image built with the plugin this test does not skip: the image was built from the commit ``docker/Dockerfile``
    names, the plugin loads on a CUDA platform, and it solves constraints that need CCMA. Only an image that
    records no such commit skips it: one of stock OpenMM alone (``WITH_CUPOTENTIAL=0``)."""
    if not PLUGIN_COMMIT_FILE.exists():
        pytest.skip(f"the image records no commit of the plugin ({PLUGIN_COMMIT_FILE}): stock OpenMM alone "
                    "(WITH_CUPOTENTIAL=0), or an image of an earlier Dockerfile")
    from cufep.backends.cupotential import integrator_solves_ccma

    (wanted,) = re.findall(r"^ARG CUPOTENTIAL_COMMIT=([0-9a-f]{40})$", DOCKERFILE.read_text(), flags=re.MULTILINE)
    assert PLUGIN_COMMIT_FILE.read_text().strip() == wanted
    assert HAS_CUDA
    loaded, why = CuPotentialBackend.available()
    assert loaded, why
    assert integrator_solves_ccma(device_index=0) is True


@pytest.fixture
def stock_md_steps(monkeypatch):
    """Count propagation, allowing stock Contexts used only for minimisation or static comparisons."""
    steps = []
    advance = mm.LangevinMiddleIntegrator.step

    def step(self, count):
        steps.append(count)
        return advance(self, count)

    monkeypatch.setattr(mm.LangevinMiddleIntegrator, "step", step)
    return steps


@needs_cuda
def test_check_environment_passes(stock_md_steps, monkeypatch):
    import openmm.unit as u

    # Both forces must be evaluated on the same thermal configuration. Forces
    # at the minimum can be too small for a relative comparison.
    configurations = []
    get_state = mm.Context.getState

    def record_forces(self, *args, **kwargs):
        state = get_state(self, *args, **kwargs)
        if kwargs.get("getForces"):
            pos = get_state(self, getPositions=True).getPositions(asNumpy=True)
            configurations.append((self.getStepCount(), pos.value_in_unit(u.nanometer)))
        return state

    monkeypatch.setattr(mm.Context, "getState", record_forces)
    lines = []
    assert check_environment(0, lines.append)
    assert any("stock OpenMM on GPU 0: OK" in line for line in lines)
    if HAS_PLUGIN:
        assert sum(stock_md_steps) == 0
        assert sorted(step for step, _ in configurations) == [0, 1000]
        np.testing.assert_allclose(configurations[0][1], configurations[1][1], atol=1e-6)


#: How far a backend may lie from stock OpenMM in double precision with an Ewald tolerance of 1e-6, at the
#: tolerance a leg runs with (5e-4): the differences between the windows, in kT. Measured on 31
#: configurations of ``rest2_leg`` with each water (spikes/m31_water_models_on_the_backends.py, 2026-11-24):
#: the plugin at most 0.022 (TIP3P) and 0.044 (OPC), stock OpenMM at most 0.118 and 0.156; the levels are
#: about twice the largest. The plugin against stock, which these tests held to 0.1 kT on one configuration
#: each, is the two errors together, mostly that of stock PME: it reached 0.126 and 0.152, above 0.1 on 1
#: and 5 of the 31 configurations (0.114 on the configuration of ``rest2_leg`` with OPC)
EWALD_LEVEL_KT = {"cupotential": 0.1, "openmm": 0.3}
#: the same for the plugin's potential energy and its forces on the atoms (virtual sites left out), relative.
#: Between windows everything that does not depend on lambda cancels: the energy among the waters, and the
#: forces a virtual site hands on to its atoms (review of 29fb9df)
PLUGIN_ENERGY_LEVEL = 1e-4
PLUGIN_FORCE_LEVEL = 1e-3


def assert_backends_give_the_energies_of_a_tight_ewald_sum(alch_system, states, pos, box, pressure=None):
    """Each backend gives the differences between the windows that a tight Ewald sum gives, so the two
    agree and neither is held to the error of the other's PME; the plugin also its potential energy and
    its forces, in the configuration as it is loaded."""
    import openmm.unit as u

    tight = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(alch_system))
    for force in tight.getForces():
        if isinstance(force, mm.NonbondedForce):
            force.setEwaldErrorTolerance(1e-6)
    atoms = [i for i in range(alch_system.getNumParticles()) if not alch_system.isVirtualSite(i)]
    rows, energy, forces = {}, {}, {}
    for name, backend, system in (("reference", get_backend("openmm", precision="double"), tight),
                                  ("openmm", get_backend("openmm"), alch_system),
                                  ("cupotential", get_backend("cupotential"), alch_system)):
        ctx = backend.make_context(backend.prepare_system(system),
                                   backend.make_integrator(300 * u.kelvin, 1 / u.picosecond, 4 * u.femtoseconds), 0)
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        ctx.setPositions(pos)
        state = ctx.getState(getEnergy=True, getForces=True)
        energy[name] = state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        forces[name] = state.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)[atoms]
        rows[name] = make_state_evaluator(ctx, states, 300.0, pressure).reduced_potentials()[0]
        del ctx
    reference = rows["reference"] - rows["reference"][0]
    measured = {}
    for name, level in EWALD_LEVEL_KT.items():
        error = (rows[name] - rows[name][0]) - reference
        measured[name] = float(np.max(np.abs(error)))
        assert measured[name] < level, (name, error)                     # kT
    measured["energy"] = abs(energy["cupotential"] - energy["reference"]) / abs(energy["reference"])
    measured["forces"] = float(np.linalg.norm(forces["cupotential"] - forces["reference"])
                               / np.linalg.norm(forces["reference"]))
    assert measured["energy"] < PLUGIN_ENERGY_LEVEL, measured
    assert measured["forces"] < PLUGIN_FORCE_LEVEL, measured


@pytest.fixture(scope="module")
def big_water_leg():
    """A 3.2 nm water box (large enough for the plugin) with one water as the ligand."""
    import openmm.app as app
    import openmm.unit as u

    ff = app.ForceField("amber14/tip3p.xml")
    mod = app.Modeller(app.Topology(), [])
    mod.addSolvent(ff, boxSize=mm.Vec3(3.2, 3.2, 3.2) * u.nanometer)
    system = ff.createSystem(mod.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                             constraints=app.HBonds, rigidWater=True, ewaldErrorTolerance=5e-4)
    # the configuration the backends are compared on is made on the CPU platform with one thread and fixed
    # seeds, so that it is the same in every run: MD on a GPU is not reproducible to the bit, and with a
    # configuration that changed from run to run this comparison failed once in four runs at 1.08e-4 (review
    # of PR 1 on tests whose input is random). The CPU platform with several threads sums forces in an order
    # that varies, and two runs with 4 threads differed by 0.385 nm RMS after 2000 steps (review of PR 1)
    stock = get_backend("openmm", platform="CPU")
    integ = stock.make_integrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds, seed=1)
    ctx = mm.Context(stock.prepare_system(system), integ, mm.Platform.getPlatformByName("CPU"),
                     {"Threads": "1", "DeterministicForces": "true"})
    ctx.setPositions(mod.positions)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 300)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 1)
    integ.step(2000)
    st = ctx.getState(getPositions=True)
    pos = np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer))
    box = np.asarray(st.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
    del ctx
    ligand = [a.index for a in list(mod.topology.residues())[20].atoms()]
    alch = make_alchemical_system(system, ligand)
    schedule = fixed_schedule(["discharge", "vanish"], {"discharge": 3, "vanish": 4})
    return alch, schedule, pos, box, ligand


@needs_plugin
def test_backends_agree_at_every_state(big_water_leg):
    alch, schedule, pos, box, _ = big_water_leg
    assert_backends_give_the_energies_of_a_tight_ewald_sum(alch.system, schedule.states, pos, box, pressure=1.0)


@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_state_energies_are_right_straight_after_loading_a_configuration(big_water_leg, backend):
    """Energies evaluated without dynamics after setPositions must equal those after the dynamics.

    OpenMM rebuilds the neighbour list of an interaction-group CustomNonbondedForce (the
    soft-core force) only in a computation that also runs the standard nonbonded kernel. If
    the soft-core force group is evaluated on its own after the positions were replaced, the
    list is stale and the energies are wrong by several kT (docs/M0_REPORT.md).
    """
    import openmm.unit as u

    from cufep.sampling.states import set_state

    alch, schedule, pos, box, _ = big_water_leg
    be = get_backend(backend)
    integ = be.make_integrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds, seed=3)
    ctx = be.make_context(be.prepare_system(alch.system), integ, 0)
    ev = StateEnergyEvaluator(ctx, schedule.states, 300.0, None)
    k = next(i for i, s in enumerate(schedule.states) if s.lambda_electrostatics == 0.0 and s.lambda_sterics == 1.0)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx.setPositions(pos)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
    set_state(ctx, schedule.states[k])
    integ.step(500)
    st = ctx.getState(getPositions=True)
    early_pos, early_box = st.getPositions(asNumpy=True), st.getPeriodicBoxVectors()
    after_md = ev.reduced_potentials(restore=schedule.states[k])[0]
    integ.step(10000)                                  # 20 ps: the ligand's neighbours have changed
    ctx.setPeriodicBoxVectors(*early_box)
    ctx.setPositions(early_pos)
    loaded = ev.reduced_potentials()[0]
    # states unfavourable by 60 kT or more have no weight; favourable ones are compared however low (review of PR 1)
    usable = (after_md - after_md[k]) < 60.0
    error = ((loaded - loaded[k]) - (after_md - after_md[k]))[usable]
    assert np.max(np.abs(error)) < 0.01, error         # kT


@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_state_energies_follow_pairs_that_cross_the_cutoff_of_the_soft_core(big_water_leg, backend):
    """Issue #34, 1.3: the pairs of the soft-core force that are listed at a first evaluation are not those of a
    second one. After the first evaluation the neighbour of the ligand with the largest Lennard-Jones energy
    and a water beyond the cutoff change places, without dynamics: the configuration is the same one with other
    atom numbers, so the energies of all states are what they were, and they are those of the Context set to
    each state. With the pairs of the first evaluation the ligand would lack that neighbour (0.5 kT or more)."""
    import openmm.unit as u
    from conftest import waters_swapped_across_the_cutoff

    from cufep.sampling.states import set_state

    alch, schedule, pos, box, ligand = big_water_leg
    be = get_backend(backend)
    integ = be.make_integrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds, seed=3)
    ctx = be.make_context(be.prepare_system(alch.system), integ, 0)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx.setPositions(pos)
    ev = StateEnergyEvaluator(ctx, schedule.states, 300.0, None)
    before = ev.reduced_potentials()[0]                 # the pairs of this configuration are listed
    kt = 8.31446261815324e-3 * 300.0
    swapped, pair_energy = waters_swapped_across_the_cutoff(alch.system, pos, box, ligand, cutoff_nm=0.9)
    assert abs(pair_energy) / kt > 0.5
    ctx.setPositions(swapped)
    after = ev.reduced_potentials()[0]
    direct = []
    for state in schedule.states:
        set_state(ctx, state)
        direct.append(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) / kt)
    direct = np.array(direct)
    # between the states, as everywhere in this file (single-precision energies of a 3,300-atom box)
    assert np.max(np.abs((after - after[0]) - (direct - direct[0]))) < 0.02           # kT
    assert np.max(np.abs((after - after[0]) - (before - before[0]))) < 0.02


@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_replica_exchange_with_worker_processes(tmp_path, big_water_leg, backend):
    alch, schedule, pos, box, ligand = big_water_leg
    n_gpus = mm.Platform.getPlatformByName("CUDA").getPropertyDefaultValue("DeviceIndex")
    devices = [0, 1] if _gpu_count() >= 2 else [0]
    spec = LegSpec(name="gpu-test", system_xml=mm.XmlSerializer.serialize(alch.system),
                   states=[s.to_dict() for s in schedule.states], n_atoms=alch.system.getNumParticles(),
                   backend=backend, temperature_K=300.0, pressure_bar=1.0, barostat="isotropic", timestep_fs=4.0,
                   steps_per_iteration=50, seed=3, frame_atoms=list(ligand))
    with ReplicaExchangeSampler(spec, tmp_path / "hrex", devices=devices, log=lambda m: None) as s:
        s.initialize(pos, box)
        s.run(8, record_stride=2, checkpoint_stride=4)
        assert s.iteration == 8
    with ReplicaExchangeSampler(spec, tmp_path / "hrex", devices=devices, log=lambda m: None) as s:
        assert s.restore() and s.iteration == 8
        s.run(4)
    data = read_samples(tmp_path / "hrex")
    k = len(schedule.states)
    assert data["u"].shape == (12, k, k)
    own = data["u"][np.arange(12)[:, None], np.arange(k), data["states"]]
    assert np.all(np.isfinite(own))
    assert all(sorted(row.tolist()) == list(range(k)) for row in data["states"])
    _ = n_gpus


def _gpu_count() -> int:
    from cufep.scheduler import detect_gpus
    return len(detect_gpus(max_utilization=101))


@needs_cuda
def test_workers_can_be_added_and_removed_between_iterations(tmp_path, big_water_leg):
    """The scheduler hands GPUs to a running job and takes them back; no data may be lost."""
    alch, schedule, pos, box, ligand = big_water_leg
    spec = LegSpec(name="elastic", system_xml=mm.XmlSerializer.serialize(alch.system),
                   states=[s.to_dict() for s in schedule.states], n_atoms=alch.system.getNumParticles(),
                   backend="openmm", temperature_K=300.0, pressure_bar=1.0, barostat="isotropic", timestep_fs=4.0,
                   steps_per_iteration=50, seed=3)
    k = len(schedule.states)
    with ReplicaExchangeSampler(spec, tmp_path / "hrex", devices=[0], log=lambda m: None) as s:
        s.initialize(pos, box)
        s.run(2, checkpoint_stride=0)
        assert len(s.workers) == 1 and not s.set_devices([0])            # nothing to change
        assert s.set_devices([0, 0, 0]) and len(s.workers) == 3          # three workers share GPU 0
        s.run(2, checkpoint_stride=0)
        assert s.set_devices([0]) and len(s.workers) == 1
        s.run(2, checkpoint_stride=0)
        assert s.set_devices([0] * 50) and len(s.workers) == k           # never more workers than replicas
        s.run(2, checkpoint_stride=0)
        assert s.iteration == 8 and s.restarts == 0
        assert [it for it, _ in s.device_history] == [0, 2, 4, 6]
        assert 0.0 < s.busy_seconds <= s.worker_seconds_available * 1.05
    data = read_samples(tmp_path / "hrex")
    assert data["u"].shape == (8, k, k)
    assert all(sorted(row.tolist()) == list(range(k)) for row in data["states"])
    assert np.all(np.isfinite(data["u"][np.arange(8)[:, None], np.arange(k), data["states"]]))


@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_killed_worker_is_restarted_and_the_iteration_repeated(tmp_path, big_water_leg, backend):
    """Kill one worker between iterations: the next iteration must still complete for all replicas."""
    alch, schedule, pos, box, ligand = big_water_leg
    devices = [0, 1] if _gpu_count() >= 2 else [0, 0]
    spec = LegSpec(name="kill-test", system_xml=mm.XmlSerializer.serialize(alch.system),
                   states=[s.to_dict() for s in schedule.states], n_atoms=alch.system.getNumParticles(),
                   backend=backend, temperature_K=300.0, pressure_bar=1.0, barostat="isotropic", timestep_fs=4.0,
                   steps_per_iteration=50, seed=3)
    messages = []
    with ReplicaExchangeSampler(spec, tmp_path / "hrex", devices=devices, log=messages.append) as s:
        s.initialize(pos, box)
        s.run(3, checkpoint_stride=0)
        before = s.arrays.pos[s.cur].copy()
        s.workers[1].proc.kill()
        s.workers[1].proc.join(10)
        s.run(3, checkpoint_stride=0)
        assert s.iteration == 6 and s.restarts == 1
        assert np.all(np.isfinite(s.arrays.pos[s.cur])) and not np.allclose(before, s.arrays.pos[s.cur])
    data = read_samples(tmp_path / "hrex")
    k = len(schedule.states)
    assert data["u"].shape == (6, k, k)
    own = data["u"][np.arange(6)[:, None], np.arange(k), data["states"]]
    assert np.all(np.isfinite(own))
    assert any("restarted" in m for m in messages)


@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_precalculation_windows_run_in_a_pool_of_workers(big_water_leg, backend):
    """Adaptive lambda scheduling with the windows of an iteration running in worker processes."""
    import openmm.unit as u

    from cufep.alchemy.schedule import AlsSettings, adaptive_schedule
    from cufep.sampling.hrex import WindowPool
    from cufep.sampling.states import AlchemicalState

    alch, schedule, pos, box, _ = big_water_leg
    be = get_backend(backend)
    system = be.prepare_system(alch.system)
    system.addForce(be.make_isotropic_barostat(1.0 * u.bar, 300 * u.kelvin, 25, seed=2))
    integ = be.make_integrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds, seed=4)
    ctx = be.make_context(system, integ, 0)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx.setPositions(pos)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 6)
    spec = LegSpec(name="pool", system_xml=mm.XmlSerializer.serialize(alch.system),
                   states=[s.to_dict() for s in schedule.states[:2]], n_atoms=alch.system.getNumParticles(),
                   backend=backend, temperature_K=300.0, pressure_bar=1.0, barostat="isotropic", timestep_fs=2.0,
                   steps_per_iteration=50, seed=9)
    settings = AlsSettings(candidates=21, initial_windows={"discharge": 3, "vanish": 4}, window_ps=1.0,
                           equilibration_ps=0.2, sample_interval_ps=0.05, walk_ps=0.2, max_windows=10)
    messages = []
    with WindowPool(spec, [0, 0, 0], log=messages.append) as pool:
        result, configs = adaptive_schedule(ctx, integ, ["discharge", "vanish"], 300.0, 2.0, settings,
                                            messages.append, pool=pool)
    assert result.provenance["windows_run_concurrently"] is True
    assert result.states[0] == AlchemicalState(1.0, 1.0, 1.0) and result.states[-1] == AlchemicalState(1.0, 0.0, 0.0)
    assert 6 <= len(result.states) <= 10 and len(configs) == len(result.states)
    assert all(np.all(np.isfinite(c[0])) for c in configs)
    last = {rec["stage"]: rec for rec in result.provenance["iterations"]}
    assert set(last) == {"discharge", "vanish"}
    assert all(rec["status"] in ("converged", "saturated", "max_windows") for rec in last.values())


# ------------------------------------------------------------------------------------- REST2
@pytest.fixture(scope="module", params=["amber14/tip3p.xml", "amber14/opc.xml"], ids=["tip3p", "opc"])
def rest2_leg(request):
    """Two dipeptides in a 3.2 nm water box; one is the ligand, part of the other is hot too.

    In 3-site water and in OPC, whose fourth site is a virtual site: the states, the two backends and
    the replica exchange below are held to the same numbers with both.
    """
    from conftest import build_dipeptides_in_water

    system, top, pos, box, ligand, other = build_dipeptides_in_water(box_nm=3.2, water=request.param)
    if request.param == "amber14/opc.xml":
        assert any(system.isVirtualSite(i) for i in range(system.getNumParticles()))
    alch = make_alchemical_system(system, ligand, rest2=True, rest2_atoms=other[:12])
    schedule = fixed_schedule(["discharge", "vanish"], {"discharge": 3, "vanish": 4}, rest2_scale=3.0)
    return alch, schedule, pos, box, ligand


@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_rest2_state_energies_match_setting_each_state(rest2_leg, backend):
    """The polynomial evaluation of all REST2 state energies equals switching the Context to each state."""
    import openmm.unit as u

    from cufep.sampling.states import set_state

    alch, schedule, pos, box, _ = rest2_leg
    assert max(s.rest2_scale for s in schedule.states) == 3.0
    be = get_backend(backend)
    integ = be.make_integrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds, seed=3)
    ctx = be.make_context(be.prepare_system(alch.system), integ, 0)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx.setPositions(pos)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
    k = len(schedule.states) // 2
    set_state(ctx, schedule.states[k])
    integ.step(250)                                    # dynamics in a scaled state
    red = StateEnergyEvaluator(ctx, schedule.states, 300.0, None).reduced_potentials(restore=schedule.states[k])[0]
    kt = 8.31446261815324e-3 * 300.0
    direct = []
    for state in schedule.states:
        set_state(ctx, state)
        direct.append(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) / kt)
    direct = np.array(direct)
    error = (red - red[0]) - (direct - direct[0])
    assert np.max(np.abs(error)) < 0.02, error         # kT, single-precision energies of a 3,300-atom box


@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_md_with_the_barostat_leaves_every_virtual_site_in_its_place_and_the_water_rigid(rest2_leg, backend):
    """Review of 29fb9df: the plugin has an integrator and a barostat of its own, and no test held what they
    do to a virtual site. After NPT MD on each backend the box has changed, every constraint has its length
    and every virtual site is where the System puts it (``computeVirtualSites`` moves none). In the
    configurations a leg stored after its MD on the plugin with OPC these are 5e-8 nm and 5e-10 nm."""
    import openmm.unit as u

    alch, _schedule, pos, box, _ = rest2_leg
    be = get_backend(backend)
    system = be.prepare_system(alch.system)
    system.addForce(be.make_isotropic_barostat(1.0 * u.bar, 300 * u.kelvin, 5, seed=3))
    integ = be.make_integrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds, seed=3)
    ctx = be.make_context(system, integ, 0)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx.setPositions(pos)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
    integ.step(1000)                                   # 200 attempts to change the volume
    state = ctx.getState(getPositions=True)
    assert abs(state.getPeriodicBoxVolume().value_in_unit(u.nanometer ** 3) - np.linalg.det(box)) > 1e-3
    x = np.asarray(state.getPositions(asNumpy=True).value_in_unit(u.nanometer))
    constraints = [system.getConstraintParameters(k) for k in range(system.getNumConstraints())]
    i, j = np.array([c[0] for c in constraints]), np.array([c[1] for c in constraints])
    length = np.array([c[2].value_in_unit(u.nanometer) for c in constraints])
    assert np.abs(np.linalg.norm(x[i] - x[j], axis=1) - length).max() < 1e-6          # nm
    ctx.computeVirtualSites()
    moved = np.asarray(ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)) - x
    assert np.abs(moved).max() < 1e-6                                                # nm


@needs_plugin
def test_rest2_backends_agree(rest2_leg):
    """With REST2, in 3-site water and in OPC, whose fourth site is a virtual site."""
    alch, schedule, pos, box, _ = rest2_leg
    assert_backends_give_the_energies_of_a_tight_ewald_sum(alch.system, schedule.states, pos, box, pressure=1.0)


# ------------------------------------------------------------------------------------- paths of a leg
@pytest.fixture(scope="module")
def path_leg():
    """Two dipeptides in a 3.2 nm water box on a staged path with softened torsions and REST2: one peptide is
    the ligand, restrained to the other with the restraint in parts, the torsions about its N-CA and CA-C
    bonds softened. Windows in both stages, where the dihedral part is on alone and where both parts are."""
    from conftest import build_dipeptides_in_water

    from cufep.alchemy.paths import LegPath
    from cufep.alchemy.restraints import BoreschRestraint
    from cufep.alchemy.schedule import schedule_from_windows

    system, top, pos, box, ligand, other = build_dipeptides_in_water(box_nm=3.2)
    names = {(a.residue.chain.index, a.residue.name, a.name): a.index for a in top.atoms()}
    host = tuple(names[0, "ALA", n] for n in ("CA", "N", "C"))
    guest = tuple(names[1, "ALA", n] for n in ("CA", "N", "C"))
    here = BoreschRestraint(host, guest, 0, 0, 0, 0, 0, 0).values(pos)
    restraint = BoreschRestraint(host, guest, *(float(v) + 0.05 for v in here))
    axes = [(names[1, "ALA", "N"], names[1, "ALA", "CA"]), (names[1, "ALA", "CA"], names[1, "ALA", "C"])]
    alch = make_alchemical_system(system, ligand, rest2=True, rest2_atoms=other[:12], softened_axes=axes)
    alch.system.addForce(restraint.create_force(parts=True))
    path = LegPath("complex", "staged", "rotatable")
    windows = {"discharge": [0.0, 0.5, 1.0], "vanish": [0.0, 0.2, 0.5, 0.8, 1.0]}
    schedule = schedule_from_windows(list(path.stages), windows, windows, rest2_scale=2.0, path=path)
    assert alch.softened_torsions > 0 and len(schedule.states) == 7
    assert schedule.states[3].lambda_restraint_dihedrals is not None and 0.0 < schedule.states[5].lambda_restraints < 1
    return alch, schedule, pos, box, ligand, restraint


@pytest.fixture(scope="module")
def group_leg():
    """The same two dipeptides on a synchronous path with REST2: the ligand is restrained to the other peptide
    by the restraint between the centres of groups of atoms (``restraints.type: lddm``), which comes on with
    the progress of the leg."""
    from conftest import build_dipeptides_in_water

    from cufep.alchemy.lddm import GroupRestraint
    from cufep.alchemy.paths import LegPath
    from cufep.alchemy.schedule import schedule_from_windows

    system, top, pos, box, ligand, other = build_dipeptides_in_water(box_nm=3.2)
    atoms = list(top.atoms())

    def groups(molecule):
        heavy = [i for i in molecule if atoms[i].element.symbol != "H"]
        third = max(1, len(heavy) // 3)
        return tuple(heavy), tuple(heavy[:third]), tuple(heavy[-third:])

    host, guest = groups(other), groups(ligand)
    here = GroupRestraint(host, guest, 0, 0, 0, 0, 0, 0).values(pos)
    restraint = GroupRestraint(host, guest, *(float(v) + 0.05 for v in here))
    path = LegPath("complex", "synchronous")
    alch = make_alchemical_system(system, ligand, rest2=True, rest2_atoms=other[:12])
    alch.system.addForce(restraint.create_force(parts=path.restraint_in_parts))
    windows = {"discharge": [0.0, 0.5, 1.0], "vanish": [0.0, 0.2, 0.5, 0.8, 1.0]}
    schedule = schedule_from_windows(list(path.stages), windows, windows, rest2_scale=2.0, path=path)
    assert len(schedule.states) == 7 and 0.0 < schedule.states[3].lambda_restraints < 1.0
    return alch, schedule, pos, box, ligand, restraint


@needs_cuda
@pytest.mark.parametrize("leg", ["path_leg", "group_leg"])
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_path_state_energies_match_setting_each_state(request, leg, backend):
    """The restraint in parts and the softened torsions, with REST2 (``path_leg``), and the restraint
    between the centres of groups that comes on with the progress of the leg (``group_leg``): the evaluation of
    all state energies equals switching the Context to each state, after dynamics in a window where the
    restraint is partly on; and a ligand moved by a cell vector has the same energies. On the second leg the
    restraint of the Context is also the one the positions give (the force on the GPU against numpy), and the
    one of the six coordinates a worker records of the configuration."""
    import openmm.unit as u

    from cufep.sampling.states import set_state

    alch, schedule, pos, box, ligand, restraint = request.getfixturevalue(leg)
    be = get_backend(backend)
    integ = be.make_integrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds, seed=3)
    ctx = be.make_context(be.prepare_system(alch.system), integ, 0)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx.setPositions(pos)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
    set_state(ctx, schedule.states[3])
    integ.step(250)
    kt = 8.31446261815324e-3 * 300.0

    def energies():
        red = StateEnergyEvaluator(ctx, schedule.states, 300.0, None).reduced_potentials(restore=schedule.states[3])[0]
        direct = []
        for state in schedule.states:
            set_state(ctx, state)
            direct.append(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) / kt)
        return red, np.array(direct)

    red, direct = energies()
    assert np.all(np.isfinite(red))
    error = (red - red[0]) - (direct - direct[0])
    assert np.max(np.abs(error)) < 0.02, error         # kT, single-precision energies of a 3,300-atom box
    if leg == "group_leg":
        from cufep.alchemy.factory import RESTRAINT_GROUP
        from cufep.alchemy.lddm import energy_in_cell

        set_state(ctx, schedule.states[-1])            # the decoupled end: the whole restraint
        state = ctx.getState(getEnergy=True, getPositions=True, groups={RESTRAINT_GROUP})
        now = np.asarray(state.getPositions(asNumpy=True).value_in_unit(u.nanometer))
        cell = np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
        on_gpu = state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        assert on_gpu > 0.1 and on_gpu == pytest.approx(energy_in_cell(restraint, now, cell), rel=1e-4, abs=5e-3)
        # ... and the six coordinates a worker records of this configuration are those the force acts on: the
        # energy of their differences from the centres of the springs is the one of the Context
        from cufep.alchemy.lddm import coordinates_in_cell
        from cufep.analysis.restraint_drift import differences

        springs = np.array(restraint.between_points().parameters())
        from_the_centres = differences(coordinates_in_cell(restraint, now, cell), springs[1::2])
        assert on_gpu == pytest.approx(float(0.5 * np.sum(springs[0::2] * from_the_centres ** 2)), rel=1e-4, abs=5e-3)
        set_state(ctx, schedule.states[3])
    # the ligand one cell further: the restraint is between the nearest images, the torsions are inside the molecule
    moved = np.asarray(ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer))
    moved[ligand] += box[0]
    ctx.setPositions(moved)
    red_moved, direct_moved = energies()
    assert np.max(np.abs((red_moved - red_moved[0]) - (red - red[0]))) < 0.02
    assert np.max(np.abs((direct_moved - direct_moved[0]) - (direct - direct[0]))) < 0.02


@needs_plugin
def test_path_backends_agree(path_leg):
    """The states of a staged path with softened torsions on both backends against a tight Ewald sum."""
    alch, schedule, pos, box, _ligand, _restraint = path_leg
    assert_backends_give_the_energies_of_a_tight_ewald_sum(alch.system, schedule.states, pos, box, pressure=1.0)


@pytest.fixture(scope="module")
def big_dipeptides():
    """The two dipeptides of the test matrix of the states of a path, in a box the plugin can run."""
    from conftest import build_dipeptides_in_water

    return build_dipeptides_in_water(box_nm=3.2)


#: The tolerances of the test matrix of the states of a path on a GPU, in mixed precision. Between the states:
#: the level of the tests above (0.02 kT, single-precision energies of a 3,300-atom box). An energy of the whole
#: System, between two Contexts or two configurations: that level in kJ/mol at 300 K. A force: 0.5 kJ/mol/nm,
#: where one torsion term or one part of the restraint that a side lacked would be tens. The levels of the
#: energies of a System and of the forces are not from a measurement on a GPU; the absolute difference of the
#: evaluator and the Context is recorded without a tolerance (the energy of the box in single precision)
GPU_PATH_TOLERANCES = {"evaluator_vs_context": 0.02, "translation_evaluator": 0.02,
                       "physical_end_energy": 0.05, "restraint_energy": 0.05, "translation_energy": 0.05,
                       "physical_end_force": 0.5, "restraint_force": 0.5, "translation_force": 0.5}


@needs_cuda
@pytest.mark.parametrize("rest2, coefficients, softened", PATH_CHECK_CASES)
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_the_states_of_a_path_on_a_backend_are_those_of_a_context_set_to_each(big_dipeptides, backend, rest2,
                                                                              coefficients, softened):
    """The test matrix of issue #34 (work 1) on the backends a leg runs on, as on the Reference platform
    (``tests/unit/test_paths.py``): REST2 off and on, the two coefficients of the restraint equal and different
    between the ends, no rotatable bond, several Fourier terms of one torsion, an improper torsion about a
    softened bond. One record of the differences per cell (``cufep.alchemy.path_check``;
    ``spikes/m63_path_state_record.py`` writes it), every number within its tolerance."""
    import openmm.unit as u
    from conftest import path_check_case

    from cufep.alchemy.path_check import beyond_tolerance, path_state_record

    be = get_backend(backend)

    def context_of(system):
        integ = be.make_integrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds, seed=3)
        return be.make_context(be.prepare_system(system), integ, 0)

    record = path_state_record(context_of=context_of, backend=be.name, tolerances=GPU_PATH_TOLERANCES,
                               pressure_bar=1.0, **path_check_case(big_dipeptides, rest2, coefficients, softened))
    assert beyond_tolerance(record) == [], record["differences"]
    assert record["platform"] == "CUDA" and record["backend"] == backend and record["precision"] == "mixed"
    assert record["system"]["rest2"] == rest2 and record["system"]["restraint_in_parts"]
    assert all(number["value"] is not None for number in record["differences"].values())


@needs_plugin
def test_backends_agree_with_annihilated_electrostatics_and_the_squared_soft_core():
    """``alchemy.annihilate_electrostatics`` and ``alchemy.softcore_b: 2``, with REST2: the plugin
    takes the NonbondedForce whose ligand exceptions carry no charge product, the Coulomb energy
    inside the ligand and the soft-core stay on stock kernels that share its global parameters,
    and the reduced potentials of every state agree between the two backends as they do without
    these settings; on each backend the polynomial evaluation equals setting each state."""
    import openmm.unit as u
    from conftest import build_dipeptides_in_water

    from cufep.sampling.states import set_state

    system, _top, pos, box, ligand, other = build_dipeptides_in_water(box_nm=3.2)
    alch = make_alchemical_system(system, ligand, softcore_alpha=1.0, rest2=True, rest2_atoms=other[:12],
                                  annihilate_electrostatics=True, softcore_b=2)
    schedule = fixed_schedule(["discharge", "vanish"], {"discharge": 5, "vanish": 4}, rest2_scale=3.0)
    kt = 8.31446261815324e-3 * 300.0
    rows = {}
    for name in ("openmm", "cupotential"):
        backend = get_backend(name)
        ctx = backend.make_context(backend.prepare_system(alch.system),
                                   backend.make_integrator(300 * u.kelvin, 1 / u.picosecond, 4 * u.femtoseconds), 0)
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        ctx.setPositions(pos)
        rows[name] = StateEnergyEvaluator(ctx, schedule.states, 300.0, None).reduced_potentials()[0]
        direct = []
        for state in schedule.states:
            set_state(ctx, state)
            direct.append(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) / kt)
        direct = np.array(direct)
        error = (rows[name] - rows[name][0]) - (direct - direct[0])
        assert np.max(np.abs(error)) < 0.02, (name, error)
        del ctx
    assert_backends_give_the_energies_of_a_tight_ewald_sum(alch.system, schedule.states, pos, box)


@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_replica_exchange_with_rest2(tmp_path, rest2_leg, backend):
    alch, schedule, pos, box, ligand = rest2_leg
    devices = [0, 1] if _gpu_count() >= 2 else [0]
    spec = LegSpec(name="gpu-rest2", system_xml=mm.XmlSerializer.serialize(alch.system),
                   states=[s.to_dict() for s in schedule.states], n_atoms=alch.system.getNumParticles(),
                   backend=backend, temperature_K=300.0, pressure_bar=1.0, barostat="isotropic", timestep_fs=4.0,
                   steps_per_iteration=50, seed=3, frame_atoms=list(ligand))
    with ReplicaExchangeSampler(spec, tmp_path / "hrex", devices=devices, log=lambda m: None) as s:
        s.initialize(pos, box)
        s.run(10, record_stride=2, checkpoint_stride=5)
    data = read_samples(tmp_path / "hrex")
    k = len(schedule.states)
    assert data["u"].shape == (10, k, k)
    own = data["u"][np.arange(10)[:, None], np.arange(k), data["states"]]
    assert np.all(np.isfinite(own)) and np.all(np.isfinite(data["u"][:, :, [0, k - 1]]))
    assert all(sorted(row.tolist()) == list(range(k)) for row in data["states"])
    # replicas exchange: swaps between neighbouring windows are accepted. Measured in five runs of each water
    # and backend (2026-11-24): 97 to 205 accepted in the 10 iterations; the level is a third of the fewest.
    # Not "the states of the replicas changed from one iteration to the next": a pair that swaps several times
    # in an iteration ends where it began half the time, and stock OpenMM on a GPU does not give the same
    # trajectory in every run. With OPC the states changed in 2 to 5 of the 9 steps between iterations, and in
    # one run of the suite in none
    assert data["swaps"].shape == (10, k - 1, 2)
    assert data["swaps"][:, :, 1].sum() > 30 and (data["swaps"][:, :, 1] <= data["swaps"][:, :, 0]).all()


@needs_plugin
def test_the_system_of_a_validation_with_a_rest2_pocket_agrees_on_both_backends():
    """Review of PR 1 (P2): `cufep validate` compares the System that a run samples, with REST2 and its region;
    here the pocket region holds the whole second peptide and the windows in the middle carry the scale 1.5."""
    from conftest import build_dipeptides_in_water

    from cufep.config.schema import Config
    from cufep.validate import validation_system

    system, top, pos, box, ligand, other = build_dipeptides_in_water(box_nm=3.2)
    prep = {"topology": top, "positions": pos, "ligand": ligand, "protein": other,
            "input_chains": {c.id: c.id for c in top.chains()}}
    cfg = Config.model_validate({"system": {"protein": "p.pdb", "ligand": "l.sdf"}, "analysis": {"lrc": "none"},
                                 # the first path: this System is built without the prepared ligand
                                 "alchemy": {"restraint_schedule": "sequential", "torsion_softening": "off"},
                                 "sampling": {"rest2": {"scale": 1.5, "region": "pocket", "pocket_cutoff_nm": 5.0}}})
    built, schedule = validation_system(cfg, system, prep, box, "complex")
    assert built.rest2_on and built.hot_atoms == sorted(other)
    assert_backends_give_the_energies_of_a_tight_ewald_sum(built.alch.system, schedule.states, pos, box)


# ------------------------------------------------------------------- MD for the restraint
@needs_cuda
@pytest.mark.parametrize("precision", ["mixed", "single"])
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_the_trajectories_for_a_restraint_run_on_the_backend_of_the_leg(backend, precision, tmp_path):
    """The unrestrained NPT trajectories from which ``restraints.selection: interactions`` chooses a
    restraint run on the backend that is configured, two processes at a time on one GPU and in the
    process of the job alike, and each file records that backend. No fallback is allowed here: a
    plugin that is configured and not used fails the test instead of passing on stock OpenMM. In
    mixed and in single precision: plain MD runs in the one of the YAML."""
    from conftest import build_dipeptides_in_water

    from cufep.sampling import restraint_md
    from cufep.sampling.equilibrate import EquilibrationSettings

    system, _top, pos, box, ligand, other = build_dipeptides_in_water(box_nm=3.2)
    solute = sorted(ligand + other)
    settings = EquilibrationSettings(production_ns=0.002, frame_interval_ps=0.5, platform="CUDA", precision=precision,
                                     timestep_fs=2.0, seed=5, md_backend=backend, fallback="none",
                                     temperature_K=300.0, pressure_bar=1.0, barostat_frequency=25)

    def tasks(directory, n):
        xml = mm.XmlSerializer.serialize(system)
        return [restraint_md.TrajectoryTask(
            index=k, path=str(restraint_md.trajectory_file(directory, k)), system_xml=xml, positions=pos,
            velocities=np.zeros_like(pos), box=box, frame_atoms=solute, settings=settings, timestep_fs=2.0,
            made_with={"trajectory": k}) for k in range(n)]

    lines = []
    summaries = restraint_md.run_trajectories(tasks(tmp_path / "processes", 3), [0, 0], lines.append)
    assert [(s["index"], s["backend"], s["frames"], s["notes"]) for s in summaries] == \
        [(k, backend, 4, []) for k in range(3)]
    assert not [line for line in lines if "stock OpenMM" in line]
    read = restraint_md.read_trajectories(tmp_path / "processes", 3)
    assert read.backends == [backend] * 3 and read.timesteps_fs == [2.0] * 3 and read.notes == []
    assert read.frames.shape == (12, len(solute), 3) and np.all(np.isfinite(read.frames))
    assert read.time_ps.tolist() == pytest.approx([0.5, 1.0, 1.5, 2.0] * 3)
    firsts = [read.frames[read.trajectory == k][-1] for k in range(3)]
    assert not np.allclose(firsts[0], firsts[1], atol=1e-4) and not np.allclose(firsts[1], firsts[2], atol=1e-4)
    # NPT: the box moves, and the solute stays what it was (no atom flew off)
    assert not np.allclose(read.boxes, read.boxes[0]) and np.abs(read.boxes - box).max() < 0.2
    assert np.abs(read.frames - pos[solute]).max() < 1.5

    inline = restraint_md.run_trajectories(tasks(tmp_path / "inline", 2), [0], lines.append, inline=True)
    assert [s["backend"] for s in inline] == [backend] * 2
    assert restraint_md.read_trajectories(tmp_path / "inline", 2).frames.shape == (8, len(solute), 3)


@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_the_pre_equilibration_of_a_leg_runs_in_single_precision_where_it_is_asked(backend, monkeypatch,
                                                                                  stock_md_steps):
    """``backend.precision: single`` is the precision of the plain MD of a leg too (the owner's decision of
    2026-11-21; earlier versions made mixed of it where the settings of the YAML become those of the MD): the
    minimisation on stock OpenMM and all MD on the backend of the leg, without a
    fallback and without a recovery. The settings are those the leg makes of the YAML, and the precision is
    read from every Context that was made (review of eb6f89f: the test gave the MD its settings directly and
    looked at no Context)."""
    from conftest import build_dipeptides_in_water

    from cufep.backends.base import Backend
    from cufep.config.schema import Config
    from cufep.sampling.equilibrate import pre_equilibrate
    from cufep.workflow import plain_md_settings

    system, _top, pos, box, ligand, other = build_dipeptides_in_water(box_nm=3.2)
    solute = sorted(ligand + other)
    cfg = Config.model_validate({"system": {"protein": "protein.pdb", "ligand": "ligand.sdf"},
                                 "backend": {"name": backend, "precision": "single", "fallback": "none"}})
    settings = plain_md_settings(cfg, 2.0, "isotropic", 3, nvt_ns=0.002, npt_ns=0.002, production_ns=0.004,
                                 frame_interval_ps=1.0, minimize_iterations=200, restrained_atoms=solute)
    assert (settings.precision, settings.md_backend, settings.fallback) == ("single", backend, "none")
    precisions = []
    make = Backend.make_context

    def made(self, *args, **kwargs):
        context = make(self, *args, **kwargs)
        precisions.append(context.getPlatform().getPropertyValue(context, "Precision"))
        return context

    monkeypatch.setattr(Backend, "make_context", made)
    lines = []
    stock_md_steps.clear()  # build_dipeptides_in_water made the common input with 300 CPU steps
    result = pre_equilibrate(system, pos, box, solute, settings, 0, lines.append)
    assert precisions and set(precisions) == {"single"}
    # 5,000 gentle steps at 1 fs, then 2 + 2 + 4 ps at 2 fs.
    assert sum(stock_md_steps) == (9000 if backend == "openmm" else 0)
    assert result.backend == backend and result.notes == [] and result.timestep_fs == 2.0
    assert result.frames.shape == (4, len(solute), 3) and np.all(np.isfinite(result.positions))
    assert np.all(np.isfinite(result.velocities)) and np.abs(result.box - box).max() < 0.2
    assert not [line for line in lines if "stock OpenMM" in line or "2 fs" in line]


@needs_plugin
def test_pre_equilibrate_a_popc_bilayer_on_cupotential(monkeypatch, stock_md_steps):
    """Use OpenMM's solvated POPC patch with the water wall, then release the wall after NPT."""
    import openmm.app as app
    import openmm.unit as u

    from cufep.sampling.equilibrate import EquilibrationSettings, pre_equilibrate

    patch = app.PDBFile(str(Path(app.__file__).parent / "data" / "POPC.pdb"))
    ff = app.ForceField("amber19/lipid21.xml", "amber14/tip3p.xml")
    system = ff.createSystem(patch.topology, nonbondedMethod=app.PME, nonbondedCutoff=.9 * u.nanometer,
                             constraints=app.HBonds)
    pos = patch.getPositions(asNumpy=True).value_in_unit(u.nanometer)
    box = np.asarray(patch.topology.getPeriodicBoxVectors().value_in_unit(u.nanometer))
    phosphorus = [a.index for a in patch.topology.atoms() if a.element == app.element.phosphorus]
    water = [a.index for a in patch.topology.atoms() if a.residue.name == "HOH" and a.element == app.element.oxygen]
    settings = EquilibrationSettings(barostat="membrane", nvt_ns=.001, npt_ns=.002, production_ns=.002,
                                     frame_interval_ps=1., timestep_fs=2., seed=19, minimize_iterations=200,
                                     md_backend="cupotential", fallback="none", wall_atoms=water,
                                     wall_centre_nm=float(pos[phosphorus, 2].mean()), wall_half_width_nm=.8)
    seen = []
    make = CuPotentialBackend.make_context

    def context(self, system, integrator, device_index=None):
        membrane = any(isinstance(f, mm.MonteCarloMembraneBarostat) for f in system.getForces())
        seen.append((self.box_safety, membrane, integrator.getComFrequency()))
        return make(self, system, integrator, device_index)

    monkeypatch.setattr(CuPotentialBackend, "make_context", context)
    result = pre_equilibrate(system, pos, box, phosphorus, settings, 0)
    assert seen[:2] == [(1.3, False, 0), (1.3, True, 0)]
    assert len(seen) == 3 and seen[2][:2] == (1.3, True) and seen[2][2] > 0
    assert result.backend == "cupotential" and not result.notes and sum(stock_md_steps) == 0
    assert np.isfinite(result.frames).all() and np.isfinite(result.frame_boxes).all()


@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_a_pre_equilibration_that_holds_the_solute_runs_on_the_backend_of_the_leg(backend):
    """``restraints.selection: interactions`` holds the heavy atoms of the solute where they were given while
    the surroundings settle; for a bilayer the MD after NVT and NPT runs with them held, on the backend of the
    leg. Without a fallback: the plugin runs it with the position restraints, and the held atoms stay."""
    from conftest import build_dipeptides_in_water

    from cufep.sampling.equilibrate import EquilibrationSettings, pre_equilibrate

    system, top, pos, box, ligand, other = build_dipeptides_in_water(box_nm=3.2)
    atoms = list(top.atoms())
    heavy = [i for i in sorted(ligand + other) if atoms[i].element.symbol != "H"]
    # 10,000 kJ/mol/nm^2: an atom then moves 0.016 nm along an axis at 300 K (the root of kT / k), and the
    # 0.1 nm below is more than six times that. (With the 1,000 of a leg the same is 0.05 nm and one of twenty
    # atoms was 0.102 nm away once: the level must not be one that the noise of an MD on a GPU can reach.)
    settings = EquilibrationSettings(nvt_ns=0.002, npt_ns=0.002, production_ns=0.02, frame_interval_ps=5.0,
                                     minimize_iterations=200, platform="CUDA", timestep_fs=2.0, seed=3,
                                     md_backend=backend, fallback="none", restrained_atoms=heavy, hold_solute=True,
                                     restraint_k=10000.0)
    held = pre_equilibrate(system, pos, box, sorted(ligand + other), settings, 0, lambda line: None)
    assert held.backend == backend and held.notes == [] and held.frames.shape[0] == 4
    assert np.linalg.norm(held.positions[heavy] - pos[heavy], axis=1).max() < 0.1



@pytest.fixture(scope="module", params=["amber14/tip3p.xml", "amber14/opc.xml"], ids=["tip3p", "opc"])
def moves_leg(request):
    """Two dipeptides in a 3.2 nm water box, one of them the ligand, with what a mover of water
    relocation moves needs of it (a sphere of the paper's radius around the ligand). In 3-site water and
    in OPC, whose waters have a fourth site, a virtual one: the moves treat the four as one body."""
    from conftest import build_dipeptides_in_water

    from cufep.sampling.relocation_mc import relocation_spec

    system, top, pos, box, ligand, _other = build_dipeptides_in_water(box_nm=3.2, water=request.param)
    cutoff = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce)).getCutoffDistance()._value
    relocation = relocation_spec(system, top, pos, box, ligand, cutoff, 0.5, 1, 300.0, trial_poses=256,
                                 inner_fraction=0.5, interval_ps=0.4, radius_margin_nm=0.3)
    alch = make_alchemical_system(system, ligand)
    schedule = fixed_schedule(["discharge", "vanish"], {"discharge": 2, "vanish": 3})
    return alch, schedule, pos, box, ligand, relocation


def test_the_trial_energies_on_the_gpu_are_those_of_the_processor(moves_leg):
    """The numbers a proposal needs (the scores of all waters, the energies of the trial poses at
    the cutoff and at the radius of the scores, the energy of a pose with every other water) come
    from kernels on the CUDA device of the Context; the NumPy stand-in is the reference. Both are
    the same function in double precision, so they agree to rounding: in a triclinic cell, with
    the ligand at intermediate lambda values, for poses anywhere in the cell. A mover on a CUDA
    Context uses the device, and then makes the proposal the processor makes from the same random
    numbers."""
    import openmm.unit as u

    from cufep.sampling.relocation_mc import SCORE_RADIUS_NM, GpuStandIn, RelocationMover, StandIn, random_rotations

    alch, schedule, pos, box, _ligand, relocation = moves_leg
    pos = np.asarray(pos, dtype=float)
    box = np.asarray(box, dtype=float) + np.array([[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [0.3, 0.5, 0.0]])
    rng = np.random.default_rng(5)
    moved = 11
    atoms = relocation.waters[moved]
    local = pos[atoms] - pos[atoms[0]]
    poses = (rng.random((512, 3)) @ box)[:, None, :] + np.einsum("kij,sj->ksi", random_rotations(rng, 512), local)
    gpu = GpuStandIn(relocation, 0)
    for lambda_electrostatics, lambda_sterics in ((1.0, 1.0), (0.4, 1.0), (0.0, 0.3)):
        reference = StandIn(relocation, pos, box, lambda_electrostatics, lambda_sterics)
        device = gpu.load(pos, box, lambda_electrostatics, lambda_sterics)
        for a, b in ((reference.scores(), device.scores()),
                     (reference.pose_energies(poses, moved, relocation.cutoff_nm),
                      device.pose_energies(poses, moved, relocation.cutoff_nm)),
                     (reference.pose_energies(poses[:32], moved, SCORE_RADIUS_NM),
                      device.pose_energies(poses[:32], moved, SCORE_RADIUS_NM)),
                     (reference.with_waters(poses[:2], moved), device.with_waters(poses[:2], moved))):
            assert a.shape == b.shape and np.isfinite(a).all()
            assert np.allclose(a, b, rtol=1e-9, atol=1e-9)
    # a mover on a CUDA Context computes on the device, and its proposal is that of the processor
    backend = get_backend("openmm")
    ctx = backend.make_context(backend.prepare_system(alch.system),
                               backend.make_integrator(300 * u.kelvin, 1 / u.picosecond, 4 * u.femtoseconds), 0)
    state = schedule.states[2]
    on_device, on_processor = RelocationMover(relocation, ctx, seed=9), RelocationMover(relocation, None, seed=9)
    assert on_device.engine == "the GPU of the Context" and on_processor.engine == "the processor"
    for out in (False, True, False, True):
        a, b = on_device.proposal(pos, box, state, out), on_processor.proposal(pos, box, state, out)
        assert a["moved"] == b["moved"] and a["chosen"] == b["chosen"]
        assert a["log_q_ratio"] == pytest.approx(b["log_q_ratio"], rel=1e-9, abs=1e-9)


def _primary_contexts_after_a_stand_in(relocation, pos, box, device, queue) -> None:
    """In a process of its own, without MPS: whether GPU 0 and ``device`` have an active primary context after a
    stand-in on ``device`` has computed."""
    import ctypes
    import os

    os.environ["CUDA_MPS_PIPE_DIRECTORY"] = "/tmp/cufep-no-mps"
    from cufep.sampling.relocation_mc import GpuStandIn

    cuda = ctypes.CDLL("libcuda.so.1")
    cuda.cuInit(0)

    def active(d: int) -> int:
        flags, on = ctypes.c_uint(), ctypes.c_int()
        cuda.cuDevicePrimaryCtxGetState(d, ctypes.byref(flags), ctypes.byref(on))
        return on.value

    before = active(0)
    gpu = GpuStandIn(relocation, device)
    gpu.load(pos, box, 1.0, 1.0).scores()
    gpu.load(pos, box, 0.4, 1.0).water_energies(np.arange(3), 0.9)
    queue.put((before, active(0), active(device)))


@pytest.mark.skipif(_gpu_count() < 2, reason="needs two GPUs")
def test_the_gpu_processing_of_the_water_moves_makes_no_context_on_another_gpu(moves_leg):
    """Review of the RBFE run of GAFF 2.11 on eight GPUs (plan of 2026-12-07): the stand-in made its device current with
    `with cp.cuda.Device(n)`, which sets device 0 back at its end, and a device that is set gets a CUDA context. Every
    worker of a complex leg had one on GPU 0 besides its own GPU, and NVIDIA MPS, at 60 client contexts per device,
    refused workers on GPU 0 (cudaErrorDevicesUnavailable: GPU 0 at the limit, the other GPUs at 11 to 16 contexts).
    A stand-in on GPU 1 leaves GPU 0 without a context."""
    import multiprocessing as mp

    _alch, _schedule, pos, box, _ligand, relocation = moves_leg
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    p = ctx.Process(target=_primary_contexts_after_a_stand_in,
                    args=(relocation, np.asarray(pos, dtype=float), np.asarray(box, dtype=float), 1, queue))
    p.start()
    before, gpu0, gpu1 = queue.get(timeout=300)
    p.join()
    assert (before, gpu1) == (0, 1)
    assert gpu0 == 0


#: How far the energy change of a relocated water may lie, in a backend, from stock OpenMM in double
#: precision with an Ewald tolerance of 1e-6, in kT. Measured on 40 proposals in each of three windows of
#: ``moves_leg`` with each water (spikes/m32_relocated_water_on_the_backends.py, 2026-11-24): the plugin at
#: most 0.024 (TIP3P) and 0.035 (OPC), stock OpenMM at most 0.079 and 0.225; the levels are about twice
#: the largest and more. The plugin against stock, which this test held to 0.1 kT with TIP3P, is the two
#: errors together, mostly that of stock PME: at most 0.086 with TIP3P, and with OPC up to 0.231 and
#: above 0.1 for 52 of the 120 proposals
MOVE_LEVEL_KT = {"cupotential": 0.1, "openmm": 0.5}


@needs_plugin
def test_the_energy_change_of_a_relocated_water_is_that_of_a_tight_ewald_sum(moves_leg):
    """The acceptance of a water relocation move needs one number of the backend: the change of
    the potential energy of the simulation when the water is put at its new pose, in the state the
    replica is simulated in. For the same proposals (they are made on the processor, from the
    same configuration) the plugin and stock OpenMM each give the change that a tight Ewald sum
    gives, so the two agree and neither is held to the error of the other's PME. With OPC the moved
    water has a virtual site, which is put at its new place with the three atoms."""
    import openmm.unit as u

    from cufep.sampling.relocation_mc import RelocationMover
    from cufep.sampling.states import set_state

    alch, schedule, pos, box, _ligand, relocation = moves_leg
    state = schedule.states[2]                               # charges half off
    proposals = RelocationMover(relocation, None, seed=3)
    moves = [proposals.proposal(np.asarray(pos, dtype=float), np.asarray(box, dtype=float), state, out)
             for out in (False, True, False, True, False, True)]
    assert all(move is not None for move in moves)
    tight = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(alch.system))
    for force in tight.getForces():
        if isinstance(force, mm.NonbondedForce):
            force.setEwaldErrorTolerance(1e-6)
    kt = 8.31446261815324e-3 * 300.0
    changes = {}
    for name, backend, system in (("reference", get_backend("openmm", precision="double"), tight),
                                  ("openmm", get_backend("openmm"), alch.system),
                                  ("cupotential", get_backend("cupotential"), alch.system)):
        ctx = backend.make_context(backend.prepare_system(system),
                                   backend.make_integrator(300 * u.kelvin, 1 / u.picosecond, 4 * u.femtoseconds), 0)
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        set_state(ctx, state)
        mover = RelocationMover(relocation, ctx, seed=3)
        base = mover._potential(pos)
        assert mover._potential(pos) == pytest.approx(base, abs=0.05)      # the same number when asked again
        changes[name] = np.array([mover._potential(move["y"]) - base for move in moves]) / kt
        del ctx
    for name, level in MOVE_LEVEL_KT.items():
        assert np.max(np.abs(changes[name] - changes["reference"])) < level, (name, changes)
    assert np.abs(changes["reference"]).max() > 1.0                        # (moves that change the energy)


@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_replica_exchange_with_water_relocation_moves(tmp_path, moves_leg, backend):
    """Replica exchange with worker processes and the moves: every replica attempts one move after
    the MD of an iteration in which the interval was passed (0.4 ps: every second iteration of 50
    steps of 4 fs), in the state it is simulated in; the samples hold the attempts by window and the
    energies stay finite."""
    alch, schedule, pos, box, ligand, relocation = moves_leg
    devices = [0, 1] if _gpu_count() >= 2 else [0]
    spec = LegSpec(name="gpu-moves", system_xml=mm.XmlSerializer.serialize(alch.system),
                   states=[s.to_dict() for s in schedule.states], n_atoms=alch.system.getNumParticles(),
                   backend=backend, temperature_K=300.0, pressure_bar=1.0, barostat="isotropic", timestep_fs=4.0,
                   steps_per_iteration=50, seed=3, frame_atoms=list(ligand), relocation=relocation)
    with ReplicaExchangeSampler(spec, tmp_path / "hrex", devices=devices, log=lambda m: None) as s:
        s.initialize(pos, box)
        s.run(10, record_stride=2, checkpoint_stride=5)
    data = read_samples(tmp_path / "hrex")
    k = len(schedule.states)
    own = data["u"][np.arange(10)[:, None], np.arange(k), data["states"]]
    assert np.all(np.isfinite(own)) and np.all(np.isfinite(data["u"][:, :, [0, k - 1]]))
    moves = data["relocations"]
    attempted = moves[:, :, 0] + moves[:, :, 2]
    assert moves.shape == (10, k, 4) and attempted.sum(axis=1).tolist() == [0, k] * 5
    assert (moves[:, :, 1] <= moves[:, :, 0]).all() and (moves[:, :, 3] <= moves[:, :, 2]).all()


# ------------------------------------------------------------------- grand canonical moves of water
@pytest.fixture(scope="module", params=["amber14/tip3p.xml", "amber14/opc.xml"], ids=["tip3p", "opc"])
def gcmc_leg(request):
    """Two dipeptides in a 3.2 nm water box, one of them the ligand, as a leg with grand canonical moves of
    water is made of it: the specification of the moves from the system with every water, the alchemical
    System from the system with the ghosts of the start switched off. The excess chemical potential is 4
    kcal/mol above that of water, so that the few moves of a test insert waters."""
    from conftest import build_dipeptides_in_water

    from cufep.sampling.gcmc import gcmc_spec, ghosts_off

    system, top, pos, box, ligand, _other = build_dipeptides_in_water(box_nm=3.2, water=request.param)
    cutoff = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce)).getCutoffDistance()._value
    moves = gcmc_spec(system, top, pos, box, ligand, cutoff, 0.5, 1, 300.0, interval_ps=0.4, attempts=400,
                      batch_size=200, radius_margin_nm=0.3, excess_chemical_potential_kcal_per_mol=-2.0,
                      standard_volume_nm3=0.0303, ghost_waters=None)
    plain = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
    ghosts_off(plain, moves.waters[moves.ghosts].reshape(-1))
    schedule = fixed_schedule(["discharge", "vanish"], {"discharge": 2, "vanish": 3})
    return make_alchemical_system(plain, ligand), make_alchemical_system(system, ligand), schedule, pos, box, \
        ligand, moves


def test_the_trial_energies_with_ghosts_on_the_gpu_are_those_of_the_processor(gcmc_leg):
    """The trials of the grand canonical moves are evaluated by the kernels on the CUDA device of the
    Context, with the waters that are switched off left out: the energies of poses of a water and of waters
    where they are equal those of the NumPy stand-in, in a triclinic cell, with the ligand at intermediate
    lambda values."""
    from cufep.sampling.relocation_mc import GpuStandIn, StandIn, random_rotations

    _alch, _all_on, _schedule, pos, box, _ligand, moves = gcmc_leg
    pos = np.asarray(pos, dtype=float)
    box = np.asarray(box, dtype=float) + np.array([[0.0, 0.0, 0.0], [0.6, 0.0, 0.0], [0.3, 0.5, 0.0]])
    rng = np.random.default_rng(5)
    on = moves.initial_on()
    on[rng.choice(np.flatnonzero(on), size=40, replace=False)] = False       # ghosts all over the cell
    active = np.ones(len(pos), dtype=bool)
    active[moves.waters[~on].reshape(-1)] = False
    ghost = int(np.flatnonzero(~on)[0])
    local = pos[moves.waters[ghost]] - pos[moves.waters[ghost][0]]
    poses = (rng.random((256, 3)) @ box)[:, None, :] + np.einsum("kij,sj->ksi", random_rotations(rng, 256), local)
    which = np.flatnonzero(on)[::37]
    gpu = GpuStandIn(moves, 0)
    for lambda_electrostatics, lambda_sterics in ((1.0, 1.0), (0.4, 1.0), (0.0, 0.3)):
        reference = StandIn(moves, pos, box, lambda_electrostatics, lambda_sterics, active=active)
        device = gpu.load(pos, box, lambda_electrostatics, lambda_sterics, active=active)
        for a, b in ((reference.pose_energies(poses, ghost, moves.cutoff_nm),
                      device.pose_energies(poses, ghost, moves.cutoff_nm)),
                     (reference.water_energies(which, moves.cutoff_nm), device.water_energies(which, moves.cutoff_nm))):
            assert a.shape == b.shape and np.isfinite(a).all()
            assert np.allclose(a, b, rtol=1e-9, atol=1e-9)
        everything = gpu.load(pos, box, lambda_electrostatics, lambda_sterics).water_energies(which, moves.cutoff_nm)
        assert np.abs(everything - reference.water_energies(which, moves.cutoff_nm)).max() > 1.0   # (ghosts count)


@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_waters_switched_in_a_context_give_the_energies_of_a_system_built_so(gcmc_leg, backend):
    """A Context of the leg (its System has the ghosts of the start off) whose ghosts are switched on gives
    the energies of the System with every water, in every window, and switched back those it had: on stock
    OpenMM to its single precision, on the plugin too (measured: the same numbers; the risk check of the
    plan, spikes/m33_ghost_waters_on_the_backends.py). With OPC the charge that is switched is on a
    virtual site."""
    import openmm.unit as u

    from cufep.sampling.gcmc import WaterSwitch

    alch, all_on, schedule, pos, box, _ligand, moves = gcmc_leg
    be = get_backend(backend)

    def context_of(system):
        ctx = be.make_context(be.prepare_system(system),
                              be.make_integrator(300 * u.kelvin, 1 / u.picosecond, 4 * u.femtoseconds, seed=3), 0)
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        ctx.setPositions(pos)
        return ctx

    def numbers(ctx):
        ctx.setPositions(pos)
        energy = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        return energy, StateEnergyEvaluator(ctx, schedule.states, 300.0, None).reduced_potentials()[0]

    leg, every = context_of(alch.system), context_of(all_on.system)
    (e_leg, u_leg), (e_every, u_every) = numbers(leg), numbers(every)
    assert abs(e_every - e_leg) > 100.0                                    # kJ/mol: the ghosts of the start
    switch = WaterSwitch(leg, moves)
    assert switch.apply(np.ones(len(moves.waters), dtype=bool)) == len(moves.ghosts)
    e_on, u_on = numbers(leg)
    assert e_on == pytest.approx(e_every, abs=0.05) and np.allclose(u_on, u_every, rtol=0.0, atol=0.02)
    assert switch.apply(moves.initial_on()) == len(moves.ghosts)
    e_off, u_off = numbers(leg)
    assert e_off == pytest.approx(e_leg, abs=0.05) and np.allclose(u_off, u_leg, rtol=0.0, atol=0.02)


@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_replica_exchange_with_grand_canonical_moves_of_water(tmp_path, gcmc_leg, backend):
    """Replica exchange with worker processes and the moves, without a barostat: every replica makes one
    move after the MD of an iteration in which the interval was passed (0.4 ps: every second iteration of
    50 steps of 4 fs), in the state it is simulated in, with the waters it has; the samples hold the counts
    by window, the checkpoint the waters of every replica, the energies stay finite and the cell is the one
    the leg started in. A leg that is resumed goes on with the waters it had."""
    alch, _all_on, schedule, pos, box, ligand, moves = gcmc_leg
    devices = [0, 1] if _gpu_count() >= 2 else [0]
    spec = LegSpec(name="gpu-gcmc", system_xml=mm.XmlSerializer.serialize(alch.system),
                   states=[s.to_dict() for s in schedule.states], n_atoms=alch.system.getNumParticles(),
                   backend=backend, temperature_K=300.0, pressure_bar=None, barostat="none", timestep_fs=4.0,
                   steps_per_iteration=50, seed=3, frame_atoms=list(ligand), gcmc=moves)
    k, n_waters = len(schedule.states), len(moves.waters)
    with ReplicaExchangeSampler(spec, tmp_path / "hrex", devices=devices, log=lambda m: None) as s:
        s.initialize(pos, box)
        s.run(10, record_stride=2, checkpoint_stride=5)
    data = read_samples(tmp_path / "hrex")
    own = data["u"][np.arange(10)[:, None], np.arange(k), data["states"]]
    assert np.all(np.isfinite(own)) and np.all(np.isfinite(data["u"][:, :, [0, k - 1]]))
    counts = data["gcmc"]
    assert counts.shape == (10, k, 5)
    assert (counts[:, :, 0] + counts[:, :, 2]).sum(axis=1).tolist() == [0, k * moves.attempts] * 5
    assert (counts[::2, :, 4] == -1).all() and (counts[1::2, :, 4] >= 0).all()
    assert counts[:, :, 1].sum() > 0                                        # (insertions were made)
    assert np.allclose(data["volume"], abs(np.linalg.det(box)), rtol=1e-6)  # no barostat
    with np.load(tmp_path / "hrex" / "checkpoint.npz") as checkpoint:
        lists = checkpoint["water_on"]
    made = int(counts[:, :, 1].sum() - counts[:, :, 3].sum())
    assert lists.shape == (k, n_waters) and int(lists.sum()) == k * (n_waters - len(moves.ghosts)) + made
    with ReplicaExchangeSampler(spec, tmp_path / "hrex", devices=devices, log=lambda m: None) as s:
        assert s.restore() and np.array_equal(s.arrays.won[s.cur] > 0.5, lists)
        s.run(2, record_stride=2, checkpoint_stride=2)
    assert read_samples(tmp_path / "hrex")["gcmc"].shape == (12, k, 5)


@needs_cuda
def test_a_leg_whose_ghosts_run_out_stops_and_no_worker_is_restarted(tmp_path, gcmc_leg):
    """A worker that cannot try an insertion because no ghost is left says so, and the sampler stops the leg
    with that reason (:class:`cufep.sampling.hrex.MovesError`). It is not a failure of the worker: before,
    the worker was restarted and its replicas run again with other random numbers, and a second such stop
    counted as a failure of the backend, after which a leg is repeated on stock OpenMM (review of the
    moves, 2026-11-25)."""
    from dataclasses import replace

    from cufep.sampling.hrex import MovesError, WorkerError

    alch, _all_on, schedule, pos, box, ligand, moves = gcmc_leg
    eager = replace(moves, excess_chemical_potential_kj_per_mol=40.0)        # insertions at once
    spec = LegSpec(name="gpu-gcmc", system_xml=mm.XmlSerializer.serialize(alch.system),
                   states=[s.to_dict() for s in schedule.states], n_atoms=alch.system.getNumParticles(),
                   backend="openmm", temperature_K=300.0, pressure_bar=None, barostat="none", timestep_fs=4.0,
                   steps_per_iteration=100, seed=3, frame_atoms=list(ligand), gcmc=eager)
    one_ghost = np.ones(len(moves.waters), dtype=bool)
    one_ghost[moves.ghosts[0]] = False
    with ReplicaExchangeSampler(spec, tmp_path / "hrex", devices=[0], log=lambda m: None) as s:
        s.initialize(pos, box, water_on=one_ghost)
        with pytest.raises(MovesError, match="no ghost water is left") as stopped:
            s.run(20, record_stride=2, checkpoint_stride=5)
        assert not isinstance(stopped.value, WorkerError) and s.restarts == 0


# ---- relative transformations (cufep.rbfe) ------------------------------------------------------------------
@pytest.fixture(scope="module", params=[False, True, "perturbed", "boundary-lrc"],
                ids=["plain", "rest2", "rest2-perturbed", "boundary-lrc"])
def hybrid_leg(request):
    """Toluene into phenol in a 3.2 nm box of water (large enough for the plugin), the hybrid System of the two;
    with REST2 a dozen water atoms are hot too, or, with the perturbed region, a part of the ligand alone is hot
    (the charges of its cold atoms under a lambda of their own)."""
    from conftest import build_hybrid_edge

    from cufep.rbfe.hybrid import make_hybrid_system

    system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core, box = build_hybrid_edge(box_nm=3.2)
    rest2 = bool(request.param)
    enhanced = request.param == "boundary-lrc"
    perturbed = request.param == "perturbed" or enhanced
    hot = list(range(len(ligand_a), len(ligand_a) + 12)) if rest2 and not perturbed else []
    hybrid = make_hybrid_system(system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core, rest2=rest2,
                                boundary_torsions=enhanced, ligand_lj_lrc=enhanced,
                                rest2_atoms=hot, rest2_region="perturbed" if perturbed else "ligand")
    assert (set(hybrid.rest2_ligand_atoms) != set(hybrid.ligand_atoms)) == (perturbed or not rest2)
    schedule = fixed_schedule(["morph"], {"morph": 8}, rest2_scale=3.0 if rest2 else 1.0)
    return hybrid, schedule, box


def minimised_on_stock_openmm(system, positions, box, state) -> np.ndarray:
    """``positions`` minimised in ``state`` on stock OpenMM, as a leg minimises (:mod:`cufep.rbfe.leg`,
    :mod:`cufep.sampling.equilibrate`): OpenMM's minimiser moves to a Context of the CPU platform where a force is
    very large, and the cuPotential plugin has no kernels there. With the perturbed region of REST2 the minimisation
    of the System of these tests in a Context of the plugin ended so (the forces of the start are finite and those of
    stock OpenMM)."""
    import openmm.unit as u

    from cufep.sampling.states import set_state

    be = get_backend("openmm")
    integ = be.make_integrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds, seed=3)
    ctx = be.make_context(be.prepare_system(system), integ, 0)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx.setPositions(positions)
    set_state(ctx, state)
    mm.LocalEnergyMinimizer.minimize(ctx, 10.0, 100)
    return np.asarray(ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer))


@needs_plugin
def test_cupotential_boundary_terms_and_fixed_cell_tail_with_a_hot_protein():
    from conftest import check_hot_protein_and_tail

    backend = get_backend("cupotential", precision="mixed")

    def context(system, xyz, box):
        ctx = backend.make_context(backend.prepare_system(system), mm.VerletIntegrator(.001), 0)
        ctx.setPeriodicBoxVectors(*box)
        ctx.setPositions(xyz)
        return ctx

    check_hot_protein_and_tail(context, .02)


@needs_plugin
def test_hybrid_backends_agree_at_every_state(hybrid_leg):
    """The states of a hybrid System: each backend gives the differences between the windows that a tight Ewald
    sum gives (the plugin carries the charges of the ligand as offsets under five global parameters, six with the
    perturbed region of REST2)."""
    hybrid, schedule, box = hybrid_leg
    assert_backends_give_the_energies_of_a_tight_ewald_sum(hybrid.system, schedule.states, hybrid.positions, box,
                                                           pressure=1.0)


@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_hybrid_state_energies_match_setting_each_state(hybrid_leg, backend):
    """The evaluation of all hybrid state energies (a quadratic in each half of lambda for the main group)
    equals switching the Context to each state, after dynamics in a scaled state."""
    import openmm.unit as u

    from cufep.sampling.states import set_state

    hybrid, schedule, box = hybrid_leg
    be = get_backend(backend)
    integ = be.make_integrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds, seed=3)
    ctx = be.make_context(be.prepare_system(hybrid.system), integ, 0)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    k = len(schedule.states) // 2
    ctx.setPositions(minimised_on_stock_openmm(hybrid.system, hybrid.positions, box, schedule.states[k]))
    set_state(ctx, schedule.states[k])
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
    integ.step(250)
    red = make_state_evaluator(ctx, schedule.states, 300.0, None).reduced_potentials(restore=schedule.states[k])[0]
    kt = 8.31446261815324e-3 * 300.0
    direct = []
    for state in schedule.states:
        set_state(ctx, state)
        direct.append(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) / kt)
    direct = np.array(direct)
    error = (red - red[0]) - (direct - direct[0])
    assert np.max(np.abs(error)) < 0.02, error         # kT, as the test of the REST2 states of the ABFE


@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_replica_exchange_of_a_hybrid_leg(tmp_path, hybrid_leg, backend):
    """Replica exchange of the hybrid states on the GPU, with the barostat: finite energies and accepted swaps."""
    hybrid, schedule, box = hybrid_leg
    spec = LegSpec(name="gpu-hybrid", system_xml=mm.XmlSerializer.serialize(hybrid.system),
                   states=[s.to_dict() for s in schedule.states], n_atoms=hybrid.system.getNumParticles(),
                   protocol="hybrid", backend=backend, temperature_K=300.0, pressure_bar=1.0, barostat="isotropic",
                   timestep_fs=2.0, steps_per_iteration=50, seed=3, frame_atoms=list(hybrid.ligand_atoms))
    with ReplicaExchangeSampler(spec, tmp_path / "hrex", devices=[0], log=lambda m: None) as s:
        s.initialize(hybrid.positions, box)
        s.run(10, record_stride=2, checkpoint_stride=5)
    data = read_samples(tmp_path / "hrex")
    k = len(schedule.states)
    assert data["u"].shape == (10, k, k) and np.all(np.isfinite(data["u"]))
    assert data["swaps"][:, :, 1].sum() > 0


# ---- a hybrid with constraints that need CCMA, on the plugin ----------------------------------------------------
@pytest.fixture(scope="module")
def ccma_hybrid_leg():
    """Toluene into phenol with the methyl carbon mapped onto the oxygen: that atom of the hybrid holds the three
    hydrogens of the methyl group and the hydrogen of the hydroxyl group, constraints of two lengths on one atom.
    They are no SHAKE cluster and need CCMA, as the hydrogens of both ends on one core atom do in the edges whose
    legs NVIDIA's plugin 0.3.5 refused."""
    from conftest import RING_MAP, build_hybrid_edge

    from cufep.backends.cupotential import constraints_needing_ccma
    from cufep.rbfe.hybrid import make_hybrid_system

    system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core, box = build_hybrid_edge(
        core_b={**RING_MAP, 0: 0}, box_nm=3.2)
    hybrid = make_hybrid_system(system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core)
    assert constraints_needing_ccma(hybrid.system) == 4
    return hybrid, fixed_schedule(["morph"], {"morph": 8}), box


@needs_plugin
def test_a_leg_whose_constraints_need_ccma_stays_on_the_plugin_of_the_image(ccma_hybrid_leg):
    """The plugin of the image, asked itself, solves constraints that need CCMA, so such a leg is not sent to
    stock OpenMM (plan of 2026-12-20; with NVIDIA's 0.3.5 the legs of six edges of the benchmarks were)."""
    from cufep.backends.cupotential import integrator_solves_ccma
    from cufep.config.schema import Config
    from cufep.workflow import _choose_backend

    hybrid, _schedule, _box = ccma_hybrid_leg
    assert integrator_solves_ccma() is True
    cfg = Config.model_validate({"system": {"protein": "p.pdb", "ligand": "l.sdf"}})
    assert _choose_backend(cfg, hybrid.system, lambda m: None) == ("cupotential", [])


@needs_plugin
def test_the_question_to_the_plugin_is_put_on_the_gpu_it_is_given():
    """Review of 5ba5c8a (P2): the process that asks the plugin whether it solves constraints that need CCMA made
    its Context on a GPU OpenMM chose, which can be one the run was not given. It makes it on the GPU of the one who
    asks: on GPU 0 the plugin of the image answers; a number that no GPU has gets no answer, where a question
    without a number would have been answered on a GPU of OpenMM's choice. The number without a GPU is one no
    machine has (review of e68de0d: the count of nvidia-smi was taken for it, which is 0 where nvidia-smi fails or
    gives no utilization, and then this asked that the question on GPU 0, just answered, be not)."""
    import cufep.backends.cupotential as cupotential
    from cufep.backends.base import BackendError

    assert cupotential._ask_the_plugin(0) is True
    with pytest.raises(BackendError, match="could not be asked"):
        cupotential._ask_the_plugin(4096)


@needs_plugin
def test_backends_agree_at_every_state_of_a_hybrid_with_constraints_that_need_ccma(ccma_hybrid_leg):
    hybrid, schedule, box = ccma_hybrid_leg
    assert_backends_give_the_energies_of_a_tight_ewald_sum(hybrid.system, schedule.states, hybrid.positions, box,
                                                           pressure=1.0)


@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_md_of_a_hybrid_with_constraints_that_need_ccma_holds_every_constraint(ccma_hybrid_leg, backend):
    """After MD with the integrator of the backend every constrained distance of the System (those that need CCMA,
    the SHAKE clusters and the waters) is its length within the tolerance of the integrator (1e-6, relative)."""
    import openmm.unit as u

    from cufep.sampling.states import set_state

    hybrid, schedule, box = ccma_hybrid_leg
    be = get_backend(backend)
    integ = be.make_integrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds, seed=3)
    ctx = be.make_context(be.prepare_system(hybrid.system), integ, 0)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    k = len(schedule.states) // 2
    ctx.setPositions(minimised_on_stock_openmm(hybrid.system, hybrid.positions, box, schedule.states[k]))
    set_state(ctx, schedule.states[k])
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
    integ.step(500)
    state = ctx.getState(getPositions=True, getEnergy=True)
    assert np.isfinite(state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
    pos = np.asarray(state.getPositions(asNumpy=True).value_in_unit(u.nanometer))
    system = hybrid.system
    pairs = [system.getConstraintParameters(c) for c in range(system.getNumConstraints())]
    first, second = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    length = np.array([p[2].value_in_unit(u.nanometer) for p in pairs])
    deviation = np.abs(np.linalg.norm(pos[first] - pos[second], axis=1) - length) / length
    assert integ.getConstraintTolerance() == 1e-6 and deviation.max() <= 1e-6, deviation.max()


@needs_plugin
def test_replica_exchange_of_a_hybrid_leg_with_constraints_that_need_ccma_on_the_plugin(tmp_path, ccma_hybrid_leg):
    """Replica exchange of such a leg in worker processes on the plugin, with the barostat: finite energies,
    accepted swaps, no worker started again."""
    hybrid, schedule, box = ccma_hybrid_leg
    spec = LegSpec(name="gpu-hybrid-ccma", system_xml=mm.XmlSerializer.serialize(hybrid.system),
                   states=[s.to_dict() for s in schedule.states], n_atoms=hybrid.system.getNumParticles(),
                   protocol="hybrid", backend="cupotential", temperature_K=300.0, pressure_bar=1.0,
                   barostat="isotropic", timestep_fs=2.0, steps_per_iteration=50, seed=3,
                   frame_atoms=list(hybrid.ligand_atoms))
    with ReplicaExchangeSampler(spec, tmp_path / "hrex", devices=[0], log=lambda m: None) as s:
        s.initialize(hybrid.positions, box)
        s.run(10, record_stride=2, checkpoint_stride=5)
        assert s.restarts == 0
    data = read_samples(tmp_path / "hrex")
    k = len(schedule.states)
    assert data["u"].shape == (10, k, k) and np.all(np.isfinite(data["u"]))
    assert data["swaps"][:, :, 1].sum() > 0


@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
@pytest.mark.parametrize("anchor, pivot", [(0, 1), (1, 0)], ids=["ring", "methyl"])
def test_a_terminal_flip_on_a_backend_has_the_energy_change_of_a_tight_ewald_sum(hybrid_leg, backend, anchor, pivot):
    """A half turn of a group of the hybrid ligand (toluene into phenol: the ring, whose turn changes the energy
    little, or the methyl and hydroxyl hydrogens about the same bond, the dummies with them) in a Context of each
    backend, in a state in the middle of the leg (with REST2: scaled), after MD in it: the energy change the move is
    decided with is the one a tight Ewald sum of stock OpenMM in double precision gives for the two configurations
    in that state; the Context then holds
    the turned atoms and velocities if the move was accepted and what it held if not, and the MD goes on."""
    import openmm.unit as u

    from cufep.sampling.states import set_state
    from cufep.sampling.terminal_flip import FlipGroup, FlipMover, FlipSpec, _beyond, half_turn

    hybrid, schedule, box = hybrid_leg
    ligand, neighbours = set(hybrid.ligand_atoms), {}
    for i, j in hybrid.bonds:
        if i in ligand and j in ligand:
            neighbours.setdefault(i, set()).add(j)
            neighbours.setdefault(j, set()).add(i)
    # atom 0 is the methyl carbon of toluene (the oxygen of phenol), atom 1 the ring atom it is bonded to
    group = FlipGroup(anchor=anchor, pivot=pivot, mobile=tuple(sorted(_beyond(neighbours, pivot, anchor))))
    assert len(group.mobile) >= (10 if pivot == 1 else 3)
    state = schedule.states[len(schedule.states) // 2]

    def context(be, system):
        integ = be.make_integrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds, seed=3)
        ctx = be.make_context(be.prepare_system(system), integ, 0)
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        ctx.setPositions(hybrid.positions)
        set_state(ctx, state)
        return ctx, integ

    def arrays(ctx):
        st = ctx.getState(getPositions=True, getVelocities=True)
        return (np.asarray(st.getPositions(asNumpy=True).value_in_unit(u.nanometer), dtype=float),
                np.asarray(st.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond), dtype=float))

    ctx, integ = context(get_backend(backend), hybrid.system)
    ctx.setPositions(minimised_on_stock_openmm(hybrid.system, hybrid.positions, box, state))
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
    integ.step(250)
    x, v = arrays(ctx)
    y, rotation = half_turn(x, np.asarray(box, dtype=float), group)

    tight = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(hybrid.system))
    for force in tight.getForces():
        if isinstance(force, mm.NonbondedForce):
            force.setEwaldErrorTolerance(1e-6)
    reference, _integ = context(get_backend("openmm", precision="double"), tight)

    def energy(positions) -> float:
        reference.setPositions(positions)
        return reference.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

    kt = 8.31446261815324e-3 * 300.0
    expected = -(energy(y) - energy(x)) / kt
    move = FlipMover(FlipSpec(groups=[group], temperature_K=300.0, interval_ps=1.0), ctx, seed=11).attempt(state)
    # measured 2026-11-28 on 12 configurations (both backends, with and without REST2, both groups; changes of
    # 0.0 to 10.0 kT, accepted and not): at most 0.006 kT from the reference; the level is about ten times that
    assert abs(move["log_r"] - expected) < 0.05, (move["log_r"], expected)
    now, w = arrays(ctx)
    mobile = list(group.mobile)
    if move["accepted"]:
        assert np.allclose(now, y, atol=2e-6) and np.allclose(w[mobile], v[mobile] @ rotation.T, atol=1e-5)
    else:
        assert np.allclose(now, x, atol=2e-6) and np.allclose(w, v, atol=1e-5)
    integ.step(50)
    assert np.isfinite(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))


@pytest.fixture(scope="module")
def hybrid_gcmc_leg():
    """Toluene into phenol in a 3.2 nm box of water with REST2, as a relative leg with grand canonical moves of water
    is made of it (cufep.rbfe.leg.hybrid_gcmc): the specification of the moves from the hybrid with every water,
    the leg's hybrid with the ghosts of the start off. The excess chemical potential is that of the ABFE's GPU tests,
    so that a few moves insert waters."""
    from conftest import build_hybrid_edge

    from cufep.rbfe.hybrid import make_hybrid_system
    from cufep.rbfe.leg import hybrid_topology
    from cufep.sampling.gcmc import gcmc_spec, ghosts_off, hybrid_parameters

    system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core, box, (top_a, top_b) = build_hybrid_edge(
        box_nm=3.2, with_topologies=True)
    hybrid = make_hybrid_system(system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core, rest2=True,
                                rest2_atoms=[])
    topology = hybrid_topology(top_a, top_b, sorted(j for j in ligand_b if j not in set(core.values())))
    moves = gcmc_spec(hybrid.system, topology, hybrid.positions, np.asarray(box), list(hybrid.ligand_atoms), 0.9, 0.5,
                      1, 300.0, interval_ps=0.4, attempts=400, batch_size=200, radius_margin_nm=0.3,
                      excess_chemical_potential_kcal_per_mol=-2.0, standard_volume_nm3=0.0303, ghost_waters=None)
    moves.hybrid = hybrid_parameters(hybrid, moves.ligand)
    every = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(hybrid.system))
    ghosts_off(hybrid.system, moves.waters[moves.ghosts].reshape(-1))
    schedule = fixed_schedule(["morph"], {"morph": 6}, rest2_scale=1.5)
    return hybrid, every, schedule, box, moves


@needs_cuda
def test_the_trial_energies_of_a_hybrid_ligand_on_the_gpu_are_those_of_the_processor(hybrid_gcmc_leg):
    """The stand-in of a hybrid ligand (each atom in the state of its own at the lambda of the window) on the CUDA
    device of the Context equals the NumPy stand-in, at the ends and in the middle of the transformation."""
    from cufep.sampling.gcmc import hybrid_ligand_parameters
    from cufep.sampling.relocation_mc import GpuStandIn, StandIn, random_rotations

    hybrid, _every, _schedule, box, moves = hybrid_gcmc_leg
    pos = np.asarray(hybrid.positions, dtype=float)
    rng = np.random.default_rng(5)
    on = moves.initial_on()
    active = np.ones(len(pos), dtype=bool)
    active[moves.waters[~on].reshape(-1)] = False
    ghost = int(np.flatnonzero(~on)[0])
    local = pos[moves.waters[ghost]] - pos[moves.waters[ghost][0]]
    centre = pos[list(moves.ligand_heavy)].mean(axis=0)
    points = centre + rng.normal(0.0, 0.3, size=(256, 3))                    # near the ligand
    poses = points[:, None, :] + np.einsum("kij,sj->ksi", random_rotations(rng, 256), local)
    gpu = GpuStandIn(moves, 0)
    for x in (0.0, 0.3, 0.5, 0.8, 1.0):
        ligand = hybrid_ligand_parameters(moves, x)
        reference = StandIn(moves, pos, box, 1.0, 1.0, active=active, ligand=ligand)
        device = gpu.load(pos, box, 1.0, 1.0, active=active, ligand=ligand, state_key=x)
        a = reference.pose_energies(poses, ghost, moves.cutoff_nm)
        b = device.pose_energies(poses, ghost, moves.cutoff_nm)
        assert np.isfinite(a).all() and np.allclose(a, b, rtol=1e-9, atol=1e-9)


@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
@pytest.mark.parametrize("live_tail", [False, True])
def test_waters_switched_in_a_hybrid_context_give_the_energies_of_a_system_built_so(
    hybrid_gcmc_leg, backend, live_tail
):
    """A Context of the hybrid leg (the ghosts of the start off) whose ghosts are switched on gives the energies of the
    hybrid with every water in every window, and switched back those it had (the NonbondedForce, or the plugin's
    force in its place, and the Lennard-Jones of the hybrid ligand with its environment)."""
    from dataclasses import replace

    import openmm.unit as u

    from cufep.rbfe.dispersion import fixed_cell_correction
    from cufep.sampling.gcmc import WaterSwitch, hybrid_lj_force

    hybrid, every, schedule, box, moves = hybrid_gcmc_leg
    be = get_backend(backend)
    if live_tail:
        # Compare the changing mask to OpenMM's native correction on a static reference.
        hybrid = replace(hybrid, system=mm.XmlSerializer.clone(hybrid.system))
        every = mm.XmlSerializer.clone(every)
        for system in (hybrid.system, every):
            hybrid_lj_force(system)[0].setUseLongRangeCorrection(True)
        fixed_cell_correction(hybrid, moves, box)

    def context_of(system):
        ctx = be.make_context(be.prepare_system(system),
                              be.make_integrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds, seed=3), 0)
        ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
        ctx.setPositions(hybrid.positions)
        return ctx

    def numbers(ctx):
        from cufep.sampling.states import set_state

        ctx.setPositions(hybrid.positions)
        # in the middle window: the evaluator of the hybrid states leaves the Context in another state
        set_state(ctx, schedule.states[len(schedule.states) // 2])
        energy = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        return energy, make_state_evaluator(ctx, schedule.states, 300.0, None).reduced_potentials()[0]

    leg, all_on = context_of(hybrid.system), context_of(every)
    (e_leg, u_leg), (e_every, u_every) = numbers(leg), numbers(all_on)
    assert abs(e_every - e_leg) > 100.0                                    # kJ/mol: the ghosts of the start
    switch = WaterSwitch(leg, moves)
    assert switch.apply(np.ones(len(moves.waters), dtype=bool)) == len(moves.ghosts)
    e_on, u_on = numbers(leg)
    assert e_on == pytest.approx(e_every, abs=0.05) and np.allclose(u_on, u_every, rtol=0.0, atol=0.02)
    assert switch.apply(moves.initial_on()) == len(moves.ghosts)
    e_off, u_off = numbers(leg)
    assert e_off == pytest.approx(e_leg, abs=0.05) and np.allclose(u_off, u_leg, rtol=0.0, atol=0.02)


@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_replica_exchange_of_a_hybrid_leg_with_grand_canonical_moves_of_water(tmp_path, hybrid_gcmc_leg, backend):
    """Replica exchange of the hybrid states with the moves, without a barostat: the counts by window, waters
    inserted, finite energies and the cell the leg started in."""
    hybrid, _every, schedule, box, moves = hybrid_gcmc_leg
    devices = [0, 1] if _gpu_count() >= 2 else [0]
    spec = LegSpec(name="gpu-hybrid-gcmc", system_xml=mm.XmlSerializer.serialize(hybrid.system),
                   states=[s.to_dict() for s in schedule.states], n_atoms=hybrid.system.getNumParticles(),
                   protocol="hybrid", backend=backend, temperature_K=300.0, pressure_bar=None, barostat="none",
                   timestep_fs=2.0, steps_per_iteration=100, seed=3, frame_atoms=list(hybrid.ligand_atoms),
                   gcmc=moves)
    k = len(schedule.states)
    with ReplicaExchangeSampler(spec, tmp_path / "hrex", devices=devices, log=lambda m: None) as s:
        s.initialize(hybrid.positions, box)
        s.run(10, record_stride=2, checkpoint_stride=5)
    data = read_samples(tmp_path / "hrex")
    own = data["u"][np.arange(10)[:, None], np.arange(k), data["states"]]
    assert np.all(np.isfinite(own))
    counts = data["gcmc"]
    assert counts.shape == (10, k, 5) and (counts[:, :, 0] + counts[:, :, 2]).sum(axis=1).tolist() == \
        [0, k * moves.attempts] * 5
    assert counts[:, :, 1].sum() > 0                                        # (insertions were made)
    assert np.allclose(data["volume"], abs(np.linalg.det(box)), rtol=1e-6)  # no barostat


def _grandfep_hybrid_spec(hybrid_gcmc_leg, gc, backend, barostat="membrane"):
    from dataclasses import replace

    from cufep.prep.water import bulk_water_values
    from cufep.sampling.swap_spec import WaterSwapSpec

    hybrid, every, schedule, box, moves = hybrid_gcmc_leg
    centre = min(set(moves.ligand_heavy) & set(hybrid.core))
    states = [s.to_dict() for s in schedule.states]
    on = None
    if gc:
        mu, volume = bulk_water_values("amber14/tip3p.xml")
        grand = replace(moves, attempts=1, batch_size=1, interval_ps=25.6, centre=int(centre), radius_nm=0.85,
                        temperature_K=298.15, excess_chemical_potential_kj_per_mol=4.184 * mu,
                        standard_volume_nm3=volume, ncmc={}, ghosts=np.empty(0, dtype=int))
        # A fully wet System, with different ghosts per replica supplied separately by window preparation.
        on = np.array([np.roll(moves.initial_on(), i) for i in range(len(states))])
        settings = dict(gcmc=grand, pressure_bar=None, barostat="none")
    else:
        swap = WaterSwapSpec(moves.waters, int(centre), 0.85, 25.6, float(np.linalg.det(box)))
        settings = dict(relocation=swap, barostat=barostat)
    spec = LegSpec("grandfep", mm.XmlSerializer.serialize(every), states, every.getNumParticles(),
                   protocol="hybrid", backend=backend, timestep_fs=4., steps_per_iteration=600,
                   grandfep_equilibration_steps=1200, seed=3, **settings)
    return spec, on


def _check_nv_water_context(ctx, barostat):
    # nv_openmm_plugin's constructors are Python functions. The actual classes are in its SWIG module.
    import nvplugin

    from cufep.sampling.water_swap import _leapfrog

    assert isinstance(ctx.getIntegrator(), nvplugin.LangevinMiddleIntegrator) and _leapfrog(ctx)
    assert ctx.getPlatform().getPropertyValue(ctx, "DeviceIndex") == "0"
    system = ctx.getSystem()
    forces = [system.getForce(i) for i in range(system.getNumForces())]
    assert sum(isinstance(f, nvplugin.NonbondedForce) for f in forces) == 1
    assert not any(isinstance(f, (mm.NonbondedForce, mm.MonteCarloBarostat)) for f in forces)
    assert sum(isinstance(f, nvplugin.MonteCarloBarostat) for f in forces) == (barostat == "isotropic")
    assert sum(isinstance(f, mm.MonteCarloMembraneBarostat) for f in forces) == (barostat == "membrane")


def _check_stock_water_trial(path, barostat):
    import openmm.unit as u

    live, trial = path.context, path.trial
    assert trial.getPlatform().getName() == "CUDA"
    for name in ("DeviceIndex", "Precision"):
        assert trial.getPlatform().getPropertyValue(trial, name) == live.getPlatform().getPropertyValue(live, name)
    assert isinstance(trial.getIntegrator(), mm.LangevinMiddleIntegrator)
    assert path.md.getStepSize().value_in_unit(u.femtosecond) == pytest.approx(4.)
    assert path.live_endpoints
    forces = trial.getSystem().getForces()
    assert sum(isinstance(f, mm.NonbondedForce) for f in forces) == 1
    assert not any(isinstance(f, mm.CMMotionRemover) for f in forces)
    assert sum(isinstance(f, mm.MonteCarloBarostat) for f in forces) == (barostat == "isotropic")
    assert sum(isinstance(f, mm.MonteCarloMembraneBarostat) for f in forces) == (barostat == "membrane")


@needs_plugin
@pytest.mark.cupotential
@pytest.mark.parametrize("gc", [False, True], ids=["swap", "gcncmc"])
def test_cupotential_water_trials_at_every_perturbation(hybrid_gcmc_leg, gc, stock_md_steps):
    """Compare both transfer slots, including a ghost-mask update while charge offsets are present."""
    from dataclasses import replace

    import openmm.unit as u

    from cufep.sampling.states import set_state
    from cufep.sampling.water_swap import endpoint_difference
    from cufep.sampling.worker import ReplicaWorker

    hybrid, every, schedule, box, moves = hybrid_gcmc_leg
    spec, _ = _grandfep_hybrid_spec(hybrid_gcmc_leg, gc, "cupotential", barostat="isotropic")
    kt = 8.31446261815324e-3 * spec.temperature_K
    box = box.copy()
    xyz = hybrid.positions
    if not gc:
        # Make room for the auxiliary rigid molecule without overlapping any of the existing sites.
        water = xyz[moves.waters[0]]
        new = water - water[0] + [box[0, 0] + 0.4, 1.6, 1.6]
        box[0, 0] += 0.8
        xyz = np.vstack((xyz, new))
    source = mm.XmlSerializer.clone(every)
    source.setDefaultPeriodicBoxVectors(*box)
    nb = next(f for f in source.getForces() if isinstance(f, mm.NonbondedForce))
    nb.setUseDispersionCorrection(not gc)
    spec = replace(spec, system_xml=mm.XmlSerializer.serialize(source))
    nb.setEwaldErrorTolerance(1e-6)
    reference = replace(spec, backend="openmm", precision="double", system_xml=mm.XmlSerializer.serialize(source))

    def measurements(config):
        worker = ReplicaWorker(config, 0, None)
        live = worker.context
        path = worker.gcmc.path if gc else worker.mover.mover
        if config.backend == "cupotential":
            _check_nv_water_context(live, spec.barostat)
            _check_stock_water_trial(path, spec.barostat)
        live.setPositions(hybrid.positions)
        set_state(live, schedule.states[len(schedule.states) // 2])
        path._start(box, xyz, np.zeros_like(xyz), True)
        if gc:
            mask = moves.initial_on()
            mask[0] = True  # the slot is switched only by its continuous parameters
            assert worker.gcmc.trial_switch.apply(mask) > 0
        energies, forces = [], []
        for k in range(81):
            path._switch(k)
            state = path.trial.getState(getEnergy=True, getForces=True)
            energies.append(state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole))
            forces.append(state.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer))
        if config.backend == "cupotential":
            # Compare the same physical endpoints on live and trial, including the change of mask
            # for insertion or the replacement of the original water by the auxiliary molecule.
            x = hybrid.positions
            y = x.copy()
            if gc:
                initial = mask.copy()
                initial[0] = False
                worker.gcmc.set_on(initial)
                delta = endpoint_difference(live, x, box, y, box, switch=worker.gcmc.switch, proposed=mask)
            else:
                y[moves.waters[0]] = xyz[-3:]
                delta = endpoint_difference(live, x, box, y, box)
            assert energies[-1] - energies[0] == pytest.approx(delta, abs=kt * EWALD_LEVEL_KT["cupotential"])
        worker.close()
        return np.array(energies), np.array(forces)

    ref_e, ref_f = measurements(reference)
    measured_e, measured_f = measurements(spec)
    assert np.isfinite([ref_e, measured_e]).all()
    np.testing.assert_allclose(measured_e, ref_e, rtol=PLUGIN_ENERGY_LEVEL)
    # Also compare differences. A missing charge offset could hide in the total energy of the water box.
    np.testing.assert_allclose(measured_e - measured_e[0], ref_e - ref_e[0],
                               rtol=0., atol=kt * EWALD_LEVEL_KT["cupotential"])
    relative = np.linalg.norm(measured_f - ref_f, axis=(1, 2)) / np.linalg.norm(ref_f, axis=(1, 2))
    assert np.all(relative < PLUGIN_FORCE_LEVEL), relative
    assert sum(stock_md_steps) == 0


@needs_plugin
@pytest.mark.cupotential
def test_cupotential_reverses_all_eighty_interacting_perturbations(stock_md_steps):
    from conftest import check_ncmc_round_trip

    check_ncmc_round_trip(get_backend("cupotential"), position_tol=1e-5, velocity_tol=5e-4, work_tol=1e-3)
    assert sum(stock_md_steps) == 2 * 3160


def _ideal_water_move(gc, monkeypatch):
    """Two basis responses of an isolated oscillator, omega*dt = 1.2, alongside ideal rigid waters."""
    import openmm.unit as u

    from cufep.sampling.gcmc import GcmcSpec
    from cufep.sampling.gcncmc import GrandCanonicalMover
    from cufep.sampling.water_swap import WaterSwapMover

    system = mm.System()
    system.setDefaultPeriodicBoxVectors(*(3.2 * np.eye(3)))
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.PME)
    nb.setEwaldErrorTolerance(5e-4)
    nb.setCutoffDistance(.9)
    nb.setUseDispersionCorrection(False)
    masses = np.array([1., 1., 16., 1., 1., 16., 1., 1.])
    for mass in masses:
        system.addParticle(float(mass))
        nb.addParticle(0., .3, 0.)
    shape = np.array([[0., 0., 0.], [.096, 0., 0.], [0., .096, 0.]])
    waters = np.arange(2, 8).reshape(2, 3)
    for water in waters.tolist():
        for a, b in ((0, 1), (0, 2), (1, 2)):
            system.addConstraint(water[a], water[b], np.linalg.norm(shape[a] - shape[b]))
            nb.addException(water[a], water[b], 0., 1., 0.)
    system.addForce(nb)
    spring = mm.CustomExternalForce("0.5*90000*(x-1)^2")
    for i in range(2):
        spring.addParticle(i, [])
    system.addForce(spring)
    backend = get_backend("cupotential")
    md = backend.make_integrator(300 * u.kelvin, 0 / u.picosecond, 4 * u.femtosecond, seed=8)
    md.setComFrequency(0)  # the oscillator must exchange no momentum with the water
    live = backend.make_context(backend.prepare_system(system, 0), md, 0)
    xyz = np.vstack(([1.125, .5, .5], [1., .8, .5], shape + [1.4, .5, .5], shape + [2.4, .5, .5]))
    v = np.zeros_like(xyz)
    # omega * amplitude = 37.5 nm/ps. The two initial on-step velocities are 0 and 0.8 times this.
    v[:2, 0] = (22.5, 30.)
    live.setPositions(xyz)
    live.setVelocities(v)
    if gc:
        moves = GcmcSpec(waters=waters, ligand=np.array([0]), ligand_heavy=np.array([0]), centre=0, radius_nm=.85,
                         charge=np.zeros(8), epsilon=np.zeros(8), sigma=np.full(8, .3),
                         mass=masses, cutoff_nm=.9, softcore_alpha=.5, softcore_b=1, temperature_K=300.,
                         interval_ps=25.6, attempts=1, batch_size=1,
                         excess_chemical_potential_kj_per_mol=0., standard_volume_nm3=.03,
                         ghosts=np.array([1]), ncmc={})
        mover = GrandCanonicalMover(moves, live, 9, mm.XmlSerializer.serialize(system), 4.,
                                    friction_per_ps=0., backend=backend, device=0)
        path = mover.path
    else:
        path = mover = WaterSwapMover(live, waters, 0, 300., 9, friction_per_ps=0., trial_source=system,
                                      trial_backend=backend, device=0)
        monkeypatch.setattr(path, "_anchor", lambda *args: np.array([1., 1.9, 1.9]))
    # Isolate the oscillator from randomness of the new site. Seed 1 selects a full-box insertion
    # or an outward swap. Both have acceptance probability 1 in this ideal system.
    mover.rng = np.random.default_rng(1)
    monkeypatch.setattr(path, "_water_velocity", lambda rotation: np.zeros((3, 3)))
    _check_nv_water_context(live, "none")
    _check_stock_water_trial(path, "none")
    return live, mover, path


@needs_plugin
@pytest.mark.cupotential
@pytest.mark.parametrize("gc", [False, True], ids=["swap", "gcncmc"])
def test_cupotential_first_step_across_an_accepted_water_move(gc, monkeypatch, stock_md_steps):
    """The half-step kinetic temperature is constant with zero friction. Supplying on-step velocities
    at the first kick would give 2.08 times that value. Check the actual first trial and live steps.
    """
    import openmm.unit as u

    live, mover, path = _ideal_water_move(gc, monkeypatch)
    md = live.getIntegrator()

    def temperature_ratio(ctx):
        state = ctx.getState(getVelocities=True)
        half = state.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond)
        return np.sum(half[:2, 0] ** 2) / 37.5**2

    first = []
    advance = type(path.md).step

    def observe(integrator, n):
        if integrator is path.md and not first:
            advance(integrator, 1)
            first.append(temperature_ratio(path.trial))
            n -= 1
        advance(integrator, n)

    monkeypatch.setattr(type(path.md), "step", observe)
    md.step(1)
    before = temperature_ratio(live)
    if gc:
        result = mover.attempt(None)
        assert result["insertions_accepted"] == 1
        work = result["trial"][2]
    else:
        result = mover.attempt()
        assert result.accepted
        work = result.work_kj_mol
    # The oscillator changes potential energy during propagation, but not at any perturbation.
    # Its trial endpoint terms must cancel against those measured in the live Context.
    assert work == pytest.approx(0., abs=1e-3)
    md.step(1)
    assert len(first) == 1
    assert sum(stock_md_steps) == 3160
    np.testing.assert_allclose([before, first[0], temperature_ratio(live)], 1., rtol=PLUGIN_FORCE_LEVEL)


@needs_plugin
@pytest.mark.cupotential
@pytest.mark.parametrize("gc", [False, True], ids=["swap", "gcncmc"])
def test_cupotential_rejects_a_nonfinite_water_trial_and_keeps_both_contexts(gc, monkeypatch):
    """A NaN on stock CUDA must reject only this proposal. Never give a nonfinite position to the plugin."""
    import openmm.unit as u

    from cufep.sampling.water_swap import REASONS

    live, mover, path = _ideal_water_move(gc, monkeypatch)

    def snapshot():
        state = live.getState(getPositions=True, getVelocities=True)
        return (state.getPositions(asNumpy=True).value_in_unit(u.nanometer),
                state.getVelocities(asNumpy=True).value_in_unit(u.nanometer / u.picosecond),
                state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))

    before = snapshot()
    if gc:
        mask = mover.on
    advance = path.md.step

    def diverge(steps):
        advance(steps)
        x = path.trial.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
        x[0] = np.nan
        path.trial.setPositions(x)

    with monkeypatch.context() as patch:
        patch.setattr(path.md, "step", diverge)
        if gc:
            trial = mover.attempt(None)["trial"]
            assert not trial[1] and REASONS[trial[7]] == "nonfinite work"
            np.testing.assert_array_equal(mover.on, mask)
            np.testing.assert_array_equal(mover.switch.on, mask)
        else:
            result = mover.attempt()
            assert not result.accepted and result.reason == "nonfinite work"
    for initial, final in zip(before, snapshot(), strict=True):
        np.testing.assert_array_equal(initial, final)
    # Repeat the same proposal with the same two Contexts and a finite trajectory.
    mover.rng = np.random.default_rng(1)
    if gc:
        assert mover.attempt(None)["insertions_accepted"] == 1
    else:
        assert mover.attempt().accepted
    live.getIntegrator().step(1)
    assert all(np.isfinite(column).all() for column in snapshot())


def _mps_pids(command):
    import subprocess

    from cufep.mps import CONTROL

    result = subprocess.run([CONTROL], input=command + "\n", text=True, capture_output=True, check=True, timeout=60)
    return {int(pid) for pid in result.stdout.split() if pid.isdigit()}


@needs_cuda
@pytest.mark.parametrize("backend", [
    "openmm", pytest.param("cupotential", marks=[needs_plugin, pytest.mark.cupotential]),
])
@pytest.mark.parametrize("gc", [False, True])
def test_grandfep_hybrid_water_clock(tmp_path, hybrid_gcmc_leg, gc, backend):
    """Full 4 fs switches on CUDA, with two cuPotential workers sharing one GPU under MPS."""
    from cufep import mps

    hybrid, every, schedule, box, moves = hybrid_gcmc_leg
    spec, on = _grandfep_hybrid_spec(hybrid_gcmc_leg, gc, backend)
    # As for a production edge, relax the newly solvated coordinates before 4 fs MD.
    relaxed = minimised_on_stock_openmm(every, hybrid.positions, box, schedule.states[spec.n_states // 2])
    daemon = None
    lines = []
    if backend == "cupotential":
        assert spec.integrator == "nv"
        # The sampler spawns fresh processes. Start a private daemon before either touches CUDA.
        devices = [0, 0]
        daemon = mps.start(out_dir=tmp_path)
        assert daemon is not None
    else:
        devices = [0, 1] if _gpu_count() >= 2 else [0]
    try:
        with ReplicaExchangeSampler(spec, tmp_path, devices=devices, log=lines.append) as sampler:
            sampler.initialize(relaxed, box, water_on=on)
            sampler.run(2, checkpoint_stride=1)
            assert sampler.restarts == 0
            if daemon is not None:
                workers = {worker.proc.pid for worker in sampler.workers}
                assert len(workers) == 2
                assert any(workers <= _mps_pids(f"get_client_list {pid}") for pid in _mps_pids("get_server_list"))
    finally:
        if daemon is not None:
            daemon.stop()
    engine = "openmm NCMC " + ("GCNCMC" if gc else "Water-Swap")
    assert any(f"{backend}/CUDA" in line and engine in line for line in lines), lines
    data = read_samples(tmp_path)
    conditions = data["attrs"]["conditions"]
    assert (conditions["backend"], conditions["integrator"]) == (backend, spec.integrator)
    trials = data["ncmc"]
    valid = np.isfinite(trials[..., 0])
    assert (valid.sum(axis=(0, 2)) == (2 if gc else 3)).all()
    assert np.isfinite(trials[valid][:, 3:]).all() and (trials[valid][:, 5] == 3160).any()
    assert np.isfinite(data["u"][np.arange(2)[:, None], np.arange(spec.n_states), data["states"]]).all()
    if gc:
        np.testing.assert_allclose(data["volume"], np.linalg.det(box), rtol=1e-6)
        assert (np.abs(data["active_waters"][0] - on.sum(axis=1)) <= 1).all()
    else:
        assert (data["active_waters"] == len(moves.waters)).all()


# ------------------------------------------------------------------------- the restraint on the receptor
@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_the_receptor_restraint_of_the_context_is_the_one_of_the_positions(backend):
    """The restraint on the conformation of the receptor (a force of collective variables) on both backends:
    after dynamics with it, its energy in the Context is the one the positions give, at every strength, with
    the peptide it acts on written a cell away, and inside its flat bottom it is zero."""
    import openmm.unit as u
    from conftest import build_dipeptides_in_water

    from cufep.alchemy.receptor_restraint import LAMBDA_RECEPTOR, RECEPTOR_GROUP, ReceptorRestraint

    system, top, pos, box, ligand, other = build_dipeptides_in_water(box_nm=3.2)
    atoms = list(top.atoms())
    names = {(a.residue.chain.index, a.residue.name, a.name): a.index for a in atoms}
    heavy = [i for i in other if atoms[i].element.symbol != "H"]
    pairs = tuple((heavy[i], heavy[j]) for i in range(len(heavy)) for j in range(i + 2, len(heavy), 3))
    phi = tuple(names[0, residue, atom] for residue, atom in (("ACE", "C"), ("ALA", "N"), ("ALA", "CA"), ("ALA", "C")))
    psi = tuple(names[0, residue, atom] for residue, atom in (("ALA", "N"), ("ALA", "CA"), ("ALA", "C"), ("NME", "N")))
    probe = ReceptorRestraint(pairs, (0.0,) * len(pairs), (phi, psi), (0.0, 0.0), (1, 2), boundary=0.0, k=0.0)
    d, a = probe.features(pos, box)
    # a reference a little off the start, and a boundary so near that the dynamics leaves the flat bottom
    restraint = ReceptorRestraint(pairs, tuple(float(v) + 0.03 for v in d[0]), (phi, psi),
                                  tuple(float(v) + 0.4 for v in a[0]), (1, 2), boundary=0.05, k=40.0)
    assert float(restraint.q(pos, box)[0]) > 0.05
    system.addForce(restraint.create_force(group=RECEPTOR_GROUP))
    be = get_backend(backend)
    integ = be.make_integrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds, seed=3)
    ctx = be.make_context(be.prepare_system(system), integ, 0)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx.setPositions(pos)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)

    def of_context() -> tuple[float, np.ndarray, np.ndarray]:
        state = ctx.getState(getEnergy=True, getPositions=True, groups={RECEPTOR_GROUP})
        return (state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
                np.asarray(state.getPositions(asNumpy=True).value_in_unit(u.nanometer)),
                np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer)))

    seen = []
    for _ in range(4):
        integ.step(100)
        for eta in (1.0, 0.25):
            ctx.setParameter(LAMBDA_RECEPTOR, eta)
            energy, now, cell = of_context()
            w = float(restraint.energy(now, cell)[0])
            assert energy == pytest.approx(eta * w, rel=2e-4, abs=2e-3)
        ctx.setParameter(LAMBDA_RECEPTOR, 1.0)
        seen.append(w)
    assert max(seen) > 0.1 and np.all(np.isfinite(seen))
    # the peptide a cell further
    energy, now, cell = of_context()
    moved = now.copy()
    moved[other] += cell[0]
    ctx.setPositions(moved)
    assert of_context()[0] == pytest.approx(energy, rel=2e-4, abs=2e-3)
    # a boundary the peptide is inside of: no energy
    wide = ReceptorRestraint(pairs, restraint.distances, (phi, psi), restraint.angles, (1, 2), boundary=50.0, k=40.0)
    system2, *_rest = build_dipeptides_in_water(box_nm=3.2)
    system2.addForce(wide.create_force(group=RECEPTOR_GROUP))
    ctx2 = be.make_context(be.prepare_system(system2),
                           be.make_integrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds, seed=4), 0)
    ctx2.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx2.setPositions(now)
    state = ctx2.getState(getEnergy=True, groups={RECEPTOR_GROUP})
    assert state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) == 0.0


@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_the_energies_of_the_states_that_confine_the_receptor_match_setting_each_state(backend):
    """The protocol of the legs that switch the restraint on the receptor on (``cufep.sampling.confine``), on both
    backends: after dynamics in a window in which the restraint is half on, the evaluation of all state energies
    equals switching the Context to each state, and the state it was in is the one it is left in."""
    import openmm.unit as u
    from conftest import build_dipeptides_in_water

    from cufep.alchemy.receptor_restraint import LAMBDA_RECEPTOR, RECEPTOR_GROUP, ReceptorRestraint
    from cufep.engine.protocol import make_state_evaluator, stage_state
    from cufep.sampling.states import set_state

    system, top, pos, box, _ligand, other = build_dipeptides_in_water(box_nm=3.2)
    atoms = list(top.atoms())
    heavy = [i for i in other if atoms[i].element.symbol != "H"]
    pairs = tuple((heavy[i], heavy[j]) for i in range(len(heavy)) for j in range(i + 2, len(heavy), 3))
    probe = ReceptorRestraint(pairs, (0.0,) * len(pairs), (), (), (), boundary=0.0, k=0.0)
    d, _a = probe.features(pos, box)
    restraint = ReceptorRestraint(pairs, tuple(float(v) + 0.04 for v in d[0]), (), (), (), boundary=0.05, k=60.0)
    system.addForce(restraint.create_force(group=RECEPTOR_GROUP))
    states = [stage_state("confine", lam) for lam in (0.0, 0.25, 0.5, 0.75, 1.0)]
    be = get_backend(backend)
    integ = be.make_integrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds, seed=3)
    ctx = be.make_context(be.prepare_system(system), integ, 0)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx.setPositions(pos)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
    set_state(ctx, states[2])
    integ.step(250)
    kt = 8.31446261815324e-3 * 300.0
    red = make_state_evaluator(ctx, states, 300.0, None).reduced_potentials(restore=states[2])[0]
    assert ctx.getParameter(LAMBDA_RECEPTOR) == 0.5 and np.all(np.isfinite(red))
    direct = []
    for state in states:
        set_state(ctx, state)
        direct.append(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) / kt)
    direct = np.array(direct)
    # the restraint is on where the dynamics left the peptide (the difference between the ends is its energy)
    assert (red[-1] - red[0]) * kt > 0.1
    assert np.max(np.abs((red - red[0]) - (direct - direct[0]))) < 0.02            # kT, single-precision energies


# ---- restraints.coordinates: spherical_euler (issue #34, stage 3A). Written without a GPU: not run yet -----------

@pytest.fixture(scope="module")
def euler_leg():
    """The two dipeptides on a synchronous path with REST2: the ligand is restrained to the other peptide in the
    spherical coordinates and Euler angles of LDDM (``restraints.coordinates: spherical_euler``): a force of
    twenty least-squares rotations and three components of a vector between centres of mass."""
    import dataclasses

    import openmm.unit as u
    from conftest import build_dipeptides_in_water

    from cufep.alchemy.lddm import SphericalEulerRestraint
    from cufep.alchemy.paths import LegPath
    from cufep.alchemy.schedule import schedule_from_windows

    system, top, pos, box, ligand, other = build_dipeptides_in_water(box_nm=3.2)
    atoms = list(top.atoms())
    heavy = lambda molecule: tuple(i for i in molecule if atoms[i].element.symbol != "H")            # noqa: E731
    masses = np.array([system.getParticleMass(i).value_in_unit(u.dalton) for i in range(system.getNumParticles())])
    host, guest = heavy(other), heavy(ligand)
    probe = SphericalEulerRestraint(host, guest, masses[list(host)], masses[list(guest)], pos[list(host)],
                                    pos[list(guest)])
    names = ("r0", "polar_theta0", "polar_phi0", "euler_theta0", "euler_phi0", "euler_psi0")
    restraint = dataclasses.replace(probe, **dict(zip(names, (float(v) + 0.05 for v in probe.values(pos)),
                                                      strict=True)))
    path = LegPath("complex", "synchronous")
    alch = make_alchemical_system(system, ligand, rest2=True, rest2_atoms=other[:12])
    alch.system.addForce(restraint.create_force(parts=path.restraint_in_parts, particles=system.getNumParticles()))
    windows = {"discharge": [0.0, 0.5, 1.0], "vanish": [0.0, 0.2, 0.5, 0.8, 1.0]}
    schedule = schedule_from_windows(list(path.stages), windows, windows, rest2_scale=2.0, path=path)
    assert len(schedule.states) == 7 and 0.0 < schedule.states[3].lambda_restraints < 1.0
    return alch, schedule, pos, box, ligand, restraint


@needs_cuda
@pytest.mark.parametrize("backend", ["openmm", pytest.param("cupotential", marks=needs_plugin)])
def test_the_restraint_in_spherical_coordinates_and_euler_angles_is_that_of_numpy_on_a_gpu(euler_leg, backend):
    """The force of the six coordinates of LDDM on a GPU backend, after dynamics in a window where it is partly
    on: the evaluation of all state energies equals switching the Context to each state; the energy of the
    restraint and its forces are those the positions give (the force on the GPU against numpy, whose derivative
    is checked against finite differences in the unit tests); the receptor atoms and the ligand are one molecule;
    and a ligand written one cell further has the same energies."""
    import openmm.unit as u

    from cufep.alchemy.factory import RESTRAINT_GROUP
    from cufep.alchemy.lddm import energy_in_cell
    from cufep.alchemy.lrc import minimum_image
    from cufep.sampling.states import set_state

    alch, schedule, pos, box, ligand, restraint = euler_leg
    be = get_backend(backend)
    integ = be.make_integrator(300 * u.kelvin, 1 / u.picosecond, 2 * u.femtoseconds, seed=3)
    ctx = be.make_context(be.prepare_system(alch.system), integ, 0)
    ctx.setPeriodicBoxVectors(*[mm.Vec3(*r) for r in box])
    ctx.setPositions(pos)
    ctx.setVelocitiesToTemperature(300 * u.kelvin, 5)
    set_state(ctx, schedule.states[3])
    integ.step(250)
    kt = 8.31446261815324e-3 * 300.0
    together = [set(m) for m in ctx.getMolecules() if restraint.host_atoms[0] in m]
    assert len(together) == 1 and set(restraint.guest_atoms) <= together[0]

    def energies():
        red = StateEnergyEvaluator(ctx, schedule.states, 300.0, None).reduced_potentials(restore=schedule.states[3])[0]
        direct = []
        for state in schedule.states:
            set_state(ctx, state)
            direct.append(ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole) / kt)
        set_state(ctx, schedule.states[3])
        return red, np.array(direct)

    red, direct = energies()
    assert np.all(np.isfinite(red))
    assert np.max(np.abs((red - red[0]) - (direct - direct[0]))) < 0.02         # kT, single-precision energies
    set_state(ctx, schedule.states[-1])                # the decoupled end: the whole restraint
    state = ctx.getState(getEnergy=True, getForces=True, getPositions=True, groups={RESTRAINT_GROUP})
    now = np.asarray(state.getPositions(asNumpy=True).value_in_unit(u.nanometer))
    cell = np.asarray(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(u.nanometer))
    on_gpu = state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
    assert on_gpu > 0.1 and on_gpu == pytest.approx(energy_in_cell(restraint, now, cell), rel=1e-4, abs=5e-3)
    # the forces: of the configuration with the ligand in the image next to the receptor atoms
    whole = now.copy()
    host, guest = list(restraint.host_atoms), list(restraint.guest_atoms)
    apart = (np.average(whole[guest], axis=0, weights=restraint.guest_weights)
             - np.average(whole[host], axis=0, weights=restraint.host_weights))
    whole[guest] += minimum_image(apart[None], cell)[0] - apart
    energy, gradient = restraint.energy_and_gradient(whole)
    assert energy == pytest.approx(on_gpu, rel=1e-4, abs=5e-3)
    forces = state.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)
    np.testing.assert_allclose(forces, -gradient, rtol=1e-3, atol=1e-3 * np.abs(gradient).max())
    set_state(ctx, schedule.states[3])
    # the ligand one cell further: the vector between the centres of mass is between the nearest images
    moved = now.copy()
    moved[ligand] += cell[0]
    ctx.setPositions(moved)
    red_moved, direct_moved = energies()
    assert np.max(np.abs((red_moved - red_moved[0]) - (red - red[0]))) < 0.02
    assert np.max(np.abs((direct_moved - direct_moved[0]) - (direct - direct[0]))) < 0.02


def _held_after_a_stock_context(queue) -> None:
    """In a process of its own: the GPUs on which nvidia-smi lists the process after it destroyed a Context of stock
    OpenMM on GPU 0, then after release_runtime_contexts, and whether a Context made after that integrates."""
    import gc
    import os
    import subprocess

    import openmm.app as app
    import openmm.unit as u

    from cufep.backends.base import own_this_process, release_runtime_contexts

    own_this_process()                     # (a process of cuFEP, as a job of the scheduler is)

    def listed() -> list[str]:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.splitlines()
        return sorted(line.split(", ")[1] for line in out if line.split(", ")[0] == str(os.getpid()))

    ff = app.ForceField("amber14/tip3p.xml")
    modeller = app.Modeller(app.Topology(), [])
    modeller.addSolvent(ff, boxSize=mm.Vec3(2.5, 2.5, 2.5) * u.nanometer)
    system = ff.createSystem(modeller.topology, nonbondedMethod=app.PME, nonbondedCutoff=0.9 * u.nanometer,
                             constraints=app.HBonds)
    stock = get_backend("openmm", platform="CUDA", precision="mixed")

    def run() -> float:
        integrator = mm.LangevinMiddleIntegrator(300 * u.kelvin, 1 / u.picosecond, 0.002 * u.picoseconds)
        context = stock.make_context(stock.prepare_system(system), integrator, 0)
        context.setPositions(modeller.positions)
        integrator.step(10)
        return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)

    run()
    gc.collect()
    after_destroy = listed()
    released = release_runtime_contexts()
    after_release = listed()
    energy = run()
    gc.collect()
    queue.put({"after_destroy": after_destroy, "released": released, "after_release": after_release,
               "energy": energy, "at_the_end": listed()})


@needs_cuda
def test_a_process_that_destroyed_a_stock_context_holds_no_gpu_after_the_release():
    """Issue #37 (spikes/m71_context_on_gpu_zero.py): stock OpenMM leaves the primary context of the CUDA runtime on
    GPU 0 when a process destroys its first Context, and a process of a leg kept it through its production, which
    kept GPU 0 from new clients of the MPS server after a fatal GPU error there. After release_runtime_contexts the
    process holds no GPU, and a Context made after it integrates."""
    import math
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    process = ctx.Process(target=_held_after_a_stock_context, args=(queue,))
    process.start()
    seen = queue.get(timeout=600)
    process.join(60)
    assert seen["after_destroy"] and seen["released"] == [0], seen
    assert seen["after_release"] == [] and seen["at_the_end"] == [] and math.isfinite(seen["energy"]), seen
