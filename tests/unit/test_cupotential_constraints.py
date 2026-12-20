"""The constraints the integrator of the cuPotential plugin cannot solve are found before a run.

The ``LangevinMiddleIntegrator`` of NVIDIA's plugin 0.3.5 solves only SETTLE and SHAKE clusters and refuses, when its
Context is created, a System with a constraint that needs CCMA; a plugin built from ``ytworks/cuPotential`` runs such
a System. ``CuPotentialBackend.check_system`` counts those constraints by the plugin's rule and asks the installed
plugin whether it solves them, so that a leg goes to its fallback before the run where the plugin cannot run it, and
only there (review of b5f706b: four particles chained by three equal constraints passed the check, and cuPotential
was chosen for them)."""
from __future__ import annotations

import os
import subprocess

import openmm as mm
import openmm.app as app
import openmm.unit as u
import pytest

import cufep.backends.cupotential as cupotential
from cufep.backends.base import MPS_NOT_READY, BackendError
from cufep.backends.cupotential import (
    MIN_BOX_CUTOFF_RATIO,
    REQUIRED_EWALD_TOLERANCE,
    SOLVES_CCMA_ENV,
    CcmaRefused,
    CuPotentialBackend,
    constraints_needing_ccma,
    integrator_solves_ccma,
)

C, H, D, O = 12.011, 1.008, 2.014, 15.999
CH, OH, HH = 0.109, 0.09572, 0.15139


def pme_system(masses, constraints, cutoff_nm: float = 1.0) -> mm.System:
    """Particles with ``masses`` and ``constraints`` (atom, atom, nm) in a PME System the plugin takes otherwise."""
    system = mm.System()
    nonbonded = mm.NonbondedForce()
    nonbonded.setNonbondedMethod(mm.NonbondedForce.PME)
    nonbonded.setCutoffDistance(cutoff_nm)
    nonbonded.setEwaldErrorTolerance(REQUIRED_EWALD_TOLERANCE)
    for m in masses:
        system.addParticle(m)
        nonbonded.addParticle(0.0, 0.3, 0.0)
    for a, b, length in constraints:
        system.addConstraint(a, b, length)
    system.addForce(nonbonded)
    edge = MIN_BOX_CUTOFF_RATIO * cutoff_nm + 0.2
    system.setDefaultPeriodicBoxVectors(mm.Vec3(edge, 0, 0), mm.Vec3(0, edge, 0), mm.Vec3(0, 0, edge))
    return system


CHAIN = ([C] * 4, [(0, 1, 0.15), (1, 2, 0.15), (2, 3, 0.15)])
CASES = {
    # the reviewer's System: a chain is no SETTLE triangle and no star
    "chain of four atoms, three equal constraints": (*CHAIN, 3),
    "methyl, equal lengths and masses (SHAKE)": ([C, H, H, H], [(0, 1, CH), (0, 2, CH), (0, 3, CH)], 0),
    "methyl, lengths 1e-9 apart (SHAKE)": ([C, H, H, H], [(0, 1, CH), (0, 2, CH), (0, 3, CH * (1 + 1e-9))], 0),
    "methyl, lengths 1e-7 apart": ([C, H, H, H], [(0, 1, CH), (0, 2, CH), (0, 3, CH * (1 + 1e-7))], 3),
    "methyl with one deuterium": ([C, H, H, D], [(0, 1, CH), (0, 2, CH), (0, 3, CH)], 3),
    "four outer atoms": ([C, H, H, H, H], [(0, 1, CH), (0, 2, CH), (0, 3, CH), (0, 4, CH)], 4),
    "rigid water (SETTLE)": ([O, H, H], [(0, 1, OH), (0, 2, OH), (1, 2, HH)], 0),
    "triangle with three lengths": ([O, H, H], [(0, 1, OH), (0, 2, OH * 1.01), (1, 2, HH)], 3),
}


class _Plugin:
    """The installed plugin as ``integrator_solves_ccma`` gives it: what it answers (an exception is raised), how
    often it was asked and on which GPU each time."""

    def __init__(self, solves) -> None:
        self.solves, self.asked, self.devices = solves, 0, []

    def __call__(self, log=None, device_index=None) -> bool:
        self.asked += 1
        self.devices.append(device_index)
        if isinstance(self.solves, Exception):
            raise self.solves
        return self.solves


@pytest.fixture
def plugin(monkeypatch):
    """A plugin that refuses constraints that need CCMA, as NVIDIA's 0.3.5; a test sets ``plugin.solves``."""
    answer = _Plugin(False)
    monkeypatch.setattr(cupotential, "integrator_solves_ccma", answer)
    return answer


@pytest.mark.parametrize("name", list(CASES))
def test_the_constraints_that_need_ccma_are_counted_and_refused_where_the_plugin_cannot_solve_them(name, plugin):
    masses, constraints, expected = CASES[name]
    system = pme_system(masses, constraints)
    assert constraints_needing_ccma(system) == expected
    if expected:
        with pytest.raises(BackendError, match=f"{expected} constraint.*CCMA"):
            CuPotentialBackend.check_system(system)
        plugin.solves = True
        CuPotentialBackend.check_system(system)                  # a plugin that solves them takes the System
        assert plugin.asked == 2
    else:
        CuPotentialBackend.check_system(system)
        assert plugin.asked == 0                                 # asked only of a System that has such constraints


def test_the_stock_integrator_of_the_comparisons_is_not_refused_for_constraints_that_need_ccma(monkeypatch, plugin):
    """Review of 8309f92 (P2): the backend refused constraints that need CCMA whatever its integrator; its stock
    integrator, which the comparisons of the backends use, solves them. The nonbonded force and the box are still
    checked for both; the constraints only for the integrator of the plugin, which a configuration runs."""
    chain = pme_system(*CHAIN)
    CuPotentialBackend.check_system(chain, "stock")
    assert plugin.asked == 0
    with pytest.raises(BackendError, match="3 constraint.*CCMA"):
        CuPotentialBackend.check_system(chain, "nv")
    seen = []

    def check(system, integrator="nv", device_index=None):
        seen.append(integrator)
        raise BackendError("checked")

    monkeypatch.setattr(cupotential, "_load", lambda: object())
    monkeypatch.setattr(CuPotentialBackend, "check_system", staticmethod(check))
    for kind in ("nv", "stock"):
        backend = CuPotentialBackend.__new__(CuPotentialBackend)
        backend.integrator_kind, backend.box_safety = kind, None
        with pytest.raises(BackendError, match="checked"):
            backend.prepare_system(chain)
    assert seen == ["nv", "stock"]


def test_a_leg_whose_constraints_need_ccma_goes_to_the_fallback_only_where_the_plugin_cannot_solve_them(monkeypatch,
                                                                                                         plugin):
    """The reviewer's case through ``_choose_backend``: stock OpenMM with ``backend.fallback: openmm``, a stop with
    the reason with ``none``; with a plugin that solves those constraints the leg stays on cuPotential. A plugin
    that could not be asked does not run the leg either, and the note says why."""
    from cufep.config.schema import Config
    from cufep.workflow import WorkflowError, _choose_backend

    monkeypatch.setattr(CuPotentialBackend, "available", staticmethod(lambda: (True, "")))
    system = pme_system(*CHAIN)
    inputs = {"system": {"protein": "p.pdb", "ligand": "l.sdf"}}
    name, notes = _choose_backend(Config.model_validate(inputs), system, lambda m: None)
    assert name == "openmm" and "3 constraint" in notes[0] and "CCMA" in notes[0]
    with pytest.raises(WorkflowError, match="CCMA"):
        _choose_backend(Config.model_validate({**inputs, "backend": {"fallback": "none"}}), system, lambda m: None)
    plugin.solves = True
    assert _choose_backend(Config.model_validate(inputs), system, lambda m: None) == ("cupotential", [])
    plugin.solves = BackendError("whether the integrator solves them could not be asked of it (no GPU)")
    name, notes = _choose_backend(Config.model_validate(inputs), system, lambda m: None)
    assert name == "openmm" and "could not be asked" in notes[0]


def test_rigid_tip3p_water_is_settle(plugin):
    forcefield = app.ForceField("amber14/tip3p.xml")
    modeller = app.Modeller(app.Topology(), [])
    modeller.addSolvent(forcefield, boxSize=mm.Vec3(3.2, 3.2, 3.2) * u.nanometer)
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.PME, nonbondedCutoff=1.0 * u.nanometer,
                                     constraints=app.HBonds, rigidWater=True,
                                     ewaldErrorTolerance=REQUIRED_EWALD_TOLERANCE)
    assert system.getNumConstraints() == 3 * modeller.topology.getNumResidues() > 0
    assert constraints_needing_ccma(system) == 0
    CuPotentialBackend.check_system(system)
    assert plugin.asked == 0


def test_bonds_to_hydrogen_of_a_peptide_are_shake_and_all_bonds_need_ccma(dipeptides_in_water, plugin):
    """Two alanine dipeptides in TIP3P, made as cuFEP makes a System (hydrogen mass 3 amu): with
    ``constraints: hbonds`` (the default) every constraint is a SETTLE or SHAKE cluster, with ``allbonds`` the
    bonded heavy atoms need CCMA."""
    from cufep.prep.forcefield import SystemSpec, create_system

    topology = dipeptides_in_water[1]
    forcefield = app.ForceField("amber14/protein.ff14SB.xml", "amber14/tip3p.xml")
    cutoff = topology.getUnitCellDimensions()[0].value_in_unit(u.nanometer) / MIN_BOX_CUTOFF_RATIO - 0.05
    hbonds = create_system(forcefield, topology, SystemSpec(cutoff_nm=cutoff, constraints="hbonds"))
    assert constraints_needing_ccma(hbonds) == 0
    CuPotentialBackend.check_system(hbonds)
    assert plugin.asked == 0
    allbonds = create_system(forcefield, topology, SystemSpec(cutoff_nm=cutoff, constraints="allbonds"))
    count = constraints_needing_ccma(allbonds)
    assert count > 0
    with pytest.raises(BackendError, match=f"{count} constraint.*CCMA"):
        CuPotentialBackend.check_system(allbonds)


# ---- how the plugin is asked ---------------------------------------------------------------------------------
@pytest.fixture
def unasked(monkeypatch):
    """No answer of the plugin kept, in this process or in its environment; what a test leaves there is removed."""
    import cufep.backends.base as base

    monkeypatch.setattr(cupotential, "_SOLVES_CCMA", None)
    monkeypatch.setenv(SOLVES_CCMA_ENV, "")
    monkeypatch.delenv(SOLVES_CCMA_ENV)
    monkeypatch.setattr(base, "live_contexts", lambda: 0)       # (Contexts other tests of this process keep)


def asking(monkeypatch, *ends) -> list:
    """The processes that ask the plugin end in turn as ``ends`` ((status, what it said)); returns their commands."""
    commands = []
    really_run = subprocess.run

    def run(command, **kwargs):
        if "_ccma_probe" not in str(command):                   # (a module that asks the machine as it is imported)
            return really_run(command, **kwargs)
        status, said = ends[len(commands)]
        commands.append(command)
        return subprocess.CompletedProcess(command, status, stdout="", stderr=said)

    monkeypatch.setattr(subprocess, "run", run)
    return commands


def test_the_process_that_asks_tells_a_refusal_for_the_constraints_from_every_other_end(monkeypatch):
    """The Context of a System with constraints that need CCMA, made with the integrator of the plugin: made, or
    refused for those constraints as NVIDIA's 0.3.5 does; any other failure is no answer."""
    made = []

    def refuse(self, system, integrator, device_index=None):
        made.append(constraints_needing_ccma(system))
        raise mm.OpenMMException("LangevinMiddleIntegrator does not support 3 constraint(s) that require CCMA "
                                 "(only SETTLE and SHAKE constraints are implemented).")

    def fail(self, system, integrator, device_index=None):
        raise mm.OpenMMException("No compatible CUDA device is available")

    def fail_naming_them(self, system, integrator, device_index=None):
        raise mm.OpenMMException("out of memory for the 3 constraint(s) that require CCMA")

    monkeypatch.setattr(CuPotentialBackend, "converted", lambda self, system: system)
    monkeypatch.setattr(CuPotentialBackend, "make_integrator", lambda self, *a, **k: mm.VerletIntegrator(0.002))
    monkeypatch.setattr(CuPotentialBackend, "make_context", refuse)
    assert cupotential._ccma_probe() == cupotential._PROBE_REFUSED and made == [3]
    monkeypatch.setattr(CuPotentialBackend, "make_context", lambda self, system, integrator, device=None: object())
    assert cupotential._ccma_probe() == cupotential._PROBE_SOLVED
    monkeypatch.setattr(CuPotentialBackend, "make_context", fail)
    with pytest.raises(mm.OpenMMException, match="No compatible CUDA device"):
        cupotential._ccma_probe()
    # the refusal is the whole sentence of the plugin: another failure that names such constraints is no answer
    monkeypatch.setattr(CuPotentialBackend, "make_context", fail_naming_them)
    with pytest.raises(mm.OpenMMException, match="out of memory"):
        cupotential._ccma_probe()


@pytest.mark.parametrize("solves", [True, False])
def test_the_plugin_is_asked_once_and_its_answer_is_kept_for_the_processes_this_one_starts(monkeypatch, unasked,
                                                                                           solves):
    status = cupotential._PROBE_SOLVED if solves else cupotential._PROBE_REFUSED
    commands = asking(monkeypatch, (status, ""))
    assert integrator_solves_ccma() is solves and integrator_solves_ccma() is solves
    assert len(commands) == 1 and "_ccma_probe" in commands[0][-1]
    assert os.environ[SOLVES_CCMA_ENV] == ("1" if solves else "0")
    monkeypatch.setattr(cupotential, "_SOLVES_CCMA", None)      # a process this one started: it reads the answer
    assert integrator_solves_ccma() is solves and len(commands) == 1


def test_a_question_without_an_answer_is_an_error_and_is_put_again(monkeypatch, unasked):
    commands = asking(monkeypatch, (1, "Traceback\nopenmm.OpenMMException: No compatible CUDA device is available"),
                      (cupotential._PROBE_SOLVED, ""))
    with pytest.raises(BackendError, match="could not be asked.*ended with 1.*No compatible CUDA device"):
        integrator_solves_ccma()
    assert SOLVES_CCMA_ENV not in os.environ
    assert integrator_solves_ccma() is True and len(commands) == 2


def test_the_question_waits_for_an_mps_server_that_takes_no_new_client(monkeypatch, unasked):
    """As the Context of a leg does (issue #37): after a fatal GPU error on a device the server takes no new client
    for a while, and that is not the answer of the plugin."""
    import cufep.sampling.hrex as hrex

    waits, told = [], []
    monkeypatch.setattr(hrex.time, "sleep", waits.append)
    commands = asking(monkeypatch, (1, f"openmm.OpenMMException: Error initializing CUDA: {MPS_NOT_READY} (807)"),
                      (cupotential._PROBE_REFUSED, ""))
    assert integrator_solves_ccma(told.append) is False
    assert len(commands) == 2 and waits == [hrex.START_WAIT_S] and "MPS server" in told[0]


def test_the_plugin_is_asked_on_the_gpu_of_the_one_who_asks(monkeypatch, unasked, tmp_path):
    """Review of 5ba5c8a (P2): the process that asks made its Context without a device number, so OpenMM chose the
    GPU: with GPUs 0 and 1 visible and ``resources.gpus: [1]`` that can be GPU 0, the GPU of another job, and a
    failure there (its memory) sent a leg that GPU 1 can run to stock OpenMM, or stopped it with
    ``backend.fallback: none``. The number of the GPU of the one who asks goes with the question to the Context
    of the process that asks: from the choice of the backend of a leg, and from a System a backend prepares."""
    import sys
    import types

    from cufep.config.schema import Config
    from cufep.engine.leg import LegRun, chosen_backend
    from cufep.workflow import _choose_backend

    # the process that asks: its argument is the GPU of its Context
    on = []
    monkeypatch.setattr(CuPotentialBackend, "converted", lambda self, system: system)
    monkeypatch.setattr(CuPotentialBackend, "make_integrator", lambda self, *a, **k: mm.VerletIntegrator(0.002))
    monkeypatch.setattr(CuPotentialBackend, "make_context",
                        lambda self, system, integrator, device_index=None: on.append(device_index))
    monkeypatch.setattr(sys, "argv", ["-c", "1"])
    with pytest.raises(SystemExit) as ended:
        exec(cupotential._PROBE)
    assert ended.value.code == cupotential._PROBE_SOLVED and on == [1]
    monkeypatch.setattr(sys, "argv", ["-c"])
    with pytest.raises(SystemExit):
        exec(cupotential._PROBE)
    assert on == [1, None]                                      # no number: the choice is OpenMM's, as it was

    # the one who asks hands its GPU to that process
    commands = asking(monkeypatch, (cupotential._PROBE_SOLVED, ""), (cupotential._PROBE_SOLVED, ""))
    assert integrator_solves_ccma(device_index=1) is True
    assert commands[0][-1] == "1" and "_ccma_probe" in commands[0][-2]
    monkeypatch.setattr(cupotential, "_SOLVES_CCMA", None)
    monkeypatch.delenv(SOLVES_CCMA_ENV)
    assert integrator_solves_ccma() is True and "_ccma_probe" in commands[1][-1]

    # the callers: the backend of a leg is chosen on the GPU of the leg, a System is prepared on that of its Context
    answer = _Plugin(True)
    monkeypatch.setattr(cupotential, "integrator_solves_ccma", answer)
    monkeypatch.setattr(CuPotentialBackend, "available", staticmethod(lambda: (True, "")))
    cfg = Config.model_validate({"system": {"protein": "p.pdb", "ligand": "l.sdf"}})
    chain = pme_system(*CHAIN)
    assert _choose_backend(cfg, chain, lambda m: None, 1) == ("cupotential", [])
    # the GPU of a leg is the first one its job holds now: the MD for the restraint leaves the job on the first GPU
    # of its grant, which need not be the one the leg began on (the review of this fix: the number the leg began
    # with was kept, and the question after that MD went to a GPU the job had left)
    job = types.SimpleNamespace(devices=[0])
    run = LegRun(job=job, cfg=cfg, leg_dir=tmp_path, log=lambda m: None, seed=0)
    assert run.device0 == 0
    job.devices = [1]
    assert run.device0 == 1 and chosen_backend(run, chain) == "cupotential"
    job.devices = []
    assert run.device0 is None
    job.devices = [1]
    monkeypatch.setattr(cupotential, "_load", lambda: object())
    backend = CuPotentialBackend.__new__(CuPotentialBackend)
    backend.integrator_kind, backend.box_safety = "nv", None
    backend.prepare_system(chain, 1)
    CuPotentialBackend.check_system(chain, device_index=1)
    assert answer.devices == [1, 1, 1, 1]


def test_a_refusal_of_the_plugin_is_told_from_a_question_that_got_no_answer(monkeypatch, unasked, tmp_path):
    """Review of e68de0d (P2): the error of a question that got no answer names the constraints "that need CCMA" as
    the refusal does, and the measurement of the plan (``spikes/m75``), which told them apart by that part of the
    text, recorded a question that failed (the CUDA runtime did not start, the process timed out) as the refusal of
    the old plugin and ended with the status 0 though a measurement was missing. The refusal has an error of its
    own; the measurement goes by it, counts a refusal as no failure only where it is told that the image may
    refuse, and reads a record of the earlier kind by the whole text of the refusal."""
    import importlib.util
    import pathlib

    chain = pme_system(*CHAIN)
    asking(monkeypatch, (1, "Traceback\nopenmm.OpenMMException: No compatible CUDA device is available"),
           (cupotential._PROBE_REFUSED, ""))
    with pytest.raises(BackendError, match="could not be asked.*No compatible CUDA device") as no_answer:
        CuPotentialBackend.check_system(chain)
    assert not isinstance(no_answer.value, CcmaRefused) and "that need CCMA" in str(no_answer.value)
    with pytest.raises(CcmaRefused, match="3 constraint.*CCMA") as refusal:
        CuPotentialBackend.check_system(chain)

    file = pathlib.Path(__file__).resolve().parents[2] / "spikes" / "m75_states_on_two_images.py"
    spec = importlib.util.spec_from_file_location("m75", file)
    m75 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m75)
    assert m75.outcome(refusal.value, "cupotential", may_refuse=True) == "refused"
    assert m75.outcome(refusal.value, "cupotential", may_refuse=False) == "failed"     # (an image that may not)
    assert m75.outcome(no_answer.value, "cupotential", may_refuse=True) == "failed"
    assert m75.outcome(refusal.value, "openmm", may_refuse=True) == "failed"
    # a record: what it holds as refused is the refusal only by its whole text
    monkeypatch.setattr(m75, "OUT", tmp_path)
    done = {"written": [], "failed": {}, "refused": {
        "now.npz": f"CcmaRefused: {refusal.value}", "before.npz": f"BackendError: {refusal.value}",
        "no_answer.npz": f"BackendError: {no_answer.value}"}}
    assert m75.measured("tag", done, "now.npz") == (None, "refused for constraints that need CCMA")
    assert m75.measured("tag", done, "before.npz") == (None, "refused for constraints that need CCMA")
    assert m75.measured("tag", done, "no_answer.npz")[1].startswith("FAILED: recorded as refused")
    assert m75.measured("tag", done, "absent.npz")[1].startswith("FAILED")
