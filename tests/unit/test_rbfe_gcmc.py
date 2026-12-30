"""Grand canonical moves of water in a leg of a relative calculation (cufep.sampling.gcmc on the hybrid System of
cufep.rbfe.hybrid), on the CPU with stock OpenMM: toluene (A) into phenol (B) in a box of water."""
from __future__ import annotations

import numpy as np
import openmm as mm
import pytest
from conftest import build_hybrid_edge, potential, reference_context

pytestmark = pytest.mark.needs("openff.toolkit", "rdkit", "openmmforcefields")


@pytest.fixture(scope="module")
def edge():
    return build_hybrid_edge(with_topologies=True)


def _hybrid(edge, rest2=False, **kwargs):
    from cufep.rbfe.hybrid import make_hybrid_system
    from cufep.rbfe.leg import hybrid_topology

    system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core, box, (top_a, top_b) = edge
    hybrid = make_hybrid_system(system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core, rest2=rest2,
                                rest2_atoms=[], **kwargs)
    unique_b = sorted(j for j in ligand_b if j not in set(core.values()))
    return hybrid, hybrid_topology(top_a, top_b, unique_b)


def _spec(edge, hybrid, topology):
    from cufep.sampling.gcmc import gcmc_spec, hybrid_parameters

    *_, box, _tops = edge
    spec = gcmc_spec(hybrid.system, topology, hybrid.positions, np.asarray(box), list(hybrid.ligand_atoms), 0.9, 0.5,
                     1, 298.15, 4.0, 200, 100, 0.3, -6.09, 0.030345, 4)
    spec.hybrid = hybrid_parameters(hybrid, spec.ligand)
    return spec


def _set(ctx, x, scale=1.0):
    from cufep.rbfe.states import HybridState

    for name, value in HybridState(x, scale).as_parameters().items():
        if name in ctx.getParameters():
            ctx.setParameter(name, value)


def test_fixed_cell_tail_matches_openmm_for_each_water_mask_and_state(edge):
    from cufep.rbfe.dispersion import fixed_cell_correction
    from cufep.sampling.gcmc import WaterSwitch, ghosts_off

    *_, box, _tops = edge
    hybrid, topology = _hybrid(edge, True, ligand_lj_lrc=True, rest2_region="perturbed")
    spec = _spec(edge, hybrid, topology)
    ghosts_off(hybrid.system, spec.waters[spec.ghosts].ravel())
    fixed_cell_correction(hybrid, spec, box)
    ctx = reference_context(hybrid.system, hybrid.positions, box)
    switch = WaterSwitch(ctx, spec)
    for n in (4, 0, 15):
        on = np.arange(len(spec.waters)) >= n
        switch.apply(on)
        reference, _ = _hybrid(edge, True, ligand_lj_lrc=True, rest2_region="perturbed")
        ghosts_off(reference.system, spec.waters[~on].ravel())
        other = reference_context(reference.system, hybrid.positions, box)
        for lam, scale in ((0., 1.), (0.26, 1.5), (0.79, 1.2), (1., 1.)):
            _set(ctx, lam, scale)
            _set(other, lam, scale)
            assert potential(ctx) == pytest.approx(potential(other), abs=1e-5)
        del other


def test_fixed_cell_correction_refuses_a_new_volume_for_a_kept_checkpoint(tmp_path):
    from types import SimpleNamespace

    from cufep.rbfe.leg import fixed_box_system
    from cufep.workflow import WorkflowError

    (tmp_path / "hrex").mkdir()
    np.savez(tmp_path / "hrex" / "checkpoint.npz", boxes=[3.2 * np.eye(3)])
    cfg = SimpleNamespace(alchemy=SimpleNamespace(ligand_lj_lrc=True))
    with pytest.raises(WorkflowError, match="saved fixed cell"):
        fixed_box_system(cfg, None, object(), 3.4 * np.eye(3), tmp_path)


@pytest.mark.parametrize("starts, checkpoint", [(True, False), (True, True), (False, True)])
def test_fixed_cell_is_checked_before_resuming_windows_without_samples(tmp_path, starts, checkpoint):
    from cufep.alchemy.schedule import fixed_schedule
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.leg import STAGES, check_leg_reuse, hybrid_settings
    from cufep.sampling.storage import LegStorage
    from cufep.workflow import WorkflowError, publish_windows

    cfg = RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"},
                                     "alchemy": {"ligand_lj_lrc": True},
                                     "sampling": {"terminal_flip": {"enabled": False}}})
    leg = tmp_path / "repeat_0" / "complex"
    leg.mkdir(parents=True)
    schedule = fixed_schedule(STAGES, {"morph": 2}, rest2_scale=cfg.sampling.rest2.scale)
    xyz, box = np.zeros((1, 3)), np.eye(3) * 3.2
    record = {"settings": hybrid_settings(cfg, "complex")}
    publish_windows(leg, schedule, [(xyz, box, xyz)] * 3, record, leg="complex")
    if checkpoint:
        store = LegStorage(leg / "hrex", 3, 3)
        store.check_conditions(record)
        np.savez(store.ckpt_path, boxes=[box] * 3)
    if starts:
        np.savez(leg / "equil.npz", box=box, timestep_fs=4.)
        check_leg_reuse(cfg, tmp_path, "complex", 0)
        np.savez(leg / "equil.npz", box=np.eye(3) * 3.4, timestep_fs=4.)
    else:
        (leg / "start_configs.npz").unlink()
    before = {p: p.read_bytes() for p in leg.rglob("*") if p.is_file()}
    with pytest.raises(WorkflowError, match="saved fixed cell.*equil.npz"):
        check_leg_reuse(cfg, tmp_path, "complex", 0)
    assert before == {p: p.read_bytes() for p in leg.rglob("*") if p.is_file()}


@pytest.mark.parametrize("checkpoint", [True, False])
def test_instantaneous_gcmc_checks_every_retained_cell_and_reports_damaged_files(tmp_path, checkpoint):
    from cufep.alchemy.schedule import fixed_schedule
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.leg import STAGES, hybrid_settings, leg_reuse_problem
    from cufep.workflow import publish_windows

    cfg = RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"},
                                     "alchemy": {"ligand_lj_lrc": True},
                                     "sampling": {"terminal_flip": {"enabled": False}}})
    leg = tmp_path / "repeat_0" / "complex"
    (leg / "hrex").mkdir(parents=True)
    schedule = fixed_schedule(STAGES, {"morph": 2}, rest2_scale=cfg.sampling.rest2.scale)
    xyz, box = np.zeros((1, 3)), np.eye(3) * 3.
    boxes = [box, box * 1.1, box]
    record = {"settings": hybrid_settings(cfg, "complex")}
    publish_windows(leg, schedule, [(xyz, box if checkpoint else b, xyz) for b in boxes], record, leg="complex")
    np.savez(leg / "equil.npz", box=box, timestep_fs=4.)
    file = leg / "start_configs.npz"
    if checkpoint:
        file = leg / "hrex" / "checkpoint.npz"
        np.savez(file, boxes=boxes)
    for damaged in (False, True):
        if damaged:
            file.write_bytes(b"PK\x03\x04truncated")
        before = {p: p.read_bytes() for p in leg.rglob("*") if p.is_file()}
        problem = leg_reuse_problem(cfg.model_dump(mode="json"), str(tmp_path), "complex", 0)
        assert problem and file.name in problem
        assert before == {p: p.read_bytes() for p in leg.rglob("*") if p.is_file()}


def test_water_result_reports_a_damaged_start_record(tmp_path, monkeypatch):
    from cufep.engine import leg
    from cufep.rbfe.leg import hybrid_leg_result
    from cufep.workflow import WorkflowError

    (tmp_path / "start_configs.npz").write_bytes(b"broken")
    data = {"conditions": {"gcmc_site": {"centre": 0}}, "samples": {}, "first": 0}
    monkeypatch.setattr(leg, "path_result", lambda *a, **k: ({"analysis": {}}, data))
    with pytest.raises(WorkflowError, match="start_configs.npz"):
        hybrid_leg_result(tmp_path, {}, {})
    np.savez(tmp_path / "start_configs.npz", made_with='{"grandfep_npt": ["bad record"]}')
    with pytest.raises(WorkflowError, match="start_configs.npz"):
        hybrid_leg_result(tmp_path, {}, {})


@pytest.mark.parametrize("damage", ["missing", "cell", "baoab", "no clock", "backend", "no backend"])
def test_ncmc_saved_samples_require_the_original_window_starts(tmp_path, monkeypatch, damage):
    from types import SimpleNamespace

    from cufep.alchemy.schedule import fixed_schedule
    from cufep.rbfe import water_start as ws
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.leg import STAGES, check_leg_reuse, hybrid_settings
    from cufep.sampling.storage import LegStorage
    from cufep.workflow import WorkflowError, publish_windows

    cfg = RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"},
                                     "backend": {"name": "openmm"},
                                     "alchemy": {"ligand_lj_lrc": True},
                                     "sampling": {"terminal_flip": {"enabled": False}, "gcmc": {"ncmc": {}}}})
    leg = tmp_path / "repeat_0" / "complex"
    leg.mkdir(parents=True)
    schedule = fixed_schedule(STAGES, {"morph": 2}, rest2_scale=cfg.sampling.rest2.scale)
    xyz, box = np.zeros((1, 3)), np.eye(3) * 3.2
    cfgs = [(xyz, box, xyz, np.array([True, False]))] * 3
    digest = ws._digest(np.stack(c) for c in zip(*cfgs, strict=True))
    record = {"settings": hybrid_settings(cfg, "complex"), "states": [s.to_dict() for s in schedule.states],
              "grandfep_npt": dict(integrator="lfmiddle", ps_per_window=ws.NPT_PS, spring_kj_mol_nm2=ws.SPRING_K,
                                   backend="openmm", box_scale=ws.BOX_SCALE, starts_sha256=digest)}
    if damage == "baoab":
        record["grandfep_npt"]["integrator"] = "baoab"
    elif damage == "no clock":
        del record["grandfep_npt"]["integrator"]
    elif damage == "backend":
        record["grandfep_npt"]["backend"] = "cupotential"
    elif damage == "no backend":
        del record["grandfep_npt"]["backend"]
    publish_windows(leg, schedule, cfgs, record, leg="complex")
    store = LegStorage(leg / "hrex", 3, 3)
    store.check_conditions(record)
    store.close()
    np.savez(leg / "equil.npz", box=box * 1.05, timestep_fs=4.)
    if damage == "missing":
        (leg / "start_configs.npz").unlink()
    elif damage == "cell":
        np.savez(store.ckpt_path, boxes=[box] * 3)
        check_leg_reuse(cfg, tmp_path, "complex", 0)
        # A requested plugin can also have selected stock for this leg before its first sample.
        cfg.backend.name, cfg.backend.platform = "cupotential", "CPU"
        built = SimpleNamespace(hybrid=SimpleNamespace(system=mm.System()))
        monkeypatch.setattr("cufep.rbfe.leg.build_leg", lambda *args: built)
        check_leg_reuse(cfg, tmp_path, "complex", 0)
        np.savez(store.ckpt_path, boxes=[box, box * 1.05, box])
    before = {p: p.read_bytes() for p in leg.rglob("*") if p.is_file()}
    with pytest.raises(WorkflowError, match="start_configs.npz" if damage in ("missing", "cell") else "reschedule"):
        check_leg_reuse(cfg, tmp_path, "complex", 0)
    assert before == {p: p.read_bytes() for p in leg.rglob("*") if p.is_file()}


def test_interrupted_leg_without_its_preparation_cannot_bypass_restart_checks(tmp_path):
    from types import SimpleNamespace

    from cufep.alchemy.schedule import fixed_schedule
    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.run import check_before_writing
    from cufep.workflow import WorkflowError

    cfg = RbfeConfig.model_validate({"system": {"protein": "p", "ligands": "l"},
                                     "alchemy": {"ligand_lj_lrc": True}})
    leg = tmp_path / "edges" / "a~b" / "repeat_0" / "complex"
    leg.mkdir(parents=True)
    fixed_schedule(["morph"], {"morph": 2}, rest2_scale=1.5).save(leg / "schedule.yaml")
    ligands = [SimpleNamespace(name=name) for name in ("a", "b")]
    edges = [("a", "b")]
    with pytest.raises(WorkflowError, match="prep/prep.json"):
        check_before_writing(cfg, tmp_path, ligands, edges, edges, ["complex"], False, print)


def _without_water(edge, water: list[int]):
    """The hybrid built from end states in which the atoms of ``water`` have no charge and no epsilon: what a ghost
    is, built from the start."""
    from cufep.rbfe.hybrid import make_hybrid_system

    system_a, pos_a, ligand_a, system_b, pos_b, ligand_b, core, box, _tops = edge
    out = []
    # the environment is the same in both Systems, after ligand A in System A and before ligand B in System B
    for system, shift in ((system_a, 0), (system_b, -len(ligand_a))):
        copy = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(system))
        nb = next(f for f in copy.getForces() if isinstance(f, mm.NonbondedForce))
        for i in water:
            q, s, e = nb.getParticleParameters(i + shift)
            nb.setParticleParameters(i + shift, q * 0.0, s, e * 0.0)
        out.append(copy)
    return make_hybrid_system(out[0], pos_a, ligand_a, out[1], pos_b, ligand_b, core, rest2=False, rest2_atoms=[])


def test_a_ghost_water_has_no_interaction_in_any_force_of_the_hybrid(edge):
    """ghosts_off takes a water out of the NonbondedForce and out of the Lennard-Jones of the hybrid ligand with its
    environment: the hybrid then has, at every lambda, the energy of a hybrid built from end states without that
    water's interactions. Without the second force the ghost would still feel the ligand's Lennard-Jones."""
    from cufep.sampling.gcmc import ghosts_off

    *_, box, _tops = edge
    hybrid, topology = _hybrid(edge)
    spec = _spec(edge, hybrid, topology)
    # the water nearest the ligand, which the ligand's Lennard-Jones reaches
    x = hybrid.positions
    centre = x[list(spec.ligand_heavy)].mean(axis=0)
    nearest = int(np.argmin(np.linalg.norm(x[spec.waters[:, 0]] - centre, axis=1)))
    atoms = [int(a) for a in spec.waters[nearest]]
    ghosts_off(hybrid.system, atoms)
    expected = _without_water(edge, atoms)
    ctx, ref = reference_context(hybrid.system, x, box), reference_context(expected.system, x, box)
    for lam in (0.0, 0.3, 0.7, 1.0):
        _set(ctx, lam)
        _set(ref, lam)
        assert potential(ctx) == pytest.approx(potential(ref), abs=1e-6 * abs(potential(ref)) + 1e-4)


@pytest.mark.parametrize("rest2", [False, True])
def test_switching_a_water_in_a_live_context_gives_the_system_built_so(edge, rest2):
    """WaterSwitch on a Context of the hybrid: a water switched off gives the energy of the System with that water
    a ghost (ghosts_off), at every lambda and REST2 scale; switched on again, the energy it had."""
    from cufep.sampling.gcmc import WaterSwitch, ghosts_off

    *_, box, _tops = edge
    hybrid, topology = _hybrid(edge, rest2=rest2)
    spec = _spec(edge, hybrid, topology)
    spec.ghosts = np.zeros(0, dtype=np.int64)                         # every water interacts in this Context
    x = hybrid.positions
    centre = x[list(spec.ligand_heavy)].mean(axis=0)
    nearest = int(np.argmin(np.linalg.norm(x[spec.waters[:, 0]] - centre, axis=1)))
    ctx = reference_context(hybrid.system, x, box)
    switch = WaterSwitch(ctx, spec)
    off = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(hybrid.system))
    ghosts_off(off, spec.waters[nearest])
    ref = reference_context(off, x, box)
    for lam, scale in ((0.3, 1.5 if rest2 else 1.0), (0.8, 1.0)):
        _set(ctx, lam, scale)
        _set(ref, lam, scale)
        before = potential(ctx)
        on = np.ones(len(spec.waters), dtype=bool)
        on[nearest] = False
        switch.apply(on)
        assert potential(ctx) == pytest.approx(potential(ref), abs=1e-6 * abs(potential(ref)) + 1e-4)
        switch.apply(np.ones(len(spec.waters), dtype=bool))
        assert potential(ctx) == pytest.approx(before, abs=1e-6 * abs(before) + 1e-4)


def test_the_stand_in_gives_each_atom_of_the_hybrid_ligand_its_state(edge):
    """At lambda 0 the atoms of the hybrid ligand have the charges and Lennard-Jones of A (those unique to B none),
    at 1 those of B (those unique to A none), in the middle the mapped ones half way and the unique ones of A without
    charge (they lose it in the first half) and those of B without (they gain it in the second)."""
    from cufep.sampling.gcmc import hybrid_ligand_parameters

    hybrid, topology = _hybrid(edge)
    spec = _spec(edge, hybrid, topology)
    h = spec.hybrid
    kind = h["kind"]
    assert set(kind) == {0, 1, 2}
    for x, end in ((0.0, "a"), (1.0, "b")):
        charge, _sigma, epsilon, soft, scale = hybrid_ligand_parameters(spec, x)
        other = 2 if end == "a" else 1
        here = kind != other
        assert np.allclose(charge, h[f"charge_{end}"]) and np.allclose(epsilon[here], h[f"epsilon_{end}"][here])
        assert np.all(scale[kind == other] == 0.0) and np.all(scale[kind != other] == 1.0)
        assert np.all(soft[kind == 0] == 0.0)
    charge, _sigma, _epsilon, _soft, scale = hybrid_ligand_parameters(spec, 0.5)
    assert np.allclose(charge[kind == 0], 0.5 * (h["charge_a"] + h["charge_b"])[kind == 0])
    assert np.all(charge[kind != 0] == 0.0) and np.all(scale[kind != 0] == 1.0)


def test_moves_are_made_on_a_hybrid_context_and_keep_its_energy_that_of_its_waters(edge):
    """A move of the mover on a Context of the hybrid (the NumPy stand-in of the hybrid ligand's state): the counts
    of a move, and after it the Context has the energy of the System with the waters that the mover says interact."""
    from cufep.rbfe.states import HybridState
    from cufep.sampling.gcmc import GcmcMover, ghosts_off

    *_, box, _tops = edge
    hybrid, topology = _hybrid(edge)
    spec = _spec(edge, hybrid, topology)
    ghosts_off(hybrid.system, spec.waters[spec.ghosts].reshape(-1))
    ctx = reference_context(hybrid.system, hybrid.positions, box)
    state = HybridState(0.4)
    _set(ctx, 0.4)
    mover = GcmcMover(spec, ctx, seed=3)
    totals = np.zeros(4, dtype=int)
    for _ in range(5):
        counts = mover.attempt(state)
        totals += [counts["insertions_attempted"], counts["insertions_accepted"], counts["deletions_attempted"],
                   counts["deletions_accepted"]]
    assert totals[0] + totals[2] == 5 * spec.attempts
    assert totals[1] + totals[3] >= 1                                  # the moves do something in this box
    rebuilt = mm.XmlSerializer.deserialize(mm.XmlSerializer.serialize(hybrid.system))
    from cufep.sampling.gcmc import every_water_on

    every_water_on(rebuilt, spec)
    ghosts_off(rebuilt, spec.waters[~mover.on].reshape(-1))
    import openmm.unit as u

    x = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(u.nanometer)
    ref = reference_context(rebuilt, x, box)
    _set(ref, 0.4)
    assert potential(ctx) == pytest.approx(potential(ref), abs=1e-6 * abs(potential(ref)) + 1e-4)
