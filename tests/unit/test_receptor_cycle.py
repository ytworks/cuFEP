"""Confine and release in a calculation (issue #34, work 4): the setting, the protocol of the legs that confine
the receptor, the restraint of a complex leg, and the terms of the binding free energy."""
import json

import numpy as np
import openmm as mm
import openmm.unit as u
import pytest
from conftest import reference_context
from test_receptor_restraint import BOX, _complex, _frames, _restraint

from cufep.alchemy.receptor_restraint import LAMBDA_RECEPTOR, RECEPTOR_FORCE_NAME, RECEPTOR_GROUP
from cufep.alchemy.restraints import R_GAS
from cufep.config.schema import Config
from cufep.receptor_cycle import APO, HOLO, RESTRAINT_FILE

KCAL = 4.184


def _config(**sections) -> Config:
    return Config.model_validate({"system": {"protein": "protein.pdb", "ligand": "ligand.sdf"}, **sections})


ON = {"receptor_reorganization": {"mode": "confine_release"}}


def test_the_cycle_is_a_setting_that_needs_the_md_its_region_is_taken_from():
    from pydantic import ValidationError

    from cufep.workflow import receptor_confined, samples_settings, windows_settings

    off = _config()
    assert off.receptor_reorganization.mode == "off" and _config(receptor_reorganization={"mode": False}) == off
    # a run without it records nothing of it: the samples and windows of every earlier run are as they were
    for leg in ("complex", "solvent"):
        assert "receptor_reorganization" not in samples_settings(off, leg)
        assert "receptor_reorganization" not in windows_settings(off, leg)
    on = _config(**ON)
    assert receptor_confined(on, "complex") and not receptor_confined(on, "solvent") and not receptor_confined(
        off, "complex")
    recorded = samples_settings(on, "complex")["receptor_reorganization"]
    assert recorded == {"mode": "confine_release", "region_cutoff_nm": 0.6, "distance_scale_nm": 0.1,
                        "boundary_percentile": 90.0, "variance_floor": 0.01}
    assert windows_settings(on, "complex")["receptor_reorganization"] == recorded
    assert "receptor_reorganization" not in samples_settings(on, "solvent")
    for more, said in (({"restraints": {"selection": "auto"}}, "only restraints.selection: interactions runs"),
                       ({"sampling": {"gcmc": {"enabled": True}}}, "make no grand canonical moves of water"),
                       ({"receptor_reorganization": {"mode": "confine_release", "windows": 1}}, "windows")):
        with pytest.raises(ValidationError, match=said):
            _config(**{**ON, **more})


def test_the_legs_that_confine_the_receptor_are_legs_of_a_protocol_of_one_stage(tmp_path):
    from cufep.alchemy.schedule import Schedule, schedule_from_windows
    from cufep.engine.protocol import CONFINE, make_state_evaluator, protocol_of_stages, stage_state, validate_states
    from cufep.sampling.confine import ConfineState
    from cufep.sampling.states import set_state
    from cufep.workflow import leg_seed

    assert protocol_of_stages(["confine"]) == CONFINE and stage_state("confine", 0.25) == ConfineState(0.25)
    schedule = schedule_from_windows(("confine",), {"confine": 5}, {"confine": 5}, 1.0)
    assert [s.lambda_receptor for s in schedule.states] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert all(s.protocol == CONFINE and s.rest2_scale == 1.0 for s in schedule.states)
    schedule.save(tmp_path / "schedule.yaml", leg=HOLO)
    again = Schedule.load(tmp_path / "schedule.yaml")
    assert again.states == schedule.states and again.protocol == CONFINE
    again.check_leg(HOLO, ["confine"])
    with pytest.raises(ValueError, match="lambda outside"):
        validate_states([ConfineState(0.0), ConfineState(1.5)])
    # the four legs of a repeat have seeds of their own; those of the complex and the solvent leg are as they were
    cfg = _config()
    seeds = [leg_seed(cfg, 2, leg) for leg in ("complex", "solvent", HOLO, APO)]
    assert seeds[:2] == [cfg.sampling.seed + 2 * 7919, cfg.sampling.seed + 2 * 7919 + 104729] and len(set(seeds)) == 4

    # the energies of all states: those of the System set to each state, with the pressure
    top, pos, ligand, protein = _complex()
    restraint, record = _restraint(pos, top, ligand, protein)
    system = mm.System()
    for _ in range(len(pos)):
        system.addParticle(12.0)
    system.setDefaultPeriodicBoxVectors(*[mm.Vec3(*row) for row in BOX])
    bonds = mm.HarmonicBondForce()
    for i in range(len(pos) - 1):
        bonds.addBond(i, i + 1, 0.2, 500.0)
    system.addForce(bonds)
    system.addForce(restraint.create_force(group=RECEPTOR_GROUP))
    moved = _frames(pos, 40, 0.02)[record["reference_frame"]] + np.random.default_rng(3).normal(
        scale=0.08, size=pos.shape)
    ctx = reference_context(system, moved, BOX)
    w = float(restraint.energy(moved, BOX)[0])
    assert w > 0.1
    temperature, pressure = 300.0, 1.0
    evaluator = make_state_evaluator(ctx, schedule.states, temperature, pressure)
    reduced, volume = evaluator.reduced_potentials(restore=schedule.states[3])
    assert ctx.getParameter(LAMBDA_RECEPTOR) == 0.75 and volume == pytest.approx(125.0)
    direct = []
    for state in schedule.states:
        set_state(ctx, state)
        energy = ctx.getState(getEnergy=True).getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
        direct.append((energy + pressure * volume * 0.0602214076) / (R_GAS * temperature))
    assert reduced == pytest.approx(direct, rel=1e-12)
    assert (reduced[-1] - reduced[0]) * R_GAS * temperature == pytest.approx(w, rel=1e-9)
    # a System without the restraint has no such states
    plain = mm.System()
    plain.addParticle(1.0)
    with pytest.raises(ValueError, match="no restraint on the receptor"):
        make_state_evaluator(reference_context(plain, np.zeros((1, 3)), BOX), schedule.states, 300.0, None)


def _prep():
    top, pos, ligand, protein = _complex()
    return {"topology": top, "positions": pos, "ligand": ligand, "protein": protein, "solute": protein + ligand,
            "input_chains": None, "box": BOX}


def _trajectories(leg_dir, pos, n: int = 60, trajectories: int = 2) -> None:
    """The trajectories of the MD for the restraint of a leg, as that MD writes them."""
    from cufep.files import publish_npz
    from cufep.sampling.restraint_md import frame_times_ps, trajectory_file

    for k in range(trajectories):
        path = trajectory_file(leg_dir, k)
        path.parent.mkdir(parents=True, exist_ok=True)
        publish_npz(path, frames=_frames(pos, n, 0.02, seed=10 + k).astype(np.float32),
                    frame_boxes=np.repeat(BOX[None], n, axis=0), frame_atoms=np.arange(len(pos)), timestep_fs=4.0,
                    time_ps=frame_times_ps(n, 0.6, 10.0, 4.0), simulated_ns=0.6, backend="openmm",
                    notes=json.dumps([]), made_with=json.dumps({}))


def test_the_restraint_of_a_complex_leg_is_made_once_from_its_trajectories_and_is_in_every_window(tmp_path):
    from cufep.receptor_cycle import receptor_restraint_of_leg, restraint_digest, stored_restraint
    from cufep.workflow import WorkflowError, receptor_restraint_of_samples

    cfg = _config(restraints={"interactions": {"trajectories": 2, "length_ns": 0.6, "discard_ns": 0.2}}, **ON)
    prep = _prep()
    leg_dir = tmp_path / "lig" / "repeat_0" / "complex"
    with pytest.raises(WorkflowError, match="cannot be read"):
        receptor_restraint_of_leg(cfg, leg_dir, prep, lambda line: None)
    _trajectories(leg_dir, prep["positions"])
    lines = []
    restraint = receptor_restraint_of_leg(cfg, leg_dir, prep, lines.append)
    stored = json.loads((leg_dir / RESTRAINT_FILE).read_text())
    # the frames later than discard_ns of both trajectories: 40 of each
    assert stored["record"]["frames"] == 80 and stored["record"]["residues"] == ["PHE101", "VAL102", "LYS103", "ASP104"]
    assert len(lines) == 1 and "restraint on the receptor: 4 residues within 0.6 nm" in lines[0]
    # the leg that goes on has the restraint it made; it is not made again, and not with other settings
    before = (leg_dir / RESTRAINT_FILE).read_bytes()
    assert receptor_restraint_of_leg(cfg, leg_dir, prep, lines.append) == restraint == stored_restraint(leg_dir)[0]
    assert (leg_dir / RESTRAINT_FILE).read_bytes() == before and len(lines) == 1
    other = _config(restraints={"interactions": {"trajectories": 2, "length_ns": 0.6, "discard_ns": 0.2}},
                    receptor_reorganization={"mode": "confine_release", "boundary_percentile": 75.0})
    with pytest.raises(WorkflowError, match="the restraint on the receptor of this leg .* cannot be used again"):
        receptor_restraint_of_leg(other, leg_dir, prep, lines.append)
    # the result of a leg names the restraint its samples were made with, from the file of the leg
    confined = {"settings": {"receptor_reorganization": {"mode": "confine_release"}}}
    assert receptor_restraint_of_samples(leg_dir, confined) == restraint_digest(stored)
    assert receptor_restraint_of_samples(leg_dir, {"settings": {}}) is None
    with pytest.raises(WorkflowError, match="receptor_restraint.json of the leg is not there"):
        receptor_restraint_of_samples(tmp_path / "lig" / "repeat_1" / "complex", confined)
    with pytest.raises(WorkflowError, match="has not made the restraint on the receptor yet"):
        stored_restraint(tmp_path / "lig" / "repeat_1" / "complex")


def test_the_same_receptor_atoms_are_restrained_with_and_without_the_ligand():
    from cufep.receptor_cycle import receptor_atom_map
    from cufep.workflow import WorkflowError

    holo = _prep()
    # the receptor without the ligand, with three atoms of something else before it
    apo = {"topology": holo["topology"], "protein": [i + 3 for i in holo["protein"]]}
    shifted = dict(apo, topology=type("T", (), {"atoms": lambda self: iter(
        [None, None, None, *holo["topology"].atoms()])})())
    assert receptor_atom_map(holo, shifted) == {i: i + 3 for i in holo["protein"]}
    with pytest.raises(WorkflowError, match="are not the same atoms in the same order"):
        receptor_atom_map(holo, dict(holo, protein=holo["protein"][1:] + holo["protein"][:1]))


def _confining_leg(leg_dir, outside: float, seed: int, temperature: float = 300.0, n: int = 3000,
                   windows: int = 6):
    """The samples of a leg that confines a receptor of two states, exactly sampled: the distance Q from the
    reference is 0.3 (deviation 0.1) in the state inside the boundary R = 1 and 3.0 (deviation 0.2) in the state
    outside it, which has the share ``outside`` of the unrestrained receptor; W = k / 2 (Q - R)^2 beyond R with
    k = 2 RT. Returns the exact C = -RT ln <exp(-W / RT)> in kJ/mol."""
    from cufep.sampling.storage import LegStorage

    rng = np.random.default_rng(seed)
    kt = R_GAS * temperature
    eta = np.linspace(0.0, 1.0, windows)

    def w(q):
        return 0.5 * 2.0 * kt * np.maximum(0.0, q - 1.0) ** 2

    def draw(strength: float) -> float:
        while True:                         # by rejection from the unrestrained receptor (W is never negative)
            q = rng.normal(3.0, 0.2) if rng.random() < outside else abs(rng.normal(0.3, 0.1))
            if rng.random() < np.exp(-strength * w(q) / kt):
                return q

    storage = LegStorage(leg_dir / "hrex", windows, windows)
    for _ in range(n):
        q = np.array([draw(strength) for strength in eta])
        storage.append(eta[None, :] * w(q)[:, None] / kt, np.arange(windows), np.ones(windows))
    storage.set_meta(temperature_K=temperature, iteration_ps=2.5, backend="openmm", leg=leg_dir.name,
                     states=[{"lambda_receptor": float(x), "rest2_scale": 1.0} for x in eta])
    storage.set_plan(0, n)
    storage.close()
    q = np.linspace(2.0, 4.5, 20001)
    weight = np.exp(-0.5 * ((q - 3.0) / 0.2) ** 2)
    kept = np.trapezoid(weight * np.exp(-w(q) / kt), q) / np.trapezoid(weight, q)
    return -kt * np.log((1.0 - outside) + outside * kept)


def _other_legs(lig_dir, repeat: int, digest: str | None) -> None:
    for leg, dg in (("complex", 160.0), ("solvent", 80.0)):
        d = lig_dir / f"repeat_{repeat}" / leg
        d.mkdir(parents=True, exist_ok=True)
        (d / "result.json").write_text(json.dumps({
            "leg": leg, "delta_g_decouple": dg, "delta_g_error": 0.4, "delta_g_mbar_error": 0.4,
            "restraint_release": -40.0 if leg == "complex" else 0.0, "lrc": 0.0, "backend": "openmm",
            "analysis": {"stage_delta_g": {"vanish": dg}, "min_overlap": 0.2}, "n_states": 14, "production_ns": 5.0,
            "notes": [], **({"receptor_restraint_sha256": digest} if leg == "complex" and digest else {})}))


def test_confining_a_state_that_the_ligand_favours_adds_what_the_receptor_pays_to_reach_it(tmp_path):
    """The two-state model of issue #34 (4C). The region is the state the bound receptor is in (5 % outside it);
    the receptor without the ligand is outside it half of the time. Confining it there costs C_apo = RT ln 2
    nearly, releasing the complex gives back little: the binding free energy of the confined receptor is
    corrected upwards by C_apo - C_holo, RT ln[P(in | holo) / P(in | apo)] for a hard region. With the same
    shares in both the correction is zero."""
    from cufep.receptor_cycle import receptor_leg_result
    from cufep.workflow import combine_ligand, write_leg_result

    cfg = _config(**ON)
    lig_dir = tmp_path / "lig"

    def leg(repeat: int, name: str, outside: float, seed: int, digest: str = "w") -> float:
        leg_dir = lig_dir / f"repeat_{repeat}" / name
        exact = _confining_leg(leg_dir, outside, seed)
        run = {"ligand": "lig", "leg": name, "repeat": repeat, "backend": "openmm", "timestep_fs": 4.0, "notes": [],
               "receptor_restraint_sha256": digest}
        result = receptor_leg_result(leg_dir, cfg, run)
        assert result["delta_g"] == pytest.approx(exact, abs=4.0 * result["delta_g_error"] + 0.02)
        assert result["leg"] == name and result["lrc"] == 0.0 and result["receptor_restraint_sha256"] == digest
        assert result["n_states"] == 6 and result["quality"]["overlap"]["ok"] is True
        write_leg_result(leg_dir, result)
        return exact

    c_apo, c_holo = leg(0, APO, 0.5, 1), leg(0, HOLO, 0.05, 2)
    kt = R_GAS * 300.0
    # (a little less than for a hard region: the soft boundary lets a part of the outer state stay)
    hard = kt * np.log(0.95 / 0.5)
    assert hard - 0.1 < c_apo - c_holo < hard and c_apo - c_holo > 1.0
    _other_legs(lig_dir, 0, "w")
    out = combine_ligand(lig_dir, "lig", 1)
    repeat = out["repeats"][0]
    confined = (80.0 - 160.0 + 40.0) / KCAL
    assert repeat["dg_bind_confined"] == pytest.approx(confined) == out["dg_bind_confined"]
    assert repeat["c_apo"] == pytest.approx(c_apo / KCAL, abs=0.02) and repeat["c_holo"] == pytest.approx(
        c_holo / KCAL, abs=0.02)
    assert repeat["dg_bind"] == pytest.approx(confined + repeat["c_apo"] - repeat["c_holo"]) == out["dg_bind"]
    assert repeat["dg_bind"] > confined + 0.3                                  # kcal/mol: the positive correction
    assert repeat["error"] == pytest.approx(np.sqrt(0.4 ** 2 + 0.4 ** 2 + (repeat["c_apo_error"] * KCAL) ** 2
                                                    + (repeat["c_holo_error"] * KCAL) ** 2) / KCAL)
    assert repeat["mbar_error"] is None and set(repeat["lambda_windows"]) == {"complex", "solvent", APO, HOLO}
    assert repeat["min_overlap"][APO] > 0.03 and out["min_overlap"] <= repeat["min_overlap"][APO]
    assert set(out["leg_digests"]) == {f"0/{name}" for name in ("complex", "solvent", APO, HOLO)}
    # the same shares with and without the ligand: no correction
    same = tmp_path / "same"
    lig_dir = same
    c_apo, c_holo = leg(0, APO, 0.3, 3), leg(0, HOLO, 0.3, 4)
    _other_legs(same, 0, "w")
    out = combine_ligand(same, "lig", 1)
    repeat = out["repeats"][0]
    assert c_apo == c_holo and abs(repeat["dg_bind"] - repeat["dg_bind_confined"]) < 3.0 * np.hypot(
        repeat["c_apo_error"], repeat["c_holo_error"]) + 0.01
    # a complex leg that was not confined is combined as always, whatever else the repeat holds
    _other_legs(same, 0, None)
    out = combine_ligand(same, "lig", 1)
    assert out["dg_bind"] == pytest.approx(confined) and "c_apo" not in out["repeats"][0]
    assert "dg_bind_confined" not in out


def test_a_confined_complex_leg_without_the_two_terms_of_its_restraint_gives_no_binding_free_energy(tmp_path):
    from cufep.receptor_cycle import receptor_leg_result, receptor_terms
    from cufep.workflow import combine_ligand, write_leg_error, write_leg_result

    cfg = _config(**ON)
    lig_dir = tmp_path / "lig"
    _other_legs(lig_dir, 0, "w")
    out = combine_ligand(lig_dir, "lig", 1)
    assert out["n_repeats"] == 0 and "dg_bind" not in out
    assert out["warnings"] == ["repeat 0 is incomplete: its complex leg was run with the receptor confined, and the "
                               f"leg {APO} has no result; the leg {HOLO} has no result"]
    for name, seed, digest in ((APO, 5, "w"), (HOLO, 6, "another")):
        leg_dir = lig_dir / "repeat_0" / name
        _confining_leg(leg_dir, 0.2, seed, n=400)
        write_leg_result(leg_dir, receptor_leg_result(leg_dir, cfg, {
            "ligand": "lig", "leg": name, "repeat": 0, "backend": "openmm", "notes": [],
            "receptor_restraint_sha256": digest}))
    complex_result = json.loads((lig_dir / "repeat_0" / "complex" / "result.json").read_text())
    assert receptor_terms(lig_dir, 0, complex_result) == (
        None, [f"the leg {HOLO} confined the receptor by another restraint than the complex leg"])
    assert combine_ligand(lig_dir, "lig", 1)["n_repeats"] == 0
    write_leg_error(lig_dir / "repeat_0" / APO, "RuntimeError: the machine stopped")
    assert receptor_terms(lig_dir, 0, complex_result)[1][0] == f"the leg {APO} failed"


def test_the_jobs_that_confine_the_receptor_follow_the_complex_legs_that_made_their_restraint(tmp_path):
    from cufep.receptor_cycle import ReceptorLegJob, receptor_jobs, run_receptor_leg_safe

    selected = [("a", 0, "complex"), ("a", 0, "solvent"), ("a", 1, "complex"), ("b", 0, "solvent")]
    dirs = {name: tmp_path / name for name in ("a", "b")}
    for name in dirs:
        (dirs[name] / "prep").mkdir(parents=True)
        (dirs[name] / "prep" / "prep.json").write_text(json.dumps({"n_atoms_complex": 50000}))
        (dirs[name] / "prep" / "apo.json").write_text(json.dumps({"n_atoms": 49000}))
    (dirs["a"] / "repeat_0" / "complex").mkdir(parents=True)
    (dirs["a"] / "repeat_0" / "complex" / RESTRAINT_FILE).write_text("{}")
    on = _config(**ON, sampling={"production_ns": {"complex": 3.0, "solvent": 1.0}})
    assert receptor_jobs(_config(), selected, dirs, {}, False) == []
    jobs = receptor_jobs(on, selected, dirs, {"a": 1}, True)
    # repeat 1 of a has no restraint yet (its complex leg did not get that far); b runs no complex leg
    assert [(j.ligand, j.repeat, j.leg, j.n_atoms) for j in jobs] == [("a", 0, HOLO, 50000), ("a", 0, APO, 49000)]
    assert all(isinstance(j, ReceptorLegJob) and j.production_ns == 3.0 and j.reschedule and j.config == {"a": 1}
               and j.runner() is run_receptor_leg_safe for j in jobs)
    assert jobs[1].leg_dir == dirs["a"] / "repeat_0" / APO and jobs[1].identity() == {
        "ligand": "a", "leg": APO, "repeat": 0}


def test_the_restraint_on_the_receptor_is_a_force_of_the_alchemical_system_that_no_lambda_scales(
        dipeptides_in_water):
    """Through :func:`cufep.workflow.alchemical_leg`: the System of a confined complex leg has the restraint in
    the group of the forces no lambda scales, a leg without it has no such force and the System it always had."""
    import copy

    from cufep.workflow import alchemical_leg

    system, top, pos, box, ligand, other = dipeptides_in_water
    from cufep.alchemy.receptor_restraint import ReceptorRestraint

    restraint = ReceptorRestraint(((other[0], other[4]), (other[4], other[8])), (0.4, 0.5), (), (), (), boundary=0.1,
                                  k=30.0)
    prep = {"topology": top, "positions": pos, "ligand": list(ligand), "protein": list(other), "box": box}
    cfg = _config(sampling={"rest2": {"scale": 1.0}}, analysis={"lrc": "none"})
    plain = alchemical_leg(cfg, copy.deepcopy(system), prep, box, None, False)
    confined = alchemical_leg(cfg, copy.deepcopy(system), prep, box, None, False, receptor=restraint)
    names = [f.getName() for f in confined.alch.system.getForces()]
    assert names.count(RECEPTOR_FORCE_NAME) == 1 and RECEPTOR_FORCE_NAME not in [
        f.getName() for f in plain.alch.system.getForces()]
    force = next(f for f in confined.alch.system.getForces() if f.getName() == RECEPTOR_FORCE_NAME)
    assert force.getForceGroup() == 0 and confined.xml != plain.xml
    assert plain.xml == alchemical_leg(cfg, copy.deepcopy(system), prep, box, None, False, receptor=None).xml
    # the System is the one the workers read: the force survives the XML
    read = mm.XmlSerializer.deserialize(confined.xml)
    assert sum(f.getName() == RECEPTOR_FORCE_NAME for f in read.getForces()) == 1
