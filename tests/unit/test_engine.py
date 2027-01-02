"""The engine of a leg (cufep.engine): the protocols of a leg and what their files record."""
from __future__ import annotations

import pathlib

import pytest
import yaml


def test_files_of_the_abfe_name_no_protocol_and_those_of_a_hybrid_leg_name_theirs(tmp_path):
    """The conditions of the samples and the schedule of an ABFE leg are what they were before the engine (samples of
    earlier runs are continued under them); those of a hybrid leg name their protocol, and a schedule file is read
    as states of the protocol of its stages."""
    from cufep.alchemy.schedule import Schedule, schedule_from_windows
    from cufep.engine.protocol import validate_states
    from cufep.rbfe.states import HybridState
    from cufep.sampling.states import AlchemicalState
    from cufep.sampling.worker import LegSpec

    abfe = schedule_from_windows(["discharge", "vanish"], {"discharge": 3, "vanish": 3}, {"discharge": 3, "vanish": 3})
    hybrid = schedule_from_windows(["morph"], {"morph": 3}, {"morph": 3}, 1.5)
    assert all(isinstance(s, AlchemicalState) for s in abfe.states)
    assert all(isinstance(s, HybridState) for s in hybrid.states) and hybrid.states[1].rest2_scale == 1.5

    def spec(schedule, **more) -> LegSpec:
        return LegSpec(name="x", system_xml="<System/>", states=[s.to_dict() for s in schedule.states], n_atoms=1,
                       **more)

    assert "protocol" not in spec(abfe).conditions()
    assert spec(hybrid, protocol="hybrid").conditions()["protocol"] == "hybrid"
    assert spec(hybrid, protocol="hybrid").lambda_states() == hybrid.states

    abfe.save(tmp_path / "abfe.yaml", leg="solvent")
    hybrid.save(tmp_path / "hybrid.yaml", leg="solvent")
    assert "protocol" not in yaml.safe_load((tmp_path / "abfe.yaml").read_text())
    assert yaml.safe_load((tmp_path / "hybrid.yaml").read_text())["protocol"] == "hybrid"
    assert Schedule.load(tmp_path / "abfe.yaml").states == abfe.states
    assert Schedule.load(tmp_path / "hybrid.yaml").states == hybrid.states
    # a schedule of a relative leg written before the engine names no protocol: its stages say which it is
    written = yaml.safe_load((tmp_path / "hybrid.yaml").read_text())
    (tmp_path / "old.yaml").write_text(yaml.safe_dump({k: v for k, v in written.items() if k != "protocol"}))
    assert Schedule.load(tmp_path / "old.yaml").states == hybrid.states
    (tmp_path / "wrong.yaml").write_text(yaml.safe_dump({**written, "protocol": "abfe"}))
    with pytest.raises(ValueError, match="not those of the protocol abfe"):
        Schedule.load(tmp_path / "wrong.yaml")
    with pytest.raises(ValueError, match="not those of one protocol"):
        validate_states([abfe.states[0], hybrid.states[-1]])


def test_the_timing_of_a_run_names_each_leg_by_its_job(tmp_path):
    """Regression: the timing of a run read the ligand of every leg from its timing file, and a relative run, whose
    legs are of edges, ended with KeyError 'ligand' after all its legs had finished (TYK2 example, image 5cc23eb)."""
    import json

    from cufep.rbfe.leg import EdgeLegJob
    from cufep.run import write_timing
    from cufep.workflow import LegJob

    jobs = [EdgeLegJob(edge="a~b", leg="complex", repeat=0, edge_dir=str(tmp_path / "a~b"), devices=[], config={},
                       production_ns=1.0),
            LegJob(ligand="c", leg="solvent", repeat=0, lig_dir=str(tmp_path / "c"), devices=[], config={},
                   production_ns=1.0)]
    for job, unit in zip(jobs, ({"edge": "a~b"}, {"ligand": "c"})):
        job.leg_dir.mkdir(parents=True)
        (job.leg_dir / "timing.json").write_text(json.dumps({
            "phases": {"sampling": 2.0}, "finished": 10.0, **unit, "leg": job.leg, "repeat": 0,
            "sampling": {"iterations": 3, "lambda_windows": 9, "seconds_per_iteration": 0.2,
                         "worker_busy_fraction": 0.5}}))

    class Monitor:
        gpus = []

        def mean(self):
            return {}

        def mean_over(self, intervals):
            return {}

    lines = []
    write_timing(tmp_path, jobs, 0.0, 1.0, Monitor(), False, lines.append)
    assert any(line.startswith("timing: a~b/r0/complex: 9 lambda windows") for line in lines)
    assert any(line.startswith("timing: c/r0/solvent: 9 lambda windows") for line in lines)


def _abfe_solvent_leg(tmp_path):
    """A solvent leg of the ABFE end to end on the CPU platform (benzene next to an alanine dipeptide, Gasteiger
    charges), adaptive lambda scheduling started by its walk."""
    import json as _json
    import random

    import numpy as np
    import openmm as mm
    import openmm.app as app
    import openmm.unit as u
    from conftest import _DIPEPTIDE_BONDS, _DIPEPTIDE_HEAVY
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from cufep.config.schema import Config
    from cufep.prep.ligand import load_ligands
    from cufep.prep.protein import PreparedProtein
    from cufep.workflow import LegJob, prepare_ligand

    random.seed(20261126)
    top, pos = app.Topology(), []
    chain, previous_c = top.addChain("A"), None
    for number, res_name in enumerate(("ACE", "ALA", "NME"), start=1):
        res, local = top.addResidue(res_name, chain, str(number)), {}
        for rn, name, element, xyz in _DIPEPTIDE_HEAVY:
            if rn == res_name:
                local[name] = top.addAtom(name, app.Element.getBySymbol(element), res)
                pos.append(mm.Vec3(*(0.1 * np.array(xyz) + 1.0)))
        for a, b in _DIPEPTIDE_BONDS[res_name]:
            top.addBond(local[a], local[b])
        if previous_c is not None:
            top.addBond(previous_c, local["N"])
        previous_c = local["C"] if res_name != "NME" else None
    mod = app.Modeller(top, pos * u.nanometer)
    mod.addHydrogens(app.ForceField("amber14/protein.ff14SB.xml", "amber14/tip3p.xml"),
                     platform=mm.Platform.getPlatformByName("Reference"))
    protein = PreparedProtein(mod.topology, mod.positions, None, {"A": "A"})
    mol = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1"))
    AllChem.EmbedMolecule(mol, randomSeed=7)
    xyz = mol.GetConformer().GetPositions()
    for i, row in enumerate(xyz - xyz.mean(axis=0) + np.array([14.0, 16.0, 14.0])):
        mol.GetConformer().SetAtomPosition(i, row.tolist())
    mol.SetProp("_Name", "benzene")
    w = Chem.SDWriter(str(tmp_path / "ligand.sdf"))
    w.write(mol)
    w.close()
    lig = load_ligands(tmp_path / "ligand.sdf")[0]
    out = tmp_path / "run"
    (out / "cache").mkdir(parents=True)
    (out / "cache" / f"charges_am1bcc_{lig.digest()}.json").write_text(
        _json.dumps({"charges": [-0.13] * 6 + [0.13] * 6, "method": "am1bcc", "digest": lig.digest()}))
    (tmp_path / "protein.pdb").write_text("REMARK built in the test\n")
    short = {"nvt_ns": 0.002, "npt_ns": 0.002, "md_ns": 0.004}
    data = {"system": {"protein": str(tmp_path / "protein.pdb"), "ligand": str(tmp_path / "ligand.sdf")},
            "backend": {"name": "openmm", "platform": "CPU"}, "dynamics": {"cutoff_nm": 0.6},
            "solvation": {"box_shape": "cube", "padding_complex_nm": 0.8, "padding_solvent_nm": 0.8},
            "thermodynamics": {"ionic_strength_M": 0.0},
            "sampling": {"production_ns": 0.005, "equilibration_ns": 0.0025, "time_per_iteration_ps": 0.25,
                         "checkpoint_interval_ps": 1.0, "pre_equilibration": {"complex": short, "solvent": short}},
            "analysis": {"error_blocks": [2], "part_error_blocks": 2, "convergence_points": 2, "convergence_blocks": 2},
            "lambda_schedule": {"mode": {"complex": "fixed", "solvent": "adaptive"}, "adaptive": {
                "initial_windows": {"solvent": {"discharge": 2, "vanish": 2}}, "candidates": 11, "window_ps": 0.5,
                "equilibration_ps": 0.0, "sample_interval_ps": 0.1, "walk_ps": 0.2, "overlap_threshold": 0.001}},
            "restraints": {"selection": "auto"},
            "resources": {"gpus": [], "cpu_threads_per_worker": 1}, "output": {"dir": str(out)}}
    cfg = Config.model_validate(data)
    lig_dir = out / "benzene"
    prepare_ligand(cfg, lig, protein, lig_dir, False, "cube", print)

    def job(config) -> LegJob:
        return LegJob(ligand="benzene", leg="solvent", repeat=0, lig_dir=str(lig_dir), devices=[None],
                      config=config.model_dump(mode="json"), production_ns=config.sampling.production("solvent"),
                      inline=True)

    return cfg, job, lig_dir / "repeat_0" / "solvent"


def _one_start_short(leg_dir) -> None:
    import numpy as np

    with np.load(leg_dir / "start_configs.npz") as start:
        kept = {key: start[key] for key in start.files}
    np.savez(leg_dir / "start_configs.npz", **{key: (value[:-1] if key != "made_with" else value)
                                               for key, value in kept.items()})


def _a_leg_is_held_to_the_ids_of_its_states(cfg, job, leg_dir, first: dict) -> None:
    """Issue #34, 1.4, on a leg that has just run (``first``: its result). Its schedule and its samples name its
    states by the same IDs, in the order of the states. With other IDs in its schedule the leg is not taken up: the
    check before a run and the leg itself refuse it, and nothing of it is written. The same leg as a version before
    the IDs wrote it (none in the schedule, none with the samples) is taken up and analysed as it always was, to the
    same numbers, and its samples are left without IDs. The files are those of ``first`` again afterwards."""
    import json

    import yaml

    from cufep.alchemy.schedule import Schedule
    from cufep.sampling.storage import stored_layout
    from cufep.workflow import WorkflowError, check_leg_reuse, run_leg_safe

    lig_dir = leg_dir.parent.parent
    prep_info = json.loads((lig_dir / "prep" / "prep.json").read_text())
    production = cfg.sampling.production("solvent")
    sched_file, manifest_file = leg_dir / "schedule.yaml", leg_dir / "hrex" / "manifest.json"
    own, manifest = sched_file.read_text(), manifest_file.read_text()
    data, schedule = yaml.safe_load(own), Schedule.load(sched_file)
    ids, n = schedule.state_ids, len(schedule.states)
    assert data["state_ids"] == ids and len(set(ids)) == n and data["t"] == schedule.t
    attrs = stored_layout(leg_dir / "hrex")[1]
    assert attrs["state_ids"] == attrs["conditions"]["state_ids"] == ids and len(attrs["states"]) == n
    assert attrs["parent_state_ids"] == [None] * n and "parent_state_ids" not in attrs["conditions"]
    assert attrs["stage_state_ids"] == schedule.stage_state_ids() and set(attrs["stage_state_ids"]) == {
        "discharge", "vanish"}
    check_leg_reuse(cfg, lig_dir, "solvent", 0, prep_info, production)

    # the same windows under other IDs are not the states of the samples
    sched_file.write_text(yaml.safe_dump({**data, "state_ids": [i + 100 for i in ids]}, sort_keys=False))
    kept = {path: path.read_bytes() for path in (sched_file, manifest_file, leg_dir / "start_configs.npz")}
    with pytest.raises(WorkflowError, match="the IDs of the lambda windows .* are not those of its samples"):
        check_leg_reuse(cfg, lig_dir, "solvent", 0, prep_info, production)
    refused = run_leg_safe(job(cfg))
    assert "other conditions" in refused["error"] and "the IDs of the lambda states" in refused["error"], refused
    assert all(path.read_bytes() == content for path, content in kept.items())

    # the leg of a version before the IDs
    sched_file.write_text(yaml.safe_dump({key: value for key, value in data.items() if key not in ("state_ids", "t")},
                                         sort_keys=False))
    before = json.loads(manifest)
    for key in ("state_ids", "parent_state_ids", "stage_state_ids"):
        del before["attrs"][key]
    del before["attrs"]["conditions"]["state_ids"]
    manifest_file.write_text(json.dumps(before))
    check_leg_reuse(cfg, lig_dir, "solvent", 0, prep_info, production)
    again = run_leg_safe(job(cfg))
    assert "error" not in again, again
    assert str(again["delta_g_decouple"]) == str(first["delta_g_decouple"])
    assert again["analysis"]["stage_delta_g"] == first["analysis"]["stage_delta_g"]
    assert again["analysis"]["round_trips"] == first["analysis"]["round_trips"]
    left = stored_layout(leg_dir / "hrex")[1]
    assert "state_ids" not in left and "stage_state_ids" not in left and "state_ids" not in left["conditions"]
    assert "state_ids" not in yaml.safe_load(sched_file.read_text())

    sched_file.write_text(own)
    manifest_file.write_text(manifest)


def test_an_abfe_leg_keeps_its_windows_by_the_checks_of_the_engine(tmp_path, monkeypatch):
    """The class of the reviews of PR #18 in the ABFE: a leg whose start configurations are one window short and whose
    replica exchange goes on from its samples (or the checkpoint of their start) is checked before anything is
    written (another way of exchange: refused, files unchanged), keeps the start its samples were made from (the
    walk), and samples without a schedule are refused before new windows are written. And the leg is held to the
    IDs of its states (:func:`_a_leg_is_held_to_the_ids_of_its_states`)."""
    import openmm as mm

    from cufep.workflow import run_leg_safe

    cpu = mm.Platform.getPlatformByName("CPU")
    before_default = cpu.getPropertyDefaultValue("DeterministicForces")
    cpu.setPropertyDefaultValue("DeterministicForces", "true")
    try:
        cfg, job, leg_dir = _abfe_solvent_leg(tmp_path)
        first = run_leg_safe(job(cfg))
        assert "error" not in first, first
        assert first["start_configurations"].startswith("walk,")
        _a_leg_is_held_to_the_ids_of_its_states(cfg, job, leg_dir, first)

        _one_start_short(leg_dir)
        unchanged = {name: (leg_dir / name).read_bytes() for name in ("schedule.yaml", "start_configs.npz")}
        independent = cfg.model_copy(update={"sampling": cfg.sampling.model_copy(update={"exchange": "none"})})
        refused = run_leg_safe(job(independent))
        assert "other conditions" in refused["error"], refused["error"]
        assert all((leg_dir / name).read_bytes() == data for name, data in unchanged.items())

        again = run_leg_safe(job(cfg))
        assert "error" not in again, again
        assert again["start_configurations"] == first["start_configurations"]
        # sixth review: the earlier record of the windows was checked; no note that their origin is not recorded
        assert again["origin_not_recorded"] == first["origin_not_recorded"] == []
        # the same samples, analysed again (a free energy, or none for windows that the samples do not connect)
        assert str(again["delta_g_decouple"]) == str(first["delta_g_decouple"])

        # fifth review: a schedule given (lambda_schedule.file) that is the one of the samples, taken from their
        # checkpoint: the start of the samples is kept as for the leg's own schedule
        own = (leg_dir / "schedule.yaml").read_text()
        (tmp_path / "given.yaml").write_text(own)
        (leg_dir / "schedule.yaml").unlink()
        _one_start_short(leg_dir)
        given = cfg.model_copy(update={"lambda_schedule": cfg.lambda_schedule.model_copy(
            update={"file": tmp_path / "given.yaml"})})
        taken = run_leg_safe(job(given))
        assert "error" not in taken, taken
        assert taken["start_configurations"] == first["start_configurations"]

        # fifth review: no record of the start configurations at all (the file is lost): the samples are taken up
        # from their checkpoint, their start is not known, and the run goes on (it stopped with a KeyError)
        (leg_dir / "start_configs.npz").unlink()
        unknown = run_leg_safe(job(cfg))
        assert "error" not in unknown, unknown
        assert unknown["start_configurations"] is None

        # seventh review: start configurations of an earlier version (adopted: their origin is not recorded), the
        # checkpoint lost, one window short, a longer production: the replica exchange starts anew from start
        # configurations made again, whose start is known; what is not recorded is the origin of the windows only
        import json as _json

        import numpy as np

        from cufep.workflow import WINDOWS_ORIGINS, start_record_of

        made = start_record_of(leg_dir / "start_configs.npz")
        made = {**{k: v for k, v in made.items() if k != "start_configurations_made_again"},
                "start_configurations": "walk", "walk_ps": 0.2, "origin_not_recorded": WINDOWS_ORIGINS[0]}
        with np.load(leg_dir / "start_configs.npz") as start:
            arrays = {key: start[key][:-1] for key in start.files if key != "made_with"}
        np.savez(leg_dir / "start_configs.npz", made_with=_json.dumps(made), **arrays)
        (leg_dir / "hrex" / "checkpoint.npz").unlink()
        longer = cfg.model_copy(update={"sampling": cfg.sampling.model_copy(update={"production_ns": 0.01})})
        anew = run_leg_safe(job(longer))
        assert "error" not in anew, anew
        assert anew["start_configurations"].startswith("walk of the given windows")
        assert anew["origin_not_recorded"] == [WINDOWS_ORIGINS[1]]

        # fifth review: a finished leg whose schedule is lost is refused by the run before its result is set aside
        from cufep import run as run_module
        from cufep.config.auto import AutoReport
        from cufep.prep.ligand import load_ligands

        (leg_dir / "schedule.yaml").unlink()
        result = (leg_dir / "result.json").read_bytes()
        ligand = load_ligands(tmp_path / "ligand.sdf")[0]
        monkeypatch.setattr(run_module, "plan", lambda config, log, ligs=None: (config, AutoReport(), None,
                                                                                 [ligand]))
        with pytest.raises(Exception, match="no schedule.yaml"):
            run_module.run(cfg, only_legs=["solvent"], log=lambda line: None)
        assert (leg_dir / "result.json").read_bytes() == result and not (leg_dir / "schedule.yaml").exists()
    finally:
        cpu.setPropertyDefaultValue("DeterministicForces", before_default)


def test_the_configuration_windows_were_started_from_belongs_to_the_start_that_was_made(tmp_path):
    """``start_from`` (the configuration the windows of a leg were started from where it is not the end of the
    pre-equilibration, plan of 2026-11-30) is one of the keys that say how start configurations were made: when a
    replica exchange starts from configurations that were made again, their record becomes the start made again,
    with the configuration that one was started from, and not the one of the earlier samples."""
    import json

    import numpy as np

    from cufep.engine.leg import record_the_start_used
    from cufep.workflow import start_record_of

    md = {"configuration": "the last configuration of MD 0 for the restraint", "trajectory": 0}
    walk = {"start_configurations": "walk of the given windows", "walk_ps": 50.0}
    for earlier, again, expected in (({"start_from": md}, {}, None), ({}, {"start_from": md}, md)):
        np.savez(tmp_path / "start_configs.npz", positions=np.zeros((1, 1, 3)), made_with=json.dumps({
            "start_configurations": "walk", "walk_ps": 5.0, **earlier, "windows": "given", "states": [],
            "start_configurations_made_again": {**walk, **again}}))
        record_the_start_used(tmp_path)
        made = start_record_of(tmp_path / "start_configs.npz")
        assert made.get("start_from") == expected and made["start_configurations"] == walk["start_configurations"]
        assert "start_configurations_made_again" not in made and made["windows"] == "given"


def test_the_legs_of_an_abfe_ligand_take_the_window_settings_of_the_plan_of_2026_11_30(tmp_path):
    """The settings of the plan of 2026-11-30 (issue #26) in the legs of one ligand of the ABFE, end to end on the
    CPU platform (benzene next to an alanine dipeptide, a manual restraint; one preparation for both legs, which
    is most of the time of such a test).

    The complex leg: seven given windows started as a precalculation starts them
    (``lambda_schedule.start_configurations: precalculation``, item 0; that given windows start from the walk
    through them by default is in the test of the checks of the engine above).
    ``lambda_schedule.decoupled_end_start`` (item 2): the three windows with the electrostatics off and
    lambda_sterics 0.25 or less start from MD at the decoupled end, and the record of the start configurations and
    the result say so. ``sampling.record_every_window`` (item 2'): the samples hold the numbers of the binding
    site of every window in every iteration, a file beside them names the columns, and for the coupled window they
    are those of the frames the leg stores; the conditions of the samples do not know of the record.

    The complex leg again, its windows chosen by a precalculation (the default mode) with
    ``lambda_schedule.decoupled_end_start``: the three decoupled-side windows of its first iteration start from the
    decoupled end, and the record of the schedule, that of the start configurations and the result say so.

    The solvent leg: ``lambda_schedule.mode: thermodynamic_length`` (item 3). It has as many windows per stage as
    ``lambda_schedule.windows`` gives it, the two ends of every stage where they were, and its schedule and the
    record of its start configurations say how the windows were placed; the same command again keeps them."""
    import json
    import shutil

    import numpy as np
    import openmm as mm

    from cufep.alchemy.schedule import Schedule
    from cufep.config.schema import Config
    from cufep.engine.leg import PRECALCULATION_START
    from cufep.sampling.site import PROTEIN_NM
    from cufep.sampling.storage import read_samples
    from cufep.workflow import LEG_RUN_FILES, SITE_RECORD, LegJob, load_prepared, run_leg_safe, start_record_of

    cpu = mm.Platform.getPlatformByName("CPU")
    before_default = cpu.getPropertyDefaultValue("DeterministicForces")
    cpu.setPropertyDefaultValue("DeterministicForces", "true")
    try:
        cfg, solvent_job, solvent_dir = _abfe_solvent_leg(tmp_path)
        lig_dir = solvent_dir.parent.parent
        unchanged = cfg.model_dump(mode="json")
        prep = load_prepared(lig_dir / "prep", "complex")
        atoms = list(prep["topology"].atoms())
        # the anchors: the backbone of ALA in one of its two orders, a carbon of benzene and two carbons along the
        # ring from it, whichever choice has both anchor angles nearest to a right angle in the prepared pose.
        # Benzene is not bound to the peptide: anchors near a straight line there (the first three carbons that
        # came, on another machine) leave the rule of the flat angle in the frames of the pre-equilibration, whose
        # MD is not the same to the bit on every machine (CI, 4285e73: theta_B 10.8 to 32.1 degrees). The
        # pre-equilibration of the complex is as short as its settings make it for the same reason: no NVT, no NPT,
        # and two steps of free MD. What no setting shortens remains: the minimisation and the 5000 steps at 1 fs
        # that always follow it (cufep.sampling.equilibrate; review of 5ba5c8a: this comment called the whole
        # pre-equilibration two steps). In a leg in water nothing holds the solute in any part of it, and in the
        # 4 ps of NVT, NPT and free MD it had here before, benzene moved 1.9 to 5.0 A from the prepared pose and
        # turned by tens of degrees (with OpenMM 8.6.1 on CI theta_B went from 118.7 to 17.6 and 18.7 degrees in
        # two of three runs of this test). Where the anchors of the prepared pose are refused all the same, the
        # test chooses others (below).
        at = np.asarray(prep["positions"], dtype=float)
        backbone = [next(a.index for a in atoms if a.residue.name == "ALA" and a.name == n) for n in ("N", "CA", "C")]
        carbons = [i for i in prep["ligand"] if atoms[i].element.symbol == "C"]

        def along_the_ring(i: int) -> list[int]:
            return sorted((j for j in carbons if j != i), key=lambda j: float(np.linalg.norm(at[j] - at[i])))[:2]

        def anchors(poses: np.ndarray, boxes: np.ndarray, within: float) -> tuple[float, list[int], list[int]]:
            """Of the backbone in its two orders, each carbon of benzene and the two ways along the ring from it:
            the anchors with the shortest distance between H0 and G0 among those whose theta_A and theta_B stay
            ``within`` degrees of a right angle in all ``poses`` (distance and angles as the force of the
            restraint measures them), and how far from a right angle they come."""
            from cufep.alchemy.restraints import as_the_force_measures

            def degrees(chain: np.ndarray, a: int, b: int, c: int) -> np.ndarray:
                u, v = chain[:, a] - chain[:, b], chain[:, c] - chain[:, b]
                cosine = (u * v).sum(axis=1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
                return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))

            choices = []
            for h0, h1, h2 in (backbone, backbone[::-1]):
                for g0 in carbons:
                    for g1 in along_the_ring(g0):
                        g2 = next(i for i in along_the_ring(g1) if i != g0)
                        chain = as_the_force_measures(poses[:, [h2, h1, h0, g0, g1, g2]], boxes)
                        worst = max(float(np.abs(90.0 - degrees(chain, 1, 2, 3)).max()),
                                    float(np.abs(90.0 - degrees(chain, 2, 3, 4)).max()))
                        apart = float(np.linalg.norm(chain[:, 3] - chain[:, 2], axis=1).max())
                        choices.append((apart, worst, [h0, h1, h2], [g0, g1, g2]))
            kept = [choice for choice in choices if choice[1] < within]
            assert kept, sorted(choices, key=lambda choice: choice[1])[:3]
            _apart, worst, host_atoms, guest_atoms = min(kept)
            return worst, host_atoms, guest_atoms

        _from_a_right_angle, host, guest = anchors(at[None], np.asarray(prep["box"], dtype=float)[None], 40.0)
        data = cfg.model_dump(mode="json")
        # the windows of this test are the three stages of the first path (the default path `staged` since
        # 2026-12-17 has no restrain stage, so its complex leg has one window fewer)
        data["alchemy"] = {**data["alchemy"], "restraint_schedule": "sequential", "torsion_softening": "off"}
        data["restraints"] = {**data["restraints"], "selection": "manual", "host_atoms": host, "guest_atoms": guest}
        data["sampling"] = {**data["sampling"], "record_every_window": True, "pre_equilibration": {
            **data["sampling"]["pre_equilibration"],
            "complex": {"nvt_ns": 0.0, "npt_ns": 0.0, "md_ns": 0.000008}}}
        data["lambda_schedule"] = {
            **data["lambda_schedule"], "mode": "fixed", "start_configurations": "precalculation",
            "windows": {"complex": {"restrain": 2, "discharge": 2, "vanish": [0.0, 0.5, 0.8, 0.9, 1.0]}},
            "adaptive": {**data["lambda_schedule"]["adaptive"], "equilibration_ps": 0.2},
            "decoupled_end_start": {"enabled": True}}
        config = Config.model_validate(data)

        def complex_job(of: Config) -> LegJob:
            return LegJob(ligand="benzene", leg="complex", repeat=0, lig_dir=str(lig_dir), devices=[None],
                          config=of.model_dump(mode="json"), production_ns=of.sampling.production("complex"),
                          inline=True)

        result = run_leg_safe(complex_job(config))
        leg_dir = lig_dir / "repeat_0" / "complex"
        if "check_angle_not_flat" in str(result.get("error")):
            # the pre-equilibration took benzene to where those anchors come near a straight line (at its end
            # benzene is 1.4 to 3.1 A from the prepared pose here, another way on another machine or thread count;
            # the minimisation and the 5000 steps after it were not measured apart): other anchors, as the refusal
            # asks, chosen from the prepared pose and the frames of that pre-equilibration, which the leg uses
            # again. The rule is met by the choice, whatever course the MD took.
            with np.load(leg_dir / "equil.npz") as eq:
                poses = np.full((2 + len(eq["frames"]), len(atoms), 3), np.nan)
                poses[0], poses[1] = at, eq["positions"]
                poses[2:, eq["frame_atoms"]] = eq["frames"]
                boxes = np.concatenate([np.asarray(prep["box"], dtype=float)[None], eq["box"][None],
                                        eq["frame_boxes"]])
            # (the rule leaves 68 degrees from a right angle with the default force constant)
            _from_a_right_angle, host, guest = anchors(poses, boxes, 55.0)
            data["restraints"] = {**data["restraints"], "host_atoms": host, "guest_atoms": guest}
            config = Config.model_validate(data)
            result = run_leg_safe(complex_job(config))
        assert "error" not in result, result

        # the three decoupled-side windows: 3 x 0.2 ps at the end, then 0.5 ps each (the others 0.2 + 0.5 ps)
        assert result["n_states"] == 7
        end = result["decoupled_end_start"]
        assert (end["windows"], end["sterics_at_most"]) == (3, 0.25)
        assert (end["end_md_ps"], end["walk_back_ps"], end["window_md_ps"]) == pytest.approx((0.6, 0.2, 0.5))
        assert start_record_of(leg_dir / "start_configs.npz")["decoupled_end_start"] == end
        assert result["start_configurations"] == (
            f"{PRECALCULATION_START}, 0.2 ps in each window, then 0.7 ps in each window; the last 3 windows from "
            "0.6 ps of MD at the decoupled end and a walk back, then 0.5 ps in each")
        assert "start_from" not in result

        # the record of every window
        samples = read_samples(leg_dir / "hrex")
        columns = json.loads((leg_dir / SITE_RECORD).read_text())["columns"]
        site = samples["site"]
        assert site.shape == (samples["u"].shape[0], 7, len(columns)) and columns[:2] == ["waters", "protein_atoms"]
        assert np.isfinite(site).all() and (site[:, :, 0] >= 0).all()
        assert "site" not in json.dumps(samples["attrs"]["conditions"]) and "record_every_window" not in json.dumps(
            samples["attrs"]["conditions"])
        # the coupled window: the atoms of the peptide within 0.20 nm of a carbon of benzene, from its frames
        where = {int(a): i for i, a in enumerate(prep["solute"])}
        carbons = [where[i] for i in prep["ligand"] if atoms[i].element.symbol != "H"]
        peptide = [where[i] for i in prep["protein"] if atoms[i].element.symbol != "H"]
        for row, frame in zip(samples["frame_iter"], samples["frames"]):
            apart = np.linalg.norm(frame[peptide][:, None, :] - frame[carbons][None, :, :], axis=2)
            assert site[row, 0, 1] == float((apart.min(axis=1) < PROTEIN_NM).sum())

        # the same leg without its windows and its samples, where a precalculation chooses the windows (it starts
        # with the seven above): the three decoupled-side windows of its first iteration start from the decoupled
        # end with the same MD, and the schedule, the record of the start configurations and the result say so
        for name in LEG_RUN_FILES:
            if (leg_dir / name).is_dir():
                shutil.rmtree(leg_dir / name)
            else:
                (leg_dir / name).unlink(missing_ok=True)
        adaptive = data["lambda_schedule"]["adaptive"]
        chosen = Config.model_validate({**data, "lambda_schedule": {
            **data["lambda_schedule"], "mode": "adaptive", "start_configurations": "walk",
            "adaptive": {**adaptive, "initial_windows": {
                **adaptive["initial_windows"],
                "complex": {"restrain": 2, "discharge": 2, "vanish": [0.0, 0.5, 0.8, 0.9, 1.0]}}}}})
        of_chosen = run_leg_safe(complex_job(chosen))
        assert "error" not in of_chosen, of_chosen
        first = {**end, "windows_of": "the first iteration of the precalculation"}
        assert of_chosen["decoupled_end_start"] == first and of_chosen["n_states"] >= 7
        schedule = Schedule.load(leg_dir / "schedule.yaml")
        assert schedule.mode == "adaptive" and schedule.provenance["decoupled_end_start"] == first
        assert start_record_of(leg_dir / "start_configs.npz")["decoupled_end_start"] == first
        assert of_chosen["start_configurations"] == (
            "walk, 0.2 ps in each window; the last 3 windows of the first iteration of the precalculation from "
            "0.6 ps of MD at the decoupled end and a walk back, then 0.5 ps in each")
        # those windows kept without their start configurations and samples: a walk through them would start none
        # from the decoupled end. Refused, and the schedule is not written again (review of 7d9b4eb)
        for name in ("start_configs.npz", "hrex", "result.json"):
            if (leg_dir / name).is_dir():
                shutil.rmtree(leg_dir / name)
            else:
                (leg_dir / name).unlink(missing_ok=True)
        written = (leg_dir / "schedule.yaml").read_bytes()
        refused = run_leg_safe(complex_job(chosen))
        assert "keeps its lambda windows and has no start configurations of them" in refused["error"], refused
        assert (leg_dir / "schedule.yaml").read_bytes() == written and not (leg_dir / "start_configs.npz").exists()

        # sampling.boosted_end_replicas (hypothesis B, plan of 2026-11-30): one boosted replica at each end of the
        # seven given windows. The samples hold nine states and say two are boosted; the result is that of the seven
        # windows, and its record of REST2 names the replicas and their scales. The same command again keeps the leg.
        for name in LEG_RUN_FILES:
            if (leg_dir / name).is_dir():
                shutil.rmtree(leg_dir / name)
            else:
                (leg_dir / name).unlink(missing_ok=True)
        boosted = Config.model_validate({**data, "sampling": {**data["sampling"], "boosted_end_replicas": 1}})
        of_boosted = run_leg_safe(complex_job(boosted))
        assert "error" not in of_boosted, of_boosted
        assert of_boosted["n_states"] == 7
        assert of_boosted["rest2"]["boosted_end_replicas"] == {"per_end": 1, "attached_to_windows": [6, 1],
                                                               "scales": [pytest.approx(1.5)] * 2}
        from cufep.sampling.storage import stored_layout

        stored = stored_layout(leg_dir / "hrex")[1]
        assert stored["boosted_states"] == 2 and len(stored["states"]) == 9
        assert [s["rest2_scale"] for s in stored["states"][7:]] == [pytest.approx(1.5)] * 2
        assert stored["states"][7]["lambda_sterics"] == 0.0
        assert (stored["states"][8]["lambda_restraints"], stored["states"][8]["lambda_sterics"]) == (1.0, 1.0)
        assert stored["conditions"]["boosted_states"] == 2
        # issue #34, 1.4: every state has its ID, and a boosted replica names the window it was made from: the
        # decoupled end (the last window) and the restrained coupled state (the end of the restrain stage)
        assert stored["state_ids"] == stored["conditions"]["state_ids"] == list(range(9))
        assert stored["parent_state_ids"] == stored["conditions"]["parent_state_ids"] == [None] * 7 + [6, 1]
        assert stored["stage_state_ids"] == {"restrain": [0, 1], "discharge": [1, 2], "vanish": [2, 6]}
        of_the_path = read_samples(leg_dir / "hrex")["attrs"]
        assert (of_the_path["state_ids"], of_the_path["boosted_state_ids"], of_the_path["boosted_parents"]) == (
            list(range(7)), [7, 8], [6, 1])
        assert read_samples(leg_dir / "hrex")["u"].shape[1:] == (7, 7)
        again = run_leg_safe(complex_job(boosted))
        assert "error" not in again and str(again["delta_g_decouple"]) == str(of_boosted["delta_g_decouple"])
        # review of 110b246: the check a run makes before it takes up a leg compared the states of its samples with
        # the windows alone and refused every boosted leg (a resumed or repeated run)
        from cufep.workflow import check_leg_reuse

        prep_info = json.loads((lig_dir / "prep" / "prep.json").read_text())
        check_leg_reuse(boosted, lig_dir, "complex", 0, prep_info, boosted.sampling.production("complex"))

        # the solvent leg: its windows placed by thermodynamic length (it records nothing of a binding site)
        placed = Config.model_validate({**unchanged, "lambda_schedule": {
            **unchanged["lambda_schedule"], "mode": {"complex": "fixed", "solvent": "thermodynamic_length"},
            "windows": {"solvent": {"discharge": 3, "vanish": [0.0, 0.3, 0.6, 1.0]}},
            "adaptive": {**unchanged["lambda_schedule"]["adaptive"], "window_ps": 1.0}}})
        of_solvent = run_leg_safe(solvent_job(placed))
        assert "error" not in of_solvent, of_solvent
        windows = of_solvent["lambda_windows"]
        assert [len(windows[stage]) for stage in ("discharge", "vanish")] == [3, 4]
        assert all((values[0], values[-1]) == (0.0, 1.0) and values == sorted(values) for values in windows.values())
        schedule = Schedule.load(solvent_dir / "schedule.yaml")
        assert schedule.mode == "thermodynamic_length"
        assert schedule.provenance["first_lambda"] == {"discharge": [0.0, 0.5, 1.0], "vanish": [0.0, 0.3, 0.6, 1.0]}
        assert set(schedule.provenance["length_kT"]) == {"discharge", "vanish"}
        made = start_record_of(solvent_dir / "start_configs.npz")
        assert made["windows"] == "placed by thermodynamic length in this precalculation"
        assert of_solvent["start_configurations"] == "walk, 0.2 ps in each window"
        assert of_solvent["lambda_windows_added"] is None and of_solvent["n_states"] == 6
        assert "site" not in read_samples(solvent_dir / "hrex")
        again = run_leg_safe(solvent_job(placed))
        assert "error" not in again, again
        assert again["lambda_windows"] == windows
        assert str(again["delta_g_decouple"]) == str(of_solvent["delta_g_decouple"])
    finally:
        cpu.setPropertyDefaultValue("DeterministicForces", before_default)


def test_the_md_at_the_decoupled_end_runs_before_workers_are_taken_with_the_one_mover_of_the_leg(monkeypatch):
    """Review of bbad9a1: with ``lambda_schedule.decoupled_end_start`` the walk, the MD at the decoupled end and the
    walk back run in the process of the leg before the scheduler is asked for the GPUs of the windows (the workers it
    grants are pinned and waited for the MD at the end), for given windows and for the windows a precalculation
    starts with. The Context of the leg has one mover, which knows which waters interact in it: the one made for the
    MD at the end, with a random stream no worker of a pool has, is the one the windows are run or walked with,
    inline or beside a pool."""
    import itertools
    import types

    import cufep.alchemy.schedule as schedule_module
    import cufep.engine.leg as leg_module
    import cufep.sampling.hrex as hrex_module
    import cufep.sampling.worker as worker_module
    from cufep.alchemy.schedule import AlsSettings, schedule_from_windows
    from cufep.sampling.worker import LEG_PROCESS_WORKER

    order, handed = [], {}
    mover = object()

    starts: list = []                  # the start of the process of the leg the mover was given
    pools: list = []                   # (the device the process holds, the start) each pool was given

    def window_mover_on(spec, ctx, worker_id=0, start=0):
        order.append(("mover", worker_id))
        starts.append(start)
        return mover, 7

    def starts_from_both_ends(ctx, integ, states, *rest):
        order.append("both ends")
        return {"starts": [None] * len(states), "states": [s.to_dict() for s in states], "windows": 2}

    def granted(job, n, work, what):
        order.append("GPUs")
        return devices

    class Pool:
        def __init__(self, spec, devices, log, holds=None, start=0, failures_dir=None):
            pools.append((holds, start, failures_dir))
            order.append("pool")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

    def capture(name):
        def run(*args, **kwargs):
            handed[name] = kwargs
            return name
        return run

    monkeypatch.setattr(worker_module, "window_mover_on", window_mover_on)
    monkeypatch.setattr(schedule_module, "starts_from_both_ends", starts_from_both_ends)
    monkeypatch.setattr(schedule_module, "precalculation_starts", capture("given"))
    monkeypatch.setattr(schedule_module, "adaptive_schedule", capture("adaptive"))
    monkeypatch.setattr(leg_module, "granted_devices", granted)
    monkeypatch.setattr(hrex_module, "WindowPool", Pool)
    from cufep.config.schema import GamdConfig

    sampling = types.SimpleNamespace(time_per_iteration_ps=1.0, gamd=GamdConfig())
    spec = types.SimpleNamespace(temperature_K=300.0, timestep_fs=2.0, gcmc=None)
    stages = ["restrain", "discharge", "vanish"]
    als = AlsSettings(initial_windows={"restrain": 2, "discharge": 2, "vanish": 3})
    schedule = schedule_from_windows(stages, {"restrain": 2, "discharge": 2, "vanish": 3},
                                     {"restrain": 2, "discharge": 2, "vanish": 3})
    end = {"sterics_at_most": 0.5, "end_md_ps": None}
    # the start of the process of the leg (review of 7da8871): 0 as it is started, the count of its starts in a new
    # process after a failure; the mover of the process and the pool take it, and the pool the device the process
    # holds (none here: the Context is a stand-in)
    for (inline, devices), recoveries in itertools.product(((True, [0]), (False, [0, 1])), ([], ["a fault"])):
        job = types.SimpleNamespace(inline=inline, devices=devices, control=None, recoveries=recoveries)
        run = types.SimpleNamespace(job=job,
                                    cfg=types.SimpleNamespace(sampling=sampling),
                                    log=lambda line: None, leg_dir=pathlib.Path("leg"))
        for call in (lambda leg: leg_module.starts_as_a_precalculation(leg, spec, None, None, schedule, als, 10,
                                                                       decoupled_end=end),
                     lambda leg: leg_module.adaptive_windows(leg, spec, None, None, stages, als, 10,
                                                             decoupled_end=end)):
            order.clear()
            handed.clear()
            call(run)
            assert order[:3] == [("mover", LEG_PROCESS_WORKER), "both ends", "GPUs"], order
            assert order[3:] == ([] if inline else ["pool"]), order
            kwargs = next(iter(handed.values()))
            assert kwargs["mover"] is mover and kwargs["decoupled_end"]["windows"] == 2
            assert ("pool" in kwargs) is not inline
            # a pool keeps what a worker that failed was given in the leg's directory (issue #37)
            assert set(starts) == {len(recoveries)} and pools == (
                [] if inline else [(None, len(recoveries), pathlib.Path("leg") / hrex_module.FAILURES_DIR)])
            starts.clear()
            pools.clear()


def test_samples_of_an_earlier_version_are_checked_against_the_windows_the_leg_is_given(tmp_path):
    """Sixth review of PR #18: samples that do not record their conditions but their states, of a leg without its
    schedule that is given one (lambda_schedule.file) with other lambda values in the middle: the check before the
    run compared them with no windows, and the leg was refused only after its result had been set aside and its
    schedule and start configurations written. They are compared with the windows the leg is given."""
    import numpy as np

    from cufep.alchemy.schedule import schedule_from_windows
    from cufep.config.schema import Config
    from cufep.sampling.storage import ConditionsError, LegStorage
    from cufep.workflow import WorkflowError, check_leg_reuse, planned_iterations

    stages = ["discharge", "vanish"]
    made = schedule_from_windows(stages, {"discharge": 3, "vanish": 3}, {"discharge": 3, "vanish": 3})
    other = schedule_from_windows(stages, {"discharge": [0.0, 0.4, 1.0], "vanish": 3}, {"discharge": 3, "vanish": 3})
    made.save(tmp_path / "same.yaml", leg="solvent")
    other.save(tmp_path / "given.yaml", leg="solvent")

    def config(given: str, backend="openmm") -> Config:
        # the schedules this test stores are of the first path, which the leg is therefore run on (the defaults
        # are `staged` and `rotatable` since 2026-12-17, and a schedule of another path is refused)
        return Config.model_validate({"system": {"protein": "p.pdb", "ligand": "l.sdf"},
                                      "backend": {"name": backend},
                                      "alchemy": {"restraint_schedule": "sequential", "torsion_softening": "off"},
                                      "lambda_schedule": {"file": str(tmp_path / given)},
                                      "sampling": {"rest2": {"scale": 1.0}, "equilibration_ns": 0.0025}})

    production_ns = 0.01
    cfg = config("same.yaml")
    plan = planned_iterations(cfg.sampling.time_per_iteration_ps, float(cfg.dynamics.timestep_fs),
                              cfg.sampling.equilibration("solvent"), production_ns)
    # samples of an earlier version that this run could take as they are, but for their windows: the iterations
    # of its plan, recorded with it, at the temperature of the run, without their conditions
    n, total = len(made.states), plan.n_equilibration + plan.n_production
    storage = LegStorage(tmp_path / "lig" / "repeat_0" / "solvent" / "hrex", n, n)
    storage.set_meta(states=[s.to_dict() for s in made.states], temperature_K=298.15,
                     iteration_ps=cfg.sampling.time_per_iteration_ps, n_equilibration_iterations=plan.n_equilibration,
                     n_planned_iterations=total)
    for _ in range(total):
        storage.append(np.zeros((n, n)), np.arange(n), np.ones(n))
    storage.close()
    # Only explicit stock can resume these legacy samples with no record of their pre-equilibration.
    with pytest.raises(WorkflowError, match="equil.npz"):
        check_leg_reuse(config("same.yaml", "cupotential"), tmp_path / "lig", "solvent", 0, {}, production_ns)
    check_leg_reuse(cfg, tmp_path / "lig", "solvent", 0, {"made_from": {}}, production_ns)    # their own windows
    with pytest.raises(ConditionsError, match="the lambda states"):
        check_leg_reuse(config("given.yaml"), tmp_path / "lig", "solvent", 0, {"made_from": {}}, production_ns)


def test_the_context_of_a_leg_started_again_draws_new_random_streams():
    """Review of 7da8871 (P2): the workers of a precalculation drew new random streams in a leg started again after
    a failure, the Context of the process of the leg (its integrator and barostat, the walk between the windows, its
    water moves) the same ones. It takes the start of the process too; the first start keeps the seeds it always
    had."""
    import types

    from cufep.engine.leg import leg_seeds, start_of_the_process

    assert leg_seeds(100, 0) == (106, 105)                            # as before for a leg as it is started
    again, third = leg_seeds(100, 1), leg_seeds(100, 2)
    assert len({(106, 105), again, third}) == 3 and min(again + third) > 0
    assert start_of_the_process(types.SimpleNamespace()) == 0
    assert start_of_the_process(types.SimpleNamespace(recoveries=["a fault", "another"])) == 2


def test_a_leg_that_waits_for_its_solvent_leg_waits_while_that_leg_is_started_again(tmp_path, monkeypatch):
    """Review of 7da8871 (P2): the complex leg of an edge waits for the windows of its solvent leg; it took the error
    of a solvent leg that the scheduler was about to start again in a new process for a failure, and failed. The
    error says whether the leg goes on (``new_process``: the error calls for it, a scheduler runs the leg and it has
    starts left), and the complex leg waits while it does."""
    import json
    import os
    import types

    import cufep.rbfe.leg as rbfe_leg
    from cufep import workflow
    from cufep.alchemy.schedule import schedule_from_windows
    from cufep.scheduler import JOB_ATTEMPTS
    from cufep.workflow import WorkflowError, write_leg_error

    fault = RuntimeError("Error invoking kernel: CUDA_ERROR_LAUNCH_FAILED (719)")
    solvent = tmp_path / "edge" / "repeat_0" / "solvent"

    scheduler_control = object()

    def job(recoveries, control=scheduler_control):
        return types.SimpleNamespace(control=control, inline=False, recoveries=recoveries,
                                     identity=lambda: {"edge": "a~b", "leg": "solvent", "repeat": 0})

    assert write_leg_error(solvent, "x", job([]), exc=fault)["new_process"] is True
    assert write_leg_error(solvent, "x", job(["a"] * (JOB_ATTEMPTS - 1)), exc=fault)["new_process"] is False
    assert write_leg_error(solvent, "x", job([], control=None), exc=fault)["new_process"] is False

    # started again: the complex leg waits, and takes the windows the solvent leg has in its new process
    write_leg_error(solvent, "RuntimeError: ...", job([]), exc=fault)
    stages = ["discharge", "vanish"]

    def sleep(seconds):
        if seconds != rbfe_leg.WAIT_SECONDS:
            return
        # the new process starts the solvent leg again (begin_leg removes its error and the records of it), and the leg
        # writes its windows after its start
        workflow.begin_leg(solvent)
        schedule_from_windows(stages, {"discharge": 2, "vanish": 2}, {"discharge": 2, "vanish": 2}).save(
            solvent / "schedule.yaml")
        (solvent / "start_configs.npz").write_bytes(b"")
        later = (solvent / workflow.STARTED_FILE).stat().st_mtime_ns + 1_000_000
        for name in ("schedule.yaml", "start_configs.npz"):
            os.utime(solvent / name, ns=(later, later))

    class Scheduler:                                    # it starts the solvent leg again, and tells no end of it
        def leg_ended(self, leg_dir):
            return None

        def serial(self):
            pass

    monkeypatch.setattr(rbfe_leg.time, "sleep", sleep)
    lines = []
    schedule = rbfe_leg._schedule_from_solvent(None, tmp_path / "edge", 0, lines.append, Scheduler())
    assert len(schedule.states) == 3 and lines[0].startswith("waiting for the lambda windows of the solvent leg")

    # failed for good: the complex leg fails with it
    for name in ("schedule.yaml", "start_configs.npz"):
        (solvent / name).unlink()
    write_leg_error(solvent, "RuntimeError: ...", job(["a"] * (JOB_ATTEMPTS - 1)), exc=fault)
    assert json.loads((solvent / "error.json").read_text())["new_process"] is False
    with pytest.raises(WorkflowError, match="the solvent leg of this edge failed before it had its windows"):
        rbfe_leg._schedule_from_solvent(None, tmp_path / "edge", 0, lines.append)

    # on the CPU (no scheduler) nothing starts the solvent leg again in a new process: the same record ends the wait at
    # once (review of 97b74b9: a complex leg on the CPU waited for ever)
    write_leg_error(solvent, "RuntimeError: ...", job([]), exc=fault)
    assert json.loads((solvent / "error.json").read_text())["new_process"] is True
    slept = []
    monkeypatch.setattr(rbfe_leg.time, "sleep", slept.append)
    with pytest.raises(WorkflowError, match="the solvent leg of this edge failed before it had its windows"):
        rbfe_leg._schedule_from_solvent(None, tmp_path / "edge", 0, lines.append)
    assert slept == []


def test_a_leg_that_waits_for_its_solvent_leg_ends_when_the_scheduler_tells_its_end(tmp_path, monkeypatch):
    """Review of 16f5af5 (P1): the solvent leg ended without a record and its error could not be written; the
    complex leg found no file and waited for ever. It ends when the scheduler tells it that the solvent leg ended for
    good, and waits while it is not told and the solvent leg computes its windows (no file)."""
    import types

    import cufep.rbfe.leg as rbfe_leg
    from cufep.workflow import WorkflowError

    solvent = tmp_path / "edge" / "repeat_0" / "solvent"
    solvent.mkdir(parents=True)

    class Control:
        def __init__(self, told_after):
            self.looks, self.told_after = 0, told_after

        def leg_ended(self, leg_dir):
            assert leg_dir == solvent
            self.looks += 1
            return self.told if self.looks > self.told_after else None

        def serial(self):
            pass

    from cufep.backends.base import starts_the_leg_again
    from cufep.workflow import write_leg_error

    monkeypatch.setattr(rbfe_leg.time, "sleep", lambda seconds: None)
    control = Control(told_after=200)                      # longer than every limit of the files
    control.told = "the job process ended without a result (exit code 3)"
    with pytest.raises(WorkflowError, match="is not started again .the scheduler: the job process ended without"):
        rbfe_leg._schedule_from_solvent(None, tmp_path / "edge", 0, lambda line: None, control)
    assert control.looks == 201
    # review of 00ed004 (P2): the error of the solvent leg it names (a fault, a refusal of the MPS server) does not
    # start the complex leg again in a new process
    for told in ("Exception: Error invoking kernel: CUDA_ERROR_LAUNCH_FAILED (719)",
                 "WorkerError: worker 4 failed to start: CUDA_ERROR_MPS_SERVER_NOT_READY (807)"):
        control = Control(told_after=0)
        control.told = told
        with pytest.raises(WorkflowError) as caught:
            rbfe_leg._schedule_from_solvent(None, tmp_path / "edge", 0, lambda line: None, control)
        assert not starts_the_leg_again(caught.value)
        job = types.SimpleNamespace(control=object(), inline=False, recoveries=[],
                                    identity=lambda: {"edge": "a~b", "leg": "complex", "repeat": 0})
        err = write_leg_error(tmp_path / "edge" / "repeat_0" / "complex", str(caught.value), job, exc=caught.value)
        assert err["new_process"] is False


def test_a_leg_that_waits_for_its_solvent_leg_fails_when_the_error_of_that_leg_cannot_be_read(tmp_path, monkeypatch):
    """Review of 502b183 (P2): an error of the solvent leg that cannot be read (damaged) kept the complex leg waiting
    for ever. A file that is not there (removed as the solvent leg starts again) is waited for; one that is there and
    cannot be read in a few looks in a row ends the wait."""
    import cufep.rbfe.leg as rbfe_leg
    from cufep.workflow import WorkflowError

    solvent = tmp_path / "edge" / "repeat_0" / "solvent"
    solvent.mkdir(parents=True)
    # damaged, and JSON that is no record (null: review of a0b838d)
    for damaged in ('{"error": ', 'null'):
        (solvent / "error.json").write_text(damaged)
        looks = []
        monkeypatch.setattr(rbfe_leg.time, "sleep", lambda seconds, looks=looks: looks.append(seconds))
        with pytest.raises(WorkflowError, match="cannot be read in 3 looks"):
            rbfe_leg._schedule_from_solvent(None, tmp_path / "edge", 0, lambda line: None)
        # (the waits between the looks; each look reads a record that cannot be read again a second apart, as the one
        # reader of the state of a leg reads every record)
        assert looks.count(rbfe_leg.WAIT_SECONDS) == rbfe_leg.UNREADABLE_LOOKS - 1


def test_a_complex_leg_takes_at_once_the_windows_its_solvent_leg_has_also_after_a_new_start(tmp_path, monkeypatch):
    """Review of 97b74b9 (item 30, and the independent review of b260f50): a rule of the times of the files counted
    only windows written after the start of the solvent leg in its directory. A solvent leg that goes on from its
    windows (a resume, or a start in a new process after a fatal GPU error) has a start newer than its windows, and
    the complex leg waited for the end of its production. Windows that a run determines again are set aside as their
    leg is begun, before its process starts (the scheduler), so the windows there are taken at once."""
    import os
    from types import SimpleNamespace

    import cufep.rbfe.leg as rbfe_leg
    from cufep import workflow
    from cufep.alchemy.schedule import fixed_schedule

    solvent = tmp_path / "edge" / "repeat_0" / "solvent"
    workflow.begin_leg(solvent)                                              # its first start
    fixed_schedule(rbfe_leg.STAGES, {s: 3 for s in rbfe_leg.STAGES}).save(solvent / "schedule.yaml")
    (solvent / "start_configs.npz").write_bytes(b"x")
    first = (solvent / workflow.STARTED_FILE).stat().st_mtime_ns
    for name in ("schedule.yaml", "start_configs.npz"):
        os.utime(solvent / name, ns=(first + 10**9, first + 10**9))
    workflow.begin_leg(solvent)                                              # started again in a new process
    os.utime(solvent / workflow.STARTED_FILE, ns=(first + 2 * 10**9, first + 2 * 10**9))
    waits = []

    def sleep(seconds):
        waits.append(seconds)
        if len(waits) > 5:
            raise AssertionError("the complex leg waits on")      # (it fails, never hangs, on a wait that does not end)

    monkeypatch.setattr(rbfe_leg.time, "sleep", sleep)
    control = SimpleNamespace(leg_ended=lambda leg_dir: None, serial=lambda: None, leg_of_this_run=lambda leg_dir: True)
    schedule = rbfe_leg._schedule_from_solvent(None, tmp_path / "edge", 0, lambda line: None, control)
    assert len(schedule.states) == 4 and waits == []


@pytest.mark.parametrize("of_this_run", [False, True])
def test_a_complex_leg_ends_at_once_when_its_solvent_leg_is_not_run_and_has_no_windows(tmp_path, monkeypatch,
                                                                                    of_this_run):
    """The class of items 28-29 of the review of 97b74b9 on the GPUs: the complex leg of an edge waited for ever for
    the windows of a solvent leg that the run did not run (``--leg complex``), which nothing makes. The scheduler says
    whether it runs that leg: one it does not run ends the wait at once; one it runs is waited for."""
    from types import SimpleNamespace

    import cufep.rbfe.leg as rbfe_leg
    from cufep.workflow import WorkflowError

    (tmp_path / "edge" / "repeat_0" / "solvent").mkdir(parents=True)

    class Limit(BaseException):
        pass

    waits = []

    def sleep(seconds):
        waits.append(seconds)
        if len(waits) > 5:
            raise Limit()

    monkeypatch.setattr(rbfe_leg.time, "sleep", sleep)
    control = SimpleNamespace(leg_ended=lambda leg_dir: None, serial=lambda: None,
                              leg_of_this_run=lambda leg_dir: of_this_run)
    if of_this_run:
        with pytest.raises(Limit):
            rbfe_leg._schedule_from_solvent(None, tmp_path / "edge", 0, lambda line: None, control)
    else:
        with pytest.raises(WorkflowError, match="has no windows and is not run in this run"):
            rbfe_leg._schedule_from_solvent(None, tmp_path / "edge", 0, lambda line: None, control)
        assert waits == []


@pytest.mark.parametrize("path", ["sequential", "staged", "synchronous"])
def test_old_solvent_samples_are_not_refused_for_the_path_of_the_complex_leg(tmp_path, path):
    """The owner's review of e0fe611: samples of a solvent leg that record no conditions were refused for a run whose
    complex leg is on another path (`alchemy.restraint_schedule`), which the solvent leg does not have: it carries no
    restraint, and neither its path nor its record holds that setting. Its own states are still compared, so a
    schedule with other lambda values in the middle is refused on every path."""
    import numpy as np

    from cufep.alchemy.schedule import schedule_from_windows
    from cufep.config.schema import Config
    from cufep.sampling.storage import LegStorage
    from cufep.workflow import unrecorded_samples_problems

    recommended = {"discharge": [0.0, 0.5, 1.0], "vanish": [0.0, 0.5, 1.0]}
    same = schedule_from_windows(["discharge", "vanish"], {"discharge": 3, "vanish": 3}, recommended)
    other = schedule_from_windows(["discharge", "vanish"], {"discharge": [0.0, 0.4, 1.0], "vanish": 3}, recommended)
    states = [x.to_dict() for x in same.states]
    hrex = tmp_path / f"{path}-hrex"
    storage = LegStorage(hrex, len(states), 2)
    storage.check_conditions({"temperature_K": 298.15, "states": states, "iteration_ps": 2.5,
                              "n_equilibration_iterations": 400, "n_planned_iterations": 404})
    for _ in range(404):                      # 400 iterations of equilibration (1 ns at 2.5 ps) and 4 of production
        storage.append(np.zeros((len(states), len(states))), np.arange(len(states)), np.ones(len(states)))
    storage.close()
    attrs = {"temperature_K": 298.15, "states": states, "iteration_ps": 2.5, "n_equilibration_iterations": 400,
             "n_planned_iterations": 404}
    cfg = Config.model_validate({"system": {"protein": "p.pdb", "ligand": "l.sdf"},
                                 "alchemy": {"restraint_schedule": path, "torsion_softening": "off"},
                                 "sampling": {"time_per_iteration_ps": 2.5}})
    kept = unrecorded_samples_problems(attrs, 404, hrex, cfg, "solvent", 0.01, states, 4.0)
    assert kept == [], kept
    changed = unrecorded_samples_problems(attrs, 404, hrex, cfg, "solvent", 0.01,
                                          [x.to_dict() for x in other.states], 4.0)
    assert changed and any("lambda states" in item for item in changed), changed
