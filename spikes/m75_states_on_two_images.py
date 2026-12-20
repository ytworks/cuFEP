"""The energies of every state of a recorded leg and the forces on its atoms in every state, on both backends and on
a high-precision reference, in the image this runs in; then two images side by side (plan of 2026-12-20, checks A4
and C3, as the review of 5ba5c8a asked for them).

Three steps, each a mode:

``keep NAME=abfe:RUN:LIGAND:REPEAT:LEG | NAME=rbfe:RUN:EDGE:LEG[@STATE,STATE...] ...``
    In the image the record was made with: the LegSpec of the leg as the run built it, held to the conditions its
    samples record (nothing is kept of a leg whose System this tree builds otherwise), with one configuration of its
    checkpoint: positions, box, the state it was in, its waters that interact. Without ``@``: that of replica 0,
    written to ``spikes/out/m75/legs/NAME.pkl``. With ``@7,8,9``: those of the replicas that were in the states
    7, 8 and 9, written to ``NAME@7.pkl`` and so on. A name that is kept already is not written again. The System is
    built once, here, and every image is given its XML.

``energies TAG [--device 0] [--plugin-may-refuse] [--legs NAME,NAME]``
    In any image, one GPU, into ``spikes/out/m75/TAG``, which must not hold anything yet (review of 5ba5c8a: a
    measurement repeated under a tag whose Context was refused this time left the file of the time before, and the
    comparisons took it). ``--legs`` measures only the kept configurations named. For each kept leg and each of
    stock OpenMM, cuPotential and the reference (stock OpenMM
    in double precision with an Ewald tolerance of 1e-6, the reference of ``tests/gpu/test_gpu.py``): the Context a
    worker of the leg makes (``ReplicaWorker``: the System prepared by the backend, the barostat, the integrator),
    loaded with the kept configuration; the reduced potentials of every state (the evaluator of the worker); then,
    for every state, the state set as the worker sets it before its MD (``set_state``) and the potential energy and
    the forces taken at once (review of 5ba5c8a: they were taken once, after the evaluator, which leaves the
    parameters of the Context where its last evaluation put them). Written to ``TAG/NAME.BACKEND.npz``;
    ``TAG/done.json`` names what this run wrote, with the checksum of each kept configuration it measured, what
    was refused and what failed. A failure is the exit status 1. A refusal is one thing only: the plugin answered
    that it does not solve constraints that need CCMA (``CcmaRefused`` of ``CuPotentialBackend.check_system``), and
    it is no failure only with ``--plugin-may-refuse``, which is said for an image of NVIDIA's plugin 0.3.5 and for
    no other. A plugin that could not be asked is a failure (review of e68de0d: its error names the same
    constraints, and by a part of that text it was taken for the refusal, with the exit status 0).

``compare TAG_A TAG_B``, ``backends TAG`` and ``reference TAG [--states NAME]``
    The largest differences per leg, only among what the runs of the tags wrote (``done.json``): between two images
    on each backend; between the two backends in one image; of each backend against the reference. Reduced
    potentials in kT (as they are, and between the windows: each minus that of the first state); the potential
    energy and the forces relative, the largest over the states with its state. ``reference`` adds an analysis of
    the states within 50 kT of the lowest of the reference, each minus the lowest one; ``--states NAME`` lists every
    state of one kept configuration. A pair that cannot be compared, other than for the refusal, is the exit status
    1, in ``--states`` too; so are two tags that measured another configuration under one name. The script reports
    numbers; it decides nothing.

    scripts/in_docker.sh --image cufep:OLD python spikes/m75_states_on_two_images.py keep ...
    scripts/in_docker.sh --image cufep:OLD --gpus 1 python spikes/m75_states_on_two_images.py energies old \
        --plugin-may-refuse
    scripts/in_docker.sh --image cufep:NEW --gpus 1 python spikes/m75_states_on_two_images.py energies new
    scripts/in_docker.sh python spikes/m75_states_on_two_images.py compare old new
    scripts/in_docker.sh python spikes/m75_states_on_two_images.py reference new
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "out" / "m75"
BACKENDS = ("openmm", "cupotential")
#: stock OpenMM in double precision with this Ewald tolerance: what tests/gpu/test_gpu.py holds each backend to
#: (assert_backends_give_the_energies_of_a_tight_ewald_sum)
REFERENCE = "reference"
REFERENCE_EWALD_TOLERANCE = 1e-6
#: the whole text of the refusal as ``done.json`` holds it (CuPotentialBackend.check_system; ``BackendError`` in the
#: records made before the refusal had an error of its own). What is recorded as refused with another text is no
#: refusal
RECORDED_REFUSAL = re.compile(r"(?:CcmaRefused|BackendError): the System has \d+ constraint\(s\) that need CCMA, "
                              r"which the integrator of the plugin cannot solve \(it solves only SETTLE and SHAKE "
                              r"clusters\)")
#: the states of the added analysis of ``reference``: within this many kT of the lowest reduced potential
NEAR_KT = 50.0


def abfe_leg(run: Path, ligand: str, repeat: int, leg: str):
    """(LegSpec, directory) of a leg of a recorded absolute run, as :func:`cufep.workflow.conditions_of_this_run`
    builds it."""
    from cufep.alchemy.lddm import restraint_from_dict
    from cufep.alchemy.schedule import Schedule
    from cufep.config.schema import Config, read_settings
    from cufep.sampling.storage import stored_conditions
    from cufep.workflow import (
        SETTINGS_ADDED,
        alchemical_box,
        alchemical_leg,
        leg_spec,
        leg_system,
        load_prepared,
        replica_state_ids,
        replica_states,
    )

    record = read_settings(run / "resolved_config.yaml")
    data = dict(record, **{section: {**added, **record[section]} for section, added in SETTINGS_ADDED.items()
                           if isinstance(record.get(section), dict)})
    cfg = Config.model_validate(data)
    lig_dir = run / ligand
    leg_dir = lig_dir / f"repeat_{repeat}" / leg
    is_complex = leg == "complex"
    prep = load_prepared(lig_dir / "prep", leg)
    prep_info = json.loads((lig_dir / "prep" / "prep.json").read_text())
    eq = np.load(leg_dir / "equil.npz")
    restraint = restraint_from_dict(json.loads((leg_dir / "restraint.json").read_text())["restraint"]) \
        if is_complex else None
    system, gcmc = leg_system(cfg, prep, leg)
    built = alchemical_leg(cfg, system, prep, alchemical_box(eq, gcmc, leg_dir), restraint, is_complex, gcmc)
    schedule = Schedule.load(leg_dir / "schedule.yaml")
    _n, stored = stored_conditions(leg_dir / "hrex")
    barostat = prep_info["complex_barostat"] if is_complex else "isotropic"
    spec = leg_spec(cfg, built, replica_states(cfg, leg, schedule), barostat, float(eq["timestep_fs"]),
                    str(stored["backend"]), 0, **replica_state_ids(cfg, leg, schedule))
    return spec, leg_dir, stored


def rbfe_leg(run: Path, edge: str, leg: str):
    """(LegSpec, directory) of a leg of a recorded relative run, as :func:`cufep.rbfe.leg.check_leg_reuse` builds
    it, with the settings of the record (``spikes/m39``)."""
    import yaml

    from cufep.rbfe.config import RbfeConfig
    from cufep.rbfe.leg import STAGES, build_leg, hybrid_gcmc, hybrid_leg_spec
    from cufep.sampling.storage import stored_conditions
    from cufep.workflow import _schedule_of_this_leg, planned_iterations

    m39 = importlib.util.spec_from_file_location("m39", Path(__file__).with_name("m39_same_system_as_a_record.py"))
    module = importlib.util.module_from_spec(m39)
    m39.loader.exec_module(module)
    data, _filled = module.settings_of_the_record(yaml.safe_load((run / "resolved_config.yaml").read_text()))
    rcfg = RbfeConfig.model_validate(data)
    edge_dir = run / "edges" / edge
    leg_dir = edge_dir / "repeat_0" / leg
    schedule = _schedule_of_this_leg(leg_dir / "schedule.yaml", leg, STAGES)
    _n, stored = stored_conditions(leg_dir / "hrex")
    with np.load(leg_dir / "equil.npz") as eq:
        timestep_fs = float(eq["timestep_fs"])
    quiet = lambda _message: None                                    # noqa: E731
    built = build_leg(rcfg, edge_dir, leg)
    gcmc = hybrid_gcmc(rcfg, built, leg, quiet)
    plan = planned_iterations(rcfg.sampling.time_per_iteration_ps, timestep_fs, rcfg.sampling.equilibration(leg),
                              rcfg.sampling.production(leg))
    spec = hybrid_leg_spec(rcfg, built, gcmc, leg, f"{edge}/r0/{leg}", [s.to_dict() for s in schedule.states],
                           str(stored["backend"]), timestep_fs, plan.steps_per_iteration)
    return spec, leg_dir, stored


def keep(*legs: str) -> int:
    from cufep.sampling.storage import conditions_differences

    (OUT / "legs").mkdir(parents=True, exist_ok=True)
    refused = 0
    for item in legs:
        name, _, where = item.partition("=")
        where, _, at = where.partition("@")
        kind, *parts = where.split(":")
        if kind == "abfe":
            run, ligand, repeat, leg = parts
            spec, leg_dir, stored = abfe_leg(Path(run), ligand, int(repeat), leg)
        elif kind == "rbfe":
            run, edge, leg = parts
            spec, leg_dir, stored = rbfe_leg(Path(run), edge, leg)
        else:
            raise SystemExit(f"{item}: abfe:RUN:LIGAND:REPEAT:LEG or rbfe:RUN:EDGE:LEG")
        differing = conditions_differences(stored, spec.conditions())
        if differing:
            refused += 1
            print(f"{name}: NOT KEPT: the System built here is not the one of its samples: " + "; ".join(differing))
            continue
        checksum = spec.conditions()["system_sha256"][:12]
        with np.load(leg_dir / "hrex" / "checkpoint.npz", allow_pickle=False) as checkpoint:
            state_of_replica = np.asarray(checkpoint["state_of_replica"])
            if at:
                picks = []
                for state in (int(text) for text in at.split(",")):
                    (replica,) = np.flatnonzero(state_of_replica == state)
                    picks.append((f"{name}@{state}", int(replica)))
            else:
                picks = [(name, 0)]
            for kept_name, replica in picks:
                file = OUT / "legs" / f"{kept_name}.pkl"
                if file.exists():
                    refused += 1
                    print(f"{kept_name}: NOT KEPT: {file} is there already")
                    continue
                kept = {"spec": spec, "positions": np.array(checkpoint["positions"][replica]),
                        "box": np.array(checkpoint["boxes"][replica]), "state": int(state_of_replica[replica]),
                        "water_on": (np.array(checkpoint["water_on"][replica]) if "water_on" in checkpoint.files
                                     else None),
                        "source": str(leg_dir), "recorded_backend": str(stored["backend"])}
                file.write_bytes(pickle.dumps(kept))
                print(f"{kept_name}: kept ({spec.n_atoms} atoms, {spec.n_states} states, the configuration of "
                      f"replica {replica} in state {kept['state']}, recorded on {kept['recorded_backend']}, System "
                      f"{checksum})")
    return 1 if refused else 0


def reference_xml(system_xml: str) -> str:
    """The System with the Ewald tolerance of the reference."""
    import openmm as mm

    system = mm.XmlSerializer.deserialize(system_xml)
    for force in system.getForces():
        if isinstance(force, mm.NonbondedForce):
            force.setEwaldErrorTolerance(REFERENCE_EWALD_TOLERANCE)
    return mm.XmlSerializer.serialize(system)


def energies(tag: str, *options: str) -> int:
    import openmm as mm
    import openmm.unit as u

    from cufep.backends.base import backend_precision
    from cufep.sampling.states import set_state
    from cufep.sampling.worker import ReplicaWorker, SharedArrays

    device = int(options[options.index("--device") + 1]) if "--device" in options else 0
    may_refuse = "--plugin-may-refuse" in options
    only = options[options.index("--legs") + 1].split(",") if "--legs" in options else None
    out = OUT / tag
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} holds something already: a measurement is written under a tag of its own")
    files = [file for file in sorted((OUT / "legs").glob("*.pkl")) if only is None or file.stem in only]
    if only is not None and set(only) != {file.stem for file in files}:
        raise SystemExit(f"--legs {','.join(only)}: not all of them are kept in {OUT / 'legs'}")
    if not files:
        raise SystemExit(f"nothing is kept in {OUT / 'legs'}: there is nothing to measure")
    out.mkdir(parents=True, exist_ok=True)
    done = {"openmm": mm.version.full_version, "plugin_may_refuse": may_refuse, "kept": {}, "written": [],
            "refused": {}, "failed": {}}
    for file in files:
        content = file.read_bytes()
        done["kept"][file.stem] = hashlib.sha256(content).hexdigest()
        kept = pickle.loads(content)
        for backend in (REFERENCE, *BACKENDS):
            name = f"{file.stem}.{backend}.npz"
            if backend == REFERENCE:
                spec = dataclasses.replace(kept["spec"], backend="openmm", precision="double",
                                           system_xml=reference_xml(kept["spec"].system_xml))
            else:
                spec = dataclasses.replace(kept["spec"], backend=backend,
                                           precision=backend_precision(backend, kept["spec"].precision))
            arrays = SharedArrays(1, spec.n_atoms, spec.n_states, n_waters=spec.n_switched_waters)
            try:
                worker = ReplicaWorker(spec, device, arrays)
            except Exception as exc:  # noqa: BLE001  a backend that refuses the System is said so
                said = f"{type(exc).__name__}: {str(exc)[:300]}"
                kind = outcome(exc, backend, may_refuse)
                done[kind][name] = said
                print(f"{file.stem} on {backend}: {kind.upper()}: {said}"
                      + (" (a refusal is no failure only with --plugin-may-refuse)"
                         if kind == "failed" and is_the_refusal(exc, backend) else ""), flush=True)
                arrays.close()
                continue
            ctx = worker.context
            ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in kept["box"]])
            ctx.setPositions(kept["positions"])
            set_state(ctx, worker.states[kept["state"]])
            if worker.gcmc is not None:
                worker.gcmc.set_on(kept["water_on"] > 0.5)
            reduced, volume = worker.evaluator.reduced_potentials()
            system = ctx.getSystem()
            atoms = [i for i in range(system.getNumParticles()) if not system.isVirtualSite(i)]
            energy = np.empty(len(worker.states))
            forces = np.empty((len(worker.states), len(atoms), 3))
            for k, state in enumerate(worker.states):
                set_state(ctx, state)                          # as the worker sets it before the MD of the state
                at = ctx.getState(getEnergy=True, getForces=True)
                energy[k] = at.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole)
                forces[k] = at.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)[atoms]
            np.savez(out / name, u=np.asarray(reduced), volume=float(volume), energy=energy, forces=forces,
                     state=int(kept["state"]),
                     integrator=type(worker.integrator).__module__ + "." + type(worker.integrator).__name__)
            done["written"].append(name)
            print(f"{file.stem} on {backend}: {len(reduced)} states, u[{kept['state']}] = "
                  f"{float(reduced[kept['state']]):.4f} kT, integrator {type(worker.integrator).__module__}",
                  flush=True)
            worker.close()
            del worker, ctx
            arrays.close()
    (out / "done.json").write_text(json.dumps(done, indent=1))
    print(f"{tag}: {len(done['written'])} written, {len(done['refused'])} refused for constraints that need CCMA, "
          f"{len(done['failed'])} failed")
    return 1 if done["failed"] else 0


def is_the_refusal(exc: BaseException, backend: str) -> bool:
    """Whether ``exc`` is the plugin's answer that it does not solve constraints that need CCMA, by its type."""
    from cufep.backends.cupotential import CcmaRefused

    return backend == "cupotential" and isinstance(exc, CcmaRefused)


def outcome(exc: BaseException, backend: str, may_refuse: bool) -> str:
    """Under which name ``done.json`` records a Context that was not made: "refused" for the refusal where the
    image may refuse (``--plugin-may-refuse``), "failed" for everything else."""
    return "refused" if may_refuse and is_the_refusal(exc, backend) else "failed"


def written(tag: str) -> dict:
    """What the run of ``tag`` wrote (``done.json``); a tag without it is not compared."""
    file = OUT / tag / "done.json"
    if not file.exists():
        raise SystemExit(f"{file} is not there: the measurement of {tag} did not end, or is of an earlier version "
                         "of this script")
    return json.loads(file.read_text())


def legs_of(*records: dict) -> list[str]:
    """The kept configurations the runs of these records measured (all that are kept, for a record made before it
    named them), in the order of their names: what a comparison has a row for."""
    names = set()
    for done in records:
        names |= set(done["kept"]) if "kept" in done else {file.stem for file in (OUT / "legs").glob("*.pkl")}
    return sorted(names)


def measured(tag: str, done: dict, name: str) -> tuple[Path | None, str]:
    """(the file, "") of what the run of ``tag`` wrote as ``name``, or (None, why it is not there)."""
    if name in done["written"]:
        return OUT / tag / name, ""
    if name in done["refused"]:
        if RECORDED_REFUSAL.fullmatch(done["refused"][name]):
            return None, "refused for constraints that need CCMA"
        return None, f"FAILED: recorded as refused, but it is not the refusal: {done['refused'][name]}"
    return None, f"FAILED: {done['failed'].get(name, 'not measured')}"


def largest(values: np.ndarray) -> tuple[float, int]:
    return float(np.max(values)), int(np.argmax(values))


def differences(one: Path, other: Path) -> dict | str:
    """``one`` against ``other``: each largest difference with the state it is at; why they are not compared, if
    one of them holds a value that is no finite number (a largest difference would hide it or be none itself)."""
    a, b = np.load(one), np.load(other)
    for file, data in ((one, a), (other, b)):
        if not all(bool(np.isfinite(data[key]).all()) for key in ("u", "energy", "forces")):
            return f"FAILED: {file.parent.name}/{file.name} holds a value that is no finite number"
    windows = np.abs((a["u"] - a["u"][0]) - (b["u"] - b["u"][0]))
    # the added analysis: the states near the lowest of ``other``, each minus the lowest one (minus the first
    # state, a first state far above the lowest would put its own difference into every one of them)
    lowest = int(np.argmin(b["u"]))
    near = (b["u"] - b["u"][lowest]) <= NEAR_KT
    from_lowest = np.abs((a["u"] - a["u"][lowest]) - (b["u"] - b["u"][lowest]))
    return {"u": largest(np.abs(a["u"] - b["u"])), "windows": largest(windows),
            "windows_near": (float(np.max(from_lowest[near])),
                             int(np.flatnonzero(near)[np.argmax(from_lowest[near])]), int(np.sum(near)), lowest),
            "energy": largest(np.abs(a["energy"] - b["energy"]) / np.abs(b["energy"])),
            "forces": largest(np.linalg.norm(a["forces"] - b["forces"], axis=(1, 2))
                              / np.linalg.norm(b["forces"], axis=(1, 2))),
            "states": len(b["u"])}


def table(rows: list[tuple[str, dict | str]]) -> int:
    """Print the rows; returns how many could not be compared for another reason than the known refusal."""
    print(f"{'leg and backend':46s} {'u, kT':>9s} {'windows, kT (state)':>20s} {'energy, rel (state)':>20s} "
          f"{'forces, rel (state)':>20s}")
    missing = 0
    if not rows:
        print("nothing was measured: there is nothing to compare")
        missing = 1
    for name, d in rows:
        if isinstance(d, str):
            print(f"{name:46s} not compared: {d}")
            missing += "FAILED" in d
        else:
            print(f"{name:46s} {d['u'][0]:9.2e} " + " ".join(f"{d[key][0]:15.2e} ({d[key][1]:2d})"
                                                              for key in ("windows", "energy", "forces")))
    return missing


def pair(tag_a: str, done_a: dict, name_a: str, tag_b: str, done_b: dict, name_b: str) -> dict | str:
    stem = name_a.rsplit(".", 2)[0]
    sums = [done.get("kept", {}).get(stem) for done in (done_a, done_b)]
    if None not in sums and sums[0] != sums[1]:
        return f"FAILED: {tag_a} and {tag_b} measured another kept configuration under the name {stem}"
    (one, why_a), (other, why_b) = measured(tag_a, done_a, name_a), measured(tag_b, done_b, name_b)
    if one is None or other is None:
        return "; ".join(f"{tag} {name}: {why}" for tag, name, why in ((tag_a, name_a, why_a), (tag_b, name_b, why_b))
                         if why)
    return differences(one, other)


def compare(tag_a: str, tag_b: str) -> int:
    done_a, done_b = written(tag_a), written(tag_b)
    rows = []
    for leg in legs_of(done_a, done_b):
        for backend in (REFERENCE, *BACKENDS):
            name = f"{leg}.{backend}.npz"
            rows.append((f"{leg} {backend}", pair(tag_a, done_a, name, tag_b, done_b, name)))
    print(f"{tag_a} (OpenMM {done_a['openmm']}) against {tag_b} (OpenMM {done_b['openmm']}), the same backend")
    for tag, done in ((tag_a, done_a), (tag_b, done_b)):
        if "kept" not in done:
            print(f"({tag} was measured before the checksums of the kept configurations were recorded: that both "
                  "tags measured the same configurations is not checked for it)")
    return 1 if table(rows) else 0


def backends(tag: str) -> int:
    done = written(tag)
    rows = [(leg, pair(tag, done, f"{leg}.cupotential.npz", tag, done, f"{leg}.openmm.npz"))
            for leg in legs_of(done)]
    print(f"{tag}: cuPotential against stock OpenMM")
    return 1 if table(rows) else 0


def reference(tag: str, *options: str) -> int:
    done = written(tag)
    if "--states" in options:
        return states_of(tag, done, options[options.index("--states") + 1])
    rows = []
    for leg in legs_of(done):
        for backend in BACKENDS:
            rows.append((f"{leg} {backend}", pair(tag, done, f"{leg}.{backend}.npz",
                                                  tag, done, f"{leg}.{REFERENCE}.npz")))
    print(f"{tag}: each backend against the reference (stock OpenMM, double precision, Ewald tolerance "
          f"{REFERENCE_EWALD_TOLERANCE:g}), all states")
    missing = table(rows)
    print(f"\n{tag}: the states within {NEAR_KT:g} kT of the lowest reduced potential of the reference, each minus "
          "the lowest one, against the same of the reference (an added analysis, no criterion of the plan)")
    print(f"{'leg and backend':46s} {'difference, kT (state)':>23s} {'states':>12s} {'lowest':>7s}")
    for name, d in rows:
        if not isinstance(d, str):
            value, state, count, lowest = d["windows_near"]
            print(f"{name:46s} {value:18.2e} ({state:2d}) {count:5d} of {d['states']:2d} {lowest:7d}")
    return 1 if missing else 0


def states_of(tag: str, done: dict, leg: str) -> int:
    """Every state of one kept configuration: how far the reduced potential of the reference is above its lowest,
    and each backend against the reference there."""
    ref_file, why = measured(tag, done, f"{leg}.{REFERENCE}.npz")
    if ref_file is None:
        raise SystemExit(f"{leg}: {why}")
    ref = np.load(ref_file)
    print(f"{tag} {leg}: the configuration of state {int(ref['state'])}; windows = (u - u[0]) minus that of the "
          "reference")
    print(f"{'state':>5s} {'u - min, kT':>12s} " + " ".join(
        f"{backend + ': ' + what:>24s}" for backend in BACKENDS for what in ("windows, kT", "energy", "forces")))
    loaded, missing = {}, 0
    for backend in BACKENDS:
        file, why = measured(tag, done, f"{leg}.{backend}.npz")
        loaded[backend] = None if file is None else np.load(file)
        if file is None:
            print(f"{backend}: not measured: {why}")
            missing += "FAILED" in why
    for k in range(len(ref["u"])):
        cells = []
        for backend in BACKENDS:
            got = loaded[backend]
            if got is None:
                cells += ["-"] * 3
                continue
            cells += [f"{(got['u'][k] - got['u'][0]) - (ref['u'][k] - ref['u'][0]):+.3e}",
                      f"{abs(got['energy'][k] - ref['energy'][k]) / abs(ref['energy'][k]):.2e}",
                      f"{np.linalg.norm(got['forces'][k] - ref['forces'][k]) / np.linalg.norm(ref['forces'][k]):.2e}"]
        print(f"{k:5d} {ref['u'][k] - np.min(ref['u']):12.4e} " + " ".join(f"{cell:>24s}" for cell in cells))
    return 1 if missing else 0


if __name__ == "__main__":
    mode, *arguments = sys.argv[1:]
    sys.exit({"keep": keep, "energies": energies, "compare": compare, "backends": backends,
              "reference": reference}[mode](*arguments))
