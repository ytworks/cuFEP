"""The energies of every state of a recorded leg and the forces on its atoms, on both backends, in the image this
runs in; then two images side by side (plan of 2026-12-20, checks A4 and C3).

Three steps, each a mode:

``keep NAME=abfe:RUN:LIGAND:REPEAT:LEG | NAME=rbfe:RUN:EDGE:LEG ...``
    In the image the record was made with: the LegSpec of the leg as the run built it, held to the conditions its
    samples record (nothing is kept of a leg whose System this tree builds otherwise), with one configuration of its
    checkpoint (replica 0: positions, box, the state it was in, its waters that interact). Written to
    ``spikes/out/m75/legs/NAME.pkl``. The System is built once, here, and every image is given its XML.

``energies TAG [--device 0]``
    In any image, one GPU: for each kept leg and each backend (stock OpenMM, cuPotential) the Context a worker of
    the leg makes (``ReplicaWorker``: the System prepared by the backend, the barostat, the integrator), loaded with
    the kept configuration in its state; the reduced potentials of every state (the evaluator of the worker), the
    potential energy and the forces. Written to ``spikes/out/m75/TAG/NAME.BACKEND.npz``. A backend that refuses the
    System (NVIDIA's plugin 0.3.5 and constraints that need CCMA) is said so and left out.

``compare TAG_A TAG_B`` and ``backends TAG``
    The largest differences per leg: between two images on each backend, or between the two backends in one image.
    Reduced potentials in kT (as they are, and between the windows: each minus that of the first state), the
    potential energy and the forces relative. The script reports numbers; it decides nothing.

    scripts/in_docker.sh --image cufep:OLD python spikes/m75_states_on_two_images.py keep ...
    scripts/in_docker.sh --image cufep:OLD --gpus 1 python spikes/m75_states_on_two_images.py energies old
    scripts/in_docker.sh --image cufep:NEW --gpus 1 python spikes/m75_states_on_two_images.py energies new
    scripts/in_docker.sh python spikes/m75_states_on_two_images.py compare old new
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "out" / "m75"
BACKENDS = ("openmm", "cupotential")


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
        with np.load(leg_dir / "hrex" / "checkpoint.npz", allow_pickle=False) as checkpoint:
            kept = {"spec": spec, "positions": np.array(checkpoint["positions"][0]),
                    "box": np.array(checkpoint["boxes"][0]), "state": int(checkpoint["state_of_replica"][0]),
                    "water_on": np.array(checkpoint["water_on"][0]) if "water_on" in checkpoint.files else None,
                    "source": str(leg_dir), "recorded_backend": str(stored["backend"])}
        (OUT / "legs" / f"{name}.pkl").write_bytes(pickle.dumps(kept))
        checksum = spec.conditions()["system_sha256"][:12]
        print(f"{name}: kept ({spec.n_atoms} atoms, {spec.n_states} states, the configuration of replica 0 in state "
              f"{kept['state']}, recorded on {kept['recorded_backend']}, System {checksum})")
    return 1 if refused else 0


def energies(tag: str, *options: str) -> int:
    import openmm as mm
    import openmm.unit as u

    from cufep.backends.base import backend_precision
    from cufep.sampling.states import set_state
    from cufep.sampling.worker import ReplicaWorker, SharedArrays

    device = int(options[options.index("--device") + 1]) if "--device" in options else 0
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    (out / "image.json").write_text(json.dumps({"openmm": mm.version.full_version}))
    for file in sorted((OUT / "legs").glob("*.pkl")):
        kept = pickle.loads(file.read_bytes())
        for backend in BACKENDS:
            spec = dataclasses.replace(kept["spec"], backend=backend,
                                       precision=backend_precision(backend, kept["spec"].precision))
            arrays = SharedArrays(1, spec.n_atoms, spec.n_states, n_waters=spec.n_switched_waters)
            try:
                worker = ReplicaWorker(spec, device, arrays)
            except Exception as exc:  # noqa: BLE001  a backend that refuses the System is said so
                print(f"{file.stem} on {backend}: NO CONTEXT: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                arrays.close()
                continue
            ctx = worker.context
            ctx.setPeriodicBoxVectors(*[mm.Vec3(*row) for row in kept["box"]])
            ctx.setPositions(kept["positions"])
            set_state(ctx, worker.states[kept["state"]])
            if worker.gcmc is not None:
                worker.gcmc.set_on(kept["water_on"] > 0.5)
            reduced, volume = worker.evaluator.reduced_potentials()
            state = ctx.getState(getEnergy=True, getForces=True)
            system = ctx.getSystem()
            atoms = [i for i in range(system.getNumParticles()) if not system.isVirtualSite(i)]
            np.savez(out / f"{file.stem}.{backend}.npz", u=np.asarray(reduced), volume=float(volume),
                     energy=state.getPotentialEnergy().value_in_unit(u.kilojoule_per_mole),
                     forces=state.getForces(asNumpy=True).value_in_unit(u.kilojoule_per_mole / u.nanometer)[atoms],
                     integrator=type(worker.integrator).__module__ + "." + type(worker.integrator).__name__)
            print(f"{file.stem} on {backend}: {len(reduced)} states, u[{kept['state']}] = "
                  f"{float(reduced[kept['state']]):.4f} kT, integrator {type(worker.integrator).__module__}",
                  flush=True)
            worker.close()
            del worker, ctx
            arrays.close()
    return 0


def differences(one: Path, other: Path) -> dict:
    a, b = np.load(one), np.load(other)
    return {"u": float(np.max(np.abs(a["u"] - b["u"]))),
            "windows": float(np.max(np.abs((a["u"] - a["u"][0]) - (b["u"] - b["u"][0])))),
            "energy": float(abs(a["energy"] - b["energy"]) / abs(b["energy"])),
            "forces": float(np.linalg.norm(a["forces"] - b["forces"]) / np.linalg.norm(b["forces"]))}


def table(rows: list[tuple[str, dict | None]]) -> None:
    print(f"{'leg and backend':44s} {'u, kT':>10s} {'windows, kT':>12s} {'energy, rel':>12s} {'forces, rel':>12s}")
    for name, d in rows:
        if d is None:
            print(f"{name:44s} not compared (one side has no Context)")
        else:
            print(f"{name:44s} {d['u']:10.2e} {d['windows']:12.2e} {d['energy']:12.2e} {d['forces']:12.2e}")


def compare(tag_a: str, tag_b: str) -> int:
    rows = []
    for file in sorted((OUT / "legs").glob("*.pkl")):
        for backend in BACKENDS:
            one, other = (OUT / tag / f"{file.stem}.{backend}.npz" for tag in (tag_a, tag_b))
            rows.append((f"{file.stem} {backend}", differences(one, other) if one.exists() and other.exists()
                         else None))
    print(f"{tag_a} against {tag_b}, the same backend")
    table(rows)
    return 0


def backends(tag: str) -> int:
    rows = []
    for file in sorted((OUT / "legs").glob("*.pkl")):
        one, other = (OUT / tag / f"{file.stem}.{backend}.npz" for backend in ("cupotential", "openmm"))
        rows.append((file.stem, differences(one, other) if one.exists() and other.exists() else None))
    print(f"{tag}: cuPotential against stock OpenMM")
    table(rows)
    return 0


if __name__ == "__main__":
    mode, *arguments = sys.argv[1:]
    sys.exit({"keep": keep, "energies": energies, "compare": compare, "backends": backends}[mode](*arguments))
