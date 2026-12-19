"""The recorded legs whose constraints need CCMA, on the cuPotential plugin of this image: a short replica exchange
of each, and its constraints afterwards (plan of 2026-12-20, checks C1 and C2).

For each leg kept by ``spikes/m75_states_on_two_images.py keep`` (the LegSpec of the record, which ran on stock
OpenMM) whose System has constraints that need CCMA:

* the backend a run would choose for its System (:func:`cufep.workflow._choose_backend`) and its notes;
* replica exchange in worker processes on the plugin, started from the configurations of the checkpoint of the
  record (each window from the replica that was in it), ``--iterations`` iterations: whether every reduced
  potential is finite, how many workers were started again, how many swaps were accepted;
* every constrained distance of every replica after it against its length, relative (the tolerance of the
  integrator is 1e-6).

The script reports numbers; it decides nothing. Output in ``spikes/out/m76/TAG/``.

    scripts/in_docker.sh --gpus N python spikes/m76_ccma_legs_on_the_plugin.py TAG [--iterations 20] [--only NAME]
"""
from __future__ import annotations

import dataclasses
import json
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LEGS = HERE / "out" / "m75" / "legs"
OUT = HERE / "out" / "m76"


def one_leg(file: Path, out: Path, iterations: int) -> dict:
    import openmm as mm

    from cufep.backends.base import backend_precision
    from cufep.backends.cupotential import constraints_needing_ccma
    from cufep.config.schema import Config
    from cufep.sampling.hrex import ReplicaExchangeSampler
    from cufep.sampling.storage import read_samples
    from cufep.workflow import _choose_backend

    kept = pickle.loads(file.read_bytes())
    system = mm.XmlSerializer.deserialize(kept["spec"].system_xml)
    row = {"leg": file.stem, "atoms": system.getNumParticles(), "constraints": system.getNumConstraints(),
           "ccma": constraints_needing_ccma(system), "recorded_backend": kept["recorded_backend"]}
    if not row["ccma"]:
        return row
    cfg = Config.model_validate({"system": {"protein": "p.pdb", "ligand": "l.sdf"}})
    row["chosen_backend"], row["notes"] = _choose_backend(cfg, system, lambda _m: None)
    with np.load(Path(kept["source"]) / "hrex" / "checkpoint.npz", allow_pickle=False) as checkpoint:
        order = np.argsort(checkpoint["state_of_replica"])              # the replica that was in each window
        positions, boxes = checkpoint["positions"][order], checkpoint["boxes"][order]
        water_on = checkpoint["water_on"][order] if "water_on" in checkpoint.files else None
    spec = dataclasses.replace(kept["spec"], backend="cupotential", seed=20261220,
                               precision=backend_precision("cupotential", kept["spec"].precision))
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    said: list[str] = []
    with ReplicaExchangeSampler(spec, out / "hrex", devices=[0], log=said.append) as sampler:
        sampler.initialize(positions, boxes, water_on=water_on)
        sampler.run(iterations, record_stride=1, checkpoint_stride=iterations)
        row["restarts"] = int(sampler.restarts)
    data = read_samples(out / "hrex")
    row["iterations"] = int(data["u"].shape[0])
    row["finite"] = bool(np.all(np.isfinite(data["u"])))
    row["swaps_accepted"] = int(data["swaps"][:, :, 1].sum())
    row["said"] = [line for line in said if "stock OpenMM" in line or "again" in line or "failed" in line]
    with np.load(out / "hrex" / "checkpoint.npz", allow_pickle=False) as checkpoint:
        end = checkpoint["positions"]
    pairs = [system.getConstraintParameters(c) for c in range(system.getNumConstraints())]
    first, second = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    length = np.array([p[2].value_in_unit(mm.unit.nanometer) for p in pairs])
    deviation = np.abs(np.linalg.norm(end[:, first] - end[:, second], axis=2) - length) / length
    row["largest_constraint_deviation"] = float(deviation.max())
    return row


def main(tag: str, *options: str) -> int:
    iterations = int(options[options.index("--iterations") + 1]) if "--iterations" in options else 20
    only = options[options.index("--only") + 1] if "--only" in options else None
    rows = []
    for file in sorted(LEGS.glob("*.pkl")):
        if only and file.stem != only:
            continue
        row = one_leg(file, OUT / tag / file.stem, iterations)
        if not row["ccma"]:
            continue
        rows.append(row)
        print(json.dumps(row), flush=True)
    (OUT / tag).mkdir(parents=True, exist_ok=True)
    (OUT / tag / "legs.json").write_text(json.dumps(rows, indent=1))
    print(f"{len(rows)} legs with constraints that need CCMA")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
