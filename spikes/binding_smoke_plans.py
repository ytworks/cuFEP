"""Make ordinary short GPU inputs for integration checks only. Does not launch any jobs."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml

from cufep.benchmarks.published import directed_map, inputs
from cufep.benchmarks.runner import data_root
from cufep.config.schema import Config
from cufep.rbfe.config import RbfeConfig

THROMBIN = "thrombin_grandfep"
HOLO = "thrombin_abfep_holo"
PAIRS = {
    "tyk2": ("tyk2", ["ejm_31", "ejm_46"]),
    "a2a": ("a2a", ["4b", "4e"]),
    "jnk1": ("jnk1_charge", ["19b_charg", "19a_charg"]),
    **{f"thrombin-{move}": (THROMBIN, ["5", "2d pose 2"]) for move in "WCG"},
    "septop": ("tyk2", ["ejm_31", "ejm_46"]),
    "holo": (HOLO, ["6a"]),
}


def probe(directory, label):
    target, names = PAIRS[label]
    absolute = target == HOLO
    entry = inputs(target, "abfe" if absolute else "rbfe")
    if "published_edges" in entry and tuple(names) not in directed_map(entry):
        raise ValueError(f"{label}: edge absent from the published map")
    system = {"protein": os.path.relpath(data_root() / entry["protein"], directory),
              "ligand" if absolute else "ligands": os.path.relpath(data_root() / entry["ligands"], directory),
              "ligand_names": list(names)}
    pre = {"nvt_ns": 0.005, "npt_ns": 0.005, "md_ns": 0.01}
    sampling = {"seed": 20261229, "repeats": 1, "time_per_iteration_ps": 0.2, "checkpoint_interval_ps": 1.0,
                "equilibration_ns": 0.002, "production_ns": 0.008,
                "pre_equilibration": {"complex": pre, "solvent": pre.copy()}}
    search = {"selection": "interactions",
              "interactions": {"trajectories": 1, "length_ns": 0.04, "discard_ns": 0.01, "frame_interval_ps": 0.5}}
    data = {"system": system, "sampling": sampling, "backend": {"name": "openmm", "platform": "CUDA"},
            "resources": {"gpus": [0], "oversubscription_factor": 1}, "dynamics": {"timestep_fs": 2.0},
            "analysis": {"error_blocks": [2], "part_error_blocks": 2, "convergence_points": 2,
                         "convergence_blocks": 2},
            "output": {"dir": str(directory / "results" / label)}}
    if absolute:
        system["cofactor_chains"] = ["I"]
        data.update(forcefield={"cofactor_charges": "am1bcc-nagl"}, restraints=search,
                    lambda_schedule={"mode": "fixed", "fixed_walk_ps": 1.0,
                                     "windows": {"complex": {"discharge": 4, "vanish": 6},
                                                 "solvent": {"discharge": 3, "vanish": 4}}})
        return data
    data["network"] = {"edges": [list(names)]}
    adaptive = {"window_ps": 1.0, "equilibration_ps": 0, "sample_interval_ps": 0.1, "walk_ps": 0.5}
    data["lambda_schedule"] = {"mode": "fixed", "windows": 5, "start_configurations": "precalculation",
                               "adaptive": adaptive}
    if label == "tyk2":
        data["lambda_schedule"]["mode"] = "adaptive"
        adaptive.update(method="bar", bar_iterations=1, candidates=21, initial_windows=5, max_windows=5)
        sampling["rest2"] = {"region": "sidechains"}
    elif label == "a2a":
        data["membrane"] = {"enabled": True, "equilibration_ns": 0.05}
    elif label == "jnk1":
        system["use_sdf_experiment"] = False
        data["thermodynamics"] = {"ph": 7.2}
    elif label == "septop":
        data["alchemy"] = {"topology": "septop", "septop_restraints": search}
    elif label == "thrombin-W":
        sampling["water_swap"] = {"enabled": True, "center_atom": "H:189:CG", "interval_ps": 1.0,
                                  "stages": 8, "steps_per_stage": 4}
    elif label == "thrombin-C":
        sampling["gcmc"] = {"enabled": True, "interval_ps": 1.0, "attempts": 1, "batch_size": 1,
                            "ncmc": {"stages": 8, "steps_per_stage": 4}}
    if label in ("tyk2", "a2a", "thrombin-G"):
        sampling["gcmc"] = {"enabled": True, "interval_ps": 1.0, "attempts": 20, "batch_size": 10}
    return data


def generate(directory, dense=False):
    files = {}
    for label in PAIRS:
        data = probe(directory, label)
        if dense:
            ls = data["lambda_schedule"]
            if label == "holo":
                ls["windows"] = {leg: {"discharge": 21, "vanish": 44} for leg in ("complex", "solvent")}
            elif label in ("tyk2", "jnk1", "septop"):
                ls["windows"] = {"tyk2": 12, "jnk1": 32, "septop": 40}[label]
                if label == "tyk2":
                    ls["adaptive"].update(window_ps=5.0, initial_windows=12, max_windows=12, candidates=101,
                                          equilibration_ps=1.0)
        blob = yaml.safe_dump(data, sort_keys=False)
        model = Config if label == "holo" else RbfeConfig
        model.model_validate(yaml.safe_load(blob))
        files[label] = blob
    directory.mkdir(parents=True, exist_ok=False)
    for label, blob in files.items():
        path = directory / f"{label}.yaml"
        path.write_text(blob)
        print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dense", action="store_true", help="separate, denser short probe after disconnected windows")
    args = parser.parse_args()
    generate(args.directory, args.dense)
