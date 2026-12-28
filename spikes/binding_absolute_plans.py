"""Write one full ABFE series of benchmark --settings overlays. Never launch MD.

See docs/binding-absolute-study.md. Use a new directory and either --publication
or both --candidate and --block. Block 0 is the TYK2 screen.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import yaml

from cufep.alchemy.candidates import initial_window_indices
from cufep.alchemy.paths import LegPath
from cufep.benchmarks.configs import check_full_absolute, compound_configurations, merged, set_configuration
from cufep.benchmarks.runner import read_reference
from cufep.config.schema import Config, InteractionsConfig
from cufep.prep.cofactors import load_cofactors
from cufep.run import _automatic_absolute
from cufep.workflow import check_ligand, ligands_of_run

HOLO = "thrombin_abfep_holo"
SIZE = {"tyk2": 16, "a2a": 17, HOLO: 11}
SEED_OFFSET = {"tyk2": 5, "a2a": 6, HOLO: 7}
SITE = {"tyk2": "A:981:O", "a2a": "A:253:OD1"}
ALS = ("bar", "bar_then_overlap", "thermodynamic_length")
REGIONS = ("rest2_ligand", "rest2_protein", "rest2_sidechains")
WATER = ("gcmc", "water_swap", "gcncmc")


def initial_grid(cfg):
    """Actual adaptive candidates, including rounding of the 9 solvent vanish windows."""
    a = cfg.lambda_schedule.adaptive
    result = {}
    for leg in ("complex", "solvent"):
        grid = result[leg] = {}
        n = a.candidates_of(leg)
        for stage in LegPath(leg, cfg.alchemy.restraint_schedule, cfg.alchemy.torsion_softening).stages:
            spec = a.initial_windows.for_leg(leg)[stage]
            grid[stage] = [i / (n - 1) for i in initial_window_indices(spec, n)]
    return result


def placement(method="bar", iterations=2, **limits):
    adaptive = {"method": method, "bar_iterations": iterations}
    if limits:
        adaptive["bar_options"] = limits
    return {"lambda_schedule": {"adaptive": adaptive}}


def rest2(region, **extra):
    return {"sampling": {"rest2": {"region": region, **extra}}}


def swap(**changes):
    return {"sampling": {"water_swap": {"enabled": True, **changes}}}


def gcmc(**changes):
    return {"sampling": {"gcmc": {"enabled": True, **changes}}}


def switching(stages=80, steps=40):
    return gcmc(attempts=1, batch_size=1, ncmc={"stages": stages, "steps_per_stage": steps})


def protocol_contrasts(target, grid):
    """Each value is a matched (control, candidate) pair. No product of tuning options."""
    pairs = {
        "bar": ({}, placement()),
        "bar_then_overlap": ({}, placement("bar_then_overlap")),
        "thermodynamic_length": ({}, {"lambda_schedule": {"mode": "thermodynamic_length", "windows": grid}}),
        "bar_iterations": (placement(), placement(iterations=1)),
    }
    for field, value in {"ratio_threshold": 1.2, "damping": 0.5, "max_shift": 0.04,
                         "max_relative_shift": 0.4}.items():
        pairs["bar_" + field] = (placement(), placement(**{field: value}))
    if target == HOLO:
        pairs["cofactor_am1bcc"] = ({}, {"forcefield": {"cofactor_charges": "am1bcc"}})
        return pairs
    for region in ("ligand", "protein", "sidechains"):
        pairs["rest2_" + region] = ({}, rest2(region))
    atom = SITE[target]
    pairs["rest2_atom"] = (rest2("ligand"), rest2("ligand", atoms=[atom]))
    pairs["rest2_residue"] = (rest2("ligand"), rest2("ligand", residues=[atom.rsplit(":", 1)[0]]))
    if target == "tyk2":
        pairs.update({
            "gcmc": ({}, gcmc()),
            "water_swap": ({}, swap()),
            "gcncmc": ({}, switching()),
            "gcncmc_matched": (gcmc(attempts=1, batch_size=1), switching()),
            "gcncmc_stages": (switching(), switching(40, 80)),
            "gcncmc_steps": (switching(), switching(80, 20)),
            "swap_center": (swap(), swap(center_atom=atom)),
            "swap_radius": (swap(), swap(radius_nm=1.0)),
            "swap_interval": (swap(), swap(interval_ps=12.8)),
            "swap_stages": (swap(), swap(stages=40, steps_per_stage=80)),
            "swap_steps": (swap(), swap(steps_per_stage=20)),
        })
    return pairs


def restraint_changes():
    """Vary one Boresch input. Interaction thresholds match the physical SepTop endpoint study."""
    fields = {"trajectories": 2, "length_ns": 2.0, "discard_ns": 0.5, "frame_interval_ps": 20.0,
              "min_frame_fraction": 0.5, "angle_range_deg": [50.0, 130.0], "stable_structure_fraction": 0.6,
              "second_interaction_ratio": 0.7, "fallback_frame_fraction": 0.2, "fallback_cutoff_nm": 0.8}
    if fields.keys() != InteractionsConfig.model_fields.keys():
        raise ValueError("review the new interaction settings before generating a restraint study")
    for key, value in fields.items():
        yield "restraint_" + key, {"interactions": {key: value}}
    yield "restraint_force_constants", {"force_constants": "auto"}
    for key, value in (("k_r_kcal_per_A2", 12.0), ("k_angle_kcal_per_rad2", 90.0)):
        yield "restraint_" + key, {"force_constants": "custom", key: value}


def contrasts(target, grid):
    pairs = protocol_contrasts(target, grid)
    for name, change in restraint_changes():
        pairs[name] = ({}, {"restraints": change})
    return pairs


def factorials(target):
    """Eligible pairs of primary factors. Only the requested 2 by 2 comparison is generated."""
    if target == HOLO:
        return
    for als in ALS:
        for region in REGIONS:
            yield als, region
    if target == "tyk2":
        for water in WATER:
            for als in ALS:
                yield water, als
    for restraint, _ in restraint_changes():
        for region in REGIONS:
            yield restraint, region


def check_arm(target, cfg, top, members, publication):
    """Compare the public series against ordinary input, including automatic charge treatment."""
    ligands = ligands_of_run(cfg)
    names = [name for name, _ in members]
    s = cfg.sampling
    check_full_absolute(target, names, s.repeats)
    if len(names) != SIZE[target] or set(names) != read_reference(target).keys():
        raise ValueError(f"{target}: expected every published compound exactly once")
    for name, member in members:
        if Config.model_validate(member).system.ligand_names != [name]:
            raise ValueError(f"{target}: wrong single-ligand input for {name}")
    for lig in ligands:
        check_ligand(lig, cfg)
        if lig.formal_charge != int(target == HOLO):
            raise ValueError(f"{target}: unexpected formal charge for {lig.name}")
    if target == HOLO:
        cofactor, = load_cofactors(cfg.system)
        if cfg.system.cofactor_chains != ["I"] or (cofactor.n_atoms, cofactor.formal_charge) != (160, -4):
            raise ValueError("holo requires the intact cofactor chain I")
    if not publication:
        ordinary = {"system": cfg.system.model_dump(), "membrane": {"enabled": target == "a2a"}}
        if target == HOLO:
            ordinary["forcefield"] = {"cofactor_charges": "am1bcc-nagl"}
        control = _automatic_absolute(Config.model_validate(merged(ordinary, top)), ligands, log=None)
        if cfg.model_dump(exclude={"output"}) != control.model_dump(exclude={"output"}):
            raise ValueError(f"{target}: effective benchmark and ordinary settings differ")
    if (s.repeats != 3 or any(s.production(leg) != (5 if publication else 10) for leg in ("complex", "solvent"))
            or cfg.restraints.selection != "interactions" or cfg.dynamics.timestep_fs != 4
            or cfg.membrane.enabled != (target == "a2a") or s.rest2.scale != 1.5):
        raise ValueError(f"{target}: duration, restraint, membrane or scaling changed")
    return names


def generate(out, target, candidate=None, block=None, *, publication=False, cross=None):
    if out.exists():
        raise FileExistsError(out)
    base = Config.model_validate(set_configuration(target, "abfe", "full", out, {}))
    grid = initial_grid(base)
    counts = [1 + sum(len(v) - 1 for v in stages.values()) for stages in grid.values()]
    interaction = base.restraints.interactions
    if (counts != [64, 13] or base.lambda_schedule.adaptive.placement_method != "overlap"
            or (interaction.trajectories, interaction.length_ns) != (4, 3.0)
            or base.restraints.force_constants != "openfe" or base.restraints.type != "boresch"):
        raise ValueError("the published adaptive control changed")
    contrast_id = 0
    if publication:
        if candidate is not None or block is not None or cross is not None:
            raise ValueError("give --publication alone")
        overlays = {"publication": {}}
    else:
        if block not in range(10) or (block == 0 and target != "tyk2"):
            raise ValueError("use --block 0 for TYK2 screening or --block 1..9 for independent pairs")
        pairs = contrasts(target, grid)
        if candidate not in pairs:
            raise ValueError(f"{target}: choose --candidate from {', '.join(pairs)}")
        # Only the screen uses common random numbers across hypotheses. In confirmations keep
        # space for the distinct complex/solvent and three repeat offsets within each pair.
        control, alternative = pairs[candidate]
        arms = {"control": control, "candidate": alternative}
        if cross is not None:
            eligible = list(factorials(target))
            if not block or (candidate, cross) not in eligible:
                raise ValueError("use --block 1..9 with ALS × REST2, water × ALS or restraint × REST2 "
                                 "on an applicable target")
            contrast_id = eligible.index((candidate, cross)) + 1
            seed = 100_000_000 * block + (80_000_000 if target == "tyk2" else 90_000_000) + 150_000 * contrast_id
            other = pairs[cross][1]
            arms.update(second=other, combined=merged(alternative, other))
        else:
            if block:
                contrast_id = list(pairs).index(candidate) + 1
            seed = 100_000_000 * block + 10_000_000 * SEED_OFFSET[target] + 200_000 * contrast_id
        common = {"backend": {"name": "cupotential"}, "sampling": {"production_ns": 10.0, "seed": seed}}
        overlays = {label: merged(common, arm) for label, arm in arms.items()}
    rows, blobs = [], {}
    series = None
    for label, top in overlays.items():
        blob = blobs[label] = yaml.safe_dump(top, sort_keys=False)
        data = set_configuration(target, "abfe", "full", out / label, yaml.safe_load(blob))
        whole, members, _ = compound_configurations("abfe", data)
        cfg = Config.model_validate(whole)
        names = check_arm(target, cfg, top, members, publication)
        if series is not None and names != series:
            raise ValueError("the paired series differ")
        series = names
        condition = cfg.model_dump(mode="json", exclude={"output"})
        digest = hashlib.sha256(json.dumps(condition, sort_keys=True).encode()).hexdigest()
        s = cfg.sampling
        us = len(names) * s.repeats * sum(counts) * s.production("complex") / 1000
        ri = cfg.restraints.interactions
        restraint_ns = len(names) * s.repeats * ri.trajectories * ri.length_ns
        rows.append(dict(benchmark=target, arm=label, candidate=candidate or "", cross=cross or "",
                         block=block, contrast_id=contrast_id, seed=s.seed, restraint_md_ns=restraint_ns,
                         backend=cfg.backend.name, ligands=len(names), repeats=s.repeats,
                         legs=2 * s.repeats * len(names), complex_windows=counts[0], solvent_windows=counts[1],
                         production_ns=s.production("complex"), initial_us=us,
                         settings_sha256=hashlib.sha256(blob.encode()).hexdigest(), config_sha256=digest))
    if len({row["config_sha256"] for row in rows}) != len(rows):
        raise ValueError("duplicate effective conditions")
    out.mkdir(parents=True, exist_ok=False)
    for label, blob in blobs.items():
        (out / f"{label}.yaml").write_text(blob)
    (out / "ligands.json").write_text(json.dumps(series, indent=2) + "\n")
    with (out / "matrix.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{out}: {len(rows)} arms, {sum(row['initial_us'] for row in rows):.3f} us initial production "
          f"plus {sum(row['restraint_md_ns'] for row in rows) / 1000:.3f} us restraint MD")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--target", choices=SIZE, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--publication", action="store_true")
    choices = set().union(*(contrasts(name, {}).keys() for name in SIZE))
    mode.add_argument("--candidate", choices=sorted(choices))
    parser.add_argument("--cross", choices=(*ALS, *REGIONS), help="Second factor for a selected 2 by 2 comparison")
    parser.add_argument("--block", type=int, choices=range(10))
    args = parser.parse_args()
    if args.publication == (args.block is not None):
        parser.error("give --block with --candidate only")
    generate(args.out, args.target, args.candidate, args.block, publication=args.publication, cross=args.cross)
